"""Download ZTF light curves for every target from IRSA (ZTF light-curve API).

Two stages, both cached raw (gzip) under ``<raw_dir>`` and both resumable:

1. **Object lookup** -- one IRSA TAP query per chunk of 400 targets (``TAP_UPLOAD`` cone
   join against ``ztf_objects_<collection>``, radius ``--radius-deg``) returns every ZTF
   object id (oid, any band) near each target.  This is exactly the lookup the
   light-curve API does internally for a ``POS=CIRCLE`` query, but batched: the
   positional API spends ~20-60 s per call on that lookup, the ID API ~0.5 s.
   Cached as ``<raw_dir>/_tap_oids_<collection>_rows<a>-<b>_<hash>.csv.gz``.
2. **Light curves** -- one light-curve-API call per source with all its oids
   (``ID=..&ID=..``); sources with no object in the lookup fall back to the positional
   call (``POS=CIRCLE ra dec r``), which also confirms the empty result.  Cached as
   ``<raw_dir>/<source_id>.csv.gz``.  (Files already fetched with the positional call
   are equivalent and are kept.)

Polite: at most 6 concurrent requests (default 4), retries with exponential backoff on
network errors, HTTP errors and VOTable error documents.  The responses are treated
purely as data -- this script only checks the expected CSV header and writes the bytes.

Usage::

    python -u -I ztf_02_download_lightcurves.py <targets.csv> <raw_dir> <manifest.jsonl>
           [--workers 4] [--collection ztf_dr24] [--limit N]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

API = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
TAP_CHUNK = 400
HEADER = b"oid,expid,hjd,mjd,mag,magerr,catflags,filtercode"
MAX_WORKERS = 6

_lock = threading.Lock()


def log(msg: str) -> None:
    with _lock:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def build_url(ra: float, dec: float, radius: float, collection: str) -> str:
    q = [("POS", f"CIRCLE {ra:.6f} {dec:.6f} {radius}"), ("BANDNAME", "g,r,i"),
         ("FORMAT", "csv"), ("COLLECTION", collection)]
    return API + "?" + "&".join(f"{k}={quote(v, safe=',.-')}" for k, v in q)


def build_id_url(oids, collection: str) -> str:
    q = [("ID", str(int(o))) for o in oids] + [("FORMAT", "csv"), ("COLLECTION", collection)]
    return API + "?" + "&".join(f"{k}={quote(v, safe=',.-')}" for k, v in q)


def lookup_oids(tg: pd.DataFrame, raw_dir: Path, radius: float, collection: str,
                retries: int) -> pd.DataFrame:
    """TAP_UPLOAD cone join of all targets against ztf_objects_<collection> (cached per chunk)."""
    from astropy.table import Table  # local import: only needed here

    q = ("SELECT u.idx, o.oid, o.ra, o.dec, o.fid, o.field, o.ccdid, o.qid, o.ngoodobs, o.nobs, "
         f"o.medianmag FROM ztf_objects_{collection.replace('ztf_', '')} o, TAP_UPLOAD.t u "
         "WHERE CONTAINS(POINT('ICRS', o.ra, o.dec), "
         f"CIRCLE('ICRS', u.ra, u.dec, {radius})) = 1")
    out = []
    for c0 in range(0, len(tg), TAP_CHUNK):
        chunk = tg.iloc[c0:c0 + TAP_CHUNK]
        # cache name pins the exact chunk content (row range + hash of its source ids)
        h = hashlib.sha1("|".join(chunk["source_id"]).encode()).hexdigest()[:8]
        dest = raw_dir / f"_tap_oids_{collection}_rows{c0:04d}-{c0 + len(chunk) - 1:04d}_{h}.csv.gz"
        if not dest.exists():
            up = Table({"idx": chunk.index.to_numpy(dtype="int64"),
                        "ra": chunk["ra"].to_numpy(float), "dec": chunk["dec"].to_numpy(float)})
            buf = io.BytesIO()
            up.write(buf, format="votable")
            for k in range(retries):
                t0 = time.time()
                try:
                    r = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                                 "QUERY": q, "UPLOAD": "t,param:t"},
                                      files={"t": ("t.xml", buf.getvalue())}, timeout=(30, 1800))
                    if r.status_code == 200 and r.content.startswith(b"idx,oid,"):
                        tmp = dest.with_name(dest.name + ".part")
                        with gzip.open(tmp, "wb") as fh:
                            fh.write(r.content)
                        os.replace(tmp, dest)
                        n_obj = r.content.count(b"\n") - 1
                        log(f"oid lookup chunk {c0 // TAP_CHUNK}: {len(chunk)} targets, "
                            f"{n_obj} objects, {time.time() - t0:.0f}s")
                        break
                    last = f"HTTP {r.status_code}: {r.content[:300]!r}"
                except requests.RequestException as e:
                    last = f"{type(e).__name__}: {e}"
                wait = min(600.0, 30.0 * 2 ** k)
                log(f"  oid lookup retry {k + 1}/{retries} in {wait:.0f}s -- {last[:200]}")
                time.sleep(wait)
            else:
                raise RuntimeError("oid lookup failed")
        out.append(pd.read_csv(dest, dtype={"idx": "int64", "oid": "int64"}))
    oids = pd.concat(out, ignore_index=True)
    oids["source_id"] = tg["source_id"].to_numpy()[oids["idx"].to_numpy()]
    return oids


def fetch_one(session: requests.Session, sid: str, url: str, dest: Path, retries: int) -> tuple[str, int, float]:
    t0 = time.time()
    last = ""
    for k in range(retries):
        try:
            r = session.get(url, timeout=(30, 900))
            body = r.content
            if r.status_code == 200 and body.startswith(HEADER):
                tmp = dest.with_name(dest.name + ".part")
                with gzip.open(tmp, "wb", compresslevel=6) as fh:
                    fh.write(body)
                os.replace(tmp, dest)
                return "ok", body.count(b"\n") - 1, time.time() - t0
            last = f"HTTP {r.status_code}: {body[:300]!r}"
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        wait = min(600.0, 15.0 * 2 ** k) * random.uniform(0.8, 1.2)
        log(f"  retry {k + 1}/{retries} {sid} in {wait:.0f}s -- {last[:200]}")
        time.sleep(wait)
    return f"FAIL {last[:300]}", -1, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", type=Path)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("manifest", type=Path, help="JSON-lines log of completed downloads (outside raw_dir)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--radius-deg", type=float, default=0.0004)
    ap.add_argument("--collection", default="ztf_dr24")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)

    workers = max(1, min(a.workers, MAX_WORKERS))
    a.raw_dir.mkdir(parents=True, exist_ok=True)
    tg = pd.read_csv(a.targets, usecols=["source_id", "ra", "dec"])
    if a.limit:
        tg = tg.head(a.limit)
    tg = tg.reset_index(drop=True)
    oids = lookup_oids(tg, a.raw_dir, a.radius_deg, a.collection, a.retries)
    by_src = oids.groupby("source_id")["oid"].apply(lambda s: sorted(set(s))).to_dict()
    log(f"oid lookup: {len(oids)} objects for {len(by_src)}/{len(tg)} targets")
    todo = []
    for sid, ra, dec in tg.itertuples(index=False):
        dest = a.raw_dir / f"{sid}.csv.gz"
        if dest.exists():
            continue
        if sid in by_src:
            url = build_id_url(by_src[sid], a.collection)
        else:
            url = build_url(float(ra), float(dec), a.radius_deg, a.collection)
        todo.append((sid, url, dest))
    log(f"{len(tg)} targets, {len(tg) - len(todo)} already cached, {len(todo)} to fetch "
        f"({sum(1 for t in todo if '?ID=' in t[1])} by ID) with {workers} workers from {a.collection}")

    n_ok = n_fail = 0
    t_start = time.time()
    with requests.Session() as session, ThreadPoolExecutor(max_workers=workers) as pool, \
            open(a.manifest, "a", encoding="utf-8") as man:
        session.headers["User-Agent"] = "neural-posterior-periodogram-validation/1.0 (research; python-requests)"
        futs = {pool.submit(fetch_one, session, sid, url, dest, a.retries): (sid, url)
                for sid, url, dest in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            sid, url = futs[fut]
            status, nrows, dt = fut.result()
            if status == "ok":
                n_ok += 1
            else:
                n_fail += 1
            with _lock:
                man.write(json.dumps({"source_id": sid, "url": url, "status": status, "n_rows": nrows,
                                      "seconds": round(dt, 1),
                                      "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
                man.flush()
            rate = i / max(1e-9, time.time() - t_start)
            eta = (len(todo) - i) / max(rate, 1e-9) / 60
            log(f"[{i}/{len(todo)}] {sid} {status[:60]} rows={nrows} {dt:.0f}s  (ok={n_ok} fail={n_fail}, "
                f"ETA {eta:.0f} min)")
    log(f"DONE ok={n_ok} fail={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
