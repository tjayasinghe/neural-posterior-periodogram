"""Extract the Gaia DR3 epoch photometry of every target from varchive's curve store (read-only).

varchive stores every Gaia DR3 epoch-photometry light curve (11,754,237 sources, from the
``gaia_dr3_epoch_phot`` HATS collection) as one parquet file per HATS leaf
(``Norder*_Npix*.parquet``, columns native_id, band, bjd_tdb, mag, mag_err, detected, gaia_time)
on the NAS.  This script groups the targets by leaf (``targets.csv`` carries the leaf name, taken
from varchive's per-star summaries), opens each needed leaf once as a file object (pyarrow
mis-handles UNC paths given as strings), reads the native_id column, then only the rows of our
targets, and writes them unchanged to ``<raw_dir>/<leaf>.parquet``.  Resumable: a leaf whose
output exists is skipped.  At most ``--workers`` (<= 4) leaves are read concurrently.

Nothing is written to the curve store.  The extracted files are treated as data only.

Usage::

    python -u -I gaia_02_extract_curves.py <targets.csv> <curves_dir> <raw_dir> <manifest.jsonl>
           [--workers 2]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLUMNS = ["native_id", "band", "bjd_tdb", "mag", "mag_err", "detected", "gaia_time"]
MAX_WORKERS = 4
_lock = threading.Lock()


def log(msg: str) -> None:
    with _lock:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def extract_leaf(curves_dir: str, leaf: str, ids: list[str], dest: Path, retries: int = 4) -> dict:
    src = f"{curves_dir.rstrip('/')}/{leaf}.parquet"
    want = pa.array(sorted(set(ids)), type=pa.string())
    last = ""
    for k in range(retries):
        t0 = time.time()
        try:
            with open(src, "rb") as fh:
                f = pq.ParquetFile(fh)
                n_rows = f.metadata.num_rows
                parts = []
                for rg in range(f.metadata.num_row_groups):
                    nid = f.read_row_group(rg, columns=["native_id"])["native_id"]
                    m = pc.is_in(nid, value_set=want)
                    if not pc.any(m).as_py():
                        continue
                    t = f.read_row_group(rg, columns=COLUMNS)
                    parts.append(t.filter(m))
            schema = pq.read_schema(src) if not parts else parts[0].schema
            tbl = pa.concat_tables(parts) if parts else schema.empty_table()
            found = set(pc.unique(tbl["native_id"]).to_pylist()) if tbl.num_rows else set()
            tmp = dest.with_name(dest.name + ".part")
            pq.write_table(tbl, tmp, compression="zstd")
            os.replace(tmp, dest)
            return {"leaf": leaf, "status": "ok", "n_targets": len(set(ids)), "n_found": len(found),
                    "missing": sorted(set(ids) - found), "rows": tbl.num_rows, "leaf_rows": n_rows,
                    "seconds": round(time.time() - t0, 1),
                    "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        except (OSError, pa.ArrowException) as e:
            last = f"{type(e).__name__}: {e}"
            wait = min(300.0, 10.0 * 2 ** k)
            log(f"  retry {k + 1}/{retries} {leaf} in {wait:.0f}s -- {last[:200]}")
            time.sleep(wait)
    return {"leaf": leaf, "status": f"FAIL {last[:300]}", "n_targets": len(set(ids))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", type=Path)
    ap.add_argument("curves_dir", help="varchive Gaia curve store, e.g. '//laughtale56/Local Backups/varchive/"
                                       "staging_archive/gaia/curves' (forward slashes)")
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    workers = max(1, min(a.workers, MAX_WORKERS))
    a.raw_dir.mkdir(parents=True, exist_ok=True)
    tg = pd.read_csv(a.targets, usecols=["source_id", "gaia_id", "leaf_file"], dtype={"gaia_id": "int64", "leaf_file": str})
    groups = {leaf: [str(int(x)) for x in g["gaia_id"]] for leaf, g in tg.groupby("leaf_file")}
    todo = [(leaf, ids) for leaf, ids in sorted(groups.items()) if not (a.raw_dir / f"{leaf}.parquet").exists()]
    log(f"{len(tg)} targets in {len(groups)} leaves; {len(groups) - len(todo)} leaves cached, {len(todo)} to read "
        f"with {workers} workers")
    n_ok = n_fail = 0
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool, open(a.manifest, "a", encoding="utf-8") as man:
        futs = {pool.submit(extract_leaf, a.curves_dir, leaf, ids, a.raw_dir / f"{leaf}.parquet"): leaf
                for leaf, ids in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            if rec["status"] == "ok":
                n_ok += 1
            else:
                n_fail += 1
            with _lock:
                man.write(json.dumps(rec) + "\n")
                man.flush()
            rate = i / max(1e-9, time.time() - t_start)
            log(f"[{i}/{len(todo)}] {rec['leaf']} {rec['status'][:60]} targets={rec['n_targets']} "
                f"found={rec.get('n_found')} rows={rec.get('rows')} {rec.get('seconds')}s "
                f"(ok={n_ok} fail={n_fail}, ETA {(len(todo) - i) / max(rate, 1e-9) / 60:.0f} min)")
    log(f"DONE ok={n_ok} fail={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
