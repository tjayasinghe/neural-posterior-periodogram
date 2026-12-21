"""Extract the selected stars' OGLE-IV light curves from varchive's curve chunks (read-only).

varchive keeps one curve Parquet per chunk on the NAS, with the same file name as its
``staging/ogle/sources`` chunk (``targets.csv`` records ``chunk_I`` / ``chunk_V``). Each
needed chunk is opened ONCE, read-only, as a file object (pyarrow mis-handles UNC paths
given as strings), only the needed columns are read, the rows of the selected
(star, band, series == "iv") units are kept, and they are cached locally as
``<cache_dir>/<chunk>`` (zstd Parquet). Re-runs skip cached chunks (resumable). One JSON
line per chunk goes to the manifest. Sequential on purpose: the NAS is a network share.

Usage::

    python -u -I ogle_02_extract_curves.py <targets.csv> <curves_dir> <cache_dir> <manifest.jsonl>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLS = ["native_id", "band", "series", "bjd_tdb", "mag", "mag_err", "detected", "hjd"]


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", type=Path)
    ap.add_argument("curves_dir", help="varchive curve chunk directory (UNC path allowed)")
    ap.add_argument("cache_dir", type=Path)
    ap.add_argument("manifest", type=Path)
    a = ap.parse_args()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    curves_dir = a.curves_dir.replace("\\", "/").rstrip("/")

    tg = pd.read_csv(a.targets, dtype={"chunk_I": "string", "chunk_V": "string"})
    want: dict[str, set[tuple[str, str]]] = {}
    for band in ("I", "V"):
        for sid, ch in zip(tg["source_id"], tg[f"chunk_{band}"]):
            if pd.notna(ch):
                want.setdefault(str(ch), set()).add((sid, band))
    chunks = sorted(want)
    log(f"{len(tg)} targets -> {sum(len(v) for v in want.values())} (star, band) units in {len(chunks)} chunks")

    t_all = time.time()
    done = 0
    for k, ch in enumerate(chunks, 1):
        dest = a.cache_dir / ch
        if dest.exists():
            done += 1
            continue
        src = f"{curves_dir}/{ch}"
        t0 = time.time()
        units = want[ch]
        ids = sorted({s for s, _ in units})
        bands = sorted({b for _, b in units})
        for attempt in range(4):
            try:
                with open(src, "rb") as fh:
                    pf = pq.ParquetFile(fh)
                    nbytes = os.fstat(fh.fileno()).st_size
                    tb = pf.read(columns=COLS)
                break
            except OSError as e:
                wait = 15 * 2 ** attempt
                log(f"  {ch}: {type(e).__name__}: {e}; retry in {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError(f"cannot read {src}")
        m = pc.and_(pc.and_(pc.is_in(tb["native_id"], value_set=pa.array(ids)),
                            pc.is_in(tb["band"], value_set=pa.array(bands))),
                    pc.equal(tb["series"], "iv"))
        sub = tb.filter(m)
        # keep exactly the wanted (star, band) pairs
        df = sub.to_pandas()
        keep = [(s, b) in units for s, b in zip(df["native_id"], df["band"])]
        df = df[keep]
        got = set(zip(df["native_id"], df["band"]))
        missing = sorted(units - got)
        tmp = dest.with_name(dest.name + ".part")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, dest)
        rec = {"chunk": ch, "bytes": nbytes, "rows_read": tb.num_rows, "rows_kept": len(df),
               "units_wanted": len(units), "units_found": len(got), "missing": [list(x) for x in missing],
               "seconds": round(time.time() - t0, 2), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(a.manifest, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        done += 1
        log(f"[{k}/{len(chunks)}] {ch}: {nbytes / 1e6:.0f} MB, {tb.num_rows} rows read, {len(df)} kept, "
            f"{len(got)}/{len(units)} units, {time.time() - t0:.1f}s" + (f"  MISSING {missing}" if missing else ""))
        del tb, sub, df
    log(f"done: {done}/{len(chunks)} chunks cached, {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
