"""Build the real TESS validation set: bright VSX variables with reliable periods, 1-3 sectors of
MAST light curves each, binned to 30 minutes (the simulator's TESS cadence) and turned into
magnitudes.

Targets come from varchive's VSX spine (read-only); nothing is written into varchive. Light curves
come from MAST through lightkurve, preferring SPOC 2-min PDCSAP, then TESS-SPOC FFI PDCSAP, then
QLP SAP flux (QLP's KSPSAP detrending would suppress periods longer than about a day). Needs the
`data` extra (lightkurve):

    python -I tess_build.py <varchive_staging_dir> <out_dir>      # out_dir = data/tess

Re-runnable: finished targets are kept in <out_dir>/parts/ and skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

SEED = 20261026
MAG = (8.5, 12.0)                 # V or G at maximum: QLP/TESS-SPOC coverage, unsaturated
MAX_SECTORS = 3                   # as in the simulator (1-3 sectors)
BIN_DAYS = 30.0 / 1440.0
AUTHORS = ("SPOC", "TESS-SPOC", "QLP")
FLUX = {"SPOC": "pdcsap_flux", "TESS-SPOC": "pdcsap_flux", "QLP": "sap_flux"}
# class label -> (VSX types, period range in days, count). Periods stay below half a sector
# baseline except for the semiregular group, kept as a deliberate beyond-baseline check.
GROUPS = {
    "EW": (("EW",), (0.2, 1.0), 40),
    "EA": (("EA",), (0.5, 13.0), 40),
    "EB": (("EB",), (0.3, 13.0), 40),
    "ELL": (("ELL",), (0.3, 13.0), 40),
    "RRAB": (("RRAB",), (0.4, 0.95), 40),
    "RRC": (("RRC",), (0.2, 0.45), 40),
    "HADS": (("HADS",), (0.05, 0.25), 40),
    "DSCT": (("DSCT",), (0.05, 0.25), 40),
    "DCEP": (("DCEP", "DCEPS"), (1.0, 13.0), 40),
    "T2CEP": (("CWB", "CWA"), (0.8, 13.0), 30),
    "ROT": (("ROT",), (0.5, 13.0), 40),
    "SR": (("SR", "SRB"), (20.0, 300.0), 30),
}


def select(staging: Path, rng) -> pd.DataFrame:
    cols = ["vsx_oid", "name", "vsx_ra", "vsx_dec", "vsx_type", "vsx_period", "vsx_period_uncertain_flag",
            "vsx_period_limit", "mag_max", "passband_max", "has_lightcurve_asassn"]
    d = pq.read_table(staging / "spine" / "spine.parquet", columns=cols).to_pandas()
    d = d[d.passband_max.isin(["V", "G"]) & d.mag_max.between(*MAG) & d.vsx_period.notna()
          & d.vsx_period_uncertain_flag.isna() & d.vsx_period_limit.isna()]
    out = []
    for label, (types, (p0, p1), n) in GROUPS.items():
        g = d[d.vsx_type.isin(types) & d.vsx_period.between(p0, p1)]
        # periods ASAS-SN has also measured first, then the rest
        g = g.assign(_r=rng.random(len(g)) - g.has_lightcurve_asassn.fillna(False).astype(float))
        # oversample: some targets have no TESS light curve
        out.append(g.sort_values("_r").head(int(1.6 * n)).assign(class_label=label, want=n))
    return pd.concat(out).drop(columns="_r").reset_index(drop=True)


def fetch(row, cache: Path):
    """Search MAST around the target and return the long-format rows (one band) or a reason."""
    import astropy.units as u
    import lightkurve as lk
    from astropy.coordinates import SkyCoord

    pos = SkyCoord(row.vsx_ra * u.deg, row.vsx_dec * u.deg)
    sr = lk.search_lightcurve(pos, radius=15 * u.arcsec, mission="TESS")
    if len(sr) == 0:
        return None, "no TESS light curve"
    tab = sr.table.to_pandas()
    tab["i"] = np.arange(len(tab))
    for author in AUTHORS:
        a = tab[tab.author == author]
        if a.empty:
            continue
        if author == "SPOC":
            a = a[np.isclose(a.exptime.astype(float), 120.0)]
        if a.empty:
            continue
        # the target itself: the closest object, then sectors in order
        a = a[a.distance == a.distance.min()].sort_values("mission")
        a = a.drop_duplicates("mission").head(MAX_SECTORS)
        ts, ms, es, secs = [], [], [], []
        for i in a.i:
            lc = sr[int(i)].download(download_dir=str(cache), flux_column=FLUX[author], quality_bitmask="default")
            if lc is None:
                continue
            lc = lc.remove_nans()
            lc = lc[np.isfinite(lc.flux_err.value) & (lc.flux.value > 0)]
            if len(lc) < 200:
                continue
            lc = lc.normalize().bin(time_bin_size=BIN_DAYS * u.day).remove_nans()
            # binned columns come back as masked arrays
            f = np.ma.filled(np.ma.asarray(lc.flux.value, dtype=float), np.nan)
            fe = np.ma.filled(np.ma.asarray(lc.flux_err.value, dtype=float), np.nan)
            tt = np.ma.filled(np.ma.asarray(lc.time.value, dtype=float), np.nan)
            ok = np.isfinite(f) & np.isfinite(fe) & np.isfinite(tt) & (f > 0) & (fe > 0)
            if ok.sum() < 200:
                continue
            ts.append(tt[ok] + 2457000.0 - 2400000.5)  # BTJD -> MJD (TDB)
            ms.append(-2.5 * np.log10(f[ok]))
            es.append(1.0857362 * fe[ok] / f[ok])
            secs.append(str(sr.table["mission"][int(i)]).replace("TESS Sector ", ""))
        if ts:
            return {"time": np.concatenate(ts), "mag": np.concatenate(ms), "mag_err": np.concatenate(es),
                    "author": author, "sectors": ",".join(secs), "sep_arcsec": float(a.distance.min())}, "ok"
    return None, "no usable SPOC/TESS-SPOC/QLP light curve"


def run(row, cache):
    t0 = time.time()
    try:
        res, why = fetch(row, cache)
    except Exception as e:  # MAST hiccups: record and move on
        res, why = None, f"error: {type(e).__name__}: {str(e)[:200]}"
    return row, res, why, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("staging", type=Path, help="<varchive>/staging (read-only)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    (a.out / "parts").mkdir(parents=True, exist_ok=True)
    cache = a.out / "cache"
    tpath = a.out / "targets.csv"
    if tpath.exists():
        targets = pd.read_csv(tpath)
    else:
        targets = select(a.staging, rng)
        targets.to_csv(tpath, index=False)
    print(f"{len(targets)} candidate targets", flush=True)
    log = open(a.out / "build.log", "a", encoding="utf-8")
    got = {lab: sum(1 for _ in (a.out / "parts").glob(f"{lab}__*.parquet")) for lab in GROUPS}
    todo = []
    for row in targets.itertuples():
        part = a.out / "parts" / f"{row.class_label}__{row.vsx_oid}.parquet"
        done = part.exists() or (a.out / "parts" / f"{row.class_label}__{row.vsx_oid}.skip").exists()
        if not done:
            todo.append(SimpleNamespace(**row._asdict()))  # picklable for the process pool

    in_flight = {lab: 0 for lab in GROUPS}

    def submit_next(ex, futs):
        # in target order, and only while a class still needs light curves (counting those
        # in flight), so the pool stays full without overshooting a class
        while todo and len(futs) < a.workers:
            for k, r in enumerate(todo):
                if got[r.class_label] + in_flight[r.class_label] < r.want:
                    todo.pop(k)
                    in_flight[r.class_label] += 1
                    futs.add(ex.submit(run, r, cache))
                    break
            else:
                return

    # processes, not threads: FITS reading and binning hold the GIL
    with ProcessPoolExecutor(a.workers) as ex:
        futs = set()
        submit_next(ex, futs)
        while futs:
            done, futs = wait(futs, return_when=FIRST_COMPLETED)
            for f in done:
                row, res, why, dt = f.result()
                in_flight[row.class_label] -= 1
                base = a.out / "parts" / f"{row.class_label}__{row.vsx_oid}"
                if res is not None and got[row.class_label] < row.want:
                    pd.DataFrame([{
                        "source_id": f"VSX{row.vsx_oid}", "band": "T", "time": res["time"], "mag": res["mag"],
                        "mag_err": res["mag_err"], "set": "periodic", "period": row.vsx_period,
                        "class_label": row.class_label, "vsx_type": row.vsx_type, "name": row.name,
                        "gold": True, "field": res["sectors"], "author": res["author"],
                        "sep_arcsec": res["sep_arcsec"], "mag_max": row.mag_max}]).to_parquet(f"{base}.parquet")
                    got[row.class_label] += 1
                elif res is None:
                    Path(f"{base}.skip").write_text(why)
                log.write(json.dumps({"vsx_oid": int(row.vsx_oid), "class": row.class_label, "why": why,
                                      "s": round(dt, 1)}) + "\n")
                log.flush()
            print(" ".join(f"{k}:{v}" for k, v in got.items()), flush=True)
            submit_next(ex, futs)
    parts = sorted((a.out / "parts").glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(a.out / "tess_validation.parquet", index=False)
    summary = {"built": time.strftime("%Y-%m-%d"), "n": len(df),
               "per_class": df.class_label.value_counts().to_dict(),
               "authors": df.author.value_counts().to_dict(),
               "n_points_median": float(np.median([len(t) for t in df.time]))}
    (a.out / "tess_validation_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
