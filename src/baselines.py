"""Classical cuPeriod baselines on a real dataset, on the SAME blind grid NPP searches.

    python src/baselines.py asassn|s82|s82_ugr|s82_r|ztf  [--methods GLS,MHAOV,PDM,CE]
Writes results/baselines_<set>.parquet (one row per star x method: best period).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # The standalone legacy benchmark is CPU only.
os.environ.setdefault("NUMBA_NUM_THREADS", "6")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuperiod as cup  # noqa: E402
from cuperiod.core.grid import GridSpec  # noqa: E402
from cuperiod.core.lightcurve import LightCurve, MultiBandLightCurve  # noqa: E402

from npp.data import (load_asassn, load_gaia, load_lsst, load_ogle, load_s82, load_tess,  # noqa: E402
                      load_ztf)

SETS = {
    "asassn": lambda: load_asassn(),
    "s82": lambda: load_s82(("g", "r", "i")),
    "s82_ugr": lambda: load_s82(("u", "g", "r")),
    "s82_r": lambda: load_s82(("r",)),
    "ztf": lambda: load_ztf(),
    "ogle": lambda: load_ogle(),
    "gaia": lambda: load_gaia(),
    "tess": lambda: load_tess(),
    "lsst": lambda: load_lsst(),
    "lsst_forced": lambda: load_lsst(forced_only=True),
}
SETTINGS = {"MHAOV": cup.MHAOVSettings(n_harmonics=3)}


def to_cup(lc):
    bands = {}
    for j in range(lc.lam.size):
        m = lc.band == j
        bands[f"b{j}"] = LightCurve(lc.t[m], lc.y[m], lc.dy[m])
    return bands["b0"] if len(bands) == 1 else MultiBandLightCurve(bands)


def blind_grid(lc, oversample=5.0):
    T = float(np.ptp(lc.t))
    df = 1.0 / (oversample * T)
    f = np.arange(0.5 / T, lc.f_max, df)
    return GridSpec(kind="frequency", values=f, uniform=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--methods", default="GLS,MHAOV,PDM,CE")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--periodic-only", action="store_true")
    args = ap.parse_args()
    lcs, meta = SETS[args.dataset]()
    if args.periodic_only and "set" in meta:
        keep = (meta["set"] == "periodic").values
        lcs = [lc for lc, k in zip(lcs, keep) if k]
        meta = meta[keep].reset_index(drop=True)
    if args.limit:
        lcs, meta = lcs[: args.limit], meta.iloc[: args.limit]
    rows = []
    for i, (lc, (_, m)) in enumerate(zip(lcs, meta.iterrows())):
        data = to_cup(lc)
        grid = blind_grid(lc)
        for meth in args.methods.split(","):
            t0 = time.perf_counter()
            try:
                pg = cup.periodogram(data, meth, backend="cpu", grid=grid, settings=SETTINGS.get(meth))
                p_best = float(pg.best_period())
            except Exception as e:  # noqa: BLE001
                print("ERR", m["id"], meth, repr(e)[:200], flush=True)
                p_best = np.nan
            rows.append({"id": m["id"], "method": meth, "p_best": p_best,
                         "seconds": time.perf_counter() - t0})
        if i % 10 == 0:
            print(f"{i}/{len(lcs)}", flush=True)
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_parquet(f"results/baselines_{args.dataset}.parquet")
    print("BASELINES_DONE", args.dataset, flush=True)


if __name__ == "__main__":
    main()
