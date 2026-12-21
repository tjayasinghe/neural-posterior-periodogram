"""Matched GPU timing and period recovery for NPP v4.2 and four cuPeriod searches.

The runtime includes method-specific input preparation, grid construction and
top period extraction. Use --resume only for an interrupted run on the same data.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import cupy as cp
import cuperiod as cup
from cuperiod.core.grid import GridSpec

from baselines import to_cup
from benchmark_v4 import SURVEYS, SETS, load_model
from npp.v4 import predict_v42

METHODS = ("NPP", "GLS", "MHAOV", "PDM", "CE")
BACKENDS = dict(GLS="cufinufft", MHAOV="cupy", PDM="cupy", CE="cupy")
SETTINGS = dict(GLS=cup.GLSSettings(), MHAOV=cup.MHAOVSettings(n_harmonics=3),
                PDM=cup.PDMSettings(), CE=cup.CESettings())
WEIGHTS = Path("models/npp_prod_v4.pt")
OUT = Path("runs/classical_v42")


def grid_params(lc):
    # Same native grid as npp.spectral.prepare, including the endpoint.
    span = float(np.ptp(lc.t))
    start, step = 0.5 / span, 1.0 / (5.0 * span)
    return start, step, int(np.ceil((lc.f_max - start) / step)) + 1


def trial_grid(lc):
    start, step, count = grid_params(lc)
    return GridSpec(kind="frequency", values=start + step * np.arange(count), uniform=True)


def inputs(survey):
    curves, meta = SETS[survey]()
    ids = np.flatnonzero(meta.p_cat.notna())
    df = meta.iloc[ids][["id", "type", "n_det", "p_cat"]].reset_index(drop=True).copy()
    blind = [replace(curves[i], periodic=False, cls=-1, f_true=np.nan, linewidth=0.) for i in ids]
    df["n_freq"] = [grid_params(c)[2] for c in blind]
    df["f_max"] = [c.f_max for c in blind]
    if not df.id.is_unique or not df.p_cat.gt(0).all() or not np.isfinite(df.p_cat).all():
        raise ValueError(f"Invalid source metadata for {survey}")
    return blind, df


def now():
    cp.cuda.runtime.deviceSynchronize()
    return perf_counter()


def npp(model, curves):
    start = now()
    pred = predict_v42(model, curves, device="cuda", batch_size=64, n_boot=30)
    best = np.asarray([r["best_period"] for r in pred])
    elapsed = now() - start
    if len(pred) != len(curves) or not (np.isfinite(best) & (best > 0)).all():
        raise ValueError("Invalid v4.2 predictions")
    return best, elapsed


def classical(lc, method):
    start = now()
    try:
        data, grid = to_cup(lc), trial_grid(lc)
        pg = cup.periodogram(data, method, backend=BACKENDS[method], grid=grid, settings=SETTINGS[method])
        period = float(pg.best_period())
        if pg.backend != BACKENDS[method]:
            raise RuntimeError(f"Unexpected backend {pg.backend} for {method}")
        if not np.isfinite(period) or period <= 0:
            return np.nan, now() - start, "No finite peak"
    except cup.InsufficientDataError as e:
        return np.nan, now() - start, str(e)
    return period, now() - start, ""


def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def benchmark(survey, model, out, resume):
    curves, base = inputs(survey)
    dest = out / f"{survey}.parquet"
    if resume and dest.exists():
        frame = pd.read_parquet(dest)
        if not frame[base.columns].equals(base):
            raise ValueError(f"Different survey inputs for {survey}")
    else:
        frame = base.copy()
        for method in METHODS:
            frame[method] = np.nan
            frame[method + "_s"] = np.nan
            frame[method + "_reason"] = ""
    if frame.NPP_s.isna().any():
        best, elapsed = npp(model, curves)
        frame["NPP"] = best
        frame["NPP_s"] = elapsed / len(curves)  # uniform allocation of the measured batch total
        print(survey, len(curves), "NPP", round(elapsed, 3), "s", flush=True)
        save(frame, dest)
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    # Rotate the first classical method per star. No calls overlap.
    times = [m + "_s" for m in BACKENDS]
    todo = np.flatnonzero(frame[times].isna().any(axis=1))
    methods = list(BACKENDS)
    start = perf_counter()
    for count, i in enumerate(todo, 1):
        shift = i % len(methods)
        for method in methods[shift:] + methods[:shift]:
            if pd.notna(frame.at[i, method + "_s"]):
                continue
            p, seconds, reason = classical(curves[i], method)
            frame.at[i, method] = p
            frame.at[i, method + "_s"] = seconds
            frame.at[i, method + "_reason"] = reason
        if count % 25 == 0 or count == len(todo):
            save(frame, dest)
            if count % 100 == 0 or count == len(todo) or count == 25:
                print(survey, count, "/", len(todo), f"{perf_counter()-start:.1f}s",
                      frame[times].sum().round(2).to_dict(), flush=True)


def configuration():
    config = dict(gpu=torch.cuda.get_device_name(), runtime=cp.cuda.runtime.runtimeGetVersion(),
                  driver=cp.cuda.runtime.driverGetVersion(), torch=str(torch.__version__),
                  cupy=cp.__version__, cuperiod=version("cuperiod"), cufinufft=version("cufinufft"),
                  numpy=np.__version__, weights=sha256(WEIGHTS.read_bytes()).hexdigest(),
                  settings={m: s.model_dump(mode="json") for m, s in SETTINGS.items()},
                  backends=BACKENDS, n_boot=30, batch_size=64,
                  threads={v: os.getenv(v) for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS",
                                                      "OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS")})
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--surveys", nargs="+", choices=SURVEYS,
                        default=["lsst", "tess", "s82", "asassn", "gaia", "ztf", "ogle"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    config = configuration()
    spec = args.out / "config.json"
    if args.resume and (not spec.exists() or json.loads(spec.read_text()) != config):
        parser.error("Resume requires a matching saved configuration")
    spec.write_text(json.dumps(config, indent=2) + "\n")
    model = load_model(WEIGHTS, "cuda")
    # Exercise single- and multi-band kernels before timing.
    for survey in ("asassn", "s82"):
        warm, _ = inputs(survey)
        npp(model, warm[:4])
        for method in BACKENDS:
            for lc in warm[:2]:
                classical(lc, method)
        print("Warmed", survey, flush=True)
    for survey in args.surveys:
        benchmark(survey, model, args.out, args.resume)


if __name__ == "__main__":
    main()
