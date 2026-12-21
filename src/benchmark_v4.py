"""Paired v3/v4 survey evaluation. Run from the repo root, then run summarize_v4.py."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
import pandas as pd
import torch

from eval_real import SETS, exact, harmonic
from npp.infer import load_model, predict
from npp.refine_gpu import refine_batch
from npp.spectral import prepare
from npp.v4 import predict_v4, update_mode
from sigma_split_test import half

SURVEYS = ("ztf", "asassn", "s82", "ogle", "gaia", "tess", "lsst")


def score(result, period, span):
    def recalled(freqs):
        return bool(np.any((np.abs(freqs - 1 / period) * span < 0.5)
                           | (np.abs(freqs * period - 1) < 0.01))) if period > 0 else False

    modes = result["modes"]
    first = modes[0] if modes else {}
    p = result["best_period"]
    return dict(period=p, error=result["best_period_err"], prob=result["best_prob"],
                detected=result["p_detected"], periodic=result["p_periodic"],
                cls=result["class_top"][0][0], exact=exact(p, period),
                harmonic=harmonic(p, period), recall=recalled(result["freqs"]),
                searched=recalled(result.get("searched_freqs", result["freqs"])),
                raw_period=result.get("raw_period", p), view=result.get("view", "raw"),
                fdot=first.get("fdot", np.nan), modes=json.dumps(modes),
                pairs=json.dumps(result.get("period_pairs", [])),
                secondary=json.dumps(result.get("secondary", [])))


def split_check(df, curves, device, n_boot, include_v41=False, include_v42=False):
    """Same stars, raw observations, seeds and bootstrap weights for all local fitters."""
    indices, halves, f0 = [], [], []
    versions = ["v3", "v4"]
    if include_v41 or include_v42:
        versions.append("v41")
    if include_v42:
        versions.append("v42")
    matches = df[[v + "_exact" for v in versions]].all(axis=1)
    for v in versions:
        df[v + "_split_z"] = np.nan
    for i in np.flatnonzero(matches):
        lc = curves[i]
        parts = [half(lc, j) for j in (0, 1)]
        if any(np.bincount(p.band, minlength=len(lc.lam)).min() < 10 or np.ptp(p.t) <= 0
               for p in parts):
            continue
        halves.extend(parts)
        indices.append(i)
        f0.extend([1 / df.v3_period.iloc[i]] * 2)
    if not halves:
        return
    preps = [prepare(h.t, h.y, h.dy, h.band, h.lam, h.f_max) for h in halves]
    o = refine_batch(preps, np.array(f0), uncert=np.ones(len(halves), bool),
                     n_boot=n_boot, device=device, max_problems=64,
                     max_padded_points=196608 if include_v41 or include_v42 else None)
    sig = np.maximum.reduce([o["sigma_fisher"], o["sigma_boot"], o["sigma_jack"]])
    for name in versions:
        freq, err = o["f"].copy(), sig.copy()
        if name != "v3":
            for i, lc in enumerate(halves):
                m = dict(f=freq[i], n_harm=int(o["n_harm"][i]), sigma_f=err[i])
                update_mode(lc, m, fast=name in ("v41", "v42"), consensus=name == "v42")
                freq[i], err[i] = m["f"], m["sigma_f"]
        df.loc[indices, name + "_split_z"] = ((freq[::2] - freq[1::2])
                                                / np.hypot(err[::2], err[1::2]))


def evaluate(name, models, device, n_boot):
    lcs, meta = SETS[name]()
    if "set" not in meta:
        meta["set"] = "periodic"
    if name.endswith("_shuf"):
        meta["set"] = "shuffled"
    assert not meta.id.duplicated().any()
    # Remove every target field before model access, including on real nulls.
    curves = [replace(lc, periodic=False, cls=-1, f_true=np.nan, linewidth=0.) for lc in lcs]
    times = {}
    for label, fn in (("v3", predict), ("v4", predict_v4)):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rows = fn(models[label], curves, device=device, batch_size=64, n_boot=n_boot)
        if device == "cuda":
            torch.cuda.synchronize()
        times[label] = time.perf_counter() - t0
        records = [score(r, p, np.ptp(lc.t)) for r, p, lc in zip(rows, meta.p_cat, curves, strict=True)]
        frame = pd.DataFrame(records).add_prefix(label + "_")
        assert np.isfinite(frame[label + "_detected"]).all()
        meta = pd.concat([meta.reset_index(drop=True), frame], axis=1)
        print(f"{name} {label} n={len(curves)} correct={frame[label + '_exact'].sum()}"
              f" detected={(frame[label + '_detected'] > .5).sum()} time={times[label]:.2f}s", flush=True)
    split_check(meta, curves, device, n_boot)
    return meta, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--surveys", nargs="+", choices=SURVEYS, default=SURVEYS)
    parser.add_argument("--n-boot", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark_v4"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.n_boot < 2:
        parser.error("split check requires at least 2 bootstrap draws")
    args.out.mkdir(parents=True, exist_ok=True)
    weights = {v: Path(f"models/npp_prod_{v}.pt") for v in ("v3", "v4")}
    models = {v: load_model(path, args.device) for v, path in weights.items()}
    config = dict(device=args.device, n_boot=args.n_boot, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                  weights={k: sha256(p.read_bytes()).hexdigest() for k, p in weights.items()})
    spec = args.out / "config.json"
    if args.resume and spec.exists() and json.loads(spec.read_text()) != config:
        parser.error("checkpoint or runtime mismatch for resume")
    spec.write_text(json.dumps(config, indent=2))
    # Exclude import/JIT startup from inference timings.
    warm = SETS["lsst"]()[0][:4]
    for v, fn in (("v3", predict), ("v4", predict_v4)):
        fn(models[v], warm, device=args.device, n_boot=args.n_boot)
    for survey in args.surveys:
        datasets = [survey] if survey in ("ztf", "gaia") else [survey, survey + "_shuf"]
        for name in datasets:
            dest = args.out / (name + ".parquet")
            if args.resume and dest.exists():
                continue
            frame, times = evaluate(name, models, args.device, args.n_boot)
            for v, seconds in times.items():
                frame[v + "_ms"] = 1000 * seconds / len(frame)
            temp = dest.with_suffix(".tmp")
            frame.to_parquet(temp, index=False)
            temp.replace(dest)


if __name__ == "__main__":
    main()
