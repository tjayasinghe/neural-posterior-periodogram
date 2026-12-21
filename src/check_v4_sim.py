"""Test full-pipeline detection calibration and additional signals on fresh v4 simulations."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

os.environ["NPP_SIM_VERSION"] = "4"
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np

from npp.infer import load_model, predict
from npp.pipeline import from_sim
from npp.sim import CLASSES, SIM_VERSION, simulate
from npp.v4 import predict_v4


def detection_scores(simulations, rows):
    # P(detected) targets the event that the selected view contains a matching candidate.
    targets, predicted, exact, hits = [], [], [], []
    for s, r in zip(simulations, rows, strict=True):
        tol = max(.5 / r["t_span"], s.meta.get("linewidth", 0))
        targets.append(s.periodic and np.any(np.abs(r["freqs"] - s.f_true) < tol))
        predicted.append(r["p_detected"])
        if s.periodic:
            match = abs(1 / r["best_period"] - s.f_true) < tol
            exact.append(match)
            hits.append(match and r["p_detected"] > .5)
    prob, y = np.asarray(predicted), np.asarray(targets, float)
    idx = np.clip((prob * 10).astype(int), 0, 9)
    ece = np.abs(np.bincount(idx, weights=prob - y)).sum() / len(prob)
    return (f"{sum(exact)}/{len(exact)} within tolerance, {sum(hits)} also detected, "
            f"detection Brier {np.mean((prob - y)**2):.4f}, ECE {ece:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--count", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=74193)
    args = ap.parse_args()
    assert SIM_VERSION == 4
    rng = np.random.default_rng(args.seed)
    sims = [simulate(rng) for _ in range(args.count)]
    curves = [replace(from_sim(s), periodic=False, f_true=np.nan, linewidth=0., cls=-1) for s in sims]
    models = {v: load_model(f"models/npp_prod_{v}.pt", args.device) for v in ("v3", "v4")}
    lines = [f"Simulator 4, n={args.count}, seed={args.seed}, device={args.device}, n_boot=0"]
    for v, fn in (("v3", predict), ("v4", predict_v4)):
        rows = fn(models[v], curves, device=args.device, n_boot=0)
        lines.append(v + " " + detection_scores(sims, rows))
    # Enrich for multi-mode pulsators. Count secondary recovery after a correct
    # detected primary, excluding injected frequencies above the search limit.
    targeted = [simulate(rng, periodic=True, cls=kind, f_max_choices=(50.,))
                for kind in ("RRD", "DSCT", "GDOR") for _ in range(128)]
    curves = [replace(from_sim(s), periodic=False, f_true=np.nan, linewidth=0., cls=-1)
              for s in targeted]
    rows = predict_v4(models["v4"], curves, device=args.device, n_boot=0)
    for kind in ("RRD", "DSCT", "GDOR"):
        eligible = recovered = reported = 0
        for s, r in zip(targeted, rows, strict=True):
            if CLASSES[s.cls] != kind or r["p_detected"] <= .5:
                continue
            tol = .5 / r["t_span"]
            if abs(1 / r["best_period"] - s.f_true) >= tol:
                continue
            truth = [f for f in s.meta["secondary"] if f <= s.meta["f_max"]]
            if not truth:
                continue
            eligible += 1
            reported += bool(r["secondary"])
            recovered += any(abs(m["f"] - f) < tol for m in r["secondary"] for f in truth)
        lines.append(f"{kind} eligible={eligible}, reported={reported}, matched={recovered}")
    print("\n".join(lines))
    Path("results/check_v4_sim.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
