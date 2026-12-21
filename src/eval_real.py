"""Run NPP on a real dataset and score it against the catalogue and the classical baselines.

    python src/eval_real.py models/npp_prod_v4.pt gaia [--pipeline v4.3]
"""

from __future__ import annotations

import os as _os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_v, "4")  # keep BLAS from starving concurrent training

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npp import LATEST_PIPELINE  # noqa: E402
from npp.data import (load_asassn, load_gaia, load_lsst, load_ogle, load_s82, load_tess,  # noqa: E402
                      load_ztf)
from npp.infer import load_model, predict  # noqa: E402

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


def _shuffled(loader, seed=1):
    """Permutation nulls: each band's (mag, err) pairs shuffled over its own epochs."""
    lcs, meta = loader()
    rng = np.random.default_rng(seed)
    for lc in lcs:
        for j in range(lc.lam.size):
            idx = np.flatnonzero(lc.band == j)
            perm = rng.permutation(idx)
            lc.y[idx], lc.dy[idx] = lc.y[perm], lc.dy[perm]
        lc.periodic, lc.f_true = False, np.nan
    meta = meta.assign(p_cat=np.nan, type="SHUFFLED")
    return lcs, meta


SETS["asassn_shuf"] = lambda: _shuffled(SETS["asassn"])
SETS["s82_shuf"] = lambda: _shuffled(SETS["s82"])
SETS["ogle_shuf"] = lambda: _shuffled(SETS["ogle"])
SETS["gaia_shuf"] = lambda: _shuffled(SETS["gaia"])
SETS["tess_shuf"] = lambda: _shuffled(SETS["tess"])
SETS["lsst_shuf"] = lambda: _shuffled(SETS["lsst"])
RATIOS = (1.0, 0.5, 2.0, 1 / 3, 3.0, 2 / 3, 1.5)


def exact(p, q, tol=0.01):
    return bool(np.isfinite(p) and np.isfinite(q) and abs(p / q - 1) <= tol)


def harmonic(p, q, tol=0.01):
    return bool(np.isfinite(p) and np.isfinite(q) and any(abs(p / q / r - 1) <= tol for r in RATIOS))


def score(df, col, ref="p_cat", tol=0.01):
    ok = df[ref].notna()
    e = np.array([exact(a, b, tol) for a, b in zip(df.loc[ok, col], df.loc[ok, ref])])
    h = np.array([harmonic(a, b, tol) for a, b in zip(df.loc[ok, col], df.loc[ok, ref])])
    return e.mean(), h.mean(), ok.sum()


def resolve_pipeline(model, requested):
    """Use the latest research pipeline for v4 weights and preserve older checkpoints."""
    if requested != "auto":
        return requested
    members = model if isinstance(model, list) else [model]
    return LATEST_PIPELINE if all(m.sim_version == 4 for m in members) else "v3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("dataset")
    ap.add_argument("--tag")
    ap.add_argument("--pipeline", choices=("auto", "v3", "v4", "v4.1", "v4.2", "v4.3"), default="auto",
                    help=f"auto selects {LATEST_PIPELINE} for v4 weights and v3 for older checkpoints")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--device", default="cuda", help="cpu: every stage on the CPU (numba stage 1)")
    ap.add_argument("--sample", type=int, default=0, help="a random subset of N light curves")
    args = ap.parse_args()
    lcs, meta = SETS[args.dataset]()
    if 0 < args.sample < len(lcs):
        keep = np.sort(np.random.default_rng(0).choice(len(lcs), args.sample, replace=False))
        lcs, meta = [lcs[i] for i in keep], meta.iloc[keep]
    model = load_model(args.ckpt, args.device)
    pipeline = resolve_pipeline(model, args.pipeline)
    v4 = pipeline != "v3"
    if args.tag is None:
        args.tag = pipeline.replace(".", "") if v4 else "v1"
    if v4:
        from npp.v4 import predict_v4, predict_v41, predict_v42, predict_v43
        if args.no_refine:
            ap.error("v4 requires refinement. Use --pipeline v3 --no-refine for a network-only check.")
        infer = {"v4": predict_v4, "v4.1": predict_v41, "v4.2": predict_v42, "v4.3": predict_v43}[pipeline]
        res = infer(model, lcs, device=args.device, n_boot=args.n_boot)
    else:
        res = predict(model, lcs, device=args.device, do_refine=not args.no_refine, n_boot=args.n_boot)
    rows = []
    for r, (_, m) in zip(res, meta.iterrows()):
        row = dict(m)
        row.update(p_npp=r["best_period"], p_npp_err=r["best_period_err"], prob=r["best_prob"],
                   p_periodic=r["p_periodic"], log10_bf=r["log10_bayes_factor"], p_none=r["p_none"],
                   p_base0=r["base0_period"], cls1=r["class_top"][0][0],
                   cls1_p=r["class_top"][0][1],
                   modes=json.dumps([{k: float(v) for k, v in mm.items()} for mm in r["modes"]]))
        if v4:
            row.update(view=r["view"], reference_time=r["reference_time"],
                       p_detected=r["p_detected"], raw_period=r["raw_period"],
                       period_pairs=json.dumps(r["period_pairs"]), secondary=json.dumps(r["secondary"]))
        # is the catalogue period anywhere among the candidates (recall ceiling)?
        if np.isfinite(m.get("p_cat", np.nan)):
            fc = 1.0 / m["p_cat"]
            row["cand_recall"] = bool(np.any(np.abs(r["freqs"] - fc) * r["t_span"] < 0.5)
                                      or np.any(np.abs(r["freqs"] / fc - 1) < 0.01))
            row["p_true_mode"] = float(sum(mm["prob"] for mm in r["modes"]
                                           if exact(mm["period"], m["p_cat"])))
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    out = f"results/npp_{args.tag}_{args.dataset}.parquet"
    df.to_parquet(out)
    # summary
    lines = [f"== {args.dataset} ({len(df)} stars) tag={args.tag}"]
    e, h, n = score(df, "p_npp")
    lines.append(f"NPP            exact1% {e:.3f}  harmonic1% {h:.3f}   (n={n})")
    e, h, n = score(df, "p_base0")
    lines.append(f"top-z peak     exact1% {e:.3f}  harmonic1% {h:.3f}")
    if "cand_recall" in df:
        lines.append(f"candidate recall {df.cand_recall.mean():.3f}")
    bp = f"results/baselines_{args.dataset}.parquet"
    if os.path.exists(bp):
        b = pd.read_parquet(bp).pivot(index="id", columns="method", values="p_best")
        d2 = df.set_index("id").join(b, how="left")
        for meth in b.columns:
            e, h, n = score(d2, meth)
            lines.append(f"{meth:14s} exact1% {e:.3f}  harmonic1% {h:.3f}")
    if "gold" in df and df.gold.any():
        g = df[df.gold]
        e, h, n = score(g, "p_npp")
        lines.append(f"GOLD (reference period independently confirmed, n={n}): NPP exact1% {e:.3f} "
                     f"harmonic1% {h:.3f}")
        if os.path.exists(bp):
            g2 = g.set_index("id").join(b, how="left")
            for meth in b.columns:
                e, h, n = score(g2, meth)
                lines.append(f"   GOLD {meth:8s} exact1% {e:.3f}  harmonic1% {h:.3f}")
    if "set" in df and (df["set"] != "periodic").any():
        per = df["set"] == "periodic"
        for null in sorted(set(df["set"]) - {"periodic"}):
            sub = df[per | (df["set"] == null)]
            lab = (sub["set"] == "periodic").values
            sc = sub.p_periodic.values
            o = np.argsort(sc)
            rk = np.empty(len(sc))
            rk[o] = np.arange(1, len(sc) + 1)
            auc = (rk[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum())
            fpr = (df.loc[df["set"] == null, "p_periodic"] > 0.5).mean()
            lines.append(f"P(periodic): periodic vs {null}: AUC {auc:.3f}; {null} with P>0.5: {fpr:.3f}; "
                         f"periodic with P>0.5: {(df.loc[per, 'p_periodic'] > 0.5).mean():.3f}")
    if "type" in df:
        lines.append("by type (NPP exact / n):")
        for t, g in df.groupby("type"):
            e, h, n = score(g, "p_npp")
            lines.append(f"   {str(t):10s} {e:.2f} / {n}")
    print("\n".join(lines))
    with open(f"results/npp_{args.tag}_{args.dataset}.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
