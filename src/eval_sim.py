"""Held-out simulation evaluation: accuracy vs classical channels, calibration, sigma coverage,
P(periodic) ROC per null class.

    python src/eval_sim.py runs/v1/ckpt.pt --tag v1 --batches 64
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
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npp.infer import _ensemble_outputs, load_model  # noqa: E402
from npp.refine_gpu import refine_batch  # noqa: E402
from npp.pipeline import K_MAX, from_sim, make_batch, prepare_lc  # noqa: E402
from npp.sim import CLASSES, N_PERIODIC_CLASSES, simulate  # noqa: E402

COHERENT = {"RRAB", "RRC", "RRD", "CEP", "DSCT", "GDOR", "EW", "EA", "EB", "ELL", "GENERIC"}
QP_IDS = [CLASSES.index(c) for c in ("SR", "ROT", "MIRA", "RVTAU")]


@torch.no_grad()
def run(model, n_batches, seed, bs=128, refine_top=True):
    rng = np.random.default_rng(seed)
    rows = []
    for bi in range(n_batches):
        sims = [simulate(rng) for _ in range(bs)]
        lcs = [from_sim(s) for s in sims]
        prepared = [prepare_lc(lc) for lc in lcs]
        models = list(model) if isinstance(model, (list, tuple)) else [model]
        batch, info = make_batch(lcs, "cuda", prepared=prepared,
                                 pairs=any(m.use_pair for m in models))
        prob, pper, cls, dmu, dls, agree = _ensemble_outputs(models, batch)
        todo = []
        sb, fr, T, tol = info["sb"], info["freqs"], info["t_span"], info["tol"]
        top_idx = info["top_idx"]
        stats = info["stats"]
        out_host = None
        for i, (s, lc) in enumerate(zip(sims, lcs)):
            j = int(np.argmax(prob[i]))
            sel_none = j == K_MAX
            f_sel = np.nan if sel_none else fr[i, j]
            ft = lc.f_true
            r = {"cls": CLASSES[s.cls], "cadence": s.cadence, "periodic": s.periodic,
                 "n": lc.t.size, "nb": lc.lam.size, "T": T[i], "f_true": ft, "tol": tol[i],
                 "hit": bool(info["hit"][i]), "p_per": float(pper[i]), "p_top": float(prob[i, j]),
                 "sel_none": sel_none, "p_none": float(prob[i, K_MAX]),
                 "cls_pred": CLASSES[int(np.argmax(cls[i]))], "agree": float(agree[i]),
                 "ok_npp": bool(np.isfinite(f_sel) and abs(f_sel - ft) < tol[i]),
                 "ok_top": bool(abs(fr[i, 0] - ft) < tol[i])}
            # classical channel tops (single highest local max of each channel)
            for c, name in enumerate(("gls_mb", "ls_b1", "mh3", "aov")):
                k = top_idx[i, c, 0]
                f = sb.f0[i] + k * sb.df[i]
                r["ok_" + name] = bool(k >= 0 and abs(f - ft) < max(tol[i], sb.df[i]))
            # probability mass given to the true candidate (for calibration of the truth)
            if info["hit"][i]:
                jt = int(batch["target"][i])
                r["p_truth"] = float(prob[i, jt])
            else:
                r["p_truth"] = 0.0
            # detectability: z-score of the best channel at the true frequency
            if s.periodic:
                if out_host is None:
                    out_host = sb.out.get()
                k = int(round((ft - sb.f0[i]) / sb.df[i]))
                seg = out_host[sb.out_off[i] : sb.out_off[i + 1]]
                k0, k1 = max(k - 2, 0), min(k + 3, seg.shape[0])
                if k1 > k0:
                    z = (seg[k0:k1, :4].max(0) - stats[i, :4, 0]) / (stats[i, :4, 1] + 1e-9)
                    r["z_true"] = float(z.max())
            if refine_top and s.periodic and r["ok_npp"]:
                r.update(f_nn=f_sel + dmu[i, j] / T[i], sig_nn=float(np.exp(dls[i, j]) / T[i]),
                         p_qp=float(cls[i, QP_IDS].sum()))
                todo.append((len(rows), i))
            rows.append(r)
        if todo:  # batched GPU stage 4 (bootstrap + jackknife on every other batch)
            res = refine_batch([prepared[i][0] for _, i in todo],
                               np.array([rows[q]["f_nn"] for q, _ in todo]),
                               uncert=np.full(len(todo), bi % 2 == 0), n_boot=30, seed=bi)
            for k, (q, _) in enumerate(todo):
                rows[q].update(f_hat=res["f"][k], sig=res["sigma_fisher"][k], h=res["n_harm"][k],
                               chi2r=res["chi2_red"][k], sig_boot=res["sigma_boot"][k],
                               sig_jack=res["sigma_jack"][k])
        print(f"batch {bi + 1}/{n_batches}", flush=True)
    return pd.DataFrame(rows)


def _auc(score, label):
    order = np.argsort(score)
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def summarize(df):
    L = []
    per = df[df.periodic]
    ok_cols = ["ok_npp", "ok_top", "ok_gls_mb", "ok_ls_b1", "ok_mh3", "ok_aov"]
    L.append(f"periodic N={len(per)}  candidate recall {per.hit.mean():.3f}")
    L.append("accuracy (exact period within tolerance), all periodic:")
    L.append("   " + "  ".join(f"{c[3:]}={per[c].mean():.3f}" for c in ok_cols))
    det = per[per.z_true > 5] if "z_true" in per else per
    L.append(f"detectable subset (z_true>5, N={len(det)}):")
    L.append("   " + "  ".join(f"{c[3:]}={det[c].mean():.3f}" for c in ok_cols))
    L.append("by class (detectable subset):  npp | best-classical-channel | top-z")
    for c, g in det.groupby("cls"):
        best = max(g[x].mean() for x in ok_cols[2:])
        L.append(f"   {c:8s} n={len(g):4d}  npp {g.ok_npp.mean():.2f} | {best:.2f} | {g.ok_top.mean():.2f}")
    L.append("by cadence (detectable subset):")
    for c, g in det.groupby("cadence"):
        best = max(g[x].mean() for x in ok_cols[2:])
        L.append(f"   {c:8s} n={len(g):4d}  npp {g.ok_npp.mean():.2f} | {best:.2f} | {g.ok_top.mean():.2f}")
    L.append("by number of bands (detectable):")
    for c, g in det.groupby("nb"):
        L.append(f"   {c} bands n={len(g):4d}  npp {g.ok_npp.mean():.2f}  gls_mb {g.ok_gls_mb.mean():.2f}  mh3 {g.ok_mh3.mean():.2f}")
    # calibration of the top probability (periodic + aperiodic; correct = right candidate or NONE)
    # the model's own semantics: the matching candidate when the truth is among the
    # candidates, NONE otherwise (aperiodic, or a period no candidate reaches)
    corr = np.where(df.periodic & df.hit, df.ok_npp, df.sel_none)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    rel = []
    for a, b in zip(bins[:-1], bins[1:]):
        s = (df.p_top > a) & (df.p_top <= b)
        if s.any():
            ece += s.mean() * abs(corr[s].mean() - df.p_top[s].mean())
            rel.append((round((a + b) / 2, 2), round(float(df.p_top[s].mean()), 3),
                        round(float(corr[s].mean()), 3), int(s.sum())))
    L.append(f"top-probability ECE = {ece:.4f}")
    # log-loss of the model's own target: the true candidate if it is a candidate, else NONE
    pt = np.where(df.periodic & df.hit, df.p_truth, df.p_none).astype(float)
    L.append(f"selection NLL = {np.mean(-np.log(np.clip(pt, 1e-6, 1))):.4f}  "
             f"(Brier-style mean (1-p_target)^2 = {np.mean((1 - pt) ** 2):.4f})")
    L.append("   reliability (bin, mean conf, accuracy, n): " + json.dumps(rel))
    auc = _auc(df.p_per.values, df.periodic.values)
    L.append(f"P(periodic) AUC all = {auc:.4f}")
    detp = df[(~df.periodic) | (df.z_true > 5)]
    L.append(f"P(periodic) AUC detectable-periodic vs aperiodic = {_auc(detp.p_per.values, detp.periodic.values):.4f}")
    L.append("false-positive rate at P>0.5 per aperiodic class:")
    for c, g in df[~df.periodic].groupby("cls"):
        L.append(f"   {c:10s} n={len(g):4d}  FPR {np.mean(g.p_per > 0.5):.3f}  mean P {g.p_per.mean():.3f}")
    # sigma coverage
    if "f_hat" in df:
        s = df[df.f_hat.notna()]
        coh = s[s.cls.isin(COHERENT)]
        for name, g in (("coherent", coh), ("quasi-periodic", s[~s.cls.isin(COHERENT)])):
            if len(g) == 0:
                continue
            z = (g.f_hat - g.f_true) / g.sig
            znn = (g.f_nn - g.f_true) / g.sig_nn
            L.append(f"sigma coverage [{name}] N={len(g)}: refine |z|<1 {np.mean(np.abs(z) < 1):.3f} "
                     f"|z|<2 {np.mean(np.abs(z) < 2):.3f} median|z| {np.median(np.abs(z)):.2f} (0.67 ideal); "
                     f"NN |z|<1 {np.mean(np.abs(znn) < 1):.3f} |z|<2 {np.mean(np.abs(znn) < 2):.3f}")
            gb = g[g.sig_boot.notna()]
            if len(gb):
                zb = (gb.f_hat - gb.f_true) / np.maximum(gb.sig, gb.sig_boot)
                sc = np.sqrt(np.maximum(gb.sig, gb.sig_boot) ** 2 + (gb.p_qp * gb.sig_nn) ** 2)
                zc = (gb.f_hat - gb.f_true) / sc
                sf = np.sqrt(np.maximum.reduce([gb.sig, gb.sig_boot, gb.sig_jack]) ** 2
                             + (gb.p_qp * gb.sig_nn) ** 2)
                zf = (gb.f_hat - gb.f_true) / sf
                L.append(f"   FINAL rule max(Fisher,boot,jack) (+) P_QP*NN: |z|<1 {np.mean(np.abs(zf) < 1):.3f} "
                         f"|z|<2 {np.mean(np.abs(zf) < 2):.3f} |z|<3 {np.mean(np.abs(zf) < 3):.3f} "
                         f"median|z| {np.median(np.abs(zf)):.2f}")
                L.append(f"   [N={len(gb)}] Fisher+boot |z|<1 {np.mean(np.abs(zb) < 1):.3f} |z|<2 "
                         f"{np.mean(np.abs(zb) < 2):.3f} median|z| {np.median(np.abs(zb)):.2f};  "
                         f"combined(boot, P_QP*NN) |z|<1 {np.mean(np.abs(zc) < 1):.3f} |z|<2 "
                         f"{np.mean(np.abs(zc) < 2):.3f} median|z| {np.median(np.abs(zc)):.2f}")
            L.append(f"   median |rel err| refine {np.median(np.abs(g.f_hat / g.f_true - 1)):.2e}  "
                     f"NN {np.median(np.abs(g.f_nn / g.f_true - 1)):.2e}  "
                     f"median sigma_f*T refine {np.median(g.sig * g['T']):.3g}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--no-refine", action="store_true")
    args = ap.parse_args()
    model = load_model(args.ckpt)
    df = run(model, args.batches, args.seed, refine_top=not args.no_refine)
    os.makedirs("results", exist_ok=True)
    df.to_parquet(f"results/sim_{args.tag}.parquet")
    txt = summarize(df)
    print(txt)
    open(f"results/sim_{args.tag}.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
