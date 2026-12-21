"""Report figures from results/*.parquet.

    python src/make_figures.py --tag v1
"""

from __future__ import annotations

import argparse
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

C_NPP = "#d1495b"
C_CL = ["#2a6fdb", "#2e9e5b", "#e09f3e", "#6c757d", "#8e44ad"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_sim(df, out):
    per = df[df.periodic & df.z_true.notna()]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    # accuracy vs detectability
    bins = [0, 2, 4, 6, 8, 12, 20, 40, 1e9]
    centers = np.arange(len(bins) - 1)
    cols = [("ok_npp", "NPP", C_NPP), ("ok_top", "top-z classical", C_CL[3]),
            ("ok_gls_mb", "multiband LS", C_CL[0]), ("ok_mh3", "3-harm LS", C_CL[1]),
            ("ok_aov", "AOV", C_CL[2])]
    lab = [f"{bins[i]:g}-{bins[i + 1]:g}" if bins[i + 1] < 1e8 else f">{bins[i]:g}" for i in range(len(bins) - 1)]
    for c, name, col in cols:
        acc = [per[(per.z_true >= a) & (per.z_true < b)][c].mean() for a, b in zip(bins[:-1], bins[1:])]
        ax[0].plot(centers, acc, "-o", ms=3, color=col, label=name, lw=2 if c == "ok_npp" else 1)
    ax[0].set_xticks(centers, lab, rotation=30)
    ax[0].set_xlabel("detectability: best-channel z-score at the true frequency")
    ax[0].set_ylabel("exact-period accuracy")
    ax[0].legend(fontsize=7)
    ax[0].set_title("simulated test set: accuracy vs S/N", loc="left")
    # per class (detectable)
    det = per[per.z_true > 5]
    cls = sorted(det.cls.unique())
    x = np.arange(len(cls))
    npp = [det[det.cls == c].ok_npp.mean() for c in cls]
    best = [max(det[det.cls == c][k].mean() for k in ("ok_gls_mb", "ok_ls_b1", "ok_mh3", "ok_aov")) for c in cls]
    ax[1].bar(x - 0.2, best, 0.4, color=C_CL[0], label="best classical channel")
    ax[1].bar(x + 0.2, npp, 0.4, color=C_NPP, label="NPP")
    ax[1].set_xticks(x, cls, rotation=60)
    ax[1].set_ylim(0, 1.05)
    ax[1].legend(fontsize=7)
    ax[1].set_title("by class (detectable, z>5)", loc="left")
    # reliability
    corr = np.where(df.periodic & df.hit, df.ok_npp, df.sel_none)
    edges = np.linspace(0, 1, 11)
    xs, ys, lo, hi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (df.p_top > a) & (df.p_top <= b)
        if s.sum() >= 10:
            xs.append(df.p_top[s].mean())
            k = corr[s].sum()
            ys.append(k / s.sum())
            l, h = wilson(k, s.sum())
            lo.append(ys[-1] - l)
            hi.append(h - ys[-1])
    ax[2].plot([0, 1], [0, 1], "k:", lw=1)
    ax[2].errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=C_NPP, ms=4)
    ax[2].set_xlabel("NPP top-mode probability")
    ax[2].set_ylabel("observed frequency correct")
    ax[2].set_title("calibration (simulated test set)", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def fig_sigma(df, out, real=None):
    s = df[df.f_hat.notna() & df.sig_boot.notna()]
    sf = np.sqrt(np.maximum.reduce([s.sig, s.sig_boot, s.sig_jack]) ** 2 + (s.p_qp * s.sig_nn) ** 2)
    z = (s.f_hat - s.f_true) / sf
    z0 = (s.f_hat - s.f_true) / s.sig
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    g = np.linspace(-6, 6, 200)
    ax[0].hist(np.clip(z0, -6, 6), bins=60, density=True, histtype="step", color="#888",
               label=f"Fisher only (median|z| {np.median(np.abs(z0)):.2f})")
    ax[0].hist(np.clip(z, -6, 6), bins=60, density=True, color=C_NPP, alpha=0.55,
               label=f"final rule (median|z| {np.median(np.abs(z)):.2f})")
    ax[0].plot(g, np.exp(-g * g / 2) / np.sqrt(2 * np.pi), "k", lw=1, label="N(0,1): 0.67")
    ax[0].set_xlabel("(f_hat - f_true) / sigma_f   [simulated test set]")
    ax[0].legend(fontsize=7)
    ax[0].set_title("period uncertainty vs truth (simulations)", loc="left")
    if real is not None:
        for (name, d), col in zip(real.items(), C_CL):
            for c, ls, lab in (("z", ":", "Fisher only"), ("zj", "-", "final rule")):
                v = np.sort(np.abs(d[c].values))
                ax[1].plot(v, np.arange(1, v.size + 1) / v.size, ls, color=col, label=f"{name}: {lab}")
        v = np.sort(np.abs(np.random.default_rng(0).normal(size=20000)))
        ax[1].plot(v, np.arange(1, v.size + 1) / v.size, "k", lw=1, label="ideal |N(0,1)|")
        ax[1].set_xlim(0, 6)
        ax[1].set_xlabel("|z| of split-half period difference (real data)")
        ax[1].set_ylabel("CDF")
        ax[1].legend(fontsize=6)
        ax[1].set_title("catalogue-free check on real data", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def fig_roc(sets, out):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cols = [C_NPP, "#6c757d", C_CL[0], "#adb5bd", C_CL[1], C_CL[2], C_CL[4], "#e76f51"]
    for (name, score, label), col in zip(sets, cols):
        o = np.argsort(-score)
        lab = label[o].astype(bool)
        tpr = np.cumsum(lab) / max(lab.sum(), 1)
        fpr = np.cumsum(~lab) / max((~lab).sum(), 1)
        auc = np.trapezoid(tpr, fpr)
        ax.plot(fpr, tpr, color=col, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate")
    ax.legend(fontsize=7)
    ax.set_title("is there a detectable period?", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def fig_real(tables, out):
    """tables: list of (title, DataFrame with ok_* columns, group column)."""
    ncol = min(3, len(tables))
    nrow = (len(tables) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 4.0 * nrow), squeeze=False)
    for ax in axes.flat[len(tables):]:
        ax.set_visible(False)
    for ax, (title, d, grp) in zip(axes.flat, tables):
        methods = [c for c in ("ok_NPP", "ok_GLS", "ok_MHAOV", "ok_PDM", "ok_CE") if c in d]
        groups = ["ALL"] + sorted(d[grp].dropna().unique()) if grp else ["ALL"]
        x = np.arange(len(groups))
        w = 0.8 / len(methods)
        mcol = {"ok_NPP": C_NPP, "ok_GLS": C_CL[0], "ok_MHAOV": C_CL[1], "ok_PDM": C_CL[2], "ok_CE": C_CL[3]}
        for k, m in enumerate(methods):
            col = mcol[m]
            vals = [d[m].mean() if g == "ALL" else d[d[grp] == g][m].mean() for g in groups]
            ax.bar(x + (k - len(methods) / 2 + 0.5) * w, vals, w, color=col, label=m[3:])
        ax.set_xticks(x, [f"{g}\n(n={len(d) if g == 'ALL' else (d[grp] == g).sum()})" for g in groups],
                      rotation=60, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, loc="left")
        ax.set_ylabel("exact period (1%)")
    max(axes.flat, key=lambda a: len(a.get_legend_handles_labels()[0])).legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def load_real(tag, ds):
    p = f"results/npp_{tag}_{ds}.parquet"
    if not os.path.exists(p):
        return None
    d = pd.read_parquet(p)
    b = f"results/baselines_{ds}.parquet"
    if os.path.exists(b):
        d = d.set_index("id").join(pd.read_parquet(b).pivot(index="id", columns="method",
                                                             values="p_best")).reset_index()
    d["NPP"] = d.p_npp
    for m in ("NPP", "GLS", "MHAOV", "PDM", "CE"):
        if m in d:
            d["ok_" + m] = np.abs(d[m] / d.p_cat - 1) < 0.01
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1", help="tag of the real-data results")
    ap.add_argument("--sim-tag", default=None, help="tag of the simulated results (default: --tag)")
    args = ap.parse_args()
    os.makedirs("figures", exist_ok=True)
    sim = f"results/sim_{args.sim_tag or args.tag}.parquet"
    roc = []
    if os.path.exists(sim):
        df = pd.read_parquet(sim)
        fig_sim(df, f"figures/{args.tag}_sim_overview.png")
        real_sig = {}
        for ds in ("s82", "asassn", "ztf", "ogle", "gaia"):
            p = f"results/npp_{args.tag}_{ds}_sigma_split.parquet"
            if os.path.exists(p):
                real_sig[ds] = pd.read_parquet(p)
        fig_sigma(df, f"figures/{args.tag}_sigma.png", real_sig or None)
    tables = []
    for ds, title, grp, sub in (("ztf", "ZTF g/r/i (Chen+2020 periods)", "type", "periodic"),
                                ("ogle", "OGLE V/I (OGLE periods)", "type", None),
                                ("gaia", "Gaia G/BP/RP (Gaia SOS periods)", "type", "periodic"),
                                ("asassn", "ASAS-SN g (VSX periods)", "broad", None),
                                ("s82", "Stripe 82 RR Lyrae (g,r,i)", "type", None)):
        d = load_real(args.tag, ds)
        if d is None:
            continue
        if sub:
            d = d[d.set == sub]
        tables.append((title, d, grp))
    # periodicity: NPP's detection statistic 1 - P(NONE) vs the Lomb-Scargle false-alarm probability
    for ds, nulls in (("ztf", "QSO+const"), ("gaia", "AGN+const")):
        d = load_real(args.tag, ds)
        if d is None:
            continue
        roc.append((f"NPP 1-P(NONE): {ds.upper()} periodic vs {nulls}", 1 - d.p_none.values,
                    (d.set == "periodic").values))
        fp = f"results/fap_{ds}.parquet"
        if os.path.exists(fp):
            zf = d.merge(pd.read_parquet(fp), on="id")
            roc.append((f"LS false-alarm prob.: {ds.upper()}", -np.log10(np.clip(zf.fap.values, 1e-300, 1)),
                        (zf.set == "periodic").values))
    for base in ("asassn", "s82", "ogle", "gaia"):
        nul = f"results/npp_{args.tag}_{base}_shuf.parquet"
        pos = f"results/npp_{args.tag}_{base}.parquet"
        if os.path.exists(nul) and os.path.exists(pos):
            n, p = pd.read_parquet(nul), pd.read_parquet(pos)
            if "set" in p:
                p = p[p.set == "periodic"]
            roc.append((f"NPP 1-P(NONE): {base} vs shuffled", np.r_[1 - p.p_none, 1 - n.p_none],
                        np.r_[np.ones(len(p)), np.zeros(len(n))]))
    if tables:
        fig_real(tables, f"figures/{args.tag}_real.png")
    if roc:
        fig_roc(roc, f"figures/{args.tag}_roc.png")
    print("figures written")


if __name__ == "__main__":
    main()
