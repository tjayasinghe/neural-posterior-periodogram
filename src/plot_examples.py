"""Figure: classical channels vs the NPP posterior periodogram, with the fold at the answer.

    python src/plot_examples.py runs/v1/ckpt.pt asassn id1,id2,...  --out figures/x.png
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_real import SETS  # noqa: E402
from npp.infer import load_model, posterior_density, predict  # noqa: E402
from npp.pipeline import prepare_lc  # noqa: E402
from npp.spectral import compute_channels  # noqa: E402

BAND_COLORS = ["#2a6fdb", "#2e9e5b", "#d1495b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("dataset")
    ap.add_argument("ids")
    ap.add_argument("--out", default="figures/examples.png")
    args = ap.parse_args()
    lcs, meta = SETS[args.dataset]()
    ids = [x.strip() for x in args.ids.split(",")]
    sel = [i for i, v in enumerate(meta["id"].astype(str)) if v in ids]
    lcs = [lcs[i] for i in sel]
    meta = meta.iloc[sel].reset_index(drop=True)
    model = load_model(args.ckpt)
    res = predict(model, lcs)
    n = len(lcs)
    fig, axes = plt.subplots(n, 3, figsize=(17, 3.1 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [2.2, 2.2, 1.3]})
    for r, (lc, rr) in enumerate(zip(lcs, res)):
        m = meta.iloc[r]
        p, _ = prepare_lc(lc)
        sb = compute_channels([p])
        ch = sb.channels(0).get()
        f = sb.f0[0] + np.arange(sb.nf[0]) * sb.df[0]
        ax = axes[r, 0]
        ax.plot(f, ch[:, 0], lw=0.5, color="#888", label="multiband LS (offsets)")
        ax.plot(f, ch[:, 2], lw=0.5, color="#2a6fdb", alpha=0.7, label="3-harmonic LS")
        ax.plot(f, np.log1p(ch[:, 3]) / np.log1p(ch[:, 3]).max(), lw=0.5, color="#e09f3e",
                alpha=0.7, label="AOV (scaled)")
        has_p = np.isfinite(m.p_cat)
        if has_p:
            ax.axvline(1 / m.p_cat, color="k", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(f[0], f[-1])
        ax.set_ylabel("power")
        ptxt = f"P_cat={m.p_cat:.6g} d" if has_p else "aperiodic"
        ax.set_title(f"{m['id']}  [{m.get('type', '')}]  {ptxt}", fontsize=8.5, loc="left")
        if r == 0:
            ax.legend(fontsize=7, loc="upper right")
        ax = axes[r, 1]
        ax.vlines(rr["freqs"], 0, rr["cand_prob"], color="#d1495b", lw=1.2)
        for mm in rr["modes"][:3]:
            ax.annotate(f"P={mm['period']:.6g}\n±{mm['period_err']:.1e}\n{mm['prob']:.2f}",
                        (mm["f"], mm["prob"]), fontsize=6.5, ha="center", va="bottom")
        if has_p:
            ax.axvline(1 / m.p_cat, color="k", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(f[0], f[-1])
        ax.set_ylim(0, 1.25)
        ax.set_ylabel("NPP posterior")
        ax.set_title(f"P(periodic)={rr['p_periodic']:.3f}  P(NONE)={rr['p_none']:.2f}  class: "
                     + ", ".join(f"{c} {q:.2f}" for c, q in rr["class_top"][:2]), fontsize=9,
                     loc="left")
        ax = axes[r, 2]
        P = rr["best_period"]
        for j in range(lc.lam.size):
            s = lc.band == j
            ph = ((lc.t[s] - lc.t.min()) / P) % 1.0
            for k in (0, 1):
                ax.errorbar(ph + k, lc.y[s], lc.dy[s], fmt=".", ms=2, alpha=0.5,
                            color=BAND_COLORS[j], elinewidth=0.3)
        ax.invert_yaxis()
        ax.set_title(f"folded at NPP period {P:.6g} d", fontsize=9, loc="left")
    axes[-1, 0].set_xlabel("frequency (c/d)")
    axes[-1, 1].set_xlabel("frequency (c/d)")
    axes[-1, 2].set_xlabel("phase")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
