"""Catalogue-free check of the period uncertainties on real data: split-baseline consistency.

For each star whose NPP answer matches the catalogue, measure the period independently on the
earlier and later halves of the epochs (Stage 4 refinement seeded at the full-data period) and
test z = (f1 - f2) / sqrt(s1^2 + s2^2) ~ N(0, 1). Honest sigmas give median |z| = 0.674.

    python src/sigma_split_test.py results/npp_v1_s82.parquet s82
"""

from __future__ import annotations

import os as _os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_v, "4")  # keep BLAS from starving concurrent training

import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_real import SETS  # noqa: E402
from npp.refine_gpu import refine_batch  # noqa: E402
from npp.pipeline import LCInput  # noqa: E402
from npp.spectral import prepare  # noqa: E402


def half(lc, which):
    tm = np.median(lc.t)  # equal-count halves (survey coverage is uneven)
    m = lc.t < tm if which == 0 else lc.t >= tm
    return LCInput(t=lc.t[m], y=lc.y[m], dy=lc.dy[m], band=lc.band[m], lam=lc.lam, f_max=lc.f_max)


def _refine_cpu(preps, f0):
    """Same outputs as refine_batch, from the numpy reference implementation."""
    from npp.infer import refine, sigma_bootstrap, sigma_jackknife

    keys = ("f", "sigma_fisher", "sigma_boot", "sigma_jack")
    o = {k: np.full(len(preps), np.nan) for k in keys}
    for i, (p, f) in enumerate(zip(preps, f0)):
        fh, s, h, _ = refine(p, f)
        o["f"][i], o["sigma_fisher"][i] = fh, s
        o["sigma_boot"][i] = sigma_bootstrap(p, fh, s, h, 30)
        o["sigma_jack"][i] = sigma_jackknife(p, fh, s, h, 4)
    return o


def main():
    res_path, dataset = sys.argv[1], sys.argv[2]
    use_cpu = "--cpu" in sys.argv[3:]  # numpy stage 4 (when the GPU is busy with other work)
    res = pd.read_parquet(res_path)
    lcs, meta = SETS[dataset]()
    keep, preps, f0 = [], [], []
    for lc, (_, r) in zip(lcs, res.iterrows()):
        if not (np.isfinite(r.p_npp) and np.isfinite(r.p_cat) and abs(r.p_npp / r.p_cat - 1) < 0.01):
            continue
        hs = [half(lc, w) for w in (0, 1)]
        if min(np.bincount(h.band, minlength=lc.lam.size).min() for h in hs) < 10:
            continue
        for h in hs:
            preps.append(prepare(h.t, h.y, h.dy, h.band, h.lam, h.f_max))
            f0.append(1.0 / r.p_npp)
        keep.append(r)
    # both halves of every star in one batched GPU stage-4 call (bootstrap + jackknife)
    if use_cpu:
        o = _refine_cpu(preps, np.array(f0))
    else:
        o = refine_batch(preps, np.array(f0), uncert=np.ones(len(preps), bool), n_boot=30)
    rows = []
    for k, r in enumerate(keep):
        a, b = 2 * k, 2 * k + 1
        f1, f2 = o["f"][a], o["f"][b]
        s1, s2 = o["sigma_fisher"][a], o["sigma_fisher"][b]
        b1 = max(s1, o["sigma_boot"][a])
        b2 = max(s2, o["sigma_boot"][b])
        j1 = max(b1, o["sigma_jack"][a])
        j2 = max(b2, o["sigma_jack"][b])
        T1 = preps[a].t_span
        rows.append({"id": r["id"], "type": r.get("type"), "z": (f1 - f2) / np.hypot(s1, s2),
                     "zb": (f1 - f2) / np.hypot(b1, b2), "zj": (f1 - f2) / np.hypot(j1, j2),
                     "s1T": s1 * T1, "s2T": s2 * preps[b].t_span, "df_T": (f1 - f2) * T1})
    df = pd.DataFrame(rows)
    txt = []
    for name, col in (("Fisher", "z"), ("max(Fisher, night-bootstrap)", "zb"),
                      ("max(Fisher, bootstrap, 4-segment jackknife)", "zj")):
        z = np.abs(df[col].values)
        txt.append(f"{dataset} [{name}]: N={len(df)}  median|z|={np.median(z):.2f} (0.674 ideal)  "
                   f"|z|<1 {np.mean(z < 1):.2f} (0.68)  |z|<2 {np.mean(z < 2):.2f} (0.95)  "
                   f"|z|<3 {np.mean(z < 3):.2f}")
    txt = "\n".join(txt)
    print(txt)
    if "type" in df:
        for t, g in df.groupby("type"):
            if len(g) >= 3:
                print(f"   {t:8s} n={len(g):3d} median|z| Fisher {np.median(np.abs(g.z)):.2f}  "
                      f"boot {np.median(np.abs(g.zb)):.2f}  jackknife {np.median(np.abs(g.zj)):.2f}")
    df.to_parquet(res_path.replace(".parquet", "_sigma_split.parquet"))
    open(res_path.replace(".parquet", "_sigma_split.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
