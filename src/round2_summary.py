"""Round-2 comparison tables (models x simulated / real metrics) -> stdout (markdown).

    python src/round2_summary.py > results/tables_round2.md
"""

from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import auc, load, ok, pct  # noqa: E402

MODELS = [  # (label, sim tag, real tag)
    ("v2 (round 1, pair bias, 40k+12k steps)", "v2_simv2b", "v2"),
    ("ensemble: 4 fine-tuned from v2, no pair bias", "ens_simv2", "ens"),
    ("member 201 (fine-tuned, no pair bias)", "m201_simv2", "m201"),
    ("member 202", "m202_simv2", "m202"),
    ("member 203", "m203_simv2", "m203"),
    ("member 204", "m204_simv2", "m204"),
    ("ensemble: 2 from scratch (16k steps each)", "scr_simv2", "scr"),
    ("member 101 (from scratch)", "m101_simv2", None),
    ("member 102 (from scratch)", "m102_simv2", None),
]


def sim_row(tag):
    p = f"results/sim_{tag}.parquet"
    if not os.path.exists(p):
        return None
    df = pd.read_parquet(p)
    per = df[df.periodic & (df.z_true > 5)]
    corr = np.where(df.periodic & df.hit, df.ok_npp, df.sel_none)
    ece, edges = 0.0, np.linspace(0, 1, 11)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (df.p_top > a) & (df.p_top <= b)
        if s.any():
            ece += s.mean() * abs(corr[s].mean() - df.p_top[s].mean())
    pt = np.where(df.periodic & df.hit, df.p_truth, df.p_none).astype(float)
    nll = np.mean(-np.log(np.clip(pt, 1e-6, 1)))
    detp = df[(~df.periodic) | (df.z_true > 5)]
    return (f"{100 * per.ok_npp.mean():.1f}", f"{nll:.3f}", f"{ece:.3f}",
            f"{auc(detp.p_per, detp.periodic):.3f}", f"{auc(1 - detp.p_none, detp.periodic):.3f}")


def main():
    print("### Simulated test set (8,192 curves from simulator v2, identical for every model)\n")
    print("| model | exact period, detectable | selection NLL | ECE | AUC P(periodic) | AUC 1-P(NONE) |")
    print("|---|---|---|---|---|---|")
    for label, st, _ in MODELS:
        r = sim_row(st)
        if r:
            print(f"| {label} | " + " | ".join(r) + " |")
    print("\n### Real data, exact period within 1% (no-refine evaluations for single members)\n")
    sets = [("ZTF gold", "ztf", "gold"), ("ZTF all", "ztf", "periodic"), ("ASAS-SN", "asassn", None),
            ("S82 gri", "s82", None), ("OGLE", "ogle", None), ("Gaia all", "gaia", "periodic"),
            ("Gaia gold", "gaia", "gold")]
    print("| model | " + " | ".join(s[0] for s in sets) + " |")
    print("|---|" + "---|" * len(sets))
    for label, _, rt in MODELS:
        if rt is None:
            continue
        cells = []
        for _, ds, sub in sets:
            d = load(rt, ds)
            if d is None:
                cells.append("–")
                continue
            sel = np.ones(len(d), bool)
            if sub == "gold":
                sel = (d.gold & (d["set"] == "periodic")).values if "set" in d else d.gold.values
            elif sub == "periodic":
                sel = (d["set"] == "periodic").values
            cells.append(f"{100 * ok(d.p_npp[sel], d.p_cat[sel]).mean():.1f}")
        print(f"| {label} | " + " | ".join(cells) + " |")
    ref = {ds: load("v2", ds) for _, ds, _ in sets}
    for m in ("GLS", "MHAOV", "PDM", "CE"):
        cells = []
        for _, ds, sub in sets:
            d = ref[ds]
            if d is None or m not in d:
                cells.append("–")
                continue
            sel = np.ones(len(d), bool)
            if sub == "gold":
                sel = (d.gold & (d["set"] == "periodic")).values if "set" in d else d.gold.values
            elif sub == "periodic":
                sel = (d["set"] == "periodic").values
            cells.append(f"{100 * ok(d[m][sel], d.p_cat[sel]).mean():.1f}")
        print(f"| classical {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
