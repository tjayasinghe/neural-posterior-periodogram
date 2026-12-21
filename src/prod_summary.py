"""Production-model comparison tables (markdown).

    python src/prod_summary.py > results/tables_prod.md
"""

from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import auc, load, ok  # noqa: E402
from round2_summary import sim_row  # noqa: E402

REAL = [("prod (v3 sim, no pair bias, 52k steps)", "prod"), ("v2 (round 1)", "v2"),
        ("round-2 ensemble (4 fine-tuned)", "ens"), ("round-2 member 204", "m204")]
SETS = [("ZTF gold", "ztf", "gold"), ("ZTF all", "ztf", "periodic"), ("ASAS-SN", "asassn", None),
        ("S82 gri", "s82", None), ("S82 ugr", "s82_ugr", None), ("S82 r", "s82_r", None),
        ("OGLE", "ogle", None), ("Gaia all", "gaia", "periodic"), ("Gaia gold", "gaia", "gold")]


def _sel(d, sub):
    if sub == "gold":
        return (d.gold & (d["set"] == "periodic")).values if "set" in d else d.gold.values
    if sub == "periodic":
        return (d["set"] == "periodic").values
    return np.ones(len(d), bool)


def main():
    print("### Simulated test sets\n")
    print("| model | test set | exact, detectable | selection NLL | ECE | AUC P(periodic) | AUC 1-P(NONE) |")
    print("|---|---|---|---|---|---|---|")
    for label, tag, tset in (("prod", "prod_simv3", "v3"), ("v2", "v2_simv3", "v3"),
                             ("round-2 member 204", "m204_simv3", "v3"),
                             ("prod", "prod_simv2", "v2"), ("v2", "v2_simv2b", "v2"),
                             ("round-2 ensemble", "ens_simv2", "v2")):
        r = sim_row(tag)
        if r:
            print(f"| {label} | {tset} | " + " | ".join(r) + " |")
    print("\n### Real data: exact period within 1%\n")
    print("| model | " + " | ".join(s[0] for s in SETS) + " |")
    print("|---|" + "---|" * len(SETS))
    for label, tag in REAL:
        cells = []
        for _, ds, sub in SETS:
            d = load(tag, ds)
            if d is None:
                cells.append("–")
                continue
            s = _sel(d, sub)
            cells.append(f"{100 * ok(d.p_npp[s], d.p_cat[s]).mean():.1f}")
        print(f"| {label} | " + " | ".join(cells) + " |")
    for m in ("GLS", "MHAOV", "PDM", "CE"):
        cells = []
        for _, ds, sub in SETS:
            d = load("v2", ds)
            if d is None or m not in d:
                cells.append("–")
                continue
            s = _sel(d, sub)
            cells.append(f"{100 * ok(d[m][s], d.p_cat[s]).mean():.1f}")
        print(f"| classical {m} | " + " | ".join(cells) + " |")

    print("\n### Targeted checks of the simulator-v3 fixes\n")
    ogle = pd.read_parquet("data/ogle/ogle_validation.parquet")[["source_id", "subtype"]] \
        .drop_duplicates("source_id").rename(columns={"source_id": "id"})
    print("| check | prod | v2 | ens |")
    print("|---|---|---|---|")
    rows = {}
    for tag in ("prod", "v2", "ens"):
        d = load(tag, "ogle")
        g = load(tag, "gaia")
        if d is None:
            continue
        d = d.merge(ogle, on="id", how="left")
        ell = d[d.type == "ELL"]
        rv = d[(d.type == "T2CEP") & (d.subtype == "RVTau")]
        rows.setdefault("OGLE ELL exact (orbital period)", []).append(f"{100 * ok(ell.p_npp, ell.p_cat).mean():.0f}%")
        rows.setdefault("OGLE ELL returned at P/2", []).append(
            f"{100 * ok(ell.p_npp, ell.p_cat / 2).mean():.0f}%")
        rows.setdefault("OGLE RV Tau = OGLE single period", []).append(f"{100 * ok(rv.p_npp, rv.p_cat).mean():.0f}%")
        rows.setdefault("OGLE RV Tau = formal double (GCVS)", []).append(
            f"{100 * ok(rv.p_npp, 2 * rv.p_cat).mean():.0f}%")
        rows.setdefault("OGLE T2CEP non-RV Tau exact", []).append(
            f"{100 * ok(*[d[(d.type == 'T2CEP') & (d.subtype != 'RVTau')][c] for c in ('p_npp', 'p_cat')]).mean():.0f}%")
        if g is not None:
            agn = g[g["set"] == "agn"]
            per = g[g["set"] == "periodic"]
            rows.setdefault("Gaia AGN with P(periodic) > 0.5", []).append(f"{100 * (agn.p_periodic > 0.5).mean():.1f}%")
            rows.setdefault("Gaia AGN with p_detected > 0.5", []).append(f"{100 * (1 - agn.p_none > 0.5).mean():.1f}%")
            s = g[g["set"].isin(["periodic", "agn"])]
            rows.setdefault("Gaia AUC periodic vs AGN, P(periodic)", []).append(
                f"{auc(s.p_periodic, s['set'] == 'periodic'):.3f}")
            rows.setdefault("Gaia AUC periodic vs AGN, p_detected", []).append(
                f"{auc(1 - s.p_none, s['set'] == 'periodic'):.3f}")
            rows.setdefault("Gaia periodic with p_detected > 0.5", []).append(
                f"{100 * (1 - per.p_none > 0.5).mean():.1f}%")
            dsct = per[per.type == "DSCT"]
            rows.setdefault("Gaia DSCT exact", []).append(f"{100 * ok(dsct.p_npp, dsct.p_cat).mean():.0f}%")
    for k, v in rows.items():
        print(f"| {k} | " + " | ".join(v) + " |")


if __name__ == "__main__":
    main()
