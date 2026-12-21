"""Markdown tables for the report from results/*.parquet.

    python src/analysis.py v1 [v2 a0 a1 a2 ...]  > results/tables.md
"""

from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = "results"


def ok(p, q, tol=0.01):
    return np.abs(np.asarray(p, float) / np.asarray(q, float) - 1) < tol


def harm(p, q, tol=0.01):
    r = np.asarray(p, float) / np.asarray(q, float)
    return np.any([np.abs(r / k - 1) < tol for k in (1, 0.5, 2, 1 / 3, 3, 2 / 3, 1.5)], axis=0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct(x):
    x = np.asarray(x, bool)
    lo, hi = wilson(x.sum(), x.size)
    return f"{100 * x.mean():.1f} [{100 * lo:.0f}–{100 * hi:.0f}]"


def load(tag, ds):
    p = f"{R}/npp_{tag}_{ds}.parquet"
    if not os.path.exists(p):
        return None
    d = pd.read_parquet(p)
    b = f"{R}/baselines_{ds}.parquet"
    if os.path.exists(b):
        bb = pd.read_parquet(b).pivot(index="id", columns="method", values="p_best")
        d = d.set_index("id").join(bb).reset_index()
    return d


def auc(score, lab):
    score, lab = np.asarray(score, float), np.asarray(lab, bool)
    o = np.argsort(score)
    r = np.empty(len(score))
    r[o] = np.arange(1, len(score) + 1)
    n1, n0 = lab.sum(), (~lab).sum()
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def real_table(tags):
    out = ["| data set | n | " + " | ".join(f"NPP {t}" for t in tags)
           + " | GLS | MHAOV | PDM | CE |", "|---|---|" + "---|" * (len(tags) + 4)]
    rows = [("ZTF gold (Chen = independent VSX)", "ztf", "gold"),
            ("ZTF all periodic (Chen periods)", "ztf", "periodic"),
            ("ASAS-SN g (VSX)", "asassn", None),
            ("ASAS-SN g, unambiguous VSX types", "asassn", "unamb"),
            ("Stripe 82 RRL, g+r+i", "s82", None),
            ("Stripe 82 RRL, u+g+r", "s82_ugr", None),
            ("Stripe 82 RRL, r only", "s82_r", None),
            ("OGLE V+I (OGLE catalogue periods)", "ogle", None),
            ("Gaia G+BP+RP (SOS periods)", "gaia", "periodic"),
            ("Gaia gold (SOS = independent VSX)", "gaia", "gold"),
            ("TESS, 1-3 sectors at 30 min (VSX)", "tess", None),
            ("Rubin LSSTCam alert photometry (VSX)", "lsst", None),
            ("Rubin LSSTCam, forced photometry only (VSX)", "lsst_forced", None)]
    for name, ds, sub in rows:
        ref = load(tags[0], ds)
        if ref is None:
            continue
        sel = np.ones(len(ref), bool)
        if sub == "gold":
            sel = (ref.gold & (ref["set"] == "periodic")).values if "set" in ref else ref.gold.values
        elif sub == "periodic":
            sel = (ref["set"] == "periodic").values
        elif sub == "unamb":
            sel = ~ref.type.astype(str).str.contains(r"\|").values
        cells = []
        ids = set(ref.id[sel])
        for t in tags:
            d = load(t, ds)
            if d is None:
                cells.append("–")
                continue
            x = d[d.id.isin(ids)]  # a tag may cover a subset (the CPU runs on samples)
            cells.append(pct(ok(x.p_npp, x.p_cat)) + ("" if len(x) == len(ids) else f" (n={len(x)})"))
        for m in ("GLS", "MHAOV", "PDM", "CE"):
            cells.append(pct(ok(ref[m][sel], ref.p_cat[sel])) if m in ref else "–")
        out.append(f"| {name} | {sel.sum()} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def class_table(tag, ds, grp):
    d = load(tag, ds)
    if d is None:
        return ""
    if "set" in d:
        d = d[d["set"] == "periodic"]
    meths = [m for m in ("GLS", "MHAOV", "PDM", "CE") if m in d]
    out = [f"| {grp} | n | NPP | " + " | ".join(meths) + " | NPP harmonic | best classical harmonic |",
           "|---|---|---|" + "---|" * len(meths) + "---|---|"]
    for g, x in d.groupby(grp):
        cells = [f"{100 * ok(x.p_npp, x.p_cat).mean():.0f}"]
        cells += [f"{100 * ok(x[m], x.p_cat).mean():.0f}" for m in meths]
        cells.append(f"{100 * harm(x.p_npp, x.p_cat).mean():.0f}")
        cells.append(f"{100 * max(harm(x[m], x.p_cat).mean() for m in meths):.0f}")
        out.append(f"| {g} | {len(x)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def ztf_vsx_table(tag):
    d = load(tag, "ztf")
    if d is None:
        return ""
    d = d[(d["set"] == "periodic") & d.vsx_indep]
    meths = [m for m in ("GLS", "PDM", "CE") if m in d]
    out = ["| class | n (indep. VSX) | NPP | " + " | ".join(meths) + " | Chen itself |",
           "|---|---|---|" + "---|" * len(meths) + "---|"]
    for g, x in d.groupby("type"):
        cells = [f"{100 * ok(x.p_npp, x.p_vsx).mean():.0f}"]
        cells += [f"{100 * ok(x[m], x.p_vsx).mean():.0f}" for m in meths]
        cells.append(f"{100 * ok(x.p_cat, x.p_vsx).mean():.0f}")
        out.append(f"| {g} | {len(x)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def _det(d, score):
    return d.p_periodic if score == "class" else 1.0 - d.p_none


def periodicity_table(tags, score="class"):
    """score: "class" = P(periodic class) head; "det" = 1 - P(NONE), the posterior mass on
    the candidate periods (P that a detectable period is among the candidates)."""
    out = ["| test | " + " | ".join(f"NPP {t} AUC" for t in tags)
           + " | LS-FAP AUC | " + " | ".join(f"NPP {t} FPR(P>0.5)" for t in tags)
           + " | LS FPR(FAP<1e-3) |", "|---|" + "---|" * (2 * len(tags) + 2)]
    for ds_, null in (("ztf", "qso"), ("ztf", "const"), ("gaia", "agn"), ("gaia", "const")):
        a, f = [], []
        for t in tags:
            d = load(t, ds_)
            if d is None:
                a.append("–")
                f.append("–")
                continue
            s = d[d["set"].isin(["periodic", null])]
            if not (d["set"] == null).any():
                a.append("–")
                f.append("–")
                continue
            a.append(f"{auc(_det(s, score), s['set'] == 'periodic'):.3f}")
            f.append(f"{100 * (_det(d[d['set'] == null], score) > 0.5).mean():.1f}%")
        fz = (pd.read_parquet(f"{R}/fap_{ds_}.parquet") if os.path.exists(f"{R}/fap_{ds_}.parquet")
              else None)
        d0 = load(tags[0], ds_)
        if fz is not None and d0 is not None and (d0["set"] == null).any():
            d = d0.merge(fz, on="id")
            s = d[d["set"].isin(["periodic", null])]
            la = f"{auc(-np.log10(np.clip(s.fap, 1e-300, 1)), s['set'] == 'periodic'):.3f}"
            lf = f"{100 * (d.loc[d['set'] == null, 'fap'] < 1e-3).mean():.1f}%"
        else:
            la = lf = "–"
        out.append(f"| {ds_.upper()} periodic vs {null} | " + " | ".join(a) + f" | {la} | "
                   + " | ".join(f) + f" | {lf} |")
    for base in ("asassn", "s82", "ogle", "gaia", "tess", "lsst"):
        a, f = [], []
        for t in tags:
            p, n = load(t, base), load(t, base + "_shuf")
            if p is None or n is None:
                a.append("–")
                f.append("–")
                continue
            a.append(f"{auc(np.r_[_det(p, score), _det(n, score)], np.r_[np.ones(len(p)), np.zeros(len(n))]):.3f}")
            f.append(f"{100 * (_det(n, score) > 0.5).mean():.1f}%")
        fp, fn = f"{R}/fap_{base}.parquet", f"{R}/fap_{base}_shuf.parquet"
        if os.path.exists(fp) and os.path.exists(fn):
            p, n = pd.read_parquet(fp), pd.read_parquet(fn)
            sc = -np.log10(np.clip(np.r_[p.fap, n.fap], 1e-300, 1))
            la = f"{auc(sc, np.r_[np.ones(len(p)), np.zeros(len(n))]):.3f}"
            lf = f"{100 * (n.fap < 1e-3).mean():.1f}%"
        else:
            la = lf = "–"
        out.append(f"| {base} vs its shuffled copies | " + " | ".join(a) + f" | {la} | "
                   + " | ".join(f) + f" | {lf} |")
    return "\n".join(out)


def sigma_table(tags):
    out = ["| data | test | median |z| (0.674 ideal) | |z|<1 (68%) | |z|<2 (95%) | |z|<3 (99.7%) |",
           "|---|---|---|---|---|---|"]
    for t in tags:
        s = f"{R}/sim_{t}.parquet"
        if os.path.exists(s):
            d = pd.read_parquet(s)
            d = d[d.sig_boot.notna()]
            sf = np.sqrt(np.maximum.reduce([d.sig, d.sig_boot, d.sig_jack]) ** 2 + (d.p_qp * d.sig_nn) ** 2)
            z = np.abs((d.f_hat - d.f_true) / sf)
            out.append(f"| simulated ({t}), all periodic | truth | {np.median(z):.2f} | {np.mean(z < 1):.2f} "
                       f"| {np.mean(z < 2):.2f} | {np.mean(z < 3):.2f} |")
        for ds in ("s82", "asassn", "ztf", "ogle", "gaia", "tess", "lsst"):
            p = f"{R}/npp_{t}_{ds}_sigma_split.parquet"
            if not os.path.exists(p):
                continue
            d = pd.read_parquet(p)
            for col, nm in (("z", "Fisher only"), ("zj", "final rule")):
                z = np.abs(d[col])
                out.append(f"| {ds} ({t}), N={len(d)} | split-half, {nm} | {np.median(z):.2f} | "
                           f"{np.mean(z < 1):.2f} | {np.mean(z < 2):.2f} | {np.mean(z < 3):.2f} |")
    return "\n".join(out)


def main():
    tags = sys.argv[1:]
    print("### Real-data period accuracy (exact within 1%, Wilson 95% CI)\n")
    print(real_table(tags))
    print(f"\n### ZTF by class ({tags[0]}, vs Chen periods)\n")
    print(class_table(tags[0], "ztf", "type"))
    print(f"\n### ZTF by class ({tags[0]}, vs independent VSX periods)\n")
    print(ztf_vsx_table(tags[0]))
    print(f"\n### ASAS-SN by broad class ({tags[0]})\n")
    print(class_table(tags[0], "asassn", "broad"))
    print(f"\n### OGLE by class ({tags[0]})\n")
    print(class_table(tags[0], "ogle", "type"))
    print(f"\n### Gaia by class ({tags[0]}, vs Gaia SOS periods)\n")
    print(class_table(tags[0], "gaia", "type"))
    for ds, nm in (("tess", "TESS"), ("lsst", "Rubin LSSTCam")):
        if load(tags[0], ds) is not None:
            print(f"\n### {nm} by class ({tags[0]}, vs VSX periods)\n")
            print(class_table(tags[0], ds, "type"))
    print("\n### Periodicity detection: 1 - P(NONE), mass on the candidate periods (recommended)\n")
    print(periodicity_table(tags, "det"))
    print("\n### Periodicity detection: P(periodic class) head\n")
    print(periodicity_table(tags, "class"))
    print("\n### Uncertainty calibration\n")
    print(sigma_table(tags))


if __name__ == "__main__":
    main()
