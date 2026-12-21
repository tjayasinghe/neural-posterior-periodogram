"""Generate the paired classical comparison from the completed GPU benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SURVEYS = dict(ztf="ZTF", asassn="ASAS-SN", s82="Stripe 82", ogle="OGLE", gaia="Gaia",
               tess="TESS", lsst="Rubin LSSTCam")
LABEL = {"NPP": "NPP v4.2", "GLS": "GLS", "MHAOV": "MHAOV", "PDM": "PDM", "CE": "CE"}
METHODS = tuple(LABEL)
TIMES = [m+"_s" for m in METHODS]
RATIOS = (1., .5, 2., 1/3, 3., 2/3, 1.5)
OUT = Path("runs/classical_v42")


def validate(d, name):
    if d.empty or not d.id.is_unique or d.id.isna().any():
        raise ValueError(f"Missing or duplicate IDs in {name}")
    if not (np.isfinite(d.p_cat) & (d.p_cat > 0)).all():
        raise ValueError(f"Invalid reference period for {name}")
    if not (np.isfinite(d[TIMES]) & (d[TIMES] > 0)).all().all():
        raise ValueError(f"Missing or invalid timings for {name}. Finish the benchmark first.")
    for m in METHODS:
        failed = d[m+"_reason"].ne("")
        usable = np.isfinite(d[m]) & d[m].gt(0)
        if not (usable | (d[m].isna() & failed)).all() or (usable & failed).any():
            raise ValueError(f"Invalid or unexplained missing period for {m} on {name}")
    if d.NPP.isna().any() or d.NPP_s.nunique() != 1:
        raise ValueError(f"Incomplete NPP pass on {name}")


def hits(d, m, harmonic=False):
    ratio = d[m] / d.p_cat
    if not harmonic:
        return (ratio-1).abs() <= .01
    return np.logical_or.reduce([(ratio/r-1).abs() <= .01 for r in RATIOS])


def table(title, header, rows):
    return [f"## {title}", "", "| " + " | ".join(header) + " |",
            "|" + "---|"*len(header),
            *["| " + " | ".join(map(str, r)) + " |" for r in rows], ""]


def data_rows(groups):
    return [*groups.items(), ("**Pooled**", pd.concat(groups.values(), ignore_index=True))]


def method_table(title, groups, func):
    return table(title, ["Survey", "N", *LABEL.values()],
                 [[key, len(d), *(func(d, m) for m in METHODS)] for key, d in data_rows(groups)])


def rate(d, m):
    ok = hits(d, m)
    return f"{ok.sum():,} ({100*ok.mean():.1f})"


def elapsed(d, m):
    return d[m+"_s"].sum()


def paired(d, m):
    a, b = hits(d, "NPP"), hits(d, m)
    plus, minus = int((a & ~b).sum()), int((b & ~a).sum())
    p = binomtest(plus, plus+minus).pvalue if plus+minus else 1.
    return [m, plus, minus, f"{100*(plus-minus)/len(d):+.2f}",
            f"{p:.3g}" if p > 1e-300 else "<1e-300"]


def repeat_table(groups, check):
    """Report median time and range for the fixed, short batches."""
    rows = []
    for survey, label in SURVEYS.items():
        record = check["times"][survey]
        selected = record["indices"]
        if len(set(selected)) != check["count"] or groups[label].iloc[selected][list(METHODS)].isna().any().any():
            raise ValueError(f"Invalid repeat subset for {label}")
        row = [label]
        for m in METHODS:
            ms = np.asarray(record["ms"][m])
            if len(ms) != 3 or not (np.isfinite(ms) & (ms > 0)).all():
                raise ValueError(f"Incomplete repeats for {label} {m}")
            row.append(f"{np.median(ms):.2f} ({ms.min():.2f}–{ms.max():.2f})")
        rows.append(row)
    lines = table("Small batches, median ms per curve (range)", ["Survey", *LABEL.values()], rows)
    lines += [f"Each method ran three times on the same {check['count']} inputs per survey, rotating "
              "method order. One input per stratum was sampled from common valid results ordered by "
              "the product of observation count and grid length. This checks timing variability for "
              "small batches. The main throughput table uses the full surveys.", ""]
    return lines


def summarize(groups, config, check=None):
    all_stars = pd.concat(groups.values(), ignore_index=True)
    common = {n: d.dropna(subset=list(METHODS)) for n, d in groups.items()}
    matched = pd.concat(common.values(), ignore_index=True)
    lines = ["# NPP v4.2 and four classical period searches", "",
             "Each search received the same observations. The primary score counts the top period "
             "within 1% of the catalogue. A missing period counts as a miss. CE denotes conditional entropy. "
             "Pooled rows count each star once. No detection cut is applied.", ""]
    lines += method_table("Catalogue period recovery, hits (%)", groups, rate)
    lines += method_table("Mean time per input in milliseconds", groups,
                          lambda d, m: f"{1000*elapsed(d,m)/len(d):.2f}")
    lines += table("Full workload", ["Method", "Valid periods", "Exact hits", "Time (s)",
                                     "Curves/s", "Method time / NPP time"],
                   [[LABEL[m], int(all_stars[m].notna().sum()), int(hits(all_stars,m).sum()),
                     f"{elapsed(all_stars,m):.2f}", f"{len(all_stars)/elapsed(all_stars,m):.2f}",
                     f"{elapsed(all_stars,m)/elapsed(all_stars,'NPP'):.2f}×"] for m in METHODS])
    lines += ["Times include all attempted inputs, including skips due to too few observations. "
              "A ratio above one means NPP finished sooner. NPP times are measured per survey batch "
              "and divided by the input count. These measurements describe batch throughput. "
              "Other CPU work was active on the desktop, particularly during Rubin and TESS.", ""]
    if check:
        lines += repeat_table(groups, check)
    lines += method_table("Valid returned periods", groups, lambda d, m: int(d[m].notna().sum()))
    lines += method_table("Recovery where all five returned a period, hits (%)", common, rate)
    lines += table("Paired exact recovery on the common sample",
                   ["Baseline", "NPP only", "Baseline only", "NPP gain (pp)", "Paired p"],
                   [paired(matched, m) for m in METHODS[1:]])
    lines += ["The two-sided exact McNemar test uses only discordant results on common stars. "
              "These comparisons are descriptive. They do not account for development on these surveys, "
              "shared sources across catalogues or multiple comparisons.", ""]
    lines += method_table("Recovery allowing harmonic matches (%)", groups,
                          lambda d, m: f"{100*hits(d, m, harmonic=True).mean():.1f}")
    lines += ["Harmonic matches use the same 1% tolerance around period ratios 1, 1/2, 2, 1/3, "
              "3, 2/3 and 3/2. Missing periods remain misses.", ""]
    lines += table("Search workload", ["Survey", "Stars", "Median measurements", "Median grid size",
                                       "Upper frequency (cycles/day)"],
                   [[k, len(d), f"{d.n_det.median():,.1f}", f"{d.n_freq.median():,.1f}",
                     f"{d.f_max.iloc[0]:g}"] for k, d in groups.items()])
    lines += ["## Run configuration", "", "```json", json.dumps(config, indent=2), "```", ""]
    return "\n".join(lines)

def figure(groups, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rows = data_rows(groups)
    ink, muted, teal, amber = "#16314a", "#4b6579", "#00756c", "#9d4f0c"
    fig = plt.figure(figsize=(13.0, 6.35), facecolor="white")
    fig.text(.032,.912, "Period recovery and GPU throughput", fontsize=20, color=ink, weight="bold")
    fig.text(.032,.846, f"{len(rows[-1][1]):,} catalogue periods   /   Seven surveys   /   One warmed pass per method",
             fontsize=11.5, color=muted)
    fig.text(.032,.69,"Survey", color=ink, weight="bold", fontsize=11)
    for j, (x0, header, color) in enumerate([
            (.188,"Within 1% of the catalogue (%)",teal),
            (.605,"Mean milliseconds per light curve",amber)]):
        fig.text(x0-.027,.76,header,fontsize=12,weight="bold",color=color)
        for k, m in enumerate(METHODS):
            fig.text(x0+.077*k,.69,LABEL[m],ha="center",color=ink,weight="bold",fontsize=10)
        for i,(name,d) in enumerate(rows):
            y = .616 - i*.073
            total = i == len(rows)-1
            if not j:
                if total:
                    fig.add_artist(Rectangle((.023,y-.03),.942,.066,transform=fig.transFigure,
                                             facecolor="#ebf0f5",zorder=-2))
                fig.text(.032,y,name.strip("*"),color=ink,va="center",fontsize=11,
                         weight="bold" if total else "normal")
            values = np.array([100*hits(d,m).mean() if j == 0 else 1000*elapsed(d,m)/len(d)
                               for m in METHODS])
            best = values.max() if not j else values.min()
            for k,val in enumerate(values):
                x = x0+.077*k
                win = val == best
                if win:
                    fig.add_artist(Rectangle((x-.034,y-.025),.068,.052,transform=fig.transFigure,
                                             facecolor=color,zorder=-1))
                fig.text(x,y,f"{val:.1f}" if not j or val >= 100 else f"{val:.2f}",
                         fontsize=11,ha="center",va="center",weight="bold" if win or total else "normal",
                         color="white" if win else ink)
    fig.text(.032,.028,"Highlighted cells show highest recovery and lowest time. CE = conditional entropy. "
             "Missing periods count as misses.",color=muted,fontsize=10)
    fig.savefig(path,dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("--repeat", type=Path, help="Optional timing JSON from repeat_classical_v42.py")
    args = ap.parse_args()
    config = json.loads((args.root/"config.json").read_text())
    groups = {}
    for name, label in SURVEYS.items():
        d = pd.read_parquet(args.root / (name+".parquet"))
        validate(d, name)
        groups[label] = d
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    check = json.loads(args.repeat.read_text()) if args.repeat else None
    if check and check["gpu"] != config["gpu"]:
        raise ValueError("The repeat measurements used a different GPU")
    Path("results/classical_v42.md").write_text(summarize(groups, config, check), encoding="utf-8")
    figure(groups, "figures/classical_v42.png")


if __name__ == "__main__":
    main()
