"""Generate paired research tables from benchmark_v4.py outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

from benchmark_v4 import SURVEYS


def auc(positive, negative):
    n, m = len(positive), len(negative)
    return (rankdata(np.r_[positive, negative])[:n].sum() - n * (n + 1) / 2) / (n * m)


def pct(mask):
    return f"{100 * mask.mean():.1f}"


def comparison(g):
    wins = int((g.v4_exact & ~g.v3_exact).sum())
    losses = int((~g.v4_exact & g.v3_exact).sum())
    diff = g.v4_exact.astype(int) - g.v3_exact.astype(int)
    prob = binomtest(wins, wins + losses).pvalue if wins + losses else 1
    return (f"{len(g)} | {g.v3_exact.sum()} ({pct(g.v3_exact)}) | "
            f"{g.v4_exact.sum()} ({pct(g.v4_exact)}) | {100 * diff.mean():+.2f} | "
            f"{wins} / {losses} | {prob:.3g}")


def table(title, columns, rows):
    return [f"## {title}", "", f"| {columns} |", "|" + "---|" * (columns.count("|") + 1),
            *[f"| {r} |" for r in rows], ""]


def paired_figure(groups, path):
    """Show the direction and scale of changes, including lost matches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    names = dict(ztf="ZTF", asassn="ASAS-SN", s82="Stripe 82", ogle="OGLE",
                 gaia="Gaia", tess="TESS", lsst="Rubin LSSTCam")
    teal, red, ink = "#087c77", "#bf4c38", "#1a3247"
    ordered = sorted(groups.items(), key=lambda kv: kv[1].v3_exact.mean() - kv[1].v4_exact.mean())
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    fig.subplots_adjust(left=.48, right=.89, bottom=.18, top=.73)
    fig.text(.035, .90, "Catalogue periods recovered by NPP", size=18, weight="bold", color=ink)
    fig.text(.035, .835, "Within 1% of the reference period  ·  Same stars in both runs", size=11, color=ink)
    for x, title in ((.035, "Survey"), (.207, "Stars"), (.29, "v3"), (.37, "v4"), (.91, "Net")):
        fig.text(x, .754, title, size=10, color=ink, weight="bold")
    fig.text(.48, .754, "Lost", size=10, weight="bold", color=red)
    fig.text(.545, .754, "Gained", size=10, weight="bold", color=teal)
    for i, (name, g) in enumerate(ordered):
        wins = 100 * (g.v4_exact & ~g.v3_exact).mean()
        losses = 100 * (~g.v4_exact & g.v3_exact).mean()
        ax.barh(i, -losses, .48, color=red)
        ax.barh(i, wins, .48, color=teal)
        y = .73 - (i + .5) * .55 / len(ordered)
        for x, label in ((.035, names[name]), (.207, f"{len(g):,}"), (.29, pct(g.v3_exact) + "%"),
                         (.37, pct(g.v4_exact) + "%"), (.91, f"{wins - losses:+.2f}")):
            fig.text(x, y, label, size=10, color=ink, va="center")
    ax.axvline(0, color=ink, lw=1)
    ax.set_ylim(len(groups) - .5, -.5)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dde4e8", lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink, length=0)
    ax.set_xlabel("Change in recovery (percentage points)", color=ink, labelpad=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summarize(root):
    config = json.loads((root / "config.json").read_text())
    groups, controls, split, details, speed, stages = {}, [], [], [], [], []
    for name in SURVEYS:
        d = pd.read_parquet(root / f"{name}.parquet")
        p = d.loc[d.p_cat.notna()]
        groups[name] = p
        null = d.loc[d.p_cat.isna()]
        if null.empty:
            null = pd.read_parquet(root / f"{name}_shuf.parquet")
            assert set(null.id) == set(d.id)
        for label, g in null.groupby("set"):
            row = f"{name} | {label} | {len(g)}"
            for v in ("v3", "v4"):
                sc = v + "_detected"
                row += f" | {auc(p[sc], g[sc]):.4f} | {(g[sc] > .5).sum()} ({pct(g[sc] > .5)})"
            controls.append(row)
        both = p.dropna(subset=["v3_split_z", "v4_split_z"])
        row = f"{name} | {len(both)}"
        for v in ("v3", "v4"):
            z = both[v + "_split_z"].abs()
            row += f" | {z.median():.2f} | {pct(z < 1)} | {pct(z < 2)}"
        split.append(row)
        speed.append(f"{name} | {len(d)} | {d.v3_ms.iloc[0]:.2f} | {d.v4_ms.iloc[0]:.2f}")
        detected3 = p.v3_detected > .5
        detected4 = p.v4_detected > .5
        stages.append(f"{name} | {pct(p.v3_recall)} | {pct(p.v4_searched)} | {pct(p.v4_recall)}"
                      f" | {pct((p.v4_raw_period / p.p_cat - 1).abs() <= .01)}"
                      f" | {pct(p.v3_harmonic)} / {pct(p.v4_harmonic)}"
                      f" | {pct(detected3)} / {pct(detected4)}"
                      f" | {pct(detected3 & p.v3_exact)} / {pct(detected4 & p.v4_exact)}")
        details.append(f"{name} | {(p.v4_view == 'trimmed').sum()} | {(p.v4_view == 'binned').sum()}"
                       f" | {p.v4_fdot.notna().sum()} | {(p.v4_fdot.fillna(0) != 0).sum()}"
                       f" | {p.v4_pairs.map(lambda x: x != '[]' and json.loads(x)[0]['orbital'] is not None).sum()}"
                       f" | {(p.v4_secondary != '[]').sum()}")
    pooled = pd.concat(groups.values(), ignore_index=True)
    paired_figure(groups, "figures/v4_recovery.png")
    rows = [f"{n} | {comparison(p)}" for n, p in groups.items()]
    rows.append(f"**All** | {comparison(pooled)}")
    columns = "Survey | N | v3 hits (%) | v4 hits (%) | Δ pp | Gained / lost | Paired p"
    out = ["# NPP v4 vs v3", "", "Recovery uses the top period within 1% of the catalogue, regardless of "
           "detection. The two-sided exact McNemar test uses discordant stars. P-values are exploratory, "
           "without adjustment for multiple comparisons or development on these data.", ""]
    out += table("Catalogue period recovery", columns, rows)
    subsets = {n + " gold": groups[n].query("gold") for n in ("ztf", "gaia")}
    subsets.update({"TESS " + a: g for a, g in groups["tess"].groupby("author")})
    out += table("Subsets", columns, [f"{n} | {comparison(p)}" for n, p in subsets.items()])
    out += table("Selection and detection (%)",
                 "Survey | v3 recall | v4 any view | v4 chosen | v4 raw exact | Harmonic 3 / 4 | "
                 "Detected 3 / 4 | Exact and detected 3 / 4", stages)
    out += ["Recall uses the original time span and the project's frequency rule of half a resolution "
            "element or 1% relative frequency. Raw exact isolates the fine-tuned network with the original "
            "Fourier refinement. Detection uses p_detected > 0.5.", ""]
    out += table("Null controls", "Survey | Null | N | v3 AUC | v3 FP (%) | v4 AUC | v4 FP (%)", controls)
    out += table("Local fit consistency on common correct stars",
                 "Survey | N | v3 median abs z | <1 (%) | <2 (%) | v4 median abs z | <1 (%) | <2 (%)", split)
    out += ["Both local fits use the raw halves seeded at the v3 full period, each with at least ten "
            "points per band. The v3 width is the maximum of Fisher, bootstrap and jackknife widths. "
            "The v4 fit adds the Student-t fit and the evolution term. This measures consistency within "
            "a selected mode. It excludes the class-dependent neural width and mode selection.", ""]
    out += table("v4 diagnostic counts for catalogue sources",
                 "Survey | Trimmed | Binned | Robust fits | Drift | Leading pair has orbit | Secondary detections", details)
    out += ["Counts describe algorithm outputs. Catalogue truth here is only for the primary period.", ""]
    out += table("Inference milliseconds per source", "Survey | N incl. real nulls | v3 | v4", speed)
    out += ["One warmed pass, excluding data loading, shuffled sets and split checks. "
            "Times depend on load and hardware.", "", "```json", json.dumps(config, indent=2), "```", ""]
    classes = []
    for name, p in groups.items():
        for label, g in p.groupby("type", dropna=False):
            raw = ((g.v4_raw_period / g.p_cat - 1).abs() <= .01).sum()
            classes.append(f"{name} | {label} | {len(g)} | {g.v3_exact.sum()} | {raw} | "
                           f"{g.v4_exact.sum()} | {(g.v4_exact & ~g.v3_exact).sum()} | "
                           f"{(~g.v4_exact & g.v3_exact).sum()}")
    out += table("Catalogue matches by class",
                 "Survey | Type | N | v3 | v4 weights only | v4 full | Gained | Lost", classes)
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/benchmark_v4"))
    ap.add_argument("--out", type=Path, default=Path("results/tables_v4.md"))
    args = ap.parse_args()
    args.out.write_text(summarize(args.root), encoding="utf-8")
