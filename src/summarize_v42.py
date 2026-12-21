"""Validate and summarize matched survey curves and the independent Mira test."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from benchmark_v4 import SURVEYS
from summarize_v4 import auc, pct, table
from summarize_v41 import NAMES

VERSIONS = ("v3", "v4", "v41", "v42")
LABELS = ("v3", "v4", "v4.1", "v4.2")
MIRAS = ("gaia", "ztf", "ogle")
HEADER = "Sample | N | v3 | v4 | v4.1 | v4.2"


def read(root, name):
    df = pd.read_parquet(root / f"{name}.parquet")
    if not df.id.is_unique or df.empty:
        raise ValueError(f"Empty or duplicate input in {name}")
    for v in VERSIONS:
        x = df[[v + k for k in ("_ms", "_period", "_error")]].to_numpy()
        if not (np.isfinite(x).all() and (x > 0).all() and df[v + "_detected"].between(0, 1).all()):
            raise ValueError(f"Invalid measurements for {v} in {name}")
        err = (df[v + "_period"] / df.p_cat - 1).abs()
        if not np.array_equal(err <= .01, df[v + "_exact"]):
            raise ValueError(f"Incorrect exact flags for {v} in {name}")
        df[v + "_rel"] = err
    df["adjusted"] = df.v42_modes.map(
        lambda s: (json.loads(s) or [{}])[0].get("band_consensus", False))
    return df


def comparison(name, group):
    hits = [f"{group[v + '_exact'].sum()} ({pct(group[v + '_exact'])})" for v in VERSIONS]
    gain = (group.v42_exact & ~group.v41_exact).sum()
    loss = (group.v41_exact & ~group.v42_exact).sum()
    return f"{name} | {len(group)} | " + " | ".join(hits) + f" | {gain} / {loss}"


def pooled(groups):
    return pd.concat(groups.values(), ignore_index=True)


def recovery(title, groups):
    rows = [comparison(NAMES[k], g) for k, g in groups.items()]
    return table(title, HEADER + " | Gained / lost", rows + [comparison("**Pooled**", pooled(groups))])


def describe(name, g, fn):
    return f"{name} | {len(g)} | " + " | ".join(fn(g, v) for v in VERSIONS)


def timing(name, g):
    ms = [g[v + "_ms"].mean() for v in VERSIONS]
    return (f"{name} | {len(g)} | " + " | ".join(f"{t:.2f}" for t in ms)
            + f" | {ms[1]/ms[3]:.2f}× | {ms[2]/ms[3]:.2f}×")


def holdout_summary(groups):
    full = pooled(groups)
    rows, sensitivity, effects = [], [], []
    for name, g in list((NAMES[k], g) for k, g in groups.items()) + [("**Pooled**", full)]:
        rows.append(describe(name, g, lambda d, v: f"{d[v+'_rel'].median():.2%}"))
        for tol in (.005, .01, .02, .05):
            sensitivity.append(describe(f"{name} at {100*tol:g}%", g,
                                         lambda d, v: pct(d[v + "_rel"] <= tol)))
        for v, lab in zip(VERSIONS[:-1], LABELS[:-1]):
            wins = int((g.v42_exact & ~g[v + "_exact"]).sum())
            losses = int((g[v + "_exact"] & ~g.v42_exact).sum())
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1
            effects.append(f"{name} | {lab} | {wins} | {losses} | "
                           f"{100*(wins-losses)/len(g):+.2f} | {p:.3g}")
    out = recovery("Independent Mira sample", groups)
    out += ["This sample is separate from all survey totals. Gained and lost counts use v4.1 as the "
            "reference. All four methods were run after fixing the v4.2 rule.", ""]
    out += table("Independent Miras, paired differences at 1%",
                 "Sample | Reference | Gained | Lost | Difference (pp) | Paired p", effects)
    out += ["Two-sided exact McNemar tests use discordant stars only. The p-values are exploratory. "
            "They assume independent stars and do not adjust for multiple comparisons or clustering "
            "within the selected archive regions.", ""]
    out += table("Independent Miras, recovery at other tolerances (%)", HEADER, sensitivity)
    out += table("Independent Miras, median absolute relative period error", HEADER, rows)
    out += table("Independent Miras, where the short-baseline rule allowed a correction",
                 HEADER + " | Gained / lost",
                 [comparison(NAMES[k], g[g.adjusted]) for k, g in groups.items() if g.adjusted.any()])
    out += ["The subset above is selected by v4.2 using the observed light curves. "
            "Treat these rows as a diagnostic. The entire independent sample is the validation set.", ""]
    return out

def summarize(root):
    real, periodic, controls, split, nulls = {}, {}, [], [], []
    for name in SURVEYS:
        d = read(root, name)
        p = d[d.p_cat.notna()]
        real[name], periodic[name] = d, p
        null = d[d.p_cat.isna()]
        if null.empty:
            null = read(root, name + "_shuf")
            if not null.id.equals(d.id) or null.p_cat.notna().any():
                raise ValueError(f"Mismatched shuffled controls for {name}")
        nulls.append(null)
        for kind, g in null.groupby("set"):
            controls.append(describe(f"{NAMES[name]} {kind}", g, lambda x, v:
                            f"{auc(p[v+'_detected'], x[v+'_detected']):.4f} / {(x[v+'_detected'] > .5).sum()}"))
        common = p.dropna(subset=[v + "_split_z" for v in VERSIONS])
        split.append(describe(NAMES[name], common, lambda g, v:
                     f"{g[v+'_split_z'].abs().median():.2f} / {pct(g[v+'_split_z'].abs() < 2)}"))
    mira = {k: periodic[k][periodic[k].type.str.upper().isin(["MIRA", "LPV_MIRA"])] for k in MIRAS}
    fresh = {k: read(root, f"mira_{k}") for k in MIRAS}
    for k, g in fresh.items():
        if set(g.id) & set(real[k].id) or g.p_cat.isna().any():
            raise ValueError(f"Invalid independent sample for {k}")
    all_real, all_null = pooled(real), pd.concat(nulls, ignore_index=True)
    out = ["# NPP v4.2 paired benchmark", "",
           "A hit means that the top period is within 1% of the catalogue, regardless of detection. "
           "The first three tables give counts and percentages. Gains and losses compare v4.2 to v4.1 "
           "on the same stars. The three original Mira groups are part of the seven-survey evaluation.", ""]
    out += recovery("Period recovery across all seven surveys", periodic)
    out += recovery("Original Mira groups in the three affected surveys", mira)
    out += holdout_summary(fresh)
    out += table("Seven-survey inference time, ms per light curve",
                 HEADER + " | Speedup over v4 | Speedup over v4.1",
                 [timing(NAMES[k], g) for k, g in real.items()] + [timing("**Pooled**", all_real)])
    times = [f"{lab} {all_real[v+'_ms'].sum()/1000:.2f} s" for v, lab in zip(VERSIONS, LABELS)]
    out += ["Total elapsed time was " + ", ".join(times) + ". Times cover one warmed, synchronized "
            "inference pass on real inputs. Loading, warm-up, shuffled controls, the independent sample, "
            "scoring and uncertainty checks are excluded. V3 and v4 ran in one process. V4.1 and v4.2 "
            "ran in a second process, alternating order by survey. Small timing differences can reflect "
            "desktop load.", ""]
    diag = [(NAMES[k], g) for k, g in periodic.items()] + [("**Pooled**", pooled(periodic))]
    out += table("Detected and exact / harmonic recovery / candidate recall (%)", HEADER,
                 [describe(k, g, lambda d, v: f"{pct((d[v+'_detected'] > .5) & d[v+'_exact'])} / "
                           f"{pct(d[v+'_harmonic'])} / {pct(d[v+'_searched'])}") for k, g in diag])
    out += table("Detection AUC / false positives", HEADER, controls)
    out += [f"At p_detected > 0.5 the false positives among {len(all_null):,} controls were "
            + ", ".join(f"{label} {(all_null[v+'_detected'] > .5).sum()}" for v, label in zip(VERSIONS, LABELS))
            + ".", ""]
    out += table("Split consistency, median absolute z / within two sigma (%)", HEADER, split)
    out += ["These are common correctly recovered stars with usable halves. All versions use the "
            "same raw observations, v3 initial frequency, Fourier solutions and resampling widths. "
            "This diagnostic isolates local fitting and excludes neural widths and mode selection.", "",
            "## Runtime and file fingerprints", "", "```json", (root / "config.json").read_text(), "```", ""]
    return "\n".join(out), mira, fresh

def figure(original, fresh):
    """Show the direction of each change even for one-star differences."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, muted, teal, red = "#17334a", "#516980", "#007265", "#A33C27"
    fig = plt.figure(figsize=(11, 6), facecolor="white")
    fig.text(.035, .92, "Mira period recovery", color=ink, fontsize=19, weight="bold")
    fig.text(.035, .86, "Stars within 1% of the catalogue period   ·   Changes relative to v4.1",
             fontsize=11, color=muted)
    for j, (title, samples) in enumerate([("Original benchmark", original), ("Independent stars", fresh)]):
        top = .77 - j * .37
        fig.text(.035, top, title, color=ink, fontsize=12, weight="bold")
        for k, lab in enumerate(["Stars", *LABELS, "Gained", "Lost", "Net"]):
            fig.text(.345 + k*.084, top, lab, color=teal if lab == "v4.2" else muted,
                     weight="bold", fontsize=10, ha="center")
        groups = [(NAMES[k], g) for k, g in samples.items()] + [("Combined", pooled(samples))]
        for i, (name, g) in enumerate(groups):
            y = top - (i+1)*.069
            if i == 3:
                fig.add_artist(Rectangle((.027, y-.016), .935, .058,
                                         transform=fig.transFigure, color="#EDF4F6", zorder=-1))
            fig.text(.035, y, name, fontsize=11, color=ink, weight="bold" if i == 3 else "normal")
            wins = (g.v42_exact & ~g.v41_exact).sum()
            losses = (g.v41_exact & ~g.v42_exact).sum()
            net = wins-losses
            values = [len(g), *(g[v+"_exact"].sum() for v in VERSIONS), wins, losses,
                      f"{net:+d}" if net else "0"]
            for k, value in enumerate(values):
                color = ink
                if k == 4 or (k == 5 and wins) or (k == 7 and net > 0):
                    color = teal
                if (k == 6 and losses) or (k == 7 and net < 0):
                    color = red
                fig.text(.345 + k*.084, y, str(value), fontsize=11, color=color, ha="center",
                         weight="bold" if k in (4, 7) or i == 3 else "normal")
    fig.text(.035, .04, "The independent sample uses different stars. It is excluded from the seven-survey totals.",
             fontsize=10, color=muted)
    fig.savefig("figures/v42_miras.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/benchmark_v42"))
    text, original, fresh = summarize(parser.parse_args().root)
    Path("results/tables_v42.md").write_text(text, encoding="utf-8")
    figure(original, fresh)
