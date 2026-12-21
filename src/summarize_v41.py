"""Summarize v3, v4 and v4.1 using paired measurements from benchmark_v41.py."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_v4 import SURVEYS
from summarize_v4 import auc, pct, table


VERSIONS = ("v3", "v4", "v41")
NAMES = dict(ztf="ZTF", asassn="ASAS-SN", s82="Stripe 82", ogle="OGLE",
             gaia="Gaia", tess="TESS", lsst="Rubin LSSTCam")


def accuracy(name, p):
    scores = [f"{p[v + '_exact'].sum()} ({pct(p[v + '_exact'])})" for v in VERSIONS]
    gained = (p.v41_exact & ~p.v4_exact).sum()
    lost = (p.v4_exact & ~p.v41_exact).sum()
    return f"{name} | {len(p)} | " + " | ".join(scores) + f" | {gained} / {lost}"


def timing(name, g):
    ms = [g[v + "_ms"].mean() for v in VERSIONS]
    return (f"{name} | {len(g)} | " + " | ".join(f"{x:.2f}" for x in ms)
            + f" | {ms[1]/ms[2]:.2f}× | {100*(1-ms[2]/ms[1]):+.1f}%")


def figure(real, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, teal = "#19324a", "#00786c"
    names = list(real)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.subplots_adjust(left=.46, right=.91, top=.74, bottom=.12)
    fig.text(.035, .92, "Period recovery and inference time", size=18, weight="bold", color=ink)
    fig.text(.035, .858, "Top period within 1% of the catalogue   ·   Same GPU and 30 bootstrap draws",
             size=11, color=ink)
    fig.text(.035, .775, "Survey", size=10, color=ink, weight="bold")
    fig.text(.46, .775, "Milliseconds per light curve", size=10, color=ink, weight="bold")
    fig.text(.916, .775, "v4 / 4.1", size=10, color=ink, weight="bold")
    for j, (v, label, color) in enumerate(zip(VERSIONS, ("v3", "v4", "v4.1"), ("#75899d", "#d97840", teal))):
        x = .190 + .082 * j
        fig.text(x, .775, label, color=color, weight="bold", size=11)
        ms = [g[v + "_ms"].mean() for g in real.values()]
        ax.barh(y + .23*(j - 1), ms, .19, color=color)
        for i, (name, group) in enumerate(real.items()):
            pos = .74 - (i + .5)*.62/len(names)
            if not j:
                speedup = group.v4_ms.iloc[0] / group.v41_ms.iloc[0]
                fig.text(.035, pos, name, va="center", color=ink)
                fig.text(.916, pos, f"{speedup:.2f}×", va="center", color=teal, weight="bold")
            acc = group.loc[group.p_cat.notna(), v + "_exact"].mean()
            fig.text(x, pos, f"{acc:.1%}", color=teal if j == 2 else ink, va="center")
    ax.set_yticks([])
    ax.set_ylim(len(names)-.5, -.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe3ec")
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink, length=0)
    fig.text(.035, .03, "Speedup compares v4.1 with v4. Times include real nulls and exclude shuffled controls.",
             color=ink, size=9)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summarize(root):
    real, controls, split, detected, changes = {}, [], [], [], []
    for name in SURVEYS:
        d = pd.read_parquet(root / f"{name}.parquet")
        label = NAMES[name]
        real[label] = d
        p = d.loc[d.p_cat.notna()]
        null = d.loc[d.p_cat.isna()]
        if null.empty:
            null = pd.read_parquet(root / f"{name}_shuf.parquet")
            assert set(null.id) == set(d.id)
        for kind, g in null.groupby("set"):
            row = f"{label} | {kind} | {len(g)}"
            for v in VERSIONS:
                sc = v + "_detected"
                row += f" | {auc(p[sc], g[sc]):.4f} / {(g[sc] > .5).sum()}"
            controls.append(row)
        for group in (p, null):
            if not group.id.is_unique:
                raise ValueError(f"Repeated source IDs in {name}")
            for v in VERSIONS:
                values = group[[v + s for s in ("_ms", "_period", "_error")]].to_numpy()
                if not (np.isfinite(values).all() and (values > 0).all()
                        and group[v + "_detected"].between(0, 1).all()):
                    raise ValueError(f"Invalid prediction or timing in {name} for {v}")
                exact = (group[v + "_period"] / group.p_cat - 1).abs() <= .01
                if not np.array_equal(exact, group[v + "_exact"]):
                    raise ValueError(f"Incorrect recovery flags in {name} for {v}")
        row = f"{label} | {len(p)}"
        for v in VERSIONS:
            row += (f" | {pct((p[v + '_detected'] > .5) & p[v + '_exact'])}"
                    f" / {pct(p[v + '_harmonic'])} / {pct(p[v + '_searched'])}")
        detected.append(row)
        paired = p.dropna(subset=[v + "_split_z" for v in VERSIONS])
        row = f"{label} | {len(paired)}"
        for v in VERSIONS:
            z = paired[v + "_split_z"].abs()
            row += f" | {z.median():.2f} / {pct(z < 2)}"
        split.append(row)
        for kind, g in p[p.v4_exact != p.v41_exact].groupby("type"):
            changes.append(f"{label} | {kind} | {g.v41_exact.sum()} | {g.v4_exact.sum()}")
    all_rows = pd.concat(real.values(), ignore_index=True)
    figure(real, "figures/v41_benchmark.png")
    times = [all_rows[v + "_ms"].sum()/1000 for v in VERSIONS]
    rows = [accuracy(n, g[g.p_cat.notna()]) for n, g in real.items()]
    rows.append(accuracy("**All**", all_rows[all_rows.p_cat.notna()]))
    ogle = real["OGLE"]
    rows.append(accuracy("OGLE Miras only", ogle[ogle.type == "MIRA"]))
    out = ["# Paired comparison of NPP v3, v4 and v4.1", "",
           "Each version ran on the same survey inputs with catalogue fields hidden. The first "
           "table counts top periods within 1% of the catalogue, regardless of detection. "
           "The Mira subset is already included in OGLE. Gains and losses compare v4.1 to v4.", ""]
    out += table("Period recovery", "Survey | N | v3 hits (%) | v4 hits (%) | v4.1 hits (%) | Gained / lost", rows)
    out += table("Inference time in milliseconds per light curve",
                 "Survey | N | v3 | v4 | v4.1 | Speedup vs v4 | Time saved",
                 [timing(n, g) for n, g in real.items()] + [timing("**All**", all_rows)])
    out += [f"Full real-input times were {times[0]:.2f} s for v3, {times[1]:.2f} s for v4 and "
            f"{times[2]:.2f} s for v4.1. This includes real nulls and excludes shuffled controls, "
            "loading, warm-up, split checks and scoring. These are single passes on a shared desktop. "
            "The two baseline models ran together in a separate process from v4.1. The speedups "
            "are ratios of elapsed times, with no adjustment for hardware load.", ""]
    out += table("Exact and detected / harmonic match / recall across views (%)",
                 "Survey | N | v3 | v4 | v4.1", detected)
    out += ["Detection uses p_detected > 0.5. Recall uses half a frequency resolution element "
            "or 1% relative frequency with the original time span.", ""]
    out += table("Detection AUC / number of false positives", "Survey | Null | N | v3 | v4 | v4.1", controls)
    out += table("Split consistency, median absolute z / fraction within two sigma (%)",
                 "Survey | N | v3 | v4 | v4.1", split)
    out += ["The same raw halves of common correct stars are seeded at the v3 full-data frequency. "
            "This isolates local refinement using identical initial Fourier solutions, bootstrap draws "
            "and jackknife widths. It excludes mode selection and neural widths.", ""]
    out += table("Classes whose match counts changed relative to v4",
                 "Survey | Class | Gained | Lost", changes)
    out += ["## Run configuration", "", "```json", (root / "config.json").read_text(), "```", ""]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/benchmark_v41"))
    parser.add_argument("--out", type=Path, default=Path("results/tables_v41.md"))
    args = parser.parse_args()
    args.out.write_text(summarize(args.root), encoding="utf-8")
