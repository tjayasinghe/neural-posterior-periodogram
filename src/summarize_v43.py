"""Validate the seven paired runs and generate the v4.3 tables, audit JSON and figure."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_classical_v42 import SURVEYS, hits, table, validate

LABEL = dict(v43="v4.3", v42="v4.2", GLS="GLS", MHAOV="MHAOV", PDM="PDM", CE="CE")
NPP = ("v42", "v43")
SHORT = (*LABEL, "v43_one", "v42_one")


def durations(values, count):
    x = np.asarray(values, dtype=float)
    if x.shape != (count,) or not (np.isfinite(x) & (x > 0)).all():
        raise ValueError("Missing or invalid timing measurements")
    return x


def audit(d, record, name):
    validate(d, name)
    for key in NPP:
        for field in (key, key+"_repeat", key+"_err"):
            if not (np.isfinite(d[field]) & d[field].gt(0)).all():
                raise ValueError(f"Invalid {field} on {name}")
        d[key+"_s"] = durations(record["seconds"][key], 2).mean()/len(d)
    short = record["short"]
    ids = short["indices"]
    if len(set(ids)) != 8 or len(ids) != 8 or min(ids) < 0 or max(ids) >= len(d):
        raise ValueError(f"Invalid short sample for {name}")
    for key in SHORT:
        durations(short["ms"][key], 3)
        flags = np.asarray(short["matches"][key])
        if flags.shape != (3, 8) or flags.dtype != bool:
            raise ValueError(f"Invalid repeat scores for {key} on {name}")
    return d


def summary(d):
    a, b = hits(d, "v42"), hits(d, "v43")
    old = hits(d, "NPP")
    mira = d.type.str.upper().isin(["MIRA", "LPV_MIRA"])
    delta = (d.v43_err/d.v42_err - 1).abs()
    return dict(n=len(d), exact={m: int(hits(d, m).sum()) for m in LABEL},
                harmonic={m: int(hits(d, m, True).sum()) for m in LABEL},
                ms={m: float(d[m+"_s"].mean()*1000) for m in LABEL},
                gained=int((b & ~a).sum()), lost=int((a & ~b).sum()),
                prior_changes=int((a != old).sum()),
                archived_gained=int((b & ~old).sum()), archived_lost=int((old & ~b).sum()),
                repeat_hits={m: int(hits(d, m+"_repeat").sum()) for m in NPP},
                detected_hits={m: int((hits(d, m) & d[m+"_pd"].gt(.5)).sum()) for m in NPP},
                mira=dict(n=int(mira.sum()), v42=int((a & mira).sum()), v43=int((b & mira).sum()),
                          lost=int((mira & a & ~b).sum())),
                repeat_changes={m: int((hits(d, m) != hits(d, m+"_repeat")).sum()) for m in NPP},
                view_changes=int((d.v42_view != d.v43_view).sum()),
                detection_changes=int(((d.v42_pd > .5) != (d.v43_pd > .5)).sum()),
                secondary_count_changes=int((d.v42_sec != d.v43_sec).sum()),
                order_changes=int((d.v42_h != d.v43_h).sum()),
                period_delta_gt_1pct=int(((d.v43/d.v42-1).abs() > .01).sum()),
                relative_error_change_quantiles=delta.quantile([.5, .95, .99, 1.]).to_dict())


def short_summary(records):
    medians = {k: np.median(durations(records["ms"][k], 3)) for k in SHORT}
    changes = {}
    for suffix in ("", "_one"):
        a, b = [np.array(records["matches"][m+suffix]) for m in NPP]
        changes["single" if suffix else "eight"] = dict(gained=int((b & ~a).sum()),
                                                         lost=int((a & ~b).sum()))
    return medians, changes


def report(groups, short, changes, records):
    lines = ["# NPP v4.3 benchmark", "", "[Methods and interpretation](../V43.md) · "
             "[Round timings and checks](benchmark_v43.json)", "",
             "The first pass supplies periods. An exact hit is within 1% of the catalogue "
             "period. Every input counts, including missing predictions. CE denotes conditional entropy.", ""]
    header = ["Survey", "N", *LABEL.values()]
    for field, title in [("exact", "Exact recovery, hits (%)"), ("harmonic", "Including harmonic matches (%)")]:
        def rate(s, k):
            pct = 100*s[field][k]/s["n"]
            return f"{s[field][k]:,} ({pct:.2f})" if field == "exact" else f"{pct:.2f}"
        lines += table(title, header, [[label, s["n"], *(rate(s, k) for k in LABEL)]
                                       for label, s in groups.items()])
    lines += table("Full survey, mean milliseconds per input", [*header, "v4.2 / v4.3"],
                   [[label, s["n"], *(f"{s['ms'][k]:.2f}" for k in LABEL),
                     f"{s['ms']['v42']/s['ms']['v43']:.2f}×"] for label, s in groups.items()])
    lines += ["Both NPP versions ran twice in opposite order. Classical columns use the "
              "[previous full GPU pass](classical_v42.md) on the matched inputs. "
              "Pooled times weight surveys by their input counts. Host load varied.", ""]
    lines += table("Paired checks, number of stars",
                   ["Survey", "Gained", "Lost", "v4.2 repeat flips", "v4.3 repeat flips", "Detection flips",
                    "View changes", "Order changes", "Secondary count changes"],
                   [[label, s["gained"], s["lost"], *s["repeat_changes"].values(), s["detection_changes"],
                     s["view_changes"], s["order_changes"], s["secondary_count_changes"]]
                    for label, s in groups.items()])
    lines += ["Gains and losses compare exact hits on the same stars. Repeat flips compare "
              "the two passes within each version. Detection uses a threshold of 0.5. "
              "Order is the harmonic order of the selected mode.", ""]
    lines += table("Repeat recovery and comparison with the archived v4.2 run",
                   ["Survey", "v4.2 repeat", "v4.3 repeat", "v4.3 gained vs archive",
                    "v4.3 lost vs archive", "Detected hits v4.2", "Detected hits v4.3"],
                   [[label, *s["repeat_hits"].values(), s["archived_gained"], s["archived_lost"],
                     *s["detected_hits"].values()] for label, s in groups.items()])
    lines += ["Repeat columns count exact hits on the second full inference pass. "
              "The remaining columns use the first pass. Detected hits require both "
              "an exact period and a detection score above 0.5.", ""]
    lines += table("Eight inputs per call, median milliseconds per input",
                   ["Survey", *LABEL.values(), "v4.2 / v4.3"],
                   [[label, *(f"{s[k]:.2f}" for k in LABEL), f"{s['v42']/s['v43']:.2f}×"]
                    for label, s in short.items()])
    lines += table("Single calls and short-batch accuracy checks",
                   ["Survey", "v4.3 ms", "v4.2 ms", "v4.2 / v4.3", "Single +/−", "Eight +/−"],
                   [[label, f"{s['v43_one']:.2f}", f"{s['v42_one']:.2f}",
                     f"{s['v42_one']/s['v43_one']:.2f}×",
                     *(f"{changes[label][n]['gained']}/{changes[label][n]['lost']}" for n in ("single", "eight"))]
                    for label, s in short.items()])
    lines += ["Each survey uses the same eight stars in three rotated rounds. Times are the "
              "median of three round means. Single calls process those eight stars separately. "
              "Classical methods always run one star at a time. The last two columns count "
              "v4.3 gains and losses across all 24 paired predictions per survey. "
              "These repetitions are timing checks on a subset of the full sample.", ""]
    rows = []
    for key, label in SURVEYS.items():
        record = records[key]
        ms = record["short"]["ms"]
        row = [label]
        for suffix in ("_one", ""):
            x, y = (np.asarray(ms[k+suffix]) for k in NPP)
            row.extend([f"{v.min():.1f}–{v.max():.1f}" for v in (x, y)])
            row.append(f"{(y < x).sum()}/3")
        rows.append(row)
    lines += table("Short-call ranges, milliseconds per input",
                   ["Survey", "Single v4.2", "Single v4.3", "v4.3 faster", "Eight v4.2",
                    "Eight v4.3", "v4.3 faster"], rows)
    lines += ["Ranges span the three round means. Each faster column counts rounds where "
              "v4.3 took less time than v4.2 on that survey. The medians above can mask "
              "variation in CPU load on the shared desktop.", ""]
    counts = np.array([[[sum(r) for r in records[k]["short"]["matches"][m]] for m in LABEL]
                       for k in SURVEYS])
    rows = [[label, *counts[i, :, 0]] for i, label in enumerate(SURVEYS.values())]
    rows.extend([[f"All 56, round {i+1}", *counts[:, :, i].sum(0)] for i in range(3)])
    lines += table("Fresh six-method check, exact hits on the short sample",
                   ["Survey", *LABEL.values()], rows)
    lines += ["The survey rows show the first round on eight stars each. The last three "
              "rows repeat the comparison on the same 56 stars. The sample is too small "
              "and deliberately stratified by workload to estimate survey-wide recovery.", ""]
    return "\n".join(lines)


def figure(groups, short, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, muted, teal, amber = "#132e45", "#506577", "#006f68", "#9c4e13"
    fig = plt.figure(figsize=(14, 6.1), facecolor="white")

    def label(x, y, value, size=11, color=ink, bold=False, align="left"):
        fig.text(x, y, value, color=color, fontsize=size, ha=align, va="center",
                 weight="bold" if bold else "normal")

    def box(x, y, width, height, color):
        fig.add_artist(Rectangle((x, y), width, height, facecolor=color,
                                 transform=fig.transFigure, zorder=-1))

    label(.03, .918, "NPP v4.3   /   Period recovery and inference speed", 20, bold=True)
    label(.03, .844, f"{groups['Pooled']['n']:,} catalogue periods     •     NVIDIA GeForce RTX 5070 Ti"
          "     •     Same weights and 30 bootstrap draws", 11, muted)
    label(.173, .747, "Within 1% of catalogue period", 12, teal, True)
    label(.518, .747, "Speed relative to v4.2", 12, teal, True)
    label(.03, .686, "Survey", 10, muted, True)
    for x, name in zip((.20, .28, .407), ("v4.3", "v4.2", "Best classical")):
        label(x, .686, name, 10, muted, True, "center")
    positions = (.518, .676, .834)
    peak = max([s["ms"]["v42"]/s["ms"]["v43"] for s in groups.values()] +
               [s["v42"+suffix]/s["v43"+suffix] for s in short.values() for suffix in ("", "_one")])
    scale = max(2, int(np.ceil(peak)))
    for x, name in zip(positions, ("Single", "Eight", "Full survey")):
        label(x, .686, name, 10, muted, True)
    for i, (name, s) in enumerate(groups.items()):
        total = name == "Pooled"
        y = .62 - i*.066
        if total or name in ("TESS", "Rubin LSSTCam"):
            box(.021, y-.031, .957, .062, "#e8eef4" if total else "#edf7f4")
        label(.03, y, name, 11, ink, total)
        counts = s["exact"]
        classical = [m for m in LABEL if m not in NPP]
        best = max(classical, key=counts.get)
        winners = "/".join(m for m in classical if counts[m] == counts[best])
        for x, key in zip((.20, .28, .407), ("v43", "v42", best)):
            pct = f"{100*counts[key]/s['n']:.2f}%"
            label(x, y, pct if key != best else f"{winners}  {pct}", 10.5,
                  teal if key == "v43" else ink, total or key == "v43", "center")
        for j, x in enumerate(positions):
            if total and j != 2:
                label(x, y, "—", color=muted)
                continue
            m = s["ms"] if j == 2 else short[name]
            suffix = "_one" if j == 0 else ""
            ratio = m["v42"+suffix]/m["v43"+suffix]
            color = teal if ratio >= 1 else amber
            box(x, y-.008, .080, .016, "#d6e0e5")
            box(x, y-.008, .080*ratio/scale, .016, color)
            box(x+.080/scale, y-.015, .0011, .030, ink)
            label(x+.089, y, f"{ratio:.2f}×", 10.5, color, True)
    label(.03, .084, "Bars show v4.2 time divided by v4.3 time. The tick marks equal speed. "
          f"All bars use the same scale from 0 to {scale}×.", 10, muted)
    label(.03, .042, "Short calls use eight stars per survey in three rounds. NPP accuracy uses the first pass. "
          "Classical accuracy uses the earlier matched GPU run.", 10, muted)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/benchmark_v43"))
    args = parser.parse_args()
    full, records, short, changes = {}, {}, {}, {}
    conf = None
    for name, label in SURVEYS.items():
        rec = json.loads((args.root/f"{name}.json").read_text())
        config = rec.pop("config")
        if conf is not None and config != conf:
            raise ValueError("Benchmark configurations differ")
        conf = config
        full[label] = audit(pd.read_parquet(args.root/f"{name}.parquet"), rec, name)
        short[label], changes[label] = short_summary(rec["short"])
        records[name] = rec
    full["Pooled"] = pd.concat(full.values(), ignore_index=True)
    groups = {label: summary(d) for label, d in full.items()}
    path = Path("results")
    path.mkdir(exist_ok=True)
    (path/"benchmark_v43.md").write_text(report(groups, short, changes, records), encoding="utf-8")
    data = dict(config=conf, classical="runs/classical_v42", summary=groups, runs=records)
    (path/"benchmark_v43.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    Path("figures").mkdir(exist_ok=True)
    figure(groups, short, "figures/benchmark_v43.png")


if __name__ == "__main__":
    main()
