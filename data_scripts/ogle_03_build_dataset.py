"""Build the long-format OGLE validation parquet from the locally cached varchive curves.

Per source and band (OGLE-IV only, the unit chosen in ``ogle_01``):
  * keep epochs with ``detected``, finite time / mag / mag_err, ``mag_err > 0`` and
    ``0 < mag < 30``;
  * keep epochs inside the OGLE-IV window (``T_MIN`` .. ``T_MAX`` BJD_TDB); a few published
    files carry placeholder epochs (e.g. HJD-2450000 = 0.0) that fall outside;
  * drop exact duplicate (time, mag, mag_err) rows; sort by time;
  * drop V when it has < MIN_BAND points; drop the source when I has < MIN_I points.
No sigma clipping, no zero-point corrections, no merging across OGLE phases.

``time`` is varchive's ``bjd_tdb`` (full BJD_TDB, days). ``hjd`` is OGLE's published
heliocentric JD (UTC-based), normalised to full JD (published files use either
HJD-2450000 or full HJD, per file).

Writes ``<out_dir>/ogle_validation.parquet`` and ``<out_dir>/ogle_validation_summary.json``;
prints Markdown tables for the README.

Usage::

    python -I ogle_03_build_dataset.py <targets.csv> <cache_dir> <out_dir> [<selection_stats.json>]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

MIN_I = 50
MIN_BAND = 5
T_MIN, T_MAX = 2455197.5, 2461335.5      # 2010-01-01 .. 2026-10-23 (OGLE-IV started 2010-03)
FOURIER_K = 6
CLASS_ORDER = ["RRab", "RRc", "DCEP_F", "DCEP_1O", "T2CEP", "ACEP", "DSCT", "ECL_C", "ECL_D",
               "ELL", "MIRA", "ROT"]
FIELD_ORDER = ["BLG", "GD", "LMC", "SMC", "GAL"]
PERIOD_KIND = {"ECL_C": "orbital", "ECL_D": "orbital", "ELL": "orbital", "MIRA": "primary",
               "ROT": "primary"}
LIST_COLS = ["time", "mag", "mag_err", "hjd"]


def fourier_r2(t: np.ndarray, y: np.ndarray, e: np.ndarray, period: float, k: int) -> float:
    """Weighted R^2 of a k-harmonic Fourier series at `period` (a label-sanity diagnostic)."""
    if len(t) < 2 * k + 5 or not np.isfinite(period) or period <= 0:
        return float("nan")
    ph = 2 * np.pi * ((t - t[0]) / period)
    cols = [np.ones_like(t)]
    for j in range(1, k + 1):
        cols += [np.cos(j * ph), np.sin(j * ph)]
    X = np.column_stack(cols)
    w = 1.0 / e
    beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    r = (y - X @ beta) * w
    ybar = np.sum(y * w ** 2) / np.sum(w ** 2)
    tot = ((y - ybar) * w) ** 2
    return float(1.0 - np.sum(r ** 2) / np.sum(tot)) if np.sum(tot) > 0 else float("nan")


def clean(x: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n0 = len(x)
    ok = (x["detected"].fillna(False).astype(bool) & np.isfinite(x["bjd_tdb"]) & np.isfinite(x["mag"])
          & np.isfinite(x["mag_err"]) & (x["mag_err"] > 0) & (x["mag"] > 0) & (x["mag"] < 30))
    n_bad = int((~ok).sum())
    x = x[ok]
    tok = (x["bjd_tdb"] >= T_MIN) & (x["bjd_tdb"] <= T_MAX)
    n_time = int((~tok).sum())
    x = x[tok]
    nd = len(x)
    x = x.drop_duplicates(["bjd_tdb", "mag", "mag_err"])
    n_dup = nd - len(x)
    x = x.sort_values("bjd_tdb", kind="stable")
    n_same_t = int(x["bjd_tdb"].duplicated().sum())
    return x, {"n_det_raw": n0, "n_drop_bad": n_bad, "n_drop_time": n_time, "n_drop_dup": n_dup,
               "n_same_time": n_same_t}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", type=Path)
    ap.add_argument("cache_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("selection_stats", type=Path, nargs="?")
    a = ap.parse_args()
    t0 = time.time()

    tg = pd.read_csv(a.targets, keep_default_na=True)
    files = sorted(glob.glob(str(a.cache_dir / "*.parquet")))
    need = set(pd.concat([tg["chunk_I"], tg["chunk_V"]]).dropna())
    have = {os.path.basename(f) for f in files}
    if need - have:
        sys.exit(f"missing cached chunks: {len(need - have)} (run ogle_02 first)")
    lc = pd.concat([pd.read_parquet(f) for f in files if os.path.basename(f) in need], ignore_index=True)
    lc = lc[lc["series"] == "iv"]
    groups = {k: g for k, g in lc.groupby(["native_id", "band"], sort=False)}
    print(f"{len(lc)} cached epochs, {len(groups)} (star, band) units, {time.time() - t0:.1f}s")

    rows, dropped, tdiff = [], [], []
    for _, s in tg.iterrows():
        sid = s["source_id"]
        per_band = {}
        for band in ("I", "V"):
            if pd.isna(s.get(f"chunk_{band}")):
                continue
            g = groups.get((sid, band))
            if g is None:
                continue
            x, q = clean(g)
            per_band[band] = (x, q)
        if "I" not in per_band or len(per_band["I"][0]) < MIN_I:
            dropped.append({"source_id": sid, "class_label": s["class_label"], "field": s["field"],
                            "reason": "I < 50 after cleaning" if "I" in per_band else "no I curve",
                            "n_I": len(per_band["I"][0]) if "I" in per_band else 0})
            continue
        xI = per_band["I"][0]
        r2 = fourier_r2(xI["bjd_tdb"].to_numpy(float), xI["mag"].to_numpy(float),
                        xI["mag_err"].to_numpy(float), float(s["period"]), FOURIER_K)
        bands = [b for b in ("I", "V") if b in per_band and len(per_band[b][0]) >= MIN_BAND]
        for band in bands:
            x, q = per_band[band]
            t = x["bjd_tdb"].to_numpy(float)
            m = x["mag"].to_numpy(float)
            e = x["mag_err"].to_numpy(float)
            h = x["hjd"].to_numpy(float)
            h = np.where(h < 1e6, h + 2450000.0, h)
            dts = (t - h) * 86400.0
            tdiff.append({"field": s["field"], "band": band, "median": float(np.median(dts)),
                          "min": float(np.min(dts)), "max": float(np.max(dts))})
            med = float(np.median(m))
            w = 1.0 / e ** 2
            wmean = float(np.sum(w * m) / np.sum(w))
            cat_mag = s["ogle_mag_i"] if band == "I" else s["ogle_mag_v"]
            cat_mag = float(cat_mag) if pd.notna(cat_mag) else float("nan")
            rows.append({
                "source_id": sid, "set": "periodic", "class_label": s["class_label"],
                "period": float(s["period"]), "period_source": s["period_source"],
                "field": s["field"], "ra": float(s["ra"]), "dec": float(s["dec"]), "band": band,
                "n_det": int(len(t)), "baseline": float(t[-1] - t[0]),
                "time": t, "mag": m, "mag_err": e, "hjd": h,
                "n_cycles": float((t[-1] - t[0]) / float(s["period"])),
                "period_kind": PERIOD_KIND.get(s["class_label"], "pulsation"),
                "subtype": s["subtype"] if pd.notna(s["subtype"]) else None,
                "ogle_table": s["ogle_table"], "series": "OGLE-IV", "bands": ",".join(bands),
                "sel_tier": s["sel_tier"], "l": float(s["l"]), "b": float(s["b"]), "sky_cell": s["cell"],
                "period_err": s["ogle_period_err"], "period_2": s["ogle_period_2"],
                "period_3": s["ogle_period_3"], "t0_bjd_tdb": s["ogle_t0_bjd_tdb"],
                "t0_kind": s["ogle_t0_kind"] if pd.notna(s["ogle_t0_kind"]) and s["ogle_t0_kind"] != "" else None,
                "cat_amp_i": s["ogle_amp_i"], "cat_mag_i": s["ogle_mag_i"], "cat_mag_v": s["ogle_mag_v"],
                "cat_mag": cat_mag, "median_mag": med,
                "mag_offset": med - cat_mag if np.isfinite(cat_mag) else float("nan"),
                "mag_std_robust": float(1.4826 * np.median(np.abs(m - med))),
                "mag_err_median": float(np.median(e)),
                "chi2_red_const": float(np.sum(w * (m - wmean) ** 2) / max(len(m) - 1, 1)),
                "fourier_r2_I": r2,
                "bjd_minus_hjd_s": float(np.median(dts)),
                **q,
                "n_det_ogle3_band": s.get(f"n_det_ogle3_{band}"), "n_det_ogle2_band": s.get(f"n_det_ogle2_{band}"),
                "varchive_chunk": s[f"chunk_{band}"], "ogle_tarball": s[f"tarball_{band}"],
            })
    df = pd.DataFrame(rows)
    for c in ("n_det_ogle3_band", "n_det_ogle2_band"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in ("period_err", "period_2", "period_3", "t0_bjd_tdb", "cat_amp_i", "cat_mag_i", "cat_mag_v"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    list_cols = LIST_COLS
    scalar = pa.Table.from_pandas(df.drop(columns=list_cols), preserve_index=False)
    tbl = scalar
    for c in list_cols:
        arr = pa.array([np.asarray(v, dtype=np.float64) for v in df[c]], type=pa.list_(pa.float64()))
        tbl = tbl.append_column(c, arr)
    order = ["source_id", "set", "class_label", "period", "period_source", "field", "ra", "dec", "band",
             "n_det", "baseline", "time", "mag", "mag_err", "hjd"]
    tbl = tbl.select(order + [c for c in tbl.column_names if c not in order])
    tbl = tbl.replace_schema_metadata({**(tbl.schema.metadata or {}),
                                       b"ogle_validation": json.dumps({
                                           "description": "OGLE-IV OCVS V/I validation set (periodic only); "
                                                          "curves and periods from varchive staging (read-only)",
                                           "time": "BJD_TDB (full JD, days)", "built_utc":
                                               time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}).encode()})
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = a.out_dir / "ogle_validation.parquet"
    pq.write_table(tbl, out_pq, compression="zstd")

    # ---------------- summaries
    src = df.drop_duplicates("source_id")
    summ: dict = {"n_rows": int(len(df)), "n_sources": int(src["source_id"].nunique()),
                  "dropped": dropped, "file_mb": round(out_pq.stat().st_size / 1e6, 1)}
    cls_tab = []
    for cl in CLASS_ORDER:
        d = df[df["class_label"] == cl]
        s_ = d.drop_duplicates("source_id")
        nI = d[d.band == "I"]["n_det"]
        nV = d[d.band == "V"]["n_det"]
        cls_tab.append({"class": cl, "targeted": int((tg["class_label"] == cl).sum()), "kept": int(len(s_)),
                        **{f: int((s_["field"] == f).sum()) for f in FIELD_ORDER},
                        "with I": int((d.band == "I").sum()), "with V": int((d.band == "V").sum()),
                        "median n_det I / V": f"{int(np.median(nI)) if len(nI) else 0} / {int(np.median(nV)) if len(nV) else 0}",
                        "period range (d)": f"{s_['period'].min():.4g} - {s_['period'].max():.4g}",
                        "median fourier_r2_I": round(float(s_["fourier_r2_I"].median()), 3)})
    cls_df = pd.DataFrame(cls_tab)
    summ["per_class"] = cls_tab
    band_tab = []
    for grp, d in [("ALL", df)] + [(f, df[df.field == f]) for f in FIELD_ORDER]:
        for band in ("I", "V"):
            x = d[d.band == band]
            if len(x) == 0:
                continue
            band_tab.append({"field": grp, "band": band, "rows": int(len(x)),
                             "median n_det": int(np.median(x["n_det"])),
                             "10th-90th pct n_det": f"{int(np.percentile(x['n_det'], 10))} - {int(np.percentile(x['n_det'], 90))}",
                             "median baseline (d)": int(np.median(x["baseline"])),
                             "median err (mag)": round(float(np.median(x["mag_err_median"])), 3)})
    band_df = pd.DataFrame(band_tab)
    summ["per_band"] = band_tab
    td = pd.DataFrame(tdiff)
    summ["bjd_minus_hjd_s"] = {f: {"median": round(float(g["median"].median()), 2), "min": round(float(g["min"].min()), 2),
                                   "max": round(float(g["max"].max()), 2)} for f, g in td.groupby("field")}
    summ["cleaning"] = {k: int(df[k].sum()) for k in ("n_det_raw", "n_drop_bad", "n_drop_time", "n_drop_dup", "n_same_time")}
    summ["cleaning_rows_affected"] = {k: int((df[k] > 0).sum()) for k in ("n_drop_bad", "n_drop_time", "n_drop_dup", "n_same_time")}
    summ["v_present"] = int((df.band == "V").sum())
    summ["v_dropped_lt5"] = int(sum(1 for _, s in tg.iterrows() if pd.notna(s["chunk_V"])) - (df.band == "V").sum())
    summ["time_span_bjd_tdb"] = [float(df["time"].map(np.min).min()), float(df["time"].map(np.max).max())]
    summ["mag_offset_gt_0p5"] = {f"{k[0]}|{k[1]}": int(v) for k, v in
                                 df[df["mag_offset"].abs() > 0.5].groupby(["class_label", "band"]).size().items()}
    summ["n_cycles_lt_2"] = {f"{k[0]}|{k[1]}": int(v) for k, v in
                             df[df["n_cycles"] < 2].groupby(["class_label", "band"]).size().items()}
    summ["n_cycles_lt_2_I"] = int(((df["n_cycles"] < 2) & (df["band"] == "I")).sum())
    summ["fourier_r2_I_lt_0p3"] = {k: int(v) for k, v in
                                   src[src["fourier_r2_I"] < 0.3].groupby("class_label").size().items()}
    if a.selection_stats and a.selection_stats.exists():
        summ["selection"] = json.loads(a.selection_stats.read_text(encoding="utf-8"))
    with open(a.out_dir / "ogle_validation_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summ, fh, indent=1, default=str)

    print(f"wrote {out_pq} ({summ['file_mb']} MB): {len(df)} rows, {summ['n_sources']} sources, "
          f"{time.time() - t0:.1f}s")
    print("\n" + md_table(cls_df))
    print("\n" + md_table(band_df))
    print("\nBJD_TDB - HJD (s):", json.dumps(summ["bjd_minus_hjd_s"]))
    print("cleaning:", summ["cleaning"], summ["cleaning_rows_affected"])
    print("dropped:", dropped)
    print("V dropped (<5):", summ["v_dropped_lt5"], " time span:", summ["time_span_bjd_tdb"])
    print("|mag_offset|>0.5:", summ["mag_offset_gt_0p5"], " r2<0.3:", summ["fourier_r2_I_lt_0p3"])
    print("n_cycles<2:", summ["n_cycles_lt_2"])


if __name__ == "__main__":
    sys.exit(main())
