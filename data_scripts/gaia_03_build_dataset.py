"""Build the long-format Gaia DR3 G/BP/RP validation parquet from the extracted varchive curves.

Per source and band (G, BP, RP):
  * keep epochs with ``detected == True`` (varchive's adapter folds Gaia's per-band
    rejected_by_photometry / rejected_by_variability flags and a flux_over_error floor into it),
    finite ``mag`` and ``mag_err``, and ``mag_err > 0``;
  * drop exact duplicate epochs (a handful of DR3 sources are published three times);
  * time = varchive ``bjd_tdb`` (BJD in TDB, full JD); ``gaia_time`` (Gaia's own BJD(TCB) - 2455197.5)
    is kept alongside;
  * drop a BP/RP band with < MIN_BAND good epochs; drop the source if G has < MIN_G good epochs.

Writes ``<out_dir>/gaia_validation.parquet`` and ``<out_dir>/gaia_validation_summary.json`` and prints
Markdown tables for the README.

Usage::

    python -I gaia_03_build_dataset.py <targets.csv> <raw_dir> <out_dir> [<selection_stats.json>]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # trusted: our own data_scripts/ (python -I drops it)
sys.dont_write_bytecode = True                              # no __pycache__ next to the scripts

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from gaia_common import period_relation

MIN_G = 15
MIN_BAND = 5
BANDS = ["G", "BP", "RP"]
CLASS_ORDER = ["RRab", "RRc", "DCEP_F", "DCEP_1O", "T2CEP", "ACEP", "ECL", "LPV_MIRA", "LPV_SR",
               "DSCT", "ROT", "AGN", "CONST"]
GAIA_T0 = 2455197.5


def process_source(x: pd.DataFrame) -> tuple[list[dict], str]:
    rows = []
    for band in BANDS:
        b = x[x["band"] == band]
        n_pub = len(b)
        if n_pub == 0:
            continue
        good = b["detected"].fillna(False).astype(bool) & np.isfinite(b["mag"]) & np.isfinite(b["mag_err"]) \
            & (b["mag_err"] > 0)
        g = b[good].drop_duplicates(["gaia_time", "mag"]).sort_values("bjd_tdb")
        n = len(g)
        n_pub_unique = len(b.drop_duplicates(["gaia_time", "mag", "detected"]))
        if band == "G" and n < MIN_G:
            return [], f"G_lt_{MIN_G}"
        if n < MIN_BAND:
            continue
        t = g["bjd_tdb"].to_numpy(float)
        m = g["mag"].to_numpy(float)
        e = g["mag_err"].to_numpy(float)
        med = float(np.median(m))
        w = 1.0 / e ** 2
        wmean = float(np.sum(w * m) / np.sum(w))
        rows.append({
            "band": band, "n_det": n, "baseline": float(t[-1] - t[0]),
            "time": t, "mag": m, "mag_err": e, "gaia_time": g["gaia_time"].to_numpy(float),
            "n_epochs_published": n_pub_unique, "n_not_detected": int(n_pub_unique - n),
            "median_mag": med, "mag_std_robust": float(1.4826 * np.median(np.abs(m - med))),
            "amp_p05_p95": float(np.quantile(m, 0.95) - np.quantile(m, 0.05)),
            "chi2_red_const": float(np.sum(w * (m - wmean) ** 2) / max(n - 1, 1)),
            "median_mag_err": float(np.median(e)),
            "tcb_minus_tdb_s": float(np.median((g["gaia_time"].to_numpy(float) + GAIA_T0 - t) * 86400.0)),
        })
    if not any(r["band"] == "G" for r in rows):
        return [], "no_G"
    return rows, "kept"


def agreement(src: pd.DataFrame, indep_col: str) -> dict:
    res = {}
    subsets = (("all_vsx_periods", src[src["vsx_period"].gt(0)]),
               ("independent_vsx_periods", src[src[indep_col].fillna(False).astype(bool)]))
    for name, sub in subsets:
        d = {"n": int(len(sub))}
        for tol in (0.01, 0.05):
            vc = pd.Series(period_relation(sub["period"], sub["vsx_period"], tol)).value_counts()
            d[f"tol{int(tol * 100)}pct"] = {k: int(vc.get(k, 0)) for k in ("1x", "2x", "0.5x", "other")}
        per = {}
        for lab in CLASS_ORDER:
            g = sub[sub["class_label"] == lab]
            if len(g) == 0:
                continue
            e = {"n": int(len(g))}
            for tol in (0.01, 0.05):
                vc = pd.Series(period_relation(g["period"], g["vsx_period"], tol)).value_counts()
                e[f"tol{int(tol * 100)}pct"] = {k: int(vc.get(k, 0)) for k in ("1x", "2x", "0.5x", "other")}
            per[lab] = e
        d["per_class"] = per
        res[name] = d
    return res


def md_table(df: pd.DataFrame, fmt: str = "{:.0f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (fmt.format(v) if isinstance(v, float) else str(v))
                                       for v in r) + " |")
    return "\n".join(lines)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", type=Path)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("selection_stats", type=Path, nargs="?")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    tg = pd.read_csv(a.targets, low_memory=False, dtype={"gaia_id": "int64", "leaf_file": str})
    tg["native_id"] = tg["gaia_id"].astype(str)
    by_leaf = {leaf: g for leaf, g in tg.groupby("leaf_file")}
    out_rows, fate = [], {}
    t0 = time.time()
    for i, (leaf, g) in enumerate(sorted(by_leaf.items())):
        p = a.raw_dir / f"{leaf}.parquet"
        if not p.exists():
            for sid in g["source_id"]:
                fate[sid] = "not_extracted"
            continue
        lc = pq.read_table(p).to_pandas()
        lc["band"] = lc["band"].astype(str)
        lc["native_id"] = lc["native_id"].astype(str)
        groups = dict(tuple(lc.groupby("native_id")))
        for _, t in g.iterrows():
            x = groups.get(t["native_id"])
            if x is None or len(x) == 0:
                fate[t["source_id"]] = "no_curve_rows"
                continue
            rows, why = process_source(x)
            fate[t["source_id"]] = why
            meta = t.to_dict()
            for r in rows:
                out_rows.append({**meta, **r})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(by_leaf)} leaves parsed ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(out_rows)
    df["gold"] = df["set"].eq("periodic") & df["vsx_period_independent"].fillna(False).astype(bool) \
        & df["vsx_period_relation"].eq("1x")
    # recompute the relation from the stored periods (same 1% rule as the selection)
    rel = period_relation(df["period"], df["vsx_period"])
    assert (pd.Series(rel, index=df.index).where(df["set"].eq("periodic"), "") ==
            df["vsx_period_relation"].fillna("").where(df["set"].eq("periodic"), "")).all()
    df["vsx_period_relation"] = np.where(df["set"].eq("periodic"), rel, "")
    df["cat_mag"] = np.select([df["band"].eq("G"), df["band"].eq("BP"), df["band"].eq("RP")],
                              [df["gaia_g"], df["gaia_bp"], df["gaia_rp"]], np.nan)
    df["mag_offset"] = df["median_mag"] - df["cat_mag"]

    front = ["source_id", "set", "class_label", "period", "period_source", "gaia_period", "vsx_name", "vsx_type",
             "vsx_period", "vsx_period_independent", "vsx_period_relation", "gold", "ra", "dec", "band", "n_det",
             "baseline", "time", "mag", "mag_err", "gaia_time",
             "gaia_id", "sel_tier", "sos_table", "sos_type", "vsx_indep_class", "vsx_digit_match", "vsx_period_ndec",
             "vsx_period_provenance", "ecl_morph", "leaf",
             "n_epochs_published", "n_not_detected", "median_mag", "cat_mag", "mag_offset", "mag_std_robust",
             "amp_p05_p95", "chi2_red_const", "median_mag_err", "tcb_minus_tdb_s"]
    drop = {"native_id", "dist_m31_deg"}
    rest = [c for c in df.columns if c not in front and c not in drop]
    df = df[front + sorted(rest)]
    df["band"] = pd.Categorical(df["band"], BANDS)
    df["class_label"] = pd.Categorical(df["class_label"], CLASS_ORDER)
    df = df.sort_values(["set", "class_label", "source_id", "band"]).reset_index(drop=True)
    df["band"] = df["band"].astype(str)
    df["class_label"] = df["class_label"].astype(str)
    for c in ("vsx_period_independent", "vsx_digit_match", "lpv_is_cstar", "spurious_g", "spurious_bp",
              "spurious_rp"):
        if c in df:
            df[c] = df[c].map(lambda v: pd.NA if pd.isna(v) else str(v).lower() in ("true", "1", "1.0")) \
                .astype("boolean")
    for c in ("varchive_id", "vsx_oid", "vsx_period_ndec", "n_vsx_links", "link_candidates", "num_obs_g_fov"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")
    for c in [c for c in df.columns if c.endswith(("_n_epochs", "_n_detected", "_n_rejected", "_n_low_snr",
                                                     "_n_transits_published"))]:
        df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")
    obj_cols = [c for c in df.columns if df[c].dtype == object and c not in ("time", "mag", "mag_err", "gaia_time")]
    for c in obj_cols:
        df[c] = df[c].astype("string")

    list_cols = ["time", "mag", "mag_err", "gaia_time"]
    tbl = pa.Table.from_pandas(df.drop(columns=list_cols), preserve_index=False)
    for c in list_cols:
        arr = pa.array([np.asarray(v, dtype=np.float64) for v in df[c]], type=pa.list_(pa.float64()))
        tbl = tbl.add_column(min(front.index(c), tbl.num_columns), c, arr)
    meta = {"description": "Gaia DR3 G/BP/RP validation set: SOS periodic variables, classifier AGN, GAPS "
                           "constant stars; built read-only from varchive staging (see README.md)",
            "time": "bjd_tdb: BJD (TDB), full JD, from varchive; gaia_time = Gaia BJD(TCB) - 2455197.5",
            "built": time.strftime("%Y-%m-%d")}
    tbl = tbl.replace_schema_metadata({**(tbl.schema.metadata or {}), b"gaia_validation": json.dumps(meta).encode()})
    out_pq = a.out_dir / "gaia_validation.parquet"
    pq.write_table(tbl, out_pq, compression="zstd")

    # ------------------------------------------------------------------ summary
    src = df.drop_duplicates("source_id")
    fates = pd.Series(fate).rename("fate").rename_axis("source_id").reset_index().merge(
        tg[["source_id", "set", "class_label"]], on="source_id")
    summ = {"built": time.strftime("%Y-%m-%d"), "n_rows": int(len(df)), "n_sources": int(len(src)),
            "parquet_mb": round(out_pq.stat().st_size / 1e6, 1),
            "fates": fates.groupby(["set", "fate"]).size().rename("n").reset_index().to_dict("records")}
    cls = (fates.assign(kept=fates["fate"].eq("kept"))
           .groupby(["set", "class_label"]).agg(targeted=("kept", "size"), kept=("kept", "sum")).reset_index())
    piv = df.pivot_table(index="source_id", columns="band", values="n_det", aggfunc="first")
    s2 = src[["source_id", "class_label", "gold"]].merge(piv.reset_index(), on="source_id")
    agg = s2.groupby("class_label").agg(with_BP=("BP", lambda s: int(s.notna().sum())),
                                        with_RP=("RP", lambda s: int(s.notna().sum())),
                                        med_G=("G", "median"), med_BP=("BP", "median"), med_RP=("RP", "median"),
                                        gold=("gold", "sum")).reset_index()
    gmag = df[df["band"] == "G"].groupby("class_label")["median_mag"].median().rename("median_G_mag").reset_index()
    cls = cls.merge(agg, on="class_label", how="left").merge(gmag, on="class_label", how="left")
    cls["order"] = cls["class_label"].map({c: i for i, c in enumerate(CLASS_ORDER)})
    cls = cls.sort_values("order").drop(columns="order")
    summ["per_class"] = cls.to_dict("records")

    def ep_table(d, key):
        return d.groupby(key).agg(rows=("n_det", "size"), median_n_det=("n_det", "median"),
                                  p10_n_det=("n_det", lambda s: s.quantile(0.1)),
                                  p90_n_det=("n_det", lambda s: s.quantile(0.9)),
                                  median_baseline_d=("baseline", "median"),
                                  median_mag_err=("median_mag_err", "median")).reset_index()
    ep_all = ep_table(df, "band")
    ep_all.insert(0, "set", "ALL")
    ep = pd.concat([ep_all, ep_table(df, ["set", "band"])])
    ep["band"] = pd.Categorical(ep["band"], BANDS)
    ep = ep.sort_values(["set", "band"])
    summ["epochs"] = ep.astype({"band": str}).to_dict("records")

    per_src = src[src["set"] == "periodic"].copy()
    summ["gaia_vs_vsx"] = agreement(per_src, "vsx_period_independent")
    per_src["indep_varchive"] = per_src["vsx_period_provenance"].eq("independent")
    summ["gaia_vs_vsx_varchive_provenance"] = agreement(per_src, "indep_varchive")
    summ["gold_total"] = int(per_src["gold"].sum())
    summ["gold_if_varchive_provenance"] = int((per_src["indep_varchive"]
                                               & per_src["vsx_period_relation"].eq("1x")).sum())
    summ["vsx_indep_class_counts"] = per_src.groupby(["class_label", "vsx_indep_class"]).size() \
        .rename("n").reset_index().to_dict("records")
    summ["time_range_bjd_tdb"] = [float(min(np.min(v) for v in df["time"])), float(max(np.max(v) for v in df["time"]))]
    summ["gaia_time_range"] = [float(min(np.min(v) for v in df["gaia_time"])),
                               float(max(np.max(v) for v in df["gaia_time"]))]
    summ["tcb_minus_tdb_s"] = df["tcb_minus_tdb_s"].describe().round(3).to_dict()
    summ["mag_offset_gt_0p5_rows"] = int((df["mag_offset"].abs() > 0.5).sum())
    summ["null_noise"] = df[df["set"].isin(["agn", "const"])].groupby(["set", "band"]).agg(
        median_robust_sigma=("mag_std_robust", "median"), median_chi2_red=("chi2_red_const", "median"),
        median_mag_err=("median_mag_err", "median")).round(4).reset_index().to_dict("records")
    if a.selection_stats and a.selection_stats.exists():
        summ["selection"] = json.loads(a.selection_stats.read_text())
    (a.out_dir / "gaia_validation_summary.json").write_text(json.dumps(summ, indent=1, default=_json_default))

    print(f"\nwrote {out_pq}  ({len(df)} rows, {len(src)} sources, {out_pq.stat().st_size / 1e6:.1f} MB)")
    print("\n## fates\n" + md_table(fates.groupby(["set", "fate"]).size().rename("n").reset_index()))
    print("\n## per class\n" + md_table(cls, "{:.1f}"))
    print("\n## epochs per band\n" + md_table(ep, "{:.4g}"))
    for key in ("gaia_vs_vsx", "gaia_vs_vsx_varchive_provenance"):
        for name, d in summ[key].items():
            t = pd.DataFrame([{"class": k, "n": v["n"], **{f"{kk}@1%": vv for kk, vv in v["tol1pct"].items()},
                               "1x@5%": v["tol5pct"]["1x"]} for k, v in d["per_class"].items()])
            tot = {"class": "ALL", "n": d["n"], **{f"{kk}@1%": vv for kk, vv in d["tol1pct"].items()},
                   "1x@5%": d["tol5pct"]["1x"]}
            t = pd.concat([t, pd.DataFrame([tot])])
            print(f"\n## {key} ({name})\n" + md_table(t))
    print(f"\ngold {summ['gold_total']} (with varchive provenance as the independence flag: "
          f"{summ['gold_if_varchive_provenance']})")
    print(f"time range BJD_TDB {summ['time_range_bjd_tdb']}; gaia_time {summ['gaia_time_range']}; "
          f"TCB-TDB (s) {summ['tcb_minus_tdb_s']}")
    print(f"rows with |median - catalogue mean mag| > 0.5: {summ['mag_offset_gt_0p5_rows']}")
    print("null noise:", json.dumps(summ["null_noise"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
