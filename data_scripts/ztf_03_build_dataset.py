"""Build the long-format ZTF validation parquet from the cached IRSA responses.

Per source and band (zg -> g, zr -> r, zi -> i):
  * keep detections with catflags == 0, finite mag and magerr, magerr > 0;
  * a source usually has several oids per band (fields / CCD quadrants): keep the single
    oid with the most good detections (ties -> the oid closest to the target);
  * drop bands with < MIN_BAND good points, and drop the source entirely if its best band
    has < MIN_BEST good points.

Writes ``<out_dir>/ztf_validation.parquet`` (one row per source x band) and
``<out_dir>/ztf_validation_summary.json``; prints Markdown tables for the README.

Usage::

    python -I ztf_03_build_dataset.py <targets.csv> <raw_dir> <out_dir> [<selection_stats.json>]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

MIN_BEST = 50
MIN_BAND = 5
BANDS = {"zg": "g", "zr": "r", "zi": "i"}
USECOLS = ["oid", "hjd", "mjd", "mag", "magerr", "catflags", "filtercode", "ra", "dec",
           "field", "ccdid", "qid"]
CLASS_ORDER = ["EW", "EA", "RRab", "RRc", "Cep-I", "Cep-II", "DSCT", "BYDra", "RSCVn", "SR", "Mira",
               "QSO", "CONST"]


def catalogue_mag(row: pd.Series, band: str) -> float:
    for pre in ("chen_", "qso_", "s82_"):
        v = row.get(f"{pre}{band}mag")
        if v is not None and pd.notna(v):
            return float(v)
    return float("nan")


def process_source(tg: pd.Series, path: Path) -> tuple[list[dict], str]:
    lc = pd.read_csv(path, usecols=USECOLS, dtype={"oid": "int64", "filtercode": "string"})
    if len(lc) == 0:
        return [], "no_ztf_data"
    good = (lc["catflags"] == 0) & np.isfinite(lc["mag"]) & np.isfinite(lc["magerr"]) & (lc["magerr"] > 0)
    lc = lc[good & lc["filtercode"].isin(list(BANDS))]
    if len(lc) == 0:
        return [], "no_good_points"
    cosd = np.cos(np.radians(tg["dec"]))
    rows = []
    for fc, band in BANDS.items():
        b = lc[lc["filtercode"] == fc]
        if len(b) == 0:
            continue
        per_oid = b.groupby("oid").agg(n=("mag", "size"), ra=("ra", "median"), dec=("dec", "median"))
        per_oid["sep"] = 3600 * np.hypot((per_oid["ra"] - tg["ra"]) * cosd, per_oid["dec"] - tg["dec"])
        per_oid = per_oid.sort_values(["n", "sep"], ascending=[False, True])
        oid = int(per_oid.index[0])
        x = b[b["oid"] == oid].sort_values("mjd")
        n = len(x)
        if n < MIN_BAND:
            continue
        mjd = x["mjd"].to_numpy(float)
        cm = catalogue_mag(tg, band)
        m_, e_ = x["mag"].to_numpy(float), x["magerr"].to_numpy(float)
        med = float(np.median(m_))
        w = 1.0 / e_ ** 2
        wmean = float(np.sum(w * m_) / np.sum(w))
        rows.append({
            "band": band, "oid": oid, "n_det": n, "baseline": float(mjd[-1] - mjd[0]),
            "mjd": mjd, "hmjd": x["hjd"].to_numpy(float) - 2400000.5,
            "mag": x["mag"].to_numpy(float), "mag_err": x["magerr"].to_numpy(float),
            "median_mag": med, "cat_mag": cm, "mag_offset": med - cm if np.isfinite(cm) else np.nan,
            "mag_std_robust": float(1.4826 * np.median(np.abs(m_ - med))),
            "chi2_red_const": float(np.sum(w * (m_ - wmean) ** 2) / max(n - 1, 1)),
            "oid_sep_arcsec": float(per_oid["sep"].iloc[0]),
            "n_oids_band": int(len(per_oid)), "n_det_all_oids": int(per_oid["n"].sum()),
            "field": int(x["field"].mode().iloc[0]), "ccdid": int(str(x["ccdid"].mode().iloc[0]), 0),
            "qid": int(str(x["qid"].mode().iloc[0]), 0),
        })
    if not rows:
        return [], "no_band_with_min_points"
    if max(r["n_det"] for r in rows) < MIN_BEST:
        return [], f"best_band_lt_{MIN_BEST}"
    return rows, "kept"


def period_relation(p_ref, p_vsx, tol):
    p_ref = np.asarray(p_ref, float)
    p_vsx = np.asarray(p_vsx, float)
    out = np.full(len(p_ref), "", dtype=object)
    ok = np.isfinite(p_vsx) & (p_vsx > 0) & np.isfinite(p_ref) & (p_ref > 0)
    r = np.where(ok, p_vsx / np.where(ok, p_ref, 1.0), np.nan)
    out[ok] = "other"
    for lab, m in (("1x", 1.0), ("2x", 2.0), ("0.5x", 0.5)):
        out[ok & (np.abs(r / m - 1.0) <= tol)] = lab
    return out


def agreement(src: pd.DataFrame) -> dict:
    res = {}
    for name, sub in (("all_vsx_periods", src[src["vsx_period"].gt(0)]),
                      ("independent_vsx_periods", src[src["vsx_period_independent"].fillna(False).astype(bool)])):
        d = {"n": int(len(sub))}
        for tol in (0.01, 0.05):
            rel = pd.Series(period_relation(sub["chen_period"], sub["vsx_period"], tol))
            vc = rel.value_counts()
            d[f"tol{int(tol * 100)}pct"] = {k: int(vc.get(k, 0)) for k in ("1x", "2x", "0.5x", "other")}
        per = {}
        for lab in CLASS_ORDER:
            g = sub[sub["class_label"] == lab]
            if len(g) == 0:
                continue
            e = {"n": int(len(g))}
            for tol in (0.01, 0.05):
                vc = pd.Series(period_relation(g["chen_period"], g["vsx_period"], tol)).value_counts()
                e[f"tol{int(tol * 100)}pct"] = {k: int(vc.get(k, 0)) for k in ("1x", "2x", "0.5x", "other")}
            per[lab] = e
        d["per_class"] = per
        res[name] = d
    return res


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.0f}" if isinstance(v, float) else str(v))
                                       for v in r) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", type=Path)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("selection_stats", type=Path, nargs="?")
    a = ap.parse_args(argv)

    tg = pd.read_csv(a.targets, low_memory=False)
    out_rows, fate = [], {}
    t0 = time.time()
    for i, (_, t) in enumerate(tg.iterrows()):
        p = a.raw_dir / f"{t['source_id']}.csv.gz"
        if not p.exists():
            fate[t["source_id"]] = "not_downloaded"
            continue
        rows, why = process_source(t, p)
        fate[t["source_id"]] = why
        meta = t.to_dict()
        for r in rows:
            out_rows.append({**meta, **r})
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(tg)} sources parsed ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(out_rows)
    front = ["source_id", "set", "chen_class", "chen_period", "vsx_name", "vsx_type", "vsx_period",
             "ra", "dec", "band", "oid", "n_det", "baseline", "mjd", "mag", "mag_err", "hmjd",
             "class_label", "sel_tier", "vsx_period_independent", "vsx_period_relation", "vsx_copy_of_chen",
             "vsx_sep_arcsec", "vsx_oid", "vsx_epoch_hjd", "vsx_band", "vsx_max", "vsx_min",
             "median_mag", "cat_mag", "mag_offset", "mag_std_robust", "chi2_red_const", "oid_sep_arcsec", "n_oids_band", "n_det_all_oids",
             "field", "ccdid", "qid"]
    rest = [c for c in df.columns if c not in front and c != "pool_thin_k"]
    df = df[front + sorted(rest, key=lambda c: (not c.startswith("chen_"), not c.startswith("qso_"), c))]
    df["band"] = pd.Categorical(df["band"], ["g", "r", "i"])
    df = df.sort_values(["set", "class_label", "source_id", "band"], key=None).reset_index(drop=True)
    df["band"] = df["band"].astype(str)
    for c in ("vsx_period_independent", "vsx_copy_of_chen"):
        df[c] = df[c].astype("boolean")
    for c in ("vsx_oid", "chen_seq", "chen_ng", "chen_nr", "qso_vizier_recno", "s82_vizier_recno",
              "s82_nep", "s82_ng", "s82_nr", "s82_ni"):
        if c in df:
            df[c] = df[c].astype("Int64")

    # explicit Arrow schema for the list columns; everything else inferred
    list_cols = ["mjd", "mag", "mag_err", "hmjd"]
    scalar = pa.Table.from_pandas(df.drop(columns=list_cols), preserve_index=False)
    tbl = scalar
    for c in list_cols:
        arr = pa.array([np.asarray(v, dtype=np.float64) for v in df[c]], type=pa.list_(pa.float64()))
        pos = front.index(c)
        tbl = tbl.add_column(min(pos, tbl.num_columns), c, arr)
    meta = {"description": "ZTF DR24 multi-band validation set: Chen+2020 periodic variables, DR16Q "
                           "quasars, Stripe 82 standard stars (see README.md)",
            "built": time.strftime("%Y-%m-%d")}
    tbl = tbl.replace_schema_metadata({**(tbl.schema.metadata or {}),
                                       b"ztf_validation": json.dumps(meta).encode()})
    out_pq = a.out_dir / "ztf_validation.parquet"
    pq.write_table(tbl, out_pq, compression="zstd")

    # ------------------------------------------------------------------ summary
    src = df.drop_duplicates("source_id")
    fates = pd.Series(fate).rename("fate").rename_axis("source_id").reset_index().merge(
        tg[["source_id", "set", "class_label"]], on="source_id")
    summ = {"built": time.strftime("%Y-%m-%d"), "n_rows": int(len(df)), "n_sources": int(len(src)),
            "fates": fates.groupby(["set", "fate"]).size().rename("n").reset_index().to_dict("records")}

    cls = (fates.assign(kept=fates["fate"].eq("kept"))
           .groupby(["set", "class_label"]).agg(targeted=("kept", "size"), kept=("kept", "sum")).reset_index())
    bands = df.pivot_table(index="source_id", columns="band", values="n_det", aggfunc="first")
    src = src.merge(bands.rename(columns=lambda b: f"has_{b}").notna().reset_index(), on="source_id")
    for b in ("g", "r", "i"):
        cls = cls.merge(src.groupby("class_label")[f"has_{b}"].sum().rename(f"with_{b}").reset_index(),
                        on="class_label", how="left")
    cls["order"] = cls["class_label"].map({c: i for i, c in enumerate(CLASS_ORDER)})
    cls = cls.sort_values("order").drop(columns="order")
    summ["per_class"] = cls.to_dict("records")

    epochs = (df.groupby(["set", "band"]).agg(rows=("n_det", "size"), median_n_det=("n_det", "median"),
                                              p10_n_det=("n_det", lambda s: s.quantile(0.1)),
                                              p90_n_det=("n_det", lambda s: s.quantile(0.9)),
                                              median_baseline_d=("baseline", "median")).reset_index())
    epochs_all = (df.groupby("band").agg(rows=("n_det", "size"), median_n_det=("n_det", "median"),
                                         p10_n_det=("n_det", lambda s: s.quantile(0.1)),
                                         p90_n_det=("n_det", lambda s: s.quantile(0.9)),
                                         median_baseline_d=("baseline", "median")).reset_index())
    epochs_all.insert(0, "set", "ALL")
    ep = pd.concat([epochs_all, epochs])
    ep["band"] = pd.Categorical(ep["band"], ["g", "r", "i"])
    ep = ep.sort_values(["set", "band"])
    summ["epochs"] = ep.astype({"band": str}).to_dict("records")

    per_src = src[src["set"] == "periodic"]
    summ["chen_vs_vsx_final"] = agreement(per_src)
    summ["mag_offset_gt_1mag_rows"] = int((df["mag_offset"].abs() > 1).sum())
    summ["oid_sep_gt_1arcsec_rows"] = int((df["oid_sep_arcsec"] > 1).sum())
    summ["mjd_range"] = [float(min(np.min(v) for v in df["mjd"])), float(max(np.max(v) for v in df["mjd"]))]
    if a.selection_stats and a.selection_stats.exists():
        summ["selection"] = json.loads(a.selection_stats.read_text())
    (a.out_dir / "ztf_validation_summary.json").write_text(json.dumps(summ, indent=1, default=str))

    print(f"\nwrote {out_pq}  ({len(df)} rows, {len(src)} sources, {out_pq.stat().st_size / 1e6:.1f} MB)")
    print("\n## fates\n" + md_table(fates.groupby(["set", "fate"]).size().rename("n").reset_index()))
    print("\n## per class\n" + md_table(cls))
    print("\n## epochs per band\n" + md_table(ep.round(0)))
    for name, d in summ["chen_vs_vsx_final"].items():
        t = pd.DataFrame([{"class": k, "n": v["n"], **{f"{kk}@1%": vv for kk, vv in v["tol1pct"].items()},
                           "1x@5%": v["tol5pct"]["1x"]} for k, v in d["per_class"].items()])
        tot = {"class": "ALL", "n": d["n"], **{f"{kk}@1%": vv for kk, vv in d["tol1pct"].items()},
               "1x@5%": d["tol5pct"]["1x"]}
        t = pd.concat([t, pd.DataFrame([tot])])
        print(f"\n## Chen vs VSX ({name})\n" + md_table(t))
    print(f"\nrows with |median mag - catalogue mag| > 1: {summ['mag_offset_gt_1mag_rows']};  "
          f"rows whose oid is > 1 arcsec from target: {summ['oid_sep_gt_1arcsec_rows']};  "
          f"MJD range {summ['mjd_range']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
