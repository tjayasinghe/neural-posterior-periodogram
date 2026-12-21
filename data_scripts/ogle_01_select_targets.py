"""Select the OGLE validation targets from varchive's curated OGLE tables (read-only).

Inputs (all read-only, from the user's ``varchive`` project; nothing is downloaded):

* ``<varchive_ogle>/ogle_periods.parquet`` -- OGLE OCVS catalogue periods, one row per star,
  with the source table (``ogle_table``, e.g. ``lmc/rrlyr/RRab.dat``);
* ``<varchive_ogle>/sources/*.parquet`` -- one summary row per (star, band, series) fit unit,
  with the varchive chunk it lives in (same file name as the NAS curve chunk);
* ``<varchive_ogle>/arbitration.parquet`` -- which tarball wins for the 587 units OGLE
  publishes twice (``blg/ecl`` vs ``blg/short_period_ecl``).

Selection (seeded, deterministic):

1. Map catalogue tables to harmonised classes (``CLASS_RULES``); keep stars with a finite
   positive period.
2. Light curves come from **one series per star: OGLE-IV** (``series == "iv"``). A star is
   eligible when its OGLE-IV I-band unit has >= 50 detections. V is taken from the same
   series when it exists (any length here; the build drops V with < 5 points).
3. Drop stars that have *another* OCVS entry of a *different* class within 1 arcsec
   (conflicting labels for the same physical star).
4. Per class, split ~100 targets equally over the fields that carry it (BLG / GD / LMC /
   SMC / GAL); within a field, pick round-robin over fixed-size sky cells (cells in random
   order each pass, random star within a cell): first 70% from tier ``with_v`` (OGLE-IV V
   unit with >= 10 detections), the rest from all remaining eligible stars (tier ``open``).

Writes ``<out_dir>/targets.csv`` and ``<out_dir>/selection_stats.json``.

Usage::

    python -I ogle_01_select_targets.py <varchive_staging_ogle_dir> <out_dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEED = 20261022
N_PER_CLASS = 100
MIN_I = 50          # OGLE-IV I detections required (the hard cut)
V_TIER_MIN = 10     # V detections that put a star in tier "with_v"
TIER1_FRAC = 0.70
XM_RADIUS_ARCSEC = 1.0

# ogle_table pattern (collection-relative file) -> (class_label, period column name in the README)
CLASS_RULES = {
    "rrlyr/RRab.dat": ("RRab", "Period"),
    "rrlyr/RRc.dat": ("RRc", "Period"),
    "cep/cepF.dat": ("DCEP_F", "Period"),
    "cep/cep1O.dat": ("DCEP_1O", "Period"),
    "t2cep/t2cep.dat": ("T2CEP", "Period"),
    "acep/acepF.dat": ("ACEP", "Period"),
    "acep/acep1O.dat": ("ACEP", "Period"),
    "dsct/dsct.dat": ("DSCT", "Primary period"),
    "ecl/ecl.dat": ("ECL", "Orbital period"),      # split into ECL_C / ECL_D by subtype
    "ecl/ell.dat": ("ELL", "Orbital period"),
    "lpv/Miras.dat": ("MIRA", "Primary period"),
    "rot/rot.dat": ("ROT", "Primary period"),
}
CLASS_ORDER = ["RRab", "RRc", "DCEP_F", "DCEP_1O", "T2CEP", "ACEP", "DSCT", "ECL_C", "ECL_D",
               "ELL", "MIRA", "ROT"]
FIELD_ORDER = ["BLG", "GD", "LMC", "SMC", "GAL"]

# sky-cell sizes (deg): galactic (l, b) for Milky Way fields, (RA cos dec0, Dec) for the Clouds
CELLS = {"BLG": ("gal", 2.0, 2.0), "GD": ("gal", 10.0, 4.0), "GAL": ("gal", 30.0, 10.0),
         "LMC": ("eq", 1.0, 1.0), "SMC": ("eq", 0.5, 0.5)}

SRC_COLS = ["native_id", "band", "series", "collection", "ra_deg", "dec_deg", "n_epochs",
            "n_detected", "mag_median", "mag_p05", "mag_p95", "amplitude", "bjd_tdb_min",
            "bjd_tdb_max", "subtype", "tarball"]


def field_of(native_id: pd.Series) -> pd.Series:
    return native_id.str.split("-").str[1]


def class_of_table(tab: str) -> tuple[str | None, str | None]:
    rel = tab.split("/", 1)[1] if "/" in tab else tab
    return CLASS_RULES.get(rel, (None, None))


def load_sources(vdir: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(vdir / "sources" / "*.parquet"))):
        t = pq.read_table(f, columns=SRC_COLS).to_pandas()
        t["chunk"] = os.path.basename(f)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def pick_units(src: pd.DataFrame, arb: pd.DataFrame) -> pd.DataFrame:
    """One OGLE-IV unit per (star, band); duplicates resolved by varchive's arbitration."""
    iv = src[src["series"] == "iv"].copy()
    key = ["native_id", "band", "series"]
    dup = iv.duplicated(key, keep=False)
    if dup.any():
        w = arb.set_index(key)["winner_tarball"]
        d = iv[dup].copy()
        d["winner"] = [w.get(tuple(k)) for k in d[key].itertuples(index=False, name=None)]
        keep_dup = d[d["tarball"] == d["winner"]].drop(columns="winner")
        # a duplicate the arbitration does not cover: keep the deeper unit
        missing = d[d["winner"].isna()].sort_values("n_detected", ascending=False)
        keep_dup = pd.concat([keep_dup, missing.drop(columns="winner").drop_duplicates(key)])
        iv = pd.concat([iv[~dup], keep_dup], ignore_index=True)
    assert not iv.duplicated(key).any()
    return iv


def sky_cell(df: pd.DataFrame, field: str) -> pd.Series:
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    kind, sx, sy = CELLS[field]
    if kind == "gal":
        x, y = df["l"].to_numpy(), df["b"].to_numpy()
        if field == "BLG":
            x = ((x + 180.0) % 360.0) - 180.0
    else:
        dec0 = float(np.median(df["dec"]))
        ra0 = float(np.median(df["ra"]))
        x = ((df["ra"].to_numpy() - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0))
        y = df["dec"].to_numpy()
    ix = np.floor(x / sx).astype(int)
    iy = np.floor(y / sy).astype(int)
    return pd.Series([f"{field}:{a}:{b}" for a, b in zip(ix, iy)], index=df.index)


def round_robin(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> list[str]:
    if n <= 0 or len(pool) == 0:
        return []
    queues = {}
    for cell, g in pool.groupby("cell", sort=True):
        ids = g["native_id"].to_numpy()
        queues[cell] = list(ids[rng.permutation(len(ids))])
    out: list[str] = []
    while len(out) < n and queues:
        cells = sorted(queues)
        for k in rng.permutation(len(cells)):
            c = cells[k]
            out.append(queues[c].pop(0))
            if not queues[c]:
                del queues[c]
            if len(out) >= n:
                break
    return out


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Equal split over fields, capped by pool size, leftovers to the larger pools."""
    alloc = {f: 0 for f in sizes}
    left = total
    active = [f for f in sizes if sizes[f] > 0]
    while left > 0 and active:
        # fields ordered by pool size (desc) so the remainder lands on the big ones
        active.sort(key=lambda f: (-sizes[f], FIELD_ORDER.index(f)))
        share = max(1, left // len(active))
        for f in list(active):
            take = min(share, sizes[f] - alloc[f], left)
            alloc[f] += take
            left -= take
            if alloc[f] >= sizes[f]:
                active.remove(f)
            if left == 0:
                break
    return alloc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("varchive_ogle", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    stats: dict = {"seed": SEED, "n_per_class": N_PER_CLASS, "min_I_ogle4": MIN_I,
                   "v_tier_min": V_TIER_MIN, "tier1_frac": TIER1_FRAC,
                   "xmatch_radius_arcsec": XM_RADIUS_ARCSEC}

    per = pd.read_parquet(a.varchive_ogle / "ogle_periods.parquet")
    arb = pd.read_parquet(a.varchive_ogle / "arbitration.parquet")
    src = load_sources(a.varchive_ogle)
    print(f"periods: {len(per)} stars; sources: {len(src)} units in {src['chunk'].nunique()} chunks")

    cls = per["ogle_table"].map(lambda t: class_of_table(t)[0])
    pcol = per["ogle_table"].map(lambda t: class_of_table(t)[1])
    per = per.assign(base_class=cls, period_column=pcol)
    # harmonised label of EVERY catalogued star (also those outside the classes used here),
    # for the label-conflict cross-match below
    sub_any = src.drop_duplicates("native_id").set_index("native_id")["subtype"]
    full_lab = per["base_class"].copy()
    st = per["native_id"].map(sub_any)
    isecl = per["base_class"] == "ECL"
    full_lab[isecl & (st == "C")] = "ECL_C"
    full_lab[isecl & (st == "NC")] = "ECL_D"
    full_lab[isecl & ~st.isin(["C", "NC"])] = "ECL_other"
    full_lab = full_lab.fillna(per["ogle_table"])
    lab = dict(zip(per["native_id"], full_lab))
    per = per[per["base_class"].notna()].copy()
    stats["catalogue_rows"] = per.groupby("ogle_table").size().to_dict()

    units = pick_units(src, arb)
    uI = units[units["band"] == "I"].set_index("native_id")
    uV = units[units["band"] == "V"].set_index("native_id")
    # other-series depth (for information only: OGLE-II/III photometry is not used)
    oth = (src[src["series"] != "iv"].groupby(["native_id", "band", "series"])["n_detected"].max()
           .unstack(["band", "series"]))
    oth.columns = [f"n_det_ogle{ {'ii': 2, 'iii': 3}[s] }_{b}" for b, s in oth.columns]

    df = per.copy()
    df["field"] = field_of(df["native_id"])
    df["subtype"] = df["native_id"].map(uI["subtype"]).fillna(df["native_id"].map(
        src.drop_duplicates("native_id").set_index("native_id")["subtype"]))
    df["class_label"] = df["base_class"]
    ecl = df["base_class"] == "ECL"
    df.loc[ecl & (df["subtype"] == "C"), "class_label"] = "ECL_C"
    df.loc[ecl & (df["subtype"] == "NC"), "class_label"] = "ECL_D"
    df.loc[ecl & ~df["subtype"].isin(["C", "NC"]), "class_label"] = None   # CV in ecl.dat
    stats["ecl_subtype_not_C_NC"] = int((ecl & ~df["subtype"].isin(["C", "NC"])).sum())
    df = df[df["class_label"].notna()].copy()

    for b, u in (("I", uI), ("V", uV)):
        df[f"n_det_cat_{b}"] = df["native_id"].map(u["n_detected"]).astype("Int64")
        df[f"chunk_{b}"] = df["native_id"].map(u["chunk"])
        df[f"tarball_{b}"] = df["native_id"].map(u["tarball"])
        df[f"amp_p05_p95_{b}"] = df["native_id"].map(u["amplitude"])
        df[f"mag_median_cat_{b}"] = df["native_id"].map(u["mag_median"])
    df["ra"] = df["native_id"].map(uI["ra_deg"])
    df["dec"] = df["native_id"].map(uI["dec_deg"])
    df = df.join(oth, on="native_id")

    cut = {}
    cut["catalogue"] = df.groupby(["class_label", "field"]).size()
    ok = np.isfinite(df["ogle_period"]) & (df["ogle_period"] > 0)
    df = df[ok]
    cut["period_ok"] = df.groupby(["class_label", "field"]).size()
    df = df[df["n_det_cat_I"].fillna(0) >= MIN_I].copy()
    cut["ogle4_I_ge_50"] = df.groupby(["class_label", "field"]).size()

    # ---- cross-match against every OCVS entry (all collections) for conflicting labels
    from astropy.coordinates import SkyCoord, search_around_sky
    import astropy.units as u

    allpos = src.drop_duplicates("native_id")[["native_id", "ra_deg", "dec_deg", "collection"]]
    allpos = allpos[np.isfinite(allpos["ra_deg"]) & np.isfinite(allpos["dec_deg"])].reset_index(drop=True)
    allpos["label"] = [lab.get(i) or c for i, c in zip(allpos["native_id"], allpos["collection"])]
    c_all = SkyCoord(allpos["ra_deg"].to_numpy() * u.deg, allpos["dec_deg"].to_numpy() * u.deg)
    c_df = SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg)
    i1, i2, sep, _ = search_around_sky(c_df, c_all, XM_RADIUS_ARCSEC * u.arcsec)
    ids_df = df["native_id"].to_numpy()
    ids_all = allpos["native_id"].to_numpy()
    lab_all = allpos["label"].to_numpy()
    lab_df = df["class_label"].to_numpy()
    xm_ids: dict[str, list[str]] = {}
    conflict = np.zeros(len(df), bool)
    pairs: dict[str, int] = {}
    for a_, b_, s_ in zip(i1, i2, sep.arcsec):
        if ids_df[a_] == ids_all[b_]:
            continue
        xm_ids.setdefault(ids_df[a_], []).append(f"{ids_all[b_]}({lab_all[b_]},{s_:.2f}\")")
        if lab_all[b_] != lab_df[a_]:
            conflict[a_] = True
            k = f"{lab_df[a_]} x {lab_all[b_]}"
            pairs[k] = pairs.get(k, 0) + 1
    stats["xmatch_conflict_pairs"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1]))
    df["ogle_xmatch_1as"] = df["native_id"].map(lambda i: ";".join(xm_ids.get(i, [])))
    df["xm_conflict"] = conflict
    stats["xmatch_conflict_excluded"] = (df[conflict].groupby(["class_label", "field"]).size()
                                         .rename(lambda x: x).to_dict())
    stats["xmatch_conflict_excluded"] = {f"{k[0]}|{k[1]}": int(v) for k, v in stats["xmatch_conflict_excluded"].items()}
    stats["xmatch_same_class_neighbour"] = int(((df["ogle_xmatch_1as"] != "") & ~conflict).sum())
    df = df[~conflict].copy()
    cut["no_label_conflict"] = df.groupby(["class_label", "field"]).size()

    # galactic coordinates and sky cells
    c = SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg).galactic
    df["l"], df["b"] = c.l.deg, c.b.deg
    df["cell"] = ""
    for f in df["field"].unique():
        m = df["field"] == f
        df.loc[m, "cell"] = sky_cell(df[m], f)
    df["tier_v"] = df["n_det_cat_V"].fillna(0) >= V_TIER_MIN
    cut["with_v"] = df[df["tier_v"]].groupby(["class_label", "field"]).size()

    # ---- allocation and round-robin selection
    chosen = []
    alloc_rec = {}
    for cl in CLASS_ORDER:
        pool = df[df["class_label"] == cl]
        sizes = pool.groupby("field").size().to_dict()
        alloc = allocate(sizes, N_PER_CLASS)
        alloc_rec[cl] = alloc
        for f in [x for x in FIELD_ORDER if x in alloc]:
            n_f = alloc[f]
            p = pool[pool["field"] == f]
            n1 = int(round(TIER1_FRAC * n_f))
            t1 = round_robin(p[p["tier_v"]], n1, rng)
            rest = p[~p["native_id"].isin(t1)]
            t2 = round_robin(rest, n_f - len(t1), rng)
            chosen += [(i, "with_v") for i in t1] + [(i, "open") for i in t2]
    sel = pd.DataFrame(chosen, columns=["native_id", "sel_tier"])
    tg = df.merge(sel, on="native_id", how="inner")
    tg["class_label"] = pd.Categorical(tg["class_label"], CLASS_ORDER)
    tg = tg.sort_values(["class_label", "field", "native_id"]).reset_index(drop=True)
    tg["class_label"] = tg["class_label"].astype(str)
    tg["period_source"] = ("OGLE-IV OCVS " + tg["ogle_table"] + " '" + tg["period_column"] + "'")
    tg = tg.rename(columns={"native_id": "source_id", "ogle_period": "period"})
    tg.insert(1, "set", "periodic")
    front = ["source_id", "set", "class_label", "period", "period_source", "field", "ra", "dec", "l", "b",
             "subtype", "ogle_table", "sel_tier", "cell"]
    tg = tg[front + [c for c in tg.columns if c not in front and c not in ("base_class", "tier_v", "xm_conflict")]]
    tg.to_csv(a.out_dir / "targets.csv", index=False)

    stats["cuts"] = {k: {f"{i[0]}|{i[1]}": int(v) for i, v in s.items()} for k, s in cut.items()}
    stats["allocation"] = alloc_rec
    stats["selected"] = {f"{k[0]}|{k[1]}": int(v) for k, v in tg.groupby(["class_label", "field"]).size().items()}
    stats["selected_tier"] = {f"{k[0]}|{k[1]}": int(v) for k, v in tg.groupby(["class_label", "sel_tier"]).size().items()}
    stats["n_chunks_needed"] = int(pd.concat([tg["chunk_I"], tg["chunk_V"]]).dropna().nunique())
    stats["n_targets"] = int(len(tg))
    with open(a.out_dir / "selection_stats.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(stats, fh, indent=1)

    print(f"selected {len(tg)} targets; {stats['n_chunks_needed']} varchive curve chunks needed")
    print(tg.groupby(["class_label", "field"], sort=False).size().unstack(fill_value=0).to_string())
    print("label-conflict exclusions:", stats["xmatch_conflict_excluded"])
    print("same-class neighbours kept:", stats["xmatch_same_class_neighbour"])


if __name__ == "__main__":
    sys.exit(main())
