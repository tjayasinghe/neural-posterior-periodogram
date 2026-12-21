"""Select targets for the real Gaia DR3 G/BP/RP validation set, from varchive's staging tables.

Data provenance: everything is read (read-only) from the user's own archive project
``varchive`` (``<varchive>/staging``), which holds the full Gaia DR3 SOS / classifier /
spurious-signal tables (column-projected TAP copies, closed against the archive's COUNT(*)),
per-star summaries of every Gaia DR3 epoch-photometry light curve, the Gaia<->VSX links and
the VSX spine.  Nothing is fetched from the network and nothing is written into varchive.

Three sets:

* ``periodic`` -- Gaia DR3 SOS variables: RRab, RRc (vari_rrlyrae), DCEP_F, DCEP_1O, T2CEP, ACEP
  (vari_cepheid), ECL (vari_eclipsing_binary), LPV_MIRA / LPV_SR (vari_long_period_variable),
  DSCT (vari_classifier_result DSCT|GDOR|SXPHE + vari_ms_oscillator) and ROT
  (vari_rotation_modulation); ~100 per class, spread over the sky, G 13-19, many G epochs.
* ``agn``      -- Gaia DR3 classifier AGN (vari_classifier_result, nTransits:5+), |b| >= 20 deg.
* ``const``    -- non-variable stars of the Gaia Andromeda Photometric Survey (GAPS) field, which
  is the only place where DR3 published epoch photometry regardless of variability.

Every extraction pass is cached under ``<out>/catalogs/`` (parquet) so a re-run only redoes the
selection.  The selection itself is seeded and deterministic.

Usage::

    python -I gaia_01_select_targets.py <varchive_staging_dir> <out_dir>      # out_dir = data/gaia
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
import pyarrow.compute as pc
import pyarrow.parquet as pq

from gaia_common import (GAIA_ENRICH, GAIA_VARI, GAPS_RADIUS_DEG, LINKS, M31_DEC, M31_RA, SEED, SOURCES_DIR,
                         SPINE, ang_sep_deg, iter_vari_chunks, log, period_relation, read_vari_table,
                         round_robin, sky_cell, thin_mask, vsx_independence)

N_PER_CLASS = 100
FRAC_VSX_TIER = 0.6
N_AGN = 200
N_CONST = 200
G_MIN, G_MAX = 13.0, 19.0
MIN_G_DET = 15                      # same cut as the build step: the summary's n_detected for G
CONST_G = (14.0, 18.0)
AGN_G = (15.0, 19.5)
AGN_MIN_ABS_B = 20.0
GAPS_SCAN_RADIUS = 7.5              # summaries are kept out to here, to check the GAPS edge
DSCT_MIN_FREQ = 5.0                 # c/d: P <= 0.2 d separates delta Sct / SX Phe from gamma Dor
SPURIOUS_R = 0.7                    # Distefano+2023: |Spearman r| > 0.7 with scan geometry

# Deterministic pre-thinning (source_id % k == 0) of the largest pools before the summary pass.
THIN = {"RRab": 3, "RRc": 2, "ECL": 30, "LPV": 6, "ROT": 8, "AGN": 15}

CLASS_ORDER = ["RRab", "RRc", "DCEP_F", "DCEP_1O", "T2CEP", "ACEP", "ECL", "LPV_MIRA", "LPV_SR",
               "DSCT", "ROT", "AGN", "CONST"]
PERIOD_SOURCE = {
    "RRab": "gaiadr3.vari_rrlyrae: 1/fund_freq1 (= pf)",
    "RRc": "gaiadr3.vari_rrlyrae: 1/fund_freq1 (= p1_o)",
    "DCEP_F": "gaiadr3.vari_cepheid: 1/fund_freq1 (= pf)",
    "DCEP_1O": "gaiadr3.vari_cepheid: 1/fund_freq1 (= p1_o)",
    "T2CEP": "gaiadr3.vari_cepheid: 1/fund_freq1 (= pf)",
    "ACEP": "gaiadr3.vari_cepheid: 1/fund_freq1",
    "ECL": "gaiadr3.vari_eclipsing_binary: 1/frequency (orbital period)",
    "LPV_MIRA": "gaiadr3.vari_long_period_variable: 1/frequency",
    "LPV_SR": "gaiadr3.vari_long_period_variable: 1/frequency",
    "DSCT": "gaiadr3.vari_ms_oscillator: 1/frequency1",
    "ROT": "gaiadr3.vari_rotation_modulation: best_rotation_period",
}


# ----------------------------------------------------------------------------- cached passes

def cached(path: Path, fn):
    if path.exists():
        return pd.read_parquet(path)
    log(f"building {path.name}")
    df = fn()
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return df


def build_sos_pool(stg: Path) -> pd.DataFrame:
    """All SOS stars with a period, one row per (source, table), with the light SOS columns varchive kept."""
    parts = []
    rr = read_vari_table(stg, "vari_rrlyrae").to_pandas()
    rr = rr[rr["best_classification"].isin(["RRab", "RRc"]) & rr["fund_freq1"].gt(0)]
    parts.append(pd.DataFrame({"gaia_id": rr["source_id"], "sos_table": "vari_rrlyrae",
                               "sos_type": rr["best_classification"], "gaia_period": 1.0 / rr["fund_freq1"],
                               "gaia_freq": rr["fund_freq1"]}))
    cep = read_vari_table(stg, "vari_cepheid").to_pandas()
    cep = cep[cep["fund_freq1"].gt(0)]
    parts.append(pd.DataFrame({"gaia_id": cep["source_id"], "sos_table": "vari_cepheid",
                               "sos_type": cep["type_best_classification"], "gaia_period": 1.0 / cep["fund_freq1"],
                               "gaia_freq": cep["fund_freq1"]}))
    eb = read_vari_table(stg, "vari_eclipsing_binary").to_pandas()
    eb = eb[eb["frequency"].gt(0)]
    parts.append(pd.DataFrame({
        "gaia_id": eb["source_id"], "sos_table": "vari_eclipsing_binary", "sos_type": "ECL",
        "gaia_period": 1.0 / eb["frequency"], "gaia_freq": eb["frequency"],
        "gaia_freq_error": eb["frequency_error"],
        "eb_primary_depth": eb["derived_primary_ecl_depth"], "eb_primary_duration": eb["derived_primary_ecl_duration"],
        "eb_primary_phase": eb["derived_primary_ecl_phase"], "eb_secondary_depth": eb["derived_secondary_ecl_depth"],
        "eb_secondary_duration": eb["derived_secondary_ecl_duration"],
        "eb_secondary_phase": eb["derived_secondary_ecl_phase"], "eb_reference_time": eb["reference_time"]}))
    lpv = read_vari_table(stg, "vari_long_period_variable").to_pandas()
    lpv = lpv[lpv["frequency"].gt(0)]
    parts.append(pd.DataFrame({"gaia_id": lpv["source_id"], "sos_table": "vari_long_period_variable",
                               "sos_type": "LPV", "gaia_period": 1.0 / lpv["frequency"],
                               "gaia_freq": lpv["frequency"], "lpv_is_cstar": lpv["is_cstar"]}))
    mso = read_vari_table(stg, "vari_ms_oscillator").to_pandas()
    mso = mso[mso["frequency1"].gt(0)]
    parts.append(pd.DataFrame({"gaia_id": mso["source_id"], "sos_table": "vari_ms_oscillator",
                               "sos_type": "MSO", "gaia_period": 1.0 / mso["frequency1"],
                               "gaia_freq": mso["frequency1"], "mso_fap_g_freq1": mso["fap_g_freq1"]}))
    rot = read_vari_table(stg, "vari_rotation_modulation").to_pandas()
    rot = rot[rot["best_rotation_period"].gt(0)]
    parts.append(pd.DataFrame({"gaia_id": rot["source_id"], "sos_table": "vari_rotation_modulation",
                               "sos_type": "ROT", "gaia_period": rot["best_rotation_period"],
                               "gaia_freq": 1.0 / rot["best_rotation_period"],
                               "rot_period_error": rot["best_rotation_period_error"]}))
    pool = pd.concat(parts, ignore_index=True)
    pool["gaia_id"] = pool["gaia_id"].astype("int64")
    return pool


def build_classifier_extract(stg: Path, want_ids: np.ndarray) -> pd.DataFrame:
    """Rows of vari_classifier_result that are AGN, or whose source is in want_ids."""
    want = pa.array(np.unique(want_ids).astype("int64"))
    out = []
    for t in iter_vari_chunks(stg, "vari_classifier_result"):
        m = pc.or_(pc.equal(t["best_class_name"], "AGN"), pc.is_in(t["source_id"], value_set=want))
        out.append(t.filter(m).to_pandas())
    return pd.concat(out, ignore_index=True)


SRC_COLS = ["native_id", "band", "ra_deg", "dec_deg", "n_epochs", "n_detected", "n_rejected", "n_low_snr",
            "bjd_tdb_min", "bjd_tdb_max", "mag_p05", "mag_median", "mag_p95", "n_transits_published", "leaf"]


def _wide(long: pd.DataFrame) -> pd.DataFrame:
    """Per-band summary rows -> one row per source with g_/bp_/rp_ prefixed columns."""
    # 2,556 DR3 sources are published three times, byte-identical (varchive ADR 0053): keep one copy
    long = long.drop_duplicates(["native_id", "band"], keep="first")
    pos = long.groupby("native_id", sort=False).agg(ra=("ra_deg", "first"), dec=("dec_deg", "first"),
                                                     leaf=("leaf", "first"))
    wide = [pos]
    for b in ("G", "BP", "RP"):
        x = long[long["band"] == b].set_index("native_id")
        x = x[["n_epochs", "n_detected", "n_rejected", "n_low_snr", "mag_p05", "mag_median", "mag_p95",
               "bjd_tdb_min", "bjd_tdb_max", "n_transits_published"]]
        wide.append(x.add_prefix(f"{b.lower()}_"))
    w = pd.concat(wide, axis=1)
    w.index.name = "native_id"
    return w.reset_index()


def build_sources_extract(stg: Path, want_ids: np.ndarray, gaps_g: tuple[float, float],
                          rings_path: Path) -> pd.DataFrame:
    """One row per wanted source, plus every source within GAPS_SCAN_RADIUS of M31 that has
    gaps_g[0] <= G median <= gaps_g[1] and >= MIN_G_DET good G epochs, with per-band summaries.
    Also counts ALL epoch-photometry sources in rings around M31 (the GAPS-edge check)."""
    want = pa.array(np.unique(want_ids).astype("int64").astype(str))
    files = sorted(glob.glob(str(stg / SOURCES_DIR / "*.parquet")))
    edges = np.array([0, 1, 2, 3, 4, 5, 5.3, 5.4, 5.5, 5.6, 5.7, 6, 6.5, 7, 7.5])
    ring_n = np.zeros(len(edges) - 1, dtype=np.int64)
    out = []
    t0 = time.time()
    for i, f in enumerate(files):
        t = pq.read_table(f, columns=SRC_COLS)
        ra = t["ra_deg"].to_numpy(zero_copy_only=False)
        de = t["dec_deg"].to_numpy(zero_copy_only=False)
        dist = ang_sep_deg(ra, de, M31_RA, M31_DEC)
        near = dist < GAPS_SCAN_RADIUS
        if near.any():
            isg = pc.equal(t["band"].cast(pa.string()), "G").to_numpy(zero_copy_only=False)
            ring_n += np.histogram(dist[near & isg], bins=edges)[0]
        m = pc.or_(pc.is_in(t["native_id"], value_set=want), pa.array(near))
        t = t.filter(m)
        if t.num_rows:
            d = t.to_pandas()
            d["band"] = d["band"].astype(str)
            w = _wide(d)
            w["dist_m31_deg"] = ang_sep_deg(w["ra"].to_numpy(), w["dec"].to_numpy(), M31_RA, M31_DEC)
            is_want = pc.is_in(pa.array(w["native_id"].astype(str).to_numpy()),
                               value_set=want).to_numpy(zero_copy_only=False)
            keep_gaps = (w["dist_m31_deg"] < GAPS_SCAN_RADIUS) & w["g_mag_median"].between(*gaps_g) \
                & (w["g_n_detected"] >= MIN_G_DET)
            w = w[is_want | keep_gaps.to_numpy()]
            if len(w):
                out.append(w)
        if (i + 1) % 100 == 0:
            log(f"  sources: {i + 1}/{len(files)} files, {sum(len(x) for x in out)} sources kept, {time.time() - t0:.0f}s")
    w = pd.concat(out, ignore_index=True).drop_duplicates("native_id", keep="first")
    w["gaia_id"] = w["native_id"].astype("int64")
    rings = [{"r_lo": float(lo), "r_hi": float(hi), "n_sources": int(n),
              "per_deg2": float(n / (2 * np.pi * (np.cos(np.radians(lo)) - np.cos(np.radians(hi))) * (180 / np.pi) ** 2))}
             for lo, hi, n in zip(edges[:-1], edges[1:], ring_n)]
    rings_path.write_text(json.dumps(rings, indent=1))
    return w


def build_spurious_extract(stg: Path, want_ids: np.ndarray) -> pd.DataFrame:
    want = pa.array(np.unique(want_ids).astype("int64"))
    out = []
    for t in iter_vari_chunks(stg, "vari_spurious_signals"):
        out.append(t.filter(pc.is_in(t["source_id"], value_set=want)).to_pandas())
    s = pd.concat(out, ignore_index=True).drop_duplicates("source_id")
    for b in ("g_fov", "bp", "rp"):
        s[f"spurious_{b.split('_')[0]}"] = ((s[f"spearman_corr_exf_{b}"].abs() > SPURIOUS_R)
                                            | (s[f"spearman_corr_ipd_{b}"].abs() > SPURIOUS_R))
    return s.rename(columns={"source_id": "gaia_id"})


def _filter_parquet(path: Path, columns, key: str, values: pa.Array, extra=None) -> pd.DataFrame:
    f = pq.ParquetFile(path)
    out = []
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=columns)
        m = pc.is_in(t[key], value_set=values)
        if extra is not None:
            m = pc.and_(m, extra(t))
        out.append(t.filter(m))
    return pa.concat_tables(out).to_pandas()


def build_vsx_extract(stg: Path, want_ids: np.ndarray) -> pd.DataFrame:
    """Adopted Gaia->VSX links for wanted sources, with the VSX spine row, gaia_vari and gaia_source columns."""
    want = pa.array(np.unique(want_ids).astype("int64").astype(str))
    links = _filter_parquet(stg / LINKS, ["varchive_id", "native_id", "link_method", "link_grade", "link_sep_arcsec",
                                          "link_candidates", "link_adopted"], "native_id", want,
                            extra=lambda t: t["link_adopted"])
    links["n_vsx_links"] = links.groupby("native_id")["varchive_id"].transform("size")
    links = links.sort_values(["native_id", "link_sep_arcsec", "varchive_id"]).drop_duplicates("native_id")
    vids = pa.array(links["varchive_id"].astype("int64").to_numpy())
    spine = _filter_parquet(stg / SPINE, ["varchive_id", "vsx_oid", "name", "vsx_type", "vsx_period",
                                          "vsx_period_uncertain_flag", "vsx_period_limit", "vsx_epoch",
                                          "mag_max", "mag_min", "passband_max", "passband_min",
                                          "min_is_amplitude", "vsx_status"], "varchive_id", vids)
    gv = _filter_parquet(stg / GAIA_VARI, ["varchive_id", "gaia_class", "gaia_class_score", "gaia_period_d",
                                           "gaia_period_table", "gaia_eb_period_d", "gaia_spurious_g_fov",
                                           "gaia_n_obs_g", "vsx_period", "vsx_period_provenance"], "varchive_id", vids)
    gv = gv.rename(columns={"vsx_period": "gv_vsx_period"})
    ge = _filter_parquet(stg / GAIA_ENRICH, ["varchive_id", "gaia_id", "gaia_g", "gaia_bp", "gaia_rp", "gaia_bp_rp",
                                             "gaia_parallax", "gaia_parallax_err", "gaia_pmra", "gaia_pmdec",
                                             "gaia_ruwe", "gaia_phot_variable_flag", "gaia_ra", "gaia_dec"],
                         "varchive_id", vids)
    ge = ge.rename(columns={"gaia_id": "enrich_gaia_id"})
    out = links.merge(spine, on="varchive_id", how="left").merge(gv, on="varchive_id", how="left") \
               .merge(ge, on="varchive_id", how="left")
    out["gaia_id"] = out["native_id"].astype("int64")
    return out.drop(columns=["link_adopted"])


# ----------------------------------------------------------------------------- selection helpers

def galactic_b(ra, dec) -> np.ndarray:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra=np.asarray(ra, float) * u.deg, dec=np.asarray(dec, float) * u.deg, frame="icrs")
    return c.galactic.b.deg


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def pick_class(p: pd.DataFrame, n: int, rng: np.random.Generator, label: str, stats: dict) -> pd.DataFrame:
    n1 = int(round(n * FRAC_VSX_TIER))
    indep = p["vsx_indep_class"].eq("independent")
    t1 = round_robin(p[indep], "cell", "score", n1, rng)
    t2 = round_robin(p.drop(t1.index), "cell", "score", n - len(t1), rng)
    stats.setdefault("tiers", {})[label] = {"pool": int(len(p)), "pool_independent_vsx": int(indep.sum()),
                                            "vsx_indep": int(len(t1)), "open": int(len(t2))}
    log(f"  {label:9s} pool {len(p):6d} (indep VSX {int(indep.sum()):5d}) -> {len(t1)} vsx_indep + {len(t2)} open")
    return pd.concat([t1.assign(sel_tier="vsx_indep"), t2.assign(sel_tier="open")])


def lpv_amplitude_threshold(lpv: pd.DataFrame, stats: dict) -> float:
    """G-band 5-95% range separating Mira-like from SR-like, calibrated on VSX's own M vs SR types
    for stars whose VSX record is NOT a Gaia import (an independent classification)."""
    ok = ~lpv["vsx_name"].fillna("").str.match(r"^Gaia ") & lpv["g_amp_p05_p95"].notna()
    t = lpv.loc[ok, "vsx_type"].fillna("")
    m = lpv.loc[ok & t.isin(["M"]), "g_amp_p05_p95"].to_numpy()
    s = lpv.loc[ok & t.str.match(r"^SR[ABCD]?$"), "g_amp_p05_p95"].to_numpy()
    grid = np.round(np.arange(0.3, 3.01, 0.05), 2)
    bal = [0.5 * (np.mean(m >= g) + np.mean(s < g)) for g in grid]
    g_best = float(grid[int(np.argmax(bal))])
    stats["lpv_threshold"] = {"n_vsx_M": int(len(m)), "n_vsx_SR": int(len(s)),
                              "median_amp_M": float(np.median(m)) if len(m) else None,
                              "median_amp_SR": float(np.median(s)) if len(s) else None,
                              "threshold_mag": g_best, "balanced_accuracy": float(np.max(bal)),
                              "M_above": float(np.mean(m >= g_best)), "SR_below": float(np.mean(s < g_best))}
    log(f"  LPV Mira/SR threshold on G p95-p05: {g_best:.2f} mag (balanced acc {np.max(bal):.3f}; "
        f"VSX M n={len(m)} median {np.median(m):.2f}, SR n={len(s)} median {np.median(s):.2f})")
    return g_best


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("staging", type=Path, help="<varchive>/staging (read-only)")
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    cat = a.out_dir / "catalogs"
    cat.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    stats: dict = {"seed": SEED, "built": time.strftime("%Y-%m-%d"), "varchive_staging": str(a.staging)}

    # 1. SOS pools ----------------------------------------------------------------------------
    sos = cached(cat / "sos_pool.parquet", lambda: build_sos_pool(a.staging))
    stats["sos_rows"] = sos.groupby(["sos_table", "sos_type"]).size().rename("n").reset_index().to_dict("records")
    log("SOS rows:\n" + sos.groupby(["sos_table", "sos_type"]).size().to_string())

    # 2. classifier: AGN rows + rows for the MSO stars (class check) -------------------------
    mso_ids = sos.loc[sos["sos_table"] == "vari_ms_oscillator", "gaia_id"].to_numpy()
    clf = cached(cat / "classifier_extract.parquet", lambda: build_classifier_extract(a.staging, mso_ids))
    clf = clf.drop_duplicates("source_id").rename(columns={"source_id": "gaia_id"})

    # 3. thinned candidate pools -> per-star curve summaries ----------------------------------
    k = sos["sos_type"].map(THIN).fillna(1).astype("int64").to_numpy()
    sos_t = sos[thin_mask(sos["gaia_id"].to_numpy(), k)]
    agn_all = clf[clf["best_class_name"] == "AGN"]
    stats["agn_classifier_rows"] = int(len(agn_all))
    agn_t = agn_all[thin_mask(agn_all["gaia_id"].to_numpy(), THIN["AGN"])]
    log("thinned pools: " + str(sos_t["sos_type"].value_counts().to_dict()) + f", AGN {len(agn_t)}")
    stats["thinned_pool_rows"] = {**sos_t["sos_type"].value_counts().to_dict(), "AGN": int(len(agn_t))}
    want = np.concatenate([sos_t["gaia_id"].to_numpy(), agn_t["gaia_id"].to_numpy()])
    stats["thin_factors"] = THIN
    log(f"summary pass for {len(np.unique(want))} thinned candidates + G {CONST_G} sources within "
        f"{GAPS_SCAN_RADIUS} deg of M31")
    rings_path = cat / "gaps_ring_counts.json"
    src = cached(cat / "sources_extract.parquet",
                 lambda: build_sources_extract(a.staging, want, CONST_G, rings_path))
    src["g_amp_p05_p95"] = src["g_mag_p95"] - src["g_mag_p05"]
    stats["gaps_ring_counts_all_sources"] = json.loads(rings_path.read_text())

    # 4. GAPS region: classifier membership (any class) -----------------------------------------
    gaps_ids = src.loc[src["dist_m31_deg"] < GAPS_SCAN_RADIUS, "gaia_id"].to_numpy()
    clf_gaps = cached(cat / "classifier_gaps_extract.parquet",
                      lambda: build_classifier_extract(a.staging, gaps_ids)[lambda d: d["source_id"].isin(gaps_ids)])
    # 5. cuts that need only the summaries, then spurious + VSX extracts for what is left -------
    basic = src[src["g_mag_median"].between(G_MIN, G_MAX) & (src["g_n_detected"] >= MIN_G_DET)]
    cand_ids = np.union1d(np.intersect1d(basic["gaia_id"].to_numpy(), want), gaps_ids)
    spu = cached(cat / "spurious_extract.parquet", lambda: build_spurious_extract(a.staging, cand_ids))
    vsx = cached(cat / "vsx_extract.parquet", lambda: build_vsx_extract(a.staging, cand_ids))
    vsx = vsx.rename(columns={"name": "vsx_name", "vsx_epoch": "vsx_epoch_hjd"})
    log(f"candidates {len(cand_ids)}; spurious rows {len(spu)}; VSX-linked {len(vsx)}")

    # spurious-flag consistency with varchive's own column (where both exist)
    chk = vsx[["gaia_id", "gaia_spurious_g_fov"]].merge(spu[["gaia_id", "spurious_g"]], on="gaia_id")
    chk = chk[chk["gaia_spurious_g_fov"].notna()]
    stats["spurious_g_agreement_with_varchive"] = {
        "n": int(len(chk)), "agree": int((chk["gaia_spurious_g_fov"].astype(bool) == chk["spurious_g"]).sum())}

    spu_keep = ["gaia_id", "spurious_g", "spurious_bp", "spurious_rp", "gls_freq_g_fov", "gls_freq_fap_g_fov",
                "num_obs_g_fov", "scan_angle_model_ampl_sig_g_fov"]
    vsx_keep = ["gaia_id", "varchive_id", "vsx_oid", "vsx_name", "vsx_type", "vsx_period", "vsx_period_uncertain_flag",
                "vsx_period_limit", "vsx_epoch_hjd", "mag_max", "mag_min", "passband_max", "passband_min",
                "link_method", "link_grade", "link_sep_arcsec", "link_candidates", "n_vsx_links",
                "vsx_period_provenance", "gaia_class", "gaia_class_score", "gaia_period_d", "gaia_period_table",
                "gaia_g", "gaia_bp", "gaia_rp", "gaia_bp_rp", "gaia_parallax", "gaia_parallax_err", "gaia_pmra",
                "gaia_pmdec", "gaia_ruwe", "gaia_phot_variable_flag"]

    def enrich(df: pd.DataFrame) -> pd.DataFrame:
        df = df.merge(src.drop(columns=["native_id"]), on="gaia_id", how="left")
        df = df.merge(spu[spu_keep], on="gaia_id", how="left")
        df = df.merge(vsx[vsx_keep], on="gaia_id", how="left")
        return df

    # ======================================================================= periodic
    log("periodic (Gaia DR3 SOS)")
    per = enrich(sos_t[sos_t["gaia_id"].isin(cand_ids)].copy())
    n0 = len(per)
    per = per[per["g_mag_median"].between(G_MIN, G_MAX) & (per["g_n_detected"] >= MIN_G_DET)]
    per = per[~per["spurious_g"].fillna(False).astype(bool)]
    stats["periodic_spurious_g_removed"] = int(n0 - len(per))
    # MSO must also be in the classifier's DSCT|GDOR|SXPHE class
    per = per.merge(clf[["gaia_id", "best_class_name", "best_class_score"]].rename(
        columns={"best_class_name": "clf_class", "best_class_score": "clf_score"}), on="gaia_id", how="left")

    lab = pd.Series(pd.NA, index=per.index, dtype="object")
    st = per["sos_type"]
    lab[st.eq("RRab")] = "RRab"
    lab[st.eq("RRc")] = "RRc"
    vt = per["vsx_type"].fillna("")
    lab[st.eq("DCEP") & vt.eq("DCEP")] = "DCEP_F"
    lab[st.eq("DCEP") & vt.eq("DCEPS")] = "DCEP_1O"
    lab[st.eq("T2CEP")] = "T2CEP"
    lab[st.eq("ACEP")] = "ACEP"
    lab[st.eq("MSO") & per["clf_class"].eq("DSCT|GDOR|SXPHE") & (per["gaia_freq"] >= DSCT_MIN_FREQ)] = "DSCT"
    lab[st.eq("ROT")] = "ROT"
    lab[st.eq("ECL")] = "ECL"
    per["class_label"] = lab
    # ECL morphology from Gaia's own two-Gaussian geometry (primary-eclipse duration, phase fraction;
    # the table caps it at 0.4).  Calibrated on VSX EA/EW types in the notes.
    dur = per["eb_primary_duration"]
    per["ecl_morph"] = np.where(st.eq("ECL"), np.where(dur <= 0.15, "detached",
                                                       np.where(dur >= 0.35, "contact_like", "intermediate")), None)
    # LPV: Mira-like vs SR-like from the G-band 5-95% range of the published curve
    lpv = per[st.eq("LPV")]
    thr = lpv_amplitude_threshold(lpv, stats)
    per.loc[st.eq("LPV") & (per["g_amp_p05_p95"] >= thr), "class_label"] = "LPV_MIRA"
    per.loc[st.eq("LPV") & (per["g_amp_p05_p95"] < thr), "class_label"] = "LPV_SR"
    stats["lpv_threshold_mag"] = thr
    per = per[per["class_label"].notna()].copy()
    # a star can sit in two SOS tables (e.g. ECL and ROT): keep the first by class order
    per["class_rank"] = per["class_label"].map({c: i for i, c in enumerate(CLASS_ORDER)})
    per = per.sort_values(["gaia_id", "class_rank"]).drop_duplicates("gaia_id", keep="first")

    ind = vsx_independence(per["vsx_name"], per["vsx_period"].to_numpy(float), per["gaia_period"].to_numpy(float))
    per = pd.concat([per, ind], axis=1)
    per["vsx_period_independent"] = per["vsx_indep_class"].eq("independent")
    per["vsx_period_relation"] = period_relation(per["gaia_period"], per["vsx_period"])
    per["cell"] = sky_cell(per["ra"], per["dec"])
    per["score"] = per["g_n_detected"].fillna(0) + rng.uniform(0, 0.5, len(per))

    chosen = []
    for label in CLASS_ORDER[:-2]:
        p = per[per["class_label"] == label]
        if label == "ECL":
            parts = [pick_class(p[p["ecl_morph"] == m], N_PER_CLASS // 2, rng, f"ECL/{m}", stats)
                     for m in ("detached", "contact_like")]
            chosen += parts
        else:
            chosen.append(pick_class(p, N_PER_CLASS, rng, label, stats))
    sel = pd.concat(chosen)
    sel["set"] = "periodic"
    sel["period"] = sel["gaia_period"]
    sel["period_source"] = sel["class_label"].map(PERIOD_SOURCE)
    # pool-level agreement statistics (before the class-balanced draw)
    pool_agree = {}
    for label, g in per.groupby("class_label"):
        d = {}
        for name, sub in (("independent", g[g["vsx_period_independent"]]), ("any_vsx_period", g[g["vsx_period"].gt(0)])):
            vc = pd.Series(period_relation(sub["gaia_period"], sub["vsx_period"])).value_counts()
            d[name] = {"n": int(len(sub)), **{k_: int(vc.get(k_, 0)) for k_ in ("1x", "2x", "0.5x", "other")}}
        d["indep_class"] = g["vsx_indep_class"].value_counts().to_dict()
        pool_agree[label] = d
    stats["pool_agreement"] = pool_agree

    # ======================================================================= AGN
    log("AGN (Gaia DR3 classifier)")
    agn = enrich(agn_t[agn_t["gaia_id"].isin(cand_ids)][["gaia_id", "best_class_name", "best_class_score",
                                                          "classifier_name"]].copy())
    agn["gal_b"] = galactic_b(agn["ra"], agn["dec"])
    n_a0 = len(agn)
    in_sos = agn["gaia_id"].isin(sos["gaia_id"])
    vtype = agn["vsx_type"].fillna("").str.upper()
    stellar_vsx = agn["vsx_name"].notna() & ~vtype.str.contains("QSO|AGN|BLLAC|BLAZAR|GAL|BLLAC")
    agn = agn[agn["g_mag_median"].between(*AGN_G) & (agn["g_n_detected"] >= MIN_G_DET)
              & (agn["gal_b"].abs() >= AGN_MIN_ABS_B) & ~in_sos.loc[agn.index] & ~stellar_vsx.loc[agn.index]]
    stats["agn_pool"] = {"classifier_AGN_total": int(len(agn_all)), "thinned": int(len(agn_t)),
                         "after_mag_epoch_b_sos_vsx_cuts": int(len(agn)), "removed_in_sos": int(in_sos.sum()),
                         "removed_stellar_vsx": int(stellar_vsx.sum()), "n_before_cuts": int(n_a0),
                         "score_quantiles": agn_all["best_class_score"].quantile([0.1, 0.5, 0.9]).round(3).tolist()}
    agn["cell"] = sky_cell(agn["ra"], agn["dec"]) * 3 + np.digitize(agn["g_mag_median"], [18.0, 18.8])
    agn["score"] = agn["best_class_score"] + rng.uniform(0, 1e-3, len(agn))
    agn_sel = round_robin(agn, "cell", "score", N_AGN, rng)
    agn_sel = agn_sel.rename(columns={"best_class_name": "clf_class", "best_class_score": "clf_score",
                                      "classifier_name": "clf_name"})
    agn_sel["set"] = "agn"
    agn_sel["class_label"] = "AGN"
    agn_sel["sel_tier"] = "agn"

    # ======================================================================= CONST (GAPS)
    log("constant stars (GAPS field)")
    gz = src[src["dist_m31_deg"] < GAPS_SCAN_RADIUS].copy()
    in_clf = gz["gaia_id"].isin(clf_gaps["source_id"])
    in_sos_g = gz["gaia_id"].isin(sos["gaia_id"])
    linked = gz["gaia_id"].isin(vsx["gaia_id"])
    inside = gz["dist_m31_deg"] < GAPS_RADIUS_DEG
    # the GAPS edge: G 14-18 epoch-photometry sources per ring, and the share that is NOT a
    # variability candidate (no classifier row, no SOS row)
    rings = []
    for lo, hi in [(0, 2), (2, 4), (4, 5), (5, 5.4), (5.4, 5.5), (5.5, 5.6), (5.6, 6), (6, 7.5)]:
        r = gz["dist_m31_deg"].between(lo, hi, inclusive="left")
        area = 2 * np.pi * (np.cos(np.radians(lo)) - np.cos(np.radians(hi))) * (180 / np.pi) ** 2
        rings.append({"r_lo": lo, "r_hi": hi, "n_G14_18": int(r.sum()), "per_deg2": round(float(r.sum() / area), 1),
                      "n_not_variability_candidate": int((r & ~in_clf & ~in_sos_g).sum())})
    stats["gaps_edge_G14_18"] = rings
    log("  GAPS edge, all sources:\n" + pd.DataFrame(stats["gaps_ring_counts_all_sources"]).to_string())
    log("  GAPS edge, G 14-18:\n" + pd.DataFrame(rings).to_string())
    # M31 disk / M32 / NGC 205 exclusion ellipse (a=2.0 deg, b=0.7 deg, PA=38 deg) -- crowded, M31 members
    dx = (gz["ra"] - M31_RA) * np.cos(np.radians(M31_DEC))
    dy = gz["dec"] - M31_DEC
    pa_ = np.radians(38.0)
    u = dx * np.sin(pa_) + dy * np.cos(pa_)
    v = dx * np.cos(pa_) - dy * np.sin(pa_)
    in_disk = (u / 2.0) ** 2 + (v / 0.7) ** 2 < 1
    c = gz[inside & ~in_clf & ~in_sos_g & ~linked & ~in_disk & gz["g_mag_median"].between(*CONST_G)
           & (gz["g_n_detected"] >= MIN_G_DET)].copy()
    # residual-variable guard: G 5-95% range must be < 2x the running median at that magnitude
    mb = np.floor(c["g_mag_median"] * 4) / 4
    med = c.groupby(mb)["g_amp_p05_p95"].transform("median")
    quiet = c["g_amp_p05_p95"] < 2 * med
    stats["const_pool"] = {"gaps_sources_scanned": int(inside.sum()), "not_variable_candidate": int((inside & ~in_clf & ~in_sos_g).sum()),
                           "after_vsx_disk_mag_epoch_cuts": int(len(c)), "removed_amp_outliers": int((~quiet).sum()),
                           "removed_vsx_linked": int((inside & ~in_clf & ~in_sos_g & linked).sum()),
                           "removed_m31_disk_ellipse": int((inside & ~in_clf & ~in_sos_g & in_disk).sum())}
    c = c[quiet]
    c = c.merge(spu[spu_keep], on="gaia_id", how="left")
    # cells: 4 G-mag bins (14-15-16-17-18) x 4 position-angle quadrants around M31
    quad = (np.degrees(np.arctan2((c["dec"] - M31_DEC).to_numpy(),
                                  ((c["ra"] - M31_RA) * np.cos(np.radians(M31_DEC))).to_numpy())) % 360 // 90)
    c["cell"] = np.digitize(c["g_mag_median"], [15.0, 16.0, 17.0]) * 4 + quad.astype(int)
    c["score"] = rng.uniform(size=len(c))
    const_sel = round_robin(c, "cell", "score", N_CONST, rng)
    const_sel["set"] = "const"
    const_sel["class_label"] = "CONST"
    const_sel["sel_tier"] = "const"

    # ======================================================================= write
    tg = pd.concat([sel, agn_sel, const_sel], ignore_index=True)
    tg["source_id"] = "GDR3_" + tg["gaia_id"].astype("int64").astype(str)
    assert tg["source_id"].is_unique, "duplicate source ids"
    # HATS leaf path ('.../Norder=2/Dir=0/Npix=1.parquet') -> varchive curve/summary file stem ('Norder2_Npix1')
    lf = tg["leaf"].str.extract(r"Norder=(\d+)/Dir=\d+/Npix=(\d+)\.parquet$")
    assert lf.notna().all().all(), "unparsable HATS leaf path"
    tg["leaf_file"] = "Norder" + lf[0] + "_Npix" + lf[1]
    for c_ in ("period", "gaia_period"):
        if c_ not in tg:
            tg[c_] = np.nan
    tg.loc[tg["set"] != "periodic", ["period", "gaia_period"]] = np.nan
    if "vsx_period_independent" in tg:
        tg["vsx_period_independent"] = tg["vsx_period_independent"].astype("boolean")
        tg.loc[tg["set"] != "periodic", "vsx_period_independent"] = pd.NA
    front = ["source_id", "gaia_id", "set", "class_label", "sel_tier", "ra", "dec", "period", "period_source",
             "gaia_period", "sos_table", "sos_type", "vsx_name", "vsx_type", "vsx_period", "vsx_period_independent",
             "vsx_indep_class", "vsx_period_relation", "leaf_file", "leaf"]
    tg = tg[front + [c_ for c_ in tg.columns if c_ not in front and c_ not in ("cell", "score", "thin_label",
                                                                               "class_rank")]]
    tg["gaia_id"] = tg["gaia_id"].astype("int64")
    tg.to_csv(a.out_dir / "targets.csv", index=False)
    stats["selected_counts"] = tg.groupby(["set", "class_label"]).size().rename("n").reset_index().to_dict("records")
    stats["n_leaves"] = int(tg["leaf"].nunique())
    (a.out_dir / "selection_stats.json").write_text(json.dumps(stats, indent=1, default=_json_default))
    log(f"wrote {len(tg)} targets in {tg['leaf'].nunique()} HATS leaves -> {a.out_dir / 'targets.csv'}")
    print(tg.groupby(["set", "class_label", "sel_tier"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
