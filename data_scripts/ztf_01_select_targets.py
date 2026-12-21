"""Select targets for the real multi-band ZTF validation set.

Three sets:

* ``periodic`` -- stratified sample of the ZTF periodic-variable catalogue of
  Chen et al. 2020 (ApJS 249, 18; VizieR J/ApJS/249/18/table2), cross-matched
  to VSX (VizieR B/vsx/vsx, 3 arcsec).
* ``qso``      -- SDSS DR16Q quasars (Lyke et al. 2020; VizieR VII/289/dr16q).
* ``const``    -- SDSS Stripe 82 standard (non-variable) stars
  (Ivezic et al. 2007; VizieR J/AJ/134/973/stdcat).

Every catalogue query result is cached as CSV under ``<out>/catalogs/`` so a
re-run is offline and deterministic.  The selection itself is seeded.

Usage (from anywhere; paths are arguments)::

    python -I ztf_01_select_targets.py <out_dir>        # out_dir = data/ztf

Writes ``<out_dir>/targets.csv`` (one row per source) and
``<out_dir>/selection_stats.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TAP = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
XMATCH = "http://cdsxmatch.u-strasbg.fr/xmatch/api/v1/sync"

CHEN = '"J/ApJS/249/18/table2"'
SEED = 20261022

# Chen Type -> harmonised label used in the dataset
CLASSES = [
    ("EW", "EW"),
    ("EA", "EA"),
    ("RR", "RRab"),
    ("RRc", "RRc"),
    ("CEP", "Cep-I"),
    ("CEPII", "Cep-II"),
    ("DSCT", "DSCT"),
    ("BYDra", "BYDra"),
    ("RSCVN", "RSCVn"),
    ("SR", "SR"),
    ("Mira", "Mira"),
]

N_PER_CLASS = 106          # ~100 survive the light-curve cuts
FRAC_VSX_TIER = 0.6        # share of each class drawn first from stars with an independent VSX period
POOL_CAP = 6000            # thin each class pool server-side to about this many rows
N_QSO = 212
N_CONST = 212

CHEN_COLS = [
    "ID", "Seq", "RAJ2000", "DEJ2000", "Per", "R21", "phi21", "T0", "gmag", "rmag",
    '"Per-g"', '"Per-r"', "Ng", "Nr", '"R21-g"', '"R21-r"', '"phi21-g"', '"phi21-r"',
    '"R2-g"', '"R2-r"', "gAmp", "rAmp", '"log(FAP-g)"', '"log(FAP-r)"', "Type",
    '"Dmin-g"', '"Dmin-r"',
]
CHEN_WHERE = "rmag BETWEEN 13.5 AND 18.5 AND Nr >= 30"


# ----------------------------------------------------------------------------- I/O helpers

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _post(url, retries=5, **kw):
    for k in range(retries):
        try:
            r = requests.post(url, timeout=600, **kw)
            if r.status_code == 200:
                return r
            log(f"  HTTP {r.status_code} from {url}: {r.text[:300]!r}")
            if 400 <= r.status_code < 500:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:1500]}")
        except requests.RequestException as e:  # pragma: no cover - network
            log(f"  {type(e).__name__}: {e}")
        time.sleep(10 * 2 ** k)
    raise RuntimeError(f"giving up on {url}")


def _check_csv(text: str, what: str) -> None:
    head = text.lstrip()[:200]
    if head.startswith("<") or "QUERY_STATUS" in text[:2000]:
        raise RuntimeError(f"{what}: service returned an error document: {text[:800]}")


def tap(adql: str, cache: Path) -> pd.DataFrame:
    """VizieR TAP sync query -> DataFrame, cached as CSV."""
    if not cache.exists():
        log(f"TAP -> {cache.name}")
        r = _post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                             "MAXREC": "2000000", "QUERY": adql})
        _check_csv(r.text, cache.name)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(r.text, encoding="utf-8")
        tmp.replace(cache)
    return pd.read_csv(cache, low_memory=False)


def xmatch(df: pd.DataFrame, key: str, ra: str, dec: str, cat2: str,
           cache: Path, radius_arcsec: float = 3.0) -> pd.DataFrame:
    """CDS XMatch (all matches within radius), cached.  Returns key + cat2 columns + angDist."""
    if not cache.exists():
        log(f"XMatch {len(df)} rows vs {cat2} -> {cache.name}")
        up = df[[key, ra, dec]].rename(columns={key: "xm_key", ra: "xm_ra", dec: "xm_dec"})
        buf = io.StringIO()
        up.to_csv(buf, index=False)
        r = _post(XMATCH,
                  data={"request": "xmatch", "distMaxArcsec": str(radius_arcsec),
                        "RESPONSEFORMAT": "csv", "colRA1": "xm_ra", "colDec1": "xm_dec",
                        "cat2": cat2},
                  files={"cat1": ("cat1.csv", buf.getvalue().encode())})
        _check_csv(r.text, cache.name)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(r.text, encoding="utf-8")
        tmp.replace(cache)
    out = pd.read_csv(cache, low_memory=False)
    return out.rename(columns={"xm_key": key})


def nearest(xm: pd.DataFrame, key: str) -> pd.DataFrame:
    if len(xm) == 0:
        return xm
    return xm.sort_values("angDist").drop_duplicates(key, keep="first")


# ----------------------------------------------------------------------------- sky spreading

DEC_EDGES = np.degrees(np.arcsin(np.array([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])))  # equal-area bands, dec>-30
N_RA_BINS = 8


def sky_cell(ra, dec) -> np.ndarray:
    ib = np.clip(np.searchsorted(DEC_EDGES, np.asarray(dec), side="right") - 1, 0, len(DEC_EDGES) - 2)
    ir = (np.asarray(ra) % 360.0 // (360.0 / N_RA_BINS)).astype(int)
    return ib * N_RA_BINS + ir


def round_robin(df: pd.DataFrame, cell_col: str, score_col: str, n: int,
                rng: np.random.Generator) -> pd.DataFrame:
    """Pick n rows spread over cells: each pass takes the best-scoring remaining row of
    every non-empty cell (cells visited in a random order), until n rows are taken."""
    if n <= 0 or len(df) == 0:
        return df.iloc[:0]
    queues = {c: g.sort_values(score_col, ascending=False).index.tolist()
              for c, g in df.groupby(cell_col)}
    picked = []
    while len(picked) < n and queues:
        cells = list(queues)
        rng.shuffle(cells)
        for c in cells:
            if len(picked) >= n:
                break
            q = queues[c]
            picked.append(q.pop(0))
            if not q:
                del queues[c]
    return df.loc[picked]


# ----------------------------------------------------------------------------- VSX period independence

def period_relation(p_ref: np.ndarray, p_vsx: np.ndarray, tol: float = 0.01) -> np.ndarray:
    """'1x' / '2x' / '0.5x' / 'other' / '' (no VSX period) -- VSX period relative to Chen's."""
    out = np.full(len(p_ref), "", dtype=object)
    ok = np.isfinite(p_vsx) & (p_vsx > 0) & np.isfinite(p_ref) & (p_ref > 0)
    r = np.where(ok, p_vsx / np.where(ok, p_ref, 1.0), np.nan)
    out[ok] = "other"
    for lab, m in (("1x", 1.0), ("2x", 2.0), ("0.5x", 0.5)):
        sel = ok & (np.abs(r / m - 1.0) <= tol)
        out[sel] = lab
    return out


def vsx_copy_of_chen(df: pd.DataFrame, rel_tol: float = 3e-7) -> np.ndarray:
    """True when the VSX entry very likely took its period from ZTF / Chen+2020.

    VSX ingested Chen+2020: most matches are "ZTF J..." entries, and many older entries
    (LINEAR, Gaia DR2, PS1, CSS, ...) were *revised* with Chen's ephemeris.  Flag as a copy:
      * the VSX name is a ZTF designation, or
      * the VSX period equals one of Chen's periods (Per, Per-g, Per-r, or x2 / x0.5 of them)
        to |dP|/P < 3e-7 (identical digits; independent determinations essentially never
        agree that well -- the pool's distribution has a clean gap there), or
      * the VSX epoch equals Chen's T0 (HJD) to 2e-3 d (ephemeris copied).
    """
    pv = df["vsx_period"].to_numpy(dtype=float, copy=True)
    copy = df["vsx_name"].fillna("").str.upper().str.startswith("ZTF").to_numpy(dtype=bool, copy=True)
    for c in ("chen_period", "chen_per_g", "chen_per_r"):
        pc = df[c].to_numpy(dtype=float, copy=True)
        for m in (1.0, 2.0, 0.5):
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.abs(pv / (m * pc) - 1.0)
            copy |= np.isfinite(rel) & (rel < rel_tol)
    ep = df["vsx_epoch_hjd"].to_numpy(dtype=float, copy=True)
    t0 = df["chen_t0_hmjd"].to_numpy(dtype=float, copy=True) + 2400000.5
    with np.errstate(invalid="ignore"):
        copy |= np.isfinite(ep) & (np.abs(ep - t0) < 2e-3)
    return copy


# ----------------------------------------------------------------------------- the three sets

def build_periodic(cat_dir: Path, rng: np.random.Generator, stats: dict) -> pd.DataFrame:
    pools = []
    for ctype, label in CLASSES:
        cnt = tap(f"SELECT COUNT(*) AS n FROM {CHEN} WHERE Type='{ctype}' AND {CHEN_WHERE}",
                  cat_dir / f"chen_count_{ctype}.csv")
        n_all = int(cnt.iloc[0, 0])
        k = max(1, math.ceil(n_all / POOL_CAP))
        thin = f" AND MOD(Seq, {k}) = 0" if k > 1 else ""
        pool = tap(f"SELECT {', '.join(CHEN_COLS)} FROM {CHEN} WHERE Type='{ctype}' AND {CHEN_WHERE}{thin}",
                   cat_dir / f"chen_pool_{ctype}.csv")
        pool["class_label"] = label
        pool["pool_thin_k"] = k
        stats.setdefault("chen_pool", {})[label] = {"n_after_cuts": n_all, "thin_k": k, "pool": len(pool)}
        log(f"  {label:7s} after cuts {n_all:7d}  thin k={k:3d}  pool {len(pool)}")
        pools.append(pool)
    pool = pd.concat(pools, ignore_index=True)
    pool = pool.rename(columns={
        "ID": "chen_id", "Seq": "chen_seq", "RAJ2000": "ra", "DEJ2000": "dec", "Per": "chen_period",
        "R21": "chen_r21", "phi21": "chen_phi21", "T0": "chen_t0_hmjd", "gmag": "chen_gmag",
        "rmag": "chen_rmag", "Per-g": "chen_per_g", "Per-r": "chen_per_r", "Ng": "chen_ng",
        "Nr": "chen_nr", "R21-g": "chen_r21_g", "R21-r": "chen_r21_r", "phi21-g": "chen_phi21_g",
        "phi21-r": "chen_phi21_r", "R2-g": "chen_r2_g", "R2-r": "chen_r2_r", "gAmp": "chen_amp_g",
        "rAmp": "chen_amp_r", "log(FAP-g)": "chen_logfap_g", "log(FAP-r)": "chen_logfap_r",
        "Type": "chen_class", "Dmin-g": "chen_dmin_g", "Dmin-r": "chen_dmin_r"})

    # VSX for the whole pool (so the agreement statistics also exist for a large sample)
    xm = nearest(xmatch(pool, "chen_seq", "ra", "dec", "vizier:B/vsx/vsx",
                        cat_dir / "xmatch_chen_pool_vsx.csv"), "chen_seq")
    pool = attach_vsx(pool, xm, "chen_seq")
    pool["vsx_copy_of_chen"] = vsx_copy_of_chen(pool)
    pool["vsx_period_independent"] = pool["vsx_period"].gt(0) & ~pool["vsx_copy_of_chen"]
    pool["vsx_period_relation"] = period_relation(pool["chen_period"].to_numpy(float), pool["vsx_period"].to_numpy(float))
    stats["chen_pool_vsx"] = agreement_table(pool)

    pool["cell"] = sky_cell(pool["ra"], pool["dec"])
    # "prefer many epochs": rank by Chen-era detections (g+r), tiny random jitter breaks ties
    pool["score"] = pool["chen_ng"].fillna(0) + pool["chen_nr"].fillna(0) + rng.uniform(0, 0.5, len(pool))

    chosen = []
    for _, label in CLASSES:
        p = pool[pool["class_label"] == label]
        n1 = int(round(N_PER_CLASS * FRAC_VSX_TIER))
        t1 = round_robin(p[p["vsx_period_independent"]], "cell", "score", n1, rng)
        rest = p.drop(t1.index)
        t2 = round_robin(rest, "cell", "score", N_PER_CLASS - len(t1), rng)
        t1 = t1.assign(sel_tier="vsx_indep")
        t2 = t2.assign(sel_tier="open")
        chosen += [t1, t2]
        log(f"  {label:7s} picked {len(t1)} (indep-VSX tier) + {len(t2)} (open tier)")
    sel = pd.concat(chosen)
    sel["set"] = "periodic"
    sel["source_id"] = "CHEN_" + sel["chen_id"].str.replace(" ", "", regex=False)
    return sel.drop(columns=["cell", "score"])


def attach_vsx(df: pd.DataFrame, xm: pd.DataFrame, key: str) -> pd.DataFrame:
    keep = xm[[key, "angDist", "OID", "Name", "Type", "Period", "Epoch", "max", "min", "n_max"]].rename(columns={
        "angDist": "vsx_sep_arcsec", "OID": "vsx_oid", "Name": "vsx_name", "Type": "vsx_type",
        "Period": "vsx_period", "Epoch": "vsx_epoch_hjd", "max": "vsx_max", "min": "vsx_min",
        "n_max": "vsx_band"})
    return df.merge(keep, on=key, how="left")


def agreement_table(df: pd.DataFrame) -> dict:
    out = {}
    for name, sub in (("all_vsx_periods", df[df["vsx_period"].gt(0)]),
                      ("independent_vsx_periods", df[df["vsx_period_independent"]])):
        rel = pd.Series(period_relation(sub["chen_period"].to_numpy(float),
                                        sub["vsx_period"].to_numpy(float)))
        vc = rel.value_counts().to_dict()
        n = len(sub)
        out[name] = {"n": n, **{k: int(vc.get(k, 0)) for k in ("1x", "2x", "0.5x", "other")}}
        per = {}
        for lab, g in sub.groupby("class_label"):
            r = pd.Series(period_relation(g["chen_period"].to_numpy(float), g["vsx_period"].to_numpy(float)))
            v = r.value_counts().to_dict()
            per[lab] = {"n": len(g), **{k: int(v.get(k, 0)) for k in ("1x", "2x", "0.5x", "other")}}
        out[name]["per_class"] = per
    out["n_with_vsx_match"] = int(df["vsx_name"].notna().sum())
    out["n_total"] = len(df)
    return out


def build_qso(cat_dir: Path, rng: np.random.Generator, stats: dict) -> pd.DataFrame:
    # dr16q has case-colliding names (gmag/Gmag, imag/iMAG): quote them
    q = tap('SELECT recno, SDSS, RAJ2000, DEJ2000, z, r_z, umag, "gmag", rmag, "imag", zmag, Extr, '
            'PBAL, "iMAG", MatchG, Plx, e_Plx, pmRA, e_pmRA, pmDE, e_pmDE, SNR '
            'FROM "VII/289/dr16q" WHERE QSO = 1 AND rmag BETWEEN 15 AND 19.5 AND DEJ2000 > -28 '
            'AND MOD(recno, 20) = 0', cat_dir / "dr16q_pool.csv")
    n0 = len(q)
    q = q[q["z"] >= 0.3]                                        # avoid host-dominated low-z AGN
    plx_sig = (q["Plx"] / q["e_Plx"]).abs()
    pm_sig = np.hypot(q["pmRA"] / q["e_pmRA"], q["pmDE"] / q["e_pmDE"])
    star_like = (q["MatchG"] == 1) & ((plx_sig > 4) | (pm_sig > 4))
    q = q[~star_like.fillna(False)].copy()
    q["source_id"] = "DR16Q_J" + q["SDSS"].astype(str).str.strip()
    # drop anything that is in Chen's periodic-variable table
    chen = xmatch(q, "source_id", "RAJ2000", "DEJ2000", "vizier:J/ApJS/249/18/table2",
                  cat_dir / "xmatch_qso_chen.csv")
    q = q[~q["source_id"].isin(chen["source_id"])]
    # VSX: keep AGN-type matches (QSO/AGN/BLLAC/GAL...), drop anything matched to a stellar type
    xm = nearest(xmatch(q, "source_id", "RAJ2000", "DEJ2000", "vizier:B/vsx/vsx",
                        cat_dir / "xmatch_qso_pool_vsx.csv"), "source_id")
    agn = xm["Type"].fillna("").str.upper().str.contains("QSO|AGN|BLLAC|BLAZAR|GAL")
    n_vsx_star = int((~agn).sum())
    q = q[~q["source_id"].isin(xm.loc[~agn, "source_id"])]
    q = attach_vsx(q, xm, "source_id")
    # sky cells x 3 r-mag bins, so bright (high-S/N) quasars are not swamped by the faint majority
    q["cell"] = sky_cell(q["RAJ2000"], q["DEJ2000"]) * 3 + np.digitize(q["rmag"], [18.0, 18.8])
    q["score"] = rng.uniform(size=len(q))
    sel = round_robin(q, "cell", "score", N_QSO, rng)
    stats["qso_pool"] = {"thinned_pool": n0, "after_z_gaia_chen_vsx_cuts": len(q), "selected": len(sel),
                         "removed_in_chen": int(chen["source_id"].nunique()),
                         "removed_vsx_stellar_type": n_vsx_star}
    sel = sel.rename(columns={
        "RAJ2000": "ra", "DEJ2000": "dec", "SDSS": "qso_sdss_name", "z": "qso_z", "r_z": "qso_z_source",
        "umag": "qso_umag", "gmag": "qso_gmag", "rmag": "qso_rmag", "imag": "qso_imag", "zmag": "qso_zmag",
        "Extr": "qso_ext_r", "PBAL": "qso_pbal", "iMAG": "qso_Mi_z2", "SNR": "qso_spec_snr",
        "recno": "qso_vizier_recno"})
    sel = sel.drop(columns=["MatchG", "Plx", "e_Plx", "pmRA", "e_pmRA", "pmDE", "e_pmDE", "cell", "score"])
    sel["set"] = "qso"
    sel["class_label"] = "QSO"
    sel["sel_tier"] = "qso"
    return sel


def build_const(cat_dir: Path, rng: np.random.Generator, stats: dict) -> pd.DataFrame:
    s = tap('SELECT recno, RAJ2000, DEJ2000, Nep, Ar, umag, Ng, gmag, e_gmag, s_gmag, gchi2, '
            'Nr, rmag, e_rmag, s_rmag, rchi2, Ni, imag, e_imag, s_imag, ichi2, zmag '
            'FROM "J/AJ/134/973/stdcat" WHERE rmag BETWEEN 14 AND 18.5 AND Nr >= 10 '
            'AND rchi2 < 1.5 AND gchi2 < 1.5 AND ichi2 < 1.5 AND MOD(recno, 10) = 0',
            cat_dir / "s82std_pool.csv")
    n0 = len(s)
    ra, de = s["RAJ2000"].to_numpy(), s["DEJ2000"].to_numpy()
    s["source_id"] = [f"S82STD_J{r:09.5f}{d:+09.5f}" for r, d in zip(ra, de)]
    bad = set()
    for cat2, tag in (("vizier:B/vsx/vsx", "vsx"), ("vizier:J/ApJS/249/18/table2", "chen"),
                      ("vizier:J/ApJS/249/18/table3", "chensusp")):
        xm = xmatch(s, "source_id", "RAJ2000", "DEJ2000", cat2, cat_dir / f"xmatch_s82_{tag}.csv")
        stats.setdefault("const_pool", {})[f"removed_{tag}"] = int(xm["source_id"].nunique())
        bad |= set(xm["source_id"])
    s = s[~s["source_id"].isin(bad)].copy()
    ra_wrapped = (s["RAJ2000"] + 60.0) % 360.0                   # stripe runs RA 300..60 -> 0..120
    s["cell"] = (ra_wrapped // 10).astype(int) * 3 + np.digitize(s["rmag"], [15.5, 17.0])
    s["score"] = rng.uniform(size=len(s))
    sel = round_robin(s, "cell", "score", N_CONST, rng)
    stats["const_pool"].update({"thinned_pool": n0, "after_variable_xmatch_cuts": len(s), "selected": len(sel)})
    sel = sel.rename(columns={
        "RAJ2000": "ra", "DEJ2000": "dec", "recno": "s82_vizier_recno", "Nep": "s82_nep", "Ar": "s82_ar",
        "umag": "s82_umag", "Ng": "s82_ng", "gmag": "s82_gmag", "e_gmag": "s82_e_gmag", "s_gmag": "s82_s_gmag",
        "gchi2": "s82_gchi2", "Nr": "s82_nr", "rmag": "s82_rmag", "e_rmag": "s82_e_rmag",
        "s_rmag": "s82_s_rmag", "rchi2": "s82_rchi2", "Ni": "s82_ni", "imag": "s82_imag",
        "e_imag": "s82_e_imag", "s_imag": "s82_s_imag", "ichi2": "s82_ichi2", "zmag": "s82_zmag"})
    sel = sel.drop(columns=["cell", "score"])
    sel["set"] = "const"
    sel["class_label"] = "CONST"
    sel["sel_tier"] = "const"
    return sel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    cat_dir = a.out_dir / "catalogs"
    cat_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    stats: dict = {"seed": SEED, "fetched": time.strftime("%Y-%m-%d")}

    log("periodic (Chen+2020)")
    per = build_periodic(cat_dir, rng, stats)
    stats["chen_selected_vsx"] = agreement_table(per)
    log("quasars (DR16Q)")
    qso = build_qso(cat_dir, rng, stats)
    log("constant stars (Stripe 82 standards)")
    const = build_const(cat_dir, rng, stats)

    tg = pd.concat([per, qso, const], ignore_index=True)
    assert tg["source_id"].is_unique, "duplicate source ids"
    front = ["source_id", "set", "class_label", "sel_tier", "ra", "dec", "chen_class", "chen_period",
             "vsx_name", "vsx_type", "vsx_period", "vsx_sep_arcsec", "vsx_period_independent"]
    tg = tg[front + [c for c in tg.columns if c not in front]]
    tg.to_csv(a.out_dir / "targets.csv", index=False)
    stats["selected_counts"] = tg.groupby(["set", "class_label"]).size().rename("n").reset_index().to_dict("records")
    (a.out_dir / "selection_stats.json").write_text(json.dumps(stats, indent=1, default=int))
    log(f"wrote {len(tg)} targets -> {a.out_dir / 'targets.csv'}")
    print(tg.groupby(["set", "class_label", "sel_tier"]).size().to_string())


if __name__ == "__main__":
    sys.exit(main())
