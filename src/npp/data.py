"""Real light-curve loaders -> LCInput lists (with catalogue metadata)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import LCInput

ROOT = Path(__file__).resolve().parents[2]
LAMBDA = {"u": 355.0, "g": 469.0, "r": 617.0, "i": 748.0, "z": 893.0,
          "zg": 472.0, "zr": 633.0, "zi": 782.0, "V": 551.0, "asas_g": 480.0}


def _lc(bands: dict, f_max: float, **kw) -> LCInput:
    """bands: {lambda_nm: (t, y, dy)}; slots assigned by ascending wavelength."""
    lams = sorted(bands)
    t, y, dy, b = [], [], [], []
    for j, lam in enumerate(lams):
        tt, yy, ee = (np.asarray(a, np.float64) for a in bands[lam])
        ok = np.isfinite(tt) & np.isfinite(yy) & np.isfinite(ee) & (ee > 0)
        t.append(tt[ok]); y.append(yy[ok]); dy.append(ee[ok]); b.append(np.full(ok.sum(), j))
    return LCInput(t=np.concatenate(t), y=np.concatenate(y), dy=np.concatenate(dy),
                   band=np.concatenate(b), lam=np.asarray(lams, float), f_max=f_max, **kw)


def load_asassn(f_max=50.0, extension=True):
    """ASAS-SN g-band benchmark stars (from cuPeriod's benchmarks/dataset), VSX periods."""
    df = pd.read_parquet(ROOT / "data" / "asassn" / "light_curves.parquet")
    lcs, meta = [], []
    for r in df.itertuples():
        p = float(r.vsx_period)
        lcs.append(_lc({LAMBDA["asas_g"]: (r.jd, r.mag, r.mag_err)}, f_max,
                       f_true=1.0 / p, periodic=True))
        meta.append({"id": str(r.asas_sn_id), "type": r.vsx_type, "broad": r.broad_class,
                     "p_cat": p, "n_det": int(r.n_det), "baseline": float(r.baseline)})
    return lcs, pd.DataFrame(meta)


def load_s82(bands=("g", "r", "i"), f_max=25.0):
    """SDSS Stripe 82 RR Lyrae (Sesar+2010), any subset of ugriz."""
    df = pd.read_parquet(ROOT / "data" / "s82" / "s82_rrlyrae.parquet")
    lcs, meta = [], []
    for sid, g in df.groupby("sesar_id", sort=True):
        g = g.set_index("band")
        p = float(g.p_sesar.iloc[0])
        bd = {LAMBDA[b]: (g.loc[b, "mjd"], g.loc[b, "mag"], g.loc[b, "mag_err"]) for b in bands}
        lcs.append(_lc(bd, f_max, f_true=1.0 / p, periodic=True))
        meta.append({"id": int(sid), "type": "RR" + g.rrl_type.iloc[0], "p_cat": p,
                     "n_det": int(sum(len(g.loc[b, "mjd"]) for b in bands))})
    return lcs, pd.DataFrame(meta)


def load_ztf(f_max=50.0, path=None, bands=("g", "r", "i")):
    """ZTF DR24 validation set built by data_scripts/ (long format, one row per source x band).

    Heliocentric times (``hmjd``). ``gold`` marks periodic stars whose Chen+2020 period is
    confirmed by an independent VSX period (same period within 1%).
    """
    path = Path(path) if path else ROOT / "data" / "ztf" / "ztf_validation.parquet"
    df = pd.read_parquet(path)
    lam = {"g": LAMBDA["zg"], "r": LAMBDA["zr"], "i": LAMBDA["zi"]}
    lcs, meta = [], []
    for sid, g in df.groupby("source_id", sort=False):
        g = g[g.band.isin(bands)]
        if g.empty:
            continue
        r0 = g.iloc[0]
        periodic = r0["set"] == "periodic"
        p = float(r0["chen_period"]) if periodic else np.nan
        bd = {lam[row.band]: (row.hmjd, row.mag, row.mag_err) for row in g.itertuples()}
        lcs.append(_lc(bd, f_max, f_true=1.0 / p if periodic else np.nan, periodic=periodic))
        meta.append({"id": sid, "set": r0["set"], "type": r0["class_label"], "p_cat": p,
                     "vsx_type": r0["vsx_type"], "p_vsx": r0["vsx_period"],
                     "vsx_indep": bool(r0["vsx_period_independent"]) if periodic else False,
                     "vsx_rel": r0["vsx_period_relation"],
                     "gold": bool(periodic and r0["vsx_period_independent"]
                                  and r0["vsx_period_relation"] == "1x"),
                     "n_det": int(sum(len(x) for x in g.mjd)), "bands": "".join(sorted(g.band))})
    return lcs, pd.DataFrame(meta)


SURVEY_LAMBDA = {
    "ogle": {"V": 551.0, "I": 806.0},
    "gaia": {"BP": 510.0, "G": 621.0, "RP": 777.0},
    "tess": {"T": 800.0},
    "lsst": {"u": 367.0, "g": 482.0, "r": 622.0, "i": 755.0, "z": 869.0, "y": 971.0},
}


def load_long(path, survey, f_max=50.0, max_bands=3):
    """Generic loader for the long-format validation sets (one row per source x band, list
    columns time/mag/mag_err) built in data/<survey>/ -- used for OGLE, Gaia, TESS and LSST.
    A source with more than ``max_bands`` bands keeps the best-sampled ones (LSST's ugrizy)."""
    df = pd.read_parquet(path)
    lam = SURVEY_LAMBDA[survey]
    lcs, meta = [], []
    for sid, g in df.groupby("source_id", sort=False):
        g = g[g.band.isin(list(lam))]
        if g.empty:
            continue
        if len(g) > max_bands:
            g = g.assign(_n=g.mag.map(len)).sort_values("_n", ascending=False).head(max_bands)
        r0 = g.iloc[0]
        periodic = r0["set"] == "periodic"
        p = float(r0["period"]) if periodic else np.nan
        bd = {lam[row.band]: (row.time, row.mag, row.mag_err) for row in g.itertuples()}
        lcs.append(_lc(bd, f_max, f_true=1.0 / p if periodic and p > 0 else np.nan,
                       periodic=periodic))
        meta.append({"id": sid, "set": r0["set"], "type": r0["class_label"], "p_cat": p,
                     "gold": bool(r0["gold"]) if "gold" in g else periodic,
                     "field": r0.get("field", None), "n_det": int(sum(len(x) for x in g.mag)),
                     "bands": ",".join(sorted(g.band)),
                     **{k: r0[k] for k in ("vsx_type", "author", "frac_forced") if k in g}})
    return lcs, pd.DataFrame(meta)


def load_ogle(f_max=50.0):
    return load_long(ROOT / "data" / "ogle" / "ogle_validation.parquet", "ogle", f_max)


def load_gaia(f_max=50.0):
    return load_long(ROOT / "data" / "gaia" / "gaia_validation.parquet", "gaia", f_max)


def load_tess(f_max=23.5):
    """TESS 1-3 sectors binned to 30 min (Nyquist 24 c/d), VSX periods (data_scripts/tess_build.py)."""
    return load_long(ROOT / "data" / "tess" / "tess_validation.parquet", "tess", f_max)


def load_lsst(f_max=50.0, forced_only=False):
    """Rubin LSSTCam alert-stream photometry from ALeRCE/Fink, VSX periods (data_scripts/lsst_build.py).
    ``forced_only``: drop the 5-sigma-selected detection-only epochs (Fink forced photometry alone)."""
    name = "lsst_forced_validation.parquet" if forced_only else "lsst_validation.parquet"
    return load_long(ROOT / "data" / "lsst" / name, "lsst", f_max)
