"""Build the real Rubin/LSST validation set from the public alert-broker services.

DP1 is restricted to data-rights holders, so this uses what is public: LSSTCam alert-stream
photometry as served by ALeRCE (every detection) and Fink (forced photometry, which covers only
part of the survey so far). Periods come from VSX via varchive's spine (read-only).

    python -I lsst_build.py crawl <out_dir>                     # ALeRCE objects called VS
    python -I lsst_build.py match <varchive_staging_dir> <out_dir>
    python -I lsst_build.py fetch <out_dir>

Photometry is the direct-image flux (``scienceFlux``, nJy) at each visit, from Fink's forced
photometry where it exists and from ALeRCE's difference-image detections elsewhere (the
detection-only epochs are a 5-sigma-selected subset; ``frac_forced`` records the mix), turned
into AB magnitudes with Rubin's 31.4 zero point.
"""

from __future__ import annotations

import io
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

ALERCE = "https://api-lsst.alerce.online/"
FINK = "https://api.lsst.fink-portal.org/api/v1/"
STAMP = "stamp_classifier_rubin_beta_20260421"
MIN_DET = 15
MATCH_ARCSEC = 1.5
ZP_NJY = 31.4
BANDS = "ugrizy"
# VSX types kept (clean, periodic) -> class label
TYPES = {"RRAB": "RRab", "RRC": "RRc", "RRD": "RRc", "EW": "EW", "EA": "EA", "EB": "EB", "E": "ECL",
         "ELL": "ELL", "DSCT": "DSCT", "HADS": "DSCT", "SXPHE": "DSCT", "DSCT|GDOR|SXPHE": "DSCT",
         "DCEP": "DCEP", "DCEPS": "DCEP", "CEP": "DCEP", "CWA": "T2CEP", "CWB": "T2CEP", "RVA": "T2CEP",
         "ACEP": "ACEP", "ROT": "ROT", "BY": "ROT", "RS": "ROT", "M": "LPV", "SR": "LPV", "SRA": "LPV",
         "SRB": "LPV", "SR|M": "LPV", "L": "LPV"}


def _get(url, params, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=300)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"GET failed: {url} {params}")


def crawl(out: Path):
    """Every object with >= MIN_DET detections, whatever the stamp classifier called it (known
    variables also land in its AGN and SN classes)."""
    out.mkdir(parents=True, exist_ok=True)
    rows, page = [], 1
    while True:
        js = _get(ALERCE + "object_api/list_objects",
                  {"survey": "lsst", "classifier": STAMP, "n_det": [MIN_DET, 10 ** 7],
                   "page_size": 1000, "page": page, "order_by": "n_det", "order_mode": "DESC"})
        rows += js["items"]
        print(f"page {page}: {len(rows)} objects", flush=True)
        if not js.get("has_next") or not js["items"]:
            break
        page += 1
    df = pd.DataFrame(rows).drop_duplicates("oid")
    print(df.class_name.value_counts().to_dict())
    df.to_parquet(out / "alerce_vs.parquet", index=False)
    print(len(df), "objects;", "deltamjd quantiles",
          df.deltamjd.quantile([0.1, 0.5, 0.9]).round(1).to_dict())


def match(staging: Path, out: Path):
    import pyarrow.parquet as pq
    from scipy.spatial import cKDTree

    obj = pd.read_parquet(out / "alerce_vs.parquet")
    cols = ["vsx_oid", "name", "vsx_ra", "vsx_dec", "vsx_type", "vsx_period", "vsx_period_uncertain_flag",
            "vsx_period_limit", "mag_max", "passband_max"]
    vsx = pq.read_table(staging / "spine" / "spine.parquet", columns=cols).to_pandas()
    # restrict to the area the objects cover (+- 1 deg) before building the tree
    vsx = vsx[(vsx.vsx_dec > obj.meandec.min() - 1) & (vsx.vsx_dec < obj.meandec.max() + 1)]

    def xyz(ra, dec):
        ra, dec = np.radians(ra), np.radians(dec)
        return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]

    tree = cKDTree(xyz(vsx.vsx_ra.values, vsx.vsx_dec.values))
    d, j = tree.query(xyz(obj.meanra.values, obj.meandec.values), distance_upper_bound=np.radians(MATCH_ARCSEC / 3600))
    ok = np.isfinite(d)
    m = obj[ok].reset_index(drop=True)
    v = vsx.iloc[j[ok]].reset_index(drop=True)
    m = pd.concat([m, v], axis=1).assign(sep_arcsec=np.degrees(d[ok]) * 3600)
    print(len(m), "ALeRCE VS objects within", MATCH_ARCSEC, "arcsec of a VSX entry")
    print(m.vsx_type.value_counts().head(25).to_dict())
    keep = m.vsx_type.isin(list(TYPES)) & m.vsx_period.notna() & m.vsx_period_uncertain_flag.isna() \
        & m.vsx_period_limit.isna()
    m = m[keep].assign(class_label=lambda x: x.vsx_type.map(TYPES))
    # one LSST object per VSX star (the closest)
    m = m.sort_values("sep_arcsec").drop_duplicates("vsx_oid")
    m.to_csv(out / "targets.csv", index=False)
    print(len(m), "targets with a clean type and period:", m.class_label.value_counts().to_dict())


def _lightcurve(oid: int) -> pd.DataFrame:
    """Per-visit direct-image photometry: Fink forced photometry, else ALeRCE detections."""
    r = requests.post(FINK + "fp", json={"diaObjectId": str(oid), "output-format": "json",
                                         "columns": "r:visit,r:midpointMjdTai,r:band,r:scienceFlux,"
                                                    "r:scienceFluxErr,r:timeWithdrawnMjdTai"}, timeout=300)
    fp = pd.read_json(io.BytesIO(r.content)) if r.status_code == 200 and r.content.strip() else pd.DataFrame()
    if len(fp):
        fp.columns = [c.split(":", 1)[1] for c in fp.columns]
        if "timeWithdrawnMjdTai" in fp:
            fp = fp[fp.timeWithdrawnMjdTai.isna()]
        fp = fp.rename(columns={"midpointMjdTai": "mjd"}).assign(src="forced")
    det = _get(ALERCE + "lightcurve_api/detections", {"survey_id": "lsst", "oid": oid})
    de = pd.DataFrame(det)
    if len(de):
        de = de[(de.get("psfFlux_flag", 0) == 0) & (de.get("psfFlux_flag_edge", 0) == 0)]
        de = de.assign(band=de["band_name"] if "band_name" in de else de["band"].map(dict(enumerate(BANDS))),
                       src="detection")[["visit", "mjd", "band", "scienceFlux", "scienceFluxErr", "src"]]
    lc = pd.concat([x for x in (fp, de) if len(x)], ignore_index=True) if len(fp) or len(de) else pd.DataFrame()
    if lc.empty:
        return lc
    lc = lc.sort_values("src", key=lambda s: s.map({"forced": 0, "detection": 1})).drop_duplicates("visit")
    lc = lc[(lc.scienceFlux > 0) & (lc.scienceFluxErr > 0) & lc.band.isin(list(BANDS))]
    lc["mag"] = ZP_NJY - 2.5 * np.log10(lc.scienceFlux)
    lc["mag_err"] = 1.0857362 * lc.scienceFluxErr / lc.scienceFlux
    return lc.sort_values("mjd")


def fetch(out: Path, workers=4):
    t = pd.read_csv(out / "targets.csv")
    parts = out / "parts"
    parts.mkdir(exist_ok=True)

    def one(row):
        p = parts / f"{row.oid}.parquet"
        if p.exists():
            return
        try:
            lc = _lightcurve(int(row.oid))
        except Exception as e:
            (parts / f"{row.oid}.skip").write_text(str(e)[:300])
            return
        recs = []
        for b, g in lc.groupby("band"):
            recs.append({"source_id": f"LSST{row.oid}", "band": b, "time": g.mjd.values, "mag": g.mag.values,
                         "mag_err": g.mag_err.values, "is_forced": (g.src == "forced").values,
                         "set": "periodic", "period": row.vsx_period,
                         "class_label": row.class_label, "vsx_type": row.vsx_type, "name": row["name"]
                         if isinstance(row, pd.Series) else row.name, "gold": True,
                         "frac_forced": float((g.src == "forced").mean()), "sep_arcsec": row.sep_arcsec})
        pd.DataFrame(recs).to_parquet(p, index=False)

    rows = [r for _, r in t.iterrows()]
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(one, rows)):
            if k % 50 == 0:
                print(f"{k}/{len(rows)}", flush=True)
    finalize(out)


def _clean(t, m, e):
    """Per-band quality cut. The alert forced photometry carries no pixel flags, and ~0.5% of
    its epochs sit 2-8 mag off with ~10x the typical error: drop points whose error exceeds
    10x the band median, then those far outside the 1-99% range (wide enough for eclipses)."""
    ok = e <= 10 * np.median(e)
    if ok.sum() >= 10:
        lo, hi = np.percentile(m[ok], [1, 99])
        pad = 0.3 * (hi - lo) + 0.05
        ok &= (m >= lo - pad) & (m <= hi + pad)
    return ok


def finalize(out: Path):
    """Raw parts -> cleaned validation set (bands with fewer than 5 points dropped)."""
    df = pd.concat([pd.read_parquet(p) for p in sorted((out / "parts").glob("*.parquet"))], ignore_index=True)
    n_raw = int(sum(len(x) for x in df.mag))
    cols = {"time": [], "mag": [], "mag_err": [], "is_forced": []}
    for t, m, e, f in zip(df.time, df.mag, df.mag_err, df.is_forced):
        t, m, e = (np.asarray(x, float) for x in (t, m, e))
        f = np.asarray(f, bool)
        ok = _clean(t, m, e)
        for c, x in zip(cols, (t, m, e, f)):
            cols[c].append(x[ok])
    for c, v in cols.items():
        df[c] = v
    df = df[df.mag.map(len) >= 5].reset_index(drop=True)
    df.to_parquet(out / "lsst_validation.parquet", index=False)
    # variant without the 5-sigma-selected detection-only epochs: forced photometry alone
    fo = df.copy()
    for c in ("time", "mag", "mag_err"):
        fo[c] = [np.asarray(x)[np.asarray(f, bool)] for x, f in zip(df[c], df.is_forced)]
    fo = fo[fo.mag.map(len) >= 5]
    keep = fo.groupby("source_id").mag.apply(lambda s: sum(len(x) for x in s) >= 20)
    fo = fo[fo.source_id.isin(keep[keep].index)].reset_index(drop=True)
    fo.to_parquet(out / "lsst_forced_validation.parquet", index=False)
    print(fo.source_id.nunique(), "sources with >= 20 forced-photometry points")
    n = df.groupby("source_id").agg(n=("time", lambda s: sum(len(x) for x in s)), cls=("class_label", "first"),
                                    span=("time", lambda s: float(np.ptp(np.concatenate(list(s))))))
    summary = {"built": time.strftime("%Y-%m-%d"), "n_sources": len(n), "per_class": n.cls.value_counts().to_dict(),
               "points_median": float(n.n.median()), "span_quantiles": n.span.quantile([0.1, 0.5, 0.9]).round(1).to_dict(),
               "bands": df.band.value_counts().to_dict(),
               "points_clipped_frac": round(1 - float(n.n.sum()) / n_raw, 4)}
    (out / "lsst_validation_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "crawl":
        crawl(Path(sys.argv[2]))
    elif cmd == "match":
        match(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "finalize":
        finalize(Path(sys.argv[2]))
    else:
        fetch(Path(sys.argv[2]))
