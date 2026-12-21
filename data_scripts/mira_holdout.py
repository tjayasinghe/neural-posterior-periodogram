"""Build a fresh, disjoint, clustered Mira sample from read-only archive snapshots.

Run mira_index.py first. Selection does not use model predictions or agreement
between estimated and catalogue periods. Only selected epochs are cached here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from mira_index import xyz


DEST = Path("data/mira")
SEED = 42017
RADIUS = np.deg2rad(10 / 3600)


def exclusions(staging):
    coords = []
    for name in ("gaia", "ztf", "ogle", "tess", "lsst"):
        df = pd.read_csv(f"data/{name}/targets.csv")
        a, d = ("ra", "dec") if "ra" in df else ("vsx_ra", "vsx_dec")
        coords.extend(xyz(df[a], df[d]))
    asas = pd.read_parquet(DEST / "asassn.parquet")
    coords.extend(xyz(asas.ra_deg, asas.dec_deg))
    # For ASAS-SN IDs missing in this archive, conservatively exclude every
    # VSX position with their exact reported periods. S82 contains only RR Lyrae.
    a = pd.read_parquet("data/asassn/light_curves.parquet", columns=["asas_sn_id", "vsx_period"])
    missing = a[~a.asas_sn_id.isin(asas.native_id)]
    if len(missing):
        v = pd.read_parquet(staging / "identity_2026-10/spine_identified.parquet",
                            columns=["vsx_ra", "vsx_dec"],
                            filters=[("vsx_period", "in", missing.vsx_period.tolist())])
        coords.extend(xyz(v.vsx_ra, v.vsx_dec))
    if not np.isfinite(coords).all():
        raise ValueError("Missing benchmark position")
    return coords


def candidates(staging):
    cat = Path("data/gaia/catalogs")
    s = pd.read_parquet(cat / "sos_pool.parquet", columns=["gaia_id", "gaia_period"],
                        filters=[("sos_type", "=", "LPV")])
    v = pd.read_parquet(cat / "vsx_extract.parquet", columns=["gaia_id"],
                        filters=[("vsx_type", "=", "M")])
    g = pd.read_parquet(cat / "sources_extract.parquet",
                        columns=["gaia_id", "native_id", "leaf", "ra", "dec", "g_n_detected",
                                 "g_mag_p05", "g_mag_p95"])
    g = g.merge(s).merge(v).drop_duplicates("gaia_id")
    g = g[(g.g_n_detected >= 15) & (g.g_mag_p95 - g.g_mag_p05 >= 0.75)].copy()
    g["leaf"] = g.leaf.str.extract(r"Norder=(\d+)/Dir=\d+/Npix=(\d+)").apply(
        lambda p: f"Norder{p.iloc[0]}_Npix{p.iloc[1]}", axis=1)
    g = g.assign(source_id="GDR3_" + g.native_id, period=g.gaia_period)
    yield "gaia", g, 20, 12

    cat = staging / "ogle"
    p = pd.read_parquet(cat / "ogle_periods.parquet", columns=["native_id", "ogle_period", "ogle_table"])
    p = p[p.ogle_table.str.endswith("/lpv/Miras.dat")]
    sources = pd.concat([pd.read_parquet(f, columns=["native_id", "band", "series", "n_detected",
                                                    "ra_deg", "dec_deg"]).assign(leaf=f.stem)
                         for f in sorted((cat / "sources").glob("*lpv*ogle4*.parquet"))])
    sources = sources[sources.series == "iv"]
    i = sources[(sources.band == "I") & (sources.n_detected >= 50)].merge(p)
    v = sources[sources.band == "V"][["native_id", "leaf"]].rename(columns={"leaf": "v_leaf"})
    i = i.merge(v, on="native_id", how="left", validate="one_to_one")
    i = i.assign(source_id=i.native_id, period=i.ogle_period, ra=i.ra_deg, dec=i.dec_deg)
    for field in ("blg", "gd"):
        n = 4 if field == "blg" else 2
        yield "ogle", i[i.leaf.str.startswith(field + "_")], n, 120 // n

    c = pd.read_csv("data/ztf/catalogs/chen_pool_Mira.csv")
    z = pd.read_parquet(DEST / "ztf.parquet")
    z = (z[z.n_detected >= 5].sort_values(["n_detected", "distance", "native_id"],
                                          ascending=[False, True, True])
         .drop_duplicates(["ID", "band"]))
    best = z.drop_duplicates("ID")
    best = best[best.n_detected >= 50].merge(c, on="ID")
    best = best.assign(source_id="CHEN_" + best.ID, period=best.Per, ra=best.RAJ2000, dec=best.DEJ2000)
    yield "ztf", best, 24, 5


def select(staging):
    used = exclusions(staging)
    rng = np.random.default_rng(SEED)
    selected = []
    for survey, frame, count, per_leaf in candidates(staging):
        prior = pd.read_csv(f"data/{survey}/targets.csv", usecols=["source_id"])
        pool = frame[(frame.period > 1) & np.isfinite(frame.period)
                     & ~frame.source_id.isin(prior.source_id)].sort_values("source_id")
        pos = xyz(pool.ra, pool.dec)
        keep = (cKDTree(used).query(pos)[0] > RADIUS) & (cKDTree(pos).query(pos, k=2)[0][:, 1] > RADIUS)
        pool = pool[keep]
        sizes = pool.leaf.value_counts()
        leaves = rng.choice(sorted(sizes[sizes >= per_leaf].index), count, replace=False)
        for leaf in leaves:
            group = pool[pool.leaf == leaf]
            pick = group.iloc[rng.choice(len(group), per_leaf, replace=False)]
            selected.append(pick.assign(survey=survey))
            used.extend(xyz(pick.ra, pick.dec))
    sample = pd.concat(selected, ignore_index=True)
    if not sample.source_id.is_unique:
        raise ValueError("Nonunique source")
    keep = ["survey", "source_id", "period", "ra", "dec", "leaf", "v_leaf"]
    return sample[keep]


def tasks(sample):
    z = pd.read_parquet(DEST / "ztf.parquet")
    z = z[z.n_detected >= 5].sort_values(["n_detected", "distance", "native_id"],
                                        ascending=[False, True, True]).drop_duplicates(["ID", "band"])
    jobs = {}
    for r in sample.itertuples():
        if r.survey == "ztf":
            units = [(u.leaf, u.native_id) for u in z[z.ID == r.source_id[5:]].itertuples()]
        else:
            units = [(r.leaf, r.source_id.removeprefix("GDR3_"))]
            if pd.notna(r.v_leaf):
                units.append((r.v_leaf, r.source_id))
        for leaf, unit in units:
            jobs.setdefault((r.survey, leaf), {})[unit] = r.source_id
    return jobs

def read_leaf(root, job):
    (survey, leaf), ids = job
    cache = DEST / "cache" / f"{survey}_{leaf}.parquet"
    if cache.exists():
        cached = pd.read_parquet(cache)
        if set(cached.source_id) == set(ids.values()):
            return cached
    folder = "ztf/pass2" if survey == "ztf" else survey
    cols = ["native_id", "band", "detected", "bjd_tdb", "mag", "mag_err"]
    cols += {"gaia": ["gaia_time"], "ztf": ["hmjd", "catflags"], "ogle": ["series"]}[survey]
    with (root / folder / "curves" / (leaf + ".parquet")).open("rb") as handle:
        pf = pq.ParquetFile(handle)
        chunks = []
        for j in range(pf.num_row_groups):
            key = pf.read_row_group(j, columns=["native_id"])["native_id"]
            mask = pc.is_in(key, value_set=pa.array(list(ids), type=key.type))
            if pc.any(mask).as_py():
                chunks.append(pf.read_row_group(j, columns=cols).filter(mask).to_pandas())
    df = pd.concat(chunks, ignore_index=True)
    df["source_id"] = df.native_id.map(ids)
    if set(df.source_id) != set(ids.values()):
        raise ValueError(f"Archive mismatch in {leaf}")
    df.to_parquet(cache, index=False)
    return df


def build(survey, targets, data):
    df = pd.concat(data, ignore_index=True)
    df = df[df.detected.fillna(False) & np.isfinite(df.mag) & np.isfinite(df.mag_err)
            & (df.mag_err > 0)].copy()
    df["time"] = df.hmjd if survey == "ztf" else df.bjd_tdb
    df = df[np.isfinite(df.time)]
    if survey == "ogle":
        df = df[(df.series == "iv") & df.time.between(2455197.5, 2461335.5)
                & (df.mag > 0) & (df.mag < 30)]
        df = df.drop_duplicates(["source_id", "band", "time", "mag", "mag_err"])
    elif survey == "gaia":
        df = df.drop_duplicates(["source_id", "band", "gaia_time", "mag"])
    else:
        df = df[df.catflags == 0]
    rows = []
    for (sid, band), group in df.groupby(["source_id", "band"], sort=True):
        if len(group) < 5:
            continue
        g = group.sort_values("time")
        rows.append(dict(source_id=sid, band=band, n=len(g), time=g.time.to_numpy(),
                         mag=g.mag.to_numpy(), mag_err=g.mag_err.to_numpy()))
    frame = pd.DataFrame(rows)
    main, minimum = {"ogle": ("I", 50), "gaia": ("G", 15), "ztf": (None, 50)}[survey]
    good = frame[frame.n >= minimum]
    if main:
        good = good[good.band == main]
    frame = targets.merge(frame[frame.source_id.isin(good.source_id)], on="source_id")
    print(survey, frame.source_id.nunique(), "of", len(targets), "usable", flush=True)
    if frame.empty:
        raise ValueError(f"No valid curves for {survey}")
    frame.to_parquet(DEST / f"{survey}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, default=Path("../varchive/staging"))
    parser.add_argument("--archive", type=Path,
                        default=Path("//laughtale56/Local Backups/varchive/staging_archive"))
    args = parser.parse_args()
    (DEST / "cache").mkdir(exist_ok=True)
    sample = select(args.staging)
    sample.to_parquet(DEST / "selection.parquet", index=False)
    jobs = tasks(sample)
    print("Selected", sample.survey.value_counts().to_dict(), "from", len(jobs), "files", flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for name, targets in sample.groupby("survey", sort=True):
            items = [item for item in jobs.items() if item[0][0] == name]
            data = []
            for i, df in enumerate(executor.map(lambda x: read_leaf(args.archive, x), items), 1):
                data.append(df)
                if i % 5 == 0:
                    print(name, i, "/", len(items), flush=True)
            build(name, targets, data)


if __name__ == "__main__":
    main()
