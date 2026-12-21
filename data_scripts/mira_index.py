"""Match cached Chen Mira positions to the local ZTF archive and locate ASAS-SN stars.

Read only source summaries. Run from the NPP repository root.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree


def xyz(ra, dec):
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack((np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), np.sin(d)))


def batches(root, columns, filters=None):
    paths = sorted(root.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(root)
    for i in range(0, len(paths), 64):
        yield pq.read_table(paths[i:i+64], columns=columns, filters=filters).to_pandas()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, default=Path("../varchive/staging"))
    args = parser.parse_args()
    dest = Path("data/mira")
    dest.mkdir(exist_ok=True)
    fields = ["native_id", "ra_deg", "dec_deg"]
    asas = pd.read_parquet("data/asassn/light_curves.parquet", columns=["asas_sn_id"])
    ids = asas.asas_sn_id.astype(int).tolist()
    stars = pd.concat(batches(args.staging / "asassn/sources", fields, [("native_id", "in", ids)]))
    stars = stars.drop_duplicates("native_id")
    print("ASAS-SN positions", len(stars), "of", len(ids), flush=True)
    stars.to_parquet(dest / "asassn.parquet", index=False)
    pool = pd.read_csv("data/ztf/catalogs/chen_pool_Mira.csv")
    tree = cKDTree(xyz(pool.RAJ2000, pool.DEJ2000))
    matches = []
    cols = fields + ["n_detected", "leaf", "band"]
    for batch in batches(args.staging / "ztf/pass2/sources", cols):
        batch = batch.dropna(subset=["ra_deg", "dec_deg"])
        dist, idx = tree.query(xyz(batch.ra_deg, batch.dec_deg), distance_upper_bound=np.deg2rad(1/3600))
        ok = np.isfinite(dist)
        if ok.any():
            matches.append(batch[ok].assign(ID=pool.ID.to_numpy()[idx[ok]], distance=dist[ok]))
    stars = pd.concat(matches, ignore_index=True)
    print("Matched ZTF Miras", stars.ID.nunique(), "in", stars.leaf.nunique(), "leaves")
    stars.to_parquet(dest / "ztf.parquet", index=False)


if __name__ == "__main__":
    main()
