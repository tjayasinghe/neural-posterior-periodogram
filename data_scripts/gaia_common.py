"""Shared helpers for the gaia_0*.py scripts (Gaia DR3 G/BP/RP validation set).

Everything here only *reads* parquet files from the user's varchive staging tree; nothing
is ever written there.  No code from varchive is imported: the table layouts used below were
read from the parquet schemas and from varchive's CLAUDE.md / docs/decisions ADRs.
"""

from __future__ import annotations

import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SEED = 20261022

# --- varchive layout (relative to <varchive>/staging) -------------------------------------
VARI_DIR = "xmatch/tier_a/vari"                      # raw Gaia DR3 SOS/classifier/spurious tables (TAP, column-projected)
SOURCES_DIR = "gaia/sources"                          # per-star, per-band curve summaries, one file per HATS leaf
LINKS = "links/gaia/links.parquet"                    # varchive_id <-> Gaia DR3 source_id (native_id)
SPINE = "identity/spine_identified.parquet"          # VSX spine with varchive_id
GAIA_VARI = "xmatch/tier_a/gaia_vari.parquet"         # SOS/class/VSX-provenance joined onto the spine
GAIA_ENRICH = "xmatch/tier_a/gaia.parquet"            # gaia_source columns for spine stars

# M31 (NED, ICRS) and the GAPS field radius (Evans et al. 2023, A&A 674, A4; Vallenari et al. 2023)
M31_RA, M31_DEC = 10.684708, 41.268750
GAPS_RADIUS_DEG = 5.5


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_vari_table(staging: Path, name: str, columns=None) -> pa.Table:
    """Concatenate the chunk files of one cached DR3 table (empty chunks are null-typed: skip)."""
    fs = sorted(glob.glob(str(staging / VARI_DIR / name / "*.parquet")))
    if not fs:
        raise FileNotFoundError(f"no chunk files for {name} under {staging / VARI_DIR}")
    ts = [pq.read_table(f, columns=columns) for f in fs]
    ts = [t for t in ts if t.num_rows]
    return pa.concat_tables(ts)


def iter_vari_chunks(staging: Path, name: str, columns=None):
    for f in sorted(glob.glob(str(staging / VARI_DIR / name / "*.parquet"))):
        t = pq.read_table(f, columns=columns)
        if t.num_rows:
            yield t


def ang_sep_deg(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = (np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


# --- sky spreading: 48 equal-area cells (6 bands equal in sin(dec) x 8 RA bins) ---------------
DEC_EDGES = np.degrees(np.arcsin(np.linspace(-1.0, 1.0, 7)))
N_RA_BINS = 8


def sky_cell(ra, dec) -> np.ndarray:
    ib = np.clip(np.searchsorted(DEC_EDGES, np.asarray(dec, float), side="right") - 1, 0, len(DEC_EDGES) - 2)
    ir = (np.asarray(ra, float) % 360.0 // (360.0 / N_RA_BINS)).astype(int)
    return ib * N_RA_BINS + ir


def round_robin(df: pd.DataFrame, cell_col: str, score_col: str, n: int,
                rng: np.random.Generator) -> pd.DataFrame:
    """Pick n rows spread over cells: each pass takes the best-scoring remaining row of every
    non-empty cell (cells visited in a random order), until n rows are taken."""
    if n <= 0 or len(df) == 0:
        return df.iloc[:0]
    queues = {c: g.sort_values(score_col, ascending=False).index.tolist()
              for c, g in df.groupby(cell_col)}
    picked = []
    while len(picked) < n and queues:
        cells = sorted(queues)
        rng.shuffle(cells)
        for c in cells:
            if len(picked) >= n:
                break
            q = queues[c]
            picked.append(q.pop(0))
            if not q:
                del queues[c]
    return df.loc[picked]


# --- period comparison -------------------------------------------------------------------

def period_relation(p_ref, p_vsx, tol: float = 0.01) -> np.ndarray:
    """'1x' / '2x' / '0.5x' / 'other' / '' (no VSX period): VSX period relative to the reference."""
    p_ref = np.asarray(p_ref, float)
    p_vsx = np.asarray(p_vsx, float)
    out = np.full(len(p_ref), "", dtype=object)
    ok = np.isfinite(p_vsx) & (p_vsx > 0) & np.isfinite(p_ref) & (p_ref > 0)
    r = np.where(ok, p_vsx / np.where(ok, p_ref, 1.0), np.nan)
    out[ok] = "other"
    for lab, m in (("1x", 1.0), ("2x", 2.0), ("0.5x", 0.5)):
        out[ok & (np.abs(r / m - 1.0) <= tol)] = lab
    return out


def n_decimals(p) -> np.ndarray:
    """Number of decimals VSX quoted (smallest k with round(p, k) == p); -1 for NaN."""
    p = np.asarray(p, float)
    out = np.full(len(p), -1, dtype=int)
    for k in range(0, 12):
        with np.errstate(invalid="ignore"):
            ok = (out < 0) & np.isfinite(p) & (np.abs(np.round(p, k) - p) <= 1e-9 * np.maximum(1.0, np.abs(p)))
        out[ok] = k
    return out


GAIA_NAME_RE = r"^(?:Gaia\s*(?:DR\d|EDR\d)|GDR\d|GAIA\s*DR\d)"


def vsx_independence(name: pd.Series, p_vsx, p_gaia, informative_rel: float = 1e-6) -> pd.DataFrame:
    """Classify a VSX period as a copy of the Gaia period or an independent determination.

    VSX ingested Gaia DR3 (8.0 M of its 10.3 M records are "Gaia DR3 <id>" imports) and Gaia DR2.
      * ``copy_name``    -- the VSX name is a Gaia DR2/EDR3/DR3 designation;
      * ``copy_digits``  -- the VSX period equals the Gaia DR3 period (x1, x2 or x0.5) after rounding
                            to the number of decimals VSX quotes, and that precision is informative
                            (half a unit in the last quoted digit <= ``informative_rel`` x P), so a
                            chance coincidence is unlikely;
      * ``ambiguous``    -- the same digit match at a coarser quoted precision: could be a rounded
                            copy, could be an independent period that happens to agree;
      * ``independent``  -- any other VSX period;
      * ``none``         -- no VSX period.
    Returns columns vsx_indep_class, vsx_period_ndec, vsx_digit_match.
    """
    p_vsx = np.asarray(p_vsx, float)
    p_gaia = np.asarray(p_gaia, float)
    nd = n_decimals(p_vsx)
    half = 0.5 * 10.0 ** (-np.clip(nd, 0, None))
    dmin = np.full(len(p_vsx), np.inf)
    for m in (1.0, 2.0, 0.5):
        with np.errstate(invalid="ignore"):
            d = np.abs(p_vsx - m * p_gaia)
        dmin = np.fmin(dmin, np.where(np.isfinite(d), d, np.inf))
    digit = np.isfinite(p_vsx) & (dmin <= half * (1 + 1e-6) + 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        informative = (half / p_gaia) <= informative_rel
    gname = name.fillna("").str.match(GAIA_NAME_RE).to_numpy(dtype=bool)
    has = np.isfinite(p_vsx) & (p_vsx > 0)
    cls = np.where(~has, "none",
                   np.where(gname, "copy_name",
                            np.where(digit & informative, "copy_digits",
                                     np.where(digit, "ambiguous", "independent"))))
    return pd.DataFrame({"vsx_indep_class": cls, "vsx_period_ndec": np.where(has, nd, -1),
                         "vsx_digit_match": digit & has}, index=name.index)


def thin_mask(gaia_id, k) -> np.ndarray:
    """Deterministic ~1/k thinning by a hash of the source_id.

    Plain ``source_id % k`` is NOT uniform: every DR3 source_id has 7 trailing zero bits
    (varchive CLAUDE.md), so e.g. ``% 2`` or ``% 8`` keeps everything.  Drop those bits and mix
    (Fibonacci hashing) before taking the residue."""
    x = (np.asarray(gaia_id, dtype=np.int64) >> 7).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (x * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    return (h % np.asarray(k, dtype=np.uint64)) == 0


def as_str_ids(a) -> pa.Array:
    return pa.array([str(int(x)) for x in a], type=pa.string())
