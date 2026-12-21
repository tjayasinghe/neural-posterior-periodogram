"""Short-baseline band agreement and optional end-to-end regression checks."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_real import resolve_pipeline
from npp import LATEST_PIPELINE
from npp.pipeline import LCInput
from npp.v4 import update_mode


def signal(second=.043, n=120, span=100.):
    t = np.r_[np.linspace(0., span, 120), np.linspace(.1, span-.1, n)]
    b = np.repeat([0, 1], [120, n])
    y = np.sin(2 * np.pi * t * np.where(b == 0, .043, second)) + .01 * np.cos(15*t)
    return LCInput(t, y, np.full(len(y), .01), b, np.array([510., 730.]), 4.)


def mode(lc, enabled=True):
    m = dict(f=.042, sigma_f=.0001, n_harm=2)
    fit = update_mode(lc, m, fast=True, consensus=enabled)
    if fit is None:
        raise AssertionError("Expected a usable local fit")
    return m


class VersionTests(unittest.TestCase):
    def test_latest_and_pinned_pipelines(self):
        v3, v4 = SimpleNamespace(sim_version=3), SimpleNamespace(sim_version=4)
        self.assertEqual(LATEST_PIPELINE, "v4.3")
        self.assertEqual(resolve_pipeline(v4, "auto"), LATEST_PIPELINE)
        self.assertEqual(resolve_pipeline([v4, v4], "auto"), LATEST_PIPELINE)
        self.assertEqual(resolve_pipeline(v3, "auto"), "v3")
        self.assertEqual(resolve_pipeline([v3, v4], "auto"), "v3")
        for pipeline in ("v3", "v4", "v4.1", "v4.2", "v4.3"):
            self.assertEqual(resolve_pipeline(v4, pipeline), pipeline)


class ConsensusTests(unittest.TestCase):
    def test_coherent_short_baseline(self):
        old = mode(signal(), False)
        new = mode(signal())
        self.assertTrue(old["cycle_guard"])
        self.assertEqual(old["f"], .042)
        self.assertFalse(new["cycle_guard"])
        self.assertTrue(new["band_consensus"])
        self.assertEqual(new["eligible_bands"], 2)
        self.assertAlmostEqual(new["f"], .043, places=5)
        self.assertEqual(new["fdot"], 0)
        self.assertEqual(new["period"], 1 / new["f"])
        self.assertGreaterEqual(new["sigma_f"], .0001)

    def test_sparse_and_conflicting_bands(self):
        # The .0423 band shifts in the same direction but differs in size
        # by more than three combined standard errors from the .043 band.
        for lc, n in [(signal(n=18), 1), (signal(.037), 2), (signal(.0423), 2), (signal(n=0), 1)]:
            old, new = mode(lc, False), mode(lc)
            self.assertTrue(new["cycle_guard"])
            self.assertEqual(new["eligible_bands"], n)
            self.assertFalse(new["band_consensus"])
            for k in ("f", "sigma_f", "period", "period_err", "student_gain"):
                self.assertEqual(old[k], new[k])

    def test_long_baseline_unchanged(self):
        lc = signal(span=300.)
        old, new = mode(lc, False), mode(lc)
        self.assertFalse(new["cycle_guard"])
        self.assertFalse(new["band_consensus"])
        for k in old:
            self.assertEqual(old[k], new[k])


ROOT = Path("runs/benchmark_v42")


@unittest.skipUnless((ROOT / "mira_ogle.parquet").is_file(), "Run benchmark_v42.py first")
class BenchmarkTests(unittest.TestCase):
    def test_recovered_stars_preserved(self):
        for name, label in (("ogle", "MIRA"), ("gaia", "LPV_MIRA"), ("ztf", "Mira")):
            df = pd.read_parquet(ROOT / f"{name}.parquet")
            group = df[df.type == label]
            self.assertFalse(group.empty)
            self.assertTrue(group.loc[group.v4_exact | group.v41_exact, "v42_exact"].all(), name)

    def test_additional_sample_disjoint(self):
        from scipy.spatial import cKDTree
        parts = []
        for name in ("gaia", "ogle", "ztf"):
            other = pd.read_parquet(ROOT / f"mira_{name}.parquet")
            original = pd.read_parquet(ROOT / f"{name}.parquet")
            self.assertFalse(set(original.id) & set(other.id))
            self.assertTrue(other.id.is_unique)
            parts.append(other)
        df = pd.concat(parts, ignore_index=True)
        a, d = np.deg2rad(df.ra), np.deg2rad(df.dec)
        pos = np.column_stack([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), np.sin(d)])
        self.assertFalse(cKDTree(pos).query_pairs(np.deg2rad(10/3600)))


if __name__ == "__main__":
    unittest.main()
