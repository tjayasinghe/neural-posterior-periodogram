"""Test the scoring convention, timing guardrails and exact native search grid."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_classical_v42 import METHODS, hits, paired, validate


class ScoreTests(unittest.TestCase):
    @staticmethod
    def frame():
        d = pd.DataFrame(dict(id=[1, 2, 3, 4], p_cat=[5., 5., 5., 5.]))
        for m in METHODS:
            d[m] = [5., 5.04, 2.5, 5.06]
            d[m + "_reason"] = ""
            d[m + "_s"] = .01
        d.loc[1, "PDM"] = np.nan
        d.loc[1, "PDM_reason"] = "insufficient data"
        d.loc[3, "GLS"] = 5.
        return d

    def test_scores_and_missing(self):
        d = self.frame()
        validate(d, "example")
        self.assertEqual(hits(d, "PDM").sum(), 1)
        self.assertEqual(hits(d, "PDM", harmonic=True).sum(), 2)
        self.assertEqual(len(d.dropna(subset=list(METHODS))), 3)
        self.assertEqual(paired(d, "PDM")[1:3], [1, 0])
        self.assertEqual(paired(d, "GLS")[1:3], [0, 1])

    def test_reject_partial_or_inconsistent_outputs(self):
        for key, value in [("PDM_reason", ""), ("GLS_s", np.nan), ("CE_s", -1.),
                           ("NPP", np.nan), ("MHAOV", 0.), ("id", 1), ("p_cat", np.nan)]:
            d = self.frame()
            d.loc[1, key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(d, "example")

    @unittest.skipUnless(find_spec("cuperiod") and find_spec("cupy"), "GPU benchmark extras required")
    def test_grid_includes_same_endpoint_as_npp(self):
        from benchmark_classical_v42 import trial_grid, grid_params
        from npp.pipeline import LCInput, prepare_lc
        for span, limit in [(25., 23.5), (2111.213, 50.), (100., 25.)]:
            t = np.linspace(0, span, 30) + 2450000.
            lc = LCInput(t, np.sin(t), np.full(30, .1), np.arange(30)%2, np.array([510., 620.]), limit)
            p = prepare_lc(lc)[0]
            self.assertEqual(grid_params(lc), (p.f0, p.df, p.nf))
            np.testing.assert_array_equal(trial_grid(lc).frequency, p.f0 + p.df*np.arange(p.nf))


if __name__ == "__main__":
    unittest.main()
