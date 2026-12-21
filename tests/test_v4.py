"""Small deterministic checks. Run python -m unittest discover -s tests from the repo root."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from npp import sim
from npp.infer import load_model
from npp.pipeline import LCInput
from npp.robust import fit_signal, odd_evidence
from npp.v4 import _independent, alternate_view, predict_v4


def series(drift=0., secondary=0.):
    rng = np.random.default_rng(404)
    t = np.sort(rng.uniform(0, 100, 840))
    u = t - 50
    y = 0.25 * np.sin(2 * np.pi * (2.1 * u + 0.5 * drift * (u / 100)**2))
    y += secondary * np.cos(2 * np.pi * 2.817 * u)
    y += rng.normal(0, 0.01, len(t))
    return LCInput(t, y, np.full_like(t, 0.01), np.zeros(len(t), int), np.array([620.]), 10.)


class V4Tests(unittest.TestCase):
    def test_drift_and_outliers(self):
        for q in (-1., 0., 1.):
            lc = series(q)
            lc.y[:6] += 3
            r = fit_signal(lc, 2.1003, 1)
            self.assertAlmostEqual(r.f, 2.1, delta=0.0002)
            self.assertAlmostEqual(r.fdot * 100**2, q, delta=0.05)
            self.assertGreaterEqual(r.downweighted, 6)
            self.assertTrue(np.isfinite(r.sigma))

    def test_odd_even(self):
        lc = series()
        self.assertLess(odd_evidence(lc, 1.05, 1), 0)
        lc.y += 0.06 * np.sin(2 * np.pi * lc.t * 1.05)
        self.assertGreater(odd_evidence(lc, 1.05, 1), 10)

    def test_alternate_view(self):
        lc = series()
        lc.y[0] += 10
        self.assertIsNone(alternate_view(lc, 0.99))
        name, trimmed = alternate_view(lc, 0.1)
        self.assertEqual(name, "trimmed")
        self.assertEqual(len(trimmed.t), len(lc.t) - 1)
        lc.t = np.repeat(np.arange(42.), 20) + np.tile(np.arange(20) * 1e-4, 42)
        lc.band = np.arange(len(lc.t)) % 2
        lc.lam = np.array([500., 650.])
        lc.y[lc.band == 1] += 15
        name, binned = alternate_view(lc, 0.1)
        self.assertEqual(name, "binned")
        self.assertEqual(len(binned.t), 84)
        self.assertTrue((binned.y[binned.band == 1] > 14).all())

    def test_aliases(self):
        for freq in (2.1, 4.2, 1.05, 2.1 + 1 / sim.SIDEREAL_DAY):
            self.assertFalse(_independent(freq, [2.1], 100.))
        self.assertTrue(_independent(2.817, [2.1], 100.))

    def test_sim_versions(self):
        def draw(version):
            with patch.object(sim, "SIM_VERSION", version):
                return sim.simulate(np.random.default_rng(19), True, "RRD", "LSST")
        v3 = draw(3)
        v4 = draw(4)
        self.assertEqual(len(v4.meta["secondary"]), 1)
        self.assertNotIn("secondary", v3.meta)
        np.testing.assert_array_equal(v3.y, draw(3).y)

    def test_two_periods_cpu(self):
        model = load_model("models/npp_prod_v4.pt", "cpu")
        lc = series(secondary=0.10)
        results = predict_v4(model, [lc], device="cpu", n_boot=0, search_all=True)
        r = results[0]
        self.assertAlmostEqual(1 / r["best_period"], 2.1, delta=.001)
        self.assertAlmostEqual(sum(a["weight"] for a in r["period_pairs"]), 1., places=5)
        self.assertAlmostEqual(r["p_none"] + r["cand_prob"].sum(), 1., places=5)
        self.assertGreaterEqual(len(r["secondary"]), 1)
        self.assertAlmostEqual(r["secondary"][0]["f"], 2.817, delta=.001)
        self.assertEqual(r["best_period_err"], r["modes"][0]["period_err"])


if __name__ == "__main__":
    unittest.main()
