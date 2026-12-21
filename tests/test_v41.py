"""Numerical and integration checks for the v4.1 speed and low-cycle changes."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from npp import refine_gpu as rg
from npp.infer import load_model
from npp.pipeline import LCInput, prepare_lc
from npp.robust import fit_signal, odd_evidence
from npp.spectral import cuda_available
from npp.v4 import predict_v4, predict_v41, update_mode


def curve(seed, n=400, bands=2, cycles=180, burst=False):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 100, n))
    if burst:
        t = np.repeat(t[::5], 5) + np.tile(np.arange(5)*0.0006, n // 5)
    band = rng.integers(bands, size=n)
    phase = 2 * np.pi * (t * cycles / 100 + 0.3 * ((t - 50) / 100)**2)
    err = rng.uniform(.01, .02, n)
    y = 15 + band + .3 * np.sin(phase) + .1 * np.cos(2*phase) + rng.normal(0, err)
    return LCInput(t, y, err, band, np.array([470., 615., 760.])[:bands], 8.)


class FastTests(unittest.TestCase):
    def test_padded_limits(self):
        sizes = np.array([18000, 20, 295, 302, 110, 2, 4, 10, 15, 16900, 21000])
        batches = list(rg._batches(sizes, 4, 20000))
        np.testing.assert_array_equal(np.concatenate(batches), np.argsort(sizes))
        for idx in batches:
            self.assertLessEqual(len(idx), 4)
            self.assertTrue(len(idx) == 1 or sizes[idx].max() * len(idx) <= 20000)

    def test_frequency_guard(self):
        # No catalogue class or truth, irregular sampling, changing waveform.
        lc = curve(5, cycles=4)
        mode = dict(f=.0403, sigma_f=.0001, n_harm=2)
        normal, fast = mode.copy(), mode.copy()
        update_mode(lc, normal)
        update_mode(lc, fast, fast=True)
        self.assertNotEqual(normal["f"], mode["f"])
        self.assertTrue(fast["cycle_guard"])
        self.assertEqual(fast["f"], mode["f"])
        self.assertEqual(fast["fdot"], 0.)
        self.assertEqual(fast["period"], 1/mode["f"])
        self.assertGreaterEqual(fast["sigma_f"], mode["sigma_f"])

    def test_compiled_fit(self):
        for n_bands in (1, 2, 3):
            lc = curve(77, bands=n_bands)
            for h in (1, 3, 8, 16):
                a = fit_signal(lc, 1.8, h)
                b = fit_signal(lc, 1.8, h, fast=True)
                np.testing.assert_allclose([b.f, b.fdot, b.sigma, b.gain],
                                           [a.f, a.fdot, a.sigma, a.gain], rtol=1e-6, atol=1e-9)
                np.testing.assert_allclose(b.residual, a.residual, atol=1e-7)
                np.testing.assert_allclose(odd_evidence(lc, 1.8, h, fast=True),
                                           odd_evidence(lc, 1.8, h), rtol=1e-6, atol=1e-7)

    def test_views_cpu(self):
        model = load_model("models/npp_prod_v4.pt", "cpu")
        curves = [curve(i, n=200, bands=1, burst=i % 2 == 0) for i in range(4)]
        kw = dict(device="cpu", n_boot=4, max_secondary=0, batch_size=2)
        base = predict_v4(model, curves, **kw)
        fast = predict_v41(model, curves, **kw)
        self.assertTrue(any(len(r["searched_freqs"]) > len(r["freqs"]) for r in fast))
        for a, b in zip(base, fast):
            self.assertEqual(a["view"], b["view"])
            self.assertEqual(a["p_detected"], b["p_detected"])
            np.testing.assert_allclose(a["raw_period"], b["raw_period"], rtol=1e-7)
            self.assertAlmostEqual(a["best_period"], b["best_period"], places=6)
            self.assertTrue(np.isfinite(b["modes"][0]["sigma_boot"]))
            self.assertEqual(b["best_period_err"], b["modes"][0]["period_err"])

    @unittest.skipUnless(torch.cuda.is_available() and cuda_available(), "CUDA and CuPy required")
    def test_cuda_normal_equations(self):
        preps = [prepare_lc(curve(i, n=n, bands=i+1))[0]
                 for i, n in enumerate((260, 164, 57))]
        pr = rg.Problems(preps)
        grid = torch.tensor([[1.8, 1.85, 2.3]]*3, device="cuda", dtype=torch.float64)
        wm = torch.ones((3, 4, pr.t.shape[1]), device="cuda", dtype=torch.float64)
        wm[:, 1, ::2] = 0
        wm[:, 2, 1::3] = 3
        wm[:, 3, :] = 0
        for h in rg.H_CHOICES:
            orders = torch.tensor([h, max(1, h - 1), h], device="cuda")
            for weights in (None, wm):
                pr.fast = False
                ref, k = rg.chi2_curve(pr, grid, orders, weights)
                pr.fast = True
                opt, ko = rg.chi2_curve(pr, grid, orders, weights)
                torch.testing.assert_close(ko, k)
                torch.testing.assert_close(opt, ref, rtol=1e-7, atol=1e-8)
        args = dict(preps=preps, f_c=np.array([1.8]*3), n_boot=8, uncert=np.ones(3, bool))
        ref, opt = rg.refine_batch(**args), rg.refine_batch(**args, fast=True)
        for field in ("f", "n_harm", "sigma_fisher", "sigma_jack", "sigma_boot"):
            np.testing.assert_allclose(opt[field], ref[field], rtol=1e-5, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
