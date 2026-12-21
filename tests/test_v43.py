"""Numerical and end-to-end checks for the v4.3 CUDA path."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from npp import refine_gpu as rg
from npp.infer import load_model
from npp.pipeline import prepare_lc
from npp.spectral import cuda_available
from npp.v4 import predict_v42, predict_v43
from summarize_v43 import SHORT, durations, short_summary
from test_v41 import curve


class BenchmarkTests(unittest.TestCase):
    def test_missing_rounds(self):
        for times in ([1, 2], [1, np.nan, 2], [1, 2, 0]):
            with self.assertRaises(ValueError):
                durations(times, 3)

    def test_pairing_and_medians(self):
        # The same total can hide a gained star and a different lost star.
        a = np.zeros((3, 8), bool)
        b = a.copy()
        a[0, 0], b[0, 1] = True, True
        matches = dict(v42=a, v43=b, v42_one=a, v43_one=a)
        times, changes = short_summary(dict(ms={m: [9., 2., 3.] for m in SHORT}, matches=matches))
        self.assertEqual(times["v43"], 3.)
        self.assertEqual(changes["eight"], dict(gained=1, lost=1))
        self.assertEqual(changes["single"], dict(gained=0, lost=0))


class InferenceTests(unittest.TestCase):
    def test_global_features(self):
        for i, n in enumerate((20, 267, 2000)):
            lc = curve(i, n=n, bands=1+i)
            for t in (lc.t, np.round(lc.t)):
                sample = replace(lc, t=t)
                a = prepare_lc(sample)[1]
                b = prepare_lc(sample, compiled=True)[1]
                np.testing.assert_allclose(b, a, atol=1e-7, rtol=1e-6)

    def test_cpu_fallback(self):
        model = load_model("models/npp_prod_v4.pt", "cpu")
        curves = [curve(8, n=125, bands=1, burst=True), curve(9, n=90, bands=2)]
        args = dict(device="cpu", n_boot=4, max_secondary=0)
        self.assertEqual(predict_v43(model, [], **args), [])
        for a, b in zip(predict_v42(model, curves, **args), predict_v43(model, curves, **args),
                        strict=True):
            self.assertEqual(a["view"], b["view"])
            self.assertEqual(a["best_period"], b["best_period"])
            self.assertEqual(a["best_period_err"], b["best_period_err"])
            np.testing.assert_array_equal(a["cand_prob"], b["cand_prob"])


@unittest.skipUnless(torch.cuda.is_available() and cuda_available(), "CUDA and CuPy required")
class CudaTests(unittest.TestCase):
    def test_fused_sums(self):
        from npp.moments_cuda import sums
        # Missing middle band, partial warps, uneven padding, and an empty resample.
        curves = [curve(7, n=2055, bands=1), curve(8, n=233, bands=3), curve(9, n=19, bands=3)]
        curves[1].band[curves[1].band == 1] = 2
        with torch.cuda.stream(torch.cuda.Stream()):
            pr = rg.Problems([prepare_lc(lc)[0] for lc in curves], fast=True)
            grid = pr.t.new_tensor([[1.8, 1.83, -.02]]*len(curves))
            wm = pr.t.new_ones((len(curves), 4, pr.t.shape[1]))
            wm[:, 1, ::2] = 0
            wm[:, 2, ::3] = 3
            wm[:, 3] = 0
            for h in (4, 8, 16):
                for weight in (None, wm):
                    ref = rg._sums(pr, grid, 2*h, h, weight)
                    opt = sums(pr, grid, h, weight)
                    for a, b in zip(ref, opt, strict=True):
                        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-9)
            a = rg.choose_harmonics(pr, grid[:, 0])
            b = rg.choose_harmonics(pr, grid[:, 0], fused=True)
            torch.testing.assert_close(a, b)

    def test_refinement_and_resampling(self):
        preps = [prepare_lc(curve(i, n=n, bands=i+1))[0]
                 for i, n in enumerate((1255, 273, 147))]
        args = dict(preps=preps, f_c=np.array([1.8, 1.82, 1.79]), fast=True,
                    uncert=np.array([True, False, True]), n_boot=12,
                    fallback_sigma=np.full(3, .001))
        ref, opt = rg.refine_batch(**args), rg.refine_batch(**args, fused=True)
        for field in ref:
            np.testing.assert_allclose(opt[field], ref[field], rtol=1e-5, atol=1e-9,
                                       err_msg=field)

    def test_small_batch_with_alternate_views(self):
        model = load_model("models/npp_prod_v4.pt", "cuda")
        curves = [curve(i, n=200, bands=1+i%3, burst=i%2 == 0) for i in range(5)]
        args = dict(batch_size=16, n_boot=6, search_all=True, max_secondary=1)
        ref, opt = predict_v42(model, curves, **args), predict_v43(model, curves, **args)
        self.assertTrue(any(len(r["searched_freqs"]) > len(r["freqs"]) for r in ref))
        for a, b in zip(ref, opt, strict=True):
            self.assertEqual(a.keys(), b.keys())
            self.assertEqual(a["view"], b["view"])
            np.testing.assert_allclose(a["searched_freqs"], b["searched_freqs"])
            np.testing.assert_allclose(a["best_period"], b["best_period"], rtol=1e-5)
            self.assertEqual(len(a["secondary"]), len(b["secondary"]))


if __name__ == "__main__":
    unittest.main()
