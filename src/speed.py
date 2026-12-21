"""Throughput of the NPP pipeline on the GPU (run on a quiet card).

    python src/speed.py runs/v1/ckpt_final.pt
"""

from __future__ import annotations

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npp.infer import load_model, predict  # noqa: E402
from npp.pipeline import from_sim, make_batch, prepare_lc  # noqa: E402
from npp.sim import simulate  # noqa: E402


def sync():
    torch.cuda.synchronize()


def main():
    model = load_model(sys.argv[1])
    rng = np.random.default_rng(0)
    import cupy as cp
    for cad, label, bs in (("ZTF", "ZTF-like (2-3 bands)", 64), ("ASASSN", "ASAS-SN-like", 32),
                           ("GAIA", "Gaia-like (3 bands)", 64)):
        lcs = [from_sim(simulate(rng, cadence=cad)) for _ in range(512)]
        for lc in lcs:
            lc.f_max = 50.0
        npts = np.median([lc.t.size for lc in lcs])
        nf = np.median([5 * np.ptp(lc.t) * 50 for lc in lcs])
        prep = [prepare_lc(lc) for lc in lcs]

        def run_all():
            for s in range(0, 512, bs):
                cp.get_default_memory_pool().free_all_blocks()
                b, _ = make_batch(lcs[s : s + bs], prepared=prep[s : s + bs], pairs=model.use_pair)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    model(b)

        run_all()  # warm-up (kernel compilation, cuDNN autotuning)
        sync()
        t0 = time.perf_counter()
        run_all()
        sync()
        dt = time.perf_counter() - t0
        t1 = time.perf_counter()
        _ = [prepare_lc(lc) for lc in lcs[:128]]
        dcpu = (time.perf_counter() - t1) / 128
        res = {}
        for name, kw, n in (("gpu_refine", dict(n_boot=0), 128), ("gpu_refine_sigma", dict(n_boot=30), 128),
                            ("cpu_refine_sigma", dict(n_boot=30, refine_backend="cpu"), 32)):
            predict(model, lcs[:8], batch_size=bs, **kw)  # warm-up
            sync()
            t = time.perf_counter()
            predict(model, lcs[128 : 128 + n], batch_size=bs, **kw)
            sync()
            res[name] = 1e3 * (time.perf_counter() - t) / n
        print(f"{label}: median {npts:.0f} points, ~{nf:.2g} trial freqs | stages 1-3 (GPU, batch {bs}): "
              f"{512 / dt:.0f} LC/s | prep {1e3 * dcpu:.1f} ms/LC (CPU) | full predict, all modes refined: "
              f"GPU {res['gpu_refine']:.0f} ms/LC; + bootstrap/jackknife sigma: GPU {res['gpu_refine_sigma']:.0f} "
              f"ms/LC vs CPU {res['cpu_refine_sigma']:.0f} ms/LC", flush=True)


if __name__ == "__main__":
    main()
