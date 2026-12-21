"""Parity of the GPU stage-4 refinement against the CPU reference results saved by eval_real.

    python src/refine_check.py v2 s82 asassn ztf
For each star the top mode's f_nn (the network-corrected start) is re-refined on the GPU and
compared with the CPU's f, sigma_fisher, n_harm (deterministic) and sigma_boot / sigma_jack.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_real import SETS  # noqa: E402
from npp.pipeline import prepare_lc  # noqa: E402
from npp.refine_gpu import refine_batch  # noqa: E402


def main():
    tag, sets = sys.argv[1], sys.argv[2:]
    for ds in sets:
        res = pd.read_parquet(f"results/npp_{tag}_{ds}.parquet")
        lcs, meta = SETS[ds]()
        preps, f0, ref = [], [], []
        for lc, (_, r) in zip(lcs, res.iterrows()):
            modes = json.loads(r.modes)
            if not modes or "f_nn" not in modes[0] or not np.isfinite(modes[0].get("sigma_fisher", np.nan)):
                continue
            m = modes[0]
            if abs(m["f"] - m["f_nn"]) * np.ptp(lc.t) > 0.6:  # CPU fell back to the NN value
                continue
            preps.append(prepare_lc(lc)[0])
            f0.append(m["f_nn"])
            ref.append(m)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = refine_batch(preps, np.array(f0), uncert=np.ones(len(preps), bool), n_boot=30)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        f_cpu = np.array([m["f"] for m in ref])
        s_cpu = np.array([m["sigma_fisher"] for m in ref])
        h_cpu = np.array([m["n_harm"] for m in ref])
        b_cpu = np.array([m.get("sigma_boot", np.nan) for m in ref])
        j_cpu = np.array([m.get("sigma_jack", np.nan) for m in ref])
        dz = np.abs(out["f"] - f_cpu) / s_cpu
        print(f"== {ds}: {len(preps)} problems, GPU {1e3 * dt / len(preps):.1f} ms/problem "
              f"(incl. bootstrap 30 + jackknife 4)")
        print(f"   n_harm identical: {np.mean(out['n_harm'] == h_cpu):.3f}")
        print(f"   |f_gpu - f_cpu| / sigma: median {np.median(dz):.2e}  99% {np.percentile(dz, 99):.2e}  "
              f"max {dz.max():.2e}")
        rs = out["sigma_fisher"] / s_cpu
        print(f"   sigma_fisher gpu/cpu: median {np.median(rs):.6f}  1-99% [{np.percentile(rs, 1):.4f}, "
              f"{np.percentile(rs, 99):.4f}]")
        ok = np.isfinite(j_cpu) & np.isfinite(out["sigma_jack"])
        if ok.any():
            rj = out["sigma_jack"][ok] / j_cpu[ok]
            print(f"   sigma_jack gpu/cpu (deterministic): median {np.median(rj):.4f}  1-99% "
                  f"[{np.percentile(rj, 1):.3f}, {np.percentile(rj, 99):.3f}]")
        ok = np.isfinite(b_cpu) & np.isfinite(out["sigma_boot"])
        if ok.any():
            rb = out["sigma_boot"][ok] / b_cpu[ok]
            print(f"   sigma_boot gpu/cpu (random; ~1 expected): median {np.median(rb):.3f}  "
                  f"16-84% [{np.percentile(rb, 16):.2f}, {np.percentile(rb, 84):.2f}]")


if __name__ == "__main__":
    main()
