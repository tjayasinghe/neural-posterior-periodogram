"""Same-process timing cross-check on fixed subsets, rotating the order of the methods."""
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from benchmark_v4 import SETS, SURVEYS, load_model, predict, predict_v4
import numpy as np
import torch

from npp.v4 import predict_v41


def main():
    rng = np.random.default_rng(318)
    older = load_model("models/npp_prod_v3.pt")
    current = load_model("models/npp_prod_v4.pt")
    methods = [("v3", older, predict), ("v4", current, predict_v4), ("v41", current, predict_v41)]
    times = {}
    for name in SURVEYS:
        curves, _ = SETS[name]()
        sample = [replace(curves[i], periodic=False, f_true=np.nan, cls=-1, linewidth=0.)
                  for i in rng.choice(len(curves), 32, replace=False)]
        if not times:
            for _, model, fn in methods:
                fn(model, sample[:4])
        times[name] = {v: [] for v, _, _ in methods}
        for shift in range(3):
            for label, model, fn in methods[shift:] + methods[:shift]:
                torch.cuda.synchronize()
                start = perf_counter()
                fn(model, sample, n_boot=30)
                torch.cuda.synchronize()
                times[name][label].append((perf_counter() - start) * 1000 / len(sample))
        print(name, {v: round(float(np.median(t)), 2) for v, t in times[name].items()}, flush=True)
    Path("results/speed_v41.json").write_text(json.dumps(
        dict(gpu=torch.cuda.get_device_name(), units="ms/curve", n=32, seed=318, times=times),
        indent=2) + "\n")


if __name__ == "__main__":
    main()
