"""Three rotated timing rounds on the same eight inputs per survey after the full run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark_classical_v42 import (BACKENDS, METHODS, OUT, SURVEYS, WEIGHTS, classical,
                                      inputs, load_model, npp)
from summarize_classical_v42 import validate

SEED = 4217
COUNT = 8


def subset(frame, rng):
    """Stratify by the number of observation-frequency pairs on the native grid."""
    common = frame.dropna(subset=list(METHODS))
    order = (common.n_det * common.n_freq).sort_values(kind="stable").index.to_numpy()
    chosen = [int(rng.choice(s)) for s in np.array_split(order, COUNT)]
    return sorted(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    config = json.loads((args.root / "config.json").read_text())
    if torch.cuda.get_device_name() != config["gpu"]:
        parser.error("GPU differs from full pass")
    model = load_model(WEIGHTS, "cuda")
    rng = np.random.default_rng(SEED)
    result = dict(unit="ms per input", count=COUNT, seed=SEED, gpu=config["gpu"], times={})
    for name in SURVEYS:
        frame = pd.read_parquet(args.root / f"{name}.parquet")
        validate(frame, name)
        curves, meta = inputs(name)
        if not frame[meta.columns].equals(meta):
            raise ValueError("The benchmark inputs changed")
        choice = subset(frame, rng)
        sample = [curves[i] for i in choice]
        # Exclude kernel setup for each survey and the initial GPU clock ramp.
        npp(model, sample[:2])
        for m in BACKENDS:
            classical(sample[0], m)
        records = {m: [] for m in METHODS}
        for shift in (0, 2, 4):
            for m in METHODS[shift:] + METHODS[:shift]:
                if m == "NPP":
                    _, seconds = npp(model, sample)
                else:
                    results = [classical(lc, m) for lc in sample]
                    if any(reason for _, _, reason in results):
                        raise ValueError(f"Unexpected missing result for {name} {m}")
                    seconds = sum(s for _, s, _ in results)
                records[m].append(1000 * seconds / COUNT)
        result["times"][name] = dict(indices=choice, ms=records)
        print(name, {m: round(float(np.median(t)), 2) for m, t in records.items()}, flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/classical_v42_repeat.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
