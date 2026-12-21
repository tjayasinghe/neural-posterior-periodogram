"""Strip a training checkpoint down to what inference needs (no optimizer state).

    python src/export_weights.py runs/prod_v3/ckpt.pt models/npp_prod_v3.pt

The result loads with ``npp.infer.load_model`` exactly like the full checkpoint: the model
weights, the architecture arguments, the fold convention and the simulator version.
"""

from __future__ import annotations

import os
import sys

import torch


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = {"model": ck["model"], "step": ck.get("step"), "args": ck.get("args", {}),
           "fold_common_scale": ck.get("fold_common_scale", False),
           "sim_version": ck.get("sim_version")}
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(out, dst)
    n = sum(v.numel() for v in out["model"].values())
    print(f"{dst}: {n:,} parameters, step {out['step']}, sim v{out['sim_version']}, "
          f"{os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
