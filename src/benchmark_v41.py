"""Run the v4.1 arm against fresh paired benchmark_v4.py output, including nulls."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import time

from benchmark_v4 import SETS, SURVEYS, load_model, score, split_check
import numpy as np
import pandas as pd
import torch

from npp.v4 import predict_v41


def run(name, root, model, config):
    frame = pd.read_parquet(root / f"{name}.parquet")
    lcs, meta = SETS[name]()
    if not (frame.id.equals(meta.id) and frame.id.is_unique and frame.p_cat.equals(meta.p_cat)
            and frame.n_det.equals(meta.n_det)):
        raise ValueError(f"Different data or order for {name}")
    curves = [replace(c, periodic=False, f_true=np.nan, linewidth=0., cls=-1) for c in lcs]
    device = config["device"]
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    rows = predict_v41(model, curves, device=device, batch_size=64, n_boot=config["n_boot"])
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    rec = [score(r, p, np.ptp(c.t)) for r, p, c in zip(rows, frame.p_cat, curves, strict=True)]
    frame = pd.concat([frame, pd.DataFrame(rec).add_prefix("v41_")], axis=1)
    frame["v41_ms"] = elapsed * 1000 / len(curves)
    for key in ("period", "error", "detected", "prob"):
        if not np.isfinite(frame["v41_" + key]).all():
            raise ValueError(f"Nonfinite {key} in {name}")
    print(f"{name} n={len(frame)} correct={frame.v41_exact.sum()} time={elapsed:.2f}s "
          f"speedup={frame.v4_ms.iloc[0]/frame.v41_ms.iloc[0]:.2f}x", flush=True)
    split_check(frame, curves, device, config["n_boot"], include_v41=True)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baselines", type=Path, default=Path("runs/benchmark_v41_baselines"))
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark_v41"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.out.resolve() == args.baselines.resolve():
        ap.error("Use separate output directories for the two passes.")
    config = json.loads((args.baselines / "config.json").read_text())
    device = config["device"]
    if config["torch"] != str(torch.__version__) or (
            device == "cuda" and config["gpu"] != torch.cuda.get_device_name()):
        ap.error("The two passes need the same hardware and PyTorch version.")
    for v, digest in config["weights"].items():
        if sha256(Path(f"models/npp_prod_{v}.pt").read_bytes()).hexdigest() != digest:
            ap.error(f"{v} checkpoint changed since baseline measurement")
    model = load_model("models/npp_prod_v4.pt", device)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = args.out / "config.json"
    if args.resume and spec.exists() and json.loads(spec.read_text()) != config:
        ap.error("Checkpoint or runtime mismatch for resume.")
    spec.write_text(json.dumps(config, indent=2))
    predict_v41(model, SETS["lsst"]()[0][:4], device=device, n_boot=config["n_boot"])
    for survey in SURVEYS:
        for name in ([survey] if survey in ("ztf", "gaia") else [survey, survey + "_shuf"]):
            dest = args.out / f"{name}.parquet"
            if args.resume and dest.exists():
                continue
            frame = run(name, args.baselines, model, config)
            temp = dest.with_suffix(".tmp")
            frame.to_parquet(temp, index=False)
            temp.replace(dest)


if __name__ == "__main__":
    main()
