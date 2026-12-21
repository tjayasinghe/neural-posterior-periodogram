"""Pair fresh survey baselines with v4.1 and v4.2, then run a separate Mira holdout."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from benchmark_v4 import SETS, SURVEYS, load_model, predict, predict_v4, score, split_check
import numpy as np
import pandas as pd
import torch

from npp.data import LAMBDA, SURVEY_LAMBDA, _lc
from npp.v4 import predict_v41, predict_v42


MIRAS = ("gaia", "ztf", "ogle")
METHODS = dict(v3=predict, v4=predict_v4, v41=predict_v41, v42=predict_v42)


def holdout(name):
    """Use the same filters, passbands and maximum frequency as the main survey."""
    data = pd.read_parquet(f"data/mira/{name}.parquet")
    lam = {b: LAMBDA["z"+b] for b in "gri"} if name == "ztf" else SURVEY_LAMBDA[name]
    curves, rows = [], []
    for sid, g in data.groupby("source_id", sort=True):
        if not g.band.is_unique or g.period.nunique() != 1:
            raise ValueError(f"Nonunique band or reference in {sid}")
        curve = _lc({lam[r.band]: (r.time, r.mag, r.mag_err) for r in g.itertuples()}, 50.)
        curves.append(curve)
        rows.append(dict(id=sid, p_cat=g.period.iloc[0], n_det=len(curve.t), type="MIRA",
                         leaf=g.leaf.iloc[0], ra=g.ra.iloc[0], dec=g.dec.iloc[0]))
    frame = pd.DataFrame(rows)
    # Limit padding on the longest bulge light curves for the legacy fitters.
    order = np.argsort(frame.n_det.to_numpy(), kind="stable")
    return [curves[i] for i in order], frame.iloc[order].reset_index(drop=True)


def measure(key, curves, frame, methods, models, device, n_boot, batch_size=64):
    blind = [replace(c, periodic=False, cls=-1, f_true=np.nan, linewidth=0.) for c in curves]
    if not frame.id.is_unique or len(blind) != len(frame):
        raise ValueError(f"Input mismatch for {key}")
    for label in methods:
        if device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        pred = METHODS[label](models[label], blind, device=device, batch_size=batch_size, n_boot=n_boot)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        rec = [score(r, p, np.ptp(c.t)) for r, p, c in zip(pred, frame.p_cat, blind, strict=True)]
        frame = pd.concat([frame, pd.DataFrame(rec).add_prefix(label + "_")], axis=1)
        frame[label + "_ms"] = 1000 * elapsed / len(pred)
        print(key, label, "n", len(pred), "correct", frame[label + "_exact"].sum(),
              f"{elapsed:.2f}s", flush=True)
        del pred
    return frame


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, default=Path("runs/benchmark_v42_baselines"))
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark_v42"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() == args.baselines.resolve():
        parser.error("Use separate baseline and result directories")
    config = json.loads((args.baselines / "config.json").read_text())
    device, boot = config["device"], config["n_boot"]
    if str(torch.__version__) != config["torch"] or (
            device == "cuda" and torch.cuda.get_device_name() != config["gpu"]):
        parser.error("Baseline and runtime must match")
    models = {}
    for label, fingerprint in config["weights"].items():
        path = f"models/npp_prod_{label}.pt"
        if digest(path) != fingerprint:
            parser.error("Weights changed since baseline run")
        models[label] = load_model(path, device)
    models["v41"] = models["v42"] = models["v4"]
    config["inference"] = {file: digest("src/npp/" + file) for file in
                           ("v4.py", "robust.py", "infer.py", "refine_gpu.py", "normal_cuda.py")}
    config["holdout"] = {k: digest(f"data/mira/{k}.parquet") for k in (*MIRAS, "selection")}
    args.out.mkdir(parents=True, exist_ok=True)
    spec = args.out / "config.json"
    if args.resume and (not spec.exists() or json.loads(spec.read_text()) != config):
        parser.error("Resume needs matching inference code, hardware, data and weights")
    spec.write_text(json.dumps(config, indent=2))
    warm = SETS["lsst"]()[0][:4]
    for label, fn in METHODS.items():
        fn(models[label], warm, device=device, n_boot=boot)
    for j, survey in enumerate(SURVEYS):
        labels = ("v41", "v42") if j % 2 == 0 else ("v42", "v41")
        for key in ([survey] if survey in ("ztf", "gaia") else [survey, survey + "_shuf"]):
            dest = args.out / (key + ".parquet")
            if args.resume and dest.exists():
                continue
            base = pd.read_parquet(args.baselines / dest.name)
            curves, meta = SETS[key]()
            if not all(base[col].equals(meta[col]) for col in ("id", "n_det", "p_cat")):
                raise ValueError(f"Baseline data or order changed in {key}")
            frame = measure(key, curves, base, labels, models, device, boot)
            split_check(frame, curves, device, boot, include_v42=True)
            save(frame, dest)
    for name in MIRAS:
        key = f"mira_{name}"
        dest = args.out / (key + ".parquet")
        if args.resume and dest.exists():
            continue
        curves, meta = holdout(name)
        old = pd.read_parquet(args.baselines / f"{name}.parquet", columns=["id"])
        if set(meta.id) & set(old.id):
            raise ValueError(f"Repeated {name} benchmark star")
        frame = measure(key, curves, meta, METHODS, models, device, boot, 8 if name == "ogle" else 64)
        save(frame, dest)


def save(frame, dest):
    temp = dest.with_suffix(".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(dest)


if __name__ == "__main__":
    main()
