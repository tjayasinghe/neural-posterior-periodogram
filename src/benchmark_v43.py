"""Run the two NPP pipelines on the matched classical cohort and repeat small calls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark_classical_v42 import (BACKENDS, OUT as CLASSICAL, WEIGHTS, classical,
                                      configuration, inputs, load_model, now, save)
from npp.v4 import predict_v42, predict_v43
from summarize_classical_v42 import SURVEYS, validate

OUT = Path("runs/benchmark_v43")
NPP = {"v42": predict_v42, "v43": predict_v43}
METHODS = (*NPP, *BACKENDS)


def timed(key, model, curves):
    start = now()
    rows = NPP[key](model, curves, device="cuda", batch_size=64, n_boot=30)
    periods = np.asarray([r["best_period"] for r in rows])
    elapsed = now() - start
    if len(rows) != len(curves) or not (np.isfinite(periods) & (periods > 0)).all():
        raise ValueError(f"Invalid output from {key}")
    return periods, elapsed, rows


def full(model, curves, base, name, out, reverse):
    """Alternate call order. Use the first pass for predictions, both for time."""
    frame = base.copy()
    timings = {k: [] for k in NPP}
    keys = list(NPP)
    if reverse:
        keys.reverse()
    for i in range(2):
        for key in keys:
            periods, seconds, rows = timed(key, model, curves)
            timings[key].append(seconds)
            print(name, i+1, key, round(seconds, 3), "s", flush=True)
            if not i:
                frame[key] = periods
                frame[key+"_err"] = [r["best_period_err"] for r in rows]
                frame[key+"_pd"] = [r["p_detected"] for r in rows]
                frame[key+"_view"] = [r["view"] for r in rows]
                frame[key+"_h"] = [r["modes"][0]["n_harm"] for r in rows]
                frame[key+"_sec"] = [len(r["secondary"]) for r in rows]
            else:
                frame[key+"_repeat"] = periods
            del rows
        keys.reverse()
    save(frame, out / f"{name}.parquet")
    return timings


def short(model, curves, base, name, indices):
    """Single calls and batches use identical inputs. Stock classical calls are serial."""
    sample = [curves[j] for j in indices]
    truth = base.p_cat.to_numpy()[indices]
    for key in BACKENDS:
        classical(sample[0], key)
    for key in NPP:
        timed(key, model, sample)
        timed(key, model, sample[:1])
    ms = {key: [] for key in (*METHODS, "v42_one", "v43_one")}
    matches = {key: [] for key in ms}
    for i, shift in enumerate((0, 3, 1)):
        keys = METHODS[shift:] + METHODS[:shift]
        if i == 1:
            keys = keys[::-1]
        for key in keys:
            if key in NPP:
                p, seconds, _ = timed(key, model, sample)
                single = [timed(key, model, [lc]) for lc in sample]
                one = np.array([a[0] for a, _, _ in single])
                ms[key+"_one"].append(1000*sum(t for _, t, _ in single)/len(sample))
                matches[key+"_one"].append((np.abs(one/truth - 1) <= .01).tolist())
            else:
                results = [classical(lc, key) for lc in sample]
                if any(reason for _, _, reason in results):
                    raise ValueError(f"Missing repeat result in {name} {key}")
                p = np.array([a for a, _, _ in results])
                seconds = sum(t for _, t, _ in results)
            ms[key].append(1000*seconds/len(sample))
            matches[key].append((np.abs(p/truth - 1) <= .01).tolist())
        print(name, "short", i+1, {k: round(t[-1], 2) for k, t in ms.items()}, flush=True)
    return dict(indices=indices, ms=ms, matches=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--classical", type=Path, default=CLASSICAL)
    parser.add_argument("--surveys", nargs="+", choices=SURVEYS,
                        default=["tess", "lsst", "s82", "asassn", "gaia", "ztf", "ogle"])
    parser.add_argument("--part", choices=("full", "short", "both"), default="both")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    conf = configuration()
    if conf != json.loads((args.classical / "config.json").read_text()):
        parser.error("Environment, settings or weights differ from classical run")
    repeat = json.loads(Path("results/classical_v42_repeat.json").read_text())
    model = load_model(WEIGHTS, "cuda")
    for name in args.surveys:
        curves, meta = inputs(name)
        base = pd.read_parquet(args.classical / f"{name}.parquet")
        validate(base, name)
        if not base[meta.columns].equals(meta):
            raise ValueError(f"Unmatched data or grids for {name}")
        path = args.out / f"{name}.json"
        result = json.loads(path.read_text()) if path.exists() else {"config": conf}
        if result["config"] != conf:
            raise ValueError("Use a new output directory after a configuration change")
        choice = repeat["times"][name]["indices"]
        if len(set(choice)) != 8 or base.iloc[choice][list(BACKENDS)].isna().any().any():
            raise ValueError("Invalid short batch")
        if args.part != "short":
            for key in NPP:
                timed(key, model, [curves[i] for i in choice])
            result["seconds"] = full(model, curves, base, name, args.out, list(SURVEYS).index(name)%2)
            path.write_text(json.dumps(result, indent=2)+"\n")
        if args.part != "full":
            result["short"] = short(model, curves, base, name, choice)
            path.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
