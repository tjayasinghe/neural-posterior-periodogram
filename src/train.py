"""Train the NPP model on the on-the-fly simulator.

Run from the repository root:
    python -u src/train.py --run runs/v1 --steps 30000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npp.model import NPP, npp_loss  # noqa: E402
from npp import pipeline as _pl  # noqa: E402
from npp.pipeline import from_sim, make_batch, prepare_lc  # noqa: E402
from npp.sim import simulate  # noqa: E402


class SimStream(IterableDataset):
    def __init__(self, batch_size, seed):
        self.bs, self.seed = batch_size, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        stream = [self.seed, wi.id if wi else 0]
        if _pl.SIM_VERSION < 4:
            stream.append(os.getpid())
        rng = np.random.default_rng(stream)
        while True:
            lcs = [from_sim(simulate(rng)) for _ in range(self.bs)]
            yield lcs, [prepare_lc(lc) for lc in lcs]


def collate(x):
    return x[0]


def make_val(n_batches, bs, seed=12345):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_batches):
        lcs = [from_sim(simulate(rng)) for _ in range(bs)]
        out.append((lcs, [prepare_lc(lc) for lc in lcs]))
    return out


def _auc(score, label):
    order = np.argsort(score)
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


@torch.no_grad()
def evaluate(model, val, device):
    model.eval()
    rows = {k: [] for k in ("pred", "target", "pmax", "pper", "periodic", "hit", "base0", "nll")}
    for lcs, prep in val:
        batch, info = make_batch(lcs, device, prepared=prep, pairs=model.use_pair)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        lp = torch.log_softmax(out["logits"], 1)
        rows["pred"].append(lp.argmax(1).cpu().numpy())
        rows["target"].append(batch["target"].cpu().numpy())
        rows["pmax"].append(lp.max(1).values.exp().cpu().numpy())
        rows["pper"].append(torch.sigmoid(out["periodic"]).cpu().numpy())
        rows["periodic"].append(info["periodic"])
        rows["hit"].append(info["hit"])
        rows["nll"].append((-lp.gather(1, batch["target"][:, None]).squeeze(1)).cpu().numpy())
        # classical baseline: the strongest base peak (candidate 0)
        rows["base0"].append(np.abs(info["freqs"][:, 0] - info["f_true"]) < info["tol"])
    r = {k: np.concatenate(v) for k, v in rows.items()}
    per = r["periodic"].astype(bool)
    K = 64
    correct = (r["pred"] == r["target"]) & (r["target"] < K)
    m = {
        "acc_periodic": float(correct[per].mean()),
        "acc_given_hit": float(correct[per & r["hit"]].mean()),
        "recall": float(r["hit"][per].mean()),
        "base0_acc_periodic": float(r["base0"][per].mean()),
        "base0_acc_given_hit": float(r["base0"][per & r["hit"]].mean()),
        "auc_periodic": float(_auc(r["pper"], per)),
        "nll_sel": float(r["nll"].mean()),
        "none_rate_aperiodic": float((r["pred"][~per] == K).mean()),
    }
    # expected calibration error of the top-mode probability
    conf = r["pmax"]
    ok = r["pred"] == r["target"]
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            ece += s.mean() * abs(ok[s].mean() - conf[s].mean())
    m["ece_top"] = float(ece)
    model.train()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-batches", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--resume", default="")
    ap.add_argument("--pair-bias", dest="pair_bias", action="store_true",
                    help="harmonic/alias/window attention bias (off by default: no measurable gain)")
    ap.add_argument("--no-pair-bias", dest="pair_bias", action="store_false")
    ap.set_defaults(pair_bias=False)
    ap.add_argument("--init", default="", help="initialise weights from a checkpoint (fine-tune)")
    ap.add_argument("--warmup", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.run, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    # GPU memory hygiene: the spectral buffers change size every batch, and an unbounded cupy
    # pool would cache every size it has seen (it grew to fill the 16 GB card in run v1).
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=2 * 1024 ** 3)
    model = NPP(d=args.d, layers=args.layers, pair_bias=args.pair_bias).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
    warm = args.warmup

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        q = (s - warm) / max(args.steps - warm, 1)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(q, 1.0))))

    log = open(os.path.join(args.run, "train.log"), "a", buffering=1)
    log.write(json.dumps({"args": vars(args), "params": n_par,
                          "sim_version": int(os.environ.get("NPP_SIM_VERSION", "1")),
                          "fold_common_scale": _pl.FOLD_COMMON_SCALE}) + "\n")
    print(f"params {n_par/1e6:.2f}M", flush=True)
    val = make_val(args.val_batches, args.bs)
    loader = DataLoader(SimStream(args.bs, args.seed * 1000 + start), batch_size=1,
                        num_workers=args.workers, collate_fn=collate, prefetch_factor=4,
                        persistent_workers=True)
    t0 = time.time()
    acc = {}
    step = start
    it = iter(loader)
    for lcs, prep in it:
        if step >= args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        batch, _ = make_batch(lcs, device, prepared=prep, pairs=args.pair_bias)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        loss, parts = npp_loss(out, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v
        acc["n"] = acc.get("n", 0) + 1
        if step % 50 == 0:
            cp.get_default_memory_pool().free_all_blocks()
            n = acc.pop("n")
            rec = {"step": step, "lr": lr_at(step), "gn": float(gn), "lc_per_s": 50 * args.bs / (time.time() - t0)}
            rec.update({k: v / n for k, v in acc.items()})
            log.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            acc = {}
            t0 = time.time()
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(model, val, device)
            m["step"] = step
            log.write(json.dumps({"eval": m}) + "\n")
            print("EVAL", json.dumps(m), flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "args": vars(args), "fold_common_scale": _pl.FOLD_COMMON_SCALE,
                        "sim_version": int(os.environ.get("NPP_SIM_VERSION", "1"))},
                       os.path.join(args.run, "ckpt.pt"))
            t0 = time.time()
    print("TRAIN_DONE", flush=True)
    it._shutdown_workers()  # persistent workers would otherwise outlive os._exit
    log.close()
    os._exit(0)


if __name__ == "__main__":
    main()
