"""Stages 1-2 glue: spectral channels -> candidate set -> model-ready tensors.

The candidate procedure is truth-blind and identical for simulated and real light curves.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import torch
from numba import njit

try:
    import cupy as cp
except ImportError:  # CPU-only install
    cp = None

from .sim import LUNAR, SIDEREAL_DAY, SIM_VERSION, YEAR
from .spectral import (MAX_BANDS, N_CHANNELS, POWER_CHANNELS, WINDOW_CHANNEL, PreparedLC,
                       compute_channels, prepare, segment_topk)

#: Put every band's fold on a common magnitude scale (the largest band scale) instead of
#: standardising each band separately, so chromatic amplitude ratios -- pulsators vs nearly
#: achromatic eclipses -- reach the fold encoder. Part of the v2 recipe; stored in checkpoints.
_env = os.environ.get("NPP_FOLD_COMMON_SCALE")
FOLD_COMMON_SCALE = (_env == "1") if _env is not None else SIM_VERSION >= 2

K_MAX = 64          # candidates per light curve
N_BINS = 64         # phase bins of a fold
M_PEAKS = 8         # peaks taken from each power channel
N_WIN_PEAKS = 3     # spectral-window peaks used as alias offsets
MATCH_TOL = 0.5     # |f_c - f_true| * T below which a candidate is "the" period
N_POW = len(POWER_CHANNELS)

HARMONIC_RATIOS = (0.5, 2.0, 1.0 / 3.0, 3.0, 2.0 / 3.0, 1.5, 0.25, 4.0)
# candidate source tags
SRC_BASE = tuple(range(N_POW))                     # local max of a power channel
SRC_HARM = tuple(range(N_POW, N_POW + len(HARMONIC_RATIOS)))
SRC_DAILY = N_POW + len(HARMONIC_RATIOS)
SRC_YEARLY, SRC_WINDOW = SRC_DAILY + 1, SRC_DAILY + 2
N_SRC = SRC_WINDOW + 1

PAIR_RATIOS = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (1, 4), (4, 1), (3, 4),
               (4, 3), (2, 5), (5, 2))
N_FOLD_CH = 5 * MAX_BANDS
N_GLOBAL = 12 * MAX_BANDS + 8 + 3 * N_POW
N_CAND = 8 + N_CHANNELS + 2 * N_POW + N_SRC + 6
N_PAIR = 1 + len(PAIR_RATIOS) + 7 + 2 + 6 + 3 + 2


@dataclass
class LCInput:
    """Minimal light-curve container accepted by the pipeline (simulated or real)."""

    t: np.ndarray
    y: np.ndarray
    dy: np.ndarray
    band: np.ndarray
    lam: np.ndarray
    f_max: float
    f_true: float = float("nan")
    periodic: bool = False
    cls: int = -1
    linewidth: float = 0.0  # extra matching tolerance for quasi-periodic signals (c/d)


def from_sim(lc) -> LCInput:
    return LCInput(t=lc.t, y=lc.y, dy=lc.dy, band=lc.band, lam=lc.lam, f_max=lc.meta["f_max"],
                   f_true=lc.f_true, periodic=lc.periodic, cls=lc.cls,
                   linewidth=lc.meta.get("linewidth", 0.0))


# --------------------------------------------------------------------------------------
# global (light-curve level) features, CPU
# --------------------------------------------------------------------------------------

def global_features(p: PreparedLC, dy_sorted: np.ndarray, f_max: float, compiled=False) -> np.ndarray:
    """Light-curve level features; the last 3*N_POW slots are filled after the kernel."""
    # NumPy and Numba can break equal-time sort ties differently. Keep NumPy
    # for those curves so that the consecutive-difference feature is unchanged.
    func = _compiled_features if compiled and not (np.diff(p.t) == 0).any() else _features
    return func(p.t, p.y, p.w, p.band_off, p.lam, p.scale, p.t_span, p.nf, dy_sorted, f_max)


def _features(t, y, w, offsets, lam, scale, span, nf, dy_sorted, f_max):
    g = np.zeros(N_GLOBAL, np.float32)
    for b in range(MAX_BANDS):
        s, e = offsets[b], offsets[b + 1]
        n = e - s
        o = 12 * b
        if n == 0:
            continue
        yb = y[s:e].astype(np.float64)
        wb = w[s:e].astype(np.float64)
        tb = t[s:e]
        g[o + 0] = 1.0
        g[o + 1] = math.log10(n)
        g[o + 2] = lam[b] / 1000.0
        g[o + 3] = math.log10(scale[b])
        g[o + 4] = math.log10(np.median(dy_sorted[s:e]) + 1e-5)
        g[o + 5] = math.log10(np.sum(wb * yb * yb) / max(n - 1, 1) + 1e-6)
        if n > 2:
            d = np.diff(yb[np.argsort(tb)])
            g[o + 6] = math.log10(np.mean(d * d) / (np.var(yb) + 1e-9) + 1e-6)
        sd = yb.std() + 1e-9
        g[o + 7] = min(max(np.mean(((yb - yb.mean()) / sd) ** 3), -10), 10) / 3
        g[o + 8] = min(max(np.mean(((yb - yb.mean()) / sd) ** 4) - 3, -5), 50) / 10
        g[o + 9] = np.mean(np.abs(yb) > 3)
        g[o + 10] = math.log10(np.ptp(tb) + 1.0) / 3.5
        g[o + 11] = math.log10(np.std(yb * scale[b]) + 1e-5)
    o = 12 * MAX_BANDS
    g[o + 0] = math.log10(span) / 3.5
    g[o + 1] = math.log10(f_max)
    g[o + 2] = math.log10(nf) / 6
    g[o + 3] = (offsets[1:] > offsets[:-1]).sum() / 3
    g[o + 4] = abs(np.mean(np.exp(2j * np.pi * t / SIDEREAL_DAY)))
    g[o + 5] = abs(np.mean(np.exp(2j * np.pi * t / YEAR)))
    dt = np.diff(np.sort(t))
    g[o + 6] = math.log10(np.median(dt) + 1e-4) if dt.size else 0
    g[o + 7] = math.log10(t.size) / 3.5
    return g


_compiled_features = njit(cache=True)(_features)


def prepare_lc(lc: LCInput, compiled=False):
    """CPU part of the pipeline (runs in data-loader workers)."""
    p = prepare(lc.t, lc.y, lc.dy, lc.band, lc.lam, lc.f_max)
    order = np.lexsort((lc.t, lc.band))
    return p, global_features(p, np.asarray(lc.dy)[order], lc.f_max, compiled)


# --------------------------------------------------------------------------------------
# candidate assembly
# --------------------------------------------------------------------------------------

def build_candidates(sb, preps, top_idx, top_val, stats):
    """Truth-blind candidate list per LC: (freq, grid idx, source tag, parent rank)."""
    res = []
    for i, p in enumerate(preps):
        f0, df, nf, T = sb.f0[i], sb.df[i], sb.nf[i], p.t_span
        tol = 0.5 / T
        base = []
        for c in POWER_CHANNELS:
            mu, sd = stats[i, c, 0], stats[i, c, 1] + 1e-9
            for j in range(M_PEAKS):
                k = int(top_idx[i, c, j])
                if k < 0:
                    continue
                base.append((f0 + k * df, k, c, (float(top_val[i, c, j]) - mu) / sd))
        base.sort(key=lambda r: -r[3])
        cands: list = []
        cf: list = []

        def add(f, k, src, parent):
            if f <= f0 or f >= f0 + (nf - 1) * df or len(cands) >= K_MAX:
                return
            for g in cf:
                if abs(g - f) < tol:
                    return
            cands.append((f, k, src, parent))
            cf.append(f)

        for r, b in enumerate(base):
            add(b[0], b[1], b[2], r)
        top = list(cands[: min(6, len(cands))])
        for h, ratio in enumerate(HARMONIC_RATIOS):
            for r, (f, k, src, _) in enumerate(top):
                if ratio in (0.25, 4.0) and r >= 3:
                    continue
                fh = f * ratio
                add(fh, int(round((fh - f0) / df)), SRC_HARM[h], r)
        wins = [f0 + int(top_idx[i, WINDOW_CHANNEL, j]) * df for j in range(N_WIN_PEAKS)
                if top_idx[i, WINDOW_CHANNEL, j] >= 0 and top_val[i, WINDOW_CHANNEL, j] > 0.05]
        for r, (f, k, src, _) in enumerate(top[:3]):
            for off, tag in ((1.0 / SIDEREAL_DAY, SRC_DAILY), (2.0 / SIDEREAL_DAY, SRC_DAILY),
                             (1.0 / YEAR, SRC_YEARLY)):
                for fa in (f + off, abs(f - off)):
                    add(fa, int(round((fa - f0) / df)), tag, r)
            for wf in wins:
                for fa in (f + wf, abs(f - wf)):
                    add(fa, int(round((fa - f0) / df)), SRC_WINDOW, r)
        res.append(cands)
    return res


def _snap_and_values(sb, cands):
    """Snap non-base candidates to the nearest local max (+-3 cells) of the 3-harmonic
    channel, refine all by parabolic interpolation, gather channel values. Arrays (B, K)."""
    B, K = len(cands), K_MAX
    idx = np.ones((B, K), np.int64)
    src = np.zeros((B, K), np.int64)
    parent = np.zeros((B, K), np.int64)
    mask = np.zeros((B, K), bool)
    for i, cl in enumerate(cands):
        for j, (f, k, s, r) in enumerate(cl):
            idx[i, j] = min(max(k, 1), sb.nf[i] - 2)
            src[i, j] = s
            parent[i, j] = r
            mask[i, j] = True
    offs = sb.out_off[:-1, None]
    nf = sb.nf[:, None].astype(np.int64)
    win = np.clip(idx[:, :, None] + np.arange(-3, 4)[None, None, :], 1, nf[:, :, None] - 2)
    out = sb.out
    on_host = isinstance(out, np.ndarray)  # CPU stage 1
    xp = np if on_host else cp
    host = (lambda a: a) if on_host else (lambda a: a.get())
    chan = np.where(src < N_POW, src, 2)  # refinement channel
    chan_d = xp.asarray(chan)
    vals = out[xp.asarray((win + offs[:, :, None]).reshape(-1))].reshape(B, K, 7, N_CHANNELS)
    v = xp.take_along_axis(vals, chan_d[:, :, None, None].repeat(7, 2), axis=3)[..., 0]
    best = host(xp.argmax(v, axis=2))
    snap = src >= N_POW
    new_idx = np.where(snap, np.take_along_axis(win, best[:, :, None], 2)[..., 0], idx)
    trip = np.clip(new_idx[:, :, None] + np.arange(-1, 2)[None, None, :], 0, nf[:, :, None] - 1)
    tv = out[xp.asarray((trip + offs[:, :, None]).reshape(-1))].reshape(B, K, 3, N_CHANNELS)
    tvc = host(xp.take_along_axis(tv, chan_d[:, :, None, None].repeat(3, 2), axis=3)[..., 0])
    ym, y0, yp = tvc[..., 0], tvc[..., 1], tvc[..., 2]
    den = ym - 2 * y0 + yp
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(den < 0, 0.5 * (ym - yp) / den, 0.0)
    delta = np.clip(np.nan_to_num(delta), -0.5, 0.5)
    freqs = sb.f0[:, None] + (new_idx + delta) * sb.df[:, None]
    cval = host(tv[:, :, 1, :])
    return freqs, src, parent, mask, cval


# --------------------------------------------------------------------------------------
# GPU folds and pair features (torch)
# --------------------------------------------------------------------------------------

def folds_torch(preps, freqs, mask, device):
    """(B, K, 15, 64) multi-band fold tensor: per band [log occupancy, mean, scatter,
    early-minus-late mean, occupied flag]."""
    B, K = freqs.shape
    n_pts = np.array([p.t.size for p in preps])
    lc_of = torch.as_tensor(np.repeat(np.arange(B), n_pts), device=device)
    t = torch.as_tensor(np.concatenate([p.t for p in preps]), device=device)
    if FOLD_COMMON_SCALE:
        y = torch.as_tensor(np.concatenate(
            [p.y * (p.scale[p.band] / p.scale.max()).astype(np.float32) for p in preps]), device=device)
    else:
        y = torch.as_tensor(np.concatenate([p.y for p in preps]), device=device)
    w = torch.as_tensor(np.concatenate([p.w for p in preps]), device=device)
    band = torch.as_tensor(np.concatenate([p.band for p in preps]), device=device)
    early = torch.as_tensor(np.concatenate([p.t < 0.5 * p.t_span for p in preps]), device=device)
    f = torch.as_tensor(freqs, device=device, dtype=torch.float64)
    ph = torch.frac(f[lc_of] * t[:, None])  # (N, K)
    b = torch.clamp((ph * N_BINS).long(), 0, N_BINS - 1)
    kk = torch.arange(K, device=device)[None, :]
    flat = (((lc_of[:, None] * K + kk) * MAX_BANDS + band[:, None]) * N_BINS + b).reshape(-1)
    size = B * K * MAX_BANDS * N_BINS
    wk = w[:, None].expand(-1, K).reshape(-1)
    yk = y[:, None].expand(-1, K).reshape(-1)
    ek = early[:, None].expand(-1, K).reshape(-1).float()
    vals = torch.stack([torch.ones_like(wk), wk, wk * yk, wk * yk * yk, wk * ek, wk * yk * ek], 1)
    acc = torch.zeros(size, 6, device=device).index_add_(0, flat, vals)
    cnt, sw, swy, swy2, swe, swye = acc.unbind(1)
    eps = 1e-6
    mean = torch.where(sw > 0, swy / (sw + eps), torch.zeros_like(sw))
    var = torch.clamp(swy2 / (sw + eps) - mean * mean, min=0)
    sd = torch.where(cnt > 1, torch.sqrt(var), torch.zeros_like(var))
    swl = sw - swe
    me = swye / (swe + eps)
    ml = (swy - swye) / (swl + eps)
    drift = torch.where((swe > 0) & (swl > 1e-6), me - ml, torch.zeros_like(me))
    feats = torch.stack([torch.log1p(cnt), mean.clamp(-8, 8), sd.clamp(0, 8),
                         drift.clamp(-8, 8), (cnt > 0).float()], dim=0)
    feats = feats.reshape(5, B, K, MAX_BANDS, N_BINS).permute(1, 2, 3, 0, 4)
    feats = feats.reshape(B, K, MAX_BANDS * 5, N_BINS)
    return feats * torch.as_tensor(mask, device=device)[:, :, None, None]


def pair_features(freqs, mask, t_span, sb, device):
    """(B, K, K, N_PAIR) relation features between candidates."""
    B, K = freqs.shape
    f = torch.as_tensor(freqs, device=device, dtype=torch.float64)
    T = torch.as_tensor(t_span, device=device, dtype=torch.float64)[:, None, None]
    fi, fj = f[:, :, None], f[:, None, :]

    def g(d):  # closeness in resolution units
        return torch.exp(-0.5 * (d / 0.5) ** 2).float()

    feats = [torch.log(fi / fj).float().clamp(-3, 3)]
    for p, q in PAIR_RATIOS:
        feats.append(g((fi * q - fj * p) * T / max(p, q)))
    diff = fi - fj
    nday = torch.round(diff * SIDEREAL_DAY)
    near_day = g((diff - nday / SIDEREAL_DAY) * T)
    for n in range(-3, 4):
        feats.append(near_day * (nday == n).float())
    ssum = fi + fj
    nsum = torch.round(ssum * SIDEREAL_DAY)
    feats.append(g((ssum - nsum / SIDEREAL_DAY) * T) * (nsum <= 3).float())
    nyr = torch.round(diff * YEAR)
    feats.append(g((diff - nyr / YEAR) * T) * ((nyr.abs() <= 3) & (nyr != 0)).float())
    for n in (-3, -2, -1, 1, 2, 3):  # coarse integer-c/d difference, irrespective of T
        feats.append(torch.exp(-0.5 * ((diff - n / SIDEREAL_DAY) / 0.02) ** 2).float())
    f0 = torch.as_tensor(sb.f0, device=device)[:, None, None]
    df = torch.as_tensor(sb.df, device=device)[:, None, None]
    nf = torch.as_tensor(sb.nf.astype(np.int64), device=device)[:, None, None]
    off = torch.as_tensor(sb.out_off[:-1], device=device)[:, None, None]
    win_ch = torch.as_tensor(sb.out[:, WINDOW_CHANNEL], device=device)

    def window_at(x):
        k = torch.round((x - f0) / df).long()
        inside = (k >= 0) & (k < nf)
        val = win_ch[(off + k.clamp(min=0).minimum(nf - 1)).reshape(-1)].reshape(k.shape)
        low = x < f0
        return torch.where(inside, val, low.float()), inside | low

    w_d, _ = window_at(diff.abs())
    w_s, ins = window_at(ssum)
    feats += [w_d, w_s, (~ins).float()]
    feats.append((diff.abs() * T).float().clamp(0, 50) / 50)
    feats.append(torch.eye(K, device=device)[None].expand(B, K, K))
    out = torch.stack(feats, dim=-1)
    m = torch.as_tensor(mask, device=device)
    return out * (m[:, :, None] & m[:, None, :])[..., None]


# --------------------------------------------------------------------------------------
# full batch assembly
# --------------------------------------------------------------------------------------

def make_batch(lcs: list[LCInput], device="cuda", prepared=None, pairs=False, inference=False):
    """Build model inputs + targets. ``prepared`` = list of (PreparedLC, global feats).
    ``pairs``: also build the (B, K, K) relation features (only models trained with the
    harmonic/alias/window pair bias need them; the ablation showed it adds nothing)."""
    if prepared is None:
        prepared = [prepare_lc(lc) for lc in lcs]
    preps = [p for p, _ in prepared]
    gf = np.stack([g for _, g in prepared])
    t_span = np.array([p.t_span for p in preps])
    # device="cpu" keeps stage 1 on the CPU as well; otherwise CUDA when available
    sb = compute_channels(preps, backend="cpu" if torch.device(device).type == "cpu" else None)
    top_idx, top_val, stats = segment_topk(sb, t_span)
    cands = build_candidates(sb, preps, top_idx, top_val, stats)
    freqs, src, parent, mask, cval = _snap_and_values(sb, cands)
    B, K = freqs.shape
    pw = list(POWER_CHANNELS)
    mean, sd, mx = stats[:, pw, 0], stats[:, pw, 1] + 1e-6, stats[:, pw, 2] + 1e-6
    o = 12 * MAX_BANDS + 8
    gf[:, o : o + N_POW] = np.log10(mx)
    gf[:, o + N_POW : o + 2 * N_POW] = np.log10(np.maximum(mean, 0) + 1e-6)
    gf[:, o + 2 * N_POW : o + 3 * N_POW] = np.log10(sd)
    # candidate features
    cf = np.zeros((B, K, N_CAND), np.float32)
    fpos = np.where(mask, freqs, 1.0)
    fT = fpos * t_span[:, None]
    cf[..., 0] = np.log10(fpos)
    cf[..., 1] = np.log10(np.maximum(fT, 1e-3)) / 3
    fd = fpos * SIDEREAL_DAY
    cf[..., 2] = np.abs(fd - np.round(fd))
    cf[..., 3] = np.log1p(parent) / 3
    cf[..., 4] = (src < N_POW).astype(np.float32)
    cf[..., 5] = (fT < 1.5).astype(np.float32)
    cf[..., 6] = np.log10(fpos / np.array([lc.f_max for lc in lcs])[:, None])
    rank = np.argsort(np.argsort(-np.where(mask, cval[..., 2], -1), axis=1), axis=1)
    cf[..., 7] = np.log1p(rank) / 4
    o = 8
    cv = cval.copy()
    cv[..., 3] = np.log1p(np.maximum(cv[..., 3], 0)) / 3  # AOV F statistic
    cf[..., o : o + N_CHANNELS] = cv
    o += N_CHANNELS
    z = (cval[..., pw] - mean[:, None, :]) / sd[:, None, :]
    cf[..., o : o + N_POW] = np.clip(z, -5, 60) / 10
    o += N_POW
    cf[..., o : o + N_POW] = cval[..., pw] / mx[:, None, :]
    o += N_POW
    cf[..., o : o + N_SRC] = np.eye(N_SRC)[src]
    o += N_SRC
    cf[..., o] = np.log10((cval[..., 2] + 1e-3) / (cval[..., 1] + 1e-3))
    for j, fs in enumerate((1.0 / LUNAR, 1.0 / YEAR, 2.0 / YEAR, 1.0 / SIDEREAL_DAY, 1.0)):
        cf[..., o + 1 + j] = np.exp(-0.5 * ((fpos - fs) * t_span[:, None]) ** 2)
    cf *= mask[..., None]
    dev = torch.device(device)
    batch = {
        "fold": folds_torch(preps, freqs, mask, dev),
        "pair": pair_features(freqs, mask, t_span, sb, dev) if pairs else None,
        "cand": torch.as_tensor(cf, device=dev),
        "glob": torch.as_tensor(gf, device=dev),
        "mask": torch.as_tensor(mask, device=dev),
    }
    if inference:
        return batch, dict(freqs=freqs, src=src, mask=mask)
    # targets
    f_true = np.array([lc.f_true for lc in lcs])
    periodic = np.array([lc.periodic for lc in lcs])
    tol = np.maximum(MATCH_TOL / t_span, np.array([lc.linewidth for lc in lcs]))
    with np.errstate(invalid="ignore"):
        dist = np.abs(freqs - f_true[:, None]) / tol[:, None]
    dist = np.where(mask & periodic[:, None], dist, np.inf)
    best = np.argmin(dist, axis=1)
    hit = dist[np.arange(B), best] < 1.0
    target = np.where(hit, best, K)
    delta = np.where(hit, (f_true - freqs[np.arange(B), best]) * t_span, 0.0)
    batch.update(
        target=torch.as_tensor(target, device=dev),
        periodic=torch.as_tensor(periodic.astype(np.float32), device=dev),
        cls=torch.as_tensor(np.array([lc.cls for lc in lcs]), device=dev),
        delta=torch.as_tensor(delta.astype(np.float32), device=dev),
    )
    info = {"freqs": freqs, "src": src, "t_span": t_span, "hit": hit, "f_true": f_true,
            "periodic": periodic, "sb": sb, "preps": preps, "mask": mask, "tol": tol,
            "top_idx": top_idx, "top_val": top_val, "stats": stats}
    return batch, info
