"""Inference: NPP posterior over candidates + Stage 4 likelihood refinement and uncertainties."""

from __future__ import annotations

import numpy as np
import torch

from .model import NPP
from .pipeline import K_MAX, make_batch, prepare_lc
from .sim import CLASSES
from .spectral import MAX_BANDS

TRAIN_PRIOR_PERIODIC = 0.5
H_CHOICES = (1, 2, 3, 4, 6, 8, 12, 16)
QP_IDS = [CLASSES.index(c) for c in ("SR", "ROT", "MIRA", "RVTAU")]


def load_model(path, device="cuda"):
    """One checkpoint, or a comma-separated list of checkpoints (an ensemble -> list of models;
    all members must share the fold convention)."""
    if "," in str(path):
        models = [load_model(p.strip(), device) for p in str(path).split(",") if p.strip()]
        if len({m.fold_common_scale for m in models}) != 1:
            raise ValueError("ensemble members disagree on fold_common_scale")
        return models
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    kw = {k: a[k] for k in ("d", "layers") if k in a}
    for k in ("pair_bias",):
        if k in a:
            kw[k] = a[k]
    from . import pipeline
    pipeline.FOLD_COMMON_SCALE = bool(ck.get("fold_common_scale", False))
    m = NPP(**kw).to(device)
    m.load_state_dict(ck["model"])
    m.sim_version = ck.get("sim_version")
    m.fold_common_scale = pipeline.FOLD_COMMON_SCALE
    m.eval()
    return m


# --------------------------------------------------------------------------------------
# Stage 4: exact local likelihood refinement
# --------------------------------------------------------------------------------------

def _chi2_curve(p, freqs, h, wmult=None):
    """chi^2(f) of a per-band h-harmonic Fourier model with shared frequency (vectorised).
    ``wmult`` optionally multiplies the weights (bootstrap)."""
    chi = np.zeros(freqs.size)
    npar = 0
    for b in range(MAX_BANDS):
        s, e = p.band_off[b], p.band_off[b + 1]
        if e - s == 0:
            continue
        t, y, w = p.t[s:e], p.y[s:e].astype(np.float64), p.w[s:e].astype(np.float64)
        if wmult is not None:
            w = w * wmult[s:e]
            if np.count_nonzero(w > 0) < 3:  # band removed by a jackknife segment
                continue
        hb = max(0, min(h, (e - s - 2) // 4))
        k = np.arange(1, hb + 1)
        ph = 2 * np.pi * freqs[:, None, None] * t[None, :, None] * k[None, None, :]  # F,N,h
        X = np.concatenate([np.ones((freqs.size, t.size, 1)), np.cos(ph), np.sin(ph)], axis=2)
        Xw = X * w[None, :, None]
        A = np.einsum("fni,fnj->fij", Xw, X)
        r = np.einsum("fni,n->fi", Xw, y)
        A += np.eye(A.shape[1])[None] * 1e-9 * np.trace(A, axis1=1, axis2=2)[:, None, None]
        beta = np.linalg.solve(A, r[..., None])[..., 0]
        chi += np.sum(w * y * y) - np.einsum("fi,fi->f", r, beta)
        npar += 2 * hb + 1
    return chi, npar


def choose_harmonics(p, f):
    """Number of harmonics by BIC, with the noise scale set by the most flexible model."""
    n = p.t.size
    res = []
    for h in H_CHOICES:
        if (2 * h + 1) * MAX_BANDS > n // 2 and h > 1:
            break
        c, k = _chi2_curve(p, np.array([f]), h)
        res.append((h, float(c[0]), k))
    h_max, c_max, k_max = res[-1]
    s2 = max(c_max / max(n - k_max, 1), 1e-12)
    bic = [c / s2 + k * np.log(n) for _, c, k in res]
    return res[int(np.argmin(bic))][0]


def refine(p, f_c, h=None):
    """Return (f_hat, sigma_f, h, chi2_red) for a mode near f_c."""
    T = p.t_span
    if h is None:
        h = choose_harmonics(p, f_c)
    step = 0.02 / T
    grid = f_c + np.linspace(-0.6, 0.6, 61) / T
    c, npar = _chi2_curve(p, grid, h)
    fbest = grid[int(np.argmin(c))]
    for _ in range(3):
        grid = fbest + np.linspace(-1.5, 1.5, 21) * step
        c, _ = _chi2_curve(p, grid, h)
        fbest = grid[int(np.argmin(c))]
        step /= 15.0
    c0 = float(_chi2_curve(p, np.array([fbest]), h)[0][0])
    dof = max(p.t.size - npar - 1, 1)
    s2 = max(c0 / dof, 1e-12)
    hstep = 0.01 / T
    curv = None
    for _ in range(12):
        cc, _ = _chi2_curve(p, np.array([fbest - hstep, fbest + hstep]), h)
        d2 = (cc[0] + cc[1] - 2 * c0) / s2
        if d2 < 0.3:
            hstep *= 3
        elif d2 > 30:
            hstep /= 3
        else:
            curv = d2 / hstep ** 2
            # parabolic vertex correction
            num = (cc[0] - cc[1]) / s2
            fbest = fbest + 0.5 * hstep * num / d2 if d2 > 0 else fbest
            break
    sigma = float(np.sqrt(2.0 / curv)) if curv else 1.0 / T
    return float(fbest), sigma, int(h), float(c0 / dof)


def night_blocks(t, gap=0.3):
    """Block id per point: epochs separated by less than ``gap`` days share a block."""
    order = np.argsort(t)
    brk = np.concatenate([[0], np.cumsum(np.diff(t[order]) > gap)])
    blk = np.empty(t.size, np.int64)
    blk[order] = brk
    return blk


def sigma_bootstrap(p, f_hat, sigma0, h, n_boot=40, seed=0):
    """Bayesian block bootstrap over nights: Exp(1) weight per night, re-locate the chi^2
    minimum near f_hat; returns the std of the re-located frequencies."""
    rng = np.random.default_rng(seed)
    blk = night_blocks(p.t)
    nblk = blk.max() + 1
    half = max(6 * sigma0, 2e-4 / p.t_span)
    grid = f_hat + np.linspace(-half, half, 41)
    fs = []
    for _ in range(n_boot):
        wm = rng.exponential(1.0, nblk)[blk]
        c, _ = _chi2_curve(p, grid, h, wm)
        k = int(np.argmin(c))
        if 0 < k < grid.size - 1:
            ym, y0, yp = c[k - 1], c[k], c[k + 1]
            den = ym - 2 * y0 + yp
            dk = 0.5 * (ym - yp) / den if den > 0 else 0.0
            fs.append(grid[k] + dk * (grid[1] - grid[0]))
        else:
            fs.append(grid[k])
    fs = np.asarray(fs)
    # robust std (MAD) so a rare jump to an edge does not dominate
    return float(max(1.4826 * np.median(np.abs(fs - np.median(fs))), 0.5 * np.std(fs), 1e-12))


def _relocate(p, f_hat, half, h, wmult):
    grid = f_hat + np.linspace(-half, half, 41)
    c, _ = _chi2_curve(p, grid, h, wmult)
    k = int(np.argmin(c))
    if 0 < k < grid.size - 1:
        ym, y0, yp = c[k - 1], c[k], c[k + 1]
        den = ym - 2 * y0 + yp
        return grid[k] + (0.5 * (ym - yp) / den if den > 0 else 0.0) * (grid[1] - grid[0])
    return grid[k]


def sigma_jackknife(p, f_hat, sigma0, h, n_seg=4):
    """Delete-one-segment jackknife over ``n_seg`` contiguous, equal-count time segments.
    Captures what makes different epochs disagree: period changes, phase modulation,
    red noise, model misfit."""
    order = np.argsort(p.t)
    seg = np.empty(p.t.size, np.int64)
    seg[order] = np.arange(p.t.size) * n_seg // p.t.size
    half = max(8 * sigma0, 3e-4 / p.t_span)
    fs = []
    for k in range(n_seg):
        fs.append(_relocate(p, f_hat, half, h, (seg != k).astype(np.float64)))
    fs = np.asarray(fs)
    return float(np.sqrt((n_seg - 1) / n_seg * np.sum((fs - fs.mean()) ** 2)))


# --------------------------------------------------------------------------------------
# full prediction
# --------------------------------------------------------------------------------------

def _ensemble_outputs(models, batch):
    """Run every member; average probabilities, combine Delta-f Gaussians as a mixture."""
    probs, pers, clss, mus, sig2, tops = [], [], [], [], [], []
    on_gpu = batch["cand"].device.type == "cuda"  # bf16 autocast on the GPU, float32 on the CPU
    for m in models:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_gpu):
            out = m(batch)
        p = torch.softmax(out["logits"], 1)
        probs.append(p)
        tops.append(p.argmax(1))
        pers.append(torch.sigmoid(out["periodic"]))
        clss.append(torch.softmax(out["cls"], 1))
        mus.append(out["delta_mu"])
        sig2.append(torch.exp(2 * out["delta_logsig"]))
    mu = torch.stack(mus).mean(0)
    var = (torch.stack(sig2) + torch.stack(mus) ** 2).mean(0) - mu ** 2
    prob = torch.stack(probs).mean(0)
    agree = (torch.stack(tops) == prob.argmax(1)[None]).float().mean(0)
    return (prob.cpu().numpy(), torch.stack(pers).mean(0).cpu().numpy(),
            torch.stack(clss).mean(0).cpu().numpy(), mu.cpu().numpy(),
            0.5 * torch.log(var.clamp(min=1e-12)).cpu().numpy(), agree.cpu().numpy())


def _apply_refinement(m, r, q, p_qp):
    """Attach a Fourier solution and combine local and neural widths."""
    m.update(n_harm=int(r["n_harm"][q]), chi2_red=float(r["chi2_red"][q]),
             sigma_fisher=float(r["sigma_fisher"][q]), f=float(r["f"][q]))
    s_lik = m["sigma_fisher"]
    if np.isfinite(r["sigma_jack"][q]):
        m.update(sigma_boot=float(r["sigma_boot"][q]), sigma_jack=float(r["sigma_jack"][q]))
        s_lik = float(np.nanmax([s_lik, r["sigma_boot"][q], r["sigma_jack"][q]]))
    m["sigma_f"] = float(np.hypot(s_lik, p_qp * m["sigma_nn"]))


@torch.no_grad()
def predict(model, lcs, device="cuda", batch_size=64, n_modes=5, min_prob=0.02, do_refine=True,
            n_boot=30, refine_backend=None, _prepared=None):
    """Posterior modes per light curve. ``model`` is one NPP model or a list (an ensemble:
    member probabilities are averaged). Each mode's sigma_f combines the likelihood width
    with the network's sigma weighted by P(quasi-periodic class):
        sigma_f^2 = max(sigma_fisher, sigma_boot, sigma_jack)^2 + (P_QP * sigma_NN)^2
    sigma_fisher = Fisher x sqrt(chi2_red); for the top mode also a night-block bootstrap
    (correlated noise) and a 4-segment time jackknife (period changes, modulation, misfit).
    ``refine_backend``: "torch" (default; batched refine_gpu on ``device``, also the fastest
    on the CPU; "gpu" is an alias) or "cpu" (the per-curve numpy reference). With
    ``device="cpu"`` every stage runs on the CPU (stage 1 on the numba kernels).
    """
    from .refine_gpu import refine_batch
    from .spectral import cp, cuda_available

    models = list(model) if isinstance(model, (list, tuple)) else [model]
    pairs = any(m.use_pair for m in models)
    on_gpu = torch.device(device).type == "cuda"
    if refine_backend in (None, "torch"):
        refine_backend = "gpu"
    pool = cp.get_default_memory_pool() if on_gpu and cuda_available() else None
    if pool is not None:
        pool.set_limit(size=2 * 1024 ** 3)
    results = []
    # batches bounded by count and by total trial frequencies (the spectral buffer is
    # 20 bytes per frequency; long baselines x f_max = 50 c/d reach ~1e6 per curve)
    chunks, cur, tot = [], [], 0.0
    for lc in lcs:
        nf = 5.0 * np.ptp(lc.t) * lc.f_max
        if cur and (len(cur) >= batch_size or tot + nf > 3e7):
            chunks.append(cur)
            cur, tot = [], 0.0
        cur.append(lc)
        tot += nf
    if cur:
        chunks.append(cur)
    for chunk in chunks:
        if pool is not None and (_prepared is None or pool.total_bytes() > 512 * 1024**2):
            pool.free_all_blocks()
        reuse = _prepared is not None
        prepared = [prepare_lc(lc, compiled=reuse) for lc in chunk]
        if reuse:
            _prepared.update((id(lc), p) for lc, (p, _) in zip(chunk, prepared))
        batch, info = make_batch(chunk, device, prepared=prepared, pairs=pairs, inference=reuse)
        prob, pper, cls, dmu, dls, agree = _ensemble_outputs(models, batch)
        del batch
        all_modes, problems = [], []
        for i in range(len(chunk)):
            T = prepared[i][0].t_span
            order = np.argsort(-prob[i, :K_MAX])
            order = order[info["mask"][i, order]]
            modes = []
            for j in order[:n_modes]:
                if prob[i, j] < min_prob and modes:
                    break
                f_c = float(info["freqs"][i, j])
                modes.append({"f_cand": f_c, "prob": float(prob[i, j]),
                              "src": int(info["src"][i, j]), "f_nn": float(f_c + dmu[i, j] / T),
                              "sigma_nn": float(np.exp(dls[i, j]) / T)})
                problems.append((i, len(modes) - 1))
            all_modes.append(modes)
        if do_refine and problems:
            if refine_backend == "gpu":
                r = refine_batch([prepared[i][0] for i, _ in problems],
                                 np.array([all_modes[i][k]["f_nn"] for i, k in problems]),
                                 uncert=np.array([k == 0 and n_boot > 0 for _, k in problems]),
                                 n_boot=n_boot, device=device,
                                 fallback_sigma=np.array([all_modes[i][k]["sigma_nn"]
                                                          for i, k in problems]))
            else:
                r = {k: np.full(len(problems), np.nan) for k in
                     ("f", "sigma_fisher", "sigma_boot", "sigma_jack", "n_harm", "chi2_red")}
                for q, (i, k) in enumerate(problems):
                    p, m = prepared[i][0], all_modes[i][k]
                    f_hat, sig, h, chi2r = refine(p, m["f_nn"])
                    if abs(f_hat - m["f_nn"]) * p.t_span > 0.6:  # wandered: keep the NN value
                        f_hat, sig = m["f_nn"], m["sigma_nn"]
                    r["f"][q], r["sigma_fisher"][q], r["n_harm"][q], r["chi2_red"][q] = (
                        f_hat, sig, h, chi2r)
                    if k == 0 and n_boot:
                        r["sigma_boot"][q] = sigma_bootstrap(p, f_hat, sig, h, n_boot)
                        r["sigma_jack"][q] = sigma_jackknife(p, f_hat, sig, h, 4)
            for q, (i, k) in enumerate(problems):
                _apply_refinement(all_modes[i][k], r, q, float(cls[i, QP_IDS].sum()))
        else:
            for modes in all_modes:
                for m in modes:
                    m.update(f=m["f_nn"], sigma_f=m["sigma_nn"])
        for i, modes in enumerate(all_modes):
            T = prepared[i][0].t_span
            for m in modes:
                m["period"] = 1.0 / m["f"]
                m["period_err"] = m["sigma_f"] / m["f"] ** 2
            pp = float(pper[i])
            top = np.argsort(-cls[i])[:3]
            results.append({
                "member_agreement": float(agree[i]),
                "p_periodic": pp,
                "log10_bayes_factor": float(np.log10(pp / max(1 - pp, 1e-9))
                                            - np.log10(TRAIN_PRIOR_PERIODIC / (1 - TRAIN_PRIOR_PERIODIC))),
                "p_none": float(prob[i, K_MAX]),
                # P that the period is among the candidates: the recommended detection statistic
                # (p_periodic also counts periodic variables whose period cannot be found)
                "p_detected": float(1.0 - prob[i, K_MAX]),
                "modes": modes,
                "best_period": modes[0]["period"] if modes else np.nan,
                "best_period_err": modes[0]["period_err"] if modes else np.nan,
                "best_prob": modes[0]["prob"] if modes else 0.0,
                "class_top": [(CLASSES[k], float(cls[i, k])) for k in top],
                "class_prob": dict(zip(CLASSES, map(float, cls[i]))),
                "t_span": T,
                "freqs": info["freqs"][i][info["mask"][i]],
                "cand_prob": prob[i, :K_MAX][info["mask"][i]],
                "base0_period": 1.0 / float(info["freqs"][i, 0]) if info["mask"][i, 0] else np.nan,
            })
    return results


def posterior_density(res, f_grid):
    """Render the mode mixture as a density on ``f_grid`` (the 'neural periodogram')."""
    dens = np.zeros_like(f_grid)
    df = np.median(np.diff(f_grid))
    for m in res["modes"]:
        s = max(m["sigma_f"], df)
        dens += m["prob"] * np.exp(-0.5 * ((f_grid - m["f"]) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    return dens
