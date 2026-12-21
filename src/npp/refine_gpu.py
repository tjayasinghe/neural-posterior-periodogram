"""Stage 4 on the GPU: batched exact refinement of period modes and their uncertainties.

A GPU port of ``infer.refine`` / ``sigma_bootstrap`` / ``sigma_jackknife`` that processes many
(light curve, mode) problems at once in float64. For every trial frequency the per-band
H-harmonic least-squares fit is assembled from the weighted trig sums

    W_k = sum_i w_i e^{i k w t_i}  (k <= 2H),   Y_k = sum_i w_i y_i e^{i k w t_i}  (k <= H),

computed with batched real GEMMs over [cos k w t, sin k w t], then solved by batched Cholesky.
Each batch is assembled at its largest H and masked down per problem, and bootstrap / jackknife
resamples are extra weight vectors over the same points, so resamples x trial frequencies x
bands x problems run as one batch. Results match the CPU reference to ~1e-9 sigma.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

MAX_BANDS = 3
H_CHOICES = (1, 2, 3, 4, 6, 8, 12, 16)
_DT = torch.float64
_CHUNK = 2.5e7  # elements per assembled normal-matrix chunk
_JSTEPS = torch.arange(-8, 9)  # curvature step sizes h0 * 3**j, all evaluated in one call


@lru_cache(maxsize=None)
def _assembly(P: int, device: str):
    """Index/coefficient tables so that A[a,b] = sum_t cre_t ReW[k_t] + cim_t ImW[k_t] for the
    basis [1, cos 1x, sin 1x, ..., cos Hx, sin Hx] (P = 2H + 1)."""
    k1 = np.zeros((P, P), np.int64)
    k2 = np.zeros((P, P), np.int64)
    re1, re2, im1, im2 = (np.zeros((P, P)) for _ in range(4))

    def kind(a):  # (harmonic, 0=const / 1=cos / 2=sin)
        return (0, 0) if a == 0 else ((a + 1) // 2, 1 if a % 2 == 1 else 2)

    for a in range(P):
        for b in range(P):
            (j, ka), (l, kb) = kind(a), kind(b)
            if ka == 0 and kb == 0:
                k1[a, b], re1[a, b] = 0, 1.0
            elif ka == 0 or kb == 0:  # 1 x cos m / sin m
                m, kk = (l, kb) if ka == 0 else (j, ka)
                k1[a, b] = m
                if kk == 1:
                    re1[a, b] = 1.0
                else:
                    im1[a, b] = 1.0
            else:
                d, s = abs(j - l), j + l
                sg = np.sign(j - l)
                k1[a, b], k2[a, b] = d, s
                if ka == 1 and kb == 1:  # cos j cos l
                    re1[a, b], re2[a, b] = 0.5, 0.5
                elif ka == 2 and kb == 2:  # sin j sin l
                    re1[a, b], re2[a, b] = 0.5, -0.5
                elif ka == 1 and kb == 2:  # cos j sin l = (sin(j+l) - sin(j-l)) / 2
                    im2[a, b], im1[a, b] = 0.5, -0.5 * sg
                else:  # sin j cos l = (sin(j+l) + sin(j-l)) / 2
                    im2[a, b], im1[a, b] = 0.5, 0.5 * sg
    rk = np.zeros(P, np.int64)
    rim = np.zeros(P, bool)
    for a in range(P):
        j, ka = kind(a)
        rk[a], rim[a] = j, ka == 2

    def t(x, dt=_DT):
        return torch.as_tensor(x, device=device, dtype=dt)

    return (t(k1, torch.long), t(k2, torch.long), t(re1), t(re2), t(im1), t(im2),
            t(rk, torch.long), t(rim, torch.bool))


class Problems:
    """Padded float64 tensors for a set of (light curve, mode) refinement problems."""

    fused_order = None

    def __init__(self, preps, device="cuda", fast=False):
        self.device = device
        self.fast = fast
        n = len(preps)
        N = max(p.t.size for p in preps)
        t = np.zeros((n, N))
        y = np.zeros((n, N))
        w = np.zeros((n, N))
        band = np.zeros((n, N), np.int64)
        blk = np.zeros((n, N), np.int64)
        seg = np.zeros((n, N), np.int64)
        nb = np.zeros((n, MAX_BANDS), np.int64)
        for i, p in enumerate(preps):
            m = p.t.size
            t[i, :m], y[i, :m], w[i, :m], band[i, :m] = p.t, p.y, p.w, p.band
            nb[i] = np.diff(p.band_off)
            order = np.argsort(p.t)
            blk[i, order] = np.concatenate([[0], np.cumsum(np.diff(p.t[order]) > 0.3)])
            seg[i, order] = np.arange(m) * 4 // m

        def d(x, dt=_DT):
            return torch.as_tensor(x, device=device, dtype=dt)

        self.t, self.y, self.w = d(t), d(y), d(w)
        self.band = d(band, torch.long)
        self.blk = d(blk, torch.long)
        self.seg = d(seg, torch.long)
        self.nb = d(nb, torch.long)
        self.npts = d(np.array([p.t.size for p in preps]), torch.long)
        self.T = d(np.array([p.t_span for p in preps]))
        self.onehot = (torch.nn.functional.one_hot(self.band, MAX_BANDS).to(_DT)
                       * (self.w > 0)[..., None])

    def sub(self, idx):
        s = Problems.__new__(Problems)
        s.device = self.device
        s.fast = self.fast
        s.fused_order = self.fused_order
        for k in ("t", "y", "w", "band", "blk", "seg", "nb", "npts", "T", "onehot"):
            setattr(s, k, getattr(self, k)[idx])
        return s


def _bmm(a, b):
    """torch.bmm with a fallback: under GPU memory pressure (a card shared with training runs)
    cuBLAS's strided-batched GEMM intermittently fails with CUBLAS_STATUS_INVALID_VALUE;
    release cached blocks and retry, then fall back to one GEMM per batch element."""
    try:
        return torch.bmm(a, b)
    except RuntimeError:
        torch.cuda.empty_cache()
        try:
            return torch.bmm(a, b)
        except RuntimeError:
            return torch.stack([a[i] @ b[i] for i in range(a.shape[0])])


def _sums(pr, freqs, K, Kh, wmult=None):
    """Trig sums per (problem, resample, freq, band). freqs (n, F); wmult (n, R, N) or None.
    Returns ReW, ImW (n,R,F,B,K+1), ReY, ImY (n,R,F,B,Kh+1), Swy2 (n,R,B)."""
    n, F = freqs.shape
    wb = pr.w[:, None, :, None] * pr.onehot[:, None]  # (n,1,N,B)
    if wmult is not None:
        wb = wb * wmult[..., None]  # (n,R,N,B)
    R = wb.shape[1]
    N = pr.t.shape[1]
    wyb = wb * pr.y[:, None, :, None]
    swy2 = (wyb * pr.y[:, None, :, None]).sum(2)  # (n,R,B)
    # contiguous operands: broadcast products with size-1 dims can carry strides that cuBLAS's
    # strided-batched GEMM rejects (CUBLAS_STATUS_INVALID_VALUE)
    ph = 2 * math.pi * torch.frac(freqs.contiguous()[:, :, None] * pr.t[:, None, :]).contiguous()
    c1, s1 = torch.cos(ph), torch.sin(ph)
    Wm = wb.permute(0, 2, 1, 3).reshape(n, N, R * MAX_BANDS).contiguous()
    Ym = wyb.permute(0, 2, 1, 3).reshape(n, N, R * MAX_BANDS).contiguous()
    shape = (n, F, R, MAX_BANDS)
    reW = [Wm.sum(1)[:, None].expand(n, F, -1).reshape(shape)]
    imW = [torch.zeros(shape, device=pr.device, dtype=_DT)]
    reY = [Ym.sum(1)[:, None].expand(n, F, -1).reshape(shape)]
    imY = [torch.zeros(shape, device=pr.device, dtype=_DT)]
    ck, sk = c1, s1
    for k in range(1, K + 1):
        reW.append(_bmm(ck, Wm).reshape(shape))
        imW.append(_bmm(sk, Wm).reshape(shape))
        if k <= Kh:
            reY.append(_bmm(ck, Ym).reshape(shape))
            imY.append(_bmm(sk, Ym).reshape(shape))
        if k < K:
            ck, sk = (ck * c1 - sk * s1).contiguous(), (sk * c1 + ck * s1).contiguous()

    def st(L):  # -> (n,R,F,B,k)
        return torch.stack(L, -1).permute(0, 2, 1, 3, 4)

    return st(reW), st(imW), st(reY), st(imY), swy2


def _chi2_from_sums(pr, sums, Hp, Hmax, wmult=None):
    """chi^2 (n,R,F) and n_params (n,) from precomputed sums. ``Hp`` (n,) is each problem's
    number of harmonics; the normal matrices are assembled at Hmax and masked down per problem
    and band (masked parameters become identity rows with zero right-hand side)."""
    reW, imW, reY, imY, swy2 = sums
    P = 2 * Hmax + 1
    n, R, F, B, _ = reW.shape
    hb = torch.clamp(torch.minimum(Hp[:, None].expand(n, B), (pr.nb - 2) // 4), min=0)  # (n,B)
    present = pr.nb > 0
    if wmult is not None:  # like the CPU refine: skip a band left with < 3 weighted points
        cnt = (pr.onehot[:, None] * (wmult[..., None] > 0)).sum(2)
        active = (cnt >= 3) & present[:, None]  # (n,R,B)
    else:
        active = present[:, None].expand(n, R, B)
    if pr.fast and reW.is_cuda:
        from .normal_cuda import quadratic
        q = quadratic(sums, hb, Hmax)
        chi = ((swy2[:, :, None, :] - q) * active[:, :, None, :]).sum(-1)
        return chi, ((2 * hb + 1) * present).sum(1)
    k1, k2, re1, re2, im1, im2, rk, rim = _assembly(P, str(pr.device))
    valid = torch.arange(P, device=pr.device)[None, None, :] <= 2 * hb[..., None]  # (n,B,P)
    vflat = valid[:, None, None].expand(n, R, F, B, P).reshape(-1, P).to(_DT)
    M = n * R * F * B
    rw, iw = reW.reshape(M, -1), imW.reshape(M, -1)
    ry, iy = reY.reshape(M, -1), imY.reshape(M, -1)
    q = torch.empty(M, device=pr.device, dtype=_DT)
    step = max(1, int(_CHUNK // (P * P)))
    eye = torch.eye(P, device=pr.device, dtype=_DT)
    for a in range(0, M, step):
        b = min(M, a + step)
        A = re1 * rw[a:b, k1] + re2 * rw[a:b, k2] + im1 * iw[a:b, k1] + im2 * iw[a:b, k2]
        r = torch.where(rim, iy[a:b, rk], ry[a:b, rk])
        v = vflat[a:b]
        A = A * (v[:, :, None] * v[:, None, :])
        tr = torch.diagonal(A, dim1=1, dim2=2).sum(1)  # trace over the live parameters only
        A = A + torch.diag_embed(1 - v) + eye * (1e-9 * tr + 1e-30)[:, None, None]
        r = r * v
        L, info = torch.linalg.cholesky_ex(A)
        z = torch.linalg.solve_triangular(L, r[:, :, None], upper=False)[..., 0]
        qq = (z * z).sum(1)
        q[a:b] = torch.where(info == 0, qq, torch.zeros_like(qq))
    q = q.reshape(n, R, F, B)
    chi = ((swy2[:, :, None, :] - q) * active[:, :, None, :]).sum(-1)  # (n,R,F)
    npar = ((2 * hb + 1) * present).sum(1)
    return chi, npar


def chi2_curve(pr, freqs, Hp, wmult=None):
    """chi^2 on per-problem frequency grids freqs (n, F) with per-problem harmonics Hp (n,)."""
    if pr.fused_order:
        from .moments_cuda import sums as fused_sums
        data = fused_sums(pr, freqs, pr.fused_order, wmult)
        return _chi2_from_sums(pr, data, Hp, pr.fused_order, wmult)
    Hmax = int(Hp.max())
    sums = _sums(pr, freqs, 2 * Hmax, Hmax, wmult)
    return _chi2_from_sums(pr, sums, Hp, Hmax, wmult)


def choose_harmonics(pr, f, fused=False):
    """BIC choice of H per problem at frequency f (n,), mirroring infer.choose_harmonics."""
    if fused:
        from .moments_cuda import bic_terms
        C, Kp, OK = bic_terms(pr, f, H_CHOICES)
        return _bic_order(pr, C, Kp.to(_DT), OK)
    Hmax = max(H_CHOICES)
    sums = _sums(pr, f[:, None], 2 * Hmax, Hmax)
    res_c, res_k, ok = [], [], []
    for h in H_CHOICES:
        c, k = _chi2_from_sums(pr, sums, torch.full_like(pr.npts, h), Hmax)
        res_c.append(c[:, 0, 0])
        res_k.append(k.to(_DT))
        ok.append(~(((2 * h + 1) * MAX_BANDS > pr.npts // 2) & (h > 1)))
    C, Kp = torch.stack(res_c, 1), torch.stack(res_k, 1)
    OK = torch.cumprod(torch.stack(ok, 1).long(), 1).bool()  # the CPU loop stops at the 1st bad H
    return _bic_order(pr, C, Kp, OK)


def _bic_order(pr, C, Kp, OK):
    n = pr.npts.to(_DT)
    last = OK.long().sum(1) - 1
    c_max = C.gather(1, last[:, None])[:, 0]
    k_max = Kp.gather(1, last[:, None])[:, 0]
    s2 = torch.clamp(c_max / torch.clamp(n - k_max, min=1), min=1e-12)
    bic = C / s2[:, None] + Kp * torch.log(n)[:, None]
    bic = torch.where(OK, bic, torch.full_like(bic, float("inf")))
    return torch.as_tensor(H_CHOICES, device=pr.device)[bic.argmin(1)]


def _argmin_parabola(c, grid):
    """Per-row argmin of c (n,F) on grid (n,F) with a parabolic vertex correction."""
    k = c.argmin(1)
    F = c.shape[1]
    kk = k.clamp(1, F - 2)
    ym, y0, yp = (c.gather(1, (kk + d)[:, None])[:, 0] for d in (-1, 0, 1))
    den = ym - 2 * y0 + yp
    dk = torch.where(den > 0, 0.5 * (ym - yp) / den, torch.zeros_like(den))
    interior = (k > 0) & (k < F - 1)
    g0 = grid.gather(1, k[:, None])[:, 0]
    dg = grid[:, 1] - grid[:, 0]
    return torch.where(interior, g0 + dk * dg, g0)


def refine_problems(pr, f_c, Hp):
    """Locate the chi^2 minimum and its Fisher width (same algorithm as infer.refine)."""
    T = pr.T
    n = f_c.shape[0]
    dev = pr.device
    lin61 = torch.linspace(-0.6, 0.6, 61, device=dev, dtype=_DT)
    grid = f_c[:, None] + lin61[None] / T[:, None]
    c, npar = chi2_curve(pr, grid, Hp)
    fbest = grid.gather(1, c[:, 0].argmin(1)[:, None])[:, 0]
    step = 0.02 / T
    lin21 = torch.linspace(-1.5, 1.5, 21, device=dev, dtype=_DT)
    for _ in range(3):
        grid = fbest[:, None] + lin21[None] * step[:, None]
        c, _ = chi2_curve(pr, grid, Hp)
        fbest = grid.gather(1, c[:, 0].argmin(1)[:, None])[:, 0]
        step = step / 15.0
    # chi^2 at the minimum and at every candidate curvature step in one call, then replay the
    # CPU's adaptive step walk (x3 while d2 < 0.3, /3 while d2 > 30) on the stored values
    js = _JSTEPS.to(dev)
    J = js.numel()
    hs = (0.01 / T)[:, None] * (3.0 ** js.to(_DT))[None]  # (n,J)
    freqs = torch.cat([fbest[:, None], fbest[:, None] - hs, fbest[:, None] + hs], 1)
    cc = chi2_curve(pr, freqs, Hp)[0][:, 0]
    c0, cm, cp = cc[:, 0], cc[:, 1 : 1 + J], cc[:, 1 + J :]
    dof = torch.clamp(pr.npts.to(_DT) - npar.to(_DT) - 1, min=1)
    s2 = torch.clamp(c0 / dof, min=1e-12)
    d2 = (cm + cp - 2 * c0[:, None]) / s2[:, None]
    num = (cm - cp) / s2[:, None]
    center = J // 2 if pr.fused_order else int((js == 0).nonzero()[0, 0])
    j = torch.full((n,), center, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(12):
        dj = d2.gather(1, j[:, None])[:, 0]
        good = (~done) & (dj >= 0.3) & (dj <= 30)
        done = done | good
        j = torch.where(done, j, (j + torch.where(dj < 0.3, 1, -1)).clamp(0, J - 1))
    dsel = d2.gather(1, j[:, None])[:, 0]
    nsel = num.gather(1, j[:, None])[:, 0]
    hsel = hs.gather(1, j[:, None])[:, 0]
    curv = torch.where(done, dsel / hsel ** 2, torch.full_like(dsel, float("nan")))
    fbest = torch.where(done & (dsel > 0), fbest + 0.5 * hsel * nsel / dsel, fbest)
    sigma = torch.where(torch.isfinite(curv), torch.sqrt(2.0 / curv), 1.0 / T)
    return fbest, sigma, c0 / dof


def sigma_bootstrap(pr, f_hat, sigma0, Hp, n_boot=30, gen=None):
    """Bayesian block bootstrap over nights (Exp(1) weight per night)."""
    n, N = pr.t.shape
    nblk = int(pr.blk.max()) + 1
    e = torch.empty((n, n_boot, nblk), device=pr.device, dtype=_DT).exponential_(1.0, generator=gen)
    wm = e.gather(2, pr.blk[:, None, :].expand(n, n_boot, N))
    half = torch.maximum(6 * sigma0, 2e-4 / pr.T)
    grid = f_hat[:, None] + torch.linspace(-1, 1, 41, device=pr.device, dtype=_DT)[None] * half[:, None]
    c, _ = chi2_curve(pr, grid, Hp, wm)  # (n,R,F)
    g = grid[:, None].expand(n, n_boot, 41).reshape(n * n_boot, 41)
    fs = _argmin_parabola(c.reshape(n * n_boot, 41), g).reshape(n, n_boot)
    med = fs.median(1, keepdim=True).values
    mad = 1.4826 * (fs - med).abs().median(1).values
    return torch.maximum(torch.maximum(mad, 0.5 * fs.std(1)), torch.full_like(mad, 1e-12))


def sigma_jackknife(pr, f_hat, sigma0, Hp, n_seg=4):
    """Delete-one-segment jackknife over 4 contiguous equal-count time segments."""
    n, N = pr.t.shape
    wm = (pr.seg[:, None, :] != torch.arange(n_seg, device=pr.device)[None, :, None]).to(_DT)
    half = torch.maximum(8 * sigma0, 3e-4 / pr.T)
    grid = f_hat[:, None] + torch.linspace(-1, 1, 41, device=pr.device, dtype=_DT)[None] * half[:, None]
    c, _ = chi2_curve(pr, grid, Hp, wm)
    g = grid[:, None].expand(n, n_seg, 41).reshape(n * n_seg, 41)
    fs = _argmin_parabola(c.reshape(n * n_seg, 41), g).reshape(n, n_seg)
    return torch.sqrt((n_seg - 1) / n_seg * ((fs - fs.mean(1, keepdim=True)) ** 2).sum(1))


def _batches(sizes, limit, padded_limit):
    """Group similar lengths, bounding the size of the padded epoch axis."""
    order = np.argsort(sizes)
    start = 0
    for end, idx in enumerate(order):
        count = end + 1 - start
        if count > 1 and (count > limit or (padded_limit and sizes[idx] * count > padded_limit)):
            yield order[start:end]
            start = end
    if start < len(order):
        yield order[start:]


def refine_batch(preps, f_c, uncert=None, n_boot=30, seed=0, device="cuda", max_problems=128,
                 fallback_sigma=None, fast=False, max_padded_points=None, fused=False):
    """Refine many modes. preps: list of PreparedLC (one per problem), f_c: (n,) start freqs.
    ``uncert``: boolean (n,) -- which problems also get bootstrap + jackknife sigmas.
    ``fallback_sigma``: (n,) -- if given, a problem whose minimum wanders more than 0.6/T from
    f_c keeps f_c with this sigma (as infer.predict does), before the resampling sigmas.
    ``fast``: use the fused CUDA solver on GPU with CuPy installed.
    ``fused``: also fuse the Fourier sums and harmonic selection (v4.3).
    ``max_padded_points``: optional batch size times maximum curve length bound.
    Returns dict of numpy arrays: f, sigma_fisher, sigma_boot, sigma_jack, n_harm, chi2_red,
    wandered."""
    n = len(preps)
    out = {k: np.full(n, np.nan) for k in ("f", "sigma_fisher", "sigma_boot", "sigma_jack",
                                           "n_harm", "chi2_red")}
    out["wandered"] = np.zeros(n, bool)
    if n == 0:
        return out
    fbs = None if fallback_sigma is None else np.asarray(fallback_sigma, float)
    uncert = np.zeros(n, bool) if uncert is None else np.asarray(uncert, bool)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    for idx in _batches([p.t.size for p in preps], max_problems, max_padded_points):
        pr = Problems([preps[i] for i in idx], device, fast=fast)
        f0 = torch.as_tensor(np.asarray(f_c)[idx], device=device, dtype=_DT)
        use_fused = fused and fast and pr.t.is_cuda
        Hp_all = choose_harmonics(pr, f0, use_fused)
        if use_fused:
            orders = Hp_all.cpu().numpy()
        # buckets of similar H: the cost of a batch scales with its largest H
        for lo, hi in ((1, 4), (6, 8), (12, 16)):
            if use_fused:
                rows = np.flatnonzero((orders >= lo) & (orders <= hi))
                if not len(rows):
                    continue
                bi = idx[rows]
                bsel = torch.as_tensor(rows, device=device)
                bp, Hp = pr.sub(bsel), Hp_all[bsel]
                bp.fused_order = hi
            else:
                bsel = ((Hp_all >= lo) & (Hp_all <= hi)).nonzero()[:, 0]
                if bsel.numel() == 0:
                    continue
                bp, Hp, bi = pr.sub(bsel), Hp_all[bsel], idx[bsel.cpu().numpy()]
            fb, sig, chi2r = refine_problems(bp, f0[bsel], Hp)
            if fbs is not None:
                wand = (fb - f0[bsel]).abs() * bp.T > 0.6
                fb = torch.where(wand, f0[bsel], fb)
                sig = torch.where(wand, torch.as_tensor(fbs[bi], device=device, dtype=_DT), sig)
                out["wandered"][bi] = wand.cpu().numpy()
            out["f"][bi] = fb.cpu().numpy()
            out["sigma_fisher"][bi] = sig.cpu().numpy()
            out["chi2_red"][bi] = chi2r.cpu().numpy()
            out["n_harm"][bi] = Hp.cpu().numpy()
            u = torch.as_tensor(uncert[bi], device=device)
            if bool(u.any()):
                usel = u.nonzero()[:, 0]
                up = bp.sub(usel)
                gu = bi[usel.cpu().numpy()]
                if n_boot:
                    out["sigma_boot"][gu] = sigma_bootstrap(up, fb[usel], sig[usel], Hp[usel],
                                                            n_boot, gen).cpu().numpy()
                out["sigma_jack"][gu] = sigma_jackknife(up, fb[usel], sig[usel],
                                                        Hp[usel]).cpu().numpy()
    return out
