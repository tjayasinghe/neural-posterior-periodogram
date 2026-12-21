"""Stage 1 on the CPU: numba ports of the three CUDA kernels in ``spectral.py``.

Same channels, same uint32 fixed-point phases and the same algebra, in float64. Instead of a
sincos per (point, frequency) the trig sums use the phase recurrence

    e^{2 pi i (a + (k+1) b) / 2^32} = e^{2 pi i (a + k b) / 2^32} * e^{2 pi i b / 2^32},

resynchronised from the exact fixed-point phase every ``RESYNC`` frequencies, so the drift stays
at the float64 rounding level. The loop over points is innermost so the 13 harmonic sums
vectorise. Work is split into blocks of ``BLK`` frequencies run in parallel.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

NB = 3
BLK = 512
RESYNC = 64
D3 = 7
TOPK_M = 8
_TWO_PI_2_32 = 2.0 * math.pi / 4294967296.0
_MASK32 = np.uint64(0xFFFFFFFF)
_SHIFT_AOV = np.uint64(27)  # 32 phase bins: the top 5 bits
# reassociation lets LLVM vectorise the reductions; no nnan/ninf, the guards below test NaN
_FAST = {"reassoc", "contract", "arcp", "nsz"}


@njit(cache=True, inline="always")
def _solve2(a, b, c, y1, y2):
    """[a b; b c]^{-1} quadratic form with [y1 y2] (0 if singular)."""
    det = a * c - b * b
    if not (det > 1e-20 * (a * c + 1e-30)):
        return 0.0
    return (c * y1 * y1 - 2.0 * b * y1 * y2 + a * y2 * y2) / det


@njit(cache=True)
def _q3(Wr, Wi, Yr, Yi, A, L, r, z):
    """Delta chi^2 of the 3-harmonic fit with a floating mean (ridged Cholesky)."""
    A[0, 0] = Wr[0]
    r[0] = 0.0
    for j in range(1, 4):
        A[0, 2 * j - 1] = Wr[j]
        A[0, 2 * j] = Wi[j]
        A[2 * j - 1, 0] = Wr[j]
        A[2 * j, 0] = Wi[j]
        r[2 * j - 1] = Yr[j]
        r[2 * j] = Yi[j]
        for l in range(1, 4):
            dm = j - l
            rdm = Wr[-dm] if dm < 0 else Wr[dm]
            idm = -Wi[-dm] if dm < 0 else Wi[dm]
            rsp = Wr[j + l]
            isp = Wi[j + l]
            A[2 * j - 1, 2 * l - 1] = 0.5 * (rdm + rsp)
            A[2 * j, 2 * l] = 0.5 * (rdm - rsp)
            A[2 * j - 1, 2 * l] = 0.5 * (isp - idm)
            A[2 * l, 2 * j - 1] = 0.5 * (isp - idm)
    for i in range(D3):
        for j in range(i + 1):
            s = A[i, j]
            for m in range(j):
                s -= L[i, m] * L[j, m]
            if i == j:
                s += 1e-5 * A[i, i] + 1e-12
                if not (s > 0.0):
                    return 0.0
                L[i, i] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    q = 0.0
    for i in range(D3):
        s = r[i]
        for m in range(i):
            s -= L[i, m] * z[m]
        z[i] = s / L[i, i]
        q += z[i] * z[i]
    return q


@njit(parallel=True, fastmath=_FAST, cache=True)
def _spectral(pa, pb, y, w, pt_off, band_off, nf, out_off, chi2_0, it_lc, it_k0, out):
    for it in prange(it_lc.size):
        lc = it_lc[it]
        k0 = it_k0[it]
        nk = min(BLK, nf[lc] - k0)
        base = pt_off[lc]
        CC = np.zeros(BLK)
        SS = np.zeros(BLK)
        CS = np.zeros(BLK)
        YC = np.zeros(BLK)
        YS = np.zeros(BLK)
        PB1 = np.zeros(BLK)
        PB3 = np.zeros(BLK)
        WRE = np.zeros(BLK)
        WIM = np.zeros(BLK)
        WTOT = np.zeros(BLK)
        Wr = np.zeros(2 * 3 + 1)
        Wi = np.zeros(2 * 3 + 1)
        Yr = np.zeros(4)
        Yi = np.zeros(4)
        A = np.zeros((D3, D3))
        L = np.zeros((D3, D3))
        r = np.zeros(D3)
        z = np.zeros(D3)
        for b in range(NB):
            s0 = band_off[lc * (NB + 1) + b]
            nb = band_off[lc * (NB + 1) + b + 1] - s0
            if nb <= 0:
                continue
            g0 = base + s0
            zr = np.empty(nb)
            zi = np.empty(nb)
            sr = np.empty(nb)
            si = np.empty(nb)
            ww = np.empty(nb)
            wy = np.empty(nb)
            W0 = 0.0
            for i in range(nb):
                ang = _TWO_PI_2_32 * pb[g0 + i]
                sr[i] = math.cos(ang)
                si[i] = math.sin(ang)
                ww[i] = w[g0 + i]
                wy[i] = ww[i] * y[g0 + i]
                W0 += ww[i]
            if not (W0 > 0.0):
                continue
            for kk in range(nk):
                if kk % RESYNC == 0:
                    ku = np.uint64(k0 + kk)
                    for i in range(nb):
                        ph = (np.uint64(pa[g0 + i]) + ku * np.uint64(pb[g0 + i])) & _MASK32
                        ang = _TWO_PI_2_32 * ph
                        zr[i] = math.cos(ang)
                        zi[i] = math.sin(ang)
                w1r = w1i = w2r = w2i = w3r = w3i = 0.0
                w4r = w4i = w5r = w5i = w6r = w6i = 0.0
                y1r = y1i = y2r = y2i = y3r = y3i = 0.0
                for i in range(nb):
                    c1 = zr[i]
                    s1 = zi[i]
                    c2 = c1 * c1 - s1 * s1
                    s2 = 2.0 * c1 * s1
                    c3 = c2 * c1 - s2 * s1
                    s3 = c2 * s1 + s2 * c1
                    c4 = c2 * c2 - s2 * s2
                    s4 = 2.0 * c2 * s2
                    c5 = c4 * c1 - s4 * s1
                    s5 = c4 * s1 + s4 * c1
                    c6 = c3 * c3 - s3 * s3
                    s6 = 2.0 * c3 * s3
                    q = ww[i]
                    v = wy[i]
                    w1r += q * c1
                    w1i += q * s1
                    w2r += q * c2
                    w2i += q * s2
                    w3r += q * c3
                    w3i += q * s3
                    w4r += q * c4
                    w4i += q * s4
                    w5r += q * c5
                    w5i += q * s5
                    w6r += q * c6
                    w6i += q * s6
                    y1r += v * c1
                    y1i += v * s1
                    y2r += v * c2
                    y2i += v * s2
                    y3r += v * c3
                    y3i += v * s3
                    zr[i] = c1 * sr[i] - s1 * si[i]
                    zi[i] = c1 * si[i] + s1 * sr[i]
                WRE[kk] += w1r
                WIM[kk] += w1i
                WTOT[kk] += W0
                # 1-harmonic pieces with the band mean profiled out (Schur complement)
                cc = 0.5 * (W0 + w2r) - w1r * w1r / W0
                ss = 0.5 * (W0 - w2r) - w1i * w1i / W0
                cs = 0.5 * w2i - w1r * w1i / W0
                if nb >= 3:
                    CC[kk] += cc
                    SS[kk] += ss
                    CS[kk] += cs
                    YC[kk] += y1r
                    YS[kk] += y1i
                    PB1[kk] += _solve2(cc, cs, ss, y1r, y1i)
                if nb >= D3 + 2:
                    Wr[0] = W0
                    Wi[0] = 0.0
                    Wr[1] = w1r
                    Wi[1] = w1i
                    Wr[2] = w2r
                    Wi[2] = w2i
                    Wr[3] = w3r
                    Wi[3] = w3i
                    Wr[4] = w4r
                    Wi[4] = w4i
                    Wr[5] = w5r
                    Wi[5] = w5i
                    Wr[6] = w6r
                    Wi[6] = w6i
                    Yr[1] = y1r
                    Yi[1] = y1i
                    Yr[2] = y2r
                    Yi[2] = y2i
                    Yr[3] = y3r
                    Yi[3] = y3i
                    PB3[kk] += _q3(Wr, Wi, Yr, Yi, A, L, r, z)
        c0 = chi2_0[lc]
        for kk in range(nk):
            o = out_off[lc] + k0 + kk
            p_off = _solve2(CC[kk], CS[kk], SS[kk], YC[kk], YS[kk])
            out[o, 0] = min(max(p_off / c0, 0.0), 1.0)
            out[o, 1] = min(max(PB1[kk] / c0, 0.0), 1.0)
            out[o, 2] = min(max(PB3[kk] / c0, 0.0), 1.0)
            if WTOT[kk] > 0.0:
                out[o, 4] = math.sqrt(WRE[kk] * WRE[kk] + WIM[kk] * WIM[kk]) / WTOT[kk]
            else:
                out[o, 4] = 0.0


@njit(parallel=True, cache=True)
def _aov(pa, pb, y, w, pt_off, band_off, nf, out_off, chi2_0, it_lc, it_k0, out):
    """32-bin phase-binned ANOVA F statistic pooled over bands (channel 3). Four interleaved
    copies of the bin sums break the store-to-load chains of consecutive points in one bin."""
    for it in prange(it_lc.size):
        lc = it_lc[it]
        k0 = it_k0[it]
        nk = min(BLK, nf[lc] - k0)
        base = pt_off[lc]
        DCHI = np.zeros(BLK)
        DNUM = np.zeros(BLK)
        DDEN = np.zeros(BLK)
        sw = np.zeros((4, 32))
        swy = np.zeros((4, 32))
        for b in range(NB):
            s0 = band_off[lc * (NB + 1) + b]
            nb = band_off[lc * (NB + 1) + b + 1] - s0
            if nb <= 0:
                continue
            g0 = base + s0
            ph = np.empty(nb, np.uint64)
            st = np.empty(nb, np.uint64)
            ww = np.empty(nb)
            wy = np.empty(nb)
            ku = np.uint64(k0)
            for i in range(nb):
                st[i] = np.uint64(pb[g0 + i])
                ph[i] = (np.uint64(pa[g0 + i]) + ku * st[i]) & _MASK32
                ww[i] = w[g0 + i]
                wy[i] = ww[i] * y[g0 + i]
            for kk in range(nk):
                sw[:, :] = 0.0
                swy[:, :] = 0.0
                for i in range(nb):
                    j = ph[i] >> _SHIFT_AOV
                    c = i & 3
                    sw[c, j] += ww[i]
                    swy[c, j] += wy[i]
                    ph[i] = (ph[i] + st[i]) & _MASK32
                m = 0
                d = 0.0
                for j in range(32):
                    q = sw[0, j] + sw[1, j] + sw[2, j] + sw[3, j]
                    if q > 0.0:
                        s = swy[0, j] + swy[1, j] + swy[2, j] + swy[3, j]
                        d += s * s / q
                        m += 1
                DCHI[kk] += d
                DNUM[kk] += max(m - 1, 0)
                DDEN[kk] += max(nb - m, 0)
        c0 = chi2_0[lc]
        for kk in range(nk):
            num = DCHI[kk] / max(DNUM[kk], 1.0)
            den = max(c0 - DCHI[kk], 1e-3 * c0) / max(DDEN[kk], 1.0)
            out[out_off[lc] + k0 + kk, 3] = num / den


@njit(parallel=True, cache=True)
def _topk(out, off, lo_win, top_idx, top_val, stats):
    n_lc = off.size - 1
    for job in prange(n_lc * 5):
        lc = job // 5
        ch = job % 5
        a = off[lc]
        n = off[lc + 1] - a
        tv = np.full(TOPK_M, -1.0)
        ti = np.full(TOPK_M, -1, np.int64)
        s = 0.0
        s2 = 0.0
        mx = -1.0
        start = max(lo_win[lc], 1) if ch == 4 else 1
        for k in range(n):
            v = out[a + k, ch]
            s += v
            s2 += v * v
            mx = max(mx, v)
            if k >= start and k < n - 1:
                if v > out[a + k - 1, ch] and v >= out[a + k + 1, ch] and v > tv[TOPK_M - 1]:
                    pos = TOPK_M - 1
                    while pos > 0 and tv[pos - 1] < v:
                        tv[pos] = tv[pos - 1]
                        ti[pos] = ti[pos - 1]
                        pos -= 1
                    tv[pos] = v
                    ti[pos] = k
        for m in range(TOPK_M):
            top_val[lc, ch, m] = tv[m]
            top_idx[lc, ch, m] = ti[m]
        mean = s / max(n, 1)
        stats[lc, ch, 0] = mean
        stats[lc, ch, 1] = math.sqrt(max(s2 / max(n, 1) - mean * mean, 0.0))
        stats[lc, ch, 2] = mx


def channels(pa, pb, y, w, pt_off, band_off, nf, out_off, chi2_0):
    """All five channels for a batch (the same flat layout as the CUDA kernels)."""
    nf = np.asarray(nf, np.int64)
    it_lc = np.repeat(np.arange(nf.size), (nf + BLK - 1) // BLK)
    it_k0 = np.concatenate([np.arange(0, n, BLK) for n in nf]).astype(np.int64)
    out = np.zeros((int(out_off[-1]), 5), np.float32)
    args = (pa, pb, y, w, np.asarray(pt_off, np.int64), np.asarray(band_off, np.int64), nf,
            np.asarray(out_off, np.int64), np.asarray(chi2_0, np.float64), it_lc, it_k0, out)
    _spectral(*args)
    _aov(*args)
    return out


def topk(out, out_off, lo_win):
    n = out_off.size - 1
    idx = np.empty((n, 5, TOPK_M), np.int32)
    val = np.empty((n, 5, TOPK_M), np.float32)
    stats = np.empty((n, 5, 3), np.float32)
    _topk(out, np.asarray(out_off, np.int64), np.asarray(lo_win, np.int64), idx, val, stats)
    return idx, val, stats
