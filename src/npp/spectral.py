"""Stage 1: the exact spectral evidence engine (one fused CUDA kernel for a whole batch).

For every light curve of a batch and every trial frequency of its own uniform grid
``f_k = f0 + k * df`` it computes four channels in one pass over the points:

0. ``P_off``  shared-phase multiband Lomb-Scargle (per-band offsets profiled out,
              VanderPlas & Ivezic 2015 "offsets"/(1,0) model), Delta chi^2 / chi^2_0;
1. ``P_b1``   per-band 1-harmonic LS, Delta chi^2 summed over bands / chi^2_0;
2. ``P_b3``   per-band 3-harmonic LS (floating mean), summed over bands / chi^2_0;
3. ``W``      spectral window |sum_i w_i e^{i w t_i}| / sum_i w_i (all bands pooled).

All harmonic sums come from the weighted trig sums W_k = sum w e^{i k w t} (k <= 6) and
Y_k = sum w y e^{i k w t} (k <= 3) per band, assembled into the normal equations in
registers. Phases are formed in float64 and reduced mod 1 before the float32 sincos.

Without a CUDA device (or with ``backend="cpu"``) the same channels come from the numba ports
in ``spectral_cpu.py``; ``SpectralBatch.out`` is then a numpy array instead of a cupy one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cupy as cp
except ImportError:  # CPU-only install: stage 1 runs on the numba path
    cp = None

N_CHANNELS = 5
CHANNEL_NAMES = ("P_off", "P_b1", "P_b3", "AOV", "W")
POWER_CHANNELS = (0, 1, 2, 3)
WINDOW_CHANNEL = 4
MAX_BANDS = 3

_KERNEL_SRC = r"""
#define TILE 256
#define NB 3
#define H3 3
#define D3 7

__device__ __forceinline__ float solve2(float a, float b, float c, float y1, float y2) {
    // [a b; b c]^{-1} quadratic form with [y1 y2]
    float det = a * c - b * b;
    if (!(det > 1e-20f * (a * c + 1e-30f))) return 0.0f;
    return (c * y1 * y1 - 2.0f * b * y1 * y2 + a * y2 * y2) / det;
}

extern "C" __global__ void __launch_bounds__(256) spectral_channels(
    const unsigned int* __restrict__ pa, const unsigned int* __restrict__ pb,
    const float* __restrict__ y, const float* __restrict__ w,
    const long long* __restrict__ pt_off, const int* __restrict__ band_off,
    const double* __restrict__ f0, const double* __restrict__ df, const int* __restrict__ nf,
    const long long* __restrict__ out_off, const float* __restrict__ chi2_0,
    float* __restrict__ out)
{
    const int lc = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_freq = nf[lc];
    const bool active = k < n_freq;
    if (blockIdx.x * blockDim.x >= n_freq) return;  // whole block idle (uniform branch)
    const unsigned int ku = (unsigned int)k;
    const long long base = pt_off[lc];

    __shared__ unsigned int as[TILE];
    __shared__ unsigned int bs[TILE];
    __shared__ float ys[TILE];
    __shared__ float ws[TILE];

    float CC = 0.f, SS = 0.f, CS = 0.f, YC = 0.f, YS = 0.f;
    float p_b1 = 0.f, p_b3 = 0.f;
    float win_re = 0.f, win_im = 0.f, w_tot = 0.f;

    for (int b = 0; b < NB; ++b) {
        const int s0 = band_off[lc * (NB + 1) + b];
        const int s1 = band_off[lc * (NB + 1) + b + 1];
        const int nb = s1 - s0;
        if (nb <= 0) continue;  // uniform across the block
        float W0 = 0.f;
        float Wr[2 * H3 + 1], Wi[2 * H3 + 1], Yr[H3 + 1], Yi[H3 + 1];
        #pragma unroll
        for (int m = 0; m <= 2 * H3; ++m) { Wr[m] = 0.f; Wi[m] = 0.f; }
        #pragma unroll
        for (int m = 0; m <= H3; ++m) { Yr[m] = 0.f; Yi[m] = 0.f; }
        for (int tile = s0; tile < s1; tile += TILE) {
            const int n_here = min(TILE, s1 - tile);
            __syncthreads();
            if (threadIdx.x < n_here) {
                as[threadIdx.x] = pa[base + tile + threadIdx.x];
                bs[threadIdx.x] = pb[base + tile + threadIdx.x];
                ys[threadIdx.x] = y[base + tile + threadIdx.x];
                ws[threadIdx.x] = w[base + tile + threadIdx.x];
            }
            __syncthreads();
            if (active) {
                for (int i = 0; i < n_here; ++i) {
                    // exact fixed-point phase: frac(f0 t) + k frac(df t)  (mod 2^32)
                    const unsigned int ph = as[i] + ku * bs[i];
                    float s, c;
                    __sincosf(1.4629180792671596e-09f * (float)ph, &s, &c);
                    const float wi = ws[i], wy = wi * ys[i];
                    W0 += wi;
                    float zr = c, zi = s, pr = c, pi = s;
                    #pragma unroll
                    for (int m = 1; m <= 2 * H3; ++m) {
                        Wr[m] += wi * pr; Wi[m] += wi * pi;
                        if (m <= H3) { Yr[m] += wy * pr; Yi[m] += wy * pi; }
                        const float nr = pr * zr - pi * zi;
                        pi = pr * zi + pi * zr; pr = nr;
                    }
                }
            }
        }
        if (!active || W0 <= 0.f) continue;
        Wr[0] = W0; Wi[0] = 0.f;
        win_re += Wr[1]; win_im += Wi[1]; w_tot += W0;
        // 1-harmonic pieces with the band mean profiled out (Schur complement)
        const float cc = 0.5f * (W0 + Wr[2]) - Wr[1] * Wr[1] / W0;
        const float ss = 0.5f * (W0 - Wr[2]) - Wi[1] * Wi[1] / W0;
        const float cs = 0.5f * Wi[2] - Wr[1] * Wi[1] / W0;
        if (nb >= 3) {
            CC += cc; SS += ss; CS += cs; YC += Yr[1]; YS += Yi[1];
            p_b1 += solve2(cc, cs, ss, Yr[1], Yi[1]);
        }
        if (nb >= D3 + 2) {
            // normal matrix for [1, cos1, sin1, cos2, sin2, cos3, sin3]
            float A[D3][D3];
            float r[D3];
            A[0][0] = W0; r[0] = 0.f;
            #pragma unroll
            for (int j = 1; j <= H3; ++j) {
                A[0][2 * j - 1] = Wr[j]; A[0][2 * j] = Wi[j];
                A[2 * j - 1][0] = Wr[j]; A[2 * j][0] = Wi[j];
                r[2 * j - 1] = Yr[j]; r[2 * j] = Yi[j];
                #pragma unroll
                for (int l = 1; l <= H3; ++l) {
                    const int dm = j - l;
                    const float rdm = Wr[dm < 0 ? -dm : dm];
                    const float idm = dm < 0 ? -Wi[-dm] : Wi[dm];
                    const float rsp = Wr[j + l], isp = Wi[j + l];
                    A[2 * j - 1][2 * l - 1] = 0.5f * (rdm + rsp);   // cos j cos l
                    A[2 * j][2 * l] = 0.5f * (rdm - rsp);           // sin j sin l
                    A[2 * j - 1][2 * l] = 0.5f * (isp - idm);       // cos j sin l
                    A[2 * l][2 * j - 1] = 0.5f * (isp - idm);
                }
            }
            // Cholesky with a small relative ridge
            float L[D3][D3];
            bool ok = true;
            #pragma unroll
            for (int i = 0; i < D3; ++i) {
                #pragma unroll
                for (int j = 0; j <= i; ++j) {
                    float s = A[i][j];
                    #pragma unroll
                    for (int m = 0; m < j; ++m) s -= L[i][m] * L[j][m];
                    if (i == j) {
                        s += 1e-5f * A[i][i] + 1e-12f;
                        if (!(s > 0.f)) { ok = false; s = 1.f; }
                        L[i][i] = sqrtf(s);
                    } else {
                        L[i][j] = s / L[j][j];
                    }
                }
            }
            if (ok) {
                float z[D3];
                float q = 0.f;
                #pragma unroll
                for (int i = 0; i < D3; ++i) {
                    float s = r[i];
                    #pragma unroll
                    for (int m = 0; m < i; ++m) s -= L[i][m] * z[m];
                    z[i] = s / L[i][i];
                    q += z[i] * z[i];
                }
                p_b3 += q;
            }
        }
    }
    if (!active) return;
    const float c0 = chi2_0[lc];
    const float p_off = solve2(CC, CS, SS, YC, YS);
    const long long o = (out_off[lc] + k) * 5;
    out[o + 0] = fminf(fmaxf(p_off / c0, 0.f), 1.f);
    out[o + 1] = fminf(fmaxf(p_b1 / c0, 0.f), 1.f);
    out[o + 2] = fminf(fmaxf(p_b3 / c0, 0.f), 1.f);
    out[o + 4] = w_tot > 0.f ? sqrtf(win_re * win_re + win_im * win_im) / w_tot : 0.f;
}
"""

_AOV_SRC = r"""
#define NBIN 32
#define NTH 128
#define NB 3
// 32-bin phase-binned ANOVA (step-function model) F statistic, pooled over bands
extern "C" __global__ void __launch_bounds__(128) aov_channel(
    const unsigned int* __restrict__ pa, const unsigned int* __restrict__ pb,
    const float* __restrict__ y, const float* __restrict__ w,
    const long long* __restrict__ pt_off, const int* __restrict__ band_off,
    const int* __restrict__ nf, const long long* __restrict__ out_off,
    const float* __restrict__ chi2_0, float* __restrict__ out)
{
    const int lc = blockIdx.y;
    const int tid = threadIdx.x;
    const int k = blockIdx.x * NTH + tid;
    const int n_freq = nf[lc];
    if (blockIdx.x * NTH >= n_freq) return;
    const bool active = k < n_freq;
    const unsigned int ku = (unsigned int)k;
    const long long base = pt_off[lc];
    __shared__ float sw[NBIN][NTH];
    __shared__ float swy[NBIN][NTH];
    __shared__ unsigned int as[NTH], bs[NTH];
    __shared__ float ys[NTH], ws[NTH];
    float dchi = 0.f, dof_num = 0.f, dof_den = 0.f;
    for (int b = 0; b < NB; ++b) {
        const int s0 = band_off[lc * (NB + 1) + b];
        const int s1 = band_off[lc * (NB + 1) + b + 1];
        if (s1 <= s0) continue;
        for (int j = 0; j < NBIN; ++j) { sw[j][tid] = 0.f; swy[j][tid] = 0.f; }
        for (int tile = s0; tile < s1; tile += NTH) {
            const int n_here = min(NTH, s1 - tile);
            __syncthreads();
            if (tid < n_here) {
                as[tid] = pa[base + tile + tid]; bs[tid] = pb[base + tile + tid];
                ys[tid] = y[base + tile + tid]; ws[tid] = w[base + tile + tid];
            }
            __syncthreads();
            if (active) {
                for (int i = 0; i < n_here; ++i) {
                    const unsigned int bin = (as[i] + ku * bs[i]) >> 27;
                    sw[bin][tid] += ws[i];
                    swy[bin][tid] += ws[i] * ys[i];
                }
            }
        }
        if (active) {
            int m = 0;
            for (int j = 0; j < NBIN; ++j) {
                const float q = sw[j][tid];
                if (q > 0.f) { dchi += swy[j][tid] * swy[j][tid] / q; ++m; }
            }
            dof_num += (float)max(m - 1, 0);
            dof_den += (float)max((s1 - s0) - m, 0);
        }
    }
    if (!active) return;
    const float c0 = chi2_0[lc];
    const float num = dchi / fmaxf(dof_num, 1.f);
    const float den = fmaxf(c0 - dchi, 1e-3f * c0) / fmaxf(dof_den, 1.f);
    out[(out_off[lc] + k) * 5 + 3] = num / den;
}
"""

_kernel = None
_aov = None
_cuda_ok = None


def cuda_available():
    """True when cupy is installed and sees a CUDA device."""
    global _cuda_ok
    if _cuda_ok is None:
        try:
            _cuda_ok = cp is not None and cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            _cuda_ok = False
    return _cuda_ok


def _get_aov():
    global _aov
    if _aov is None:
        _aov = cp.RawKernel(_AOV_SRC, "aov_channel")
    return _aov


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = cp.RawKernel(_KERNEL_SRC, "spectral_channels", options=("-use_fast_math",))
    return _kernel


@dataclass
class PreparedLC:
    """A light curve standardised for the feature pipeline (bands contiguous, slot-sorted)."""

    t: np.ndarray  # float64, relative to the first epoch
    y: np.ndarray  # float32, per-band weighted-mean-centred, divided by per-band scale
    w: np.ndarray  # float32 normalised inverse-variance weights
    band: np.ndarray  # int64 slot
    band_off: np.ndarray  # (4,) int32 start of each band slot (+ end)
    scale: np.ndarray  # (3,) per-band robust scale (mag); 0 if absent
    lam: np.ndarray  # (3,) wavelength nm; 0 if absent
    t_span: float
    f0: float
    df: float
    nf: int
    chi2_0: float


def prepare(t, y, dy, band, lam, f_max, oversample=5.0, f_min=None, t_span=None):
    """Sort by band, centre and scale magnitudes, build weights and the frequency grid."""
    t = np.asarray(t, np.float64)
    y = np.asarray(y, np.float64)
    dy = np.asarray(dy, np.float64)
    band = np.asarray(band, np.int64)
    order = np.lexsort((t, band))
    t, y, dy, band = t[order], y[order], dy[order], band[order]
    t = t - t.min()
    span = float(t.max()) if t_span is None else float(t_span)
    yo = np.empty_like(y)
    wo = np.empty_like(y)
    scale = np.zeros(MAX_BANDS)
    lam_out = np.zeros(MAX_BANDS)
    band_off = np.zeros(MAX_BANDS + 1, np.int32)
    chi2 = 0.0
    for b in range(MAX_BANDS):
        m = band == b
        band_off[b + 1] = band_off[b] + m.sum()
        if not m.any():
            continue
        lam_out[b] = lam[b]
        e = np.maximum(dy[m], 0.2 * np.median(dy[m]) + 1e-6)
        wb = 1.0 / e ** 2
        mu = np.sum(wb * y[m]) / wb.sum()
        r = y[m] - mu
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        sc = max(np.std(r) if mad <= 0 else mad, 1e-4)
        scale[b] = sc
        yo[m] = r / sc
        wb = wb * sc * sc  # weights in units of the scaled magnitudes
        wo[m] = wb
        chi2 += float(np.sum(wb * yo[m] ** 2))
    wo = wo / np.mean(wo)
    chi2 = float(np.sum(wo * yo * yo))
    df = 1.0 / (oversample * span)
    f0 = 0.5 / span if f_min is None else f_min
    nf = int(np.ceil((f_max - f0) / df)) + 1
    return PreparedLC(t=t, y=yo.astype(np.float32), w=wo.astype(np.float32), band=band,
                      band_off=band_off, scale=scale, lam=lam_out, t_span=span, f0=f0, df=df,
                      nf=nf, chi2_0=max(chi2, 1e-12))


def fixed_point_phase(t, f0, df):
    """uint32 fixed-point frac(f0*t) and frac(df*t): phase(k) = a + k*b exactly mod 2^32."""
    two32 = 4294967296.0
    a = np.mod(f0 * t, 1.0)
    b = np.mod(df * t, 1.0)
    a = np.floor(a * two32 + 0.5).astype(np.uint64) % (1 << 32)
    b = np.floor(b * two32 + 0.5).astype(np.uint64) % (1 << 32)
    return a.astype(np.uint32), b.astype(np.uint32)


@dataclass
class SpectralBatch:
    """Channel arrays for a batch, flat with per-LC offsets: a cupy array on the GPU path, a
    numpy array on the CPU path."""

    out: object  # (total_nf, 5) float32
    out_off: np.ndarray  # (B+1,)
    f0: np.ndarray
    df: np.ndarray
    nf: np.ndarray

    def channels(self, i):
        return self.out[self.out_off[i] : self.out_off[i + 1]]


def compute_channels(preps: list[PreparedLC], backend=None) -> SpectralBatch:
    """Run the spectral kernels over a batch of prepared light curves.

    ``backend``: "cuda" (fused cupy kernels), "cpu" (numba) or None (CUDA when available)."""
    if backend is None:
        backend = "cuda" if cuda_available() else "cpu"
    n = len(preps)
    pt_off = np.zeros(n + 1, np.int64)
    pt_off[1:] = np.cumsum([p.t.size for p in preps])
    nf = np.array([p.nf for p in preps], np.int32)
    out_off = np.zeros(n + 1, np.int64)
    out_off[1:] = np.cumsum(nf)
    pa, pb = [], []
    for p in preps:
        a, b = fixed_point_phase(p.t, p.f0, p.df)
        pa.append(a)
        pb.append(b)
    f0 = np.array([p.f0 for p in preps])
    df = np.array([p.df for p in preps])
    if backend == "cpu":
        from . import spectral_cpu

        out = spectral_cpu.channels(
            np.concatenate(pa), np.concatenate(pb), np.concatenate([p.y for p in preps]),
            np.concatenate([p.w for p in preps]), pt_off,
            np.concatenate([p.band_off for p in preps]), nf, out_off,
            np.array([p.chi2_0 for p in preps]))
        return SpectralBatch(out=out, out_off=out_off, f0=f0, df=df, nf=nf)
    pa = cp.asarray(np.concatenate(pa))
    pb = cp.asarray(np.concatenate(pb))
    y = cp.asarray(np.concatenate([p.y for p in preps]))
    w = cp.asarray(np.concatenate([p.w for p in preps]))
    band_off = cp.asarray(np.concatenate([p.band_off for p in preps]).astype(np.int32))
    chi2 = cp.asarray(np.array([p.chi2_0 for p in preps], np.float32))
    out = cp.zeros((int(out_off[-1]), N_CHANNELS), cp.float32)
    block = 256
    grid = (int((nf.max() + block - 1) // block), n)
    pt_off_d, nf_d, out_off_d = cp.asarray(pt_off), cp.asarray(nf), cp.asarray(out_off)
    _get_kernel()(grid, (block,), (pa, pb, y, w, pt_off_d, band_off, cp.asarray(f0),
                                   cp.asarray(df), nf_d, out_off_d, chi2, out))
    _get_aov()((int((nf.max() + 127) // 128), n), (128,),
               (pa, pb, y, w, pt_off_d, band_off, nf_d, out_off_d, chi2, out))
    return SpectralBatch(out=out, out_off=out_off, f0=f0, df=df, nf=nf)


_TOPK_SRC = r"""
#define M 8
#define NT 256
extern "C" __global__ void seg_topk(const float* __restrict__ out, const long long* __restrict__ off,
                                    const int* __restrict__ lo_win, int* __restrict__ top_idx,
                                    float* __restrict__ top_val, float* __restrict__ stats)
{
    const int lc = blockIdx.x, ch = blockIdx.y;
    const long long a = off[lc];
    const int n = (int)(off[lc + 1] - a);
    float tv[M]; int ti[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { tv[m] = -1.f; ti[m] = -1; }
    float s = 0.f, s2 = 0.f, mx = -1.f;
    const int start = ch == 4 ? max(lo_win[lc], 1) : 1;
    for (int k = threadIdx.x; k < n; k += NT) {
        const float v = out[(a + k) * 5 + ch];
        s += v; s2 += v * v; mx = fmaxf(mx, v);
        if (k >= start && k < n - 1) {
            const float l = out[(a + k - 1) * 5 + ch], r = out[(a + k + 1) * 5 + ch];
            if (v > l && v >= r && v > tv[M - 1]) {
                int pos = M - 1;
                while (pos > 0 && tv[pos - 1] < v) { tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; --pos; }
                tv[pos] = v; ti[pos] = k;
            }
        }
    }
    __shared__ float sv[NT * M];
    __shared__ int si[NT * M];
    __shared__ float rs[NT], rs2[NT], rmx[NT];
    #pragma unroll
    for (int m = 0; m < M; ++m) { sv[threadIdx.x * M + m] = tv[m]; si[threadIdx.x * M + m] = ti[m]; }
    rs[threadIdx.x] = s; rs2[threadIdx.x] = s2; rmx[threadIdx.x] = mx;
    __syncthreads();
    for (int st = NT / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            rs[threadIdx.x] += rs[threadIdx.x + st];
            rs2[threadIdx.x] += rs2[threadIdx.x + st];
            rmx[threadIdx.x] = fmaxf(rmx[threadIdx.x], rmx[threadIdx.x + st]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float bv[M]; int bi[M];
        for (int m = 0; m < M; ++m) { bv[m] = -1.f; bi[m] = -1; }
        for (int e = 0; e < NT * M; ++e) {
            const float v = sv[e];
            if (v > bv[M - 1]) {
                int pos = M - 1;
                while (pos > 0 && bv[pos - 1] < v) { bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1]; --pos; }
                bv[pos] = v; bi[pos] = si[e];
            }
        }
        const int o = (lc * 5 + ch) * M;
        for (int m = 0; m < M; ++m) { top_val[o + m] = bv[m]; top_idx[o + m] = bi[m]; }
        const float mean = rs[0] / (float)max(n, 1);
        stats[(lc * 5 + ch) * 3 + 0] = mean;
        stats[(lc * 5 + ch) * 3 + 1] = sqrtf(fmaxf(rs2[0] / (float)max(n, 1) - mean * mean, 0.f));
        stats[(lc * 5 + ch) * 3 + 2] = rmx[0];
    }
}
"""

_topk_kernel = None
TOPK_M = 8


def segment_topk(sb: SpectralBatch, t_spans):
    """Top-8 local maxima per light curve per channel + (mean, std, max) per channel.

    The window channel skips its main lobe (f < 2/T). Returns host arrays
    idx (B,5,8) (-1 = none), val (B,5,8), stats (B,5,3).
    """
    global _topk_kernel
    lo = np.ceil((2.0 / np.asarray(t_spans) - sb.f0) / sb.df).clip(0).astype(np.int32)
    if isinstance(sb.out, np.ndarray):
        from . import spectral_cpu

        return spectral_cpu.topk(sb.out, sb.out_off, lo)
    if _topk_kernel is None:
        _topk_kernel = cp.RawKernel(_TOPK_SRC, "seg_topk")
    n = sb.nf.size
    idx = cp.empty((n, 5, TOPK_M), cp.int32)
    val = cp.empty((n, 5, TOPK_M), cp.float32)
    stats = cp.empty((n, 5, 3), cp.float32)
    _topk_kernel((n, 5), (256,), (sb.out, cp.asarray(sb.out_off), cp.asarray(lo), idx, val, stats))
    return idx.get(), val.get(), stats.get()
