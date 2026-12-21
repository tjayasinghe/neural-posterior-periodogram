"""Double-precision Fourier sums for the v4.3 CUDA refinement path."""
from functools import lru_cache

import cupy as cp
import numpy as np
import torch

from .normal_cuda import quadratic

_SOURCE = r"""
__device__ __forceinline__ double reduce(double x) {
    #pragma unroll
    for (int d=16; d; d/=2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// Each warp owns one (curve, resample, frequency, band). Prepared observations
// are contiguous within a band. Empty bands never scan the padded epoch axis.
extern "C" __global__ void moments(
    const double *t, const double *y, const double *w, const long long *nb,
    const double *freq, const double *mult, double *rw, double *iw,
    double *ry, double *iy, double *yy, int count, int N, int F, int R)
{
    const int m = blockIdx.x*4 + threadIdx.y;
    if (m >= count) return;
    const int lane = threadIdx.x, band = m%3, j = (m/3)%F, row = m/(3*F), i = row/R;
    nb += 3*i;
    const int begin = (band > 0 ? nb[0] : 0) + (band > 1 ? nb[1] : 0);
    const int end = begin + nb[band];
    const double f = freq[i*F+j];
    double a[2*H+1]={}, b[2*H+1]={}, c[H+1]={}, d[H+1]={}, z=0.;
    for (int l=begin+lane; l<end; l+=32) {
        const int p = i*N+l;
        const double weight = w[p]*(mult ? mult[row*N+l] : 1.);
        const double wy = weight*y[p];
        a[0] += weight;
        c[0] += wy;
        if (j==0) z += wy*y[p];
        double s1, c1;
        const double phase = f*t[p];
        sincos(6.283185307179586*(phase-trunc(phase)), &s1, &c1);
        double cs=c1, sn=s1;
        #pragma unroll
        for (int k=1; k<=2*H; ++k) {
            a[k] += weight*cs;
            b[k] += weight*sn;
            if (k<=H) { c[k] += wy*cs; d[k] += wy*sn; }
            const double next = cs*c1-sn*s1;
            sn = sn*c1+cs*s1;
            cs = next;
        }
    }
    #pragma unroll
    for (int k=0; k<=2*H; ++k) {
        double x=reduce(a[k]), v=reduce(b[k]);
        if (!lane) { rw[m*(2*H+1)+k]=x; iw[m*(2*H+1)+k]=v; }
        if (k<=H) {
            x=reduce(c[k]); v=reduce(d[k]);
            if (!lane) { ry[m*(H+1)+k]=x; iy[m*(H+1)+k]=v; }
        }
    }
    if (!j) {
        z=reduce(z);
        if (!lane) yy[row*3+band]=z;
    }
}
"""


@lru_cache(None)
def _kernel(h):
    return cp.RawKernel(f"#define H {h}\n" + _SOURCE, "moments")


def sums(pr, freqs, order, wmult=None):
    """Return the same tensors as refine_gpu._sums without harmonic-sized GEMM lists."""
    n, f = freqs.shape
    if not pr.t.is_cuda or n != len(pr.t) or not f or order not in (4, 8, 16):
        raise ValueError("Expected a CUDA problem per frequency grid and order 4, 8 or 16")
    if freqs.dtype != torch.float64 or freqs.device != pr.t.device:
        raise TypeError("Expected float64 frequencies on the problem device")
    if wmult is not None:
        if (wmult.ndim != 3 or wmult.shape[::2] != pr.t.shape or not wmult.shape[1]
                or wmult.dtype != torch.float64 or wmult.device != pr.t.device):
            raise ValueError("Expected float64 weights shaped (problems, resamples, epochs)")
        wmult = wmult.contiguous()
    r = 1 if wmult is None else wmult.shape[1]
    shape = (n, r, f, 3)
    outputs = [pr.t.new_empty((*shape, k + 1)) for k in (2*order, 2*order, order, order)]
    outputs.append(pr.t.new_empty((n, r, 3)))
    count = n*r*f*3
    arrays = [pr.t, pr.y, pr.w, pr.nb, freqs.contiguous(), wmult, *outputs]
    args = tuple(np.uint64(x.data_ptr() if x is not None else 0) for x in arrays)
    args += tuple(np.int32(x) for x in (count, pr.t.shape[1], f, r))
    with cp.cuda.Device(pr.t.device.index):
        current = torch.cuda.current_stream(pr.t.device)
        if hasattr(cp.cuda.Stream, "from_external") and hasattr(current, "__cuda_stream__"):
            stream = cp.cuda.Stream.from_external(current)
        else:
            stream = cp.cuda.ExternalStream(current.cuda_stream)
        _kernel(order)(((count+3)//4,), (32, 4), args, stream=stream)
    return outputs


def bic_terms(pr, freqs, choices):
    """Evaluate all nested orders in one solve launch, sharing the sums at f_nn."""
    h = max(choices)
    n, k = len(freqs), len(choices)
    data = sums(pr, freqs[:, None], h)
    orders = torch.as_tensor(choices, device=pr.device)
    present = pr.nb[:, None] > 0
    hb = torch.minimum(orders[None, :, None], (pr.nb[:, None]-2)//4).clamp_min(0)
    expanded = [x.expand(n, k, *x.shape[2:]).reshape(n*k, 1, *x.shape[2:]) for x in data]
    q = quadratic(expanded, hb.reshape(n*k, 3), h).view(n, k, 3)
    chi = ((data[-1] - q) * present).sum(-1)
    params = ((2*hb + 1) * present).sum(-1)
    valid = ((2*orders+1)*3 <= pr.npts[:, None]//2) | (orders == 1)
    return chi, params, valid
