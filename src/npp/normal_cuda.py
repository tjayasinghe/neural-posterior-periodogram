"""v4.1 CUDA solve for the small Fourier normal equations in refine_gpu.

One warp builds an augmented matrix directly from double-precision trig sums,
then applies Cholesky elimination to the upper triangle and the right-hand
side together. No per-system matrix, mask or factor leaves shared memory.
"""
from functools import lru_cache

import cupy as cp
import numpy as np
import torch


_SOURCE = r"""
// The basis is 1, cos(x), sin(x), cos(2x), sin(2x), ...
__device__ __forceinline__ double gram(int i, int j, const double* re, const double* im) {
    const int a = (i + 1) / 2, b = (j + 1) / 2;
    if (i == 0) return (j == 0 || j % 2) ? re[b] : im[b];
    const double diff = re[b-a];
    if ((i ^ j) % 2 == 0)
        return 0.5 * (diff + (i % 2 ? re[a+b] : -re[a+b]));
    return 0.5 * (im[a+b] + (i % 2 ? im[b-a] : -im[b-a]));
}

extern "C" __global__ void solve(
    const double* rw, const double* iw, const double* ry, const double* iy,
    const long long* orders, double* out, int count, int systems_per_lc,
    int bands, int nw, int ny)
{
    const int m = blockIdx.x * 4 + threadIdx.y;
    if (m >= count) return;
    const int lane = threadIdx.x;
    const int h = orders[(m / systems_per_lc) * bands + m % bands];
    const int p = 2*h + 1;
    rw += m*nw; iw += m*nw; ry += m*ny; iy += m*ny;
    if (rw[0] <= 0.) {
        if (!lane) out[m] = 0.;
        return;
    }
    __shared__ double storage[4][MAXP][MAXP+1];
    double (*A)[MAXP+1] = storage[threadIdx.y];
    // Each cos/sin pair contributes W0 to the trace.
    const double ridge = (h + 1) * rw[0] * 1e-9 + 1e-30;
    for (int t = lane; t < p*(p+1); t += 32) {
        int i = t / (p+1), j = t % (p+1);
        if (j == p) A[i][p] = (i == 0 || i % 2) ? ry[(i+1)/2] : iy[i/2];
        else if (j >= i) A[i][j] = gram(i, j, rw, iw) + (i == j ? ridge : 0.);
    }
    __syncwarp();
    double q = 0.;
    for (int k = 0; k < p; ++k) {
        const double diag = A[k][k];
        if (!(diag > 0.)) { q = 0.; break; }
        for (int j = k+1+lane; j <= p; j += 32)
            A[k][j] /= sqrt(diag);
        __syncwarp();
        const double z = A[k][p];
        q += z*z;
        // Eliminate column k from the remaining equations, including RHS.
        const int n = p - k;
        for (int t = lane; t < n*(n-1); t += 32) {
            int i = k+1+t/n, j = k+1+t%n;
            if (j >= i) A[i][j] -= A[k][i] * A[k][j];
        }
        __syncwarp();
    }
    if (!lane) out[m] = q;
}
"""


@lru_cache(None)
def _kernel(max_order):
    return cp.RawKernel(f"#define MAXP {2 * max_order + 1}\n" + _SOURCE, "solve")


def quadratic(sums, orders, max_order):
    """Return r' A^-1 r with the same ridge and singular fallback as refine_gpu."""
    rw, iw, ry, iy, _ = sums
    n, r, f, b, nw = rw.shape
    if any(x.dtype != torch.float64 or x.device != rw.device for x in (rw, iw, ry, iy)):
        raise TypeError("CUDA Fourier sums must be float64 on one device")
    if orders.shape != (n, b) or orders.device != rw.device or orders.dtype != torch.int64:
        raise ValueError("Expected one int64 order per problem and band on the same device")
    count = n * r * f * b
    out = torch.empty((n, r, f, b), dtype=torch.float64, device=rw.device)
    if not count:
        return out
    arrays = [x.contiguous() for x in (rw, iw, ry, iy, orders, out)]
    # Keep Torch allocations live and on the same stream through the launch.
    with cp.cuda.Device(rw.device.index):
        current = torch.cuda.current_stream(rw.device)
        if hasattr(cp.cuda.Stream, "from_external") and hasattr(current, "__cuda_stream__"):
            stream = cp.cuda.Stream.from_external(current)
        else:  # CuPy 13 and older Torch releases
            stream = cp.cuda.ExternalStream(current.cuda_stream)
        args = tuple(np.uint64(x.data_ptr()) for x in arrays)
        args += tuple(np.int32(x) for x in (count, r*f*b, b, nw, ry.shape[-1]))
        _kernel(max_order)(((count + 3) // 4,), (32, 4), args, stream=stream)
    return out
