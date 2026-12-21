import sys, time, numpy as np
sys.path.insert(0, "src")
from npp.sim import simulate
from npp.spectral import prepare, compute_channels

def ref_channels(p, freqs):
    out = np.zeros((freqs.size, 5))
    for i, f in enumerate(freqs):
        ph = 2 * np.pi * f * p.t
        p_off_cols = []
        dchi_b1 = dchi_b3 = 0.0
        # offsets model: design [band indicators, cos, sin]
        X = [ (p.band == b).astype(float) for b in range(3) if (p.band == b).sum() > 0 ]
        X = np.column_stack(X + [np.cos(ph), np.sin(ph)])
        W = p.w.astype(float); y = p.y.astype(float)
        def dchi(X, y, W):
            A = X.T @ (W[:, None] * X); r = X.T @ (W * y)
            beta = np.linalg.lstsq(A, r, rcond=None)[0]
            return r @ beta
        # chi2 reduction relative to per-band means
        base = [(p.band == b).astype(float) for b in range(3) if (p.band == b).sum() > 0]
        d0 = dchi(np.column_stack(base), y, W)
        out[i, 0] = (dchi(X, y, W) - d0) / p.chi2_0
        for b in range(3):
            m = p.band == b
            if m.sum() < 3: continue
            phb = ph[m]
            X1 = np.column_stack([np.ones(m.sum()), np.cos(phb), np.sin(phb)])
            dchi_b1 += dchi(X1, y[m], W[m]) - dchi(X1[:, :1], y[m], W[m])
            if m.sum() >= 9:
                X3 = np.column_stack([np.ones(m.sum())] + [g(k * phb) for k in (1, 2, 3) for g in (np.cos, np.sin)])
                dchi_b3 += dchi(X3, y[m], W[m]) - dchi(X3[:, :1], y[m], W[m])
        out[i, 1] = dchi_b1 / p.chi2_0; out[i, 2] = dchi_b3 / p.chi2_0
        z = np.sum(W * np.exp(1j * ph)); out[i, 4] = abs(z) / W.sum()
        # AOV 64-bin pooled F
        dchi = dn = dd = 0.0
        for b in range(3):
            m = p.band == b
            if not m.any(): continue
            bins = np.floor(((f * p.t[m]) % 1.0) * 32).astype(int) % 32
            sw = np.bincount(bins, W[m], 32); swy = np.bincount(bins, W[m] * y[m], 32)
            nz = sw > 0
            dchi += np.sum(swy[nz] ** 2 / sw[nz]); dn += max(nz.sum() - 1, 0); dd += max(m.sum() - nz.sum(), 0)
        out[i, 3] = (dchi / max(dn, 1)) / (max(p.chi2_0 - dchi, 1e-3 * p.chi2_0) / max(dd, 1))
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(3)
    lcs = [simulate(rng, periodic=True) for _ in range(8)]
    preps = [prepare(lc.t, lc.y, lc.dy, lc.band, lc.lam, lc.meta["f_max"]) for lc in lcs]
    sb = compute_channels(preps)
    maxerr = 0
    for i, (lc, p) in enumerate(zip(lcs, preps)):
        ch = sb.channels(i).get()
        idx = np.concatenate([rng.integers(0, p.nf, 40), [int(round((lc.f_true - p.f0) / p.df))]])
        idx = idx[(idx >= 0) & (idx < p.nf)]
        ref = ref_channels(p, p.f0 + idx * p.df)
        refc = ref.copy(); refc[:, :3] = np.clip(ref[:, :3], 0, 1)
        err = (np.abs(ch[idx] - refc) / np.maximum(1, np.abs(refc))).max(axis=0)
        maxerr = max(maxerr, err.max())
        print(i, lc.cadence, p.t.size, p.nf, "maxabs err per ch", err.round(5), "P at truth", ch[idx[-1]].round(3))
    print("MAX", maxerr)
    # timing: batch of 128
    lcs = [simulate(rng) for _ in range(128)]
    preps = [prepare(lc.t, lc.y, lc.dy, lc.band, lc.lam, lc.meta["f_max"]) for lc in lcs]
    import cupy as cp
    compute_channels(preps[:4]); cp.cuda.Device().synchronize()
    t0 = time.perf_counter(); sb = compute_channels(preps); cp.cuda.Device().synchronize(); dt = time.perf_counter() - t0
    pairs = sum(p.nf * p.t.size for p in preps)
    print(f"batch128: {dt*1e3:.1f} ms, total nf {sb.out_off[-1]:.3g}, pairs {pairs:.3g}, {pairs/dt/1e9:.1f} Gpair/s")
