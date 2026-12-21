import sys, numpy as np
sys.path.insert(0, "src")
from npp.sim import simulate, CLASSES
from npp.pipeline import make_batch, from_sim, MATCH_TOL
from npp.spectral import segment_topk
from collections import defaultdict
rng = np.random.default_rng(11)
rows = []
for it in range(16):
    lcs = [from_sim(simulate(rng, periodic=True)) for _ in range(128)]
    batch, info = make_batch(lcs)
    sb = info["sb"]; fr = info["freqs"]; T = info["t_span"]; m = info["mask"]
    ti, tv, st = segment_topk(sb, T)
    out = sb.out.get()
    for i, lc in enumerate(lcs):
        k = int(round((lc.f_true - sb.f0[i]) / sb.df[i]))
        seg = out[sb.out_off[i]:sb.out_off[i+1]]
        lo, hi = max(k-2, 0), min(k+3, seg.shape[0])
        ptrue = seg[lo:hi, :4].max(0)
        detect = bool(np.any(ptrue >= tv[i, :4, -1]))   # >= 8th best peak of some channel
        strong = bool(np.any(ptrue >= tv[i, :4, 0] * 0.999))  # is the top peak
        harm = False
        for r in (0.5, 2, 1/3, 3, 2/3, 1.5):
            if np.any(np.abs(fr[i][m[i]] - lc.f_true * r) < info['tol'][i]): harm = True
        rows.append((CLASSES[lc.cls], info["hit"][i], detect, strong, harm, lc.f_true * T[i]))
cls = np.array([r[0] for r in rows]); hit = np.array([r[1] for r in rows]); det = np.array([r[2] for r in rows])
strong = np.array([r[3] for r in rows]); harm = np.array([r[4] for r in rows])
print(f"N={len(rows)} recall={hit.mean():.3f}  detectable={det.mean():.3f}  recall|detectable={hit[det].mean():.3f}  top-peak-is-truth={strong.mean():.3f}")
print(f"miss but harmonic present: {(harm & ~hit).mean():.3f};  undetectable & missed: {(~det & ~hit).mean():.3f}; detectable & missed: {(det & ~hit).mean():.3f}")
for c in sorted(set(cls)):
    s = cls == c
    print(f"{c:8s} n={s.sum():4d} recall={hit[s].mean():.2f} det={det[s].mean():.2f} rec|det={hit[s & det].mean() if (s&det).any() else float('nan'):.2f} top={strong[s].mean():.2f} harm-only={(harm & ~hit)[s].mean():.2f}")
