import sys, time, numpy as np
sys.path.insert(0, "src")
from npp.sim import simulate, CLASSES
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng = np.random.default_rng(1)
t0 = time.perf_counter(); lcs = [simulate(rng) for _ in range(3000)]; dt = time.perf_counter() - t0
print(f"{dt/3000*1e3:.2f} ms/LC")
n = np.array([lc.t.size for lc in lcs]); nb = np.array([lc.lam.size for lc in lcs])
T = np.array([np.ptp(lc.t) for lc in lcs])
print("N pct", np.percentile(n, [5, 25, 50, 75, 95, 100]).round(), "nbands", np.bincount(nb))
print("T pct", np.percentile(T, [5, 50, 95]).round())
from collections import Counter
print(Counter(CLASSES[lc.cls] for lc in lcs).most_common())
print(Counter(lc.cadence for lc in lcs).most_common())
bad = [lc for lc in lcs if not (np.isfinite(lc.y).all() and np.isfinite(lc.dy).all())]
print("nonfinite", len(bad))
# per-class folded examples
fig, axes = plt.subplots(5, 5, figsize=(20, 16))
for ax, c in zip(axes.flat, CLASSES):
    r = np.random.default_rng(hash(c) % 1000)
    lc = simulate(r, periodic=CLASSES.index(c) < 15, cls=c, cadence="OGLE")
    cols = ["tab:blue", "tab:green", "tab:red"]
    for b in range(lc.lam.size):
        m = lc.band == b
        x = ((lc.t[m] - lc.t.min()) * lc.f_true) % 1 if lc.periodic else lc.t[m] - lc.t.min()
        ax.errorbar(x, lc.y[m], lc.dy[m], fmt=".", ms=2, color=cols[b], alpha=0.5, elinewidth=0.3)
        if lc.periodic:
            ax.errorbar(x + 1, lc.y[m], lc.dy[m], fmt=".", ms=2, color=cols[b], alpha=0.5, elinewidth=0.3)
    ax.invert_yaxis()
    ax.set_title(f"{c}  P={1/lc.f_true if lc.periodic else float('nan'):.4g}  n={lc.t.size}", fontsize=9)
fig.tight_layout(); fig.savefig("figures/sim_examples.png", dpi=70)
