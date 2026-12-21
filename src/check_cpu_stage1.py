"""Stage 1 on the CPU (numba, ``spectral_cpu.py``) against the brute-force least-squares
reference and against the CUDA kernels.

    python src/check_cpu_stage1.py ref             # CPU only: numba channels vs brute force
    python src/check_cpu_stage1.py cuda            # numba vs CUDA: channels, peaks, candidates
    python src/check_cpu_stage1.py speed           # CPU stage-1 throughput on real cadences
    python src/check_cpu_stage1.py e2e ztf ogle    # eval_real --device cpu vs the stored GPU run
"""

from __future__ import annotations

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npp.data import load_asassn, load_gaia, load_ogle, load_s82, load_ztf  # noqa: E402
from npp.pipeline import _snap_and_values, build_candidates, from_sim, prepare_lc  # noqa: E402
from npp.sim import simulate  # noqa: E402
from npp.spectral import POWER_CHANNELS, compute_channels, segment_topk  # noqa: E402

REAL = {"ztf": load_ztf, "asassn": load_asassn, "s82": lambda: load_s82(("g", "r", "i")),
        "ogle": load_ogle, "gaia": load_gaia}
NAMES = ("P_off", "P_b1", "P_b3", "AOV", "W")


def _md(df):
    """Markdown table (pandas' to_markdown needs tabulate, which the venv does not have)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _sets(n_sim=256, n_real=64):
    rng = np.random.default_rng(11)
    yield "sim", [from_sim(simulate(rng)) for _ in range(n_sim)]
    for name, loader in REAL.items():
        lcs, _ = loader()
        yield name, lcs[:n_real]


def _stage1(preps, backend):
    sb = compute_channels(preps, backend=backend)
    idx, val, stats = segment_topk(sb, np.array([p.t_span for p in preps]))
    return sb, idx, val, stats


def ref():
    """Two references: (a) the brute-force fits at the same fixed-point phases the kernels use,
    which tests the port's algebra; (b) at float64 phases f*t, which adds the fixed-point grid's
    own phase rounding (up to k/2^33 cycles at grid index k, shared with the CUDA kernels)."""
    from dataclasses import replace

    from check_spectral import ref_channels
    from npp.spectral import fixed_point_phase

    rng = np.random.default_rng(3)
    worst_fx, worst_fl = np.zeros(5), np.zeros(5)
    for i in range(24):
        lc = simulate(rng, periodic=True)
        p, _ = prepare_lc(from_sim(lc))
        ch = compute_channels([p], backend="cpu").channels(0)
        k = np.concatenate([rng.integers(0, p.nf, 40), [int(round((lc.f_true - p.f0) / p.df))]])
        k = k[(k >= 0) & (k < p.nf)]
        a, b = fixed_point_phase(p.t, p.f0, p.df)
        r_fx = np.zeros((k.size, 5))
        for j, kk in enumerate(k):
            ph = ((a.astype(np.uint64) + np.uint64(kk) * b.astype(np.uint64)) % (1 << 32)) / 2.0 ** 32
            r_fx[j] = ref_channels(replace(p, t=ph), np.array([1.0]))[0]  # phase = 1 * "t"
        r_fl = ref_channels(p, p.f0 + k * p.df)
        for r, worst in ((r_fx, worst_fx), (r_fl, worst_fl)):
            r[:, :3] = np.clip(r[:, :3], 0, 1)
            np.maximum(worst, (np.abs(ch[k] - r) / np.maximum(1, np.abs(r))).max(axis=0), out=worst)
    print("numba vs brute-force least squares, max relative error per channel (24 sims x 41 freqs):")
    print("  (a) same fixed-point phases: " + "  ".join(f"{n} {e:.1e}" for n, e in zip(NAMES, worst_fx)))
    print("  (b) float64 phases f*t:      " + "  ".join(f"{n} {e:.1e}" for n, e in zip(NAMES, worst_fl)))
    # P_b3 carries the kernels' 1e-5 relative Cholesky ridge, which the reference does not have
    ok = worst_fx[[0, 1, 3, 4]].max() < 1e-6 and worst_fx[2] < 1e-3
    print("PASS (a)" if ok else "FAIL (a)")


def _ref_at(p, k):
    """Brute-force channels of prepared curve ``p`` at grid index ``k`` (fixed-point phase)."""
    from dataclasses import replace

    from check_spectral import ref_channels
    from npp.spectral import fixed_point_phase

    a, b = fixed_point_phase(p.t, p.f0, p.df)
    ph = ((a.astype(np.uint64) + np.uint64(k) * b.astype(np.uint64)) % (1 << 32)) / 2.0 ** 32
    r = ref_channels(replace(p, t=ph), np.array([1.0]))[0]
    r[:3] = np.clip(r[:3], 0, 1)
    return r


def cuda():
    rows, worst = [], []
    for name, lcs in _sets():
        preps = [prepare_lc(lc)[0] for lc in lcs]
        sc, ic, vc, stc = _stage1(preps, "cpu")
        sg, ig, vg, stg = _stage1(preps, "cuda")
        oc, og = sc.out, sg.out.get()
        d = np.abs(oc - og)
        rel = d / np.maximum(1.0, np.abs(og))
        row = {"set": name, "LCs": len(preps), "freqs": f"{oc.shape[0]:.2g}"}
        for c, n in enumerate(NAMES):
            row[f"{n} max"] = f"{rel[:, c].max():.1e}"
        row["cells > 1e-4"] = f"{(rel > 1e-4).mean():.1e}"
        # which backend is right where they differ most: brute force at the worst cell
        for c, n in enumerate(NAMES):
            j = int(np.argmax(rel[:, c]))
            i = int(np.searchsorted(sc.out_off, j, side="right") - 1)
            r = _ref_at(preps[i], j - sc.out_off[i])[c]
            worst.append({"set": name, "channel": n, "rel diff": f"{rel[j, c]:.1e}",
                          "brute force": f"{r:.6g}", "numba": f"{oc[j, c]:.6g}",
                          "CUDA": f"{og[j, c]:.6g}",
                          "closer": "numba" if abs(oc[j, c] - r) <= abs(og[j, c] - r) else "CUDA"})
        # peaks: same index per slot, or a near-tie (values within 1e-4)
        same = ic == ig
        tie = np.abs(vc - vg) < 1e-4 * np.maximum(1, np.abs(vg))
        row["peaks same"] = f"{same.mean():.4f}"
        row["peaks same or tie"] = f"{(same | tie).mean():.4f}"
        row["stats max rel"] = f"{(np.abs(stc - stg) / np.maximum(1e-3, np.abs(stg))).max():.1e}"
        # the top power peak (what the model leans on most)
        top_c = ic[:, list(POWER_CHANNELS), 0]
        top_g = ig[:, list(POWER_CHANNELS), 0]
        row["top peak same"] = f"{(top_c == top_g).mean():.4f}"
        # candidate sets after harmonics/aliases, snapping and parabolic interpolation, in
        # resolution units |df| * T: < 1e-3 is the same candidate, > 0.1 a different one
        fc, _, _, mc, _ = _snap_and_values(sc, build_candidates(sc, preps, ic, vc, stc))
        fg, _, _, mg, _ = _snap_and_values(sg, build_candidates(sg, preps, ig, vg, stg))
        T = np.array([p.t_span for p in preps])[:, None]
        dT = np.where(mc & mg, np.abs(fc - fg) * T, np.inf)
        dT = np.where(~mc & ~mg, 0.0, dT)
        row["cands same (<1e-3/T)"] = f"{(dT < 1e-3).mean():.4f}"
        row["cands different (>0.1/T)"] = f"{(dT > 0.1).mean():.4f}"
        row["LCs all cands same"] = f"{(dT < 1e-3).all(axis=1).mean():.3f}"
        rows.append(row)
        print(row, flush=True)
    txt = _md(pd.DataFrame(rows)) + "\n\nWorst cell per channel and set, against brute force:\n\n" + \
        _md(pd.DataFrame(worst))
    # the GPU predict path still reproduces the stored GPU run after the CPU changes
    from npp.infer import load_model, predict

    lcs, meta = load_ztf()
    keep = np.linspace(0, len(lcs) - 1, 32).astype(int)
    res = predict(load_model("runs/prod_v3/ckpt.pt"), [lcs[i] for i in keep])
    g = pd.read_parquet("results/npp_prod_ztf.parquet").set_index("id")
    same = np.mean([abs(r["best_period"] / g.loc[meta.iloc[i]["id"], "p_npp"] - 1) < 1e-6
                    for r, i in zip(res, keep)])
    txt += f"\n\nGPU predict after the CPU changes: best period identical to the stored GPU run " \
           f"for {same:.3f} of 32 ZTF curves"
    print("\n" + txt)
    with open("results/cpu_stage1_parity.md", "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


def speed():
    rows = []
    compute_channels([prepare_lc(lc)[0] for lc in load_asassn()[0][:2]], backend="cpu")  # JIT
    for name in ("ztf", "asassn", "gaia", "ogle"):
        lcs = REAL[name]()[0][:128]
        preps = [prepare_lc(lc)[0] for lc in lcs]
        pairs = sum(p.nf * p.t.size for p in preps)
        t0 = time.perf_counter()
        _stage1(preps, "cpu")
        dt = time.perf_counter() - t0
        rows.append({"set": name, "LCs": len(preps),
                     "median points": int(np.median([p.t.size for p in preps])),
                     "median freqs": f"{np.median([p.nf for p in preps]):.2g}",
                     "LC/s": f"{len(preps) / dt:.1f}", "Gpair/s": f"{pairs / dt / 1e9:.2f}"})
        print(rows[-1], flush=True)
    import numba

    df = pd.DataFrame(rows)
    txt = f"numba threads: {numba.get_num_threads()}\n\n" + _md(df)
    print(txt)
    with open("results/cpu_stage1_speed.md", "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


def e2e(names):
    from eval_real import exact

    rows = []
    for name in names:
        c = pd.read_parquet(f"results/npp_prodcpu_{name}.parquet").set_index("id")
        g = pd.read_parquet(f"results/npp_prod_{name}.parquet").set_index("id").loc[c.index]
        same = np.abs(c.p_npp / g.p_npp - 1) < 1e-3
        ok_c = [exact(a, b) for a, b in zip(c.p_npp, c.p_cat)]
        ok_g = [exact(a, b) for a, b in zip(g.p_npp, g.p_cat)]
        has = c.p_cat.notna().values
        dd = np.abs(c.p_none - g.p_none)
        sr = (c.p_npp_err / g.p_npp_err)[same]
        rows.append({"set": name, "LCs": len(c), "same best period": f"{same.mean():.3f}",
                     "exact, CPU": f"{np.mean(np.array(ok_c)[has]):.3f}",
                     "exact, GPU": f"{np.mean(np.array(ok_g)[has]):.3f}",
                     "median |dp_detected|": f"{dd.median():.4f}",
                     "max |dp_detected|": f"{dd.max():.3f}",
                     "sigma ratio median [5-95%]": f"{sr.median():.3f} [{sr.quantile(.05):.2f}-{sr.quantile(.95):.2f}]"})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    print("\n" + _md(df))
    with open(f"results/cpu_e2e_{'_'.join(names)}.md", "w", encoding="utf-8") as fh:
        fh.write(_md(df) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    {"ref": ref, "cuda": cuda, "speed": speed}.get(mode, lambda: e2e(sys.argv[2:]))()
