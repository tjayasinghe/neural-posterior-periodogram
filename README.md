# NPP: the Neural Posterior Periodogram

**[NPP v4.3](V43.md) is the latest release and the default for v4 weights**
in `src/eval_real.py`. On an RTX 5070 Ti it ran 1.64× faster than v4.2 across
seven surveys and matched the archived v4.2 recovery decisions on all 4,279
stars. It recovered 3,387 periods within 1% of the catalogue value (79.15%).

The [six-method benchmark](results/benchmark_v43.md) compares v4.3, v4.2,
GLS, MHAOV, PDM and conditional entropy. See the [figure](figures/benchmark_v43.png)
and [timing records](results/benchmark_v43.json) for full surveys and small batches.

A simulation-trained, candidate-relational neural periodogram for irregularly sampled,
multi-band (≤3 filters) light curves. For each light curve it returns:

- a calibrated posterior over frequency, as a set of modes with probabilities and local
  widths (for example "P = 0.4123 d at 61%, 2P at 38%");
- `p_detected`, the probability that a period is among its candidates (the detection
  statistic), plus P(periodic) and a prior-free Bayes factor;
- a period uncertainty σ_P;
- a variable-class posterior.

It runs on a CUDA GPU or entirely on the CPU. It was trained only on simulated light curves
and validated blind on seven real surveys: ZTF, ASAS-SN, SDSS Stripe 82, OGLE, Gaia, TESS and
Rubin LSSTCam alerts. On every survey it beats the classical methods (GLS, MHAOV, PDM,
conditional entropy) run on the same frequency grids, most of all on eclipsing binaries.

- [REPORT.md](REPORT.md): results, four research rounds.
- [NPP v4](V4.md) and the [paired seven-survey benchmark](results/tables_v4.md).
- [NPP v4.1](V41.md) and the [v3, v4 and v4.1 comparison](results/tables_v41.md).
- [NPP v4.2](V42.md), [independent Mira validation](results/tables_v42.md)
  and [classical GPU comparison](CLASSICAL_V42.md).
- [DESIGN.md](DESIGN.md): the method.
- [literature_review.md](literature_review.md): prior art.

This is a research repository. NPP was developed in October 2026 inside
[cuPeriod](https://github.com/tjayasinghe/cuPeriod) and moved here in December 2026. cuPeriod
supplies the classical baselines and is the planned home of a `method="NPP"` (REPORT §9).

## Setup

With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --extra gpu --extra baselines
```

- **torch:** on Windows and Linux it comes from PyTorch's CUDA 12.8 index.
- **`gpu`:** cupy, for the stage-1 CUDA kernels. Without it, or without a GPU, stage 1 runs on
  the numba CPU path.
- **`baselines`:** cuPeriod, for the classical comparisons.
- **`data`:** lightkurve, the ALeRCE client and the other tools `data_scripts/` uses to rebuild
  the validation sets. Not needed otherwise.

The light-curve data (`data/<survey>/*.parquet`, about 1 GB) and the training checkpoints
(`runs/`) are not in git. Each `data/<survey>/README.md` says how its set was built.

## Quick start with NPP v4.3

```python
import sys
import torch

sys.path.insert(0, "src")
from npp.infer import load_model
from npp.pipeline import LCInput
from npp.v4 import predict_v43

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("models/npp_prod_v4.pt", device=device)
lc = LCInput(t=t, y=mag, dy=err, band=band_index, lam=[472.0, 633.0], f_max=50.0)
res = predict_v43(model, [lc], device=device)[0]
print(res["best_period"], res["best_period_err"], res["p_detected"])
res["modes"]        # [{period, period_err, prob, ...}, ...]
res["p_detected"]   # 1 - P(NONE): is the period among the candidates? (detection)
res["p_periodic"], res["log10_bayes_factor"], res["class_top"]
```

- `band_index` numbers each epoch's band 0..n-1 in order of increasing wavelength.
- `lam` gives those bands' effective wavelengths in nm. At most 3 bands.

V4.3 accelerates Fourier refinement on CUDA and combines eligible binned
views with small input batches. It retains the [v4.2 short-baseline
frequency corrections](V42.md) and uses the v4.2 implementation on CPU.

To evaluate a survey with the latest research pipeline, run
`python src/eval_real.py models/npp_prod_v4.pt gaia`. Use `--pipeline v4.3`
to pin the version. The CLI uses the output tag `v43` for either invocation.

### Earlier versions

Use `--pipeline v4.2`, `--pipeline v4.1`, `--pipeline v4` or `--pipeline v3` to reproduce an
earlier pipeline. The v3 production model uses `models/npp_prod_v3.pt`
with `npp.infer.predict`. The CLI keeps that pipeline for v3 checkpoints.

### NPP v4 research release

The v4 checkpoint is fine-tuned from v3 on 230,400 new simulated curves. Use
`predict_v4` for the full method, including a second search when cadence or outliers
warrant it, a robust fit with optional frequency drift, photometric/orbital interpretations
and residual period searches. The original `predict` keeps the v3 algorithm with either
set of weights.

```python
from npp.v4 import predict_v4

model4 = load_model("models/npp_prod_v4.pt", device="cpu")
res4 = predict_v4(model4, [lc], device="cpu")[0]
print(res4["best_period"], res4["p_detected"], res4["view"])
print(res4["period_pairs"], res4["secondary"])
```

The new joint weights and residual scores are exploratory. Check the
[evaluation and limitations](V4.md) before interpreting them as physical measurements.

### NPP v4.1

Use the **same v4 weights** for the optimized inference path. Below ten observed
cycles, v4.1 keeps the Fourier frequency fixed during outlier reweighting.
The original `predict_v4` entry point is still available.

```python
from npp.v4 import predict_v41

model4 = load_model("models/npp_prod_v4.pt", device="cuda")
res41 = predict_v41(model4, [lc], device="cuda")[0]
print(res41["best_period"], res41["p_detected"])
```

For CPU use, pass `device="cpu"` to both calls. The evaluation CLI selects this
version explicitly with `--pipeline v4.1`. See [V41.md](V41.md) for timing details.

## Layout

| path | what |
|---|---|
| `src/npp/sim.py` | on-the-fly simulator: the training prior. 15 periodic classes, 10 aperiodic, 7 survey cadences, chromatic signals, realistic noise. `NPP_SIM_VERSION=2` adds pulsator/contact-binary curvature cues; `=3` adds asymmetric ellipsoidals, the RV Tau period-convention rule and more Gaia-like sparse red-noise/AGN nulls. |
| `src/npp/spectral.py` | Stage 1. Fused CUDA kernels (cupy RawKernel): multiband LS (offsets), per-band 1- and 3-harmonic LS, 32-bin AOV and the spectral window for a whole batch in one pass (exact 32-bit fixed-point phases), plus a segmented top-k peak kernel. Without a CUDA device (or with `backend="cpu"`) it dispatches to `spectral_cpu.py`. |
| `src/npp/spectral_cpu.py` | Stage 1 on the CPU: numba ports of the three kernels (float64, fixed-point phases resynchronised every 64 frequencies, phase recurrence in between). |
| `src/npp/pipeline.py` | Stage 2. Truth-blind candidate set (channel peaks, harmonic family, daily/yearly/window aliases), multi-band phase folds, pairwise relation features, targets. |
| `src/npp/model.py` | Stage 3. Circular-CNN fold encoder plus a relational transformer (the harmonic/alias/window pair bias is optional and off by default), GLOBAL and NONE tokens, and heads for selection, P(periodic), Δf/σ and class. |
| `src/npp/infer.py` | Stage 4 and `predict` (one model or an ensemble list). Exact multiband Fourier χ² refinement (harmonics by BIC); σ from Fisher, a night-block bootstrap, a 4-segment jackknife and the network's σ; `p_detected` = 1 − P(NONE). |
| `src/npp/v4.py` | Versioned inference functions including `predict_v43` and `predict_v42`. |
| `src/npp/refine_gpu.py`, `src/npp/moments_cuda.py`, `src/npp/normal_cuda.py` | Batched Fourier refinement, double-precision trigonometric sums and Cholesky solves. |
| `src/benchmark_v43.py`, `src/summarize_v43.py` | [Seven-survey comparison and reproduction instructions](V43.md#reproduction). |
| `src/npp/data.py` | real-data loaders: ASAS-SN benchmark, Stripe 82 RR Lyrae, ZTF, OGLE, Gaia, TESS, Rubin/LSST (best 3 of ugrizy). |
| `src/train.py` | training on the infinite simulator stream. |
| `src/eval_sim.py`, `src/eval_real.py`, `src/baselines.py`, `src/fap_baseline.py`, `src/sigma_split_test.py` | evaluation (simulated test set; real sets vs cuPeriod GLS/MHAOV/PDM/CE; Lomb-Scargle FAP; split-half σ test, `--cpu` for the numpy stage 4). |
| `src/analysis.py`, `src/make_figures.py`, `src/plot_examples.py`, `src/speed.py` | report tables, figures, throughput. |
| `src/master.ps1`, `src/final_eval.ps1`, `src/master_ens2.ps1`, `src/eval_round2.ps1`, `src/master_prod.ps1`, `src/master_prod_tail.ps1` | GPU-polite schedulers that wait for the owner's GPU jobs. Round 1: v1 resume → v2 → ablations, each evaluated. Round 2: ensemble training → full evaluation. Round 3: production model → five-survey validation (the tail script finishes the GPU-only null sets). |
| `src/refine_check.py`, `src/round2_summary.py`, `src/prod_summary.py` | GPU-vs-CPU stage-4 parity; round-2 and production model comparison tables. |
| `src/check_sim.py`, `src/check_spectral.py`, `src/check_recall.py` | development checks: simulator gallery, CUDA kernels vs a brute-force least-squares reference, candidate recall. |
| `src/check_cpu_stage1.py`, `src/run_cpu_e2e.sh`, `src/cpu_parity_gpu.ps1` | the CPU stage 1: vs brute force (`ref`), vs the CUDA kernels (`cuda`, GPU-gated by the .ps1), throughput (`speed`), and the full CPU pipeline vs the stored GPU run (`e2e`). |
| `data_scripts/`, `data/{ztf,ogle,gaia,tess,lsst}/` | validation-set builders and READMEs: ZTF DR24 (IRSA); OGLE V/I and Gaia DR3 G/BP/RP (read-only extracts from the owner's `varchive` archive); TESS from MAST via lightkurve (`tess_build.py`); Rubin LSSTCam alert photometry from the ALeRCE and Fink public APIs (`lsst_build.py crawl / match / fetch`). Targets and periods for both come from varchive's VSX spine. The ASAS-SN and Stripe 82 sets (`data/asassn`, `data/s82`) are copies of cuPeriod's benchmark datasets. |
| `src/eval_tess_lsst.ps1` | TESS/Rubin evaluation: NPP on CPU and GPU (GPU-gated), split tests, baselines, FAP, CPU-vs-GPU comparison. |
| `models/` | `npp_prod_v4.pt` for v4.3, v4.2, v4.1 and v4. The earlier v3 production model uses `npp_prod_v3.pt`. |
| `runs/` | training checkpoints, not in git: **`prod_v3/ckpt.pt` (the production model: no pair bias, simulator v3, 52k steps from scratch)**, `v1/ckpt_final.pt`, `v2ft/ckpt.pt` (round-1 final, pair bias), `ens_201`–`ens_204` (no pair bias, fine-tuned from v2), `ens_101`/`ens_102` (from scratch), `a0_full`/`a1_nopair`/`a2_noattn` (ablations). |
| `results/`, `figures/` | all evaluation outputs; `results/tables.md` collects the tables. |

## Reproduce

From the repository root, with `python` the repository's venv (`.venv/Scripts/python.exe` on
Windows). The `src/*.ps1` schedulers run these steps unattended and wait for the GPU when other
jobs hold it. Round 1:

```bash
python -u src/train.py --run runs/v1 --steps 40000 --eval-every 2000
NPP_SIM_VERSION=2 python -u src/train.py --run runs/v2ft --init runs/v1/ckpt_final.pt --steps 12000 --lr 1e-4 --warmup 300 --seed 7
python src/eval_sim.py runs/v2ft/ckpt.pt --tag v2 --batches 64
python src/baselines.py s82          # likewise s82_ugr, s82_r, asassn; ztf --periodic-only --methods GLS,PDM,CE
python src/fap_baseline.py ztf       # likewise asassn, asassn_shuf, s82, s82_shuf
python src/eval_real.py runs/v2ft/ckpt.pt ztf --tag v2   # likewise the other sets
python src/sigma_split_test.py results/npp_v2_ztf.parquet ztf
python src/analysis.py v2 v1 a0 a1 a2 > results/tables.md
python src/make_figures.py --tag v2
```

The production model (round 3), trained and validated by `src/master_prod.ps1`:

```bash
NPP_SIM_VERSION=3 python -u src/train.py --run runs/prod_v3 --steps 52000 --eval-every 4000 --seed 31 --workers 6
NPP_SIM_VERSION=3 python src/eval_sim.py runs/prod_v3/ckpt.pt --tag prod_simv3 --batches 64
python src/eval_real.py runs/prod_v3/ckpt.pt ogle --tag prod   # likewise ztf, asassn, s82*, gaia, *_shuf
python src/sigma_split_test.py results/npp_prod_ogle.parquet ogle
python src/prod_summary.py > results/tables_prod.md
python src/export_weights.py runs/prod_v3/ckpt.pt models/npp_prod_v3.pt
```

TESS and Rubin (REPORT §13) are run by `src/eval_tess_lsst.ps1`.
