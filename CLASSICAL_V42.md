# NPP v4.2 versus classical period searches

[Full results and configuration](results/classical_v42.md) · [Repeated timings](results/classical_v42_repeat.json)

![Seven-survey recovery and time](figures/classical_v42.png)

## Results

NPP v4.2 led exact period recovery on all seven surveys and had the shortest
total inference time for this workload. PDM led exact recovery among the
classical methods. GLS was the fastest classical method on each survey.

| Method | Within 1% | Recovery | Total seconds | Mean ms/curve | Time relative to NPP |
|---|---:|---:|---:|---:|---:|
| NPP v4.2 | 3,387 | 79.15% | 102.24 | 23.89 | 1.00× |
| GLS | 2,569 | 60.04% | 187.93 | 43.92 | 1.84× |
| MHAOV | 2,576 | 60.20% | 4,200.89 | 981.75 | 41.09× |
| PDM | 2,719 | 63.54% | 768.03 | 179.49 | 7.51× |
| Conditional entropy | 2,531 | 59.15% | 585.23 | 136.77 | 5.72× |

- **Recovery.** NPP recovered 668 additional periods over PDM, a difference
  of 15.61 percentage points. It gained 787 and lost 119 on the common sample.
  Allowing harmonic matches shrank the gap to 4.30 points (83.45% vs 79.15%).
  NPP's exact hits and misses agreed star by star with the earlier v4.2 run.
- **Speed.** NPP led on ZTF, ASAS-SN, Stripe 82, OGLE and Gaia. GLS ran
  5.07× as fast on TESS and 1.86× as fast on Rubin. Those surveys also had the
  smallest median grids. For TESS, GLS recovered 186 periods against NPP's
  329. For Rubin, GLS recovered 25 against NPP's 67.
- **Small batches.** In three rotated rounds on eight stars per survey,
  GLS had the lowest median time on ZTF, ASAS-SN, Gaia, TESS and Rubin.
  NPP led on Stripe 82 and OGLE. The ASAS-SN medians were close at 86.48 ms
  for GLS and 88.35 ms for NPP, with overlapping ranges. Sample composition
  and host load varied between the full and eight-star measurements.
- **Coverage.** Ten Rubin inputs had too few eligible observations for at
  least one classical method. MHAOV skipped seven, PDM ten and CE nine.
  NPP and GLS returned periods on all inputs. Restricting the comparison to
  the 4,269 common stars gave NPP 79.3% and PDM 63.7%. The ordering of all
  five methods stayed the same.
- **Interpretation.** These measurements compare the released NPP pipeline
  against the stock cuPeriod calls in the script. They include differences
  in batching, CPU overhead and output products. A survey's grid size, the
  number of observations and machine load all affect timing.

### Comparison with earlier CPU baselines

The GPU run includes all four methods for ZTF. The earlier CPU archive
omitted ZTF MHAOV. Among 15,961 overlapping star–method pairs, ten
exact-match decisions differed. PDM gained one match on Gaia and lost one
on OGLE. CE gained two and lost six on OGLE. GLS and MHAOV matched their
earlier results on the 1% criterion. The GPU and archived CPU runs differ in
backend and grid construction. The main tables use only fresh GPU runs.

## What was measured

Each method searched the same 4,279 real light curves with catalogue periods
from the seven [validation sets](README.md). The 803 real nulls and all
shuffled or supplementary samples are excluded. This gives accuracy and
throughput the same denominator. The earlier [four-version comparison](V42.md)
included those 803 real nulls in timing. These surveys informed development,
so the comparison is retrospective.

- **Period recovery.** A success requires the single top period to have
  absolute relative error at most 1%. There is no detection threshold or
  harmonic allowance in the primary score. The supplementary harmonic score
  also credits ratios of 1/2, 2, 1/3, 3, 2/3 and 3/2.
- **Input.** All methods receive the survey loader's bands, epochs, values
  and errors. NPP sees only wavelength and search information in addition to
  those measurements. Catalogue labels, periods and detection flags are removed
  before inference. Each method handles weighting and sparse bands according
  to its own estimator.
- **Grid.** With time span T in days, the first frequency is 0.5/T and the
  spacing is 1/(5T). The last bin is the first at or above the survey limit.
  This includes the final bin of NPP's native grid. The older standalone
  `src/baselines.py` stops just below that limit. The upper frequency is
  23.5 cycles/day for TESS, 25 for Stripe 82 and 50 elsewhere.
- **NPP.** The released v4 checkpoint runs through `predict_v42`, using
  batches of up to 64, up to five primary modes, 30 bootstrap draws, four
  jackknife segments and up to two secondaries. Its elapsed time includes
  alternate views and continuous frequency refinement. The top period can
  lie between grid samples.
- **Classical methods.** cuPeriod 1.4.0's `periodogram` and `best_period()`
  return the top grid period. GLS uses the floating-mean model with offsets
  per band and cuFINUFFT. MHAOV uses three harmonics. PDM uses ten phase
  bins and three covers. Conditional entropy (CE) uses ten phase and ten
  magnitude bins. These three run through CuPy. All four use native
  multiband handling. No catalogue-guided search or extra period refinement
  is applied. Differences therefore include each pipeline's peak selection
  and refinement strategy.
- **Coverage.** A skipped or nonfinite period counts as a miss. The common
  comparison retains only stars with valid periods from all methods. The
  run records each skipped input and reason. Unexpected backend or execution
  errors abort the run.
- **Speed.** One warmed pass on a GeForce RTX 5070 Ti measures synchronized
  wall-clock time from in-memory input to period estimates. It includes
  method-specific preparation, grid generation, CPU work, host/device transfers,
  search and peak extraction. It excludes loading, warm-up, scoring and file
  writes. The NPP batch measurement is divided by the number of inputs.
  Classical calls run one star at a time in one process on the same GPU,
  rotating method order by star. The comparison describes these implementations
  and call patterns. It does not establish a hardware-independent speed ranking.
  Other CPU jobs were active, particularly during Rubin and TESS.
- **Timing check.** Eight stars per survey were drawn from the common sample
  using seed 4217, one per stratum of grid size times observation count.
  Every method ran three times in rotated order. The recorded medians and
  ranges characterize smaller batches and are kept separate from full-survey
  throughput.

## Reproduction

Use the [project environment and seven prepared data sets](README.md).
The following PowerShell commands use the GPU and baseline extras. The
cuFINUFFT wheel is installed under the ignored `runs/` directory and exposed
only to this environment. The release model is unchanged.

```powershell
uv sync --extra gpu --extra baselines
$py = ".venv/Scripts/python.exe"
uv pip install --python $py --target runs/classical_cuda_deps --no-deps cufinufft==2.5.1
$env:PYTHONPATH="src;runs/classical_cuda_deps"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="4"
& $py -u src/benchmark_classical_v42.py
& $py -u src/repeat_classical_v42.py
& $py src/summarize_classical_v42.py --repeat results/classical_v42_repeat.json
& $py -m unittest discover -s tests -v
```

The main command saves paired per-star periods, reference values, measurement
counts, grid sizes, timings and exclusion reasons under `runs/classical_v42/`.
For NPP the stored seconds column is the amortized survey time per curve.
Use `--resume` to recover an interrupted run with the same data, code and
configuration. A partial survey cannot enter the final report.
