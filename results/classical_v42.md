# NPP v4.2 and four classical period searches

Each search received the same observations. The primary score counts the top period within 1% of the catalogue. A missing period counts as a miss. CE denotes conditional entropy. Pooled rows count each star once. No detection cut is applied.

## Catalogue period recovery, hits (%)

| Survey | N | NPP v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|
| ZTF | 1155 | 870 (75.3) | 680 (58.9) | 643 (55.7) | 697 (60.3) | 694 (60.1) |
| ASAS-SN | 126 | 98 (77.8) | 76 (60.3) | 82 (65.1) | 90 (71.4) | 86 (68.3) |
| Stripe 82 | 100 | 95 (95.0) | 66 (66.0) | 92 (92.0) | 92 (92.0) | 80 (80.0) |
| OGLE | 1200 | 1,106 (92.2) | 811 (67.6) | 847 (70.6) | 858 (71.5) | 811 (67.6) |
| Gaia | 1100 | 822 (74.7) | 725 (65.9) | 669 (60.8) | 721 (65.5) | 635 (57.7) |
| TESS | 458 | 329 (71.8) | 186 (40.6) | 211 (46.1) | 232 (50.7) | 210 (45.9) |
| Rubin LSSTCam | 140 | 67 (47.9) | 25 (17.9) | 32 (22.9) | 29 (20.7) | 15 (10.7) |
| **Pooled** | 4279 | 3,387 (79.2) | 2,569 (60.0) | 2,576 (60.2) | 2,719 (63.5) | 2,531 (59.1) |

## Mean time per input in milliseconds

| Survey | N | NPP v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|
| ZTF | 1155 | 28.61 | 47.73 | 1946.05 | 307.21 | 222.33 |
| ASAS-SN | 126 | 26.08 | 56.64 | 912.46 | 136.82 | 102.80 |
| Stripe 82 | 100 | 11.83 | 28.12 | 178.74 | 126.06 | 98.42 |
| OGLE | 1200 | 16.12 | 83.73 | 1275.74 | 242.76 | 198.95 |
| Gaia | 1100 | 7.10 | 12.84 | 108.07 | 68.32 | 49.54 |
| TESS | 458 | 76.64 | 15.10 | 360.29 | 33.01 | 24.07 |
| Rubin LSSTCam | 140 | 17.70 | 9.52 | 39.95 | 12.63 | 9.90 |
| **Pooled** | 4279 | 23.89 | 43.92 | 981.75 | 179.49 | 136.77 |

## Full workload

| Method | Valid periods | Exact hits | Time (s) | Curves/s | Method time / NPP time |
|---|---|---|---|---|---|
| NPP v4.2 | 4279 | 3387 | 102.24 | 41.85 | 1.00× |
| GLS | 4279 | 2569 | 187.93 | 22.77 | 1.84× |
| MHAOV | 4272 | 2576 | 4200.89 | 1.02 | 41.09× |
| PDM | 4269 | 2719 | 768.03 | 5.57 | 7.51× |
| CE | 4270 | 2531 | 585.23 | 7.31 | 5.72× |

Times include all attempted inputs, including skips due to too few observations. A ratio above one means NPP finished sooner. NPP times are measured per survey batch and divided by the input count. These measurements describe batch throughput. Other CPU work was active on the desktop, particularly during Rubin and TESS.

## Small batches, median ms per curve (range)

| Survey | NPP v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|
| ZTF | 99.72 (95.41–123.89) | 78.05 (71.65–88.87) | 2113.57 (1999.03–2118.99) | 347.38 (316.90–367.47) | 280.14 (266.35–289.35) |
| ASAS-SN | 88.35 (75.15–95.34) | 86.48 (34.17–90.21) | 1037.66 (944.48–1076.30) | 163.68 (155.11–171.01) | 130.35 (113.83–137.77) |
| Stripe 82 | 28.39 (27.78–33.13) | 52.02 (42.06–56.60) | 235.70 (221.82–245.61) | 162.44 (153.89–185.88) | 139.11 (131.75–148.34) |
| OGLE | 51.10 (49.41–53.12) | 91.11 (84.42–97.98) | 826.48 (822.27–869.09) | 239.02 (231.70–243.84) | 194.86 (194.83–205.71) |
| Gaia | 51.77 (48.53–76.16) | 35.77 (35.36–40.56) | 197.45 (197.36–230.98) | 104.19 (97.17–109.36) | 80.03 (78.15–95.43) |
| TESS | 188.67 (170.99–228.27) | 11.49 (11.40–13.35) | 401.40 (377.88–401.47) | 34.54 (30.81–36.98) | 24.57 (24.18–26.62) |
| Rubin LSSTCam | 45.50 (41.70–50.20) | 5.07 (4.62–5.76) | 34.04 (32.14–39.58) | 10.78 (9.78–12.11) | 7.87 (6.94–8.57) |

Each method ran three times on the same 8 inputs per survey, rotating method order. One input per stratum was sampled from common valid results ordered by the product of observation count and grid length. This checks timing variability for small batches. The main throughput table uses the full surveys.

## Valid returned periods

| Survey | N | NPP v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|
| ZTF | 1155 | 1155 | 1155 | 1155 | 1155 | 1155 |
| ASAS-SN | 126 | 126 | 126 | 126 | 126 | 126 |
| Stripe 82 | 100 | 100 | 100 | 100 | 100 | 100 |
| OGLE | 1200 | 1200 | 1200 | 1200 | 1200 | 1200 |
| Gaia | 1100 | 1100 | 1100 | 1100 | 1100 | 1100 |
| TESS | 458 | 458 | 458 | 458 | 458 | 458 |
| Rubin LSSTCam | 140 | 140 | 140 | 133 | 130 | 131 |
| **Pooled** | 4279 | 4279 | 4279 | 4272 | 4269 | 4270 |

## Recovery where all five returned a period, hits (%)

| Survey | N | NPP v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|
| ZTF | 1155 | 870 (75.3) | 680 (58.9) | 643 (55.7) | 697 (60.3) | 694 (60.1) |
| ASAS-SN | 126 | 98 (77.8) | 76 (60.3) | 82 (65.1) | 90 (71.4) | 86 (68.3) |
| Stripe 82 | 100 | 95 (95.0) | 66 (66.0) | 92 (92.0) | 92 (92.0) | 80 (80.0) |
| OGLE | 1200 | 1,106 (92.2) | 811 (67.6) | 847 (70.6) | 858 (71.5) | 811 (67.6) |
| Gaia | 1100 | 822 (74.7) | 725 (65.9) | 669 (60.8) | 721 (65.5) | 635 (57.7) |
| TESS | 458 | 329 (71.8) | 186 (40.6) | 211 (46.1) | 232 (50.7) | 210 (45.9) |
| Rubin LSSTCam | 130 | 67 (51.5) | 25 (19.2) | 32 (24.6) | 29 (22.3) | 15 (11.5) |
| **Pooled** | 4269 | 3,387 (79.3) | 2,569 (60.2) | 2,576 (60.3) | 2,719 (63.7) | 2,531 (59.3) |

## Paired exact recovery on the common sample

| Baseline | NPP only | Baseline only | NPP gain (pp) | Paired p |
|---|---|---|---|---|
| GLS | 958 | 140 | +19.16 | 2.35e-150 |
| MHAOV | 918 | 107 | +19.00 | 2.33e-161 |
| PDM | 787 | 119 | +15.65 | 1.85e-121 |
| CE | 949 | 93 | +20.05 | 2.71e-179 |

The two-sided exact McNemar test uses only discordant results on common stars. These comparisons are descriptive. They do not account for development on these surveys, shared sources across catalogues or multiple comparisons.

## Recovery allowing harmonic matches (%)

| Survey | N | NPP v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|
| ZTF | 1155 | 79.7 | 76.8 | 76.3 | 75.9 | 76.4 |
| ASAS-SN | 126 | 88.1 | 77.8 | 81.7 | 82.5 | 80.2 |
| Stripe 82 | 100 | 96.0 | 66.0 | 93.0 | 93.0 | 83.0 |
| OGLE | 1200 | 97.2 | 91.7 | 92.3 | 92.8 | 89.3 |
| Gaia | 1100 | 76.3 | 72.9 | 74.3 | 73.4 | 65.1 |
| TESS | 458 | 79.0 | 71.6 | 69.9 | 73.6 | 71.0 |
| Rubin LSSTCam | 140 | 54.3 | 37.1 | 42.9 | 40.0 | 30.7 |
| **Pooled** | 4279 | 83.5 | 77.9 | 79.0 | 79.2 | 75.3 |

Harmonic matches use the same 1% tolerance around period ratios 1, 1/2, 2, 1/3, 3, 2/3 and 3/2. Missing periods remain misses.

## Search workload

| Survey | Stars | Median measurements | Median grid size | Upper frequency (cycles/day) |
|---|---|---|---|---|
| ZTF | 1155 | 1,504.0 | 687,441.0 | 50 |
| ASAS-SN | 126 | 875.5 | 566,629.5 | 50 |
| Stripe 82 | 100 | 170.5 | 415,129.0 | 25 |
| OGLE | 1200 | 393.5 | 568,728.0 | 50 |
| Gaia | 1100 | 202.0 | 240,821.0 | 50 |
| TESS | 458 | 2,228.5 | 28,501.5 | 23.5 |
| Rubin LSSTCam | 140 | 299.5 | 34,340.5 | 50 |

## Run configuration

```json
{
  "gpu": "NVIDIA GeForce RTX 5070 Ti",
  "runtime": 12090,
  "driver": 13040,
  "torch": "2.11.0+cu128",
  "cupy": "14.3.0",
  "cuperiod": "1.4.0",
  "cufinufft": "2.5.1",
  "numpy": "2.5.5",
  "weights": "29a11ccadf686be84136228a755c77e2872acabe0ecd36d800a4f6e7e52074e4",
  "settings": {
    "GLS": {
      "device": "auto",
      "precision": "auto",
      "minimum_frequency": null,
      "maximum_frequency": null,
      "nyquist_factor": 5,
      "samples_per_peak": 5,
      "fit_mean": true,
      "mb_model": "offsets",
      "mb_nterms_base": 1,
      "mb_nterms_band": 1,
      "mb_reg_base": null,
      "mb_reg_band": 1e-06,
      "mb_regularize_by_trace": true,
      "mb_fap_bootstrap": 0,
      "mb_fap_seed": 0,
      "n_peaks": 10,
      "peak_separation_rayleigh": 3.0,
      "fap_method": "baluev",
      "min_detections": 10,
      "backend": "auto",
      "nufft_eps": 1e-09,
      "direct_freq_batch": 4096,
      "downsample_points": 2000
    },
    "MHAOV": {
      "device": "auto",
      "precision": "auto",
      "minimum_frequency": null,
      "maximum_frequency": null,
      "nyquist_factor": 5,
      "samples_per_peak": 5,
      "n_harmonics": 3,
      "n_peaks": 10,
      "peak_separation_rayleigh": 3.0,
      "min_detections": 20,
      "backend": "auto",
      "batch_periods": 0,
      "downsample_points": 2000
    },
    "PDM": {
      "device": "auto",
      "precision": "auto",
      "minimum_frequency": null,
      "maximum_frequency": null,
      "nyquist_factor": 5,
      "samples_per_peak": 5,
      "n_bins": 10,
      "n_covers": 3,
      "n_peaks": 10,
      "peak_separation_rayleigh": 3.0,
      "min_detections": 20,
      "backend": "auto",
      "batch_periods": 2048,
      "downsample_points": 2000
    },
    "CE": {
      "device": "auto",
      "precision": "auto",
      "minimum_frequency": null,
      "maximum_frequency": null,
      "nyquist_factor": 5,
      "samples_per_peak": 5,
      "n_phase_bins": 10,
      "n_mag_bins": 10,
      "n_peaks": 10,
      "peak_separation_rayleigh": 3.0,
      "min_detections": 20,
      "backend": "auto",
      "batch_periods": 1024,
      "downsample_points": 2000
    }
  },
  "backends": {
    "GLS": "cufinufft",
    "MHAOV": "cupy",
    "PDM": "cupy",
    "CE": "cupy"
  },
  "n_boot": 30,
  "batch_size": 64,
  "threads": {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "4"
  }
}
```
