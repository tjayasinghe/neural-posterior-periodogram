# Paired comparison of NPP v3, v4 and v4.1

Each version ran on the same survey inputs with catalogue fields hidden. The first table counts top periods within 1% of the catalogue, regardless of detection. The Mira subset is already included in OGLE. Gains and losses compare v4.1 to v4.

## Period recovery

| Survey | N | v3 hits (%) | v4 hits (%) | v4.1 hits (%) | Gained / lost |
|---|---|---|---|---|---|
| ZTF | 1155 | 860 (74.5) | 870 (75.3) | 869 (75.2) | 0 / 1 |
| ASAS-SN | 126 | 96 (76.2) | 98 (77.8) | 98 (77.8) | 0 / 0 |
| Stripe 82 | 100 | 95 (95.0) | 95 (95.0) | 95 (95.0) | 0 / 0 |
| OGLE | 1200 | 1102 (91.8) | 1100 (91.7) | 1106 (92.2) | 6 / 0 |
| Gaia | 1100 | 800 (72.7) | 821 (74.6) | 819 (74.5) | 1 / 3 |
| TESS | 458 | 314 (68.6) | 329 (71.8) | 329 (71.8) | 0 / 0 |
| Rubin LSSTCam | 140 | 59 (42.1) | 67 (47.9) | 67 (47.9) | 0 / 0 |
| **All** | 4279 | 3326 (77.7) | 3380 (79.0) | 3383 (79.1) | 7 / 4 |
| OGLE Miras only | 100 | 86 (86.0) | 81 (81.0) | 87 (87.0) | 6 / 0 |

## Inference time in milliseconds per light curve

| Survey | N | v3 | v4 | v4.1 | Speedup vs v4 | Time saved |
|---|---|---|---|---|---|---|
| ZTF | 1558 | 25.46 | 46.69 | 24.31 | 1.92× | +47.9% |
| ASAS-SN | 126 | 24.93 | 36.50 | 20.10 | 1.82× | +44.9% |
| Stripe 82 | 100 | 5.77 | 14.78 | 6.23 | 2.37× | +57.9% |
| OGLE | 1200 | 52.59 | 75.12 | 15.63 | 4.81× | +79.2% |
| Gaia | 1500 | 6.94 | 11.52 | 5.30 | 2.17× | +54.0% |
| TESS | 458 | 45.55 | 69.23 | 45.50 | 1.52× | +34.3% |
| Rubin LSSTCam | 140 | 11.25 | 21.27 | 9.38 | 2.27× | +55.9% |
| **All** | 5082 | 27.42 | 43.47 | 17.69 | 2.46× | +59.3% |

Full real-input times were 139.33 s for v3, 220.93 s for v4 and 89.88 s for v4.1. This includes real nulls and excludes shuffled controls, loading, warm-up, split checks and scoring. These are single passes on a shared desktop. The two baseline models ran together in a separate process from v4.1. The speedups are ratios of elapsed times, with no adjustment for hardware load.

## Exact and detected / harmonic match / recall across views (%)

| Survey | N | v3 | v4 | v4.1 |
|---|---|---|---|---|
| ZTF | 1155 | 73.9 / 79.0 / 89.1 | 74.8 / 79.7 / 89.5 | 74.7 / 79.6 / 89.5 |
| ASAS-SN | 126 | 76.2 / 86.5 / 92.1 | 77.8 / 88.1 / 92.9 | 77.8 / 88.1 / 92.9 |
| Stripe 82 | 100 | 95.0 / 96.0 / 100.0 | 95.0 / 96.0 / 100.0 | 95.0 / 96.0 / 100.0 |
| OGLE | 1200 | 91.3 / 97.0 / 98.8 | 91.2 / 96.8 / 98.8 | 91.7 / 97.2 / 98.8 |
| Gaia | 1100 | 66.6 / 74.4 / 91.3 | 70.2 / 76.2 / 91.7 | 70.0 / 76.0 / 91.7 |
| TESS | 458 | 65.9 / 75.8 / 87.1 | 69.4 / 79.0 / 91.0 | 69.4 / 79.0 / 91.0 |
| Rubin LSSTCam | 140 | 39.3 / 47.1 / 67.9 | 46.4 / 54.3 / 76.4 | 46.4 / 54.3 / 76.4 |

Detection uses p_detected > 0.5. Recall uses half a frequency resolution element or 1% relative frequency with the original time span.

## Detection AUC / number of false positives

| Survey | Null | N | v3 | v4 | v4.1 |
|---|---|---|---|---|---|
| ZTF | const | 208 | 0.9520 / 6 | 0.9510 / 6 | 0.9511 / 6 |
| ZTF | qso | 195 | 0.9877 / 0 | 0.9885 / 0 | 0.9885 / 0 |
| ASAS-SN | shuffled | 126 | 0.9943 / 0 | 0.9926 / 1 | 0.9926 / 1 |
| Stripe 82 | shuffled | 100 | 1.0000 / 0 | 1.0000 / 0 | 1.0000 / 0 |
| OGLE | shuffled | 1200 | 0.9948 / 11 | 0.9944 / 10 | 0.9944 / 10 |
| Gaia | agn | 200 | 0.9132 / 1 | 0.9326 / 1 | 0.9327 / 1 |
| Gaia | const | 200 | 0.9150 / 1 | 0.9410 / 1 | 0.9410 / 1 |
| TESS | shuffled | 458 | 0.9844 / 0 | 0.9918 / 1 | 0.9918 / 1 |
| Rubin LSSTCam | shuffled | 140 | 0.9864 / 0 | 0.9727 / 1 | 0.9728 / 1 |

## Split consistency, median absolute z / fraction within two sigma (%)

| Survey | N | v3 | v4 | v4.1 |
|---|---|---|---|---|
| ZTF | 620 | 0.98 / 76.1 | 0.79 / 82.1 | 0.78 / 82.1 |
| ASAS-SN | 96 | 0.61 / 93.8 | 0.45 / 93.8 | 0.43 / 93.8 |
| Stripe 82 | 95 | 0.45 / 94.7 | 0.40 / 94.7 | 0.40 / 94.7 |
| OGLE | 551 | 0.79 / 79.5 | 0.69 / 82.9 | 0.70 / 82.8 |
| Gaia | 789 | 0.51 / 91.9 | 0.41 / 92.8 | 0.41 / 92.6 |
| TESS | 312 | 1.22 / 65.4 | 0.80 / 76.6 | 0.79 / 77.6 |
| Rubin LSSTCam | 55 | 0.43 / 85.5 | 0.44 / 89.1 | 0.38 / 89.1 |

The same raw halves of common correct stars are seeded at the v3 full-data frequency. This isolates local refinement using identical initial Fourier solutions, bootstrap draws and jackknife widths. It excludes mode selection and neural widths.

## Classes whose match counts changed relative to v4

| Survey | Class | Gained | Lost |
|---|---|---|---|
| ZTF | Mira | 0 | 1 |
| OGLE | MIRA | 6 | 0 |
| Gaia | LPV_MIRA | 1 | 3 |

## Run configuration

```json
{
  "device": "cuda",
  "n_boot": 30,
  "torch": "2.11.0+cu128",
  "gpu": "NVIDIA GeForce RTX 5070 Ti",
  "weights": {
    "v3": "6a811e92e7e152bc72af43cbcffaf0c87c8b81f65439dd7041e358c27e63bd59",
    "v4": "29a11ccadf686be84136228a755c77e2872acabe0ecd36d800a4f6e7e52074e4"
  }
}
```
