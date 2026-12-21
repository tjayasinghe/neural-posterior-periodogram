# NPP v4.2 paired benchmark

A hit means that the top period is within 1% of the catalogue, regardless of detection. The first three tables give counts and percentages. Gains and losses compare v4.2 to v4.1 on the same stars. The three original Mira groups are part of the seven-survey evaluation.

## Period recovery across all seven surveys

| Sample | N | v3 | v4 | v4.1 | v4.2 | Gained / lost |
|---|---|---|---|---|---|---|
| ZTF | 1155 | 860 (74.5) | 870 (75.3) | 869 (75.2) | 870 (75.3) | 1 / 0 |
| ASAS-SN | 126 | 96 (76.2) | 98 (77.8) | 98 (77.8) | 98 (77.8) | 0 / 0 |
| Stripe 82 | 100 | 95 (95.0) | 95 (95.0) | 95 (95.0) | 95 (95.0) | 0 / 0 |
| OGLE | 1200 | 1102 (91.8) | 1100 (91.7) | 1106 (92.2) | 1106 (92.2) | 0 / 0 |
| Gaia | 1100 | 800 (72.7) | 821 (74.6) | 819 (74.5) | 822 (74.7) | 3 / 0 |
| TESS | 458 | 316 (69.0) | 329 (71.8) | 329 (71.8) | 329 (71.8) | 0 / 0 |
| Rubin LSSTCam | 140 | 59 (42.1) | 67 (47.9) | 67 (47.9) | 67 (47.9) | 0 / 0 |
| **Pooled** | 4279 | 3328 (77.8) | 3380 (79.0) | 3383 (79.1) | 3387 (79.2) | 4 / 0 |

## Original Mira groups in the three affected surveys

| Sample | N | v3 | v4 | v4.1 | v4.2 | Gained / lost |
|---|---|---|---|---|---|---|
| Gaia | 100 | 29 (29.0) | 34 (34.0) | 32 (32.0) | 35 (35.0) | 3 / 0 |
| ZTF | 106 | 16 (15.1) | 17 (16.0) | 16 (15.1) | 17 (16.0) | 1 / 0 |
| OGLE | 100 | 86 (86.0) | 81 (81.0) | 87 (87.0) | 87 (87.0) | 0 / 0 |
| **Pooled** | 306 | 131 (42.8) | 132 (43.1) | 135 (44.1) | 139 (45.4) | 4 / 0 |

## Independent Mira sample

| Sample | N | v3 | v4 | v4.1 | v4.2 | Gained / lost |
|---|---|---|---|---|---|---|
| Gaia | 240 | 88 (36.7) | 90 (37.5) | 88 (36.7) | 88 (36.7) | 1 / 1 |
| ZTF | 120 | 23 (19.2) | 21 (17.5) | 22 (18.3) | 22 (18.3) | 0 / 0 |
| OGLE | 240 | 206 (85.8) | 203 (84.6) | 205 (85.4) | 205 (85.4) | 0 / 0 |
| **Pooled** | 600 | 317 (52.8) | 314 (52.3) | 315 (52.5) | 315 (52.5) | 1 / 1 |

This sample is separate from all survey totals. Gained and lost counts use v4.1 as the reference. All four methods were run after fixing the v4.2 rule.

## Independent Miras, paired differences at 1%

| Sample | Reference | Gained | Lost | Difference (pp) | Paired p |
|---|---|---|---|---|---|
| Gaia | v3 | 4 | 4 | +0.00 | 1 |
| Gaia | v4 | 3 | 5 | -0.83 | 0.727 |
| Gaia | v4.1 | 1 | 1 | +0.00 | 1 |
| ZTF | v3 | 0 | 1 | -0.83 | 1 |
| ZTF | v4 | 1 | 0 | +0.83 | 1 |
| ZTF | v4.1 | 0 | 0 | +0.00 | 1 |
| OGLE | v3 | 1 | 2 | -0.42 | 1 |
| OGLE | v4 | 6 | 4 | +0.83 | 0.754 |
| OGLE | v4.1 | 0 | 0 | +0.00 | 1 |
| **Pooled** | v3 | 5 | 7 | -0.33 | 0.774 |
| **Pooled** | v4 | 10 | 9 | +0.17 | 1 |
| **Pooled** | v4.1 | 1 | 1 | +0.00 | 1 |

Two-sided exact McNemar tests use discordant stars only. The p-values are exploratory. They assume independent stars and do not adjust for multiple comparisons or clustering within the selected archive regions.

## Independent Miras, recovery at other tolerances (%)

| Sample | N | v3 | v4 | v4.1 | v4.2 |
|---|---|---|---|---|---|
| Gaia at 0.5% | 240 | 20.4 | 22.1 | 20.8 | 21.2 |
| Gaia at 1% | 240 | 36.7 | 37.5 | 36.7 | 36.7 |
| Gaia at 2% | 240 | 54.2 | 55.4 | 53.3 | 53.8 |
| Gaia at 5% | 240 | 70.8 | 70.4 | 70.8 | 70.8 |
| ZTF at 0.5% | 120 | 8.3 | 6.7 | 8.3 | 7.5 |
| ZTF at 1% | 120 | 19.2 | 17.5 | 18.3 | 18.3 |
| ZTF at 2% | 120 | 34.2 | 35.0 | 34.2 | 34.2 |
| ZTF at 5% | 120 | 68.3 | 68.3 | 69.2 | 69.2 |
| OGLE at 0.5% | 240 | 68.8 | 64.2 | 66.2 | 65.8 |
| OGLE at 1% | 240 | 85.8 | 84.6 | 85.4 | 85.4 |
| OGLE at 2% | 240 | 91.7 | 90.4 | 90.8 | 90.8 |
| OGLE at 5% | 240 | 94.2 | 93.3 | 93.3 | 93.3 |
| **Pooled** at 0.5% | 600 | 37.3 | 35.8 | 36.5 | 36.3 |
| **Pooled** at 1% | 600 | 52.8 | 52.3 | 52.5 | 52.5 |
| **Pooled** at 2% | 600 | 65.2 | 65.3 | 64.5 | 64.7 |
| **Pooled** at 5% | 600 | 79.7 | 79.2 | 79.5 | 79.5 |

## Independent Miras, median absolute relative period error

| Sample | N | v3 | v4 | v4.1 | v4.2 |
|---|---|---|---|---|---|
| Gaia | 240 | 1.72% | 1.71% | 1.83% | 1.76% |
| ZTF | 120 | 3.03% | 3.05% | 3.03% | 3.03% |
| OGLE | 240 | 0.24% | 0.32% | 0.25% | 0.25% |
| **Pooled** | 600 | 0.88% | 0.87% | 0.89% | 0.88% |

## Independent Miras, where the short-baseline rule allowed a correction

| Sample | N | v3 | v4 | v4.1 | v4.2 | Gained / lost |
|---|---|---|---|---|---|---|
| Gaia | 10 | 7 (70.0) | 7 (70.0) | 7 (70.0) | 7 (70.0) | 1 / 1 |
| ZTF | 14 | 3 (21.4) | 3 (21.4) | 3 (21.4) | 3 (21.4) | 0 / 0 |
| OGLE | 4 | 4 (100.0) | 4 (100.0) | 4 (100.0) | 4 (100.0) | 0 / 0 |

The subset above is selected by v4.2 using the observed light curves. Treat these rows as a diagnostic. The entire independent sample is the validation set.

## Seven-survey inference time, ms per light curve

| Sample | N | v3 | v4 | v4.1 | v4.2 | Speedup over v4 | Speedup over v4.1 |
|---|---|---|---|---|---|---|---|
| ZTF | 1558 | 25.07 | 40.40 | 25.29 | 25.23 | 1.60× | 1.00× |
| ASAS-SN | 126 | 23.67 | 31.90 | 19.80 | 20.75 | 1.54× | 0.95× |
| Stripe 82 | 100 | 4.99 | 10.55 | 6.82 | 7.36 | 1.43× | 0.93× |
| OGLE | 1200 | 55.94 | 83.00 | 16.74 | 16.70 | 4.97× | 1.00× |
| Gaia | 1500 | 5.65 | 11.92 | 5.33 | 5.67 | 2.10× | 0.94× |
| TESS | 458 | 41.27 | 66.62 | 44.55 | 45.66 | 1.46× | 0.98× |
| Rubin LSSTCam | 140 | 10.83 | 19.30 | 8.38 | 8.22 | 2.35× | 1.02× |
| **Pooled** | 5082 | 27.26 | 43.03 | 18.15 | 18.35 | 2.35× | 0.99× |

Total elapsed time was v3 138.55 s, v4 218.70 s, v4.1 92.24 s, v4.2 93.26 s. Times cover one warmed, synchronized inference pass on real inputs. Loading, warm-up, shuffled controls, the independent sample, scoring and uncertainty checks are excluded. V3 and v4 ran in one process. V4.1 and v4.2 ran in a second process, alternating order by survey. Small timing differences can reflect desktop load.

## Detected and exact / harmonic recovery / candidate recall (%)

| Sample | N | v3 | v4 | v4.1 | v4.2 |
|---|---|---|---|---|---|
| ZTF | 1155 | 73.9 / 79.0 / 89.1 | 74.8 / 79.7 / 89.5 | 74.7 / 79.6 / 89.5 | 74.8 / 79.7 / 89.5 |
| ASAS-SN | 126 | 76.2 / 86.5 / 92.1 | 77.8 / 88.1 / 92.9 | 77.8 / 88.1 / 92.9 | 77.8 / 88.1 / 92.9 |
| Stripe 82 | 100 | 95.0 / 96.0 / 100.0 | 95.0 / 96.0 / 100.0 | 95.0 / 96.0 / 100.0 | 95.0 / 96.0 / 100.0 |
| OGLE | 1200 | 91.3 / 97.0 / 98.8 | 91.2 / 96.8 / 98.8 | 91.7 / 97.2 / 98.8 | 91.7 / 97.2 / 98.8 |
| Gaia | 1100 | 66.6 / 74.4 / 91.3 | 70.2 / 76.2 / 91.7 | 70.0 / 76.0 / 91.7 | 70.3 / 76.3 / 91.7 |
| TESS | 458 | 66.4 / 76.4 / 87.1 | 69.4 / 79.0 / 91.0 | 69.4 / 79.0 / 91.0 | 69.4 / 79.0 / 91.0 |
| Rubin LSSTCam | 140 | 39.3 / 47.1 / 67.9 | 46.4 / 54.3 / 76.4 | 46.4 / 54.3 / 76.4 | 46.4 / 54.3 / 76.4 |
| **Pooled** | 4279 | 75.6 / 82.1 / 91.8 | 77.3 / 83.3 / 92.8 | 77.3 / 83.4 / 92.8 | 77.4 / 83.5 / 92.8 |

## Detection AUC / false positives

| Sample | N | v3 | v4 | v4.1 | v4.2 |
|---|---|---|---|---|---|
| ZTF const | 208 | 0.9521 / 6 | 0.9510 / 6 | 0.9511 / 6 | 0.9510 / 6 |
| ZTF qso | 195 | 0.9877 / 0 | 0.9885 / 0 | 0.9885 / 0 | 0.9885 / 0 |
| ASAS-SN shuffled | 126 | 0.9944 / 0 | 0.9926 / 1 | 0.9926 / 1 | 0.9926 / 1 |
| Stripe 82 shuffled | 100 | 1.0000 / 0 | 1.0000 / 0 | 1.0000 / 0 | 1.0000 / 0 |
| OGLE shuffled | 1200 | 0.9948 / 11 | 0.9944 / 10 | 0.9944 / 10 | 0.9944 / 10 |
| Gaia agn | 200 | 0.9132 / 1 | 0.9327 / 1 | 0.9326 / 1 | 0.9327 / 1 |
| Gaia const | 200 | 0.9150 / 1 | 0.9411 / 1 | 0.9410 / 1 | 0.9410 / 1 |
| TESS shuffled | 458 | 0.9844 / 0 | 0.9917 / 1 | 0.9918 / 1 | 0.9918 / 1 |
| Rubin LSSTCam shuffled | 140 | 0.9864 / 0 | 0.9727 / 1 | 0.9727 / 1 | 0.9727 / 1 |

At p_detected > 0.5 the false positives among 2,827 controls were v3 19, v4 21, v4.1 21, v4.2 21.

## Split consistency, median absolute z / within two sigma (%)

| Sample | N | v3 | v4 | v4.1 | v4.2 |
|---|---|---|---|---|---|
| ZTF | 620 | 0.98 / 76.1 | 0.79 / 82.1 | 0.78 / 82.1 | 0.78 / 82.1 |
| ASAS-SN | 96 | 0.61 / 93.8 | 0.45 / 93.8 | 0.43 / 93.8 | 0.43 / 93.8 |
| Stripe 82 | 95 | 0.45 / 94.7 | 0.40 / 94.7 | 0.40 / 94.7 | 0.40 / 94.7 |
| OGLE | 551 | 0.79 / 79.5 | 0.69 / 82.9 | 0.70 / 82.8 | 0.70 / 82.8 |
| Gaia | 789 | 0.51 / 91.9 | 0.41 / 92.8 | 0.41 / 92.6 | 0.41 / 92.8 |
| TESS | 314 | 1.21 / 65.9 | 0.81 / 77.1 | 0.79 / 78.0 | 0.79 / 78.0 |
| Rubin LSSTCam | 55 | 0.43 / 85.5 | 0.44 / 89.1 | 0.38 / 89.1 | 0.40 / 89.1 |

These are common correctly recovered stars with usable halves. All versions use the same raw observations, v3 initial frequency, Fourier solutions and resampling widths. This diagnostic isolates local fitting and excludes neural widths and mode selection.

## Runtime and file fingerprints

```json
{
  "device": "cuda",
  "n_boot": 30,
  "torch": "2.11.0+cu128",
  "gpu": "NVIDIA GeForce RTX 5070 Ti",
  "weights": {
    "v3": "6a811e92e7e152bc72af43cbcffaf0c87c8b81f65439dd7041e358c27e63bd59",
    "v4": "29a11ccadf686be84136228a755c77e2872acabe0ecd36d800a4f6e7e52074e4"
  },
  "inference": {
    "v4.py": "b45f4d738067a4ab32a50406d09da3d604cd348b2b1dab304ce13ba0c60e55ee",
    "robust.py": "4d1b8f2033dbf6f83dd3342fe1d4a4e89afdc2cb88c94d771abd8ba32893b6ba",
    "infer.py": "23c56560cb143dfdf52b9170579e8ffd0a0b6bc4667ce2beed0c2a31a3274481",
    "refine_gpu.py": "6cb398e2330a368db4f50fd0a39a30ec6d61af6dde13c855bda26ce7a2cc89c4",
    "normal_cuda.py": "d38f57f458b2f2bab59d5385c2a3f9f1866873db20ba7a232986a6e3624d7067"
  },
  "holdout": {
    "gaia": "a026ae749f394aa7f5bcda71013c51a8000875cd332ef4d4016dcc7316ff5647",
    "ztf": "7003c52304dca94e7bede3edbc34c72dbc5661bfb8aff59305579e7881a1b01e",
    "ogle": "d2bd5e1e0712eab82e37aa69958e43c7f4d4ca0a8b7bbf8e1daf29ba13a91c56",
    "selection": "2c809edb1231b47053e3aba35bb53c4086f1cb5e67fcb51a428f4573b3ce5a4c"
  }
}
```
