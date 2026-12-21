# NPP v4 vs v3

Recovery uses the top period within 1% of the catalogue, regardless of detection. The two-sided exact McNemar test uses discordant stars. P-values are exploratory, without adjustment for multiple comparisons or development on these data.

## Catalogue period recovery

| Survey | N | v3 hits (%) | v4 hits (%) | Δ pp | Gained / lost | Paired p |
|---|---|---|---|---|---|---|
| ztf | 1155 | 860 (74.5) | 870 (75.3) | +0.87 | 14 / 4 | 0.0309 |
| asassn | 126 | 96 (76.2) | 98 (77.8) | +1.59 | 2 / 0 | 0.5 |
| s82 | 100 | 95 (95.0) | 95 (95.0) | +0.00 | 0 / 0 | 1 |
| ogle | 1200 | 1102 (91.8) | 1100 (91.7) | -0.17 | 9 / 11 | 0.824 |
| gaia | 1100 | 801 (72.8) | 821 (74.6) | +1.82 | 25 / 5 | 0.000325 |
| tess | 458 | 316 (69.0) | 329 (71.8) | +2.84 | 15 / 2 | 0.00235 |
| lsst | 140 | 59 (42.1) | 67 (47.9) | +5.71 | 8 / 0 | 0.00781 |
| **All** | 4279 | 3329 (77.8) | 3380 (79.0) | +1.19 | 73 / 22 | 1.46e-07 |

## Subsets

| Survey | N | v3 hits (%) | v4 hits (%) | Δ pp | Gained / lost | Paired p |
|---|---|---|---|---|---|---|
| ztf gold | 551 | 519 (94.2) | 520 (94.4) | +0.18 | 3 / 2 | 1 |
| gaia gold | 543 | 507 (93.4) | 515 (94.8) | +1.47 | 8 / 0 | 0.00781 |
| TESS QLP | 129 | 78 (60.5) | 92 (71.3) | +10.85 | 14 / 0 | 0.000122 |
| TESS SPOC | 155 | 122 (78.7) | 121 (78.1) | -0.65 | 0 / 1 | 1 |
| TESS TESS-SPOC | 174 | 116 (66.7) | 116 (66.7) | +0.00 | 1 / 1 | 1 |

## Selection and detection (%)

| Survey | v3 recall | v4 any view | v4 chosen | v4 raw exact | Harmonic 3 / 4 | Detected 3 / 4 | Exact and detected 3 / 4 |
|---|---|---|---|---|---|---|---|
| ztf | 89.1 | 89.5 | 89.2 | 74.9 | 79.0 / 79.7 | 90.7 / 91.3 | 73.9 / 74.8 |
| asassn | 92.1 | 92.9 | 92.9 | 76.2 | 86.5 / 88.1 | 91.3 / 92.1 | 76.2 / 77.8 |
| s82 | 100.0 | 100.0 | 100.0 | 95.0 | 96.0 / 96.0 | 100.0 / 100.0 | 95.0 / 95.0 |
| ogle | 98.8 | 98.8 | 98.8 | 92.1 | 97.0 / 96.8 | 98.2 / 98.2 | 91.3 / 91.2 |
| gaia | 91.3 | 91.7 | 91.4 | 73.3 | 74.5 / 76.2 | 75.8 / 79.3 | 66.6 / 70.2 |
| tess | 87.1 | 91.0 | 89.5 | 68.8 | 76.4 / 79.0 | 83.0 / 86.7 | 66.4 / 69.4 |
| lsst | 67.9 | 76.4 | 69.3 | 42.1 | 47.1 / 54.3 | 52.9 / 65.0 | 39.3 / 46.4 |

Recall uses the original time span and the project's frequency rule of half a resolution element or 1% relative frequency. Raw exact isolates the fine-tuned network with the original Fourier refinement. Detection uses p_detected > 0.5.

## Null controls

| Survey | Null | N | v3 AUC | v3 FP (%) | v4 AUC | v4 FP (%) |
|---|---|---|---|---|---|---|
| ztf | const | 208 | 0.9520 | 6 (2.9) | 0.9510 | 6 (2.9) |
| ztf | qso | 195 | 0.9877 | 0 (0.0) | 0.9885 | 0 (0.0) |
| asassn | shuffled | 126 | 0.9943 | 0 (0.0) | 0.9926 | 1 (0.8) |
| s82 | shuffled | 100 | 1.0000 | 0 (0.0) | 1.0000 | 0 (0.0) |
| ogle | shuffled | 1200 | 0.9948 | 11 (0.9) | 0.9944 | 10 (0.8) |
| gaia | agn | 200 | 0.9132 | 1 (0.5) | 0.9326 | 1 (0.5) |
| gaia | const | 200 | 0.9150 | 1 (0.5) | 0.9410 | 1 (0.5) |
| tess | shuffled | 458 | 0.9844 | 0 (0.0) | 0.9918 | 1 (0.2) |
| lsst | shuffled | 140 | 0.9864 | 0 (0.0) | 0.9727 | 1 (0.7) |

## Local fit consistency on common correct stars

| Survey | N | v3 median abs z | <1 (%) | <2 (%) | v4 median abs z | <1 (%) | <2 (%) |
|---|---|---|---|---|---|---|---|
| ztf | 620 | 0.98 | 50.8 | 76.1 | 0.79 | 58.9 | 82.1 |
| asassn | 96 | 0.61 | 69.8 | 93.8 | 0.45 | 78.1 | 93.8 |
| s82 | 95 | 0.45 | 75.8 | 94.7 | 0.40 | 80.0 | 94.7 |
| ogle | 551 | 0.79 | 58.4 | 79.5 | 0.69 | 63.2 | 82.9 |
| gaia | 790 | 0.51 | 75.4 | 91.6 | 0.41 | 78.0 | 92.7 |
| tess | 314 | 1.19 | 43.0 | 66.2 | 0.81 | 57.6 | 77.1 |
| lsst | 55 | 0.41 | 74.5 | 85.5 | 0.44 | 78.2 | 89.1 |

Both local fits use the raw halves seeded at the v3 full period, each with at least ten points per band. The v3 width is the maximum of Fisher, bootstrap and jackknife widths. The v4 fit adds the Student-t fit and the evolution term. This measures consistency within a selected mode. It excludes the class-dependent neural width and mode selection.

## v4 diagnostic counts for catalogue sources

| Survey | Trimmed | Binned | Robust fits | Drift | Leading pair has orbit | Secondary detections |
|---|---|---|---|---|---|---|
| ztf | 1 | 318 | 1052 | 350 | 239 | 91 |
| asassn | 1 | 12 | 115 | 15 | 37 | 7 |
| s82 | 0 | 0 | 100 | 16 | 0 | 1 |
| ogle | 1 | 11 | 1171 | 203 | 229 | 18 |
| gaia | 36 | 0 | 866 | 88 | 72 | 31 |
| tess | 18 | 0 | 396 | 144 | 126 | 66 |
| lsst | 0 | 86 | 91 | 5 | 37 | 2 |

Counts describe algorithm outputs. Catalogue truth here is only for the primary period.

## Inference milliseconds per source

| Survey | N incl. real nulls | v3 | v4 |
|---|---|---|---|
| ztf | 1558 | 25.91 | 44.23 |
| asassn | 126 | 26.34 | 36.11 |
| s82 | 100 | 5.54 | 15.74 |
| ogle | 1200 | 56.00 | 73.95 |
| gaia | 1500 | 5.89 | 11.09 |
| tess | 458 | 40.60 | 64.71 |
| lsst | 140 | 11.75 | 18.32 |

One warmed pass, excluding data loading, shuffled sets and split checks. Times depend on load and hardware.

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

## Catalogue matches by class

| Survey | Type | N | v3 | v4 weights only | v4 full | Gained | Lost |
|---|---|---|---|---|---|---|---|
| ztf | BYDra | 104 | 52 | 54 | 55 | 3 | 0 |
| ztf | Cep-I | 103 | 100 | 101 | 101 | 1 | 0 |
| ztf | Cep-II | 105 | 97 | 97 | 96 | 1 | 2 |
| ztf | DSCT | 106 | 101 | 101 | 101 | 0 | 0 |
| ztf | EA | 106 | 100 | 100 | 101 | 1 | 0 |
| ztf | EW | 105 | 101 | 101 | 101 | 0 | 0 |
| ztf | Mira | 106 | 16 | 16 | 17 | 1 | 0 |
| ztf | RRab | 106 | 106 | 106 | 106 | 0 | 0 |
| ztf | RRc | 105 | 104 | 104 | 104 | 0 | 0 |
| ztf | RSCVn | 103 | 62 | 64 | 65 | 3 | 0 |
| ztf | SR | 106 | 21 | 21 | 23 | 4 | 2 |
| asassn | ACEP | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ACEP: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ACEPS | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ACV | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | BY | 14 | 7 | 7 | 8 | 1 | 0 |
| asassn | BY+UV | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | CEP | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | CWA | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | CWB | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | DCEP | 7 | 7 | 7 | 7 | 0 | 0 |
| asassn | DCEP: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | DCEPS | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | DCEPS: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | DSCT | 7 | 7 | 7 | 7 | 0 | 0 |
| asassn | DSCTr | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | DSCT|DSCTr | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | DSCT|DSCTr|EC | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | DSCT|EC | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | DSCT|EC|ESD | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | DSCT|GDOR|SXPHE | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | DSCT|RRC|EC|ESD | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | E | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | EA | 6 | 3 | 3 | 3 | 0 | 0 |
| asassn | EA/D | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EA/DM | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EA/DS | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EA/RS | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EA/SD | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EA/SD: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EA|EB | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EB | 2 | 2 | 2 | 2 | 0 | 0 |
| asassn | EB: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EB|EW | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EC | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EC|ESD | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EC|RRC | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ED | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | ED|ESD | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ESD | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ESD|EC | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EW | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EW/KW | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | EW|EA | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | HADS | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | LPV | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | M | 12 | 5 | 5 | 6 | 1 | 0 |
| asassn | M: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | M|SR | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ROT | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | ROT: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RR | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRAB | 7 | 7 | 7 | 7 | 0 | 0 |
| asassn | RRAB/BL | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRAB/BL: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRAB: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRAB|EC | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRAB|EC|ESD | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | RRAB|ESD|ED | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | RRC | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRC/BL | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRC: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRC|DSCT | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRC|DSCT|EC | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRC|EC | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RRC|EC|ESD | 1 | 0 | 0 | 0 | 0 | 0 |
| asassn | RRD | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | RS | 4 | 3 | 3 | 3 | 0 | 0 |
| asassn | SR | 4 | 1 | 1 | 1 | 0 | 0 |
| asassn | SR: | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | SRA | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | SR|M | 1 | 1 | 1 | 1 | 0 | 0 |
| asassn | SXPHE | 1 | 1 | 1 | 1 | 0 | 0 |
| s82 | RRab | 80 | 78 | 78 | 78 | 0 | 0 |
| s82 | RRc | 20 | 17 | 17 | 17 | 0 | 0 |
| ogle | ACEP | 100 | 98 | 98 | 98 | 0 | 0 |
| ogle | DCEP_1O | 100 | 100 | 100 | 100 | 0 | 0 |
| ogle | DCEP_F | 100 | 100 | 100 | 100 | 0 | 0 |
| ogle | DSCT | 100 | 97 | 97 | 97 | 1 | 1 |
| ogle | ECL_C | 100 | 94 | 95 | 95 | 1 | 0 |
| ogle | ECL_D | 100 | 92 | 92 | 92 | 1 | 1 |
| ogle | ELL | 100 | 67 | 65 | 65 | 1 | 3 |
| ogle | MIRA | 100 | 86 | 87 | 81 | 1 | 6 |
| ogle | ROT | 100 | 81 | 82 | 83 | 2 | 0 |
| ogle | RRab | 100 | 99 | 99 | 99 | 0 | 0 |
| ogle | RRc | 100 | 97 | 99 | 99 | 2 | 0 |
| ogle | T2CEP | 100 | 91 | 91 | 91 | 0 | 0 |
| gaia | ACEP | 100 | 99 | 99 | 100 | 1 | 0 |
| gaia | DCEP_1O | 100 | 98 | 99 | 99 | 1 | 0 |
| gaia | DCEP_F | 100 | 97 | 98 | 99 | 2 | 0 |
| gaia | DSCT | 100 | 75 | 76 | 80 | 5 | 0 |
| gaia | ECL | 100 | 75 | 73 | 75 | 2 | 2 |
| gaia | LPV_MIRA | 100 | 29 | 32 | 34 | 6 | 1 |
| gaia | LPV_SR | 100 | 22 | 21 | 21 | 1 | 2 |
| gaia | ROT | 100 | 17 | 17 | 17 | 0 | 0 |
| gaia | RRab | 100 | 94 | 95 | 100 | 6 | 0 |
| gaia | RRc | 100 | 99 | 99 | 99 | 0 | 0 |
| gaia | T2CEP | 100 | 96 | 97 | 97 | 1 | 0 |
| tess | DCEP | 40 | 34 | 33 | 33 | 0 | 1 |
| tess | DSCT | 40 | 22 | 21 | 23 | 2 | 1 |
| tess | EA | 40 | 34 | 34 | 34 | 0 | 0 |
| tess | EB | 40 | 28 | 28 | 31 | 3 | 0 |
| tess | ELL | 40 | 29 | 29 | 29 | 0 | 0 |
| tess | EW | 40 | 38 | 38 | 38 | 0 | 0 |
| tess | HADS | 40 | 37 | 37 | 38 | 1 | 0 |
| tess | ROT | 40 | 9 | 9 | 9 | 0 | 0 |
| tess | RRAB | 40 | 36 | 36 | 40 | 4 | 0 |
| tess | RRC | 40 | 29 | 30 | 30 | 1 | 0 |
| tess | SR | 30 | 0 | 0 | 0 | 0 | 0 |
| tess | T2CEP | 28 | 20 | 20 | 24 | 4 | 0 |
| lsst | DSCT | 5 | 4 | 4 | 4 | 0 | 0 |
| lsst | EA | 7 | 1 | 1 | 1 | 0 | 0 |
| lsst | ECL | 39 | 3 | 3 | 9 | 6 | 0 |
| lsst | EW | 27 | 12 | 12 | 14 | 2 | 0 |
| lsst | ROT | 7 | 1 | 1 | 1 | 0 | 0 |
| lsst | RRab | 47 | 34 | 34 | 34 | 0 | 0 |
| lsst | RRc | 8 | 4 | 4 | 4 | 0 | 0 |
