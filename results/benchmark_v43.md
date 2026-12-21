# NPP v4.3 benchmark

[Methods and interpretation](../V43.md) · [Round timings and checks](benchmark_v43.json)

The first pass supplies periods. An exact hit is within 1% of the catalogue period. Every input counts, including missing predictions. CE denotes conditional entropy.

## Exact recovery, hits (%)

| Survey | N | v4.3 | v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|---|
| ZTF | 1155 | 870 (75.32) | 870 (75.32) | 680 (58.87) | 643 (55.67) | 697 (60.35) | 694 (60.09) |
| ASAS-SN | 126 | 98 (77.78) | 98 (77.78) | 76 (60.32) | 82 (65.08) | 90 (71.43) | 86 (68.25) |
| Stripe 82 | 100 | 95 (95.00) | 95 (95.00) | 66 (66.00) | 92 (92.00) | 92 (92.00) | 80 (80.00) |
| OGLE | 1200 | 1,106 (92.17) | 1,106 (92.17) | 811 (67.58) | 847 (70.58) | 858 (71.50) | 811 (67.58) |
| Gaia | 1100 | 822 (74.73) | 821 (74.64) | 725 (65.91) | 669 (60.82) | 721 (65.55) | 635 (57.73) |
| TESS | 458 | 329 (71.83) | 329 (71.83) | 186 (40.61) | 211 (46.07) | 232 (50.66) | 210 (45.85) |
| Rubin LSSTCam | 140 | 67 (47.86) | 67 (47.86) | 25 (17.86) | 32 (22.86) | 29 (20.71) | 15 (10.71) |
| Pooled | 4279 | 3,387 (79.15) | 3,386 (79.13) | 2,569 (60.04) | 2,576 (60.20) | 2,719 (63.54) | 2,531 (59.15) |

## Including harmonic matches (%)

| Survey | N | v4.3 | v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|---|
| ZTF | 1155 | 79.65 | 79.65 | 76.80 | 76.28 | 75.93 | 76.36 |
| ASAS-SN | 126 | 88.10 | 88.10 | 77.78 | 81.75 | 82.54 | 80.16 |
| Stripe 82 | 100 | 96.00 | 96.00 | 66.00 | 93.00 | 93.00 | 83.00 |
| OGLE | 1200 | 97.25 | 97.25 | 91.67 | 92.33 | 92.75 | 89.33 |
| Gaia | 1100 | 76.27 | 76.18 | 72.91 | 74.27 | 73.36 | 65.09 |
| TESS | 458 | 79.04 | 79.04 | 71.62 | 69.87 | 73.58 | 70.96 |
| Rubin LSSTCam | 140 | 54.29 | 54.29 | 37.14 | 42.86 | 40.00 | 30.71 |
| Pooled | 4279 | 83.45 | 83.43 | 77.89 | 79.04 | 79.15 | 75.30 |

## Full survey, mean milliseconds per input

| Survey | N | v4.3 | v4.2 | GLS | MHAOV | PDM | CE | v4.2 / v4.3 |
|---|---|---|---|---|---|---|---|---|
| ZTF | 1155 | 23.37 | 41.23 | 47.73 | 1946.05 | 307.21 | 222.33 | 1.76× |
| ASAS-SN | 126 | 22.33 | 32.44 | 56.64 | 912.46 | 136.82 | 102.80 | 1.45× |
| Stripe 82 | 100 | 15.44 | 18.30 | 28.12 | 178.74 | 126.06 | 98.42 | 1.19× |
| OGLE | 1200 | 21.07 | 31.17 | 83.73 | 1275.74 | 242.76 | 198.95 | 1.48× |
| Gaia | 1100 | 8.67 | 10.98 | 12.84 | 108.07 | 68.32 | 49.54 | 1.27× |
| TESS | 458 | 23.37 | 49.61 | 15.10 | 360.29 | 33.01 | 24.07 | 2.12× |
| Rubin LSSTCam | 140 | 12.97 | 24.13 | 9.52 | 39.95 | 12.63 | 9.90 | 1.86× |
| Pooled | 4279 | 18.39 | 30.17 | 43.92 | 981.75 | 179.49 | 136.77 | 1.64× |

Both NPP versions ran twice in opposite order. Classical columns use the [previous full GPU pass](classical_v42.md) on the matched inputs. Pooled times weight surveys by their input counts. Host load varied.

## Paired checks, number of stars

| Survey | Gained | Lost | v4.2 repeat flips | v4.3 repeat flips | Detection flips | View changes | Order changes | Secondary count changes |
|---|---|---|---|---|---|---|---|---|
| ZTF | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| ASAS-SN | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Stripe 82 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OGLE | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gaia | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| TESS | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| Rubin LSSTCam | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Pooled | 1 | 0 | 1 | 0 | 0 | 1 | 3 | 0 |

Gains and losses compare exact hits on the same stars. Repeat flips compare the two passes within each version. Detection uses a threshold of 0.5. Order is the harmonic order of the selected mode.

## Repeat recovery and comparison with the archived v4.2 run

| Survey | v4.2 repeat | v4.3 repeat | v4.3 gained vs archive | v4.3 lost vs archive | Detected hits v4.2 | Detected hits v4.3 |
|---|---|---|---|---|---|---|
| ZTF | 870 | 870 | 0 | 0 | 864 | 864 |
| ASAS-SN | 98 | 98 | 0 | 0 | 98 | 98 |
| Stripe 82 | 95 | 95 | 0 | 0 | 95 | 95 |
| OGLE | 1106 | 1106 | 0 | 0 | 1100 | 1100 |
| Gaia | 822 | 822 | 0 | 0 | 773 | 773 |
| TESS | 329 | 329 | 0 | 0 | 318 | 318 |
| Rubin LSSTCam | 67 | 67 | 0 | 0 | 65 | 65 |
| Pooled | 3387 | 3387 | 0 | 0 | 3313 | 3313 |

Repeat columns count exact hits on the second full inference pass. The remaining columns use the first pass. Detected hits require both an exact period and a detection score above 0.5.

## Eight inputs per call, median milliseconds per input

| Survey | v4.3 | v4.2 | GLS | MHAOV | PDM | CE | v4.2 / v4.3 |
|---|---|---|---|---|---|---|---|
| ZTF | 46.51 | 113.08 | 82.52 | 2578.00 | 450.42 | 352.76 | 2.43× |
| ASAS-SN | 45.63 | 106.87 | 100.44 | 1182.72 | 163.11 | 135.77 | 2.34× |
| Stripe 82 | 25.88 | 44.62 | 73.48 | 372.33 | 246.42 | 223.93 | 1.72× |
| OGLE | 24.02 | 49.52 | 90.68 | 848.93 | 229.59 | 176.77 | 2.06× |
| Gaia | 41.70 | 69.49 | 50.63 | 280.04 | 140.87 | 106.48 | 1.67× |
| TESS | 54.42 | 212.89 | 20.63 | 510.00 | 40.36 | 30.14 | 3.91× |
| Rubin LSSTCam | 34.80 | 53.22 | 11.55 | 53.38 | 18.83 | 10.19 | 1.53× |

## Single calls and short-batch accuracy checks

| Survey | v4.3 ms | v4.2 ms | v4.2 / v4.3 | Single +/− | Eight +/− |
|---|---|---|---|---|---|
| ZTF | 100.51 | 225.73 | 2.25× | 0/0 | 0/0 |
| ASAS-SN | 87.86 | 185.60 | 2.11× | 0/0 | 0/0 |
| Stripe 82 | 74.78 | 188.86 | 2.53× | 0/0 | 0/0 |
| OGLE | 63.72 | 133.62 | 2.10× | 0/0 | 0/0 |
| Gaia | 100.61 | 199.75 | 1.99× | 0/0 | 0/0 |
| TESS | 136.17 | 360.46 | 2.65× | 0/0 | 0/0 |
| Rubin LSSTCam | 98.08 | 209.01 | 2.13× | 0/0 | 0/0 |

Each survey uses the same eight stars in three rotated rounds. Times are the median of three round means. Single calls process those eight stars separately. Classical methods always run one star at a time. The last two columns count v4.3 gains and losses across all 24 paired predictions per survey. These repetitions are timing checks on a subset of the full sample.

## Short-call ranges, milliseconds per input

| Survey | Single v4.2 | Single v4.3 | v4.3 faster | Eight v4.2 | Eight v4.3 | v4.3 faster |
|---|---|---|---|---|---|---|
| ZTF | 193.6–275.8 | 70.8–103.6 | 3/3 | 106.5–145.3 | 45.8–73.6 | 3/3 |
| ASAS-SN | 174.3–192.0 | 62.8–107.6 | 3/3 | 102.1–108.3 | 30.8–63.4 | 3/3 |
| Stripe 82 | 123.5–222.1 | 72.1–183.5 | 3/3 | 34.0–97.1 | 17.8–37.9 | 3/3 |
| OGLE | 113.7–153.0 | 43.8–77.3 | 3/3 | 44.0–50.5 | 17.1–32.9 | 3/3 |
| Gaia | 156.4–223.0 | 99.7–161.6 | 2/3 | 48.6–108.5 | 37.7–51.9 | 2/3 |
| TESS | 354.8–392.6 | 113.1–173.1 | 3/3 | 207.5–222.4 | 47.7–79.2 | 3/3 |
| Rubin LSSTCam | 187.8–209.3 | 87.6–100.2 | 3/3 | 48.8–68.2 | 33.4–35.4 | 3/3 |

Ranges span the three round means. Each faster column counts rounds where v4.3 took less time than v4.2 on that survey. The medians above can mask variation in CPU load on the shared desktop.

## Fresh six-method check, exact hits on the short sample

| Survey | v4.3 | v4.2 | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|
| ZTF | 5 | 5 | 1 | 3 | 3 | 2 |
| ASAS-SN | 6 | 6 | 5 | 6 | 6 | 6 |
| Stripe 82 | 7 | 7 | 5 | 8 | 8 | 6 |
| OGLE | 7 | 7 | 7 | 5 | 7 | 6 |
| Gaia | 6 | 6 | 6 | 5 | 6 | 6 |
| TESS | 8 | 8 | 7 | 7 | 8 | 7 |
| Rubin LSSTCam | 5 | 5 | 4 | 3 | 3 | 2 |
| All 56, round 1 | 44 | 44 | 35 | 37 | 41 | 35 |
| All 56, round 2 | 44 | 44 | 35 | 37 | 41 | 35 |
| All 56, round 3 | 44 | 44 | 35 | 37 | 41 | 35 |

The survey rows show the first round on eight stars each. The last three rows repeat the comparison on the same 56 stars. The sample is too small and deliberately stratified by workload to estimate survey-wide recovery.
