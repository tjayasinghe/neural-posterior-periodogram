### Simulated test sets

| model | test set | exact, detectable | selection NLL | ECE | AUC P(periodic) | AUC 1-P(NONE) |
|---|---|---|---|---|---|---|
| prod | v3 | 80.6 | 0.367 | 0.017 | 0.976 | 0.978 |
| v2 | v3 | 80.0 | 0.360 | 0.017 | 0.975 | 0.976 |
| round-2 member 204 | v3 | 79.1 | 0.376 | 0.014 | 0.975 | 0.977 |
| prod | v2 | 79.0 | 0.348 | 0.019 | 0.971 | 0.973 |
| v2 | v2 | 78.7 | 0.333 | 0.018 | 0.971 | 0.973 |
| round-2 ensemble | v2 | 78.6 | 0.346 | 0.018 | 0.971 | 0.974 |

### Real data: exact period within 1%

| model | ZTF gold | ZTF all | ASAS-SN | S82 gri | S82 ugr | S82 r | OGLE | Gaia all | Gaia gold |
|---|---|---|---|---|---|---|---|---|---|
| prod (v3 sim, no pair bias, 52k steps) | 94.2 | 74.5 | 76.2 | 95.0 | 96.0 | 96.0 | 91.8 | 72.7 | 93.4 |
| v2 (round 1) | 94.6 | 75.2 | 76.2 | 96.0 | 93.0 | 95.0 | 91.5 | 72.8 | 93.0 |
| round-2 ensemble (4 fine-tuned) | 94.2 | 74.7 | 74.6 | 96.0 | 93.0 | 95.0 | 91.4 | 72.1 | 92.8 |
| round-2 member 204 | 94.2 | 75.2 | 74.6 | 95.0 | – | – | 91.0 | 73.1 | 94.3 |
| classical GLS | 71.5 | 58.9 | 60.3 | 66.0 | 69.0 | 67.0 | 67.6 | 65.9 | 83.1 |
| classical MHAOV | – | – | 65.1 | 92.0 | 89.0 | 92.0 | 70.6 | 60.8 | 80.1 |
| classical PDM | 75.3 | 60.3 | 71.4 | 92.0 | 90.0 | 91.0 | 71.6 | 65.5 | 85.3 |
| classical CE | 75.0 | 60.1 | 68.3 | 80.0 | 82.0 | 70.0 | 67.9 | 57.7 | 77.0 |

### Targeted checks of the simulator-v3 fixes

| check | prod | v2 | ens |
|---|---|---|---|
| OGLE ELL exact (orbital period) | 67% | 66% | 64% |
| OGLE ELL returned at P/2 | 33% | 34% | 36% |
| OGLE RV Tau = OGLE single period | 53% | 37% | 37% |
| OGLE RV Tau = formal double (GCVS) | 42% | 63% | 63% |
| OGLE T2CEP non-RV Tau exact | 100% | 99% | 100% |
| Gaia AGN with P(periodic) > 0.5 | 38.0% | 67.0% | 60.5% |
| Gaia AGN with p_detected > 0.5 | 0.5% | 0.5% | 0.0% |
| Gaia AUC periodic vs AGN, P(periodic) | 0.836 | 0.819 | 0.820 |
| Gaia AUC periodic vs AGN, p_detected | 0.913 | 0.926 | 0.913 |
| Gaia periodic with p_detected > 0.5 | 75.8% | 77.1% | 75.6% |
| Gaia DSCT exact | 75% | 74% | 75% |
