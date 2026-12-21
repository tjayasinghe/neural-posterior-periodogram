### Simulated test set (8,192 curves from simulator v2, identical for every model)

| model | exact period, detectable | selection NLL | ECE | AUC P(periodic) | AUC 1-P(NONE) |
|---|---|---|---|---|---|
| v2 (round 1, pair bias, 40k+12k steps) | 78.7 | 0.333 | 0.018 | 0.971 | 0.973 |
| ensemble: 4 fine-tuned from v2, no pair bias | 78.6 | 0.346 | 0.018 | 0.971 | 0.974 |
| member 201 (fine-tuned, no pair bias) | 78.0 | 0.350 | 0.013 | 0.971 | 0.973 |
| member 202 | 78.5 | 0.350 | 0.015 | 0.970 | 0.974 |
| member 203 | 78.5 | 0.351 | 0.017 | 0.969 | 0.973 |
| member 204 | 78.0 | 0.352 | 0.014 | 0.971 | 0.973 |
| ensemble: 2 from scratch (16k steps each) | 77.1 | 0.367 | 0.016 | 0.970 | 0.971 |
| member 101 (from scratch) | 77.1 | 0.377 | 0.014 | 0.969 | 0.970 |
| member 102 (from scratch) | 77.5 | 0.375 | 0.017 | 0.970 | 0.971 |

### Real data, exact period within 1% (no-refine evaluations for single members)

| model | ZTF gold | ZTF all | ASAS-SN | S82 gri | OGLE | Gaia all | Gaia gold |
|---|---|---|---|---|---|---|---|
| v2 (round 1, pair bias, 40k+12k steps) | 94.6 | 75.2 | 76.2 | 96.0 | 91.5 | 72.8 | 93.0 |
| ensemble: 4 fine-tuned from v2, no pair bias | 94.2 | 74.7 | 74.6 | 96.0 | 91.4 | 72.1 | 92.8 |
| member 201 (fine-tuned, no pair bias) | 94.0 | 75.1 | 75.4 | 96.0 | 90.2 | 73.2 | 94.3 |
| member 202 | 94.4 | 75.3 | 76.2 | 95.0 | 90.8 | 72.8 | 94.1 |
| member 203 | 94.2 | 75.2 | 75.4 | 95.0 | 90.5 | 73.0 | 94.1 |
| member 204 | 94.2 | 75.2 | 74.6 | 95.0 | 91.0 | 73.1 | 94.3 |
| ensemble: 2 from scratch (16k steps each) | 94.2 | 75.8 | 75.4 | 95.0 | 90.7 | 74.3 | 95.0 |
| classical GLS | 71.5 | 58.9 | 60.3 | 66.0 | 67.6 | 65.9 | 83.1 |
| classical MHAOV | – | – | 65.1 | 92.0 | 70.6 | 60.8 | 80.1 |
| classical PDM | 75.3 | 60.3 | 71.4 | 92.0 | 71.6 | 65.5 | 85.3 |
| classical CE | 75.0 | 60.1 | 68.3 | 80.0 | 67.9 | 57.7 | 77.0 |
