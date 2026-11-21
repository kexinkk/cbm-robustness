# Pruned-bank protocol comparison incl. val-pool refit (ImageNet, CLIP ViT-B/16)

Top-1 %, clean / corrupted (severity-3 mean over ten corruptions); 3-seed means (random = mean over three draws). '–' = not run. Zero-out keeps the deployed head (full bank = deployed by construction).

## DCBM (K_submitted = 400, K_best = 1200, K_full = 2048)

| | L2 refit (submitted) | zero-out | family-recipe retrain | val-pool refit |
|---|---|---|---|---|
| deployed full bank | 69.77 / 45.13 | 69.77 / 45.13 | 69.77 / 45.13 | 69.77 / 45.13 |
| full bank K=2048 | 70.48 / 40.70 | 69.77 / 45.13 | 69.63 / 45.25 | 68.56 / 43.30 |
| d_k K=400 | 71.80 / 45.50 | 11.63 / 8.98 | 67.27 / 44.35 | 66.38 / 44.20 |
| random K=400 | 71.65 / 42.20 | 8.84 / 6.52 | 66.58 / 39.97 | 65.45 / 38.00 |
| d_k K=1200 | 71.33 / 43.91 | 46.66 / 32.14 | 69.31 / 46.08 | 68.35 / 45.68 |
| random K=1200 | 70.96 / 41.42 | 30.62 / 20.72 | 69.14 / 43.79 | 67.90 / 42.12 |
| **d_k − random (corr, pp) K=400** | +3.30 | +2.46 | +4.38 | +6.19 |
| **d_k − random (corr, pp) K=1200** | +2.49 | +11.42 | +2.30 | +3.56 |
| **d_k − deployed (corr, pp) K=400** | +0.37 | -36.15 | -0.78 | -0.93 |
| **d_k − deployed (corr, pp) K=1200** | -1.22 | -12.99 | +0.95 | +0.55 |
| **d_k − same-protocol full bank (corr, pp) K=400** | +4.80 | -36.14 | -0.90 | +0.90 |
| **d_k − same-protocol full bank (corr, pp) K=1200** | +3.20 | -12.99 | +0.83 | +2.38 |

## LF-CBM (K_submitted = 800, K_best = 3600, K_full = 4589)

| | L2 refit (submitted) | zero-out | family-recipe retrain | val-pool refit |
|---|---|---|---|---|
| deployed full bank | 75.48 / 53.20 | 75.48 / 53.20 | 75.48 / 53.20 | 75.48 / 53.20 |
| full bank K=4589 | 70.86 / 42.60 | 75.48 / 53.20 | 75.48 / 53.20 | 74.35 / 51.91 |
| d_k K=800 | 70.88 / 45.62 | 10.43 / 7.29 | 72.98 / 52.21 | 71.99 / 51.78 |
| random K=800 | 70.93 / 43.00 | 12.65 / 7.22 | 73.53 / 49.80 | 72.56 / 49.04 |
| d_k K=3600 | 70.83 / 44.03 | 58.12 / 38.92 | 75.20 / 54.33 | 74.28 / 53.42 |
| random K=3600 | 70.87 / 42.75 | 59.37 / 39.01 | 75.23 / 52.77 | 74.25 / 51.59 |
| **d_k − random (corr, pp) K=800** | +2.61 | +0.07 | +2.41 | +2.73 |
| **d_k − random (corr, pp) K=3600** | +1.28 | -0.08 | +1.57 | +1.83 |
| **d_k − deployed (corr, pp) K=800** | -7.58 | -45.91 | -0.99 | -1.42 |
| **d_k − deployed (corr, pp) K=3600** | -9.17 | -14.28 | +1.13 | +0.22 |
| **d_k − same-protocol full bank (corr, pp) K=800** | +3.02 | -45.92 | -0.99 | -0.13 |
| **d_k − same-protocol full bank (corr, pp) K=3600** | +1.43 | -14.28 | +1.13 | +1.51 |

## PCBM-mmL (K_submitted = 800, K_best = 4000, K_full = 4589)

| | L2 refit (submitted) | zero-out | family-recipe retrain | val-pool refit |
|---|---|---|---|---|
| deployed full bank | 72.04 / 49.68 | 72.04 / 49.68 | 72.04 / 49.68 | 72.04 / 49.68 |
| full bank K=4589 | 70.91 / 42.64 | 72.04 / 49.68 | 72.11 / 49.71 | 72.13 / 50.27 |
| d_k K=800 | 71.04 / 44.89 | 5.59 / 3.88 | 67.61 / 45.83 | 67.52 / 46.85 |
| random K=800 | 71.27 / 43.35 | 10.20 / 6.11 | 69.21 / 45.40 | 69.31 / 46.18 |
| d_k K=4000 | 70.96 / 43.39 | 50.65 / 34.27 | 71.63 / 50.20 | 71.80 / 50.80 |
| random K=4000 | 70.94 / 42.73 | 59.68 / 39.65 | 71.99 / 49.46 | 72.11 / 49.99 |
| **d_k − random (corr, pp) K=800** | +1.54 | -2.23 | +0.43 | +0.67 |
| **d_k − random (corr, pp) K=4000** | +0.67 | -5.38 | +0.73 | +0.81 |
| **d_k − deployed (corr, pp) K=800** | -4.79 | -45.80 | -3.85 | -2.83 |
| **d_k − deployed (corr, pp) K=4000** | -6.29 | -15.41 | +0.52 | +1.12 |
| **d_k − same-protocol full bank (corr, pp) K=800** | +2.26 | -45.80 | -3.88 | -3.42 |
| **d_k − same-protocol full bank (corr, pp) K=4000** | +0.76 | -15.41 | +0.49 | +0.53 |

## Reading

At the submitted K, the family regularizer on the same 128k pool does not bring back the small-K margin over the deployed full bank (d_k − deployed, corrupted: DCBM -0.93, LF-CBM -1.42, PCBM-mmL -2.83 pp). Against its own val-pool full bank the margin is DCBM +0.90, LF-CBM -0.13, PCBM-mmL -3.42 pp, versus DCBM +4.80, LF-CBM +3.02, PCBM-mmL +2.26 pp under the L2 refit. The submitted small-K margin is therefore mostly an L2-reference artefact: the L2 full-bank head is 4.4 to 10.6 points below deployed, and the family regularizer closes most of that gap. A small fit-regime component remains for DCBM, where the 128k pool costs the full bank about 2 points corrupted but costs d_k400 only 0.15 points relative to the 1.15M retrain. At K_best, d_k beats deployed under val-pool refit as under retrain (DCBM +0.55, LF-CBM +0.22, PCBM-mmL +1.12 pp), and d_k − random is unchanged or larger at 128k for all three families.

## K grid (val-pool refit at the deployed strength, retrain K grid; added 2026-11-19)

Corrupted top-1 % (clean in brackets); d_k − deployed and d_k − random in pp (corrupted). '–' = not run / pending.

### DCBM (deployed 69.77 / 45.13; val-pool full bank 43.30 [68.56])

| K (K/K_full) | val-pool d_k | val-pool random | d_k − deployed (clean / corr) | d_k − random | retrain d_k | L2 C = 1 d_k |
|---|---|---|---|---|---|---|
| 50 (0.02) | 27.01 [50.17] | 20.39 [47.76] | -19.60 / -18.12 | +6.62 | 28.13 [53.23] | – [–] |
| 100 (0.05) | 35.55 [59.15] | 28.79 [57.06] | -10.62 / -9.59 | +6.76 | 35.93 [60.95] | 40.62 [68.92] |
| 200 (0.10) | 40.54 [63.76] | 34.30 [62.42] | -6.01 / -4.59 | +6.24 | 40.72 [65.00] | – [–] |
| 400 (0.20) | 44.20 [66.38] | 38.00 [65.45] | -3.39 / -0.93 | +6.19 | 44.35 [67.27] | 45.50 [71.80] |
| 800 (0.39) | 45.78 [67.82] | 40.63 [67.18] | -1.95 / +0.65 | +5.15 | 45.98 [68.62] | 44.46 [71.57] |
| 1200 (0.59) | 45.68 [68.35] | 42.12 [67.90] | -1.42 / +0.55 | +3.56 | 46.08 [69.31] | 43.91 [71.33] |
| 1600 (0.78) | 44.92 [68.61] | 42.89 [68.35] | -1.16 / -0.21 | +2.04 | 46.00 [69.63] | 42.62 [70.87] |

### LF-CBM (deployed 75.48 / 53.20; val-pool full bank 51.91 [74.35])

| K (K/K_full) | val-pool d_k | val-pool random | d_k − deployed (clean / corr) | d_k − random | retrain d_k | L2 C = 1 d_k |
|---|---|---|---|---|---|---|
| 400 (0.09) | 49.80 [70.22] | 47.00 [71.02] | -5.26 / -3.40 | +2.80 | 50.13 [71.24] | 45.41 [70.59] |
| 800 (0.17) | 51.78 [71.99] | 49.04 [72.56] | -3.49 / -1.42 | +2.73 | 52.21 [72.98] | 45.62 [70.88] |
| 1200 (0.26) | 52.50 [72.76] | 49.89 [73.21] | -2.72 / -0.70 | +2.61 | 53.04 [73.58] | 45.50 [70.91] |
| 1600 (0.35) | 52.96 [73.20] | 50.51 [73.58] | -2.28 / -0.24 | +2.45 | 53.61 [74.17] | 45.32 [71.03] |
| 2000 (0.44) | 53.18 [73.52] | 50.82 [73.74] | -1.96 / -0.02 | +2.36 | 54.04 [74.53] | 45.12 [70.99] |
| 2400 (0.52) | 53.35 [73.76] | 51.12 [73.90] | -1.72 / +0.15 | +2.22 | 54.08 [74.83] | 44.89 [70.99] |
| 2800 (0.61) | 53.45 [74.00] | 51.41 [74.10] | -1.48 / +0.25 | +2.04 | 54.24 [74.98] | 44.60 [70.90] |
| 3200 (0.70) | 53.47 [74.06] | 51.53 [74.11] | -1.42 / +0.27 | +1.94 | 54.23 [75.09] | 44.34 [70.83] |
| 3600 (0.78) | 53.42 [74.28] | 51.59 [74.25] | -1.20 / +0.22 | +1.83 | 54.33 [75.20] | 44.03 [70.83] |
| 4000 (0.87) | 53.15 [74.33] | 51.68 [74.31] | -1.15 / -0.05 | +1.48 | 54.22 [75.27] | 43.60 [70.82] |

### PCBM-mmL (deployed 72.04 / 49.68; val-pool full bank 50.27 [72.13])

| K (K/K_full) | val-pool d_k | val-pool random | d_k − deployed (clean / corr) | d_k − random | retrain d_k | L2 C = 1 d_k |
|---|---|---|---|---|---|---|
| 400 (0.09) | 44.24 [64.95] | 43.60 [67.28] | -7.09 / -5.44 | +0.64 | 43.18 [65.06] | 44.75 [71.05] |
| 800 (0.17) | 46.85 [67.52] | 46.18 [69.31] | -4.52 / -2.83 | +0.67 | 45.83 [67.61] | 44.89 [71.04] |
| 1200 (0.26) | 47.93 [68.66] | 47.36 [70.28] | -3.38 / -1.75 | +0.57 | 47.01 [68.51] | 44.66 [71.11] |
| 1600 (0.35) | 48.63 [69.53] | 48.14 [70.81] | -2.51 / -1.05 | +0.49 | 47.95 [69.43] | 44.48 [71.02] |
| 2000 (0.44) | 49.29 [70.05] | 48.61 [71.14] | -1.99 / -0.39 | +0.68 | 48.61 [70.07] | 44.22 [71.11] |
| 2400 (0.52) | 49.76 [70.62] | 49.10 [71.41] | -1.42 / +0.08 | +0.66 | 49.16 [70.54] | 44.11 [71.07] |
| 2800 (0.61) | 50.13 [70.98] | 49.45 [71.65] | -1.06 / +0.45 | +0.67 | 49.56 [71.05] | 43.84 [71.01] |
| 3200 (0.70) | 50.31 [71.29] | 49.60 [71.77] | -0.75 / +0.63 | +0.71 | 49.86 [71.35] | 43.69 [70.98] |
| 3600 (0.78) | 50.66 [71.44] | 49.81 [71.93] | -0.60 / +0.98 | +0.85 | 50.13 [71.49] | 43.61 [70.98] |
| 4000 (0.87) | 50.80 [71.80] | 49.99 [72.11] | -0.24 / +1.12 | +0.81 | 50.20 [71.63] | 43.39 [70.96] |

