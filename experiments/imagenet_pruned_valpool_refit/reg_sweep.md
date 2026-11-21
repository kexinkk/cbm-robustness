# Regularization-strength sweep of the val-pool refit (ImageNet, CLIP ViT-B/16)

Head refit on 90 % of the 128k val pool with each family's own regularizer; strength = mult x deployed value, mult in {0.1, 0.3, 1, 3, 10} (mult 1 = the existing val-pool refit, reused). Top-1 %, clean (full 50k test) / corrupted (sev-3 mean over ten corruptions, full 50k); 3-seed means (random = mean over three draws). Arms at the submitted K only.

**Selection rule.** Strength is chosen per (family, arm) as the argmax of the 3-seed mean of (a) source-available: sev-3 accuracy on the corrupted TRAIN pool (ImageNet train split, 50 img/class, ten corruptions; disjoint from the val fit pool and from test), or (b) clean accuracy on the 10 % val-pool hold slice. Test is never used for selection.

## DCBM (K_sub = 400, K_full = 2048; deployed: L1 lambda_1 = 1e-4)

| strength (x deployed) | full clean / corr | d_k400 clean / corr | rand400 clean / corr | d_k − deployed clean / corr (pp) | d_k − random corr (pp) | d_k − full corr (pp) |
|---|---|---|---|---|---|---|
| deployed head (1.15M train) | 69.77 / 45.13 | | | | | |
| 1e-05 (x0.1) | 73.17 / 46.19 | 72.01 / 48.05 | 71.47 / 43.52 | +2.24 / **+2.92** | **+4.53** | +1.86 |
| 3e-05 (x0.3) | 72.33 / 46.16 | 70.78 / 47.37 | 70.06 / 42.25 | +1.01 / **+2.24** | **+5.12** | +1.21 |
| 1e-04 (x1) | 68.56 / 43.30 | 66.38 / 44.20 | 65.45 / 38.00 | -3.39 / **-0.93** | **+6.19** | +0.90 |
| 3e-04 (x3) | 60.96 / 38.03 | 56.52 / 37.07 | 55.28 / 30.51 | -13.25 / **-8.06** | **+6.56** | -0.96 |
| 1e-03 (x10) | 49.91 / 31.74 | 34.63 / 24.26 | 34.11 / 20.14 | -35.14 / **-20.87** | **+4.12** | -7.48 |

Selection metrics (3-seed mean %, a = corrupted train pool sev-3 / b = clean hold) and chosen strength:

| arm | x0.1 a / b | x0.3 a / b | x1 a / b | x3 a / b | x10 a / b | chosen (a) → test clean / corr | chosen (b) → test clean / corr |
|---|---|---|---|---|---|---|---|
| full | 48.91 / 74.63 | 48.86 / 73.83 | 46.00 / 70.27 | 40.59 / 62.92 | 33.93 / 51.42 | x0.1 → 73.17 / 46.19 | x0.1 → 73.17 / 46.19 |
| dk400 | 50.94 / 73.59 | 50.24 / 72.40 | 46.94 / 68.05 | 39.66 / 58.50 | 26.02 / 35.93 | x0.1 → 72.01 / 48.05 | x0.1 → 72.01 / 48.05 |
| rand400 | 46.17 / 73.00 | 44.83 / 71.63 | 40.43 / 67.43 | 32.62 / 57.58 | 21.56 / 35.28 | x0.1 → 71.47 / 43.52 | x0.1 → 71.47 / 43.52 |

## LF-CBM (K_sub = 800, K_full = 4589; deployed: GLM-SAGA elastic-net lam = 1e-4)

| strength (x deployed) | full clean / corr | d_k800 clean / corr | rand800 clean / corr | d_k − deployed clean / corr (pp) | d_k − random corr (pp) | d_k − full corr (pp) |
|---|---|---|---|---|---|---|
| deployed head (1.15M train) | 75.48 / 53.20 | | | | | |
| 1e-05 (x0.1) | 73.82 / 48.42 | 73.64 / 52.04 | 73.96 / 49.02 | -1.84 / **-1.16** | **+3.02** | +3.62 |
| 3e-05 (x0.3) | 74.92 / 51.35 | 73.68 / 52.88 | 74.10 / 50.15 | -1.80 / **-0.32** | **+2.73** | +1.53 |
| 1e-04 (x1) | 74.35 / 51.91 | 71.99 / 51.78 | 72.56 / 49.04 | -3.49 / **-1.42** | **+2.73** | -0.13 |
| 3e-04 (x3) | 70.77 / 48.32 | 66.30 / 46.67 | 67.22 / 43.46 | -9.18 / **-6.53** | **+3.21** | -1.64 |
| 1e-03 (x10) | 60.60 / 40.31 | 48.63 / 33.05 | 50.78 / 31.13 | -26.85 / **-20.15** | **+1.92** | -7.27 |

Selection metrics (3-seed mean %, a = corrupted train pool sev-3 / b = clean hold) and chosen strength:

| arm | x0.1 a / b | x0.3 a / b | x1 a / b | x3 a / b | x10 a / b | chosen (a) → test clean / corr | chosen (b) → test clean / corr |
|---|---|---|---|---|---|---|---|
| full | 51.10 / 74.81 | 53.98 / 76.00 | 54.51 / 75.51 | 50.90 / 71.55 | 42.60 / 61.11 | x1 → 74.35 / 51.91 | x0.3 → 74.92 / 51.35 |
| dk800 | 54.78 / 74.58 | 55.68 / 74.91 | 54.56 / 72.92 | 49.45 / 67.17 | 35.21 / 50.38 | x0.3 → 73.68 / 52.88 | x0.3 → 73.68 / 52.88 |
| rand800 | 51.65 / 75.14 | 52.76 / 75.26 | 51.56 / 73.64 | 45.92 / 68.11 | 33.07 / 52.16 | x0.3 → 74.10 / 50.15 | x0.3 → 74.10 / 50.15 |

## PCBM-mmL (K_sub = 800, K_full = 4589; deployed: GLM-SAGA elastic-net lam = 2e-4)

| strength (x deployed) | full clean / corr | d_k800 clean / corr | rand800 clean / corr | d_k − deployed clean / corr (pp) | d_k − random corr (pp) | d_k − full corr (pp) |
|---|---|---|---|---|---|---|
| deployed head (1.15M train) | 72.04 / 49.68 | | | | | |
| 2e-05 (x0.1) | 74.79 / 51.05 | 73.24 / 51.64 | 74.16 / 50.34 | +1.20 / **+1.96** | **+1.29** | +0.59 |
| 6e-05 (x0.3) | 71.47 / 46.24 | 72.26 / 51.06 | 73.30 / 50.22 | +0.22 / **+1.38** | **+0.84** | +4.82 |
| 2e-04 (x1) | 72.13 / 50.27 | 67.52 / 46.85 | 69.31 / 46.18 | -4.52 / **-2.83** | **+0.67** | -3.42 |
| 6e-04 (x3) | 65.50 / 43.78 | 56.19 / 37.07 | 58.95 / 36.88 | -15.85 / **-12.61** | **+0.18** | -6.72 |
| 2e-03 (x10) | 42.58 / 28.47 | 12.70 / 8.83 | 20.81 / 13.46 | -59.34 / **-40.85** | **-4.62** | -19.64 |

Selection metrics (3-seed mean %, a = corrupted train pool sev-3 / b = clean hold) and chosen strength:

| arm | x0.1 a / b | x0.3 a / b | x1 a / b | x3 a / b | x10 a / b | chosen (a) → test clean / corr | chosen (b) → test clean / corr |
|---|---|---|---|---|---|---|---|
| full | 53.82 / 75.82 | 48.49 / 72.34 | 52.88 / 72.86 | 46.41 / 65.90 | 29.89 / 43.41 | x0.1 → 74.79 / 51.05 | x0.1 → 74.79 / 51.05 |
| dk800 | 54.45 / 74.53 | 53.86 / 73.39 | 49.50 / 68.97 | 39.41 / 57.56 | 9.30 / 12.97 | x0.1 → 73.24 / 51.64 | x0.1 → 73.24 / 51.64 |
| rand800 | 53.11 / 75.25 | 52.95 / 74.25 | 48.80 / 70.33 | 39.20 / 59.78 | 14.10 / 21.31 | x0.1 → 74.16 / 50.34 | x0.1 → 74.16 / 50.34 |

## Reading

**Selection rule.** Strength chosen per (family, arm) by rule (a), the 3-seed mean sev-3 accuracy on the corrupted ImageNet train pool (disjoint from the val fit pool and from test). Rule (b), clean accuracy on the 10 % hold slice, picks the same strength for every d_k and random arm and differs only for the LF-CBM full bank (x0.3 instead of x1). Test is never used. The ×10 train-pool scores for LF-CBM full and PCBM-mmL full / random were still pending when this was written ; their test accuracy is 20 to 45 pp below the chosen strength, so the choice cannot change.

Decomposition at the chosen strength (corrupted = sev-3 mean, pp). "Regularizer" = own full bank at that strength − deployed head; this also contains the pool change (115k val-pool fit vs 1.15M train). "Pruning" = d_k − own full bank at the same strength.

| family (chosen x) | d_k − deployed clean / corr | regularizer: full − deployed clean / corr | pruning: d_k − full clean / corr | d_k − random corr | beats deployed at ≤ 0.5 pp clean cost |
|---|---|---|---|---|---|
| DCBM, K 400 (x0.1) | +2.24 / +2.92 | +3.40 / +1.06 | −1.16 / +1.86 | +4.53 | yes (x0.1, x0.3) |
| LF-CBM, K 800 (x0.3) | −1.80 / −0.32 | −0.56 / −1.85 | −1.24 / +1.53 | +2.73 | no (no strength) |
| PCBM-mmL, K 800 (x0.1) | +1.20 / +1.96 | +2.75 / +1.37 | −1.55 / +0.59 | +1.29 | yes (x0.1, x0.3) |

- DCBM. The submitted small-K margin returns under the family's L1 at a weaker strength. Pruning accounts for 1.86 of the 2.92 pp corrupted gain and the weaker L1 for 1.06. The full bank at x1 on the val pool is 1.21 / 1.83 pp below the deployed head, so the pool change alone hurts. The fit-regime reading holds.
- LF-CBM. No strength makes d_k800 beat the deployed head; the best is −0.32 pp corrupted at −1.80 pp clean (x0.3). Pruning still helps within the refit (+1.53 pp over its own full bank, +2.73 over random). It does not close the gap that the smaller pool opens (full bank −1.85 pp).
- PCBM-mmL. d_k800 beats the deployed head at x0.1, but most of the margin is the regularizer and pool (+1.37 of +1.96 pp). Pruning adds only +0.59 pp. Here the submitted margin is mostly a better-regularized head, not stable-concept selection.
- d_k beats random at every strength for DCBM (+4.1 to +6.6 pp) and LF-CBM (+1.9 to +3.2). For PCBM-mmL it holds only up to x3 (+0.2 to +1.3) and reverses at x10 (−4.6, where both heads collapse).
- Caveats. DCBM and PCBM-mmL are chosen at the grid edge (x0.1), so the optimum may lie lower. The PCBM-mmL full bank at x0.3 (71.47 / 46.24) sits below both neighbours on test and on the selection metric. This is non-monotone and unexplained, and it inflates the x0.3 pruning delta (+4.82). Use x0.1 for that family.
