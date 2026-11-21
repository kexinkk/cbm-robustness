# E16: tuned-strength K sweep of the val-pool refit (ImageNet, CLIP ViT-B/16)

Head refit on 90 % of the 128k val pool with each family's own regularizer at strength = mult x deployed. Top-1 %, clean (full 50k test) / corrupted (sev-3 mean over ten corruptions, full 50k); 3-seed means (random = mean of three draws). Selection (a) = sev-3 accuracy on the corrupted ImageNet TRAIN pool (disjoint from the fit pool and from test); (b) = clean accuracy on the 10 % val-pool hold slice. Test is never used for selection. E7 cells reused, not rerun.

## DCBM (K_sub = 400, K_full = 2048; deployed head 69.77 / 45.13)

### (i) Strength x arm at K = 400

| strength (x deployed) | full | d_k400 | rand400 | d_k − deployed | d_k − random corr | d_k − full corr | sel (a) full / d_k / rand | sel (b) full / d_k / rand |
|---|---|---|---|---|---|---|---|---|
| 1e-06 (x0.01) | 72.93 / 45.57 | 72.22 / 47.98 | 71.80 / 43.72 | +2.45 / **+2.85** | +4.26 | +2.40 | 48.31 / 50.86 / 46.40 | 74.57 / 73.87 / 73.25 |
| 3e-06 (x0.03) | 73.01 / 45.47 | 72.21 / 48.04 | 71.77 / 43.73 | +2.44 / **+2.91** | +4.32 | +2.58 | 48.21 / 50.94 / 46.41 | 74.44 / 73.85 / 73.23 |
| 1e-05 (x0.1) | 73.17 / 46.19 | 72.01 / 48.05 | 71.47 / 43.52 | +2.24 / **+2.92** | +4.53 | +1.86 | 48.91 / 50.94 / 46.17 | 74.63 / 73.59 / 73.00 |
| 3e-05 (x0.3) | 72.33 / 46.16 | 70.78 / 47.37 | 70.06 / 42.25 | +1.01 / **+2.24** | +5.12 | +1.21 | 48.86 / 50.24 / 44.83 | 73.83 / 72.40 / 71.63 |
| 1e-04 (x1) | 68.56 / 43.30 | 66.38 / 44.20 | 65.45 / 38.00 | -3.39 / **-0.93** | +6.19 | +0.90 | 46.00 / 46.94 / 40.43 | 70.27 / 68.05 / 67.43 |
| 3e-04 (x3) | 60.96 / 38.03 | 56.52 / 37.07 | 55.28 / 30.51 | -13.25 / **-8.06** | +6.56 | -0.96 | 40.59 / 39.66 / 32.62 | 62.92 / 58.50 / 57.58 |
| 1e-03 (x10) | 49.91 / 31.74 | 34.63 / 24.26 | 34.11 / 20.14 | -35.14 / **-20.87** | +4.12 | -7.48 | 33.93 / 26.02 / 21.56 | 51.42 / 35.93 / 35.28 |

Chosen strength at K_sub, rule (a) / (b): full x0.1 / x0.1; dk400 x0.03 / x0.01; rand400 x0.03 / x0.01

### (ii) K curve at the tuned strength (candidates x0.03 and x0.1: the two best d_k400 strengths by (a))

| K (K/K_full) | x (a) [x (b)] | d_k | random | full bank @x | deployed | d_k − deployed | pruning: d_k − full | reg + pool: full − deployed | d_k − random | beats deployed, ≤ 0.5 pp clean cost |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 (0.05) | x0.03 [x0.03] | 64.64 / 39.28 | 63.04 / 33.82 | 73.01 / 45.47 | 69.77 / 45.13 | -5.13 / -5.85 | -8.37 / -6.19 | +3.24 / +0.34 | +1.60 / +5.45 | no |
| 400 (0.20) | x0.03 [x0.03] | 72.21 / 48.04 | 71.77 / 43.73 | 73.01 / 45.47 | 69.77 / 45.13 | +2.44 / +2.91 | -0.80 / +2.58 | +3.24 / +0.34 | +0.43 / +4.32 | yes |
| 800 (0.39) | x0.1 [x0.1] | 73.06 / 48.72 | 72.79 / 45.26 | 73.17 / 46.19 | 69.77 / 45.13 | +3.29 / +3.59 | -0.11 / +2.53 | +3.40 / +1.06 | +0.27 / +3.46 | yes |
| 1200 (0.59) | x0.1 [x0.03] | 73.39 / 48.38 | 73.05 / 45.99 | 73.17 / 46.19 | 69.77 / 45.13 | +3.62 / +3.25 | +0.21 / +2.19 | +3.40 / +1.06 | +0.33 / +2.39 | yes |

Derived columns are clean / corrupted (pp). d_k beats the deployed head at ≤ 0.5 pp clean cost for K ∈ {400, 800, 1200}.

## LF-CBM (K_sub = 800, K_full = 4589; deployed head 75.48 / 53.20)

### (i) Strength x arm at K = 800

| strength (x deployed) | full | d_k800 | rand800 | d_k − deployed | d_k − random corr | d_k − full corr | sel (a) full / d_k / rand | sel (b) full / d_k / rand |
|---|---|---|---|---|---|---|---|---|
| 1e-05 (x0.1) | 73.82 / 48.42 | 73.64 / 52.04 | 73.96 / 49.02 | -1.84 / **-1.16** | +3.02 | +3.62 | 51.10 / 54.78 / 51.65 | 74.81 / 74.58 / 75.14 |
| 3e-05 (x0.3) | 74.92 / 51.35 | 73.68 / 52.88 | 74.10 / 50.15 | -1.80 / **-0.32** | +2.73 | +1.53 | 53.98 / 55.68 / 52.76 | 76.00 / 74.91 / 75.26 |
| 1e-04 (x1) | 74.35 / 51.91 | 71.99 / 51.78 | 72.56 / 49.04 | -3.49 / **-1.42** | +2.73 | -0.13 | 54.51 / 54.56 / 51.56 | 75.51 / 72.92 / 73.64 |
| 3e-04 (x3) | 70.77 / 48.32 | 66.30 / 46.67 | 67.22 / 43.46 | -9.18 / **-6.53** | +3.21 | -1.64 | 50.90 / 49.45 / 45.92 | 71.55 / 67.17 / 68.11 |
| 1e-03 (x10) | 60.60 / 40.31 | 48.63 / 33.05 | 50.78 / 31.13 | -26.85 / **-20.15** | +1.92 | -7.27 | 42.60 / 35.21 / 33.07 | 61.11 / 50.38 / 52.16 |

Chosen strength at K_sub, rule (a) / (b): full x1 / x0.3; dk800 x0.3 / x0.3; rand800 x0.3 / x0.3

### (ii) K curve at the tuned strength (candidates x0.3 and x0.1: the two best d_k800 strengths by (a))

| K (K/K_full) | x (a) [x (b)] | d_k | random | full bank @x | deployed | d_k − deployed | pruning: d_k − full | reg + pool: full − deployed | d_k − random | beats deployed, ≤ 0.5 pp clean cost |
|---|---|---|---|---|---|---|---|---|---|---|
| 400 (0.09) | x0.3 [x0.1] | 72.50 / 51.63 | 73.29 / 48.93 | 74.92 / 51.35 | 75.48 / 53.20 | -2.98 / -1.57 | -2.42 / +0.28 | -0.56 / -1.85 | -0.79 / +2.70 | no |
| 800 (0.17) | x0.3 [x0.3] | 73.68 / 52.88 | 74.10 / 50.15 | 74.92 / 51.35 | 75.48 / 53.20 | -1.80 / -0.32 | -1.24 / +1.53 | -0.56 / -1.85 | -0.43 / +2.73 | no |
| 1600 (0.35) | x0.3 [x0.3] | 74.50 / 53.33 | 74.59 / 50.96 | 74.92 / 51.35 | 75.48 / 53.20 | -0.98 / +0.13 | -0.42 / +1.99 | -0.56 / -1.85 | -0.09 / +2.37 | no |
| 3600 (0.78) | x0.3 [x0.3] | 74.88 / 52.96 | 74.86 / 51.22 | 74.92 / 51.35 | 75.48 / 53.20 | -0.60 / -0.24 | -0.04 / +1.61 | -0.56 / -1.85 | +0.02 / +1.73 | no |

Derived columns are clean / corrupted (pp). d_k beats the deployed head at ≤ 0.5 pp clean cost for K ∈ {none}.

## PCBM-mmL (K_sub = 800, K_full = 4589; deployed head 72.04 / 49.68)

### (i) Strength x arm at K = 800

| strength (x deployed) | full | d_k800 | rand800 | d_k − deployed | d_k − random corr | d_k − full corr | sel (a) full / d_k / rand | sel (b) full / d_k / rand |
|---|---|---|---|---|---|---|---|---|
| 2e-06 (x0.01) | 72.90 / 46.60 | 73.30 / 50.85 | 73.94 / 49.12 | +1.26 / **+1.17** | +1.73 | +4.25 | 49.43 / 53.67 / 51.94 | 73.92 / 74.47 / 75.21 |
| 6e-06 (x0.03) | 73.73 / 48.10 | 73.33 / 51.11 | 74.05 / 49.50 | +1.29 / **+1.43** | +1.61 | +3.01 | 50.90 / 53.95 / 52.31 | 74.66 / 74.63 / 75.30 |
| 2e-05 (x0.1) | 74.79 / 51.05 | 73.24 / 51.64 | 74.16 / 50.34 | +1.20 / **+1.96** | +1.29 | +0.59 | 53.82 / 54.45 / 53.11 | 75.82 / 74.53 / 75.25 |
| 6e-05 (x0.3) | 71.47 / 46.24 | 72.26 / 51.06 | 73.30 / 50.22 | +0.22 / **+1.38** | +0.84 | +4.82 | 48.49 / 53.86 / 52.95 | 72.34 / 73.39 / 74.25 |
| 2e-04 (x1) | 72.13 / 50.27 | 67.52 / 46.85 | 69.31 / 46.18 | -4.52 / **-2.83** | +0.67 | -3.42 | 52.88 / 49.50 / 48.80 | 72.86 / 68.97 / 70.33 |
| 6e-04 (x3) | 65.50 / 43.78 | 56.19 / 37.07 | 58.95 / 36.88 | -15.85 / **-12.61** | +0.18 | -6.72 | 46.41 / 39.41 / 39.20 | 65.90 / 57.56 / 59.78 |
| 2e-03 (x10) | 42.58 / 28.47 | 12.70 / 8.83 | 20.81 / 13.46 | -59.34 / **-40.85** | -4.62 | -19.64 | 29.89 / 9.30 / 14.10 | 43.41 / 12.97 / 21.31 |

Chosen strength at K_sub, rule (a) / (b): full x0.1 / x0.1; dk800 x0.1 / x0.03; rand800 x0.1 / x0.03

### (ii) K curve at the tuned strength (candidates x0.1 and x0.03: the two best d_k800 strengths by (a))

| K (K/K_full) | x (a) [x (b)] | d_k | random | full bank @x | deployed | d_k − deployed | pruning: d_k − full | reg + pool: full − deployed | d_k − random | beats deployed, ≤ 0.5 pp clean cost |
|---|---|---|---|---|---|---|---|---|---|---|
| 400 (0.09) | x0.1 [x0.03] | 72.07 / 50.13 | 73.22 / 49.23 | 74.79 / 51.05 | 72.04 / 49.68 | +0.03 / +0.45 | -2.71 / -0.92 | +2.75 / +1.37 | -1.15 / +0.89 | yes |
| 800 (0.17) | x0.1 [x0.03] | 73.24 / 51.64 | 74.16 / 50.34 | 74.79 / 51.05 | 72.04 / 49.68 | +1.20 / +1.96 | -1.54 / +0.59 | +2.75 / +1.37 | -0.92 / +1.29 | yes |
| 1600 (0.35) | x0.1 [x0.1] | 73.95 / 52.19 | 74.59 / 50.96 | 74.79 / 51.05 | 72.04 / 49.68 | +1.91 / +2.51 | -0.84 / +1.14 | +2.75 / +1.37 | -0.64 / +1.22 | yes |
| 4000 (0.87) | x0.1 [x0.1] | 74.75 / 51.97 | 74.81 / 51.03 | 74.79 / 51.05 | 72.04 / 49.68 | +2.71 / +2.29 | -0.03 / +0.92 | +2.75 / +1.37 | -0.06 / +0.94 | yes |

Derived columns are clean / corrupted (pp). d_k beats the deployed head at ≤ 0.5 pp clean cost for K ∈ {400, 800, 1600, 4000}.

## (iii) DCBM full-data control (parent recipe, 1.15M train split, lambda_1 x0.1 vs x1)

| arm | fit pool, lambda_1 | clean | corrupted | − deployed clean / corr (pp) | n |
|---|---|---|---|---|---|
| deployed head | 1.15M train, 1e-4 | 69.77 | 45.13 | | |
| full | train1.15M_x1 (parent) | 69.63 ± 0.03 | 45.25 ± 0.02 | -0.14 / +0.12 | 3 |
| full | train1.15M_x0.1 | 77.21 ± 0.07 | 53.28 ± 0.09 | +7.44 / +8.15 | 3 |
| full | valpool_x1 (E7) | 68.56 ± 0.15 | 43.30 ± 0.13 | -1.21 / -1.83 | 3 |
| full | valpool_x0.1 | 73.17 ± 0.12 | 46.19 ± 0.03 | +3.40 / +1.06 | 3 |
| dk1200 | train1.15M_x1 (parent) | 69.31 ± 0.05 | 46.08 ± 0.06 | -0.46 / +0.95 | 3 |
| dk1200 | train1.15M_x0.1 | 77.27 ± 0.03 | 54.45 ± 0.08 | +7.50 / +9.32 | 3 |
| dk1200 | valpool_x1 (E7) | 68.35 ± 0.10 | 45.68 ± 0.05 | -1.42 / +0.55 | 3 |
| dk1200 | valpool_x0.1 | 73.39 ± 0.04 | 48.38 ± 0.06 | +3.62 / +3.25 | 3 |

## (iv) PCBM-mmL full-data control (family recipe, 1.15M train split, lam x0.1 vs x1)

Deltas against the registered deployed head 72.12 / 49.72 (model_mmL_seed0). Parent x1 full bank = seed 0 only (deployed head is the full-bank reference). ± = seed std (SAGA shuffle; random = three draws). '–' = not run.

| arm | fit pool, lam | clean | corrupted | − deployed clean / corr (pp) | n |
|---|---|---|---|---|---|
| deployed head | 1.15M train, 2e-4 | 72.12 | 49.72 | | |
| full | train1.15M_x1 (parent) | 72.11 ± 0.00 | 49.71 ± 0.00 | -0.01 / -0.01 | 1 |
| full | train1.15M_x0.1 | 76.49 ± 3.43 | 56.15 ± 1.24 | +4.37 / +6.43 | 3 |
| full | valpool_x1 (E7) | 72.13 ± 0.03 | 50.27 ± 0.03 | +0.01 / +0.55 | 3 |
| full | valpool_x0.1 (E16) | 74.79 ± 0.06 | 51.05 ± 0.03 | +2.67 / +1.33 | 3 |
| dk4000 | train1.15M_x1 (parent) | 71.63 ± 0.04 | 50.20 ± 0.06 | -0.49 / +0.48 | 3 |
| dk4000 | train1.15M_x0.1 | 78.33 ± 0.01 | 57.28 ± 0.02 | +6.21 / +7.56 | 3 |
| dk4000 | valpool_x1 (E7) | 71.80 ± 0.01 | 50.80 ± 0.02 | -0.32 / +1.08 | 3 |
| dk4000 | valpool_x0.1 (E16) | 74.75 ± 0.01 | 51.97 ± 0.01 | +2.63 / +2.25 | 3 |
| dk800 | train1.15M_x1 (parent) | 67.61 ± 0.00 | 45.83 ± 0.00 | -4.51 / -3.89 | 3 |
| dk800 | train1.15M_x0.1 | 76.80 ± 0.00 | 55.16 ± 0.00 | +4.68 / +5.44 | 3 |
| dk800 | valpool_x1 (E7) | 67.52 ± 0.00 | 46.85 ± 0.00 | -4.60 / -2.87 | 3 |
| dk800 | valpool_x0.1 (E16) | 73.24 ± 0.01 | 51.64 ± 0.00 | +1.12 / +1.92 | 3 |
| rand4000 | train1.15M_x1 (parent) | 71.99 ± 0.11 | 49.46 ± 0.07 | -0.13 / -0.26 | 3 |
| rand4000 | train1.15M_x0.1 | 75.78 ± 4.58 | 51.78 ± 8.62 | +3.66 / +2.06 | 3 |
| rand4000 | valpool_x1 (E7) | 72.11 ± 0.05 | 49.99 ± 0.06 | -0.01 / +0.27 | 3 |
| rand4000 | valpool_x0.1 (E16) | 74.81 ± 0.09 | 51.03 ± 0.05 | +2.69 / +1.31 | 3 |

dk4000 − full at x0.1: +1.84 clean / +1.13 corrupted (pp).
dk800 − full at x0.1: +0.31 clean / -1.00 corrupted (pp).
dk4000 − full at x1: -0.48 clean / +0.49 corrupted (pp).
dk800 − full at x1: -4.51 clean / -3.88 corrupted (pp).
dk4000 − rand4000 at x0.1: +2.56 clean / +5.51 corrupted (pp).

## (v) PCBM-mmL full-data control at lam x0.1, best-val-epoch selection (E21 rerun)

run.py --lam-mult 0.1 --select best_val (runs_lam0.1_bestval/, waves 8462527-8462531 on gpu_h100_short; 8462532-8462535 cancelled once all 12 cells were done, 2026-11-07). Same recipe as (iv) x0.1 (GLM-SAGA alpha 0.99, step 0.1, lam 2e-5, 60 epochs, bs 256, 1.15M train split); the head kept is the epoch with the highest accuracy on the val split (10 % train hold-out, not test) instead of the final path point. corrupted = sev-3 mean over the 10 corruptions (as in (iv)); 50-cell = mean over all 50 corruption x severity cells. Deltas against the deployed head 72.12 / 49.72.

| arm | seed | best epoch / run | val (best / final) | clean | corrupted | 50-cell |
|---|---|---|---|---|---|---|
| full | 0 | 40 / 60 | 80.61 / 80.54 | 78.48 | 56.96 | 55.49 |
| full | 1 | 41 / 60 | 80.60 / 78.14 | 78.48 | 56.96 | 55.49 |
| full | 2 | 44 / 60 | 80.61 / 80.54 | 78.49 | 56.96 | 55.49 |
| dk4000 | 0 | 57 / 60 | 80.47 / 80.47 | 78.34 | 57.31 | 55.82 |
| dk4000 | 1 | 57 / 60 | 80.48 / 80.48 | 78.33 | 57.31 | 55.82 |
| dk4000 | 2 | 57 / 60 | 80.47 / 79.89 | 78.34 | 57.30 | 55.81 |
| dk800 | 0 | 56 / 60 | 78.89 / 78.88 | 76.81 | 55.17 | 53.81 |
| dk800 | 1 | 57 / 60 | 78.88 / 78.87 | 76.82 | 55.17 | 53.81 |
| dk800 | 2 | 57 / 60 | 78.89 / 78.88 | 76.81 | 55.17 | 53.81 |
| rand4000 | 0 | 50 / 60 | 80.58 / 80.54 | 78.44 | 56.76 | 55.32 |
| rand4000 | 1 | 51 / 60 | 80.53 / 80.52 | 78.44 | 56.78 | 55.35 |
| rand4000 | 2 | 47 / 60 | 80.57 / 80.52 | 78.43 | 56.87 | 55.40 |

| arm | clean | corrupted | 50-cell | − deployed clean / corr (pp) | n |
|---|---|---|---|---|---|
| full | 78.48 ± 0.01 | 56.96 ± 0.00 | 55.49 ± 0.00 | +6.36 / +7.24 | 3 |
| dk4000 | 78.34 ± 0.01 | 57.31 ± 0.01 | 55.81 ± 0.01 | +6.22 / +7.59 | 3 |
| dk800 | 76.81 ± 0.01 | 55.17 ± 0.00 | 53.81 ± 0.00 | +4.69 / +5.45 | 3 |
| rand4000 | 78.44 ± 0.01 | 56.80 ± 0.05 | 55.36 ± 0.04 | +6.32 / +7.08 | 3 |

dk4000 − full at x0.1 best-val: -0.14 clean / +0.34 corrupted / +0.32 50-cell (pp).
dk800 − full at x0.1 best-val: -1.67 clean / -1.79 corrupted / -1.68 50-cell (pp).
rand4000 − full at x0.1 best-val: -0.05 clean / -0.16 corrupted / -0.14 50-cell (pp).
dk4000 − rand4000 at x0.1 best-val: -0.10 clean / +0.50 corrupted (pp).


## (vi) Retrain K grid at the the head-protocol table tuned strength (fixed over K; added 2026-11-19)

Strength = the rule-(a) choice at K* (DCBM x0.1, LF-CBM x0.3, PCBM-mmL x0.1), the same for every K and arm. Top-1 % clean / corrupted, 3-seed means (n shown if not 3); derived in pp.

### DCBM (x0.1; deployed 69.77 / 45.13; full bank 73.17 / 46.19)

| K (K/K_full) | d_k | random | d_k − deployed | d_k − full | d_k − random |
|---|---|---|---|---|---|
| 50 (0.02) | 54.32 / 29.14 | 52.56 / 23.19 | -15.45 / -15.99 | -18.86 / -17.05 | +1.76 / +5.95 |
| 100 (0.05) | 64.50 / 39.20 | 62.87 / 33.66 | -5.27 / -5.93 | -8.67 / -6.99 | +1.63 / +5.54 |
| 200 (0.10) | 69.59 / 44.98 | 68.63 / 39.81 | -0.18 / -0.15 | -3.58 / -1.21 | +0.96 / +5.17 |
| 400 (0.20) | 72.01 / 48.05 | 71.47 / 43.52 | +2.24 / +2.92 | -1.16 / +1.86 | +0.54 / +4.53 |
| 800 (0.39) | 73.06 / 48.72 | 72.79 / 45.26 | +3.29 / +3.59 | -0.11 / +2.53 | +0.27 / +3.46 |
| 1200 (0.59) | 73.39 / 48.38 | 73.05 / 45.99 | +3.62 / +3.25 | +0.21 / +2.19 | +0.33 / +2.39 |
| 1600 (0.78) | 73.40 / 47.76 | 73.17 / 46.18 | +3.63 / +2.63 | +0.23 / +1.57 | +0.23 / +1.57 |

### LF-CBM (x0.3; deployed 75.48 / 53.20; full bank 74.92 / 51.35)

| K (K/K_full) | d_k | random | d_k − deployed | d_k − full | d_k − random |
|---|---|---|---|---|---|
| 400 (0.09) | 72.50 / 51.63 | 73.29 / 48.93 | -2.98 / -1.57 | -2.42 / +0.28 | -0.79 / +2.70 |
| 800 (0.17) | 73.68 / 52.88 | 74.10 / 50.15 | -1.80 / -0.32 | -1.24 / +1.53 | -0.43 / +2.73 |
| 1200 (0.26) | 74.23 / 53.21 | 74.45 / 50.63 | -1.25 / +0.01 | -0.69 / +1.87 | -0.22 / +2.59 |
| 1600 (0.35) | 74.50 / 53.33 | 74.59 / 50.96 | -0.98 / +0.13 | -0.42 / +1.99 | -0.09 / +2.37 |
| 2000 (0.44) | 74.54 / 53.41 | 74.66 / 51.02 | -0.94 / +0.21 | -0.38 / +2.06 | -0.12 / +2.38 |
| 2400 (0.52) | 74.75 / 53.32 | 74.75 / 51.09 | -0.73 / +0.12 | -0.17 / +1.97 | +0.00 / +2.23 |
| 2800 (0.61) | 74.81 / 53.29 | 74.74 / 51.22 | -0.67 / +0.09 | -0.11 / +1.95 | +0.07 / +2.08 |
| 3200 (0.70) | 74.86 / 53.10 | 74.78 / 51.23 | -0.62 / -0.10 | -0.06 / +1.76 | +0.07 / +1.88 |
| 3600 (0.78) | 74.88 / 52.96 | 74.86 / 51.22 | -0.60 / -0.24 | -0.04 / +1.61 | +0.02 / +1.73 |
| 4000 (0.87) | 74.89 / 52.58 | 74.89 / 51.25 | -0.59 / -0.62 | -0.03 / +1.24 | +0.00 / +1.34 |

### PCBM-mmL (x0.1; deployed 72.04 / 49.68; full bank 74.79 / 51.05)

| K (K/K_full) | d_k | random | d_k − deployed | d_k − full | d_k − random |
|---|---|---|---|---|---|
| 400 (0.09) | 72.07 / 50.13 | 73.22 / 49.23 | +0.03 / +0.45 | -2.71 / -0.92 | -1.15 / +0.89 |
| 800 (0.17) | 73.24 / 51.64 | 74.16 / 50.34 | +1.20 / +1.96 | -1.54 / +0.59 | -0.92 / +1.29 |
| 1200 (0.26) | 73.80 / 52.00 | 74.46 / 50.67 | +1.76 / +2.32 | -0.99 / +0.95 | -0.66 / +1.33 |
| 1600 (0.35) | 73.95 / 52.19 | 74.59 / 50.96 | +1.91 / +2.51 | -0.84 / +1.14 | -0.64 / +1.22 |
| 2000 (0.44) | 74.26 / 52.25 | 74.61 / 50.98 | +2.22 / +2.57 | -0.52 / +1.21 | -0.35 / +1.27 |
| 2400 (0.52) | 74.28 / 52.29 | 74.74 / 51.02 | +2.24 / +2.61 | -0.50 / +1.24 | -0.46 / +1.27 |
| 2800 (0.61) | 74.33 / 52.22 | 74.76 / 51.07 | +2.29 / +2.54 | -0.46 / +1.18 | -0.43 / +1.15 |
| 3200 (0.70) | 74.59 / 52.16 | 74.78 / 51.04 | +2.55 / +2.48 | -0.20 / +1.11 | -0.19 / +1.12 |
| 3600 (0.78) | 74.65 / 52.17 | 74.81 / 51.03 | +2.61 / +2.49 | -0.13 / +1.12 | -0.16 / +1.13 |
| 4000 (0.87) | 74.75 / 51.97 | 74.81 / 51.03 | +2.71 / +2.29 | -0.03 / +0.92 | -0.06 / +0.94 |


## Reading

**Strength (a).** Lowering the strength below x0.1 changes nothing for DCBM. d_k400 is 48.0 corrupted at x0.01, x0.03 and x0.1, and the selection metric ties x0.03 and x0.1 (50.94). The E7 grid edge is a plateau, not a missed optimum. For PCBM-mmL, x0.1 is now an interior optimum. d_k800 selection goes 53.67 / 53.95 / 54.45 / 53.86 for x0.01 / x0.03 / x0.1 / x0.3, and test corrupted is 50.85 / 51.11 / 51.64 / 51.06. K-sweep candidates were x0.03 and x0.1 (DCBM, PCBM-mmL) and x0.3 and x0.1 (LF-CBM). Rule (b) (clean hold) picks the same strength at 8 of 12 (family, K) points. It differs at DCBM K 1200, LF-CBM K 400 and PCBM-mmL K 400 / 800, always toward the other candidate.

**K curve.** DCBM: the tuned refit beats the deployed head at K 400, 800 and 1200 (+2.9 / +3.6 / +3.3 pp corrupted, with clean +2.4 to +3.6), so the gain holds from K 400 up to 1200. It fails at K 100 (−5.9 / −5.1). The pruning share (d_k − own full bank) is nearly flat at +2.6 / +2.5 / +2.2 pp corrupted. The regularizer-plus-pool share is +0.3 (x0.03) or +1.1 (x0.1), so pruning carries most of the DCBM margin at every K. LF-CBM: d_k never beats the deployed head at ≤ 0.5 pp clean cost. The closest point is K 1600 (+0.13 corrupted at −0.98 clean). The pruning share peaks there (+2.0) but cannot offset the −1.85 pp that the smaller pool costs the full bank. PCBM-mmL: d_k beats the deployed head at every K (+0.45 / +1.96 / +2.51 / +2.29 pp corrupted at K 400 / 800 / 1600 / 4000). The regularizer-plus-pool share is a constant +1.37. The pruning share grows from −0.92 (K 400) to +0.59 (800) and +1.14 (1600), then falls to +0.92 (4000). So the PCBM small-K margin is a better-regularized head, and pruning adds roughly half of the margin from K 1600 on. d_k beats random on corrupted accuracy at every K for all three families (DCBM +2.4 to +5.5, LF-CBM +1.7 to +2.7, PCBM-mmL +0.9 to +1.3). On clean accuracy random is equal or better for LF-CBM and PCBM-mmL.

**Full-data control (c).** The E7 gain is not a property of the 128k pool. The deployed DCBM head is over-regularized at full data. The upstream recipe on the 1.15M train split with lambda_1 = 1e-5 gives 77.21 / 53.28 (full bank) and 77.27 / 54.45 (d_k1200). That is +7.4 / +8.2 and +7.5 / +9.3 pp over the deployed head (69.77 / 45.13), with seed std ≤ 0.1. The deployed lambda_1 = 1e-4 was the smallest value of the `imagenet_baseline` sweep grid (a corner; its config already notes "consider extending to 1e-5"). At x0.1 the full-data heads are about 4 pp clean and 5 to 7 pp corrupted above every val-pool refit. Every "d_k − deployed" margin in E7 and E16 is therefore measured against an under-tuned baseline. Measured against the retuned full-data head, every val-pool refit loses. The pruning effect survives retuning: d_k1200 − full = +0.06 clean / +1.17 corrupted at x0.1 (vs −0.32 / +0.83 at x1). The val-pool full bank at x0.1 already beats the deployed head by +3.4 clean even with 10x less data, which suggests the PCBM-mmL deployed head (lam 2e-4) may be over-regularized too. That is untested at full data. LF-CBM shows no such sign.
