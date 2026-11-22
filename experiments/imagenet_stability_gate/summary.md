# Stability gate on the deployed model: summary

Supported only if an arm beats the deployed model on corrupted accuracy at <= 0.5 pp clean cost AND beats its permuted / random-init control. Accuracies in %, Δ in pp; CIs = 1,000 paired bootstrap draws over test images.

### imagenet / dcbm

| row | clean | sev-3 mean | all-sev mean | Δ sev-3 vs deployed [95% CI] | Δ clean [95% CI] | note |
|---|---|---|---|---|---|---|
| stock (deployed) | 69.77 | 45.13 | 44.17 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |  |
| A @ tau chosen on corrupted sev-3 train pool (tau=10) | 69.75 | 45.18 | 44.21 | +0.05 [+0.01, +0.09] | -0.02 [-0.12, +0.07] |  |
|   permuted d_k control, same tau (mean of 3) | 69.53 | 44.69 | 43.76 | -0.44 | -0.24 | perm range sev3 44.65-44.72 |
| A @ tau chosen on clean val = identity | 69.77 | 45.13 | 44.17 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |  |
| B gate (init d_k), 3 seeds | 69.54 | 47.95 | 46.85 | +2.82 [+2.74, +2.91] | -0.23 [-0.38, -0.07] | sev3 sd 0.00; CI = seed 0; rho(w,d_k) -0.49; w mean 0.882; init tau=10 |
| B gate, random init (permuted w), 3 seeds | 69.54 | 47.95 | 46.85 | +2.82 [+2.74, +2.92] | -0.23 [-0.41, -0.09] | sev3 sd 0.00; CI = seed 0; rho(w,d_k) -0.42; w mean 0.882; init tau=10 |
| B gate, flat init (mean w, no d_k), 3 seeds | 69.55 | 47.95 | 46.85 | +2.82 [+2.74, +2.91] | -0.22 [-0.37, -0.06] | sev3 sd 0.00; CI = seed 0; rho(w,d_k) -0.43; w mean 0.882; init tau=10 |
| B scalar gate (1 param), 3 seeds | 69.76 | 45.12 | 44.17 | -0.00 [-0.01, -0.00] | -0.01 [-0.02, -0.00] | sev3 sd 0.00; CI = seed 0; rho(w,d_k) +nan; w mean 0.999; init tau=10 |
| B2 gate + bias (init d_k), 3 seeds | 69.09 | 49.69 | 48.39 | +4.56 [+4.42, +4.67] | -0.68 [-0.91, -0.47] | sev3 sd 0.01; CI = seed 0; rho(w,d_k) -0.46; w mean 0.916; init tau=10 |
| ReStd (reference) | 69.97 | 52.36 | 50.96 | +7.23 | +0.20 | all-sev delta CI [+6.65, +6.92] |
| LPR (reference) | 71.06 | 57.56 | 55.39 | +12.44 | +1.29 | all-sev delta CI [+11.02, +11.41] |

ReStd / LPR read from `experiments/post_hoc_adaptation_xfamily/recovery/imagenet/dcbm.json` (Δ sev-3 computed against this run's deployed numbers; that file only carries an all-severity CI).

Arm-A τ curve (w = exp(-(d_k/median)/τ)); selection on corrupted pool -> tau=10, on clean val -> identity

| τ | pool corrupt acc | clean val acc | test clean | test sev-3 | Δ sev-3 [CI] | test all-sev | perm clean | perm sev-3 |
|---|---|---|---|---|---|---|---|---|
| identity | 47.99 | 71.77 | 69.77 | 45.13 | +0.00 [+0.00, +0.00] | 44.17 |  |  |
| tau=0.1 | 0.11 | 0.10 | 0.10 | 0.10 | -45.03 [-45.34, -44.72] | 0.10 | 0.10 | 0.10 |
| tau=0.1778 | 0.11 | 0.10 | 0.10 | 0.10 | -45.03 [-45.34, -44.72] | 0.10 | 0.10 | 0.10 |
| tau=0.3162 | 0.26 | 0.47 | 0.45 | 0.20 | -44.92 [-45.24, -44.62] | 0.21 | 0.38 | 0.18 |
| tau=0.5623 | 7.61 | 23.69 | 22.94 | 7.05 | -38.07 [-38.39, -37.78] | 7.64 | 15.27 | 4.82 |
| tau=1 | 36.19 | 62.23 | 59.90 | 34.17 | -10.95 [-11.16, -10.73] | 33.74 | 52.03 | 26.90 |
| tau=1.778 | 45.59 | 69.82 | 67.50 | 42.99 | -2.13 [-2.25, -2.02] | 42.03 | 64.30 | 38.77 |
| tau=3.162 | 47.49 | 71.28 | 69.17 | 44.72 | -0.41 [-0.48, -0.34] | 43.75 | 68.03 | 42.77 |
| tau=5.623 | 48.00 | 71.64 | 69.69 | 45.10 | -0.03 [-0.08, +0.02] | 44.15 | 69.20 | 44.15 |
| tau=10 | 48.07 | 71.75 | 69.75 | 45.18 | +0.05 [+0.01, +0.09] | 44.21 | 69.53 | 44.69 |
| tau=17.78 | 48.07 | 71.75 | 69.76 | 45.16 | +0.04 [+0.01, +0.07] | 44.21 | 69.70 | 44.92 |
| tau=31.62 | 48.03 | 71.75 | 69.77 | 45.14 | +0.01 [-0.01, +0.03] | 44.19 | 69.75 | 45.02 |
| tau=56.23 | 48.02 | 71.77 | 69.78 | 45.14 | +0.01 [-0.00, +0.02] | 44.18 | 69.75 | 45.06 |
| tau=100 | 47.98 | 71.77 | 69.78 | 45.13 | +0.01 [-0.00, +0.02] | 44.18 | 69.74 | 45.09 |

B3 leave-one-corruption-out (gate, seed 0): sev-3 accuracy on the held-out type

| held-out | deployed | LOCO gate | full-pool gate (seed 0) | LOCO clean |
|---|---|---|---|---|
| motion_blur | 33.79 | 36.18 | 36.51 | 69.52 |
| gaussian_noise | 30.26 | 32.80 | 33.05 | 69.53 |
| jpeg_compression | 48.69 | 49.47 | 49.75 | 69.53 |
| fog | 45.69 | 47.37 | 47.49 | 69.54 |
| random_pixel_dropout | 35.03 | 39.35 | 39.96 | 69.61 |
| salt_and_pepper | 36.46 | 39.99 | 40.39 | 69.55 |
| sparse_random_occlusion | 53.22 | 56.72 | 57.12 | 69.51 |
| patch_masking | 59.73 | 61.55 | 61.73 | 69.51 |
| row_column_dropout | 53.18 | 55.39 | 55.75 | 69.54 |
| structured_pixel_dropout | 55.20 | 57.68 | 57.72 | 69.53 |
| mean | 45.13 | 47.65 | 47.95 | |

### imagenet / lfcbm

| row | clean | sev-3 mean | all-sev mean | Δ sev-3 vs deployed [95% CI] | Δ clean [95% CI] | note |
|---|---|---|---|---|---|---|
| stock (deployed) | 75.48 | 53.20 | 51.95 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |  |
| A @ tau chosen on corrupted sev-3 train pool (tau=3.162) | 74.99 | 54.12 | 52.75 | +0.91 [+0.83, +0.99] | -0.49 [-0.64, -0.34] |  |
|   permuted d_k control, same tau (mean of 3) | 74.96 | 52.15 | 51.00 | -1.05 | -0.52 | perm range sev3 52.04-52.36 |
| A @ tau chosen on clean val = identity | 75.48 | 53.20 | 51.95 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |  |
| B gate (init d_k), 3 seeds | 75.13 | 55.31 | 53.79 | +2.10 [+2.03, +2.19] | -0.35 [-0.48, -0.22] | sev3 sd 0.02; CI = seed 0; rho(w,d_k) -0.36; w mean 0.939; init tau=3.162 |
| B gate, random init (permuted w), 3 seeds | 75.14 | 55.30 | 53.78 | +2.10 [+2.02, +2.19] | -0.34 [-0.47, -0.21] | sev3 sd 0.02; CI = seed 0; rho(w,d_k) -0.26; w mean 0.938; init tau=3.162 |
| B gate, flat init (mean w, no d_k), 3 seeds | 75.13 | 55.30 | 53.78 | +2.10 [+2.03, +2.19] | -0.35 [-0.49, -0.23] | sev3 sd 0.02; CI = seed 0; rho(w,d_k) -0.26; w mean 0.938; init tau=3.162 |
| B scalar gate (1 param), 3 seeds | 75.48 | 53.20 | 51.95 | -0.00 [-0.01, -0.00] | -0.00 [-0.01, +0.01] | sev3 sd 0.00; CI = seed 0; rho(w,d_k) +nan; w mean 0.996; init tau=3.162 |
| B2 gate + bias (init d_k), 3 seeds | 74.82 | 55.81 | 54.23 | +2.61 [+2.50, +2.70] | -0.65 [-0.91, -0.55] | sev3 sd 0.01; CI = seed 0; rho(w,d_k) -0.31; w mean 0.952; init tau=3.162 |
| ReStd (reference) | 75.49 | 57.73 | 56.21 | +4.52 | +0.01 | all-sev delta CI [+4.15, +4.35] |
| LPR (reference) | 69.77 | 57.28 | 55.01 | +4.08 | -5.71 | all-sev delta CI [+2.88, +3.24] |

ReStd / LPR read from `experiments/post_hoc_adaptation_xfamily/recovery/imagenet/lfcbm.json` (Δ sev-3 computed against this run's deployed numbers; that file only carries an all-severity CI).

Arm-A τ curve (w = exp(-(d_k/median)/τ)); selection on corrupted pool -> tau=3.162, on clean val -> identity

| τ | pool corrupt acc | clean val acc | test clean | test sev-3 | Δ sev-3 [CI] | test all-sev | perm clean | perm sev-3 |
|---|---|---|---|---|---|---|---|---|
| identity | 55.99 | 77.23 | 75.48 | 53.20 | +0.00 [+0.00, +0.00] | 51.95 |  |  |
| tau=0.1 | 0.14 | 0.10 | 0.10 | 0.10 | -53.10 [-53.40, -52.78] | 0.10 | 0.10 | 0.10 |
| tau=0.1778 | 0.14 | 0.10 | 0.10 | 0.10 | -53.10 [-53.40, -52.78] | 0.10 | 0.10 | 0.10 |
| tau=0.3162 | 0.49 | 0.75 | 0.73 | 0.40 | -52.81 [-53.12, -52.49] | 0.39 | 0.69 | 0.46 |
| tau=0.5623 | 31.85 | 53.05 | 51.51 | 29.82 | -23.38 [-23.67, -23.10] | 29.47 | 54.10 | 29.78 |
| tau=1 | 52.77 | 72.64 | 70.88 | 50.12 | -3.08 [-3.25, -2.90] | 48.94 | 70.49 | 46.00 |
| tau=1.778 | 56.37 | 76.02 | 74.02 | 53.51 | +0.31 [+0.19, +0.42] | 52.22 | 73.87 | 50.52 |
| tau=3.162 | 57.06 | 76.87 | 74.99 | 54.12 | +0.91 [+0.83, +0.99] | 52.75 | 74.96 | 52.15 |
| tau=5.623 | 56.84 | 77.10 | 75.24 | 53.95 | +0.74 [+0.69, +0.79] | 52.62 | 75.29 | 52.76 |
| tau=10 | 56.58 | 77.19 | 75.36 | 53.70 | +0.49 [+0.45, +0.53] | 52.41 | 75.38 | 52.99 |
| tau=17.78 | 56.34 | 77.20 | 75.41 | 53.52 | +0.31 [+0.29, +0.34] | 52.24 | 75.44 | 53.11 |
| tau=31.62 | 56.17 | 77.21 | 75.45 | 53.39 | +0.18 [+0.16, +0.20] | 52.12 | 75.46 | 53.16 |
| tau=56.23 | 56.08 | 77.22 | 75.46 | 53.32 | +0.11 [+0.10, +0.13] | 52.05 | 75.46 | 53.18 |
| tau=100 | 56.05 | 77.23 | 75.46 | 53.27 | +0.07 [+0.06, +0.08] | 52.01 | 75.48 | 53.19 |

B3 leave-one-corruption-out (gate, seed 0): sev-3 accuracy on the held-out type

| held-out | deployed | LOCO gate | full-pool gate (seed 0) | LOCO clean |
|---|---|---|---|---|
| motion_blur | 43.74 | 44.71 | 45.04 | 75.13 |
| gaussian_noise | 39.63 | 40.80 | 40.99 | 75.13 |
| jpeg_compression | 57.97 | 57.96 | 58.02 | 75.11 |
| fog | 55.03 | 55.62 | 55.75 | 75.10 |
| random_pixel_dropout | 43.84 | 46.98 | 47.94 | 75.13 |
| salt_and_pepper | 44.03 | 46.84 | 47.50 | 75.11 |
| sparse_random_occlusion | 60.82 | 64.29 | 65.01 | 75.15 |
| patch_masking | 66.76 | 67.68 | 67.82 | 75.14 |
| row_column_dropout | 57.04 | 57.91 | 60.40 | 75.13 |
| structured_pixel_dropout | 63.18 | 64.64 | 64.67 | 75.07 |
| mean | 53.20 | 54.74 | 55.31 | |

### imagenet / pcbm

| row | clean | sev-3 mean | all-sev mean | Δ sev-3 vs deployed [95% CI] | Δ clean [95% CI] | note |
|---|---|---|---|---|---|---|
| stock (deployed) | 72.12 | 49.72 | 48.69 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |  |
| A @ tau chosen on corrupted sev-3 train pool (tau=10) | 72.06 | 49.82 | 48.80 | +0.10 [+0.05, +0.15] | -0.06 [-0.17, +0.05] |  |
|   permuted d_k control, same tau (mean of 3) | 72.01 | 49.35 | 48.38 | -0.37 | -0.11 | perm range sev3 49.30-49.41 |
| A @ tau chosen on clean val (tau=17.78) | 72.11 | 49.80 | 48.78 | +0.08 [+0.05, +0.11] | -0.00 [-0.08, +0.08] |  |
|   permuted d_k control, same tau (mean of 3) | 72.06 | 49.54 | 48.55 | -0.18 | -0.05 | perm range sev3 49.51-49.58 |
| B gate (init d_k), 3 seeds | 71.87 | 51.41 | 50.17 | +1.69 [+1.63, +1.76] | -0.25 [-0.38, -0.14] | sev3 sd 0.01; CI = seed 0; rho(w,d_k) -0.19; w mean 0.950; init tau=10 |
| B gate, random init (permuted w), 3 seeds | 71.88 | 51.41 | 50.17 | +1.69 [+1.63, +1.76] | -0.24 [-0.37, -0.13] | sev3 sd 0.01; CI = seed 0; rho(w,d_k) -0.10; w mean 0.949; init tau=10 |
| B gate, flat init (mean w, no d_k), 3 seeds | 71.87 | 51.41 | 50.17 | +1.69 [+1.62, +1.76] | -0.24 [-0.37, -0.13] | sev3 sd 0.01; CI = seed 0; rho(w,d_k) -0.10; w mean 0.949; init tau=10 |
| B scalar gate (1 param), 3 seeds | 72.12 | 49.72 | 48.69 | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.01] | sev3 sd 0.00; CI = seed 0; rho(w,d_k) +nan; w mean 0.999; init tau=10 |
| B2 gate + bias (init d_k), 3 seeds | 71.15 | 52.21 | 50.85 | +2.50 [+2.37, +2.58] | -0.96 [-1.17, -0.77] | sev3 sd 0.03; CI = seed 0; rho(w,d_k) -0.09; w mean 0.942; init tau=10 |
| ReStd (reference) | 72.17 | 54.51 | 53.10 | +4.79 | +0.05 | all-sev delta CI [+4.29, +4.50] |
| LPR (reference) | 70.32 | 57.59 | 55.36 | +7.87 | -1.80 | all-sev delta CI [+6.46, +6.86] |

ReStd / LPR read from `experiments/post_hoc_adaptation_xfamily/recovery/imagenet/pcbm.json` (Δ sev-3 computed against this run's deployed numbers; that file only carries an all-severity CI).

Arm-A τ curve (w = exp(-(d_k/median)/τ)); selection on corrupted pool -> tau=10, on clean val -> tau=17.78

| τ | pool corrupt acc | clean val acc | test clean | test sev-3 | Δ sev-3 [CI] | test all-sev | perm clean | perm sev-3 |
|---|---|---|---|---|---|---|---|---|
| identity | 52.47 | 73.87 | 72.12 | 49.72 | +0.00 [+0.00, +0.00] | 48.69 |  |  |
| tau=0.1 | 0.13 | 0.16 | 0.15 | 0.13 | -49.59 [-49.90, -49.27] | 0.13 | 0.11 | 0.10 |
| tau=0.1778 | 0.22 | 0.22 | 0.20 | 0.18 | -49.54 [-49.86, -49.22] | 0.17 | 0.26 | 0.22 |
| tau=0.3162 | 0.79 | 1.14 | 1.05 | 0.73 | -48.99 [-49.30, -48.67] | 0.71 | 1.23 | 0.80 |
| tau=0.5623 | 11.07 | 21.84 | 21.22 | 10.22 | -39.49 [-39.82, -39.17] | 10.29 | 30.79 | 15.71 |
| tau=1 | 40.67 | 60.90 | 59.20 | 38.32 | -11.40 [-11.64, -11.15] | 37.74 | 60.81 | 37.47 |
| tau=1.778 | 49.33 | 70.10 | 68.35 | 46.72 | -3.00 [-3.17, -2.84] | 45.81 | 68.46 | 44.87 |
| tau=3.162 | 51.92 | 72.88 | 70.95 | 49.12 | -0.59 [-0.70, -0.49] | 48.11 | 71.08 | 47.84 |
| tau=5.623 | 52.44 | 73.60 | 71.86 | 49.72 | +0.01 [-0.07, +0.07] | 48.70 | 71.84 | 48.94 |
| tau=10 | 52.56 | 73.86 | 72.06 | 49.82 | +0.10 [+0.05, +0.15] | 48.80 | 72.01 | 49.35 |
| tau=17.78 | 52.56 | 73.90 | 72.11 | 49.80 | +0.08 [+0.05, +0.11] | 48.78 | 72.06 | 49.54 |
| tau=31.62 | 52.55 | 73.88 | 72.14 | 49.77 | +0.05 [+0.02, +0.07] | 48.75 | 72.10 | 49.62 |
| tau=56.23 | 52.51 | 73.87 | 72.15 | 49.75 | +0.03 [+0.01, +0.05] | 48.73 | 72.11 | 49.67 |
| tau=100 | 52.49 | 73.85 | 72.13 | 49.74 | +0.02 [+0.01, +0.04] | 48.71 | 72.11 | 49.69 |

B3 leave-one-corruption-out (gate, seed 0): sev-3 accuracy on the held-out type

| held-out | deployed | LOCO gate | full-pool gate (seed 0) | LOCO clean |
|---|---|---|---|---|
| motion_blur | 39.11 | 40.07 | 40.53 | 71.85 |
| gaussian_noise | 36.32 | 37.21 | 37.43 | 71.83 |
| jpeg_compression | 54.52 | 54.65 | 54.71 | 71.79 |
| fog | 51.29 | 51.95 | 52.00 | 71.84 |
| random_pixel_dropout | 40.49 | 42.87 | 43.82 | 71.93 |
| salt_and_pepper | 40.84 | 42.92 | 43.49 | 71.88 |
| sparse_random_occlusion | 57.63 | 59.44 | 60.59 | 71.85 |
| patch_masking | 63.51 | 64.04 | 64.19 | 71.82 |
| row_column_dropout | 53.93 | 54.59 | 56.59 | 71.87 |
| structured_pixel_dropout | 59.54 | 60.82 | 60.79 | 71.84 |
| mean | 49.72 | 50.85 | 51.41 | |
