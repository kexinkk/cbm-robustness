# Fine-K zero-out sweep: summary

Zero-out = deployed concept layer, scaler and head; pruned standardized inputs set to 0 (DCBM softmax over the full bank). d_k = keep the K lowest-d_k concepts (deterministic). Random = mean of three draws (min-max in the CSV). Top-1 %, clean test split / severity-3 mean over ten corruptions; gains in pp vs the deployed model (= K_full row). CI = paired per-image bootstrap, 2,000 resamples, 95 %.

## Crossing table (d_k arm)

| dataset | family | K_full | deployed clean / sev-3 | K (0.5 pp) | clean Δ / sev-3 gain [CI] | K (1 pp) | gain [CI] | K (2 pp) | gain [CI] | argmax sev-3 K | gain [CI] / clean Δ | parity window (clean ≥ dep − 0.5, sev-3 > dep) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CUB | DCBM | 1024 | 75.75 / 35.10 | 890 (87 %) | -0.28 / +4.66 [+4.09, +5.21] | 870 | +5.12 [+4.52, +5.68] | 768 | +4.96 [+4.33, +5.56] | 620 | +6.88 [+6.16, +7.57] / -4.76 | 890-900, 920-1020 |
| CUB | LF-CBM | 329 | 75.13 / 39.65 | none | – | 320 | +0.58 [+0.24, +0.93] | 320 | +0.58 [+0.24, +0.93] | 320 | +0.58 [+0.24, +0.93] / -0.91 | none |
| CUB | PCBM | 112 | 77.67 / 50.80 | 110 (98 %) | -0.24 / -0.63 [-0.77, -0.49] | 110 | -0.63 [-0.77, -0.49] | 105 | -0.79 [-1.07, -0.53] | 110 | -0.63 [-0.77, -0.49] / -0.24 | none |
| ImageNet | DCBM | 2048 | 69.77 / 45.13 | 1820 (89 %) | -0.45 / +0.53 [+0.44, +0.63] | 1760 | -0.03 [-0.15, +0.09] | 1690 | -0.68 [-0.82, -0.52] | 1910 | +0.74 [+0.67, +0.82] / -0.14 | 1820-2040 |
| ImageNet | LF-CBM | 4589 | 75.48 / 53.20 | 4560 (99 %) | -0.43 / +0.23 [+0.16, +0.30] | 4530 | +0.00 [-0.09, +0.09] | 4480 | -0.76 [-0.89, -0.64] | 4560 | +0.23 [+0.16, +0.30] / -0.43 | 4560-4580 |
| ImageNet | PCBM-mmL | 4589 | 72.04 / 49.68 | 4570 (100 %) | -0.33 / -0.13 [-0.19, -0.08] | 4560 | -0.31 [-0.37, -0.24] | 4540 | -1.10 [-1.21, -0.99] | 4580 | -0.05 [-0.09, -0.01] / -0.18 | none |

K (tol) = smallest K < K_full whose clean accuracy is at least deployed − tol; the row gives clean Δ / sev-3 gain at that K. Window = grid K values with clean ≥ deployed − 0.5 pp and sev-3 > deployed.

## Random arm (control, mean of three draws, coarse grid)

| dataset | family | K (0.5 pp) | clean Δ / sev-3 gain | K (1 pp) | gain | K (2 pp) | gain | argmax sev-3 K | gain / clean Δ | parity window |
|---|---|---|---|---|---|---|---|---|---|---|
| CUB | DCBM | 1000 (98 %) | -0.26 / +0.09 | 950 | -0.34 | 850 | -2.54 | 1000 | +0.09 / -0.26 | 1000 |
| CUB | LF-CBM | none | – | none | – | none | – | 300 | -2.60 / -3.50 | none |
| CUB | PCBM | none | – | none | – | none | – | 100 | -2.88 / -2.80 | none |
| ImageNet | DCBM | none | – | none | – | none | – | 2007 | -1.50 / -2.66 | none |
| ImageNet | LF-CBM | none | – | 4550 | -0.74 | 4497 | -1.55 | 4550 | -0.74 / -0.71 | none |
| ImageNet | PCBM-mmL | none | – | none | – | 4550 | -0.85 | 4550 | -0.85 / -1.04 | none |

## Reproduction checks

| dataset | family | rows checked | max abs diff (all compared accuracies) | pass (identical correct counts) |
|---|---|---|---|---|
| CUB | DCBM | 17 | 0.00e+00 | yes |
| CUB | LF-CBM | 17 | 0.00e+00 | yes |
| CUB | PCBM | 17 | 0.00e+00 | yes |
| ImageNet | DCBM | 61 | 3.59e-08 | yes |
| ImageNet | LF-CBM | 73 | 4.19e-08 | yes |
| ImageNet | PCBM-mmL | 73 | 4.64e-08 | yes |

## Per dataset × family

### CUB DCBM

Verdict: in-place removal of the fragile tail is free on CUB: K = 890 (clean -0.28 pp), sev-3 gain +4.66 pp, CI lower +4.09.
Clean-parity K (< K_full, 0.5 pp) with positive sev-3 gain exists: yes.

Per-corruption sev-3 at K = 890 (0.5 pp parity) vs deployed:

| corruption | deployed | zero-out d_k | Δ pp |
|---|---|---|---|
| fog | 41.13 | 46.01 | +4.88 |
| gaussian_noise | 26.16 | 29.50 | +3.33 |
| motion_blur | 27.56 | 31.81 | +4.25 |
| patch_masking | 38.04 | 46.31 | +8.27 |
| salt_and_pepper | 35.62 | 36.88 | +1.26 |
| jpeg_compression | 38.00 | 39.94 | +1.93 |
| row_column_dropout | 41.85 | 46.53 | +4.68 |
| random_pixel_dropout | 30.10 | 32.53 | +2.43 |
| sparse_random_occlusion | 28.98 | 36.56 | +7.58 |
| structured_pixel_dropout | 43.55 | 51.57 | +8.03 |

Paired bootstrap at K = 890: sev-3 gain +4.66 pp [+4.09, +5.21], clean Δ -0.28 pp [-0.85, +0.29].

### CUB LF-CBM

Verdict: no K < K_full reaches clean parity (0.5 pp); the in-place gain is paid for in clean accuracy.
Clean-parity K (< K_full, 0.5 pp) with positive sev-3 gain exists: no.

### CUB PCBM

Verdict: gain at clean parity -0.63 pp < +1 pp: the in-place gain is paid for in clean accuracy (see trade-off curve).
Clean-parity K (< K_full, 0.5 pp) with positive sev-3 gain exists: no.

Per-corruption sev-3 at K = 110 (0.5 pp parity) vs deployed:

| corruption | deployed | zero-out d_k | Δ pp |
|---|---|---|---|
| fog | 55.16 | 54.52 | -0.64 |
| gaussian_noise | 34.64 | 34.33 | -0.31 |
| motion_blur | 40.42 | 39.39 | -1.04 |
| patch_masking | 58.87 | 58.53 | -0.35 |
| salt_and_pepper | 44.98 | 44.44 | -0.54 |
| jpeg_compression | 50.59 | 49.98 | -0.60 |
| row_column_dropout | 59.29 | 58.54 | -0.74 |
| random_pixel_dropout | 43.65 | 42.84 | -0.81 |
| sparse_random_occlusion | 60.63 | 59.98 | -0.66 |
| structured_pixel_dropout | 59.80 | 59.20 | -0.60 |

Paired bootstrap at K = 110: sev-3 gain -0.63 pp [-0.77, -0.49], clean Δ -0.24 pp [-0.50, +0.03].

### ImageNet DCBM

Verdict: expected <= +0.7 pp at clean parity: confirmed (<= +0.7 pp), gain +0.53 pp at K = 1820.
Clean-parity K (< K_full, 0.5 pp) with positive sev-3 gain exists: yes.

Per-corruption sev-3 at K = 1820 (0.5 pp parity) vs deployed:

| corruption | deployed | zero-out d_k | Δ pp |
|---|---|---|---|
| fog | 45.69 | 45.49 | -0.20 |
| gaussian_noise | 30.26 | 30.54 | +0.28 |
| motion_blur | 33.79 | 33.77 | -0.02 |
| patch_masking | 59.73 | 60.01 | +0.27 |
| salt_and_pepper | 36.46 | 38.02 | +1.56 |
| jpeg_compression | 48.69 | 48.49 | -0.20 |
| row_column_dropout | 53.18 | 53.66 | +0.48 |
| random_pixel_dropout | 35.03 | 37.15 | +2.11 |
| sparse_random_occlusion | 53.22 | 53.88 | +0.66 |
| structured_pixel_dropout | 55.20 | 55.60 | +0.39 |

Paired bootstrap at K = 1820: sev-3 gain +0.53 pp [+0.44, +0.63], clean Δ -0.45 pp [-0.59, -0.31].

### ImageNet LF-CBM

Verdict: expected <= +0.7 pp at clean parity: confirmed (<= +0.7 pp), gain +0.23 pp at K = 4560.
Clean-parity K (< K_full, 0.5 pp) with positive sev-3 gain exists: yes.

Per-corruption sev-3 at K = 4560 (0.5 pp parity) vs deployed:

| corruption | deployed | zero-out d_k | Δ pp |
|---|---|---|---|
| fog | 55.02 | 54.65 | -0.37 |
| gaussian_noise | 39.63 | 39.35 | -0.28 |
| motion_blur | 43.74 | 43.39 | -0.34 |
| patch_masking | 66.76 | 66.72 | -0.04 |
| salt_and_pepper | 44.04 | 44.85 | +0.81 |
| jpeg_compression | 57.98 | 57.55 | -0.43 |
| row_column_dropout | 57.05 | 57.11 | +0.06 |
| random_pixel_dropout | 43.84 | 44.34 | +0.50 |
| sparse_random_occlusion | 60.82 | 63.04 | +2.22 |
| structured_pixel_dropout | 63.18 | 63.35 | +0.17 |

Paired bootstrap at K = 4560: sev-3 gain +0.23 pp [+0.16, +0.30], clean Δ -0.43 pp [-0.52, -0.34].

### ImageNet PCBM-mmL

Verdict: expected <= +0.7 pp at clean parity: confirmed (<= +0.7 pp), gain -0.13 pp at K = 4570.
Clean-parity K (< K_full, 0.5 pp) with positive sev-3 gain exists: no.

Per-corruption sev-3 at K = 4570 (0.5 pp parity) vs deployed:

| corruption | deployed | zero-out d_k | Δ pp |
|---|---|---|---|
| fog | 51.31 | 51.11 | -0.21 |
| gaussian_noise | 36.32 | 36.15 | -0.17 |
| motion_blur | 39.14 | 38.97 | -0.17 |
| patch_masking | 63.51 | 63.23 | -0.28 |
| salt_and_pepper | 40.80 | 40.68 | -0.12 |
| jpeg_compression | 54.49 | 54.24 | -0.25 |
| row_column_dropout | 53.89 | 53.70 | -0.20 |
| random_pixel_dropout | 40.37 | 40.41 | +0.04 |
| sparse_random_occlusion | 57.49 | 57.50 | +0.01 |
| structured_pixel_dropout | 59.48 | 59.48 | -0.00 |

Paired bootstrap at K = 4570: sev-3 gain -0.13 pp [-0.19, -0.08], clean Δ -0.33 pp [-0.41, -0.26].

