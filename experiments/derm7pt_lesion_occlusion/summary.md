# Derm7pt lesion occlusion, six deployed CBMs (2026-11-15)

Test-time occlusion of the deployed models (no retraining), Ch 6 clean frame, 310 test images with a kept SAM2 pseudo-lesion mask (n_melanoma in the json). definitions in config.yaml.

## Condition (a) on all 395 test images vs the reference clean AUROC

| model | AUROC (a), 395 | ± | reference | abs diff | reference file |
|---|---|---|---|---|---|
| DCBM | 0.8162 | 0.047 | 0.8161 | 0.0001 | experiments/derm7pt_failure_analysis/dcbm/output.json |
| LF-CBM | 0.7774 | 0.052 | 0.7771 | 0.0003 | experiments/derm7pt_failure_analysis/lfcbm/output.json |
| PCBM | 0.7963 | 0.050 | 0.7965 | 0.0001 | experiments/derm7pt_failure_analysis/pcbm/output.json |
| CFM | 0.7630 | 0.051 | 0.7631 | 0.0001 | experiments/derm7pt_failure_analysis/cfm/output.json |
| SALF-CBM | 0.7574 | 0.053 | 0.7575 | 0.0001 | experiments/derm7pt_failure_analysis/salfcbm/output.json |
| SL-CBM | 0.8357 | 0.042 | 0.8357 | 0.0000 | experiments/derm7pt_failure_analysis/slcbm/output.json |

## AUROC melanoma vs rest (retained share of the clean AUROC above chance), clean frame, n = 310

| model | (a) full | (b) lesion black | (c) lesion skin-fill | (d) lesion box black | (e) skin black | (f) skin lesion-fill |
|---|---|---|---|---|---|---|
| DCBM | 0.853 ± 0.054 | 0.653 ± 0.084 (0.43) | 0.647 ± 0.085 (0.42) | 0.630 ± 0.089 (0.37) | 0.681 ± 0.073 (0.51) | 0.673 ± 0.074 (0.49) |
| LF-CBM | 0.817 ± 0.055 | 0.678 ± 0.075 (0.56) | 0.670 ± 0.080 (0.54) | 0.585 ± 0.087 (0.27) | 0.676 ± 0.067 (0.56) | 0.744 ± 0.066 (0.77) |
| PCBM | 0.828 ± 0.055 | 0.739 ± 0.073 (0.73) | 0.733 ± 0.074 (0.71) | 0.655 ± 0.088 (0.47) | 0.782 ± 0.060 (0.86) | 0.756 ± 0.068 (0.78) |
| CFM | 0.786 ± 0.059 | 0.520 ± 0.080 (0.07) | 0.578 ± 0.077 (0.27) | 0.562 ± 0.074 (0.22) | 0.538 ± 0.071 (0.13) | 0.538 ± 0.077 (0.13) |
| SALF-CBM | 0.781 ± 0.058 | 0.745 ± 0.064 (0.87) | 0.720 ± 0.067 (0.78) | 0.646 ± 0.070 (0.52) | 0.706 ± 0.062 (0.74) | 0.766 ± 0.062 (0.95) |
| SL-CBM | 0.848 ± 0.050 | 0.759 ± 0.064 (0.74) | 0.717 ± 0.072 (0.62) | 0.691 ± 0.075 (0.55) | 0.708 ± 0.066 (0.60) | 0.689 ± 0.077 (0.54) |

## Top-3 explanation Jaccard vs (a) [top-1 change share], clean frame, n = 310

| model | (a) full | (b) lesion black | (c) lesion skin-fill | (d) lesion box black | (e) skin black | (f) skin lesion-fill |
|---|---|---|---|---|---|---|
| DCBM | 1 | 0.178 [0.78] | 0.170 [0.80] | 0.181 [0.79] | 0.121 [0.81] | 0.142 [0.81] |
| LF-CBM | 1 | 0.142 [0.88] | 0.139 [0.88] | 0.131 [0.86] | 0.095 [0.90] | 0.092 [0.93] |
| PCBM | 1 | 0.474 [0.60] | 0.472 [0.60] | 0.480 [0.59] | 0.481 [0.64] | 0.472 [0.65] |
| CFM | 1 | 0.016 [0.98] | 0.016 [0.97] | 0.004 [1.00] | 0.005 [0.99] | 0.007 [0.98] |
| SALF-CBM | 1 | 0.114 [0.93] | 0.095 [0.92] | 0.115 [0.90] | 0.078 [0.95] | 0.093 [0.94] |
| SL-CBM | 1 | 0.531 [0.42] | 0.543 [0.43] | 0.518 [0.41] | 0.473 [0.55] | 0.487 [0.54] |

## Balanced accuracy at argmax (prediction-change share vs (a)), clean frame, n = 310

| model | (a) full | (b) lesion black | (c) lesion skin-fill | (d) lesion box black | (e) skin black | (f) skin lesion-fill |
|---|---|---|---|---|---|---|
| DCBM | 0.650 | 0.507 (0.10) | 0.507 (0.10) | 0.500 (0.10) | 0.514 (0.09) | 0.529 (0.09) |
| LF-CBM | 0.719 | 0.559 (0.18) | 0.530 (0.21) | 0.584 (0.22) | 0.523 (0.22) | 0.542 (0.22) |
| PCBM | 0.610 | 0.527 (0.06) | 0.498 (0.06) | 0.505 (0.06) | 0.498 (0.06) | 0.505 (0.05) |
| CFM | 0.630 | 0.519 (0.38) | 0.558 (0.38) | 0.534 (0.54) | 0.518 (0.57) | 0.511 (0.49) |
| SALF-CBM | 0.651 | 0.520 (0.16) | 0.508 (0.16) | 0.514 (0.16) | 0.557 (0.17) | 0.526 (0.16) |
| SL-CBM | 0.784 | 0.652 (0.25) | 0.624 (0.25) | 0.627 (0.25) | 0.657 (0.34) | 0.613 (0.41) |

## Severity 3, mean over the ten corruptions: AUROC (retained share vs the same corruption's (a)), n = 310

Occlusion applied to the corrupted pixels (<corr>_s3.npy). Retained share and Jaccard are per corruption against that corruption's full image (a), then averaged; the json also holds the retained share against the clean (a).

| model | (a) full | (b) lesion black | (c) lesion skin-fill | (d) lesion box black | (e) skin black | (f) skin lesion-fill |
|---|---|---|---|---|---|---|
| DCBM | 0.726 | 0.597 (0.41) | 0.629 (0.60) | 0.596 (0.43) | 0.633 (0.61) | 0.618 (0.55) |
| LF-CBM | 0.717 | 0.642 (0.66) | 0.629 (0.61) | 0.576 (0.35) | 0.664 (0.78) | 0.649 (0.72) |
| PCBM | 0.759 | 0.681 (0.71) | 0.695 (0.77) | 0.629 (0.51) | 0.691 (0.74) | 0.669 (0.66) |
| CFM | 0.572 | 0.509 (-0.32) | 0.520 (0.41) | 0.576 (1.19) | 0.531 (0.96) | 0.525 (0.76) |
| SALF-CBM | 0.738 | 0.709 (0.93) | 0.670 (0.75) | 0.636 (0.61) | 0.650 (0.66) | 0.703 (0.89) |
| SL-CBM | 0.769 | 0.688 (0.71) | 0.664 (0.62) | 0.649 (0.56) | 0.652 (0.57) | 0.656 (0.61) |

## Severity 3, mean over the ten corruptions: top-3 explanation Jaccard vs the same corruption's (a)

| model | (a) full | (b) lesion black | (c) lesion skin-fill | (d) lesion box black | (e) skin black | (f) skin lesion-fill |
|---|---|---|---|---|---|---|
| DCBM | 1 | 0.512 | 0.539 | 0.521 | 0.491 | 0.517 |
| LF-CBM | 1 | 0.294 | 0.297 | 0.278 | 0.215 | 0.238 |
| PCBM | 1 | 0.573 | 0.556 | 0.553 | 0.512 | 0.537 |
| CFM | 1 | 0.082 | 0.070 | 0.043 | 0.024 | 0.031 |
| SALF-CBM | 1 | 0.294 | 0.277 | 0.319 | 0.198 | 0.227 |
| SL-CBM | 1 | 0.504 | 0.519 | 0.494 | 0.439 | 0.468 |

## Wall time per job (s)

| model | clean | s3 | total | SLURM job |
|---|---|---|---|---|
| DCBM | 12 | 102 | 123 | 8765871 |
| LF-CBM | 14 | 102 | 123 | 8765873 |
| PCBM | 11 | 76 | 93 | 8765875 |
| CFM | 10 | 71 | 108 | 8765877 |
| SALF-CBM | 10 | 77 | 91 | 8765879 |
| SL-CBM | 13 | 93 | 123 | 8765881 |
