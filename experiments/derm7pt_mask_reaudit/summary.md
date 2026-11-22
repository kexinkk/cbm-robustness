# Derm7pt mask re-audit, Part 3: occlusion with repaired masks (2026-11-15)

Test-time occlusion of the six deployed models, clean frame, the 310 images with a kept SAM2 mask (69 melanoma). Conditions as derm7pt_lesion_occlusion (b inside mask -> 0, d mask bounding box -> 0, e outside mask -> 0). Cells: AUROC melanoma vs rest ± bootstrap 95 % half-width (1000 resamples, seed 0, the spec-26 resample indices) (retained share (AUROC_x - 0.5) / (AUROC_a - 0.5), AUROC_a = lesion-occlusion condition (a) on the same 310 images). Definitions: config.yaml.

## Check: condition (a) on the 310 images recomputed vs derm7pt_lesion_occlusion

| model | AUROC (a) lesion occl. | AUROC (a) now | abs diff | ± lesion occl. | ± now | max abs logit diff | top-3 identical share | gate 395 diff |
|---|---|---|---|---|---|---|---|---|
| DCBM | 0.8527 | 0.8527 | 0.0000 | 0.054 | 0.054 | 0.00e+00 | 1.000 | 0.0001 |
| LF-CBM | 0.8165 | 0.8165 | 0.0000 | 0.055 | 0.055 | 0.00e+00 | 1.000 | 0.0003 |
| PCBM | 0.8279 | 0.8279 | 0.0000 | 0.055 | 0.055 | 0.00e+00 | 1.000 | 0.0001 |
| CFM | 0.7863 | 0.7863 | 0.0000 | 0.059 | 0.059 | 0.00e+00 | 1.000 | 0.0001 |
| SALF-CBM | 0.7808 | 0.7808 | 0.0000 | 0.058 | 0.058 | 0.00e+00 | 1.000 | 0.0001 |
| SL-CBM | 0.8478 | 0.8478 | 0.0000 | 0.050 | 0.050 | 0.00e+00 | 1.000 | 0.0000 |

## Mean fraction of the frame hidden, 310 kept images

| mask | mask fraction (hidden in b) | bounding-box fraction (hidden in d) | outside-mask fraction (hidden in e) |
|---|---|---|---|
| sam2 | 0.299 | 0.424 | 0.701 |
| dil12 | 0.444 | 0.542 | 0.556 |
| dil24 | 0.583 | 0.667 | 0.417 |
| union | 0.368 | 0.514 | 0.632 |

## AUROC (retained share), SAM2 mask (lesion-occlusion mask, copied)

| model | (a) full | (b) lesion black | (d) lesion box black | (e) skin black |
|---|---|---|---|---|
| DCBM | 0.853 ± 0.054 | 0.653 ± 0.084 (0.43) | 0.630 ± 0.089 (0.37) | 0.681 ± 0.073 (0.51) |
| LF-CBM | 0.817 ± 0.055 | 0.678 ± 0.075 (0.56) | 0.585 ± 0.087 (0.27) | 0.676 ± 0.067 (0.56) |
| PCBM | 0.828 ± 0.055 | 0.739 ± 0.073 (0.73) | 0.655 ± 0.088 (0.47) | 0.782 ± 0.060 (0.86) |
| CFM | 0.786 ± 0.059 | 0.520 ± 0.080 (0.07) | 0.562 ± 0.074 (0.22) | 0.538 ± 0.071 (0.13) |
| SALF-CBM | 0.781 ± 0.058 | 0.745 ± 0.064 (0.87) | 0.646 ± 0.070 (0.52) | 0.706 ± 0.062 (0.74) |
| SL-CBM | 0.848 ± 0.050 | 0.759 ± 0.064 (0.74) | 0.691 ± 0.075 (0.55) | 0.708 ± 0.066 (0.60) |

## AUROC (retained share), dil12 (SAM2 dilated 12 px, 25 x 25 square)

| model | (a) full | (b) lesion black | (d) lesion box black | (e) skin black |
|---|---|---|---|---|
| DCBM | 0.853 ± 0.054 | 0.633 ± 0.088 (0.38) | 0.606 ± 0.086 (0.30) | 0.751 ± 0.069 (0.71) |
| LF-CBM | 0.817 ± 0.055 | 0.653 ± 0.075 (0.48) | 0.571 ± 0.089 (0.23) | 0.747 ± 0.063 (0.78) |
| PCBM | 0.828 ± 0.055 | 0.735 ± 0.074 (0.72) | 0.646 ± 0.092 (0.45) | 0.793 ± 0.057 (0.89) |
| CFM | 0.786 ± 0.059 | 0.472 ± 0.078 (-0.10) | 0.577 ± 0.080 (0.27) | 0.524 ± 0.074 (0.08) |
| SALF-CBM | 0.781 ± 0.058 | 0.674 ± 0.070 (0.62) | 0.657 ± 0.071 (0.56) | 0.694 ± 0.064 (0.69) |
| SL-CBM | 0.848 ± 0.050 | 0.731 ± 0.069 (0.66) | 0.681 ± 0.078 (0.52) | 0.748 ± 0.068 (0.71) |
| mask fraction | | 0.444 (SAM2 0.299) | bbox 0.542 | outside 0.556 |

## AUROC (retained share), dil24 (SAM2 dilated 24 px, 49 x 49 square)

| model | (a) full | (b) lesion black | (d) lesion box black | (e) skin black |
|---|---|---|---|---|
| DCBM | 0.853 ± 0.054 | 0.599 ± 0.088 (0.28) | 0.568 ± 0.087 (0.19) | 0.795 ± 0.059 (0.84) |
| LF-CBM | 0.817 ± 0.055 | 0.608 ± 0.081 (0.34) | 0.541 ± 0.090 (0.13) | 0.781 ± 0.054 (0.89) |
| PCBM | 0.828 ± 0.055 | 0.715 ± 0.075 (0.66) | 0.632 ± 0.085 (0.40) | 0.791 ± 0.060 (0.89) |
| CFM | 0.786 ± 0.059 | 0.480 ± 0.078 (-0.07) | 0.594 ± 0.077 (0.33) | 0.498 ± 0.077 (-0.01) |
| SALF-CBM | 0.781 ± 0.058 | 0.618 ± 0.076 (0.42) | 0.659 ± 0.070 (0.57) | 0.732 ± 0.063 (0.83) |
| SL-CBM | 0.848 ± 0.050 | 0.714 ± 0.070 (0.62) | 0.674 ± 0.072 (0.50) | 0.778 ± 0.055 (0.80) |
| mask fraction | | 0.583 (SAM2 0.299) | bbox 0.667 | outside 0.417 |

## AUROC (retained share), union (SAM2 OR Otsu estimate)

| model | (a) full | (b) lesion black | (d) lesion box black | (e) skin black |
|---|---|---|---|---|
| DCBM | 0.853 ± 0.054 | 0.543 ± 0.076 (0.12) | 0.586 ± 0.086 (0.25) | 0.774 ± 0.057 (0.78) |
| LF-CBM | 0.817 ± 0.055 | 0.613 ± 0.070 (0.36) | 0.555 ± 0.087 (0.17) | 0.679 ± 0.071 (0.56) |
| PCBM | 0.828 ± 0.055 | 0.692 ± 0.071 (0.58) | 0.640 ± 0.088 (0.43) | 0.796 ± 0.057 (0.90) |
| CFM | 0.786 ± 0.059 | 0.558 ± 0.078 (0.20) | 0.641 ± 0.076 (0.49) | 0.538 ± 0.073 (0.13) |
| SALF-CBM | 0.781 ± 0.058 | 0.695 ± 0.074 (0.70) | 0.648 ± 0.070 (0.53) | 0.700 ± 0.061 (0.71) |
| SL-CBM | 0.848 ± 0.050 | 0.730 ± 0.066 (0.66) | 0.677 ± 0.071 (0.51) | 0.749 ± 0.062 (0.72) |
| mask fraction | | 0.368 (SAM2 0.299) | bbox 0.514 | outside 0.632 |

## Top-3 explanation Jaccard vs (a) [top-1 change share], 310 kept images

| model | mask | (b) lesion black | (d) lesion box black | (e) skin black |
|---|---|---|---|---|
| DCBM | sam2 | 0.178 [0.78] | 0.181 [0.79] | 0.121 [0.81] |
| DCBM | dil12 | 0.131 [0.81] | 0.153 [0.81] | 0.154 [0.80] |
| DCBM | dil24 | 0.110 [0.81] | 0.125 [0.82] | 0.233 [0.74] |
| DCBM | union | 0.145 [0.80] | 0.141 [0.81] | 0.132 [0.80] |
| LF-CBM | sam2 | 0.142 [0.88] | 0.131 [0.86] | 0.095 [0.90] |
| LF-CBM | dil12 | 0.122 [0.89] | 0.131 [0.87] | 0.141 [0.86] |
| LF-CBM | dil24 | 0.119 [0.89] | 0.111 [0.89] | 0.200 [0.81] |
| LF-CBM | union | 0.124 [0.88] | 0.126 [0.85] | 0.108 [0.89] |
| PCBM | sam2 | 0.474 [0.60] | 0.480 [0.59] | 0.481 [0.64] |
| PCBM | dil12 | 0.421 [0.66] | 0.443 [0.62] | 0.522 [0.59] |
| PCBM | dil24 | 0.428 [0.68] | 0.428 [0.69] | 0.590 [0.48] |
| PCBM | union | 0.459 [0.58] | 0.450 [0.65] | 0.486 [0.61] |
| CFM | sam2 | 0.016 [0.98] | 0.004 [1.00] | 0.005 [0.99] |
| CFM | dil12 | 0.006 [0.99] | 0.002 [1.00] | 0.013 [0.98] |
| CFM | dil24 | 0.003 [1.00] | 0.002 [1.00] | 0.025 [0.97] |
| CFM | union | 0.009 [0.99] | 0.003 [1.00] | 0.004 [0.99] |
| SALF-CBM | sam2 | 0.114 [0.93] | 0.115 [0.90] | 0.078 [0.95] |
| SALF-CBM | dil12 | 0.105 [0.95] | 0.097 [0.94] | 0.120 [0.93] |
| SALF-CBM | dil24 | 0.094 [0.96] | 0.089 [0.96] | 0.182 [0.84] |
| SALF-CBM | union | 0.097 [0.93] | 0.096 [0.94] | 0.082 [0.95] |
| SL-CBM | sam2 | 0.531 [0.42] | 0.518 [0.41] | 0.473 [0.55] |
| SL-CBM | dil12 | 0.488 [0.41] | 0.465 [0.43] | 0.523 [0.49] |
| SL-CBM | dil24 | 0.452 [0.40] | 0.429 [0.42] | 0.567 [0.43] |
| SL-CBM | union | 0.520 [0.43] | 0.464 [0.43] | 0.488 [0.55] |

## Wall time per job (s)

| model | total | SLURM job |
|---|---|---|
| DCBM | 24 | 8768166 |
| LF-CBM | 25 | 8768168 |
| PCBM | 17 | 8768170 |
| CFM | 40 | 8768172 |
| SALF-CBM | 33 | 8768174 |
| SL-CBM | 47 | 8768176 |
