# Concept loss on the clean-correct images: summary

Population = test images the deployed model classifies correctly on clean input (z-probe: full test split and the PCBM / SL-CBM clean-correct images). Severity 3 = mean over the ten corruptions; L_C per cell, then averaged. CUB labels: Koh class-level; skin: SL-CBM training labels (primary).

## Severity 3: exact concepts (PCBM, SL-CBM)

| dataset | model | n_cc / n_test | F | L_C exact (cc) | L_C matched (cc) | AUROC cl / sev3 (cc) | AUROC cl / sev3 (full) | L_C exact (full) | AUROC cl / sev3 old concept_auc.json | dropped concepts (exact / matched) |
|---|---|---|---|---|---|---|---|---|---|---|
| CUB | PCBM | 4500 / 5794 | 0.391 | 0.069 | 0.071 | 0.884 / 0.857 | 0.879 / 0.853 | 0.068 | 0.879 / 0.853 | 0 / 0 |
| CUB | SL-CBM | 3527 / 5794 | 0.452 | 0.071 | 0.068 | 0.841 / 0.817 | 0.830 / 0.809 | 0.065 | 0.830 / 0.809 | 0 / 0 |
| SkinCon | PCBM | 575 / 646 | 0.075 | 0.280 | 0.280 | 0.815 / 0.727 | 0.802 / 0.722 | 0.264 | 0.802 / 0.722 | 2 / 2 |
| SkinCon | SL-CBM | 487 / 646 | 0.090 | 0.209 | 0.180 | 0.755 / 0.702 | 0.723 / 0.684 | 0.175 | 0.723 / 0.684 | 2 / 2 |
| Derm7pt | PCBM | 310 / 395 | 0.070 | 0.280 | 0.280 | 0.751 / 0.681 | 0.735 / 0.678 | 0.243 | 0.735 / 0.678 | 0 / 0 |
| Derm7pt | SL-CBM | 302 / 395 | 0.189 | 0.319 | 0.296 | 0.763 / 0.679 | 0.735 / 0.662 | 0.310 | 0.735 / 0.662 | 0 / 0 |

## Severity 3: matched concepts, all six models

| dataset | model | n_cc | F | L_C matched (cc) | AUROC cl / sev3 (cc) | L_C matched (full) | AUROC cl / sev3 (full) | n matched | dropped |
|---|---|---|---|---|---|---|---|---|---|
| CUB | DCBM | 4389 | 0.582 | 0.084 | 0.803 / 0.778 | 0.087 | 0.804 / 0.777 | 112 | 0 |
| CUB | LF-CBM | 4353 | 0.521 | 0.070 | 0.803 / 0.781 | 0.073 | 0.804 / 0.782 | 112 | 0 |
| CUB | PCBM | 4500 | 0.391 | 0.071 | 0.886 / 0.859 | 0.069 | 0.881 / 0.855 | 112 | 0 |
| CUB | CFM | 4446 | 0.358 | 0.118 | 0.797 / 0.762 | 0.122 | 0.799 / 0.762 | 112 | 0 |
| CUB | SALF-CBM | 4324 | 0.547 | 0.083 | 0.810 / 0.784 | 0.083 | 0.813 / 0.787 | 112 | 0 |
| CUB | SL-CBM | 3527 | 0.452 | 0.068 | 0.879 / 0.853 | 0.063 | 0.870 / 0.847 | 112 | 0 |
| SkinCon | DCBM | 582 | 0.071 | 0.278 | 0.729 / 0.665 | 0.295 | 0.718 / 0.654 | 48 | 1 |
| SkinCon | LF-CBM | 561 | 0.057 | 0.261 | 0.752 / 0.686 | 0.281 | 0.745 / 0.676 | 48 | 2 |
| SkinCon | PCBM | 575 | 0.075 | 0.280 | 0.815 / 0.727 | 0.264 | 0.802 / 0.722 | 48 | 2 |
| SkinCon | CFM | 563 | 0.063 | 0.350 | 0.704 / 0.633 | 0.334 | 0.697 / 0.631 | 48 | 0 |
| SkinCon | SALF-CBM | 574 | 0.166 | 0.289 | 0.760 / 0.685 | 0.297 | 0.739 / 0.668 | 48 | 1 |
| SkinCon | SL-CBM | 487 | 0.090 | 0.180 | 0.753 / 0.708 | 0.159 | 0.751 / 0.711 | 48 | 2 |
| Derm7pt | DCBM | 310 | 0.115 | 0.415 | 0.611 / 0.565 | 0.423 | 0.618 / 0.568 | 8 | 0 |
| Derm7pt | LF-CBM | 297 | 0.194 | 0.288 | 0.643 / 0.602 | 0.282 | 0.634 / 0.596 | 8 | 0 |
| Derm7pt | PCBM | 310 | 0.070 | 0.280 | 0.751 / 0.681 | 0.243 | 0.735 / 0.678 | 8 | 0 |
| Derm7pt | CFM | 299 | 0.329 | 0.408 | 0.598 / 0.558 | 0.413 | 0.606 / 0.562 | 8 | 0 |
| Derm7pt | SALF-CBM | 292 | 0.130 | 0.282 | 0.660 / 0.615 | 0.275 | 0.655 / 0.612 | 8 | 0 |
| Derm7pt | SL-CBM | 302 | 0.189 | 0.296 | 0.762 / 0.684 | 0.289 | 0.737 / 0.669 | 8 | 0 |

## z-probe (concept probe on z): L_C per severity (AUROC clean / corrupted in brackets)

| dataset | population | n | sev 1 | sev 3 | sev 5 | dropped |
|---|---|---|---|---|---|---|
| CUB | full | 5794 | 0.051 (0.945 / 0.922) | 0.127 (0.945 / 0.889) | 0.279 (0.945 / 0.821) | 0 |
| CUB | pcbm_clean_correct | 4500 | 0.052 (0.956 / 0.932) | 0.127 (0.956 / 0.898) | 0.279 (0.956 / 0.829) | 0 |
| CUB | slcbm_clean_correct | 3527 | 0.051 (0.958 / 0.935) | 0.125 (0.958 / 0.901) | 0.275 (0.958 / 0.832) | 0 |
| SkinCon | full | 646 | 0.119 (0.859 / 0.817) | 0.293 (0.859 / 0.754) | 0.501 (0.859 / 0.679) | 0 |
| SkinCon | pcbm_clean_correct | 575 | 0.120 (0.862 / 0.819) | 0.304 (0.862 / 0.752) | 0.515 (0.862 / 0.675) | 2 |
| SkinCon | slcbm_clean_correct | 487 | 0.120 (0.863 / 0.820) | 0.296 (0.863 / 0.756) | 0.504 (0.863 / 0.680) | 2 |
| Derm7pt | full | 395 | 0.177 (0.801 / 0.747) | 0.340 (0.801 / 0.698) | 0.477 (0.801 / 0.657) | 0 |
| Derm7pt | pcbm_clean_correct | 310 | 0.175 (0.805 / 0.752) | 0.333 (0.805 / 0.703) | 0.480 (0.805 / 0.659) | 0 |
| Derm7pt | slcbm_clean_correct | 302 | 0.166 (0.817 / 0.764) | 0.326 (0.817 / 0.714) | 0.459 (0.817 / 0.672) | 0 |

## Severity 1 / 3 / 5 (figure data): F, L_C exact (cc), L_C matched (cc)

| dataset | model | F s1/s3/s5 | L_C exact s1/s3/s5 | L_C matched s1/s3/s5 |
|---|---|---|---|---|
| CUB | DCBM | 0.319 / 0.582 / 0.809 | n/a | 0.024 / 0.084 / 0.267 |
| CUB | LF-CBM | 0.298 / 0.521 / 0.732 | n/a | 0.033 / 0.070 / 0.195 |
| CUB | PCBM | 0.188 / 0.391 / 0.649 | 0.022 / 0.069 / 0.195 | 0.022 / 0.071 / 0.197 |
| CUB | CFM | 0.162 / 0.358 / 0.711 | n/a | 0.033 / 0.118 / 0.366 |
| CUB | SALF-CBM | 0.296 / 0.547 / 0.764 | n/a | 0.045 / 0.083 / 0.200 |
| CUB | SL-CBM | 0.244 / 0.452 / 0.692 | 0.021 / 0.071 / 0.193 | 0.017 / 0.068 / 0.185 |
| SkinCon | DCBM | 0.047 / 0.071 / 0.084 | n/a | 0.088 / 0.278 / 0.438 |
| SkinCon | LF-CBM | 0.039 / 0.057 / 0.064 | n/a | 0.078 / 0.261 / 0.456 |
| SkinCon | PCBM | 0.048 / 0.075 / 0.093 | 0.110 / 0.280 / 0.476 | 0.110 / 0.280 / 0.476 |
| SkinCon | CFM | 0.043 / 0.063 / 0.063 | n/a | 0.135 / 0.350 / 0.557 |
| SkinCon | SALF-CBM | 0.088 / 0.166 / 0.345 | n/a | 0.069 / 0.289 / 0.507 |
| SkinCon | SL-CBM | 0.055 / 0.090 / 0.143 | 0.056 / 0.209 / 0.383 | 0.039 / 0.180 / 0.340 |
| Derm7pt | DCBM | 0.098 / 0.115 / 0.116 | n/a | 0.281 / 0.415 / 0.551 |
| Derm7pt | LF-CBM | 0.147 / 0.194 / 0.196 | n/a | 0.185 / 0.288 / 0.353 |
| Derm7pt | PCBM | 0.060 / 0.070 / 0.075 | 0.166 / 0.280 / 0.402 | 0.166 / 0.280 / 0.402 |
| Derm7pt | CFM | 0.232 / 0.329 / 0.438 | n/a | 0.255 / 0.408 / 0.607 |
| Derm7pt | SALF-CBM | 0.119 / 0.130 / 0.139 | n/a | 0.156 / 0.282 / 0.466 |
| Derm7pt | SL-CBM | 0.152 / 0.189 / 0.231 | 0.172 / 0.319 / 0.417 | 0.160 / 0.296 / 0.377 |

## Sanity checks (max |Δ| over the 51 cells)

| dataset | model | check | max abs diff |
|---|---|---|---|
| CUB | dcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 1.27e-07 |
| CUB | dcbm | F vs explanation_detail flip_rate; n_cc 4389 vs n_pop 4389 vs top-1 x n 4389.0 | 0.00e+00 |
| CUB | lfcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 1.03e-07 |
| CUB | lfcbm | F vs explanation_detail flip_rate; n_cc 4353 vs n_pop 4353 vs top-1 x n 4353.0 | 0.00e+00 |
| CUB | pcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 3.83e-08 |
| CUB | pcbm | AUROC full test (exact_full) vs concept_auc.json | 2.49e-08 |
| CUB | pcbm | F vs explanation_detail flip_rate; n_cc 4500 vs n_pop 4500 vs top-1 x n 4500.0 | 0.00e+00 |
| CUB | cfm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| CUB | cfm | F vs explanation_detail flip_rate; n_cc 4446 vs n_pop 4446 vs top-1 x n 4446.0 | 0.00e+00 |
| CUB | salfcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| CUB | salfcbm | F vs explanation_detail flip_rate; n_cc 4324 vs n_pop 4324 vs top-1 x n 4324.0 | 0.00e+00 |
| CUB | slcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| CUB | slcbm | AUROC full test (exact_full) vs concept_auc.json | 0.00e+00 |
| CUB | slcbm | F vs explanation_detail flip_rate; n_cc 3527 vs n_pop 3527 vs top-1 x n 3527.0 | 0.00e+00 |
| CUB | z_probe | AUROC full test (full) vs concept_auc.json | 0.00e+00 |
| SkinCon | dcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 3.52e-05 |
| SkinCon | dcbm | F vs explanation_detail flip_rate; n_cc 582 vs n_pop 582 vs top-1 x n 582.0 | 0.00e+00 |
| SkinCon | lfcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 4.14e-07 |
| SkinCon | lfcbm | F vs explanation_detail flip_rate; n_cc 561 vs n_pop 561 vs top-1 x n 561.0 | 0.00e+00 |
| SkinCon | pcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 4.18e-06 |
| SkinCon | pcbm | AUROC full test (exact_full) vs concept_auc.json | 0.00e+00 |
| SkinCon | pcbm | F vs explanation_detail flip_rate; n_cc 575 vs n_pop 575 vs top-1 x n 575.0 | 0.00e+00 |
| SkinCon | cfm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| SkinCon | cfm | F vs explanation_detail flip_rate; n_cc 563 vs n_pop 563 vs top-1 x n 563.0 | 0.00e+00 |
| SkinCon | salfcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| SkinCon | salfcbm | F vs explanation_detail flip_rate; n_cc 574 vs n_pop 574 vs top-1 x n 574.0 | 0.00e+00 |
| SkinCon | slcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| SkinCon | slcbm | AUROC full test (exact_full) vs concept_auc.json | 0.00e+00 |
| SkinCon | slcbm | F vs explanation_detail flip_rate; n_cc 487 vs n_pop 487 vs top-1 x n 487.0 | 0.00e+00 |
| SkinCon | z_probe | AUROC full test (full) vs concept_auc.json | 0.00e+00 |
| Derm7pt | dcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 1.01e-05 |
| Derm7pt | dcbm | F vs explanation_detail flip_rate; n_cc 310 vs n_pop 310 vs top-1 x n 310.0 | 0.00e+00 |
| Derm7pt | lfcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 5.21e-06 |
| Derm7pt | lfcbm | F vs explanation_detail flip_rate; n_cc 297 vs n_pop 297 vs top-1 x n 297.0 | 0.00e+00 |
| Derm7pt | pcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 2.21e-06 |
| Derm7pt | pcbm | AUROC full test (exact_full) vs concept_auc.json | 0.00e+00 |
| Derm7pt | pcbm | F vs explanation_detail flip_rate; n_cc 310 vs n_pop 310 vs top-1 x n 310.0 | 0.00e+00 |
| Derm7pt | cfm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| Derm7pt | cfm | F vs explanation_detail flip_rate; n_cc 299 vs n_pop 299 vs top-1 x n 299.0 | 0.00e+00 |
| Derm7pt | salfcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| Derm7pt | salfcbm | F vs explanation_detail flip_rate; n_cc 292 vs n_pop 292 vs top-1 x n 292.0 | 0.00e+00 |
| Derm7pt | slcbm | AUROC full test (matched_full) vs concept_auc_matched.json | 0.00e+00 |
| Derm7pt | slcbm | AUROC full test (exact_full) vs concept_auc.json | 0.00e+00 |
| Derm7pt | slcbm | F vs explanation_detail flip_rate; n_cc 302 vs n_pop 302 vs top-1 x n 302.0 | 0.00e+00 |
| Derm7pt | z_probe | AUROC full test (full) vs concept_auc.json | 6.87e-05 |
