# GT-anchored explanation loss: summary (draft, not for the thesis)

Full test split, predicted-class explanation, plain-name CLIP ViT-B/16 text. Values at severity 3 are means over the 10 corruptions. A = top-1 (CUB, ImageNet) or AUROC of the margin logit (skin).

## Severity 3

| dataset | model | K | k | n | n_empty_G | S_cl | S_rand | Ŝ_cl | Ŝ_co | L_E^GT | L_E^GT/Ŝ_cl | share improved | F_acc | raw drop | old F | Ŝ L_E (photo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CUB | DCBM | 1024 | 5 | 5794 | 0 | 0.784 | 0.781 | 0.014 | 0.018 | -0.003 | -0.23 | 0.480 | 0.540 | 0.407 | 0.582 | 0.041 |
| CUB | LF-CBM | 329 | 5 | 5794 | 0 | 0.821 | 0.824 | -0.017 | 0.008 | -0.025 | 1.46 | 0.541 | 0.475 | 0.355 | 0.521 | -0.019 |
| CUB | PCBM | 112 | 5 | 5794 | 0 | 0.934 | 0.895 | 0.396 | 0.321 | 0.075 | 0.19 | 0.410 | 0.348 | 0.269 | 0.391 | 0.074 |
| CUB | CFM | 8192 | 5 | 5794 | 0 | 0.773 | 0.773 | -0.001 | -0.000 | -0.000 | 0.70 | 0.501 | 0.313 | 0.239 | 0.358 | 0.000 |
| CUB | SALF-CBM | 370 | 5 | 5794 | 0 | 0.820 | 0.824 | -0.023 | -0.020 | -0.002 | 0.11 | 0.498 | 0.509 | 0.377 | 0.547 | -0.001 |
| CUB | SL-CBM | 112 | 5 | 5794 | 0 | 0.954 | 0.895 | 0.581 | 0.464 | 0.117 | 0.20 | 0.314 | 0.372 | 0.225 | 0.452 | 0.122 |
| SkinCon | DCBM | 512 | 5 | 646 | 0 | 0.769 | 0.756 | 0.051 | -0.020 | 0.071 | 1.40 | 0.241 | 0.217 | 0.083 | 0.071 | 0.016 |
| SkinCon | LF-CBM | 1916 | 5 | 646 | 0 | 0.772 | 0.775 | -0.011 | -0.030 | 0.019 | -1.70 | 0.419 | 0.304 | 0.111 | 0.057 | 0.023 |
| SkinCon | PCBM | 48 | 5 | 646 | 0 | 0.808 | 0.798 | 0.052 | 0.069 | -0.018 | -0.34 | 0.568 | 0.246 | 0.089 | 0.075 | -0.018 |
| SkinCon | CFM | 8192 | 5 | 646 | 0 | 0.747 | 0.749 | -0.009 | 0.003 | -0.012 | 1.30 | 0.538 | 0.300 | 0.098 | 0.063 | -0.009 |
| SkinCon | SALF-CBM | 2044 | 5 | 646 | 0 | 0.771 | 0.775 | -0.020 | 0.019 | -0.040 | 1.95 | 0.622 | 0.429 | 0.156 | 0.166 | -0.037 |
| SkinCon | SL-CBM | 48 | 5 | 646 | 0 | 0.804 | 0.798 | 0.032 | 0.045 | -0.013 | -0.42 | 0.529 | 0.147 | 0.054 | 0.090 | -0.011 |
| Derm7pt | DCBM | 64 | 3 | 352 | 43 | 0.754 | 0.744 | 0.039 | 0.062 | -0.023 | -0.57 | 0.540 | 0.410 | 0.130 | 0.115 | 0.014 |
| Derm7pt | LF-CBM | 293 | 3 | 352 | 43 | 0.788 | 0.782 | 0.028 | 0.073 | -0.045 | -1.61 | 0.613 | 0.311 | 0.086 | 0.194 | -0.048 |
| Derm7pt | PCBM | 8 | 3 | 352 | 43 | 0.862 | 0.878 | -0.123 | -0.120 | -0.003 | 0.02 | 0.401 | 0.259 | 0.077 | 0.070 | 0.013 |
| Derm7pt | CFM | 8192 | 3 | 352 | 43 | 0.732 | 0.733 | -0.003 | 0.000 | -0.003 | 1.16 | 0.508 | 0.728 | 0.192 | 0.329 | -0.015 |
| Derm7pt | SALF-CBM | 405 | 3 | 352 | 43 | 0.785 | 0.779 | 0.026 | -0.026 | 0.051 | 1.99 | 0.382 | 0.168 | 0.043 | 0.130 | 0.061 |
| Derm7pt | SL-CBM | 8 | 3 | 352 | 43 | 0.878 | 0.878 | 0.038 | -0.021 | 0.059 | 1.57 | 0.357 | 0.254 | 0.085 | 0.189 | 0.065 |

## Clean gate (E Ŝ_cl, bootstrap 95 % CI over images, 1000 resamples; pass = lower bound > 0)

| dataset | model | Ŝ_cl | CI | pass | Ŝ_cl photo | CI photo | pass photo |
|---|---|---|---|---|---|---|---|
| CUB | DCBM | 0.014 | [0.011, 0.018] | pass | 0.012 | [0.008, 0.016] | pass |
| CUB | LF-CBM | -0.017 | [-0.021, -0.012] | FAIL | -0.011 | [-0.016, -0.007] | FAIL |
| CUB | PCBM | 0.396 | [0.387, 0.405] | pass | 0.393 | [0.385, 0.403] | pass |
| CUB | CFM | -0.001 | [-0.003, 0.002] | FAIL | 0.005 | [0.003, 0.007] | pass |
| CUB | SALF-CBM | -0.023 | [-0.027, -0.018] | FAIL | -0.016 | [-0.021, -0.012] | FAIL |
| CUB | SL-CBM | 0.581 | [0.571, 0.592] | pass | 0.583 | [0.573, 0.593] | pass |
| SkinCon | DCBM | 0.051 | [0.044, 0.057] | pass | 0.013 | [0.008, 0.019] | pass |
| SkinCon | LF-CBM | -0.011 | [-0.018, -0.004] | FAIL | -0.017 | [-0.024, -0.011] | FAIL |
| SkinCon | PCBM | 0.052 | [0.041, 0.063] | pass | 0.023 | [0.010, 0.036] | pass |
| SkinCon | CFM | -0.009 | [-0.015, -0.002] | FAIL | -0.010 | [-0.017, -0.004] | FAIL |
| SkinCon | SALF-CBM | -0.020 | [-0.027, -0.013] | FAIL | -0.015 | [-0.021, -0.009] | FAIL |
| SkinCon | SL-CBM | 0.032 | [0.022, 0.042] | pass | 0.038 | [0.030, 0.049] | pass |
| Derm7pt | DCBM | 0.039 | [0.030, 0.048] | pass | 0.024 | [0.018, 0.031] | pass |
| Derm7pt | LF-CBM | 0.028 | [0.016, 0.041] | pass | 0.025 | [0.012, 0.038] | pass |
| Derm7pt | PCBM | -0.123 | [-0.177, -0.073] | FAIL | -0.118 | [-0.175, -0.065] | FAIL |
| Derm7pt | CFM | -0.003 | [-0.014, 0.009] | FAIL | -0.001 | [-0.011, 0.009] | FAIL |
| Derm7pt | SALF-CBM | 0.026 | [0.009, 0.042] | pass | 0.020 | [0.003, 0.037] | pass |
| Derm7pt | SL-CBM | 0.038 | [-0.007, 0.089] | FAIL | 0.007 | [-0.043, 0.063] | FAIL |

## Exact-match precision |E∩G|/k (PCBM, SL-CBM), severity 3

| dataset | model | clean | corrupted | Ŝ_cl | Ŝ_co |
|---|---|---|---|---|---|
| CUB | PCBM | 0.506 | 0.436 | 0.396 | 0.321 |
| CUB | SL-CBM | 0.663 | 0.571 | 0.581 | 0.464 |
| SkinCon | PCBM | 0.084 | 0.071 | 0.052 | 0.069 |
| SkinCon | SL-CBM | 0.058 | 0.055 | 0.032 | 0.045 |
| Derm7pt | PCBM | 0.271 | 0.274 | -0.123 | -0.120 |
| Derm7pt | SL-CBM | 0.300 | 0.294 | 0.038 | -0.021 |

## L_E^GT split by outcome group, severity 3 (n summed over corruptions; Δ = Ŝ_cl − Ŝ_co, count-weighted; contribution = mean over corruptions of Σ_group Δ / n)

| dataset | model | cc→cc n | Δ | ctr | cc→w n | Δ | ctr | w→cc n | Δ | ctr | w→w n | Δ | ctr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CUB | DCBM | 18339 | -0.012 | -0.004 | 25551 | -0.003 | -0.001 | 1998 | 0.002 | 0.000 | 12052 | 0.008 | 0.002 |
| CUB | LF-CBM | 20864 | -0.018 | -0.006 | 22666 | -0.027 | -0.011 | 2111 | -0.030 | -0.001 | 12299 | -0.031 | -0.007 |
| CUB | PCBM | 27402 | 0.020 | 0.010 | 17598 | 0.197 | 0.060 | 2033 | -0.085 | -0.003 | 10907 | 0.045 | 0.008 |
| CUB | CFM | 28528 | -0.002 | -0.001 | 15932 | 0.004 | 0.001 | 2087 | -0.008 | -0.000 | 11393 | -0.000 | -0.000 |
| CUB | SALF-CBM | 19584 | -0.005 | -0.002 | 23656 | 0.002 | 0.001 | 1785 | -0.012 | -0.000 | 12915 | -0.005 | -0.001 |
| CUB | SL-CBM | 19335 | 0.028 | 0.009 | 15935 | 0.320 | 0.088 | 2910 | -0.147 | -0.007 | 19760 | 0.081 | 0.028 |
| SkinCon | DCBM | 5407 | 0.078 | 0.065 | 413 | 0.013 | 0.001 | 165 | 0.044 | 0.001 | 475 | 0.056 | 0.004 |
| SkinCon | LF-CBM | 5291 | 0.026 | 0.021 | 319 | -0.048 | -0.002 | 220 | -0.029 | -0.001 | 630 | 0.011 | 0.001 |
| SkinCon | PCBM | 5319 | -0.022 | -0.018 | 431 | 0.071 | 0.005 | 187 | -0.011 | -0.000 | 523 | -0.048 | -0.004 |
| SkinCon | CFM | 5274 | -0.009 | -0.008 | 356 | -0.027 | -0.002 | 214 | -0.023 | -0.001 | 616 | -0.017 | -0.002 |
| SkinCon | SALF-CBM | 4790 | -0.027 | -0.020 | 950 | -0.085 | -0.013 | 263 | -0.080 | -0.003 | 457 | -0.055 | -0.004 |
| SkinCon | SL-CBM | 4433 | -0.019 | -0.013 | 437 | 0.059 | 0.004 | 693 | -0.042 | -0.004 | 897 | 0.001 | 0.000 |
| Derm7pt | DCBM | 2377 | -0.017 | -0.012 | 353 | -0.065 | -0.006 | 150 | -0.086 | -0.004 | 640 | -0.005 | -0.001 |
| Derm7pt | LF-CBM | 2112 | -0.041 | -0.025 | 548 | -0.034 | -0.005 | 373 | -0.086 | -0.009 | 487 | -0.044 | -0.006 |
| Derm7pt | PCBM | 2464 | -0.001 | -0.001 | 216 | 0.230 | 0.014 | 83 | -0.413 | -0.010 | 757 | -0.030 | -0.006 |
| Derm7pt | CFM | 1741 | -0.005 | -0.002 | 859 | -0.009 | -0.002 | 386 | 0.014 | 0.002 | 534 | -0.002 | -0.000 |
| Derm7pt | SALF-CBM | 2154 | 0.043 | 0.027 | 376 | 0.090 | 0.010 | 379 | 0.053 | 0.006 | 611 | 0.054 | 0.009 |
| Derm7pt | SL-CBM | 2182 | 0.013 | 0.008 | 538 | 0.111 | 0.017 | 339 | 0.251 | 0.024 | 461 | 0.072 | 0.009 |

## Rescued share (clean-wrong → corrupted-right, share of the test split; argmax decisions)

| dataset | DCBM | LF-CBM | PCBM | CFM | SALF-CBM | SL-CBM |
|---|---|---|---|---|---|---|
| CUB (sev 3) | 0.034 | 0.036 | 0.035 | 0.036 | 0.031 | 0.050 |
| SkinCon (sev 3) | 0.026 | 0.034 | 0.029 | 0.033 | 0.041 | 0.107 |
| Derm7pt (sev 3) | 0.050 | 0.112 | 0.021 | 0.103 | 0.102 | 0.103 |
| ImageNet (sev 3) | 0.039 | 0.035 | 0.038 | 0.033 | 0.032 | n/a |
| CUB (sev all) | 0.034 | 0.038 | 0.034 | 0.034 | 0.031 | 0.049 |
| SkinCon (sev all) | 0.025 | 0.034 | 0.029 | 0.034 | 0.041 | 0.104 |
| Derm7pt (sev all) | 0.049 | 0.110 | 0.022 | 0.104 | 0.103 | 0.103 |
| ImageNet (sev all) | 0.038 | 0.034 | 0.037 | 0.031 | 0.030 | n/a |

## Name sources

- CUB / DCBM: dcbm: data/checkpoints/cub_baseline/concept_names_vocab.json (CLIP-Dissect 20k vocab, nearest text to centroid, naming prompt 'a photo of a {}')
- CUB / LF-CBM: lfcbm: experiments/cub_lfcbm_genericity/model_seed2 artifacts['concepts'] (LF-CBM filtered GPT concept list)
- CUB / PCBM: pcbm: GT vocabulary (index-identical to the GT concepts)
- CUB / CFM: cfm: data/checkpoints/cfm/SAE/concept_names.txt (released SAE concept names, first 8192)
- CUB / SALF-CBM: salfcbm: experiments/cub_salfcbm/clip_vitb16/seed2_cc-1_bimage_interp-none/concepts.txt
- CUB / SL-CBM: slcbm: GT vocabulary (index-identical to the GT concepts)
- SkinCon / DCBM: dcbm: data/checkpoints/skincon_baseline/concept_names_vocab.json (CLIP-Dissect 20k vocab, nearest text to centroid, naming prompt 'a photo of a {}')
- SkinCon / LF-CBM: lfcbm: experiments/skincon_lfcbm_genericity/model_seed1 artifacts['concepts'] (LF-CBM filtered GPT concept list)
- SkinCon / PCBM: pcbm: GT vocabulary (index-identical to the GT concepts)
- SkinCon / CFM: cfm: data/checkpoints/cfm/SAE/concept_names.txt (released SAE concept names, first 8192)
- SkinCon / SALF-CBM: salfcbm: experiments/skincon_salfcbm/clip_vitb16/seed0_cc-1_bimage_interp-none/concepts.txt
- SkinCon / SL-CBM: slcbm: GT vocabulary (index-identical to the GT concepts)
- Derm7pt / DCBM: dcbm: data/checkpoints/derm7pt_baseline_seed2/concept_names_vocab.json (CLIP-Dissect 20k vocab, nearest text to centroid, naming prompt 'a photo of a {}')
- Derm7pt / LF-CBM: lfcbm: experiments/derm7pt_lfcbm_genericity/model_seed1 artifacts['concepts'] (LF-CBM filtered GPT concept list)
- Derm7pt / PCBM: pcbm: GT vocabulary (index-identical to the GT concepts)
- Derm7pt / CFM: cfm: data/checkpoints/cfm/SAE/concept_names.txt (released SAE concept names, first 8192)
- Derm7pt / SALF-CBM: salfcbm: experiments/derm7pt_salfcbm/clip_vitb16/seed0_cc-1_bimage_interp-none/concepts.txt
- Derm7pt / SL-CBM: slcbm: GT vocabulary (index-identical to the GT concepts)
