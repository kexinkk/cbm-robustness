# CFM map sparsity under corruption, CUB vs ImageNet (Package F, 2026-11-11)

Written by `cfm_sparsity.py` (rules in its docstring). Direction-A concept maps (clean top-5 by contribution, fixed across conditions) on the 14x14 grid. Zero share = entries exactly 0 (CFM's thresholded SAE activation; no ReLU needed). All-zero = pairs with an all-zero map. Mass retained = median over pairs of sum(corrupted) / sum(clean) at absolute scale (peak restored from `contrib`). Class map: ReLU of the signed head map; its mass ratio is scale-free. Severity = mean over the ten corruptions. $L_G$ part = anchored part sAUC, `ch6_loss_summary.json` (ImageNet = PartImageNet).

## Per severity

| dataset | level | quantity | clean | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|---|---|---|
| CUB (1,000) | concept | zero share | 0.787 | 0.820 | 0.837 | 0.855 | 0.875 | 0.887 |
| CUB (1,000) | concept | all-zero share | 0.000 | 0.070 | 0.137 | 0.225 | 0.345 | 0.502 |
| CUB (1,000) | concept | mass retained (median) | 1.000 | 0.671 | 0.494 | 0.322 | 0.161 | 0.044 |
| CUB (1,000) | concept | mass retained, scale-free | 1.000 | 0.840 | 0.706 | 0.536 | 0.320 | 0.136 |
| CUB (1,000) | concept | peak retained (median) | 1.000 | 0.777 | 0.637 | 0.478 | 0.290 | 0.128 |
| CUB (1,000) | class | zero share after ReLU | 0.149 | 0.184 | 0.205 | 0.236 | 0.280 | 0.349 |
| CUB (1,000) | class | all-zero share | 0.000 | 0.000 | 0.001 | 0.003 | 0.010 | 0.048 |
| CUB (1,000) | class | mass retained, scale-free | 1.000 | 0.934 | 0.905 | 0.881 | 0.850 | 0.750 |
| CUB (1,000) | part | $L_G$ anchored part sAUC (cub) | 0.000 | 0.141 | 0.251 | 0.375 | 0.540 | 0.729 |
| ImageNet (1,000 pool) | concept | zero share | 0.378 | 0.385 | 0.409 | 0.443 | 0.495 | 0.574 |
| ImageNet (1,000 pool) | concept | all-zero share | 0.056 | 0.046 | 0.052 | 0.066 | 0.099 | 0.176 |
| ImageNet (1,000 pool) | concept | mass retained (median) | 1.000 | 0.903 | 0.795 | 0.650 | 0.468 | 0.254 |
| ImageNet (1,000 pool) | concept | mass retained, scale-free | 1.000 | 1.003 | 0.962 | 0.897 | 0.790 | 0.572 |
| ImageNet (1,000 pool) | concept | peak retained (median) | 1.000 | 0.904 | 0.822 | 0.709 | 0.557 | 0.358 |
| ImageNet (1,000 pool) | class | zero share after ReLU | 0.313 | 0.364 | 0.423 | 0.501 | 0.609 | 0.748 |
| ImageNet (1,000 pool) | class | all-zero share | 0.004 | 0.013 | 0.031 | 0.069 | 0.153 | 0.345 |
| ImageNet (1,000 pool) | class | mass retained, scale-free | 1.000 | 0.938 | 0.838 | 0.670 | 0.435 | 0.197 |
| ImageNet (1,000 pool) | part | $L_G$ anchored part sAUC (partimagenet) | 0.000 | 0.040 | 0.085 | 0.153 | 0.264 | 0.466 |
| PartImageNet (3,477) | concept | zero share | 0.390 | 0.401 | 0.420 | 0.449 | 0.497 | 0.570 |
| PartImageNet (3,477) | concept | all-zero share | 0.047 | 0.041 | 0.045 | 0.058 | 0.090 | 0.172 |
| PartImageNet (3,477) | concept | mass retained (median) | 1.000 | 0.880 | 0.776 | 0.642 | 0.469 | 0.270 |
| PartImageNet (3,477) | concept | mass retained, scale-free | 1.000 | 0.963 | 0.923 | 0.864 | 0.765 | 0.564 |
| PartImageNet (3,477) | concept | peak retained (median) | 1.000 | 0.915 | 0.836 | 0.725 | 0.573 | 0.377 |
| PartImageNet (3,477) | class | zero share after ReLU | 0.296 | 0.361 | 0.422 | 0.503 | 0.610 | 0.751 |
| PartImageNet (3,477) | class | all-zero share | 0.003 | 0.009 | 0.023 | 0.060 | 0.141 | 0.338 |
| PartImageNet (3,477) | class | mass retained, scale-free | 1.000 | 0.909 | 0.816 | 0.672 | 0.469 | 0.236 |
| PartImageNet (3,477) | part | $L_G$ anchored part sAUC (partimagenet) | 0.000 | 0.040 | 0.085 | 0.153 | 0.264 | 0.466 |

## Contrast: LF-CBM (LeGrad) concept maps, CUB

| quantity | clean | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|---|
| zero_share | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| allzero_share | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Spearman rho over the five severities vs $L_G$ part

| dataset | concept zero share | concept all-zero share | concept mass retained | class zero share |
|---|---|---|---|---|
| CUB (1,000) | 1.000 | 1.000 | -1.000 | 1.000 |
| ImageNet (1,000 pool) | 1.000 | 1.000 | -1.000 | 1.000 |
| PartImageNet (3,477) | 1.000 | 1.000 | -1.000 | 1.000 |

## Rise of the concept zero share over clean (points)

| dataset | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|
| CUB (1,000) | 0.033 | 0.050 | 0.068 | 0.088 | 0.101 |
| ImageNet (1,000 pool) | 0.007 | 0.031 | 0.065 | 0.117 | 0.196 |
| PartImageNet (3,477) | 0.011 | 0.030 | 0.059 | 0.107 | 0.180 |
