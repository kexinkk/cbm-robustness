# CUB part-centred average maps (F2, E15 2026-10-30)

Centre-peak ratio = mean of the central 16×16 / mean of the 64×64 keypoint-centred window of the pair-averaged
concept map (relu, per-map max-normalized, bilinear 224). 1 = flat around the part; > 1 = peaks at the keypoint.
Pairs = clean top-5-by-contribution concepts with a v1 part label and ≥1 visible keypoint of that group (same pairs
in every condition); sev 3 / sev 5 pooled over the 10 corruptions. Bars: prior map and centre Gaussian (σ = 56 px)
through the same crops.

| family | map | pairs (images) | clean | sev 3 | sev 5 | prior bar | centre bar |
|---|---|---:|---:|---:|---:|---:|---:|
| DCBM | LeGrad | 340 (282) | 1.129 | 1.132 | 1.133 | 1.039 | 1.034 |
| LF-CBM | LeGrad | 3068 (970) | 1.169 | 1.155 | 1.145 | 1.065 | 1.048 |
| PCBM | LeGrad | 4403 (999) | 1.099 | 1.087 | 1.074 | 1.064 | 1.047 |
| CFM | native | 42 (41) | 1.398 | 1.393 | 1.322 | 1.076 | 1.056 |
| SALF-CBM | native | 2903 (979) | 1.021 | 1.017 | 1.014 | 1.064 | 1.048 |
| SL-CBM | native | 3896 (997) | 0.897 | 0.910 | 0.944 | 1.068 | 1.050 |

Figure: `part_centred_maps.pdf` (rows = families, columns = clean / sev 3 / sev 5 / prior / centre; shared colour scale;
dashed box = central 16×16; number = centre-peak ratio).
