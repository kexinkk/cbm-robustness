# Shift-aware ridge head (ImageNet, CLIP ViT-B/16)

## PCBM-mmL (K = 4589)

Top-1 %, full 50k test. sev-3 = mean of the ten sev-3 cells; all-sev = mean of 50 cells. Δ in pp, 95 % paired bootstrap CI. Erosion on sev-3 cells, clean-correct images, competitor = clean runner-up: m̄ = mean logit-margin change, erased = % with m < −margin_clean, top-dec = share of mean m (signed) / of Σ|contribution| (abs) from the 10 % highest-d_k concepts.

| head | λ | clean | sev-3 | all-sev | Δ sev-3 vs deployed [CI] | Δ sev-3 vs matched uniform [CI] | m̄ | erased % | top-dec signed / abs |
|---|---|---|---|---|---|---|---|---|---|
| deployed | – | 71.60 | 38.08 | 38.08 | – | – | -0.700 | 24.16 | 0.084 / 0.187 |
| uniform ridge, clean-hold λ | 0.00072 | 25.70 | 6.75 | 6.75 | -31.33 [-33.10, -29.55] | – | -0.206 | 38.13 | -0.444 / 0.125 |
| d_k ridge, clean-hold λ | 1.4e-05 | 25.30 | 6.50 | 6.50 | -31.58 [-33.33, -29.82] | +0.00 [+0.00, +0.00] (u λ=1.4e-05) | -0.404 | 38.44 | 9.243 / 0.125 |
| permuted-d_k ridge, clean-hold λ (mean of 1 perms) | 0.00072 | 25.70 | 6.75 | 6.75 | -31.33 [-33.08, -29.55] | – | -0.223 | 38.04 | -0.576 / 0.125 |
| uniform ridge, sev-3 pool λ | 0.00072 | 25.70 | 6.75 | 6.75 | -31.33 [-33.10, -29.55] | – | -0.206 | 38.13 | -0.444 / 0.125 |
| d_k ridge, sev-3 pool λ | 0.00072 | 25.65 | 6.68 | 6.68 | -31.40 [-33.15, -29.62] | +0.18 [-0.05, +0.43] (u λ=1.4e-05) | -0.160 | 38.21 | -0.360 / 0.123 |
| permuted-d_k ridge, sev-3 pool λ (mean of 1 perms) | 0.00072 | 25.70 | 6.75 | 6.75 | -31.33 [-33.08, -29.55] | – | -0.223 | 38.04 | -0.576 / 0.125 |
| ref: ReStd (source-free) | – | 72.17 | 54.51 | 53.09 | +16.43 | – | – | – | – |
| ref: LPR (source-available) | – | 70.32 | 57.59 | 55.36 | +19.51 | – | – | – | – |
| ref: val-pool refit full bank (family recipe) | – | 72.13 | 50.27 | – | +12.19 | – | – | – | – |
| ref: val-pool refit d_k K=4000 | – | 71.80 | 50.80 | – | +12.73 | – | – | – | – |

Matched clean accuracy (each d_k λ vs the uniform λ with the closest clean-hold accuracy):

| d_k λ | u λ | hold d_k / u | clean d_k / u | sev-3 d_k / u | Δ sev-3 [CI] | erased % d_k / u |
|---|---|---|---|---|---|---|
| 1.4e-05 | 1.4e-05 | 28.20 / 28.20 | 25.30 / 25.30 | 6.50 / 6.50 | +0.00 [+0.00, +0.00] | 38.44 / 38.44 |
| 0.00072 | 1.4e-05 | 28.20 / 28.20 | 25.65 / 25.30 | 6.68 / 6.50 | +0.18 [-0.05, +0.43] | 38.21 / 38.44 |

Full λ grid (seed mean; sev-3 sd over seeds; iters per seed):

| arm | λ | hold | pool sev-3 | clean | sev-3 | all-sev | erased % | top-dec abs | iters |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1.39e-05 | 28.20 | 15.10 | 25.30 | 6.50 ±0.00 | 6.50 | 38.44 | 0.125 | [14] |
| uniform | 0.00072 | 28.40 | 15.40 | 25.70 | 6.75 ±0.00 | 6.75 | 38.13 | 0.125 | [14] |
| dk | 1.39e-05 | 28.20 | 15.10 | 25.30 | 6.50 ±0.00 | 6.50 | 38.44 | 0.125 | [14] |
| dk | 0.00072 | 28.20 | 15.45 | 25.65 | 6.68 ±0.00 | 6.68 | 38.21 | 0.123 | [14] |
| perm0 | 1.39e-05 | 28.20 | 15.10 | 25.30 | 6.50 ±0.00 | 6.50 | 38.44 | 0.125 | [14] |
| perm0 | 0.00072 | 28.40 | 15.40 | 25.70 | 6.75 ±0.00 | 6.75 | 38.04 | 0.125 | [14] |
