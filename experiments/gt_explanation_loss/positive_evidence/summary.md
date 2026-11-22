# Positive-evidence GT explanation check: summary

Same runner and definitions as `../summary.md` with one change: E(x) = top-k of φ^ŷ among concepts with positive standardized activation ã_k > 0 (fewer than k qualify -> the qualifying ones; S and precision averaged over |E|; |E| = 0 -> undefined, excluded). Severity 3 = mean over the ten corruptions.

## Exact-match precision |E∩G|/|E| (PCBM, SL-CBM), severity 3

| dataset | model | k | clean | sev 3 | random E\|G\|/K | random over ã>0 pool | unrestricted clean / sev 3 | share \|E\|<k clean / sev 3 | mean \|E\| clean |
|---|---|---|---|---|---|---|---|---|---|
| CUB | PCBM | 5 | 0.684 | 0.599 | 0.201 | 0.365 | 0.506 / 0.436 | 0.000 / 0.000 | 5.00 |
| CUB | SL-CBM | 5 | 0.780 | 0.688 | 0.201 | 0.384 | 0.663 / 0.571 | 0.000 / 0.000 | 5.00 |
| SkinCon | PCBM | 5 | 0.110 | 0.079 | 0.066 | 0.100 | 0.084 / 0.071 | 0.000 / 0.000 | 5.00 |
| SkinCon | SL-CBM | 5 | 0.081 | 0.069 | 0.066 | 0.104 | 0.058 / 0.055 | 0.000 / 0.000 | 5.00 |
| Derm7pt | PCBM | 3 | 0.431 | 0.378 | 0.303 | 0.423 | 0.271 / 0.274 | 0.202 / 0.301 | 2.69 |
| Derm7pt | SL-CBM | 3 | 0.453 | 0.403 | 0.303 | 0.455 | 0.300 / 0.294 | 0.045 / 0.036 | 2.95 |

## Clean gate, all 18 rows (E Ŝ_cl, bootstrap 95 % CI over images, 1000 resamples; pass = lower bound > 0)

| dataset | model | K | k | share \|E\|<k | n \|E\|=0 | Ŝ_cl | CI | pass | unrestricted Ŝ_cl / pass | Ŝ_co sev3 | L_E^GT sev3 | Ŝ_cl photo / pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CUB | DCBM | 1024 | 5 | 0.000 | 0 | 0.010 | [0.006, 0.014] | pass | 0.014 / pass | 0.025 | -0.015 | 0.014 / pass |
| CUB | LF-CBM | 329 | 5 | 0.000 | 0 | 0.028 | [0.023, 0.032] | pass | -0.017 / FAIL | 0.036 | -0.008 | 0.030 / pass |
| CUB | PCBM | 112 | 5 | 0.000 | 0 | 0.628 | [0.620, 0.637] | pass | 0.396 / pass | 0.533 | 0.095 | 0.629 / pass |
| CUB | CFM | 8192 | 5 | 0.000 | 0 | -0.001 | [-0.003, 0.002] | FAIL | -0.001 / FAIL | -0.000 | -0.000 | 0.005 / pass |
| CUB | SALF-CBM | 370 | 5 | 0.000 | 0 | 0.013 | [0.009, 0.018] | pass | -0.023 / FAIL | -0.009 | 0.023 | 0.019 / pass |
| CUB | SL-CBM | 112 | 5 | 0.000 | 0 | 0.730 | [0.722, 0.739] | pass | 0.581 / pass | 0.623 | 0.107 | 0.731 / pass |
| SkinCon | DCBM | 512 | 5 | 0.000 | 0 | 0.075 | [0.067, 0.082] | pass | 0.051 / pass | -0.011 | 0.085 | 0.024 / pass |
| SkinCon | LF-CBM | 1916 | 5 | 0.000 | 0 | -0.004 | [-0.011, 0.003] | FAIL | -0.011 / FAIL | -0.015 | 0.011 | -0.005 / FAIL |
| SkinCon | PCBM | 48 | 5 | 0.000 | 0 | 0.068 | [0.055, 0.081] | pass | 0.052 / pass | 0.067 | 0.001 | 0.023 / pass |
| SkinCon | CFM | 8192 | 5 | 0.000 | 0 | -0.009 | [-0.015, -0.002] | FAIL | -0.009 / FAIL | 0.003 | -0.011 | -0.010 / FAIL |
| SkinCon | SALF-CBM | 2044 | 5 | 0.000 | 0 | -0.018 | [-0.026, -0.010] | FAIL | -0.020 / FAIL | 0.014 | -0.032 | -0.004 / FAIL |
| SkinCon | SL-CBM | 48 | 5 | 0.000 | 0 | 0.032 | [0.019, 0.045] | pass | 0.032 / pass | 0.040 | -0.008 | 0.052 / pass |
| Derm7pt | DCBM | 64 | 3 | 0.000 | 0 | 0.031 | [0.021, 0.039] | pass | 0.039 / pass | 0.073 | -0.042 | 0.035 / pass |
| Derm7pt | LF-CBM | 293 | 3 | 0.000 | 0 | 0.018 | [0.005, 0.033] | pass | 0.028 / pass | 0.089 | -0.071 | 0.008 / FAIL |
| Derm7pt | PCBM | 8 | 3 | 0.202 | 4 | 0.260 | [0.212, 0.312] | pass | -0.123 / FAIL | 0.084 | 0.177 | 0.271 / pass |
| Derm7pt | CFM | 8192 | 3 | 0.000 | 0 | -0.003 | [-0.014, 0.009] | FAIL | -0.003 / FAIL | 0.000 | -0.003 | -0.000 / FAIL |
| Derm7pt | SALF-CBM | 405 | 3 | 0.000 | 0 | 0.023 | [0.006, 0.040] | pass | 0.026 / pass | -0.024 | 0.047 | 0.018 / pass |
| Derm7pt | SL-CBM | 8 | 3 | 0.045 | 0 | 0.279 | [0.238, 0.320] | pass | 0.038 / FAIL | 0.208 | 0.071 | 0.278 / pass |

Check: max |Δ| of A_clean / per-cell F_acc vs the unrestricted run = 0.00e+00 (prediction side unchanged).
