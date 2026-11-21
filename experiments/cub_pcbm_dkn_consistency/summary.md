# CUB PCBM under d~_k = d_k / sigma_k (2026-11-11)

Every the paper PCBM-CUB number under the relative shift. Numbers + CIs: `summary.json`; full tables (incl. the d_k view rerun as
reproduction check, 0.000 pp vs transfer.csv and E18): `summary_tables.md`. Jobs: `slurm_jobs.txt` (8544029 A, 8544031 B, 8544033 C,
8544034 D, 8544035 aggregate; K 14 / 56 LOCO 8544069, aggregate rerun 8544071; waves 2 8544030 / 8544032 / 8544070 cancelled as no-ops). Git 1ebd921. Seeds 0-2 (config.yaml).

## A. LOCO transfer (sev-3 %, held-out corruption; CI = 95 % paired image bootstrap)
| K | deployed | test-split | LOCO | disjoint | random | LOCO−dep [CI] | wins | LOCO−rand [CI] | LOCO−disj [CI] | LOCO−test [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| 14 | 50.80 | 21.72 | 21.65 | 22.24 | 20.23 | −29.16 [−30.00, −28.37] | 0/10 | +1.42 [+0.87, +1.96] | −0.59 [−0.85, −0.31] | −0.08 [−0.31, +0.16] |
| 28 | 50.80 | 39.80 | 36.86 | 38.16 | 32.99 | −13.94 [−14.57, −13.31] | 0/10 | +3.88 [+3.34, +4.38] | −1.29 [−1.54, −1.06] | −2.94 [−3.25, −2.63] |
| 56 | 50.80 | 49.47 | 47.91 | 49.57 | 45.22 | −2.89 [−3.37, −2.43] | 1/10 | +2.69 [+2.29, +3.09] | −1.66 [−1.89, −1.42] | −1.56 [−1.82, −1.31] |
| 84 | 50.80 | 52.54 | 51.83 | 52.59 | 48.67 | +1.03 [+0.62, +1.40] | 9/10 | +3.16 [+2.78, +3.50] | −0.76 [−0.92, −0.60] | −0.72 [−0.89, −0.56] |

d_k rows of the same table (reproduce six_family/transfer.csv, max |diff| < 1e-14 pp at all four K) are in `summary_tables.md`.
K 14 / 56 cells: follow-up 2026-11-11, `cells_loco_pcbm_14_56.txt`, aggregate rerun 8544071.

## B. Protocols at K = 84 (clean / corrupted %; deployed 77.67 / 50.80)
| protocol | d~_k | full | random | d~_k−dep | d~_k−full | d~_k−rand |
|---|---|---|---|---|---|---|
| zero-out | 69.97 / 47.97 | 77.67 / 50.80 | 70.53 / 44.69 | −7.70 / −2.83 | −7.70 / −2.83 | −0.56 / +3.28 |
| L2 C=1 | 75.73 / 48.75 | 76.54 / 46.20 | 75.74 / 45.24 | −1.94 / −2.05 | −0.81 / +2.55 | −0.01 / +3.51 |
| L2 C (a): d~_k 0.1, full 0.01, rand 0.1 | 77.13 / 53.06 | 75.70 / 50.37 | 77.09 / 49.44 | −0.54 / +2.26 | +1.43 / +2.69 | +0.04 / +3.62 |
| retrain | 76.11 / 52.54 | 77.64 / 50.80 | 76.24 / 48.67 | −1.56 / +1.74 | −1.53 / +1.75 | −0.13 / +3.87 |
| retrain tuned (a): d~_k x0.1, full x0.01, rand x0.03 | 76.16 / 52.60 | 77.86 / 50.84 | 76.37 / 48.90 | −1.51 / +1.80 | −1.70 / +1.76 | −0.20 / +3.70 |

## C. Explanation (sev-3, top-5, %): F dep / d~_k / rand 39.1 / 36.3 / 41.5; L_E 64.7 / 59.0 / 63.3; clean top-5 overlap with deployed 0.74 (d_k 0.75).

## D. `figures/cub_genericity_2panel_retrain_4models_pcbmdkn.pdf` (PNG in figures/).

## ImageNet PCBM-mmL: rho(d_k, sigma_k) = 0.114 (clean test std) / 0.116 (proj_std); CAV norms 1.000; rho(d~_k, d_k) = 0.70.

## Reading
PCBM-CUB moves from tie to gain under d~_k: LOCO +1.0 (9/10) vs −0.02 (4/10) at K = 84 (below deployed at K ≤ 56 under both rankings, −2.9 vs −3.9 at 56); retrain margin +1.7 vs +0.2; pruning gain positive
under every fitted protocol (+1.7 to +2.7), retrain still the smallest; the d~_k head lowers F (−2.8) and L_E (−5.7) vs deployed.
