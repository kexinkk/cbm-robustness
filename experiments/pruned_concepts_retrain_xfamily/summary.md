# Summary: LOCO-selected stable concepts vs deployed head, ImageNet + CUB (2026-10-30)

Metric: sev-3 top-1 (%) on the held-out corruption c, averaged over the 10 c. "Loss" = own clean − acc_c.
LOCO = d_k ranked on the disjoint train pool without c; dkd = same pool, all 10 corruptions (c seen);
dk = test pool, all 10 (paper convention). Sources: `results/imagenet/*`, `results/cub/*.csv`.

## (1) ImageNet transfer (existing retrains, 3 seeds; only K with LOCO arms)

| Family (K) | Deployed | Full retrain | LOCO | dkd | dk | Random | LOCO−dep | LOCO−rand | LOCO−dkd | Loss dep / LOCO / rand |
|---|---|---|---|---|---|---|---|---|---|---|
| DCBM (200) | 45.12 | 45.25 | 40.64 | 41.04 | 40.72 | 36.31 | −4.48 (0/10) | +4.33 ±1.03 (10/10) | −0.40 ±0.01 | 24.64 / 24.41 / 27.68 |
| LF-CBM (400) | 53.20 | 53.20 | 49.70 | 50.66 | 50.13 | 47.58 | −3.51 (0/10) | +2.12 ±0.46 (8/10) | −0.96 ±0.00 | 22.28 / 21.92 / 24.34 |
| PCBM-mmL (3600) | 49.72 | 49.71 | 50.08 | 50.37 | 50.13 | 49.26 | +0.37 (4/10) | +0.82 ±0.11 (6/10) | −0.28 ±0.01 | 22.40 / 21.49 / 22.69 |

± = seed std of the 10-c mean (no per-image predictions stored, so no bootstrap). (n/10) = corruptions where LOCO wins.
Loss LOCO < deployed on 7 / 6 / 9 of 10 c; < random on 10 / 8 / 10. Clean: LOCO 65.05 / 71.62 / 71.57 vs deployed 69.77 / 75.48 / 72.12.
Ranking agreement: ρ(LOCO_c, dkd) mean 0.993 / 0.995 / 0.995 (min 0.984 / 0.989 / 0.988), top-K overlap 0.90 / 0.91 / 0.99;
ρ(LOCO_c, dk) 0.967 / 0.984 / 0.979; ρ(dkd, dk) 0.973 / 0.990 / 0.984.

## (2) CUB gate (full-bank retrain vs deployed, clean %)

| Family (K_full) | Deployed | Retrain s0 / s1 / s2 | Same-seed gap | Gate (≤0.5 pp) |
|---|---|---|---|---|
| DCBM (1024) | 75.75 | 75.72 / 75.37 / 75.46 | −0.03 (s0) | pass |
| LF-CBM (329) | 75.13 | 75.15 / 75.15 / 75.13 | 0.00 (s2) | pass |
| PCBM CAV-attr (112) | 77.67 | 77.61 / 77.63 / 77.67 | 0.00 (s2) | pass |

## (3) CUB over K: sev-3 mean (clean), 3 seeds. Deployed: DCBM 35.10 (75.75), LF 39.65 (75.13), PCBM 50.80 (77.67)

| Family | K | dk (test pool) | dkd (train pool) | Random |
|---|---|---|---|---|
| DCBM | 128 / 256 / 512 / 768 | 44.26 (72.89) / 44.10 (75.28) / 42.40 (75.63) / 39.54 (75.64) | 44.10 / 44.63 / 42.52 / 39.65 | 31.13 (71.59) / 33.39 (74.58) / 34.83 (75.47) / 35.22 (75.49) |
| LF-CBM | 41 / 82 / 164 / 247 | 35.97 (66.78) / 40.33 (71.02) / 42.60 (74.78) / 42.33 (74.75) | 36.06 / 40.33 / 42.65 / 42.19 | 27.23 / 34.24 / 37.77 (74.15) / 38.82 (74.93) |
| PCBM | 14 / 28 / 56 / 84 | 23.13 (38.75) / 37.86 (62.13) / 47.74 (72.74) / 50.98 (76.11) | 23.13 / 37.86 / 48.13 / 51.03 | 20.23 / 32.99 / 45.22 / 48.67 (76.24) |

## (4) CUB transfer (10-c mean; [95% paired image bootstrap CI], per-image correctness averaged over 3 seeds)

| Family K | Deployed | LOCO | dkd | Random | LOCO−dep | LOCO−rand | LOCO−dkd | Loss dep / LOCO / rand |
|---|---|---|---|---|---|---|---|---|
| DCBM 128 | 35.10 | 44.28 | 44.10 | 31.13 | +9.18 [8.64, 9.71] 10/10 | +13.15 [12.63, 13.69] | +0.19 [−0.04, 0.41] | 40.65 / 28.71 / 40.46 |
| DCBM 256 | 35.10 | 44.14 | 44.63 | 33.39 | +9.04 [8.60, 9.49] 10/10 | +10.75 [10.29, 11.22] | −0.49 [−0.65, −0.33] | 40.65 / 30.97 / 41.19 |
| DCBM 512 | 35.10 | 42.16 | 42.52 | 34.83 | +7.06 [6.68, 7.41] 10/10 | +7.33 [6.97, 7.70] | −0.37 [−0.49, −0.25] | 40.65 / 33.45 / 40.64 |
| DCBM 768 | 35.10 | 40.06 | 39.65 | 35.22 | +4.96 [4.68, 5.26] 10/10 | +4.85 [4.58, 5.13] | +0.41 [0.30, 0.51] | 40.65 / 35.57 / 40.27 |
| LF 41 | 39.65 | 33.12 | 36.06 | 27.23 | −6.54 [−7.14, −5.93] 1/10 | +5.88 [5.40, 6.38] | −2.94 [−3.23, −2.66] | 35.48 / 32.99 / 38.99 |
| LF 82 | 39.65 | 37.40 | 40.33 | 34.24 | −2.25 [−2.76, −1.75] 3/10 | +3.16 [2.72, 3.59] | −2.93 [−3.20, −2.65] | 35.48 / 33.84 / 37.30 |
| LF 164 | 39.65 | 41.14 | 42.65 | 37.77 | +1.49 [1.06, 1.90] 8/10 | +3.37 [2.98, 3.74] | −1.50 [−1.71, −1.31] | 35.48 / 33.36 / 36.38 |
| LF 247 | 39.65 | 41.75 | 42.19 | 38.82 | +2.10 [1.74, 2.45] 9/10 | +2.93 [2.60, 3.26] | −0.44 [−0.60, −0.29] | 35.48 / 33.07 / 36.11 |
| PCBM 14 | 50.80 | 21.80 | 23.13 | 20.23 | −29.00 0/10 | +1.57 [1.00, 2.15] | −1.33 [−1.55, −1.11] | 26.86 / 17.45 / 20.15 |
| PCBM 28 | 50.80 | 36.93 | 37.86 | 32.99 | −13.87 0/10 | +3.94 [3.46, 4.46] | −0.92 [−1.10, −0.74] | 26.86 / 25.22 / 29.50 |
| PCBM 56 | 50.80 | 46.92 | 48.13 | 45.22 | −3.88 [−4.28, −3.46] 0/10 | +1.70 [1.30, 2.09] | −1.21 [−1.41, −1.00] | 26.86 / 25.94 / 27.77 |
| PCBM 84 | 50.80 | 50.78 | 51.03 | 48.67 | −0.02 [−0.35, 0.31] 4/10 | +2.11 [1.80, 2.43] | −0.25 [−0.37, −0.14] | 26.86 / 25.36 / 27.57 |

Retrained full bank on c: DCBM 35.61, LF 39.65, PCBM 50.80 (so LOCO − full = LOCO − deployed − 0.51 for DCBM, unchanged for LF/PCBM).
Ranking agreement (CUB): ρ(LOCO_c, dkd) mean 0.987 / 0.984 / 0.993 (min 0.973 / 0.924 / 0.989); ρ(train pool, test pool) ≥ 0.9986.

## (5) Reading

- **Beats random on unseen corruptions: yes, everywhere.** LOCO − random is positive for all 3 families on both
  datasets at every K (ImageNet +0.8 to +4.3; CUB +1.6 to +13.2, every CI above 0).
- **Beats the deployed head on unseen corruptions: family- and K-dependent.** CUB DCBM: +5.0 to +9.2 pp at every K,
  10/10 corruptions, with clean cost −0.5 pp at K=256 (LOCO clean 75.11 vs 75.75). CUB LF-CBM: +1.5 / +2.1 at K = 50 / 75 %,
  below deployed at K ≤ 25 %. CUB PCBM (112 attribute CAVs): ties at K=84 (−0.02, CI spans 0), below at smaller K; the
  attribute bank has no fragile tail to cut. ImageNet: only PCBM (K=3600) is above deployed (+0.37); DCBM / LF LOCO arms
  exist only at K=200 / 400, where the clean cost (−4.7 / −3.9) dominates. In "loss on unseen" (own clean − acc_c) LOCO
  loses less than deployed in every family/K on CUB and on 7/6/9 of 10 c on ImageNet.
- **Is the leaky all-cell ranking materially better?** Mostly no. LOCO − dkd: ImageNet −0.40 / −0.96 / −0.28; CUB DCBM
  −0.49 to +0.41 (sign flips with K); LF −0.44 at K=247 but −1.5 to −2.9 at K ≤ 50 %; PCBM −0.25 to −1.33. Rankings agree at
  ρ ≥ 0.92 (mostly ≥ 0.98). LOCO can be the default at ≤ 0.5 pp cost for DCBM and at the operating K (≥ 75 % of K_full)
  for LF/PCBM; under aggressive pruning of the text/attribute banks seeing c buys 1–3 pp, so the default costs something there.
- Caveats: K is chosen on a test-scored grid (report the plateau, not the peak); LF/PCBM SAGA heads are seed-deterministic, so
  their ± is the random-draw spread only.

## (6) Six-family extension (CFM, SALF-CBM, SL-CBM; `run_feature.py`, `aggregate_six.py`, 2026-11-01)

Figures: `figures/{cub,imagenet}_dk_vs_random_six_families.pdf`; CSVs: `results/six_family/{gate,over_k,transfer}.csv`.
All cells are complete: CUB 93 per family, ImageNet CFM 93, ImageNet SALF-CBM 47 (full at s2 only, LOCO/dkd at s0 only).

Gate (full-bank head retrain vs deployed, clean %, ≤ 0.5 pp):

| dataset / family | deployed | retrain | gap | gate |
|---|---|---|---|---|
| CUB CFM (8192) | 76.73 | 76.59 | −0.16 | pass |
| CUB SALF-CBM (370) | 74.63 | 74.63 | 0.00 | pass |
| CUB SL-CBM (112) | 60.87 | 63.70 | +2.87 | **fail** |
| ImageNet CFM (8192) | 78.15 | 74.62 | −3.53 | **fail** |
| ImageNet SALF-CBM (4751) | 74.98 | 74.99 | 0.00 | pass |

- SL-CBM: the deployed head was trained jointly with the concept layer (last checkpoint). A head-only refit on the frozen final h, same Adam schedule, fits better. ImageNet CFM: the deployed head is the released probe fit on 1.28M images; the refit pool is 145k. For both, the fair reference is the family's own full-bank retrain, not the deployed head.

Over K, sev-3 mean (clean), 3 seeds:

| dataset / family | K | d_k | random | own full retrain | deployed |
|---|---|---|---|---|---|
| CUB CFM | 1024 / 2048 / 4096 / 6144 | 9.2 / 23.1 / 41.3 / 49.7 | 37.3 / 44.7 / 49.9 / 51.9 | 52.83 (76.59) | 52.84 (76.73) |
| CUB SL-CBM | 14 / 28 / 56 / 84 | 10.4 / 24.8 / 34.6 / 36.7 | 21.3 / 29.8 / 36.2 / 37.7 | 38.56 (63.70) | 38.39 (60.87) |
| CUB SALF-CBM | 37 / 92 / 185 / 277 | 32.1 / 38.8 / 40.6 / 41.2 | 27.3 / 32.9 / 35.5 / 36.3 | 36.88 (74.63) | 36.88 (74.63) |
| ImageNet CFM | 1024 / 2048 / 4096 / 6144 | 29.1 / 39.5 / 47.3 / 50.4 | 38.9 / 45.2 / 49.3 / 51.0 | 51.93 (74.62) | 55.01 (78.15) |
| ImageNet SALF-CBM | 512 / 1024 / 2048 / 3600 | 52.5 / 53.8 / 54.6 / 54.8 | 49.7 / 51.6 / 52.9 / 53.5 | 53.98 (74.99) | 53.98 (74.98) |

LOCO at the two largest K, sev-3 on the held-out corruption: LOCO − own full / − random / − dkd:
CUB CFM −12.2 / −9.2 / −0.7 and −3.4 / −2.4 / −0.3. CUB SL-CBM −4.6 / −2.2 / −0.6 and −2.1 / −1.2 / −0.2.
CUB SALF-CBM +2.4 / +3.8 / −1.4 and +3.6 / +4.2 / −0.7. ImageNet CFM −5.1 / −2.4 / −0.5 and −1.7 / −0.8 / −0.2.
ImageNet SALF-CBM −0.1 / +1.0 / −0.6 and +0.6 / +1.1 / −0.3.

### Reading
- **d_k is worse than random at every K for CFM (CUB and ImageNet) and SL-CBM (CUB).** On CUB the gap is −28 to −2 pp for CFM and −11 to −1 pp for SL-CBM; on ImageNet CFM it is −10 to −0.6 pp. It shrinks only because the subsets converge to the full bank as K grows. At no K does d_k beat the family's own full retrain.
- **Diagnosis (computed ad hoc, not in any summary JSON).** For these two families raw d_k is mostly activation scale. ρ(d_k, clean column std) is 0.92 for CUB CFM, 0.87 for ImageNet CFM and 0.88 for CUB SL-CBM, against −0.05 / −0.13 for SALF-CBM. The "most stable" CFM / SL-CBM concepts are therefore the lowest-variance, least informative ones. A scale-normalized d_k (d_k / std) would be the natural fix; it was not run.
- **SALF-CBM behaves like DCBM / LF-CBM.** d_k beats random at every K (CUB +4.8 to +5.9, ImageNet +1.3 to +2.8). It beats the deployed head from K = 92 on CUB (+1.9 to +4.3) and from K = 2048 on ImageNet (+0.6 / +0.9). LOCO beats deployed on CUB (8/10 corruptions, +2.4 / +3.6) and roughly ties on ImageNet (−0.1 / +0.6).
- **Seeing the held-out corruption costs ≤ 1.4 pp in every family** (LOCO − dkd from −1.4 to −0.15), consistent with the three original families.

## (7) Scale-normalized d_k (E17; `run_dkn.py`, `aggregate_dkn.py`, 2026-11-01)

dkn_k = d_k / σ_k. σ_k = clean per-concept std of the same raw activation d_k is measured on, on the same pool
(test pool for dkn, clean train pool for dknd / locon). Not `proj_std`: DCBM's scaler lives on the softmax output, not on
the pre-softmax score of d_k; for the other five families ρ(σ_test, proj_std) ≥ 0.997, so the choice is immaterial there.
Arms: dkn at the §3 / §6 K, 3 seeds, all CUB families + ImageNet CFM; dknd + locon (LOCO) at the two largest K for CFM / SL-CBM.
282/282 cells done (jobs 8207556-8207564; shard 8207558_0 timed out, finished by wave 2); dk / rand / full / loco reused. Outputs: `results/dkn/{rank_corr,over_k,loco}.csv`, `summary_dkn.json`, `results/<ds>/<fam>/dkn_meta.json`, `figures/{cub,imagenet}_dkn_vs_dk.pdf`.

Rank correlations (Spearman over live concepts; σ = clean-test std):

| dataset / family | ρ(dk, σ) | ρ(dkn, σ) | ρ(dkn, dk) | ρ(dknd, dkn) | ρ(locon, dknd) mean / min | ρ(dkn, zero-frac) vs ρ(dk, ·) |
|---|---|---|---|---|---|---|
| CUB DCBM | 0.12 | −0.48 | 0.78 | 0.999 | 0.990 / 0.976 | n/a (dense) |
| CUB LF-CBM | 0.04 | −0.74 | 0.59 | 0.998 | 0.993 / 0.969 | n/a |
| CUB PCBM | 0.62 | −0.59 | 0.17 | 0.998 | 0.992 / 0.989 | n/a |
| CUB SALF-CBM | −0.06 | −0.74 | 0.67 | 0.998 | 0.993 / 0.986 | n/a |
| CUB SL-CBM | 0.88 | −0.65 | −0.29 | 0.998 | 0.990 / 0.969 | n/a |
| CUB CFM | 0.92 | **0.51** | 0.77 | 0.994 | 0.992 / 0.970 | −0.63 vs −0.93 |
| ImageNet CFM | 0.87 | **0.23** | 0.63 | 0.993 | 0.995 / 0.981 | −0.55 vs −0.93 |

CFM dead-concept mask: empty on clean test for both datasets (0 / 8192), so ρ(dkn, dead) is undefined; reported instead against
the zero fraction (median CFM concept is zero on 77 % / 73 % of clean images). CUB CFM has 39 near-dead concepts (fire on < 1 %):
dk keeps all 39 at every K, dkn 29-38. Kept-set median σ / bank median (K 12.5 → 75 %): CUB CFM dkn 0.44 → 0.90 (dk 0.37 → 0.81), ImageNet dkn 0.77 → 0.95 (dk 0.56 → 0.87).

Over K, sev-3 mean over 10 corruptions (3 seeds); Δ = dkn − x with [95 % paired image bootstrap CI]. Ref = own full retrain
(SL-CBM CUB, CFM ImageNet: gate fail) else deployed (gate pass; own full within 0.51 pp sev-3 of deployed for every passing family).

| dataset / family | K | dkn | dk | random | own full / deployed | dkn − random | dkn − full |
|---|---|---|---|---|---|---|---|
| CUB CFM | 1024 / 2048 / 4096 / 6144 | 15.1 / 33.1 / 48.0 / 53.3 | 9.2 / 23.1 / 41.3 / 49.7 | 37.3 / 44.7 / 49.9 / 51.9 | 52.83 / 52.84 | −22.3 [−22.8,−21.7] / −11.6 / −1.9 [−2.2,−1.5] / +1.4 [1.1,1.6] | −37.8 / −19.7 / −4.8 / +0.4 [0.2,0.7] |
| ImageNet CFM | 1024 / 2048 / 4096 / 6144 | 38.1 / 45.2 / 50.4 / 52.2 | 29.1 / 39.5 / 47.3 / 50.4 | 38.9 / 45.2 / 49.3 / 51.0 | 51.93 / 55.01 | −0.8 [−0.9,−0.6] / +0.1 [−0.1,0.2] / +1.1 / +1.2 [1.1,1.3] | −13.8 / −6.7 / −1.5 / +0.3 [0.2,0.3] |
| CUB SL-CBM | 14 / 28 / 56 / 84 | 18.4 / 31.1 / 36.2 / 38.4 | 10.4 / 24.8 / 34.6 / 36.7 | 21.3 / 29.8 / 36.2 / 37.7 | 38.56 / 38.39 | −3.0 / +1.2 [0.8,1.7] / +0.1 [−0.2,0.4] / +0.7 [0.5,0.9] | −20.2 / −7.5 / −2.4 / −0.2 [−0.4,0.0] |
| CUB DCBM | 128 / 256 / 512 / 768 | 37.1 / 41.6 / 40.7 / 40.8 | 44.3 / 44.1 / 42.4 / 39.5 | 31.1 / 33.4 / 34.8 / 35.2 | 35.61 / 35.10 | +6.0 / +8.2 / +5.9 / +5.6 | +1.5 / +6.0 / +5.1 / +5.2 |
| CUB LF-CBM | 41 / 82 / 164 / 247 | 40.0 / 44.5 / 45.1 / 43.7 | 36.0 / 40.3 / 42.6 / 42.3 | 27.2 / 34.2 / 37.8 / 38.8 | 39.65 / 39.65 | +12.8 / +10.3 / +7.3 / +4.9 | +0.4 [−0.3,1.0] / +4.9 / +5.4 / +4.0 |
| CUB PCBM | 14 / 28 / 56 / 84 | 21.7 / 39.8 / 49.5 / 52.5 | 23.1 / 37.9 / 47.7 / 51.0 | 20.2 / 33.0 / 45.2 / 48.7 | 50.80 / 50.80 | +1.5 / +6.8 / +4.2 / +3.9 | −29.1 / −11.0 / −1.3 / +1.7 [1.4,2.1] |
| CUB SALF-CBM | 37 / 92 / 185 / 277 | 36.0 / 42.7 / 43.6 / 41.5 | 32.1 / 38.8 / 40.6 / 41.2 | 27.3 / 32.9 / 35.5 / 36.3 | 36.88 / 36.88 | +8.6 / +9.7 / +8.0 / +5.2 | −0.9 / +5.8 / +6.7 / +4.6 |

Control CIs not shown all exclude 0 (dkn − random ≥ +0.9 lower bound). dkn − dk: CFM +3.5…+10.0 (CUB), +1.8…+9.0 (ImageNet); SL-CBM
+1.6…+7.9; DCBM −7.1 / −2.5 / −1.7 / +1.3; LF +1.3…+4.2; PCBM −1.4 / +1.9 / +1.7 / +1.6; SALF +0.3…+3.9. Clean at the largest K, dkn vs
own full: CFM 75.1 vs 76.6 (CUB), 73.8 vs 74.6 (ImageNet); SL-CBM 63.3 vs 63.7; controls −1.5 (PCBM) to +0.4 (LF).

LOCO with dkn (locon, ranking on the train pool without c, scored on c; 10-c mean, 3 seeds):

| dataset / family K | locon | − own full | − random | − dknd | − raw-d_k LOCO (§6) |
|---|---|---|---|---|---|
| CUB CFM 4096 / 6144 | 47.1 / 52.7 | −5.7 [−6.1,−5.4] / −0.1 [−0.4,0.1] | −2.8 / +0.8 [0.6,1.1] | −0.9 / −0.5 | +6.5 / +3.3 |
| CUB SL-CBM 56 / 84 | 35.1 / 37.9 | −3.5 / −0.7 [−0.8,−0.5] | −1.1 / +0.2 [0.05,0.40] | −1.1 / −0.7 | +1.2 / +1.4 |
| ImageNet CFM 4096 / 6144 | 50.0 / 51.9 | −1.9 / −0.1 [−0.16,−0.01] | +0.7 / +0.8 | −0.4 / −0.4 | +3.2 / +1.6 |

### Reading
- **Normalization removes the scale confound on SL-CBM but not on CFM.** SL-CBM ρ(·, σ) goes 0.88 → −0.65 (same sign as the four
  working families); CFM stays positive (0.51 CUB, 0.23 ImageNet) and still favours sparse, rarely firing SAE features.
- **It does not make d_k a useful stability score on either bank.** dkn is far better than raw d_k (CFM up to +10 pp, SL-CBM up to +8)
  but only reaches random at K ≤ 50 % on CFM (CUB −22 to −2; ImageNet −0.8 to +1.1) and is within ±1.2 pp of random on SL-CBM
  except K = 14 (−3.0). Its best point is at 75 %, where it ties the own full retrain (+0.4 / +0.3 / −0.2 pp). LOCO-dkn never beats
  the own full retrain and beats random by ≤ 0.8 pp, only at 75 %. On these two banks no concept subset buys robustness.
- **On the four families where raw d_k worked, normalization is neutral to positive.** LF-CBM, PCBM, SALF-CBM: dkn ≥ dk at every K
  bar PCBM K = 14 (+0.3 to +4.2 pp), and PCBM K = 84 now beats deployed (+1.7 vs +0.2). DCBM: dkn is worse than dk under aggressive
  pruning (−7.1 at K = 128) and better only at 768; dkn − random stays +5.6 to +8.2. Paper default can remain raw d_k for DCBM;
  dkn is an equal-or-better drop-in for LF / PCBM / SALF. Seeing the held-out c is worth ≤ 1.1 pp with dkn (locon − dknd −0.4 to −1.1).

### 2026-11-08 addendum: ImageNet SALF-CBM (J2; `run_dkn.py` / `aggregate_dkn.py` v2)

dkn arms only (no dknd / locon), K = 512 / 1024 / 2048 / 3600, 3 seeds, config_six saga_chunked recipe; dk / rand / full / deployed reused
from §6 (gate pass, reference = deployed). Stats job 8475922 done; training 8475923-8475927 (5 GPU waves), eval 8475928, aggregate 8475929.

Rank correlations (σ = clean-test std, 4751 live, no zero-std concept; ρ(σ_test, proj_std) = 0.994):

| dataset / family | ρ(dk, σ) | ρ(dkn, σ) | ρ(dkn, dk) | ρ(dknd, dkn) | ρ(locon, dknd) mean / min |
|---|---|---|---|---|---|
| ImageNet SALF-CBM | −0.12 | −0.58 | 0.85 | 0.990 | 0.995 / 0.989 |

Overlap of dkn and dk kept sets: 40 / 60 / 82 / 94 % at K = 512 / 1024 / 2048 / 3600; dkn keeps higher-σ concepts
(kept median σ / bank median 1.19 / 1.12 / 1.06 / 1.02 vs dk 0.99 / 1.00 / 1.01 / 1.01).

Over K (sev-3 mean, %, 3 seeds; landed 2026-11-09; the eval ran on a second machine,
per-image agreement of dkn3600 with the dk3600 head evaluated on the main cluster 97.9 % clean / 96.8 % fog s3):

| K | dkn (clean) | dk (clean) | rand (clean) | dkn − rand [95 % CI] | dkn − dk [95 % CI] | dkn − deployed |
|---|---|---|---|---|---|---|
| 512 | 50.96 (71.29) | 52.51 (72.23) | 49.69 (72.37) | +1.27 [+1.13, +1.41] | −1.55 [−1.69, −1.41] | −3.02 |
| 1024 | 53.23 (72.75) | 53.79 (73.45) | 51.59 (73.64) | +1.64 [+1.52, +1.77] | −0.56 [−0.68, −0.44] | −0.75 |
| 2048 | 54.34 (73.98) | 54.62 (74.28) | 52.86 (74.37) | +1.48 [+1.37, +1.59] | −0.28 [−0.37, −0.18] | +0.36 |
| 3600 | 54.80 (74.80) | 54.84 (74.78) | 53.51 (74.77) | +1.29 [+1.20, +1.37] | −0.05 [−0.10, +0.01] | +0.82 |

Deployed 53.98 (74.98). Reading: dkn beats random at every K and is at or below dk at every K, the opposite sign of the CUB SALF-CBM row
(+0.3…+3.9); the gap closes as the kept sets converge (overlap 40 → 94 %). Figure `figures/imagenet_dkn_vs_dk.pdf` now has the SALF-CBM panel.

### 2026-11-10 J6: SL-CBM concept scale vs the outer layer-norm gain (`slcbm_ln_gain_check.py`, `results/dkn/slcbm_ln_gain_check.json`)
- Read `classifier.0.weight` of `experiments/cub_slcbm/seed2_paper/trainable_weights.pt` = gamma of the OUTER LN (fork `classifier = Sequential(nn.LayerNorm(112), NECLinear)`, affine on; the head input slcbm_h = classifier[0](slcbm_c) is reproduced from slcbm_c with this gamma / beta to 2.4e-6). |gamma_k| min / median / max 0.775 / 2.015 / 3.826 (max/min 4.9, none negative).
- Spearman over the 112 concepts: rho(|gamma|, sigma = std_test) +0.31, rho(|gamma|, d_k) +0.37, rho(|gamma|, dkn) -0.15.
- The gain sets sigma_k only weakly; the std of the pre-gain normalized score (LN(c) before gamma) carries most of it (rho with sigma +0.78, spread 0.24 / 0.71 / 1.74), so the reading "sigma_k is set by gamma_k" holds in direction but not as the main factor.

## Not done / follow-ups
- ImageNet LOCO at the best-accuracy K is done in `experiments/imagenet_loco_bestk/summary.md` (E10, 2026-11-01, per-image paired bootstrap). LOCO − deployed is +1.2 / +0.9 / +0.4 pp for DCBM / LF-CBM / PCBM-mmL.
- Scale-normalized d_k: done in §7 (E17).

## E22 Explanation loss of the pruned heads, CUB (2026-11-07; `run_explanation_pruned.py`, `aggregate_e22.py`)
Seed 0. F = flip rate, L_E = 1 - shown top-5 Jaccard (run_explanation_detail.py metric), % mean over the ten corruptions.
Pruned head: population = its own clean-correct test images, reference = its own clean true-class top-5 among the K kept.
Deployed F / L_E from concept_topk_stability/cub/<fam>_explanation_detail.json. Deployed overlap: D = shown top-5,
A_dep = deployed clean true-class top-5; share = |D∩A_dep|/5, renorm = |D∩A_dep|/|A_dep∩kept|, J restr. = J(D, deployed top-5 re-ranked among kept).
All 10 heads reproduce the recorded clean accuracy exactly (4 d.p.); every JSON has 50 cells.

| model | K | subset | n_pop | F s1 | F s3 | F s5 | L_E s1 | L_E s3 | L_E s5 | dep. F s1/s3/s5 | dep. L_E s1/s3/s5 | dep. overlap clean (share / renorm / J restr.) | dep. overlap shown s3 (share / renorm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | 256 | d_k | 4353 | 25.4 | 46.8 | 70.6 | 64.0 | 77.9 | 88.5 | 31.9/58.2/80.9 | 72.8/88.9/96.3 | 29.8 / 85.3 / 46.9 | 13.2 / 37.5 |
| DCBM | 256 | rand | 4311 | 33.6 | 59.8 | 81.1 | 72.3 | 88.0 | 95.5 | 31.9/58.2/80.9 | 72.8/88.9/96.3 | 21.6 / 93.2 / 49.8 | 6.2 / 26.8 |
| DCBM | 128 | d_k | 4225 | 25.4 | 45.3 | 68.7 | 60.8 | 74.1 | 85.2 | 31.9/58.2/80.9 | 72.8/88.9/96.3 | 15.0 / 87.0 / 40.9 | 8.4 / 47.9 |
| DCBM | 128 | rand | 4130 | 35.5 | 60.7 | 80.8 | 70.1 | 85.9 | 93.8 | 31.9/58.2/80.9 | 72.8/88.9/96.3 | 10.2 / 95.3 / 45.6 | 3.9 / 37.1 |
| LF-CBM | 164 | d_k | 4333 | 27.7 | 48.1 | 70.3 | 55.4 | 69.2 | 82.2 | 29.8/52.1/73.2 | 59.1/73.6/85.3 | 50.3 / 96.1 / 69.2 | 24.6 / 46.9 |
| LF-CBM | 164 | rand | 4272 | 32.0 | 54.0 | 74.8 | 58.7 | 72.6 | 84.2 | 29.8/52.1/73.2 | 59.1/73.6/85.3 | 47.9 / 96.5 / 68.4 | 21.7 / 44.2 |
| PCBM | 84 | d_k | 4408 | 18.8 | 38.2 | 63.7 | 49.2 | 63.2 | 77.2 | 18.8/39.1/64.9 | 50.2/64.7/78.7 | 75.1 / 98.6 / 90.3 | 40.7 / 53.8 |
| PCBM | 84 | rand | 4413 | 20.4 | 41.5 | 66.9 | 48.6 | 63.3 | 77.4 | 18.8/39.1/64.9 | 50.2/64.7/78.7 | 73.4 / 98.8 / 90.2 | 39.8 / 53.9 |
| SALF-CBM | 277 | d_k | 4284 | 26.5 | 49.0 | 71.4 | 50.9 | 68.6 | 83.1 | 29.6/54.7/76.4 | 54.4/73.0/86.3 | 64.4 / 88.5 / 66.3 | 30.5 / 41.5 |
| SALF-CBM | 277 | rand | 4312 | 30.2 | 56.1 | 78.0 | 54.2 | 73.1 | 86.5 | 29.6/54.7/76.4 | 54.4/73.0/86.3 | 69.0 / 90.8 / 71.1 | 27.3 / 36.1 |

### Reading
- d_k heads lower F and L_E vs the deployed model for DCBM (-6 to -13 pp F, -8 to -11 pp L_E), LF-CBM (-2 to -4) and SALF-CBM (-3 to -5); PCBM K=84 is at parity.
- Random subsets at the same K are worse than d_k on both F and L_E (DCBM, LF-CBM, SALF-CBM); PCBM d_k ≈ rand.
- A pruned head shows 15-75 % of the deployed clean explanation as-is, but 85-99 % of the part its kept set can show.


E22 addendum (2026-11-07): LF-CBM at the reported K = 247 (clean 0.7475 = recorded): d_k F 27.6 / 48.7 / 70.6, L_E 56.6 / 70.6 / 83.3 (sev 1 / 3 / 5); rand247 F 29.8 / 52.6 / 73.6, L_E 57.9 / 72.6 / 84.4; clean overlap with the deployed top-5 0.733 share / 0.946 renormalized / 0.800 restricted Jaccard. The paper table tab:rq2:prunedexpl uses the 247 row.

### E22 J3a. CUB at the smallest plateau K (2026-11-08; job 8475964, `run_explanation_pruned.py` v2)
Seed 0, top-5, sev-3 mean over the ten corruptions, %. LF-CBM 82 retrained + saved (clean 0.7102 / rand 0.7092 = recorded), SALF-CBM 92 stored heads
(0.7025 / 0.7123 = recorded); DCBM 128 and PCBM 84 are the v1 files. v2 code reproduces the v1 jsons exactly (pcbm dk84, dcbm rand128: max abs diff 0
over 1152 values, `results/cub/e22_v2_reproduction_check.json`). Overlap = clean dep_share (share / renorm / J restr. for d_k).

| model | K | n_pop dep / d_k / rand | F dep. | F d_k | F rand | L_E dep. | L_E d_k | L_E rand | overlap d_k | overlap rand |
|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | 128 | 4389 / 4225 / 4130 | 58.2 | 45.3 | 60.7 | 88.9 | 74.1 | 85.9 | 15.0 / 87.0 / 40.9 | 10.2 |
| LF-CBM | 82 | 4353 / 4115 / 4109 | 52.1 | 49.1 | 58.6 | 73.6 | 66.7 | 72.8 | 26.4 / 96.6 / 57.1 | 26.3 |
| PCBM | 84 | 4500 / 4408 / 4413 | 39.1 | 38.2 | 41.5 | 64.7 | 63.2 | 63.3 | 75.1 / 98.6 / 90.3 | 73.4 |
| SALF-CBM | 92 | 4324 / 4070 / 4127 | 54.7 | 50.3 | 55.4 | 73.0 | 65.7 | 69.9 | 24.3 / 91.2 / 43.0 | 24.2 |

- At the smallest plateau K the d_k head still lowers F (-0.9 PCBM to -12.9 DCBM) and L_E (-1.5 PCBM to -14.8 DCBM) against the deployed model
  for all four. The random head raises F for all four (+0.7 to +6.5) and lowers L_E by 0.8-3.1 pp; d_k - random L_E is -11.8 / -6.1 / -0.1 / -4.2
  (DCBM / LF / PCBM / SALF).
- The price is the clean overlap: the pruned head shows 15-26 % of the deployed top-5 as-is (DCBM / LF / SALF), 87-97 % of what its kept set can show.

### E22 J3b. ImageNet at the reported K, top-1 / 3 / 5 (2026-11-08; jobs 8475965-8475968)
Heads from the retrain runs, seed 0, no training; every clean accuracy = recorded (DCBM 0.6949 / 0.6935, LF 0.7527 / 0.7533, PCBM 0.7165 / 0.7211,
SALF 0.7478 / 0.7471). PCBM pruned heads act on the August `model_mmL` concept layer (the retrain's), deployed = `model_mmL_seed0` (same 4589 concepts).
Deployed reference recomputed per k (`results/imagenet/<fam>/explanation_detail_deployed_top<k>.json`); at k = 5 it equals the stored
concept_topk_stability json in every sev-3 mean (max per-cell diff one image of ~35k, 2.9e-5, in a sev-1/5 cell for DCBM / LF / PCBM; SALF exact).
F does not depend on k. Population = the head's own clean-correct test images.

| k | model | K | F dep. | F d_k | F rand | L_E dep. | L_E d_k | L_E rand | overlap d_k (share / renorm / J restr.) | overlap rand |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | DCBM | 1600 | 41.0 | 39.7 | 40.9 | 45.8 | 44.0 | 45.4 | 92.6 / 95.3 / 94.4 | 75.0 |
| 1 | LF-CBM | 4000 | 34.2 | 32.8 | 34.5 | 38.9 | 38.3 | 39.3 | 79.9 / 95.3 / 90.1 | 82.1 |
| 1 | PCBM | 4000 | 36.4 | 35.4 | 36.7 | 40.0 | 39.8 | 40.2 | 68.7 / 92.7 / 82.5 | 80.9 |
| 1 | SALF-CBM | 3600 | 32.3 | 31.1 | 32.7 | 36.9 | 36.0 | 36.7 | 72.2 / 93.8 / 86.5 | 69.9 |
| 3 | DCBM | 1600 | 41.0 | 39.7 | 40.9 | 49.1 | 46.8 | 49.4 | 89.3 / 93.8 / 88.2 | 74.5 |
| 3 | LF-CBM | 4000 | 34.2 | 32.8 | 34.5 | 43.6 | 42.7 | 43.8 | 81.1 / 95.0 / 84.9 | 82.3 |
| 3 | PCBM | 4000 | 36.4 | 35.4 | 36.7 | 44.0 | 43.8 | 44.4 | 72.5 / 90.8 / 75.7 | 80.6 |
| 3 | SALF-CBM | 3600 | 32.3 | 31.1 | 32.7 | 40.9 | 40.2 | 41.6 | 72.8 / 94.3 / 79.4 | 71.0 |
| 5 | DCBM | 1600 | 41.0 | 39.7 | 40.9 | 50.5 | 48.0 | 51.0 | 86.4 / 92.4 / 83.6 | 73.3 |
| 5 | LF-CBM | 4000 | 34.2 | 32.8 | 34.5 | 45.0 | 44.1 | 45.6 | 81.2 / 94.3 / 82.3 | 82.5 |
| 5 | PCBM | 4000 | 36.4 | 35.4 | 36.7 | 44.4 | 44.1 | 45.0 | 73.0 / 89.8 / 72.8 | 80.0 |
| 5 | SALF-CBM | 3600 | 32.3 | 31.1 | 32.7 | 42.7 | 42.0 | 43.4 | 72.7 / 93.8 / 75.4 | 71.0 |

- d_k lowers F by 1.0-1.4 pp and L_E by 0.2-2.5 pp against deployed at every k, for all four; random is within -0.1 to +0.4 pp of deployed on F
  and on L_E within -0.4 to +0.7. The ImageNet effect is an order of magnitude smaller than CUB, as is the accuracy gain (13-24 % removed).
- Overlap is high (69-93 % of the deployed top-k shown as-is, 90-95 % renormalized): ImageNet pruning keeps most of the explanation.
  PCBM / LF-CBM random overlap exceeds d_k as-is (the d_k cut removes concepts the deployed head uses; the random cut removes them uniformly).

J3b follow-up (2026-11-08 / 8477991): chosen ImageNet size = argmax of corrupted accuracy, K* DCBM 1200, LF-CBM 3600 (PCBM 4000 / SALF-CBM 3600
unchanged, rows above). Clean = recorded (DCBM 0.6929 / rand 0.6933, LF 0.7520 / 0.7514). `aggregate_e22.py --imagenet-k argmax`. Columns as above.

| k | model | K | F dep. | F d_k | F rand | L_E dep. | L_E d_k | L_E rand | overlap d_k (share / renorm / J restr.) | overlap rand |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | DCBM | 1200 | 41.0 | 39.4 | 42.4 | 45.8 | 42.5 | 46.4 | 76.8 / 92.7 / 87.2 | 55.1 |
| 1 | LF-CBM | 3600 | 34.2 | 32.6 | 34.6 | 38.9 | 37.9 | 39.5 | 70.5 / 94.3 / 86.2 | 73.0 |
| 3 | DCBM | 1200 | 41.0 | 39.4 | 42.4 | 49.1 | 45.7 | 50.3 | 70.6 / 92.1 / 74.9 | 55.6 |
| 3 | LF-CBM | 3600 | 34.2 | 32.6 | 34.6 | 43.6 | 42.8 | 43.8 | 72.2 / 94.4 / 78.9 | 73.8 |
| 5 | DCBM | 1200 | 41.0 | 39.4 | 42.4 | 50.5 | 46.6 | 52.1 | 67.2 / 90.7 / 69.1 | 54.8 |
| 5 | LF-CBM | 3600 | 34.2 | 32.6 | 34.6 | 45.0 | 44.2 | 46.0 | 72.6 / 93.6 / 75.4 | 73.7 |

- At K* the d_k gain over deployed is slightly larger than at 1600 / 4000 (DCBM F -1.6, L_E -3.3 to -3.9; LF F -1.6, L_E -0.8 to -1.0), random is at or
  above deployed on both (DCBM +1.4 F, +0.6 to +1.6 L_E), and the clean overlap as-is drops (DCBM 67-77 %, LF 71-73 %; renormalized 91-94 %).

### E22 J5. ImageNet at K_min = smallest plateau size, top-1 / 3 / 5 (2026-11-10; jobs 8509372-8509375, `run_explanation_pruned.py` v2b)
Same protocol as J3b (stored heads, seed 0, one random draw, no training, sev-3 mean over the ten corruptions, %); deployed reference files reused.
K_min DCBM 800, LF-CBM 1600, PCBM 3200, SALF-CBM 2048; every clean accuracy = recorded (DCBM 0.6869 / rand 0.6825, LF 0.7417 / 0.7446,
PCBM 0.7135 / 0.7176, SALF 0.7428 / 0.7440). n_pop d_k / rand: DCBM 34347 / 34127, LF 37086 / 37228, PCBM 35675 / 35881, SALF 37139 / 37201.
`aggregate_e22.py --imagenet-k argmax kmin`, re-run identical. Overlap = clean overlap with the deployed top-k.

| k | model | K | F dep. | F d_k | F rand | L_E dep. | L_E d_k | L_E rand | overlap d_k (share / renorm / J restr.) | overlap rand |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | DCBM | 800 | 41.0 | 39.2 | 43.3 | 45.8 | 41.9 | 46.0 | 53.7 / 91.4 / 76.4 | 36.7 |
| 1 | LF-CBM | 1600 | 34.2 | 32.8 | 35.8 | 38.9 | 39.7 | 39.5 | 23.6 / 89.9 / 59.9 | 34.8 |
| 1 | PCBM | 3200 | 36.4 | 35.6 | 37.2 | 40.0 | 40.2 | 40.2 | 45.5 / 90.4 / 70.0 | 64.2 |
| 1 | SALF-CBM | 2048 | 32.3 | 31.0 | 33.3 | 36.9 | 35.8 | 36.6 | 38.8 / 91.7 / 71.2 | 40.9 |
| 3 | DCBM | 800 | 41.0 | 39.2 | 43.3 | 49.1 | 45.4 | 51.8 | 48.8 / 92.7 / 60.6 | 37.7 |
| 3 | LF-CBM | 1600 | 34.2 | 32.8 | 35.8 | 43.6 | 45.2 | 47.3 | 27.8 / 94.8 / 49.4 | 34.8 |
| 3 | PCBM | 3200 | 36.4 | 35.6 | 37.2 | 44.0 | 44.3 | 45.1 | 50.6 / 90.3 / 60.3 | 63.9 |
| 3 | SALF-CBM | 2048 | 32.3 | 31.0 | 33.3 | 40.9 | 41.4 | 43.0 | 41.5 / 94.4 / 59.0 | 41.6 |
| 5 | DCBM | 800 | 41.0 | 39.2 | 43.3 | 50.5 | 46.3 | 53.2 | 46.2 / 91.2 / 54.7 | 37.2 |
| 5 | LF-CBM | 1600 | 34.2 | 32.8 | 35.8 | 45.0 | 46.7 | 49.1 | 29.3 / 94.3 / 44.8 | 34.4 |
| 5 | PCBM | 3200 | 36.4 | 35.6 | 37.2 | 44.4 | 45.1 | 46.0 | 51.2 / 88.3 / 55.3 | 63.4 |
| 5 | SALF-CBM | 2048 | 32.3 | 31.0 | 33.3 | 42.7 | 43.1 | 45.2 | 42.6 / 94.3 / 55.2 | 41.9 |

## Logit-matched head (label-free compression of the deployed head), CUB DCBM (2026-11-18/19)

`run_logit_matched.py`, `aggregate_logit_matched.py` (cpu_il; the train/eval cells completed, the first aggregate call died on a key name, fixed 2026-11-19). Results `results/cub/dcbm/logitfit/`.
Protocol: deployed bank sliced to the kept set, softmax over the K kept concepts, scaler re-fit on the clean fit split (A) or the deployed scaler restricted to the kept columns (B); head = ridge least squares to the deployed model's logits on the clean fit split, no labels; lam picked by val logit MSE (lam = 0 chosen everywhere). Gate at K = 1024: prediction agreement 1.0000 with the deployed head, max |Δlogit| 4.4e-5. Zero-out = deployed head and scaler, pruned standardized inputs set to 0 (E18 definition; values identical to E18).

| K | logit-matched A d_k | A random (3 draws) | zero-out d_k | retrain d_k (3 seeds) | deployed | A d_k − deployed, sev 3 [95 % CI] |
|---|---|---|---|---|---|---|
| 128 | 74.61 / 36.06 | 74.67 ± 0.35 / 33.58 ± 0.37 | 33.50 / 18.06 | 72.89 / 44.26 | 75.75 / 35.10 | +0.96 [+0.74, +1.18] |
| 256 | 75.51 / 36.32 | 75.60 ± 0.06 / 34.87 ± 0.24 | 53.47 / 29.49 | 75.28 / 44.10 | 75.75 / 35.10 | +1.22 [+1.06, +1.37] |
| 512 | 75.77 / 35.74 | 75.75 ± 0.04 / 35.04 ± 0.03 | 67.73 / 40.22 | 75.63 / 42.40 | 75.75 / 35.10 | +0.64 [+0.55, +0.72] |
| 768 | 75.73 / 35.46 | 75.73 ± 0.05 / 35.10 ± 0.04 | 73.84 / 40.06 | 75.64 / 39.54 | 75.75 / 35.10 | +0.36 [+0.30, +0.43] |

Variant B = A to 0.05 pp at every K. Clean / sev-3 top-1 %.

Reading (rules of the spec): gate passes. Rule 4, partial. The logit-matched d_k head keeps the deployed clean accuracy (cost ≤ 1.1 pp) and gains +1.0 / +1.2 pp corrupted at K = 128 / 256, an order of magnitude below the retrain's +9.2. A head that reproduces the deployed function on the stable concepts reconstructs the removed fragile contributions from the kept ones and inherits their fragility. Zero-out, which drops those contributions instead, gains +5.0 pp corrupted at K = 768 (−1.9 clean) and +5.1 at K = 512 (−8.0 clean), +8.4 over random removal at 768, with no fit at all. The +9 pp of the retrain therefore needs both: the fragile concepts removed and a head fitted to labels on what remains. ImageNet (`imagenet_dk_zero_out/zero_out.csv`): in-place removal gives DCBM at most +0.7 pp corrupted (K = 1946, −0.2 clean) and hurts LF-CBM / PCBM at every K.
