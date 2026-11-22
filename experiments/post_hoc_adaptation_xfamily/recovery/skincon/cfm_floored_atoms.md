# CFM skincon: floored atoms and ReStd

Model `experiments/cfm_baseline/skincon/cfm/model_seed2`, K = 8192, n_test = 646, git 2469200-dirty.

- F: `experiments/cfm_baseline/skincon/cfm/model_seed2/proj_std.pt (art['proj_std'], [8192])`, rule proj_std == float32(1e-6) (sigma = std_train + 1e-6, run_cfm_heads.py l.128, so std_train = 0); |F| = 0, |L| = 8192, min sigma on L = 0.00035.
- Package C excluded: clean test 7 (of which F 0); sev-3 mean n_live 8144.0; C3 union 288 (of which F 0).
- Share of F entries > 0: clean test n/a, sev-3 cells n/a.

## Gates

- G_auc (|dev| <= 0.001, sev-3 mean over ten cells and clean, vs recovery/<ds>/cfm.json): {'b_sev3_auc': [0.753102, 0.7531], 'a_sev3_auc': [0.728604, 0.7286], 'b_clean_auc': [0.8276704545454545, 0.8277], 'a_clean_auc': [0.8265530303030304, 0.8266], 'max_abs_dev_per_cell_auc_vs_stored(4dp)': {'b0': 6.5e-05, 'restd': 4.9e-05}}
- G_auc_pass: True
- G_shift (rel dev <= 1e-3 vs recovery/<ds>/cfm_translation.json per_severity.sev3): {'deployed_all': [0.53758, 0.53758], 'restd_all': [0.490869, 0.490868]}
- G_shift_pass: True
- restd_from_batch_stats_max_abs_act_dev: 0.0

## Variants, set S = F

| variant | clean AUROC | sev-1 AUROC | sev-3 AUROC | sev-5 AUROC | sev-3 bal_acc | 50-cell AUROC |
|---|---|---|---|---|---|---|
| (a) deployed | 0.8266 | 0.7978 | 0.7286 | 0.6573 | 0.5664 | 0.7279 |
| (b) ReStd, all atoms | 0.8277 | 0.8073 | 0.7531 | 0.6828 | 0.5844 | 0.7492 |
| (c) ReStd on L, S keeps deployed mu/sigma | 0.8277 | 0.8073 | 0.7531 | 0.6828 | 0.5844 | 0.7492 |
| (d) ReStd on S, L keeps deployed mu/sigma | 0.8266 | 0.7978 | 0.7286 | 0.6573 | 0.5664 | 0.7279 |
| (e) deployed, S zeroed after standardization | 0.8266 | 0.7978 | 0.7286 | 0.6573 | 0.5664 | 0.7279 |
| (f) ReStd, S zeroed after standardization | 0.8277 | 0.8073 | 0.7531 | 0.6828 | 0.5844 | 0.7492 |

## Variants, set S = C3

| variant | clean AUROC | sev-1 AUROC | sev-3 AUROC | sev-5 AUROC | sev-3 bal_acc | 50-cell AUROC |
|---|---|---|---|---|---|---|
| (a) deployed | 0.8266 | 0.7978 | 0.7286 | 0.6573 | 0.5664 | 0.7279 |
| (b) ReStd, all atoms | 0.8277 | 0.8073 | 0.7531 | 0.6828 | 0.5844 | 0.7492 |
| (c) ReStd on L, S keeps deployed mu/sigma | 0.8278 | 0.8060 | 0.7521 | 0.6814 | 0.5860 | 0.7479 |
| (d) ReStd on S, L keeps deployed mu/sigma | 0.8260 | 0.7990 | 0.7298 | 0.6584 | 0.5667 | 0.7292 |
| (e) deployed, S zeroed after standardization | 0.8264 | 0.7984 | 0.7296 | 0.6585 | 0.5627 | 0.7289 |
| (f) ReStd, S zeroed after standardization | 0.8280 | 0.8067 | 0.7537 | 0.6823 | 0.5821 | 0.7492 |

## Standardized per-image shift (mean over atoms of E|c~co - c~cl|)

| atoms | n | sev-1 deployed | sev-1 ReStd | sev-3 deployed | sev-3 ReStd | sev-5 deployed | sev-5 ReStd |
|---|---|---|---|---|---|---|---|
| all | 8192 | 0.382 | 0.378 | 0.538 | 0.491 | 0.700 | 0.565 |
| L | 8192 | 0.382 | 0.378 | 0.538 | 0.491 | 0.700 | 0.565 |
| F | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| C3 | 288 | 0.172 | 0.177 | 0.223 | 0.215 | 0.390 | 0.241 |
| not_C3 | 7904 | 0.390 | 0.385 | 0.549 | 0.501 | 0.711 | 0.576 |

## Reading (F, sev-3 AUROC)

gain (b)-(a) = 0.0245; share kept by (c) = 1.0; share given by (d) = 0.0.
Rule 2 (trivially): F is empty, (c) = (b).
