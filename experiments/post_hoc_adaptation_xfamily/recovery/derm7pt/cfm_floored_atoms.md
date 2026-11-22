# CFM derm7pt: floored atoms and ReStd

Model `experiments/cfm_baseline/derm7pt/cfm/model_seed0`, K = 8192, n_test = 395, git 2469200-dirty.

- F: `experiments/cfm_baseline/derm7pt/cfm/model_seed0/proj_std.pt (art['proj_std'], [8192])`, rule proj_std == float32(1e-6) (sigma = std_train + 1e-6, run_cfm_heads.py l.128, so std_train = 0); |F| = 217, |L| = 7975, min sigma on L = 1.78e-05.
- Package C excluded: clean test 366 (of which F 217); sev-3 mean n_live 7715.7; C3 union 1389 (of which F 217).
- Share of F entries > 0: clean test 0.0021, sev-3 cells 0.0215.

## Gates

- G_auc (|dev| <= 0.001, sev-3 mean over ten cells and clean, vs recovery/<ds>/cfm.json): {'b_sev3_auc': [0.720348, 0.7203], 'a_sev3_auc': [0.571469, 0.5715], 'b_clean_auc': [0.7896207988145755, 0.7896], 'a_clean_auc': [0.7631171280393345, 0.7631], 'max_abs_dev_per_cell_auc_vs_stored(4dp)': {'b0': 5e-05, 'restd': 4.9e-05}}
- G_auc_pass: True
- G_shift (rel dev <= 1e-3 vs recovery/<ds>/cfm_translation.json per_severity.sev3): {'deployed_all': [54.03287, 54.032871], 'restd_all': [0.491774, 0.491774]}
- G_shift_pass: True
- restd_from_batch_stats_max_abs_act_dev: 0.0

## Variants, set S = F

| variant | clean AUROC | sev-1 AUROC | sev-3 AUROC | sev-5 AUROC | sev-3 bal_acc | 50-cell AUROC |
|---|---|---|---|---|---|---|
| (a) deployed | 0.7631 | 0.6309 | 0.5715 | 0.5581 | 0.5340 | 0.5848 |
| (b) ReStd, all atoms | 0.7896 | 0.7471 | 0.7203 | 0.6717 | 0.5571 | 0.7151 |
| (c) ReStd on L, S keeps deployed mu/sigma | 0.7723 | 0.6391 | 0.5860 | 0.5490 | 0.5290 | 0.5890 |
| (d) ReStd on S, L keeps deployed mu/sigma | 0.7641 | 0.6907 | 0.6395 | 0.6384 | 0.5656 | 0.6578 |
| (e) deployed, S zeroed after standardization | 0.7641 | 0.6908 | 0.6395 | 0.6384 | 0.5656 | 0.6578 |
| (f) ReStd, S zeroed after standardization | 0.7896 | 0.7471 | 0.7203 | 0.6717 | 0.5571 | 0.7151 |

## Variants, set S = C3

| variant | clean AUROC | sev-1 AUROC | sev-3 AUROC | sev-5 AUROC | sev-3 bal_acc | 50-cell AUROC |
|---|---|---|---|---|---|---|
| (a) deployed | 0.7631 | 0.6309 | 0.5715 | 0.5581 | 0.5340 | 0.5848 |
| (b) ReStd, all atoms | 0.7896 | 0.7471 | 0.7203 | 0.6717 | 0.5571 | 0.7151 |
| (c) ReStd on L, S keeps deployed mu/sigma | 0.7595 | 0.6303 | 0.5636 | 0.5525 | 0.5266 | 0.5782 |
| (d) ReStd on S, L keeps deployed mu/sigma | 0.7944 | 0.7231 | 0.6912 | 0.6484 | 0.5697 | 0.6913 |
| (e) deployed, S zeroed after standardization | 0.7972 | 0.7243 | 0.6903 | 0.6495 | 0.5712 | 0.6916 |
| (f) ReStd, S zeroed after standardization | 0.7944 | 0.7505 | 0.7221 | 0.6744 | 0.5577 | 0.7172 |

## Standardized per-image shift (mean over atoms of E|c~co - c~cl|)

| atoms | n | sev-1 deployed | sev-1 ReStd | sev-3 deployed | sev-3 ReStd | sev-5 deployed | sev-5 ReStd |
|---|---|---|---|---|---|---|---|
| all | 8192 | 28.823 | 0.412 | 54.033 | 0.492 | 140.278 | 0.548 |
| L | 7975 | 0.594 | 0.421 | 0.793 | 0.502 | 1.111 | 0.559 |
| F | 217 | 1066.260 | 0.102 | 2010.644 | 0.127 | 5254.812 | 0.162 |
| C3 | 1389 | 167.080 | 0.194 | 314.872 | 0.224 | 822.095 | 0.251 |
| not_C3 | 6803 | 0.594 | 0.457 | 0.776 | 0.546 | 1.068 | 0.609 |

## Reading (F, sev-3 AUROC)

gain (b)-(a) = 0.1489; share kept by (c) = 0.0977; share given by (d) = 0.4567.
Rule 4: between, report both numbers, no reading.
