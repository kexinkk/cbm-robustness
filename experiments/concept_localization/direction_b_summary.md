# E11 direction B: the corrupted top-5 (CUB, sev 3 / 5)

B = per condition the top-5 by contribution to the predicted class; retained = also in the clean top-5 (direction A); new = not. sAUC = object shuffled AUC (E14), pIoU = precision-IoU, loc = per-concept part locality (best part IoU). AUROC = clean object sAUC of each clean top-5 concept predicting that it is retained (pooled; within-image in brackets). J = Jaccard(clean A top-5, corrupted B top-5) on the 1,000 images; J 4.3 = Ch 4.3 contribution Jaccard (full test, clean-correct, true class). Means over the 10 corruptions.

| model | sev | acc | retained | J | J 4.3 | sAUC ret / new | A same-cond all / dropped | pIoU ret / new | loc ret / new | AUROC (within) |
|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | 3 | 0.356 | 0.143 | 0.097 | 0.186 | 0.695 / 0.597 | 0.701 / 0.702 | 0.360 / 0.273 | 0.216 / 0.144 | 0.470 (0.464) |
| DCBM | 5 | 0.167 | 0.050 | 0.032 | 0.096 | 0.668 / 0.563 | 0.675 / 0.675 | 0.364 / 0.254 | 0.212 / 0.124 | 0.431 (0.416) |
| LF-CBM | 3 | 0.413 | 0.318 | 0.238 | 0.443 | 0.695 / 0.670 | 0.681 / 0.674 | 0.347 / 0.319 | 0.245 / 0.211 | 0.544 (0.558) |
| LF-CBM | 5 | 0.237 | 0.189 | 0.134 | 0.354 | 0.684 / 0.648 | 0.661 / 0.657 | 0.347 / 0.306 | 0.240 / 0.193 | 0.537 (0.543) |
| PCBM | 3 | 0.511 | 0.454 | 0.339 | 0.452 | 0.624 / 0.593 | 0.612 / 0.603 | 0.294 / 0.269 | 0.191 / 0.154 | 0.526 (0.541) |
| PCBM | 5 | 0.303 | 0.291 | 0.204 | 0.350 | 0.614 / 0.575 | 0.593 / 0.585 | 0.293 / 0.256 | 0.186 / 0.137 | 0.518 (0.535) |
| CFM | 3 | 0.531 | 0.238 | 0.165 | 0.217 | 0.632 / 0.552 | 0.574 / 0.559 | 0.712 / 0.508 | 0.373 / 0.249 | 0.552 (0.570) |
| CFM | 5 | 0.241 | 0.081 | 0.053 | 0.102 | 0.618 / 0.526 | 0.533 / 0.526 | 0.642 / 0.420 | 0.327 / 0.197 | 0.542 (0.555) |
| SALF-CBM | 3 | 0.388 | 0.307 | 0.237 | 0.495 | 0.521 / 0.495 | 0.509 / 0.504 | 0.222 / 0.210 | 0.104 / 0.095 | 0.534 (0.532) |
| SALF-CBM | 5 | 0.204 | 0.166 | 0.120 | 0.396 | 0.527 / 0.496 | 0.508 / 0.505 | 0.229 / 0.210 | 0.107 / 0.094 | 0.534 (0.534) |
| SL-CBM | 3 | 0.385 | 0.554 | 0.444 | 0.617 | 0.426 / 0.495 | 0.450 / 0.480 | 0.207 / 0.203 | 0.076 / 0.084 | 0.399 (0.407) |
| SL-CBM | 5 | 0.221 | 0.390 | 0.297 | 0.478 | 0.424 / 0.494 | 0.457 / 0.479 | 0.210 / 0.208 | 0.076 / 0.084 | 0.405 (0.409) |

Clean grounding of the clean top-5 split by fate (object sAUC, kept / dropped):

- DCBM: clean sAUC all 0.712; sev 3 kept 0.699 / dropped 0.714; sev 5 kept 0.671 / dropped 0.714
- LF-CBM: clean sAUC all 0.694; sev 3 kept 0.706 / dropped 0.689; sev 5 kept 0.706 / dropped 0.691
- PCBM: clean sAUC all 0.628; sev 3 kept 0.634 / dropped 0.623; sev 5 kept 0.634 / dropped 0.626
- CFM: clean sAUC all 0.612; sev 3 kept 0.635 / dropped 0.606; sev 5 kept 0.639 / dropped 0.611
- SALF-CBM: clean sAUC all 0.505; sev 3 kept 0.518 / dropped 0.500; sev 5 kept 0.519 / dropped 0.502
- SL-CBM: clean sAUC all 0.446; sev 3 kept 0.423 / dropped 0.476; sev 5 kept 0.416 / dropped 0.466
## Reading (2026-11-01)

Figure: `fig/direction_b_cardinal.pdf`. `compute_metrics_direction_b.py` rewrites this file, so re-add this section after a rerun.

- **Most of the corrupted explanation is new concepts.** The share of the corrupted top-5 (predicted class) that was also in the clean top-5 is 5 to 55 %. DCBM is lowest (14 % at sev 3, 5 % at sev 5) and SL-CBM highest (55 / 39 %); LF-CBM, PCBM, CFM and SALF-CBM fall between (24 to 45 % at sev 3). Retention halves or worse from sev 3 to sev 5 in every family.
- **Comparison with direction A.** Jaccard against the clean top-5 is below the Ch 4.3 true-class contribution Jaccard for every family and severity (DCBM 0.10 vs 0.19, SALF-CBM 0.24 vs 0.50 at sev 3). Direction A, which fixes the true class, understates explanation drift: the shown explanation changes more because the predicted class also changes.
- **Retained concepts are better grounded than new ones** where grounding exists at all. Object sAUC retained vs new at sev 3 is DCBM 0.70 / 0.60, CFM 0.63 / 0.55, LF-CBM 0.70 / 0.67 and PCBM 0.62 / 0.59, and part locality follows the same order. The new concepts that a corrupted prediction recruits are less localized on the bird. SALF-CBM is near chance for both (0.52 / 0.50). SL-CBM reverses (0.43 / 0.50): its clean concepts are anti-grounded (clean sAUC 0.45), so the retained ones are the worst grounded.
- **Clean grounding barely predicts retention.** AUROC of clean object sAUC → retained is 0.52 to 0.55 for LF-CBM, PCBM, CFM and SALF-CBM, and within-image concordance is the same, so this is not an image-level confound. It is below chance for DCBM (0.47 / 0.43) and SL-CBM (0.40 / 0.41), where better-grounded clean concepts are more likely to be dropped. A well-grounded clean explanation is not one that survives corruption.
