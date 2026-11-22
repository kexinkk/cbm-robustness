# Grounding vs SAM2 pseudo-lesion mask (skin_lesion_grounding, 2026-10-30)

Class map (LeGrad / head-on-maps) vs the pseudo-lesion mask; sev 3 / 5 = mean over the 10 corruptions. Concept-map IoU = mean over the 5 concept maps. Bars = dataset prior (mean pseudo-lesion mask) and centred Gaussian (sigma 56 px), same metrics, no corruption. The reference is a pseudo-lesion mask, not ground truth.

## skincon: 372/646 kept (57.6%)

| model | cond | IoU | prec-IoU | Dice | top-20 % in | concept IoU |
|---|---|---|---|---|---|---|
| dcbm | clean | 0.229 | 0.413 | 0.352 | 0.414 | 0.279 |
| dcbm | sev 3 | 0.235 | 0.418 | 0.361 | 0.431 | 0.253 |
| dcbm | sev 5 | 0.233 | 0.416 | 0.359 | 0.428 | 0.238 |
| lfcbm | clean | 0.235 | 0.406 | 0.361 | 0.373 | 0.268 |
| lfcbm | sev 3 | 0.244 | 0.411 | 0.373 | 0.398 | 0.250 |
| lfcbm | sev 5 | 0.247 | 0.409 | 0.376 | 0.393 | 0.239 |
| pcbm | clean | 0.228 | 0.414 | 0.353 | 0.410 | 0.239 |
| pcbm | sev 3 | 0.231 | 0.417 | 0.358 | 0.426 | 0.229 |
| pcbm | sev 5 | 0.226 | 0.413 | 0.352 | 0.416 | 0.225 |
| cfm | clean | 0.276 | 0.419 | 0.392 | 0.440 | 0.167 |
| cfm | sev 3 | 0.264 | 0.410 | 0.383 | 0.400 | 0.076 |
| cfm | sev 5 | 0.267 | 0.410 | 0.385 | 0.398 | 0.048 |
| salfcbm | clean | 0.254 | 0.403 | 0.381 | 0.373 | 0.283 |
| salfcbm | sev 3 | 0.261 | 0.409 | 0.390 | 0.396 | 0.282 |
| salfcbm | sev 5 | 0.260 | 0.410 | 0.388 | 0.395 | 0.285 |
| slcbm | clean | 0.252 | 0.406 | 0.382 | 0.399 | 0.301 |
| slcbm | sev 3 | 0.251 | 0.406 | 0.381 | 0.390 | 0.300 |
| slcbm | sev 5 | 0.248 | 0.406 | 0.378 | 0.389 | 0.302 |
| bar: prior | – | 0.313 | 0.504 | 0.465 | 0.740 | – |
| bar: centre | – | 0.327 | 0.551 | 0.482 | 0.739 | – |

sAUC:
- dcbm: sauc_obj_class clean 0.486 / s3 0.495 / s5 0.496, sauc_obj_class_ci95 clean 0.015 / s3 0.014 / s5 0.013, sauc_obj_concept clean 0.576 / s3 0.556 / s5 0.548, sauc_obj_concept_ci95 clean 0.013 / s3 0.011 / s5 0.011
- lfcbm: sauc_obj_class clean 0.497 / s3 0.503 / s5 0.500, sauc_obj_class_ci95 clean 0.013 / s3 0.012 / s5 0.011, sauc_obj_concept clean 0.562 / s3 0.542 / s5 0.532, sauc_obj_concept_ci95 clean 0.011 / s3 0.009 / s5 0.008
- pcbm: sauc_obj_class clean 0.503 / s3 0.515 / s5 0.511, sauc_obj_class_ci95 clean 0.013 / s3 0.011 / s5 0.011, sauc_obj_concept clean 0.551 / s3 0.536 / s5 0.526, sauc_obj_concept_ci95 clean 0.009 / s3 0.008 / s5 0.007
- cfm: sauc_obj_class clean 0.510 / s3 0.504 / s5 0.497, sauc_obj_class_ci95 clean 0.020 / s3 0.019 / s5 0.018, sauc_obj_concept clean 0.505 / s3 0.508 / s5 0.501, sauc_obj_concept_ci95 clean 0.012 / s3 0.007 / s5 0.005
- salfcbm: sauc_obj_class clean 0.488 / s3 0.501 / s5 0.499, sauc_obj_class_ci95 clean 0.014 / s3 0.013 / s5 0.013, sauc_obj_concept clean 0.496 / s3 0.500 / s5 0.507, sauc_obj_concept_ci95 clean 0.010 / s3 0.010 / s5 0.010
- slcbm: sauc_obj_class clean 0.506 / s3 0.505 / s5 0.503, sauc_obj_class_ci95 clean 0.014 / s3 0.013 / s5 0.013, sauc_obj_concept clean 0.519 / s3 0.515 / s5 0.513, sauc_obj_concept_ci95 clean 0.006 / s3 0.006 / s5 0.006

## derm7pt: 310/395 kept (78.5%)

| model | cond | IoU | prec-IoU | Dice | top-20 % in | concept IoU |
|---|---|---|---|---|---|---|
| dcbm | clean | 0.197 | 0.307 | 0.315 | 0.311 | 0.238 |
| dcbm | sev 3 | 0.209 | 0.317 | 0.334 | 0.353 | 0.224 |
| dcbm | sev 5 | 0.210 | 0.316 | 0.335 | 0.359 | 0.218 |
| lfcbm | clean | 0.208 | 0.302 | 0.333 | 0.284 | 0.194 |
| lfcbm | sev 3 | 0.205 | 0.305 | 0.330 | 0.303 | 0.196 |
| lfcbm | sev 5 | 0.202 | 0.303 | 0.326 | 0.307 | 0.195 |
| pcbm | clean | 0.180 | 0.285 | 0.292 | 0.235 | 0.231 |
| pcbm | sev 3 | 0.181 | 0.286 | 0.295 | 0.231 | 0.225 |
| pcbm | sev 5 | 0.178 | 0.283 | 0.290 | 0.221 | 0.219 |
| cfm | clean | 0.189 | 0.256 | 0.284 | 0.278 | 0.160 |
| cfm | sev 3 | 0.204 | 0.283 | 0.312 | 0.275 | 0.054 |
| cfm | sev 5 | 0.218 | 0.309 | 0.334 | 0.321 | 0.038 |
| salfcbm | clean | 0.224 | 0.304 | 0.350 | 0.330 | 0.173 |
| salfcbm | sev 3 | 0.232 | 0.314 | 0.362 | 0.380 | 0.175 |
| salfcbm | sev 5 | 0.234 | 0.318 | 0.366 | 0.401 | 0.177 |
| slcbm | clean | 0.197 | 0.278 | 0.315 | 0.220 | 0.217 |
| slcbm | sev 3 | 0.208 | 0.288 | 0.331 | 0.257 | 0.215 |
| slcbm | sev 5 | 0.212 | 0.294 | 0.338 | 0.278 | 0.215 |
| bar: prior | – | 0.405 | 0.574 | 0.570 | 0.805 | – |
| bar: centre | – | 0.368 | 0.501 | 0.531 | 0.804 | – |

sAUC:
- dcbm: sauc_obj_class clean 0.490 / s3 0.506 / s5 0.508, sauc_obj_class_ci95 clean 0.011 / s3 0.010 / s5 0.009, sauc_obj_concept clean 0.551 / s3 0.541 / s5 0.541, sauc_obj_concept_ci95 clean 0.009 / s3 0.008 / s5 0.009
- lfcbm: sauc_obj_class clean 0.506 / s3 0.518 / s5 0.522, sauc_obj_class_ci95 clean 0.011 / s3 0.009 / s5 0.008, sauc_obj_concept clean 0.496 / s3 0.502 / s5 0.506, sauc_obj_concept_ci95 clean 0.006 / s3 0.005 / s5 0.005
- pcbm: sauc_obj_class clean 0.473 / s3 0.473 / s5 0.466, sauc_obj_class_ci95 clean 0.011 / s3 0.011 / s5 0.011, sauc_obj_concept clean 0.570 / s3 0.565 / s5 0.559, sauc_obj_concept_ci95 clean 0.008 / s3 0.008 / s5 0.007
- cfm: sauc_obj_class clean 0.467 / s3 0.471 / s5 0.488, sauc_obj_class_ci95 clean 0.018 / s3 0.017 / s5 0.017, sauc_obj_concept clean 0.505 / s3 0.502 / s5 0.496, sauc_obj_concept_ci95 clean 0.010 / s3 0.005 / s5 0.004
- salfcbm: sauc_obj_class clean 0.480 / s3 0.503 / s5 0.509, sauc_obj_class_ci95 clean 0.012 / s3 0.012 / s5 0.011, sauc_obj_concept clean 0.414 / s3 0.419 / s5 0.421, sauc_obj_concept_ci95 clean 0.009 / s3 0.009 / s5 0.009
- slcbm: sauc_obj_class clean 0.439 / s3 0.461 / s5 0.476, sauc_obj_class_ci95 clean 0.013 / s3 0.011 / s5 0.010, sauc_obj_concept clean 0.503 / s3 0.500 / s5 0.502, sauc_obj_concept_ci95 clean 0.004 / s3 0.003 / s5 0.003

## Reading

- **No family localizes the lesion beyond a centre prior.** On both datasets every model is below both bars (dataset-prior mask and centred Gaussian) on every overlap metric. Clean class-map IoU is 0.23 to 0.28 on SkinCon against bars of 0.31 / 0.33, and 0.18 to 0.22 on Derm7pt against 0.41 / 0.37. Top-20 % mass inside the pseudo-lesion mask is 0.22 to 0.44 against bars of about 0.74 / 0.80.
- **Shuffled AUC removes the centre bias and leaves chance.** Class-map sAUC is 0.47 to 0.52 for every family on SkinCon, and 0.44 to 0.52 on Derm7pt (CI ±0.01 to 0.02). Concept maps are slightly above chance for DCBM (0.55 to 0.58) and PCBM (0.55 to 0.57), at chance for LF-CBM, CFM and SL-CBM, and below chance for SALF-CBM on Derm7pt (0.41).
- **Corruption barely moves grounding.** The change from clean to sev 3 / 5 is ≤ 0.04 IoU for every class map, because the baseline is already at the prior level. The exception is CFM concept IoU, which collapses (SkinCon 0.17 to 0.08 / 0.05, Derm7pt 0.16 to 0.05 / 0.04). That is consistent with CFM concepts going dead under corruption, not with any localization shift.
- **Reference quality.** The pseudo-lesion mask is reliable on Derm7pt (dermoscopy, a single centred lesion). On SkinCon (clinical photos) many kept masks cover skin, face or clothing rather than a lesion (see `masks_summary.md`). Read SkinCon as a weak reference; the Derm7pt row is the one to cite.
- The pseudo-lesion mask is a SAM2 output, not a ground-truth lesion annotation. `grounding_table.py` rewrites this file, so re-add this Reading after a rerun.
