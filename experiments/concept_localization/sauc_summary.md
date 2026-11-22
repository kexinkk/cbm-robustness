# E14 shuffled AUC (sAUC) summary

Object sAUC: positives = the image's GT mask pixels (CUB bird mask, ImageNet boxes), negatives = as many locations drawn from the other images' masks (seed 0); per-image AUC of the map, mean over images. Part sAUC (CUB): part-labelled concepts of the clean top-5 (v1 mapping), positives = the concept's keypoint-Voronoi part region, negatives = the same part in other images. sev 3 / 5 = mean over the 10 corruptions; kept = (sev - 0.5) / (clean - 0.5), the share of the above-0.5 margin retained. ±: 1.96 sd / sqrt(n) over images.

## cub

| model | class sAUC | concept sAUC | part sAUC (pairs) | s3 class (kept) | s3 concept (kept) | s3 part (kept) | s5 class (kept) | s5 concept (kept) | s5 part (kept) |
|---|---|---|---|---|---|---|---|---|---|
| DCBM | 0.690 ± 0.007 | 0.712 ± 0.006 | 0.705 (340) | 0.670 (90%) | 0.701 (95%) | 0.692 (94%) | 0.639 (73%) | 0.675 (82%) | 0.672 (84%) |
| LF-CBM | 0.710 ± 0.006 | 0.694 ± 0.005 | 0.745 (2794) | 0.692 (91%) | 0.681 (93%) | 0.725 (92%) | 0.664 (78%) | 0.661 (83%) | 0.701 (82%) |
| PCBM | 0.713 ± 0.006 | 0.628 ± 0.005 | 0.660 (4403) | 0.697 (92%) | 0.612 (88%) | 0.638 (86%) | 0.665 (78%) | 0.593 (73%) | 0.614 (72%) |
| CFM | 0.712 ± 0.007 | 0.612 ± 0.006 | 0.694 (39) | 0.686 (88%) | 0.574 (66%) | 0.629 (66%) | 0.614 (54%) | 0.533 (29%) | 0.564 (33%) |
| SALF-CBM | 0.507 ± 0.009 | 0.505 ± 0.006 | 0.619 (2712) | 0.518 (237%) | 0.509 (168%) | 0.601 (84%) | 0.523 (311%) | 0.508 (152%) | 0.579 (66%) |
| SL-CBM | 0.369 ± 0.007 | 0.446 ± 0.005 | 0.423 (3896) | 0.376 (94%) | 0.450 (93%) | 0.429 (93%) | 0.400 (76%) | 0.457 (79%) | 0.440 (79%) |
| random-direction LeGrad | 0.664 ± 0.007 | 0.556 ± 0.003 | – (None) | 0.647 (89%) | 0.552 (93%) | – | 0.625 (76%) | 0.555 (98%) | – |
| bar: prior | 0.535 ± 0.008 | 0.535 | 0.547 (–) | – | – | – | – | – | – |
| bar: centre σ56 | 0.534 ± 0.008 | 0.534 | 0.546 (–) | – | – | – | – | – | – |
| bar: uniform | 0.500 ± 0.000 | 0.500 | 0.500 (–) | – | – | – | – | – | – |
| bar: part prior | – | – | 0.529 (4488) | – | – | – | – | – | – |

- ranking sauc_obj_concept vs concept_iou: Kendall τ = 0.87; sauc_obj_concept: DCBM > LF-CBM > PCBM > CFM > SALF-CBM > SL-CBM; concept_iou: DCBM > LF-CBM > CFM > PCBM > SALF-CBM > SL-CBM
- ranking sauc_obj_concept vs concept_prec_iou: Kendall τ = 0.60; sauc_obj_concept: DCBM > LF-CBM > PCBM > CFM > SALF-CBM > SL-CBM; concept_prec_iou: CFM > DCBM > LF-CBM > PCBM > SALF-CBM > SL-CBM
- ranking sauc_obj_class vs class_iou: Kendall τ = 0.73; sauc_obj_class: PCBM > CFM > LF-CBM > DCBM > SALF-CBM > SL-CBM; class_iou: CFM > PCBM > DCBM > LF-CBM > SALF-CBM > SL-CBM
- ranking sauc_obj_class vs class_prec_iou: Kendall τ = 0.87; sauc_obj_class: PCBM > CFM > LF-CBM > DCBM > SALF-CBM > SL-CBM; class_prec_iou: CFM > PCBM > LF-CBM > DCBM > SALF-CBM > SL-CBM
- ranking sauc_part vs locality: Kendall τ = 0.60; sauc_part: LF-CBM > DCBM > CFM > PCBM > SALF-CBM > SL-CBM; locality: CFM > LF-CBM > PCBM > DCBM > SALF-CBM > SL-CBM
- ranking sauc_obj_concept vs locality: Kendall τ = 0.33; sauc_obj_concept: DCBM > LF-CBM > PCBM > CFM > SALF-CBM > SL-CBM; locality: CFM > LF-CBM > PCBM > DCBM > SALF-CBM > SL-CBM

## imagenet

| model | class sAUC | concept sAUC | s3 class (kept) | s3 concept (kept) | s5 class (kept) | s5 concept (kept) |
|---|---|---|---|---|---|---|
| DCBM | 0.619 ± 0.008 | 0.591 ± 0.007 | 0.603 (86%) | 0.579 (87%) | 0.584 (71%) | 0.568 (75%) |
| LF-CBM | 0.624 ± 0.008 | 0.600 ± 0.007 | 0.611 (89%) | 0.589 (89%) | 0.595 (76%) | 0.576 (76%) |
| PCBM | 0.623 ± 0.008 | 0.600 ± 0.007 | 0.609 (89%) | 0.588 (88%) | 0.593 (76%) | 0.574 (74%) |
| CFM | 0.632 ± 0.009 | 0.586 ± 0.006 | 0.608 (82%) | 0.573 (85%) | 0.572 (54%) | 0.549 (57%) |
| SALF-CBM | 0.588 ± 0.008 | 0.550 ± 0.006 | 0.576 (86%) | 0.542 (84%) | 0.565 (73%) | 0.536 (72%) |
| bar: prior | 0.531 ± 0.008 | 0.531 | – | – | – | – |
| bar: centre σ56 | 0.531 ± 0.008 | 0.531 | – | – | – | – |
| bar: uniform | 0.500 ± 0.000 | 0.500 | – | – | – | – |

- ranking sauc_obj_concept vs concept_iou: Kendall τ = -0.40; sauc_obj_concept: LF-CBM > PCBM > DCBM > CFM > SALF-CBM; concept_iou: SALF-CBM > DCBM > PCBM > LF-CBM > CFM
- ranking sauc_obj_concept vs concept_prec_iou: Kendall τ = 0.40; sauc_obj_concept: LF-CBM > PCBM > DCBM > CFM > SALF-CBM; concept_prec_iou: CFM > LF-CBM > PCBM > DCBM > SALF-CBM
- ranking sauc_obj_class vs class_iou: Kendall τ = 0.20; sauc_obj_class: CFM > LF-CBM > PCBM > DCBM > SALF-CBM; class_iou: CFM > SALF-CBM > PCBM > LF-CBM > DCBM
- ranking sauc_obj_class vs class_prec_iou: Kendall τ = 0.60; sauc_obj_class: CFM > LF-CBM > PCBM > DCBM > SALF-CBM; class_prec_iou: CFM > DCBM > LF-CBM > PCBM > SALF-CBM
