# Ch 6 loss tables (2026-11-08; D1-D3 2026-11-09)

Written by `ch6_loss_tables.py` (formulas in its docstring). Severity value = mean over the ten corruptions. Sources: `<ds>/<fam>/localization.json` keys in the headers; $F$ from `pred` / `y` of `<ds>/<fam>/maps/clean.pt` and `maps/<cell>.pt` (share of clean-correct images whose prediction turns wrong, on the localization images). $L_G = 1-(m^{co}-m_0)/(m^{cl}-m_0)$, "--" where the clean margin $m^{cl}-m_0 \le 0.01$ (or the input does not exist). $\Delta m = m^{cl} - m^{co}$ in metric points. $R = 1 -$ AD (reliance). Anchored part sAUC (D2): the clean value is selected on the clean map (the anchor part is chosen there), so it is optimistic for clean and unbiased for the corrupted-vs-clean comparison; floor 0.5 by construction.

## cub · `tab:rq3:loss` · severity 3

| model | map | top-1 clean `clean.acc` | $F$ `maps/{clean,<cell>}.pt: pred,y` | object sAUC clean `clean.sauc_obj_class` | $\Delta$ sAUC `clean - per_severity_mean.3` | $L_G$(sAUC) $m_0{=}0.5$ | anchored part sAUC clean `anchored_part_sauc.clean.sauc_part_anchored` | $\Delta$ anchored `clean - anchored_part_sauc.per_severity_mean.3` | $L_G$(anchored) $m_0{=}0.5$ | pairs `anchored_part_sauc.clean.n_pairs` | $R$ clean `1 - clean.AD` | $R$ sev 3 `1 - per_severity_mean.3.AD` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | LeGrad | 0.768 | 0.573 | 0.690 | 0.020 | 0.103 | 0.744 | 0.030 | 0.124 | 5000 | 0.592 | 0.369 |
| LF-CBM | LeGrad | 0.776 | 0.507 | 0.710 | 0.018 | 0.086 | 0.765 | 0.031 | 0.117 | 5000 | 0.649 | 0.521 |
| PCBM | LeGrad | 0.787 | 0.385 | 0.713 | 0.016 | 0.076 | 0.723 | 0.041 | 0.182 | 5000 | 0.669 | 0.547 |
| CFM | native | 0.781 | 0.357 | 0.712 | 0.026 | 0.124 | 0.778 | 0.104 | 0.375 | 5000 | 0.766 | 0.519 |
| SALF-CBM | native | 0.762 | 0.528 | 0.507 | -0.010 | -- | 0.644 | 0.030 | 0.207 | 5000 | 0.710 | 0.580 |
| SL-CBM | native | 0.619 | 0.452 | 0.369 | -0.008 | -- | 0.563 | 0.032 | 0.507 | 5000 | 0.626 | 0.466 |
| SALF-CBM LeGrad (App F) | LeGrad | 0.762 | 0.528 | 0.680 | 0.008 | 0.046 | 0.714 | 0.044 | 0.205 | 5000 | 0.713 | 0.568 |
| SL-CBM LeGrad (App F) | LeGrad | 0.619 | 0.452 | 0.687 | 0.008 | 0.045 | 0.744 | 0.039 | 0.158 | 5000 | 0.757 | 0.603 |
| random-direction LeGrad (App F) | LeGrad | -- | -- | 0.664 | 0.018 | 0.107 | 0.656 | 0.043 | 0.278 | 5000 | -- | -- |
| floor $m_0$ |  |  |  | 0.500 |  |  | 0.500 |  |  |  |  |  |

App F columns (cub, severity 3):

| model | top-1 sev 3 `per_severity_mean.3.acc` | object sAUC sev 3 `per_severity_mean.3.sauc_obj_class` | anchored sev 3 `anchored_part_sauc.per_severity_mean.3` | locality clean `clean.locality` | locality sev 3 `per_severity_mean.3.locality` | $\Delta$ locality `clean - sev` | $L_G$(loc) $m_0$=`baselines.prior_locality` | locality margin `clean.locality - m_0` | $\rho$ class map sev 3 `per_severity_mean.3.class_rho_vs_clean` | part sAUC clean `clean.sauc_part` | part sAUC sev 3 `per_severity_mean.3.sauc_part` | $L_G$(part sAUC) $m_0{=}0.5$ | on-object clean `evidence_2x2 clean_correct.clean.on_bird` | on-object sev 3 `clean_correct.sev3.on_bird` | on-object given wrong `clean_correct.sev3.on_bird_given_wrong` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | 0.356 | 0.670 | 0.714 | 0.163 | 0.157 | 0.006 | 0.126 | 0.050 | 0.593 | 0.705 | 0.692 | 0.063 | 0.686 | 0.621 | 0.592 |
| LF-CBM | 0.413 | 0.692 | 0.734 | 0.194 | 0.183 | 0.011 | 0.138 | 0.081 | 0.616 | 0.745 | 0.725 | 0.082 | 0.755 | 0.700 | 0.657 |
| PCBM | 0.511 | 0.697 | 0.682 | 0.171 | 0.157 | 0.013 | 0.233 | 0.058 | 0.614 | 0.660 | 0.638 | 0.135 | 0.767 | 0.703 | 0.631 |
| CFM | 0.531 | 0.686 | 0.674 | 0.260 | 0.188 | 0.072 | 0.488 | 0.147 | 0.538 | 0.694 | 0.629 | 0.336 | 0.803 | 0.741 | 0.640 |
| SALF-CBM | 0.388 | 0.518 | 0.615 | 0.093 | 0.090 | 0.003 | -- | -0.020 | 0.629 | 0.619 | 0.601 | 0.157 | 0.218 | 0.208 | 0.192 |
| SL-CBM | 0.385 | 0.376 | 0.531 | 0.077 | 0.074 | 0.003 | -- | -0.036 | 0.470 | 0.423 | 0.429 | -- | 0.023 | 0.034 | 0.038 |
| SALF-CBM LeGrad (App F) | 0.388 | 0.671 | 0.670 | 0.156 | 0.144 | 0.012 | 0.271 | 0.043 | 0.545 | -- | -- | -- | -- | -- | -- |
| SL-CBM LeGrad (App F) | 0.385 | 0.679 | 0.705 | 0.178 | 0.167 | 0.011 | 0.167 | 0.065 | 0.515 | -- | -- | -- | -- | -- | -- |
| random-direction LeGrad (App F) | -- | 0.647 | 0.613 | 0.108 | 0.103 | 0.005 | -- | -0.005 | 0.475 | -- | -- | -- | -- | -- | -- |

## cub · `tab:rq3:loss` · severity 5

| model | map | top-1 clean `clean.acc` | $F$ `maps/{clean,<cell>}.pt: pred,y` | object sAUC clean `clean.sauc_obj_class` | $\Delta$ sAUC `clean - per_severity_mean.5` | $L_G$(sAUC) $m_0{=}0.5$ | anchored part sAUC clean `anchored_part_sauc.clean.sauc_part_anchored` | $\Delta$ anchored `clean - anchored_part_sauc.per_severity_mean.5` | $L_G$(anchored) $m_0{=}0.5$ | pairs `anchored_part_sauc.clean.n_pairs` | $R$ clean `1 - clean.AD` | $R$ sev 5 `1 - per_severity_mean.5.AD` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | LeGrad | 0.768 | 0.808 | 0.690 | 0.050 | 0.265 | 0.744 | 0.068 | 0.279 | 5000 | 0.592 | 0.307 |
| LF-CBM | LeGrad | 0.776 | 0.724 | 0.710 | 0.046 | 0.219 | 0.765 | 0.064 | 0.244 | 5000 | 0.649 | 0.447 |
| PCBM | LeGrad | 0.787 | 0.642 | 0.713 | 0.048 | 0.224 | 0.723 | 0.079 | 0.355 | 5000 | 0.669 | 0.503 |
| CFM | native | 0.781 | 0.712 | 0.712 | 0.098 | 0.463 | 0.778 | 0.203 | 0.729 | 5000 | 0.766 | 0.550 |
| SALF-CBM | native | 0.762 | 0.759 | 0.507 | -0.016 | -- | 0.644 | 0.055 | 0.380 | 5000 | 0.710 | 0.503 |
| SL-CBM | native | 0.619 | 0.689 | 0.369 | -0.031 | -- | 0.563 | 0.049 | 0.770 | 5000 | 0.626 | 0.427 |
| SALF-CBM LeGrad (App F) | LeGrad | 0.762 | 0.759 | 0.680 | 0.032 | 0.181 | 0.714 | 0.074 | 0.346 | 5000 | 0.713 | 0.491 |
| SL-CBM LeGrad (App F) | LeGrad | 0.619 | 0.689 | 0.687 | 0.035 | 0.186 | 0.744 | 0.076 | 0.312 | 5000 | 0.757 | 0.552 |
| random-direction LeGrad (App F) | LeGrad | -- | -- | 0.664 | 0.039 | 0.237 | 0.656 | 0.067 | 0.427 | 5000 | -- | -- |
| floor $m_0$ |  |  |  | 0.500 |  |  | 0.500 |  |  |  |  |  |

App F columns (cub, severity 5):

| model | top-1 sev 5 `per_severity_mean.5.acc` | object sAUC sev 5 `per_severity_mean.5.sauc_obj_class` | anchored sev 5 `anchored_part_sauc.per_severity_mean.5` | locality clean `clean.locality` | locality sev 5 `per_severity_mean.5.locality` | $\Delta$ locality `clean - sev` | $L_G$(loc) $m_0$=`baselines.prior_locality` | locality margin `clean.locality - m_0` | $\rho$ class map sev 5 `per_severity_mean.5.class_rho_vs_clean` | part sAUC clean `clean.sauc_part` | part sAUC sev 5 `per_severity_mean.5.sauc_part` | $L_G$(part sAUC) $m_0{=}0.5$ | on-object clean `evidence_2x2 clean_correct.clean.on_bird` | on-object sev 5 `clean_correct.sev5.on_bird` | on-object given wrong `clean_correct.sev5.on_bird_given_wrong` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | 0.167 | 0.639 | 0.676 | 0.163 | 0.145 | 0.018 | 0.365 | 0.050 | 0.438 | 0.705 | 0.672 | 0.162 | 0.686 | 0.521 | 0.497 |
| LF-CBM | 0.237 | 0.664 | 0.700 | 0.194 | 0.171 | 0.023 | 0.286 | 0.081 | 0.474 | 0.745 | 0.701 | 0.179 | 0.755 | 0.603 | 0.557 |
| PCBM | 0.303 | 0.665 | 0.644 | 0.171 | 0.142 | 0.029 | 0.496 | 0.058 | 0.463 | 0.660 | 0.614 | 0.284 | 0.767 | 0.585 | 0.511 |
| CFM | 0.241 | 0.614 | 0.575 | 0.260 | 0.109 | 0.151 | 1.024 | 0.147 | 0.302 | 0.694 | 0.564 | 0.669 | 0.803 | 0.549 | 0.479 |
| SALF-CBM | 0.204 | 0.523 | 0.590 | 0.093 | 0.086 | 0.006 | -- | -0.020 | 0.490 | 0.619 | 0.579 | 0.335 | 0.218 | 0.196 | 0.184 |
| SL-CBM | 0.221 | 0.400 | 0.515 | 0.077 | 0.073 | 0.004 | -- | -0.036 | 0.311 | 0.423 | 0.440 | -- | 0.023 | 0.044 | 0.050 |
| SALF-CBM LeGrad (App F) | 0.204 | 0.647 | 0.640 | 0.156 | 0.136 | 0.020 | 0.475 | 0.043 | 0.404 | -- | -- | -- | -- | -- | -- |
| SL-CBM LeGrad (App F) | 0.221 | 0.652 | 0.668 | 0.178 | 0.151 | 0.028 | 0.424 | 0.065 | 0.370 | -- | -- | -- | -- | -- | -- |
| random-direction LeGrad (App F) | -- | 0.625 | 0.589 | 0.108 | 0.102 | 0.006 | -- | -0.005 | 0.332 | -- | -- | -- | -- | -- | -- |

## cub · `tab:app:rq3:split` · severity 3

Means over the group's cells (content-preserving 5, pixel-removing 4; random_pixel_dropout is in neither list of the spec and is shown alone). Sources: `cells.<cell>` of localization.json, `anchored_part_sauc.cells.<cell>`, per-cell $F$.

| model | group | $F$ | $\Delta$ sAUC | $L_G$(sAUC) | $\Delta$ loc | $L_G$(loc) | $\Delta$ anchored | $L_G$(anchored) |
|---|---|---|---|---|---|---|---|---|
| DCBM | content-preserving | 0.591 | 0.019 | 0.101 | 0.003 | 0.060 | 0.021 | 0.087 |
| DCBM | pixel-removing | 0.540 | 0.020 | 0.104 | 0.011 | 0.225 | 0.040 | 0.165 |
| DCBM | random-pixel-dropout | 0.616 | 0.021 | 0.111 | 0.003 | 0.059 | 0.035 | 0.143 |
| LF-CBM | content-preserving | 0.500 | 0.018 | 0.085 | 0.010 | 0.122 | 0.030 | 0.113 |
| LF-CBM | pixel-removing | 0.492 | 0.018 | 0.085 | 0.013 | 0.160 | 0.030 | 0.115 |
| LF-CBM | random-pixel-dropout | 0.603 | 0.021 | 0.099 | 0.010 | 0.129 | 0.039 | 0.146 |
| PCBM | content-preserving | 0.453 | 0.016 | 0.077 | 0.012 | 0.210 | 0.039 | 0.177 |
| PCBM | pixel-removing | 0.278 | 0.016 | 0.073 | 0.014 | 0.236 | 0.037 | 0.168 |
| PCBM | random-pixel-dropout | 0.478 | 0.017 | 0.080 | 0.019 | 0.332 | 0.059 | 0.266 |
| CFM | content-preserving | 0.420 | 0.033 | 0.154 | 0.079 | 0.534 | 0.119 | 0.426 |
| CFM | pixel-removing | 0.246 | 0.017 | 0.081 | 0.056 | 0.377 | 0.076 | 0.273 |
| CFM | random-pixel-dropout | 0.490 | 0.032 | 0.150 | 0.103 | 0.698 | 0.147 | 0.529 |
| SALF-CBM | content-preserving | 0.522 | -0.010 | -- | 0.004 | -- | 0.040 | 0.276 |
| SALF-CBM | pixel-removing | 0.499 | -0.010 | -- | 0.001 | -- | 0.017 | 0.117 |
| SALF-CBM | random-pixel-dropout | 0.677 | -0.013 | -- | 0.002 | -- | 0.031 | 0.217 |
| SL-CBM | content-preserving | 0.443 | -0.010 | -- | 0.002 | -- | 0.032 | 0.511 |
| SL-CBM | pixel-removing | 0.433 | -0.005 | -- | 0.003 | -- | 0.028 | 0.443 |
| SL-CBM | random-pixel-dropout | 0.577 | -0.007 | -- | 0.005 | -- | 0.047 | 0.739 |
| SALF-CBM LeGrad (App F) | content-preserving | 0.522 | 0.011 | 0.060 | 0.013 | 0.310 | 0.050 | 0.234 |
| SALF-CBM LeGrad (App F) | pixel-removing | 0.498 | 0.005 | 0.025 | 0.009 | 0.218 | 0.032 | 0.150 |
| SALF-CBM LeGrad (App F) | random-pixel-dropout | 0.677 | 0.011 | 0.063 | 0.012 | 0.289 | 0.059 | 0.278 |
| SL-CBM LeGrad (App F) | content-preserving | 0.443 | 0.010 | 0.052 | 0.010 | 0.147 | 0.036 | 0.146 |
| SL-CBM LeGrad (App F) | pixel-removing | 0.433 | 0.007 | 0.035 | 0.012 | 0.191 | 0.040 | 0.164 |
| SL-CBM LeGrad (App F) | random-pixel-dropout | 0.577 | 0.009 | 0.049 | 0.011 | 0.171 | 0.047 | 0.193 |

## cub · `tab:app:rq3:split` · severity 5

Means over the group's cells (content-preserving 5, pixel-removing 4; random_pixel_dropout is in neither list of the spec and is shown alone). Sources: `cells.<cell>` of localization.json, `anchored_part_sauc.cells.<cell>`, per-cell $F$.

| model | group | $F$ | $\Delta$ sAUC | $L_G$(sAUC) | $\Delta$ loc | $L_G$(loc) | $\Delta$ anchored | $L_G$(anchored) |
|---|---|---|---|---|---|---|---|---|
| DCBM | content-preserving | 0.838 | 0.051 | 0.267 | 0.014 | 0.287 | 0.055 | 0.224 |
| DCBM | pixel-removing | 0.767 | 0.051 | 0.271 | 0.026 | 0.516 | 0.088 | 0.362 |
| DCBM | random-pixel-dropout | 0.826 | 0.044 | 0.234 | 0.008 | 0.154 | 0.053 | 0.219 |
| LF-CBM | content-preserving | 0.761 | 0.045 | 0.215 | 0.022 | 0.274 | 0.061 | 0.230 |
| LF-CBM | pixel-removing | 0.672 | 0.049 | 0.235 | 0.027 | 0.327 | 0.072 | 0.272 |
| LF-CBM | random-pixel-dropout | 0.747 | 0.037 | 0.178 | 0.014 | 0.176 | 0.052 | 0.195 |
| PCBM | content-preserving | 0.733 | 0.048 | 0.224 | 0.028 | 0.480 | 0.076 | 0.341 |
| PCBM | pixel-removing | 0.516 | 0.049 | 0.232 | 0.030 | 0.518 | 0.083 | 0.371 |
| PCBM | random-pixel-dropout | 0.686 | 0.040 | 0.188 | 0.028 | 0.491 | 0.080 | 0.361 |
| CFM | content-preserving | 0.738 | 0.096 | 0.453 | 0.145 | 0.985 | 0.199 | 0.716 |
| CFM | pixel-removing | 0.647 | 0.102 | 0.480 | 0.154 | 1.047 | 0.203 | 0.730 |
| CFM | random-pixel-dropout | 0.848 | 0.095 | 0.449 | 0.165 | 1.124 | 0.220 | 0.791 |
| SALF-CBM | content-preserving | 0.784 | -0.015 | -- | 0.009 | -- | 0.068 | 0.468 |
| SALF-CBM | pixel-removing | 0.715 | -0.017 | -- | 0.003 | -- | 0.040 | 0.273 |
| SALF-CBM | random-pixel-dropout | 0.807 | -0.015 | -- | 0.008 | -- | 0.053 | 0.370 |
| SL-CBM | content-preserving | 0.688 | -0.036 | -- | 0.003 | -- | 0.049 | 0.764 |
| SL-CBM | pixel-removing | 0.687 | -0.028 | -- | 0.004 | -- | 0.047 | 0.734 |
| SL-CBM | random-pixel-dropout | 0.698 | -0.022 | -- | 0.005 | -- | 0.060 | 0.941 |
| SALF-CBM LeGrad (App F) | content-preserving | 0.784 | 0.031 | 0.174 | 0.020 | 0.470 | 0.075 | 0.349 |
| SALF-CBM LeGrad (App F) | pixel-removing | 0.715 | 0.035 | 0.193 | 0.022 | 0.516 | 0.072 | 0.339 |
| SALF-CBM LeGrad (App F) | random-pixel-dropout | 0.807 | 0.030 | 0.164 | 0.015 | 0.336 | 0.077 | 0.360 |
| SL-CBM LeGrad (App F) | content-preserving | 0.688 | 0.036 | 0.193 | 0.028 | 0.423 | 0.072 | 0.297 |
| SL-CBM LeGrad (App F) | pixel-removing | 0.687 | 0.035 | 0.187 | 0.029 | 0.439 | 0.082 | 0.335 |
| SL-CBM LeGrad (App F) | random-pixel-dropout | 0.698 | 0.027 | 0.143 | 0.024 | 0.374 | 0.073 | 0.299 |

## imagenet · `tab:rq3:loss` · severity 3

| model | map | top-1 clean `clean.acc` | $F$ `maps/{clean,<cell>}.pt: pred,y` | object sAUC clean `clean.sauc_obj_class` | $\Delta$ sAUC `clean - per_severity_mean.3` | $L_G$(sAUC) $m_0{=}0.5$ | anchored part sAUC clean (PartImageNet) `anchored_part_sauc.clean.sauc_part_anchored` | $\Delta$ anchored `clean - anchored_part_sauc.per_severity_mean.3` | $L_G$(anchored) $m_0{=}0.5$ | pairs `anchored_part_sauc.clean.n_pairs` | $R$ clean `1 - clean.AD` | $R$ sev 3 `1 - per_severity_mean.3.AD` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | LeGrad | 0.689 | 0.379 | 0.619 | 0.016 | 0.135 | 0.713 | 0.031 | 0.147 | 17365 | 0.702 | 0.483 |
| LF-CBM | LeGrad | 0.744 | 0.326 | 0.624 | 0.013 | 0.106 | 0.712 | 0.026 | 0.122 | 17365 | 0.766 | 0.561 |
| PCBM | LeGrad | 0.715 | 0.343 | 0.623 | 0.014 | 0.112 | 0.711 | 0.027 | 0.128 | 17365 | 0.750 | 0.555 |
| CFM | native | 0.779 | 0.330 | 0.632 | 0.024 | 0.181 | 0.714 | 0.033 | 0.153 | 17365 | 0.850 | 0.679 |
| SALF-CBM | native | 0.743 | 0.309 | 0.588 | 0.012 | 0.137 | 0.623 | 0.025 | 0.207 | 17365 | 0.860 | 0.716 |
| floor $m_0$ |  |  |  | 0.500 |  |  | 0.500 |  |  |  |  |  |

App F columns (imagenet, severity 3):

| model | top-1 sev 3 `per_severity_mean.3.acc` | object sAUC sev 3 `per_severity_mean.3.sauc_obj_class` | anchored sev 3 `anchored_part_sauc.per_severity_mean.3` | locality clean `clean.locality` (PartImageNet) | locality sev 3 `per_severity_mean.3.locality` | $\Delta$ locality `clean - sev` | $L_G$(loc) $m_0$=`baselines.prior_locality` | locality margin `clean.locality - m_0` | $\rho$ class map sev 3 `per_severity_mean.3.class_rho_vs_clean` |
|---|---|---|---|---|---|---|---|---|---|
| DCBM | 0.461 | 0.603 | 0.682 | 0.214 | 0.196 | 0.017 | 0.225 | 0.077 | 0.541 |
| LF-CBM | 0.533 | 0.611 | 0.687 | 0.224 | 0.206 | 0.018 | 0.204 | 0.088 | 0.566 |
| PCBM | 0.507 | 0.609 | 0.684 | 0.227 | 0.209 | 0.018 | 0.199 | 0.091 | 0.563 |
| CFM | 0.552 | 0.608 | 0.682 | 0.299 | 0.274 | 0.026 | 0.158 | 0.163 | 0.641 |
| SALF-CBM | 0.546 | 0.576 | 0.598 | 0.176 | 0.166 | 0.010 | 0.246 | 0.040 | 0.602 |

## imagenet · `tab:rq3:loss` · severity 5

| model | map | top-1 clean `clean.acc` | $F$ `maps/{clean,<cell>}.pt: pred,y` | object sAUC clean `clean.sauc_obj_class` | $\Delta$ sAUC `clean - per_severity_mean.5` | $L_G$(sAUC) $m_0{=}0.5$ | anchored part sAUC clean (PartImageNet) `anchored_part_sauc.clean.sauc_part_anchored` | $\Delta$ anchored `clean - anchored_part_sauc.per_severity_mean.5` | $L_G$(anchored) $m_0{=}0.5$ | pairs `anchored_part_sauc.clean.n_pairs` | $R$ clean `1 - clean.AD` | $R$ sev 5 `1 - per_severity_mean.5.AD` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | LeGrad | 0.689 | 0.639 | 0.619 | 0.034 | 0.289 | 0.713 | 0.065 | 0.305 | 17365 | 0.702 | 0.440 |
| LF-CBM | LeGrad | 0.744 | 0.563 | 0.624 | 0.030 | 0.238 | 0.712 | 0.057 | 0.266 | 17365 | 0.766 | 0.517 |
| PCBM | LeGrad | 0.715 | 0.575 | 0.623 | 0.030 | 0.245 | 0.711 | 0.058 | 0.276 | 17365 | 0.750 | 0.514 |
| CFM | native | 0.779 | 0.669 | 0.632 | 0.060 | 0.455 | 0.714 | 0.100 | 0.466 | 17365 | 0.850 | 0.663 |
| SALF-CBM | native | 0.743 | 0.544 | 0.588 | 0.024 | 0.267 | 0.623 | 0.042 | 0.343 | 17365 | 0.860 | 0.654 |
| floor $m_0$ |  |  |  | 0.500 |  |  | 0.500 |  |  |  |  |  |

App F columns (imagenet, severity 5):

| model | top-1 sev 5 `per_severity_mean.5.acc` | object sAUC sev 5 `per_severity_mean.5.sauc_obj_class` | anchored sev 5 `anchored_part_sauc.per_severity_mean.5` | locality clean `clean.locality` (PartImageNet) | locality sev 5 `per_severity_mean.5.locality` | $\Delta$ locality `clean - sev` | $L_G$(loc) $m_0$=`baselines.prior_locality` | locality margin `clean.locality - m_0` | $\rho$ class map sev 5 `per_severity_mean.5.class_rho_vs_clean` |
|---|---|---|---|---|---|---|---|---|---|
| DCBM | 0.271 | 0.584 | 0.648 | 0.214 | 0.175 | 0.039 | 0.500 | 0.077 | 0.394 |
| LF-CBM | 0.351 | 0.595 | 0.656 | 0.224 | 0.184 | 0.040 | 0.451 | 0.088 | 0.425 |
| PCBM | 0.333 | 0.593 | 0.653 | 0.227 | 0.187 | 0.040 | 0.436 | 0.091 | 0.423 |
| CFM | 0.276 | 0.572 | 0.615 | 0.299 | 0.212 | 0.087 | 0.536 | 0.163 | 0.400 |
| SALF-CBM | 0.363 | 0.565 | 0.581 | 0.176 | 0.159 | 0.017 | 0.433 | 0.040 | 0.462 |

## imagenet · `tab:app:rq3:split` · severity 3

Means over the group's cells (content-preserving 5, pixel-removing 4; random_pixel_dropout is in neither list of the spec and is shown alone). Sources: `cells.<cell>` of localization.json, `anchored_part_sauc.cells.<cell>`, per-cell $F$.

| model | group | $F$ | $\Delta$ sAUC | $L_G$(sAUC) | $\Delta$ loc | $L_G$(loc) | $\Delta$ anchored | $L_G$(anchored) |
|---|---|---|---|---|---|---|---|---|
| DCBM | content-preserving | 0.467 | 0.018 | 0.150 | 0.015 | 0.197 | 0.027 | 0.127 |
| DCBM | pixel-removing | 0.238 | 0.014 | 0.118 | 0.018 | 0.237 | 0.035 | 0.163 |
| DCBM | random-pixel-dropout | 0.499 | 0.015 | 0.131 | 0.025 | 0.321 | 0.040 | 0.186 |
| LF-CBM | content-preserving | 0.389 | 0.016 | 0.127 | 0.016 | 0.181 | 0.024 | 0.114 |
| LF-CBM | pixel-removing | 0.214 | 0.010 | 0.083 | 0.018 | 0.206 | 0.026 | 0.120 |
| LF-CBM | random-pixel-dropout | 0.453 | 0.012 | 0.096 | 0.028 | 0.313 | 0.035 | 0.165 |
| PCBM | content-preserving | 0.414 | 0.016 | 0.133 | 0.016 | 0.175 | 0.026 | 0.123 |
| PCBM | pixel-removing | 0.221 | 0.011 | 0.088 | 0.018 | 0.201 | 0.026 | 0.125 |
| PCBM | random-pixel-dropout | 0.476 | 0.013 | 0.102 | 0.028 | 0.305 | 0.036 | 0.170 |
| CFM | content-preserving | 0.413 | 0.025 | 0.193 | 0.024 | 0.148 | 0.037 | 0.174 |
| CFM | pixel-removing | 0.210 | 0.022 | 0.166 | 0.027 | 0.163 | 0.024 | 0.112 |
| CFM | random-pixel-dropout | 0.395 | 0.024 | 0.184 | 0.030 | 0.184 | 0.045 | 0.211 |
| SALF-CBM | content-preserving | 0.378 | 0.016 | 0.187 | 0.010 | 0.243 | 0.029 | 0.234 |
| SALF-CBM | pixel-removing | 0.190 | 0.007 | 0.083 | 0.009 | 0.234 | 0.019 | 0.157 |
| SALF-CBM | random-pixel-dropout | 0.436 | 0.009 | 0.104 | 0.012 | 0.305 | 0.033 | 0.268 |

## imagenet · `tab:app:rq3:split` · severity 5

Means over the group's cells (content-preserving 5, pixel-removing 4; random_pixel_dropout is in neither list of the spec and is shown alone). Sources: `cells.<cell>` of localization.json, `anchored_part_sauc.cells.<cell>`, per-cell $F$.

| model | group | $F$ | $\Delta$ sAUC | $L_G$(sAUC) | $\Delta$ loc | $L_G$(loc) | $\Delta$ anchored | $L_G$(anchored) |
|---|---|---|---|---|---|---|---|---|
| DCBM | content-preserving | 0.766 | 0.038 | 0.321 | 0.038 | 0.493 | 0.059 | 0.275 |
| DCBM | pixel-removing | 0.471 | 0.031 | 0.261 | 0.040 | 0.510 | 0.075 | 0.351 |
| DCBM | random-pixel-dropout | 0.679 | 0.029 | 0.240 | 0.038 | 0.494 | 0.056 | 0.264 |
| LF-CBM | content-preserving | 0.690 | 0.033 | 0.263 | 0.039 | 0.446 | 0.053 | 0.251 |
| LF-CBM | pixel-removing | 0.388 | 0.028 | 0.222 | 0.040 | 0.455 | 0.062 | 0.291 |
| LF-CBM | random-pixel-dropout | 0.630 | 0.022 | 0.175 | 0.041 | 0.462 | 0.051 | 0.242 |
| PCBM | content-preserving | 0.705 | 0.033 | 0.271 | 0.039 | 0.432 | 0.056 | 0.264 |
| PCBM | pixel-removing | 0.398 | 0.028 | 0.228 | 0.040 | 0.436 | 0.063 | 0.299 |
| PCBM | random-pixel-dropout | 0.636 | 0.022 | 0.182 | 0.041 | 0.453 | 0.052 | 0.245 |
| CFM | content-preserving | 0.724 | 0.056 | 0.424 | 0.075 | 0.458 | 0.095 | 0.443 |
| CFM | pixel-removing | 0.580 | 0.066 | 0.503 | 0.107 | 0.656 | 0.108 | 0.504 |
| CFM | random-pixel-dropout | 0.752 | 0.056 | 0.423 | 0.072 | 0.442 | 0.092 | 0.429 |
| SALF-CBM | content-preserving | 0.674 | 0.031 | 0.350 | 0.018 | 0.448 | 0.048 | 0.387 |
| SALF-CBM | pixel-removing | 0.367 | 0.015 | 0.167 | 0.016 | 0.397 | 0.034 | 0.273 |
| SALF-CBM | random-pixel-dropout | 0.606 | 0.022 | 0.252 | 0.020 | 0.504 | 0.050 | 0.404 |

## derm7pt · `tab:rq3:skin` · severity 3

Object sAUC of the class map against the SAM2 pseudo-lesion mask (post-mask `localization.json`, 310 of 395 images with a kept mask); $R$ and $F$ over all 395.

| model | $R$ clean `1 - clean.AD` | $R$ sev 3 `1 - per_severity_mean.3.AD` | object sAUC clean `clean.sauc_obj_class` | object sAUC sev 3 `per_severity_mean.3.sauc_obj_class` | (extra) top-1 clean `clean.acc` | $F$ sev 3 | margin vs floor | $L_G$ $m_0$=`baselines.prior_sauc_obj` |
|---|---|---|---|---|---|---|---|---|
| DCBM | 0.797 | 0.821 | 0.490 | 0.506 | 0.785 | 0.115 | -0.097 | -- |
| LF-CBM | 0.801 | 0.851 | 0.506 | 0.518 | 0.752 | 0.194 | -0.082 | -- |
| PCBM | 0.901 | 0.920 | 0.473 | 0.473 | 0.785 | 0.070 | -0.115 | -- |
| CFM | 0.719 | 0.674 | 0.467 | 0.471 | 0.757 | 0.329 | -0.121 | -- |
| SALF-CBM | 0.833 | 0.903 | 0.480 | 0.503 | 0.739 | 0.130 | -0.107 | -- |
| SL-CBM | 0.886 | 0.856 | 0.439 | 0.461 | 0.765 | 0.189 | -0.149 | -- |
| floor: prior map `baselines.prior_sauc_obj` |  |  | 0.588 |  |  |  |  |  |

## derm7pt · `tab:rq3:skin` · severity 5

Object sAUC of the class map against the SAM2 pseudo-lesion mask (post-mask `localization.json`, 310 of 395 images with a kept mask); $R$ and $F$ over all 395.

| model | $R$ clean `1 - clean.AD` | $R$ sev 5 `1 - per_severity_mean.5.AD` | object sAUC clean `clean.sauc_obj_class` | object sAUC sev 5 `per_severity_mean.5.sauc_obj_class` | (extra) top-1 clean `clean.acc` | $F$ sev 5 | margin vs floor | $L_G$ $m_0$=`baselines.prior_sauc_obj` |
|---|---|---|---|---|---|---|---|---|
| DCBM | 0.797 | 0.869 | 0.490 | 0.508 | 0.785 | 0.116 | -0.097 | -- |
| LF-CBM | 0.801 | 0.905 | 0.506 | 0.522 | 0.752 | 0.196 | -0.082 | -- |
| PCBM | 0.901 | 0.942 | 0.473 | 0.466 | 0.785 | 0.075 | -0.115 | -- |
| CFM | 0.719 | 0.695 | 0.467 | 0.488 | 0.757 | 0.438 | -0.121 | -- |
| SALF-CBM | 0.833 | 0.939 | 0.480 | 0.509 | 0.739 | 0.139 | -0.107 | -- |
| SL-CBM | 0.886 | 0.828 | 0.439 | 0.476 | 0.765 | 0.231 | -0.149 | -- |
| floor: prior map `baselines.prior_sauc_obj` |  |  | 0.588 |  |  |  |  |  |

## cub · `tab:rq3:dirb` · severity 3

From `direction_b_summary.json` `<fam>.per_severity.s3`.

| model (sev 3) | top-1 `per_severity.s3.acc_B` | retained share `share_retained` | object sAUC retained `B_retained.sauc` | object sAUC new `B_new.sauc` | object sAUC direction A, same images `A_all.sauc` | retention AUROC (pooled) `auroc_clean_sauc_retention` |
|---|---|---|---|---|---|---|
| DCBM | 0.356 | 0.143 | 0.695 | 0.597 | 0.701 | 0.470 |
| LF-CBM | 0.413 | 0.318 | 0.695 | 0.670 | 0.681 | 0.544 |
| PCBM | 0.511 | 0.454 | 0.624 | 0.593 | 0.612 | 0.526 |
| CFM | 0.531 | 0.238 | 0.632 | 0.552 | 0.574 | 0.552 |
| SALF-CBM | 0.388 | 0.307 | 0.521 | 0.495 | 0.509 | 0.534 |
| SL-CBM | 0.385 | 0.554 | 0.426 | 0.495 | 0.450 | 0.399 |

## cub · `tab:rq3:dirb` · severity 5

From `direction_b_summary.json` `<fam>.per_severity.s5`.

| model (sev 5) | top-1 `per_severity.s5.acc_B` | retained share `share_retained` | object sAUC retained `B_retained.sauc` | object sAUC new `B_new.sauc` | object sAUC direction A, same images `A_all.sauc` | retention AUROC (pooled) `auroc_clean_sauc_retention` |
|---|---|---|---|---|---|---|
| DCBM | 0.167 | 0.050 | 0.668 | 0.563 | 0.675 | 0.431 |
| LF-CBM | 0.237 | 0.189 | 0.684 | 0.648 | 0.661 | 0.537 |
| PCBM | 0.303 | 0.291 | 0.614 | 0.575 | 0.593 | 0.518 |
| CFM | 0.241 | 0.081 | 0.618 | 0.526 | 0.533 | 0.542 |
| SALF-CBM | 0.204 | 0.166 | 0.527 | 0.496 | 0.508 | 0.534 |
| SL-CBM | 0.221 | 0.390 | 0.424 | 0.494 | 0.457 | 0.405 |

## cub · `tab:app:rq3:randomref` · severity 3

Grounding loss against the corrupted random-direction LeGrad reference (Package E): $L_G^{\mathrm{rand}} = 1 - (m^{co}_{model} - m^{co}_{rand}) / (m^{cl}_{model} - m^{cl}_{rand})$, "--" where the clean margin over the random reference is $\le 0.01$. Object = class-map object sAUC (random: a sixth random direction), part = anchored part sAUC. Source `random_reference`.

| model | map | $F$ sev 3 | object clean | object margin vs random | $L_G$ object vs 0.5 | $L_G$ object vs random | part clean | part margin vs random | $L_G$ part vs 0.5 | $L_G$ part vs random |
|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | LeGrad | 0.573 | 0.690 | 0.026 | 0.103 | 0.079 | 0.744 | 0.088 | 0.124 | -0.151 |
| LF-CBM | LeGrad | 0.507 | 0.710 | 0.046 | 0.086 | 0.013 | 0.765 | 0.109 | 0.117 | -0.114 |
| PCBM | LeGrad | 0.385 | 0.713 | 0.049 | 0.076 | -0.030 | 0.723 | 0.067 | 0.182 | -0.042 |
| CFM | native | 0.357 | 0.712 | 0.048 | 0.124 | 0.183 | 0.778 | 0.122 | 0.375 | 0.498 |
| SALF-CBM | native | 0.528 | 0.507 | -0.157 | -- | -- | 0.644 | -0.012 | 0.207 | -- |
| SL-CBM | native | 0.452 | 0.369 | -0.296 | -- | -- | 0.563 | -0.093 | 0.507 | -- |
| SALF-CBM LeGrad (App F) | LeGrad | 0.528 | 0.680 | 0.015 | 0.046 | -0.602 | 0.714 | 0.058 | 0.205 | 0.007 |
| SL-CBM LeGrad (App F) | LeGrad | 0.452 | 0.687 | 0.023 | 0.045 | -0.401 | 0.744 | 0.088 | 0.158 | -0.055 |
| random-direction LeGrad (reference) | LeGrad | -- | 0.664 |  | 0.107 | m_co 0.647 | 0.656 |  | 0.278 | m_co 0.613 |

## cub · `tab:app:rq3:randomref` · severity 5

Grounding loss against the corrupted random-direction LeGrad reference (Package E): $L_G^{\mathrm{rand}} = 1 - (m^{co}_{model} - m^{co}_{rand}) / (m^{cl}_{model} - m^{cl}_{rand})$, "--" where the clean margin over the random reference is $\le 0.01$. Object = class-map object sAUC (random: a sixth random direction), part = anchored part sAUC. Source `random_reference`.

| model | map | $F$ sev 5 | object clean | object margin vs random | $L_G$ object vs 0.5 | $L_G$ object vs random | part clean | part margin vs random | $L_G$ part vs 0.5 | $L_G$ part vs random |
|---|---|---|---|---|---|---|---|---|---|---|
| DCBM | LeGrad | 0.808 | 0.690 | 0.026 | 0.265 | 0.447 | 0.744 | 0.088 | 0.279 | 0.015 |
| LF-CBM | LeGrad | 0.724 | 0.710 | 0.046 | 0.219 | 0.156 | 0.765 | 0.109 | 0.244 | -0.020 |
| PCBM | LeGrad | 0.642 | 0.713 | 0.049 | 0.224 | 0.179 | 0.723 | 0.067 | 0.355 | 0.186 |
| CFM | native | 0.712 | 0.712 | 0.048 | 0.463 | 1.233 | 0.778 | 0.122 | 0.729 | 1.115 |
| SALF-CBM | native | 0.759 | 0.507 | -0.157 | -- | -- | 0.644 | -0.012 | 0.380 | -- |
| SL-CBM | native | 0.689 | 0.369 | -0.296 | -- | -- | 0.563 | -0.093 | 0.770 | -- |
| SALF-CBM LeGrad (App F) | LeGrad | 0.759 | 0.680 | 0.015 | 0.181 | -0.416 | 0.714 | 0.058 | 0.346 | 0.127 |
| SL-CBM LeGrad (App F) | LeGrad | 0.689 | 0.687 | 0.023 | 0.186 | -0.182 | 0.744 | 0.088 | 0.312 | 0.108 |
| random-direction LeGrad (reference) | LeGrad | -- | 0.664 |  | 0.237 | m_co 0.625 | 0.656 |  | 0.427 | m_co 0.589 |

## Missing inputs

- partimagenet/salfcbm_legrad/localization.json absent: no LeGrad-on-SALF-CBM marker on ImageNet
