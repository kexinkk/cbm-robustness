#!/usr/bin/env python
"""J6 (2026-11-10): SL-CBM concept scale vs the learned gain of the outer layer norm. Main env, CPU, seconds.

c = LN(sum_p alpha_p LN(S_p)) (eq:setup:slcbm). In the fork (models/spss_cbm.py) the outer LN is
classifier = Sequential(nn.LayerNorm(112), NECLinear), so gamma = state dict "classifier.0.weight"
(beta = "classifier.0.bias"); the inner LN(S_p) is "simpool.norm_patches". The head input slcbm_h of
extract_features.py is m.classifier[0](slcbm_c), checked here by re-applying the read gamma / beta to slcbm_c.
Spearman over the 112 concepts of |gamma_k| vs sigma_k (std_test, dkn_stats.npz), d_k (mean dk_test over the
(10, 5) grid, dk_grids.npz) and dkn (dkn_stats.npz). Checkpoint = experiments/cub_slcbm/seed2_paper (deployed).
Output: results/dkn/slcbm_ln_gain_check.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from datasets.paths import DATA_DIR  # noqa: E402

CKPT = REPO / "experiments" / "cub_slcbm" / "seed2_paper" / "trainable_weights.pt"
RES = HERE / "results" / "cub" / "slcbm"


def main():
    sd = torch.load(CKPT, map_location="cpu")
    g, bta = sd["classifier.0.weight"].double(), sd["classifier.0.bias"].double()
    te = torch.load(DATA_DIR / "slcbm_feats" / "cub" / "clean_test.pt", weights_only=False)
    c, h = te["slcbm_c"].double(), te["slcbm_h"].double()
    h_re = torch.nn.functional.layer_norm(c, (c.shape[1],), g, bta, eps=1e-5)
    s = np.load(RES / "dkn_stats.npz")
    z = np.load(RES / "dk_grids.npz")
    ag = g.abs().numpy()
    sig, dk, dkn = s["std_test"], z["dk_test"].mean(axis=(1, 2)), s["dkn"]
    u = ((c - c.mean(1, keepdim=True)) / (c.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()).std(0).numpy()
    rho = lambda a, b: float(spearmanr(a, b)[0])
    out = {
        "checkpoint": str(CKPT.relative_to(REPO)),
        "param_read": "classifier.0.weight (gamma, [112]); classifier.0.bias = beta",
        "is_outer_ln": "yes: classifier = Sequential(nn.LayerNorm(112), NECLinear) in third_party/sl-cbm models/spss_cbm.py; "
                       "slcbm_h = classifier[0](slcbm_c) is the head input; inner LN(S_p) = simpool.norm_patches",
        "elementwise_affine": True,
        "check_h_reconstruction_max_abs_diff": float((h_re - h).abs().max()),
        "n_concepts": int(len(ag)),
        "rho_absgamma_sigma_std_test": rho(ag, sig),
        "rho_absgamma_dk": rho(ag, dk),
        "rho_absgamma_dkn": rho(ag, dkn),
        "absgamma_min": float(ag.min()), "absgamma_median": float(np.median(ag)), "absgamma_max": float(ag.max()),
        "absgamma_max_over_min": float(ag.max() / ag.min()),
        "n_gamma_negative": int((g < 0).sum()),
        "extra_std_test_of_pre_gain_normalized_c": {"min": float(u.min()), "median": float(np.median(u)),
                                                     "max": float(u.max()), "rho_with_sigma": rho(u, sig)},
        "extra_std_test_of_pre_LN_c": {"rho_with_sigma": rho(c.std(0).numpy(), sig)},
    }
    p = HERE / "results" / "dkn" / "slcbm_ln_gain_check.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
