#!/usr/bin/env python
"""Step 0 (04_CFM_completion): why does clean-test ReStd lift Derm7pt CFM AUC?

Hypothesis: SAE dims (cfm_max, post-ReLU) that are (near-)inactive on the small
clean-train split get σ_train ≈ 0 → the scaler (x-μ)/(σ+1e-6) blows up any test
activation on them, and the head weight on a train-constant column is never
driven by the data (only by the L2 term from its random init) → large, seed-
dependent logit noise. ReStd re-estimates σ on the test cell, which removes it.

Per dataset × family (cfm, laion_lp) and per saved head seed, writes
<ds>/<fam>/scaler_diagnosis.json with:
  - active-count histogram over train (x > 0) and σ_train quantiles
  - dims with n_active_train < n ∈ {1,3,5,10}: their test activity, σ_test/σ_train,
    max |standardized| test value, |W| on them, share of |logit| they contribute
  - σ_test/σ_train quantiles over all dims

    python experiments/cfm_baseline/diagnose_scaler.py --dataset derm7pt
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

CORE = {"cfm": "cfm_fam", "laion_lp": "laion_fam"}
Q = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]


def qs(x: torch.Tensor) -> dict:
    x = x.float().flatten()
    if x.numel() == 0:
        return {}
    if x.numel() > 1_000_000:
        x = x[torch.randperm(x.numel())[:1_000_000]]
    return {f"q{int(q*100):02d}": float(torch.quantile(x, q)) for q in Q}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    ds = args.dataset
    for fam, mod in CORE.items():
        core = importlib.import_module("cbm.families").import_core(mod)
        _, Xtr, ytr, classes = core.load_emb_split(ds, "train")
        _, Xte, yte, _ = core.load_emb_split(ds, "test")
        C = len(classes)
        n_act_tr = (Xtr > 0).sum(0) if fam == "cfm" else torch.full((Xtr.shape[1],), len(Xtr))
        n_act_te = (Xte > 0).sum(0) if fam == "cfm" else torch.full((Xte.shape[1],), len(Xte))
        sd_tr, sd_te = Xtr.std(0), Xte.std(0)
        ratio = (sd_te + 1e-6) / (sd_tr + 1e-6)
        out = {"dataset": ds, "family": fam, "n_train": len(Xtr), "n_test": len(Xte), "D": Xtr.shape[1],
               "sigma_train": qs(sd_tr), "sigma_test_over_train": qs(ratio),
               "n_dims_active_train_eq0": int((n_act_tr == 0).sum()),
               "n_dims_active_test_eq0": int((n_act_te == 0).sum()),
               "n_dims_dead_train_live_test": int(((n_act_tr == 0) & (n_act_te > 0)).sum()),
               "rare": {}, "heads": {}}
        for n in (1, 3, 5, 10):
            m = n_act_tr < n
            out["rare"][f"lt{n}"] = {
                "n_dims": int(m.sum()),
                "frac_dims": float(m.float().mean()),
                "n_live_on_test": int((m & (n_act_te > 0)).sum()),
                "mean_test_images_active_per_dim": float(n_act_te[m].float().mean()) if m.any() else 0.0,
                "frac_test_images_with_any_active": float((Xte[:, m] > 0).any(1).float().mean()) if m.any() else 0.0,
                "sigma_test_over_train": qs(ratio[m]),
            }
        # saved heads (deployed scaler)
        hdir = HERE / ds / fam
        for md in sorted(hdir.glob("model_seed*")):
            a = core.load_artifacts(md)
            s = (Xte - a["proj_mean"]) / a["proj_std"]
            W = a["W_g"].float()
            contrib_all = (s.abs() @ W.abs().t()).mean()  # upper bound on |logit| mass
            h = {"W_abs_mean_all": float(W.abs().mean())}
            for n in (1, 3, 5, 10):
                m = n_act_tr < n
                if not m.any():
                    continue
                cm = (s[:, m].abs() @ W[:, m].abs().t()).mean()
                # logit change if those columns are removed (per-image max over classes)
                d = (s[:, m] @ W[:, m].t())
                h[f"lt{n}"] = {
                    "W_abs_mean": float(W[:, m].abs().mean()),
                    "max_abs_std_test_value": float(s[:, m].abs().max()),
                    "share_of_abs_logit_mass": float(cm / contrib_all),
                    "mean_abs_logit_delta": float(d.abs().mean()),
                    "max_abs_logit_delta": float(d.abs().max()),
                    "pred_flip_frac_if_dropped": float(((s @ W.t()).argmax(1) != (s @ W.t() - d).argmax(1)).float().mean()),
                }
            out["heads"][md.name] = h
        (hdir / "scaler_diagnosis.json").write_text(json.dumps(out, indent=2))
        print(json.dumps({k: out[k] for k in out if k != "heads"} | {"heads": out["heads"]}, indent=1)[:6000], flush=True)


if __name__ == "__main__":
    main()
