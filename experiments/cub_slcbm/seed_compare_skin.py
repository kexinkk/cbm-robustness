#!/usr/bin/env python
"""Seed comparison for SL-CBM on SkinCon / Derm7pt (added 2026-10-07). Main env, CPU.
Clean-test AUROC (class 0 positive) + balanced accuracy of each seed's own logits on the shared
clean pixels (slcbm_feats/<ds>/seed<s>/clean_test.pt). Deployed = max clean test AUROC.

    python seed_compare_skin.py --dataset derm7pt  -> experiments/<ds>_slcbm/seed_comparison.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from datasets.paths import DATA_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=("skincon", "derm7pt"))
ap.add_argument("--concept-set", default="paired", choices=("paired", "all", "values", "llm", "llm_nolab"))   # all: ablation 2026-10-13
a = ap.parse_args()
ds = a.dataset
sfx = {"paired": "", "all": "_allconcepts", "values": "_valueconcepts",
           "llm": "_llmconcepts", "llm_nolab": "_llmconcepts_nolab"}[a.concept_set]  # LLM list (2026-10-24)
stem = ds + sfx
exp = HERE.parent / f"{ds}_slcbm{sfx}"
res = {}
for s in (0, 1, 2):
    d = torch.load(DATA_DIR / "slcbm_feats" / stem / f"seed{s}" / "clean_test.pt", weights_only=False)
    classes = sorted(set(d["classes"]))
    y = torch.tensor([classes.index(c) for c in d["classes"]])
    lg = d["logits"].float()
    res[s] = {"auroc": float(roc_auc_score((y == 0).numpy(), (lg[:, 0] - lg[:, 1]).numpy())),
              "bal_acc": float(balanced_accuracy_score(y.numpy(), lg.argmax(1).numpy())),
              "acc": float((lg.argmax(1) == y).float().mean()), "gate_cos_min": d["gate_cos_min"]}
best = max(res, key=lambda s: res[s]["auroc"])
out = {"dataset": ds, "concept_set": a.concept_set, "rule": "best seed by clean test AUROC", "deployed_seed": best, "seeds": res}
(exp / "seed_comparison.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
