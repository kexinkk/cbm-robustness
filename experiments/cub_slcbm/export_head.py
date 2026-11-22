#!/usr/bin/env python
"""Export the deployed SL-CBM head into the family-core format (added 2026-10-04). Main env, CPU.
Folds a clean-train standardizer on h = LayerNorm(c) into the linear head:
W_g = W * sd, b_g = b + W mu; asserts the folded clean-test logits equal the model's own logits."""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from references.core import save_artifacts  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402

FEAT = DATA_DIR / "slcbm_feats" / "cub"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="default: config deployed_seed")
    ap.add_argument("--tag", default="_paper")
    ap.add_argument("--dataset", default="cub", choices=("cub", "skincon", "derm7pt"))   # skin: 2026-10-07
    ap.add_argument("--concept-set", default="paired", choices=("paired", "all", "values", "llm", "llm_nolab"))         # all: ablation 2026-10-13
    a = ap.parse_args()
    sfx = {"paired": "", "all": "_allconcepts", "values": "_valueconcepts",
           "llm": "_llmconcepts", "llm_nolab": "_llmconcepts_nolab"}[a.concept_set]  # LLM list (2026-10-24)
    exp = HERE if a.dataset == "cub" else HERE.parent / f"{a.dataset}_slcbm{sfx}"
    feat = DATA_DIR / "slcbm_feats" / (a.dataset + sfx)
    if a.seed is None:
        import yaml
        a.seed = yaml.safe_load((exp / "config.yaml").read_text())["deployed_seed"]
    sd_ = torch.load(exp / f"seed{a.seed}{a.tag}" / "trainable_weights.pt", map_location="cpu")
    W, b = sd_["classifier.1.weight"].float(), sd_["classifier.1.bias"].float()
    tr, te = torch.load(feat / "clean_train.pt", weights_only=False), torch.load(feat / "clean_test.pt", weights_only=False)
    mu, sd = tr["slcbm_h"].mean(0, keepdim=True), tr["slcbm_h"].std(0, keepdim=True) + 1e-6
    W_g, b_g = W * sd, b + (W @ mu.t()).squeeze(1)
    folded = ((te["slcbm_h"] - mu) / sd) @ W_g.t() + b_g
    diff = float((folded - te["logits"]).abs().max())
    assert diff < 1e-3, diff
    classes = sorted(set(tr["classes"]))
    y = torch.tensor([classes.index(c) for c in te["classes"]])
    acc = float((folded.argmax(1) == y).float().mean())
    md = exp / f"model_seed{a.seed}"
    meta = {"kind": "slcbm_paper_defaults", "seed": a.seed, "clean_test_top1": acc, "fold_max_abs_diff": diff}
    if len(classes) == 2:   # skin sets: AUROC with class 0 (malignant / melanoma) positive
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
        meta["clean_test_auroc"] = float(roc_auc_score((y == 0).numpy(), (folded[:, 0] - folded[:, 1]).numpy()))
        meta["clean_test_bal_acc"] = float(balanced_accuracy_score(y.numpy(), folded.argmax(1).numpy()))
    save_artifacts(md, mu, sd, W_g, b_g, meta)
    print(json.dumps({"model_dir": str(md), **meta}))


if __name__ == "__main__":
    main()
