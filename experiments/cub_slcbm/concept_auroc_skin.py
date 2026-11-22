#!/usr/bin/env python
"""Clean-test concept-prediction AUROC of SL-CBM on SkinCon / Derm7pt (added 2026-10-07). Main env, CPU.

Score of concept k = slcbm_c[:, k] (pooled concept score, the model's concept prediction);
label = the image's own concept label (build_inputs_skin.py, test split). Per-concept ROC-AUC,
macro mean over concepts with both classes present in test.

    python concept_auroc_skin.py --dataset skincon [--seed S]   (default: deployed seed tree)
-> experiments/<ds>_slcbm/concept_auroc[_seed<S>].json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from datasets.paths import DATA_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("skincon", "derm7pt"))
    ap.add_argument("--seed", type=int, default=None, help="side-folder seed (seed comparison)")
    ap.add_argument("--concept-set", default="paired", choices=("paired", "all", "values", "llm", "llm_nolab"))   # all: ablation 2026-10-13
    a = ap.parse_args()
    sfx = {"paired": "", "all": "_allconcepts", "values": "_valueconcepts",
           "llm": "_llmconcepts", "llm_nolab": "_llmconcepts_nolab"}[a.concept_set]  # LLM list (2026-10-24)
    stem = a.dataset + sfx
    feat = DATA_DIR / "slcbm_feats" / stem
    f = (feat / f"seed{a.seed}" / "clean_test.pt") if a.seed is not None else (feat / "clean_test.pt")
    d = torch.load(f, weights_only=False)
    proc = DATA_DIR / "checkpoints" / "slcbm" / f"{stem}_processed"
    names = json.loads((proc / "attributes.json").read_text())["concepts"]
    lab = {r["id"]: r["attribute_label"] for r in pickle.load(open(proc / "test.pkl", "rb"))}
    Y = np.array([lab[i] for i in d["image_ids"]])
    S = d["slcbm_c"].float().numpy()
    per = {}
    for k, n in enumerate(names):
        pos = int(Y[:, k].sum())
        per[n] = {"auroc": float(roc_auc_score(Y[:, k], S[:, k])) if 0 < pos < len(Y) else None, "n_pos": pos}
    vals = [v["auroc"] for v in per.values() if v["auroc"] is not None]
    out = {"dataset": a.dataset, "concept_set": a.concept_set, "seed": a.seed, "source": str(f), "n_test": len(Y),
           "macro_auroc": float(np.mean(vals)), "n_concepts_scored": len(vals), "per_concept": per}
    exp = HERE.parent / f"{a.dataset}_slcbm{sfx}"
    (exp / (f"concept_auroc_seed{a.seed}.json" if a.seed is not None else "concept_auroc.json")).write_text(
        json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("dataset", "seed", "macro_auroc", "n_concepts_scored")}))


if __name__ == "__main__":
    main()
