"""Ground-truth concept intervention under corruption (RQ1 R1-3; added 2026-10-24).

Koh et al. (ICML 2020) protocol on the two families whose concepts are the labelled attributes
(PCBM-CAV, SL-CBM): for m intervened concepts, ĉ_k is replaced by the clean-train 5th / 95th
percentile of ĉ_k when the ground-truth attribute is 0 / 1; the deployed head (clean
standardization + linear layer) is unchanged. ĉ = Family.concepts, i.e. the raw PCBM
projection before standardization, and SL-CBM's h = LayerNorm(c), so SL-CBM is intervened
after its LayerNorm and the other concepts are not renormalized.

Orders: `weight` = concepts ranked by the clean head's class-centred weight norm
||W[:,k] - mean_c W[c,k]|| (binary: ∝ |W[1,k] - W[0,k]|); `random` = 3 random orders (seeds
0-2, mean). m = all leaves no image information in ĉ (concept-only ceiling, the same in every
cell). Labels: CUB class-level attributes (as Koh et al.), skin = the primary labels of
run_concept_auc_matched.labels_for. Metric: top-1 (CUB), AUROC of the logit margin (skin).

Writes experiments/<ds>_failure_analysis/<family>/intervention.json.
    python run_concept_intervention.py --dataset cub --families pcbm slcbm
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_concept_auc import CORRS, SEVS  # noqa: E402
from run_concept_auc_matched import labels_for, scores  # noqa: E402

from cbm.families import Family  # noqa: E402
from datasets.paths import EXPERIMENTS_DIR  # noqa: E402

M_GRID = (5, 10, 25)
RANDOM_SEEDS = (0, 1, 2)


def metric(logits: torch.Tensor, y: np.ndarray, binary: bool) -> float:
    if binary:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, (logits[:, 1] - logits[:, 0]).numpy()))
    return float((logits.argmax(1).numpy() == y).mean())


def head(F: Family, c: np.ndarray) -> torch.Tensor:
    a = torch.as_tensor(c, dtype=torch.float32, device=F.device)
    a = (a - F.art["proj_mean"]) / F.art["proj_std"]
    return F.core.logits_from_std(a, F.art).float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("cub", "skincon", "derm7pt"))
    ap.add_argument("--families", nargs="+", default=["pcbm", "slcbm"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    names, labels, primary = labels_for(a.dataset)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=HERE).stdout.strip()
    for fam in a.families:
        od = EXPERIMENTS_DIR / f"{a.dataset}_failure_analysis" / fam
        target = od / "intervention.json"
        if target.exists() and not a.force:
            print(f"[skip] {target} exists"); continue
        F = Family(a.dataset, fam, device=dev)
        _, c_tr = scores(F, "train")
        K = c_tr.shape[1]
        assert K == len(names), f"{fam}: {K} concepts != {len(names)} labelled attributes"
        lo, hi = np.percentile(c_tr, 5, axis=0), np.percentile(c_tr, 95, axis=0)

        ids_te, _, y_te = F.clean("test")
        y_row = {i: int(t) for i, t in zip(ids_te, y_te.tolist())}
        binary = int(y_te.max()) + 1 == 2
        W = F.art["W_g"].float().cpu()
        imp = (W - W.mean(0, keepdim=True)).norm(dim=0).numpy()
        orders = {"weight": [np.argsort(-imp)]}
        orders["random"] = [np.random.default_rng(s).permutation(K) for s in RANDOM_SEEDS]
        ms = [m for m in M_GRID if m < K] + [K]

        out = {"dataset": a.dataset, "family": fam, "model_dir": str(F.model_dir), "git_sha": sha,
               "K": K, "metric": "auroc_margin" if binary else "top1", "labels": primary,
               "replacement": "clean-train p5 / p95 of each concept for GT 0 / 1",
               "m": ms, "weight_order": [names[k] for k in orders["weight"][0]],
               "random_seeds": list(RANDOM_SEEDS), "cells": {}}
        for cell in ["clean"] + [f"{c}_s{s}" for c in CORRS for s in SEVS]:
            ids, c = scores(F, cell)
            y = np.array([y_row[i] for i in ids])
            g = labels(ids)[primary][0].astype(bool)          # [N, K] ground-truth attributes
            target_c = np.where(g, hi, lo)
            rec = {"stock": metric(head(F, c), y, binary)}
            for name, ords in orders.items():
                vals = []
                for m in ms:
                    per = []
                    for o in ords:
                        ci = c.copy()
                        ci[:, o[:m]] = target_c[:, o[:m]]
                        per.append(metric(head(F, ci), y, binary))
                    vals.append(float(np.mean(per)))
                rec[name] = vals
            out["cells"][cell] = rec
            print(f"{a.dataset} {fam} {cell:28s} stock {rec['stock']:.4f}  weight "
                  + " ".join(f"{v:.4f}" for v in rec["weight"]), flush=True)
        od.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(out, indent=1))
        print(f"[done] {target}")


if __name__ == "__main__":
    main()
