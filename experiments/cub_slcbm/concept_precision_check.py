#!/usr/bin/env python
"""Is SL-CBM's concept-precision gap (ours ~73% vs paper 83.7%) a frozen-CLIP property?
(added 2026-10-04). Same metric as SL-CBM's code (utils/eval_utils.estimate_top_concepts_accuracy:
precision@k, k = number of positive attributes of the image) on the same Koh-112 class-level
labels, for (a) PCBM-CAV concept scores on frozen CLIP z and (b) a linear one-vs-rest attribute
probe on frozen CLIP z (the linear ceiling of the encoder). CPU, minutes."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cbm.families import Family  # noqa: E402
from cbm.pcbm.cub_attributes import class_attribute_labels  # noqa: E402


def precision_at_k(scores, labels):
    hit = tot = 0
    for s, l in zip(scores, labels):
        k = int(l.sum())
        if k == 0:
            continue
        top_pred, top_gt = s.topk(k).indices, set(l.topk(k).indices.tolist())
        hit += sum(int(i) in top_gt for i in top_pred)
        tot += k
    return hit / tot


def main():
    F = Family("cub", "pcbm")                                   # PCBM-CAV on Koh 112 (primary)
    keep, classes, L = class_attribute_labels()
    L = torch.tensor(L).float()
    _, Ztr, ytr = F.clean("train")
    _, Zte, yte = F.clean("test")
    Ltr, Lte = L[ytr], L[yte]
    res = {"labels_positive_frac": float(Lte.mean())}
    with torch.no_grad():
        res["pcbm_cav_scores"] = precision_at_k(F.concepts(Zte), Lte)
    mu, sd = Ztr.mean(0, keepdim=True), Ztr.std(0, keepdim=True) + 1e-6
    X, Xt = (Ztr - mu) / sd, (Zte - mu) / sd
    W = torch.zeros(L.shape[1], X.shape[1], requires_grad=True)
    b = torch.zeros(L.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=500, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ W.t() + b, Ltr) + 1e-4 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        res["linear_attr_probe_on_clip_z"] = precision_at_k(Xt @ W.t() + b, Lte)
    res["slcbm_ours_final_epoch"] = "see seed<s>_paper/exp_log.log (their code, same metric): ~72-73%"
    res["slcbm_paper"] = 0.837
    (HERE / "concept_precision_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
