#!/usr/bin/env python
"""Reference levels for the contribution top-5 Jaccard (added 2026-10-12).

The hypergeometric chance over K ignores the head: a sparse or concentrated W_y draws the
top-5 from a few concepts, which inflates stability for any input. Per deployed model,
on clean-correct test images:
  same_class  J(top5(W_y ⊙ ã_i), top5(W_y ⊙ ã_j)), i ≠ j two clean images of class y
  weight_only |top5(W_y ⊙ ã_i) ∩ top5(W_y)| / 5   (how much of the set is fixed by the weights)
  support     median nonzero weights per class; participation ratio (Σ|w|)² / Σw² of W_y

    python diagnose_contribution.py --dataset imagenet --family dcbm

Output: <dataset>/<family>_contribution_reference.json. Restartable (skip unless --force).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from cbm.families import Family  # noqa: E402
from run import jaccard, topk_sets  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--k", type=int, default=None, help="default: model's config `topk`, else 5")
    ap.add_argument("--pairs", type=int, default=5, help="random same-class partners per image")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = HERE / args.dataset / f"{args.family}_contribution_reference.json"
    if out.exists() and not args.force:
        print(f"[skip] {out} exists"); return
    F = Family(args.dataset, args.family, device="cuda" if torch.cuda.is_available() else "cpu")
    args.k = args.k or int(F.topk or 5)
    ids, x, y = F.clean("test")
    W = F.art["W_g"].float().cpu()
    if W.shape[0] == 2:                             # binary: margin weights, as in run.topk_sets
        W = torch.stack([W[0] - W[1], W[1] - W[0]])
    with torch.no_grad():
        pred = torch.cat([F.logits(x[s:s + 4096]).argmax(1).cpu() for s in range(0, len(x), 4096)])
        _, C = topk_sets(F, x, y, args.k)
    ok = (pred == y).nonzero().squeeze(1)
    g = torch.Generator().manual_seed(args.seed)
    by_class = {int(c): ok[y[ok] == c] for c in y[ok].unique()}
    js = []
    for c, members in by_class.items():
        if len(members) < 2:
            continue
        for _ in range(args.pairs):
            perm = members[torch.randperm(len(members), generator=g)]
            partner = torch.roll(perm, 1)          # derangement within the class
            js.append(jaccard(C[perm], C[partner]))
    same_class = float(torch.cat(js).mean())
    Wtop = W.topk(args.k, 1).indices                # top-k weights per class
    wo = (C[ok].unsqueeze(2) == Wtop[y[ok]].unsqueeze(1)).any(2).float().mean(1)
    a = W.abs()
    summ = {"dataset": args.dataset, "family": args.family, "model_dir": str(F.model_dir), "K": int(W.shape[1]),
            "topk": args.k, "n_pop": int(len(ok)), "pairs_per_image": args.pairs, "seed": args.seed,
            "same_class_jaccard": same_class, "weight_only_overlap": float(wo.mean()),
            "nnz_per_class_median": float((a > 1e-8).sum(1).float().median()),
            "participation_ratio_median": float(((a.sum(1) ** 2) / (a.pow(2).sum(1) + 1e-12)).median())}
    out.write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
