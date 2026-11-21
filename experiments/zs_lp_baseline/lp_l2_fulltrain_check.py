#!/usr/bin/env python
"""Diagnostic for the ImageNet CLIP-LP gap (added 2026-10-07): ours 0.774 vs CLIP Tab. 10 0.802.

The deployed LP's λ (1e-3) was selected on a 100/class subset (100k rows) and then reused for
the full 1.15M-row fit; a smaller λ usually wins at 10x the data. This refits the same head
(standardized z, mean CE + λ‖W‖², L-BFGS, seed 0) on the FULL train split for one λ and
reports held-out val and test top-1. Nothing deployed is overwritten.

    python lp_l2_fulltrain_check.py --l2 1e-4      -> imagenet/l2_fulltrain_check/l2_1e-04.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from references import core  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", type=float, required=True)
    ap.add_argument("--max-iter", type=int, default=1000)
    a = ap.parse_args()
    out = HERE / "imagenet" / "l2_fulltrain_check" / f"l2_{a.l2:.0e}.json"
    if out.exists():
        print(f"[skip] {out}"); return
    t0 = time.time()
    _, Xtr, ytr, classes = core.load_emb_split("imagenet", "train")
    _, Xva, yva, _ = core.load_emb_split("imagenet", "val")
    _, Xte, yte, _ = core.load_emb_split("imagenet", "test")
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    std = lambda X: (X.float() - mu) / sd
    W, b = core.fit_logistic(std(Xtr), ytr, len(classes), l2=a.l2, seed=0, device="cuda", max_iter=a.max_iter)
    acc = lambda X, y: float(((std(X).cuda() @ W.t() + b).argmax(1).cpu() == y).float().mean())
    res = {"l2": a.l2, "n_train": len(ytr), "val_top1": acc(Xva, yva), "test_top1": acc(Xte, yte),
           "max_iter": a.max_iter, "seconds": time.time() - t0,
           "reference": {"deployed_l2": 1e-3, "deployed_test_top1": 0.7737, "clip_tab10": 0.802}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
