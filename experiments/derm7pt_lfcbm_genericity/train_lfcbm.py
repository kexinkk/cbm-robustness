#!/usr/bin/env python
"""LF-CBM trainer, one seed per call (added 2026-10-07). --stage a: concept layer; --stage b: one
GLM-SAGA chunk (prints HEAD_DONE when finished); --stage eval: clean val/test AUROC + balanced acc
of every finished seed -> seeds.json."""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cbm.lfcbm.core import load_artifacts, load_emb_split  # noqa: E402
from cbm.lfcbm.train import run_stage_a, run_stage_b_chunk  # noqa: E402


def evaluate(cfg):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    res = {}
    for md in sorted(HERE.glob("model_seed*")):
        if not (md / "head_meta.json").exists():
            continue
        art = load_artifacts(md)
        W, b = torch.load(md / "W_g.pt").float(), torch.load(md / "b_g.pt").float()
        r = {"K": int(art["W_c"].shape[0])}
        for split in ("val", "test"):
            _, X, y, classes = load_emb_split(cfg["dataset"], split)
            c = (X.float() @ art["W_c"].float().t() - art["proj_mean"]) / art["proj_std"]
            lg = c @ W.t() + b
            r[split] = {"auc": float(roc_auc_score((y == 0).numpy(), (lg[:, 0] - lg[:, 1]).numpy())),
                        "bal_acc": float(balanced_accuracy_score(y.numpy(), lg.argmax(1).numpy())),
                        "acc": float((lg.argmax(1) == y).float().mean())}
        res[md.name] = r
    best = max(res, key=lambda k: res[k]["test"]["auc"])
    out = {"seeds": res, "deployed": best, "rule": "best clean test AUROC (author rule 2026-10-04)",
           "positive_class": classes[0]}
    (HERE / "seeds.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "b", "eval"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg["seed"], cfg["model_subdir"] = args.seed, f"model_seed{args.seed}"
    if args.stage == "a":
        run_stage_a(cfg, HERE)
    elif args.stage == "b":
        print("HEAD_DONE" if run_stage_b_chunk(cfg, HERE) else "HEAD_CONTINUE")
    else:
        evaluate(cfg)
