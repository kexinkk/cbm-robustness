#!/usr/bin/env python
"""ReStd against batch size on ImageNet / CUB (Ch 7, Sec. 7.4).

Sibling of experiments/small_data_recovery/run.py `restd_batch` for the two top-1 datasets: the
statistics (mu_k, sigma_k) of eq:rq4:restd are estimated from n unlabelled test images of a cell
(drawn without replacement, `draws` times) and applied to the whole cell. Scored as top-1 on the
full test split, per cell, at the severities given (default 3, the chapter's float severity).
Model, cells and activations are those of run_recovery_xfamily.py (deployed head, cached z).

    python restd_batch_sweep.py --dataset cub --family dcbm

Output: recovery/<ds>/<fam>_restd_batch.json. Restartable (skip unless --force).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
import run_recovery_xfamily as X  # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("imagenet", "cub"))
    ap.add_argument("--family", required=True)
    ap.add_argument("--sizes", default="8,16,32,64,128,256,512")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--severities", default="3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ds, fam = args.dataset, args.family
    out = HERE / "recovery" / ds / f"{fam}_restd_batch.json"
    if out.exists() and not args.force:
        print(f"[skip] {out} exists"); return
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    ev = cfg["eval"]
    device = args.device if torch.cuda.is_available() else "cpu"
    sizes = [int(s) for s in args.sizes.split(",")]
    sevs = [int(s) for s in args.severities.split(",")]
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    fam_cfg = cfg["families"][fam]
    core = X.load_core(fam_cfg["module"])
    fds = fam_cfg[ds].get("feat_ds", ds)
    bank = fam_cfg[ds].get("model", "")
    model_dir = X._model_dir(fam_cfg, ds, bank)
    art = core.load_artifacts(model_dir, device=device)
    K = X._bank_K(art)
    corrs = resolve_corruptions(cfg["corruption_set"])
    _, _, row_te, y_te = X._clean_z(core, fds, cfg["datasets"][ds]["eval_split"])
    print(f"[setup] {ds}/{fam} K={K} n_test={len(y_te)} sizes={sizes} draws={args.draws} sevs={sevs} "
          f"({time.time()-t0:.0f}s)", flush=True)

    def acc(logits, y):
        return float((logits.argmax(1) == y).float().mean())

    cells = {}
    for c in corrs:
        for s in sevs:
            ids, z = X._test_cell(core, ds, fds, c, s, ev, "full")
            assert len(ids) == len(y_te), f"{c}_s{s}: not the full test split"
            y = y_te[[row_te[i] for i in ids]].to(device)
            with torch.no_grad():
                raw = core.raw_acts_from_emb(z.float().to(device), art)
                deployed = acc(core.logits_from_std(core.std_acts_from_emb(z.float().to(device), art), art), y)
                full_mu, full_sd = raw.mean(0, keepdim=True), raw.std(0, keepdim=True)
                full = acc(core.logits_from_std((raw - full_mu) / (full_sd + 1e-6), art), y)
                per_n = {}
                for n in sizes:
                    vals = []
                    for _ in range(args.draws):
                        idx = torch.as_tensor(rng.choice(len(y), n, replace=False), device=device)
                        mu, sd = raw[idx].mean(0, keepdim=True), raw[idx].std(0, keepdim=True)
                        vals.append(acc(core.logits_from_std((raw - mu) / (sd + 1e-6), art), y))
                    per_n[str(n)] = vals
            cells[f"{c}_s{s}"] = {"deployed": deployed, "restd_cell": full, "restd_batch": per_n}
            print(f"[cell] {c}_s{s}: deployed {deployed:.4f}  cell {full:.4f}  " +
                  "  ".join(f"n{n}={np.mean(v):.4f}±{np.std(v):.4f}" for n, v in per_n.items()) +
                  f"  ({time.time()-t0:.0f}s)", flush=True)
            del raw
            torch.cuda.empty_cache() if device == "cuda" else None

    mean = {"deployed": float(np.mean([v["deployed"] for v in cells.values()])),
            "restd_cell": float(np.mean([v["restd_cell"] for v in cells.values()])),
            "restd_batch": {str(n): {"mean": float(np.mean([np.mean(v["restd_batch"][str(n)]) for v in cells.values()])),
                                     "std_over_draws": float(np.mean([np.std(v["restd_batch"][str(n)]) for v in cells.values()]))}
                            for n in sizes}}
    summ = {"dataset": ds, "family": fam, "K": K, "model_dir": str(model_dir.relative_to(X.REPO_ROOT)),
            "metric": "top-1 on the full test split; restd_batch[n] = list over draws, statistics from n "
                      "unlabelled test images of the cell applied to the whole cell",
            "n_test": int(len(y_te)), "sizes": sizes, "draws": args.draws, "severities": sevs, "seed": args.seed,
            "mean_over_cells": mean, "cells": cells, "git_sha": X._git_sha()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summ, indent=1))
    print(f"[done] {out}  mean: deployed {mean['deployed']:.4f} cell {mean['restd_cell']:.4f} " +
          " ".join(f"n{n}={d['mean']:.4f}" for n, d in mean["restd_batch"].items()) + f" ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
