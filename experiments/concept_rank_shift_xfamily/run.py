#!/usr/bin/env python
"""Stage-2 rank metrics (argmax shift, top-5 Jaccard, Spearman rho) for one CBM family on
one dataset, over the clean cell and the 50 cached corrupted test cells. Version 1, 2026-10-30.

    python experiments/concept_rank_shift_xfamily/run.py --dataset cub --family lfcbm

Output: experiments/concept_rank_shift_xfamily/<dataset>/<family>.json
    cells[<corr>_s<sev>] = {n, acc, encoder_cosine_mean|null,
                            raw: {argmax_shift_fraction, top5_jaccard_mean, spearman_rho_mean},
                            std: {same}}
    by_severity = mean over the ten corruptions per metric.
Definitions are the DCBM propagation ones (metrics.concept_stats); `raw` for
DCBM is the softmax score space of `*_c_propagation`. CPU only; skip-if-exists.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402
from metrics.clip_drift import cosine_drift  # noqa: E402
from metrics.concept_stats import (  # noqa: E402
    argmax_shift_fraction, spearman_rho, top_k_concept_overlap)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE.parents[1]), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def rank_metrics(a_cl: torch.Tensor, a_co: torch.Tensor, k: int, chunk: int) -> dict:
    """Row-chunked so K=8192 x 50k fits in memory."""
    n = a_cl.shape[0]
    shift, jac, rho = 0.0, [], []
    for i in range(0, n, chunk):
        c, d = a_cl[i:i + chunk], a_co[i:i + chunk]
        shift += argmax_shift_fraction(c, d) * c.shape[0]
        jac.append(top_k_concept_overlap(c, d, k=k))
        rho.append(spearman_rho(c, d))
    return {"argmax_shift_fraction": float(shift / n),
            f"top{k}_jaccard_mean": float(torch.cat(jac).mean()),
            "spearman_rho_mean": float(torch.cat(rho).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="limit to N images and 2 cells (login-node check)")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    out_dir = HERE / args.dataset
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{args.family}{'_smoke' if args.smoke else ''}.json"
    if out.exists() and not args.force:
        print(f"[skip] {out} exists")
        return
    torch.set_grad_enabled(False)
    t0 = time.time()
    F = Family(args.dataset, args.family, device="cpu")
    ids_te, z_te, y_te = F.clean("test")
    if args.smoke:
        ids_te, z_te, y_te = ids_te[:args.smoke], z_te[:args.smoke], y_te[:args.smoke]
    row = {i: k for k, i in enumerate(ids_te)}
    raw_cl = F.concepts(z_te)
    std_cl = F.core.std_acts_from_emb(z_te, F.art)
    lg_cl = F.core.logits_from_std(std_cl, F.art)
    K = raw_cl.shape[1]
    k, chunk = int(cfg["top_k"]), int(cfg["chunk_rows"])
    with_cos = args.family in cfg["encoder_cosine_families"]
    cells = {"clean": {"n": int(len(y_te)), "acc": float((lg_cl.argmax(1) == y_te).float().mean())}}
    print(f"{args.dataset}/{args.family}: K={K} n={len(y_te)} clean acc {cells['clean']['acc']:.4f} "
          f"(setup {time.time() - t0:.0f}s)", flush=True)
    corrs = resolve_corruptions(cfg["corruption_set"])
    todo = [(c, s) for c in corrs for s in cfg["severities"]]
    if args.smoke:
        todo = todo[:2]
    for c, s in todo:
        ids, z = F.test_cell(c, s)
        keep = [j for j, i in enumerate(ids) if i in row]
        idx = torch.tensor([row[ids[j]] for j in keep])
        z = z[keep]
        assert len(idx) == len(ids_te) or args.smoke, f"{c}_s{s}: population mismatch"
        raw_co = F.concepts(z)
        std_co = F.core.std_acts_from_emb(z, F.art)
        lg = F.core.logits_from_std(std_co, F.art)
        rec = {"n": int(len(idx)),
               "acc": float((lg.argmax(1) == y_te[idx]).float().mean()),
               "encoder_cosine_mean": float(cosine_drift(z_te[idx], z).mean()) if with_cos else None,
               "raw": rank_metrics(raw_cl[idx], raw_co, k, chunk),
               "std": rank_metrics(std_cl[idx], std_co, k, chunk)}
        cells[f"{c}_s{s}"] = rec
        print(f"[{c}_s{s}] acc {rec['acc']:.4f} raw: shift {rec['raw']['argmax_shift_fraction']:.3f} "
              f"J5 {rec['raw'][f'top{k}_jaccard_mean']:.3f} rho {rec['raw']['spearman_rho_mean']:.3f} | "
              f"std: shift {rec['std']['argmax_shift_fraction']:.3f} J5 {rec['std'][f'top{k}_jaccard_mean']:.3f} "
              f"rho {rec['std']['spearman_rho_mean']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    by_sev = {}
    for s in cfg["severities"]:
        rs = [cells[f"{c}_s{s}"] for c in corrs if f"{c}_s{s}" in cells]
        if not rs:
            continue
        by_sev[str(s)] = {"acc": float(np.mean([r["acc"] for r in rs])),
                          "encoder_cosine_mean": (float(np.mean([r["encoder_cosine_mean"] for r in rs]))
                                                  if with_cos else None)}
        for sp in ("raw", "std"):
            by_sev[str(s)][sp] = {m: float(np.mean([r[sp][m] for r in rs])) for m in rs[0][sp]}
    summ = {"dataset": args.dataset, "family": args.family, "model_dir": str(F.model_dir), "K": int(K),
            "git_sha": git_sha(), "space": {"raw": "scaler input (raw_acts_from_emb; DCBM = softmax scores)",
                                            "std": "standardized activations the head reads"},
            "cells": cells, "by_severity": by_sev, "seconds": time.time() - t0}
    out.write_text(json.dumps(summ, indent=1))
    print(f"[done] {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
