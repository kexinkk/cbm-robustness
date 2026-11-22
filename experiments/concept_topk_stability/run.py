#!/usr/bin/env python
"""RQ1 concept-level stability: activation and contribution top-5 Jaccard, clean vs
corrupted, per deployed family (added 2026-10-07). See config.yaml.

    python run.py --dataset cub --family pcbm
    python run.py --dataset imagenet --family pcbm --bank model_cav

Output: <dataset>/<family>[_<bank>].json with per-cell means, per-severity means, chance.
Restartable: skips an existing output unless --force. CPU is enough (top-k only).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from math import comb
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE.parents[1]), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def chance_jaccard(K: int, k: int) -> float:
    """E[|A∩B|/|A∪B|] for two independent uniform k-subsets of K items."""
    tot = comb(K, k)
    return sum(comb(k, x) * comb(K - k, k - x) / tot * x / (2 * k - x) for x in range(k + 1))


def jaccard(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    k = A.shape[1]
    inter = (A.unsqueeze(2) == B.unsqueeze(1)).any(2).sum(1).float()
    return inter / (2 * k - inter)


def topk_stable(x: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k indices with ties broken by concept index (stable descending sort; 2026-10-24).
    torch.topk breaks exact ties device-dependently; sparse heads give φ = 0 ties."""
    return torch.sort(x, dim=1, descending=True, stable=True).indices[:, :k]


def topk_sets(F: Family, x: torch.Tensor, y: torch.Tensor, k: int, bs: int = 4096):
    """(activation top-k idx, true-class contribution top-k idx) of the head input.

    Binary heads use the margin weights W_y - W_ȳ: only the row difference reaches the
    decision, and some heads store [0; w] (PCBM's logistic regression), where W_y alone
    is all zeros for class 0."""
    W = F.art["W_g"].float().cpu()
    if W.shape[0] == 2:
        W = torch.stack([W[0] - W[1], W[1] - W[0]])
    act, con = [], []
    for s in range(0, len(x), bs):
        a = F.core.std_acts_from_emb(x[s:s + bs].to(F.device).float(), F.art).float().cpu()
        act.append(topk_stable(a, k))
        con.append(topk_stable(W[y[s:s + bs]] * a, k))
    return torch.cat(act), torch.cat(con)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    out = HERE / args.dataset / (f"{args.family}_{args.bank.removeprefix('model_')}.json" if args.bank
                                 else f"{args.family}.json")
    if out.exists() and not args.force:
        print(f"[skip] {out} exists"); return
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    F = Family(args.dataset, args.family, device="cpu", bank=args.bank)
    k = int(F.topk or cfg["topk"])        # per-model override from the xfamily config (Derm7pt 8-concept: 3)
    ids, x, y = F.clean("test")
    with torch.no_grad():
        pred = torch.cat([F.logits(x[s:s + 4096]).argmax(1).cpu() for s in range(0, len(x), 4096)])
        ok = pred == y
        A_cl, C_cl = topk_sets(F, x, y, k)
    K = int(F.art["W_g"].shape[1])
    row = {i: n for n, i in enumerate(ids)}
    cells = {}
    for c in resolve_corruptions(cfg["corruption_set"]):
        for s in cfg["severities"]:
            cids, xc = F.test_cell(c, s)
            assert sorted(cids) == sorted(ids), f"{c}_s{s}: test population mismatch"
            idx = torch.tensor([row[i] for i in cids])
            with torch.no_grad():
                A_co, C_co = topk_sets(F, xc, y[idx], k)
            m = ok[idx]
            ja, jc = jaccard(A_cl[idx], A_co), jaccard(C_cl[idx], C_co)
            cells[f"{c}_s{s}"] = {"act_jaccard": float(ja[m].mean()), "con_jaccard": float(jc[m].mean()),
                                  "act_jaccard_all": float(ja.mean())}
            print(f"[topk] {c}_s{s} act={cells[f'{c}_s{s}']['act_jaccard']:.3f} "
                  f"con={cells[f'{c}_s{s}']['con_jaccard']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    sev = {f"sev{s}": {key: sum(v[key] for kk, v in cells.items() if kk.endswith(f"_s{s}")) /
                            sum(1 for kk in cells if kk.endswith(f"_s{s}"))
                       for key in ("act_jaccard", "con_jaccard")} for s in cfg["severities"]}
    summ = {"dataset": args.dataset, "family": args.family, "bank": args.bank, "model_dir": str(F.model_dir),
            "K": K, "topk": k, "chance_jaccard": chance_jaccard(K, k),
            "population": "full test, clean-correct under the deployed head",
            "n_test": len(ids), "n_pop": int(ok.sum()), "clean_acc": float(ok.float().mean()),
            "per_severity": sev,
            "mean_corrupted": {key: sum(v[key] for v in cells.values()) / len(cells)
                               for key in ("act_jaccard", "con_jaccard")},
            "cells": cells, "git_sha": git_sha()}
    out.write_text(json.dumps(summ, indent=1))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
