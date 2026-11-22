#!/usr/bin/env python
"""RQ1b detail metrics on the contribution explanation, clean vs corrupted (added 2026-10-18).

φ^c = w_c ⊙ ã (binary heads: margin row W_c - W_c̄, as in run.topk_sets); the explanation of
class c is top5(φ^c). Per clean-correct test image, y = true class, ŷ = corrupted prediction:
    A = top5 φ^y clean,  B = top5 φ^ŷ clean,  C = top5 φ^y corrupted,  D = top5 φ^ŷ corrupted
    shown_jaccard        J(A, D): the explanation the user sees, clean vs corrupted (= J(A, C) when kept)
    split by flip        kept (ŷ = y): J(A, C);  flipped: J(A, D) and J(B, D)
    J(B, D)              flipped only: the shown wrong-class explanation vs the same image's clean
                         explanation of that class (read against the same-class reference)
    ncc                  NCC_0.95 (De Santis et al., ICLR 2026): fewest concepts covering 95 % of Σ_k |φ_k|
    top5_share           Σ_{k∈top5} |φ_k| / Σ_k |φ_k|, top5 by signed φ (the shown set)
ncc / top5_share for φ^y clean, φ^y corrupted, φ^ŷ corrupted (the shown one).

    python run_explanation_detail.py --dataset cub --family dcbm

Output: <dataset>/<family>_explanation_detail.json. Restartable (skip unless --force). CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402
from run import git_sha, jaccard, topk_stable  # noqa: E402

TAU = 0.95


def head_weights(F: Family) -> torch.Tensor:
    W = F.art["W_g"].float().cpu()
    if W.shape[0] == 2:
        W = torch.stack([W[0] - W[1], W[1] - W[0]])
    return W


def explain(F: Family, W: torch.Tensor, x: torch.Tensor, classes: list[torch.Tensor], k: int,
            bs: int = 2048):
    """Per class vector in `classes`: (top-k idx [N,k], ncc [N], top-k share [N])."""
    out = [([], [], []) for _ in classes]
    for s in range(0, len(x), bs):
        a = F.core.std_acts_from_emb(x[s:s + bs].to(F.device).float(), F.art).float().cpu()
        for (top, ncc, share), cls in zip(out, classes):
            phi = W[cls[s:s + bs]] * a
            t = topk_stable(phi, k)
            mag = phi.abs()
            tot = mag.sum(1).clamp_min(1e-12)
            cum = mag.sort(1, descending=True).values.cumsum(1)
            top.append(t)
            ncc.append((cum < TAU * tot.unsqueeze(1)).sum(1) + 1)
            share.append(mag.gather(1, t).sum(1) / tot)
    return [tuple(torch.cat(v) for v in o) for o in out]


def _stats(v: torch.Tensor) -> dict:
    v = v.float()
    return {"mean": float(v.mean()), "median": float(v.median())} if len(v) else {"mean": None, "median": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    stem = f"{args.family}_{args.bank.removeprefix('model_')}" if args.bank else args.family
    out = HERE / args.dataset / f"{stem}_explanation_detail.json"
    if out.exists() and not args.force:
        print(f"[skip] {out} exists"); return
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    F = Family(args.dataset, args.family, device="cpu", bank=args.bank)
    k = int(F.topk or cfg["topk"])        # per-model override from the xfamily config (Derm7pt 8-concept: 3)
    W = head_weights(F)
    ids, x, y = F.clean("test")
    with torch.no_grad():
        pred = torch.cat([F.logits(x[s:s + 4096]).argmax(1).cpu() for s in range(0, len(x), 4096)])
    ok = pred == y
    ids = [i for i, o in zip(ids, ok.tolist()) if o]          # population: clean-correct
    x, y = x[ok], y[ok]
    with torch.no_grad():
        [(A, ncc_cl, sh_cl)] = explain(F, W, x, [y], k)
    row = {i: n for n, i in enumerate(ids)}
    cells = {}
    for c in resolve_corruptions(cfg["corruption_set"]):
        for s in cfg["severities"]:
            cids, xc = F.test_cell(c, s)
            keep = [n for n, i in enumerate(cids) if i in row]
            idx = torch.tensor([row[cids[n]] for n in keep])
            xc, yc = xc[keep], y[idx]
            with torch.no_grad():
                yhat = torch.cat([F.logits(xc[b:b + 4096]).argmax(1).cpu() for b in range(0, len(xc), 4096)])
                [(C, ncc_y, sh_y), (D, ncc_s, sh_s)] = explain(F, W, xc, [yc, yhat], k)
                fl = yhat != yc
                if fl.any():
                    [(Bf, _, _)] = explain(F, W, x[idx][fl], [yhat[fl]], k)
            Ac = A[idx]
            j_shown = jaccard(Ac, D)
            r = {"n": len(idx), "n_flipped": int(fl.sum()), "flip_rate": float(fl.float().mean()),
                 "shown_jaccard": float(j_shown.mean()),
                 "con_jaccard_kept": float(jaccard(Ac[~fl], C[~fl]).mean()) if (~fl).any() else None,
                 "shown_jaccard_flipped": float(j_shown[fl].mean()) if fl.any() else None,
                 "wrongclass_jaccard_flipped": float(jaccard(Bf, D[fl]).mean()) if fl.any() else None,
                 "ncc_true_clean": _stats(ncc_cl[idx]), "ncc_true_corr": _stats(ncc_y), "ncc_shown_corr": _stats(ncc_s),
                 "top5_share_true_clean": float(sh_cl[idx].mean()), "top5_share_true_corr": float(sh_y.mean()),
                 "top5_share_shown_corr": float(sh_s.mean())}
            cells[f"{c}_s{s}"] = r
            print(f"[expl] {c}_s{s} flip={r['flip_rate']:.3f} shown={r['shown_jaccard']:.3f} "
                  f"J(B,D)={r['wrongclass_jaccard_flipped'] or float('nan'):.3f} "
                  f"ncc {r['ncc_true_clean']['mean']:.1f}->{r['ncc_true_corr']['mean']:.1f} "
                  f"share {r['top5_share_true_clean']:.3f}->{r['top5_share_true_corr']:.3f} ({time.time()-t0:.0f}s)",
                  flush=True)
    keys = ["flip_rate", "shown_jaccard", "con_jaccard_kept", "shown_jaccard_flipped", "wrongclass_jaccard_flipped",
            "top5_share_true_corr", "top5_share_shown_corr"]

    def agg(cs):
        m = {}
        for key in keys:
            v = [cells[c][key] for c in cs if cells[c][key] is not None]
            m[key] = sum(v) / len(v) if v else None
        for key in ("ncc_true_corr", "ncc_shown_corr"):
            m[key] = sum(cells[c][key]["mean"] for c in cs) / len(cs)
        return m
    sev = {f"sev{s}": agg([c for c in cells if c.endswith(f"_s{s}")]) for s in cfg["severities"]}
    summ = {"dataset": args.dataset, "family": args.family, "bank": args.bank, "model_dir": str(F.model_dir),
            "K": int(W.shape[1]), "topk": k, "tau": TAU,
            "population": "full test, clean-correct under the deployed head; flipped = corrupted prediction != y",
            "n_pop": len(ids), "clean": {"ncc_true": _stats(ncc_cl), "top5_share_true": float(sh_cl.mean())},
            "per_severity": sev, "mean_corrupted": agg(list(cells)), "cells": cells, "git_sha": git_sha()}
    out.write_text(json.dumps(summ, indent=1))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
