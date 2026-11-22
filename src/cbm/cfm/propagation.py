"""RQ1 on CFM: stage-wise corruption propagation on cached features (04_CFM_completion step 1).

Adapted from lfcbm/propagation.py; reads feature_family cells instead of OpenAI-z
cells. Per (corruption, severity) cell, paired against the clean test split:

  embedding  — LAION z cosine (laion_z, the matched LAION-CLIP backbone of the ZS/LP
               rows; CFM itself runs on OpenAI CLIP ViT-B/16 + DINOiser, whose z drift
               on these pixel-identical cells is the DCBM RQ1 embedding row).
  concept    — on the RAW pooled concept vector cfm_max [N,8192] (post-ReLU SAE acts,
               spatial max). Raw, not head-standardized: the concept layer's own
               output, independent of the head scaler (step-0 open decision).
               * concept_cosine_mean   per-image cosine of the 8192-d vectors
               * per_concept_cosine    per-concept centered cosine across images (LF row)
               * top{5,12}_jaccard     top-k concept set Jaccard (k=12 = CFM's per-patch k)
               * spearman_rho          tie-aware (zeros = one tie block at mean rank;
                                       ~80 % of dims are 0 per image, so arbitrary
                                       tie-breaking would be noise)
               * argmax_shift_fraction top-1 concept changed
               * top1_collapse         share of images whose top-1 concept is the cell's
                                       modal top-1 concept (clean twin on the same ids) +
                                       n unique top-1 concepts
               * l0 / l1 ratio         active-concept count and mass, corrupt / clean
  prediction — deployed heads (experiments/cfm_baseline/<ds>/cfm/model_seed*, current
               scaler; ImageNet = released probe): acc, bal_acc, AUC (binary),
               prediction shift vs the same head on clean.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from cbm.feature_family import FEAT_ROOT, class_list

from .family import load_artifacts, logits_from_std, std_acts_from_emb

KS = (5, 12)


def _load(path: Path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return list(d["image_ids"]), d["cfm_max"], d["laion_z"].float(), list(d.get("classes", []))


def topk_jaccard(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    ta, tb = a.topk(k, dim=1).indices, b.topk(k, dim=1).indices
    inter = (ta.unsqueeze(2) == tb.unsqueeze(1)).any(2).sum(1).float()
    return inter / (2 * k - inter)


def _ranks_zero_tied(x: torch.Tensor) -> torch.Tensor:
    """Ascending ranks of non-negative x; all exact zeros share their mean rank."""
    r = x.argsort(dim=1).argsort(dim=1).float()
    nz = (x == 0).sum(1, keepdim=True).float()
    return torch.where(x == 0, (nz - 1) / 2, r)


def spearman_tied(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ra, rb = _ranks_zero_tied(a), _ranks_zero_tied(b)
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1)).clamp_min(1e-12)


def _mode_share(idx: torch.Tensor) -> tuple[float, int]:
    u, c = idx.unique(return_counts=True)
    return float(c.max()) / len(idx), int(len(u))


def _pred_metrics(logits, y, C) -> dict:
    pred = logits.argmax(1)
    out = {"acc": float((pred == y).float().mean())}
    rec = [float((pred[y == c] == c).float().mean()) for c in range(C) if (y == c).any()]
    out["bal_acc"] = sum(rec) / len(rec)
    if C == 2:
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(y.cpu().numpy(), logits.softmax(1)[:, 1].cpu().numpy()))
    return out


def run_cells(cfg: dict, exp_dir: Path) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = cfg["dataset"]
    root = FEAT_ROOT / ds
    ids, A, Z, cls = _load(root / "clean_test.pt")
    classes = class_list(ds)
    C = len(classes)
    cidx = {c: k for k, c in enumerate(classes)}
    y = torch.tensor([cidx[c] for c in cls], dtype=torch.long)
    row_of = {i: k for k, i in enumerate(ids)}
    head_dir = Path(cfg["head_dir"])
    if not head_dir.is_absolute():
        head_dir = exp_dir.parents[1] / head_dir
    arts = {int(p.name[len("model_seed"):]): load_artifacts(p, device=dev)
            for p in sorted(head_dir.glob("model_seed*"))}
    bs = 4096

    def logits(x, a):
        return torch.cat([logits_from_std(std_acts_from_emb(x[i:i + bs].to(dev), a), a).float()
                          for i in range(0, len(x), bs)])

    clean_logits = {s: logits(A, a) for s, a in arts.items()}
    out_path = exp_dir / "stage_metrics.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            if r["stage"] == "prediction":
                done.add((r["corruption"], r["severity"]))
    print(f"[prop] {ds} N={len(ids)} C={C} heads={list(arts)} head_dir={head_dir}; {len(done)} cells done",
          flush=True)

    from corruptions.corruption_eval import resolve_corruptions

    with open(out_path, "a") as f:
        if not done:
            f.write(json.dumps({"stage": "clean_baseline", "dataset": ds, "n": len(ids),
                                "head_dir": str(head_dir),
                                "per_seed": {s: _pred_metrics(l, y.to(dev), C)
                                             for s, l in clean_logits.items()}}) + "\n")
        for corruption in resolve_corruptions(cfg["corruption_set"]):
            for severity in cfg["severities"]:
                if (corruption, severity) in done:
                    continue
                t0 = time.time()
                cids, A_co, Z_co, _ = _load(root / "cells" / f"{corruption}_s{severity}.pt")
                idx = torch.tensor([row_of[i] for i in cids], dtype=torch.long)
                yc = y[idx].to(dev)
                acc = {k: [] for k in ("zcos", "ccos", "rho", "l0c", "l0p", "l1c", "l1p",
                                       "am_c", "am_p") + tuple(f"j{k}" for k in KS)}
                num = torch.zeros(A.shape[1], device=dev, dtype=torch.float64)
                sc = torch.zeros_like(num)
                sp = torch.zeros_like(num)
                s1c = torch.zeros_like(num)
                s1p = torch.zeros_like(num)
                n = len(idx)
                with torch.no_grad():
                    for i in range(0, n, bs):
                        j = idx[i:i + bs]
                        ac = A[j].to(dev).float()
                        ap = A_co[i:i + bs].to(dev).float()
                        acc["zcos"].append(torch.nn.functional.cosine_similarity(
                            Z[j].to(dev), Z_co[i:i + bs].to(dev), dim=1))
                        acc["ccos"].append(torch.nn.functional.cosine_similarity(ac, ap, dim=1))
                        for k in KS:
                            acc[f"j{k}"].append(topk_jaccard(ac, ap, k))
                        acc["rho"].append(spearman_tied(ac, ap))
                        acc["l0c"].append((ac > 0).sum(1).float())
                        acc["l0p"].append((ap > 0).sum(1).float())
                        acc["l1c"].append(ac.sum(1))
                        acc["l1p"].append(ap.sum(1))
                        acc["am_c"].append(ac.argmax(1))
                        acc["am_p"].append(ap.argmax(1))
                        # per-concept centered cosine needs means first: accumulate moments
                        acd, apd = ac.double(), ap.double()
                        num += (acd * apd).sum(0)
                        sc += (acd * acd).sum(0)
                        sp += (apd * apd).sum(0)
                        s1c += acd.sum(0)
                        s1p += apd.sum(0)
                    cat = {k: torch.cat(v) for k, v in acc.items()}
                    cov = num - s1c * s1p / n
                    vc, vp = sc - s1c ** 2 / n, sp - s1p ** 2 / n
                    live = (vc > 1e-12) & (vp > 1e-12)
                    pcc = (cov[live] / (vc[live] * vp[live]).sqrt()).mean()
                    mc, uc = _mode_share(cat["am_c"])
                    mp, up = _mode_share(cat["am_p"])
                    pred = {}
                    for s, a in arts.items():
                        lp = logits(A_co, a)
                        m = _pred_metrics(lp, yc, C)
                        m["prediction_shifts_vs_clean"] = int((lp.argmax(1) != clean_logits[s][idx.to(dev)].argmax(1)).sum())
                        pred[s] = m
                base = {"dataset": ds, "corruption": corruption, "severity": severity, "n": n}
                rows = [
                    {"stage": "embedding", **base, "laion_cosine_mean": float(cat["zcos"].mean()),
                     "laion_cosine_std": float(cat["zcos"].std())},
                    {"stage": "concept_activation", **base,
                     "concept_cosine_mean": float(cat["ccos"].mean()),
                     "per_concept_cosine_mean": float(pcc), "per_concept_n_live": int(live.sum()),
                     **{f"top{k}_jaccard_mean": float(cat[f"j{k}"].mean()) for k in KS},
                     "spearman_rho_mean": float(cat["rho"].mean()),
                     "argmax_shift_fraction": float((cat["am_c"] != cat["am_p"]).float().mean()),
                     "top1_mode_share_clean": mc, "top1_mode_share_corrupt": mp,
                     "top1_n_unique_clean": uc, "top1_n_unique_corrupt": up,
                     "l0_clean_mean": float(cat["l0c"].mean()), "l0_corrupt_mean": float(cat["l0p"].mean()),
                     "l1_ratio_mean": float((cat["l1p"] / cat["l1c"].clamp_min(1e-12)).mean())},
                    {"stage": "prediction", **base, "per_seed": pred,
                     **{k: v for k, v in pred[min(pred)].items()}},
                ]
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[prop] {corruption}_s{severity} zcos {rows[0]['laion_cosine_mean']:.3f} "
                      f"ccos {rows[1]['concept_cosine_mean']:.3f} j5 {rows[1]['top5_jaccard_mean']:.3f} "
                      f"acc {rows[2]['acc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    summarize(cfg, exp_dir)


def summarize(cfg: dict, exp_dir: Path) -> None:
    rows = [json.loads(l) for l in (exp_dir / "stage_metrics.jsonl").read_text().splitlines()]
    clean = next(r for r in rows if r["stage"] == "clean_baseline")
    keys = {"embedding": ["laion_cosine_mean"],
            "concept_activation": ["concept_cosine_mean", "per_concept_cosine_mean", "top5_jaccard_mean",
                                   "top12_jaccard_mean", "spearman_rho_mean", "argmax_shift_fraction",
                                   "top1_mode_share_clean", "top1_mode_share_corrupt",
                                   "top1_n_unique_corrupt", "l0_corrupt_mean", "l1_ratio_mean"],
            "prediction": ["acc", "bal_acc", "auc", "prediction_shifts_vs_clean"]}
    by_sev: dict = {}
    for r in rows:
        if r["stage"] not in keys:
            continue
        for k in keys[r["stage"]]:
            if k in r:
                by_sev.setdefault(r["severity"], {}).setdefault(k, []).append(r[k])
    n_cells = sum(r["stage"] == "prediction" for r in rows)
    per_sev = {int(s): {k: sum(v) / len(v) for k, v in d.items()} for s, d in sorted(by_sev.items())}
    out = {"dataset": cfg["dataset"], "n_cells": n_cells, "clean": clean["per_seed"],
           "head_dir": clean.get("head_dir"),
           "note": "concept metrics on raw cfm_max; prediction = deployed seed-0 head (current scaler)",
           "per_severity_mean_over_families": per_sev}
    (exp_dir / "propagation_summary.json").write_text(json.dumps(out, indent=2))
    print("[prop] summary", json.dumps(per_sev, indent=1)[:3000])
