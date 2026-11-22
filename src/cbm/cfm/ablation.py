"""RQ2 part 2 on CFM: capacity-matched prune-vs-random (04_CFM_completion step 2b).

Mirrors lfcbm/ablation.py: at each size K keep the K lowest-shift concepts (ranking
from concept_shift_table.csv, sev-3-excluded twins → no leakage into the sev-3 eval)
or a random K-subset (rand0-2 = selection-null band), refit a fresh scaler + L2
logistic head (sklearn C=1 objective: sum-CE + 0.5‖W‖², full-batch L-BFGS) on the
fit pool, eval clean (full test) and corrupt (sev-3 mean over the 10 families).
K = K_full (8192) is one shared 'full' arm (all rankings coincide there).

Rankings: dk_hold3 (raw cfm_max shift, primary as in DCBM/LF-CBM), dk_rel_hold3
and dk_cz_hold3 (scale-normalized twins — SAE activations are not cross-concept
comparable in scale; see concept_shift.py).

Fit pool (cfg.ablation.fit_split/fit_file): 'train' = clean_train.pt. ImageNet:
clean_train.pt is the 100/class subset — the released probe is not refittable at
K, so deployed full-K = released probe while every pruned/full arm here is OUR
refit on that subset (stated in the summary).

Refit scaler: cfg.ablation.scaler_fix ∈ {none, zero_dead, drop_rare5, floor10}
(same semantics as experiments/cfm_baseline/run_cfm_heads.py::scaler_fix, applied
to the fit pool at each K). 'none' = σ.clamp_min(1e-6) as in LF-CBM.

Binary datasets also log AUC + balanced accuracy. Resumable via
ablation_results.jsonl; each invocation stops before TIME_BUDGET_S.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cbm.feature_family import FEAT_ROOT, class_list

T0 = time.time()
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", 1290))


def _time_left() -> float:
    return TIME_BUDGET_S - (time.time() - T0)


def _load(path: Path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return list(d["image_ids"]), d["cfm_max"], list(d.get("classes", []))


def _fit_head(Xf, yf, n_classes: int, device: str, max_iter: int = 800):
    Xf, yf = Xf.to(device), yf.to(device)
    W = torch.zeros(n_classes, Xf.shape[1], device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xf @ W.t() + b, yf, reduction="sum") + 0.5 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def _scaler(Xf: torch.Tensor, fix: str):
    """→ (mean, std, keep mask) on the fit pool (float, device of Xf)."""
    mean, sd = Xf.mean(0), Xf.std(0)
    keep = torch.ones_like(sd)
    if fix == "none":
        return mean, sd.clamp_min(1e-6), keep
    const = sd == 0
    if fix in ("zero_dead", "floor10"):
        drop = const
    elif fix == "drop_rare5":
        drop = const | ((Xf != 0).sum(0) < 5)
    else:
        raise ValueError(fix)
    keep[drop] = 0.0
    sd = sd + 1e-6
    if fix == "floor10":
        sd = sd.clamp_min(0.1 * float(sd.median()))
    return mean, sd, keep


def _eval(X, y, W, b, mean, std, keep, C, device, bs=16384) -> dict:
    logits = []
    for i in range(0, len(X), bs):
        xb = ((X[i:i + bs].to(device).float() - mean) / std) * keep
        logits.append((xb @ W.t() + b).float())
    lg = torch.cat(logits)
    yd = y.to(device)
    pred = lg.argmax(1)
    out = {"acc": float((pred == yd).float().mean())}
    rec = [float((pred[yd == c] == c).float().mean()) for c in range(C) if (yd == c).any()]
    out["bal_acc"] = sum(rec) / len(rec)
    if C == 2:
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(y.numpy(), lg.softmax(1)[:, 1].cpu().numpy()))
    return out


def run(cfg: dict, exp_dir: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = cfg["dataset"]
    acfg = cfg["ablation"]
    fix = str(acfg.get("scaler_fix", "none"))
    root = FEAT_ROOT / ds
    classes = class_list(ds)
    cidx = {c: k for k, c in enumerate(classes)}
    C = len(classes)

    import pandas as pd

    tbl = pd.read_csv(exp_dir / "concept_shift_table.csv")
    K_full = len(tbl)
    rankings = {r: np.argsort(tbl[col].values, kind="stable")
                for r, col in (("dk_hold3", "d_k_hold3"), ("dk_rel_hold3", "d_k_rel_hold3"),
                               ("dk_cz_hold3", "d_k_cz_hold3")) if r in acfg.get("rankings", [r])}
    for r in range(3):
        rankings[f"rand{r}"] = np.random.RandomState(1000 + r).permutation(K_full)
    sizes = [s for s in acfg["sizes"] if s < K_full]
    seeds = list(acfg["seeds"])
    grid = [(rk, K, sd) for K in sizes for rk in rankings for sd in seeds]
    grid += [("full", K_full, sd) for sd in seeds]

    res_path = exp_dir / f"ablation_results{'' if fix == 'none' else '__sfix-' + fix}.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["rank"], r["K"], r["seed"]))
    todo = [g for g in grid if g not in done]
    print(f"[abl] {ds} scaler_fix={fix} grid {len(grid)}, done {len(done)}, todo {len(todo)}", flush=True)
    if not todo:
        _summarize(cfg, exp_dir, res_path, C)
        return

    _, Xf_all, cf = _load(root / acfg.get("fit_file", "clean_train.pt"))
    yf_all = torch.tensor([cidx[c] for c in cf], dtype=torch.long)
    te_ids, Xte, cte = _load(root / "clean_test.pt")
    yte = torch.tensor([cidx[c] for c in cte], dtype=torch.long)
    row_of = {i: k for k, i in enumerate(te_ids)}
    from corruptions.corruption_eval import resolve_corruptions

    corrupt = {}
    for fam in resolve_corruptions(cfg["corruption_set"]):
        cids, a, _ = _load(root / "cells" / f"{fam}_s3.pt")
        corrupt[fam] = (a, yte[torch.tensor([row_of[i] for i in cids], dtype=torch.long)])
    print(f"[abl] fit pool {len(yf_all)} (train, {acfg.get('fit_file', 'clean_train.pt')}), "
          f"test {len(yte)}, {len(corrupt)} sev-3 cells ({time.time()-T0:.0f}s)", flush=True)

    with open(res_path, "a") as f:
        for rk, K, sd in todo:
            if _time_left() < float(acfg.get("min_left_s", 150)):
                print("[abl] time budget reached, exiting for next wave", flush=True)
                return
            t0 = time.time()
            keep_idx = torch.arange(K_full) if rk == "full" else torch.tensor(np.sort(rankings[rk][:K]))
            torch.manual_seed(sd)
            Xf = Xf_all[:, keep_idx].to(device).float()
            mean, std, keep = _scaler(Xf, fix)
            Xs = ((Xf - mean) / std) * keep
            del Xf
            W, b = _fit_head(Xs, yf_all, C, device, max_iter=int(acfg.get("max_iter", 800)))
            del Xs
            clean = _eval(Xte[:, keep_idx], yte, W, b, mean, std, keep, C, device)
            corr = {fam: _eval(a[:, keep_idx], yc, W, b, mean, std, keep, C, device)
                    for fam, (a, yc) in corrupt.items()}
            row = {"rank": rk, "K": int(K), "seed": int(sd), "scaler_fix": fix,
                   "n_dropped": int((keep == 0).sum()),
                   **{f"clean_{m}": v for m, v in clean.items()},
                   **{f"corrupt_{m}_sev3": float(np.mean([c[m] for c in corr.values()])) for m in clean},
                   "corrupt_per_family": corr, "fit_n": len(yf_all),
                   "wall_s": round(time.time() - t0, 1)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            m = "auc" if C == 2 else "acc"
            print(f"[abl] {rk} K={K} seed={sd} clean {clean[m]:.4f} corrupt "
                  f"{row[f'corrupt_{m}_sev3']:.4f} ({row['wall_s']}s)", flush=True)
    _summarize(cfg, exp_dir, res_path, C)


def _summarize(cfg: dict, exp_dir: Path, res_path: Path, C: int) -> None:
    import pandas as pd

    rows = [json.loads(l) for l in res_path.read_text().splitlines()]
    df = pd.DataFrame(rows).drop(columns=["corrupt_per_family"])
    tag = res_path.stem.replace("ablation_results", "")
    df.to_csv(exp_dir / f"ablation_capacity_matched{tag}.csv", index=False)
    mets = ["acc", "bal_acc"] + (["auc"] if C == 2 else [])
    agg = df.groupby(["rank", "K"]).agg(
        **{f"corrupt_{m}_mean": (f"corrupt_{m}_sev3", "mean") for m in mets},
        **{f"corrupt_{m}_std": (f"corrupt_{m}_sev3", "std") for m in mets},
        **{f"clean_{m}_mean": (f"clean_{m}", "mean") for m in mets},
        n=("seed", "count"),
    ).reset_index()
    head = "auc" if C == 2 else "acc"
    out = {"dataset": cfg["dataset"], "n_fits": len(df), "headline_metric": head,
           "fit_pool": cfg["ablation"].get("fit_note", "clean_train.pt"),
           "cells": agg.to_dict("records"), "margins": {}}
    for K in sorted(df["K"].unique()):
        sub = agg[agg["K"] == K].set_index("rank")
        rand = [sub.loc[f"rand{r}"] for r in range(3) if f"rand{r}" in sub.index]
        if not rand:
            continue
        m = {}
        for rk in [r for r in sub.index if r.startswith("dk")]:
            for met in mets:
                rv = [float(r[f"corrupt_{met}_mean"]) for r in rand]
                m[f"{rk}_vs_random_{met}"] = float(sub.loc[rk, f"corrupt_{met}_mean"] - np.mean(rv))
                m[f"random_band_{met}"] = [min(rv), max(rv)]
                cv = [float(r[f"clean_{met}_mean"]) for r in rand]
                m[f"{rk}_vs_random_clean_{met}"] = float(sub.loc[rk, f"clean_{met}_mean"] - np.mean(cv))
        out["margins"][int(K)] = m
    (exp_dir / f"ablation_capacity_matched_summary{tag}.json").write_text(json.dumps(out, indent=2))
    print("[abl] summary written:", json.dumps(out["margins"], indent=1)[:4000])
