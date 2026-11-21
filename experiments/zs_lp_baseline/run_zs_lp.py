#!/usr/bin/env python
"""ZS + LP baseline rows on one dataset . Cache-only.

1. LP: standardize z with the clean-train scaler, pick λ on val (seed 0), fit
   seeds {0,1,2} on the full train split → <ds>/model_seed<s>/ (lp core schema).
2. ZS: CLIP text head from class-name prompts (no fit).
3. Eval ZS, LP and LP+ReStd (source-free, per-cell μ,σ) on clean test + the 50
   corrupted cells (full test population).

    python experiments/zs_lp_baseline/run_zs_lp.py --dataset cub

Outputs <ds>/summary.json. Skip-if-exists per seed model; eval always reruns
(seconds). Headline = deployed seed-0; 3-seed mean±std kept alongside.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from corruptions.corruption_eval import _load_clip, resolve_corruptions  # noqa: E402
from references import core  # noqa: E402
from references.zs_text import (  # noqa: E402
    class_names_for, encode_class_text,
)


def _git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                      text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", str(REPO_ROOT), "diff", "--quiet"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


# non_melanoma pools nevi, BCC, SK, lentigo, vascular... → a generic benign-lesion
# phrase; ZS on dermoscopy is expected to be weak (reported as-is, not tuned).
DERM7PT_ZS_NAMES = {"melanoma": "melanoma", "non_melanoma": "a benign skin lesion"}
SKINCON_ZS_NAMES = {"malignant": "a malignant skin lesion", "non_malignant": "a benign skin condition"}


def zs_class_names(ds: str, classes: list[str]) -> list[str]:
    """Prompt names aligned to the sorted-class label order."""
    if ds in ("cifar10", "imagenet"):
        names = class_names_for(ds)
    elif ds == "cub":   # '001.Black_footed_Albatross' → 'Black footed Albatross'
        names = [re.sub(r"^\d+\.", "", c).replace("_", " ") for c in classes]
    elif ds == "derm7pt":
        names = [DERM7PT_ZS_NAMES[c] for c in classes]
    elif ds == "skincon":
        names = [SKINCON_ZS_NAMES[c] for c in classes]
    else:
        raise ValueError(f"no ZS class names for {ds!r}")
    assert len(names) == len(classes), (len(names), len(classes))
    return names


def metrics(logits: torch.Tensor, y: torch.Tensor, n_classes: int) -> dict:
    pred = logits.argmax(1)
    out = {"acc": float((pred == y).float().mean())}
    rec = [float((pred[y == c] == c).float().mean()) for c in range(n_classes) if (y == c).any()]
    out["bal_acc"] = sum(rec) / len(rec)
    if n_classes == 2:
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(y.cpu().numpy(), logits.softmax(1)[:, 1].cpu().numpy()))
    return out


def stratified_idx(y: torch.Tensor, n_per_class: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in torch.unique(y).tolist():
        idx = (y == c).nonzero(as_tuple=True)[0]
        keep.append(idx[torch.randperm(len(idx), generator=g)[:n_per_class]])
    return torch.cat(keep).sort().values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    for k, t in cfg["zs"]["templates"].items():   # a string names a JSON list of templates (2026-10-07)
        if isinstance(t, str):
            cfg["zs"]["templates"][k] = json.loads((HERE / t).read_text())
    ds, dev = args.dataset, (args.device if torch.cuda.is_available() else "cpu")
    dcfg, lcfg = cfg["datasets"][ds], cfg["lp"]
    out_dir = HERE / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    _, Xtr, ytr, classes = core.load_emb_split(ds, "train")
    _, Xva, yva, _ = core.load_emb_split(ds, "val")
    te_ids, Xte, yte, _ = core.load_emb_split(ds, dcfg["eval_split"])
    C = len(classes)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    std = lambda X: (X.float() - mu) / sd
    print(f"[load] {ds} train={len(ytr)} val={len(yva)} test={len(yte)} C={C} ({time.time()-t0:.0f}s)",
          flush=True)

    # --- LP: λ on val (seed 0), then 3 seeds on full train -------------------
    sel_path = out_dir / "l2_selection.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
    else:
        npc = lcfg.get("sweep_n_per_class", {}).get(ds)
        sw = stratified_idx(ytr, npc, 0) if npc else torch.arange(len(ytr))
        sweep = {}
        for l2 in lcfg["l2_grid"]:
            W, b = core.fit_logistic(std(Xtr[sw]), ytr[sw], C, l2=l2, seed=lcfg["select_seed"],
                                     device=dev, max_iter=lcfg["sweep_max_iter"])
            # binary (Derm7pt, ~25 % positive): select on val AUC, not accuracy
            vm = metrics((std(Xva).to(dev) @ W.t() + b).cpu(), yva, C)
            sweep[str(l2)] = vm["auc"] if C == 2 else vm["acc"]
            print(f"[sweep] l2={l2:g} val_{'auc' if C == 2 else 'acc'}={sweep[str(l2)]:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        best = max(sweep, key=sweep.get)
        sel = {"l2": float(best), "select_metric": "val_auc" if C == 2 else "val_acc",
               "val": sweep, "sweep_n": len(sw)}
        sel_path.write_text(json.dumps(sel, indent=2))
    l2 = sel["l2"]

    arts = {}
    for s in cfg["seeds"]:
        md = out_dir / f"model_seed{s}"
        if not (md / "W_g.pt").exists():
            W, b = core.fit_logistic(std(Xtr), ytr, C, l2=l2, seed=s, device=dev,
                                     max_iter=lcfg["max_iter"])
            va = float(((std(Xva).to(dev) @ W.t() + b).argmax(1).cpu() == yva).float().mean())
            core.save_artifacts(md, mu, sd, W, b, {"l2": l2, "seed": s, "val_acc": va,
                                                   "n_train": len(ytr), "git_sha": _git_sha()})
            print(f"[fit] seed={s} val_acc={va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        arts[s] = core.load_artifacts(md, device=dev)

    # --- ZS text head ---------------------------------------------------------
    clip_model, _ = _load_clip(dev, cfg["clip_name"])
    tf = encode_class_text(clip_model, zs_class_names(ds, classes),
                           templates=cfg["zs"]["templates"][ds], device=dev)
    del clip_model
    temp = cfg["zs"]["temperature"]

    # ZS as a linear head on standardized z (lp-core schema) so the xfamily harness
    # can run LPR / CR / CR+LPR / ReStd on it (family `zs`). With a = (z-μ)/σ:
    # z·tᵀ = a·(σ⊙t)ᵀ + μ·tᵀ; dropping the per-image 1/‖z‖ is a positive rescale, so
    # argmax — hence accuracy — equals cosine ZS exactly (asserted on clean test).
    # s = T/mean‖z_train‖ keeps logits at CLIP's temperature scale for the refits.
    zs_dir = out_dir / "zs_head"
    s_zs = temp / float(Xtr.norm(dim=1).mean())
    W_zs = s_zs * tf.float().cpu() * sd
    b_zs = s_zs * (mu @ tf.float().cpu().t()).squeeze(0)
    zs_pred_lin = (std(Xte) @ W_zs.t() + b_zs).argmax(1)
    zs_pred_cos = core.zs_logits(Xte, tf.float().cpu(), temp).argmax(1)
    agree = float((zs_pred_lin == zs_pred_cos).float().mean())
    assert agree > 0.9999, f"linear ZS head disagrees with cosine ZS on {1-agree:.2%} of test"
    core.save_artifacts(zs_dir, mu, sd, W_zs, b_zs,
                        {"kind": "clip_zero_shot", "templates": cfg["zs"]["templates"][ds],
                         "logit_scale": s_zs, "argmax_agreement_vs_cosine": agree,
                         "git_sha": _git_sha()})

    # --- eval: clean + 50 cells -----------------------------------------------
    row = {i: k for k, i in enumerate(te_ids)}

    def eval_z(z, y):
        z, y = z.to(dev), y.to(dev)
        r = {"zs": metrics(core.zs_logits(z, tf, temp), y, C)}
        # ReStd (source-free, §4): re-estimate (μ,σ) on THIS cell, head untouched —
        # same definition as xfamily `restd`; for LP it is embedding re-centering.
        z_rs = (z.float() - z.float().mean(0, keepdim=True)) / (z.float().std(0, keepdim=True) + 1e-6)
        for s, a in arts.items():
            r[f"lp_seed{s}"] = metrics(core.logits_from_std(core.std_acts_from_emb(z, a), a), y, C)
            r[f"lp_restd_seed{s}"] = metrics(core.logits_from_std(z_rs, a), y, C)
        return r

    cells = {"clean": eval_z(Xte, yte)}
    corrs = resolve_corruptions(cfg["corruption_set"])
    for c in corrs:
        for s in cfg["severities"]:
            cell = torch.load(REPO_ROOT / dcfg["cell"].format(corr=c, sev=s), map_location="cpu",
                              weights_only=False)
            ids = cell.get("image_ids", cell.get("ids"))
            y = yte[[row[i] for i in ids]]
            cells[f"{c}_s{s}"] = eval_z(cell["clip_emb"], y)
    print(f"[eval] {len(cells)} cells ({time.time()-t0:.0f}s)", flush=True)

    # --- aggregate: per-severity mean over corruptions ------------------------
    models = ["zs"] + [f"{p}_seed{s}" for p in ("lp", "lp_restd") for s in cfg["seeds"]]
    mkeys = list(cells["clean"]["zs"].keys())
    agg = {}
    for m in models:
        agg[m] = {"clean": cells["clean"][m]}
        for s in cfg["severities"]:
            agg[m][f"sev{s}"] = {k: sum(cells[f"{c}_s{s}"][m][k] for c in corrs) / len(corrs)
                                 for k in mkeys}
        agg[m]["mean_corrupt"] = {k: sum(agg[m][f"sev{s}"][k] for s in cfg["severities"])
                                  / len(cfg["severities"]) for k in mkeys}
    lp_ms = {}
    for p in ("lp", "lp_restd"):
        seeds = [agg[f"{p}_seed{s}"] for s in cfg["seeds"]]
        lp_ms[p] = {key: {k: {"mean": float(torch.tensor([a[key][k] for a in seeds]).mean()),
                              "std": float(torch.tensor([a[key][k] for a in seeds]).std())}
                          for k in mkeys} for key in seeds[0]}

    summary = {"dataset": ds, "n_classes": C, "n_test": len(yte), "n_cells": len(cells) - 1,
               "corruptions": corrs, "lp_l2": l2, "lp_l2_selection": sel,
               "zs_templates": cfg["zs"]["templates"][ds], "git_sha": _git_sha(),
               "headline": {"zs": agg["zs"], "lp": agg["lp_seed0"],
                            "lp_restd": agg["lp_restd_seed0"]},
               "lp_3seed": lp_ms, "per_model": agg, "per_cell": cells}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] {out_dir/'summary.json'} ({time.time()-t0:.0f}s)")
    for m in ("zs", "lp", "lp_restd"):
        h = summary["headline"][m]
        print(f"  {m:8s} clean={h['clean']['acc']:.4f} " +
              " ".join(f"s{s}={h[f'sev{s}']['acc']:.4f}" for s in cfg["severities"]))


if __name__ == "__main__":
    main()
