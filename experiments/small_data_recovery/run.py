#!/usr/bin/env python
"""Small-data RQ3 protocol on SkinCon / Derm7pt (; added 2026-10-24).

Four parts per deployed model (see config.yaml), scored as AUROC (logit difference, positive =
class 0 = malignant / melanoma) and balanced accuracy, each averaged over the 50 corrupted test cells:
  oracle       stock / ReStd / LPR with a 95 % bootstrap CI over test images (one draw for all cells)
  fewshot      LPR fit on the full clean train + n labeled corrupted train images per class
  restd_batch  ReStd (mu, sigma) from n unlabeled images of the cell, applied to the whole cell
  label_shift  ReStd (mu, sigma) from a 128-image batch at a fixed malignant prevalence, whole cell scored
Model, fit pool, corrupted cells and the LPR fit (warm start + anchor, L-BFGS) are those of
experiments/post_hoc_adaptation_xfamily (its config + run_recovery_xfamily.py helpers), so `oracle`
stock / ReStd / LPR reproduce recovery/<ds>/<fam>.json.

    python run.py --dataset derm7pt --family dcbm

Output: <dataset>/<family>.json. Restartable (skip unless --force).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
XF = HERE.parent / "post_hoc_adaptation_xfamily"
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(XF))

import run_recovery_xfamily as X  # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402


def auroc(pos: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(pos, s)) if 0 < pos.sum() < len(pos) else float("nan")


def bal_acc(pos: np.ndarray, s: np.ndarray) -> float:
    """Balanced accuracy of the deployed decision (margin > 0 -> class 0). AUROC is blind to a common
    shift of the margin, so the ReStd mean term (and label shift through it) shows only here."""
    return float(balanced_accuracy_score(pos, s > 0))


def both(pos, sc):
    """{auc, bal_acc} mean over cells for {cell: margin}."""
    return {"auc": float(np.mean([auroc(pos, v) for v in sc.values()])),
            "bal_acc": float(np.mean([bal_acc(pos, v) for v in sc.values()]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("skincon", "derm7pt"))
    ap.add_argument("--family", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ds, fam = args.dataset, args.family
    out = HERE / ds / f"{fam}.json"
    if out.exists() and not args.force:
        print(f"[skip] {out} exists"); return
    out.parent.mkdir(parents=True, exist_ok=True)
    scfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg = yaml.safe_load((XF / "config.yaml").read_text())
    rc, ev = cfg["recovery"], cfg["eval"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(int(scfg["seed"]))
    t0 = time.time()

    fam_cfg = cfg["families"][fam]
    core = X.load_core(fam_cfg["module"])
    fds = fam_cfg[ds].get("feat_ds", ds)
    bank = fam_cfg[ds].get("model", "")
    model_dir = X._model_dir(fam_cfg, ds, bank)
    art = core.load_artifacts(model_dir, device=device)
    K = X._bank_K(art)
    corrs = resolve_corruptions(cfg["corruption_set"])
    sevs = list(ev["severities"])

    # --- test cells, scores kept in clean-test row order --------------------------------------
    _, X_te, row_te, y_te = X._clean_z(core, fds, cfg["datasets"][ds]["eval_split"])
    pos = (y_te == 0).numpy()
    cells = {}
    for c in corrs:
        for s in sevs:
            ids, z = X._test_cell(core, ds, fds, c, s, ev, "full")
            order = np.argsort([row_te[i] for i in ids])
            assert len(ids) == len(y_te), f"{c}_s{s}: not the full test set"
            cells[f"{c}_s{s}"] = z.float()[order].to(device)

    def score(logits):
        return (logits[:, 0] - logits[:, 1]).float().cpu().numpy()

    def mean_auroc(score_by_cell, idx=None):
        if idx is None:
            return float(np.mean([auroc(pos, v) for v in score_by_cell.values()]))
        return float(np.mean([auroc(pos[idx], v[idx]) for v in score_by_cell.values()]))

    # --- fit pool (as run_recovery_xfamily.main) ------------------------------------------------
    sub = torch.load(X.REPO_ROOT / cfg["cache"]["train_z_root"] / ds / "subset.pt", map_location="cpu")
    fit_ids, y_fit = sub["ids"], sub["y"]
    _, ztr_all, row_tr, _ = X._clean_z(core, fds, cfg["datasets"][ds]["fit_split"])
    a_cl_tr = core.std_acts_from_emb(ztr_all[[row_tr[i] for i in fit_ids]].to(device), art).cpu()
    tcr = cfg["cache"].get("train_cell_root")
    sev_fit = int(rc["adapt_severity"])
    co = []
    for c in corrs:
        cids, cz = X._cell(core, fds, "train", c, sev_fit, Path(tcr.format(ds=ds)) / f"{c}_sev{sev_fit}.pt")
        assert list(cids) == list(fit_ids), f"id order mismatch in {c}_sev{sev_fit}"
        co.append(core.std_acts_from_emb(cz.float().to(device), art).cpu())
    n_classes = int(y_fit.max()) + 1
    kw = dict(l2=rc["lpr_l2_reg"], device=device, W_init=art["W_g"], b_init=art["b_g"], anchor=1.0,
              epochs=800, optimizer="lbfgs")

    def fit_lpr(co_shards):
        return X.fit_logistic_shards([(a_cl_tr, y_fit, None)] + co_shards, n_classes, K, **kw)

    def lpr_scores(W, b):
        with torch.no_grad():
            return {k: score(core.std_acts_from_emb(z, art) @ W.t() + b) for k, z in cells.items()}

    with torch.no_grad():
        raw = {k: core.raw_acts_from_emb(z, art) for k, z in cells.items()}
        stock = {k: score(core.logits_from_std(core.std_acts_from_emb(z, art), art)) for k, z in cells.items()}

    def restd_from(k, idx):
        r = raw[k]
        mu, sd = r[idx].mean(0, keepdim=True), r[idx].std(0, keepdim=True)
        with torch.no_grad():
            return score(core.logits_from_std((r - mu) / (sd + 1e-6), art))

    n_te = len(y_te)
    all_idx = torch.arange(n_te, device=device)
    restd = {k: restd_from(k, all_idx) for k in cells}
    W_lpr, b_lpr = fit_lpr([(a, y_fit, None) for a in co])
    lpr = lpr_scores(W_lpr, b_lpr)
    print(f"[fit] {ds}/{fam} K={K} ({time.time()-t0:.0f}s)", flush=True)

    # --- oracle: point estimates + bootstrap CI over test images --------------------------------
    nb = int(scfg["oracle"]["n_boot"])
    boots = rng.integers(0, n_te, size=(nb, n_te))
    oracle = {}
    for name, sc in (("stock", stock), ("restd", restd), ("lpr", lpr)):
        bs = np.array([mean_auroc(sc, b) for b in boots])
        oracle[name] = {"mean_corrupted": mean_auroc(sc), "ci95": [float(np.nanpercentile(bs, 2.5)),
                                                                   float(np.nanpercentile(bs, 97.5))],
                        "bal_acc": both(pos, sc)["bal_acc"]}
    print(f"[oracle] " + "  ".join(f"{k}={v['mean_corrupted']:.4f}/{v['bal_acc']:.4f}" for k, v in oracle.items()), flush=True)

    # --- few-shot LPR ---------------------------------------------------------------------------
    pool_y = torch.cat([y_fit] * len(co))
    pool_c = np.repeat(np.arange(len(co)), len(y_fit))
    pool_i = np.tile(np.arange(len(y_fit)), len(co))
    fewshot = {}
    for n in scfg["fewshot"]["n_per_class"]:
        if n == "all":
            fewshot["all"] = {"values": [oracle["lpr"]["mean_corrupted"]], "bal_acc": [oracle["lpr"]["bal_acc"]],
                              "n_labeled": int(len(pool_y))}
            continue
        vals, bvals = [], []
        for _ in range(int(scfg["fewshot"]["resamples"])):
            sel = np.concatenate([rng.choice(np.flatnonzero(pool_y.numpy() == k), size=min(n, int((pool_y == k).sum())),
                                             replace=False) for k in range(n_classes)])
            Xs = torch.stack([co[pool_c[j]][pool_i[j]] for j in sel])
            m = both(pos, lpr_scores(*fit_lpr([(Xs, pool_y[sel], None)])))
            vals.append(m["auc"]); bvals.append(m["bal_acc"])
        fewshot[str(n)] = {"values": vals, "bal_acc": bvals, "n_labeled": int(len(sel))}
        print(f"[fewshot] n={n}/class: {np.mean(vals):.4f} ± {np.std(vals):.4f} ({time.time()-t0:.0f}s)", flush=True)

    # --- ReStd batch size -----------------------------------------------------------------------
    restd_batch = {}
    for n in scfg["restd_batch"]["sizes"]:
        if n == "all":
            restd_batch["all"] = {"values": [oracle["restd"]["mean_corrupted"]], "bal_acc": [oracle["restd"]["bal_acc"]]}
            continue
        vals, bvals = [], []
        for _ in range(int(scfg["restd_batch"]["resamples"])):
            m = both(pos, {k: restd_from(k, torch.as_tensor(rng.choice(n_te, n, replace=False), device=device))
                           for k in cells})
            vals.append(m["auc"]); bvals.append(m["bal_acc"])
        restd_batch[str(n)] = {"values": vals, "bal_acc": bvals}
        print(f"[restd_batch] n={n}: AUROC {np.mean(vals):.4f} ± {np.std(vals):.4f}  "
              f"bACC {np.mean(bvals):.4f} ± {np.std(bvals):.4f}", flush=True)

    # --- ReStd under label shift ----------------------------------------------------------------
    B = int(scfg["label_shift"]["batch"])
    P, N = np.flatnonzero(pos), np.flatnonzero(~pos)
    label_shift = {}
    for p in [None] + list(scfg["label_shift"]["prevalence"]):
        vals, bvals, repl = [], [], False
        for _ in range(int(scfg["label_shift"]["resamples"])):
            if p is None:
                idx = rng.choice(n_te, B, replace=False)
            else:
                k = int(round(p * B))
                repl = repl or k > len(P) or B - k > len(N)
                idx = np.concatenate([rng.choice(P, k, replace=k > len(P)), rng.choice(N, B - k, replace=B - k > len(N))])
            idx = torch.as_tensor(idx, device=device)
            m = both(pos, {c: restd_from(c, idx) for c in cells})
            vals.append(m["auc"]); bvals.append(m["bal_acc"])
        key = "natural" if p is None else f"{p:.2f}"
        label_shift[key] = {"values": vals, "bal_acc": bvals, "with_replacement": repl}
        print(f"[label_shift] prevalence {key}: AUROC {np.mean(vals):.4f} ± {np.std(vals):.4f}  "
              f"bACC {np.mean(bvals):.4f} ± {np.std(bvals):.4f}", flush=True)

    summ = {"dataset": ds, "family": fam, "K": K, "model_dir": str(model_dir.relative_to(X.REPO_ROOT)),
            "metric": "AUROC (logit difference; `values`) + balanced accuracy (`bal_acc`), positive = class 0, "
                      "mean over 50 corrupted cells",
            "n_test": n_te, "test_prevalence": float(pos.mean()), "n_fit": len(fit_ids),
            "fit_severity": sev_fit, "oracle": oracle, "fewshot": fewshot, "restd_batch": restd_batch,
            "label_shift": label_shift, "label_shift_batch": B, "seed": int(scfg["seed"]), "git_sha": X._git_sha()}
    out.write_text(json.dumps(summ, indent=1))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
