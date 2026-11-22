#!/usr/bin/env python
"""G1 Tier-2 — CONDA recovery (CSA / LPA / CSA+LPA), per family, own pipeline.

Ports DCBMCondaShim to the LINEAR CBM template (LF-CBM / PCBM): the family bank
produces raw scores (bank_logits), a learnable K×K proj (CSA target, init I) sits
before a LINEAR standardization `(·−μ)/σ` (NOT DCBM's softmax) and the deployed
head (LPA target). We precompute raw scores per cell (bank_logits = family
raw_acts_from_emb) and feed them to adapt_cell as its `clip_emb`, so the shim is
family-agnostic and adapt_cell/csa_step/lpa_step are reused unchanged.

Source stats (per-class means + ONE pooled, shrunk precision on clean-train raw
scores) handle K>D=512 for every K — the plan's "original CSA on the full bank at
any K" rule. Pseudo-labels = the deployed b0 prediction (self-training TTA).
CONDA is transductive → evaluated on the n=1000 subset (DCBM protocol), reported
as transductive + inductive-vs-b0.

    python run_conda_xfamily.py --dataset cifar10 --family lfcbm --cell csa

2026-10-24 (RQ3 build): skin sets + feature families (CFM / SL-CBM / SALF-CBM, read
through core.load_cell); test population from config eval.population (default full,
--population subset = the old n=1000 run, written as *_n1000.json); clean test cell
adapted and scored too; binary tasks add AUROC + balanced accuracy; model dir and git
SHA recorded.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from decomposition.output_metrics import auc as binary_auc  # noqa: E402
from recovery.conda.adaptations import elasticnet  # noqa: E402
from recovery.conda.mahalanobis import (  # noqa: E402
    sample_estimator_pooled,
)


def load_core(module: str):
    return importlib.import_module("cbm.families").import_core(module)


def _model_dir(fam_cfg, ds, bank):
    """Resolve a family's artifact dir. LF-CBM/PCBM keep their genericity layout
    (experiments/<exp>/<model>); DCBM's deployed bank lives under a different
    root (data/checkpoints/<exp>) with no model subdir, so `root` is optional
    and `model` may be absent."""
    fd = fam_cfg[ds]
    p = REPO_ROOT / fd.get("root", "experiments") / fd["exp"]
    return p / bank if bank else p


def _bank_K(art):
    """K for any family: pcbm/dcbm stamp n_concepts, lfcbm falls back to W_c."""
    if art.get("n_concepts"):
        return int(art["n_concepts"])
    return art["cavs"].shape[0] if "cavs" in art else art["W_c"].shape[0]


def mahalanobis_pooled(x, y, M, P, mPm, eps=1e-6):
    """CONDA CSA loss with ONE shared (pooled) precision P (K,K). Uses the
    factored Mahalanobis d²_c = xᵀPx − 2·xᵀP·M_c + M_cᵀP M_c to all class means
    at once — no (B,C,K) tensor, so it is fast + memory-safe at K=4589.
    `mPm` = diag(M P Mᵀ) precomputed. Same objective as conda.mahalanobis_loss."""
    xP = x @ P                                          # (B,K)
    xPx = (xP * x).sum(-1)                              # (B,)
    xPm = xP @ M.t()                                    # (B,C)
    d2 = xPx.unsqueeze(1) - 2 * xPm + mPm.unsqueeze(0)  # (B,C)
    rows = torch.arange(x.shape[0], device=x.device)
    intra = d2[rows, y]
    inter = (d2.sum(1) - intra) / (M.shape[0] - 1)
    return 3 * torch.log(intra.clamp_min(eps)) - torch.log(inter.clamp_min(eps))


def adapt_pooled(shim, cell, raw, pseudo_y, M, P, mPm, *, n_steps, bs, lr_csa, lr_lpa,
                 frob=0.1, elastic=1.0, alpha=0.99):
    """CSA / LPA / CSA+LPA (sequential) with a pooled precision — memory-safe for
    any K. Mirrors conda.adapt_cell's steps; CSA on shim.proj, LPA on classifier."""
    N = raw.shape[0]

    def batches():
        idx = torch.randperm(N, device=raw.device)
        for s in range(0, N, bs):
            b = idx[s:s + bs]
            yield raw[b], pseudo_y[b]

    if cell in ("csa", "csa_lpa"):
        opt = torch.optim.Adam(shim.proj.parameters(), lr=lr_csa)
        for _ in range(n_steps):
            for xb, yb in batches():
                opt.zero_grad()
                loss = mahalanobis_pooled(shim.bank_logits_adapted(xb), yb, M, P, mPm).mean() \
                    + frob * shim.proj_frobenius()
                loss.backward(); opt.step()
    if cell in ("lpa", "csa_lpa"):
        opt = torch.optim.Adam(shim.classifier.parameters(), lr=lr_lpa)
        for _ in range(n_steps):
            for xb, yb in batches():
                opt.zero_grad()
                logits, _, _ = shim(xb)
                loss = F.cross_entropy(logits, yb) \
                    + (elastic / (shim.C * shim.K)) * elasticnet(shim.classifier.weight, alpha)
                loss.backward(); opt.step()


class LinearCondaShim(nn.Module):
    """CONDA shim for the linear CBM template. Input `x` is precomputed raw
    scores (bank_logits); bank_logits(x)=x keeps adapt_cell family-agnostic."""

    def __init__(self, proj_mean, proj_std, head_w, head_b, K, C):
        super().__init__()
        self.K, self.C = int(K), int(C)
        self.register_buffer("proj_mean", proj_mean.float().view(-1))
        self.register_buffer("proj_std", proj_std.float().view(-1))
        self.register_buffer("proj_init", torch.eye(K))
        self.proj = nn.Linear(K, K, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(K))
        self.classifier = nn.Linear(K, C, bias=head_b is not None)
        with torch.no_grad():
            self.classifier.weight.copy_(head_w)
            if head_b is not None:
                self.classifier.bias.copy_(head_b)
        self.register_buffer("classifier_weight_init", head_w.clone())

    def bank_logits(self, x):            # input already IS raw scores
        return x

    def bank_logits_adapted(self, x):
        return self.proj(self.bank_logits(x))

    def concept_acts(self, x):           # LINEAR standardization (no softmax)
        return (self.bank_logits_adapted(x) - self.proj_mean) / self.proj_std

    def forward(self, x):
        raw_adapted = self.bank_logits_adapted(x)
        acts = (raw_adapted - self.proj_mean) / self.proj_std
        return self.classifier(acts), raw_adapted, acts

    def proj_frobenius(self):
        return torch.linalg.matrix_norm(self.proj.weight - self.proj_init, ord="fro")

    def classifier_frobenius(self):
        return torch.linalg.matrix_norm(self.classifier.weight - self.classifier_weight_init, ord="fro")

    def reset_proj(self):
        with torch.no_grad():
            self.proj.weight.copy_(self.proj_init)

    def reset_classifier(self):
        with torch.no_grad():
            self.classifier.weight.copy_(self.classifier_weight_init)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=("cifar10", "imagenet", "cub", "skincon", "derm7pt"))
    ap.add_argument("--family", required=True,
                    choices=("lfcbm", "pcbm", "dcbm", "cfm", "slcbm", "salfcbm"))
    ap.add_argument("--population", choices=("full", "subset"), default=None,
                    help="test population (default: config eval.population)")
    ap.add_argument("--cell", required=True, choices=("csa", "lpa", "csa_lpa"))
    ap.add_argument("--bank", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--shrinkage", type=float, default=0.3)
    ap.add_argument("--lr_csa", type=float, default=1.0e-3)
    ap.add_argument("--lr_lpa", type=float, default=1.0e-2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    device = args.device if torch.cuda.is_available() else "cpu"
    ds, fam = args.dataset, args.family
    rc = cfg["recovery"]
    fam_cfg = cfg["families"][fam]
    core = load_core(fam_cfg["module"])
    fds = fam_cfg[ds].get("feat_ds", ds)                 # feature tree (SL-CBM SkinCon-48)
    bank = args.bank or fam_cfg[ds].get("model", "")
    model_dir = _model_dir(fam_cfg, ds, bank)
    art = core.load_artifacts(model_dir, device=device)
    K = _bank_K(art)
    corrs = resolve_corruptions(cfg["corruption_set"])
    sevs = tuple(cfg["eval"].get("severities", (1, 3, 5)))
    population = args.population or cfg["eval"].get("population", "full")
    t0 = time.time()

    # --- source stats: pooled + shrunk precision on clean-train raw scores ---
    ids, X, y, classes = core.load_emb_split(fds, cfg["datasets"][ds]["fit_split"])
    C = len(classes)
    # subsample clean train for the covariance (plenty; keeps it fast)
    n = min(len(ids), 200_000)
    sel = torch.randperm(len(ids))[:n]
    with torch.no_grad():
        raw_tr = core.raw_acts_from_emb(X[sel].to(device), art).cpu().numpy().astype(np.float64)
    stats, info = sample_estimator_pooled(raw_tr, y[sel].numpy(), num_classes=C, shrinkage=args.shrinkage)
    M = torch.stack([torch.from_numpy(m).float() for m in stats.means]).to(device)   # (C,K)
    P = torch.from_numpy(stats.precisions[0]).float().to(device)                       # (K,K) shared
    mPm = ((M @ P) * M).sum(-1)                                                        # (C,) diag(M P Mᵀ)
    print(f"[conda] {ds}/{fam}/{bank} K={K} C={C} pooled precision cond#={info['cond']:.2e} "
          f"shrink={args.shrinkage} ({time.time()-t0:.0f}s)", flush=True)

    head_w, head_b = art["W_g"].float(), art.get("b_g")
    head_b = head_b.float() if head_b is not None else None
    proj_mean, proj_std = art["proj_mean"], art["proj_std"]

    # --- per-cell transductive adaptation + eval (clean test cell + 10 x sevs) ---
    from run_recovery_xfamily import _git_sha, _row_map, _test_cell   # same cell IO as the recovery runner
    te_ids, X_te, y_te, _ = core.load_emb_split(fds, cfg["datasets"][ds]["eval_split"])
    row_te = _row_map(list(te_ids))
    binary = C == 2

    def _score(logits, yv):
        pred = logits.argmax(1)
        d = {"acc": float((pred == yv).float().mean())}
        if binary:
            lc, yc = logits.float().cpu(), yv.cpu()
            d["auc"] = binary_auc(torch.softmax(lc, 1), yc, lc)
            d["bal_acc"] = float(balanced_accuracy_score(yc.numpy(), pred.cpu().numpy()))
        return d

    def _run_cell(z, yv):
        with torch.no_grad():
            raw = core.raw_acts_from_emb(z, art)                     # bank_logits
        shim = LinearCondaShim(proj_mean, proj_std, head_w, head_b, K, C).to(device)
        with torch.no_grad():
            b0_logits, _, _ = shim(raw)
            pseudo_y = b0_logits.argmax(1)
        adapt_pooled(shim, args.cell, raw, pseudo_y, M, P, mPm, n_steps=rc["conda_steps"],
                     bs=rc["conda_batch"], lr_csa=args.lr_csa, lr_lpa=args.lr_lpa)
        with torch.no_grad():
            logits, _, _ = shim(raw)
        return {"conda": _score(logits, yv), "b0": _score(b0_logits, yv)}

    clean = _run_cell(X_te.float().to(device), y_te.to(device))
    per_cell, n_cell = {}, None                                      # per_cell[metric][arm][cell]
    for c in corrs:
        for s in sevs:
            cids, xc = _test_cell(core, ds, fds, c, s, cfg["eval"], population)
            n_cell = len(cids)
            yv = y_te[[row_te[i] for i in cids]].to(device)
            for arm, d in _run_cell(xc.float().to(device), yv).items():
                for k, v in d.items():
                    per_cell.setdefault(k, {}).setdefault(arm, {})[f"{c}_s{s}"] = \
                        None if v is None else round(v, 4)
        print(f"[conda] {c} done ({time.time()-t0:.0f}s)", flush=True)

    def _sev_means(cells):
        return {f"sev{s}": round(float(np.mean([v for kk, v in cells.items() if kk.endswith(f"_s{s}")])), 4)
                for s in sevs}

    summary = {"dataset": ds, "family": fam, "bank": bank, "K": K, "method": f"conda_{args.cell}",
               "eval_population": population, "n_eval_per_cell": n_cell, "severities": list(sevs),
               "shrinkage": args.shrinkage, "precision_cond": float(info["cond"]),
               "run_config": {"model_dir": str(model_dir.relative_to(REPO_ROOT)), "lr_csa": args.lr_csa,
                              "lr_lpa": args.lr_lpa, "conda_steps": rc["conda_steps"],
                              "conda_batch": rc["conda_batch"], "tag": args.tag or None,
                              "git_sha": _git_sha()},
               # `conda` / `b0` stay top-1 (schema readers); other metrics alongside
               "conda": _sev_means(per_cell["acc"]["conda"]), "b0": _sev_means(per_cell["acc"]["b0"]),
               "clean": {arm: round(d["acc"], 4) for arm, d in clean.items()},
               "per_cell": per_cell["acc"]}
    for k in ("auc", "bal_acc") if binary else ():
        summary[f"conda_{k}"] = _sev_means(per_cell[k]["conda"])
        summary[f"b0_{k}"] = _sev_means(per_cell[k]["b0"])
        summary[f"clean_{k}"] = {arm: round(d[k], 4) for arm, d in clean.items()}
        summary[f"per_cell_{k}"] = per_cell[k]
    suffix = "" if population == "full" else "_n1000"
    out = HERE / "recovery" / ds / f"conda_{fam}{args.tag}_{args.cell}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"[done] {out}")
    print(f"  conda_{args.cell}: clean={summary['clean']['conda']}  "
          + "  ".join(f"{k}={v}" for k, v in summary["conda"].items()))
    print(f"  b0        : clean={summary['clean']['b0']}  "
          + "  ".join(f"{k}={v}" for k, v in summary["b0"].items()))


if __name__ == "__main__":
    main()
