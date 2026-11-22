"""Output-robustness metrics (added 2026-10-03) from per-image logits.

Per cell: top-1, balanced acc, macro one-vs-rest AUC (binary tasks: plain AUC),
ECE (15 equal-width bins on max-softmax), flip rate vs the clean prediction,
bootstrap 95% CI of the primary metric. Cross-cell quantities (retention,
relative CE vs LP, effective robustness) are computed by the aggregator from
these per-cell numbers.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def ece(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> float:
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    e = torch.zeros(())
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].mean()).abs()
    return float(e)


def auc(probs: torch.Tensor, y: torch.Tensor, logits: torch.Tensor | None = None) -> float | None:
    """Binary: AUC of the positive class, scored by the logit difference when logits are
    given (2026-10-12: p[:,1] = 1 - p[:,0] rounds to exactly 1.0 for large logits, e.g.
    LF-CBM on SkinCon, and the ties lowered AUROC 0.864 -> 0.858). Multiclass: macro OvR
    over classes present in y (None if undefined)."""
    p, t = probs.numpy(), y.numpy()
    try:
        if p.shape[1] == 2:
            score = (logits[:, 1] - logits[:, 0]).numpy() if logits is not None else p[:, 1]
            return float(roc_auc_score(t, score))
        present = np.unique(t)
        return float(roc_auc_score(t, p[:, present] / p[:, present].sum(1, keepdims=True),
                                   multi_class="ovr", labels=present))
    except ValueError:
        return None


def bootstrap_ci(correct: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(correct)
    means = correct[rng.integers(0, n, size=(n_boot, n))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cell_metrics(logits: torch.Tensor, y: torch.Tensor, clean_pred: torch.Tensor | None = None,
                 clean_correct: torch.Tensor | None = None, with_auc: bool = False) -> dict:
    """All per-cell output metrics. `clean_pred`/`clean_correct` (same image
    order) enable flip rates; omit them for the clean cell itself."""
    logits, y = logits.detach().float().cpu(), y.cpu()
    probs = F.softmax(logits, dim=1)
    pred = probs.argmax(1)
    correct = (pred == y).numpy().astype(np.float64)
    lo, hi = bootstrap_ci(correct)
    out = {
        "n": int(len(y)),
        "acc": float(correct.mean()), "acc_ci95": [lo, hi],
        "bal_acc": float(balanced_accuracy_score(y.numpy(), pred.numpy())),
        "ece": ece(probs, y),
        "mean_conf": float(probs.max(1).values.mean()),
    }
    if with_auc:
        out["auc"] = auc(probs, y, logits)
    if clean_pred is not None:
        cp = clean_pred.cpu()
        out["pred_shift"] = float((pred != cp).float().mean())
        if clean_correct is not None:
            cc = clean_correct.cpu().bool()
            out["flip_rate"] = float(((pred != y) & cc).float().sum() / cc.float().sum().clamp_min(1))
    return out
