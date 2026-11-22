"""CSA + LPA adapt loops for DCBM-CONDA.

Ports `forward_and_adapt` from `github.com/jihyechoi77/CONDA ::
adaptation/adaptations.py` with two simplifications:

  - RCB dropped (plan §1.2: low-level corruption → bank mis-activated, not
    incomplete; RCB's residual-concept addition has nothing to attach to).
  - CSA targets a K×K projection on pre-softmax bank logits instead of
    upstream's K×D `cavs.weight`. Frobenius reg anchors it to I_K. See
    plan "Architectural deviations from upstream CONDA (decided 2026-05-26)"
    for the methodology argument.

Public surface:
  - `csa_step` — one optimizer step on the K×K projection via Mahalanobis loss.
  - `lpa_step` — one optimizer step on the classifier head via CE + elastic-net.
  - `adapt_cell` — full offline-per-cell loop: build optimizers, iterate batches
    `n_steps` times, return adapted model. Used by `run_conda.py`.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mahalanobis import mahalanobis_loss
from .model import DCBMCondaShim


# =============================================================================
# Per-step losses
# =============================================================================
def elasticnet(w: torch.Tensor, alpha: float = 0.99) -> torch.Tensor:
    """CONDA's elastic-net regularizer: α·‖w‖₁ + (1−α)·‖w‖₂². α=0.99 = paper default."""
    return alpha * w.abs().sum() + (1.0 - alpha) * (w ** 2).sum()


def csa_step(
    model: DCBMCondaShim,
    optimizer: torch.optim.Optimizer,
    clip_emb: torch.Tensor,
    pseudo_y: torch.Tensor,
    source_stats_torch: Dict[str, List[torch.Tensor]],
    *,
    reg_frob_coeff: float = 0.1,
) -> torch.Tensor:
    """One CSA optimizer step on `model.proj` (K×K).

    Loss = mahalanobis(bank_logits_adapted, pseudo_y | source_stats)
         + reg_frob_coeff · ‖proj − I‖_F

    Returns the scalar loss tensor for logging.
    """
    optimizer.zero_grad()
    raw_adapted = model.bank_logits_adapted(clip_emb)
    loss_main = mahalanobis_loss(raw_adapted, pseudo_y, source_stats_torch).mean()
    loss_frob = model.proj_frobenius()
    loss = loss_main + reg_frob_coeff * loss_frob
    loss.backward()
    optimizer.step()
    return loss.detach()


def lpa_step(
    model: DCBMCondaShim,
    optimizer: torch.optim.Optimizer,
    clip_emb: torch.Tensor,
    pseudo_y: torch.Tensor,
    *,
    reg_elastic_coeff: float = 1.0,
    elastic_alpha: float = 0.99,
) -> torch.Tensor:
    """One LPA optimizer step on `model.classifier` (linear head).

    Loss = CE(classifier(concept_acts), pseudo_y)
         + reg_elastic_coeff · α·‖W‖₁ + (1−α)·‖W‖₂²

    The elastic-net coefficient mirrors upstream's
    `(coeff_elastic / n_classes / n_concepts) · elasticnet(W)`.
    """
    optimizer.zero_grad()
    logits, _, _ = model(clip_emb)
    loss_main = F.cross_entropy(logits, pseudo_y)
    loss_elastic = elasticnet(model.classifier.weight, alpha=elastic_alpha)
    norm = float(model.C * model.K)
    loss = loss_main + (reg_elastic_coeff / norm) * loss_elastic
    loss.backward()
    optimizer.step()
    return loss.detach()


# =============================================================================
# Offline-per-cell adapter
# =============================================================================
def _iter_batches(
    clip_emb: torch.Tensor, pseudo_y: torch.Tensor, batch_size: int, *,
    shuffle: bool = True, generator: torch.Generator | None = None,
):
    """Yield `(emb_batch, y_batch)` tuples; optional reshuffle each epoch."""
    n = clip_emb.shape[0]
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        b = idx[start:start + batch_size]
        yield clip_emb[b], pseudo_y[b]


def adapt_cell(
    model: DCBMCondaShim,
    *,
    cell: Literal["csa", "lpa", "csa_lpa"],
    clip_emb: torch.Tensor,                       # (N, D) corrupted-cell CLIP emb
    pseudo_y: torch.Tensor,                       # (N,) pseudo-labels for the cell
    source_stats_torch: Dict[str, List[torch.Tensor]] | None,
    n_steps: int = 20,
    batch_size: int = 32,
    lr: float = 1e-1,
    lr_csa: float | None = None,
    lr_lpa: float | None = None,
    opt: Literal["adam", "sgd"] = "adam",
    reg_frob_coeff: float = 0.1,
    reg_elastic_coeff: float = 1.0,
    elastic_alpha: float = 0.99,
    log_every: int = 5,
    seed: int = 42,
) -> Dict[str, list]:
    """Run CSA / LPA / CSA+LPA adaptation on one (corruption, severity) cell.

    Returns dict with per-step loss history (`losses_csa`, `losses_lpa`).
    Mutates `model.proj` (CSA) and/or `model.classifier` (LPA) in-place.

    `cell="csa_lpa"` runs the two stages **sequentially** (CSA first, then
    LPA) per upstream's `Adaptation.forward` order when `jointly=False`.

    `lr` is the shared default; `lr_csa` / `lr_lpa` override it per stage. CSA
    optimises a K×K projection that sits UPSTREAM of a frozen head, so it needs
    a much gentler lr than the paper's 1e-1 — at 1e-1 the proj drifts far from I
    (‖proj−I‖_F ≫ ‖I‖_F) and the downstream head collapses to chance.
    """
    lr_csa = lr if lr_csa is None else lr_csa
    lr_lpa = lr if lr_lpa is None else lr_lpa
    if cell not in ("csa", "lpa", "csa_lpa"):
        raise ValueError(f"cell must be csa|lpa|csa_lpa, got {cell!r}")
    if cell in ("csa", "csa_lpa") and source_stats_torch is None:
        raise ValueError(f"cell={cell!r} needs source_stats_torch")
    if clip_emb.shape[0] != pseudo_y.shape[0]:
        raise ValueError("clip_emb and pseudo_y row-count mismatch")

    device = next(model.parameters()).device
    clip_emb = clip_emb.to(device)
    pseudo_y = pseudo_y.to(device)

    OptCls = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[opt]
    history: Dict[str, list] = {"losses_csa": [], "losses_lpa": []}

    gen = torch.Generator().manual_seed(seed)

    if cell in ("csa", "csa_lpa"):
        # CSA: optimize proj only.
        for p in model.proj.parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = False
        opt_csa = OptCls(model.proj.parameters(), lr=lr_csa)
        for step in range(n_steps):
            for emb_b, y_b in _iter_batches(
                clip_emb, pseudo_y, batch_size, generator=gen
            ):
                l = csa_step(
                    model, opt_csa, emb_b, y_b, source_stats_torch,
                    reg_frob_coeff=reg_frob_coeff,
                )
                history["losses_csa"].append(float(l))
            if log_every and step % log_every == 0:
                print(f"  [csa step {step}/{n_steps}] last_loss={history['losses_csa'][-1]:.4f}")

    if cell in ("lpa", "csa_lpa"):
        # LPA: optimize classifier only; freeze proj.
        for p in model.proj.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        opt_lpa = OptCls(model.classifier.parameters(), lr=lr_lpa)
        for step in range(n_steps):
            for emb_b, y_b in _iter_batches(
                clip_emb, pseudo_y, batch_size, generator=gen
            ):
                l = lpa_step(
                    model, opt_lpa, emb_b, y_b,
                    reg_elastic_coeff=reg_elastic_coeff,
                    elastic_alpha=elastic_alpha,
                )
                history["losses_lpa"].append(float(l))
            if log_every and step % log_every == 0:
                print(f"  [lpa step {step}/{n_steps}] last_loss={history['losses_lpa'][-1]:.4f}")

    return history
