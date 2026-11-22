"""SAR algorithm — entropy minimization + reliable sample selection + SAM optimizer.

Faithful port of Niu et al. ICLR 2023 (arXiv 2302.12400) adapted to DCBM
downstream task. Adapts CLIP visual encoder's LN params only.

Three components:
  1. **Reliable sample selection**: filter out high-entropy samples (their gradient
     points in noisy directions). Threshold = entropy_margin · log(num_classes).
  2. **SAM optimizer** (sharpness-aware minimization): two-step update.
     First step perturbs LN params along gradient direction by ρ to find a
     "worst-case" loss in the local neighborhood; second step takes the
     gradient at that perturbed point but applies update from original weights.
     Yields flatter minima — more robust to held-out test samples.
  3. **Model reset**: if EMA of post-adaptation loss exceeds `reset_threshold`,
     revert LN params to the original (pre-adapt) snapshot. Recovers from
     divergence during a noisy training batch.
"""
from __future__ import annotations

import math
from typing import Callable, Iterator

import torch


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-row entropy of softmax(logits). Returns (N,) in nats."""
    log_p = torch.log_softmax(logits, dim=-1)
    p = log_p.exp()
    return -(p * log_p).sum(dim=-1)


def _grad_norm(params: list[torch.nn.Parameter]) -> torch.Tensor:
    """L2 norm of concatenated gradients."""
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    return torch.norm(torch.stack([g.norm() for g in grads]))


def sar_adapt_cell(
    model,                                # SARModel
    images_iter: Callable[[], Iterator[torch.Tensor]],
    *,
    n_steps: int = 1,
    lr: float = 0.00025,                  # SAR default (paper Table 9)
    rho: float = 0.05,                    # SAM neighborhood radius (paper default)
    momentum: float = 0.9,
    entropy_margin: float = 0.4,          # ε in paper §3.2 (× ln C)
    reset_threshold: float = 0.2,         # `e_0` in paper §3.3 (× ln C)
    ema_alpha: float = 0.1,
    device: str = "cuda",
    log_every: int | None = None,
) -> dict:
    """Adapt `model`'s LN params for `n_steps` epochs over images_iter.

    `images_iter` is a thunk: each call returns a fresh iterator over preprocessed
    image-batch tensors (shape (B, 3, 224, 224)). Multiple epochs ⇒ multiple
    thunk-calls.

    Returns a history dict with per-batch entropy/loss/reliable-frac/reset events.
    """
    num_classes = int(model.artifacts["linear_head"].linear.weight.shape[0])
    ent_thresh = entropy_margin * math.log(num_classes)
    reset_thresh = reset_threshold * math.log(num_classes)

    ln_params = model.ln_params()
    base_opt = torch.optim.SGD(ln_params, lr=lr, momentum=momentum)
    snapshot = model.ln_state_dict()  # for model reset

    history: dict[str, list] = {
        "step": [], "batch": [], "mean_entropy": [], "frac_reliable": [],
        "loss": [], "reset_events": [],
    }
    ema_loss: float | None = None
    batch_global = 0
    log_every = log_every or max(1, n_steps * 10 // 4)

    for step in range(n_steps):
        for batch_idx, images_batch in enumerate(images_iter()):
            images_batch = images_batch.to(device)

            # === SAM first step: gradient at current weights ===
            base_opt.zero_grad()
            logits = model(images_batch)
            ent = softmax_entropy(logits)
            reliable_mask = ent < ent_thresh
            if reliable_mask.sum() == 0:
                history["batch"].append(batch_global); batch_global += 1
                continue
            loss_first = ent[reliable_mask].mean()
            loss_first.backward()

            # Perturb LN params along gradient direction
            grad_norm = _grad_norm(ln_params)
            scale = rho / (grad_norm + 1e-12)
            with torch.no_grad():
                for p in ln_params:
                    if p.grad is None:
                        continue
                    e_w = p.grad * scale
                    p._sam_perturb = e_w
                    p.data.add_(e_w)

            # === SAM second step: gradient at perturbed weights ===
            base_opt.zero_grad()
            logits = model(images_batch)
            ent = softmax_entropy(logits)
            reliable_mask = ent < ent_thresh
            if reliable_mask.sum() == 0:
                # Revert perturbation, skip update.
                with torch.no_grad():
                    for p in ln_params:
                        if hasattr(p, "_sam_perturb"):
                            p.data.sub_(p._sam_perturb)
                history["batch"].append(batch_global); batch_global += 1
                continue
            loss_second = ent[reliable_mask].mean()
            loss_second.backward()

            # Restore original weights, then take the update step
            with torch.no_grad():
                for p in ln_params:
                    if hasattr(p, "_sam_perturb"):
                        p.data.sub_(p._sam_perturb)
            base_opt.step()

            # Update EMA + check for model reset (SAR §3.3)
            l = float(loss_second.item())
            ema_loss = l if ema_loss is None else (1 - ema_alpha) * ema_loss + ema_alpha * l
            if ema_loss > reset_thresh:
                model.load_ln_state_dict(snapshot)
                history["reset_events"].append({"step": step, "batch": batch_idx,
                                                 "ema_loss": ema_loss})
                ema_loss = None
                # Reset optimizer momentum buffer
                base_opt = torch.optim.SGD(ln_params, lr=lr, momentum=momentum)

            history["step"].append(step)
            history["batch"].append(batch_global)
            history["mean_entropy"].append(float(ent.mean().item()))
            history["frac_reliable"].append(float(reliable_mask.float().mean().item()))
            history["loss"].append(l)

            if (batch_global + 1) % log_every == 0:
                print(f"  [sar] step={step} batch={batch_global} "
                      f"loss={l:.4f} mean_ent={ent.mean().item():.3f} "
                      f"reliable={reliable_mask.float().mean().item():.2f} "
                      f"ema={ema_loss}")
            batch_global += 1

    return history
