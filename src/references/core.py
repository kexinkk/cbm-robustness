"""CLIP linear probe (LP) and zero-shot (ZS) on the cached global embedding z.

LP forward, in the family-core interface the xfamily harness expects:

    z [N,512]  →  identity "concept layer" (raw = z)  →  standardize with the
    clean-train scaler (proj_mean, proj_std)  →  multinomial logistic head.

The explicit scaler is the §4 ReStd rule: ReStd re-estimates (μ,σ) on the test
cell, which for LP is embedding mean re-centering (+ per-dim rescale).

Artifact schema (per model dir):
    proj_mean.pt [1,512]  clean-train mean of z
    proj_std.pt  [1,512]  clean-train std of z
    W_g.pt [C,512], b_g.pt [C]   logistic head on standardized z
    head_meta.json               λ, seed, val/clean acc
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from cbm.lfcbm.core import load_emb_split  # noqa: F401  (shared z stack cache)

K_EMB = 512


# --- artifacts ---------------------------------------------------------------

def save_artifacts(model_dir: Path, proj_mean, proj_std, W_g, b_g, meta: dict) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(proj_mean.cpu(), model_dir / "proj_mean.pt")
    torch.save(proj_std.cpu(), model_dir / "proj_std.pt")
    torch.save(W_g.cpu(), model_dir / "W_g.pt")
    torch.save(b_g.cpu(), model_dir / "b_g.pt")
    (model_dir / "head_meta.json").write_text(json.dumps(meta, indent=2))


def load_artifacts(model_dir: Path, device: str = "cpu") -> dict:
    art = {k: torch.load(model_dir / f"{k}.pt", map_location=device)
           for k in ("proj_mean", "proj_std", "W_g", "b_g")}
    art["n_concepts"] = K_EMB
    return art


# --- forward path ------------------------------------------------------------

def raw_acts_from_emb(z: torch.Tensor, art: dict) -> torch.Tensor:
    """Identity concept layer: the raw 'activations' are the embedding itself."""
    return z.float()


def std_acts_from_emb(z: torch.Tensor, art: dict) -> torch.Tensor:
    return (z.float() - art["proj_mean"]) / art["proj_std"]


def logits_from_std(a: torch.Tensor, art: dict, keep_idx=None) -> torch.Tensor:
    W, b = art["W_g"], art["b_g"]
    if keep_idx is not None:
        return a[:, keep_idx] @ W[:, keep_idx].t() + b
    return a @ W.t() + b


# --- head fit ----------------------------------------------------------------

def fit_logistic(X, y, n_classes: int, *, l2: float, seed: int, device: str,
                 max_iter: int = 1000):
    """Multinomial logistic, mean CE + l2·‖W‖², full-batch L-BFGS (the solver
    the xfamily adapters use). Convex, so the seed only sets the (small random)
    init; seed spread measures solver convergence, not model variance."""
    g = torch.Generator().manual_seed(seed)
    X, y = X.to(device), y.to(device)
    W = (0.01 * torch.randn(n_classes, X.shape[1], generator=g)).to(device).requires_grad_(True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=max_iter, history_size=10,
                            line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W.t() + b, y) + l2 * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


# --- zero-shot ---------------------------------------------------------------

def zs_logits(z: torch.Tensor, text_feats: torch.Tensor, temperature: float = 100.0):
    """Cosine zero-shot logits; text_feats unit-norm [C,512]."""
    img = z.float()
    img = img / img.norm(dim=-1, keepdim=True)
    return temperature * (img @ text_feats.t())
