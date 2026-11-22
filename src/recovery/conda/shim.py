"""Architecture-general CONDA shim for DCBM / LF-CBM / PCBM.

`DCBMCondaShim` (model.py) hard-codes the DCBM forward (cosine-sim centroid
bank + softmax). All three CBMs in the `tta_conda_robust` study share the same
staged forward once the bank layer is abstracted:

    raw(z)      = (z @ Wᵀ) · inv_denom          # CBM-specific projector
        │  K×K proj (init = I_K)                  # CSA target (learnable)
    raw_adapted
        │  softmax(·) if use_softmax else id      # DCBM softmaxes; LF/PCBM don't
    acts_pre
        │  (· − std_mean) / std_scale             # frozen standardiser
    acts
        │  classifier                             # LPA target (learnable)
    logits

Per-CBM instantiation of the projector:

  - **DCBM**  : W = centroids (K,D), inv_denom = 1/‖centroid_k‖², use_softmax=True,
                standardiser = sklearn StandardScaler, head = LinearProbe.
  - **LF-CBM**: W = W_c (K,D),      inv_denom = 1 (rows ~unit-norm), use_softmax=False,
                standardiser = proj_mean/proj_std, head = W_g/b_g.
  - **PCBM**  : W = cavs (K,D),     inv_denom = 1/‖coef_k‖² (norms²), use_softmax=False,
                standardiser = proj_mean/proj_std, head = W_g/b_g.

CSA's Mahalanobis loss is computed on `raw_adapted` (= `raw` at proj-init); the
source-stats for every CBM are fit in that same raw-projection space.

The two adaptation targets, the reset/Frobenius helpers, and the `(logits,
raw_adapted, acts)` forward signature all match `DCBMCondaShim` exactly, so the
existing `adapt_cell` / `csa_step` / `lpa_step` loops consume this shim
unchanged.

Note (linear CBMs): LF-CBM and PCBM have no softmax, so CSA (a linear K×K map on
raw scores) composes linearly with the standardiser and head. CSA and LPA remain
distinct — CSA optimises a Mahalanobis class-separation objective on concept
space, LPA optimises label CE — but for these two families the CSA transform is
a constrained reparametrisation of the same linear pipeline.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CondaShim(nn.Module):
    """Architecture-general DCBM/LF-CBM/PCBM forward wrapped for CONDA TTA.

    Build via the `from_dcbm` / `from_lfcbm` / `from_pcbm` classmethods.
    """

    def __init__(
        self,
        proj_weight: torch.Tensor,      # (K, D)
        inv_denom: torch.Tensor | None,  # (K,) or None (=> ones)
        use_softmax: bool,
        std_mean: torch.Tensor,         # (K,)
        std_scale: torch.Tensor,        # (K,)
        head_weight: torch.Tensor,      # (C, K)
        head_bias: torch.Tensor | None,  # (C,) or None
    ):
        super().__init__()
        K, D = proj_weight.shape
        C = head_weight.shape[0]
        if head_weight.shape[1] != K:
            raise ValueError(f"head input dim {head_weight.shape[1]} != bank K {K}")
        std_mean = std_mean.reshape(-1)
        std_scale = std_scale.reshape(-1)
        if std_mean.shape != (K,) or std_scale.shape != (K,):
            raise ValueError(
                f"standardiser params must be ({K},); got mean {tuple(std_mean.shape)} "
                f"scale {tuple(std_scale.shape)}"
            )
        if inv_denom is not None and inv_denom.reshape(-1).shape != (K,):
            raise ValueError(f"inv_denom must be ({K},); got {tuple(inv_denom.shape)}")

        # Frozen bank-side state (buffers — saved with state_dict, never train).
        self.register_buffer("proj_weight", proj_weight.float())
        self.register_buffer(
            "inv_denom",
            (torch.ones(K) if inv_denom is None else inv_denom.reshape(-1).float()),
        )
        self.register_buffer("std_mean", std_mean.float())
        self.register_buffer("std_scale", std_scale.float())
        self.use_softmax = bool(use_softmax)
        self.K = int(K)
        self.D = int(D)
        self.C = int(C)

        # CSA target — K×K projection, init = identity.
        self.proj = nn.Linear(K, K, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(K))
        self.register_buffer("proj_init", torch.eye(K))

        # LPA target — linear head, initialised from the clean (B0) head.
        self.classifier = nn.Linear(K, C, bias=head_bias is not None)
        with torch.no_grad():
            self.classifier.weight.copy_(head_weight)
            if head_bias is not None:
                self.classifier.bias.copy_(head_bias)
        self.register_buffer("classifier_weight_init", head_weight.clone())

    # -------------------------------------------------------------------------
    # Forward — staged so callers can plug in at any intervention point
    # -------------------------------------------------------------------------
    def bank_logits(self, clip_emb: torch.Tensor) -> torch.Tensor:
        """Raw concept-projection scores (frozen). DCBM pre-softmax bank logits;
        LF-CBM `z·W_cᵀ`; PCBM `z·cavsᵀ/‖c‖²`."""
        return (clip_emb.float() @ self.proj_weight.t()) * self.inv_denom

    def bank_logits_adapted(self, clip_emb: torch.Tensor) -> torch.Tensor:
        """Raw scores after the learnable K×K projection. **CSA loss input.**"""
        return self.proj(self.bank_logits(clip_emb))

    def _activate(self, raw_adapted: torch.Tensor) -> torch.Tensor:
        return F.softmax(raw_adapted, dim=1) if self.use_softmax else raw_adapted

    def concept_acts(self, clip_emb: torch.Tensor) -> torch.Tensor:
        """Standardised activations — the head input (matches cached `a`)."""
        acts_pre = self._activate(self.bank_logits_adapted(clip_emb))
        return (acts_pre - self.std_mean) / self.std_scale

    def forward(
        self, clip_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(logits, raw_adapted, concept_acts)` — signature matches
        `DCBMCondaShim` so `adapt_cell` consumes it unchanged."""
        raw_adapted = self.bank_logits_adapted(clip_emb)
        acts_pre = self._activate(raw_adapted)
        acts = (acts_pre - self.std_mean) / self.std_scale
        logits = self.classifier(acts)
        return logits, raw_adapted, acts

    # -------------------------------------------------------------------------
    # Adaptation utilities (identical surface to DCBMCondaShim)
    # -------------------------------------------------------------------------
    def reset_proj(self) -> None:
        with torch.no_grad():
            self.proj.weight.copy_(self.proj_init)

    def reset_classifier(self, head_weight: torch.Tensor,
                         head_bias: torch.Tensor | None = None) -> None:
        with torch.no_grad():
            self.classifier.weight.copy_(head_weight)
            if head_bias is not None and self.classifier.bias is not None:
                self.classifier.bias.copy_(head_bias)
            self.classifier_weight_init.copy_(head_weight)

    def proj_frobenius(self) -> torch.Tensor:
        return torch.linalg.matrix_norm(self.proj.weight - self.proj_init, ord="fro")

    def classifier_frobenius(self) -> torch.Tensor:
        return torch.linalg.matrix_norm(
            self.classifier.weight - self.classifier_weight_init, ord="fro"
        )

    # -------------------------------------------------------------------------
    # Construction — one classmethod per CBM family
    # -------------------------------------------------------------------------
    @classmethod
    def from_dcbm(cls, artifacts: dict, *, device: str | torch.device = "cpu") -> "CondaShim":
        """Build from `persistence.load_cbm_artifacts` output (DCBM)."""
        centroids = artifacts["centroids"].float()
        inv_denom = 1.0 / (centroids ** 2).sum(dim=1)  # (K,) 1/‖centroid_k‖²
        scaler = artifacts["scaler"]
        std_mean = torch.from_numpy(scaler.mean_).float()
        std_scale = torch.from_numpy(scaler.scale_).float()
        head = artifacts["linear_head"]
        head_weight = head.linear.weight.detach().clone().float()
        head_bias = (
            head.linear.bias.detach().clone().float()
            if head.linear.bias is not None else None
        )
        model = cls(centroids, inv_denom, True, std_mean, std_scale,
                    head_weight, head_bias)
        return model.to(device)

    @classmethod
    def from_lfcbm(cls, art: dict, *, device: str | torch.device = "cpu") -> "CondaShim":
        """Build from `cbm.lfcbm.core.load_artifacts` output."""
        model = cls(
            proj_weight=art["W_c"].float(),
            inv_denom=None,                      # W_c rows ~unit-norm; no denom
            use_softmax=False,
            std_mean=art["proj_mean"].float(),
            std_scale=art["proj_std"].float(),
            head_weight=art["W_g"].float(),
            head_bias=art["b_g"].float(),
        )
        return model.to(device)

    @classmethod
    def from_pcbm(cls, art: dict, *, device: str | torch.device = "cpu") -> "CondaShim":
        """Build from `cbm.pcbm.core.load_artifacts` output."""
        inv_denom = 1.0 / (art["norms"].float() ** 2)   # 1/‖coef_k‖²
        model = cls(
            proj_weight=art["cavs"].float(),
            inv_denom=inv_denom,
            use_softmax=False,
            std_mean=art["proj_mean"].float(),
            std_scale=art["proj_std"].float(),
            head_weight=art["W_g"].float(),
            head_bias=art["b_g"].float(),
        )
        return model.to(device)
