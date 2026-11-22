"""DCBM-CONDA shim model.

Wraps our frozen-centroid DCBM forward (`pipeline.propagate`) in an
`nn.Module` with two adaptation targets:

  - `self.proj`: learnable K×K linear layer (init=I), inserted between
    pre-softmax bank logits and softmax. **CSA target.**
  - `self.classifier`: learnable linear head (loaded from the B0 baseline
    checkpoint). **LPA target.**

The forward pass is structurally identical to `pipeline.propagate` apart
from the K×K insertion:

    clip_emb (B, D)
        │  @ centroids.T / ||centroids||²       (frozen, K-centroid bank)
    bank_logits (B, K)   ── pre-softmax space, CSA Mahalanobis lives here
        │  K×K(I init)                          (learnable, CSA target)
    bank_logits_adapted (B, K)
        │  softmax(·, dim=1)
        │  scaler                                (frozen, sklearn → torch)
    concept_acts (B, K)  ── matches cached `a` in pair_gen
        │  classifier                           (learnable, LPA target)
    logits (B, C)

The sklearn `StandardScaler` from B0 is unrolled into two frozen buffers
(`scaler_mean`, `scaler_scale`) so the forward is fully autograd-friendly
without numpy round-trips.

CSA reset: a snapshot of `proj.weight` is held in `proj_init` (= I_K) so
the adapter can `reset_proj()` between cells in offline per-cell mode.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DCBMCondaShim(nn.Module):
    """DCBM forward wrapped for CONDA-style test-time adaptation.

    Construct via `DCBMCondaShim.from_artifacts(...)` to consume the dict
    returned by `cbm.dcbm.persistence.load_cbm_artifacts`.
    """

    def __init__(
        self,
        centroids: torch.Tensor,        # (K, D), float32
        scaler_mean: torch.Tensor,      # (K,)
        scaler_scale: torch.Tensor,     # (K,)
        head_weight: torch.Tensor,      # (C, K)
        head_bias: torch.Tensor | None, # (C,) or None
    ):
        super().__init__()
        K, D = centroids.shape
        C = head_weight.shape[0]
        if head_weight.shape[1] != K:
            raise ValueError(
                f"head input dim {head_weight.shape[1]} != bank K {K}"
            )
        if scaler_mean.shape != (K,) or scaler_scale.shape != (K,):
            raise ValueError(
                f"scaler params must be ({K},); got mean {scaler_mean.shape} "
                f"scale {scaler_scale.shape}"
            )

        # Frozen bank-side state (buffers — saved with state_dict, never train).
        self.register_buffer("centroids", centroids.float())
        self.register_buffer(
            "centroid_norms_sq",
            (centroids.float() ** 2).sum(dim=1, keepdim=True).t(),  # (1, K)
        )
        self.register_buffer("scaler_mean", scaler_mean.float())
        self.register_buffer("scaler_scale", scaler_scale.float())
        self.K = int(K)
        self.D = int(D)
        self.C = int(C)

        # CSA target — K×K projection, init = identity.
        self.proj = nn.Linear(K, K, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(K))
        # Snapshot of init weights for `frobenius_reg` and `reset_proj`.
        self.register_buffer("proj_init", torch.eye(K))

        # LPA target — linear head, initialized from B0 baseline.
        self.classifier = nn.Linear(K, C, bias=head_bias is not None)
        with torch.no_grad():
            self.classifier.weight.copy_(head_weight)
            if head_bias is not None:
                self.classifier.bias.copy_(head_bias)
        # Snapshot for Frobenius reg on the LPA side too.
        self.register_buffer("classifier_weight_init", head_weight.clone())

    # -------------------------------------------------------------------------
    # Forward — staged so callers can plug in at any intervention point
    # -------------------------------------------------------------------------
    def bank_logits(self, clip_emb: torch.Tensor) -> torch.Tensor:
        """Pre-softmax bank logits (frozen). Same as `pipeline.propagate::raw`."""
        return (clip_emb.float() @ self.centroids.t()) / self.centroid_norms_sq

    def bank_logits_adapted(self, clip_emb: torch.Tensor) -> torch.Tensor:
        """Pre-softmax bank logits after the learnable K×K projection.

        **CSA's Mahalanobis loss is computed on this output.**
        """
        return self.proj(self.bank_logits(clip_emb))

    def concept_acts(self, clip_emb: torch.Tensor) -> torch.Tensor:
        """Post-softmax + scaler — matches cached `a` from pair_gen."""
        post_softmax = F.softmax(self.bank_logits_adapted(clip_emb), dim=1)
        return (post_softmax - self.scaler_mean) / self.scaler_scale

    def forward(
        self, clip_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full pipeline. Returns `(logits, bank_logits_adapted, concept_acts)`.

        `bank_logits_adapted` is the CSA-loss input; `concept_acts` is the LPA
        intermediate; `logits` is the eval-grid output.
        """
        raw_adapted = self.bank_logits_adapted(clip_emb)
        post_softmax = F.softmax(raw_adapted, dim=1)
        acts = (post_softmax - self.scaler_mean) / self.scaler_scale
        logits = self.classifier(acts)
        return logits, raw_adapted, acts

    # -------------------------------------------------------------------------
    # Adaptation utilities
    # -------------------------------------------------------------------------
    def reset_proj(self) -> None:
        """Restore K×K to identity. Call between cells in offline-per-cell mode."""
        with torch.no_grad():
            self.proj.weight.copy_(self.proj_init)

    def reset_classifier(self, head_weight: torch.Tensor,
                         head_bias: torch.Tensor | None = None) -> None:
        """Restore classifier weights — e.g. between cells when sharing one shim."""
        with torch.no_grad():
            self.classifier.weight.copy_(head_weight)
            if head_bias is not None and self.classifier.bias is not None:
                self.classifier.bias.copy_(head_bias)
            self.classifier_weight_init.copy_(head_weight)

    def proj_frobenius(self) -> torch.Tensor:
        """‖proj.weight − I‖_F — CSA's anchor-to-identity penalty."""
        return torch.linalg.matrix_norm(
            self.proj.weight - self.proj_init, ord="fro"
        )

    def classifier_frobenius(self) -> torch.Tensor:
        """‖classifier.weight − W₀‖_F — LPA's anchor-to-B0 penalty."""
        return torch.linalg.matrix_norm(
            self.classifier.weight - self.classifier_weight_init, ord="fro"
        )

    # -------------------------------------------------------------------------
    # Construction
    # -------------------------------------------------------------------------
    @classmethod
    def from_artifacts(
        cls, artifacts: dict, *, device: str | torch.device = "cpu"
    ) -> "DCBMCondaShim":
        """Build from the dict returned by `persistence.load_cbm_artifacts`.

        Unrolls the sklearn `StandardScaler` into torch buffers; copies the
        B0 `LinearProbe` weights into our `classifier` head.
        """
        centroids = artifacts["centroids"].float()
        scaler = artifacts["scaler"]
        # sklearn StandardScaler stores .mean_ (K,) and .scale_ (K,) post-fit.
        scaler_mean = torch.from_numpy(scaler.mean_).float()
        scaler_scale = torch.from_numpy(scaler.scale_).float()

        head = artifacts["linear_head"]
        head_weight = head.linear.weight.detach().clone().float()
        head_bias = (
            head.linear.bias.detach().clone().float()
            if head.linear.bias is not None
            else None
        )

        model = cls(centroids, scaler_mean, scaler_scale, head_weight, head_bias)
        return model.to(device)
