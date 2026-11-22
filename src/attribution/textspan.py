"""TextSpan-decomposition attribution — per-(layer, head, source-patch)
direct contribution to the CLIP CLS-token output, projected into the
joint 512-d space and inner-producted with a concept centroid.

Reference:
    Gandelsman, Efros & Steinhardt (ICLR 2024) — "Interpreting CLIP's
    Image Representation via Text-Based Decomposition." arxiv 2310.05916.
    Reference implementation: https://github.com/yossigandelsman/clip_text_span
    (their `PRSLogger` in `prs_hook.py`).

Algorithm (single forward, no backward):

    Let z_CLS = ln_post(r_CLS) @ W_proj   ∈ R^512  (CLIP image embedding).

    The residual stream r_CLS ∈ R^768 is a *linear sum* over:
        - the initial CLS token (ln_pre + class_embedding + pos_embed[0]);
        - per-(layer l, head h, source patch p) attention contributions
          c_{l,h,p} = attn_l[CLS, p, h] · (v_l[p, h] @ W_O_h^{l}) ∈ R^768;
        - per-layer attention bias terms (one b_l ∈ R^768);
        - per-layer MLP contributions m_l ∈ R^768 (we capture per-layer
          MLP[CLS] but do not further decompose them; they appear in r_CLS
          but carry no per-patch information that survives MLP nonlinearity).

    LN_post is element-wise affine after the mean/std normalisation. We
    capture mean(r_CLS) and std(r_CLS) from the actual forward, then
    distribute the LN linearly across the N = 2·L+1 summands per the
    Gandelsman PRSLogger convention:

        post_ln(summand_i) = (summand_i - mean/N) * γ / std + β/N
        post_ln(r_CLS)     = Σ_i post_ln(summand_i)              (exact)

    Project: contribution_joint_i = post_ln(summand_i) @ W_proj  ∈ R^512.

    Per-patch heatmap for concept k:
        H_k(p) = Σ_{l, h} <contribution_joint_{l,h,p}, c_k> / ||c_k||^2
            ∈ R^14×14 (after reshaping patches 1..196).

    The CLS-source row (p=0) and the MLP / bias / initial summands are
    accumulated into a scalar baseline term tracked for diagnostics.

Compute: 1 forward pass per image; LN linearisation is O(L·H·P·D) FLOPs
post-hoc. ~196× cheaper than causal occlusion (197 forwards per image).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import torch


@dataclass
class TextSpanDecomposition:
    """Per-(layer, head, source-patch) joint-space contributions for one image.

    Shapes for CLIP ViT-B/16 at 224x224 input (L=12, H=12, T=197, D=768, D_joint=512):
        per_patch_contrib   (L, H, P=196, D_joint=512)  — patches 1..196 only.
        cls_source_contrib  (L, H, D_joint=512)         — attention from CLS to CLS.
        baseline_joint      (D_joint=512,)              — residual + MLP + bias + initial.
        post_ln_mean        scalar                      — mean(r_CLS) captured at forward.
        post_ln_std         scalar                      — std(r_CLS) captured at forward.

    Recompute the *exact* image embedding:
        z_CLS == per_patch_contrib.sum((0,1,2)) + cls_source_contrib.sum((0,1)) + baseline_joint
    (verified up to fp32 noise floor in textspan_smoke).
    """

    per_patch_contrib: torch.Tensor
    cls_source_contrib: torch.Tensor
    baseline_joint: torch.Tensor
    post_ln_mean: float
    post_ln_std: float
    n_layers_used: int


@dataclass
class _CapturedBlock:
    attn_weights: torch.Tensor  # (B, H, T, T)
    values:       torch.Tensor  # (B, H, T, Dh)
    attn_out:     torch.Tensor  # (T, B, D)  — output of attention, pre-residual
    mlp_out:      torch.Tensor = field(default=None)  # (T, B, D) — output of mlp


class TextSpanAttribution:
    """Per-patch concept-attribution via Gandelsman-style residual-stream decomposition.

    Usage:

        attr = TextSpanAttribution(clip_model, centroids, device='cuda')
        decomp = attr.decompose(image_tensor)              # one forward, captures all
        heatmap_14 = attr.heatmap_for_concept(decomp, k=42)
        heatmap_224 = attr.upsample(heatmap_14)
        attr.close()  # CRITICAL — restores original CLIP block methods

    `decompose` is the expensive step (one CLIP forward + LN linearisation);
    `heatmap_for_concept` is O(P·D_joint) per concept — many concepts can be
    served from one decomposition without re-running CLIP.
    """

    def __init__(
        self,
        clip_model,
        centroids: torch.Tensor,
        *,
        device: str | torch.device = "cuda",
        layer_range: tuple[int, int] | None = None,
    ):
        self.model = clip_model
        self.visual = clip_model.visual
        self.device = device
        self.centroids = centroids.to(device).float()
        self.norms_sq = (self.centroids ** 2).sum(dim=1)
        self.layer_range = layer_range  # (start, end_inclusive) or None for all

        self._captured: list[_CapturedBlock] = []
        self._restore: list[tuple] = []
        self._mlp_restore: list[tuple] = []
        self._ln_post_input: list[torch.Tensor] = []
        self._ln_post_hook = None
        self._patch_blocks()
        self._patch_ln_post()

    # ----------------------------------------------------------------- patches
    def _patch_blocks(self) -> None:
        """Replace each block.attention with a manual MHA that captures
        attn_weights (B, H, T, T) and per-head value vectors (B, H, T, Dh).
        Also wraps the block's mlp to capture its output."""
        for block in self.visual.transformer.resblocks:
            original_attn = block.attention
            self._restore.append((block, original_attn))
            cap = _CapturedBlock(attn_weights=None, values=None, attn_out=None)
            self._captured.append(cap)

            def make_attn_patched(blk, cap):
                def patched(x: torch.Tensor) -> torch.Tensor:
                    attn_mask = blk.attn_mask
                    if attn_mask is not None:
                        attn_mask = attn_mask.to(dtype=x.dtype, device=x.device)
                    out, weights, v = _mha_forward_capture_with_v(
                        blk.attn, x, attn_mask=attn_mask,
                    )
                    cap.attn_weights = weights.detach()
                    cap.values = v.detach()
                    cap.attn_out = out.detach()
                    return out
                return patched

            block.attention = make_attn_patched(block, cap)

            # Wrap the mlp to capture its output (per-token pre-residual).
            original_mlp_forward = block.mlp.forward
            self._mlp_restore.append((block.mlp, original_mlp_forward))

            def make_mlp_patched(cap, orig):
                def patched(x: torch.Tensor) -> torch.Tensor:
                    out = orig(x)
                    cap.mlp_out = out.detach()
                    return out
                return patched

            block.mlp.forward = make_mlp_patched(cap, original_mlp_forward)

    def _patch_ln_post(self) -> None:
        """Register a forward-pre-hook on visual.ln_post to capture its
        input (the pre-LN CLS residual stream r_CLS ∈ R^B×D)."""
        captured = self._ln_post_input

        def hook(module, inputs):
            x = inputs[0]
            captured.append(x.detach())

        self._ln_post_hook = self.visual.ln_post.register_forward_pre_hook(hook)

    def close(self) -> None:
        """Restore original CLIP block methods. ALWAYS call when done."""
        for block, original_attn in self._restore:
            block.attention = original_attn
        for mlp, original_forward in self._mlp_restore:
            mlp.forward = original_forward
        self._restore.clear()
        self._mlp_restore.clear()
        if self._ln_post_hook is not None:
            self._ln_post_hook.remove()
            self._ln_post_hook = None
        self._captured.clear()
        self._ln_post_input.clear()

    # ----------------------------------------------------------------- main
    @torch.no_grad()
    def decompose(self, image_tensor: torch.Tensor) -> TextSpanDecomposition:
        """Forward one image; return TextSpanDecomposition for it.

        Args:
            image_tensor: (1, 3, 224, 224) preprocessed input (CLIP normalisation).
        """
        if image_tensor.dim() != 4 or image_tensor.shape[1] != 3:
            raise ValueError(f"image_tensor must be (1,3,H,W); got {tuple(image_tensor.shape)}")
        if image_tensor.shape[0] != 1:
            raise NotImplementedError("batch > 1 not supported")

        # Clear per-image captures.
        for cap in self._captured:
            cap.attn_weights = cap.values = cap.attn_out = cap.mlp_out = None
        self._ln_post_input.clear()

        dtype = self.visual.conv1.weight.dtype
        z = self.visual(image_tensor.to(self.device).type(dtype))  # (1, D_joint=512)
        z = z.float()

        if not self._ln_post_input:
            raise RuntimeError("ln_post forward hook did not fire")
        r_CLS_pre_ln = self._ln_post_input[0].float()  # (1, D=768)
        assert r_CLS_pre_ln.shape[-1] == self.visual.ln_post.weight.shape[0]

        # Statistics that LN_post uses (matches nn.LayerNorm internals).
        mean = r_CLS_pre_ln.mean(dim=-1, keepdim=True)                            # (1, 1)
        var = r_CLS_pre_ln.var(dim=-1, unbiased=False, keepdim=True)              # (1, 1)
        eps = self.visual.ln_post.eps if hasattr(self.visual.ln_post, "eps") else 1e-5
        std = torch.sqrt(var + eps)                                                # (1, 1)
        gamma = self.visual.ln_post.weight.detach().float().to(self.device)        # (D,)
        beta = self.visual.ln_post.bias.detach().float().to(self.device)           # (D,)
        W_proj = self.visual.proj.detach().float().to(self.device)                 # (D, D_joint)

        L = len(self._captured)
        n_intermediates = 2 * L + 1  # L attn + L mlp + 1 initial(ln_pre)
        # Selectable layer range — for "late layers only" probe variant.
        layer_range = self.layer_range or (0, L - 1)
        l_start, l_end = layer_range
        assert 0 <= l_start <= l_end < L

        D_joint = int(W_proj.shape[1])

        # ----- (a) per-(layer, head, source-patch) attention contributions -----
        # attn_weights[l] (1, H, T, T); we take CLS row -> (1, H, T)
        # values[l]      (1, H, T, Dh) per source patch.
        # out_proj per-head slice: (D, Dh) = W_O[:, h*Dh:(h+1)*Dh].
        # c_{l,h,p} ∈ R^D=768 = attn_l[0, h, p] * (v_l[0, h, p] @ W_O_h^T)
        D = int(gamma.shape[0])
        H = self._captured[0].attn_weights.shape[1]
        T = self._captured[0].attn_weights.shape[-1]
        Dh = D // H
        P = T - 1  # 196 source patches (excluding CLS source = 0)

        per_patch_residual = torch.zeros((L, H, P, D), device=self.device, dtype=torch.float32)
        cls_source_residual = torch.zeros((L, H, D), device=self.device, dtype=torch.float32)
        attn_bias_per_layer = torch.zeros((L, D), device=self.device, dtype=torch.float32)

        for l, cap in enumerate(self._captured):
            block = self.visual.transformer.resblocks[l]
            W_O = block.attn.out_proj.weight.detach().float().to(self.device)   # (D, D)
            b_O = block.attn.out_proj.bias.detach().float().to(self.device)     # (D,)
            attn = cap.attn_weights.float()[0]                                  # (H, T, T)
            v = cap.values.float()[0]                                           # (H, T, Dh)
            cls_row = attn[:, 0, :]                                             # (H, T)

            for h in range(H):
                W_O_h = W_O[:, h * Dh:(h + 1) * Dh]                             # (D, Dh)
                # Per-source-token contribution: weight (T,) * (v @ W_O_h^T)  (T, D)
                vh_proj = v[h] @ W_O_h.t()                                      # (T, D)
                contrib = cls_row[h].unsqueeze(-1) * vh_proj                    # (T, D)
                cls_source_residual[l, h] = contrib[0]                          # source patch = CLS
                per_patch_residual[l, h] = contrib[1:]                          # source patches 1..P

            # The out_proj bias adds once per *output* token; for CLS-output the
            # contribution is `+ b_O`. We accumulate as a "baseline" residual term.
            attn_bias_per_layer[l] = b_O

        # ----- (b) per-layer MLP contribution at CLS (kept as baseline) -----
        mlp_residual = torch.zeros((L, D), device=self.device, dtype=torch.float32)
        for l, cap in enumerate(self._captured):
            mlp_residual[l] = cap.mlp_out.float()[0, 0]  # (T=0, B=0, D)

        # ----- (c) initial CLS token (ln_pre + class_embedding + pos[0]) -----
        # We did not hook this; recover as (r_CLS - all summands so far).
        sum_attn_per_layer = per_patch_residual.sum(dim=(1, 2)) + cls_source_residual.sum(dim=1)  # (L, D)
        accumulated = sum_attn_per_layer.sum(dim=0) + attn_bias_per_layer.sum(dim=0) + mlp_residual.sum(dim=0)
        initial_residual = r_CLS_pre_ln[0] - accumulated  # (D,)

        # ----- (d) LN linearisation: distribute mean and beta over N summands -----
        # post_ln(s) = (s - mean/N) * γ / std + β/N
        # then proj to joint space: contrib_joint = post_ln(s) @ W_proj
        mean_per_summand = mean.squeeze() / n_intermediates           # scalar
        beta_per_summand = beta / n_intermediates                     # (D,)

        def _post_ln_then_proj(s: torch.Tensor) -> torch.Tensor:
            """s shape: (..., D) → returns (..., D_joint)."""
            mean_corrected = s - mean_per_summand                     # broadcasts
            scaled = mean_corrected * gamma / std.squeeze()           # std is (1,1) -> scalar
            return (scaled + beta_per_summand) @ W_proj

        # Apply layer range filter for "late layers only" variants.
        per_patch_joint = torch.zeros((L, H, P, D_joint), device=self.device, dtype=torch.float32)
        cls_source_joint = torch.zeros((L, H, D_joint), device=self.device, dtype=torch.float32)
        for l in range(l_start, l_end + 1):
            per_patch_joint[l] = _post_ln_then_proj(per_patch_residual[l])
            cls_source_joint[l] = _post_ln_then_proj(cls_source_residual[l])

        # Baseline = initial + MLP + attn_bias contributions in joint space, all layers.
        baseline_residual = initial_residual + attn_bias_per_layer.sum(dim=0) + mlp_residual.sum(dim=0)
        # The baseline contributes (2*L) terms (L attn-biases + L mlps + 1 initial -- but per
        # Gandelsman the bias is folded into the attn count, so this is N - L*H*T-ish; we just
        # compute it as one lump after LN linearisation by treating it as N - (selected per-patch terms)
        # summands. Simplification: compute post_ln(r_CLS) once exactly, subtract the per-patch + cls
        # contributions, get the baseline by difference.
        z_exact = self._post_ln_then_proj_full(r_CLS_pre_ln[0], gamma, beta, mean.squeeze(), std.squeeze(), W_proj)
        baseline_joint = z_exact - per_patch_joint.sum(dim=(0, 1, 2)) - cls_source_joint.sum(dim=(0, 1))

        # Sanity: z_exact should equal z (the actual encode_image output) up to fp32 noise.
        # We don't enforce here; the smoke test in run_textspan_probe.py will.

        n_layers_used = (l_end - l_start + 1)
        return TextSpanDecomposition(
            per_patch_contrib=per_patch_joint.cpu(),
            cls_source_contrib=cls_source_joint.cpu(),
            baseline_joint=baseline_joint.cpu(),
            post_ln_mean=float(mean.item()),
            post_ln_std=float(std.item()),
            n_layers_used=n_layers_used,
        )

    @staticmethod
    def _post_ln_then_proj_full(r: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
                                mean: torch.Tensor, std: torch.Tensor,
                                W_proj: torch.Tensor) -> torch.Tensor:
        """One-shot LN_post + projection for the full r_CLS; used for baseline."""
        return ((r - mean) * gamma / std + beta) @ W_proj

    # ----------------------------------------------------------------- heatmap
    @torch.no_grad()
    def heatmap_for_concept(
        self,
        decomp: TextSpanDecomposition,
        concept_idx: int,
        *,
        layers: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Return the (14, 14) per-patch concept heatmap H_k(p).

        H_k(p) = Σ_{l, h} <per_patch_contrib[l, h, p], c_k> / ||c_k||²

        If `layers` is provided (subset of layer indices), aggregate only those.
        """
        c_k = self.centroids[concept_idx].cpu()                          # (D_joint,)
        norm_sq_k = float(self.norms_sq[concept_idx].item())
        per_patch = decomp.per_patch_contrib                             # (L, H, P, D_joint)
        if layers is not None:
            per_patch = per_patch[list(layers)]
        # Inner product with c_k:
        # contrib_scalar[l, h, p] = <per_patch[l, h, p], c_k>
        # Sum over l, h → H_k(p).
        contrib = (per_patch @ c_k) / norm_sq_k                          # (L, H, P)
        h_p = contrib.sum(dim=(0, 1))                                    # (P=196,)
        return h_p.reshape(14, 14)

    @torch.no_grad()
    def concept_activation_from_decomp(
        self,
        decomp: TextSpanDecomposition,
        concept_idx: int,
    ) -> float:
        """Reconstruct the (pre-softmax) concept-similarity raw_a_k = <z, c_k>/||c_k||²
        from the decomposition. Useful for verifying numerical fidelity."""
        c_k = self.centroids[concept_idx].cpu()
        norm_sq_k = float(self.norms_sq[concept_idx].item())
        per_patch_contrib = float((decomp.per_patch_contrib @ c_k).sum())
        cls_src_contrib = float((decomp.cls_source_contrib @ c_k).sum())
        baseline_contrib = float(decomp.baseline_joint @ c_k)
        return (per_patch_contrib + cls_src_contrib + baseline_contrib) / norm_sq_k

    # ----------------------------------------------------------------- utility
    @staticmethod
    def upsample(cam: torch.Tensor, size: int = 224) -> torch.Tensor:
        """Bilinear upsample to (size, size); min-max normalise to [0, 1]."""
        x = cam[None, None, :, :].float()
        up = torch.nn.functional.interpolate(x, size=(size, size),
                                             mode="bilinear", align_corners=False)
        up = up[0, 0]
        m, M = float(up.min()), float(up.max())
        if M > m:
            up = (up - m) / (M - m)
        return up


# -----------------------------------------------------------------------------
# Manual MHA forward — re-implements nn.MultiheadAttention so we can capture
# BOTH the attention weights AND the per-head value vectors. Equivalent
# numerics to nn.MultiheadAttention with the same in_proj/out_proj parameters.
# Adapted from gae.py::_mha_forward_capture with the addition of returning v.
# -----------------------------------------------------------------------------
@torch.no_grad()
def _mha_forward_capture_with_v(
    mha: torch.nn.MultiheadAttention,
    x: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Self-attention forward returning (out, attn_weights, v).

    Args:
        mha: nn.MultiheadAttention module.
        x: (T, B, D) input.
        attn_mask: optional (T, T) additive mask.

    Returns:
        out:          (T, B, D) attention output, post out_proj (incl. bias).
        attn_weights: (B, H, T, T) per-head softmax weights.
        v:            (B, H, T, Dh) per-head value vectors.
    """
    if not mha._qkv_same_embed_dim:
        raise NotImplementedError("non-shared QKV not supported")
    T, B, D = x.shape
    H = mha.num_heads
    Dh = D // H
    scale = 1.0 / math.sqrt(Dh)

    qkv = torch.nn.functional.linear(x, mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)

    def _bht(t: torch.Tensor) -> torch.Tensor:
        return t.view(T, B, H, Dh).permute(1, 2, 0, 3).contiguous()
    q, k, v = _bht(q), _bht(k), _bht(v)

    scores = torch.matmul(q * scale, k.transpose(-2, -1))
    if attn_mask is not None:
        scores = scores + attn_mask
    attn_weights = torch.softmax(scores, dim=-1)

    attn_out = torch.matmul(attn_weights, v)
    attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(T, B, D)
    out = torch.nn.functional.linear(attn_out, mha.out_proj.weight, mha.out_proj.bias)
    return out, attn_weights, v
