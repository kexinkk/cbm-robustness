"""GradCAM-on-CLIP-ViT-B/16 attribution to DCBM concept activations.

For a single image x and target concept k, attributes the *pre-softmax* concept
score $\\bar{a}_k(x) = \\langle f(x), c_k \\rangle / \\|c_k\\|^2$ to the input
image's spatial patches via gradients on the last ViT block's patch tokens.

CLIP ViT-B/16 geometry:
    input 224×224 → conv1 16×16 stride 16 → 14×14 = 196 patches
    + 1 CLS token = 197 tokens; hidden dim 768; 12 transformer blocks.

Output: (14, 14) attribution map, post-ReLU. Caller upsamples to image size.

Pre-softmax target rationale (PLAN §1.2):
    The post-softmax over K shrinks per-concept gradients uniformly across all
    centroids and washes out the concept-specific signal. The pre-softmax raw
    score is a single inner product per concept — gradients trace cleanly back
    to the patch tokens.

Layer-target (resblocks[-2] = block 10 of 12):
    The visual encoder's output is `x[:, 0] @ proj` — only the CLS token feeds
    forward. Therefore patch-token gradients at the *last* block's output are
    structurally zero (no path to the loss). Hooking the second-to-last block
    gives us patch tokens that still influence CLS via the last block's
    attention — non-zero gradients, GradCAM math works as written.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class DCBMGradCAM:
    """GradCAM attribution for one (concept_idx) target on the DCBM pre-softmax.

    Usage:
        cam = DCBMGradCAM(clip_model, centroids, device='cuda')
        heatmap = cam(image_tensor, concept_idx=42)   # (14, 14) torch.Tensor
        upsampled = cam.upsample(heatmap, size=224)   # (224, 224)

    `centroids` is the K × 512 frozen bank from
    `data/checkpoints/<dataset>_baseline/centroids.pt`. The model is the full
    CLIP wrapper; we use `model.visual` for ViT access and `encode_image` for
    the projection to 512-d.
    """

    def __init__(
        self,
        clip_model,
        centroids: torch.Tensor,
        *,
        device: str | torch.device = "cuda",
    ):
        self.model = clip_model
        self.visual = clip_model.visual
        self.device = device
        self.centroids = centroids.to(device).float()
        # K × 1 — used to normalize each concept's raw inner product.
        self.norms_sq = (self.centroids ** 2).sum(dim=1, keepdim=False).to(device)

        # Hook resblocks[-2] (second-to-last block, block 10 of 12). The last
        # block's *output* patch tokens have zero gradient — only its CLS feeds
        # the projection — so we attribute to the input to the last block, which
        # is exactly the second-to-last block's output.
        self._target_block = self.visual.transformer.resblocks[-2]
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self._target_block.register_forward_hook(self._save_activation)
        self._bwd_handle = self._target_block.register_full_backward_hook(self._save_gradient)

    # ------------------------------------------------------------------ hooks
    def _save_activation(self, module, inp, out) -> None:
        # CLIP uses (seq, batch, dim) ordering; out is the post-block residual.
        # Retain grad for backward pass.
        self._activations = out

    def _save_gradient(self, module, grad_in, grad_out) -> None:
        # grad_out is a tuple; first element is the gradient wrt the block's output.
        self._gradients = grad_out[0]

    # ------------------------------------------------------------------ main
    def __call__(self, image_tensor: torch.Tensor, *, concept_idx: int | None = None,
                 target: torch.Tensor | None = None,
                 method: str = "gradinput") -> torch.Tensor:
        """Compute the attribution heatmap.

        One of `concept_idx` or `target` must be supplied:
        - `concept_idx`: attribute the pre-softmax raw concept score
          $\\langle z, c_k \\rangle / \\|c_k\\|^2$ — concept-side attribution.
        - `target`: a callable `target(z) -> scalar tensor` that derives any
          differentiable scalar from the CLIP embedding `z` (e.g. a class
          logit through scaler+head). Used for class-side attribution
          baselines and for top-positive-contribution concept picks.

        Returns:
            (14, 14) tensor on cpu — post-ReLU, not normalized.
        """
        if image_tensor.dim() != 4 or image_tensor.shape[1] != 3:
            raise ValueError(f"image_tensor must be (1,3,H,W); got {tuple(image_tensor.shape)}")
        if image_tensor.shape[0] != 1:
            raise NotImplementedError("batch > 1 not supported in pilot")
        if (concept_idx is None) == (target is None):
            raise ValueError("supply exactly one of concept_idx | target")

        # Forward — produce z (1, 512) via the visual encoder.
        self.model.zero_grad()
        z = self.visual(image_tensor.to(self.device).type(self.visual.conv1.weight.dtype))
        z = z.float()  # CLIP returns half on cuda by default

        if concept_idx is not None:
            c_k = self.centroids[concept_idx]
            norm_sq_k = self.norms_sq[concept_idx]
            scalar = ((z @ c_k) / norm_sq_k).squeeze()
        else:
            scalar = target(z).squeeze()

        # Backward — populates self._gradients via the registered hook.
        scalar.backward()
        if self._activations is None or self._gradients is None:
            raise RuntimeError("hooks did not fire; check CLIP version compatibility")

        # Reshape (seq=197, batch=1, dim=768) → drop CLS → (196, 768).
        A = self._activations.float()           # (197, 1, 768)
        G = self._gradients.float()             # (197, 1, 768)
        A_patches = A[1:, 0, :]                  # (196, 768)
        G_patches = G[1:, 0, :]                  # (196, 768)

        # Aggregation method:
        #   "gradcam"      — classical: α_d = mean_p (∂target/∂A_{d,p}); then
        #                    CAM_p = ReLU( Σ_d α_d · A_{d,p} ). Patch-averaged
        #                    gradient. Works well for CNNs; for ViTs the
        #                    cross-patch averaging loses spatial resolution and
        #                    can yield reversed-looking maps for raw concept
        #                    attribution (image-dependent attention dominates).
        #   "gradinput"    — element-wise: CAM_p = ReLU( Σ_d A_{d,p} · G_{d,p} ).
        #                    Per-patch per-channel multiply, retains spatial
        #                    gradient variation. Often cleaner for ViTs.
        #   "abs_gradinput" — same but |·| instead of ReLU; surfaces both
        #                    positive and negative contributions (useful when
        #                    target sign is ambiguous).
        if method == "gradcam":
            alpha = G_patches.mean(dim=0)                                  # (768,)
            pre = (A_patches * alpha[None, :]).sum(dim=1)                  # (196,)
            cam_flat = F.relu(pre)
        elif method == "gradinput":
            pre = (A_patches * G_patches).sum(dim=1)                       # (196,)
            cam_flat = F.relu(pre)
        elif method == "abs_gradinput":
            pre = (A_patches * G_patches).sum(dim=1)
            cam_flat = pre.abs()
        else:
            raise ValueError(f"unknown method: {method!r}")

        self.last_pre_relu_stats = (float(pre.min()), float(pre.max()))
        cam = cam_flat.view(14, 14).detach().cpu()
        return cam

    # ------------------------------------------------------------------ utility
    @staticmethod
    def upsample(cam: torch.Tensor, size: int = 224) -> torch.Tensor:
        """Bilinear upsample a (h, w) attribution map to (size, size).

        Min-max normalised to [0, 1] for visualisation overlay.
        """
        x = cam[None, None, :, :].float()  # (1, 1, h, w)
        up = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        up = up[0, 0]
        m, M = float(up.min()), float(up.max())
        if M > m:
            up = (up - m) / (M - m)
        return up

    def close(self) -> None:
        """Remove forward/backward hooks. Call when done with this CAM."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def dcbm_gradcam(
    image_tensor: torch.Tensor,
    *,
    concept_idx: int,
    clip_model,
    centroids: torch.Tensor,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """One-shot functional wrapper. For repeated use prefer the class form
    (avoids re-registering hooks per call)."""
    cam = DCBMGradCAM(clip_model, centroids, device=device)
    try:
        return cam(image_tensor, concept_idx=concept_idx)
    finally:
        cam.close()
