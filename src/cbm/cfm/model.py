"""CFM stack + LAION global embedding in one forward (the CFM env env ONLY).

Drives the fork unedited. Build path copied from experiments/imagenet_cfm_gate/run_gate.py
(gate PASS 0.7814, job 7339225): upstream hydra config -> build_model -> last.pt heads ->
Matryoshka SAE via dictionary_learning.load_dictionary -> cfm.cfm.CFM.

Per batch x (B,3,224,224 in [0,1], no CLIP normalisation — MaskCLIP normalises inside):
  cfm_max = max over 14x14 patches of the DENSE post-ReLU SAE acts (encode(...)[2])  [B, 8192]
  laion_z = output of backbone.visual captured by a forward hook during the DINOiser's own
            backbone call (MaskClip.extract_feat -> open_clip CLIP.forward -> visual) =
            open_clip encode_image(OPENAI_NORMALIZE(x)), unnormalised                  [B, 512]
"""

from __future__ import annotations

import os
import importlib
import sys
import types
from pathlib import Path

import torch


def _shim_cfm_backbone_pkg():
    """Upstream cfm/clip_dinoiser_backbone/__init__.py (commit 5fb7540) climbs above the
    top-level package with `from ...clip_dinoiser_backbone.maskclip import *`. Register the
    package ourselves (same __path__ -> fork source used unedited) and replay the intended
    import order. Identical to run_gate._shim_cfm_backbone_pkg."""
    import cfm
    name = "cfm.clip_dinoiser_backbone"
    if name in sys.modules:
        return
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(Path(cfm.__file__).parent / "clip_dinoiser_backbone")]
    pkg.__package__ = name
    sys.modules[name] = pkg
    cfm.clip_dinoiser_backbone = pkg
    for sub in ("maskclip", "clip_dinoiser", "builder"):
        mod = importlib.import_module(f"{name}.{sub}")
        for k, v in vars(mod).items():
            if not k.startswith("_"):
                setattr(pkg, k, v)


class CFMLaion:
    def __init__(self, cfg: dict, device: str = "cuda"):
        sys.path.insert(0, os.environ.get("CFM_REPO", cfg["cfm_repo"]))
        _shim_cfm_backbone_pkg()
        from hydra import compose
        import cfm.utils  # noqa: F401  (hydra initialize() on the backbone configs)
        from cfm.cfm import CFM
        from cfm.clip_dinoiser_backbone.builder import build_model
        from dictionary_learning.utils import load_dictionary

        ckpt_dir = Path(cfg["ckpt_dir"])
        fe = build_model(compose(config_name=cfg["dinoiser_cfg"]).model, ["dummy"])
        check = torch.load(ckpt_dir / cfg["dinoiser_ckpt"], map_location="cpu", weights_only=False)
        res = fe.load_state_dict(check["model_state_dict"], strict=False)
        missing = [k for k in res.missing_keys if not k.startswith("clip_backbone.")]
        if missing or res.unexpected_keys:
            raise RuntimeError(f"DINOiser heads not loaded: {missing} / {res.unexpected_keys}")
        fe = fe.to(device).eval()
        ae, _ = load_dictionary(str(ckpt_dir / cfg["sae_dir"]), device)
        self.model = CFM(feature_extractor=fe, autoencoder=ae.eval(), apply_found=False,
                         device=device).eval()
        self.device = device
        self.maskclip = fe.clip_backbone
        self.visual = self.maskclip.backbone.visual
        self._z = None
        self.visual.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._z = out if torch.is_tensor(out) else out[0]

    def load_probe(self, cfg: dict) -> torch.Tensor:
        sd = torch.load(Path(cfg["ckpt_dir"]) / cfg["probe_ckpt"], map_location="cpu", weights_only=False)
        W = sd["model"]["weight"].float().to(self.device)
        assert W.shape == (1000, 8192), W.shape
        return W

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._z = None
        pooled_v = self.model.feature_extractor.get_pooled_feats(x)
        flat = pooled_v.flatten(start_dim=2).permute(0, 2, 1)
        self.last_p = flat.float().mean(1)   # STAGE_P: spatial mean of the DINOiser features the SAE encodes (2026-10-13)
        _, _, dense = self.model.autoencoder.encode(flat, return_active=True, use_threshold=True)
        self.last_m = dense.float().mean(1)   # STAGE_M: token mean of the SAE codes whose spatial max is cfm_max (2026-10-14)
        z = self._z
        assert z is not None and z.shape == (x.shape[0], 512), None if z is None else z.shape
        return dense.max(dim=1)[0], z.float()

    @torch.no_grad()
    def selftest(self, x: torch.Tensor) -> dict:
        """hook z == encode_image of (a) the wrapped backbone and (b) a fresh open_clip
        ViT-B-16/laion2b_s34b_b88k with its OWN preprocess normalisation; cfm_max ==
        CFM.get_aggregated_concept_activations(max, use_threshold=False) semantics."""
        import open_clip
        from torchvision import transforms as T
        cfm_max, z = self(x)
        z_wrapped = self.maskclip.backbone.encode_image(self.maskclip.clip_T(x)).float()
        fresh, _, pre = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
        fresh = fresh.to(self.device).eval()
        norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
        z_fresh = fresh.encode_image(norm(x)).float()
        del fresh
        cos = torch.nn.functional.cosine_similarity
        return {
            "z_vs_wrapped_maxabs": (z - z_wrapped).abs().max().item(),
            "z_vs_fresh_min_cos": cos(z, z_fresh, dim=1).min().item(),
            "z_vs_fresh_maxabs": (z - z_fresh).abs().max().item(),
            "fresh_norm_mean": list(norm.mean), "fresh_norm_std": list(norm.std),
            "cfm_max_nonzero_mean": (cfm_max > 0).sum(1).float().mean().item(),
        }


def to_tensor_batch(arr) -> torch.Tensor:
    """uint8 NHWC -> float [0,1] NCHW with the gate preprocess (Resize 224 bicubic ->
    CenterCrop 224 -> ToTensor). 224x224 inputs: Resize/CenterCrop are identities (PIL
    returns a copy for same-size resize), so the tensor is built directly (== ToTensor)."""
    import numpy as np
    arr = np.ascontiguousarray(arr)
    if arr.shape[1:3] == (224, 224):
        return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255)
    from PIL import Image
    from torchvision import transforms as T
    tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                    T.CenterCrop(224), T.ToTensor()])
    return torch.stack([tf(Image.fromarray(a)) for a in arr])
