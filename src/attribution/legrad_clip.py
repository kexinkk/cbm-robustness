"""LeGrad (Bousselham et al., ICCV'25, arXiv 2404.03214) for OpenAI-`clip` ViTs,
for ANY direction v in the joint embedding space (a concept centroid, an
LF-CBM projection row, a PCBM text vector, a class text embedding).

Port of the reference `compute_legrad_clip` (github.com/WalBouss/LeGrad,
legrad/wrapper.py) onto the `clip` package model that produced our cached z,
so maps and cached embeddings come from the same weights and preprocessing:
  * layers: from `start_layer` (reference default -2 → last two blocks) to the end;
  * per layer l: f_l = normalize(ln_post(mean_tokens(x_l)) @ proj), s_l = <f_l, v>;
  * ∂s_l/∂A_l (A_l = that block's post-softmax attention), ReLU,
    mean over heads, mean over query rows, drop the CLS column → 14×14;
  * maps summed over layers, then min-max normalized per map.
One image copy per direction, so a batch carries (image, direction) pairs.

`encode` reproduces `model.encode_image` exactly (gate: cos vs cached z).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def to_tensor(images_uint8_NHWC: np.ndarray, device: str) -> torch.Tensor:
    """224×224 uint8 → CLIP-normalized float tensor (== clip preprocess on a 224 input)."""
    x = torch.from_numpy(np.ascontiguousarray(images_uint8_NHWC)).permute(0, 3, 1, 2).float().div(255)
    m = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    s = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    return ((x - m) / s).to(device)


def _attn(block, x):
    """Manual MHA of a clip ResidualAttentionBlock on ln_1(x); returns (out, A)."""
    mha = block.attn
    L, B, D = x.shape
    h = mha.num_heads
    q, k, v = F.linear(block.ln_1(x), mha.in_proj_weight, mha.in_proj_bias).chunk(3, dim=-1)
    q = q.reshape(L, B * h, D // h).transpose(0, 1) * (D // h) ** -0.5
    k = k.reshape(L, B * h, D // h).transpose(0, 1)
    v = v.reshape(L, B * h, D // h).transpose(0, 1)
    A = torch.softmax(q @ k.transpose(1, 2), dim=-1)                 # [B*h, L, L]
    o = (A @ v).transpose(0, 1).reshape(L, B, D)
    return F.linear(o, mha.out_proj.weight, mha.out_proj.bias), A


class LeGradCLIP:
    def __init__(self, model, start_layer: int = -2):
        self.model = model.float().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.vis = self.model.visual
        n = len(self.vis.transformer.resblocks)
        self.start = start_layer if start_layer >= 0 else n + start_layer

    def _stem(self, x):
        v = self.vis
        x = v.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], device=x.device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
        return v.ln_pre(x).permute(1, 0, 2)                             # LND

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Equals model.encode_image(x) (fp32)."""
        h = self._stem(x)
        for blk in self.vis.transformer.resblocks:
            a, _ = _attn(blk, h)
            h = h + a
            h = h + blk.mlp(blk.ln_2(h))
        return self.vis.ln_post(h.permute(1, 0, 2)[:, 0, :]) @ self.vis.proj

    @torch.no_grad()
    def encode_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(z [N,512] == encode_image, patch tokens [N,196,512] = ln_post(tokens) @ proj)
        (added 2026-10-03 for LCBM's frozen feature map)."""
        h = self._stem(x)
        for blk in self.vis.transformer.resblocks:
            a, _ = _attn(blk, h)
            h = h + a
            h = h + blk.mlp(blk.ln_2(h))
        t = self.vis.ln_post(h.permute(1, 0, 2)) @ self.vis.proj               # [N,197,512]
        return t[:, 0], t[:, 1:]

    def maps(self, x: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        """x [N,3,224,224], dirs [N,512] (one direction per row; row i explains
        image i along dirs[i]). Returns min-max normalized maps [N,14,14]."""
        dirs = F.normalize(dirs.float(), dim=-1)
        blocks = self.vis.transformer.resblocks
        with torch.no_grad():
            h = self._stem(x)
            for blk in blocks[: self.start]:
                a, _ = _attn(blk, h)
                h = h + a
                h = h + blk.mlp(blk.ln_2(h))
        h = h.detach().requires_grad_(True)     # params are frozen: graph starts here
        attns, feats = [], []
        with torch.enable_grad():
            for blk in blocks[self.start:]:
                a, A = _attn(blk, h)
                h = h + a
                h = h + blk.mlp(blk.ln_2(h))
                attns.append(A)
                feats.append(h)
            N, nh = x.shape[0], blocks[0].attn.num_heads
            g = int(round((h.shape[0] - 1) ** 0.5))
            acc = torch.zeros(N, g, g, device=x.device)
            for A, f in zip(attns, feats):
                img = F.normalize(self.vis.ln_post(f.mean(dim=0)) @ self.vis.proj, dim=-1)
                s = (img * dirs).sum()
                grad = torch.autograd.grad(s, A, retain_graph=True)[0].clamp_min(0)
                rel = grad.reshape(N, nh, *grad.shape[1:]).mean(1).mean(1)[:, 1:]
                acc += rel.reshape(N, g, g)
        mn = acc.flatten(1).min(1).values.view(N, 1, 1)
        mx = acc.flatten(1).max(1).values.view(N, 1, 1)
        return ((acc - mn) / (mx - mn + 1e-12)).detach()

    def maps_fn(self, x: torch.Tensor, score_fn) -> torch.Tensor:
        """LeGrad for an arbitrary per-image score (added 2026-10-24, RQ2 R2-1: local CBMs read patch
        tokens, not z). score_fn(t) -> [N], t = ln_post(layer-l residual stream) [N,L,768] (pre-proj),
        i.e. the model's own head applied to every layer from start_layer on, as LeGrad does with
        ln_post @ proj for CLIP. Same gradient rule and normalization as `maps`."""
        blocks = self.vis.transformer.resblocks
        with torch.no_grad():
            h = self._stem(x)
            for blk in blocks[: self.start]:
                a, _ = _attn(blk, h)
                h = h + a
                h = h + blk.mlp(blk.ln_2(h))
        h = h.detach().requires_grad_(True)
        attns, feats = [], []
        with torch.enable_grad():
            for blk in blocks[self.start:]:
                a, A = _attn(blk, h)
                h = h + a
                h = h + blk.mlp(blk.ln_2(h))
                attns.append(A)
                feats.append(h)
            N, nh = x.shape[0], blocks[0].attn.num_heads
            g = int(round((h.shape[0] - 1) ** 0.5))
            acc = torch.zeros(N, g, g, device=x.device)
            for A, f in zip(attns, feats):
                s = score_fn(self.vis.ln_post(f.permute(1, 0, 2))).sum()
                grad = torch.autograd.grad(s, A, retain_graph=True)[0].clamp_min(0)
                rel = grad.reshape(N, nh, *grad.shape[1:]).mean(1).mean(1)[:, 1:]
                acc += rel.reshape(N, g, g)
        mn = acc.flatten(1).min(1).values.view(N, 1, 1)
        mx = acc.flatten(1).max(1).values.view(N, 1, 1)
        return ((acc - mn) / (mx - mn + 1e-12)).detach()

    @torch.no_grad()
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """ln_post(final residual stream) [N,197,768], pre-proj (= open_clip output_tokens, CLS first)."""
        h = self._stem(x)
        for blk in self.vis.transformer.resblocks:
            a, _ = _attn(blk, h)
            h = h + a
            h = h + blk.mlp(blk.ln_2(h))
        return self.vis.ln_post(h.permute(1, 0, 2))

    @torch.no_grad()
    def surgery_tokens(self, x: torch.Tensor, n_last: int = 6) -> torch.Tensor:
        """CLIP Surgery architecture surgery (Li et al., arXiv 2304.05653; added 2026-10-24, RQ2 R2-4).
        From block -n_last on a second path runs value-value self-attention and skips the FFN; the
        original path continues unchanged. Returns ln_post tokens [N,197,768] (pre-proj): patches from
        the v-v path, CLS from the original path (as the reference implementation)."""
        blocks = self.vis.transformer.resblocks
        h = self._stem(x)
        for blk in blocks[: len(blocks) - n_last]:
            a, _ = _attn(blk, h)
            h = h + a
            h = h + blk.mlp(blk.ln_2(h))
        new = h.clone()
        for blk in blocks[len(blocks) - n_last:]:
            a, _ = _attn(blk, h)
            new = new + _vv_attn(blk, h)
            h = h + a
            h = h + blk.mlp(blk.ln_2(h))
        new[0] = h[0]
        return self.vis.ln_post(new.permute(1, 0, 2))


def _vv_attn(block, x):
    """CLIP Surgery v-v attention of a block on ln_1(x) (query = key = value), through out_proj."""
    mha = block.attn
    L, B, D = x.shape
    h = mha.num_heads
    v = F.linear(block.ln_1(x), mha.in_proj_weight, mha.in_proj_bias).chunk(3, dim=-1)[2]
    v = v.reshape(L, B * h, D // h).transpose(0, 1)
    A = torch.softmax((v @ v.transpose(1, 2)) * (D // h) ** -0.5, dim=-1)
    o = (A @ v).transpose(0, 1).reshape(L, B, D)
    return F.linear(o, mha.out_proj.weight, mha.out_proj.bias)
