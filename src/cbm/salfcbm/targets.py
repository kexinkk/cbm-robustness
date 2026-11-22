"""SALF-CBM local image-concept similarity targets (paper §3.1; added 2026-10-03).

For each image, a uniform H x W grid of locations with integer strides is visually prompted
by drawing a red circle (radius r, line width 2 px) around one location at a time; CLIP
ViT-B/16 embeds each prompted image and its cosine similarity to every concept text gives
the target concept map P [M, H, W]. Paper setting: 7x7 grid, r = 32, CLIP ViT-B/16.

Images are the 224x224 backbone crop, so target locations coincide with the backbone
feature grid after its bilinear resize to H x W.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def grid_centers(size: int = 224, grid: int = 7) -> list[tuple[int, int]]:
    """Integer-stride grid: stride = size // grid, centers at stride // 2 + k * stride."""
    s = size // grid
    return [(s // 2 + j * s, s // 2 + i * s) for i in range(grid) for j in range(grid)]   # (x, y), row-major


def prompted_batch(img224: np.ndarray, grid: int = 7, radius: int = 32, width: int = 2) -> torch.Tensor:
    """uint8 HWC 224x224 -> [grid*grid, 3, 224, 224] CLIP-normalized, one red circle per location."""
    out = []
    for cx, cy in grid_centers(img224.shape[0], grid):
        im = Image.fromarray(img224).copy()
        ImageDraw.Draw(im).ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                                   outline=(255, 0, 0), width=width)
        out.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().div(255))
    x = torch.stack(out)
    m, s = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def local_targets(clip_model, images224: np.ndarray, text_n: torch.Tensor, grid: int = 7,
                  radius: int = 32, device: str = "cuda") -> torch.Tensor:
    """[B,224,224,3] uint8 -> P [B, M, grid*grid] cosine similarities (fp16)."""
    out = []
    for img in images224:
        x = prompted_batch(img, grid, radius).to(device)
        z = clip_model.encode_image(x).float()
        z = z / z.norm(dim=-1, keepdim=True)
        out.append((z @ text_n.t()).t().half().cpu())                         # [M, grid*grid]
    return torch.stack(out)


def full_image_prompts(img: Image.Image, clip_preprocess, grid: int = 7, radius: int = 32,
                       width: int = 2, resize: int = 256, crop: int = 224) -> torch.Tensor:
    """H4 variant (added 2026-10-04): circles drawn on the ORIGINAL image, CLIP sees the full image
    through its own preprocess (as LF-CBM computes its targets). Grid centres / radius / width are
    defined in the backbone's Resize(resize)+CenterCrop(crop) frame and mapped back to original pixels,
    so every target location still covers the same region as the backbone's grid cell."""
    W, H = img.size
    short = min(W, H)
    s = short / resize                                       # crop-frame px -> original px
    Wn, Hn = round(W / s), round(H / s)
    left, top = round((Wn - crop) / 2.0), round((Hn - crop) / 2.0)
    out = []
    for cx, cy in grid_centers(crop, grid):
        ox, oy, r = (cx + left) * s, (cy + top) * s, radius * s
        im = img.copy()
        ImageDraw.Draw(im).ellipse([ox - r, oy - r, ox + r, oy + r], outline=(255, 0, 0),
                                   width=max(1, round(width * s)))
        out.append(clip_preprocess(im))
    return torch.stack(out)


@torch.no_grad()
def local_targets_full(clip_model, clip_preprocess, images: list, text_n: torch.Tensor, grid: int = 7,
                       radius: int = 32, device: str = "cuda") -> torch.Tensor:
    """[PIL originals] -> P [B, M, grid*grid] (fp16), H4 rendering."""
    out = []
    for img in images:
        z = clip_model.encode_image(full_image_prompts(img, clip_preprocess, grid, radius).to(device)).float()
        z = z / z.norm(dim=-1, keepdim=True)
        out.append((z @ text_n.t()).t().half().cpu())
    return torch.stack(out)
