"""Localization / stability metrics for 14x14 concept maps in the 224 crop frame
(added 2026-10-03, RQ3).

GT-based (LCBM / pointing-game conventions):
  pointing   argmax pixel within `radius` of a GT keypoint of the concept's part group
  inclusion  normalized map >= 0.5 at a GT keypoint (LCBM "Inclusion")
  bbox_energy / bbox_point   map mass inside the bird box / argmax inside the box
GT-free stability (clean vs corrupted, same concept, same image):
  spearman   rank correlation of the 196 patch scores
  top_iou    IoU of the top-q fraction patches
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SIZE = 224


def upsample(m: torch.Tensor) -> torch.Tensor:
    """[..., 14, 14] -> [..., 224, 224] bilinear, re-min-maxed per map."""
    sh = m.shape
    u = F.interpolate(m.reshape(-1, 1, *sh[-2:]).float(), size=(SIZE, SIZE), mode="bilinear",
                      align_corners=False).reshape(*sh[:-2], SIZE, SIZE)
    flat = u.flatten(-2)
    mn, mx = flat.min(-1, keepdim=True).values, flat.max(-1, keepdim=True).values
    return ((flat - mn) / (mx - mn + 1e-12)).reshape(u.shape)


def argmax_xy(u: torch.Tensor) -> torch.Tensor:
    """[..., H, W] -> [..., 2] (x, y) pixel of the maximum."""
    idx = u.flatten(-2).argmax(-1)
    return torch.stack([idx % SIZE, idx // SIZE], -1).float()


def pointing(u, pts, vis, radius) -> torch.Tensor:
    """u [N,H,W]; pts [N,P,2]; vis [N,P] bool; radius [N]. NaN where no visible GT point."""
    am = argmax_xy(u)[:, None, :]
    d = (pts - am).norm(dim=-1).masked_fill(~vis, float("inf")).min(-1).values
    out = (d <= radius).float()
    return out.masked_fill(~vis.any(-1), float("nan"))


def inclusion(u, pts, vis, thr: float = 0.5) -> torch.Tensor:
    x = pts[..., 0].round().long().clamp(0, SIZE - 1)
    y = pts[..., 1].round().long().clamp(0, SIZE - 1)
    val = u[torch.arange(u.shape[0])[:, None], y, x]
    hit = ((val >= thr) & vis).any(-1).float()
    return hit.masked_fill(~vis.any(-1), float("nan"))


def bbox_mask(bbox: torch.Tensor) -> torch.Tensor:
    """bbox [N,4] x0,y0,x1,y1 -> [N,H,W] bool."""
    ar = torch.arange(SIZE).float()
    xs = (ar[None] >= bbox[:, 0:1]) & (ar[None] < bbox[:, 2:3])
    ys = (ar[None] >= bbox[:, 1:2]) & (ar[None] < bbox[:, 3:4])
    return ys[:, :, None] & xs[:, None, :]


def bbox_energy(u, box_m) -> torch.Tensor:
    return (u * box_m).flatten(1).sum(1) / u.flatten(1).sum(1).clamp_min(1e-12)


def bbox_point(u, box_m) -> torch.Tensor:
    am = argmax_xy(u).long()
    return box_m[torch.arange(u.shape[0]), am[:, 1], am[:, 0]].float()


def spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row-wise Spearman between [N,D] tensors (ties broken by order)."""
    ra = a.float().argsort(1).argsort(1).float()
    rb = b.float().argsort(1).argsort(1).float()
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1)).clamp_min(1e-12)


def top_iou(a: torch.Tensor, b: torch.Tensor, q: float = 0.2) -> torch.Tensor:
    k = max(1, int(round(q * a.shape[1])))
    ma = torch.zeros_like(a, dtype=torch.bool).scatter_(1, a.float().topk(k, 1).indices, True)
    mb = torch.zeros_like(b, dtype=torch.bool).scatter_(1, b.float().topk(k, 1).indices, True)
    return (ma & mb).sum(1).float() / (ma | mb).sum(1).float()
