"""Shared helpers for the RQ2 map runners beyond CUB (added 2026-10-20). numpy / torch / yaml / json
only, so the CFM and SL-CBM envs can import it too."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())


def px_dir(ds: str) -> Path:
    return REPO / CFG["px_root"] / ds


def meta(ds: str) -> dict:
    """RQ2_SMOKE_N=<n> (E11 smoke, 2026-10-30): first n images only; out_dir then writes to <sub>_smoke."""
    m = json.loads((px_dir(ds) / "meta.json").read_text())
    n = int(os.environ.get("RQ2_SMOKE_N", 0))
    if n:
        m["ids"] = m["ids"][:n]
        m["y"] = {k: v[:n] for k, v in m["y"].items()}
        m["classes"] = m["classes"][:n]
    return m


def pixels(ds: str, cond: str) -> np.ndarray:
    """RQ2_SMOKE_N=<n>: the same first n rows as meta(), so a runner batch larger than n cannot overrun the labels."""
    arr = np.load(px_dir(ds) / f"{cond}.npy", mmap_mode="r")
    n = int(os.environ.get("RQ2_SMOKE_N", 0))
    return arr[:n] if n else arr


def out_dir(ds: str, fam: str, sub: str = "maps") -> Path:
    d = HERE / ds / fam / (sub + ("_smoke" if int(os.environ.get("RQ2_SMOKE_N", 0)) else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def concept_source(arg: str | None) -> str:
    """E11 (2026-10-30): `clean` = direction A (clean top-5 fixed across conditions, <fam>/maps/); `corrupted` =
    direction B (per condition the top-5 by contribution to the PREDICTED class, = the --shown selection; class map of
    the predicted class), written to <fam>/maps_corrupted/. CLI value overrides config.yaml `concept_source`."""
    src = arg or CFG.get("concept_source", "clean")
    assert src in ("clean", "corrupted"), src
    return src


def class_weights(W: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """[n,K] weight row whose product with the standardized concepts is the explanation:
    W_y, or the margin row W_y - W_{1-y} on binary heads (RQ1b convention; PCBM skin heads store [0; w])."""
    Wy = W[y]
    return Wy - W[1 - y] if W.shape[0] == 2 else Wy


def select(contrib_all: torch.Tensor) -> torch.Tensor:
    """Top-k concepts by clean contribution (concept_pool: all) -> [n,k] cpu indices."""
    assert CFG["concept_pool"] == "all"
    return contrib_all.topk(CFG["concepts_per_image"], dim=1).indices.cpu()


def minmax_maps(m: torch.Tensor, g: int) -> torch.Tensor:
    """[b,k,P] raw per-patch scores -> [b,k,g,g] min-max normalized fp16."""
    mn, mx = m.min(-1, keepdim=True).values, m.max(-1, keepdim=True).values
    return ((m - mn) / (mx - mn).clamp_min(1e-12)).reshape(*m.shape[:2], g, g).half().cpu()


def save(dst: Path, ids, y, pred, sel, contrib, maps, gate, model_dir) -> None:
    torch.save({"ids": ids, "y": y, "pred": pred, "concepts": sel, "contrib": contrib, "maps": maps,
                "gate_cos_min": gate, "model_dir": model_dir}, dst)
    acc = float((pred == y).float().mean())
    print(f"[cond] {dst.stem} acc={acc:.4f} gate={gate}", flush=True)


def cos_min(a: torch.Tensor, b: torch.Tensor) -> float:
    """Gate: per-image cosine of our features vs the cached cell; asserts the median (pixel identity)
    here and returns the minimum for the caller's per-image floor."""
    c = torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=1)
    assert float(c.median()) >= CFG["gate_median_cos"], f"gate median {float(c.median()):.7f}"
    return float(c.min())


# ---------------------------------------------------------------------------- v2 (2026-10-20)
def topk(scores: torch.Tensor) -> torch.Tensor:
    return scores.topk(CFG["concepts_per_image"], dim=1).indices.cpu()


def select_v2(W: torch.Tensor, y: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean selection, fixed across conditions: (top-5 by contribution class_weights * a, top-5 by activation a)."""
    return topk(class_weights(W, y) * a), topk(a)


def maxabs(m: torch.Tensor) -> torch.Tensor:
    """[..., g, g] signed map / per-map max |.| -> fp16 cpu (scale-free, keeps the sign)."""
    flat = m.flatten(-2)
    return (flat / flat.abs().max(-1, keepdim=True).values.clamp_min(1e-12)).reshape(m.shape).half().cpu()


def masked_uint8(arr: np.ndarray, cmap: torch.Tensor) -> np.ndarray:
    """SL-CBM AI/AD/AG input: image x min-max normalized class map (bilinear to 224), uint8 NHWC."""
    m = cmap.float().flatten(1)
    m = ((m - m.min(1, keepdim=True).values) / (m.max(1, keepdim=True).values - m.min(1, keepdim=True).values).clamp_min(1e-12))
    m = torch.nn.functional.interpolate(m.reshape(len(m), 1, *cmap.shape[-2:]), size=arr.shape[1:3],
                                        mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    return np.round(np.asarray(arr, dtype=np.float32) * m[..., None]).astype(np.uint8)


def prob_of(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return logits.float().softmax(1).gather(1, y[:, None].to(logits.device))[:, 0].cpu()


def save_v2(dst: Path, r: dict, ids, y, sel_con, sel_act, gate, model_dir) -> None:
    out = {"ids": ids, "y": y, "concepts": sel_con, "concepts_act": sel_act, "gate_cos_min": gate,
           "model_dir": model_dir, **{k: torch.cat(v) if isinstance(v, list) else v for k, v in r.items()}}
    torch.save(out, dst)
    acc = float((out["pred"] == y).float().mean())
    print(f"[cond] {dst.stem} acc={acc:.4f} p_y={float(out['prob_y'].mean()):.3f} "
          f"p_y(masked)={float(out['prob_y_masked'].mean()):.3f} gate={gate}", flush=True)


# ---------------------------------------------------------------------------- E12 PartImageNet (2026-11-08)
def ds_cfg(ds: str) -> dict:
    return CFG["datasets"][ds]


def model_ds(ds: str) -> str:
    """Dataset key whose deployed models / features a population uses (partimagenet -> imagenet)."""
    return ds_cfg(ds).get("model_ds", ds)


def gate_off(ds: str) -> bool:
    """True for populations without cached cells (own clean forward, no cell gate; clean accuracy logged)."""
    return ds_cfg(ds).get("gate") == "none"


def maps_act_on(ds: str) -> bool:
    return ds_cfg(ds).get("maps_act", True)


def severities(ds: str) -> list[int]:
    return ds_cfg(ds).get("severities", CFG["severities"])
