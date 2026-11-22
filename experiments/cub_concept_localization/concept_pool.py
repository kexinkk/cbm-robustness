"""Which concepts an image's top-k is drawn from (added 2026-10-20, RQ2 plan E4). torch + json only,
so every map runner can import it from its own env.

config.yaml `concept_pool`:
  all          top-k over all K concepts (rule up to 2026-10-19)
  part_mapped  top-k over concepts whose concept_parts.json label is a part group, i.e. not
               'object' / 'none'; every CUB image has >= 5 positive ones in all six families
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def select(contrib: torch.Tensor, family: str, cfg: dict) -> torch.Tensor:
    """contrib [n,K] clean true-class contributions -> [n,k] concept indices (cpu)."""
    if cfg.get("concept_pool", "all") == "part_mapped":
        lab = json.loads((HERE / family / "concept_parts.json").read_text())["concepts"]
        keep = torch.tensor([lab[f"concept_{j}"]["label"] not in ("object", "none")
                             for j in range(contrib.shape[1])], device=contrib.device)
        contrib = contrib.masked_fill(~keep, float("-inf"))
    return contrib.topk(cfg["concepts_per_image"], dim=1).indices.cpu()
