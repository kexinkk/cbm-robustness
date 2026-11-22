"""S2-V2 — per-family closed-form recovery layers.

10 recovery layers `W_r^f`, one per corruption family, each solved on family-f
pairs only. Routing at test time uses the same oracle / detected modes as S3-V2
(see `retrain.per_family` for the detector implementation — reused here).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch

from recovery.recovery.single import (
    fit_recovery_single, load_pairs_pooled,
)
from recovery.ridge import DEFAULT_L2_REL


def fit_recovery_per_family(
    dataset: str, *,
    cache_root: Path,
    corruptions: list[str],
    severities: Iterable[int] = (1, 3, 5),
    l2_reg: float = 1.0e-4,
    device: str = "cuda",
    solver: str = "absolute_f32",
    l2_rel: float = DEFAULT_L2_REL,
) -> dict[str, tuple[torch.Tensor, dict]]:
    """Fit one W_r per corruption family, pooled across severities.

    `solver` / `l2_rel` are forwarded to `fit_recovery_single` (legacy default
    "absolute_f32" is bit-identical to the pre-2026-09-29 behaviour).

    Returns `{family: (W_r, summary)}`.
    """
    out: dict[str, tuple[torch.Tensor, dict]] = {}
    for c in corruptions:
        A_corr, A_cln, _ = load_pairs_pooled(
            dataset, cache_root=cache_root,
            corruptions=[c], severities=severities,
        )
        W_r, s = fit_recovery_single(A_corr, A_cln, l2_reg=l2_reg, device=device,
                                   solver=solver, l2_rel=l2_rel)
        del A_corr, A_cln
        s["family"] = c
        s["severities"] = list(severities)
        out[c] = (W_r, s)
        print(f"  [recovery-pf] {c}: N={s['n_pairs']} "
              f"rel_res {s['rel_residual_recovery']:.4f} "
              f"(identity {s['rel_residual_identity']:.4f}) "
              f"||W-I||_F {s['frobenius_W_r_minus_I']:.3f}"
              + (f" cond {s['ridge']['cond']:.3g} (legacy {s['ridge'].get('cond_legacy_absolute', s['ridge']['cond']):.3g})"
                 if "ridge" in s else ""))
    return out
