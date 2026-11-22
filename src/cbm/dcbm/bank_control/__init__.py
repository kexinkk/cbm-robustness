"""Random-bank control — does the DCBM concept bank carry functional value?

Tests whether the curated SAM2-segcrop centroid bank carries discriminative /
robustness value beyond an arbitrary K-dim nonlinear projection of CLIP
features. Swap the bank for controls, re-fit the stage-3 head under an identical
recipe, compare clean + corrupted accuracy.
"""
from cbm.dcbm.bank_control.build_control_bank import (
    BANK_KINDS,
    build_control_bank,
)
from cbm.dcbm.bank_control.fit_and_eval import (
    bank_activations,
    fit_bank_head,
    eval_bank_over_cells,
)

__all__ = [
    "BANK_KINDS",
    "build_control_bank",
    "bank_activations",
    "fit_bank_head",
    "eval_bank_over_cells",
]
