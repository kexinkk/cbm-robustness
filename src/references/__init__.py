"""No-bottleneck baselines : CLIP linear probe (LP) + zero-shot (ZS).

LP is exposed through the same core interface as lfcbm/pcbm/dcbm so the
cross-family recovery harness treats it as a family with an identity concept
layer (K = 512 embedding dims): LPR and ReStd are then defined identically.
"""

from .core import (  # noqa: F401
    load_artifacts,
    load_emb_split,
    logits_from_std,
    std_acts_from_emb,
)
