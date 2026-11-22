"""CONDA (Choi et al. ICLR 2025) test-time adaptation on DCBM.

Ports `CSA` and `LPA` from `github.com/jihyechoi77/CONDA` (commit pinned in
each ported file's header) and adapts them to DCBM's frozen-centroid bank.

Track B:
3-cell reproduction (CSA-only, LPA-only, CSA+LPA); RCB dropped per
pipeline-fidelity argument (the §5.5c attractor finding shows the bank is
mis-activated, not incomplete).

Architectural deviation from upstream CONDA:
  CONDA's CSA optimizes `model.cavs` (a learnable K×D concept-vector matrix).
  DCBM has no learnable bank — centroids are frozen K-means outputs from
  Phase 1 SAM2 segcrops. We adapt CSA's intervention point to a learnable
  K×K projection on the concept-activation tensor, initialized to identity,
  with Frobenius regularization keeping it near I. This preserves the frozen
  bank invariant while still answering "concept activations realigned via
  Mahalanobis to source statistics" (plan §1.2).
"""
