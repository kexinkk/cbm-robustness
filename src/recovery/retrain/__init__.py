"""Head-retrain variants for Phase 5 RQ1.4 (proposal §4.5).

— three
ways to fix the linear head under corruption, all consuming the cached
post-softmax concept-activation `a` from `pair_gen`:

  - **`pooled.py`** (S3-V1) — `fit_pooled`: corruption-agnostic single head,
    trained on `D_clean ∪ ⋃_{c,s} D_corrupt^{(c,s)}` pooled (default sev=3).
  - **`per_family.py`** (S3-V2) — `fit_per_family`: one head per corruption
    family + an MLP family-detector on cached concept activations (oracle +
    detected routing).
  - **`reweight.py`** (S3-V3) — `apply_reweight`: closed-form column reweight
    of the V1 head by the per-concept stability vector `s_k` from
    Phase-4-prime TS-late.

Plan §2.1 nomenclature (S3-V1/V2/V3) is preserved in:
  - eval-grid CLI condition strings (`--condition s3_v1` etc.)
  - parquet output column conventions
  - artifact paths under `experiments/post_hoc_adaptation/{v1,v2,v3}/`
These are decoupled from Python identifiers, which are the descriptive
`fit_pooled` / `fit_per_family` / `apply_reweight` names below.
"""
from recovery.retrain.pooled import (
    PoolDataset,
    fit_pooled,
    load_pool_dataset,
    retrain_logistic_regression,
    retrain_short_sgd,
)
from recovery.retrain.per_family import (
    FamilyDetector,
    fit_per_family,
    load_family_detector_dataset,
    route_detected,
    route_oracle,
    train_family_detector,
    train_per_family_heads,
)
from recovery.retrain.reweight import (
    apply_reweight,
    load_global_sk,
    reweight_head,
)

__all__ = [
    "FamilyDetector",
    "PoolDataset",
    "apply_reweight",
    "fit_per_family",
    "fit_pooled",
    "load_family_detector_dataset",
    "load_global_sk",
    "load_pool_dataset",
    "retrain_logistic_regression",
    "retrain_short_sgd",
    "reweight_head",
    "route_detected",
    "route_oracle",
    "train_family_detector",
    "train_per_family_heads",
]
