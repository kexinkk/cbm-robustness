"""Post-hoc recovery (RQ4): head retrain, concept recovery, pair generation, CONDA and SAR.

Subpackages: `retrain` (pooled / per-corruption / reweighted head refits), `recovery` (the CR concept-activation
recovery layer, a closed-form K x K map from corrupted toward clean activations), `conda` (CONDA
LPA / CSA test-time adaptation), `sar` (SAR test-time adaptation of the CLIP LayerNorms); modules `pair_gen` (clean / corrupted activation pairs), `eval_grid`
(corruption-grid evaluation) and `ridge` (the CR concept-corrector ridge solve).
"""
from recovery.pair_gen import (
    apply_corruption_train,
    iter_train_subset,
    pair_gen_cell,
    pair_gen_clean,
)
from recovery.retrain import (
    FamilyDetector,
    PoolDataset,
    apply_reweight,
    fit_per_family,
    fit_pooled,
    load_family_detector_dataset,
    load_global_sk,
    load_pool_dataset,
    retrain_logistic_regression,
    retrain_short_sgd,
    reweight_head,
    route_detected,
    route_oracle,
    train_family_detector,
    train_per_family_heads,
)

__all__ = [
    "FamilyDetector",
    "PoolDataset",
    "apply_corruption_train",
    "apply_reweight",
    "fit_per_family",
    "fit_pooled",
    "iter_train_subset",
    "load_family_detector_dataset",
    "load_global_sk",
    "load_pool_dataset",
    "pair_gen_cell",
    "pair_gen_clean",
    "retrain_logistic_regression",
    "retrain_short_sgd",
    "reweight_head",
    "route_detected",
    "route_oracle",
    "train_family_detector",
    "train_per_family_heads",
]
