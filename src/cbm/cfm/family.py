"""Feature-family core reading `cfm_max`: CFM concept vector (dense post-ReLU SAE acts, spatial max, 8192-d).

Same forward/artifact schema as references.core (identity layer, clean-train
scaler, logistic head); only the feature loaders differ (feature_family).
"""
from cbm.feature_family import make_loaders
from references.core import (  # noqa: F401
    fit_logistic, load_artifacts as _load_artifacts, logits_from_std, raw_acts_from_emb,
    save_artifacts, std_acts_from_emb, zs_logits,
)

FEATURE_KEY = "cfm_max"
load_emb_split, load_cell = make_loaders(FEATURE_KEY)


def load_artifacts(model_dir, device: str = "cpu") -> dict:
    art = _load_artifacts(model_dir, device=device)
    art["n_concepts"] = int(art["W_g"].shape[1])
    return art
