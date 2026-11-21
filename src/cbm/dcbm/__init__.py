"""DCBM (Prasse et al., ICML 2025): bridge to the upstream code, concept bank,
checkpoint I/O, stage-wise pipeline, and the per-concept shift d_k."""

from . import core  # noqa: E402,F401  (family-core API: load_artifacts / *_acts_from_emb / logits_from_std)

__all__ = ["core"]
