"""Phase 5 S2 reframe — concept-activation recovery layer.

Closed-form K×K linear map `W_r` from corrupted post-softmax concept activations
back toward clean. Inserted between stage 2 (bank softmax) and stage 3 (scaler +
head) at inference. Two variants:

- `fit_recovery_single` (S2-V1): one global `W_r` over all corruptions/severities.
- `fit_recovery_per_family` (S2-V2): 10 layers, one per corruption family.

Both source-available (paired regression on cached `(a_clean, a_corrupt)`).
S2-V3 stability-gated variant deferred — Phase-4-prime `s_k` signal unreliable.
"""
from recovery.recovery.single import (
    fit_recovery_single,
    fit_recovery_single_streaming,
    load_pairs_pooled,
)
from recovery.recovery.per_family import (
    fit_recovery_per_family,
)

__all__ = ["fit_recovery_single", "fit_recovery_single_streaming",
           "fit_recovery_per_family", "load_pairs_pooled"]
