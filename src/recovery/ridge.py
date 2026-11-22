"""Single source of truth for the CR (concept-corrector) ridge solve.

Both `run_recovery_xfamily.py` and `run_routing_xfamily.py` fit the same K x K
corrector `W_r`. They previously each carried their own `torch.linalg.solve(
XtX + l2 * I, XtY)` in float32 with an ABSOLUTE `l2 = 1e-4`, and the two drifted
apart on DCBM: same maths, different rounding, different answer.

Why that happened (measured 2026-09-20, CUB DCBM K=1024):

    cond(XtX + 1e-4 I) = 7.86e11      max eig 1.49e8, min eig 1.90e-4
    ||W_f64 - W_f32|| / ||W_f64|| = 2.10          <-- 210%, no significant digits

DCBM's activations are post-softmax over K concepts, so the Gram's scale is
orders of magnitude away from LF-CBM/PCBM's linear projections, and an absolute
regularizer that is reasonable for one is inert for the other. Here 1e-4 sat ~12
orders below the top eigenvalue and regularized nothing, leaving a float32 solve
whose result was numerically arbitrary while still being bit-reproducible along
any fixed code path (which is what made the drift look like staleness).

The fix is both halves together:
  * solve in float64  -- float32 cannot carry cond ~1e6+ regardless of lambda;
  * scale lambda to the data, `lambda = l2_rel * trace(XtX) / K`, so the ridge
    is invariant to activation scale and therefore comparable across families.

With `l2_rel = 1e-3` the CUB DCBM system lands at cond 8.1e5 (f32 relerr 5.3e-3),
and CUB LF-CBM at 9.6e4 -- both solidly inside float64's range, with modest
shrinkage so CR still performs a real correction.
"""
from __future__ import annotations

import torch

#: Default relative ridge strength (multiplies trace(XtX)/K).
DEFAULT_L2_REL = 1.0e-3


def solve_ridge(
    XtX: torch.Tensor,
    XtY: torch.Tensor,
    K: int,
    l2_rel: float = DEFAULT_L2_REL,
) -> torch.Tensor:
    """Return `W_r = (XtX + lambda I)^-1 XtY`, lambda = l2_rel * trace(XtX)/K.

    Always solved in float64 and returned in the dtype of `XtY`. `XtX`/`XtY` may
    be on any device; the factorization runs where they already live.
    """
    out_dtype = XtY.dtype
    A = XtX.double()
    B = XtY.double()
    lam = float(l2_rel) * (torch.diagonal(A).sum() / K)
    A = A + lam * torch.eye(K, device=A.device, dtype=A.dtype)
    return torch.linalg.solve(A, B).to(out_dtype)


def ridge_diagnostics(XtX: torch.Tensor, K: int, l2_rel: float = DEFAULT_L2_REL) -> dict:
    """Conditioning report for the regularized system — cheap sanity for summaries."""
    A = XtX.double()
    lam = float(l2_rel) * (torch.diagonal(A).sum() / K)
    ev = torch.linalg.eigvalsh(A + lam * torch.eye(K, device=A.device, dtype=A.dtype))
    return {
        "l2_rel": float(l2_rel),
        "lambda": float(lam),
        "trace_over_K": float(torch.diagonal(A).sum() / K),
        "cond": float(ev.max() / ev.min()),
        "solve_dtype": "float64",
    }


# -----------------------------------------------------------------------------
# REVERTED 2026-09-20: a trace(XtX)/K-scaled logistic L2.
#
# The ridge's lambda balances against XtX, whose scale grows as N*K*var. A
# logistic lambda balances against the MEAN cross-entropy, which is O(1) per
# sample, so reusing trace/K inflated it by a factor of N (~5.4e4). Measured on
# CUB DCBM: lambda = 1e-6 * 1.85e5 = 0.185 collapsed the adapters --
# LPR 0.5880 -> 0.1828, CR+LPR -> 0.0593, ReStd(refit) -> 0.0151 (chance 0.005),
# and 800-vs-1600-epoch drift grew to 37-40 pp.
#
# The absolute lpr_l2_reg = 1e-4 produces good fits. Whether those fits are
# CONVERGED is a separate, still-open question -- test 800 vs 1600 epochs at the
# absolute lambda before attempting any rescaling. If a relative form is ever
# wanted, the right quantity is trace(XtX)/(N*K), the mean feature second
# moment, not trace(XtX)/K.
# -----------------------------------------------------------------------------
#: Default relative L2 for the logistic adapters (multiplies trace(XtX)/K).
DEFAULT_LPR_L2_REL = 1.0e-6


def logistic_l2(XtX: torch.Tensor, K: int, l2_rel: float = DEFAULT_LPR_L2_REL) -> float:
    """L2 strength for the logistic adapters (LPR / CR+LPR / ReStd-refit).

    Same motivation as `solve_ridge`, different symptom. DCBM's softmax concept
    layer makes the standardized-activation Gram rank-deficient: one direction
    carries ~79% of the trace while another is numerically null (CUB K=1024:
    max eig 1.49e8, min eig 9.0e-5). Along that null direction the data term
    supplies no gradient, so the weight is pinned only by L2 -- and with an
    ABSOLUTE `lpr_l2_reg = 1e-4` it converges at a rate proportional to that
    tiny lambda. After the fixed 800 Adam epochs it has not converged, so where
    the weight lands depends on the optimizer's path rather than the objective.

    That is why a change touching only the CR ridge still moved CUB DCBM's LPR
    by 3.5 pp and ReStd(refit) by 5.5 pp, while the well-conditioned LF-CBM and
    PCBM cells moved <= 0.03 pp. The fits were reproducible per build but not
    determined by the data.

    Scaling lambda to trace(XtX)/K -- the same quantity `solve_ridge` uses --
    makes the flat direction converge quickly and makes the penalty mean the
    same thing across families whose activation scales differ by orders of
    magnitude.
    """
    return float(l2_rel) * float(torch.diagonal(XtX.double()).sum() / K)
