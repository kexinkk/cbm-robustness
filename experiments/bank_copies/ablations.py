"""CAB ABLATIONS (demoted) — frozen-head cab_* arms over the copy banks.

The two PRIMARY settings (fair refit head) live in `oracle_refit.py`:
  Setting 1  augmented bank  = per-concept max-pool over {C0} ∪ {fam×sev} + winner
  Setting 2  detect-replace  = swap C0 → C^{f,s} (oracle upper bound / router)
These frozen-head adapters (cab_max/select/oracle/gate/rank/pool) are kept as
training-free ablations, driven by `run_eval_grid.py`. They are NOT the
recommended mechanism (frozen clean-trained scaler+head see OOD pooled acts —
see the CAB negative + the oracle_refit gate).

All keep the concept identity: they compute the per-bank projection
`raw_k = (z·B[k]) / ||B[k]||²` for every bank in the pool, combine the banks
into one (N, K) `raw`, then run the SAME softmax → scaler → head as stock DCBM
(`pipeline.propagate`). Frozen scaler/head by default; the *_refit variants pass
a re-fit (scaler, head) via `artifacts`.

Pool order is fixed [clean, family_0, ..., family_9] so CAB-Select routing
indices map to `[CLEAN_KEY] + families`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recovery.eval_grid import Adapter  # noqa: E402

CLEAN_KEY = "clean"


def _norms_sq_t(bank: torch.Tensor) -> torch.Tensor:
    return (bank ** 2).sum(dim=1, keepdim=True).t()   # (1, K)


def _matched_keys(families, corruption: str, severity: int) -> list:
    """Copy-bank keys that match a cell. Legacy pools key copies by family
    (`motion_blur`); the 51-bank pool keys them `<family>_sev<S>`. Prefer the
    severity-matched key, fall back to the family key, else nothing."""
    if corruption == "clean":
        return []
    fams = list(families)
    for k in (f"{corruption}_sev{int(severity)}", corruption):
        if k in fams:
            return [k]
    return []


class _CABBase(Adapter):
    """Owns the frozen (or refit) scaler+head and the pooled forward tail."""

    def __init__(self, artifacts: dict, *, device: str = "cuda", metric: str = "dotnorm"):
        self.scaler = artifacts["scaler"]
        self.head = artifacts["linear_head"].to(device).eval()
        self.device = device
        if metric not in ("dotnorm", "cosine", "dotnorm_clean"):
            raise ValueError(f"metric must be dotnorm|cosine|dotnorm_clean, got {metric!r}")
        self.metric = metric
        # dotnorm_clean: divide every bank's projection by the CLEAN centroid norm
        # ||C0[k]||^2 (supervisor ask 2026-08-26) so the value range matches training.
        self._clean_norms_sq_t = (_norms_sq_t(artifacts["centroids"].float()).to(device)
                                  if metric == "dotnorm_clean" else None)

    def _proj(self, z: torch.Tensor, bank: torch.Tensor, metric: str) -> torch.Tensor:
        bank = bank.to(self.device)
        if metric == "cosine":
            # cos(z, c) = (z·c)/(||z|| ||c||) — matches the doc's a_j = cos(z, c_j).
            zc = z @ bank.t()
            return zc / (z.norm(dim=1, keepdim=True) * bank.norm(dim=1).unsqueeze(0) + 1e-9)
        if metric == "dotnorm_clean":
            return (z @ bank.t()) / self._clean_norms_sq_t   # copy direction, clean scale
        return (z @ bank.t()) / _norms_sq_t(bank)      # (N, K) deployed-pipeline projection

    def _bank_raw(self, z: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        return self._proj(z, bank, self.metric)

    def _tail(self, raw: torch.Tensor) -> torch.Tensor:
        acts = F.softmax(raw, dim=1).cpu()
        X = torch.tensor(self.scaler.transform(acts.numpy()),
                         dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self.head(X).cpu()

    def _stack_raw(self, z: torch.Tensor, banks: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack([self._bank_raw(z, b) for b in banks], dim=0)  # (nB, N, K)


class CABMaxAdapter(_CABBase):
    """CAB-Max — per-concept max-pool over {clean} ∪ {family copies}."""
    name = "cab_max"

    def __init__(self, artifacts: dict, clean_C: torch.Tensor,
                 copy_banks: dict[str, torch.Tensor], families: list[str], *,
                 device: str = "cuda", metric: str = "dotnorm"):
        super().__init__(artifacts, device=device, metric=metric)
        self.pool = [clean_C] + [copy_banks[f] for f in families]

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        z = clip_emb.to(self.device).float()
        raw = self._stack_raw(z, self.pool).max(dim=0).values     # (N, K)
        return self._tail(raw)


class CABSelectAdapter(_CABBase):
    """CAB-Select — per-image argmax bank by mean-top-m raw projection."""
    name = "cab_select"

    def __init__(self, artifacts: dict, clean_C: torch.Tensor,
                 copy_banks: dict[str, torch.Tensor], families: list[str], *,
                 top_m: int = 32, device: str = "cuda"):
        super().__init__(artifacts, device=device)
        self.bank_order = [CLEAN_KEY] + list(families)
        self.pool = [clean_C] + [copy_banks[f] for f in families]
        self.top_m = int(top_m)
        self._cell = ("clean", 0)
        self.routing: list[dict] = []

    def prepare_cell(self, corruption: str, severity: int) -> None:
        self._cell = (corruption, int(severity))

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        z = clip_emb.to(self.device).float()
        raws = self._stack_raw(z, self.pool)                      # (nB, N, K)
        m = min(self.top_m, raws.shape[-1])
        score = raws.topk(m, dim=2).values.mean(dim=2)            # (nB, N)
        sel = score.argmax(dim=0)                                 # (N,)
        N = z.shape[0]
        raw = raws[sel, torch.arange(N, device=self.device)]      # (N, K)
        counts = torch.bincount(sel.cpu(), minlength=len(self.pool)).tolist()
        corr, sev = self._cell
        self.routing.append({"corruption": corr, "severity": sev,
                             "bank_order": self.bank_order, "counts": counts})
        return self._tail(raw)


class CABGateAdapter(_CABBase):
    """CAB-Gate — MAIN IDEA. Feed the CLEAN projection to the head, gated by copies.

        raw_k = clean_k + beta * relu(copy_k - clean_k)     → softmax → CLEAN scaler → CLEAN head

    The base fed to the head is always the clean concept projection z·C0, so the
    head stays in its trained distribution. Copies only *boost* concepts they
    detect as present-but-corrupted (copy_k > clean_k); they never replace the
    clean value. beta=0 ≡ b0; beta=1 ≡ the old pooled arm.

    `mode` selects how copy_k is formed (the three CAB arms):
      max     per-concept max over all 10 copies (blind)
      select  per-IMAGE best copy bank (by mean top-m raw), used for every concept
      oracle  the true corruption family's copy (clean cell → no copy → pure clean)
    """
    name = "cab_gate"

    def __init__(self, artifacts: dict, clean_C: torch.Tensor,
                 copy_banks: dict[str, torch.Tensor], families: list[str], *,
                 beta: float = 0.25, mode: str = "max", top_m: int = 32,
                 device: str = "cuda"):
        super().__init__(artifacts, device=device)
        if mode not in ("max", "select", "oracle"):
            raise ValueError(f"mode must be max|select|oracle, got {mode!r}")
        self.clean_C = clean_C
        self.copy_banks = copy_banks
        self.families = list(families)
        self.beta = float(beta)
        self.mode = mode
        self.top_m = int(top_m)
        self.name = f"cab_gate_{mode}_b{beta}"
        self._active = list(families)     # oracle restricts per-cell

    def prepare_cell(self, corruption: str, severity: int) -> None:
        if self.mode == "oracle":
            self._active = _matched_keys(self.families, corruption, severity)

    def _copy_term(self, z: torch.Tensor) -> torch.Tensor | None:
        """(N, K) per-concept copy projection, or None if no copies active."""
        if self.mode == "oracle":
            if not self._active:
                return None
            return self._bank_raw(z, self.copy_banks[self._active[0]])
        raws = torch.stack([self._bank_raw(z, self.copy_banks[f])
                            for f in self.families], dim=0)         # (nF, N, K)
        if self.mode == "max":
            return raws.max(dim=0).values                          # per-concept best
        # select: per-image single best bank by mean top-m projection
        m = min(self.top_m, raws.shape[-1])
        score = raws.topk(m, dim=2).values.mean(dim=2)             # (nF, N)
        sel = score.argmax(dim=0)                                   # (N,)
        return raws[sel, torch.arange(z.shape[0], device=self.device)]   # (N, K)

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        z = clip_emb.to(self.device).float()
        clean = self._bank_raw(z, self.clean_C)                    # (N, K) clean base
        copy = self._copy_term(z)
        raw = clean if copy is None else clean + self.beta * torch.clamp(copy - clean, min=0.0)
        return self._tail(raw)


def _pool_columns(stack: torch.Tensor, pool: str, *, topk_k: int = 2, tau: float = 0.1) -> torch.Tensor:
    """Pool a (nBanks, N, K) stack over the bank axis → (N, K). Doc §3.3 operators."""
    if pool == "max":
        return stack.max(dim=0).values
    if pool == "mean":
        return stack.mean(dim=0)
    if pool == "topk":
        k = min(topk_k, stack.shape[0])
        return stack.topk(k, dim=0).values.mean(dim=0)
    if pool == "softmax":
        w = torch.softmax(stack / tau, dim=0)          # soft-max over columns; tau->0 => max
        return (stack * w).sum(dim=0)
    raise ValueError(f"pool must be max|mean|topk|softmax, got {pool!r}")


class CABPoolAdapter(_CABBase):
    """CAB value-fed pooling ablation (doc §3.3) — feed the POOLED value to the head.

    stack = per-bank projection over {C0} ∪ 10 copies; pool ∈ {max,mean,topk,softmax};
    metric ∈ {dotnorm, cosine}. This is the M1 (value-fed) family — kept for the
    doc-requested operator/metric ablation, not the recommended mechanism.
    """
    name = "cab_pool"

    def __init__(self, artifacts: dict, clean_C: torch.Tensor,
                 copy_banks: dict[str, torch.Tensor], families: list[str], *,
                 pool: str = "mean", metric: str = "dotnorm",
                 topk_k: int = 2, tau: float = 0.1, device: str = "cuda"):
        super().__init__(artifacts, device=device, metric=metric)
        self.pool_op = pool
        self.topk_k = int(topk_k)
        self.tau = float(tau)
        self.banks = [clean_C] + [copy_banks[f] for f in families]
        self.name = f"cab_pool_{pool}_{metric}"

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        z = clip_emb.to(self.device).float()
        stack = torch.stack([self._bank_raw(z, b) for b in self.banks], dim=0)
        raw = _pool_columns(stack, self.pool_op, topk_k=self.topk_k, tau=self.tau)
        return self._tail(raw)


class CABRankAdapter(_CABBase):
    """CAB-Rank (Mechanism 3) — clean VALUES, copy-informed ORDERING.

    Per image: m_k = max over {C0} ∪ active copies (the detector); the head is
    fed the exact value multiset of the clean projection z·C0, permuted so the
    concept ranked r-th by m gets the r-th largest clean value:

        order = argsort(m, desc);  fed[order[r]] = sorted(z·C0, desc)[r]

    The head sees only clean-bank values (in-distribution by construction);
    the stacked bank contributes ONLY the concept ranking. Pool == {C0} → fed
    is a no-op permutation ≡ b0.

    `mode`: max (all 10 copies), select (per-image best copy bank),
    oracle (true family; clean cell → pure b0).
    """
    name = "cab_rank"

    def __init__(self, artifacts: dict, clean_C: torch.Tensor,
                 copy_banks: dict[str, torch.Tensor], families: list[str], *,
                 mode: str = "max", top_m: int = 32, device: str = "cuda"):
        super().__init__(artifacts, device=device)   # dotnorm throughout (values == detector)
        if mode not in ("max", "select", "oracle"):
            raise ValueError(f"mode must be max|select|oracle, got {mode!r}")
        self.clean_C = clean_C
        self.copy_banks = copy_banks
        self.families = list(families)
        self.mode = mode
        self.top_m = int(top_m)
        self.name = f"cab_rank_{mode}"
        self._active = list(families)

    def prepare_cell(self, corruption: str, severity: int) -> None:
        if self.mode == "oracle":
            self._active = _matched_keys(self.families, corruption, severity)

    def _detector(self, z: torch.Tensor, clean_det: torch.Tensor) -> torch.Tensor:
        """(N, K) ranking signal = max over {clean} ∪ active copies, under detector metric."""
        if not self._active:
            return clean_det
        if self.mode == "select":
            raws = torch.stack([self._bank_raw(z, self.copy_banks[f])
                                for f in self.families], dim=0)      # (nF, N, K)
            m = min(self.top_m, raws.shape[-1])
            score = raws.topk(m, dim=2).values.mean(dim=2)           # (nF, N)
            sel = score.argmax(dim=0)
            copy = raws[sel, torch.arange(z.shape[0], device=self.device)]
        else:  # max / oracle
            copy = torch.stack([self._bank_raw(z, self.copy_banks[f])
                                for f in self._active], dim=0).max(dim=0).values
        return torch.maximum(clean_det, copy)

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        z = clip_emb.to(self.device).float()
        clean = self._bank_raw(z, self.clean_C)                      # (N, K) dotnorm values
        m = self._detector(z, clean)                                 # (N, K) ranking
        order = m.argsort(dim=1, descending=True)                    # rank r → concept
        vals = clean.sort(dim=1, descending=True).values             # clean value multiset
        fed = torch.empty_like(clean).scatter_(1, order, vals)
        return self._tail(fed)


class CABOracleAdapter(_CABBase):
    """CAB-Oracle — max-pool over the 2-member {clean, true-family} pool.

    Clean cell → clean bank only. Upper bound: the corruption family is known."""
    name = "cab_oracle"

    def __init__(self, artifacts: dict, clean_C: torch.Tensor,
                 copy_banks: dict[str, torch.Tensor], families: list[str], *,
                 device: str = "cuda", metric: str = "dotnorm"):
        super().__init__(artifacts, device=device, metric=metric)
        self.clean_C = clean_C
        self.copy_banks = copy_banks
        self.families = set(families)
        self._pool = [clean_C]

    def prepare_cell(self, corruption: str, severity: int) -> None:
        keys = _matched_keys(self.families, corruption, severity)
        self._pool = [self.clean_C] + [self.copy_banks[k] for k in keys]

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        z = clip_emb.to(self.device).float()
        raw = self._stack_raw(z, self._pool).max(dim=0).values
        return self._tail(raw)
