"""Phase 5 eval-grid library — shared infra for B0 + S3-V* + CONDA conditions.

Step 8.

What this module owns:
  - **Test subset** — deterministic stratified sample over Phase-1 upstream test
    cache, parameters cribbed from `experiments/textspan_stability/config.yaml`
    (cifar n=100/class, imagenet n=1/class; both → N=1000).
  - **Corrupted-test CLIP-emb cache** — per-cell `.pt` blob under
    `data/post_hoc_adaptation/test_clip_emb/<ds>/`. Shared across all
    conditions; populated lazily on first read.
  - **Condition adapters** — `Adapter.forward(clip_emb, corruption, severity)`
    returns logits. One class per supported condition:
        b0 / s3_v1 / s3_v3 / conda_csa / conda_lpa / conda_csa_lpa
    (s3_v2_{oracle,detected} deferred — need family-detector loading wiring.)
  - **Metrics** — accuracy + top5 per cell. mCE / RmCE deferred (derivable
    from grid.parquet post-hoc).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from cbm.dcbm.pipeline import propagate, propagate_clean, stratified_sampler


# =============================================================================
# Test subset (stratified, deterministic — matches textspan_stability protocol)
# =============================================================================
@dataclass
class TestSubset:
    image_ids: list[str]
    labels: torch.Tensor          # (N,) int64
    class_names_by_id: dict[str, str]
    clean_clip_emb: torch.Tensor  # (N, D) from upstream test cache
    clean_concept_acts: torch.Tensor  # (N, K) — useful for sanity checks
    clean_logits: torch.Tensor    # (N, C) from B0 over clean


def load_test_subset(
    dataset: str, artifacts: dict, *,
    n_per_class: int, n_classes: int | None = None,
    seed: int = 42, device: str = "cuda",
) -> TestSubset:
    """Build the eval subset by stratifying upstream test cache.

    Mirrors `experiments/textspan_stability/run_corrupted_cell.py::main` L84-94
    so the eval grid hits exactly the n=1000 subset the stability scalars were
    computed on.
    """
    from corruptions.corruption_eval import _load_class_names
    clean = propagate_clean(dataset, artifacts=artifacts, device=device)
    picked_ids, picked_idx = stratified_sampler(
        clean["image_ids"], clean["labels"],
        n_per_class=n_per_class, n_classes=n_classes, seed=seed,
    )
    pos = torch.as_tensor(picked_idx, dtype=torch.long)
    labels = clean["labels"][pos]
    clip_emb = clean["clip_emb"][pos]
    concept_acts = clean["concept_acts"][pos]
    logits = clean["logits"][pos]
    class_names_by_id = _load_class_names(dataset, list(picked_ids))
    return TestSubset(
        image_ids=list(picked_ids), labels=labels,
        class_names_by_id=class_names_by_id,
        clean_clip_emb=clip_emb, clean_concept_acts=concept_acts,
        clean_logits=logits,
    )


# =============================================================================
# Corrupted-test CLIP-emb cache
# =============================================================================
def _emb_cache_path(cache_root: Path, dataset: str, corruption: str, severity: int) -> Path:
    fn = "clean.pt" if corruption == "clean" else f"{corruption}_sev{severity}.pt"
    return Path(cache_root) / dataset / fn


def get_or_compute_cell_emb(
    *, dataset: str, subset: TestSubset, corruption: str, severity: int,
    clip_forward: Callable[[np.ndarray], torch.Tensor] | None,
    corrupt_fn: Callable[[list[str], str, int], np.ndarray] | None,
    cache_root: Path | None = None,
    batch_size: int = 128,
) -> torch.Tensor:
    """Return (N, D) CLIP embeddings for the cell, loading from cache or computing.

    `corruption == "clean"` short-circuits to `subset.clean_clip_emb`. For
    corrupted cells, `corrupt_fn` + `clip_forward` are required; the result
    is cached if `cache_root` is set.
    """
    if corruption == "clean":
        return subset.clean_clip_emb

    if cache_root is not None:
        p = _emb_cache_path(cache_root, dataset, corruption, severity)
        if p.exists():
            return torch.load(p, map_location="cpu")["clip_emb"]

    if corrupt_fn is None or clip_forward is None:
        raise ValueError(
            f"non-clean cell ({corruption}, s{severity}) needs corrupt_fn + "
            f"clip_forward (cache miss)"
        )

    chunks: list[torch.Tensor] = []
    for start in range(0, len(subset.image_ids), batch_size):
        ids_b = subset.image_ids[start:start + batch_size]
        imgs_b = corrupt_fn(ids_b, corruption, severity)
        emb_b = clip_forward(imgs_b)
        chunks.append(emb_b.detach().cpu())
    emb = torch.cat(chunks, dim=0)

    if cache_root is not None:
        p = _emb_cache_path(cache_root, dataset, corruption, severity)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"clip_emb": emb, "image_ids": subset.image_ids,
             "labels": subset.labels.cpu()},
            p,
        )
    return emb


# =============================================================================
# Per-cell metrics
# =============================================================================
@dataclass
class CellMetrics:
    corruption: str
    severity: int
    n: int
    accuracy: float
    top5_acc: float
    loss_mean: float


def eval_cell_logits(
    logits: torch.Tensor, labels: torch.Tensor, *,
    corruption: str, severity: int,
) -> CellMetrics:
    """Compute (accuracy, top5, loss) on (logits, labels)."""
    logits = logits.float().cpu()
    labels = labels.long().cpu()
    preds = logits.argmax(dim=-1)
    accuracy = float((preds == labels).float().mean())
    C = logits.shape[-1]
    k = min(5, C)
    if k > 1:
        topk = logits.topk(k, dim=-1).indices
        top5 = float((topk == labels.unsqueeze(-1)).any(dim=-1).float().mean())
    else:
        top5 = accuracy
    loss = float(F.cross_entropy(logits, labels).item())
    return CellMetrics(
        corruption=corruption, severity=severity, n=int(labels.shape[0]),
        accuracy=accuracy, top5_acc=top5, loss_mean=loss,
    )


# =============================================================================
# Condition adapters — `forward(clip_emb, corruption, severity) -> logits`
# =============================================================================
class Adapter:
    """One condition's forward — owns the artifacts and any per-cell state."""
    name: str = "base"

    def prepare_cell(self, corruption: str, severity: int) -> None:
        """Hook for per-cell artifact loading (CONDA conditions). No-op by default."""

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def _load_head_state(path: Path):
    """Load a torch head state-dict; accepts either bare state_dict or
    `{state_dict, ...}` blob (both styles exist across the repo)."""
    blob = torch.load(path, map_location="cpu")
    if isinstance(blob, dict) and "state_dict" in blob:
        return blob["state_dict"]
    return blob


def _swap_head(artifacts: dict, head_state: dict, *, device: str = "cuda") -> dict:
    """Return a shallow copy of artifacts with `linear_head` replaced by a
    fresh LinearProbe loaded from `head_state` and moved to `device`."""
    from cbm.dcbm.persistence import LinearProbe
    K = artifacts["centroids"].shape[0]
    C = artifacts["linear_head"].linear.weight.shape[0]
    head = LinearProbe(K, C)
    head.load_state_dict(head_state)
    head.eval().to(device)
    new_art = dict(artifacts)
    new_art["linear_head"] = head
    return new_art


class StockDCBMAdapter(Adapter):
    """Stock DCBM forward — no adaptation, reference baseline."""
    name = "b0"

    def __init__(self, artifacts: dict, device: str = "cuda"):
        self.artifacts = artifacts
        self.device = device

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        return propagate(clip_emb, self.artifacts, device=self.device)["logits"]


class HeadSwapAdapter(Adapter):
    """Single cell-agnostic head replaces the stock head."""

    def __init__(self, artifacts: dict, head_path: Path, *,
                 name: str, device: str = "cuda"):
        if not head_path.exists():
            raise FileNotFoundError(f"{name}: missing head at {head_path}")
        self.artifacts = _swap_head(artifacts, _load_head_state(head_path),
                                    device=device)
        self.device = device
        self.name = name

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        return propagate(clip_emb, self.artifacts, device=self.device)["logits"]


class PerFamilyHeadAdapter(Adapter):
    """Per-corruption-family heads + optional detector routing.

    Loads dict[corruption] -> LinearProbe from `heads_dir/<corruption>/head.pt`.
    mode='oracle': prepare_cell picks heads[corruption] from known family tag.
    mode='detected': forward routes per-row via detector(scaler(a)).argmax(),
        where detector is the MLP trained in retrain.per_family.fit_per_family.
    """
    def __init__(self, artifacts: dict, heads_dir: Path, *,
                 corruptions: list[str], mode: str,
                 detector_path: Path | None = None, device: str = "cuda"):
        if mode not in ("oracle", "detected"):
            raise ValueError(f"mode must be 'oracle' or 'detected', got {mode!r}")
        if mode == "detected" and detector_path is None:
            raise ValueError("detected mode requires detector_path")
        self.mode = mode
        self.name = f"s3_v2_{mode}"
        self.corruptions = list(corruptions)
        self.device = device
        # Load all 10 heads, each into its own swapped-artifacts dict.
        self.artifacts_by_family: dict[str, dict] = {}
        for c in corruptions:
            head_path = heads_dir / c / "head.pt"
            if not head_path.exists():
                raise FileNotFoundError(f"{self.name}: missing head at {head_path}")
            self.artifacts_by_family[c] = _swap_head(
                artifacts, _load_head_state(head_path), device=device,
            )
        # Detector (only loaded for detected mode).
        self.detector = None
        if mode == "detected":
            from recovery.retrain.per_family import (
                FamilyDetector,
            )
            K = artifacts["centroids"].shape[0]
            det = FamilyDetector(input_dim=K, n_families=len(corruptions))
            det.load_state_dict(torch.load(detector_path, map_location="cpu"))
            det.eval().to(device)
            self.detector = det
        self.scaler = artifacts["scaler"]
        self._stock_artifacts = artifacts  # for clean-cell pass-through
        # Oracle mode needs to know which family the current cell is.
        self._current_family: str | None = None

    def prepare_cell(self, corruption: str, severity: int) -> None:
        # Clean cells use the stock head (no per-family head trained on clean-only).
        self._current_family = None if corruption == "clean" else corruption

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        # Clean → stock head.
        if self._current_family is None:
            return propagate(clip_emb, self._stock_artifacts, device=self.device)["logits"]
        if self.mode == "oracle":
            art = self.artifacts_by_family[self._current_family]
            return propagate(clip_emb, art, device=self.device)["logits"]
        # detected: route per-row by detector argmax over scaled K-dim activation.
        with torch.no_grad():
            # Single bank+softmax forward (shared across rows).
            centroids = self._stock_artifacts["centroids"].to(self.device)
            norms_sq_t = (centroids ** 2).sum(dim=1, keepdim=True).t()
            raw = (clip_emb.to(self.device).float() @ centroids.t()) / norms_sq_t
            concept_acts = torch.nn.functional.softmax(raw, dim=1).cpu()
            X = torch.from_numpy(self.scaler.transform(concept_acts.numpy())).float().to(self.device)
            family_idx = self.detector(X).argmax(dim=-1).cpu().tolist()
        # Run each row through the routed head. Group-by-family for batched
        # forwards (each family head is a Linear, batched inference is cheap).
        N, C = clip_emb.shape[0], self.artifacts_by_family[self.corruptions[0]]["linear_head"].linear.weight.shape[0]
        out = torch.zeros(N, C)
        for fi, fname in enumerate(self.corruptions):
            mask = torch.tensor([i == fi for i in family_idx])
            if not mask.any():
                continue
            sub_logits = propagate(
                clip_emb[mask], self.artifacts_by_family[fname], device=self.device,
            )["logits"]
            out[mask] = sub_logits
        return out


class RecoveryLayerAdapter(Adapter):
    """S2-V1: single closed-form recovery W_r applied post-softmax pre-scaler.
    Head is the stock (un-retrained) head — recovery does the work."""
    name = "s2_v1"

    def __init__(self, artifacts: dict, w_r_path: Path, *, device: str = "cuda",
                 adapt_clean: bool = True):
        if not w_r_path.exists():
            raise FileNotFoundError(f"s2_v1: missing W_r at {w_r_path}")
        self.artifacts = artifacts
        self.device = device
        self.adapt_clean = adapt_clean
        blob = torch.load(w_r_path, map_location="cpu")
        self.W_r = blob["W_r"] if isinstance(blob, dict) and "W_r" in blob else blob
        self._apply_recovery = True

    def prepare_cell(self, corruption: str, severity: int) -> None:
        # adapt_clean=True (default): this is a *unified* model — apply W_r on every
        # input, clean included, so the clean cell reports the adapted model (not stock).
        # W_r ≈ identity on clean, so any clean-acc drop is the honest cost of the
        # always-on recovery. adapt_clean=False restores the old oracle-gated behavior
        # (skip recovery on clean — assumes a clean/corrupt detector).
        self._apply_recovery = self.adapt_clean or (corruption != "clean")

    def _recovery_fn(self, a: torch.Tensor) -> torch.Tensor:
        return a @ self.W_r.to(a.device, a.dtype)

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        rfn = self._recovery_fn if self._apply_recovery else None
        return propagate(clip_emb, self.artifacts, device=self.device,
                         recovery_fn=rfn)["logits"]


class PerFamilyRecoveryAdapter(Adapter):
    """S2-V2: per-family recovery layers + optional detector routing.
    Same routing logic as PerFamilyHeadAdapter but swaps W_r per family instead of head."""

    def __init__(self, artifacts: dict, recovery_dir: Path, *,
                 corruptions: list[str], mode: str,
                 detector_path: Path | None = None, device: str = "cuda"):
        if mode not in ("oracle", "detected"):
            raise ValueError(f"mode must be 'oracle' or 'detected', got {mode!r}")
        if mode == "detected" and detector_path is None:
            raise ValueError("detected mode requires detector_path")
        self.mode = mode
        self.name = f"s2_v2_{mode}"
        self.corruptions = list(corruptions)
        self.artifacts = artifacts
        self.device = device
        self.W_r_by_family: dict[str, torch.Tensor] = {}
        for c in corruptions:
            p = recovery_dir / f"{c}.pt"
            if not p.exists():
                raise FileNotFoundError(f"{self.name}: missing W_r at {p}")
            blob = torch.load(p, map_location="cpu")
            self.W_r_by_family[c] = blob["W_r"] if isinstance(blob, dict) and "W_r" in blob else blob
        self.detector = None
        if mode == "detected":
            from recovery.retrain.per_family import (
                FamilyDetector,
            )
            K = artifacts["centroids"].shape[0]
            det = FamilyDetector(input_dim=K, n_families=len(corruptions))
            det.load_state_dict(torch.load(detector_path, map_location="cpu"))
            det.eval().to(device)
            self.detector = det
        self.scaler = artifacts["scaler"]
        self._current_family: str | None = None

    def prepare_cell(self, corruption: str, severity: int) -> None:
        self._current_family = None if corruption == "clean" else corruption

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        if self._current_family is None:
            return propagate(clip_emb, self.artifacts, device=self.device)["logits"]
        if self.mode == "oracle":
            W = self.W_r_by_family[self._current_family]
            rfn = lambda a: a @ W.to(a.device, a.dtype)
            return propagate(clip_emb, self.artifacts, device=self.device, recovery_fn=rfn)["logits"]
        # detected: route per-row.
        with torch.no_grad():
            centroids = self.artifacts["centroids"].to(self.device)
            norms_sq_t = (centroids ** 2).sum(dim=1, keepdim=True).t()
            raw = (clip_emb.to(self.device).float() @ centroids.t()) / norms_sq_t
            concept_acts_pre = torch.nn.functional.softmax(raw, dim=1).cpu()
            X = torch.from_numpy(self.scaler.transform(concept_acts_pre.numpy())).float().to(self.device)
            family_idx = self.detector(X).argmax(dim=-1).cpu().tolist()
        N, C = clip_emb.shape[0], self.artifacts["linear_head"].linear.weight.shape[0]
        out = torch.zeros(N, C)
        for fi, fname in enumerate(self.corruptions):
            mask = torch.tensor([i == fi for i in family_idx])
            if not mask.any():
                continue
            W = self.W_r_by_family[fname]
            rfn = lambda a, _W=W: a @ _W.to(a.device, a.dtype)
            sub_logits = propagate(
                clip_emb[mask], self.artifacts, device=self.device, recovery_fn=rfn,
            )["logits"]
            out[mask] = sub_logits
        return out


class RecoveryPlusHeadAdapter(Adapter):
    """S2+S3-V1: single recovery W_r (concept acts, pre-scaler) composed with a
    single swapped retrained head. Eval-only stacking — tests whether the two
    source-available corrections compound or conflict. Note the S3 head was
    trained on *un-recovered* corrupted activations, so feeding it recovered
    activations is a deliberate train/eval mismatch we are measuring."""

    def __init__(self, artifacts: dict, w_r_path: Path, head_path: Path, *,
                 name: str, device: str = "cuda", adapt_clean: bool = True):
        if not w_r_path.exists():
            raise FileNotFoundError(f"{name}: missing W_r at {w_r_path}")
        if not head_path.exists():
            raise FileNotFoundError(f"{name}: missing head at {head_path}")
        self.artifacts = _swap_head(artifacts, _load_head_state(head_path),
                                    device=device)
        self._stock_artifacts = artifacts  # for clean-cell pass-through (adapt_clean=False)
        self.device = device
        self.name = name
        self.adapt_clean = adapt_clean
        blob = torch.load(w_r_path, map_location="cpu")
        self.W_r = blob["W_r"] if isinstance(blob, dict) and "W_r" in blob else blob
        self._apply = True

    def prepare_cell(self, corruption: str, severity: int) -> None:
        # adapt_clean=True (default): unified model — apply recovery + swapped head on
        # clean too, so the clean cell reports the adapted model. False = old behavior
        # (stock head, no recovery on clean).
        self._apply = self.adapt_clean or (corruption != "clean")

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        if not self._apply:
            # Clean: no recovery, stock head (head retrain was corruption-only).
            return propagate(clip_emb, self._stock_artifacts, device=self.device)["logits"]
        rfn = lambda a: a @ self.W_r.to(a.device, a.dtype)
        return propagate(clip_emb, self.artifacts, device=self.device,
                         recovery_fn=rfn)["logits"]


class PerFamilyRecoveryHeadAdapter(Adapter):
    """S2+S3-V2 (oracle): per-family recovery W_r composed with per-family
    retrained head, both routed by the true corruption family. Oracle only —
    detected routing dropped (oracle ≈ detected, CONTRIBUTION §1)."""

    def __init__(self, artifacts: dict, recovery_dir: Path, heads_dir: Path, *,
                 corruptions: list[str], name: str, device: str = "cuda"):
        self.device = device
        self.name = name
        self.corruptions = list(corruptions)
        self.W_r_by_family: dict[str, torch.Tensor] = {}
        self.artifacts_by_family: dict[str, dict] = {}
        for c in corruptions:
            wp = recovery_dir / f"{c}.pt"
            if not wp.exists():
                raise FileNotFoundError(f"{name}: missing W_r at {wp}")
            blob = torch.load(wp, map_location="cpu")
            self.W_r_by_family[c] = blob["W_r"] if isinstance(blob, dict) and "W_r" in blob else blob
            hp = heads_dir / c / "head.pt"
            if not hp.exists():
                raise FileNotFoundError(f"{name}: missing head at {hp}")
            self.artifacts_by_family[c] = _swap_head(
                artifacts, _load_head_state(hp), device=device,
            )
        self._stock_artifacts = artifacts
        self._current_family: str | None = None

    def prepare_cell(self, corruption: str, severity: int) -> None:
        self._current_family = None if corruption == "clean" else corruption

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        if self._current_family is None:
            return propagate(clip_emb, self._stock_artifacts, device=self.device)["logits"]
        W = self.W_r_by_family[self._current_family]
        art = self.artifacts_by_family[self._current_family]
        rfn = lambda a: a @ W.to(a.device, a.dtype)
        return propagate(clip_emb, art, device=self.device, recovery_fn=rfn)["logits"]


def _cell_dir(conda_dir: Path, corruption: str, severity: int) -> Path:
    return conda_dir / f"{corruption}_sev{severity}"


def _resolve_corruptions(experiments_root: Path) -> list[str]:
    """Read canonical corruption list from `experiments/post_hoc_adaptation/config.yaml`."""
    import yaml
    cfg = yaml.safe_load((experiments_root / "post_hoc_adaptation" / "config.yaml").read_text())
    return list(cfg["corruptions"])


class _CondaShimAdapter(Adapter):
    """Shared base for CONDA conditions — owns a `DCBMCondaShim` and reloads
    cell-specific weights via `prepare_cell`."""

    def __init__(self, artifacts: dict, conda_dir: Path, *, device: str = "cuda"):
        from recovery.conda.model import DCBMCondaShim
        self.artifacts = artifacts
        self.conda_dir = conda_dir
        self.device = device
        self.shim = DCBMCondaShim.from_artifacts(artifacts, device=device)
        self.shim.eval()


class CondaCSAAdapter(_CondaShimAdapter):
    """Per-cell K×K projection on pre-softmax bank logits; B0 head."""
    name = "conda_csa"

    def prepare_cell(self, corruption: str, severity: int) -> None:
        if corruption == "clean":
            self.shim.reset_proj()
            return
        p = _cell_dir(self.conda_dir, corruption, severity) / "proj.pt"
        if not p.exists():
            raise FileNotFoundError(f"conda-csa proj missing: {p}")
        state = torch.load(p, map_location=self.device)
        self.shim.proj.weight.data.copy_(state["weight"].to(self.device))

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits, _, _ = self.shim(clip_emb.to(self.device))
        return logits.cpu()


class CondaLPAAdapter(_CondaShimAdapter):
    """Per-cell classifier head; bank K×K stays at identity."""
    name = "conda_lpa"

    def __init__(self, artifacts: dict, conda_dir: Path, *, device: str = "cuda"):
        super().__init__(artifacts, conda_dir, device=device)
        self.shim.reset_proj()  # LPA never touches proj
        # Snapshot B0 head to restore on clean cells.
        self._b0_head_weight = self.shim.classifier.weight.detach().clone()
        self._b0_head_bias = (
            self.shim.classifier.bias.detach().clone()
            if self.shim.classifier.bias is not None else None
        )

    def prepare_cell(self, corruption: str, severity: int) -> None:
        if corruption == "clean":
            self.shim.reset_classifier(self._b0_head_weight, self._b0_head_bias)
            return
        p = _cell_dir(self.conda_dir, corruption, severity) / "head.pt"
        if not p.exists():
            raise FileNotFoundError(f"conda-lpa head missing: {p}")
        state = torch.load(p, map_location=self.device)
        bias = state.get("bias")
        self.shim.reset_classifier(state["weight"].to(self.device),
                                   bias.to(self.device) if bias is not None else None)

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits, _, _ = self.shim(clip_emb.to(self.device))
        return logits.cpu()


class CondaCSALPAAdapter(CondaLPAAdapter):
    """CSA + LPA composed: per-cell K×K and per-cell head."""
    name = "conda_csa_lpa"

    def prepare_cell(self, corruption: str, severity: int) -> None:
        # Head first (CondaLPAAdapter path), then proj.
        super().prepare_cell(corruption, severity)
        if corruption == "clean":
            self.shim.reset_proj()
            return
        p = _cell_dir(self.conda_dir, corruption, severity) / "proj.pt"
        if not p.exists():
            raise FileNotFoundError(f"conda-csa_lpa proj missing: {p}")
        state = torch.load(p, map_location=self.device)
        self.shim.proj.weight.data.copy_(state["weight"].to(self.device))


# =============================================================================
# Adapter factory
# =============================================================================
SUPPORTED_CONDITIONS = (
    "b0", "s3_v1", "s3_v3",
    "s3_v2_oracle", "s3_v2_detected",
    "s2_v1", "s2_v2_oracle", "s2_v2_detected",
    "s2s3_v1", "s2s3_v2_oracle",
    "conda_csa", "conda_lpa", "conda_csa_lpa",
    "conda_csa_pooled_shrink03", "conda_csa_lpa_pooled_shrink03",
)
DEFERRED_CONDITIONS = ("external_2",)


def build_adapter(
    condition: str, artifacts: dict, *,
    dataset: str, experiments_root: Path, device: str = "cuda",
    ph_subdir: str = "post_hoc_adaptation", adapt_clean: bool = True,
) -> Adapter:
    """Construct the requested condition's adapter.

    `experiments_root` is the repo's `experiments/` directory; per-condition
    artifact paths are resolved under `experiments_root / ph_subdir`. Override
    `ph_subdir` (e.g. "post_hoc_adaptation_corrupted_bank") to score the same
    recovery conditions against an alternative bank's re-fit artifacts. The
    canonical corruption list (`_resolve_corruptions`) always reads the base
    `post_hoc_adaptation` config — the 10 families are shared across banks.
    """
    if condition in DEFERRED_CONDITIONS:
        raise NotImplementedError(f"condition {condition!r} deferred — not yet wired")
    if condition == "b0":
        return StockDCBMAdapter(artifacts, device=device)
    if condition in ("s3_v1", "s3_v3"):
        # S3-V1 lives under a sev tag subdir (default sev3) — matches
        # run_pooled.py + run_reweight.py conventions. V3 has no sev tag.
        head_dir = experiments_root / ph_subdir / condition.replace("s3_", "") / dataset
        head_path = (head_dir / "sev3" / "head.pt") if condition == "s3_v1" else (head_dir / "head.pt")
        return HeadSwapAdapter(artifacts, head_path, name=condition, device=device)
    if condition in ("s3_v2_oracle", "s3_v2_detected"):
        mode = condition.split("_")[-1]
        v2_dir = experiments_root / ph_subdir / "v2" / dataset
        from recovery.eval_grid import _resolve_corruptions
        corrs = _resolve_corruptions(experiments_root)
        return PerFamilyHeadAdapter(
            artifacts, v2_dir / "heads", corruptions=corrs, mode=mode,
            detector_path=(v2_dir / "detector.pt") if mode == "detected" else None,
            device=device,
        )
    if condition == "s2_v1":
        w_r_path = experiments_root / ph_subdir / "recovery" / dataset / "single" / "W_r.pt"
        return RecoveryLayerAdapter(artifacts, w_r_path, device=device, adapt_clean=adapt_clean)
    if condition in ("s2_v2_oracle", "s2_v2_detected"):
        mode = condition.split("_")[-1]
        rec_dir = experiments_root / ph_subdir / "recovery" / dataset / "per_family"
        v2_dir = experiments_root / ph_subdir / "v2" / dataset  # reuse S3-V2 detector
        from recovery.eval_grid import _resolve_corruptions
        corrs = _resolve_corruptions(experiments_root)
        return PerFamilyRecoveryAdapter(
            artifacts, rec_dir, corruptions=corrs, mode=mode,
            detector_path=(v2_dir / "detector.pt") if mode == "detected" else None,
            device=device,
        )
    if condition == "s2s3_v1":
        w_r_path = experiments_root / ph_subdir / "recovery" / dataset / "single" / "W_r.pt"
        head_path = experiments_root / ph_subdir / "v1" / dataset / "sev3" / "head.pt"
        return RecoveryPlusHeadAdapter(artifacts, w_r_path, head_path, name=condition,
                                       device=device, adapt_clean=adapt_clean)
    if condition == "s2s3_v2_oracle":
        rec_dir = experiments_root / ph_subdir / "recovery" / dataset / "per_family"
        heads_dir = experiments_root / ph_subdir / "v2" / dataset / "heads"
        from recovery.eval_grid import _resolve_corruptions
        corrs = _resolve_corruptions(experiments_root)
        return PerFamilyRecoveryHeadAdapter(
            artifacts, rec_dir, heads_dir, corruptions=corrs, name=condition, device=device,
        )
    if condition == "conda_csa":
        conda_dir = experiments_root / ph_subdir / "conda" / dataset / "csa"
        return CondaCSAAdapter(artifacts, conda_dir, device=device)
    if condition == "conda_csa_pooled_shrink03":
        # Same CSA adapter (loads proj.pt) — the proj was trained against a
        # pooled, isotropically-shrunk (s=0.3) source-stats metric that fixes
        # the rank-deficient bank-logit covariance. Metric-agnostic at eval.
        conda_dir = experiments_root / ph_subdir / "conda" / dataset / "csa_pooled_shrink03"
        return CondaCSAAdapter(artifacts, conda_dir, device=device)
    if condition == "conda_lpa":
        conda_dir = experiments_root / ph_subdir / "conda" / dataset / "lpa"
        return CondaLPAAdapter(artifacts, conda_dir, device=device)
    if condition == "conda_csa_lpa":
        conda_dir = experiments_root / ph_subdir / "conda" / dataset / "csa_lpa"
        return CondaCSALPAAdapter(artifacts, conda_dir, device=device)
    if condition == "conda_csa_lpa_pooled_shrink03":
        # CSA (pooled+shrink0.3 metric) composed with LPA head retrain.
        conda_dir = experiments_root / ph_subdir / "conda" / dataset / "csa_lpa_pooled_shrink03"
        return CondaCSALPAAdapter(artifacts, conda_dir, device=device)
    raise ValueError(
        f"unknown condition: {condition!r}. "
        f"Supported: {SUPPORTED_CONDITIONS}; Deferred: {DEFERRED_CONDITIONS}"
    )


#: Conditions whose forward uses a CR W_r (recovery/<ds>/{single,per_family}).
CR_CONDITIONS = ("s2_v1", "s2_v2_oracle", "s2_v2_detected", "s2s3_v1", "s2s3_v2_oracle")


def recovery_provenance(experiments_root: Path, dataset: str, *,
                        ph_subdir: str = "post_hoc_adaptation") -> dict:
    """CR solver provenance (single + per_family) read from the fit summaries.

    Stamped into eval outputs so every CR number carries the ridge that made it.
    Fits predating the solver switch carry no `solver` key -> "absolute_f32".
    """
    import json
    out = {}
    for variant in ("single", "per_family"):
        p = Path(experiments_root) / ph_subdir / "recovery" / dataset / variant / "summary.json"
        if not p.exists():
            out[variant] = None
            continue
        s = json.loads(p.read_text())
        solver = s.get("solver") or (s.get("provenance") or {}).get("solver") or "absolute_f32"
        rec = {"solver": solver, "summary_path": str(p)}
        if variant == "single":
            rec["ridge"] = s.get("ridge")
            rec["l2_reg"] = s.get("l2_reg")
        else:
            rec["l2_rel"] = s.get("l2_rel")
            rec["l2_reg"] = s.get("l2_reg")
            rec["cond_by_family"] = {f: (v.get("ridge") or {}).get("cond")
                                     for f, v in (s.get("per_family") or {}).items()}
        out[variant] = rec
    return out


# =============================================================================
# Grid sweep
# =============================================================================
def run_grid(
    adapter: Adapter, subset: TestSubset, *,
    dataset: str,
    corruptions: list[str], severities: list[int],
    clip_forward: Callable[[np.ndarray], torch.Tensor] | None,
    corrupt_fn: Callable[[list[str], str, int], np.ndarray] | None,
    cache_root: Path | None = None,
    include_clean: bool = True,
    batch_size: int = 128,
) -> list[CellMetrics]:
    """Iterate cells, apply adapter, compute metrics. Returns one row per cell."""
    rows: list[CellMetrics] = []
    labels = subset.labels

    if include_clean:
        adapter.prepare_cell("clean", 0)
        emb = subset.clean_clip_emb
        logits = adapter.forward(emb)
        rows.append(eval_cell_logits(logits, labels, corruption="clean", severity=0))

    for corruption in corruptions:
        for severity in severities:
            emb = get_or_compute_cell_emb(
                dataset=dataset, subset=subset,
                corruption=corruption, severity=severity,
                clip_forward=clip_forward, corrupt_fn=corrupt_fn,
                cache_root=cache_root, batch_size=batch_size,
            )
            adapter.prepare_cell(corruption, severity)
            logits = adapter.forward(emb)
            rows.append(eval_cell_logits(
                logits, labels, corruption=corruption, severity=severity,
            ))
    return rows


def rows_to_dicts(rows: list[CellMetrics]) -> list[dict]:
    return [asdict(r) for r in rows]
