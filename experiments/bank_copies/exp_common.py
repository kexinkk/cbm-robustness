"""Shared glue for the CAB (corruption-augmented bank) study.

Owns: config load, canonical paths, frozen-bank load, bank-key resolution
(centroid → source crop, persisted so eval/refit never touch the 720 MB clean
blob), and copy-bank load/assembly.

Copy banks are stored per-seed as assembled (K, D) tensors aligned 1:1 with the
frozen bank C0: `copies/seed<s>/<family>_sev<S>.pt` = {"C": (K,D), "kept_idx":
LongTensor, ...}. Missing rows (a bbox that went degenerate under corruption)
are filled with C0[k] so every copy bank is full-K — a max-pool with such a row
just falls back to the clean prototype, which is the correct no-op.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from cbm.dcbm.pipeline import (  # noqa: E402
    _resolve_dcbm_repo, _UPSTREAM_DATASET_NAME, _DEFAULT_MODEL_TAG,
)

CLEAN_KEY = "clean"


# =============================================================================
# Config + paths
# =============================================================================
def load_cfg() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def copies_dir(seed: int) -> Path:
    return HERE / "copies" / f"seed{seed}"


def copy_bank_path(seed: int, family: str, severity: int) -> Path:
    return copies_dir(seed) / f"{family}_sev{severity}.pt"


def bank_keys_path() -> Path:
    return HERE / "copies" / "bank_keys.json"


def eval_dir(condition: str, seed: int) -> Path:
    return HERE / "eval" / condition / f"seed{seed}"


def refit_dir(condition: str, seed: int) -> Path:
    return HERE / "refit" / condition / f"seed{seed}"


# =============================================================================
# Frozen bank + upstream embeddings
# =============================================================================
def frozen_artifacts(cfg: dict, device: str = "cpu") -> dict:
    return load_cbm_artifacts(CHECKPOINT_DIR / cfg["frozen_bank_ckpt"], device=device)


def clean_segcrop_path(dataset: str, model: str) -> Path:
    repo = _resolve_dcbm_repo(None)
    name = _UPSTREAM_DATASET_NAME[dataset]
    return repo / "data" / "Segments" / f"segcrop_{name}_SAM2_{model}.torch"


def upstream_train_emb(dataset: str):
    """(ids, emb[N,D] float32, class_names[N]) for the clean train split."""
    from cbm.dcbm.pipeline import _read_upstream_emb
    repo = _resolve_dcbm_repo(None)
    name = _UPSTREAM_DATASET_NAME[dataset]
    path = repo / "data" / "Embeddings" / f"images_{name}_train_{_DEFAULT_MODEL_TAG}.torch"
    return _read_upstream_emb(path)


def canonical_cls_to_idx(dataset: str) -> dict[str, int]:
    """{class_name: idx} = sorted-unique test class names (canonical order)."""
    from cbm.dcbm.pipeline import _read_upstream_emb
    repo = _resolve_dcbm_repo(None)
    name = _UPSTREAM_DATASET_NAME[dataset]
    test_path = repo / "data" / "Embeddings" / f"images_{name}_test_{_DEFAULT_MODEL_TAG}.torch"
    _, _, test_names = _read_upstream_emb(test_path)
    return {c: i for i, c in enumerate(sorted(set(test_names)))}


# =============================================================================
# Bank-key resolution (centroid → crop key), persisted
# =============================================================================
def resolve_bank_keys(cfg: dict, *, force: bool = False) -> list[str]:
    """Crop key behind each frozen medoid centroid (aligned 1:1 with C0 rows).

    Loads the 720 MB clean segcrop blob ONCE and caches the result to
    `copies/bank_keys.json` so subsequent build/eval passes are blob-free.
    """
    p = bank_keys_path()
    if p.exists() and not force:
        return json.loads(p.read_text())["bank_keys"]

    from cbm.dcbm.bank import bank_crop_keys
    art = frozen_artifacts(cfg, device="cpu")
    C0 = art["centroids"].float()
    clean_blob = torch.load(clean_segcrop_path(cfg["dataset"], cfg["model"]),
                            weights_only=False)
    keys = bank_crop_keys(clean_blob, C0)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"bank_keys": keys, "K": len(keys)}, indent=1))
    return keys


def bank_keys_to_needed(bank_keys: list[str]) -> dict[str, set[int]]:
    """{stem: {crop_index, ...}} — which crops each source image must contribute.

    Keys are `<stem>_OUT_CROP_<i>_X_.jpg` (upstream crop naming).
    """
    needed: dict[str, set[int]] = {}
    for k in bank_keys:
        stem, i = parse_crop_key(k)
        needed.setdefault(stem, set()).add(i)
    return needed


def parse_crop_key(key: str) -> tuple[str, int]:
    """`<stem>_OUT_CROP_<i>_X_.jpg` → (stem, i)."""
    marker = "_OUT_CROP_"
    j = key.index(marker)
    stem = key[:j]
    i = int(key[j + len(marker):].split("_", 1)[0])
    return stem, i


# =============================================================================
# Copy-bank load / assembly
# =============================================================================
def assemble_copy_bank(embed_blob: dict, bank_keys: list[str], C0: torch.Tensor):
    """Assemble a full (K, D) copy bank from a keyed embedding blob.

    Rows present in `embed_blob` take the corrupted embedding; absent rows fall
    back to C0[k]. Returns (C_copy (K,D) float32, kept_idx LongTensor).
    """
    K, D = C0.shape
    C = C0.clone().float()
    kept: list[int] = []
    for k, key in enumerate(bank_keys):
        if key in embed_blob:
            e = embed_blob[key][0]
            C[k] = e.float() if torch.is_tensor(e) else torch.tensor(e, dtype=torch.float32)
            kept.append(k)
    return C, torch.tensor(kept, dtype=torch.long)


def load_refit_artifacts(cfg: dict, condition: str, seed: int, C0: torch.Tensor,
                         *, device: str = "cpu") -> dict:
    """Artifacts dict with a re-fit (scaler, head) over C0 — for the *_refit
    conditions. `centroids` stays C0 (CAB pools banks at eval, not from here)."""
    import pickle
    from cbm.dcbm.persistence import LinearProbe
    d = refit_dir(condition, seed)
    with open(d / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    state = torch.load(d / "linear_head.pt", map_location="cpu")
    num_classes, K = state["linear.weight"].shape
    head = LinearProbe(int(K), int(num_classes))
    head.load_state_dict(state)
    head.to(device).eval()
    return {"centroids": C0, "scaler": scaler, "linear_head": head, "manifest": {}}


def load_copy_banks(cfg: dict, seed: int, *, device: str = "cpu") -> dict[str, torch.Tensor]:
    """{family: (K,D)} for one seed at the legacy scalar `severity`. Does NOT
    include C0 — callers pool it in explicitly from `frozen_artifacts`."""
    banks: dict[str, torch.Tensor] = {}
    for fam in cfg["families"]:
        p = copy_bank_path(seed, fam, cfg["severity"])
        if not p.exists():
            raise FileNotFoundError(f"copy bank missing (run build_copies first): {p}")
        banks[fam] = torch.load(p, map_location=device)["C"].float()
    return banks


def bank_severities(cfg: dict) -> list[int]:
    return [int(x) for x in cfg.get("bank_severities", [cfg["severity"]])]


def load_copy_banks_multisev(cfg: dict, seed: int, *, severities: list[int] | None = None,
                             device: str = "cpu") -> dict[tuple[str, int], torch.Tensor]:
    """{(family, severity): (K,D)} — the v2 augmented-bank axis (Setting 1 pool).

    Does NOT include C0. Missing (family, sev) banks raise (run build_copies with
    the full `bank_severities` first)."""
    sevs = severities or bank_severities(cfg)
    banks: dict[tuple[str, int], torch.Tensor] = {}
    for fam in cfg["families"]:
        for sev in sevs:
            p = copy_bank_path(seed, fam, int(sev))
            if not p.exists():
                raise FileNotFoundError(f"copy bank missing (build sev {sev} first): {p}")
            banks[(fam, int(sev))] = torch.load(p, map_location=device)["C"].float()
    return banks
