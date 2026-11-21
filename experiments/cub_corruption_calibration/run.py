"""CUB-200 severity calibration: PSNR / SSIM vs clean for 10 corruption types
× 5 severities on a 500-image class-stratified subset.

Mirror of `experiments/corruption_baselines/run.py`, adapted to CUB's one
difference: there is no distributed CUB-C, so ALL 10 corruptions are generated
in-memory (4 Hendrycks-natural via `apply_hendrycks_imagenet`, 6 sensor via the
`SENSOR_TRANSFORMS` classes). CIFAR/ImageNet loaded their 4 natural families from
Hendrycks's distributed trees; CUB calibrates the natural four too.

Does not involve DCBM / CLIP — pure image-similarity calibration. CPU-bound.

Usage:
    python experiments/cub_corruption_calibration/run.py            # 500 imgs, seed 42
    python experiments/cub_corruption_calibration/run.py --subset 500 --seed 42

I/O: clean pixels are read from `cub_dir()/images/<class>/<img>` — set
`DCBM_CUB_DIR` to the $TMPDIR-staged tar tree (see the sbatch). The test-split
enumeration (image_ids + class names) comes from the cached CUB test embeddings
blob, so no directory walk is needed.

Output: writes `experiments/cub_corruption_calibration/summary.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchvision import transforms as T

from corruptions import (
    HENDRYCKS_IMAGENET_TRANSFORMS,
    SENSOR_TRANSFORMS,
    apply_hendrycks_imagenet,
)
from datasets.paths import cub_dir

SEVERITIES = (1, 2, 3, 4, 5)
HERE = Path(__file__).resolve().parent
NATURAL = list(HENDRYCKS_IMAGENET_TRANSFORMS)  # motion_blur, gaussian_noise, jpeg_compression, fog


# ---------- test-split enumeration ----------

def _cub_test_emb_path(model_tag: str) -> Path:
    repo = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
    return repo / "data" / "Embeddings" / f"images_CUB_test_{model_tag}.torch"


def load_test_index(model_tag: str) -> tuple[list[str], np.ndarray, dict[str, str]]:
    """Return (image_ids, integer labels, image_id→class_name) for CUB test.

    Schema: {image_id: [emb_tensor, class_name_str]}. Labels are the sorted-set
    class index (matches pipeline.propagate_clean / the deployed head order).
    """
    src = _cub_test_emb_path(model_tag)
    if not src.exists():
        raise FileNotFoundError(f"CUB test embeddings missing: {src}")
    blob = torch.load(str(src), map_location="cpu", weights_only=False)
    image_ids = list(blob.keys())
    class_names = [blob[k][1] for k in image_ids]
    cls_to_idx = {c: i for i, c in enumerate(sorted(set(class_names)))}
    labels = np.array([cls_to_idx[c] for c in class_names], dtype=np.int64)
    return image_ids, labels, dict(zip(image_ids, class_names))


# ---------- stratified subset (exactly `total`, spread across classes) ----------

def stratified_subset(labels: np.ndarray, total: int, rng: np.random.Generator) -> np.ndarray:
    """Pick exactly `total` indices spread as evenly as possible over classes.

    200 CUB classes, total=500 → base 2/class (=400), +1 for a seeded set of
    100 classes (=500). Deterministic under `rng`.
    """
    classes = np.unique(labels)
    n_classes = len(classes)
    base, extra = divmod(total, n_classes)
    order = rng.permutation(n_classes)
    bonus = set(order[:extra].tolist())
    out: list[int] = []
    for j, c in enumerate(classes):
        k = base + (1 if j in bonus else 0)
        pool = np.flatnonzero(labels == c)
        k = min(k, len(pool))
        out.extend(rng.choice(pool, size=k, replace=False).tolist())
    return np.sort(np.array(out, dtype=np.int64))


# ---------- clean-image loading ----------

def load_clean_subset(
    image_ids: list[str],
    class_names_by_id: dict[str, str],
    indices: np.ndarray,
    *,
    size: int = 224,
    resize: int = 256,
) -> np.ndarray:
    """Load selected clean CUB images as uint8 HWC (N, size, size, 3).

    Resize(256)+CenterCrop(224), matching the ImageNet calibration column and the
    corruption forward path (`cub_corruption_eval._cub_clean_image`).
    """
    cc = T.Compose([T.Resize(resize), T.CenterCrop(size)])
    out = np.empty((len(indices), size, size, 3), dtype=np.uint8)
    for i, idx in enumerate(indices):
        image_id = image_ids[idx]
        p = cub_dir() / "images" / class_names_by_id[image_id] / image_id
        with Image.open(p) as im:
            out[i] = np.asarray(cc(im.convert("RGB")))
    return out


# ---------- metrics ----------

def psnr_ssim_per_image(clean_hwc: np.ndarray, corrupted_hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(clean_hwc)
    psnr = np.empty(n, dtype=np.float64)
    ssim = np.empty(n, dtype=np.float64)
    for i in range(n):
        psnr[i] = peak_signal_noise_ratio(clean_hwc[i], corrupted_hwc[i], data_range=255)
        ssim[i] = structural_similarity(clean_hwc[i], corrupted_hwc[i], data_range=255, channel_axis=2)
    return psnr, ssim


def aggregate(psnr: np.ndarray, ssim: np.ndarray) -> dict:
    finite = np.isfinite(psnr)
    return {
        "psnr_mean": float(psnr[finite].mean()) if finite.any() else float("inf"),
        "psnr_std": float(psnr[finite].std()) if finite.any() else 0.0,
        "ssim_mean": float(ssim.mean()),
        "ssim_std": float(ssim.std()),
        "n": int(len(psnr)),
        "n_inf_psnr": int((~finite).sum()),
    }


# ---------- corruption application ----------

def apply_natural_uint8(clean_hwc: np.ndarray, name: str, severity: int, base_seed: int) -> np.ndarray:
    """Apply a Hendrycks-natural corruption to uint8 HWC images (generated,
    since no distributed CUB-C exists). Deterministic per (base_seed, sev, i)."""
    out = np.empty_like(clean_hwc)
    for i in range(len(clean_hwc)):
        seed = (base_seed * 100_000 + severity * 1_000 + i) & 0xFFFFFFFF
        out[i] = apply_hendrycks_imagenet(clean_hwc[i], name, severity, seed=seed)
    return out


def apply_sensor_uint8(clean_hwc: np.ndarray, name: str, severity: int, base_seed: int) -> np.ndarray:
    cls = SENSOR_TRANSFORMS[name]
    out = np.empty_like(clean_hwc)
    for i in range(len(clean_hwc)):
        tensor_chw = torch.from_numpy(clean_hwc[i]).permute(2, 0, 1)
        g = torch.Generator().manual_seed(base_seed * 100_000 + severity * 1_000 + i)
        corrupted = cls(severity=severity, generator=g)(tensor_chw)
        out[i] = corrupted.permute(1, 2, 0).numpy().astype(np.uint8)
    return out


# ---------- pipeline ----------

def run_cub(cfg: dict, subset_size: int, seed: int) -> dict:
    model_tag = cfg.get("model_name", "CLIP-ViT-B16")
    size = int(cfg.get("image_size", 224))
    resize = int(cfg.get("resize", 256))

    image_ids, labels, class_names_by_id = load_test_index(model_tag)
    rng = np.random.default_rng(seed)
    indices = stratified_subset(labels, subset_size, rng)
    clean_subset = load_clean_subset(
        image_ids, class_names_by_id, indices, size=size, resize=resize,
    )
    print(f"  cub: clean subset loaded, shape {clean_subset.shape}", flush=True)

    results: dict = {}
    for corruption in NATURAL:
        results[corruption] = {}
        for severity in SEVERITIES:
            corr_subset = apply_natural_uint8(clean_subset, corruption, severity, seed)
            psnr, ssim = psnr_ssim_per_image(clean_subset, corr_subset)
            results[corruption][f"severity_{severity}"] = aggregate(psnr, ssim)
            print(f"  cub/{corruption:25s} sev{severity}: "
                  f"psnr={psnr.mean():.2f}±{psnr.std():.2f}, ssim={ssim.mean():.3f}±{ssim.std():.3f}",
                  flush=True)
    for name in SENSOR_TRANSFORMS:
        results[name] = {}
        for severity in SEVERITIES:
            corr_subset = apply_sensor_uint8(clean_subset, name, severity, seed)
            psnr, ssim = psnr_ssim_per_image(clean_subset, corr_subset)
            results[name][f"severity_{severity}"] = aggregate(psnr, ssim)
            print(f"  cub/{name:25s} sev{severity}: "
                  f"psnr={psnr.mean():.2f}±{psnr.std():.2f}, ssim={ssim.mean():.3f}±{ssim.std():.3f}",
                  flush=True)
    return {"n_subset": int(len(indices)), "corruptions": results}


# ---------- entry ----------

def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=HERE / "summary.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    subset_size = args.subset if args.subset is not None else int(cfg["subset_size"])
    seed = args.seed if args.seed is not None else int(cfg["seed"])

    print(f"[config] dataset=cub, subset={subset_size}, seed={seed}", flush=True)
    t0 = time.time()
    dataset_results = run_cub(cfg, subset_size, seed)
    elapsed = time.time() - t0

    summary = {
        "config": {"severities": list(SEVERITIES)},
        "datasets": {
            "cub": {
                "config": {"subset": subset_size, "seed": seed},
                "git_commit": git_sha(),
                "elapsed_seconds": round(elapsed, 1),
                **dataset_results,
            }
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] wrote {args.out} (elapsed {elapsed:.1f}s)")


if __name__ == "__main__":
    main()
