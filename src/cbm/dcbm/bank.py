"""DCBM concept-bank helpers.

Clean bank: K-means + medoid bank from a segcrop blob, and the crop key behind each bank centroid.
Same recipe as upstream utils/dcbm.py (cluster_image_concepts / centroid_concepts with
centroid_method='median'): L2-normalise for clustering, take the medoid of the raw
members per cluster, so every concept is one real SAM2 crop.

Corrupted bank (thesis App. G, experiments/corrupted_concept_bank): DCBM centroids rebuilt from
crops cut out of corrupted images. Corruption is inserted AFTER SAM2: SAM2 (concept generation) is
held fixed, each subset image is corrupted at native resolution, the crops are re-cut with the saved
clean SAM2 bboxes (so corrupt and clean crops differ only by the corruption), CLIP-embedded, and
clustered with the same KMeans(random_state=42) + medoid recipe. The upstream crop writer swaps the
R and B channels (cv2.imwrite of an RGB array); the swap is reproduced in memory before CLIP.
Bboxes come from one torch.load of data/Segments/stats/<ds>_SAM2_STATS*.torch.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from cbm.dcbm.pipeline import _resolve_dcbm_repo

# Canonical 10-corruption order (matches resolve_corruptions("combined")).
CORRUPTION_FAMILIES = (
    "motion_blur", "gaussian_noise", "jpeg_compression", "fog",
    "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
    "patch_masking", "row_column_dropout", "structured_pixel_dropout",
)

UPSAMPLE_TARGET = 1024  # long-side resize target, matches Phase-1 SAM2 pipeline



def _medoid(M: np.ndarray) -> np.ndarray:
    """Member L1-nearest the per-dim median (upstream centroid_method='median')."""
    med = np.median(M, axis=0)
    return M[np.abs(M - med).sum(axis=1).argmin()]


def stack_segcrop_emb(blob) -> np.ndarray:
    """(N, D) float32 array of the raw (un-normalised) crop embeddings in a segcrop blob."""
    if isinstance(blob, (str, Path)):
        blob = torch.load(blob, weights_only=False)
    return np.stack([blob[k][0].cpu().numpy() if torch.is_tensor(blob[k][0])
                     else np.asarray(blob[k][0]) for k in blob]).astype(np.float32)


def centroids_from_segcrop(blob, n_clusters: int, *, random_state: int = 42,
                           n_init: int | str = 10) -> torch.Tensor:
    """KMeans over (L2-normalised) crop embeddings → (K, D) medoid bank.

    Mirrors utils/dcbm.py: normalise for clustering, cap K at crop count, take the
    medoid of the *raw* (un-normalised) members per cluster. `blob` may be a segcrop
    dict, a path to one, or an already-stacked (N, D) ndarray (from `stack_segcrop_emb`,
    so the 720 MB blob is loaded once when sweeping many (K, seed) combos).

    `random_state` seeds KMeans (default 42 = the baseline-bank recipe); `n_init` is the
    sklearn restart count (lower = faster, e.g. 3 for a large K sweep).
    """
    emb = blob if isinstance(blob, np.ndarray) else stack_segcrop_emb(blob)
    k = min(n_clusters, emb.shape[0])
    normed = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    labels = KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit_predict(normed)
    cents = np.stack([_medoid(emb[labels == c]) for c in range(k)])
    return torch.from_numpy(cents).float()


def _stack_emb(blob, keys=None):
    keys = list(blob) if keys is None else keys
    out = []
    for k in keys:
        e = blob[k][0]
        out.append(e.float() if torch.is_tensor(e) else torch.tensor(e, dtype=torch.float32))
    return torch.stack(out)


def bank_crop_keys(clean_blob, frozen_centroids, *, tol: float = 1.0e-3) -> list[str]:
    """Recover the crop key behind each frozen-bank centroid.

    Because centroid_method='median' (medoid), every centroid is exactly one clean
    crop embedding. We match each centroid to its crop in `clean_blob` by cosine
    (≈1). Returns keys aligned 1:1 with `frozen_centroids` rows. Raises if any
    centroid lacks an exact match (→ frozen bank built from a different segcrop
    snapshot than `clean_blob`).
    """
    keys = list(clean_blob)
    En = F.normalize(_stack_emb(clean_blob, keys), dim=1)
    Cn = F.normalize(frozen_centroids.float(), dim=1)
    sims = Cn @ En.t()                       # (K, N)
    best = sims.argmax(dim=1)
    bestv = sims.gather(1, best.unsqueeze(1)).squeeze(1)
    bad = int((bestv < 1.0 - tol).sum())
    if bad:
        raise ValueError(
            f"{bad}/{len(bestv)} centroids have no exact crop match "
            f"(min cos {bestv.min():.4f}); frozen bank likely from a different "
            f"segcrop snapshot than the given clean_blob"
        )
    return [keys[i] for i in best.tolist()]


def load_sam2_bboxes(dataset: str, dcbm_repo: Path | None = None) -> dict[str, list[list[int]]]:
    """Load {stem: [[x,y,w,h], ...]} from the Phase-1 SAM2 STATS blob(s).

    CIFAR ships one merged file; ImageNet ships 4 shards we merge here. Drops the
    bookkeeping keys (total_no_masks_count, total_img_wo_masks).
    """
    repo = _resolve_dcbm_repo(dcbm_repo)
    stats_dir = repo / "data" / "Segments" / "stats"
    tag = {"cifar10": "cifar10", "imagenet": "imagenet"}[dataset]

    merged = stats_dir / f"{tag}_SAM2_STATS.torch"
    if merged.exists():
        files = [merged]
    else:
        files = sorted(stats_dir.glob(f"{tag}_SAM2_STATS_shard*of*.torch"))
    if not files:
        raise FileNotFoundError(
            f"no SAM2 stats found under {stats_dir} for {tag} "
            f"(expected {tag}_SAM2_STATS.torch or *_shardNofM.torch)"
        )

    bboxes: dict[str, list[list[int]]] = {}
    for f in files:
        stats = torch.load(f, weights_only=False)
        for stem, s in stats.items():
            if not isinstance(s, dict) or "segments" not in s:
                continue  # total_* bookkeeping keys
            bboxes[stem] = [list(map(int, b)) for b in s["segments"]]
    if not bboxes:
        raise RuntimeError(f"parsed 0 bbox entries from {[str(f) for f in files]}")
    return bboxes


def _resize_for_bank(img_rgb: np.ndarray, dataset: str) -> np.ndarray:
    """Replicate the Phase-1 long-side-1024 resize so saved bboxes align.

    CIFAR: cubic-upsample to 1024 (the _patch_resize_for_cifar monkey-patch).
    ImageNet: linear-downscale only if long side > 1024, else passthrough
    (utilities/SAM2.resize_image).
    """
    h, w = img_rgb.shape[:2]
    long_side = max(h, w)
    if dataset == "cifar10":
        if long_side >= UPSAMPLE_TARGET:
            return img_rgb
        scale = UPSAMPLE_TARGET / long_side
        return cv2.resize(img_rgb, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_CUBIC)
    # imagenet / default — upstream downscale-only path (INTER_LINEAR default)
    if long_side <= UPSAMPLE_TARGET:
        return img_rgb
    scale = UPSAMPLE_TARGET / long_side
    return cv2.resize(img_rgb, (int(w * scale), int(h * scale)))


def _family_for(stem: str, corruption: str) -> str:
    """Resolve the corruption family for one image.

    A specific family name → that family for every image. "mixed" → one family
    per image, deterministically assigned by stem (the bank analog of the pooled
    recovery set). Assignment is stable across runs (no global RNG).
    """
    if corruption == "mixed":
        return CORRUPTION_FAMILIES[hash(stem) % len(CORRUPTION_FAMILIES)]
    if corruption not in CORRUPTION_FAMILIES:
        raise ValueError(f"unknown corruption {corruption!r}; "
                         f"expected 'mixed' or one of {CORRUPTION_FAMILIES}")
    return corruption


def recut_from_rgb(
    rgb: np.ndarray,
    bboxes: list[list[int]],
    dataset: str,
    corruption: str,
    severity: int,
    stem: str,
    *,
    seed_salt: int | None = None,
) -> list[Image.Image]:
    """Corrupt an already-decoded RGB image, re-cut every clean bbox → PIL crops.

    Split out of `corrupt_and_recut` so a caller with many corruptions of the
    SAME image (per-seed / per-family copy banks) decodes the file once and calls
    this per (corruption, seed). `seed_salt=None` reproduces the original
    single-pass hash exactly (byte-for-byte with the existing corrupted bank);
    an int salt folds into the corruption RNG so per-seed copies differ.
    """
    from recovery.pair_gen import apply_corruption_train  # lazy: avoids a package cycle
    family = _family_for(stem, corruption)
    key = (stem, family, severity) if seed_salt is None else (stem, family, severity, seed_salt)
    cseed = hash(key) & 0xFFFFFFFF
    corrupted = apply_corruption_train(dataset, rgb, family, severity, seed=cseed)
    corrupted = _resize_for_bank(corrupted, dataset)

    H, W = corrupted.shape[:2]
    crops: list[Image.Image] = []
    for (x, y, w, h) in bboxes:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            crops.append(None)  # degenerate bbox — keep index alignment
            continue
        crop = corrupted[y0:y1, x0:x1][..., ::-1]   # reverse channels (imwrite quirk)
        crops.append(Image.fromarray(np.ascontiguousarray(crop)))
    return crops


def corrupt_and_recut(
    img_path: str,
    bboxes: list[list[int]],
    dataset: str,
    corruption: str,
    severity: int,
    stem: str,
    *,
    seed_salt: int | None = None,
) -> list[Image.Image]:
    """Corrupt the full image, re-cut every clean bbox, return CLIP-ready PIL crops.

    Channels are reversed (crop[..., ::-1]) to reproduce the upstream
    imwrite-RGB→PIL-read swap so corrupt crops match the clean ones byte-for-byte
    modulo the corruption itself. See `recut_from_rgb` for `seed_salt`.
    """
    bgr = cv2.imread(img_path)
    if bgr is None:
        raise FileNotFoundError(f"cv2.imread returned None for {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return recut_from_rgb(rgb, bboxes, dataset, corruption, severity, stem,
                          seed_salt=seed_salt)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_corrupted_segcrop(
    *,
    dataset: str,
    subset_images: list[tuple[str, str, str]],   # (stem, class_label, abs_path)
    bboxes: dict[str, list[list[int]]],
    corruption: str,
    severity: int,
    model,
    preprocess,
    device: str,
    out_file: Path,
    batch_size: int = 64,
    checkpoint_every: int = 2000,
    max_seconds: float | None = None,
) -> dict:
    """Build a corrupted analog of segcrop_<Dataset>_SAM2_<model>.torch.

    Schema matches upstream: {crop_filename: [embedding_tensor<D>, class_str]}
    with keys "<stem>_OUT_CROP_<i>_X_.jpg" (same as the clean crops). Saved to
    out_file. Crops are embedded fully in-memory — nothing is written crop-by-crop
    to disk (Lustre-storm avoidance).

    Resumable for chained short SLURM segments: the blob + a `.progress.json`
    sidecar (processed stems) are checkpointed every `checkpoint_every` images and
    reloaded on restart, so each segment only processes NEW images. If
    `max_seconds` is set, the segment checkpoints and returns cleanly before that
    wall (leave headroom under the SLURM cap so the kill can't truncate a save).
    The sidecar is removed only when the full subset is done → its absence signals
    completion to the chain.
    """
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    progress_file = out_file.with_suffix(".progress.json")

    embeddings: dict = {}
    done: set[str] = set()
    if out_file.exists() and progress_file.exists():
        embeddings = torch.load(out_file, weights_only=False)
        done = set(json.load(open(progress_file)))
        print(f"[resume] {len(embeddings)} crops, {len(done)} images already done", flush=True)

    t0 = time.time()

    pend_imgs: list[Image.Image] = []
    pend_keys: list[str] = []
    pend_cls: list[str] = []

    def flush():
        if not pend_imgs:
            return
        batch = torch.stack([preprocess(im) for im in pend_imgs]).to(device)
        with torch.no_grad():
            # raw encode_image (no L2 norm), .cpu() — matches clip_embed.compute_embeddings_batched
            # exactly (fp16 on GPU); centroids_from_segcrop upcasts to float32 when clustering.
            feats = model.encode_image(batch).cpu()
        for k, c, e in zip(pend_keys, pend_cls, feats):
            embeddings[k] = [e, c]
        pend_imgs.clear(); pend_keys.clear(); pend_cls.clear()

    def checkpoint():
        flush()
        _atomic_save(embeddings, out_file)
        json.dump(sorted(done), open(progress_file, "w"))

    n_new = 0
    hit_budget = False
    for stem, cls, path in tqdm.tqdm(subset_images, desc=f"corrupt-embed → {out_file.name}"):
        if stem in done:
            continue
        if max_seconds is not None and time.time() - t0 > max_seconds:
            hit_budget = True
            break
        bb = bboxes.get(stem)
        if bb:
            crops = corrupt_and_recut(path, bb, dataset, corruption, severity, stem)
            for i, crop in enumerate(crops):
                if crop is None:
                    continue
                pend_imgs.append(crop)
                pend_keys.append(f"{stem}_OUT_CROP_{i}_X_.jpg")
                pend_cls.append(cls)
                if len(pend_imgs) >= batch_size:
                    flush()
        done.add(stem)          # mark done even if 0 crops (don't reprocess next segment)
        n_new += 1
        if n_new % checkpoint_every == 0:
            checkpoint()
    checkpoint()

    if hit_budget:
        print(f"[budget] hit max_seconds — {len(done)}/{len(subset_images)} images done, "
              f"{len(embeddings)} crops. Re-run to resume.", flush=True)
        return embeddings

    # full subset complete → drop the sidecar so the chain sees "done"
    if progress_file.exists():
        progress_file.unlink()
    if not embeddings:
        raise RuntimeError("produced 0 corrupted crop embeddings")
    print(f"wrote {len(embeddings)} corrupted crop embeddings → {out_file}", flush=True)
    return embeddings


def corrupt_bank_keyed(corrupt_blob, bank_keys: list[str]):
    """Corrupt centroids aligned 1:1 with a frozen bank's crops (keyed build).

    For the degenerate/medoid case: corrupt_C[i] = the corrupted embedding of the
    crop that frozen clean_C[i] came from. Returns (corrupt_C, kept_idx) where
    kept_idx indexes the frozen rows that had a producible corrupt crop (some may
    be dropped if their bbox went degenerate under corruption); align clean_C with
    clean_C[kept_idx] before comparing.
    """
    if isinstance(corrupt_blob, (str, Path)):
        corrupt_blob = torch.load(corrupt_blob, weights_only=False)
    kept_idx, embs = [], []
    for i, k in enumerate(bank_keys):
        if k in corrupt_blob:
            kept_idx.append(i)
            e = corrupt_blob[k][0]
            embs.append(e.float() if torch.is_tensor(e) else torch.tensor(e, dtype=torch.float32))
    return torch.stack(embs), kept_idx


def paired_drift(clean_C: torch.Tensor, corrupt_C: torch.Tensor) -> dict:
    """Row-wise drift for ALREADY-ALIGNED banks (keyed build: row i = same crop).

    Unlike centroid_drift (Hungarian), this keeps the identity pairing — the
    correct measure when corrupt_C[i] is literally the corrupted clean_C[i].
    """
    assert clean_C.shape == corrupt_C.shape, "paired_drift needs equal, aligned banks"
    a = F.normalize(clean_C.float(), dim=1)
    b = F.normalize(corrupt_C.float(), dim=1)
    cos = (a * b).sum(dim=1).numpy()
    l2 = (clean_C.float() - corrupt_C.float()).norm(dim=1).numpy()
    return {
        "mode": "paired",
        "n": int(clean_C.shape[0]),
        "cos_mean": float(cos.mean()),
        "cos_median": float(np.median(cos)),
        "cos_p10": float(np.percentile(cos, 10)),
        "l2_mean": float(l2.mean()),
    }


def centroid_drift(clean_C: torch.Tensor, corrupt_C: torch.Tensor) -> dict:
    """Optimal bipartite match clean↔corrupt centroids by cosine; report drift.

    Returns matched-cosine {mean, median, p10} and matched-L2 mean. Requires equal
    K; if K differs (silent K-cap can make corrupt K smaller) we match min(K) and
    report the unmatched count.
    """
    A = F.normalize(clean_C.float(), dim=1)
    B = F.normalize(corrupt_C.float(), dim=1)
    cos = (A @ B.t()).numpy()                       # (Kc, Kk) cosine sims
    row, col = linear_sum_assignment(-cos)          # maximise total cosine
    matched_cos = cos[row, col]
    matched_l2 = (clean_C[row] - corrupt_C[col]).norm(dim=1).numpy()
    return {
        "n_matched": int(len(row)),
        "n_clean": int(clean_C.shape[0]),
        "n_corrupt": int(corrupt_C.shape[0]),
        "cos_mean": float(matched_cos.mean()),
        "cos_median": float(np.median(matched_cos)),
        "cos_p10": float(np.percentile(matched_cos, 10)),
        "l2_mean": float(matched_l2.mean()),
    }

