"""Verify vendored Hendrycks corruptions vs distributed Hendrycks files.

For both datasets × {motion_blur, gaussian_noise, jpeg_compression, fog} ×
{sev 1, 3, 5}:
  - apply vendored algorithmic corruption to a clean test/val image
  - load the same image at the same severity from the distributed file
    (`data/raw/CIFAR-10-C/<corruption>.npy` or
     `data/raw/ImageNet-C/<corruption>/<sev>/<wnid>/<image_id>`)
  - report pixel-L1 mean / max, plus a side-by-side PNG strip

Expected outcomes (per `hendrycks_cifar10.py` + `hendrycks_imagenet.py` docstrings):
  - jpeg_compression: byte-identical (deterministic; same input + same quality)
  - gaussian_noise / fog: distribution-similar, NOT byte-identical (Hendrycks
    used `np.random.normal/uniform` without published seed → can't replay)
  - motion_blur: distribution-similar, NOT byte-identical (Wand substitution)

Acceptance: visual eyeball + pixel-L1 mean < 30 (out of 255) on stochastic
corruptions. Lower expected for jpeg.

Output:
    experiments/post_hoc_adaptation/vendor_verification.json
    output/vendor_verify/{cifar10,imagenet}_<corruption>_strip.png

Usage:
    python run_vendor_verify.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from corruptions import (  # noqa: E402
    apply_hendrycks_cifar10,
    apply_hendrycks_imagenet,
)
from corruptions.imagenet_c import imagenet_c_severity_dir  # noqa: E402
from datasets.paths import cifar10_c_dir  # noqa: E402


CORRUPTIONS = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog"]
SEVERITIES = [1, 3, 5]
N_SAMPLES = 5
SEED = 42

OUT_PNG_DIR = REPO_ROOT / "output" / "vendor_verify"
OUT_PNG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = HERE / "vendor_verification.json"


def _pixel_l1(a: np.ndarray, b: np.ndarray) -> dict:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    diff = np.abs(a - b)
    return {
        "mean": float(diff.mean()),
        "max": float(diff.max()),
        "p95": float(np.percentile(diff, 95)),
    }


def _strip(images: list[np.ndarray], labels: list[str]) -> Image.Image:
    """Hstack [(clean), vendored×sevs, distributed×sevs] uint8 RGB strips."""
    H = images[0].shape[0]
    # Resize each image to common H if needed (CIFAR is 32; ImageNet 224)
    target_H = max(im.shape[0] for im in images)
    target_H = max(target_H, 64)  # ensure CIFAR strips visible
    pil = []
    for im, lbl in zip(images, labels):
        p = Image.fromarray(im.astype(np.uint8))
        if p.size[1] != target_H:
            ratio = target_H / p.size[1]
            p = p.resize((int(p.size[0] * ratio), target_H), Image.NEAREST)
        pil.append(p)
    W = sum(p.size[0] for p in pil) + 4 * (len(pil) - 1)
    out = Image.new("RGB", (W, target_H), color=(0, 0, 0))
    x = 0
    for p in pil:
        out.paste(p, (x, 0))
        x += p.size[0] + 4
    return out


# -----------------------------------------------------------------------------
# CIFAR-10 verification
# -----------------------------------------------------------------------------
def verify_cifar10(report: dict) -> None:
    print("\n=== CIFAR-10 ===")
    rng = np.random.RandomState(SEED)
    # torchvision ordering matches Hendrycks's `dset.CIFAR10(train=False)` loop.
    cifar = torchvision.datasets.CIFAR10(
        root=str(REPO_ROOT / "data" / "raw"), train=False, download=False
    )
    test_imgs = cifar.data  # (10000, 32, 32, 3) uint8
    idxs = rng.choice(test_imgs.shape[0], size=N_SAMPLES, replace=False)
    print(f"  sample idxs: {idxs.tolist()}")

    cdir = cifar10_c_dir()  # data/raw/CIFAR-10-C
    report["cifar10"] = {}
    for corruption in CORRUPTIONS:
        distributed_blob = np.load(str(cdir / f"{corruption}.npy"), mmap_mode="r")
        # Hendrycks: indices [i*10000 : (i+1)*10000] are severity i+1 in original order.
        report["cifar10"][corruption] = {}
        # Save a strip for one fixed (corruption, sample-idx-0)
        idx0 = int(idxs[0])
        strip_imgs = [test_imgs[idx0]]
        strip_labels = ["clean"]
        for sev in (1, 2, 3, 4, 5):
            v_imgs, d_imgs, l1s = [], [], []
            for i in idxs:
                clean = test_imgs[i]
                np.random.seed(int(i) * 100 + sev * 7)  # deterministic per (i, sev)
                vendored = apply_hendrycks_cifar10(clean, corruption, sev, seed=None)
                distributed = distributed_blob[(sev - 1) * 10000 + i]
                v_imgs.append(vendored)
                d_imgs.append(distributed)
                l1s.append(_pixel_l1(vendored, distributed))
            agg = {
                "mean": float(np.mean([l["mean"] for l in l1s])),
                "max": float(np.max([l["max"] for l in l1s])),
                "p95": float(np.mean([l["p95"] for l in l1s])),
            }
            report["cifar10"][corruption][f"sev{sev}"] = agg
            print(f"  {corruption:20s} sev{sev}: pixel-L1 mean={agg['mean']:6.2f} "
                  f"p95={agg['p95']:6.2f} max={agg['max']:6.2f}")
            if sev in SEVERITIES:
                strip_imgs.extend([v_imgs[0], d_imgs[0]])
                strip_labels.extend([f"vend_s{sev}", f"dist_s{sev}"])
        strip = _strip(strip_imgs, strip_labels)
        strip.save(OUT_PNG_DIR / f"cifar10_{corruption}_strip.png")
        print(f"  -> strip: output/vendor_verify/cifar10_{corruption}_strip.png")


# -----------------------------------------------------------------------------
# ImageNet-C verification (val split, 4 selected corruptions)
# -----------------------------------------------------------------------------
def verify_imagenet(report: dict) -> None:
    print("\n=== ImageNet ===")
    rng = np.random.RandomState(SEED)
    val_root = REPO_ROOT / "data" / "imagenet" / "test"  # ILSVRC2012 val set under wnid dirs (project convention)
    wnids = sorted([d.name for d in val_root.iterdir() if d.is_dir()])[:N_SAMPLES * 2]
    # Pick N_SAMPLES (wnid, image_filename) pairs deterministically.
    samples = []
    for wnid in wnids[:N_SAMPLES]:
        files = sorted((val_root / wnid).glob("*.JPEG"))
        if files:
            samples.append((wnid, files[0].name))
    print(f"  sample (wnid, img): {samples}")

    from torchvision import transforms as T
    cc = T.Compose([T.Resize(256), T.CenterCrop(224)])

    report["imagenet"] = {}
    for corruption in CORRUPTIONS:
        report["imagenet"][corruption] = {}
        strip_imgs, strip_labels = [], []
        # Use first sample for the strip
        wnid0, img0_name = samples[0]
        with Image.open(val_root / wnid0 / img0_name) as im:
            strip_imgs.append(np.array(cc(im.convert("RGB"))))
            strip_labels.append("clean")
        for sev in (1, 2, 3, 4, 5):
            dsev = imagenet_c_severity_dir(corruption, sev)
            v_imgs, d_imgs, l1s = [], [], []
            for wnid, img_name in samples:
                with Image.open(val_root / wnid / img_name) as im:
                    clean = np.array(cc(im.convert("RGB")))
                seed = abs(hash((wnid, img_name, corruption, sev))) & 0xFFFFFFFF
                vendored = apply_hendrycks_imagenet(clean, corruption, sev, seed=seed)
                with Image.open(dsev / wnid / img_name) as im:
                    distributed = np.array(im.convert("RGB"))
                # ImageNet-C images are 224×224 already (Hendrycks pre-CC'd)
                if distributed.shape != vendored.shape:
                    # crop/resize to match
                    distributed = np.array(
                        Image.fromarray(distributed).resize(
                            (vendored.shape[1], vendored.shape[0]), Image.BILINEAR
                        )
                    )
                v_imgs.append(vendored)
                d_imgs.append(distributed)
                l1s.append(_pixel_l1(vendored, distributed))
            agg = {
                "mean": float(np.mean([l["mean"] for l in l1s])),
                "max": float(np.max([l["max"] for l in l1s])),
                "p95": float(np.mean([l["p95"] for l in l1s])),
            }
            report["imagenet"][corruption][f"sev{sev}"] = agg
            print(f"  {corruption:20s} sev{sev}: pixel-L1 mean={agg['mean']:6.2f} "
                  f"p95={agg['p95']:6.2f} max={agg['max']:6.2f}")
            if sev in SEVERITIES:
                strip_imgs.extend([v_imgs[0], d_imgs[0]])
                strip_labels.extend([f"vend_s{sev}", f"dist_s{sev}"])
        strip = _strip(strip_imgs, strip_labels)
        strip.save(OUT_PNG_DIR / f"imagenet_{corruption}_strip.png")
        print(f"  -> strip: output/vendor_verify/imagenet_{corruption}_strip.png")


def main() -> None:
    report: dict = {
        "n_samples": N_SAMPLES,
        "seed": SEED,
        "expected_byte_identical": ["jpeg_compression"],
        "expected_distribution_match": ["gaussian_noise", "fog", "motion_blur"],
        "note": "Hendrycks's code uses np.random with unpublished seed → "
                "stochastic corruptions match distribution, not bytes. "
                "motion_blur additionally uses pure-numpy substitute for Wand "
                "(per hendrycks_*.py docstrings).",
    }
    verify_cifar10(report)
    verify_imagenet(report)

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSummary → {OUT_JSON}")


if __name__ == "__main__":
    main()
