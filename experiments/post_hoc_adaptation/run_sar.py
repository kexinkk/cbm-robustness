"""Phase 5 Track C — SAR per-cell adaptation (Niu et al. ICLR 2023).

Adapts CLIP-ViT-B/16 visual encoder LN γ/β on the corrupted test cell, then
evaluates accuracy on the same cell (standard TTA "adapt-and-predict" protocol;
matches CONDA's `acc_adapted_pre_eval` reporting).

Per-cell output: experiments/post_hoc_adaptation/sar/<ds>/<corruption>_sev<s>/
    ln_state.pt    adapted LN params (52 tensors)
    summary.json   {acc_sar, acc_b0, history, hyperparams}

Usage:
    python run_sar.py --dataset cifar10 --corruption fog --severity 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from corruptions.corruption_eval import (  # noqa: E402
    _build_cifar10_corrupt_fn, _build_imagenet_corrupt_fn, _load_class_names,
)
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from cbm.dcbm.pipeline import propagate, propagate_clean, stratified_sampler  # noqa: E402
from recovery.sar import (  # noqa: E402
    SARModel, sar_adapt_cell, softmax_entropy,
)


def _per_class_for_ds(ds: str) -> int:
    return 100 if ds == "cifar10" else 1


def _load_clip(device: str):
    import clip
    model, preprocess = clip.load("ViT-B/16", device=device, jit=False)
    return model, preprocess


def _images_iter_factory(image_ids, corruption, severity, corrupt_fn, preprocess,
                         batch_size, device):
    """Returns a thunk; each call yields preprocessed image batches."""
    from PIL import Image
    def thunk():
        for start in range(0, len(image_ids), batch_size):
            ids_b = image_ids[start:start + batch_size]
            imgs_b = corrupt_fn(ids_b, corruption, severity)  # (B, H, W, 3) uint8
            pil = [Image.fromarray(img) for img in imgs_b]
            batch = torch.stack([preprocess(im) for im in pil])
            yield batch
    return thunk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument("--corruption", required=True)
    parser.add_argument("--severity", required=True, type=int, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--n_steps", type=int, default=1, help="SAR epochs over test set")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="SAR paper default")
    parser.add_argument("--rho", type=float, default=0.05, help="SAM neighborhood radius")
    parser.add_argument("--entropy_margin", type=float, default=0.4,
                        help="× log(num_classes) for reliable-sample threshold")
    parser.add_argument("--reset_threshold", type=float, default=0.2,
                        help="× log(num_classes) for model-reset EMA threshold")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    device = args.device
    out_dir = (
        Path(args.out_dir) if args.out_dir
        else REPO_ROOT / "experiments" / "post_hoc_adaptation" / "sar"
             / args.dataset / f"{args.corruption}_sev{args.severity}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    ln_state_path = out_dir / "ln_state.pt"
    if args.skip_existing and summary_path.exists():
        print(f"[run_sar] skip-existing: {summary_path}")
        return

    # --- load artifacts + test subset ---
    art_dir = CHECKPOINT_DIR / f"{args.dataset}_baseline"
    artifacts = load_cbm_artifacts(art_dir, device=device)
    clean = propagate_clean(args.dataset, artifacts=artifacts, device=device)
    picked_ids, picked_idx = stratified_sampler(
        clean["image_ids"], clean["labels"],
        n_per_class=_per_class_for_ds(args.dataset), n_classes=None, seed=args.seed,
    )
    pos = torch.as_tensor(picked_idx, dtype=torch.long)
    labels = clean["labels"][pos]
    print(f"[run_sar] subset N={len(picked_ids)} (n_per_class={_per_class_for_ds(args.dataset)})")

    # --- load CLIP + build SARModel ---
    clip_model, preprocess = _load_clip(device)
    sar_model = SARModel(clip_model.visual, artifacts, device=device)
    n_ln = sum(p.numel() for p in sar_model.ln_params())
    print(f"[run_sar] SARModel: {n_ln} LN params trainable")

    # --- corrupt_fn for this cell ---
    class_names_by_id = _load_class_names(args.dataset, picked_ids)
    if args.dataset == "cifar10":
        corrupt_fn = _build_cifar10_corrupt_fn(class_names_by_id)
    else:
        corrupt_fn = _build_imagenet_corrupt_fn(class_names_by_id)
    iter_fn = _images_iter_factory(
        picked_ids, args.corruption, args.severity, corrupt_fn, preprocess,
        args.batch_size, device,
    )

    # --- B0 baseline on this cell (pre-adaptation, for delta reporting) ---
    print(f"[run_sar] pre-adapt eval (B0)…")
    sar_model.eval()
    with torch.no_grad():
        b0_logits_chunks = []
        for images_b in iter_fn():
            logits = sar_model(images_b.to(device))
            b0_logits_chunks.append(logits.cpu())
        b0_logits = torch.cat(b0_logits_chunks, dim=0)
    acc_b0 = float((b0_logits.argmax(-1) == labels).float().mean())
    print(f"[run_sar] acc_b0 = {acc_b0:.3f}")

    # --- SAR adapt ---
    print(f"[run_sar] adapting LN ({args.n_steps} epoch(s), lr={args.lr}, rho={args.rho})…")
    sar_model.train()
    t0 = time.time()
    history = sar_adapt_cell(
        sar_model, iter_fn,
        n_steps=args.n_steps, lr=args.lr, rho=args.rho,
        entropy_margin=args.entropy_margin, reset_threshold=args.reset_threshold,
        device=device,
    )
    adapt_wall = time.time() - t0

    # --- post-adapt eval ---
    sar_model.eval()
    with torch.no_grad():
        sar_logits_chunks = []
        for images_b in iter_fn():
            logits = sar_model(images_b.to(device))
            sar_logits_chunks.append(logits.cpu())
        sar_logits = torch.cat(sar_logits_chunks, dim=0)
    acc_sar = float((sar_logits.argmax(-1) == labels).float().mean())
    n_classes = sar_logits.shape[-1]
    k = min(5, n_classes)
    if k > 1:
        topk = sar_logits.topk(k, dim=-1).indices
        top5 = float((topk == labels.unsqueeze(-1)).any(dim=-1).float().mean())
    else:
        top5 = acc_sar
    loss_mean = float(torch.nn.functional.cross_entropy(sar_logits, labels).item())
    print(f"[run_sar] acc_sar = {acc_sar:.3f}  (Δ vs B0 = {(acc_sar - acc_b0) * 100:+.2f}pp)")
    print(f"[run_sar] adapt wall = {adapt_wall:.1f}s  resets = {len(history['reset_events'])}")

    # --- save ---
    torch.save({n: p.detach().cpu() for n, p in
                __import__('recovery.sar.model',
                           fromlist=['collect_ln_params']).collect_ln_params(sar_model.visual)},
               ln_state_path)
    summary = {
        "dataset": args.dataset,
        "corruption": args.corruption,
        "severity": args.severity,
        "n_subset": len(picked_ids),
        "n_per_class": _per_class_for_ds(args.dataset),
        "seed": args.seed,
        "n_steps": args.n_steps,
        "lr": args.lr,
        "rho": args.rho,
        "batch_size": args.batch_size,
        "entropy_margin": args.entropy_margin,
        "reset_threshold": args.reset_threshold,
        "acc_b0": acc_b0,
        "acc_sar": acc_sar,
        "top5_acc": top5,
        "loss_mean": loss_mean,
        "wall_seconds_adapt": adapt_wall,
        "n_reset_events": len(history["reset_events"]),
        "history_summary": {
            "n_batches": len(history["loss"]),
            "first_5_losses": history["loss"][:5],
            "last_5_losses": history["loss"][-5:],
            "mean_frac_reliable": (
                sum(history["frac_reliable"]) / len(history["frac_reliable"])
                if history["frac_reliable"] else None
            ),
        },
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[run_sar] saved → {out_dir}")


if __name__ == "__main__":
    main()
