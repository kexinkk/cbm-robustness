"""Phase 5 — per-cell CONDA adaptation (CSA / LPA / CSA+LPA).

Offline per-cell loop:
  1. fresh DCBMCondaShim per cell (proj=I, classifier=B0 head)
  2. corrupted-test CLIP-emb for (corruption, severity) — uses the eval-grid
     test subset (n=1000) so adaptation and evaluation share the same input;
     cache shared at `data/post_hoc_adaptation/test_clip_emb/<ds>/`
  3. pseudo-labels: CONDA's CLIP-ZS + B0-probe argmax-by-higher-logit ensemble
  4. `adapt_cell(...)` mutates `shim.proj` (CSA) and/or `shim.classifier` (LPA)
  5. save per-cell artefacts:
       conda/<ds>/csa/<corruption>_sev<s>/proj.pt          (csa, csa_lpa)
       conda/<ds>/lpa/<corruption>_sev<s>/head.pt          (lpa, csa_lpa)
       conda/<ds>/csa_lpa/<corruption>_sev<s>/{proj,head}.pt

Usage:
    python run_conda.py --dataset cifar10 --cell csa --corruption gaussian_noise --severity 3
    python run_conda.py --dataset imagenet --cell csa_lpa --corruption fog --severity 5

Array-driven via conda_adapt.sbatch (one task per (cell, corruption, severity)).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from corruptions.corruption_eval import (  # noqa: E402
    _build_cifar10_corrupt_fn, _build_imagenet_corrupt_fn,
    _clip_forward_factory, _load_clip,
)
from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from cbm.dcbm.pipeline import propagate  # noqa: E402
from recovery.conda.adaptations import adapt_cell  # noqa: E402
from recovery.conda.model import DCBMCondaShim  # noqa: E402
from references.zs_text import (  # noqa: E402
    class_names_for, clip_zero_shot_logits, encode_class_text,
    pseudo_label_diagnostics, pseudo_label_ensemble,
)
from recovery.eval_grid import (  # noqa: E402
    get_or_compute_cell_emb, load_test_subset,
)
from common.seeding import set_all_seeds  # noqa: E402


def _cell_out_dir(dataset: str, cell: str, corruption: str, severity: int) -> Path:
    return (
        REPO_ROOT / "experiments" / "post_hoc_adaptation" / "conda"
        / dataset / cell / f"{corruption}_sev{severity}"
    )


def _load_source_stats(dataset: str, device: str, path: str | None = None) -> dict:
    """Load source-stats produced by run_conda_source_stats.py.

    Default: `conda/<ds>/source_stats.pt` (per-class). A pooled file (`pooled=True`,
    one shared precision) is broadcast back to C references so the Mahalanobis
    loss sees the LDA tied-covariance metric without per-class copies.
    """
    p = Path(path) if path else (
        REPO_ROOT / "experiments" / "post_hoc_adaptation" / "conda" / dataset / "source_stats.pt"
    )
    if not p.exists():
        raise FileNotFoundError(
            f"source_stats missing: {p} — run conda_source_stats.sbatch first"
        )
    blob = torch.load(p, map_location=device, weights_only=False)
    precisions = blob["precisions"]
    if blob.get("pooled") or len(precisions) == 1:
        shared = precisions[0].to(device).float()
        C = int(blob["num_classes"])
        precision_list = [shared] * C  # references — no copies
        print(f"[run_conda] pooled source_stats: 1 shared K×K precision → {C} classes "
              f"(cond≈{blob.get('precision_cond_median'):.2e})")
    else:
        precision_list = [P.to(device).float() for P in precisions]
    return {
        "mean": [m.to(device).float() for m in blob["means"]],
        "precision": precision_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument("--cell", required=True, choices=("csa", "lpa", "csa_lpa"))
    parser.add_argument("--corruption", required=True)
    parser.add_argument("--severity", required=True, type=int, choices=(1, 2, 3, 4, 5))
    parser.add_argument(
        "--textspan_config",
        default=str(REPO_ROOT / "experiments" / "textspan_stability" / "config.yaml"),
    )
    parser.add_argument(
        "--cache_root", default=None,
        help="Test-emb cache (default: data/post_hoc_adaptation/test_clip_emb/).",
    )
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-1)
    parser.add_argument("--reg_frob_coeff", type=float, default=0.1,
                        help="CSA Frobenius anchor coeff on (proj − I).")
    parser.add_argument("--reg_elastic_coeff", type=float, default=1.0,
                        help="LPA elastic-net coeff (pre-normalisation by C*K).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir", default=None,
        help="Override default per-cell output dir. Used by sweep scripts to "
             "redirect to experiments/post_hoc_adaptation/conda_sweep/<tag>/...",
    )
    parser.add_argument("--skip_existing", action="store_true",
                        help="Exit cleanly if cell already adapted (array-rerun safe).")
    parser.add_argument(
        "--bank_ckpt", default=None,
        help="Checkpoint dir name under CHECKPOINT_DIR (default <dataset>_baseline). "
             "Use the corrupt-bank ckpt to adapt in its concept space.",
    )
    parser.add_argument("--source_stats_path", default=None,
                        help="Override source-stats file (CSA only). Use the pooled "
                             "source_stats_pooled.pt to swap the per-class Mahalanobis "
                             "metric for the LDA tied-covariance one.")
    parser.add_argument("--use_gt_labels", action="store_true",
                        help="Diagnostic only — use ground-truth labels in CSA's Mahalanobis "
                             "loss instead of pseudo-labels. Isolates label-noise from "
                             "K=2048 Mahalanobis math. Violates source-free TTA; never deploy.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("CONDA adapt requires GPU")
    set_all_seeds(args.seed)

    out_dir = (
        Path(args.out_dir) if args.out_dir
        else _cell_out_dir(args.dataset, args.cell, args.corruption, args.severity)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    proj_path = out_dir / "proj.pt"
    head_path = out_dir / "head.pt"

    # Skip-if-exists for array reruns.
    if args.skip_existing and summary_path.exists():
        if args.cell == "csa" and proj_path.exists():
            print(f"[run_conda] skip — exists: {summary_path}")
            return
        if args.cell == "lpa" and head_path.exists():
            print(f"[run_conda] skip — exists: {summary_path}")
            return
        if args.cell == "csa_lpa" and proj_path.exists() and head_path.exists():
            print(f"[run_conda] skip — exists: {summary_path}")
            return

    print(f"[run_conda] {args.dataset} {args.cell} {args.corruption}_sev{args.severity}")

    # --- artifacts + shim (per-cell fresh; CSA proj=I, LPA classifier=stock head) ---
    art_dir = CHECKPOINT_DIR / (args.bank_ckpt or f"{args.dataset}_baseline")
    print(f"[run_conda] bank_ckpt={art_dir.name}")
    artifacts = load_cbm_artifacts(art_dir, device=device)
    shim = DCBMCondaShim.from_artifacts(artifacts, device=device)

    # --- source stats (CSA only) ---
    source_stats = (
        _load_source_stats(args.dataset, device, path=args.source_stats_path)
        if "csa" in args.cell else None
    )

    # --- test subset (matches eval-grid one-for-one) ---
    ts_cfg = yaml.safe_load(open(args.textspan_config))
    ts_per_ds = ts_cfg["per_dataset"][args.dataset]
    n_per_class = int(ts_per_ds["n_per_class"])
    n_classes = ts_per_ds.get("n_classes")
    ts_seed = int(ts_cfg.get("seed", 42))
    subset = load_test_subset(
        args.dataset, artifacts,
        n_per_class=n_per_class, n_classes=n_classes, seed=ts_seed, device=device,
    )
    print(f"[run_conda] subset N={len(subset.image_ids)} (matches eval-grid)")

    # --- corrupted CLIP-emb (cached at data/post_hoc_adaptation/test_clip_emb/...) ---
    cache_root = Path(args.cache_root) if args.cache_root else (
        REPO_ROOT / "data" / "post_hoc_adaptation" / "test_clip_emb"
    )
    clip_model, preprocess = _load_clip(device)
    clip_forward = _clip_forward_factory(clip_model, preprocess, device)
    corrupt_fn = (
        _build_cifar10_corrupt_fn(subset.class_names_by_id)
        if args.dataset == "cifar10" else
        _build_imagenet_corrupt_fn(subset.class_names_by_id)
    )
    t_emb = time.time()
    corrupt_emb = get_or_compute_cell_emb(
        dataset=args.dataset, subset=subset,
        corruption=args.corruption, severity=args.severity,
        clip_forward=clip_forward, corrupt_fn=corrupt_fn,
        cache_root=cache_root, batch_size=128,
    ).to(device)
    print(f"[run_conda] corrupt_emb {tuple(corrupt_emb.shape)} "
          f"({'cached' if (time.time() - t_emb) < 2 else 'computed'} "
          f"in {time.time() - t_emb:.1f}s)")

    # --- pseudo-labels (CLIP-ZS + B0-probe ensemble) ---
    class_names = class_names_for(args.dataset)
    text_features = encode_class_text(clip_model, class_names, device=device)
    zs_logits = clip_zero_shot_logits(corrupt_emb, text_features).cpu()
    with torch.no_grad():
        lp_logits = propagate(corrupt_emb, artifacts, device=device)["logits"].cpu()
    pseudo_y = pseudo_label_ensemble(zs_logits, lp_logits).to(device)
    diag = pseudo_label_diagnostics(zs_logits, lp_logits, true_labels=subset.labels)
    print(f"[run_conda] pseudo diag: zs={diag['frac_from_zs']:.2f} "
          f"lp={diag['frac_from_lp']:.2f} "
          f"agree={diag['agree_zs_lp']:.2f} "
          f"acc_pseudo={diag['acc_pseudo']:.3f} "
          f"acc_zs={diag['acc_zs']:.3f} acc_lp={diag['acc_lp']:.3f}")

    if args.use_gt_labels:
        print(f"[run_conda] ⚠ DIAGNOSTIC MODE: overriding pseudo_y with GT labels "
              f"(acc_pseudo was {diag['acc_pseudo']:.3f}, GT is 1.000 by construction)")
        pseudo_y = subset.labels.to(device)
        diag["used_gt_labels"] = True
        diag["acc_pseudo_original"] = diag["acc_pseudo"]
        diag["acc_pseudo"] = 1.0

    # --- adapt ---
    t_adapt = time.time()
    history = adapt_cell(
        shim, cell=args.cell,
        clip_emb=corrupt_emb, pseudo_y=pseudo_y,
        source_stats_torch=source_stats,
        n_steps=args.n_steps, batch_size=args.batch_size, lr=args.lr,
        reg_frob_coeff=args.reg_frob_coeff,
        reg_elastic_coeff=args.reg_elastic_coeff,
        log_every=max(1, args.n_steps // 4),
        seed=args.seed,
    )
    adapt_wall = time.time() - t_adapt
    final_csa = history["losses_csa"][-1] if history["losses_csa"] else None
    final_lpa = history["losses_lpa"][-1] if history["losses_lpa"] else None
    print(f"[run_conda] adapt wall={adapt_wall:.1f}s "
          f"final_csa={final_csa} final_lpa={final_lpa}")

    # --- post-adapt eval (sanity) on subset.labels ---
    shim.eval()
    with torch.no_grad():
        logits, _, _ = shim(corrupt_emb)
        acc_adapted = float((logits.argmax(-1).cpu() == subset.labels).float().mean())
        b0_acc = float((lp_logits.argmax(-1) == subset.labels).float().mean())
    print(f"[run_conda] post-adapt acc={acc_adapted:.3f} vs B0={b0_acc:.3f}")

    # --- save ---
    if args.cell in ("csa", "csa_lpa"):
        torch.save({"weight": shim.proj.weight.detach().cpu()}, proj_path)
    if args.cell in ("lpa", "csa_lpa"):
        bias = shim.classifier.bias
        torch.save(
            {"weight": shim.classifier.weight.detach().cpu(),
             "bias": bias.detach().cpu() if bias is not None else None},
            head_path,
        )
    summary = {
        "dataset": args.dataset,
        "cell": args.cell,
        "corruption": args.corruption,
        "severity": args.severity,
        "n_subset": len(subset.image_ids),
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "source_stats_path": args.source_stats_path,
        "wall_seconds_adapt": round(adapt_wall, 1),
        "loss_final_csa": final_csa,
        "loss_final_lpa": final_lpa,
        "acc_adapted_pre_eval": acc_adapted,
        "acc_b0_corrupt": b0_acc,
        "pseudo_label_diag": diag,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[run_conda] saved → {out_dir}")


if __name__ == "__main__":
    main()
