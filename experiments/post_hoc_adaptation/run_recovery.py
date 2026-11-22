"""Phase 5 S2 reframe — fit concept-activation recovery layer(s).

Variants:
    --variant single      → S2-V1: one global K×K W_r over all corruptions/severities
    --variant per_family  → S2-V2: one W_r per corruption family

Output:
    experiments/post_hoc_adaptation/recovery/<ds>/single/{W_r.pt, summary.json}
    experiments/post_hoc_adaptation/recovery/<ds>/per_family/{<family>.pt, summary.json}

Usage:
    python run_recovery.py --dataset cifar10  --variant single
    python run_recovery.py --dataset imagenet --variant per_family
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recovery.recovery import (  # noqa: E402
    fit_recovery_per_family, fit_recovery_single,
    fit_recovery_single_streaming, load_pairs_pooled,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument("--variant", required=True, choices=("single", "per_family"))
    parser.add_argument("--cache_root", default=None,
                        help="Pair-cache root (default: data/post_hoc_adaptation/)")
    parser.add_argument("--out_dir", default=None,
                        help="Override output dir (default: experiments/post_hoc_adaptation/recovery/<ds>/<variant>/)")
    parser.add_argument("--severities", type=int, nargs="+", default=None,
                        help="Severities to pool (default: from config.yaml)")
    parser.add_argument("--solver", default=None, choices=("absolute_f32", "relative_f64", "absolute_f64"),
                        help="CR ridge solver (default: config.yaml recovery.solver, "
                             "else legacy absolute_f32)")
    parser.add_argument("--l2_rel", type=float, default=None,
                        help="relative ridge (relative_f64); default config recovery.l2_rel")
    parser.add_argument("--l2_reg", type=float, default=None,
                        help="absolute ridge (absolute_f32); default config recovery.l2_reg or 1e-4")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    corruptions = cfg["corruptions"]
    severities = tuple(args.severities or cfg["severities"])
    rcfg = cfg.get("recovery", {}) or {}
    solver = args.solver or rcfg.get("solver", "absolute_f32")
    l2_rel = float(args.l2_rel if args.l2_rel is not None else rcfg.get("l2_rel", 1.0e-3))
    l2_reg = float(args.l2_reg if args.l2_reg is not None else rcfg.get("l2_reg", 1.0e-4))
    try:
        git_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short",
                                           "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
            text=True).strip())
    except Exception:
        git_sha, git_dirty = "unknown", None
    provenance = {"solver": solver, "l2_rel": l2_rel if solver == "relative_f64" else None,
                  "l2_reg": l2_reg if solver != "relative_f64" else None,
                  "git_sha": git_sha, "git_dirty_at_run": git_dirty,
                  "slurm_job_id": os.environ.get("SLURM_JOB_ID")}

    legacy_ref = rcfg.get("legacy_ref_dir")
    legacy_dir = (REPO_ROOT / legacy_ref / args.dataset / args.variant) if legacy_ref else None

    def relerr_vs_legacy(W_new, fname):
        """||W_new - W_legacy||_F / ||W_new||_F against the archived absolute_f32 fit."""
        if legacy_dir is None or not (legacy_dir / fname).exists():
            return None
        W_old = torch.load(legacy_dir / fname, map_location="cpu")["W_r"].double()
        Wn = W_new.double()
        return float((Wn - W_old).norm() / Wn.norm())

    cache_root = Path(args.cache_root) if args.cache_root else REPO_ROOT / "data" / "post_hoc_adaptation"
    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "experiments" / "post_hoc_adaptation" / "recovery" / args.dataset / args.variant
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[recovery] DATASET={args.dataset} VARIANT={args.variant} "
          f"SEVERITIES={severities} SOLVER={solver} L2_REL={l2_rel} L2_ABS={l2_reg}")
    t0 = time.time()

    if args.variant == "single":
        # Streaming solve — avoids ~50 GB peak RAM on imagenet pooled (1.5M × 2048).
        W_r, summary = fit_recovery_single_streaming(
            args.dataset, cache_root=cache_root,
            corruptions=corruptions, severities=severities,
            l2_reg=l2_reg, device=args.device, solver=solver, l2_rel=l2_rel,
        )
        torch.save({"W_r": W_r}, out_dir / "W_r.pt")
        summary["W_relerr_vs_legacy_f32"] = relerr_vs_legacy(W_r, "W_r.pt")
        summary["legacy_ref"] = str(legacy_dir / "W_r.pt") if legacy_dir else None
        print(f"[recovery] W_relerr_vs_legacy_f32 = {summary['W_relerr_vs_legacy_f32']}")
        summary["dataset"] = args.dataset
        summary["variant"] = "single"
        summary["severities"] = list(severities)
        summary["corruptions"] = corruptions
        summary["provenance"] = provenance
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[recovery] single: rel_res {summary['rel_residual_recovery']:.4f} "
              f"(identity {summary['rel_residual_identity']:.4f}) "
              f"||W-I||_F {summary['frobenius_W_r_minus_I']:.3f}")
        if "ridge" in summary:
            r = summary["ridge"]
            print(f"[recovery] ridge: lambda {r['lambda']:.4g} cond {r['cond']:.4g} "
                  f"(legacy absolute cond {r.get('cond_legacy_absolute', r['cond']):.4g})")

    else:  # per_family
        results = fit_recovery_per_family(
            args.dataset, cache_root=cache_root,
            corruptions=corruptions, severities=severities,
            l2_reg=l2_reg, device=args.device, solver=solver, l2_rel=l2_rel,
        )
        per_family_meta: dict[str, dict] = {}
        for family, (W_r, s) in results.items():
            torch.save({"W_r": W_r}, out_dir / f"{family}.pt")
            s["W_relerr_vs_legacy_f32"] = relerr_vs_legacy(W_r, f"{family}.pt")
            print(f"[recovery] {family} W_relerr_vs_legacy_f32 = {s['W_relerr_vs_legacy_f32']}")
            per_family_meta[family] = s
        summary = {
            "dataset": args.dataset,
            "variant": "per_family",
            "severities": list(severities),
            "corruptions": corruptions,
            "solver": solver,
            "l2_rel": provenance["l2_rel"],
            "l2_reg": provenance["l2_reg"],
            "provenance": provenance,
            "legacy_ref": str(legacy_dir) if legacy_dir else None,
            "per_family": per_family_meta,
        }
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    print(f"[recovery] done in {time.time() - t0:.1f}s — {out_dir}")


if __name__ == "__main__":
    main()
