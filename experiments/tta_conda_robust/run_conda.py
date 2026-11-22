"""Stage 2 — per-cell CONDA adaptation on the robust-512 reduced bank.

One (cbm, method, corruption, seed). CONDA transductive protocol:
  adapt on N_adapt=1000 stratified TEST images (source-free, per-seed draw) and
  evaluate the adapted proj/head on that SAME slice (transductive — matches
  post_hoc_adaptation/run_conda.py). The disjoint full-50k accuracy is kept as an
  `*_full` inductive diagnostic only; it is out-of-protocol for a TTA method and
  collapses to chance under a head refit on 1 image/class.

    python run_conda.py --cbm lfcbm --method csa --corruption fog --seed 0

Writes adapt/<cbm>/robust512/<method>/<corruption>_sev3/seed<s>/{proj,head}.pt + summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as common  # noqa: E402
from cache_emb import emb_root  # noqa: E402
from cbm.dcbm.pipeline import stratified_sampler  # noqa: E402
from recovery.conda.adaptations import adapt_cell  # noqa: E402
from references.zs_text import (  # noqa: E402
    clip_zero_shot_logits, encode_class_text, pseudo_label_diagnostics,
    pseudo_label_ensemble,
)
from common.seeding import set_all_seeds  # noqa: E402


def _load_source_stats(cbm, arm, seed, device):
    b = torch.load(common.source_stats_path(cbm, arm, seed), map_location=device, weights_only=False)
    return {"mean": [m.to(device).float() for m in b["means"]],
            "precision": [p.to(device).float() for p in b["precisions"]]}


def _acc(shim, emb, labels, device, bs=20000):
    hits = 0
    with torch.no_grad():
        for i in range(0, len(emb), bs):
            lg = shim(emb[i:i+bs].to(device))[0]
            hits += int((lg.argmax(1).cpu() == labels[i:i+bs].cpu()).sum())
    return hits / len(emb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="robust512", choices=("robust512", "full"))
    ap.add_argument("--cbm", required=True, choices=("dcbm", "lfcbm", "pcbm_mmL"))
    ap.add_argument("--method", required=True, choices=("csa", "lpa", "csa_lpa"))
    ap.add_argument("--corruption", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--skip_existing", action="store_true")
    # Diagnostic overrides (P1: N reconciliation; P2: CSA lr/anchor fix). out_tag
    # writes to adapt_<tag>/ so diagnostics never clobber the main adapt/ results.
    ap.add_argument("--n_adapt_per_class", type=int, default=None)
    ap.add_argument("--csa_lr_override", type=float, default=None)
    ap.add_argument("--frob_override", type=float, default=None)
    ap.add_argument("--pseudo", default="ensemble", choices=("ensemble", "zs", "head"),
                    help="pseudo-label source: confidence-ensemble | pure CLIP-ZS | pure CBM self-training")
    ap.add_argument("--out_tag", default=None)
    args = ap.parse_args()
    cfg = common.load_cfg()
    cbm_cfg = cfg["cbms"][args.cbm]
    arm = args.arm
    dataset, sev = cfg["dataset"], int(cfg["severity"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("CONDA adapt requires GPU")
    # Guard: full-bank CSA is only defined for the DCBM failure-demo (LF/PCBM = N/A).
    if arm == "full" and "csa" in args.method and args.cbm != cfg["feasibility"].get("full_bank_csa_demo_cbm"):
        raise SystemExit(f"full-bank CSA not run for {args.cbm} (rank ≤ D, infeasible) — skipped by design")
    set_all_seeds(args.seed)

    out = common.adapt_dir(args.cbm, arm, args.method, args.corruption, sev, args.seed, tag=args.out_tag)
    out.mkdir(parents=True, exist_ok=True)
    summary_p, proj_p, head_p = out / "summary.json", out / "proj.pt", out / "head.pt"
    if args.skip_existing and summary_p.exists():
        need = {"csa": [proj_p], "lpa": [head_p], "csa_lpa": [proj_p, head_p]}[args.method]
        if all(p.exists() for p in need):
            print(f"[skip] {summary_p}"); return

    # --- full 50k test subset + corrupted emb (seed-agnostic cache) ---
    root = emb_root(dataset)
    sub = torch.load(root / "subset.pt", map_location="cpu")
    ids, labels, classes = sub["ids"], sub["y"], sub["classes"]
    emb = torch.load(root / f"{args.corruption}_sev{sev}.pt", map_location="cpu")["clip_emb"]

    # --- per-seed adaptation slice (N_adapt from TEST, stratified) ---
    npc = args.n_adapt_per_class if args.n_adapt_per_class is not None else int(cfg["eval"]["n_adapt_per_class"])
    _, adapt_idx = stratified_sampler(ids, labels, n_per_class=npc,
                                      n_classes=cfg["eval"]["n_classes"], seed=args.seed)
    adapt_idx = torch.as_tensor(adapt_idx, dtype=torch.long)
    emb_adapt = emb[adapt_idx].to(device)
    y_adapt = labels[adapt_idx]

    # --- fresh reduced shim (proj=I, classifier=refit clean head) ---
    # CONDA is a *transductive* TTA method: adapt on the corrupted test slice and
    # evaluate on that same slice (matches post_hoc_adaptation/run_conda.py, which
    # scores acc_adapted on the corrupt_emb it adapted on). Evaluating the adapted
    # head on a disjoint full-50k split is out-of-protocol and collapses to chance.
    shim = common.load_shim(args.cbm, cbm_cfg, arm, args.seed, device=device).eval()
    acc_stock = _acc(shim, emb_adapt, y_adapt, device)          # transductive, pre-adapt
    acc_stock_full = _acc(shim, emb, labels, device)            # inductive diagnostic only

    # --- pseudo-labels on the adaptation slice (CLIP-ZS ⊕ reduced-head probe) ---
    from corruptions.corruption_eval import _load_clip
    clip_model, _ = _load_clip(device)
    names = common.clip_zs_class_names(dataset, classes)
    tf = encode_class_text(clip_model, names, device=device)
    zs = clip_zero_shot_logits(emb_adapt, tf).cpu()
    with torch.no_grad():
        lp = shim(emb_adapt)[0].cpu()
    pseudo_y = pseudo_label_ensemble(zs, lp, mode=args.pseudo).to(device)
    diag = pseudo_label_diagnostics(zs, lp, true_labels=y_adapt, mode=args.pseudo)
    # Inductive ZS baseline on the full 50k — the distillation ceiling that any
    # genuine TTA recovery has to beat (pseudo-labels are ~CLIP-ZS by construction).
    with torch.no_grad():
        zs_full_pred = clip_zero_shot_logits(emb.to(device), tf).argmax(1).cpu()
    acc_zs_full = float((zs_full_pred == labels).float().mean())

    # --- adapt on the slice ---
    ss = _load_source_stats(args.cbm, arm, args.seed, device) if "csa" in args.method else None
    cc = cfg["conda"]
    # Full-bank CSA metric is rank-deficient; use the small stabilising lr override.
    lr_csa = float(cc["lr_full_override"]) if arm == "full" else float(cc.get("csa_lr", cc["lr"]))
    if args.csa_lr_override is not None:                 # P2 diagnostic sweep
        lr_csa = args.csa_lr_override
    frob = args.frob_override if args.frob_override is not None else float(cc["reg_frob_coeff"])
    t0 = time.time()
    hist = adapt_cell(
        shim, cell=args.method, clip_emb=emb_adapt, pseudo_y=pseudo_y,
        source_stats_torch=ss, n_steps=int(cc["n_steps"]), batch_size=int(cc["batch_size"]),
        lr=float(cc["lr"]),
        lr_csa=lr_csa, lr_lpa=float(cc.get("lpa_lr", cc["lr"])),
        reg_frob_coeff=frob,
        reg_elastic_coeff=float(cc["reg_elastic_coeff"]), elastic_alpha=float(cc["elastic_alpha"]),
        seed=args.seed,
    )

    # --- eval adapted model: transductive (protocol) + inductive full-50k (diagnostic) ---
    acc_adapt = _acc(shim, emb_adapt, y_adapt, device)
    acc_adapt_full = _acc(shim, emb, labels, device)

    if "csa" in args.method:
        torch.save({"weight": shim.proj.weight.detach().cpu()}, proj_p)
    if "lpa" in args.method:
        torch.save({"weight": shim.classifier.weight.detach().cpu(),
                    "bias": None if shim.classifier.bias is None else shim.classifier.bias.detach().cpu()}, head_p)
    summary_p.write_text(json.dumps({
        "cbm": args.cbm, "arm": arm, "method": args.method,
        "corruption": args.corruption, "severity": sev, "seed": args.seed,
        "K": shim.K, "n_adapt": int(adapt_idx.numel()), "n_eval": int(adapt_idx.numel()),
        "acc_stock_corrupt": acc_stock, "acc_adapted": acc_adapt,
        "delta": acc_adapt - acc_stock,
        "n_eval_full": len(emb),
        "acc_stock_corrupt_full": acc_stock_full, "acc_adapted_full": acc_adapt_full,
        "delta_full": acc_adapt_full - acc_stock_full,
        "pseudo_mode": args.pseudo, "acc_zs_full": acc_zs_full,
        # recovery beyond the ZS distillation ceiling (inductive): >0 ⇒ genuine TTA gain
        "gain_over_zs_full": acc_adapt_full - acc_zs_full,
        "loss_final_csa": hist["losses_csa"][-1] if hist["losses_csa"] else None,
        "loss_final_lpa": hist["losses_lpa"][-1] if hist["losses_lpa"] else None,
        "n_adapt_per_class": npc, "lr_csa_used": lr_csa, "reg_frob_used": frob,
        "pseudo_label_diag": diag, "wall_seconds": time.time() - t0,
    }, indent=2))
    print(f"[adapt] {args.cbm} {args.method} {args.corruption} seed{args.seed}: "
          f"transductive stock={acc_stock:.3f} adapt={acc_adapt:.3f} Δ={acc_adapt-acc_stock:+.3f} "
          f"(N={adapt_idx.numel()}) | inductive-50k Δ={acc_adapt_full-acc_stock_full:+.3f}", flush=True)


if __name__ == "__main__":
    main()
