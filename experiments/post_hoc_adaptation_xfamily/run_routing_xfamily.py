#!/usr/bin/env python
"""RQ3 routing ablation — Unified vs Oracle-Routed vs Detected-Routed.

Scope (01_CUB.md §5b RQ3): routing is **Unified only** for every dataset×family
cell EXCEPT CUB-DCBM and HAM10k-DCBM, which additionally report Oracle-Routed
and Detected-Routed. This runner implements that ablation on top of the same
family cores the Tier-1 driver uses.

Three routings, same adapters underneath:
    unified    one global adapter fit on all 10 corruptions pooled (= Tier-1)
    oracle     10 per-corruption-family adapters, routed by the GROUND-TRUTH
               family tag of the eval cell (upper bound on routing value)
    detected   the same 10 adapters, routed PER ROW by a corruption-family
               detector MLP (K -> 256 -> n_families) — the deployable version

Coverage follows the established convention: LPR and CR get all three
routings; CR+LPR gets Unified + Oracle only (its detected twin is bounded by a
variant that already lost).

Detector input space: the STANDARDIZED concept activation
(`core.std_acts_from_emb`), trained and served on the same space. This matters:
DCBM softmaxes over K=1024 concepts, so the unstandardized activations sit
around 1/K with tiny between-family differences, and a detector trained on them
collapses to chance (measured: val_acc 0.1034, route_acc 0.100 on CUB). The
scaler restores per-concept unit variance and makes the family signal
learnable. NB the legacy DCBM-only implementation
(`post_hoc_adaptation/eval_grid.py::PerFamilyHeadAdapter`) *serves* on
`scaler.transform(concept_acts)` but the pair cache it trains from stores
unstandardized `concept_acts` — a train/serve skew worth checking against its
~72% serve-time routing vs ~95% reported validation accuracy.

    python run_routing_xfamily.py --dataset cub --family dcbm
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(HERE))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from recovery.ridge import (  # noqa: E402
    DEFAULT_L2_REL, solve_ridge,
)
from recovery.retrain.per_family import (  # noqa: E402
    FamilyDetector, train_family_detector,
)
from run_recovery_xfamily import (  # noqa: E402
    _bank_K, _clean_z, _model_dir, fit_logistic_shards, load_core,
)


def _ridge(XtX, XtY, K, l2_rel, device):
    """Delegates to the shared float64 trace-relative solver so routing and
    recovery cannot drift apart again (they did, on DCBM K=1024)."""
    return solve_ridge(XtX, XtY, K, l2_rel)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("cifar10", "imagenet", "cub"))
    ap.add_argument("--family", required=True, choices=("lfcbm", "pcbm", "dcbm"))
    ap.add_argument("--bank", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--refit_anchor", type=float, default=1.0)
    ap.add_argument("--refit_epochs", type=int, default=800)
    ap.add_argument("--det_epochs", type=int, default=20)
    args = ap.parse_args()

    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    device = args.device if torch.cuda.is_available() else "cpu"
    ds, fam = args.dataset, args.family
    rc = cfg["recovery"]
    fam_cfg = cfg["families"][fam]
    core = load_core(fam_cfg["module"])
    bank = args.bank or fam_cfg[ds].get("model", "")
    art = core.load_artifacts(_model_dir(fam_cfg, ds, bank), device=device)
    K = _bank_K(art)
    corrs = resolve_corruptions(cfg["corruption_set"])
    n_fam = len(corrs)
    sev_fit = int(rc["adapt_severity"])
    train_z_root = REPO_ROOT / cfg["cache"]["train_z_root"] / ds
    t0 = time.time()

    # --- fit-split activations -------------------------------------------------
    sub = torch.load(train_z_root / "subset.pt", map_location="cpu")
    fit_ids, y_fit = sub["ids"], sub["y"]
    _, ztr_all, row_tr, _ = _clean_z(core, ds, cfg["datasets"][ds]["fit_split"])
    ztr = ztr_all[[row_tr[i] for i in fit_ids]].to(device)
    a_cl_tr = core.std_acts_from_emb(ztr, art).cpu()
    n_classes = int(y_fit.max().item()) + 1
    clean_shard = [(a_cl_tr, y_fit, None)]
    l2 = rc["lpr_l2_reg"]
    W0, b0h = art["W_g"], art["b_g"]
    _kw = dict(l2=l2, device=device, W_init=W0, b_init=b0h,
               anchor=args.refit_anchor, epochs=args.refit_epochs)

    # Per-family adapters + pooled (unified) accumulators, one pass over cells.
    XtX_u = torch.zeros(K, K, device=device)
    XtY_u = torch.zeros(K, K, device=device)
    Wr_f, co_shards, det_X, det_y = {}, [], [], []
    for fi, c in enumerate(corrs):
        cell = torch.load(train_z_root / f"{c}_sev{sev_fit}.pt", map_location="cpu")
        assert list(cell["ids"]) == list(fit_ids), f"id order mismatch in {c}_sev{sev_fit}"
        z = cell["clip_emb"].to(device)
        a_co = core.std_acts_from_emb(z, art)
        a_cl = a_cl_tr.to(device)
        XtX_f, XtY_f = a_co.T @ a_co, a_co.T @ a_cl
        XtX_u += XtX_f
        XtY_u += XtY_f
        Wr_f[c] = _ridge(XtX_f, XtY_f, K, rc.get("cr_l2_rel", DEFAULT_L2_REL), device)      # per-family CR
        a_co_cpu = a_co.cpu()
        co_shards.append((a_co_cpu, y_fit, None))
        det_X.append(a_co_cpu)                                          # standardized acts
        det_y.append(torch.full((z.shape[0],), fi, dtype=torch.long))
        del z, a_co, a_cl, XtX_f, XtY_f
    Wr_u = _ridge(XtX_u, XtY_u, K, rc.get("cr_l2_rel", DEFAULT_L2_REL), device)             # unified CR
    print(f"[routing] {ds}/{fam} K={K} families={n_fam} CR done ({time.time()-t0:.0f}s)", flush=True)

    # --- adapters: unified + per-family (LPR, CR+LPR) --------------------------
    W_lpr_u, b_lpr_u = fit_logistic_shards(clean_shard + co_shards, n_classes, K, **_kw)
    co_rec_u = [(X, y, (lambda xb: xb @ Wr_u)) for (X, y, _) in co_shards]
    W_crlpr_u, b_crlpr_u = fit_logistic_shards(clean_shard + co_rec_u, n_classes, K, **_kw)
    lpr_f, crlpr_f = {}, {}
    for fi, c in enumerate(corrs):
        sh = [co_shards[fi]]
        lpr_f[c] = fit_logistic_shards(clean_shard + sh, n_classes, K, **_kw)
        Wr_c = Wr_f[c]
        rec = [(co_shards[fi][0], co_shards[fi][1], (lambda xb, _W=Wr_c: xb @ _W))]
        crlpr_f[c] = fit_logistic_shards(clean_shard + rec, n_classes, K, **_kw)
        print(f"[routing] per-family adapters {c} ({time.time()-t0:.0f}s)", flush=True)

    # --- corruption-family detector -------------------------------------------
    det, det_sum = train_family_detector(
        torch.cat(det_X), torch.cat(det_y), n_families=n_fam,
        epochs=args.det_epochs, device=device, seed=42,
    )
    det = det.to(device).eval()
    print(f"[routing] detector best_val_acc={det_sum['best_val_acc']:.4f}", flush=True)
    del det_X, det_y

    # --- eval on the full test set --------------------------------------------
    ev = cfg["eval"]
    population = ev.get("population", "full")
    sevs = tuple(ev.get("severities", (1, 3, 5)))
    _, _, row_te, y_te_all = _clean_z(core, ds, cfg["datasets"][ds]["eval_split"])

    def _cell_path(corr, sev):
        if population == "full":
            return REPO_ROOT / ev["full_source"][ds].format(corr=corr, sev=sev)
        return REPO_ROOT / ev["subset_source"].format(ds=ds, corr=corr, sev=sev)

    variants = ["lpr_unified", "lpr_oracle", "lpr_detected",
                "cr_unified", "cr_oracle", "cr_detected",
                "cr_lpr_unified", "cr_lpr_oracle", "b0"]
    res = {m: {s: [] for s in sevs} for m in variants}
    route_hit = {s: [] for s in sevs}

    def _acc(logits, y):
        return float((logits.argmax(1) == y).float().mean())

    for fi, c in enumerate(corrs):
        for s in sevs:
            cell = torch.load(_cell_path(c, s), map_location="cpu")
            ids = cell.get("image_ids", cell.get("ids"))
            z = cell["clip_emb"].to(device)
            y = y_te_all[[row_te[i] for i in ids]].to(device)
            with torch.no_grad():
                a = core.std_acts_from_emb(z, art)
                pred_f = det(a).argmax(1)          # route on the SAME std space
                route_hit[s].append(float((pred_f == fi).float().mean()))

                res["b0"][s].append(_acc(core.logits_from_std(a, art), y))
                res["lpr_unified"][s].append(_acc(a @ W_lpr_u.t() + b_lpr_u, y))
                res["cr_unified"][s].append(_acc(core.logits_from_std(a @ Wr_u, art), y))
                res["cr_lpr_unified"][s].append(_acc((a @ Wr_u) @ W_crlpr_u.t() + b_crlpr_u, y))

                Wl, bl = lpr_f[c]
                res["lpr_oracle"][s].append(_acc(a @ Wl.t() + bl, y))
                res["cr_oracle"][s].append(_acc(core.logits_from_std(a @ Wr_f[c], art), y))
                Wc, bc = crlpr_f[c]
                res["cr_lpr_oracle"][s].append(_acc((a @ Wr_f[c]) @ Wc.t() + bc, y))

                # detected: group rows by predicted family, apply that adapter
                log_lpr = torch.zeros(a.shape[0], n_classes, device=device)
                log_cr = torch.zeros(a.shape[0], n_classes, device=device)
                for gj, g in enumerate(corrs):
                    m = pred_f == gj
                    if not bool(m.any()):
                        continue
                    Wg, bg = lpr_f[g]
                    log_lpr[m] = a[m] @ Wg.t() + bg
                    log_cr[m] = core.logits_from_std(a[m] @ Wr_f[g], art)
                res["lpr_detected"][s].append(_acc(log_lpr, y))
                res["cr_detected"][s].append(_acc(log_cr, y))
            del z, a
        print(f"[routing] eval {c} done ({time.time()-t0:.0f}s)", flush=True)

    summary = {
        "dataset": ds, "family": fam, "bank": bank, "K": K,
        "fit_severity": sev_fit, "eval_population": population,
        "severities": list(sevs), "n_corruptions": n_fam,
        "detector": {k: det_sum[k] for k in
                     ("best_val_acc", "final_val_acc", "n_train", "n_val",
                      "hidden_dim", "n_layers", "epochs")},
        "route_accuracy": {f"sev{s}": round(sum(v) / len(v), 4) for s, v in route_hit.items()},
        "methods": {m: {f"sev{s}": round(sum(v) / len(v), 4) for s, v in d.items()}
                    for m, d in res.items()},
    }
    out = HERE / "recovery" / ds / f"{fam}{args.tag}_routing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    torch.save(det.cpu().state_dict(), out.with_name(f"{fam}{args.tag}_detector.pt"))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")
    print(f"  detector val_acc={det_sum['best_val_acc']:.4f}  "
          f"route_acc={summary['route_accuracy']}")
    for m, d in summary["methods"].items():
        print(f"  {m:16s} " + "  ".join(f"{k}={v}" for k, v in d.items()))


if __name__ == "__main__":
    main()
