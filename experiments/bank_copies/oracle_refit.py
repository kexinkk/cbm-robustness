"""Tutor checklist #5 — per-family keyed ORACLE with a converged head.

The decisive test the CAB negative rested on but never ran cleanly:
  bank = C^f (the frozen medoid crops corrupted with family f @ sev3, keyed 1:1
  to C0), head REFIT on clean train through C^f, evaluated on family-f cells at
  MATCHED severity — under a *converged* recipe (config `oracle_recipe`), not the
  undertrained 10-epoch short_sgd that depressed b0_refit to 0.378.

Recipe gate (run first, `--phase gate`):
  baseline-refit* = C0 under the same converged recipe. It MUST reproduce Phase-1
  b0 (config `b0_phase1_mean_corr`) within `gate_tol`. If it does, the refit
  recipe was the confound and the oracle numbers are trustworthy. If not, bump
  `oracle_recipe.train_per_class`/`epochs` and re-gate before running oracle.

Decision the oracle settles:
  oracle_f own-family corr  <=  baseline_f own-family corr   -> honest negative
     (CLIP corrupted-crop embeddings not discriminative; no pooling rescues it)
  oracle_f > baseline_f  but  cab_max* < baseline            -> the concept idea
     works under detect/replace (Setting 2); blind max-pool (Setting 1) is the
     failure mode -> refactor toward Setting 2 + smarter pooling.

Phases (all skip-if-exists; restartable across chained a100_short segments):
  gate      fit C0 baseline, eval all cells -> oracle/seed<s>/_baseline.json + verdict
  oracle    fit each --families f through C^f, eval -> oracle/seed<s>/<f>.json
  maxpool   fit the Setting-1 max-pool head (converged) -> oracle/seed<s>/_maxpool.json
  aggregate collate present files -> oracle/seed<s>/summary.json

Usage:
  python oracle_refit.py --phase gate   --seed 0
  python oracle_refit.py --phase oracle --seed 0 --families motion_blur fog
  python oracle_refit.py --phase aggregate --seed 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as C  # noqa: E402
from cbm.dcbm.bank_control import fit_bank_head, eval_bank_over_cells  # noqa: E402
from cbm.dcbm.pipeline import stratified_sampler  # noqa: E402
from recovery.eval_grid import load_test_subset  # noqa: E402
from recovery.retrain.pooled import retrain_short_sgd  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402


def oracle_dir(seed: int) -> Path:
    return HERE / "oracle" / f"seed{seed}"


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# shared loaders (mirror corrupted_concept_bank/run.py)
# --------------------------------------------------------------------------- #
def load_train(cfg: dict, per_class: int, seed: int):
    cls_to_idx = C.canonical_cls_to_idx(cfg["dataset"])
    ids, emb, names = C.upstream_train_emb(cfg["dataset"])
    labels = torch.tensor([cls_to_idx[n] for n in names], dtype=torch.long)
    _, pick = stratified_sampler(ids, labels, n_per_class=per_class,
                                 n_classes=len(cls_to_idx), seed=seed)
    pos = torch.as_tensor(pick, dtype=torch.long)
    return emb[pos].float(), labels[pos], len(cls_to_idx)


def load_cells(cfg: dict, subset) -> dict[tuple[str, int], torch.Tensor]:
    cache = REPO_ROOT / cfg["cell_cache"] / cfg["dataset"]
    cells = {}
    for corr in cfg["families"]:
        for sev in cfg["severities"]:
            p = cache / f"{corr}_sev{int(sev)}.pt"
            if not p.exists():
                raise FileNotFoundError(f"cached cell missing: {p}")
            blob = torch.load(p, map_location="cpu")
            if list(blob["image_ids"]) != list(subset.image_ids):
                raise ValueError(f"cell {corr}_sev{sev} image_ids misaligned with subset")
            cells[(corr, int(sev))] = blob["clip_emb"].float()
    return cells


def _recipe(cfg: dict) -> dict:
    r = dict(cfg["oracle_recipe"])
    return {"method": "short_sgd", "sgd_epochs": int(r["epochs"]), "sgd_lr": float(r["lr"]),
            "sgd_batch_size": int(r["batch_size"]), "l2_reg": float(r["l2_reg"]),
            "train_per_class": int(r["train_per_class"])}


def _own_family(cells_res: list[dict], family: str, sevs: list[int]) -> dict:
    """Pull the family's own cells out of an eval_bank_over_cells 'cells' list."""
    own = {int(c["severity"]): float(c["accuracy"])
           for c in cells_res if c["corruption"] == family}
    mean = float(sum(own.values()) / len(own)) if own else float("nan")
    return {"mean_corr": mean, "per_severity": {s: own.get(s) for s in sevs}}


# --------------------------------------------------------------------------- #
# phases
# --------------------------------------------------------------------------- #
def run_gate(cfg: dict, seed: int, device: str) -> None:
    out = oracle_dir(seed) / "_baseline.json"
    if out.exists():
        print(f"[gate] exists, skipping: {out}")
        _print_gate_verdict(cfg, json.loads(out.read_text()))
        return
    rec = _recipe(cfg)
    frozen = C.frozen_artifacts(cfg, device="cpu")
    C0 = frozen["centroids"].float()
    subset = load_test_subset(cfg["dataset"], frozen, seed=cfg["subset_seed"], device="cpu",
                              **{k: cfg["test_subset"][k] for k in ("n_per_class", "n_classes")})
    cells = load_cells(cfg, subset)
    train_emb, train_labels, num_classes = load_train(cfg, rec["train_per_class"], seed)
    print(f"[gate] C0 baseline: train N={train_emb.shape[0]} classes={num_classes} "
          f"recipe(epochs={rec['sgd_epochs']},lr={rec['sgd_lr']},pc={rec['train_per_class']})")

    t0 = time.time()
    scaler, head = fit_bank_head(
        train_emb, train_labels, C0, num_classes=num_classes, method="short_sgd",
        l2_reg=rec["l2_reg"], sgd_epochs=rec["sgd_epochs"], sgd_lr=rec["sgd_lr"],
        sgd_batch_size=rec["sgd_batch_size"], seed=seed, device=device,
    )
    res = eval_bank_over_cells(bank=C0, scaler=scaler, head=head,
                               clean_emb=subset.clean_clip_emb, labels=subset.labels,
                               cell_embs=cells)
    rec_obj = {
        "condition": "baseline_refit_star", "seed": seed, "recipe": rec,
        "clean_acc": res["clean_acc"], "mean_corr": res["mean_corr"],
        "per_family": {f: _own_family(res["cells"], f, [int(s) for s in cfg["severities"]])["mean_corr"]
                       for f in cfg["families"]},
        "per_severity": {int(s): float(sum(c["accuracy"] for c in res["cells"] if c["severity"] == int(s))
                                       / sum(1 for c in res["cells"] if c["severity"] == int(s)))
                         for s in cfg["severities"]},
        "cells": res["cells"], "wall_seconds": round(time.time() - t0, 1), "git_sha": _git_sha(),
    }
    _save(rec_obj, out)
    print(f"[gate] baseline-refit* clean={res['clean_acc']:.4f} mean_corr={res['mean_corr']:.4f} "
          f"({time.time()-t0:.0f}s) -> {out}")
    _print_gate_verdict(cfg, rec_obj)


def _print_gate_verdict(cfg: dict, baseline: dict) -> bool:
    target = float(cfg["b0_phase1_mean_corr"])
    tol = float(cfg["gate_tol"])
    got = float(baseline["mean_corr"])
    ok = got >= target - tol
    print(f"\n{'='*64}\nGATE: baseline-refit* corr {got:.4f} vs Phase-1 b0 {target:.4f} "
          f"(tol {tol}) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("  recipe still depresses the head; bump oracle_recipe.train_per_class/"
              "epochs and re-gate BEFORE running --phase oracle.")
    print("="*64 + "\n")
    return ok


def run_oracle(cfg: dict, seed: int, families: list[str], device: str) -> None:
    if not (oracle_dir(seed) / "_baseline.json").exists():
        raise SystemExit("[oracle] run --phase gate first (need baseline-refit* + gate PASS)")
    baseline = json.loads((oracle_dir(seed) / "_baseline.json").read_text())
    if not _print_gate_verdict(cfg, baseline):
        raise SystemExit("[oracle] gate FAILED — fix recipe before oracle.")

    rec = _recipe(cfg)
    sevs = [int(s) for s in cfg["severities"]]
    frozen = C.frozen_artifacts(cfg, device="cpu")
    subset = load_test_subset(cfg["dataset"], frozen, seed=cfg["subset_seed"], device="cpu",
                              **{k: cfg["test_subset"][k] for k in ("n_per_class", "n_classes")})
    cells = load_cells(cfg, subset)
    train_emb, train_labels, num_classes = load_train(cfg, rec["train_per_class"], seed)
    banks = C.load_copy_banks(cfg, seed, device="cpu")

    for f in families:
        out = oracle_dir(seed) / f"{f}.json"
        if out.exists():
            print(f"[oracle] {f}: exists, skipping")
            continue
        Cf = banks[f].float()
        t0 = time.time()
        scaler, head = fit_bank_head(
            train_emb, train_labels, Cf, num_classes=num_classes, method="short_sgd",
            l2_reg=rec["l2_reg"], sgd_epochs=rec["sgd_epochs"], sgd_lr=rec["sgd_lr"],
            sgd_batch_size=rec["sgd_batch_size"], seed=seed, device=device,
        )
        res = eval_bank_over_cells(bank=Cf, scaler=scaler, head=head,
                                   clean_emb=subset.clean_clip_emb, labels=subset.labels,
                                   cell_embs=cells)
        own = _own_family(res["cells"], f, sevs)
        base_own = _own_family(baseline["cells"], f, sevs)
        rec_obj = {
            "condition": "oracle", "family": f, "seed": seed, "recipe": rec,
            "clean_acc": res["clean_acc"],
            "own_family": own, "baseline_own_family": base_own,
            "delta_own_family": own["mean_corr"] - base_own["mean_corr"],
            "all_cells_mean_corr": res["mean_corr"],
            "cells": res["cells"], "wall_seconds": round(time.time() - t0, 1),
        }
        _save(rec_obj, out)
        print(f"[oracle] {f}: own-fam corr {own['mean_corr']:.4f} vs baseline {base_own['mean_corr']:.4f} "
              f"(delta {rec_obj['delta_own_family']:+.4f}) clean={res['clean_acc']:.4f} "
              f"({time.time()-t0:.0f}s)")


def _pooled_softmax(z: torch.Tensor, banks: list[torch.Tensor], device: str,
                    batch: int = 8192) -> torch.Tensor:
    outs = []
    for s in range(0, z.shape[0], batch):
        zb = z[s:s + batch].to(device).float()
        raws = []
        for b in banks:
            b = b.to(device)
            raws.append((zb @ b.t()) / (b ** 2).sum(1, keepdim=True).t())
        outs.append(F.softmax(torch.stack(raws, 0).max(0).values, dim=1).cpu())
    return torch.cat(outs, 0)


def run_maxpool(cfg: dict, seed: int, device: str) -> None:
    """Setting-1 (blind max-pool over {C0} ∪ all C^f), converged head — honest number."""
    out = oracle_dir(seed) / "_maxpool.json"
    if out.exists():
        print(f"[maxpool] exists, skipping: {out}")
        return
    rec = _recipe(cfg)
    sevs = [int(s) for s in cfg["severities"]]
    frozen = C.frozen_artifacts(cfg, device="cpu")
    C0 = frozen["centroids"].float()
    subset = load_test_subset(cfg["dataset"], frozen, seed=cfg["subset_seed"], device="cpu",
                              **{k: cfg["test_subset"][k] for k in ("n_per_class", "n_classes")})
    cells = load_cells(cfg, subset)
    train_emb, train_labels, num_classes = load_train(cfg, rec["train_per_class"], seed)
    banks = C.load_copy_banks(cfg, seed, device="cpu")
    pool = [C0] + [banks[f] for f in cfg["families"]]

    t0 = time.time()
    feats = _pooled_softmax(train_emb, pool, device).numpy()
    scaler = StandardScaler().fit(feats)
    X = torch.from_numpy(scaler.transform(feats)).float()
    head = retrain_short_sgd(X, train_labels.long(), num_classes=num_classes,
                             epochs=rec["sgd_epochs"], lr=rec["sgd_lr"],
                             batch_size=rec["sgd_batch_size"], l2_reg=rec["l2_reg"],
                             seed=seed, device=device)

    @torch.no_grad()
    def acc(emb):
        fx = _pooled_softmax(emb, pool, device).numpy()
        Xt = torch.from_numpy(scaler.transform(fx)).float()
        return float((head(Xt).argmax(-1) == subset.labels.long()).float().mean())

    clean_acc = acc(subset.clean_clip_emb)
    cell_res = [{"corruption": c, "severity": int(s), "accuracy": acc(cells[(c, s)])}
                for (c, s) in sorted(cells)]
    mean_corr = float(sum(r["accuracy"] for r in cell_res) / len(cell_res))
    _save({"condition": "cab_max_star", "seed": seed, "recipe": rec,
           "clean_acc": clean_acc, "mean_corr": mean_corr, "cells": cell_res,
           "per_severity": {s: float(sum(r["accuracy"] for r in cell_res if r["severity"] == s)
                                     / sum(1 for r in cell_res if r["severity"] == s)) for s in sevs},
           "wall_seconds": round(time.time() - t0, 1)}, out)
    print(f"[maxpool] cab_max* clean={clean_acc:.4f} mean_corr={mean_corr:.4f} ({time.time()-t0:.0f}s)")


def _pooled_forward(z: torch.Tensor, pool: list[torch.Tensor], device: str,
                    batch: int = 4096):
    """Per-concept max over `pool` → (softmax feats (N,K), winner idx (N,K))."""
    feats, wins = [], []
    for s in range(0, z.shape[0], batch):
        zb = z[s:s + batch].to(device).float()
        raws = []
        for b in pool:
            b = b.to(device)
            raws.append((zb @ b.t()) / (b ** 2).sum(1, keepdim=True).t())
        stack = torch.stack(raws, 0)                 # (nB, n, K)
        mx, arg = stack.max(0)                        # (n, K), (n, K)
        feats.append(F.softmax(mx, dim=1).cpu())
        wins.append(arg.cpu())
    return torch.cat(feats, 0), torch.cat(wins, 0)


def run_setting1(cfg: dict, seed: int, device: str) -> None:
    """Setting 1 — augmented bank: per-concept max-pool over {C0} ∪ {fam×sev},
    converged head, PLUS per-concept winner tracking (tutor: 'which type/severity
    had the max'). Clean image stays the explanation; only activations are pooled.
    """
    out = oracle_dir(seed) / "_setting1.json"
    if out.exists():
        print(f"[setting1] exists, skipping: {out}")
        return
    rec = _recipe(cfg)
    sevs = [int(s) for s in cfg["severities"]]
    frozen = C.frozen_artifacts(cfg, device="cpu")
    C0 = frozen["centroids"].float()
    ms = C.load_copy_banks_multisev(cfg, seed, device="cpu")     # {(fam,sev):(K,D)}
    bank_meta = [("clean", 0)] + sorted(ms.keys())
    pool = [C0] + [ms[k] for k in bank_meta[1:]]
    print(f"[setting1] pool = 1 clean + {len(ms)} copies ({len(cfg['families'])} fam × "
          f"{len(C.bank_severities(cfg))} sev) = {len(pool)} banks")

    subset = load_test_subset(cfg["dataset"], frozen, seed=cfg["subset_seed"], device="cpu",
                              **{k: cfg["test_subset"][k] for k in ("n_per_class", "n_classes")})
    cells = load_cells(cfg, subset)
    train_emb, train_labels, num_classes = load_train(cfg, rec["train_per_class"], seed)
    labels = subset.labels.long()

    t0 = time.time()
    feats, _ = _pooled_forward(train_emb, pool, device)
    scaler = StandardScaler().fit(feats.numpy())
    X = torch.from_numpy(scaler.transform(feats.numpy())).float()
    head = retrain_short_sgd(X, train_labels.long(), num_classes=num_classes,
                             epochs=rec["sgd_epochs"], lr=rec["sgd_lr"],
                             batch_size=rec["sgd_batch_size"], l2_reg=rec["l2_reg"],
                             seed=seed, device=device)

    @torch.no_grad()
    def eval_cell(emb):
        fx, win = _pooled_forward(emb, pool, device)
        Xt = torch.from_numpy(scaler.transform(fx.numpy())).float()
        acc = float((head(Xt).argmax(-1) == labels).float().mean())
        counts = torch.bincount(win.flatten(), minlength=len(pool)).tolist()
        return acc, counts

    def winner_rollup(corr, counts):
        """Fractions of concept-activations won by clean / matched-family / matched-cell."""
        tot = sum(counts) or 1
        clean = counts[0] / tot
        fam_idx = [i for i, (f, _) in enumerate(bank_meta) if f == corr]
        matched_fam = sum(counts[i] for i in fam_idx) / tot
        return {"clean": clean, "matched_family": matched_fam}

    clean_acc, _ = eval_cell(subset.clean_clip_emb)
    cell_res, winners = [], []
    for (corr, sev) in sorted(cells):
        acc, counts = eval_cell(cells[(corr, sev)])
        cell_res.append({"corruption": corr, "severity": int(sev), "accuracy": acc})
        winners.append({"corruption": corr, "severity": int(sev),
                        **winner_rollup(corr, counts),
                        "matched_cell": counts[bank_meta.index((corr, int(sev)))] / (sum(counts) or 1)
                        if (corr, int(sev)) in bank_meta else None})
    mean_corr = float(sum(r["accuracy"] for r in cell_res) / len(cell_res))
    # aggregate winner signal: mean over corrupted cells
    w_clean = float(sum(w["clean"] for w in winners) / len(winners))
    w_fam = float(sum(w["matched_family"] for w in winners) / len(winners))
    _save({"condition": "setting1_augmented", "seed": seed, "recipe": rec,
           "n_banks": len(pool), "bank_meta": [list(m) for m in bank_meta],
           "clean_acc": clean_acc, "mean_corr": mean_corr, "cells": cell_res,
           "per_severity": {s: float(sum(r["accuracy"] for r in cell_res if r["severity"] == s)
                                     / sum(1 for r in cell_res if r["severity"] == s)) for s in sevs},
           "winner": winners,
           "winner_mean": {"clean_wins": w_clean, "matched_family_wins": w_fam},
           "wall_seconds": round(time.time() - t0, 1)}, out)
    print(f"[setting1] clean={clean_acc:.4f} mean_corr={mean_corr:.4f} "
          f"| winners: clean {w_clean:.2%}, matched-family {w_fam:.2%} ({time.time()-t0:.0f}s)")


def run_setting2(cfg: dict, seed: int, families: list[str], device: str) -> None:
    """Setting 2 — detect-and-replace ORACLE across the severity axis: for each
    (family f, severity s) fit a head on C^{f,s} and eval the matched (f,s) cell.
    The upper bound (type+severity known). Sharded by --families.
    """
    if not (oracle_dir(seed) / "_baseline.json").exists():
        raise SystemExit("[setting2] run --phase gate first (need baseline for the contrast)")
    baseline = json.loads((oracle_dir(seed) / "_baseline.json").read_text())
    base_cells = {(c["corruption"], int(c["severity"])): c["accuracy"] for c in baseline["cells"]}
    rec = _recipe(cfg)
    sevs = C.bank_severities(cfg)
    frozen = C.frozen_artifacts(cfg, device="cpu")
    subset = load_test_subset(cfg["dataset"], frozen, seed=cfg["subset_seed"], device="cpu",
                              **{k: cfg["test_subset"][k] for k in ("n_per_class", "n_classes")})
    cells = load_cells(cfg, subset)
    train_emb, train_labels, num_classes = load_train(cfg, rec["train_per_class"], seed)
    ms = C.load_copy_banks_multisev(cfg, seed, device="cpu")

    for f in families:
        out = oracle_dir(seed) / f"setting2_{f}.json"
        if out.exists():
            print(f"[setting2] {f}: exists, skipping"); continue
        rows = []
        t0 = time.time()
        for sev in sevs:
            Cf = ms[(f, sev)].float()
            scaler, head = fit_bank_head(
                train_emb, train_labels, Cf, num_classes=num_classes, method="short_sgd",
                l2_reg=rec["l2_reg"], sgd_epochs=rec["sgd_epochs"], sgd_lr=rec["sgd_lr"],
                sgd_batch_size=rec["sgd_batch_size"], seed=seed, device=device)
            res = eval_bank_over_cells(bank=Cf, scaler=scaler, head=head,
                                       clean_emb=subset.clean_clip_emb, labels=subset.labels,
                                       cell_embs={(f, sev): cells[(f, sev)]})
            acc = res["cells"][0]["accuracy"]
            base = base_cells.get((f, sev))
            rows.append({"severity": sev, "oracle": acc, "baseline": base,
                         "delta": (acc - base) if base is not None else None})
        _save({"condition": "setting2_oracle", "family": f, "seed": seed, "recipe": rec,
               "matched_cells": rows, "wall_seconds": round(time.time() - t0, 1)}, out)
        mean_d = sum(r["delta"] for r in rows) / len(rows)
        print(f"[setting2] {f}: sev-matched oracle vs baseline mean delta {mean_d:+.4f} "
              f"({time.time()-t0:.0f}s)")


def run_aggregate(cfg: dict, seed: int) -> None:
    d = oracle_dir(seed)
    baseline = json.loads((d / "_baseline.json").read_text()) if (d / "_baseline.json").exists() else None
    sevs = [int(s) for s in cfg["severities"]]
    summary = {"dataset": cfg["dataset"], "model": cfg["model"], "seed": seed,
               "b0_phase1_mean_corr": float(cfg["b0_phase1_mean_corr"]),
               "b0_refit_undertrained": 0.3782,  # from summary.json (recipe confound reference)
               "gate": None, "baseline_refit_star": None, "oracle": {}, "maxpool": None,
               "git_sha": _git_sha()}
    if baseline:
        got = float(baseline["mean_corr"])
        summary["baseline_refit_star"] = {"clean_acc": baseline["clean_acc"], "mean_corr": got,
                                          "per_family": baseline["per_family"],
                                          "per_severity": baseline.get("per_severity")}
        summary["gate"] = {"target": float(cfg["b0_phase1_mean_corr"]), "got": got,
                           "tol": float(cfg["gate_tol"]),
                           "pass": got >= float(cfg["b0_phase1_mean_corr"]) - float(cfg["gate_tol"])}
    for f in cfg["families"]:
        p = d / f"{f}.json"
        if p.exists():
            o = json.loads(p.read_text())
            summary["oracle"][f] = {"own_family_corr": o["own_family"]["mean_corr"],
                                    "baseline_own_family_corr": o["baseline_own_family"]["mean_corr"],
                                    "delta": o["delta_own_family"],
                                    "own_per_severity": o["own_family"]["per_severity"],
                                    "all_cells_mean_corr": o["all_cells_mean_corr"],
                                    "clean_acc": o["clean_acc"]}
    mp = d / "_maxpool.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        summary["maxpool"] = {"clean_acc": m["clean_acc"], "mean_corr": m["mean_corr"],
                              "per_severity": m.get("per_severity")}
    s1 = d / "_setting1.json"
    if s1.exists():
        m = json.loads(s1.read_text())
        summary["setting1"] = {"n_banks": m["n_banks"], "clean_acc": m["clean_acc"],
                               "mean_corr": m["mean_corr"], "per_severity": m.get("per_severity"),
                               "winner_mean": m.get("winner_mean")}
    s2 = {}
    for f in cfg["families"]:
        p = d / f"setting2_{f}.json"
        if p.exists():
            o = json.loads(p.read_text())
            deltas = [r["delta"] for r in o["matched_cells"] if r["delta"] is not None]
            s2[f] = {"mean_delta": (sum(deltas) / len(deltas)) if deltas else None,
                     "matched_cells": o["matched_cells"]}
    if s2:
        summary["setting2_sev_matched"] = s2
    _save(summary, d / "summary.json")

    print(f"\n{'='*72}\nORACLE SUMMARY (seed {seed})")
    if summary["gate"]:
        g = summary["gate"]
        print(f"  gate: baseline-refit* {g['got']:.4f} vs b0 {g['target']:.4f} -> "
              f"{'PASS' if g['pass'] else 'FAIL'}  (undertrained b0_refit was 0.378)")
    if summary["oracle"]:
        print(f"  {'family':26s} {'oracle':>8s} {'baseline':>9s} {'delta':>8s}")
        wins = 0
        for f, o in summary["oracle"].items():
            wins += o["delta"] > 0
            print(f"  {f:26s} {o['own_family_corr']:8.4f} {o['baseline_own_family_corr']:9.4f} "
                  f"{o['delta']:+8.4f}")
        print(f"  -> oracle beats baseline on {wins}/{len(summary['oracle'])} families")
    if summary["maxpool"]:
        print(f"  cab_max* (sev3 pool): corr {summary['maxpool']['mean_corr']:.4f}")
    if summary.get("setting1"):
        s = summary["setting1"]
        wm = s.get("winner_mean") or {}
        print(f"  Setting 1 (augmented, {s['n_banks']} banks): corr {s['mean_corr']:.4f} "
              f"clean {s['clean_acc']:.4f} | winners: clean {wm.get('clean_wins',0):.1%}, "
              f"matched-family {wm.get('matched_family_wins',0):.1%}")
    if summary.get("setting2_sev_matched"):
        ds = [v["mean_delta"] for v in summary["setting2_sev_matched"].values() if v["mean_delta"] is not None]
        wins = sum(dd > 0 for dd in ds)
        print(f"  Setting 2 (sev-matched oracle): beats baseline on {wins}/{len(ds)} families "
              f"(mean delta {sum(ds)/len(ds):+.4f})")
    print("="*72 + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=("gate", "oracle", "maxpool", "setting1", "setting2", "aggregate"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=None,
                    help="oracle phase: subset of families to fit (default: all 10).")
    args = ap.parse_args()
    cfg = C.load_cfg()
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    if device == "cpu" and args.phase != "aggregate":
        raise SystemExit("GPU required (short_sgd refit)")
    set_all_seeds(cfg["subset_seed"])   # subset draw fixed at seed 42

    if args.phase == "gate":
        run_gate(cfg, args.seed, device)
    elif args.phase == "oracle":
        run_oracle(cfg, args.seed, args.families or list(cfg["families"]), device)
    elif args.phase == "maxpool":
        run_maxpool(cfg, args.seed, device)
    elif args.phase == "setting1":
        run_setting1(cfg, args.seed, device)
    elif args.phase == "setting2":
        run_setting2(cfg, args.seed, args.families or list(cfg["families"]), device)
    else:
        run_aggregate(cfg, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
