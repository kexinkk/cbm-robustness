#!/usr/bin/env python
"""E16 selection metric (a): sev-3 accuracy on the corrupted TRAIN pool for every k_sweep head.

Version 1, 2026-11-01. Same pool, forward and metric as score_trainpool_sev3.py (imported for
load_pool; that file and its reg_sweep_trainpool.jsonl are untouched). Heads: k_sweep/dcbm_lam<m>/
runs/*.pt and k_sweep/family_lam<m>/runs/<fam>/*.json (+ DATA_DIR/valpool_refit_ksweep_lam<m>/
heads). Appends k_sweep_trainpool.jsonl (skip-if-scored, restartable). The full-data control (c)
is not a selection experiment and is not scored.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from datasets.paths import CHECKPOINT_DIR, DATA_DIR  # noqa: E402
from cbm.dcbm.persistence import LinearProbe, load_cbm_artifacts  # noqa: E402

spec = importlib.util.spec_from_file_location("score_e7", HERE / "score_trainpool_sev3.py")
E7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E7)
OUT_F = HERE / "k_sweep_trainpool.jsonl"
KCFG = yaml.safe_load((HERE / "config_k_sweep.yaml").read_text())
DEV = E7.DEV


def dcbm_heads():
    for m, arms in KCFG["dcbm"].items():
        for arm in arms:
            for s in KCFG["seeds"]:
                f = HERE / "k_sweep" / f"dcbm_lam{m}" / "runs" / f"{arm}_seed{s}.pt"
                if f.exists():
                    yield m, arm, s, f


def family_heads(fam):
    for m, fams in KCFG["family"].items():
        for arm in fams.get(fam, []):
            for s in KCFG["seeds"]:
                rec = HERE / "k_sweep" / f"family_lam{m}" / "runs" / fam / f"{arm}_seed{s}.json"
                head = (DATA_DIR / f"valpool_refit_ksweep_lam{m}" / "pruned_family_retrain" / fam
                        / f"{arm}_seed{s}.head.pt")
                if rec.exists() and head.exists():
                    yield m, arm, s, rec, head


@torch.no_grad()
def main() -> None:
    done = set()
    if OUT_F.exists():
        done = {(r["model"], r["mult"], r["arm"], r["seed"])
                for r in map(json.loads, OUT_F.read_text().splitlines())}
    todo_d = [h for h in dcbm_heads() if ("dcbm", h[0], h[1], h[2]) not in done]
    todo_f = {fam: [h for h in family_heads(fam) if (fam, h[0], h[1], h[2]) not in done]
              for fam in ("lfcbm", "pcbm_mmL")}
    if not todo_d and not any(todo_f.values()):
        print("nothing to score")
        return
    cells, y = E7.load_pool()
    yd = y.to(DEV)

    def emit(row):
        with OUT_F.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{row['model']} x{row['mult']} {row['arm']} s{row['seed']}: "
              f"train-sev3 {row['trainpool_sev3']:.4f} hold-clean {row['hold_clean']:.4f}", flush=True)

    if todo_d:
        C = load_cbm_artifacts(CHECKPOINT_DIR / "imagenet_baseline")["centroids"].float()
        groups = {}
        for m, arm, s, f in todo_d:
            rec = torch.load(f, map_location="cpu", weights_only=False)
            groups.setdefault(tuple(np.asarray(rec["keep_ids"]).tolist()), []).append((m, arm, s, rec))
        for keep, rs in groups.items():
            bank = C[torch.as_tensor(keep)].to(DEV)
            heads = []
            for m, arm, s, rec in rs:
                h = LinearProbe(bank.shape[0], rec["head_state"]["linear.weight"].shape[0])
                h.load_state_dict(rec["head_state"]); h.to(DEV).eval()
                sc = rec["scaler"]
                mu = torch.as_tensor(sc.mean_, dtype=torch.float32, device=DEV)
                sd = torch.as_tensor(sc.scale_, dtype=torch.float32, device=DEV)
                heads.append((m, arm, s, rec, h, mu, sd, {}))
            for c in E7.CORR:
                z = cells[c].to(DEV)
                a = torch.softmax((z @ bank.t()) / (bank ** 2).sum(1), dim=1)
                for m, arm, s, rec, h, mu, sd, acc in heads:
                    acc[c] = float((h((a - mu) / sd).argmax(1) == yd).float().mean())
            for m, arm, s, rec, h, mu, sd, acc in heads:
                emit({"model": "dcbm", "mult": m, "arm": arm, "seed": s,
                      "trainpool_sev3": float(np.mean(list(acc.values()))), "per_corr": acc,
                      "hold_clean": float(rec["clean_val"])})

    spec = importlib.util.spec_from_file_location(
        "retrain_family", REPO / "experiments/imagenet_pruned_concepts_family_retrain/run.py")
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    for fam, todo in todo_f.items():
        if not todo:
            continue
        core = fm._core(fam)
        art_full = core.load_artifacts(REPO / "experiments" / fm.FAMILY[fam]["exp"]
                                       / fm.FAMILY[fam]["model"], device=DEV)
        groups = {}
        for m, arm, s, recf, headf in todo:
            rec = json.loads(recf.read_text())
            hd = torch.load(headf, map_location="cpu")
            assert list(np.asarray(hd["keep"]).tolist()) == rec["keep_ids"]
            groups.setdefault(tuple(rec["keep_ids"]), []).append(
                (m, arm, s, rec, hd["W"].to(DEV).float(), hd["b"].to(DEV).float(), {}))
        for keep, hs in groups.items():
            art = fm.sliced_art(art_full, torch.as_tensor(keep, dtype=torch.long, device=DEV))
            for c in E7.CORR:
                a = core.std_acts_from_emb(cells[c].to(DEV), art)
                for m, arm, s, rec, W, b, acc in hs:
                    acc[c] = float(((a @ W.t() + b).argmax(1) == yd).float().mean())
            for m, arm, s, rec, W, b, acc in hs:
                emit({"model": fam, "mult": m, "arm": arm, "seed": s,
                      "trainpool_sev3": float(np.mean(list(acc.values()))), "per_corr": acc,
                      "hold_clean": float(rec["val_acc"])})


if __name__ == "__main__":
    main()
