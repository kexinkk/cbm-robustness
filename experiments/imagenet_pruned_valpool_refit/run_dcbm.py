#!/usr/bin/env python
"""DCBM deployed-recipe refit on the 128k val pool (regularized-refit arm, 2026-10-30).

Reuses experiments/imagenet_pruned_bank_deployed_retrain/run.py verbatim; this wrapper only
(1) redirects outputs to <here>/dcbm/, (2) reads config_dcbm.yaml, (3) swaps the CBM's train
split for the stratified 90 % of val and its val split for the remaining 10 % before
preprocess_data, so scaler, head and best-val selection all see the val pool only.

    python run_dcbm.py --phase train --arm dk400 --seed 0
    python run_dcbm.py --phase eval | --phase summarize
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))
from valpool_split import split_indices  # noqa: E402

SRC = REPO / "experiments/imagenet_pruned_bank_deployed_retrain/run.py"
spec = importlib.util.spec_from_file_location("retrain_dcbm", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

OUT = HERE / "dcbm"
OUT.mkdir(exist_ok=True)
mod.HERE = OUT
mod.RUNS_DIR = OUT / "runs"
mod.EVAL_F = OUT / "eval_results.jsonl"
mod.load_config = lambda: yaml.safe_load((HERE / "config_dcbm.yaml").read_text())

_build = mod.build_cbm


def _take(a, idx):
    return a[torch.as_tensor(idx)] if torch.is_tensor(a) else np.asarray(a)[idx]


def build_cbm_valpool(*, cfg, seed, **kw):
    cbm = _build(cfg=cfg, seed=seed, **kw)
    vp = cfg["valpool"]
    y_int = (np.asarray(cbm.val_labels_int) if hasattr(cbm, "val_labels_int")
             else np.asarray(cbm.val_labels_one_hot).argmax(1))
    fit, hold = split_indices(y_int, vp["hold_frac"], vp["split_seed"])
    data_val = cbm.data_val
    cbm.data_train, cbm.data_val = _take(data_val, fit), _take(data_val, hold)
    for a in ("labels_one_hot", "labels_int"):
        if hasattr(cbm, f"val_{a}"):
            v = getattr(cbm, f"val_{a}")
            setattr(cbm, f"train_{a}", _take(v, fit))
            setattr(cbm, f"val_{a}", _take(v, hold))
    cbm._valpool = {"fit_n": int(len(fit)), "hold_n": int(len(hold)), **vp}
    print(f"val-pool refit: fit {len(fit)} / hold {len(hold)} (of {len(y_int)})", flush=True)
    return cbm


mod.build_cbm = build_cbm_valpool


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True, choices=["train", "eval", "summarize"])
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    cfg = mod.load_config()
    if a.phase == "train":
        if not mod._allowed(cfg, a.arm) or a.seed not in cfg["seeds"]:
            raise SystemExit(f"--arm must be one of {cfg['arms']}, --seed one of {cfg['seeds']}")
        mod.run_train(cfg, a.arm, a.seed)
        f = mod.RUNS_DIR / f"{a.arm}_seed{a.seed}.pt"
        if f.exists():
            rec = torch.load(f, map_location="cpu", weights_only=False)
            if "protocol" not in rec:
                rec["protocol"] = {"name": "valpool_refit_family_recipe", **cfg["valpool"]}
                torch.save(rec, f)
    elif a.phase == "eval":
        mod.run_eval(cfg)
    else:
        mod.run_summarize(cfg)
        s = OUT / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            d["method"] = "valpool_refit_family_recipe (DCBM upstream recipe on 90 % of the 128k val pool)"
            d["valpool"] = cfg["valpool"]
            s.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
