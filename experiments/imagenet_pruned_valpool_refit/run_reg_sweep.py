#!/usr/bin/env python
"""Regularization-strength sweep of the val-pool refit .

Version 1, 2026-10-30. Thin layer over run_dcbm.py / run_family.py (imported, not edited):
the only changes are the config (config_{dcbm,family}_lam<mult>.yaml: regularizer strength =
mult x deployed, arms restricted to K_submitted) and the output roots (dcbm_lam<mult>/,
family_lam<mult>/, SAGA state under DATA_DIR/valpool_refit_lam<mult>/). The deployed
strength (mult 1) is NOT rerun: its cells are read from dcbm/ and family/ by the aggregator.

    python run_reg_sweep.py dcbm   --mult 0.1 --phase train --arm dk400 --seed 0
    python run_reg_sweep.py dcbm   --mult 0.1 --phase eval | --phase summarize
    python run_reg_sweep.py family --mult 0.1 --family lfcbm --arm dk800 --seed 0
    python run_reg_sweep.py family --mult 0.1 --summarize
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
MULTS = ("0.1", "0.3", "3", "10")                     # 1 = deployed, reused from dcbm/ + family/


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def dcbm(a) -> None:
    w = _load("run_dcbm")                              # patches the parent runner (val-pool split)
    mod = w.mod
    out = HERE / f"dcbm_lam{a.mult}"
    out.mkdir(exist_ok=True)
    cfg = yaml.safe_load((HERE / f"config_dcbm_lam{a.mult}.yaml").read_text())
    mod.HERE, mod.RUNS_DIR, mod.EVAL_F = out, out / "runs", out / "eval_results.jsonl"
    mod.load_config = lambda: cfg
    if a.phase == "train":
        if not mod._allowed(cfg, a.arm) or a.seed not in cfg["seeds"]:
            raise SystemExit(f"--arm must be one of {cfg['arms']}, --seed one of {cfg['seeds']}")
        mod.run_train(cfg, a.arm, a.seed)
        f = mod.RUNS_DIR / f"{a.arm}_seed{a.seed}.pt"
        if f.exists():
            import torch
            rec = torch.load(f, map_location="cpu", weights_only=False)
            if "protocol" not in rec:
                rec["protocol"] = {"name": "valpool_refit_reg_sweep", "reg_mult": float(a.mult),
                                   "lambda_1": cfg["lambda_1"], **cfg["valpool"]}
                torch.save(rec, f)
    elif a.phase == "eval":
        mod.run_eval(cfg)
    else:
        mod.run_summarize(cfg)
        s = out / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            d.update(method="valpool_refit_reg_sweep (DCBM recipe, lambda_1 = mult x 1e-4, 90 % val pool)",
                     reg_mult=float(a.mult), valpool=cfg["valpool"])
            s.write_text(json.dumps(d, indent=1))


def family(a) -> None:
    w = _load("run_family")
    mod = w.mod
    out = HERE / f"family_lam{a.mult}"
    out.mkdir(exist_ok=True)
    cfg = yaml.safe_load((HERE / f"config_family_lam{a.mult}.yaml").read_text())
    assert cfg["valpool"] == w.CFG["valpool"], "val-pool split must match the parent refit"
    mod.HERE = out
    mod.DATA_DIR = w.DATA_DIR / f"valpool_refit_lam{a.mult}"   # SAGA state + heads per strength
    if a.family:
        assert a.arm in cfg["arms"][a.family], f"--arm must be one of {cfg['arms'][a.family]}"
        mod.run_one(a.family, a.arm, a.seed, cfg)
        f = out / "runs" / a.family / f"{a.arm}_seed{a.seed}.json"
        if f.exists():
            rec = json.loads(f.read_text())
            if "protocol" not in rec:
                rec["protocol"] = {"name": "valpool_refit_reg_sweep", "reg_mult": float(a.mult),
                                   **cfg["valpool"]}
                f.write_text(json.dumps(rec))
    if a.summarize:
        mod.summarize()
        s = out / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            d.update(protocol="GLM-SAGA refit, lam = mult x deployed, 90 % of the 128k val pool; eval full 50k",
                     reg_mult=float(a.mult), valpool=cfg["valpool"])
            s.write_text(json.dumps(d, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runner", choices=["dcbm", "family"])
    p.add_argument("--mult", required=True, choices=MULTS)
    p.add_argument("--phase", choices=["train", "eval", "summarize"])
    p.add_argument("--family")
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    dcbm(a) if a.runner == "dcbm" else family(a)


if __name__ == "__main__":
    main()
