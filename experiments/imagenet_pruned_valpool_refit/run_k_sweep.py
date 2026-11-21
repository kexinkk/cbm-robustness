#!/usr/bin/env python
"""E16 runner: lower strengths (a), K sweep at the tuned strength (b), full-data DCBM control (c).

Version 1, 2026-11-01. Thin layer over run_dcbm.py / run_family.py and the parent DCBM runner
(imported, not edited). Only the config (config_k_sweep.yaml: strength = mult x deployed, arms)
and the output roots change:
  (a)/(b) DCBM    -> k_sweep/dcbm_lam<mult>/{runs,eval_results.jsonl,summary.json}
  (a)/(b) family  -> k_sweep/family_lam<mult>/{runs,results.csv,summary.json};
                     SAGA state + heads under DATA_DIR/valpool_refit_ksweep_lam<mult>/
  (c) DCBM 1.15M  -> fulldata_dcbm_lam<mult>/{runs,eval_results.jsonl,summary.json}

    python run_k_sweep.py dcbm     --mult 0.03 --phase train --arm dk400 --seed 0
    python run_k_sweep.py dcbm     --mult 0.03 --phase eval | --phase summarize
    python run_k_sweep.py family   --mult 0.1 --family lfcbm --arm dk400 --seed 0
    python run_k_sweep.py family   --mult 0.1 --summarize
    python run_k_sweep.py fulldata --phase train --arm full --seed 0 | --phase eval | --phase summarize
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
KCFG = yaml.safe_load((HERE / "config_k_sweep.yaml").read_text())


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _ks(arms):
    return sorted({int("".join(ch for ch in a if ch.isdigit())) for a in arms if a != "full"})


def _dcbm_phase(mod, cfg, out, a, protocol):
    mod.HERE, mod.RUNS_DIR, mod.EVAL_F = out, out / "runs", out / "eval_results.jsonl"
    mod.load_config = lambda: cfg
    out.mkdir(parents=True, exist_ok=True)
    if a.phase == "train":
        if not mod._allowed(cfg, a.arm) or a.seed not in cfg["seeds"]:
            raise SystemExit(f"--arm must be one of {cfg['arms']}, --seed one of {cfg['seeds']}")
        mod.run_train(cfg, a.arm, a.seed)
        f = mod.RUNS_DIR / f"{a.arm}_seed{a.seed}.pt"
        if f.exists():
            import torch
            rec = torch.load(f, map_location="cpu", weights_only=False)
            if "protocol" not in rec:
                rec["protocol"] = protocol
                torch.save(rec, f)
    elif a.phase == "eval":
        mod.run_eval(cfg)
    else:
        mod.run_summarize(cfg)
        s = out / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            d.update(protocol)
            s.write_text(json.dumps(d, indent=1))


def dcbm(a) -> None:
    w = _load("run_dcbm", HERE / "run_dcbm.py")          # patches the parent runner (val-pool split)
    base = yaml.safe_load((HERE / "config_dcbm.yaml").read_text())
    cfg = copy.deepcopy(base)
    arms = KCFG["dcbm"][a.mult]
    cfg.update(lambda_1=KCFG["base_strength"]["dcbm"] * float(a.mult), arms=arms, extra_arms=[],
               ks=_ks(arms), seeds=KCFG["seeds"], reg_mult=float(a.mult))
    _dcbm_phase(w.mod, cfg, HERE / "k_sweep" / f"dcbm_lam{a.mult}", a,
                {"name": "valpool_refit_k_sweep", "reg_mult": float(a.mult),
                 "lambda_1": cfg["lambda_1"], **cfg["valpool"]})


def fulldata(a) -> None:
    mod = _load("retrain_dcbm_fulldata", REPO / "experiments/imagenet_pruned_bank_deployed_retrain/run.py")
    fd = KCFG["fulldata"]
    cfg = yaml.safe_load((REPO / "experiments/imagenet_pruned_bank_deployed_retrain/config.yaml").read_text())
    cfg.update(lambda_1=KCFG["base_strength"]["dcbm"] * float(fd["mult"]), arms=list(fd["arms"]),
               extra_arms=[], ks=_ks(fd["arms"]), seeds=KCFG["seeds"], reg_mult=float(fd["mult"]))
    _dcbm_phase(mod, cfg, HERE / f"fulldata_dcbm_lam{fd['mult']}", a,
                {"name": "fulldata_retrain_lam_control", "reg_mult": float(fd["mult"]),
                 "lambda_1": cfg["lambda_1"], "train_split": "ImageNet train 1.15M (parent recipe)"})


def family(a) -> None:
    w = _load("run_family", HERE / "run_family.py")
    mod = w.mod
    cfg = copy.deepcopy(w.CFG)
    cells = KCFG["family"][a.mult]
    for fam in cfg["saga"]:
        cfg["saga"][fam]["lam"] = KCFG["base_strength"][fam] * float(a.mult)
    cfg["arms"] = {f: list(cells.get(f, [])) for f in cfg["saga"]}
    cfg["seeds"], cfg["reg_mult"] = KCFG["seeds"], float(a.mult)
    out = HERE / "k_sweep" / f"family_lam{a.mult}"
    out.mkdir(parents=True, exist_ok=True)
    mod.HERE = out
    mod.DATA_DIR = w.DATA_DIR / f"valpool_refit_ksweep_lam{a.mult}"
    if a.family:
        assert a.arm in cfg["arms"][a.family], f"--arm must be one of {cfg['arms'][a.family]}"
        mod.run_one(a.family, a.arm, a.seed, cfg)
        f = out / "runs" / a.family / f"{a.arm}_seed{a.seed}.json"
        if f.exists():
            rec = json.loads(f.read_text())
            if "protocol" not in rec:
                rec["protocol"] = {"name": "valpool_refit_k_sweep", "reg_mult": float(a.mult),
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
    p.add_argument("runner", choices=["dcbm", "family", "fulldata"])
    p.add_argument("--mult")
    p.add_argument("--phase", choices=["train", "eval", "summarize"])
    p.add_argument("--family")
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.runner != "fulldata" and a.mult not in KCFG[a.runner]:
        raise SystemExit(f"--mult must be one of {list(KCFG[a.runner])}")
    {"dcbm": dcbm, "family": family, "fulldata": fulldata}[a.runner](a)


if __name__ == "__main__":
    main()
