#!/usr/bin/env python
"""LF-CBM / PCBM-mmL family-recipe refit on the 128k val pool (regularized-refit arm, 2026-10-30).

Reuses experiments/imagenet_pruned_concepts_family_retrain/run.py verbatim; this wrapper
redirects outputs to <here>/family/, keeps SAGA state under DATA_DIR/valpool_refit, and
makes the family core's load_emb_split return the stratified 90 % of val as "train" and the
remaining 10 % as "val". Test loading and the 50-cell eval are untouched.

    python run_family.py --family lfcbm --arm dk800 --seed 0
    python run_family.py --summarize
    python run_family.py --dry-run            # split sizes only (login-node check)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
from valpool_split import split_indices  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402

SRC = REPO / "experiments/imagenet_pruned_concepts_family_retrain/run.py"
spec = importlib.util.spec_from_file_location("retrain_family", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

OUT = HERE / "family"
OUT.mkdir(exist_ok=True)
mod.HERE = OUT
mod.DATA_DIR = DATA_DIR / "valpool_refit"
CFG = yaml.safe_load((HERE / "config_family.yaml").read_text())
_core = mod._core


class ValPoolCore:
    """Delegates to the family core; only load_emb_split('imagenet', train|val) is remapped."""

    def __init__(self, core):
        self._core = core
        self._cache = {}

    def __getattr__(self, name):
        return getattr(self._core, name)

    def load_emb_split(self, dataset, split, cache=True):
        if dataset != "imagenet" or split not in ("train", "val"):
            return self._core.load_emb_split(dataset, split, cache)
        if "val" not in self._cache:
            ids, X, y, classes = self._core.load_emb_split("imagenet", "val", cache)
            vp = CFG["valpool"]
            fit, hold = split_indices(y.numpy(), vp["hold_frac"], vp["split_seed"])
            self._cache["val"] = (ids, X, y, classes, fit, hold)
            print(f"val-pool refit: fit {len(fit)} / hold {len(hold)} (of {len(y)})", flush=True)
        ids, X, y, classes, fit, hold = self._cache["val"]
        idx = fit if split == "train" else hold
        return [ids[i] for i in idx], X[torch.as_tensor(idx)], y[torch.as_tensor(idx)], classes


mod._core = lambda family: ValPoolCore(_core(family))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=list(mod.FAMILY))
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.dry_run:
        c = mod._core("lfcbm")
        ids, X, y, _ = c.load_emb_split("imagenet", "train")
        ids_h, Xh, yh, _ = c.load_emb_split("imagenet", "val")
        print(f"train {tuple(X.shape)} val {tuple(Xh.shape)} classes {int(y.max()) + 1}, "
              f"disjoint={not set(ids) & set(ids_h)}")
        return
    if a.family:
        assert a.arm in CFG["arms"][a.family], f"--arm must be one of {CFG['arms'][a.family]}"
        mod.run_one(a.family, a.arm, a.seed, CFG)
        f = OUT / "runs" / a.family / f"{a.arm}_seed{a.seed}.json"
        if f.exists():
            rec = json.loads(f.read_text())
            if "protocol" not in rec:
                rec["protocol"] = {"name": "valpool_refit_family_recipe", **CFG["valpool"]}
                f.write_text(json.dumps(rec))
    if a.summarize:
        mod.summarize()
        s = OUT / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            d["protocol"] = "family-recipe GLM-SAGA refit on 90 % of the 128k val pool; eval full 50k"
            d["valpool"] = CFG["valpool"]
            s.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
