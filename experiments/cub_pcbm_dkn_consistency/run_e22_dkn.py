#!/usr/bin/env python
"""E22 explanation detail of the CUB PCBM d~_k head (dkn84, seed 0), unchanged code path.

Drives pruned_concepts_retrain_xfamily/run_explanation_pruned.py::run_model (v2) with two bindings:
  * R.keep_ids (its run.py) = run_dkn.make_keep_ids(), so the retrain's keep-id assertion checks the d~_k ranking;
  * E22_OUT_ROOT = this dir's results/e22, because run_model tags every "dk*" arm as K<K>_seed0 and the
    d_k file of the same name must not be overwritten.
The head is retrained with run.py::train_saga (recorded recipe, seed 0) and saved as
data/pruned_concepts_retrain_xfamily/cub/pcbm/heads/dkn84_seed0.pt; its clean accuracy must equal the
run C record (dkn84_seed0.json) within TOL. Version 1, 2026-11-11.

    python experiments/cub_pcbm_dkn_consistency/run_e22_dkn.py      # CPU, cpu_il
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRX = REPO / "experiments" / "pruned_concepts_retrain_xfamily"
FAM, K, ARM = "pcbm", 84, "dkn84"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(PRX))
import run_dkn  # noqa: E402  (imports PRX/run.py as module "run")

sys.modules.pop("run")                     # run_explanation_pruned needs concept_topk_stability/run.py as "run"
os.environ["E22_OUT_ROOT"] = str(HERE / "results" / "e22")
_spec = importlib.util.spec_from_file_location("run_explanation_pruned", PRX / "run_explanation_pruned.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
E.R.keep_ids = run_dkn.make_keep_ids()     # dkn arms in the retrain assertion

if __name__ == "__main__":
    from cbm.families import Family
    from common.seeding import set_all_seeds

    E.DS = "cub"
    set_all_seeds(E.SEED)
    F = Family("cub", FAM, device="cpu")
    E.run_model(FAM, K, ARM, F, E.R.load_data(F), (5,), "--force" in sys.argv)
    rnd = HERE / "results" / "e22" / "cub" / FAM / f"explanation_detail_randK{K}_seed0.json"
    if not rnd.exists():                   # ranking-independent random draw: link the existing E22 file
        rnd.symlink_to(PRX / "results" / "cub" / FAM / f"explanation_detail_randK{K}_seed0.json")
    print("done")
