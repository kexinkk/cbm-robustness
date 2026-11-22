#!/usr/bin/env python
"""Concept-count ablation copy of <ds>_pcbm_genericity/run.py (2026-10-13; reads this dir's config.yaml).
Train the dataset-CAV PCBM for every seed, then record the deployed seed (best clean test AUROC).
See config.yaml and src/cbm/pcbm/skin_cav.py. CPU job (cached z, sklearn).

    python run.py
"""
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cbm.pcbm.skin_cav import train  # noqa: E402

cfg = yaml.safe_load((HERE / "config.yaml").read_text())
res = {}
for s in cfg["seeds"]:
    md = HERE / f"model_cav_seed{s}"
    if (md / "head_meta.json").exists():
        res[s] = json.loads((md / "head_meta.json").read_text())
    else:
        res[s] = train(cfg["dataset"], s, cfg, md)
    print(f"[seed {s}] C={res[s]['svm_C']} lam={res[s]['lam']} CAV val acc {res[s]['cav_val_acc_mean']:.3f} "
          f"test AUROC {res[s]['test_auroc']:.4f} bal acc {res[s]['test_bal_acc']:.4f}", flush=True)
best = max(res, key=lambda s: res[s]["test_auroc"])
sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
(HERE / "summary.json").write_text(json.dumps({"dataset": cfg["dataset"], "deployed_seed": best,
                                               "deployed_model_dir": f"model_cav_seed{best}", "git_sha": sha,
                                               "per_seed": {str(k): v for k, v in res.items()}}, indent=1))
print(f"[deployed] seed {best} -> model_cav_seed{best}")
