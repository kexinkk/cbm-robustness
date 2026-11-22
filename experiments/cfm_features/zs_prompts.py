#!/usr/bin/env python
"""Project env: dump the EXACT ZS prompt spec of experiments/zs_lp_baseline (class order,
prompt names, templates) to <out>/<ds>/zs_prompts.json, so extract.py --text (CFM env)
encodes the same strings with the LAION text tower — OpenAI-ZS vs LAION-ZS then differ
only in the encoder.

    python experiments/cfm_features/zs_prompts.py cifar10 imagenet cub derm7pt
"""
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "zs_lp_baseline"))
from cbm.cfm.plan import load_cfg  # noqa: E402
from references import core  # noqa: E402
from run_zs_lp import zs_class_names  # noqa: E402

cfg = load_cfg(HERE / "config.yaml")
zcfg = yaml.safe_load((REPO / "experiments" / "zs_lp_baseline" / "config.yaml").read_text())
for ds in sys.argv[1:]:
    tpl = zcfg["zs"]["templates"][ds]   # a string names a JSON list in zs_lp_baseline/ (2026-10-07)
    if isinstance(tpl, str):
        tpl = json.loads((REPO / "experiments" / "zs_lp_baseline" / tpl).read_text())
    _, _, _, classes = core.load_emb_split(ds, "test")     # sorted-label order of the z stacks
    spec = {"dataset": ds, "classes": list(classes), "names": zs_class_names(ds, list(classes)),
            "templates": tpl,
            "source": "experiments/zs_lp_baseline (run_zs_lp.zs_class_names + config zs.templates)"}
    out = Path(cfg["out_root"]) / ds / "zs_prompts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1))
    print(ds, len(classes), spec["templates"], spec["names"][:3])
