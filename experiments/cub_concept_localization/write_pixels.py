#!/usr/bin/env python
"""Write the RQ2 population's exact pixels for families that run in another env
(added 2026-10-03, RQ3; first used by CFM's native maps).

Same 1000-image subset, same conditions, same corruptor and hash seed as run_maps.py:
clean = Resize256+CenterCrop224 (the cell pipeline at sev 0), cells = the in-memory CUB
corruptor (PYTHONHASHSEED=0). Writes <px>/{clean,<corr>_s<sev>}.npy (uint8 NHWC) and
<px>/meta.json {ids, y, classes, conditions}.

    PYTHONHASHSEED=0 DCBM_CUB_DIR=... python write_pixels.py --px $TMPDIR/px_cub
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from corruptions.cub_corruption_eval import _build_cub_corrupt_fn, _cub_clean_image  # noqa: E402
from cbm.dcbm.core import load_emb_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--px", required=True)
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "pin PYTHONHASHSEED=0 (corruption seeds)"
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    px = Path(args.px)
    px.mkdir(parents=True, exist_ok=True)
    ids = list(torch.load(REPO / cfg["subset_source"], map_location="cpu")["image_ids"])
    te_ids, _, y_all, classes = load_emb_split("cub", "test")
    row = {i: r for r, i in enumerate(te_ids)}
    y = [int(y_all[row[i]]) for i in ids]
    cls_by_id = {i: classes[c] for i, c in zip(ids, y)}
    conds = ["clean"] + [f"{c}_s{s}" for c in resolve_corruptions(cfg["corruption_set"])
                         for s in cfg["severities"]]
    corrupt = _build_cub_corrupt_fn(cls_by_id)
    for cond in conds:
        out = px / f"{cond}.npy"
        if out.exists():
            continue
        if cond == "clean":
            arr = np.stack([_cub_clean_image(i, cls_by_id[i]) for i in ids])
        else:
            c, s = cond.rsplit("_s", 1)
            arr = corrupt(ids, c, int(s))
        np.save(str(out) + ".tmp.npy", arr)
        os.replace(str(out) + ".tmp.npy", out)
        print(f"[px] {cond} {arr.shape}", flush=True)
    (px / "meta.json").write_text(json.dumps({"ids": ids, "y": y, "classes": classes, "conditions": conds}))


if __name__ == "__main__":
    main()
