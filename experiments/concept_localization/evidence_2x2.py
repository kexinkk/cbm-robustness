#!/usr/bin/env python
"""Per-image 2x2 on CUB: prediction right / wrong x class-map evidence on / off the bird
 (added 2026-10-27). CPU, saved maps only.

Evidence on the bird = at least half of the top-20 % class-map mass lies inside the object mask
(the `class_top20_in_obj` rule of compute_metrics.py per image; the Figure-1 headline count uses the same rule). Population: all 1,000 RQ2 images, pooled over the
10 corruptions per severity (10,000 image-cells); clean = the 1,000 clean images. A second block
restricts to clean-correct images, the Figure-1 population.

    python evidence_2x2.py
Writes cub/evidence_2x2.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
import figures as FG  # noqa: E402
from exp_common import results_registry as R  # noqa: E402
from attribution import localization as L  # noqa: E402

DS, SEVS = "cub", (3, 5)


def on_bird(cm: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
    u = L.upsample(cm.float())
    top = (u >= torch.quantile(u.flatten(1), 0.8, dim=1)[:, None, None]).float()
    return ((top * obj).sum((1, 2)) / top.sum((1, 2)).clamp_min(1)) >= 0.5


def table(right: torch.Tensor, on: torch.Tensor) -> dict:
    n = len(right)
    cells = {"right_on": right & on, "right_off": right & ~on, "wrong_on": ~right & on, "wrong_off": ~right & ~on}
    out = {k: float(v.sum()) / n for k, v in cells.items()}
    out.update({"n": n, "acc": float(right.float().mean()), "on_bird": float(on.float().mean()),
                "on_bird_given_right": float(on[right].float().mean()) if right.any() else None,
                "on_bird_given_wrong": float(on[~right].float().mean()) if (~right).any() else None})
    return out


def main() -> None:
    obj = FG.gt(DS)["obj_mask"].float()
    res = {}
    for fam in FG.families(DS):
        dc = FG.load(DS, fam, "clean")
        ok = dc["pred"] == dc["y"]
        on_c = on_bird(dc["class_map"], obj)
        r = {"all": {"clean": table(ok, on_c)}, "clean_correct": {"clean": table(ok[ok], on_c[ok])}}
        for s in SEVS:
            right, on, keep = [], [], []
            for c in R.CORRS:
                d = FG.load(DS, fam, f"{c}_s{s}")
                assert list(d["ids"]) == list(dc["ids"])
                right.append(d["pred"] == d["y"]); on.append(on_bird(d["class_map"], obj)); keep.append(ok)
            right, on, keep = torch.cat(right), torch.cat(on), torch.cat(keep)
            r["all"][f"sev{s}"] = table(right, on)
            r["clean_correct"][f"sev{s}"] = table(right[keep], on[keep])
        res[fam] = r
        print(fam, {k: {m: round(v[m], 3) for m in ("right_on", "right_off", "wrong_on", "wrong_off")}
                    for k, v in r["all"].items()}, flush=True)
    (HERE / DS / "evidence_2x2.json").write_text(json.dumps(
        {"rule": "top-20 % class-map mass >= 0.5 inside the bird mask", "population": "1,000 RQ2 images x 10 corruptions",
         "families": res}, indent=1))


if __name__ == "__main__":
    main()
