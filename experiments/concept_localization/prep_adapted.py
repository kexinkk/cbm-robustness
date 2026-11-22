#!/usr/bin/env python
"""RQ2 R2-5 prep: adapters + ReStd cell statistics per family (added 2026-10-25).
Project env, CPU or GPU.

Every family core reads std = (raw - mu0) / sd0 and logits = std W^T + b, raw = the scaler's input
(DCBM softmax scores, LF-CBM W_c z, PCBM projC, SALF-CBM salf_c, SL-CBM LayerNorm(c), CFM cfm_max).
The RQ3 methods (run_recovery_xfamily.py) are linear in raw:
  restd        (raw - mu_cell) / (sd_cell + 1e-6), deployed head
  cr           std @ W_r, deployed head
  lpr          std, refit head (W_lpr, b_lpr)
  restd_refit  ReStd, refit head (W_rsr, b_rsr)
mu_cell / sd_cell = mean / std of raw over the condition's full test cell (Family.test_cell; clean =
the clean test split), exactly the batch ReStd uses in the recovery run. Adapters from
post_hoc_adaptation_xfamily/recovery/cub/adapters/<fam>.pt (run_recovery_xfamily.py --mode fit).
Writes <ds>/adapt/<fam>.pt for run_maps_adapted.py (any env; tensors only).

    python prep_adapted.py --family lfcbm
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(HERE)]
import exp_common as C  # noqa: E402
from cbm.families import Family  # noqa: E402

SEVS = (3, 5)


def conditions(ds: str) -> list[str]:
    return ["clean"] + [c for c in C.meta(ds)["conditions"] if c != "clean" and int(c.rsplit("_s", 1)[1]) in SEVS]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--dataset", default="cub")
    a = ap.parse_args()
    ds, fam = a.dataset, a.family
    F_ = Family(ds, fam)
    assert str(F_.model_dir) == C.meta(ds)["model_dir"][fam], (F_.model_dir, C.meta(ds)["model_dir"][fam])
    ad = torch.load(REPO / "experiments" / "post_hoc_adaptation_xfamily" / "recovery" / ds / "adapters" / f"{fam}.pt",
                    map_location="cpu", weights_only=False)
    stats = {}
    for cond in conditions(ds):
        if cond == "clean":
            _, z, _ = F_.clean("test")
        else:
            c, s = cond.rsplit("_s", 1)
            _, z = F_.test_cell(c, int(s))
        raw = F_.concepts(z.float())
        stats[cond] = (raw.mean(0), raw.std(0) + 1e-6)
    art = F_.art
    out = {"mu0": art["proj_mean"].reshape(-1).float(), "sd0": art["proj_std"].reshape(-1).float(),
           "W": art["W_g"].float(), "b": art["b_g"].float().reshape(-1), "W_r": ad["W_r"].float(),
           "lpr": tuple(t.float() for t in ad["lpr"]), "restd_refit": tuple(t.float() for t in ad["restd_refit"]),
           "stats": stats, "model_dir": str(F_.model_dir), "adapter_run_config": ad.get("run_config")}
    dst = HERE / ds / "adapt"
    dst.mkdir(exist_ok=True)
    torch.save(out, dst / f"{fam}.pt")
    print(f"[prep] {ds}/{fam}: K={out['W'].shape[1]} conditions={len(stats)} -> {dst / f'{fam}.pt'}", flush=True)


if __name__ == "__main__":
    main()
