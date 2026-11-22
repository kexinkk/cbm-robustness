#!/usr/bin/env python
"""Zero-shot reference rows (CLIP `zs`, LAION `laion_zs`) on the skin failure-analysis
grids (added 2026-11-07, Ch 4 tab:rq1:loss skin zero-shot columns).

Thin wrapper over run_failure_analysis.py (--part scores / output); nothing is refit.
  * Heads: the zero-shot heads from the tab:models runs, same class prompts / templates
    (experiments/zs_lp_baseline/<ds>/zs_head, experiments/cfm_baseline/<ds>/laion_zs/zs_head).
    The Derm7pt CLIP zs_head was never saved (its zs_lp_baseline run predates the zs_head
    dump); it is rebuilt here with run_zs_lp.py's own recipe (no summary.json rewrite) and
    checked against the clean zero-shot AUROC in zs_lp_baseline/derm7pt/summary.json.
  * The xfamily config has no skin entry for zs / laion_zs; the entries are injected in
    memory (config file untouched).

    python experiments/cub_failure_analysis/run_skin_zs_scores.py
"""
from __future__ import annotations

import copy
import functools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "zs_lp_baseline"))

import yaml  # noqa: E402

import run_failure_analysis as rfa  # noqa: E402
import run_zs_lp as zsl  # noqa: E402
from cbm import families as fam_mod  # noqa: E402
from references import core as lp_core  # noqa: E402

DATASETS = ("skincon", "derm7pt")
FAMILIES = ("zs", "laion_zs")


def ensure_clip_zs_head(ds: str, dev: str) -> Path:
    """run_zs_lp.py §"ZS text head", verbatim recipe; writes <ds>/zs_head only if absent."""
    zs_dir = REPO / "experiments" / "zs_lp_baseline" / ds / "zs_head"
    if (zs_dir / "W_g.pt").exists():
        return zs_dir
    cfg = yaml.safe_load((REPO / "experiments" / "zs_lp_baseline" / "config.yaml").read_text())
    _, Xtr, _, classes = lp_core.load_emb_split(ds, "train")
    _, Xte, yte, _ = lp_core.load_emb_split(ds, "test")
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    std = lambda X: (X.float() - mu) / sd  # noqa: E731
    clip_model, _ = zsl._load_clip(dev, cfg["clip_name"])
    tf = zsl.encode_class_text(clip_model, zsl.zs_class_names(ds, classes),
                               templates=cfg["zs"]["templates"][ds], device=dev)
    del clip_model
    temp = cfg["zs"]["temperature"]
    s_zs = temp / float(Xtr.norm(dim=1).mean())
    W_zs = s_zs * tf.float().cpu() * sd
    b_zs = s_zs * (mu @ tf.float().cpu().t()).squeeze(0)
    lin = std(Xte) @ W_zs.t() + b_zs
    cos = lp_core.zs_logits(Xte, tf.float().cpu(), temp)
    agree = float((lin.argmax(1) == cos.argmax(1)).float().mean())
    assert agree > 0.9999, f"linear ZS head disagrees with cosine ZS on {1-agree:.2%} of test"
    # tab:models consistency: clean AUROC of the rebuilt head vs the zs_lp_baseline run
    ref = json.loads((zs_dir.parent / "summary.json").read_text())["per_cell"]["clean"]["zs"]["auc"]
    got = zsl.metrics(cos, yte, len(classes))["auc"]
    print(f"[zs_head] {ds} rebuilt: clean AUROC {got:.4f} vs summary.json {ref:.4f}", flush=True)
    assert abs(got - ref) < 5e-3, (got, ref)
    lp_core.save_artifacts(zs_dir, mu, sd, W_zs, b_zs,
                           {"kind": "clip_zero_shot", "templates": cfg["zs"]["templates"][ds],
                            "logit_scale": s_zs, "argmax_agreement_vs_cosine": agree,
                            "git_sha": zsl._git_sha(),
                            "note": "rebuilt 2026-11-07 by cub_failure_analysis/run_skin_zs_scores.py"})
    return zs_dir


def xfamily_cfg_with_skin_zs() -> dict:
    cfg = copy.deepcopy(fam_mod.load_xfamily_cfg())
    for ds in DATASETS:
        cfg["families"]["zs"].setdefault(ds, {"exp": "zs_lp_baseline", "model": f"{ds}/zs_head"})
        cfg["families"]["laion_zs"].setdefault(ds, {"exp": "cfm_baseline", "model": f"{ds}/laion_zs/zs_head"})
    return cfg


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for ds in DATASETS:
        ensure_clip_zs_head(ds, dev)
    rfa.Family = functools.partial(fam_mod.Family, cfg=xfamily_cfg_with_skin_zs())
    for ds in DATASETS:
        exp = REPO / "experiments" / f"{ds}_failure_analysis"
        cfg = yaml.safe_load((exp / "config.yaml").read_text())
        for f in FAMILIES:
            out_dir = exp / f
            out_dir.mkdir(exist_ok=True)
            F = rfa.Family(cfg["dataset"], f, device=dev)
            for part, fn, name in (("scores", rfa.run_scores, "scores.npz"),
                                   ("output", rfa.run_output, "output.json")):
                if (out_dir / name).exists():
                    print(f"[skip] {out_dir / name} exists", flush=True)
                    continue
                fn(F, cfg, out_dir)
                print(f"[done] {out_dir / name}", flush=True)


if __name__ == "__main__":
    main()
