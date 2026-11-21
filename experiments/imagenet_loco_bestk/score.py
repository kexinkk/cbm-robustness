#!/usr/bin/env python
"""Per-image scoring of ImageNet heads at the best-accuracy K (E10, LOCO at K_best).

Heads per family (K_best = DCBM 1200 / LF-CBM 3600 / PCBM-mmL 4000):
  deployed              Family("imagenet", fam) — the deployed head (full bank)
  full                  retrained full bank (DCBM seeds 0-2; LF/PCBM seed 0 only)
  dk<K>  dkd<K>  rand<K>   all-cell d_k (leaky), disjoint-pool d_k, random; seeds 0-2
  loco_<c>_<K>          disjoint-pool d_k without corruption c; seeds 0-2

Cells: reference heads (deployed/full/dk/dkd/rand) on clean + all 50 corrupted cells;
LOCO heads on clean + the 5 severities of their held-out corruption only. Every cell
is the full 50k test set, aligned to one common image order (sorted ids).

Forwards are copied from the parent runners (no re-implementation of the recipe):
  DCBM retrain  experiments/imagenet_pruned_bank_deployed_retrain/run.py::run_eval
                (softmax_K(z C_keepᵀ/‖C‖²) -> sklearn scaler -> LinearProbe; labels =
                 clean_propagation/labels.pt, the upstream class order the head was fit in)
  LF / PCBM     experiments/imagenet_pruned_concepts_family_retrain/run.py::evaluate
                (core.std_acts_from_emb(z, sliced_art(model art, keep)) @ Wᵀ + b; sorted labels)
Each head's clean accuracy is asserted against the value its runner recorded.

Output (skip-if-exists per head): DATA_DIR/imagenet_loco_bestk/per_image/<fam>/<arm>_seed<s>.npz
  {cell name: np.packbits(correct[50000])} ; plus scores.jsonl (accuracies) in this dir.
Version 1, 2026-10-30. Version 2, 2026-11-08 (J1): --k fam=K overrides K_best, e.g.
--families dcbm lfcbm --k dcbm=1600 lfcbm=4000 for the reported-K LOCO heads (deployed / full
heads are K-independent and already scored, so skip-if-exists reuses them).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from datasets.paths import CHECKPOINT_DIR, DATA_DIR

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DCBM_EXP = REPO / "experiments/imagenet_pruned_bank_deployed_retrain"
FAM_EXP = REPO / "experiments/imagenet_pruned_concepts_family_retrain"
PROP = REPO / "experiments/imagenet_c_propagation"
OUT = DATA_DIR / "imagenet_loco_bestk" / "per_image"
SCORES = HERE / "scores.jsonl"

CORR = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper",
        "jpeg_compression", "row_column_dropout", "random_pixel_dropout",
        "sparse_random_occlusion", "structured_pixel_dropout"]
SEVS = [1, 2, 3, 4, 5]
KBEST = {"dcbm": 1200, "lfcbm": 3600, "pcbm_mmL": 4000}
DEPLOYED_CLEAN = {"dcbm": 0.6977, "lfcbm": 0.7548, "pcbm_mmL": 0.7212}   # registry values
FAM_KEY = {"dcbm": "dcbm", "lfcbm": "lfcbm", "pcbm_mmL": "pcbm"}         # Family() names
torch.set_grad_enabled(False)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def head_list(fam: str, K: int) -> list[tuple[str, int]]:
    ref_seeds = [0, 1, 2] if fam == "dcbm" else [0]
    hs = [("deployed", 0)] + [("full", s) for s in ref_seeds]
    hs += [(f"{p}{K}", s) for p in ("dk", "dkd", "rand") for s in (0, 1, 2)]
    hs += [(f"loco_{c}_{K}", s) for c in CORR for s in (0, 1, 2)]
    return hs


def cells_for(arm: str) -> list[tuple[str, int]]:
    if arm.startswith("loco_"):
        held = arm.removeprefix("loco_").rsplit("_", 1)[0]
        return [(held, s) for s in SEVS]
    return [(c, s) for c in CORR for s in SEVS]


# ------------------------------------------------------------------ head builders
def build_heads(fam: str, todo: list[tuple[str, int]]):
    """-> {(arm, seed): (forward(z)->pred, labels key, recorded clean acc)}; missing heads skipped."""
    heads = {}
    if fam == "dcbm":
        from cbm.dcbm.persistence import LinearProbe
        C = torch.load(CHECKPOINT_DIR / "imagenet_baseline" / "centroids.pt", map_location="cpu").float()
    else:
        fr = _load_module(FAM_EXP / "run.py", "fam_retrain_run")
        f = fr.FAMILY[fam]
        core = fr._core(fam)
        art_full = core.load_artifacts(REPO / "experiments" / f["exp"] / f["model"], device="cpu")
    for arm, seed in todo:
        if arm == "deployed":
            from cbm.families import Family
            F = Family("imagenet", FAM_KEY[fam], device="cpu")
            heads[(arm, seed)] = (lambda z, F=F: F.logits(z).argmax(1).numpy(), "sorted",
                                  DEPLOYED_CLEAN[fam])
            continue
        if fam == "dcbm":
            p = DCBM_EXP / "runs" / f"{arm}_seed{seed}.pt"
            if not p.exists():
                continue
            rec = torch.load(p, map_location="cpu", weights_only=False)
            bank = C[torch.as_tensor(rec["keep_ids"], dtype=torch.long)]
            head = LinearProbe(bank.shape[0], rec["head_state"]["linear.weight"].shape[0])
            head.load_state_dict(rec["head_state"]); head.eval()
            sc = rec["scaler"]
            mu = torch.as_tensor(sc.mean_, dtype=torch.float32)
            sd = torch.as_tensor(sc.scale_, dtype=torch.float32)
            nsq = (bank ** 2).sum(1)

            def fwd(z, bank=bank, head=head, mu=mu, sd=sd, nsq=nsq):
                a = torch.softmax((z @ bank.t()) / nsq, dim=1)
                return head((a - mu) / sd).argmax(1).numpy()
            heads[(arm, seed)] = (fwd, "dcbm", rec["clean_test"])
        else:
            p = DATA_DIR / "pruned_family_retrain" / fam / f"{arm}_seed{seed}.head.pt"
            j = FAM_EXP / "runs" / fam / f"{arm}_seed{seed}.json"
            if not (p.exists() and j.exists()):
                continue
            h = torch.load(p, map_location="cpu")
            keep = torch.as_tensor(np.asarray(h["keep"]), dtype=torch.long)
            art = fr.sliced_art(art_full, keep)
            W, b = h["W"].float(), h["b"].float()

            def fwd(z, art=art, W=W, b=b, core=core):
                return (core.std_acts_from_emb(z, art) @ W.t() + b).argmax(1).numpy()
            heads[(arm, seed)] = (fwd, "sorted", json.loads(j.read_text())["clean"])
    return heads


# ---------------------------------------------------------------------- data side
def load_common():
    from cbm.lfcbm import core as lcore
    ids, X, y, _ = lcore.load_emb_split("imagenet", "test")
    pos = {i: k for k, i in enumerate(ids)}
    cdir = CHECKPOINT_DIR / "imagenet_baseline" / "clean_propagation"
    pids = torch.load(cdir / "image_ids.pt", map_location="cpu")
    plab = torch.load(cdir / "labels.pt", map_location="cpu").long().numpy()
    y_dcbm = np.empty(len(ids), dtype=np.int64)
    y_dcbm[[pos[i] for i in list(pids)]] = plab
    return ids, pos, X.float(), {"sorted": y.numpy(), "dcbm": y_dcbm}


def load_cell(c: str, s: int, pos: dict, n: int) -> torch.Tensor:
    d = torch.load(PROP / f"{c}_s{s}" / "per_image" / f"{c}_s{s}.pt", map_location="cpu")
    order = np.array([pos[i] for i in d["image_ids"]])
    assert len(order) == n and len(set(order.tolist())) == n, f"{c}_s{s}: not the full test set"
    z = torch.empty((n, d["clip_emb"].shape[1]), dtype=torch.float32)
    z[torch.as_tensor(order)] = d["clip_emb"].float()
    return z


def score_family(fam: str, data, only_loco: bool) -> None:
    ids, pos, Xclean, ys = data
    n = len(ids)
    K = KBEST[fam]
    (OUT / fam).mkdir(parents=True, exist_ok=True)
    todo = [(a, s) for a, s in head_list(fam, K)
            if not (OUT / fam / f"{a}_seed{s}.npz").exists()
            and (not only_loco or a.startswith("loco_"))]
    heads = build_heads(fam, todo)
    missing = sorted(set(todo) - set(heads))
    if missing:
        print(f"[{fam}] {len(missing)} heads not on disk yet: {missing[:6]}...")
    if not heads:
        print(f"[{fam}] nothing to score"); return
    print(f"[{fam}] scoring {len(heads)} heads", flush=True)
    res = {h: {} for h in heads}
    t0 = time.time()
    for h, (fwd, lk, rec_clean) in heads.items():
        corr = fwd(Xclean) == ys[lk]
        acc = float(corr.mean())
        assert abs(acc - rec_clean) < 0.01, f"{fam}/{h}: clean {acc:.4f} vs recorded {rec_clean:.4f}"
        res[h]["clean"] = corr
    print(f"[{fam}] clean done ({time.time() - t0:.0f}s)", flush=True)
    for c in CORR:
        for s in SEVS:
            hs = [h for h in heads if (c, s) in cells_for(h[0])]
            if not hs:
                continue
            z = load_cell(c, s, pos, n)
            for h in hs:
                fwd, lk, _ = heads[h]
                res[h][f"{c}_s{s}"] = fwd(z) == ys[lk]
            del z
        print(f"[{fam}] {c} done ({time.time() - t0:.0f}s)", flush=True)
    with SCORES.open("a") as fh:
        for (arm, seed), cells in res.items():
            np.savez_compressed(OUT / fam / f"{arm}_seed{seed}.npz",
                                **{k: np.packbits(v) for k, v in cells.items()})
            fh.write(json.dumps({"family": fam, "arm": arm, "seed": seed,
                                 "acc": {k: float(v.mean()) for k, v in cells.items()}}) + "\n")
    print(f"[{fam}] wrote {len(res)} heads", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=list(KBEST))
    ap.add_argument("--only-loco", action="store_true")
    ap.add_argument("--k", nargs="+", default=[], metavar="FAM=K",
                    help="override K_best per family (J1 reported K: dcbm=1600 lfcbm=4000)")
    a = ap.parse_args()
    for kv in a.k:
        fam, K = kv.split("=")
        assert fam in KBEST, fam
        KBEST[fam] = int(K)
    data = load_common()
    for fam in a.families:
        score_family(fam, data, a.only_loco)


if __name__ == "__main__":
    main()
