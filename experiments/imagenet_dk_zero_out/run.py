#!/usr/bin/env python
"""Zero-out d_k pruning on the deployed heads of DCBM, LF-CBM and PCBM (no refit).

For each family the deployed head-input matrix A (standardized concept activations)
is computed once per eval cell; pruning to K concepts then sets the other columns of
A to 0, i.e. to their clean-train mean, and scores the unchanged deployed head.
See config.yaml for arms, K grid and the DCBM `renorm` variant.

    python experiments/imagenet_dk_zero_out/run.py --family dcbm

Writes results_<family>.jsonl (one row per arm × K × variant, clean + every corrupt
cell) and, once all three families exist, summary.json via --summarize.
Version 1, 2026-10-27.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from datasets.paths import CHECKPOINT_DIR

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROP_ROOT = REPO / "experiments/imagenet_c_propagation"
DISJ_DIR = REPO / "experiments/imagenet_dk_disjoint_pool"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- per-family deployed models
class DCBMDeployed:
    """softmax_K(z·Cᵀ/‖C‖²) → deployed StandardScaler → deployed LinearProbe."""

    shift_dir = REPO / "experiments/imagenet_concept_shift_robust_set"

    def __init__(self):
        from cbm.dcbm.persistence import load_cbm_artifacts
        art = load_cbm_artifacts(CHECKPOINT_DIR / "imagenet_baseline")
        self.C = art["centroids"].float().to(DEVICE)
        self.nsq = (self.C ** 2).sum(1)
        sc = art["scaler"]
        self.mu = torch.tensor(sc.mean_, dtype=torch.float32, device=DEVICE)
        self.sd = torch.tensor(sc.scale_, dtype=torch.float32, device=DEVICE)
        lin = art["linear_head"].linear
        self.W = lin.weight.detach().float().to(DEVICE)
        self.b = lin.bias.detach().float().to(DEVICE)
        self.K = self.C.shape[0]

    def raw(self, z):
        return (z.to(DEVICE).float() @ self.C.t()) / self.nsq

    def std_acts(self, z, keep=None):
        r = self.raw(z)
        if keep is None:                                  # deployed softmax over the full bank
            return (torch.softmax(r, 1) - self.mu) / self.sd
        a = torch.zeros_like(r)                           # renorm: softmax over kept concepts only
        a[:, keep] = (torch.softmax(r[:, keep], 1) - self.mu[keep]) / self.sd[keep]
        return a

    def rankings(self):
        t = pd.read_csv(self.shift_dir / "concept_shift_table.csv")
        g = np.load(self.shift_dir / "shift_grids.npz")
        keep = [i for i, s in enumerate(g["severities"]) if int(s) != 3]
        dj = pd.read_csv(DISJ_DIR / "dcbm_concept_shift_table.csv")
        out = {"dk": t.sort_values("d_k")["concept_id"].values.astype(int),
               "dk_hold3": np.argsort(np.nanmean(g["dk_grid"][:, :, keep], axis=(1, 2))),
               "dk_disjoint": np.argsort(dj["d_k"].values)}
        for i in range(3):                                # = ablation_capacity_matched.py rand<i>
            out[f"rand{i}"] = np.random.default_rng(i).permutation(self.K)
        return out

    def eval_sets(self, corruptions, severities):
        from cbm.dcbm.analysis import load_per_image_cell
        cdir = CHECKPOINT_DIR / "imagenet_baseline" / "clean_propagation"
        z = torch.load(cdir / "clip_emb.pt", map_location="cpu").float()
        y = torch.load(cdir / "labels.pt", map_location="cpu").long()
        ids = torch.load(cdir / "image_ids.pt", map_location="cpu")
        ids = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
        pos = {i: k for k, i in enumerate(ids)}
        yield "clean", z, y
        for c in corruptions:
            for s in severities:
                cell = load_per_image_cell(PROP_ROOT / f"{c}_s{s}" / "per_image", c, s)
                cids = cell["image_ids"]
                cids = cids.tolist() if isinstance(cids, torch.Tensor) else list(cids)
                yield f"{c}_s{s}", cell["clip_emb"].float(), y[torch.tensor([pos[i] for i in cids])]


class TextCBMDeployed:
    """LF-CBM / PCBM-mmL: z → raw projection → train-stat standardization → sparse GLM head."""

    def __init__(self, family: str):
        self.family = family
        if family == "lfcbm":
            from cbm.lfcbm import core
            self.exp = REPO / "experiments/imagenet_lfcbm_genericity"
            art = core.load_artifacts(self.exp / "model", device=DEVICE)
            self.table = self.exp / "concept_shift_table.csv"
            self.disj = DISJ_DIR / "lfcbm_concept_shift_table.csv"
        else:
            from cbm.pcbm import core
            self.exp = REPO / "experiments/imagenet_pcbm_genericity"
            art = core.load_artifacts(self.exp / "model_mmL", device=DEVICE)
            self.table = self.exp / "mmL_concept_shift_table.csv"
            self.disj = DISJ_DIR / "pcbm_mmL_concept_shift_table.csv"
        self.core, self.art = core, art
        self.W, self.b = art["W_g"].float(), art["b_g"].float()
        self.K = self.W.shape[1]

    def std_acts(self, z, keep=None):
        return self.core.std_acts_from_emb(z.to(DEVICE).float(), self.art)

    def rankings(self):
        t = pd.read_csv(self.table)
        dj = pd.read_csv(self.disj)
        assert len(t) == len(dj) == self.K
        out = {"dk": np.argsort(t["d_k"].values),
               "dk_hold3": np.argsort(t["d_k_hold3"].values),
               "dk_disjoint": np.argsort(dj["d_k"].values)}
        for i in range(3):                                # = lfcbm/pcbm ablation.py rand<i>
            out[f"rand{i}"] = np.random.RandomState(1000 + i).permutation(self.K)
        return out

    def eval_sets(self, corruptions, severities):
        from cbm.lfcbm.cells import load_cell
        ids, z, y, _ = self.core.load_emb_split("imagenet", "test")
        row = {i: k for k, i in enumerate(ids)}
        yield "clean", z, y
        cfg = {"dataset": "imagenet"}
        for c in corruptions:
            for s in severities:
                cell = load_cell(cfg, self.exp, c, s)
                yield f"{c}_s{s}", cell["clip_emb"], y[torch.tensor([row[i] for i in cell["image_ids"]])]


def build(family: str):
    return DCBMDeployed() if family == "dcbm" else TextCBMDeployed(family)


# ----------------------------------------------------------------------------- run
def masks_for(cfg, family, K_full, ranks):
    sizes = set(cfg["sizes"][family]) | {int(round(f * K_full)) for f in cfg["keep_fractions"]}
    sizes = sorted(s for s in sizes if 0 < s < K_full) + [K_full]
    out = []
    for name, r in ranks.items():
        for K in sizes:
            if K == K_full and name != list(ranks)[0]:
                continue                                  # full bank: one row, arm-independent
            keep = torch.as_tensor(np.sort(r[:K]), dtype=torch.long, device=DEVICE)
            out.append((name if K < K_full else "full", K, keep))
    return out


@torch.no_grad()
def run_family(cfg, family):
    t0 = time.time()
    m = build(family)
    ranks = {k: v for k, v in m.rankings().items() if k in cfg["rankings"][family]}
    masks = masks_for(cfg, family, m.K, ranks)
    variants = ["mask", "renorm"] if family == "dcbm" else ["mask"]
    acc = {(a, K, v): {} for a, K, _ in masks for v in variants}
    print(f"[{family}] K_full={m.K}, {len(masks)} masks × {len(variants)} variants", flush=True)

    for tag, z, y in m.eval_sets(cfg["corruptions"], cfg["severities"]):
        y = y.to(DEVICE)
        A = m.std_acts(z)                                 # (N, K_full) deployed head input
        for arm, K, keep in masks:
            for v in variants:
                if v == "renorm" and K < m.K:
                    X = m.std_acts(z, keep=keep)          # pruned columns already 0
                else:
                    X = torch.zeros_like(A)
                    X[:, keep] = A[:, keep]
                logits = X @ m.W.t() + m.b
                acc[(arm, K, v)][tag] = float((logits.argmax(1) == y).float().mean())
        print(f"[{family}] {tag}: n={len(y)} full={acc[('full', m.K, 'mask')][tag]:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    hs = cfg["headline_severity"]
    out = HERE / f"results_{family}.jsonl"
    with out.open("w") as f:
        for (arm, K, v), d in acc.items():
            sev = {s: float(np.mean([d[f"{c}_s{s}"] for c in cfg["corruptions"]]))
                   for s in cfg["severities"]}
            f.write(json.dumps({"family": family, "arm": arm, "K": K, "K_full": m.K,
                                "keep_frac": K / m.K, "variant": v, "clean": d["clean"],
                                "corrupt_sev3": sev[hs], "corrupt_by_sev": sev,
                                "corrupt_all_sev": float(np.mean(list(sev.values()))),
                                "cells": d}) + "\n")
    print(f"[{family}] wrote {out} ({time.time() - t0:.0f}s)")


def summarize(cfg):
    rows = []
    for fam in cfg["families"]:
        p = HERE / f"results_{fam}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in p.read_text().splitlines()]
    df = pd.DataFrame(rows).drop(columns=["cells", "corrupt_by_sev"])
    df.to_csv(HERE / "zero_out.csv", index=False)
    summ = {}
    for (fam, v), g in df.groupby(["family", "variant"]):
        full = g[g.arm == "full"].iloc[0]
        rand = g[g.arm.str.startswith("rand")].groupby("K")[["clean", "corrupt_sev3"]].mean()
        cells = []
        for (arm, K), r in g[~g.arm.str.startswith("rand") & (g.arm != "full")].groupby(["arm", "K"]):
            r = r.iloc[0]
            cells.append({"arm": arm, "K": int(K), "keep_frac": round(K / full.K, 4),
                          "clean": r.clean, "corrupt_sev3": r.corrupt_sev3,
                          "rand_clean": float(rand.loc[K, "clean"]),
                          "rand_corrupt_sev3": float(rand.loc[K, "corrupt_sev3"]),
                          "vs_rand_pp": 100 * (r.corrupt_sev3 - rand.loc[K, "corrupt_sev3"]),
                          "vs_full_corrupt_pp": 100 * (r.corrupt_sev3 - full.corrupt_sev3),
                          "vs_full_clean_pp": 100 * (r.clean - full.clean)})
        summ[f"{fam}/{v}"] = {"deployed_full": {"K": int(full.K), "clean": full.clean,
                                                "corrupt_sev3": full.corrupt_sev3},
                              "cells": cells}
    (HERE / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v["deployed_full"] for k, v in summ.items()}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["dcbm", "lfcbm", "pcbm_mmL"])
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    if a.family:
        run_family(cfg, a.family)
    if a.summarize:
        summarize(cfg)
