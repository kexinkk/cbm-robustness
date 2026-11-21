#!/usr/bin/env python
"""Fine-K zero-out sweep on the deployed DCBM / LF-CBM / PCBM heads (CUB + ImageNet). No fit.

Version 1, 2026-11-19. Protocol, grid and sources: config.yaml (same directory).

Zero-out keeps the deployed concept layer, standardization and head and sets the standardized
head inputs of the pruned concepts to 0 (DCBM: softmax over the full bank). The head input A of
every eval cell is computed once and reused for every K (mask + matmul per K). The forward is
the source runners' forward op for op, so the reference rows reproduce bit for bit:
  CUB       (F.core.std_acts_from_emb(z.float(), F.art) * mask) @ W_g.T + b_g in 4096-row chunks,
            CPU (= cub_pruned_head_protocols/run.py::run_zero, run_logit_matched.py::zero_head,
            scored as pruned_concepts_retrain_xfamily/run.py::evaluate)
  ImageNet  A = m.std_acts(z) on the full cell; X = 0; X[:, keep] = A[:, keep]; X @ W.T + b
            (= imagenet_dk_zero_out/run.py::run_family, variant "mask")

    python run.py --ds cub [--family dcbm]                  # CPU, all cells, one part per family
    python run.py --ds imagenet --family lfcbm --shard 2    # GPU, cells[shard::nshards]
    python run.py --ds imagenet --merge                     # parts -> results/<ds>_<fam>_zero_out_sweep.csv
    python run.py --ds cub --smoke                          # login-node shape check (3 K, 2 cells, 512 rows)

Outputs (skip-if-exists): results/parts/<ds>_<fam>_shard<i>of<n>.npz (accuracy of every
(arm, seed, K) on every cell of the shard; packed per-image correctness of the dk arm on clean +
sev-3 cells, clean-test order), results/<ds>_<fam>_zero_out_sweep.csv, results/<ds>_<fam>_dk_correct.npz,
results/<ds>_<fam>_meta.json (git SHA, job ids, timings).
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from common.runs import capture_context  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
RES = HERE / "results"
PARTS = RES / "parts"
CORR, SEVS, HS = CFG["corruptions"], CFG["severities"], CFG["headline_severity"]
TAGS = ["clean"] + [f"{c}_s{s}" for c in CORR for s in SEVS]
S3_TAGS = ["clean"] + [f"{c}_s{HS}" for c in CORR]
T0 = time.time()


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=None)
def rc():
    """pruned_concepts_retrain_xfamily/run.py (CUB keep_ids, evaluate conventions)."""
    return _load("retrain_xfamily", "experiments/pruned_concepts_retrain_xfamily/run.py")


@functools.lru_cache(maxsize=None)
def imn():
    """imagenet_dk_zero_out/run.py (deployed ImageNet models, rankings)."""
    return _load("imagenet_dk_zero_out", "experiments/imagenet_dk_zero_out/run.py")


def families(ds):
    return list(CFG["datasets"][ds]["families"])


def nshards(ds, fam):
    n = CFG["datasets"][ds]["nshards"]
    return n[fam] if isinstance(n, dict) else n


def k_grid(fc, step):
    K_full = fc["K_full"]
    ks = set(range(step, K_full, step)) | {k for k in fc["check_ks"] if 0 < k < K_full} | {K_full}
    return sorted(ks)


def mask_list(ds, fam, K_full, smoke=False, ranks=None):
    """[(arm, seed, K, keep_ids sorted int64)] in a fixed order; dk first."""
    fc = CFG["datasets"][ds]["families"][fam]
    assert fc["K_full"] == K_full, (fc["K_full"], K_full)
    dk_ks, rd_ks = k_grid(fc, fc["step"]), k_grid(fc, fc["rand_step"])
    if smoke:
        dk_ks, rd_ks = [fc["check_ks"][1], fc["check_ks"][-1], K_full], [fc["check_ks"][1]]
    if ds == "cub":
        R = rc()
        dk = lambda K: R.keep_ids(ds, fam, f"dk{K}", CFG["dk_seed"], K_full)             # noqa: E731
        rd = lambda K, s: R.keep_ids(ds, fam, f"rand{K}", s, K_full)                     # noqa: E731
    else:
        dk = lambda K: np.sort(ranks["dk"][:K])                                          # noqa: E731
        rd = lambda K, s: np.sort(ranks[f"rand{s}"][:K])                                 # noqa: E731
    out = [("dk", CFG["dk_seed"], K, np.asarray(dk(K), dtype=np.int64)) for K in dk_ks]
    for s in CFG["seeds_rand"]:
        out += [("rand", s, K, np.asarray(rd(K, s), dtype=np.int64)) for K in rd_ks]
    for a, s, K, keep in out:
        assert len(keep) == K == len(np.unique(keep)), (a, s, K)
    return out


# ------------------------------------------------------------------ cells
def cub_cells(F, data, tags):
    """(tag, z, positions in clean-test order) as pruned_concepts_retrain_xfamily/run.py::evaluate."""
    ids, Xte, _ = data["test"]
    pos = data["pos"]
    for t in tags:
        if t == "clean":
            yield t, Xte, np.arange(len(ids))
        else:
            c, s = t.rsplit("_s", 1)
            cid, cz = F.test_cell(c, int(s))[:2]
            yield t, cz, np.array([pos[i] for i in cid])


def imagenet_cells(m, fam, tags):
    """(tag, z, positions in clean order) as imagenet_dk_zero_out/run.py::*Deployed.eval_sets."""
    M = imn()
    if fam == "dcbm":
        from cbm.dcbm.analysis import load_per_image_cell
        cdir = M.CHECKPOINT_DIR / "imagenet_baseline" / "clean_propagation"
        z = torch.load(cdir / "clip_emb.pt", map_location="cpu").float()
        y = torch.load(cdir / "labels.pt", map_location="cpu").long()
        ids = torch.load(cdir / "image_ids.pt", map_location="cpu")
        ids = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)

        def cell(c, s):
            d = load_per_image_cell(M.PROP_ROOT / f"{c}_s{s}" / "per_image", c, s)
            cids = d["image_ids"]
            return (cids.tolist() if isinstance(cids, torch.Tensor) else list(cids)), d["clip_emb"].float()
    else:
        from cbm.lfcbm.cells import load_cell
        ids, z, y, _ = m.core.load_emb_split("imagenet", "test")
        ids = list(ids)

        def cell(c, s):
            d = load_cell({"dataset": "imagenet"}, m.exp, c, s)
            return list(d["image_ids"]), d["clip_emb"]
    pos = {i: k for k, i in enumerate(ids)}
    for t in tags:
        if t == "clean":
            yield t, z, np.arange(len(ids)), y
        else:
            c, s = t.rsplit("_s", 1)
            cids, cz = cell(c, int(s))
            yield t, cz, np.array([pos[i] for i in cids]), y


# ------------------------------------------------------------------ scoring
@torch.no_grad()
def preds_cub(F, z, masks_t):
    """argmax predictions [n_masks, n] with run_zero's chunked forward."""
    W, b = F.art["W_g"].float(), F.art["b_g"].float()
    out = torch.empty(len(masks_t), len(z), dtype=torch.long)
    for i in range(0, len(z), 4096):
        A = F.core.std_acts_from_emb(z[i:i + 4096].float(), F.art)
        for j, mk in enumerate(masks_t):
            out[j, i:i + 4096] = ((A * mk) @ W.t() + b).argmax(1).cpu()
    return out


@torch.no_grad()
def preds_imagenet(m, z, keeps_t):
    A = m.std_acts(z)                                 # (N, K_full) deployed head input
    out = torch.empty(len(keeps_t), len(z), dtype=torch.long)
    for j, keep in enumerate(keeps_t):
        X = torch.zeros_like(A)
        X[:, keep] = A[:, keep]
        out[j] = (X @ m.W.t() + m.b).argmax(1).cpu()
    return out


def part_path(ds, fam, shard, n):
    return PARTS / f"{ds}_{fam}_shard{shard}of{n}.npz"


def run_part(ds, fam, shard, smoke=False):
    n = nshards(ds, fam)
    out = part_path(ds, fam, shard, n)
    if out.exists() and not smoke:
        print(f"[skip] {out.name} exists", flush=True)
        return
    t0 = time.time()
    tags = TAGS[shard::n]
    if smoke:
        tags = ["clean", f"{CORR[0]}_s{HS}"]
    if ds == "cub":
        from cbm.families import Family
        F = Family("cub", fam, device="cpu")
        data = rc().load_data(F)
        K_full = int(F.art["proj_mean"].shape[-1])
        y_all = data["test"][2]
        N = len(y_all)
        masks = mask_list(ds, fam, K_full, smoke)
        mts = []
        for _, _, _, keep in masks:
            mk = torch.zeros(K_full)
            mk[torch.as_tensor(keep)] = 1.0
            mts.append(mk)
        gen = ((t, z, p, y_all) for t, z, p in cub_cells(F, data, tags))
        scorer = lambda z: preds_cub(F, z, mts)                                          # noqa: E731
        dev = "cpu"
    else:
        M = imn()
        m = M.build(fam)
        K_full = m.K
        masks = mask_list(ds, fam, K_full, smoke, ranks=m.rankings())
        kts = [torch.as_tensor(keep, dtype=torch.long, device=M.DEVICE) for _, _, _, keep in masks]
        gen = imagenet_cells(m, fam, tags)
        scorer = lambda z: preds_imagenet(m, z, kts)                                     # noqa: E731
        N, dev = None, M.DEVICE
    print(f"[{ds}/{fam}] shard {shard}/{n}: {len(tags)} cells x {len(masks)} masks, K_full={K_full}, "
          f"device={dev}, threads={torch.get_num_threads()}", flush=True)
    dk_idx = [j for j, (a, *_r) in enumerate(masks) if a == "dk"]
    acc = np.zeros((len(tags), len(masks)))
    correct = {}
    for ti, (t, z, p, y) in enumerate(gen):
        assert t == tags[ti]
        N = len(y)
        if smoke:
            z, p = z[:512], p[:512]
        else:
            assert len(p) == N == len(np.unique(p)), (t, len(p), N)   # every cell covers the full test split
        pr = scorer(z)
        ok = (pr == y[torch.as_tensor(p)][None]).numpy()                 # [n_masks, n_cell]
        acc[ti] = ok.mean(1)
        if t in S3_TAGS and not smoke:
            full = np.zeros((len(dk_idx), N), bool)
            full[:, p] = ok[dk_idx]
            correct[t] = np.packbits(full, axis=1)
        j0 = [j for j, (a, s, K, _) in enumerate(masks) if a == "dk" and K == K_full][0]
        print(f"[{ds}/{fam}] {t}: n={len(p)} full={acc[ti, j0]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if smoke:
        for (a, s, K, _), v in zip(masks, acc.T):
            print(f"  smoke {a} s{s} K={K}: " + " ".join(f"{x:.4f}" for x in v))
        return
    PARTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, tags=np.array(tags), acc=acc,
                        arm=np.array([a for a, *_r in masks]), seed=np.array([s for _, s, _, _ in masks]),
                        K=np.array([K for _, _, K, _ in masks]), K_full=K_full, N=N,
                        dk_K=np.array([masks[j][2] for j in dk_idx]),
                        **{f"correct__{t}": v for t, v in correct.items()},
                        ctx=json.dumps({**capture_context(REPO), "slurm_array": os.environ.get("SLURM_ARRAY_TASK_ID"),
                                        "device": str(dev), "threads": torch.get_num_threads(),
                                        "seconds": time.time() - t0}))
    print(f"[{ds}/{fam}] wrote {out.relative_to(REPO)} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ merge
def merge(ds, fam):
    n = nshards(ds, fam)
    csv = RES / f"{ds}_{fam}_zero_out_sweep.csv"
    if csv.exists():
        print(f"[skip] {csv.name} exists")
        return
    paths = [part_path(ds, fam, i, n) for i in range(n)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"[merge] {ds}/{fam}: missing parts {missing}")
        return
    parts = [np.load(p) for p in paths]
    p0 = parts[0]
    for p in parts[1:]:
        for k in ("arm", "seed", "K", "dk_K"):
            assert (p[k] == p0[k]).all(), k
    acc = {}
    for p in parts:
        for ti, t in enumerate(p["tags"]):
            acc[str(t)] = p["acc"][ti]
    assert set(acc) == set(TAGS), set(TAGS) - set(acc)
    K_full = int(p0["K_full"])
    rows = []
    for j, (a, s, K) in enumerate(zip(p0["arm"], p0["seed"], p0["K"])):
        sev = {sv: float(np.mean([acc[f"{c}_s{sv}"][j] for c in CORR])) for sv in SEVS}
        rows.append({"ds": ds, "family": fam, "arm": str(a), "seed": int(s), "K": int(K), "K_full": K_full,
                     "keep_frac": int(K) / K_full, "clean": float(acc["clean"][j]),
                     "corrupt_sev3": sev[HS], "corrupt_all_sev": float(np.mean(list(sev.values()))),
                     **{f"{c}_s{HS}": float(acc[f"{c}_s{HS}"][j]) for c in CORR},
                     **{f"{c}_s{sv}": float(acc[f"{c}_s{sv}"][j]) for c in CORR for sv in SEVS if sv != HS}})
    pd.DataFrame(rows).to_csv(csv, index=False)
    np.savez_compressed(RES / f"{ds}_{fam}_dk_correct.npz", dk_K=p0["dk_K"], N=int(p0["N"]),
                        **{t: p[f"correct__{t}"] for p in parts for t in S3_TAGS if f"correct__{t}" in p})
    meta = {"ds": ds, "family": fam, "K_full": K_full, "n_rows": len(rows),
            "parts": {p.name: json.loads(str(q["ctx"])) for p, q in zip(paths, parts)},
            "merge": capture_context(REPO)}
    (RES / f"{ds}_{fam}_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[merge] wrote {csv.relative_to(REPO)} ({len(rows)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", choices=["cub", "imagenet"], required=True)
    ap.add_argument("--family", nargs="*")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    fams = a.family or families(a.ds)
    if not a.merge:
        for f in fams:
            shards = [a.shard] if a.shard is not None else range(nshards(a.ds, f))
            for sh in shards:
                run_part(a.ds, f, sh, smoke=a.smoke)
    if a.merge or (a.ds == "cub" and not a.smoke):
        for f in fams:
            merge(a.ds, f)
    print(f"done ({time.time() - T0:.0f}s)")
