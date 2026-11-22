#!/usr/bin/env python
"""Corrupted-train OpenAI z of the extra fit ids, one cell per array task (added 2026-10-24).

    PYTHONHASHSEED=0 DCBM_IMAGENET_DIR=$TMPDIR/imagenet python embed_cells.py --task 0

Recipe = the seeded 50/class pools (cfm_features make_pixels -> pixels.load_train_corrupted:
Resize256/CenterCrop224 + apply_corruption_train, seed hash((id, corr, sev))). Before any extra
image is embedded, the verify ids (pool images) are re-embedded and compared to the cached seeded
z; a cell whose min cosine is below verify_min_cos aborts without output.

Output: <out_root>/<corr>_sev<sev>.pt = {ids (extra_ids.txt order), clip_emb [N,512] fp32, verify}
Chunked (<out>.part<k>.pt) -> afterany-restartable; skip-if-exists.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cbm.cfm import pixels  # noqa: E402
from cbm.families import Family  # noqa: E402

SUB = 32        # images per pool job
CHUNK = 25_000  # images per restart chunk


def embed(pool, fwd, corr, sev, ids):
    jobs = [("imagenet", "train_cell", corr, sev, ids[s:s + SUB], [i.split("_")[0] for i in ids[s:s + SUB]])
            for s in range(0, len(ids), SUB)]
    out, buf = [], []
    for arr in pool.imap(pixels.work, jobs):
        buf.append(arr)
        if sum(len(b) for b in buf) >= 512:
            out.append(fwd(np.concatenate(buf))); buf = []
    if buf:
        out.append(fwd(np.concatenate(buf)))
    return torch.cat(out).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N extra ids, output to --out-root")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    hs = os.environ.get("PYTHONHASHSEED")
    assert hs == str(cfg["hashseed"]) and sys.flags.hash_randomization == int(hs != "0"), \
        f"launch with PYTHONHASHSEED={cfg['hashseed']} (got {hs})"
    corr, sev = cfg["cells"][args.task]
    root = Path(args.out_root or cfg["out_root"])
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"{corr}_sev{sev}.pt"
    if out.exists():
        print(f"[skip] {out} exists")
        return
    extra = [l.split("\t")[0] for l in (HERE / "extra_ids.txt").read_text().splitlines()]
    verify_ids = (HERE / "verify_ids.txt").read_text().split()
    if args.limit:
        extra, verify_ids = extra[:args.limit], verify_ids[:64]

    pool = mp.get_context("fork").Pool(args.workers)   # fork before CUDA init
    from corruptions.corruption_eval import _clip_forward_factory, _load_clip
    model, pre = _load_clip("cuda", clip_arch="ViT-B/16")
    fwd = _clip_forward_factory(model, pre, "cuda")
    t0 = time.time()

    # pixel check against the seeded pool this ablation extends
    vp = root / f"{corr}_sev{sev}.verify.json"
    if not vp.exists():
        tids, ztr, src = Family("imagenet", cfg["family"]).train_cell(corr, sev)
        assert src == "seeded", src
        row = {i: k for k, i in enumerate(tids)}
        ref = ztr[[row[i] for i in verify_ids]]
        z = embed(pool, fwd, corr, sev, verify_ids)
        cos = torch.nn.functional.cosine_similarity(z, ref, dim=1)
        v = {"n": len(verify_ids), "min_cos": cos.min().item(), "mean_cos": cos.mean().item(),
             "hashseed": hs, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        print(f"[verify] {corr}_sev{sev}: min_cos={v['min_cos']:.6f} mean={v['mean_cos']:.6f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if v["min_cos"] < cfg["verify_min_cos"]:
            raise RuntimeError(f"pixel verification FAILED for {corr}_sev{sev}: {v}")
        vp.write_text(json.dumps(v, indent=1))
    verify = json.loads(vp.read_text())

    parts = []
    for k, s in enumerate(range(0, len(extra), CHUNK)):
        pp = root / f"{corr}_sev{sev}.part{k}.pt"
        parts.append(pp)
        if pp.exists():
            continue
        z = embed(pool, fwd, corr, sev, extra[s:s + CHUNK])
        torch.save(z, pp.with_suffix(".tmp"))
        pp.with_suffix(".tmp").rename(pp)
        print(f"[cell] {corr}_sev{sev} {s + len(z)}/{len(extra)} ({time.time() - t0:.0f}s)", flush=True)
    z = torch.cat([torch.load(p) for p in parts])
    assert len(z) == len(extra)
    torch.save({"ids": extra, "clip_emb": z, "verify": verify, "hashseed": hs}, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    for p in parts:
        p.unlink()
    print(f"[done] {out} z={tuple(z.shape)} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
