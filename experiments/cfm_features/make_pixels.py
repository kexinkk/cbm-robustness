#!/usr/bin/env python
"""Producer half of the CFM feature pass — runs in the PROJECT env (./.conda).

For every unit of (dataset, task) whose output .pt is missing: build the exact uint8
pixels the cached OpenAI-z families used (cbm.cfm.pixels), stream them as
shards to --px-root for extract.py (CFM env), and verify pixel identity on the first
`verify_n` images of the unit by re-embedding them with OpenAI CLIP ViT-B/16 (same
_clip_forward_factory as the cells) and comparing to the cached z (cosine). A unit whose
verification fails aborts the job (FAILED marker -> consumer stops) — no features are
written from unverified pixels.

Usage:
    python experiments/cfm_features/make_pixels.py --dataset cub --task 1 --px-root $TMPDIR/px
    python experiments/cfm_features/make_pixels.py --dataset imagenet --write-train-subset
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch  # no CUDA init at import -> fork-safe

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cbm.cfm import pixels  # noqa: E402
from cbm.cfm.plan import (  # noqa: E402
    COMBINED, ShardWriter, load_cfg, mark_failed, out_path, parse_unit, units_for_task,
)

SUB = 32  # images per pool job


def _chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


class Verifier:
    """OpenAI CLIP on the produced pixels vs the cached z (lazy; GPU, main env)."""

    def __init__(self):
        self.fwd = None

    def __call__(self, arr: np.ndarray) -> "torch.Tensor":  # noqa: F821
        if self.fwd is None:
            from corruptions.corruption_eval import _clip_forward_factory, _load_clip
            model, pre = _load_clip("cuda", clip_arch="ViT-B/16")
            self.fwd = _clip_forward_factory(model, pre, "cuda")
        return self.fwd(arr)


def reference(cfg, dataset, unit, ids, emb_cache):
    """Cached OpenAI z for `ids` (rows aligned)."""
    import torch
    kind, a, b = parse_unit(unit)
    ds = cfg["datasets"][dataset]
    if kind in ("clean", "train_clean"):
        split = "train" if kind == "train_clean" else a
        emb = emb_cache.get(split)
        if emb is None:
            emb = pixels.read_emb(ds["emb_name"], split)
        return torch.stack([emb[i][0].float() for i in ids]), str(pixels.emb_path(ds["emb_name"], split))
    if kind == "train_cell":
        p = pixels.XFAM_TRAIN_Z / dataset / f"{a}_sev{b}.pt"
    else:
        p = HERE.parents[1] / ds["ref_cell"].format(cell=unit)
    blob = torch.load(p, map_location="cpu", weights_only=False)
    pos = {k: j for j, k in enumerate(blob["image_ids"] if "image_ids" in blob else blob["ids"])}
    return blob["clip_emb"][[pos[i] for i in ids]].float(), str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--px-root", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--write-train-subset", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print #units still to produce, exit")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N images per unit")
    ap.add_argument("--no-train-openai-z", action="store_true",
                    help="skip the OpenAI z of corrupted-train pools (already cached by the CFM pass; 2026-10-07)")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    ds = cfg["datasets"][args.dataset]

    if args.write_train_subset:
        assert args.dataset == "imagenet"
        f = pixels.TRAIN_SUBSET_FILE
        if f.exists():
            print(f"[skip] {f} exists ({len(f.read_text().split())} ids)")
            return
        ids = pixels.imagenet_train_subset(pixels.read_emb("ImageNet", "train"),
                                           ds["train_per_class"], ds["train_subset_seed"])
        f.write_text("\n".join(ids) + "\n")
        print(f"[subset] {len(ids)} ids -> {f}")
        return

    if args.dry:
        todo = [u for u in units_for_task(cfg, args.dataset, args.task)
                if not out_path(cfg, args.dataset, u).exists()]
        print(len(todo))
        return

    hs = os.environ.get("PYTHONHASHSEED")
    assert hs == str(ds["hashseed"]) and sys.flags.hash_randomization == int(hs != "0"), \
        f"launch with PYTHONHASHSEED={ds['hashseed']} (got {hs})"
    from corruptions.corruption_eval import resolve_corruptions
    assert tuple(resolve_corruptions(cfg["corruption_set"])) == COMBINED

    px_root = Path(args.px_root)
    units = [u for u in units_for_task(cfg, args.dataset, args.task)
             if not out_path(cfg, args.dataset, u).exists()]
    print(f"[plan] {args.dataset} task {args.task}: {len(units)} units to produce: {units}", flush=True)
    (px_root).mkdir(parents=True, exist_ok=True)
    (px_root / "PLAN.json").write_text(json.dumps(units))
    if not units:
        return

    ctx = mp.get_context("fork")
    pool = ctx.Pool(args.workers)   # fork BEFORE any CUDA init (verifier is lazy)
    verify = Verifier()
    emb_cache: dict = {}
    cell_ids = None
    fit = None
    try:
        for unit in units:
            t0 = time.time()
            kind, a, b = parse_unit(unit)
            if kind == "clean":
                if a not in emb_cache and not (args.dataset == "imagenet" and a == "train"):
                    emb_cache = {a: pixels.read_emb(ds["emb_name"], a)}  # keep one at a time
                ids, classes = pixels.listing(args.dataset, ds, a, emb_cache.get(a))
            elif kind in ("train_cell", "train_clean"):
                if fit is None:
                    fit = pixels.train_fit_listing(args.dataset, ds)
                ids, classes = fit
            else:
                if cell_ids is None:
                    t_ids, t_cls = pixels.listing(args.dataset, ds, "test")
                    cls_by_id = dict(zip(t_ids, t_cls))
                    ref0 = torch.load(HERE.parents[1] / ds["ref_cell"].format(cell=f"{COMBINED[0]}_s1"),
                                      map_location="cpu", weights_only=False)
                    cell_ids = list(ref0["image_ids"])   # canonical corrupted-test order
                    assert sorted(cell_ids) == sorted(t_ids), "cell ids != clean test ids"
                    cell_cls = [cls_by_id[i] for i in cell_ids]
                    del ref0
                ids, classes = cell_ids, cell_cls
            if args.limit:
                ids, classes = ids[:args.limit], classes[:args.limit]

            w = ShardWriter(px_root, unit, cfg["max_pending_shards"])
            jobs = [(args.dataset, kind, a, b, c, k) for c, k in
                    zip(_chunks(ids, SUB), _chunks(classes, SUB))]
            buf, buf_ids, buf_cls, verified = [], [], [], None
            # corrupted-train pools: the cached OpenAI pools were built WITHOUT a pinned
            # PYTHONHASHSEED (random salt), so only seed-independent corruptions can match
            # them; for the rest this is a NEW realization and we emit its OpenAI z too.
            exact = kind != "train_cell" or a in cfg["train_exact_corruptions"]
            oz = [] if kind == "train_cell" and not args.no_train_openai_z else None
            for j, arr in zip(jobs, pool.imap(pixels.work, jobs)):
                buf.append(arr); buf_ids += j[4]; buf_cls += j[5]
                if sum(len(x) for x in buf) >= cfg["shard_size"] or len(buf_ids) + w.n == len(ids):
                    shard = np.concatenate(buf)
                    if verified is None:
                        n = min(cfg["verify_n"], len(shard))
                        z = verify(shard[:n]).float()
                        try:
                            ref, ref_src = reference(cfg, args.dataset, unit, buf_ids[:n], emb_cache)
                        except FileNotFoundError:
                            # no legacy pool at this severity (e.g. ImageNet train sev 2/4): a new
                            # realization with nothing to compare against (2026-10-03)
                            assert kind == "train_cell", unit
                            ref, ref_src, exact = z, "none (no cached pool at this severity)", False
                        cos = torch.nn.functional.cosine_similarity(z, ref, dim=1)
                        verified = {"unit": unit, "n": n, "min_cos": cos.min().item(),
                                    "mean_cos": cos.mean().item(), "ref": ref_src,
                                    "max_abs_diff": (z - ref).abs().max().item(),
                                    "hashseed": hs, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                    "exact_match_required": exact}
                        if not exact:
                            verified["note"] = ("new realization: cached xfamily pool was generated "
                                                "with an unpinned hash salt (irreproducible)")
                        vdir = Path(cfg["out_root"]) / args.dataset / "verify"
                        vdir.mkdir(parents=True, exist_ok=True)
                        (vdir / f"{unit}.json").write_text(json.dumps(verified, indent=1))
                        print(f"[verify] {unit}: min_cos={verified['min_cos']:.6f} "
                              f"mean={verified['mean_cos']:.6f} (n={n})", flush=True)
                        if exact and verified["min_cos"] < cfg["verify_min_cos"]:
                            raise RuntimeError(f"pixel verification FAILED for {unit}: {verified}")
                    if oz is not None:
                        oz.append(torch.cat([verify(shard[s:s + 512]).float().cpu()
                                             for s in range(0, len(shard), 512)]))
                    w.write(shard, buf_ids, buf_cls)
                    buf, buf_ids, buf_cls = [], [], []
            assert w.n == len(ids), (w.n, len(ids))
            if oz is not None:   # OpenAI z of exactly these pixels (matched realization)
                op = out_path(cfg, args.dataset, unit).parent / "openai_z" / f"{a}_sev{b}.pt"
                op.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"ids": ids, "clip_emb": torch.cat(oz), "hashseed": hs,
                            "note": "OpenAI CLIP ViT-B/16 z of the same pixels as ../"
                                    f"{a}_sev{b}.pt (pair_gen recipe, PYTHONHASHSEED={hs})"},
                           str(op) + ".tmp")
                os.replace(str(op) + ".tmp", op)
            w.close({"verify": verified, "shape": list(shard.shape[1:])})
            print(f"[unit] {unit}: n={w.n} produced in {time.time() - t0:.1f}s", flush=True)
    except BaseException:
        mark_failed(px_root, traceback.format_exc())
        raise
    finally:
        pool.terminate()


if __name__ == "__main__":
    main()
