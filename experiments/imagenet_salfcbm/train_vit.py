#!/usr/bin/env python
"""SALF-CBM on ImageNet with CLIP ViT-B/16 (added 2026-10-07). Project env.

Same model and recipe as experiments/cub_salfcbm (patch + CLS tokens -> 7x7 bilinear grid ->
1x1 concept layer W_c trained with LF-CBM's cubic-cosine objective against CLIP red-circle local
targets -> softmax spatial pooling -> train standardization -> GLM-SAGA sparse head), scaled to
ImageNet in stages that fit chained 30-min GPU jobs:

  prep --shard k      backbone features [n,1536,49] + local targets [n,K,49] (fp16) for a shard of
                      the fit subset (subset.pt, 50/class) and the 10/class val subset
  concepts --seed s   W_c on the fit shards, val early stop with the exact (chunked) cubic cosine
  pool --shard k      stream-read imagenet.tar: softmax-pooled concepts of every train + val image for
                      every trained seed's W_c (no maps stored);  pool --split test: staged test tar
  head --seed s       GLM-SAGA (LF-CBM ImageNet settings) on full-train pooled concepts, resumable
                      chunks (same state-resume loop as cbm.lfcbm.train), then test top-1

Pixels everywhere: Resize(256) + CenterCrop(224), the pre-crop of the ImageNet corrupted cells.
Artifacts: DATA_DIR/salfcbm/imagenet/<backbone>_cc-1/ (heavy), model dirs
experiments/imagenet_salfcbm/<backbone>/seed<s>_cc-1_bimage_interp-none/ (lp schema + W_c).

--backbone vit_b16_in (added 2026-10-20, paper-backbone gate): App. B's ImageNet-supervised ViT-B/16
(target 0.767 sparse, patch + CLS). The CLIP red-circle targets do not depend on the backbone, so its
prep shards store backbone features only and the concepts stage reads targets from the clip_vitb16
prep shard with the same index (ids asserted equal).
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "cub_salfcbm"))
from datasets.paths import DATA_DIR  # noqa: E402
from cbm.salfcbm.model import spatial_pool  # noqa: E402

LFCBM = Path(os.environ.get("LFCBM_REPO", Path.home() / "Label-free-CBM"))
BACKBONE = "clip_vitb16"        # --backbone
CLIP_CACHE = DATA_DIR / "salfcbm" / "imagenet" / "clip_vitb16_cc-1"   # owns the CLIP local targets
CACHE = CLIP_CACHE


def cfgs():
    rec = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
    return rec, yaml.safe_load((HERE / "config.yaml").read_text())


def model_dir(seed: int) -> Path:
    return HERE / BACKBONE / f"seed{seed}_cc-1_bimage_interp-none"


def crop224(img):
    from torchvision import transforms as T
    return np.asarray(T.Compose([T.Resize(256), T.CenterCrop(224)])(img.convert("RGB")))


def _load_path(p):
    from PIL import Image
    with Image.open(p) as im:
        return crop224(im)


def split_lists(cfg):
    """(fit ids, fit wnids), (val10 ids, val10 wnids), classes (sorted wnids)."""
    from cbm.dcbm.core import load_emb_split
    s = torch.load(REPO / cfg["fit_subset"], map_location="cpu", weights_only=False)
    _, _, _, classes = load_emb_split("imagenet", "train")
    fit_ids = list(s["ids"])
    fit_w = list(s["cls"]) if s.get("cls") else [classes[int(k)] for k in s["y"]]
    va_ids, _, va_y, _ = load_emb_split("imagenet", "val")
    g = torch.Generator().manual_seed(int(cfg["val_seed"]))
    keep = []
    for c in range(len(classes)):
        idx = (va_y == c).nonzero(as_tuple=True)[0]
        keep += idx[torch.randperm(len(idx), generator=g)[: int(cfg["val_per_class"])]].tolist()
    keep.sort()
    return (fit_ids, fit_w), ([va_ids[i] for i in keep], [classes[int(va_y[i])] for i in keep]), classes


def concept_text(rec, cfg, dev):
    import clip
    cm, _ = clip.load("ViT-B/16", device=dev, jit=False)
    cm.eval()
    names = [x for x in (LFCBM / cfg["concept_set"]).read_text().split("\n") if x.strip()]
    with torch.no_grad():
        T = torch.cat([cm.encode_text(clip.tokenize(names[s:s + 256]).to(dev)).float() for s in range(0, len(names), 256)])
    return cm, names, T / T.norm(dim=-1, keepdim=True)


# ----------------------------------------------------------------------------- prep
def stage_prep(a):
    from run import Backbone
    from datasets.paths import imagenet_image_path
    from cbm.salfcbm.targets import local_targets
    rec, cfg = cfgs()
    dst = CACHE / f"prep_{a.shard:02d}.pt"
    if dst.exists():
        print(f"[skip] {dst}"); return
    (fit_ids, fit_w), (va_ids, va_w), classes = split_lists(cfg)
    n_fit = int(cfg["prep_shards"]) - 2
    if a.shard < n_fit:
        part, ids, wn = "fit", fit_ids[a.shard::n_fit], fit_w[a.shard::n_fit]
        split = "train"
    else:
        k = a.shard - n_fit
        part, ids, wn = "val", va_ids[k::2], va_w[k::2]
        split = "val"
    dev = "cuda"
    own_targets = BACKBONE == "clip_vitb16"
    CACHE.mkdir(parents=True, exist_ok=True)
    if own_targets:
        cm, names, T = concept_text(rec, cfg, dev)
        (CACHE / "concepts.json").write_text(json.dumps(names))
    else:
        (CACHE / "concepts.json").write_text((CLIP_CACHE / "concepts.json").read_text())
    bb = Backbone(BACKBONE, rec["concepts"]["grid"], dev, rec["vit_cls"])
    feats, targ, t0 = [], [], time.time()
    with mp.get_context("fork").Pool(12) as pool:
        for s in range(0, len(ids), 64):
            im = np.stack(pool.map(_load_path, [imagenet_image_path(split, w, i) for i, w in zip(ids[s:s + 64], wn[s:s + 64])]))
            feats.append(bb(im).flatten(2).half().cpu())
            if own_targets:
                targ.append(local_targets(cm, im, T, grid=rec["concepts"]["grid"], radius=rec["concepts"]["radius"], device=dev))
            if s % 1024 == 0:
                print(f"[prep] {part} shard {a.shard}: {s + 64}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    blob = {"part": part, "ids": ids, "y": torch.tensor([classes.index(w) for w in wn]), "feat": torch.cat(feats),
            **({"target": torch.cat(targ)} if own_targets else {"target_src": str(CLIP_CACHE / dst.name)})}
    torch.save(blob, str(dst) + ".tmp")
    os.replace(str(dst) + ".tmp", dst)
    print(f"[prep] {dst}: feat {tuple(blob['feat'].shape)} ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------- concepts
def _cos3_cols(A, B):
    """LF-CBM cos_similarity_cubed_single for one batch: per-column (concept) cosine of the
    centred-then-cubed values over the batch rows."""
    A = A - A.mean(0, keepdim=True)
    B = B - B.mean(0, keepdim=True)
    A, B = A ** 3, B ** 3
    return (A / A.norm(dim=0, keepdim=True) * (B / B.norm(dim=0, keepdim=True))).sum(0)


def _cos3_exact_chunked(proj, Xv, Pv, dev, chunk=40_000):
    """Exact LF-CBM objective over the whole val set (dim 0 = all val samples), in two passes so
    it fits GPU memory: means first, then sums of centred cubes."""
    S = Xv.shape[0]
    with torch.no_grad():
        ma = sum(proj(Xv[i:i + chunk].to(dev).float()).sum(0) for i in range(0, S, chunk)) / S
        mb = sum(Pv[i:i + chunk].to(dev).float().sum(0) for i in range(0, S, chunk)) / S
        ab = aa = bb_ = 0
        for i in range(0, S, chunk):
            a3 = (proj(Xv[i:i + chunk].to(dev).float()) - ma) ** 3
            b3 = (Pv[i:i + chunk].to(dev).float() - mb) ** 3
            ab = ab + (a3 * b3).sum(0); aa = aa + (a3 ** 2).sum(0); bb_ = bb_ + (b3 ** 2).sum(0)
        return ab / (aa.sqrt() * bb_.sqrt())


def stage_concepts(a):
    rec, cfg = cfgs()
    md = model_dir(a.seed)
    if (md / "W_c.pt").exists():
        print(f"[skip] {md}/W_c.pt"); return
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev, c = "cuda", rec["concepts"]
    tr = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(CACHE.glob("prep_*.pt"))]
    assert len(tr) == int(cfg["prep_shards"]), f"{len(tr)} prep shards on disk"
    for b in tr:
        if "target" not in b:          # backbone without own targets: CLIP targets of the same images
            src = torch.load(b["target_src"], map_location="cpu", weights_only=False)
            assert list(src["ids"]) == list(b["ids"]), b["target_src"]
            b["target"] = src["target"]
            del src
    fit = [b for b in tr if b["part"] == "fit"]; val = [b for b in tr if b["part"] == "val"]
    Ftr = torch.cat([b["feat"] for b in fit]); Ptr = torch.cat([b["target"] for b in fit])     # [N,D,49] / [N,K,49]
    flat = lambda t: t.permute(0, 2, 1).reshape(-1, t.shape[1])
    Xva, Pva = flat(torch.cat([b["feat"] for b in val])), flat(torch.cat([b["target"] for b in val]))
    del tr, fit, val
    names = json.loads((CACHE / "concepts.json").read_text())
    proj = torch.nn.Linear(Ftr.shape[1], len(names), bias=False).to(dev)
    opt = torch.optim.Adam(proj.parameters(), lr=c["lr"])
    hw = c["grid"] ** 2
    n_img = c["proj_batch_size"] // hw
    best, best_w, t0 = float("inf"), None, time.time()
    for step in range(c["proj_steps"]):
        b = torch.LongTensor(random.sample(range(len(Ftr)), k=min(n_img, len(Ftr))))   # whole images (H5 recipe)
        X = Ftr[b].to(dev).float().permute(0, 2, 1).reshape(-1, Ftr.shape[1])
        P = Ptr[b].to(dev).float().permute(0, 2, 1).reshape(-1, Ptr.shape[1])
        loss = -_cos3_cols(proj(X), P).mean()
        loss.backward(); opt.step(); opt.zero_grad()
        if step % 50 == 0 or step == c["proj_steps"] - 1:
            vl = -_cos3_exact_chunked(proj, Xva, Pva, dev).mean().item()
            if step == 0 or vl < best:
                best, best_w = vl, proj.weight.detach().clone()
                print(f"[proj] step {step} val_sim {-vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
            else:
                print(f"[proj] early stop at step {step} ({time.time() - t0:.0f}s)", flush=True)
                break
    md.mkdir(parents=True, exist_ok=True)
    torch.save(best_w.cpu(), md / "W_c.pt")          # interp none: all concepts kept
    (md / "concepts.txt").write_text("\n".join(names))
    (md / "concepts_meta.json").write_text(json.dumps({"val_sim": -best, "n_concepts": len(names),
                                                       "interp_mode": "none", "clip_cutoff": -1}, indent=1))
    print(f"[concepts] seed {a.seed}: {len(names)} concepts, val_sim {-best:.4f}")


# ----------------------------------------------------------------------------- pool
def _decode(item):
    from PIL import Image
    name, data = item
    return name, crop224(Image.open(io.BytesIO(data)))


def stage_pool(a):
    from run import Backbone
    from cbm.dcbm.core import load_emb_split
    rec, cfg = cfgs()
    seeds = [s for s in cfg["seeds"] if (model_dir(s) / "W_c.pt").exists()]
    tag = "test" if a.split == "test" else f"{a.shard:02d}"
    outs = {s: CACHE / f"pooled_seed{s}" / f"{tag}.pt" for s in seeds}
    if all(p.exists() for p in outs.values()):
        print(f"[skip] pooled {tag}"); return
    dev, g = "cuda", rec["concepts"]["grid"]
    bb = Backbone(BACKBONE, g, dev, rec["vit_cls"])
    Wc = {s: torch.load(model_dir(s) / "W_c.pt").float().to(dev) for s in seeds}
    names, pooled, buf, t0 = [], {s: [] for s in seeds}, [], time.time()

    def flush():
        f = bb(np.stack([b[1] for b in buf])).flatten(2).half().float()            # fp16 as in training
        for s in seeds:
            maps = torch.einsum("bdp,md->bmp", f, Wc[s]).reshape(len(f), -1, g, g)
            pooled[s].append(spatial_pool(maps, rec["pooling"]).half().cpu())
        names.extend(b[0] for b in buf); buf.clear()

    if a.split == "test":
        from datasets.paths import imagenet_image_path
        ids, _, y, classes = load_emb_split("imagenet", "test")
        paths = [imagenet_image_path("test", classes[int(c)], i) for i, c in zip(ids, y)]
        with mp.get_context("fork").Pool(14) as pool:
            for i, arr in zip(ids, pool.imap(_load_path, paths, chunksize=32)):
                buf.append((i, arr))
                if len(buf) == 256:
                    flush()
        want = set(ids)
    else:
        tr_ids = load_emb_split("imagenet", "train")[0]
        va_ids = load_emb_split("imagenet", "val")[0]
        allids = sorted(list(tr_ids) + list(va_ids))
        want = set(allids[a.shard::int(cfg["pool_shards"])])

        def members():
            with tarfile.open(a.tar, "r|") as tf:
                for m in tf:
                    if m.isfile():
                        n = os.path.basename(m.name)
                        if n in want:
                            yield n, tf.extractfile(m).read()

        with mp.get_context("fork").Pool(14) as pool:
            for item in pool.imap(_decode, members(), chunksize=32):
                buf.append(item)
                if len(buf) == 256:
                    flush()
                    if len(names) % 20480 == 0:
                        print(f"[pool] {len(names)}/{len(want)} ({time.time() - t0:.0f}s)", flush=True)
    if buf:
        flush()
    assert len(names) == len(want), f"found {len(names)} of {len(want)}"
    for s in seeds:
        outs[s].parent.mkdir(parents=True, exist_ok=True)
        torch.save({"image_ids": names, "pooled": torch.cat(pooled[s])}, str(outs[s]) + ".tmp")
        os.replace(str(outs[s]) + ".tmp", outs[s])
    print(f"[pool] {tag}: n={len(names)} seeds {seeds} ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------- head
def _pooled(seed, ids_wanted):
    rows = {}
    for p in sorted((CACHE / f"pooled_seed{seed}").glob("[0-9]*.pt")):
        b = torch.load(p, map_location="cpu", weights_only=False)
        for k, i in enumerate(b["image_ids"]):
            rows[i] = (p, k)
        del b
    return rows


def stage_head(a):
    from cbm.dcbm.core import load_emb_split
    sys.path.insert(0, str(LFCBM))
    from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
    from torch.utils.data import DataLoader, TensorDataset
    rec, cfg = cfgs()
    h, md, dev = cfg["head"], model_dir(a.seed), "cuda"
    if (md / "head_meta.json").exists():
        print(f"[skip] {md}/head_meta.json"); return
    torch.manual_seed(a.seed)
    tr_ids, _, ytr, classes = load_emb_split("imagenet", "train")
    va_ids, _, yva, _ = load_emb_split("imagenet", "val")
    pos = {i: k for k, i in enumerate(tr_ids)}; vpos = {i: k for k, i in enumerate(va_ids)}
    K = len(json.loads((CACHE / "concepts.json").read_text()))
    Xtr = torch.empty(len(tr_ids), K, dtype=torch.float16); Xva = torch.empty(len(va_ids), K, dtype=torch.float16)
    seen = 0
    for p in sorted((CACHE / f"pooled_seed{a.seed}").glob("[0-9]*.pt")):
        b = torch.load(p, map_location="cpu", weights_only=False)
        it = [(k, pos[i]) for k, i in enumerate(b["image_ids"]) if i in pos]
        iv = [(k, vpos[i]) for k, i in enumerate(b["image_ids"]) if i in vpos]
        if it:
            Xtr[[j for _, j in it]] = b["pooled"][[k for k, _ in it]]
        if iv:
            Xva[[j for _, j in iv]] = b["pooled"][[k for k, _ in iv]]
        seen += len(b["image_ids"]); del b
    assert seen == len(tr_ids) + len(va_ids), (seen, len(tr_ids) + len(va_ids))
    mu = torch.zeros(K, dtype=torch.float64); sq = torch.zeros(K, dtype=torch.float64)
    for i in range(0, len(Xtr), 100_000):
        x = Xtr[i:i + 100_000].double(); mu += x.sum(0); sq += (x ** 2).sum(0)
    mu = mu / len(Xtr); sd = ((sq / len(Xtr) - mu ** 2) * len(Xtr) / (len(Xtr) - 1)).sqrt()
    mu, sd = mu.float().reshape(1, -1), sd.float().reshape(1, -1)
    norm = lambda X: torch.cat([(X[i:i + 100_000].float() - mu) / sd for i in range(0, len(X), 100_000)])
    train_c, val_c = norm(Xtr), norm(Xva)
    del Xtr, Xva
    md.mkdir(parents=True, exist_ok=True)
    torch.save(mu, md / "proj_mean.pt"); torch.save(sd, md / "proj_std.pt")
    linear = torch.nn.Linear(K, len(classes)).to(dev)
    linear.weight.data.zero_(); linear.bias.data.zero_()
    state_path, prog_path = CACHE / f"saga_state_seed{a.seed}.pt", md / "saga_progress.json"
    epochs_done, state = 0, None
    if prog_path.exists() and state_path.exists():
        epochs_done = json.loads(prog_path.read_text())["epochs_done"]
        blob = torch.load(state_path, map_location="cpu")
        state = {"a_table": blob["a_table"], "w_grad_avg": blob["w_grad_avg"].to(dev), "b_grad_avg": blob["b_grad_avg"].to(dev)}
        linear.load_state_dict(blob["linear"])
        print(f"[head] resuming at epoch {epochs_done}", flush=True)
    loader = DataLoader(IndexedTensorDataset(train_c, ytr), batch_size=int(h["batch_size"]), shuffle=True)
    val_loader = DataLoader(TensorDataset(val_c, yva), batch_size=int(h["batch_size"]), shuffle=False)
    n_total, budget, t_job, per_epoch, params = int(h["n_iters"]), int(os.environ.get("TIME_BUDGET_S", 1290)), time.time(), None, None
    while epochs_done < n_total:     # self-pacing chunks, exactly as cbm.lfcbm.train.run_stage_b_chunk
        el = time.time() - t_job
        n = 1 if per_epoch is None else max(0, min(int(h["chunk_epochs"]), n_total - epochs_done,
                                                     int((budget - el - 150) / (per_epoch * 1.25))))
        if n == 0:
            print(f"[head] wall budget reached at {epochs_done}/{n_total}"); break
        t0 = time.time()
        out = glm_saga(linear, loader, float(h["step_size"]), n, float(h["alpha"]), epsilon=1, k=1,
                       val_loader=val_loader, do_zero=False, verbose=1,
                       metadata={"max_reg": {"nongrouped": float(h["lam"])}},
                       n_ex=len(train_c), n_classes=len(classes), state=state)
        per_epoch = (time.time() - t0) / n
        state, params = out["state"], out["path"][0]
        epochs_done += n
        tmp = state_path.with_suffix(".tmp")
        torch.save({"a_table": state["a_table"].cpu(), "w_grad_avg": state["w_grad_avg"].cpu(),
                    "b_grad_avg": state["b_grad_avg"].cpu(),
                    "linear": {k: v.cpu() for k, v in linear.state_dict().items()}}, tmp)
        tmp.rename(state_path)
        prog_path.write_text(json.dumps({"epochs_done": epochs_done, "val_acc_so_far": params["metrics"]["acc_val"]}))
        print(f"[head] +{n} epochs (~{per_epoch:.0f}s/ep), {epochs_done}/{n_total}, val_acc {params['metrics']['acc_val']:.4f}", flush=True)
    if params is None or epochs_done < n_total:
        return
    W_g, b_g = params["weight"].cpu(), params["bias"].cpu()
    torch.save(W_g, md / "W_g.pt"); torch.save(b_g, md / "b_g.pt")
    te = torch.load(CACHE / f"pooled_seed{a.seed}" / "test.pt", map_location="cpu", weights_only=False)
    te_ids, _, yte, _ = load_emb_split("imagenet", "test")
    r = {i: k for k, i in enumerate(te["image_ids"])}
    Xte = te["pooled"][[r[i] for i in te_ids]].float()
    acc = float(((((Xte - mu) / sd) @ W_g.t() + b_g).argmax(1) == yte).float().mean())
    meta = {"seed": a.seed, "backbone": BACKBONE, "dataset": "imagenet", "n_concepts": K,
            "val_top1": params["metrics"]["acc_val"], "test_top1": acc, "nnz_frac": float((W_g != 0).float().mean()),
            "head": h, "pooling": rec["pooling"], "epochs": epochs_done,
            "fit": {"concept_layer": "subset.pt 50/class (50k) + val 10/class early stop",
                    "head": f"full train {len(tr_ids)} pooled on the fly, val {len(va_ids)}"}}
    (md / "head_meta.json").write_text(json.dumps(meta, indent=1))
    state_path.unlink(missing_ok=True)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("prep", "concepts", "pool", "head"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="trainval", choices=("trainval", "test"))
    ap.add_argument("--tar", default=None)
    ap.add_argument("--backbone", default="clip_vitb16", choices=("clip_vitb16", "vit_b16_in"))
    a = ap.parse_args()
    BACKBONE = a.backbone
    CACHE = DATA_DIR / "salfcbm" / "imagenet" / f"{BACKBONE}_cc-1"
    {"prep": stage_prep, "concepts": stage_concepts, "pool": stage_pool, "head": stage_head}[a.stage](a)
