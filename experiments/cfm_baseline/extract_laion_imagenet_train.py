#!/usr/bin/env python
"""LAION z for the FULL ImageNet train split (added 2026-10-07). Runs in the CFM env.

Why: the LAION-LP reference row on ImageNet was fit on the 100/class feature subset (100k),
while the OpenAI LP (and every OpenAI-z CBM head) uses all 1,153,049 train images. This makes
the two no-bottleneck references comparable (author, option A).

Recipe = cfm_features clean units exactly: pixels.\_clip_equiv_224 (PIL open -> RGB/RGBA rule,
Resize 224 bicubic, CenterCrop 224, ->RGB), x/255, OpenAI normalize, open_clip ViT-B-16
laion2b_s34b_b88k encode_image, unnormalised. The tar is STREAM-read (one sequential pass, no
per-file metadata ops); shard k keeps ids[k::N] of the sorted train id list.

    python extract_laion_imagenet_train.py --shard 0 --n-shards 8 --tar $WS/imagenet.tar \
        --ids experiments/cfm_baseline/imagenet/laion_train_full/train_ids.txt
"""
import argparse
import io
import multiprocessing as mp
import os
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def decode(item):
    from PIL import Image
    from torchvision import transforms as T
    name, data = item
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGBA") if img.mode in ("P", "RGBA") else img.convert("RGB")
    tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])
    return name, np.asarray(tf(img).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out-dir", default="data/cfm_features/imagenet/laion_train_full")   # workspace (heavy artifact)
    a = ap.parse_args()
    out = Path(a.out_dir) / f"shard{a.shard:02d}_of{a.n_shards:02d}.pt"
    if out.exists():
        print(f"[skip] {out}"); return
    ids = Path(a.ids).read_text().split()
    want = set(ids[a.shard::a.n_shards])
    import open_clip
    from torchvision import transforms as T
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    model = model.cuda().eval()
    norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
    t0, names, feats, buf = time.time(), [], [], []

    def flush():
        x = torch.from_numpy(np.stack([b[1] for b in buf])).permute(0, 3, 1, 2).float().div(255).cuda()
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            feats.append(model.encode_image(norm(x)).float().cpu())
        names.extend(b[0] for b in buf)
        buf.clear()

    def members():
        with tarfile.open(a.tar, "r|") as tf:
            for m in tf:
                if m.isfile():
                    n = os.path.basename(m.name)
                    if n in want:
                        yield n, tf.extractfile(m).read()

    with mp.get_context("fork").Pool(max(1, (os.cpu_count() or 4) - 2)) as pool:
        for item in pool.imap(decode, members(), chunksize=32):
            buf.append(item)
            if len(buf) == 512:
                flush()
                if len(names) % 20480 == 0:
                    print(f"[laion] {len(names)}/{len(want)} ({time.time()-t0:.0f}s)", flush=True)
    if buf:
        flush()
    assert len(names) == len(want), f"found {len(names)} of {len(want)} shard ids"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save({"image_ids": names, "laion_z": torch.cat(feats),
                "model": "open_clip ViT-B-16 laion2b_s34b_b88k encode_image, unnormalised"}, tmp)
    tmp.rename(out)
    print(f"[done] {out} n={len(names)} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
