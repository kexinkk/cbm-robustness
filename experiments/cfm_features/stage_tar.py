#!/usr/bin/env python
"""Helpers for scripts/slurm/cfm/imagenet_train100_val_tar.sbatch (project env).

    stage_tar.py members <out.txt>                    train100 + val member names
    stage_tar.py copy <members.txt> <src.tar> <dst.tar>   one streamed pass, set lookup
"""
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

if sys.argv[1] == "members":
    import torch
    from cbm.cfm.pixels import TRAIN_SUBSET_FILE, emb_path
    tr = TRAIN_SUBSET_FILE.read_text().split()
    va = list(torch.load(emb_path("ImageNet", "val"), map_location="cpu", weights_only=False).keys())
    assert not set(tr) & set(va)
    Path(sys.argv[2]).write_text("".join(f"imagenet/train_full/{i.split('_')[0]}/{i}\n" for i in tr + va))
    print(f"train {len(tr)} + val {len(va)} members")
elif sys.argv[1] == "copy":
    names = set(Path(sys.argv[2]).read_text().split())
    t0, got, seen = time.time(), 0, 0
    with tarfile.open(sys.argv[3], "r|", bufsize=1 << 22) as src, tarfile.open(sys.argv[4], "w") as out:
        for m in src:
            seen += 1
            if m.isfile() and m.name in names:
                out.addfile(m, src.extractfile(m))
                got += 1
                if got % 20000 == 0:
                    print(f"  {got}/{len(names)} (scanned {seen}) {time.time() - t0:.0f}s", flush=True)
    print(f"copied {got}/{len(names)} (scanned {seen}) in {time.time() - t0:.0f}s")
    assert got == len(names), "count mismatch"
