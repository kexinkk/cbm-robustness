#!/usr/bin/env python
"""Build the CUB n=1000 stratified test-subset z cache that CONDA adapts on.

CUB's corrupted-test cells are cached at FULL test scale (5,794) in the shared
backbone-only dir. CONDA is transductive and uses the n=1000 stratified subset
(01_CUB.md 5b: 5 test images per class x 200 classes, seed 42), so we slice the
full cells once into the layout run_conda_xfamily expects:

    data/post_hoc_adaptation/test_clip_emb/cub/<corr>_sev<sev>.pt
        {clip_emb (1000,512), image_ids list[1000], labels (1000,)}

Skip-if-exists. Pure tensor indexing over cached z -- no model forward.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cbm.lfcbm.core import load_emb_split          # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402

SRC = REPO / "experiments/cub_lfcbm_genericity/corrupted_test"
OUT = REPO / "data/post_hoc_adaptation/test_clip_emb/cub"
SEED, PER_CLASS = 42, 5


def main() -> int:
    ids, _, y, _ = load_emb_split("cub", "test")
    pos = {i: k for k, i in enumerate(ids)}
    g = torch.Generator().manual_seed(SEED)
    keep = []
    for c in sorted(set(y.tolist())):                     # 5 per class, deterministic
        idx = (y == c).nonzero(as_tuple=True)[0]
        perm = idx[torch.randperm(len(idx), generator=g)]
        keep.append(perm[:PER_CLASS])
    keep = torch.cat(keep).sort().values
    sub_ids = [ids[i] for i in keep.tolist()]
    sub_y = y[keep].clone()
    print(f"[subset] n={len(sub_ids)} over {len(set(y.tolist()))} classes "
          f"({PER_CLASS}/class, seed {SEED})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    for corr in resolve_corruptions("combined"):
        for sev in (1, 2, 3, 4, 5):
            dst = OUT / f"{corr}_sev{sev}.pt"
            if dst.exists():
                continue
            src = SRC / f"{corr}_s{sev}.pt"
            if not src.exists():
                print(f"  [skip] missing {src.name}"); continue
            cell = torch.load(src, map_location="cpu")
            cpos = {i: k for k, i in enumerate(cell["image_ids"])}
            sel = torch.tensor([cpos[i] for i in sub_ids], dtype=torch.long)
            tmp = dst.with_suffix(".tmp")
            torch.save({"clip_emb": cell["clip_emb"][sel].float(),
                        "image_ids": sub_ids, "labels": sub_y}, tmp)
            tmp.rename(dst)
            print(f"  wrote {dst.name}  z={tuple(cell['clip_emb'][sel].shape)}", flush=True)
    assert len(pos) == 5794
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
