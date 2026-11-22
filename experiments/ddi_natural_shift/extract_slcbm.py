#!/usr/bin/env python
"""the sl-cbm env: deployed SkinCon SL-CBM (48 concepts) on DDI -> slcbm_h (the head input), gated on
SkinCon clean_test vs the stored slcbm_feats. Model loading = experiments/cub_slcbm/extract_features.py.
Output: <out>/feats/slcbm.pt."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "cub_slcbm"))
from exp_common import CELLS, CFG, FEATS, PX, cell_files  # noqa: E402
import extract_features as X  # noqa: E402


@torch.no_grad()
def run(m, arr):
    hs = []
    for i in range(0, len(arr), 128):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + 128])).permute(0, 3, 1, 2).float().div(255).cuda()
        hs.append(m.classifier[0](m.encode_as_concepts(x)).cpu())
    return torch.cat(hs)


def load():
    xf = yaml.safe_load((REPO / "experiments" / "post_hoc_adaptation_xfamily" / "config.yaml").read_text())
    e = xf["families"]["slcbm"]["skincon"]
    concept_set = {"skincon_allconcepts": "all"}.get(e.get("feat_ds"), "paired")
    os.environ.setdefault("DCBM_CUB_DIR", "/nonexistent")   # load_model patches the fork's CUB constants
    X.set_dataset("skincon", concept_set)
    return X.load_model(int(e["model"].rsplit("seed", 1)[1]), "_paper"), f"{e['exp']}/{e['model']}"


def main_cells(px_dir):
    """--cells PX_DIR: slcbm_h of every corrupted DDI cell (same model as the gated clean run)."""
    m, name = load()
    CELLS.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PX / "ddi.json").read_text())
    for stem, f in cell_files(px_dir):
        if (CELLS / f"slcbm_{stem}.pt").exists():
            print(f"[skip] {stem}", flush=True); continue
        torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "skin_tone": meta["skin_tone"],
                    "slcbm_h": run(m, np.load(f)), "model": name}, CELLS / f"slcbm_{stem}.pt")
        print(f"[cell] {stem}", flush=True)


def main():
    xf = yaml.safe_load((REPO / "experiments" / "post_hoc_adaptation_xfamily" / "config.yaml").read_text())
    e = xf["families"]["slcbm"]["skincon"]
    concept_set = {"skincon_allconcepts": "all"}.get(e.get("feat_ds"), "paired")
    seed = int(e["model"].rsplit("seed", 1)[1])
    os.environ.setdefault("DCBM_CUB_DIR", "/nonexistent")   # load_model patches the fork's CUB constants
    X.set_dataset("skincon", concept_set)
    m = X.load_model(seed, "_paper")
    ref = torch.load(X.OUT / "clean_test.pt", weights_only=False)
    sk_ids = json.loads((PX / "skincon_test.json").read_text())["ids"]
    r = {i: k for k, i in enumerate(ref["image_ids"])}
    h_sk = run(m, np.load(PX / "skincon_test.npy"))
    g = float(F.cosine_similarity(h_sk.float(), ref["slcbm_h"][[r[i] for i in sk_ids]].float(), dim=1).min())
    print(f"[gate] slcbm_h skincon_test min cos {g:.6f}", flush=True)
    assert g >= CFG["gate_min_cos"], "SL-CBM gate failed"
    meta = json.loads((PX / "ddi.json").read_text())
    torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "skin_tone": meta["skin_tone"],
                "slcbm_h": run(m, np.load(PX / "ddi.npy")), "model": f"{e['exp']}/{e['model']}",
                "gate_cos_min": g}, FEATS / "slcbm.pt")
    print("[done] slcbm_h", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--cells":
        main_cells(sys.argv[2])
    else:
        main()
