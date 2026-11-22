#!/usr/bin/env python
"""Project env: pixels for DDI + SkinCon clean_test (gate), then OpenAI CLIP ViT-B/16 z and SALF-CBM salf_c.

DDI images (tar staged to $DCBM_DDI_DIR) and SkinCon test images ($DCBM_SKINCON_DIR) both go through
derm7pt.data.clean_image (Resize 256 + CenterCrop 224), SkinCon's clean preprocessing. Gates: z and salf_c of the
SkinCon test pixels must match the cached features (min cos >= config gate_min_cos).
Output: <out>/px/{ddi,skincon_test}.npy|.json, <out>/feats/{openai_z,salf_c}.pt.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "cub_salfcbm"))
from exp_common import CELLS, CFG, FEATS, PX, REPO, cell_files, ddi_rows  # noqa: E402


def pixels():
    from cbm.cfm.pixels import load_clean
    from datasets.derm7pt.data import clean_image
    from cbm.dcbm.core import load_emb_split
    PX.mkdir(parents=True, exist_ok=True)
    rows = ddi_rows()
    root = Path(os.environ["DCBM_DDI_DIR"])
    arr = np.stack([clean_image(next(root.rglob(r["DDI_file"]))) for r in rows])
    np.save(PX / "ddi.npy", arr)
    (PX / "ddi.json").write_text(json.dumps({"ids": [r["DDI_file"] for r in rows], "classes": [r["class"] for r in rows],
                                             "skin_tone": [r["skin_tone"] for r in rows],
                                             "disease": [r["disease"] for r in rows]}))
    ids, _, y, classes = load_emb_split("skincon", "test")
    cls = [classes[int(c)] for c in y]
    np.save(PX / "skincon_test.npy", load_clean("skincon", "test", list(ids), cls))
    (PX / "skincon_test.json").write_text(json.dumps({"ids": list(ids), "classes": cls}))
    print(f"[px] ddi {arr.shape}, skincon_test {len(ids)}", flush=True)


def gate(name, new, ref):
    cos = F.cosine_similarity(new.float(), ref.float(), dim=1)
    print(f"[gate] {name}: min cos {cos.min():.6f}", flush=True)
    assert cos.min() >= CFG["gate_min_cos"], f"{name} gate failed"
    return float(cos.min())


@torch.no_grad()
def openai_z(arr):
    from attribution.legrad_clip import CLIP_MEAN, CLIP_STD
    from corruptions.corruption_eval import _load_clip
    model = _load_clip("cuda", "ViT-B/16")[0].eval()
    m, s = torch.tensor(CLIP_MEAN, device="cuda").view(1, 3, 1, 1), torch.tensor(CLIP_STD, device="cuda").view(1, 3, 1, 1)
    out = []
    for i in range(0, len(arr), 128):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + 128])).permute(0, 3, 1, 2).float().div(255).cuda()
        out.append(model.encode_image((x - m) / s).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def salf_c(arr):
    import yaml
    from run import Backbone
    from cbm.salfcbm.model import spatial_pool
    scfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
    xf = yaml.safe_load((REPO / "experiments" / "post_hoc_adaptation_xfamily" / "config.yaml").read_text())
    e = xf["families"]["salfcbm"]["skincon"]
    md = REPO / "experiments" / e["exp"] / e["model"]
    g = scfg["concepts"]["grid"]
    bb = Backbone("clip_vitb16", g, "cuda", scfg["vit_cls"])
    W_c = torch.load(md / "W_c.pt").float().cuda()
    cs = []
    for i in range(0, len(arr), 64):
        f = bb(np.ascontiguousarray(arr[i:i + 64])).flatten(2).half().float()
        maps = torch.einsum("bdp,md->bmp", f, W_c).reshape(len(f), -1, g, g)
        cs.append(spatial_pool(maps, scfg["pooling"]).cpu())
    return torch.cat(cs), str(md.relative_to(REPO))


def main():
    from cbm.dcbm.core import load_emb_split
    if not (PX / "ddi.npy").exists():
        pixels()
    FEATS.mkdir(parents=True, exist_ok=True)
    ddi, sk = np.load(PX / "ddi.npy"), np.load(PX / "skincon_test.npy")
    meta = json.loads((PX / "ddi.json").read_text())
    sk_ids = json.loads((PX / "skincon_test.json").read_text())["ids"]

    ids, Z, _, _ = load_emb_split("skincon", "test")
    r = {i: k for k, i in enumerate(ids)}
    g_z = gate("openai_z skincon_test", openai_z(sk), Z[[r[i] for i in sk_ids]])
    torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "skin_tone": meta["skin_tone"],
                "clip_emb": openai_z(ddi), "gate_cos_min": g_z}, FEATS / "openai_z.pt")

    ref = torch.load(REPO / "data" / "salfcbm_feats" / "skincon" / "clean_test.pt", weights_only=False)
    rr = {i: k for k, i in enumerate(ref["image_ids"])}
    c_sk, md = salf_c(sk)
    g_s = gate("salf_c skincon_test", c_sk, ref["salf_c"][[rr[i] for i in sk_ids]])
    c_ddi, _ = salf_c(ddi)
    torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "skin_tone": meta["skin_tone"],
                "salf_c": c_ddi, "model_dir": md, "gate_cos_min": g_s}, FEATS / "salf_c.pt")
    print("[done] openai_z, salf_c", flush=True)


def main_cells(px_dir):
    """--cells PX_DIR: openai_z + salf_c of every corrupted DDI cell (no gate: same models as the gated clean run)."""
    CELLS.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PX / "ddi.json").read_text())
    base = {"image_ids": meta["ids"], "classes": meta["classes"], "skin_tone": meta["skin_tone"]}
    for stem, f in cell_files(px_dir):
        if (CELLS / f"openai_z_{stem}.pt").exists() and (CELLS / f"salf_c_{stem}.pt").exists():
            print(f"[skip] {stem}", flush=True); continue
        arr = np.load(f)
        torch.save(base | {"clip_emb": openai_z(arr)}, CELLS / f"openai_z_{stem}.pt")
        c, md = salf_c(arr)
        torch.save(base | {"salf_c": c, "model_dir": md}, CELLS / f"salf_c_{stem}.pt")
        print(f"[cell] {stem}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--cells":
        main_cells(sys.argv[2])
    else:
        main()
