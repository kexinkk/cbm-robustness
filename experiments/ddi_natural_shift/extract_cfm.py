#!/usr/bin/env python
"""the CFM env: CFM cfm_max + LAION laion_z for DDI, gated on SkinCon clean_test (stored cfm_features).
Same model + forward as experiments/cfm_features/extract.py (CFMLaion). Output: <out>/feats/cfm.pt."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from exp_common import CELLS, CFG, FEATS, PX, REPO, cell_files  # noqa: E402
from cbm.cfm.model import CFMLaion, to_tensor_batch  # noqa: E402
from cbm.cfm.plan import load_cfg  # noqa: E402


@torch.no_grad()
def run(m, arr, bs):
    cm, lz = [], []
    for s in range(0, len(arr), bs):
        c, z = m(to_tensor_batch(np.ascontiguousarray(arr[s:s + bs])).to("cuda"))
        cm.append(c.half().cpu()); lz.append(z.cpu())
    return torch.cat(cm), torch.cat(lz)


def main():
    torch.manual_seed(0)
    fcfg = load_cfg(REPO / "experiments" / "cfm_features" / "config.yaml")
    m = CFMLaion(fcfg["cfm"], "cuda")
    bs = fcfg["cfm"]["batch_size"]
    sk_ids = json.loads((PX / "skincon_test.json").read_text())["ids"]
    ref = torch.load(Path(fcfg["out_root"]) / "skincon" / "clean_test.pt", weights_only=False)
    r = {i: k for k, i in enumerate(ref["image_ids"])}
    idx = [r[i] for i in sk_ids]
    c_sk, z_sk = run(m, np.load(PX / "skincon_test.npy"), bs)
    gates = {"cfm_max": float(F.cosine_similarity(c_sk.float(), ref["cfm_max"][idx].float(), dim=1).min()),
             "laion_z": float(F.cosine_similarity(z_sk, ref["laion_z"][idx].float(), dim=1).min())}
    print(f"[gate] skincon_test {gates}", flush=True)
    assert min(gates.values()) >= CFG["gate_min_cos"], "CFM gate failed"
    meta = json.loads((PX / "ddi.json").read_text())
    c, z = run(m, np.load(PX / "ddi.npy"), bs)
    torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "skin_tone": meta["skin_tone"],
                "cfm_max": c, "laion_z": z, "gate_cos_min": gates}, FEATS / "cfm.pt")
    print("[done] cfm_max, laion_z", flush=True)


def main_cells(px_dir):
    """--cells PX_DIR: cfm_max + laion_z of every corrupted DDI cell (same model as the gated clean run)."""
    torch.manual_seed(0)
    fcfg = load_cfg(REPO / "experiments" / "cfm_features" / "config.yaml")
    m = CFMLaion(fcfg["cfm"], "cuda")
    CELLS.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PX / "ddi.json").read_text())
    for stem, f in cell_files(px_dir):
        if (CELLS / f"cfm_{stem}.pt").exists():
            print(f"[skip] {stem}", flush=True); continue
        c, z = run(m, np.load(f), fcfg["cfm"]["batch_size"])
        torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "skin_tone": meta["skin_tone"],
                    "cfm_max": c, "laion_z": z}, CELLS / f"cfm_{stem}.pt")
        print(f"[cell] {stem}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--cells":
        main_cells(sys.argv[2])
    else:
        main()
