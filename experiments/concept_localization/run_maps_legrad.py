#!/usr/bin/env python
"""LeGrad maps for the global families (DCBM, LF-CBM, PCBM), RQ3 (added 2026-10-20). Project env, GPU.

Per condition, on the stored RQ2 pixels (write_pixels.py), for the clean-fixed top-5 by contribution
(`maps`) and by activation (`maps_act`): LeGrad along each concept's z-direction (centroid / W_c row /
CAV). Class map: LeGrad along grad_z of the true-class logit (margin on binary heads) at the image's own
z, exact for LF-CBM / PCBM (linear in z), local linearization for DCBM (softmax concept layer).
AI / AD / AG input: true-class probability on the image and on image x min-max class map.
Gate: z vs the cached cell z (corrupted; clean where the clean frame equals the cached clean z).

    python run_maps_legrad.py --dataset skincon --family lfcbm
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import exp_common as C  # noqa: E402
from attribution.legrad_clip import LeGradCLIP, to_tensor  # noqa: E402
from corruptions.corruption_eval import _load_clip  # noqa: E402
from cbm.families import Family  # noqa: E402


def concept_directions(F_: Family) -> torch.Tensor:
    """[K,512] z-space direction each concept score reads (as cub_concept_localization/run_maps.py)."""
    return F_.art[{"dcbm": "centroids", "lfcbm": "W_c", "pcbm": "cavs"}[F_.fam]].float()


def reference_z(F_: Family, ds: str, cond: str, ids: list[str]):
    if C.gate_off(ds):
        return None                                       # E12 PartImageNet: no cached cells (own clean forward)
    if cond == "clean":
        if C.CFG["datasets"][ds].get("clean_crop") == "resize256_center224":
            return None                                   # cached clean z uses CLIP's crop
        rid, z, _ = F_.clean("test")
    else:
        c, s = cond.rsplit("_s", 1)
        rid, z = F_.test_cell(c, int(s))
    row = {i: r for r, i in enumerate(rid)}
    return z[[row[i] for i in ids]].float()


def class_direction(F_: Family, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """grad_z of the true-class logit (binary: logit_y - logit_{1-y}), per image."""
    with torch.enable_grad():
        z = z.detach().requires_grad_(True)
        lo = F_.core.logits_from_std(F_.core.std_acts_from_emb(z, F_.art), F_.art)
        s = lo.gather(1, y[:, None])
        if lo.shape[1] == 2:
            s = s - lo.gather(1, (1 - y)[:, None])
        return torch.autograd.grad(s.sum(), z)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True, choices=("dcbm", "lfcbm", "pcbm"))
    ap.add_argument("--shown", action="store_true", help="per condition: top-k by contribution to the PREDICTED class (what the user sees), class map of the predicted class; output <family>_shown")
    ap.add_argument("--conds", default=None, help="comma-separated subset of conditions (default: all)")
    ap.add_argument("--concept-source", default=None, choices=("clean", "corrupted"), help="E11: default = config concept_source; corrupted = per-condition top-5 by contribution to the predicted class (= --shown selection) -> <family>/maps_corrupted/")
    a = ap.parse_args()
    corrupted = C.concept_source(a.concept_source) == "corrupted"
    a.shown = a.shown or corrupted
    ds, fam = a.dataset, a.family
    M = C.meta(ds)
    ids, y = M["ids"], torch.tensor(M["y"][fam])
    F_ = Family(C.model_ds(ds), fam, device="cuda")      # partimagenet -> the deployed ImageNet model
    assert str(F_.model_dir) == M["model_dir"][fam]
    model, _ = _load_clip("cuda", "ViT-B/16")
    lg = LeGradCLIP(model, start_layer=C.CFG["attribution"]["start_layer"])
    dirs = concept_directions(F_).cuda()
    W = F_.art["W_g"]
    B, k = C.CFG["batch_images"], C.CFG["concepts_per_image"]
    out = C.out_dir(ds, fam, "maps_corrupted") if corrupted else C.out_dir(ds, fam + ("_shown" if a.shown else ""))
    clean_p = C.out_dir(ds, fam) / "clean.pt"
    if a.shown:
        sel_con = sel_act = None
    elif clean_p.exists():
        d0 = torch.load(clean_p)
        sel_con, sel_act = d0["concepts"], d0["concepts_act"]
    else:
        arr = C.pixels(ds, "clean")
        a0 = torch.cat([F_.core.std_acts_from_emb(lg.encode(to_tensor(arr[s:s + B].copy(), "cuda")), F_.art)
                        for s in range(0, len(ids), B)])
        sel_con, sel_act = C.select_v2(W, y.cuda(), a0)
    for cond in (a.conds.split(",") if a.conds else M["conditions"]):
        dst = out / f"{cond}.pt"
        if dst.exists():
            continue
        t0 = time.time()
        arr = C.pixels(ds, cond)
        r = {k_: [] for k_ in ("pred", "prob_y", "prob_y_masked", "contrib", "maps", "maps_act", "class_map")}
        if not C.maps_act_on(ds):
            r.pop("maps_act")                             # E12: activation maps skipped (config maps_act: false)
        zs, sc, sa = [], [], []
        for s in range(0, len(ids), B):
            xb = arr[s:s + B].copy()
            x, yb = to_tensor(xb, "cuda"), y[s:s + B].cuda()
            z = lg.encode(x)
            av = F_.core.std_acts_from_emb(z, F_.art)
            lo = F_.core.logits_from_std(av, F_.art)
            pr = lo.argmax(1)
            ycls = pr if a.shown else yb                      # class whose weight row defines the explanation
            wrow = C.class_weights(W, ycls)
            if a.shown:
                ic, ia = C.topk(wrow * av).cuda(), C.topk(av).cuda()
                sc.append(ic.cpu()); sa.append(ia.cpu())
            else:
                ic, ia = sel_con[s:s + B].cuda(), sel_act[s:s + B].cuda()
            r["pred"].append(pr.cpu()); r["prob_y"].append(C.prob_of(lo, yb))
            r["contrib"].append((wrow.gather(1, ic) * av.gather(1, ic)).cpu())
            for key, idx in (("maps", ic), ("maps_act", ia)):
                if key not in r:
                    continue
                m = lg.maps(x.repeat_interleave(k, dim=0), dirs[idx.reshape(-1)])
                r[key].append(m.reshape(len(xb), k, *m.shape[1:]).half().cpu())
            cm = lg.maps(x, class_direction(F_, z, ycls))
            r["class_map"].append(cm.half().cpu())
            zm = lg.encode(to_tensor(C.masked_uint8(xb, cm), "cuda"))
            r["prob_y_masked"].append(C.prob_of(F_.core.logits_from_std(F_.core.std_acts_from_emb(zm, F_.art), F_.art), yb))
            zs.append(z.cpu())
        ref = reference_z(F_, ds, cond, ids)
        gate = C.cos_min(torch.cat(zs), ref) if ref is not None else None
        assert gate is None or gate >= C.CFG["gate_min_cos"], f"{cond}: z gate failed {gate:.6f}"
        C.save_v2(dst, r, ids, y, torch.cat(sc) if a.shown else sel_con, torch.cat(sa) if a.shown else sel_act, gate, M["model_dir"][fam])
        print(f"   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
