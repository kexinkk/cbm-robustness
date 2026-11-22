#!/usr/bin/env python
"""RQ2 direction B metrics (E11, added 2026-10-30). CPU, from saved maps.

Direction B = per (image, corrupted condition) the top-5 concepts by contribution to the PREDICTED class
(<fam>/maps_corrupted/<cond>.pt, `--concept-source corrupted`); direction A = the clean top-5 by contribution to
the true class, fixed (<fam>/maps/). CUB, sev 3 and 5, 10 corruptions.
Per (image, condition):
  retained  B slots whose concept is also in the image's clean (A) top-5; new = the other B slots;
  dropped   A clean slots whose concept is not in the B top-5.
  share retained = |B ∩ A_clean| / 5; Jaccard = |∩| / |∪| (also vs the clean shown top-5, <fam>_shown/maps/clean.pt).
Grounding per slot (B maps for retained / new, A maps at the same condition for A-all / A-dropped):
  object sAUC (compute_metrics E14: positives = bird mask, negatives = other images' mask pixels, seed 0),
  precision-IoU (relu / max map vs mask), part locality per concept = max over the part groups present in the
  image of IoU(active region relu/max >= 0.5, part segment), part sAUC for part-labelled concepts (v1 mapping).
Grounding -> retention: AUROC of the clean object sAUC of each A clean slot (A clean maps) for retained (concept
  still in B) vs dropped; pooled over images and conditions of a severity, and within image (concordance over
  (retained, dropped) pairs of the same image, which removes the image-level confound).
Ch 4.3 reference: concept_topk_stability/cub/<fam>.json con_jaccard (full test, clean-correct, true class).
Writes direction_b_summary.{json,md}.

    python compute_metrics_direction_b.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compute_metrics as CM  # noqa: E402
from compute_metrics import L, THR, part_ious, pos_norm  # noqa: E402

FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
NAMES = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
SEVS = (3, 5)


def slot_grounding(maps: torch.Tensor, concepts: torch.Tensor, gt: dict, neg: dict, lab: dict | None) -> dict:
    """maps [n,5,g,g] (population order) -> per-slot tensors over the ok rows: sauc [n_ok,5], prec_iou, part_loc
    (nan if no part present), part_sauc (nan if not a part-labelled concept with a present region)."""
    ok = neg["ok"]
    sauc = CM.obj_sauc_per_image(maps, gt, neg)
    mask = gt["obj_mask"][ok].float()
    seg = gt["part_seg"][ok].long()
    seg_1h = torch.stack([seg == l for l in range(6)], 1)
    present = seg_1h[:, 1:].flatten(2).any(-1)
    m = maps[ok]
    prec, loc = torch.zeros(sauc.shape), torch.full(sauc.shape, float("nan"))
    for j in range(m.shape[1]):
        a = pos_norm(L.upsample(m[:, j].float()))
        prec[:, j] = (a * mask).sum((1, 2)) / a.sum((1, 2)).clamp_min(1e-10)
        iou = part_ious(a >= THR, seg_1h)[0][:, 1:].masked_fill(~present, -1).max(1).values
        loc[:, j] = torch.where(present.any(1), iou, torch.tensor(float("nan")))
    psa = torch.full(sauc.shape, float("nan"))
    if lab is not None:
        a, rows, slots = CM.part_sauc_pairs(maps, concepts, gt, neg, lab)
        if len(a):
            psa[rows, slots] = a.float()
    return {"sauc": sauc.float(), "prec_iou": prec, "part_loc": loc, "part_sauc": psa}


def member(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [n,k], b [n,k'] -> [n,k] bool: a[i,j] in b[i]."""
    return (a[:, :, None] == b[:, None, :]).any(-1)


def gmean(g: dict, sel: torch.Tensor) -> dict:
    out = {}
    for k, v in g.items():
        x = v[sel]
        x = x[~torch.isnan(x)]
        out[k] = float(x.mean()) if len(x) else None
        if k == "part_sauc":
            out["n_part_sauc"] = int(len(x))
    out["n_slots"] = int(sel.sum())
    return out


def within_auc(score: torch.Tensor, lab: torch.Tensor) -> tuple[float | None, int]:
    """Concordance over (retained, dropped) pairs within the same image; score / lab [n,5]."""
    num, den = 0.0, 0
    for s, l in zip(score, lab):
        p, q = s[l], s[~l]
        if len(p) and len(q):
            d = p[:, None] - q[None, :]
            num += float((d > 0).sum() + 0.5 * (d == 0).sum()); den += d.numel()
    return (num / den if den else None), den


def load(fam, sub, cond, smoke):
    return torch.load(HERE / "cub" / fam / (sub + ("_smoke" if smoke and sub == "maps_corrupted" else "")) / f"{cond}.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="read maps_corrupted_smoke (first n images)")
    a_ = ap.parse_args()
    gt_full = CM.load_gt_sauc("cub")
    out, md_rows = {}, []
    for fam in FAMS:
        dirb = HERE / "cub" / fam / ("maps_corrupted_smoke" if a_.smoke else "maps_corrupted")
        cells = sorted(p.stem for p in dirb.glob("*_s[35].pt"))
        if not cells:
            print(f"[dirb] {fam}: no maps", flush=True); continue
        A0 = load(fam, "maps", "clean", False)
        n = len(torch.load(dirb / f"{cells[0]}.pt")["ids"])
        if n < len(A0["ids"]):          # smoke: subset population and re-draw negatives on it
            gt = {k: (v[:n] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == len(A0["ids"]) else v) for k, v in gt_full.items()}
            gt["ids"] = gt_full["ids"][:n]; gt["_sauc_neg"] = CM.prepare_sauc(gt)
        else:
            gt = gt_full
        neg, ok = gt["_sauc_neg"], gt["_sauc_neg"]["ok"]
        cut = lambda d: {k: (v[:n] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == len(A0["ids"]) else v) for k, v in d.items()}
        A0 = cut(A0)
        lab = CM.part_labels(fam)
        g0 = slot_grounding(A0["maps"], A0["concepts"], gt, neg, lab)
        shown0 = HERE / "cub" / f"{fam}_shown" / "maps" / "clean.pt"
        S0 = cut(torch.load(shown0)) if shown0.exists() else None
        per = {}
        for cond in cells:
            B = torch.load(dirb / f"{cond}.pt")
            A = cut(load(fam, "maps", cond, False))
            assert list(B["ids"]) == list(A0["ids"]) == list(gt["ids"])
            ret = member(B["concepts"], A0["concepts"])[ok]                 # B slots retained
            kept = member(A0["concepts"], B["concepts"])[ok]                # A clean slots still in B
            inter = ret.sum(1).float()
            gB = slot_grounding(B["maps"], B["concepts"], gt, neg, lab)
            gA = slot_grounding(A["maps"], A["concepts"], gt, neg, lab)
            s0 = g0["sauc"]
            auc = roc_auc_score(kept.flatten().numpy(), s0.flatten().numpy()) if 0 < kept.float().mean() < 1 else None
            w_auc, w_n = within_auc(s0, kept)
            r = {"acc_B": float((B["pred"] == B["y"]).float().mean()), "share_retained": float(inter.mean() / 5),
                 "jaccard_A": float((inter / (10 - inter)).mean()),
                 "B_retained": gmean(gB, ret), "B_new": gmean(gB, ~ret), "B_all": gmean(gB, torch.ones_like(ret)),
                 "A_all": gmean(gA, torch.ones_like(ret)), "A_dropped": gmean(gA, ~kept), "A_kept": gmean(gA, kept),
                 "A_clean_kept": gmean(g0, kept), "A_clean_dropped": gmean(g0, ~kept),
                 "auroc_clean_sauc_retention": auc, "auroc_within_image": w_auc, "n_within_pairs": w_n}
            if S0 is not None:
                i2 = member(B["concepts"], S0["concepts"])[ok].sum(1).float()
                r["share_retained_vs_shown_clean"] = float(i2.mean() / 5)
                r["jaccard_shown"] = float((i2 / (10 - i2)).mean())
            per[cond] = r
            print(f"[dirb] {fam} {cond} kept={r['share_retained']:.3f} sAUC ret={r['B_retained']['sauc']} new={r['B_new']['sauc']} "
                  f"AUROC={auc}", flush=True)
            # pooled AUROC per severity needs the raw slots
            r["_s0"], r["_kept"] = s0, kept
        agg = {}
        for sv in SEVS:
            cs = [c for c in per if c.endswith(f"_s{sv}")]
            if not cs:
                continue
            s0 = torch.cat([per[c]["_s0"].flatten() for c in cs]); kp = torch.cat([per[c]["_kept"].flatten() for c in cs])
            def mean_of(path):
                vals = [per[c] for c in cs]
                for p in path:
                    vals = [v.get(p) if isinstance(v, dict) else None for v in vals]
                vals = [v for v in vals if v is not None]
                return float(np.mean(vals)) if vals else None
            ag = {"n_cells": len(cs), "acc_B": mean_of(["acc_B"]), "share_retained": mean_of(["share_retained"]),
                  "jaccard_A": mean_of(["jaccard_A"]), "jaccard_shown": mean_of(["jaccard_shown"]),
                  "share_retained_vs_shown_clean": mean_of(["share_retained_vs_shown_clean"]),
                  "auroc_clean_sauc_retention": float(roc_auc_score(kp.numpy(), s0.numpy())) if 0 < kp.float().mean() < 1 else None,
                  "auroc_within_image": mean_of(["auroc_within_image"])}
            for grp in ("B_retained", "B_new", "B_all", "A_all", "A_kept", "A_dropped", "A_clean_kept", "A_clean_dropped"):
                ag[grp] = {m: mean_of([grp, m]) for m in ("sauc", "prec_iou", "part_loc", "part_sauc", "n_slots", "n_part_sauc")}
            agg[f"s{sv}"] = ag
        ref = HERE.parent / "concept_topk_stability" / "cub" / f"{fam}.json"
        ch43 = json.loads(ref.read_text())["per_severity"] if ref.exists() else {}
        for c in per.values():
            c.pop("_s0"); c.pop("_kept")
        out[fam] = {"per_severity": agg, "cells": per, "clean_A": gmean(g0, torch.ones_like(g0["sauc"], dtype=torch.bool)),
                    "ch43_con_jaccard": {f"s{sv}": ch43.get(f"sev{sv}", {}).get("con_jaccard") for sv in SEVS}}
    (HERE / ("direction_b_summary_smoke.json" if a_.smoke else "direction_b_summary.json")).write_text(json.dumps(out, indent=1))
    f3 = lambda x: "–" if x is None else f"{x:.3f}"
    md = ["# E11 direction B: the corrupted top-5 (CUB, sev 3 / 5)", "",
          "B = per condition the top-5 by contribution to the predicted class; retained = also in the clean top-5 (direction A); "
          "new = not. sAUC = object shuffled AUC (E14), pIoU = precision-IoU, loc = per-concept part locality (best part IoU). "
          "AUROC = clean object sAUC of each clean top-5 concept predicting that it is retained (pooled; within-image in brackets). "
          "J = Jaccard(clean A top-5, corrupted B top-5) on the 1,000 images; J 4.3 = Ch 4.3 contribution Jaccard (full test, "
          "clean-correct, true class). Means over the 10 corruptions.", "",
          "| model | sev | acc | retained | J | J 4.3 | sAUC ret / new | A same-cond all / dropped | pIoU ret / new | loc ret / new | AUROC (within) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam, v in out.items():
        for sv, ag in v["per_severity"].items():
            md.append(f"| {NAMES[fam]} | {sv[1:]} | {f3(ag['acc_B'])} | {f3(ag['share_retained'])} | {f3(ag['jaccard_A'])} | "
                      f"{f3(v['ch43_con_jaccard'].get(sv))} | {f3(ag['B_retained']['sauc'])} / {f3(ag['B_new']['sauc'])} | "
                      f"{f3(ag['A_all']['sauc'])} / {f3(ag['A_dropped']['sauc'])} | {f3(ag['B_retained']['prec_iou'])} / {f3(ag['B_new']['prec_iou'])} | "
                      f"{f3(ag['B_retained']['part_loc'])} / {f3(ag['B_new']['part_loc'])} | {f3(ag['auroc_clean_sauc_retention'])} ({f3(ag['auroc_within_image'])}) |")
    md += ["", "Clean grounding of the clean top-5 split by fate (object sAUC, kept / dropped):", ""]
    for fam, v in out.items():
        md.append(f"- {NAMES[fam]}: clean sAUC all {f3(v['clean_A']['sauc'])}; "
                  + "; ".join(f"sev {sv[1:]} kept {f3(ag['A_clean_kept']['sauc'])} / dropped {f3(ag['A_clean_dropped']['sauc'])}"
                              for sv, ag in v["per_severity"].items()))
    (HERE / ("direction_b_summary_smoke.md" if a_.smoke else "direction_b_summary.md")).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
