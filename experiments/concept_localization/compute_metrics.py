#!/usr/bin/env python
"""RQ3 metrics from saved maps (added 2026-10-20). CPU.

Concepts = the image's clean top-5 by contribution (`maps`); activation top-5 (`maps_act`) as appendix.
Every dataset:
  acc; AD / AI / AG (SL-CBM utils_eval.averageDropIncrease): Y = p(y | image), O = p(y | image x class map),
      AD = mean max(Y-O,0)/Y, AI = mean 1[O>Y], AG = mean max(O-Y,0)/(1-Y)
  stability vs clean (same image, same concept): Spearman and top-20 % IoU, class map and concept maps
Object ground truth (CUB bird masks, ImageNet boxes), SL-CBM utils/eval_utils.attribution_iou:
  map -> relu -> / max; soft IoU = sum(a*m)/sum(max(a,m)), Dice = 2 sum(a*m) / (sum(max(a,m)) + sum(a*m)),
  precision-IoU = sum(a*m) / sum(a); for the class map and the mean over the 5 concept maps.
  Baselines: dataset prior map (mean GT mask), centred Gaussian (appendix).
Part ground truth (CUB keypoint-Voronoi segments, gt_cub.py), CFM App. A.1 (after Pham et al.) with
C = the image's 5 concepts; active region = relu(map)/max >= active_threshold:
  locality     per part label: mean over images containing it of max_c IoU(c, l); mean over labels
  consistency  per label: max over concepts c (selected in >= impurity_min_images images with l) of the
               mean IoU(c, l) over those images; mean over labels
  impurity     per concept selected in >= impurity_min_images images: mean over its images of the entropy
               of its active-pixel shares over labels + background; mean over concepts (lower = purer)
  Baseline: the binarized dataset prior map as the single concept of every image.
Appendix: top-20 % of the class map in the object; CUB part pointing gain over the centre (part-mapped
concepts only, v1 keyword mapping in cub_concept_localization/<fam>/concept_parts.json).
Shuffled AUC (E14, added 2026-10-30; Borji et al. 2013 / MIT saliency benchmark, fixations -> mask pixels):
  object  positives = this image's GT mask pixels; negatives = as many pixel locations drawn (seed SAUC_SEED,
          with replacement) from the pooled mask pixels of the OTHER images of the population; per image the
          AUC of the raw map value (bilinear 224, ties = 1/2), then mean. Class map and the 5 concept maps
          (`sauc_obj_class`, `sauc_obj_concept`; `_ci95` = 1.96 sd / sqrt(n) over images). A map equal to
          the prior scores ~0.5 by construction (bars `prior_sauc_*`, `centre_sauc_*`, `uniform_sauc_*`).
  part    (CUB) pairs (image, slot) whose concept carries a part label in the v1 mapping of pointing_appendix
          and whose part region (part_seg) is non-empty: positives = that region, negatives = the same
          part group's pixels in other images; mean over pairs (`sauc_part`, `n_sauc_part_pairs`).
  AUC via a 2^14-bin histogram of the min-max map (exact up to within-bin ties).
  Existing localization.json files get the keys merged with --sauc-only (nothing else changes).
Writes <ds>/<fam>/localization.json {clean, per_severity_mean, cells, baselines}.
D2 (2026-11-09): --anchored-only merges the block `anchored_part_sauc` (clean-anchored per-concept part sAUC,
see add_anchored); no existing key changes.

    python compute_metrics.py --dataset cub --family lfcbm
    python compute_metrics.py --dataset cub --family lfcbm --sauc-only     # E14 keys into the existing json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
import exp_common as C  # noqa: E402
from attribution import localization as L  # noqa: E402

THR, NMIN = C.CFG["active_threshold"], C.CFG["impurity_min_images"]


def pos_norm(u: torch.Tensor) -> torch.Tensor:
    """relu, then / per-map max (SL-CBM normalize)."""
    u = u.clamp_min(0)
    return u / u.flatten(-2).max(-1).values.clamp_min(1e-12)[..., None, None]


def soft_overlap(a: torch.Tensor, m: torch.Tensor) -> dict:
    """a [n,H,W] in [0,1], m [n,H,W] binary -> mean soft IoU / Dice / precision-IoU."""
    m = m.float()
    inter, union, area = (a * m).sum((1, 2)), torch.maximum(a, m).sum((1, 2)), a.sum((1, 2))
    return {"iou": float((inter / union.clamp_min(1e-10)).mean()),
            "dice": float((2 * inter / (union + inter).clamp_min(1e-10)).mean()),
            "prec_iou": float((inter / area.clamp_min(1e-10)).mean())}


def top_area_in(u: torch.Tensor, m: torch.Tensor, q: float = 0.2) -> float:
    flat = u.flatten(1)
    top = flat >= flat.topk(max(1, int(q * flat.shape[1])), dim=1).values[:, -1:]
    return float(((top & m.flatten(1)).sum(1).float() / top.sum(1).float()).mean())


def centre_map(n: int, sigma: float = 56.) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(224.), torch.arange(224.), indexing="ij")
    return torch.exp(-((xx - 112) ** 2 + (yy - 112) ** 2) / (2 * sigma ** 2)).expand(n, 224, 224)


def part_ious(active: torch.Tensor, seg_1h: torch.Tensor) -> torch.Tensor:
    """active [n,224,224] bool, seg_1h [n,6,224,224] bool (0 = bg) -> IoU [n,6] and active-pixel counts [n,6]."""
    inter = (active[:, None] & seg_1h).flatten(2).sum(-1).float()
    union = (active[:, None] | seg_1h).flatten(2).sum(-1).float()
    return inter / union.clamp_min(1), inter


def part_metrics(concepts: torch.Tensor, actives: list[torch.Tensor], seg_1h: torch.Tensor) -> dict:
    """CFM locality / consistency / impurity; actives[j] = active region of slot j [n,224,224]."""
    n, k = concepts.shape
    present = seg_1h[:, 1:].flatten(2).any(-1)                                # [n,5]
    ious, counts = zip(*[part_ious(a, seg_1h) for a in actives])
    iou = torch.stack(ious, 1)[:, :, 1:]                                      # [n,k,5]
    cnt = torch.stack(counts, 1)                                              # [n,k,6]
    loc = [float(iou[present[:, l], :, l].max(1).values.mean()) for l in range(5) if present[:, l].any()]
    cons = []
    for l in range(5):
        best = 0.0
        rows = present[:, l]
        cid = concepts[rows].reshape(-1)
        vals = iou[rows][:, :, l].reshape(-1)
        for c in cid.unique():
            sel = cid == c
            if int(sel.sum()) >= NMIN:
                best = max(best, float(vals[sel].mean()))
        cons.append(best)
    p = cnt / cnt.sum(-1, keepdim=True).clamp_min(1)
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1)                             # [n,k]
    has = cnt.sum(-1) > 0
    imp = [float(ent[(concepts == c) & has].mean()) for c in concepts.unique() if int(((concepts == c) & has).sum()) >= NMIN]
    return {"locality": float(np.mean(loc)), "consistency": float(np.mean(cons)),
            "impurity": float(np.mean(imp)) if imp else None, "n_impurity_concepts": len(imp)}


# ---------------------------------------------------------------------------- shuffled AUC (E14, 2026-10-30)
SAUC_SEED, SAUC_BINS, SAUC_CHUNK = 0, 1 << 14, 100
PART_GROUPS = ["head", "wing", "tail", "leg", "body"]                        # = gt_cub.PART_GROUPS (1..5)


def shuffled_negatives(masks: torch.Tensor, seed: int) -> torch.Tensor:
    """masks [n,H,W] bool -> negative counts [n,H*W] int32: per image, |mask_i| locations drawn with replacement
    from the pooled mask pixels of the other n-1 images (location prob ~ sum_{j!=i} mask_j), fixed seed."""
    m = masks.flatten(1)
    tot = m.sum(0, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    out = torch.zeros(m.shape, dtype=torch.int32)
    for i in range(len(m)):
        p_i = int(m[i].sum())
        if p_i == 0:
            continue
        w = (tot - m[i].double()).numpy()
        if w.sum() <= 0:
            continue
        out[i] = torch.from_numpy(rng.multinomial(p_i, w / w.sum()).astype(np.int32))
    return out


def prepare_sauc(gt: dict) -> dict:
    """Negatives fixed per dataset (shared by every family / condition / bar): object, and per part group (CUB)."""
    ok = gt["obj_mask"].flatten(1).any(1)
    neg = {"ok": ok, "obj": shuffled_negatives(gt["obj_mask"][ok], SAUC_SEED)}
    if "part_seg" in gt:
        seg = gt["part_seg"][ok]
        neg["part"] = [shuffled_negatives(seg == g, SAUC_SEED + g) for g in range(1, 6)]
    return neg


def hist_auc(u: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """u [r,P] map values, pos / neg [r,P] location weights -> AUC [r] (P(pos > neg) + 1/2 P(tie)).
    u is min-max normalized per row, then binned into SAUC_BINS levels."""
    r = u.shape[0]
    u = u.float()
    mn, mx = u.min(1, keepdim=True).values, u.max(1, keepdim=True).values
    u = torch.nan_to_num((u - mn) / (mx - mn).clamp_min(1e-12))
    b = (u * (SAUC_BINS - 1)).round().long() + torch.arange(r)[:, None] * SAUC_BINS
    hp = torch.bincount(b.flatten(), weights=pos.flatten().double(), minlength=r * SAUC_BINS).view(r, -1)
    hn = torch.bincount(b.flatten(), weights=neg.flatten().double(), minlength=r * SAUC_BINS).view(r, -1)
    below = hn.cumsum(1) - hn
    return (hp * (below + 0.5 * hn)).sum(1) / (hp.sum(1) * hn.sum(1)).clamp_min(1e-12)


def up224(m: torch.Tensor) -> torch.Tensor:
    """[..., g, g] -> [..., 224*224] bilinear (raw values; ranking only)."""
    sh = m.shape
    u = torch.nn.functional.interpolate(m.reshape(-1, 1, *sh[-2:]).float(), size=(224, 224), mode="bilinear",
                                        align_corners=False)
    return u.reshape(*sh[:-2], 224 * 224)


def obj_sauc_per_image(maps: torch.Tensor, gt: dict, neg: dict) -> torch.Tensor:
    """maps [n_all,(k,)g,g] (population order) -> per-image object sAUC [n_ok(,k)]."""
    ok = neg["ok"]
    mask = gt["obj_mask"][ok].flatten(1)
    m = maps[ok]
    res = []
    for s in range(0, len(m), SAUC_CHUNK):
        u = up224(m[s:s + SAUC_CHUNK])
        if u.dim() == 3:
            kk = u.shape[1]
            a = hist_auc(u.reshape(-1, u.shape[-1]), mask[s:s + SAUC_CHUNK].repeat_interleave(kk, 0),
                         neg["obj"][s:s + SAUC_CHUNK].repeat_interleave(kk, 0)).view(-1, kk)
        else:
            a = hist_auc(u, mask[s:s + SAUC_CHUNK], neg["obj"][s:s + SAUC_CHUNK])
        res.append(a)
    return torch.cat(res)


def part_labels(fam: str) -> dict | None:
    """v1 concept -> part-group mapping (the pairs of pointing_appendix); None if the family has none."""
    p = REPO / "experiments" / "cub_concept_localization" / fam / "concept_parts.json"
    if not p.exists():
        return None
    lab = json.loads(p.read_text())["concepts"]
    return {int(k.split("_", 1)[1]): PART_GROUPS.index(v["label"]) + 1 for k, v in lab.items() if v["label"] in PART_GROUPS}


def part_sauc_pairs(maps: torch.Tensor, concepts: torch.Tensor, gt: dict, neg: dict, lab: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (sAUC [n_pairs], ok-row index [n_pairs], slot [n_pairs]) for part-labelled concepts with a non-empty part region."""
    ok = neg["ok"]
    seg, m, cs = gt["part_seg"][ok].flatten(1), maps[ok], concepts[ok]
    rows, slots, grp = [], [], []
    for i in range(len(cs)):
        for j in range(cs.shape[1]):
            g = lab.get(int(cs[i, j]))
            if g is not None and bool((seg[i] == g).any()):
                rows.append(i); slots.append(j); grp.append(g)
    if not rows:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
    rows_t, slots_t, grp_t = torch.tensor(rows), torch.tensor(slots), torch.tensor(grp)
    res = []
    for s in range(0, len(rows), 500):
        r_, j_, g_ = rows_t[s:s + 500], slots_t[s:s + 500], grp_t[s:s + 500]
        u = up224(m[r_, j_])
        pos = seg[r_] == g_[:, None]
        ng = torch.stack([neg["part"][int(g) - 1][int(i)] for i, g in zip(r_, g_)])
        res.append(hist_auc(u, pos, ng))
    return torch.cat(res), rows_t, slots_t


def ci95(x: torch.Tensor) -> float:
    return float(1.96 * x.double().std() / max(len(x), 1) ** 0.5)


def sauc_metrics(d: dict, gt: dict, neg: dict, fam: str) -> dict:
    cl = obj_sauc_per_image(d["class_map"], gt, neg)
    co = obj_sauc_per_image(d["maps"], gt, neg).mean(1)
    out = {"sauc_obj_class": float(cl.mean()), "sauc_obj_class_ci95": ci95(cl),
           "sauc_obj_concept": float(co.mean()), "sauc_obj_concept_ci95": ci95(co)}
    lab = part_labels(fam) if "part_seg" in gt else None
    if lab is not None:
        a = part_sauc_pairs(d["maps"], d["concepts"], gt, neg, lab)[0]
        out.update({"sauc_part": float(a.mean()) if len(a) else None,
                    "sauc_part_ci95": ci95(a) if len(a) > 1 else None, "n_sauc_part_pairs": int(len(a))})
    return out


def sauc_baselines(gt: dict, neg: dict) -> dict:
    """Image-free bars through the same sAUC: prior, centre sigma 56, uniform (object); for parts, over every
    (image, present part group): the object prior, the per-group part prior, centre and uniform."""
    full = len(neg["ok"])
    bars = {"prior": gt["prior"].expand(full, 224, 224), "centre": centre_map(full), "uniform": torch.ones(full, 224, 224)}
    out = {}
    for nm, mp in bars.items():
        a = obj_sauc_per_image(mp, gt, neg)
        out[f"{nm}_sauc_obj"] = float(a.mean())
        out[f"{nm}_sauc_obj_ci95"] = ci95(a)
    if "part_seg" in gt:
        seg = gt["part_seg"][neg["ok"]].flatten(1)
        cen, pri = up224(centre_map(1))[0], gt["prior"].flatten()
        acc = {k: [] for k in ("prior", "part_prior", "centre", "uniform")}
        for g in range(1, 6):
            pos = seg == g
            rows = pos.any(1)
            if not rows.any():
                continue
            pp, ng = pos[rows], neg["part"][g - 1][rows]
            gprior = pos.float().mean(0)
            for nm, v in (("prior", pri), ("part_prior", gprior), ("centre", cen), ("uniform", torch.ones_like(pri))):
                acc[nm].append(hist_auc(v.expand(len(pp), -1), pp, ng))
        for nm, v in acc.items():
            a = torch.cat(v)
            out[f"{nm}_sauc_part"] = float(a.mean())
            out["n_sauc_part_pairs_bars"] = int(len(a))
    return out


def condition_metrics(d: dict, clean: dict | None, gt: dict | None, ds: str, fam: str, ref: dict | None = None) -> dict:
    n, k = d["concepts"].shape
    Y, O = d["prob_y"].double(), d["prob_y_masked"].double()
    out = {"acc": float((d["pred"] == d["y"]).float().mean()), "n": n,
           "AD": float((torch.clamp(Y - O, min=0) / Y.clamp_min(1e-12)).mean()),
           "AI": float((O > Y).float().mean()),
           "AG": float((torch.clamp(O - Y, min=0) / (1 - Y).clamp_min(1e-12)).mean())}
    if clean is not None:
        for key, nm in (("class_map", "class"), ("maps", "concept"), ("maps_act", "concept_act")):
            if key not in d or key not in clean:          # E12: LeGrad PartImageNet runs store no maps_act
                continue
            a, b = clean[key].float(), d[key].float()
            a, b = a.reshape(-1, a.shape[-2] * a.shape[-1]), b.reshape(-1, b.shape[-2] * b.shape[-1])
            out[f"{nm}_rho_vs_clean"] = float(L.spearman(a, b).mean())
            out[f"{nm}_top20_iou_vs_clean"] = float(L.top_iou(a, b).mean())
    if ref is not None:   # R2-5 (2026-10-25): class map vs another set's clean class map (e.g. adapted vs stock)
        a, b = ref["class_map"].float().flatten(1), d["class_map"].float().flatten(1)
        out["class_rho_vs_ref"] = float(L.spearman(a, b).mean())
        out["class_top20_iou_vs_ref"] = float(L.top_iou(a, b).mean())
    if gt is None:
        return out
    ok = gt["obj_mask"].flatten(1).any(1)
    mask = gt["obj_mask"][ok]
    cm = pos_norm(L.upsample(d["class_map"].float()[ok]))
    out.update({f"class_{m}": v for m, v in soft_overlap(cm, mask).items()})
    out["class_top20_in_obj"] = top_area_in(cm, mask)
    con = [soft_overlap(pos_norm(L.upsample(d["maps"][ok][:, j].float())), mask) for j in range(k)]
    out.update({f"concept_{m}": float(np.mean([c[m] for c in con])) for m in con[0]})
    if "_sauc_neg" in gt:
        out.update(sauc_metrics(d, gt, gt["_sauc_neg"], fam))
    if "part_seg" in gt:
        seg = gt["part_seg"][ok].long()
        seg_1h = torch.stack([seg == l for l in range(6)], 1)
        for key, nm in (("maps", ""), ("maps_act", "act_")):
            cs = d["concepts" if key == "maps" else "concepts_act"][ok]
            act = [pos_norm(L.upsample(d[key][ok][:, j].float())) >= THR for j in range(k)]
            out.update({f"{nm}{m}": v for m, v in part_metrics(cs, act, seg_1h).items()})
        out.update(pointing_appendix(d, gt, ds, fam, ok))
    return out


def pointing_appendix(d, gt, ds, fam, ok) -> dict:
    """v1 pointing gain over the centre for the part-mapped concepts among the 5 (CUB only)."""
    p = REPO / "experiments" / "cub_concept_localization" / fam / "concept_parts.json"
    if ds != "cub" or not p.exists():
        return {}
    from datasets.cub_parts import group_part_indices
    sys.path.insert(0, str(HERE.parent / "cub_concept_localization"))
    from examples import PART_GROUP
    lab = json.loads(p.read_text())["concepts"]
    kp, vis = gt["keypoints"][ok], gt["visible"][ok]
    b = gt["bbox"][ok]
    radius = (0.1 * ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).sqrt()).clamp_min(15.0)   # = v1
    cen = centre_map(int(ok.sum()))
    hits, hits_c = [], []
    for j in range(d["concepts"].shape[1]):
        u = L.upsample(d["maps"][ok][:, j].float())
        for g in {v["label"] for v in lab.values()} - {"object", "none"}:
            rows = torch.tensor([i for i, c in enumerate(d["concepts"][ok][:, j]) if lab[f"concept_{int(c)}"]["label"] == g], dtype=torch.long)
            if not len(rows):
                continue
            pidx = torch.tensor(group_part_indices(g, PART_GROUP))
            pts, vv = kp[rows][:, pidx], vis[rows][:, pidx]
            h, hc = L.pointing(u[rows], pts, vv, radius[rows]), L.pointing(cen[rows], pts, vv, radius[rows])
            hits.append(h[~torch.isnan(h)]); hits_c.append(hc[~torch.isnan(hc)])
    if not hits:
        return {}
    h, hc = torch.cat(hits), torch.cat(hits_c)
    return {"pointing": float(h.mean()), "pointing_centre": float(hc.mean()), "pointing_gain": float(h.mean() - hc.mean()),
            "n_pointing_pairs": int(len(h))}


def baselines(gt: dict, extended: bool = False) -> dict:
    """Prior map and centred Gaussian (sigma 56 px) through the same object / part metrics.
    extended (R2-9, 2026-10-25): + centre sigma 40 / 80 px and a uniform map (soft IoU = object fraction)."""
    ok = gt["obj_mask"].flatten(1).any(1)
    mask, n = gt["obj_mask"][ok], int(ok.sum())
    out = sauc_baselines(gt, gt["_sauc_neg"]) if "_sauc_neg" in gt else {}
    maps = [("prior", gt["prior"].expand(n, 224, 224)), ("centre", centre_map(n))]
    if extended:
        maps += [("centre40", centre_map(n, 40.)), ("centre80", centre_map(n, 80.)), ("uniform", torch.ones(n, 224, 224))]
    for nm, mp in maps:
        a = pos_norm(mp.clone())
        out.update({f"{nm}_{m}": v for m, v in soft_overlap(a, mask).items()})
        out[f"{nm}_top20_in_obj"] = top_area_in(a, mask)
        if "part_seg" in gt:
            seg = gt["part_seg"][ok].long()
            seg_1h = torch.stack([seg == l for l in range(6)], 1)
            pm = part_metrics(torch.zeros(n, 1, dtype=torch.long), [a >= THR], seg_1h)
            out.update({f"{nm}_{m}": v for m, v in pm.items() if m != "n_impurity_concepts"})
    return out


# ---------------------------------------------------------------------------- E12 PartImageNet (2026-11-08)
PIN_CHUNK = 250


def _slug(name: str) -> str:
    return name.replace(" ", "_")


def pin_part_ious(maps: torch.Tensor, seg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """maps [n,k,g,g] (or [n,k,224,224] bars), seg [n,224,224] local labels 0..5 -> IoU [n,k,5] of the active
    region (pos_norm(upsample) >= THR, as the CUB part metrics) with local parts 1..5, and part presence [n,5]."""
    ious, pres = [], []
    for s in range(0, len(seg), PIN_CHUNK):
        m, sg = maps[s:s + PIN_CHUNK].float(), seg[s:s + PIN_CHUNK].long()
        u = L.upsample(m) if m.shape[-1] != 224 else m
        act = pos_norm(u) >= THR                                                   # [c,k,224,224]
        oh = torch.stack([sg == l for l in range(1, 6)], 1)                         # [c,5,224,224]
        inter = (act[:, :, None] & oh[:, None]).flatten(3).sum(-1).float()
        union = (act[:, :, None] | oh[:, None]).flatten(3).sum(-1).float()
        ious.append(inter / union.clamp_min(1)); pres.append(oh.flatten(2).any(-1))
    return torch.cat(ious), torch.cat(pres)


def pin_locality(iou: torch.Tensor, present: torch.Tensor, gt: dict, rows: torch.Tensor) -> dict:
    """Locality with a variable part set per image: per global part label (supercategory, local l), mean over the
    images containing it of max over the cited concepts of IoU; `locality` = mean over the part labels present
    (all supercategories pooled), `locality_sc_<sc>` = mean over that supercategory's parts, plus per part."""
    best = iou.max(1).values                                                       # [n,5]
    gpart = gt["part_global"][rows][:, 1:]                                         # [n,5] global part id
    import partimagenet as PI
    per_part, out = {}, {}
    gid_name = {c["id"]: (c["supercategory"], c["name"]) for c in PI.part_categories()}
    for pid in gpart[present].unique().tolist():
        sel = present & (gpart == pid)
        per_part[pid] = float(best[sel].mean())
        out[f"locality_part_{_slug(gid_name[pid][1])}"] = per_part[pid]
        out[f"n_part_{_slug(gid_name[pid][1])}"] = int(sel.sum())
    out["locality"] = float(np.mean(list(per_part.values())))
    out["n_part_labels"] = len(per_part)
    out["n_part_pairs"] = int(present.sum())
    for scn in gt["supercategories"]:
        v = [per_part[p] for p, (s_, _) in gid_name.items() if s_ == scn and p in per_part]
        if v:
            out[f"locality_sc_{scn}"] = float(np.mean(v))
    return out


def pin_floors(gt: dict, rows: torch.Tensor, present: torch.Tensor) -> dict:
    """Locality bars through pin_part_ious / pin_locality. `prior_locality` = THE floor m_0: the binarized part prior
    of the image's supercategory (sum of its per-part mean masks = mean part-covered area of that supercategory) as
    the single concept of every image (CUB recipe: binarized prior as one concept). Appendix bars: the global object
    prior (CUB recipe verbatim), the centred Gaussian, and the per-part priors as P concepts (knows the part set)."""
    sc = gt["supercategory"][rows]
    seg = gt["part_seg"][rows]
    names = gt["supercategories"]
    sc_prior = torch.stack([gt["part_prior"][names[j]].sum(0) if names[j] in gt["part_prior"] else torch.zeros(224, 224)
                            for j in range(len(names))])                          # [S,224,224]
    out = {}
    bars = {"prior": lambda r: sc_prior[sc[r]][:, None],
            "objprior": lambda r: gt["prior"].expand(len(r), 1, 224, 224),
            "centre": lambda r: centre_map(len(r))[:, None]}
    for nm, fn in bars.items():
        iou = torch.cat([pin_part_ious(fn(torch.arange(s, min(s + PIN_CHUNK, len(seg)))),
                                       seg[s:s + PIN_CHUNK])[0] for s in range(0, len(seg), PIN_CHUNK)])
        for k_, v in pin_locality(iou, present, gt, rows).items():
            if k_ == "locality" or k_.startswith("locality_sc_"):
                out[f"{nm}_{k_}"] = v
    pp_sc = torch.zeros(len(names), 5, 224, 224)                                   # per-part priors, zero-padded to 5
    for j, scn in enumerate(names):
        if scn in gt["part_prior"]:
            pp_sc[j, :len(gt["part_prior"][scn])] = gt["part_prior"][scn]
    iou = torch.cat([pin_part_ious(pp_sc[sc[s:s + PIN_CHUNK]], seg[s:s + PIN_CHUNK])[0] for s in range(0, len(seg), PIN_CHUNK)])
    for k_, v in pin_locality(iou, present, gt, rows).items():
        if k_ == "locality" or k_.startswith("locality_sc_"):
            out[f"partprior_{k_}"] = v
    return out


def pin_main(fam: str) -> None:
    """compute_metrics.py --dataset partimagenet --family <fam>: object metrics of the generic path (soft IoU,
    object sAUC, AD / AI / AG, acc for the record, stability) + variable-part locality; floor in baselines."""
    import partimagenet as PI
    ds = "partimagenet"
    smoke = int(__import__("os").environ.get("RQ2_SMOKE_N", 0))
    root = C.out_dir(ds, fam)
    gt = torch.load(HERE / ds / ("gt_smoke.pt" if smoke else "gt.pt"))
    gt_obj = {"ids": gt["ids"], "obj_mask": gt["obj_mask"], "prior": gt["prior"]}
    gt_obj["_sauc_neg"] = prepare_sauc(gt_obj)
    ok = gt_obj["_sauc_neg"]["ok"]
    rows = ok.nonzero().flatten()
    clean = torch.load(root / "clean.pt")
    assert list(gt["ids"]) == list(clean["ids"])
    _, present = pin_part_ious(torch.zeros(len(rows), 1, 14, 14), gt["part_seg"][rows])

    def one(d: dict, cl: dict | None) -> dict:
        r = condition_metrics(d, cl, gt_obj, ds, fam)
        for key, pre in (("maps", ""), ("maps_act", "act_")):
            if key in d:
                iou, _ = pin_part_ious(d[key][rows], gt["part_seg"][rows])
                loc = pin_locality(iou, present, gt, rows)
                r.update({f"{pre}{k_}": v for k_, v in loc.items() if not (pre and k_.startswith(("n_",)))})
        return r

    res = {"clean": one(clean, None)}
    print(f"[metrics] clean acc={res['clean']['acc']:.3f} loc={res['clean']['locality']:.3f} "
          f"sauc={res['clean']['sauc_obj_class']:.3f}", flush=True)
    for p in sorted(root.glob("*_s[0-9].pt")):
        d = torch.load(p)
        assert list(d["ids"]) == list(clean["ids"]) and torch.equal(d["concepts"], clean["concepts"])
        res[p.stem] = one(d, clean)
        print(f"[metrics] {p.stem} acc={res[p.stem]['acc']:.3f} loc={res[p.stem]['locality']:.3f} "
              f"sauc={res[p.stem]['sauc_obj_class']:.3f} AD={res[p.stem]['AD']:.3f}", flush=True)
    by_sev: dict = {}
    for key, v in res.items():
        if key != "clean":
            by_sev.setdefault(key.rsplit("_s", 1)[1], []).append(v)
    sev_mean = {s: {m: float(np.mean([x[m] for x in vs if x.get(m) is not None])) for m in vs[0]
                    if all(m in x for x in vs)} for s, vs in sorted(by_sev.items())}
    n_cells = {s: len(vs) for s, vs in by_sev.items()}
    base = baselines(gt_obj)
    base.update(pin_floors(gt, rows, present))
    M = C.meta(ds)
    meta = {"use": PI.USE_NOTE, "population": C.ds_cfg(ds)["population"], "n_population": len(gt["ids"]),
            "n_scored_obj": int(ok.sum()), "dropped_images": M.get("dropped"), "min_part_px": gt["min_part_px"],
            "dropped_parts": gt["dropped_parts"], "foreign_part_px": gt["foreign_part_px"],
            "cells_per_severity": n_cells, "maps_act": "maps_act" in clean, "smoke_n": smoke,
            "locality_floor": "baselines.prior_locality = binarized per-supercategory part prior as the single concept",
            "sauc": f"E14 seed {SAUC_SEED}, {SAUC_BINS} bins, object positives = obj_mask (whole PNG != 158)",
            "frame": "Resize256 + CenterCrop224; masks NEAREST", "model_dir": clean["model_dir"]}
    out = root.parent / ("localization_smoke.json" if smoke else "localization.json")
    out.write_text(json.dumps({"dataset": ds, "family": fam, "protocol": "v2 2026-10-20 + E12 2026-11-08", "meta": meta,
                               "clean": res["clean"], "per_severity_mean": sev_mean, "baselines": base, "cells": res}, indent=1))
    print(f"[metrics] wrote {out}; floor prior_locality={base['prior_locality']:.3f}", flush=True)


# ---------------------------------------------------------------------------- D2 clean-anchored part sAUC (2026-11-09)
# Pairs = every (image, direction-A slot) of the scored
# images (non-empty object mask) whose image has >= 1 part region. Anchor part l* = argmax over the image's parts of
# IoU(clean active region, part) (active = pos_norm(upsample) >= THR, as part_ious); if no part overlaps the clean
# active region, l* = the part with the largest mean (bilinear 224) clean map value. l* fixed across conditions.
# Score per pair and condition = sAUC of the raw map (up224) with positives = l* in this image, negatives = the fixed
# shuffled negatives of l*'s part group (CUB: prepare_sauc neg["part"], seed SAUC_SEED + g; PartImageNet: per global
# part id over the images containing it, seed SAUC_SEED + id). Floor 0.5 by construction. Written as the block
# `anchored_part_sauc` of <ds>/<fam>/localization.json (no existing key changes): clean / cells / per_severity_mean
# with mean over pairs, ci95, mean of per-image means, n_pairs. The clean value is selected on the clean map
# (optimistic for clean, unbiased for the corrupted-vs-clean comparison).
ANCH_CHUNK = 400


def anchored_setup(ds: str, clean: dict, gt_name: str = "gt.pt") -> dict:
    """-> {rows [P] (population index), slots [P], part [P] (CUB group 1..5 / PIN global id), local [P] (label in
    part_seg), neg: callable(rows_chunk, part_chunk) -> dense negatives, seg}. gt_name: PartImageNet smoke = gt_smoke.pt."""
    if ds == "partimagenet":
        gt = torch.load(HERE / ds / gt_name)
        ok = gt["obj_mask"].flatten(1).any(1)
        seg = gt["part_seg"].long()
        glob = gt["part_global"].long()                                           # [n,6] local -> global id
    else:
        gt = load_gt_sauc(ds)
        ok = gt["_sauc_neg"]["ok"]
        seg = gt["part_seg"].long()
        glob = None
    n, k = clean["concepts"].shape
    assert n == len(seg)
    pres = torch.stack([(seg == l).flatten(1).any(1) for l in range(1, 6)], 1) & ok[:, None]   # [n,5] local labels
    rows, slots, local, fb = [], [], [], []
    for s in range(0, n, 250):
        r = torch.arange(s, min(s + 250, n))
        u = L.upsample(clean["maps"][r].float())                                  # [c,k,224,224]
        act = pos_norm(u) >= THR
        oh = torch.stack([seg[r] == l for l in range(1, 6)], 1)                    # [c,5,224,224]
        inter = (act[:, :, None] & oh[:, None]).flatten(3).sum(-1).float()
        union = (act[:, :, None] | oh[:, None]).flatten(3).sum(-1).float()
        iou = inter / union.clamp_min(1)                                           # [c,k,5]
        area = oh.flatten(2).sum(-1).float()                                       # [c,5]
        mval = torch.einsum("ckp,cqp->ckq", u.flatten(2), oh.flatten(2).float()) / area[:, None].clamp_min(1)
        p = pres[r][:, None].expand(-1, k, -1)
        iou = iou.masked_fill(~p, -1.0)
        mval = mval.masked_fill(~p, -float("inf"))
        hit = iou.max(-1).values > 0
        best = torch.where(hit, iou.argmax(-1), mval.argmax(-1)) + 1                # local label 1..5
        for i in range(len(r)):
            if not pres[r[i]].any():
                continue
            for j in range(k):
                rows.append(int(r[i])); slots.append(j); local.append(int(best[i, j])); fb.append(not bool(hit[i, j]))
    rows_t, slots_t, local_t = torch.tensor(rows), torch.tensor(slots), torch.tensor(local)
    if ds == "partimagenet":
        part_t = glob[rows_t, local_t]
        neg_rows: dict = {}
        for pid in part_t.unique().tolist():                                      # images containing global part pid
            has = ok & (glob[:, 1:] == pid).any(1)
            idx = has.nonzero().flatten()
            mk = torch.stack([seg[i] == int((glob[i] == pid).nonzero()[0]) for i in idx.tolist()])
            dense = shuffled_negatives(mk, SAUC_SEED + int(pid))
            neg_rows[pid] = {int(i): dense[t].to_sparse() for t, i in enumerate(idx.tolist())}

        def neg(rr, pp):
            return torch.stack([neg_rows[int(p)][int(r)].to_dense() for r, p in zip(rr, pp)])
    else:
        part_t = local_t                                                          # CUB: local label = group 1..5
        okrow = torch.full((n,), -1, dtype=torch.long)
        okrow[ok] = torch.arange(int(ok.sum()))
        negp = gt["_sauc_neg"]["part"]

        def neg(rr, pp):
            return torch.stack([negp[int(p) - 1][int(okrow[r])] for r, p in zip(rr, pp)])
    return {"rows": rows_t, "slots": slots_t, "part": part_t, "local": local_t, "neg": neg, "seg": seg,
            "n_fallback": int(sum(fb))}


def anchored_scores(d: dict, A: dict) -> torch.Tensor:
    out = []
    for s in range(0, len(A["rows"]), ANCH_CHUNK):
        r, j, l, p = (A[x][s:s + ANCH_CHUNK] for x in ("rows", "slots", "local", "part"))
        u = up224(d["maps"][r, j])
        pos = A["seg"][r].flatten(1) == l[:, None]
        out.append(hist_auc(u, pos, A["neg"](r, p)))
    return torch.cat(out)


def anchored_summary(a: torch.Tensor, rows: torch.Tensor) -> dict:
    per_img = torch.zeros(int(rows.max()) + 1, dtype=torch.float64).index_add_(0, rows, a.double())
    cnt = torch.zeros_like(per_img).index_add_(0, rows, torch.ones_like(a, dtype=torch.float64))
    pim = per_img[cnt > 0] / cnt[cnt > 0]
    return {"sauc_part_anchored": float(a.mean()), "sauc_part_anchored_ci95": ci95(a),
            "sauc_part_anchored_img_mean": float(pim.mean()), "n_pairs": int(len(a)), "n_images": int(len(pim))}


def add_anchored(ds: str, fam: str, force: bool = False) -> bool:
    """D2: merge the block `anchored_part_sauc` into <ds>/<fam>/localization.json (skip if present unless force).
    RQ2_SMOKE_N=<n> (PartImageNet only, 2026-11-09): maps_smoke/, gt_smoke.pt, localization_smoke.json (as pin_main)."""
    smoke = int(__import__("os").environ.get("RQ2_SMOKE_N", 0))
    assert not smoke or ds == "partimagenet", "anchored smoke inputs exist for partimagenet only"
    root = HERE / ds / fam
    mdir = root / ("maps_smoke" if smoke else "maps")
    jp = root / ("localization_smoke.json" if smoke else "localization.json")
    if not jp.exists() or not (mdir / "clean.pt").exists():
        print(f"[anchored] skip {ds}/{fam}: no {jp.name} or {mdir.name}/clean.pt", flush=True)
        return False
    res = json.loads(jp.read_text())
    if "anchored_part_sauc" in res and not force:
        print(f"[anchored] skip {ds}/{fam} (exists)", flush=True)
        return False
    clean = torch.load(mdir / "clean.pt")
    A = anchored_setup(ds, clean, "gt_smoke.pt" if smoke else "gt.pt")
    blk = {"protocol": "D2 2026-11-09: clean-anchored part l* per (image, slot), positives l* in the image, "
                       f"negatives = same part group in other images (seed {SAUC_SEED}, {SAUC_BINS} bins); floor 0.5; "
                       "clean value selected on the clean map (optimistic for clean, unbiased for corrupted vs clean)",
           "n_pairs": int(len(A["rows"])),
           "n_fallback_anchor": A["n_fallback"], "anchor_part_counts": {str(int(g)): int(c) for g, c in
                                                                      zip(*A["part"].unique(return_counts=True))},
           "clean": anchored_summary(anchored_scores(clean, A), A["rows"]), "cells": {}}
    for p in sorted(mdir.glob("*_s[0-9].pt")):
        d = torch.load(str(p), mmap=True)
        assert list(d["ids"]) == list(clean["ids"]) and torch.equal(d["concepts"], clean["concepts"])
        blk["cells"][p.stem] = anchored_summary(anchored_scores(d, A), A["rows"])
        print(f"[anchored] {ds}/{fam} {p.stem} {blk['cells'][p.stem]['sauc_part_anchored']:.3f}", flush=True)
    by_sev: dict = {}
    for key, v in blk["cells"].items():
        by_sev.setdefault(key.rsplit("_s", 1)[1], []).append(v)
    blk["per_severity_mean"] = {s: {m: float(np.mean([x[m] for x in vs])) for m in vs[0]} for s, vs in sorted(by_sev.items())}
    blk["cells_per_severity"] = {s: len(vs) for s, vs in by_sev.items()}
    res = json.loads(jp.read_text())                                               # re-read: merge, nothing else changes
    res["anchored_part_sauc"] = blk
    jp.write_text(json.dumps(res, indent=1))
    c = blk["clean"]
    print(f"[anchored] wrote {jp}: clean {c['sauc_part_anchored']:.3f} pairs {c['n_pairs']}", flush=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--ref-set", default=None, help="map set whose clean class map every condition is compared to")
    ap.add_argument("--sauc-only", action="store_true", help="E14: merge the sAUC keys into the existing localization.json")
    ap.add_argument("--force", action="store_true", help="--sauc-only / --anchored-only: recompute even if the keys exist")
    ap.add_argument("--anchored-only", action="store_true", help="D2 (2026-11-09): merge the anchored_part_sauc block")
    a = ap.parse_args()
    if a.anchored_only:
        add_anchored(a.dataset, a.family, force=a.force)
        return
    if a.dataset == "partimagenet":
        pin_main(a.family)
        return
    if a.sauc_only:
        add_sauc(a.dataset, a.family, force=a.force)
        return
    root = HERE / a.dataset / a.family
    gt_p = HERE / a.dataset / "gt.pt"
    gt = torch.load(gt_p) if gt_p.exists() else None
    if gt is not None:
        gt["_sauc_neg"] = prepare_sauc(gt)
    clean = torch.load(root / "maps" / "clean.pt")
    ref = torch.load(HERE / a.dataset / a.ref_set / "maps" / "clean.pt") if a.ref_set else None
    if ref is not None:
        assert list(ref["ids"]) == list(clean["ids"])
    if gt is not None:
        assert list(gt["ids"]) == list(clean["ids"])
    res = {"clean": condition_metrics(clean, None, gt, a.dataset, a.family, ref)}
    for p in sorted((root / "maps").glob("*_s[0-9].pt")):
        d = torch.load(p)
        assert list(d["ids"]) == list(clean["ids"]) and torch.equal(d["concepts"], clean["concepts"])
        res[p.stem] = condition_metrics(d, clean, gt, a.dataset, a.family, ref)
        print(f"[metrics] {p.stem} acc={res[p.stem]['acc']:.3f} rho={res[p.stem]['class_rho_vs_clean']:.3f}", flush=True)
    by_sev: dict = {}
    for key, v in res.items():
        if key != "clean":
            by_sev.setdefault(key.rsplit("_s", 1)[1], []).append(v)
    sev_mean = {s: {m: float(np.mean([x[m] for x in vs if x.get(m) is not None])) for m in vs[0]} for s, vs in sorted(by_sev.items())}
    (root / "localization.json").write_text(json.dumps({
        "dataset": a.dataset, "family": a.family, "protocol": "v2 2026-10-20", "clean": res["clean"],
        "per_severity_mean": sev_mean, "baselines": baselines(gt) if gt is not None else {}, "cells": res}, indent=1))
    print(json.dumps({"clean": res["clean"], "per_severity_mean": sev_mean}, indent=1))


_NEG_CACHE: dict = {}


def load_gt_sauc(ds: str) -> dict | None:
    """gt.pt with the fixed shuffled negatives attached (cached per dataset within a process)."""
    if ds not in _NEG_CACHE:
        p = HERE / ds / "gt.pt"
        gt = torch.load(p) if p.exists() else None
        if gt is not None:
            gt.setdefault("prior", gt["obj_mask"].float().mean(0))
            gt["_sauc_neg"] = prepare_sauc(gt)
        _NEG_CACHE[ds] = gt
    return _NEG_CACHE[ds]


def add_sauc(ds: str, fam: str, force: bool = False) -> bool:
    """E14: add sAUC keys to every cell of <ds>/<fam>/localization.json (+ per_severity_mean, + bars); nothing
    else changes. Skips if the clean cell already has them. -> True if written."""
    root = HERE / ds / fam
    jp = root / "localization.json"
    gt = load_gt_sauc(ds)
    if gt is None or not jp.exists():
        return False
    res = json.loads(jp.read_text())
    if "sauc_obj_class" in res["clean"] and not force:
        print(f"[sauc] skip {ds}/{fam} (exists)", flush=True)
        return False
    neg = gt["_sauc_neg"]
    new = {}
    for cell in res["cells"]:
        p = root / "maps" / f"{cell}.pt"
        if not p.exists():
            continue
        d = torch.load(p)
        assert list(d["ids"]) == list(gt["ids"])
        new[cell] = sauc_metrics(d, gt, neg, fam)
        res["cells"][cell].update(new[cell])
    res["clean"].update(new.get("clean", {}))
    by_sev: dict = {}
    for key, v in new.items():
        if key != "clean":
            by_sev.setdefault(key.rsplit("_s", 1)[1], []).append(v)
    for sv, vs in by_sev.items():
        res["per_severity_mean"].setdefault(sv, {}).update(
            {m: float(np.mean([x[m] for x in vs if x.get(m) is not None])) for m in vs[0]
             if any(x.get(m) is not None for x in vs)})
    res["baselines"].update(sauc_baselines(gt, neg))
    res["sauc_protocol"] = f"E14 2026-10-30 seed {SAUC_SEED}, {SAUC_BINS} bins"
    jp.write_text(json.dumps(res, indent=1))
    c = new.get("clean", {})
    print(f"[sauc] {ds}/{fam} clean class={c.get('sauc_obj_class')} concept={c.get('sauc_obj_concept')} part={c.get('sauc_part')}", flush=True)
    return True


if __name__ == "__main__":
    main()
