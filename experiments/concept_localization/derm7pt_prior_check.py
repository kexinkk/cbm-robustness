"""Derm7pt side of the prior-map sAUC check (Ch 6 Floors paragraph, 2026-11-24), run on the rented GPU instance.

1. Test images: meta/test_indexes.csv -> meta.csv rows, dermoscopic modality, Resize(256)+CenterCrop(224)
   (derm7pt/data.py build_manifests + clean_image, sorted by image_id as generate_cell does), 395 images.
2. SAM2.1 hiera-large pseudo-lesion masks with the two prompts of skin_lesion_grounding/sam2_masks.py
   (centre point, central 60 % box, multimask, best predicted IoU of the six), seed 0, bf16 autocast.
3. Kept masks: coverage in [0.02, 0.90] (write_gt.py rule, 310 of 395 on the cluster run).
4. Prior map = mean kept mask; shuffled negatives and hist_auc verbatim from compute_metrics.py; report the
   image mean, the pixel-weighted mean, Spearman of per-image AUC with mask area, area terciles.
Usage: python derm7pt_prior_check.py <release_v0 dir> <sam2 ckpt> <out.json>
"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prior_sauc_check import shuffled_negatives, hist_auc, resize256_center224, spearman, SAUC_SEED  # noqa: E402


def test_rows(root: Path):
    rows = list(csv.DictReader(open(root / "meta" / "meta.csv")))
    idx = [int(l.split(",")[-1]) for l in open(root / "meta" / "test_indexes.csv").read().split()[1:]]
    out = [(f"case{int(rows[i]['case_num']):04d}", rows[i]["derm"]) for i in idx]
    return sorted(out)


def main(root, ckpt, out):
    root = Path(root)
    rows = test_rows(root)
    n = len(rows)
    px = np.zeros((n, 224, 224, 3), np.uint8)
    for k, (_, rel) in enumerate(rows):
        with Image.open(root / "images" / rel) as im:
            px[k] = resize256_center224(im.convert("RGB"))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    torch.manual_seed(0)
    model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", ckpt, device="cuda")
    pred = SAM2ImagePredictor(model)
    pt, lab = np.array([[112.0, 112.0]]), np.array([1])
    box = np.array([0.2 * 224, 0.2 * 224, 0.8 * 224, 0.8 * 224])
    mask = np.zeros((n, 224, 224), bool)
    cand = np.zeros((n, 2, 3), np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(n):
            pred.set_image(np.ascontiguousarray(px[i]))
            m0, s0, _ = pred.predict(point_coords=pt, point_labels=lab, multimask_output=True)
            m1, s1, _ = pred.predict(box=box, multimask_output=True)
            ms, ss = np.concatenate([m0, m1]), np.concatenate([s0, s1])
            cand[i] = ss.reshape(2, 3)
            mask[i] = ms[int(ss.argmax())] > 0.5
            if i % 100 == 0:
                print(f"[sam2] {i}/{n}", flush=True)
    frac = mask.mean((1, 2))
    keep = (frac >= 0.02) & (frac <= 0.90)
    masks = torch.from_numpy(mask[keep])
    m = int(keep.sum())
    prior = masks.float().mean(0)
    neg = shuffled_negatives(masks, SAUC_SEED)
    pos = masks.flatten(1).float()
    area = pos.sum(1)
    auc = hist_auc(prior.flatten()[None].expand(m, -1), pos, neg)
    a, A = auc.numpy(), area.numpy()
    terc = np.quantile(A, [1 / 3, 2 / 3])
    groups = {"small": A <= terc[0], "middle": (A > terc[0]) & (A <= terc[1]), "large": A > terc[1]}
    res = {"n_test": n, "n_kept": m, "kept_rule": "0.02 <= coverage <= 0.90", "mask_area_share_mean": float(A.mean() / 224 ** 2),
           "coverage_min_max_kept": [float(frac[keep].min()), float(frac[keep].max())],
           "prior_sauc_mean_over_images": float(a.mean()), "prior_sauc_pixel_weighted": float((a * A).sum() / A.sum()),
           "spearman_auc_vs_area": spearman(a, A), "pearson_auc_vs_area": float(np.corrcoef(a, A)[0, 1]),
           "by_area_tercile": {g: {"n": int(x.sum()), "area_share": float(A[x].mean() / 224 ** 2), "prior_sauc": float(a[x].mean())}
                               for g, x in groups.items()},
           "share_images_auc_above_half": float((a > 0.5).mean()),
           "protocol": "release_v0 test split, derm modality, Resize(256)+CenterCrop(224); SAM2.1 hiera-large, prompts as "
                       "sam2_masks.py (seed 0, bf16); kept 2-90 %; negatives seed 0 as compute_metrics.shuffled_negatives; "
                       "prior = mean kept mask; AUC = compute_metrics.hist_auc. Masks regenerated, not the cluster's masks.pt."}
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
