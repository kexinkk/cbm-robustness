"""Why the prior map scores above 0.5 in the image-averaged shuffled AUC (Ch 6 Floors paragraph, 2026-11-24).

Rebuilds the CUB object masks of the RQ3 population (Resize(256) + CenterCrop(224) frame, as gt_cub.py) from
the public cub_segmentations.tgz, draws the shuffled negatives exactly as compute_metrics.shuffled_negatives
(seed 0, per image |mask_i| locations with replacement, location probability proportional to the pooled masks
of the other images), scores the prior map (mean mask) per image with compute_metrics.hist_auc, and reports:
  mean over images (what the thesis quotes), pixel-weighted mean (pooled pairs), Spearman / Pearson of the
  per-image AUC with the mask area, AUC by mask-area tercile, and the uniform map as the 0.5 check.
CPU, under a minute.  Usage: python prior_sauc_check.py <population.pt> <segmentations.tgz> <out.json>
"""
import io, json, sys, tarfile
import numpy as np, torch
from PIL import Image

SAUC_SEED, SAUC_BINS = 0, 1 << 14


def shuffled_negatives(masks: torch.Tensor, seed: int) -> torch.Tensor:          # verbatim compute_metrics.py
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


def hist_auc(u: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:   # verbatim compute_metrics.py
    r = u.shape[0]
    u = u.float()
    mn, mx = u.min(1, keepdim=True).values, u.max(1, keepdim=True).values
    u = torch.nan_to_num((u - mn) / (mx - mn).clamp_min(1e-12))
    b = (u * (SAUC_BINS - 1)).round().long() + torch.arange(r)[:, None] * SAUC_BINS
    hp = torch.bincount(b.flatten(), weights=pos.flatten().double(), minlength=r * SAUC_BINS).view(r, -1)
    hn = torch.bincount(b.flatten(), weights=neg.flatten().double(), minlength=r * SAUC_BINS).view(r, -1)
    below = hn.cumsum(1) - hn
    return (hp * (below + 0.5 * hn)).sum(1) / (hp.sum(1) * hn.sum(1)).clamp_min(1e-12)


def resize256_center224(im: Image.Image) -> np.ndarray:                            # torchvision Resize(256)+CenterCrop(224)
    w, h = im.size
    if w <= h:
        ow, oh = 256, int(256 * h / w)
    else:
        oh, ow = 256, int(256 * w / h)
    im = im.resize((ow, oh), Image.BILINEAR)
    left, top = int(round((ow - 224) / 2.0)), int(round((oh - 224) / 2.0))
    return np.asarray(im.crop((left, top, left + 224, top + 224)))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(pop, tgz, out):
    d = torch.load(pop, map_location="cpu", weights_only=False)
    ids = d["image_ids"]
    want = {i.rsplit(".", 1)[0]: k for k, i in enumerate(ids)}
    obj = np.zeros((len(ids), 224, 224), bool)
    seen = 0
    with tarfile.open(tgz) as t:
        for mem in t:
            if not mem.isfile():
                continue
            k = want.get(mem.name.rsplit("/", 1)[-1].rsplit(".", 1)[0])
            if k is None:
                continue
            with Image.open(io.BytesIO(t.extractfile(mem).read())) as im:
                obj[k] = resize256_center224(im.convert("L")) >= 128
            seen += 1
    assert seen == len(ids), f"{len(ids) - seen} masks missing"
    masks = torch.from_numpy(obj)
    ok = masks.flatten(1).any(1)
    masks = masks[ok]
    n = int(ok.sum())
    prior = masks.float().mean(0)
    neg = shuffled_negatives(masks, SAUC_SEED)
    pos = masks.flatten(1).float()
    area = pos.sum(1)
    auc_prior = hist_auc(prior.flatten()[None].expand(n, -1), pos, neg)
    auc_unif = hist_auc(torch.ones(n, 224 * 224), pos, neg)
    a, A = auc_prior.numpy(), area.numpy()
    # mean prior value under each mask vs under its negatives
    pr = prior.flatten()
    prior_at_pos = (pos * pr).sum(1) / pos.sum(1)
    prior_at_neg = (neg.double() * pr.double()).sum(1) / neg.sum(1)
    terc = np.quantile(A, [1 / 3, 2 / 3])
    groups = {"small": A <= terc[0], "middle": (A > terc[0]) & (A <= terc[1]), "large": A > terc[1]}
    res = {
        "n_images": n, "mask_area_share_mean": float(A.mean() / 224 ** 2),
        "prior_sauc_mean_over_images": float(a.mean()),
        "prior_sauc_pixel_weighted": float((a * A).sum() / A.sum()),
        "uniform_sauc_mean_over_images": float(auc_unif.mean()),
        "spearman_auc_vs_area": spearman(a, A), "pearson_auc_vs_area": float(np.corrcoef(a, A)[0, 1]),
        "by_area_tercile": {g: {"n": int(m.sum()), "area_share": float(A[m].mean() / 224 ** 2), "prior_sauc": float(a[m].mean()),
                               "prior_at_mask": float(prior_at_pos.numpy()[m].mean()),
                               "prior_at_negatives": float(prior_at_neg.numpy()[m].mean())} for g, m in groups.items()},
        "share_images_auc_above_half": float((a > 0.5).mean()),
        "protocol": "cub_segmentations.tgz (Farrell et al.), Resize(256)+CenterCrop(224), fg >= 128; negatives seed 0 as "
                    "compute_metrics.shuffled_negatives; prior = mean mask over the population; AUC = compute_metrics.hist_auc",
    }
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
