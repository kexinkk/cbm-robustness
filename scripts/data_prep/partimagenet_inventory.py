#!/usr/bin/env python
"""PartImageNet_Seg inventory + ImageNet provenance / pool-overlap counts (outline item E12).

Version 1, 2026-10-30. Read-only over the extracted archive (treated as untrusted data:
json + image headers only) and over our own pool id files. Writes one JSON with
split counts, class/supercategory/part tables, annotation format, resolution ranges,
and overlap of PartImageNet images with our ImageNet splits and fit/probe pools.

    python -I scripts/data_prep/partimagenet_inventory.py --root <.../PartImageNet> \
        --repo <repo root> --out <inventory.json>
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")


def stem(x: str) -> str:
    return Path(str(x)).name.rsplit(".", 1)[0]


def rng(vals):
    vals = list(vals)
    return [min(vals), max(vals)] if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, repo = Path(a.root), Path(a.repo)
    data = repo / "data"
    out = {"root": str(root)}

    # ---------------- annotations
    ann = {}
    for kind in ("", "_whole"):
        for s in SPLITS:
            p = root / "annotations" / f"{s}{kind}" / f"{s}.json"
            ann[s + kind] = json.loads(p.read_text())
    out["json_top_keys"] = {k: sorted(v.keys()) for k, v in ann.items()}
    fmt = {}
    for k, v in ann.items():
        a0 = v["annotations"][0] if v["annotations"] else {}
        segtypes = collections.Counter(
            ("rle" if isinstance(x.get("segmentation"), dict) else
             "polygon" if isinstance(x.get("segmentation"), list) else type(x.get("segmentation")).__name__)
            for x in v["annotations"])
        fmt[k] = {
            "n_images": len(v["images"]), "n_annotations": len(v["annotations"]),
            "n_categories": len(v["categories"]),
            "image_keys": sorted(v["images"][0].keys()), "ann_keys": sorted(a0.keys()),
            "seg_types": dict(segtypes),
            "example_image": v["images"][0],
            "example_ann_nonseg": {kk: vv for kk, vv in a0.items() if kk != "segmentation"},
            "width_range": rng(i["width"] for i in v["images"]),
            "height_range": rng(i["height"] for i in v["images"]),
            "min_side_lt_224": sum(min(i["width"], i["height"]) < 224 for i in v["images"]),
            "imgs_without_ann": len({i["id"] for i in v["images"]} - {x["image_id"] for x in v["annotations"]}),
            "other_top": {kk: v[kk] for kk in v if kk not in ("images", "annotations", "categories")},
        }
    out["format"] = fmt
    out["categories_part"] = ann["train"]["categories"]
    out["categories_whole"] = ann["train_whole"]["categories"]
    out["categories_identical_across_splits"] = all(
        ann[s]["categories"] == ann["train"]["categories"] for s in SPLITS)
    # part-category usage per supercategory (annotation counts)
    cat = {c["id"]: c for c in ann["train"]["categories"]}
    use = collections.Counter()
    for s in SPLITS:
        for x in ann[s]["annotations"]:
            use[(s, x["category_id"])] += 1
    out["part_ann_counts"] = {f"{s}:{cat[c]['supercategory']}/{cat[c]['name']}": n
                              for (s, c), n in sorted(use.items())}

    # ---------------- images on disk, wnids
    split_imgs = {}
    for s in SPLITS:
        files = sorted(p.name for p in (root / "images" / s).iterdir() if p.suffix == ".JPEG")
        json_names = sorted(i["file_name"] for i in ann[s]["images"])
        split_imgs[s] = files
        out.setdefault("disk", {})[s] = {
            "n_jpeg": len(files), "n_json_images": len(json_names),
            "json_eq_disk": sorted(map(stem, json_names)) == sorted(map(stem, files)),
            "n_mask_png": sum(1 for _ in (root / "annotations" / s).glob("*.png")),
            "n_whole_png": sum(1 for _ in (root / "annotations" / f"{s}_whole").glob("*.png")),
            "n_per_image_json": sum(1 for p in (root / "annotations" / s).glob("*.json")) - 1,
        }
    # per-image small json and png mask examples
    s0 = split_imgs["train"][0]
    out["example_per_image_json"] = (root / "annotations" / "train" / (stem(s0) + ".json")).read_text()
    try:
        import numpy as np
        from PIL import Image
        vals = collections.Counter()
        whole_vals = collections.Counter()
        random.seed(0)
        for f in random.sample(split_imgs["train"], 200):
            m = np.array(Image.open(root / "annotations" / "train" / (stem(f) + ".png")))
            vals.update(np.unique(m).tolist())
            w = np.array(Image.open(root / "annotations" / "train_whole" / (stem(f) + ".png")))
            whole_vals.update(np.unique(w).tolist())
        out["png_mask_sample"] = {"mode_shape": [Image.open(root / "annotations" / "train" / (stem(s0) + ".png")).mode,
                                                 list(m.shape), str(m.dtype)],
                                  "part_png_values": dict(sorted(vals.items())),
                                  "whole_png_values": dict(sorted(whole_vals.items()))}
    except Exception as e:  # noqa: BLE001
        out["png_mask_sample"] = repr(e)

    wn = {s: collections.Counter(f.split("_")[0] for f in split_imgs[s]) for s in SPLITS}
    all_wnids = sorted(set().union(*[set(w) for w in wn.values()]))
    out["n_wnids"] = len(all_wnids)
    out["wnids_per_split"] = {s: len(wn[s]) for s in SPLITS}
    out["same_wnids_all_splits"] = all(set(wn[s]) == set(all_wnids) for s in SPLITS)
    out["per_wnid_counts"] = {w: [wn[s][w] for s in SPLITS] for w in all_wnids}
    # wnid -> supercategory: from the whole-object annotation category of each image
    sup = collections.defaultdict(collections.Counter)
    wcat = {c["id"]: c for c in ann["train_whole"]["categories"]}
    for s in SPLITS:
        idmap = {i["id"]: i["file_name"] for i in ann[s + "_whole"]["images"]}
        for x in ann[s + "_whole"]["annotations"]:
            sup[idmap[x["image_id"]].split("_")[0]][wcat[x["category_id"]]["name"]] += 1
    supp = {}
    for s in SPLITS:
        idmap = {i["id"]: i["file_name"] for i in ann[s]["images"]}
        for x in ann[s]["annotations"]:
            supp.setdefault(idmap[x["image_id"]].split("_")[0], collections.Counter())[cat[x["category_id"]]["supercategory"]] += 1
    out["wnid_supercat_whole"] = {w: dict(sup[w]) for w in all_wnids}
    out["wnid_supercat_part"] = {w: dict(supp.get(w, {})) for w in all_wnids}

    # ImageNet-1k index (sorted wnid order = our label index)
    in1k = sorted(p.name for p in (data / "imagenet" / "train_full").iterdir() if p.is_dir())
    idx = {w: k for k, w in enumerate(in1k)}
    names = json.loads((data / "imagenet_wnid_to_name.json").read_text())
    out["n_in1k_wnids"] = len(in1k)
    out["wnid_label_index"] = {w: [idx.get(w), names.get(w) if isinstance(names, dict) else None] for w in all_wnids}
    out["wnids_not_in_in1k"] = [w for w in all_wnids if w not in idx]

    # ---------------- provenance vs our ImageNet splits
    def manifest(p):
        return {stem(l.strip()) for l in p.read_text().splitlines() if l.strip()}
    ours_train = manifest(data / "imagenet" / "splits" / "train.txt")
    ours_val = manifest(data / "imagenet" / "splits" / "val.txt")
    pools = {"our_train_split(1.15M)": ours_train, "our_val_split(128k)": ours_val}
    pools["dcbm_sam2_rand50"] = manifest(Path.home() / "DCBM/data/Embeddings/subsets/ImageNet/ImageNet_rand_50.txt")

    import torch
    def tload(p):
        return torch.load(p, map_location="cpu", weights_only=False)
    b = tload(data / "post_hoc_adaptation_xfamily/train_clip_emb/imagenet/subset.pt")
    out["xfam_subset_keys"] = sorted(b.keys()) if isinstance(b, dict) else str(type(b))
    out["xfam_subset_id_example"] = list(b["ids"])[:2]
    pools["xfamily_fit_subset(subset.pt)"] = set(map(stem, b["ids"]))
    del b
    for nm, rel in [("cfm_train_cells_clean_subset", "cfm_features/imagenet/train_cells/clean_subset.pt"),
                    ("cfm_clean_train", "cfm_features/imagenet/clean_train.pt"),
                    ("cfm_clean_val", "cfm_features/imagenet/clean_val.pt")]:
        d = tload(data / rel)
        out.setdefault("cfm_id_examples", {})[nm] = list(d["image_ids"])[:2]
        pools[nm] = set(map(stem, d["image_ids"]))
        del d
    # cheap check: do the train_cells corruption files share subset.pt ids?
    d = tload(data / "cfm_features/imagenet/train_cells/fog_sev3.pt")
    out["cfm_train_cells_fog3_eq_clean_subset"] = set(map(stem, d["image_ids"])) == pools["cfm_train_cells_clean_subset"]
    del d
    out["pool_sizes"] = {k: len(v) for k, v in pools.items()}
    union_fit = set().union(*[pools[k] for k in pools if not k.startswith("our_")])
    ov = {}
    for s in SPLITS:
        st = {stem(f) for f in split_imgs[s]}
        row = {k: len(st & v) for k, v in pools.items()}
        row["n"] = len(st)
        row["in_neither_our_split"] = len(st - ours_train - ours_val)
        row["in_none_of_fit_pools(rand50,xfam,cfm*)"] = len(st - union_fit)
        row["in_neither(rand50,xfam_subset)"] = len(st - pools["dcbm_sam2_rand50"] - pools["xfamily_fit_subset(subset.pt)"])
        row["in_neither(rand50,xfam,cfm_train_cells)"] = len(
            st - pools["dcbm_sam2_rand50"] - pools["xfamily_fit_subset(subset.pt)"] - pools["cfm_train_cells_clean_subset"])
        ov[s] = row
    out["overlap"] = ov
    out["missing_from_imagenet_train_full"] = {
        s: [f for f in split_imgs[s] if not (data / "imagenet/train_full" / f.split("_")[0] / f).exists()][:20]
        for s in SPLITS}

    # pixel provenance: same bytes / resolution as ImageNet train original? (sample)
    random.seed(1)
    samp = random.sample(split_imgs["train"] + split_imgs["val"] + split_imgs["test"], 300)
    from PIL import Image
    same_bytes = same_size = 0
    diffs = []
    for f in samp:
        sp = next(s for s in SPLITS if (root / "images" / s / f).exists())
        p1 = root / "images" / sp / f
        p2 = data / "imagenet/train_full" / f.split("_")[0] / f
        if not p2.exists():
            continue
        same_bytes += hashlib.md5(p1.read_bytes()).hexdigest() == hashlib.md5(p2.read_bytes()).hexdigest()
        s1, s2 = Image.open(p1).size, Image.open(p2).size
        same_size += s1 == s2
        if s1 != s2 and len(diffs) < 5:
            diffs.append([f, s1, s2])
    out["pixel_provenance_sample"] = {"n": len(samp), "same_bytes": same_bytes, "same_size": same_size, "diff_examples": diffs}

    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("disk", "n_wnids", "overlap", "pool_sizes", "pixel_provenance_sample")}, indent=1))


if __name__ == "__main__":
    main()
