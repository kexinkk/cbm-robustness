"""SAM2 segmentation of the Derm7pt / SkinCon DCBM concept subset (TRAIN only).

Mirror of cub_sam2_extract.py. SAM2 never sees val/test/corrupted images.

Deltas vs CUB:
  1. Source images are the staged tar trees (derm7pt: dermoscopic `derm` image;
     skincon: fitz17k_images/<md5>.jpg). Neither tree is laid out as
     <class>/<id>.jpg, which upstream `generate_mask` needs (it takes the crop
     class dir from the parent folder and the crop stem from the basename). We
     build a symlink tree on local SSD, $TMPDIR/<tok>_sam2_src/<label>/<id>.jpg,
     so crops land as crops/<label>/<id>_OUT_CROP_<i>_X_.jpg and the upstream
     subset filter (substring match of <id>) resolves them.
  2. Full-resolution input, no upsample patch (gotcha #2 is 32x32-only);
     upstream resize_image downsamples >1024 px.
  3. Stats additionally record the (post-resize) image H,W per image so the
     degeneracy gate can report crop-area fraction.

Env: DCBM_<DS>_SEG_OUT (crops root, sbatch -> $TMPDIR), MAX_SECONDS budget,
SHARD_ID/SHARD_COUNT. Resumable via already_processed() + .done markers.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import tqdm

from cbm.dcbm import skin

SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"  # dot, not underscore (gotcha #4)
SAM2_CKPT = (skin.SEG_DIR / "scripts" / "utilities" / "segment_anything_2"
             / "checkpoints" / "sam2.1_hiera_large.pt")


def build_src_tree(ds: str, root: Path) -> list[str]:
    ids = [l.strip() for l in skin.subset_file(ds).read_text().splitlines() if l.strip()]
    rows = {r["image_id"]: r for r in skin.read_manifest(ds, "train")}
    paths, missing = [], []
    for i in ids:
        src = skin.source_image(ds, rows[i])
        if not src.exists():
            missing.append(str(src)); continue
        dst = root / rows[i]["label"] / f"{i}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                dst.symlink_to(src)
            except FileExistsError:
                pass
        paths.append(str(dst))
    if missing:
        raise FileNotFoundError(f"{len(missing)} source images missing (first: {missing[:3]}) — staged?")
    return paths


def already_processed(img_path: str, out: Path) -> bool:
    p = Path(img_path)
    d = out / "crops" / p.parent.name
    return d.exists() and any(f.name.startswith(f"{p.stem}_OUT_CROP_") for f in d.iterdir())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(skin.DATASETS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-id", type=int, default=int(os.environ.get("SHARD_ID", 0)))
    ap.add_argument("--shard-count", type=int, default=int(os.environ.get("SHARD_COUNT", 1)))
    ap.add_argument("--max-seconds", type=int, default=int(os.environ.get("MAX_SECONDS", 0)))
    a = ap.parse_args()
    ds = a.dataset

    sys.path.insert(0, str(skin.SEG_DIR / "scripts"))
    from utilities.SAM2 import generate_mask  # noqa: E402
    from sam2.build_sam import build_sam2  # noqa: E402
    import cv2  # noqa: E402

    out = Path(os.environ.get(f"DCBM_{ds.upper()}_SEG_OUT", skin.SEG_DIR / skin.crops_dirname(ds)))
    src_root = Path(os.environ.get("TMPDIR", "/tmp")) / f"{ds}_sam2_src"
    stats_dir = skin.SEG_DIR / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    all_paths = build_src_tree(ds, src_root)
    mine = all_paths[a.shard_id::a.shard_count]
    print(f"[{ds}] subset={len(all_paths)} shard {a.shard_id}/{a.shard_count}: {len(mine)}  OUT={out}")
    for lab in sorted({Path(p).parent.name for p in all_paths}):
        (out / "crops" / lab).mkdir(parents=True, exist_ok=True)
        (out / "masks" / lab).mkdir(parents=True, exist_ok=True)

    device = a.device if torch.cuda.is_available() else "cpu"
    sam2 = build_sam2(SAM2_CONFIG, str(SAM2_CKPT), device=device, apply_postprocessing=False).to(device)

    stats: dict = {}
    n_nomask, wo = 0, []
    t0, stopped = time.time(), False
    for p in tqdm.tqdm(mine, desc="SAM2"):
        if a.max_seconds and time.time() - t0 > a.max_seconds:
            print(f"[budget] {a.max_seconds}s reached — resume next segment", flush=True)
            stopped = True
            break
        if already_processed(p, out):
            continue
        r = generate_mask(sam2, p, str(out), create_stats=True, create_segments=True,
                          dataset_name=ds)
        if r is None:
            continue
        s, ipath, nm, w = r
        im = cv2.imread(p)
        h0, w0 = im.shape[:2]
        sc = min(1.0, 1024 / max(h0, w0))
        s["img_hw"] = (int(h0 * sc), int(w0 * sc))
        stats[ipath] = s
        n_nomask += nm
        wo += w
    el = time.time() - t0
    print(f"shard done in {el:.1f}s ({el/max(1,len(mine)):.2f}s/img), no-mask: {n_nomask}")

    sf = stats_dir / (f"{ds}_SAM2_STATS.torch" if a.shard_count == 1
                      else f"{ds}_SAM2_STATS_shard{a.shard_id}of{a.shard_count}.torch")
    if sf.exists():
        prior = torch.load(sf, weights_only=False)
        prior.update({k: v for k, v in stats.items()})
        prior["total_no_masks_count"] = prior.get("total_no_masks_count", 0) + n_nomask
        prior["total_img_wo_masks"] = list(prior.get("total_img_wo_masks", [])) + wo
        stats = prior
    else:
        stats["total_no_masks_count"] = n_nomask
        stats["total_img_wo_masks"] = wo
    torch.save(stats, sf)
    print(f"stats -> {sf} ({len(stats)} entries)")
    if not stopped:
        (out / f".shard{a.shard_id}of{a.shard_count}.done").write_text(f"{len(mine)} imgs\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
