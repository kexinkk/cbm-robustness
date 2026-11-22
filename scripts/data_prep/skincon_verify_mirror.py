#!/usr/bin/env python
"""Recover SkinCon's Fitzpatrick17k images from a third-party mirror tar, md5-verified.

Mirror: huggingface.co/datasets/SEU-VIPGroup/FG-BMK-image-SkinCon (skincon.tar).
Fitz17k is CC BY-NC-SA 3.0, so its images may be reused non-commercially. DDI is
under the Stanford AIMI agreement — DDI images in the mirror are NOT used.

Identity is by content, not filename: every image member's md5 is compared with
the Fitz17k `md5hash` of the 3,230 usable SkinCon rows. Only byte-identical files
are written, as <root>/skincon/fitz17k_images/<md5hash>.jpg (skip-if-exists, so
crawler downloads are kept). The tar is streamed; no loose tree is extracted.

Updates meta/fitz17k_fetch_manifest.csv: rows recovered here become
status=ok, detail=mirror:<member path>. Prints the final verified count.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import tarfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tar", type=Path, default=None)
    a = ap.parse_args()
    meta = a.root / "skincon/meta"
    out = a.root / "skincon/fitz17k_images"
    tar_path = a.tar or a.root / "skincon/mirror/skincon.tar"

    need = {r["ImageID"].removesuffix(".jpg")
            for r in csv.DictReader(open(meta / "annotations_fitzpatrick17k.csv"))
            if r["Do not consider this image"] != "1"}
    have = {p.stem for p in out.glob("*.jpg") if not p.name.endswith(".mismatch.jpg")}
    found: dict[str, str] = {}
    n_img = n_other = 0
    with tarfile.open(tar_path, "r|*") as tf:              # streaming read
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            data = tf.extractfile(m).read()
            md5 = hashlib.md5(data).hexdigest()
            if md5 in need:
                n_img += 1
                found.setdefault(md5, m.name)
                dst = out / f"{md5}.jpg"
                if not dst.exists():
                    tmp = dst.with_suffix(".part")
                    tmp.write_bytes(data)
                    tmp.rename(dst)
            else:
                n_other += 1

    man_path = meta / "fitz17k_fetch_manifest.csv"
    rows = list(csv.DictReader(open(man_path)))
    for r in rows:
        md5 = r["image_id"].removesuffix(".jpg")
        if r["status"] != "ok" and md5 in found:
            r["status"], r["detail"] = "ok", f"mirror:{found[md5]}"
    with open(man_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "status", "detail"])
        w.writeheader()
        w.writerows(rows)

    ok = {r["image_id"].removesuffix(".jpg") for r in rows if r["status"] == "ok"}
    print(f"mirror: {n_img} md5-matching members ({len(found)} unique needed ids), "
          f"{n_other} non-matching members ignored (DDI / other / re-encoded)")
    print(f"before: {len(have & need)} verified; mirror-only new: {len(set(found) - have)}")
    print(f"verified now: {len(ok & need)}/{len(need)} = {len(ok & need) / len(need):.1%}; "
          f"still missing {len(need - ok)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
