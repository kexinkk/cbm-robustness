#!/usr/bin/env python
"""Fetch the Fitzpatrick17k images that SkinCon annotates (3,230 usable rows).

SkinCon ships annotations only; images come from the Fitz17k URL list, where dead
links are expected. This crawls every SkinCon row not
flagged "Do not consider this image", verifies each download against the Fitz17k
md5hash, and writes a manifest with one status per image so the dead-link count
is reportable.

    <root>/skincon/meta/{annotations_fitzpatrick17k.csv, fitzpatrick17k.csv}
    <root>/skincon/fitz17k_images/<md5hash>.jpg
    <root>/skincon/meta/fitz17k_fetch_manifest.csv   (image_id, status, detail)

Network-only (no compute), so it runs on the login node. Skip-if-exists.
Status: ok | md5_mismatch | http_<code> | error. md5_mismatch files are kept
under <md5hash>.mismatch.jpg for inspection, never used as <md5hash>.jpg.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux x86_64) research-dataset-fetch"


def fetch(image_id: str, url: str, out_dir: Path, timeout: int) -> tuple[str, str, str]:
    md5 = image_id.removesuffix(".jpg")
    dst = out_dir / image_id
    if dst.exists():
        return image_id, "ok", "cached"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        return image_id, f"http_{e.code}", url
    except Exception as e:                                  # DNS, TLS, timeout
        return image_id, "error", f"{type(e).__name__}: {e}"[:200]
    if hashlib.md5(data).hexdigest() != md5:
        (out_dir / f"{md5}.mismatch.jpg").write_bytes(data)
        return image_id, "md5_mismatch", url
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(dst)
    return image_id, "ok", "downloaded"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="workspace root holding skincon/")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=30)
    a = ap.parse_args()

    meta = a.root / "skincon/meta"
    out = a.root / "skincon/fitz17k_images"
    out.mkdir(parents=True, exist_ok=True)
    urls = {f"{r['md5hash']}.jpg": r["url"]
            for r in csv.DictReader(open(meta / "fitzpatrick17k.csv"))}
    rows = [r for r in csv.DictReader(open(meta / "annotations_fitzpatrick17k.csv"))
            if r["Do not consider this image"] != "1"]
    jobs = [(r["ImageID"], urls.get(r["ImageID"], "")) for r in rows]
    missing = [i for i, u in jobs if not u]

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda j: fetch(*j, out, a.timeout), [j for j in jobs if j[1]]))
    res += [(i, "no_url", "") for i in missing]

    with open(meta / "fitz17k_fetch_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "status", "detail"])
        w.writerows(sorted(res))
    counts: dict[str, int] = {}
    for _, s, _ in res:
        counts[s] = counts.get(s, 0) + 1
    n_ok = counts.get("ok", 0)
    print(f"rows={len(jobs)} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"available {n_ok}/{len(jobs)} = {n_ok / len(jobs):.1%}; dead {1 - n_ok / len(jobs):.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
