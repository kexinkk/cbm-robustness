"""Download + verify the CUB-200-2011 tarball. Keep it TARRED on the workspace.

I/O discipline: the source of truth
is a single tar, never a loose `images/` tree. Downstream stages
`cp CUB_200_2011.tgz $TMPDIR && tar xf` so per-file metadata hits local SSD.
This script does NOT extract onto the shared file system.

Output:
    <DATA_DIR>/raw/CUB_200_2011.tgz         (≈1.1 GB, kept as-is)
    <DATA_DIR>/raw/CUB_200_2011.tgz.sha256  (recorded hash)

Usage:
    python scripts/data_prep/cub_download.py
    python scripts/data_prep/cub_download.py --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

from datasets.paths import DATA_DIR

# fast.ai S3 mirror — public, reliable, byte-identical to the canonical tarball.
# (The Caltech data.caltech.edu record 403s to non-browser clients; the old
# vision.caltech.edu path 404s. Probed 2026-09-17.)
URL = "https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz"
# Widely-reported sha256 of the official CUB_200_2011.tgz. VERIFY on first run:
# if the download's hash differs, print it and abort rather than trust silently.
EXPECTED_SHA256 = "0c685df5597a8b24909f6a7c9db6d11e008733779a671760afef78feb49bf081"

OUT = DATA_DIR / "raw" / "CUB_200_2011.tgz"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-hash", action="store_true", help="download only, no verify")
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)

    if OUT.exists() and not args.overwrite:
        print(f"[skip] {OUT} exists ({OUT.stat().st_size / 1e9:.2f} GB)")
    else:
        print(f"[download] {URL}\n        -> {OUT}")
        tmp = OUT.with_suffix(".tgz.part")
        urllib.request.urlretrieve(URL, tmp)  # noqa: S310 (trusted mirror)
        tmp.rename(OUT)
        print(f"[done] {OUT.stat().st_size / 1e9:.2f} GB")

    if args.skip_hash:
        return 0

    print("[hash] computing sha256 ...")
    got = sha256(OUT)
    (OUT.with_suffix(".tgz.sha256")).write_text(f"{got}  {OUT.name}\n")
    if got != EXPECTED_SHA256:
        print(
            f"[WARN] sha256 mismatch\n  expected {EXPECTED_SHA256}\n  got      {got}\n"
            "  Mirror may have changed. Inspect the archive before trusting it, "
            "then update EXPECTED_SHA256.",
            file=sys.stderr,
        )
        return 2
    print(f"[ok] sha256 verified: {got}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
