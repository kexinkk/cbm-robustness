"""Build DCBM §3.4 open-vocab concept names for a dataset's frozen bank.

Display-only metadata; does not touch the bank. Writes
data/checkpoints/<dataset>_baseline/concept_names_vocab.json.

Usage:
  python scripts/data_prep/build_concept_naming.py --dataset cifar10
  python scripts/data_prep/build_concept_naming.py --dataset imagenet --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from cbm.dcbm.concept_naming import DEFAULT_VOCAB, name_centroids_from_vocab  # noqa: E402
from datasets.paths import CHECKPOINT_DIR  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "imagenet"])
    ap.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--prompt", default="a photo of a {}",
                    help="CLIP prompt template; pass '' for bare word (CLIP-Dissect style)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.force:
        stale = CHECKPOINT_DIR / f"{args.dataset}_baseline" / "concept_names_vocab.json"
        stale.unlink(missing_ok=True)

    out = name_centroids_from_vocab(
        args.dataset, vocab_path=args.vocab, device=args.device,
        top_k=args.top_k, prompt=args.prompt, cache=True,
    )
    K = len(out["names"])
    print(f"[ok] {args.dataset}: named {K} centroids from {out['vocab_size']} words "
          f"(clip={out['clip_model']}, prompt={out['prompt']!r})")
    print("  sample c0..c9:", out["names"][:10])
