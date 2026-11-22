"""DCBM-paper §3.4 concept naming — open-vocabulary CLIP-text naming.

For each frozen centroid c_j, assign the vocabulary word whose CLIP *text*
embedding has highest cosine similarity to c_j, using the SAME CLIP ViT-B/16
encoder that produced the image-space bank. This is the paper's "Name" step,
which upstream `DCBM/utils/dcbm.py` does not ship (it uses the CLIP text encoder
only for the zero-shot baseline and concept removal — ).

This is the §3.4 counterpart to the class-grounded `concept_names.py` (Option A).
It is *display-only metadata* — it does not touch the frozen bank, so it
invalidates no Phase-2/4/5 results.

Vocabulary T (a methodology choice): default is the CLIP-Dissect 20k-word list
(Oikarinen & Weng), the field standard for CBM concept naming. Bare words, no
prompt template (matches CLIP-Dissect).

Output cache: data/checkpoints/<baseline_name>/concept_names_vocab.json (default <dataset>_baseline)
    {centroid_key, vocab_sha, vocab_path, top_k, names:[w], top:[[ [w,score],... ], ...]}
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from cbm.dcbm.concept_names import _centroid_key
from datasets.paths import CHECKPOINT_DIR, DATA_DIR
from cbm.dcbm.persistence import load_cbm_artifacts

DEFAULT_VOCAB = DATA_DIR / "vocab" / "clip_dissect_20k.txt"
_CLIP_MODEL = "ViT-B/16"  # must match the bank's image encoder (manifest model_name)


def _read_vocab(path: Path) -> list[str]:
    words = [w.strip() for w in Path(path).read_text().splitlines() if w.strip()]
    # de-dup, preserve order
    seen, out = set(), []
    for w in words:
        if w not in seen:
            seen.add(w); out.append(w)
    return out


def _vocab_sha(words: list[str]) -> str:
    return hashlib.sha256("\n".join(words).encode()).hexdigest()[:16]


def name_centroids_from_vocab(
    dataset: str,
    *,
    vocab_path: Path = DEFAULT_VOCAB,
    device: str | torch.device = "cpu",
    baseline_name: str | None = None,
    top_k: int = 5,
    prompt: str | None = "a photo of a {}",  # template improves image-text alignment; None = bare word
    batch_size: int = 1024,
    cache: bool = True,
) -> dict:
    """Return {"names": [str]*K, "top": [[(word, score)]*top_k]*K, ...}."""
    baseline_name = baseline_name or f"{dataset}_baseline"
    artifacts = load_cbm_artifacts(CHECKPOINT_DIR / baseline_name)
    centroids: torch.Tensor = artifacts["centroids"].float()  # (K, m)
    K = centroids.shape[0]
    ckey = _centroid_key(centroids)

    words = _read_vocab(vocab_path)
    vsha = _vocab_sha(words)

    cache_path = CHECKPOINT_DIR / baseline_name / "concept_names_vocab.json"
    if cache and cache_path.exists():
        c = json.loads(cache_path.read_text())
        if c.get("centroid_key") == ckey and c.get("vocab_sha") == vsha and len(c.get("names", [])) == K:
            return c

    import clip  # OpenAI CLIP — the encoder upstream used (lazy import: heavy)
    model, _ = clip.load(_CLIP_MODEL, device=device)
    model.eval()

    text_embs = []
    with torch.no_grad():
        for s in range(0, len(words), batch_size):
            batch = words[s : s + batch_size]
            toks = clip.tokenize([prompt.format(w) if prompt else w for w in batch]).to(device)
            text_embs.append(model.encode_text(toks).float().cpu())
    text_embs = torch.cat(text_embs, dim=0)  # (V, m)

    tn = F.normalize(text_embs, dim=-1)
    cn = F.normalize(centroids, dim=-1)
    sim = cn @ tn.t()  # (K, V) cosine
    topv, topi = sim.topk(top_k, dim=1)

    names = [words[int(topi[k, 0])] for k in range(K)]
    top = [[[words[int(topi[k, j])], round(float(topv[k, j]), 4)] for j in range(top_k)] for k in range(K)]

    out = {
        "dataset": dataset,
        "centroid_key": ckey,
        "vocab_sha": vsha,
        "vocab_path": str(vocab_path),
        "vocab_size": len(words),
        "prompt": prompt,
        "clip_model": _CLIP_MODEL,
        "top_k": top_k,
        "names": names,
        "top": top,
    }
    if cache:
        cache_path.write_text(json.dumps(out, indent=1))
    return out
