"""Can the cached xfamily corrupted-TRAIN cells be reproduced? Re-generate first 16 fit
images per sev-3 cell via pair_gen (same code path as embed_corrupt_train_z) under the
current PYTHONHASHSEED, embed with OpenAI CLIP, compare to cached z."""
import os, sys
sys.path.insert(0, "src")
import numpy as np, torch
from corruptions.corruption_eval import _clip_forward_factory, _load_clip, resolve_corruptions
from recovery.pair_gen import apply_corruption_train, _load_clean_image
from cbm.dcbm.pipeline import _read_upstream_emb
R = "data/post_hoc_adaptation_xfamily/train_clip_emb"
ds = sys.argv[1]
fwd = _clip_forward_factory(*_load_clip("cuda"), "cuda")
sub = torch.load(f"{R}/{ds}/subset.pt", weights_only=False)
ids = sub["ids"][:16]
cls = sub.get("cls")
if not cls:
    emb = torch.load(os.path.expanduser(f"third_party/DCBM/data/Embeddings/images_{ds}_train_CLIP-ViT-B16.torch"), weights_only=False)
    cls = [emb[i][1] for i in ids]
cls = cls[:16]
print("PYTHONHASHSEED", os.environ.get("PYTHONHASHSEED"))
for c in resolve_corruptions("combined"):
    ref = torch.load(f"{R}/{ds}/{c}_sev3.pt", weights_only=False)["clip_emb"][:16].float()
    imgs = [apply_corruption_train(ds, _load_clean_image(ds, i, k, "train"), c, 3,
                                   seed=hash((i, c, 3)) & 0xFFFFFFFF) for i, k in zip(ids, cls)]
    z = fwd(np.stack(imgs)).float()
    cos = torch.nn.functional.cosine_similarity(z, ref, dim=1)
    print(f"{ds} {c}_sev3 min_cos={cos.min():.6f} mean={cos.mean():.6f}", flush=True)
