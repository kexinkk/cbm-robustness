"""Smoke: vit_b16_in Backbone preprocessing + token equivalence vs HF classifier (2026-10-20)."""
import sys, numpy as np, torch
REPO = "."
sys.path[:0] = [REPO + "/src", REPO + "/experiments/cub_salfcbm", REPO + "/experiments/imagenet_salfcbm"]
from run import Backbone
from train_vit import _load_path
from cbm.dcbm.core import load_emb_split
from datasets.paths import imagenet_image_path
from transformers import ViTForImageClassification
ids, _, y, classes = load_emb_split("imagenet", "test")
sel = torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))[:2000].tolist()
bb = Backbone("vit_b16_in", 7, "cuda", True)
clf = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224").cuda().eval()
correct, maxdiff = 0, 0.0
for s in range(0, len(sel), 100):
    b = sel[s:s + 100]
    im = np.stack([_load_path(imagenet_image_path("test", classes[int(y[i])], ids[i])) for i in b])
    f = bb(im)
    x = torch.from_numpy(im).permute(0, 3, 1, 2).float().div(255).cuda()
    x = (x - 0.5) / 0.5
    with torch.no_grad():
        out = clf(pixel_values=x, output_hidden_states=True)
        t = clf.vit.layernorm(out.hidden_states[-1])
    ref = torch.cat([t[:, 1:].transpose(1, 2).reshape(len(x), 768, 14, 14), t[:, :1].transpose(1, 2).unsqueeze(-1).expand(-1, -1, 14, 14)], 1)
    ref = torch.nn.functional.interpolate(ref, size=(7, 7), mode="bilinear", align_corners=False)
    maxdiff = max(maxdiff, (f - ref).abs().max().item())
    correct += (out.logits.argmax(1).cpu() == y[b]).sum().item()
print(f"feature shape {tuple(f.shape)}  max|Backbone - clf tokens| {maxdiff:.2e}")
print(f"HF ViT-B/16 original head top-1 on 2000 test imgs: {correct / len(sel):.4f}")
