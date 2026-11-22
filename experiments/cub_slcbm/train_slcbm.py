#!/usr/bin/env python
"""Train SL-CBM (AAAI'26) on CUB with OpenAI CLIP ViT-B/16 (added 2026-10-03).
Runs in the sl-cbm env; the fork is driven unedited.

Recipe = the authors' CUB SL-CBM run (data/ckpt/CUB/spss_resnet_cbm_TCAV_1.0_1.0_1.0/exp_log.log):
dataset spss_cub, loss spss, lambda1/2/3 = 1/1/1, lr 3e-4, batch 8, 5 epochs, simpool pooling.
Changed: backbone = open_clip ViT-B-16-quickgelu with the OpenAI weights (the same model as every other
OpenAI-z family; their ViT path only ships LAION), concept bank = Koh's 112 CUB attributes
as OpenAI CLIP-text vectors (build_inputs.py), CUB pkls = our split. Seed = our {0,1,2}
(theirs: 24). Their `dataset_constants` paths are patched at runtime.

    python train_slcbm.py --seed 0      (DCBM_CUB_DIR = staged CUB_200_2011)

Skin sets (added 2026-10-07): --dataset skincon | derm7pt. Same recipe (paper defaults, imbalanced
class sampler, 60 epochs, last checkpoint); concept supervision = the dataset's own image-level
labels (build_inputs_skin.py); the fork's CUB loader reads them via a runtime `load_dataset` patch
(images from $DCBM_SKINCON_DIR | $DCBM_DERM7PT_DIR). The in-loop "val" is our val split.
Output -> experiments/<ds>_slcbm/seed<s><tag>.

    python train_slcbm.py --dataset derm7pt --seed 0      (DCBM_DERM7PT_DIR = staged release_v0)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SLCBM = Path(os.environ.get("SLCBM_REPO", Path(__file__).resolve().parents[2] / "third_party" / "sl-cbm"))
DATA = REPO / "data" / "checkpoints" / "slcbm"
# open_clip cache dir -> their loader's `pretrained="openai", cache_dir=...` branch (HF hub
# timm/vit_base_patch16_clip_224.openai). Config MUST be ViT-B-16-quickgelu: OpenAI CLIP uses
# QuickGELU; plain ViT-B-16 gives min cos 0.973 vs our clip-package z, quickgelu gives 1.0
# (max |dz| 3e-6, gate run 2026-10-03).
OPENAI_CACHE = DATA / "open_clip_cache"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dataset", default="cub", choices=("cub", "skincon", "derm7pt"))
    # 30 (not the authors' 5): on frozen generic CLIP tokens val acc still rises ~4 pp/epoch at
    # epoch 5 (16.6/19.3/20.7%; their CUB-fine-tuned RN18 starts from CUB features). Fixed schedule,
    # LAST checkpoint: their loop's "val" is the test split, so best-epoch selection is not allowed.
    ap.add_argument("--epochs", type=int, default=60)
    # Paper defaults (arXiv 2601.12804 §impl., checked 2026-10-04): lambda_ce=1, lambda_ca=1e4
    # (= code lambda2=1; spss_loss scales the concept L1 by 1/1e-4 internally), lambda_e=5
    # (= code lambda3), lambda_c=0 (plain spss), Adam 3e-4, imbalanced-dataset sampler on CUB.
    # The repo's CUB script (lambda 1/1/1) is a `lambda_ablation` run, not the default.
    ap.add_argument("--lambda3", type=float, default=5.0)
    ap.add_argument("--tag", default="", help="suffix for the output dir")
    # Reproduction gate (added 2026-10-17): the paper's CUB row (Table 2: 60.9 class / 83.7 concept)
    # uses torchcv resnet18_cub with lambda_e = 1.0, not CLIP ViT-B/16. rn18 = that setting, with the
    # authors' released CAV bank (cub_resnet18_cub_0.1_100.pkl, as in their CUB exp_log).
    ap.add_argument("--backbone", default="vitb16", choices=("vitb16", "rn18"))
    # Crop diagnostic (added 2026-10-17): the fork's CUB loader tests on CenterCrop(224) at native
    # resolution (~29% of a 500x375 image) and trains on RandomResizedCrop(224, scale 0.08-1) +
    # ColorJitter. clip = CLIP geometry: Resize(224, bicubic) + CenterCrop(224), train adds h-flip only.
    ap.add_argument("--crop", default="fork", choices=("fork", "clip"))
    ap.add_argument("--concept-set", default="paired", choices=("paired", "all", "values", "llm", "llm_nolab"),
                    help="skin sets: all / values = concept-count ablations (2026-10-13, build_inputs_skin.py)")
    ap.add_argument("--resumable", action="store_true",
                    help="skin sets: per-epoch resume state, for chains of short segments (2026-10-07)")
    a = ap.parse_args()
    if a.dataset != "cub":
        return train_skin(a)
    os.chdir(SLCBM)
    sys.path.insert(0, str(SLCBM))
    if a.backbone == "rn18":
        bb = ["--backbone-name", "resnet18_cub", "--backbone-ckpt", str(Path.home() / ".torch" / "models"),
              "--concept-bank", str(DATA / "concept_banks" / "cub_resnet18_cub_0.1_100.pkl")]
    else:
        bb = ["--backbone-name", "open_clip:ViT-B-16-quickgelu", "--backbone-ckpt", str(OPENAI_CACHE),
              "--concept-bank", str(DATA / "concept_banks" / "multimodal_concept_openai_ViT-B-16_cub112.pkl")]
    sys.argv = ["spss_vl_cbm_train.py", *bb,
                "--dataset", "spss_cub", "--target-dataset", "spss_cub",
                "--universal-seed", str(a.seed), "--exp-name", f"cub_{a.backbone}_seed{a.seed}",
                "--loss", "spss", "--lambda1", "1.0", "--lambda2", "1.0", "--lambda3", str(a.lambda3),
                "--lr", "3e-4", "--batch-size", "8", "--epoch", str(a.epochs),
                "--explain-method", "builtin_explain"]
    import importlib
    constants = importlib.import_module("utils.constants")   # `utils` re-exports rival10.constants
    constants.dataset_constants.CUB_DATA_DIR = os.environ["DCBM_CUB_DIR"]
    constants.dataset_constants.CUB_PROCESSED_DIR = str(DATA / "cub_processed")
    import torch
    # paper: "imbalanced dataset sampler" for CUB; their spss_cub branch hard-codes
    # resampling=False, so force it on for the train split (fork untouched)
    import pcbm.data.cub as pcub
    _orig_load = pcub.load_cub_data
    def _load(pkl_paths, *args_, **kw):
        is_train = any("train" in p for p in pkl_paths)
        if is_train:
            kw["resampling"] = True
        dataset, loader = _orig_load(pkl_paths, *args_, **kw)
        if a.crop == "clip":
            from torchvision import transforms as tv
            geo = [tv.Resize(224, interpolation=tv.InterpolationMode.BICUBIC), tv.CenterCrop(224)]
            dataset.transform = tv.Compose(geo + ([tv.RandomHorizontalFlip()] if is_train else []) + [tv.ToTensor()])
        return dataset, loader
    pcub.load_cub_data = _load
    import spss_vl_cbm_train as T
    from utils import common_utils
    args = T.config()
    tag = a.tag + ("_clipcrop" if a.crop == "clip" else "")
    args.save_path = str(HERE / (f"seed{a.seed}{tag}" if a.backbone == "vitb16" else f"rn18_seed{a.seed}{tag}"))
    os.makedirs(args.save_path, exist_ok=True)
    args.logger = common_utils.create_logger(log_file=os.path.join(args.save_path, "exp_log.log"))
    args.logger.info(json.dumps({k: v for k, v in vars(args).items() if k != "logger"}, indent=2, default=str))
    if not torch.cuda.is_available():
        args.device = "cpu"
    # Their post-training RIVAL10-style explainability eval is not used (RQ2 uses our own
    # maps + CUB part GT) and costs > 20 min; skip it. Training/val/checkpointing unchanged.
    T.eval_model_explainability = lambda *a, **k: None
    T.main(args)


SUFFIX = {"paired": "", "all": "_allconcepts", "values": "_valueconcepts",
           "llm": "_llmconcepts", "llm_nolab": "_llmconcepts_nolab"}  # ablations 2026-10-13, LLM list 2026-10-24


def variant(ds: str, concept_set: str) -> str:
    """Path stem (concept-count ablation 2026-10-13): `<ds>` paired, `<ds><SUFFIX>` otherwise."""
    return ds + SUFFIX[concept_set]


def exp_dir(ds: str, concept_set: str) -> Path:
    return Path(__file__).resolve().parents[1] / f"{ds}_slcbm{SUFFIX[concept_set]}"


def train_skin(a) -> None:
    """Skin-set branch (2026-10-07): identical recipe, dataset swapped in at runtime."""
    import pickle
    ds = a.dataset
    proc = DATA / f"{variant(ds, a.concept_set)}_processed"
    n_concepts = len(json.loads((proc / "attributes.json").read_text())["concepts"])
    image_dir = os.environ["DCBM_SKINCON_DIR" if ds == "skincon" else "DCBM_DERM7PT_DIR"]
    out_root = exp_dir(ds, a.concept_set)
    os.chdir(SLCBM)
    sys.path.insert(0, str(SLCBM))
    sys.argv = ["spss_vl_cbm_train.py",
                "--backbone-name", "open_clip:ViT-B-16-quickgelu", "--backbone-ckpt", str(OPENAI_CACHE),
                "--concept-bank", str(DATA / "concept_banks" / f"multimodal_concept_openai_ViT-B-16_{variant(ds, a.concept_set)}{n_concepts}.pkl"),
                "--dataset", "spss_skin", "--target-dataset", "spss_skin",
                "--universal-seed", str(a.seed), "--exp-name", f"{ds}_openai_vitb16_seed{a.seed}",
                # llm_nolab (2026-10-24): concept loss off (lambda2 = 0), ablation of the CLIP pseudo-labels
                "--loss", "spss", "--lambda1", "1.0", "--lambda2", "0.0" if a.concept_set == "llm_nolab" else "1.0",
                "--lambda3", str(a.lambda3),
                "--lr", "3e-4", "--batch-size", "8", "--epoch", str(a.epochs),
                "--explain-method", "builtin_explain"]
    import torch
    from pcbm.data.cub import load_cub_data
    from utils import common_utils
    cls_names = json.loads((proc / "attributes.json").read_text())["classes"]
    _orig = common_utils.load_dataset

    def _load(args, preprocess, target_class=None):
        if getattr(args, "dataset", None) != "spss_skin":
            return _orig(args, preprocess, target_class)
        bs = args.batch_size
        kw = dict(use_attr=True, no_img=False, batch_size=bs, uncertain_label=False, image_dir=image_dir,
                  resol=224, normalizer=None, n_classes=len(cls_names))
        trainset, train_loader = load_cub_data([str(proc / "train.pkl")], resampling=True, **kw)   # class-balanced sampler
        testset, test_loader = load_cub_data([str(proc / "val.pkl")], resampling=False, **kw)
        idx_to_class = dict(enumerate(cls_names))
        return common_utils.dataset_collection(trainset, testset, {c: i for i, c in idx_to_class.items()},
                                               idx_to_class, train_loader, test_loader)
    common_utils.load_dataset = _load
    import spss_vl_cbm_train as T
    T.load_dataset = _load
    args = T.config()
    args.save_path = str(out_root / f"seed{a.seed}{a.tag}")
    os.makedirs(args.save_path, exist_ok=True)
    args.logger = common_utils.create_logger(log_file=os.path.join(args.save_path, "exp_log.log"))
    args.logger.info(json.dumps({k: v for k, v in vars(args).items() if k != "logger"}, indent=2, default=str))
    if not torch.cuda.is_available():
        args.device = "cpu"
    T.eval_model_explainability = lambda *a, **k: None
    if a.resumable:
        return resumable_main(T, args)
    T.main(args)


def resumable_main(T, args) -> None:
    """T.main's training loop with per-epoch resume state (added 2026-10-07): model + Adam state +
    torch / CUDA / numpy / random RNG states after every epoch, so a chain of short segments runs
    the same updates as one uninterrupted job (sampler and augmentations draw from the restored
    RNG; DataLoader workers = 0). Stops before an epoch that would overrun $SLCBM_TIME_BUDGET (s).
    Writes <save_path>/DONE after the last epoch."""
    import random
    import time
    import numpy as np
    import torch
    t0, budget = time.time(), float(os.environ.get("SLCBM_TIME_BUDGET", "1e9"))
    T.set_random_seed(args.universal_seed)
    T.set_random_seed(args.universal_seed)
    _, _, dataset, ctx = T.load_model_pipeline(args, False)
    model = T.spss_pcbm(ctx.normalizer, ctx.concept_bank, ctx.backbone, args.pooling_type, False,
                        len(dataset.idx_to_class)).to(args.device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.concept_softmax = args.use_concept_softmax
    loss_func = T.spss_loss(lambda1=args.lambda1, lambda2=args.lambda2, lambda3=args.lambda3,
                            log_sapce=args.use_concept_softmax)
    state_p = Path(args.save_path) / "resume_state.pt"
    start = 0
    if state_p.exists():
        st = torch.load(state_p, map_location="cpu", weights_only=False)
        # the saved state holds the trainable weights only (frozen open_clip backbone excluded), so load
        # non-strictly and require that nothing but backbone.* is missing (fix 2026-10-11, jobs 7512584-86)
        res = model.load_state_dict(st["model"], strict=False)
        assert not [k for k in res.missing_keys if not k.startswith("backbone.")] and not res.unexpected_keys, res
        optimizer.load_state_dict(st["optimizer"])
        torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_rng"]); random.setstate(st["py_rng"])
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"])
        start = st["epoch"]
        args.logger.info(f"\t [resume] from epoch {start}")
    last = 0.0
    for epoch in range(start, args.epoch):
        if time.time() - t0 + 1.3 * last > budget:
            args.logger.info(f"\t [segment] stop before epoch {epoch + 1} (time budget)")
            return
        e0 = time.time()
        acc, concept_acc = T.train_one_epoch(dataset.train_loader, model, optimizer, loss_func, args.device)
        args.logger.info("\n\t Epoch.... %d", epoch + 1)
        args.logger.info("\t Train Class Accuracy = {} and Train Concept Accuracy = {}.".format(
            round(acc, 2), round(concept_acc, 2)))
        val_acc, val_concept_acc = T.val_one_epoch(dataset.test_loader, model, args.device)
        args.logger.info("\t Val Class Accuracy = {} and Val Concept Accuracy = {}.".format(
            round(val_acc, 2), round(val_concept_acc, 2)))
        torch.save(model.state_dict(), os.path.join(args.save_path, "trainable_weights.pt"))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1,
                    "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(), "py_rng": random.getstate(),
                    "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None},
                   str(state_p) + ".tmp")
        os.replace(str(state_p) + ".tmp", state_p)
        last = time.time() - e0
    (Path(args.save_path) / "DONE").write_text(str(args.epoch))


if __name__ == "__main__":
    main()
