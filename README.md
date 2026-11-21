# Concept Bottleneck Models in the Wild: Assessing Interpretability under Image Corruptions

Paper on **[arXiv](https://arxiv.org/abs/XXXX.XXXXX)** (link coming soon).

**Accepted at the Trustworthy AI for Good and the Self-Evolving Diversity-Driven Search for Robust AI Systems workshops, NeurIPS 2026.**

Authors: Kexin Zhang, Katharina Prasse, Mishal Fatima, Margret Keuper (University of Mannheim)

![Pipeline](figures/pipeline.png)

## Overview

Concept Bottleneck Models (CBMs) route every prediction through named, human-auditable
concepts. Deployed, they face sensor noise, blur, weather and dead pixels, yet CBMs have so
far been evaluated on clean data only. We follow ten image corruptions through three CBMs
(DCBM, Label-free CBM, Post-hoc CBM) on a frozen CLIP ViT-B/16, on ImageNet and CUB, and find:

- **Corruption hurts all three CBMs.** Accuracy drops by up to 66 points on ImageNet and 72 on CUB, depending on corruption type and severity. Gaussian noise is harshest for every model on both datasets. The mildest corruption is patch masking on ImageNet; on CUB it is fog for DCBM and structured dropout for LF-CBM and PCBM.
- **Corruption reorders concepts.** The CLIP embedding direction is largely preserved (cosine $\geq 0.59$), yet the concept activation vector is reordered and the top-1 activated concept changes in 70–100% of images.
- **Concepts differ in robustness, and the robust ones can be found.** A per-concept shift score $d_k$ ranks concepts consistently across corruptions. A head retrained with the model's own recipe on the most stable concepts only is above the deployed full-set head on corrupted images over a plateau of set sizes, for all three models on both datasets: by 0.5–1.1 points on ImageNet (at a clean cost of 0.3–0.5) and by 1.7–9.2 points on CUB. A random subset of the same size never is.

![Corruptions](figures/corruption_examples.png)
*Four natural corruptions from ImageNet-C and six sensor corruptions, at severity 3.*

## Setup

```bash
git clone --recursive https://github.com/kexinkk/cbm-robustness.git
cd cbm-robustness
conda create -n cbm-robustness python=3.11 -y && conda activate cbm-robustness
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -e . git+https://github.com/openai/CLIP.git
export DCBM_REPO=$PWD/third_party/DCBM LFCBM_REPO=$PWD/third_party/Label-free-CBM
```

Datasets are read from `./data` (override with `DCBM_DATA_DIR`): ImageNet-1k, CIFAR-10 and
CUB-200-2011 as image folders (`scripts/data_prep/cub_download.py` fetches CUB), and the
distributed [ImageNet-C / CIFAR-10-C](https://github.com/hendrycks/robustness) files for motion
blur, Gaussian noise, JPEG compression and fog. The six sensor corruptions are generated on the
fly (`src/corruptions/sensor_c.py`); CUB has no distributed CUB-C, so all ten
corruptions are synthesised there (`src/corruptions/cub_corruption_eval.py`). Run corruption
jobs with `PYTHONHASHSEED=0` so their per-image masks match ours. Rebuilding a DCBM concept bank
also needs [SAM2](https://github.com/facebookresearch/sam2), installed from `third_party/DCBM`.

## Checkpoints

```bash
bash scripts/download_checkpoints.sh   # ~40 MB from the GitHub releases, unpacked in place
```

| Model (CLIP ViT-B/16) | Concepts | Clean top-1 accuracy (%) |
|---|---|---|
| ImageNet DCBM | 2048 SAM2-crop medoids | 69.77 |
| ImageNet Label-free CBM | 4589 text concepts | 75.48 |
| ImageNet Post-hoc CBM | 4589 text concepts | 72.04 |
| CUB DCBM | 1024 SAM2-crop medoids | 75.75 |
| CUB Label-free CBM | 329 text concepts | 75.13 |
| CUB Post-hoc CBM | 112 attribute CAVs | 77.67 |
| Zero-shot CLIP / linear probe | none | 68.3 / 79.7 (ImageNet), 55.4 / 81.4 (CUB) |

CIFAR-10 models are included. Deployed is the best of three seeds on the clean test split.
For DCBM we release the concept embeddings and crop ids, not the crops themselves, which are
pieces of ImageNet / CUB images. Every deployed model is registered in
`src/cbm/families.yaml`, which the selection and head-protocol runners read.

## Running

Each directory under `experiments/` holds the runner, its `config.yaml` and our result files.

| Paper | Experiment | Entry point |
|---|---|---|
| DCBM reproduction | `imagenet_baseline`, `cub_baseline` | `scripts/data_prep/{imagenet,cub}_*` (bank), then `run.py` |
| LF-CBM and PCBM models | `{imagenet,cub}_{lfcbm,pcbm}_genericity` | `train_lfcbm.py`, `train_pcbm.py --bank mmL` (ImageNet) / `--bank cav_attr` (CUB) |
| Corruption calibration | `corruption_baselines`, `cub_corruption_calibration` | `run.py` |
| Stage-wise propagation (Section 3, Appendix) | `{imagenet,cub}_c_propagation`, `{imagenet,cub}_{lfcbm,pcbm}_genericity` | `run_cell.py --task-id 0..49`, `embed_corrupted_test.py` (CUB), `run_propagation.py` |
| Per-concept shift $d_k$ | `imagenet_concept_shift_robust_set`, `imagenet_{lfcbm,pcbm}_genericity`, `pruned_concepts_retrain_xfamily` (CUB) | `run.py`, `run_concept_shift.py`, `run.py --phase dk` |
| Concept selection, head retrained (Section 4: figure and plateau table) | ImageNet: `imagenet_pruned_bank_deployed_retrain` (DCBM), `imagenet_pruned_concepts_family_retrain` (LF-CBM, PCBM); CUB: `pruned_concepts_retrain_xfamily` | ImageNet: `run.py --phase {train,eval,summarize}`, then `paper_figures.py`; CUB: `run.py`, `aggregate.py`, `cub_genericity_figure.py` |
| Relative shift $\tilde d_k$ for PCBM on CUB | `pruned_concepts_retrain_xfamily`, `cub_pcbm_dkn_consistency` | `run_dkn.py`, `aggregate.py` |
| Head protocols (Appendix: zero-out, $L_2$ refit, own-penalty refit, retrain) | `cub_pruned_head_protocols`, `imagenet_pruned_valpool_refit`, `imagenet_dk_zero_out`, `dk_zero_out_sweep`, `protocol_kdagger_table` | `run.py`, `run_l2_sweep.py`, `run_reg_sweep.py`, `build_table.py` |
| Three estimates of $d_k$ (test split, disjoint pool, LOCO) | `imagenet_dk_disjoint_pool`, `imagenet_loco_bestk`, `pruned_concepts_retrain_xfamily` (CUB arms `dkd<K>`, `loco_<c>_<K>`) | `embed_train_pool.py`, `compute_dk.py`, `score.py`, `aggregate.py` |
| Zero-shot and linear-probe references | `zs_lp_baseline` | `run_zs_lp.py --dataset {imagenet,cub}` |
| DCBM case study: capacity and crop geometry | `imagenet_concept_shift_robust_set`, `imagenet_crop_quality_dk` | `ablation_capacity_matched.py`, `run.py`, `run_causal.py` |

The retrain runners are resumable: each call trains until a wall budget (`TRAIN_DEADLINE`
for DCBM, `TIME_BUDGET_S` for LF-CBM/PCBM), and rerunning the same command continues.

```bash
python experiments/imagenet_pruned_bank_deployed_retrain/run.py --phase train --arm dk1200 --seed 0
python experiments/imagenet_pruned_bank_deployed_retrain/run.py --phase eval        # then --phase summarize
python experiments/imagenet_pruned_concepts_family_retrain/run.py --family lfcbm --arm dk3600 --seed 0
python experiments/pruned_concepts_retrain_xfamily/run.py --phase dk --ds cub                 # d_k grids + deployed reference
python experiments/pruned_concepts_retrain_xfamily/run.py --phase train --ds cub --family dcbm --only dk128:0
python experiments/pruned_concepts_retrain_xfamily/aggregate.py
```

The disjoint-pool and LOCO estimates of $d_k$ read corrupted copies of training images from
`data/train_cells/<dataset>/` (override with `CBM_TRAIN_CELL_ROOT`), written by
`experiments/imagenet_dk_disjoint_pool/embed_train_pool.py` (ImageNet) and
`experiments/cub_lfcbm_genericity/embed_corrupted_test.py --split train` (CUB).

The paper figures are in `figures/`; `paper_figures.py`, `cub_genericity_figure.py` and
`dk_zero_out_sweep/figure.py` redraw the selection figures from the result files.

## Citation

```bibtex
@article{zhang2026cbmwild,
  title   = {Concept Bottleneck Models in the Wild: Assessing Interpretability under Image Corruptions},
  author  = {Zhang, Kexin and Prasse, Katharina and Fatima, Mishal and Keuper, Margret},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [DCBM](https://github.com/KathPra/DCBM),
[Label-free CBM](https://github.com/Trustworthy-ML-Lab/Label-free-CBM),
[Post-hoc CBM](https://github.com/mertyg/post-hoc-cbm) (all in `third_party/`),
[CLIP](https://github.com/openai/CLIP), [SAM2](https://github.com/facebookresearch/sam2),
[ImageNet-C](https://github.com/hendrycks/robustness) and [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/).
Released under the MIT license.
