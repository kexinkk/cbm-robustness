# Robustness Analysis of Concept Bottleneck Models under Image Corruptions

Code, configurations, result files and figures of the master's thesis *Robustness Analysis of
Concept Bottleneck Models under Image Corruptions*, University of Mannheim, 2026.

Author: Kexin Zhang. Supervisors: Prof. Dr.-Ing. Margret Keuper, Katharina Prasse, Mishal Fatima.

![Pipeline](figures/pipeline.png)
*The deployed pipeline shared by the six CBMs (thesis Figure 3.1). The upper row is built once on clean training data and frozen once deployed, so corruption enters only through the input image. The concept set defines the K concepts of the concept bottleneck layer, global or spatially grounded, which hands K activations c to the standardized linear readout. The starred arrow marks the global token that SALF-CBM and SL-CBM also read. The explanation is the top-k cited concepts and the concept and class maps.*

## Overview

A concept bottleneck model (CBM) routes every prediction through named, human-auditable concepts.
Deployed, it meets degraded images, and its explanation is computed from the same degraded input.
The thesis follows ten image corruptions through **six CBMs on one frozen backbone, CLIP ViT-B/16**
(DCBM, LF-CBM, PCBM, SALF-CBM, CFM, SL-CBM) on **four datasets** (ImageNet, CUB-200-2011, SkinCon,
Derm7pt). The deployed pipeline has three frozen stages (encoder, concept bottleneck layer, readout), and every
test image is read clean and in each of 50 corrupted cells (ten corruption types, five severities).

- **RQ1, stage-wise analysis and decomposition (Chapter 4).** Linear probes at the stage boundaries split
  every task-score drop into one term per stage, and the terms sum exactly to the drop. The concept
  bottleneck layer of the global models loses at most 1.3 pp at severity 3 on ImageNet, CUB and SkinCon
  and 2.7 pp on Derm7pt. The loss sits in the encoder on ImageNet (56 to 67 % of the drop) and in the
  clean-fitted readout on CUB and dermoscopy (up to 94 %), and concept supervision moves it into concept
  prediction. Corruption reorders the concept activations rather than destroying them. The explanation
  degrades with the prediction to a class-generic level and gives no warning. How far it is lost ahead
  of the prediction follows how the concept bottleneck layer is built and trained.
- **RQ2, concept stability and the robust subset (Chapter 5).** The per-concept shift $d_k$, estimated
  on a corrupted training pool disjoint from the test images (the spread-normalized $\tilde d_k$ for PCBM
  on CUB), ranks the crop, text and grid concepts of DCBM, LF-CBM, PCBM and SALF-CBM. Their stable
  subsets beat a random subset of the same size at every concept set size. Retrained with each model's
  own head recipe, the stable subset beats the deployed full concept set by 0.7 to 1.3 pp corrupted on
  ImageNet with 22 to 41 % fewer concepts. On CUB, DCBM gains 9.5 pp corrupted and 9.0 pp on unseen
  corruptions at a quarter of the concept set. The sparse-autoencoder dictionary of CFM and the jointly
  trained attribute layer of SL-CBM have no ranking that beats a random subset.
- **RQ3, concept localization under corruption (Chapter 6).** At severity 3 the LeGrad maps of DCBM,
  LF-CBM and PCBM lose 0.12 to 0.18 of their part grounding on CUB, while 39 to 57 % of the
  clean-correct predictions turn wrong. On ImageNet they lose 0.12 to 0.15, against 33 to 38 %. CFM on CUB
  is the exception, since its sparse maps vanish under corruption. On clean images every gradient map
  carries a part signal beyond maps along random directions, while the native maps of SALF-CBM and
  SL-CBM fall below that reference. On Derm7pt the class maps are at chance against pseudo-lesion masks,
  while occlusion shows that the decision relies on the lesion and its border.
- **RQ4, readout recovery (Chapter 7).** The thesis compares three readout-side methods, ordered by the
  data they need. Re-standardization (ReStd) needs unlabelled test images. The Concept Corrector (CR)
  needs clean training images and a corruption simulator. Linear Head Retraining (LHR) needs labelled
  corrupted training images. At severity 3, ReStd closes 0.62 to 0.77 of the readout term on ImageNet and
  CUB for every model except CFM, at no clean cost, and keeps 0.95 to 0.99 of the clean top-5 concepts.
  LHR closes the remaining CUB readout term only by rewriting the explanation. It drops clean accuracy on
  three ImageNet models and does not transfer to unseen corruptions. On the small dermatology sets, CR is
  fitted before deployment without target batches or labels. It recovers up to 13.8 pp of AUROC on
  SkinCon and 12.1 pp on Derm7pt.

![Corruptions](figures/corruption_examples.png)
*Four natural corruptions from ImageNet-C and six sensor corruptions, at severity 3.*

## Layout

```
src/
  cbm/            dcbm/ lfcbm/ pcbm/ salfcbm/ cfm/ slcbm/ (one package per model)
                  families.py + families.yaml (deployed-model registry)
  references/     CLIP zero-shot head and linear probe
  corruptions/    Hendrycks loaders, the six sensor corruptions, corruption_eval, cub_corruption_eval
  loaders/        paths, ImageNet labels, CUB parts, SkinCon and Derm7pt splits, training pools
  metrics/        prediction, concept, CLIP-drift and adaptation metrics
  decomposition/  RQ1 output metrics, probe decomposition, concept matching
  attribution/    RQ3 LeGrad, GradCAM, GAE, TextSpan, patch localization, localization metrics
  recovery/       RQ4 CR ridge, head retrain, recovery layer, pair generation, CONDA, SAR
  common/         CLIP embedding I/O, seeding, run context, metric sinks, cached fits, results registry
experiments/      one directory per experiment: runner(s), config.yaml and our result files
figures/          the two README images
scripts/          data preparation (scripts/data_prep), the Ch 7 control queue (scripts/lpr_controls),
                  generic SLURM templates, checkpoint download
third_party/      DCBM, Label-free-CBM, post-hoc-cbm, CFM, sl-cbm (git submodules)
```

## Setup

The six models pin incompatible library versions, so three environments are used (thesis, App. A).
The CFM and SL-CBM environments receive the corrupted images from the main environment, so all
models see the same pixels.

| Environment | Stack | Runs |
|---|---|---|
| Main | Python 3.11, PyTorch 2.1.2, CUDA 12.1; SAM2 installed without dependency resolution | DCBM (incl. concept set construction), LF-CBM, PCBM, SALF-CBM, CLIP zero-shot and linear probe, corruptions, metrics |
| CFM | PyTorch 2.9.1, OpenCLIP 3.2.0, MMSegmentation 1.2.2 | CFM dense features and SAE activations, LAION-2B CLIP features |
| SL-CBM | Python 3.12, PyTorch 2.6 (CUDA 12.4), OpenCLIP 2.32 | SL-CBM training and feature export |

Main environment:

```bash
git clone --recursive https://github.com/kexinkk/cbm-robustness.git
cd cbm-robustness
conda create -n cbm-robustness python=3.11 -y && conda activate cbm-robustness
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -e . git+https://github.com/openai/CLIP.git
export DCBM_REPO=$PWD/third_party/DCBM LFCBM_REPO=$PWD/third_party/Label-free-CBM
```

The packages are importable as `cbm`, `references`, `corruptions`, `loaders`, `metrics`,
`decomposition`, `attribution`, `recovery` and `common`. The runners put `src/` first on `sys.path`.

Rebuilding a DCBM concept set also needs [SAM2](https://github.com/facebookresearch/sam2), installed
from `third_party/DCBM` without dependency resolution (SAM2 declares a newer PyTorch, but the parts we
use work on 2.1.2):

```bash
pip install "hydra-core>=1.3.2" "iopath>=0.1.10"
pip install -e third_party/DCBM/data/Segments/scripts/utilities/segment_anything_2 --no-deps --no-build-isolation
```

CFM and SL-CBM run in their own environments, built from the forks in `third_party/CFM` and
`third_party/sl-cbm` as their READMEs describe; the forks are driven unedited. The runners that need
them say so in their docstring. Set `CFM_REPO` / `SLCBM_REPO` if the forks live outside `third_party/`.
The SALF-CBM checkpoint-equivalence check also reads the authors' released code
([show-and-tell](https://github.com/itaybenou/show-and-tell)) from `SALFCBM_REPO`; our SALF-CBM
implementation itself is self-contained in `src/cbm/salfcbm/`.

## Datasets

Data is read from `./data` (override with `DCBM_DATA_DIR`; per-dataset overrides `DCBM_IMAGENET_DIR`,
`DCBM_CUB_DIR`, `DCBM_SKINCON_DIR`, `DCBM_DERM7PT_DIR`). No image data is redistributed here; the
experiment directories carry the splits, concept lists and result files.

- **ImageNet-1k** as an image folder, plus the distributed
  [ImageNet-C](https://github.com/hendrycks/robustness) files for motion blur, Gaussian noise, JPEG
  compression and fog (`scripts/data_prep/imagenet_*`).
- **CUB-200-2011** ([download](https://www.vision.caltech.edu/datasets/cub_200_2011/),
  `scripts/data_prep/cub_download.py`).
- **SkinCon** ([SkinCon](https://skincon-dataset.github.io/) concept annotations on
  [Fitzpatrick 17k](https://github.com/mattgroh/fitzpatrick17k) images). Not redistributed; obtain
  images and annotations under their licences, then run `scripts/data_prep/skincon_*`.
- **Derm7pt** ([seven-point checklist dataset](https://derm.cs.sfu.ca/), registration required). Not
  redistributed; then run `scripts/data_prep/derm7pt_*`.

## Corruptions

Ten types at five severities: the four Hendrycks corruptions (motion blur, Gaussian noise, JPEG
compression, fog) and six sensor corruptions (random pixel dropout, salt-and-pepper noise, sparse random
occlusion, patch masking, row/column dropout, structured pixel dropout) in `src/corruptions/sensor_c.py`.
ImageNet uses the distributed ImageNet-C files for the Hendrycks types; CUB and the skin sets have no
distributed corrupted set, so all ten types are generated there (`src/corruptions/cub_corruption_eval.py`).
The sensor ladders were calibrated on PSNR and SSIM against the clean image before any model was
evaluated (`experiments/corruption_baselines`, `experiments/cub_corruption_calibration`,
`experiments/skin_corruption_calibration`). Every generated corruption seeds its generator per image
with the hash of image id, corruption and severity, so run corruption jobs with **`PYTHONHASHSEED=0`**
to reproduce our corrupted images bit for bit.

## Checkpoints

```bash
bash scripts/download_checkpoints.sh            # every set, or e.g. `... imagenet cub skincon`
```

The nine archives of release v1.0 total about 128 MB: one per dataset (`imagenet`, `cub`, `skincon`,
`derm7pt`, and the `cifar10` pilot) with DCBM, LF-CBM and PCBM, `zs_lp` with the CLIP zero-shot and linear-probe
references on every dataset, and `cfm` (with the LAION-2B references), `slcbm`, `salfcbm`. Every
deployed model is registered in `src/cbm/families.yaml`, which the runners read. Deployed is the best
of three seeds on the clean test split; the three-seed spread is in App. B of the thesis. For DCBM we
release the concept embeddings and crop ids, not the crops themselves, which are pieces of the dataset
images. The CFM archive holds the linear heads only; the SAE and backbone weights that compute the CFM
features are the CFM authors' release, linked from the [CFM](https://github.com/kawi19/CFM) repository.

Deployed models (thesis Table 3.3): clean test top-1 (ImageNet, CUB) or AUROC (SkinCon, Derm7pt) in
percent, and the mean over the 50 corrupted cells. All models use CLIP ViT-B/16, and SL-CBM has no
ImageNet model.

| Model | ImageNet clean / corr. | CUB clean / corr. | SkinCon clean / corr. | Derm7pt clean / corr. |
|---|---|---|---|---|
| DCBM | 69.8 / 44.2 | 75.7 / 35.7 | 88.1 / 79.9 | 81.6 / 68.9 |
| LF-CBM | 75.5 / 52.0 | 75.1 / 40.0 | 86.4 / 75.7 | 77.7 / 69.7 |
| PCBM | 72.1 / 48.7 | 77.7 / 49.5 | 86.2 / 77.3 | 79.6 / 71.6 |
| CFM | 78.1 / 52.2 | 76.7 / 49.6 | 82.7 / 72.8 | 76.3 / 58.5 |
| SALF-CBM | 75.0 / 52.7 | 74.6 / 37.5 | 86.3 / 71.1 | 75.7 / 71.0 |
| SL-CBM | – | 60.9 / 37.6 | 86.5 / 81.2 | 83.6 / 75.5 |

The same file registers the CLIP zero-shot and linear-probe references, the LAION-2B rows that CFM is
read against, and the CIFAR-10 pilot models.

## Running

Each directory under `experiments/` holds the runner, its `config.yaml` and our result files. The
runners are restartable: existing outputs are skipped. `scripts/slurm/{extract_gpu,cpu_task}.sbatch`
are generic SLURM templates; set the partition and environment lines for your cluster.

| Thesis | Experiment | Entry point |
|---|---|---|
| Reproduction and deployed models (Ch. 3, App. B) | `{imagenet,cub,skincon,derm7pt}_baseline`, `{imagenet,cub,skincon,derm7pt}_{lfcbm,pcbm}_genericity`, `skincon_pcbm_allconcepts`, `cfm_baseline`, `imagenet_cfm_gate`, `{imagenet,cub,skincon,derm7pt}_salfcbm`, `imagenet_salfcbm_equivalence`, `cub_slcbm`, `{skincon,derm7pt}_slcbm*`, `zs_lp_baseline` | `run.py` / `run_dcbm.py`, `train_lfcbm.py`, `train_pcbm.py`, `run_cfm_heads.py`, `cub_salfcbm/run.py`, `imagenet_salfcbm/train_vit.py`, `cub_slcbm/train_slcbm.py` (SL-CBM env), `run_zs_lp.py` |
| Corruption calibration (Ch. 3, App. C) | `corruption_baselines`, `cub_corruption_calibration`, `skin_corruption_calibration` | `run.py` |
| Corrupted cells and features | `{imagenet,cub,skincon,derm7pt}_c_propagation`, `cfm_features`, `salfcbm_cells` | `run_cell.py`, `embed_corrupted_test.py`, `cfm_features/extract.py` (CFM env) |
| RQ1 stage-wise analysis and decomposition (Ch. 4, App. D) | `{imagenet,cub,skincon,derm7pt}_failure_analysis`, `concept_rank_shift_xfamily`, `concept_topk_stability`, `encoder_cosine_xdataset`, `gt_explanation_loss`, `concept_loss_clean_correct`, `imagenet_probe_pool_ablation`, `concept_bank_control` | `cub_failure_analysis/run_failure_analysis.py --exp-dir experiments/<ds>_failure_analysis --family <model> --part {output,decomp}`, `run.py`, `run_gt_explanation.py`, `run_concept_loss.py` |
| RQ2 concept stability and robust subset (Ch. 5, App. E) | `pruned_concepts_retrain_xfamily`, `imagenet_pruned_bank_deployed_retrain`, `imagenet_pruned_concepts_family_retrain`, `cub_pruned_head_protocols`, `imagenet_pruned_valpool_refit`, `protocol_kdagger_table`, `imagenet_loco_bestk`, `imagenet_dk_disjoint_pool`, `imagenet_dk_rank_agreement`, `imagenet_stability_gate`, `imagenet_shift_aware_head`, `{imagenet,cub,skincon,derm7pt}_concept_shift_robust_set`, `{imagenet,cub,skincon,derm7pt}_cfm_genericity`, `cub_pcbm_dkn_consistency`, `imagenet_crop_quality_dk`, `dk_zero_out_sweep` | `pruned_concepts_retrain_xfamily/run.py --phase {dk,train}`, `run_feature.py`, `run_dkn.py`, `aggregate_dkd.py`, `aggregate_six.py`; ImageNet DCBM `imagenet_pruned_bank_deployed_retrain/run.py --phase {train,eval,summarize}`; figures `imagenet_pruned_bank_deployed_retrain/paper_figures.py --disjoint`, `pruned_concepts_retrain_xfamily/cub_genericity_figure.py --disjoint` |
| RQ3 concept localization (Ch. 6, App. F) | `concept_localization`, `cub_concept_localization`, `cub_part_centred_maps`, `derm7pt_lesion_occlusion`, `derm7pt_mask_reaudit`, `skin_lesion_grounding` | `concept_localization/run_maps_legrad.py --dataset <ds> --family <model>`, `run_maps_{salfcbm,cfm,slcbm}.py` (native maps; CFM / SL-CBM env), `compute_metrics.py`, `ch6_loss_tables.py`, `prior_sauc_check.py` / `derm7pt_prior_check.py` (prior-map floor) |
| RQ4 readout recovery (Ch. 7, App. G) | `post_hoc_adaptation_xfamily`, `post_hoc_adaptation`, `small_data_recovery`, `tta_conda_robust`, `corrupted_concept_bank`, `bank_copies` | `run_recovery_xfamily.py --dataset <ds> --family <model>`, `run_conda_xfamily.py`, `restd_batch_sweep.py` / `restd_batch_plot.py` (ReStd batch size), `scripts/lpr_controls/run_controls.sh` (LHR / CR controls), `small_data_recovery/run.py` |
| CIFAR-10 pilot (not reported in the thesis) | `cifar10_baseline`, `cifar10_c_propagation`, `cifar10_{lfcbm,pcbm}_genericity`, `cifar10_test_time_restandardization` | `run.py`, `run_cell.py` |

Naming in the code and result files: `lpr` is the method the thesis calls LHR. Concept-set arms are
`dkd<K>` for the thesis's $d_k$ on the corrupted training pool, `dknd<K>` for its spread-normalized
$\tilde d_k$, `dk<K>` / `dkn<K>` for the test-split estimates of App. E, and `rand<K>` for a random subset.

The corrupted-train cells used by the disjoint-pool $d_k$, LOCO and the recovery fits are read from
`data/train_cells/<dataset>/` (override with `CBM_TRAIN_CELL_ROOT`). They are written by
`experiments/cfm_features`, `experiments/imagenet_dk_disjoint_pool/embed_train_pool.py` and
`experiments/cub_lfcbm_genericity/embed_corrupted_test.py --split train`.

## Related repository

[cbm-in-the-wild](https://github.com/kexinkk/cbm-in-the-wild) holds the code of the paper *Concept
Bottleneck Models in the Wild: Assessing Interpretability under Image Corruptions*, a subset of this
thesis (DCBM, LF-CBM and PCBM on ImageNet and CUB), presented at the NeurIPS 2026 workshops *Trustworthy
AI for Good* and *Self-Evolving Diversity-Driven Search for Robust AI Systems*. Its experiments are included here.

## Citation

```bibtex
@mastersthesis{zhang2026cbmrobustness,
  title  = {Robustness Analysis of Concept Bottleneck Models under Image Corruptions},
  author = {Zhang, Kexin},
  school = {University of Mannheim},
  year   = {2026}
}
```

## Acknowledgements

This code builds on [DCBM](https://github.com/KathPra/DCBM),
[Label-free CBM](https://github.com/Trustworthy-ML-Lab/Label-free-CBM),
[Post-hoc CBM](https://github.com/mertyg/post-hoc-cbm), [CFM](https://github.com/kawi19/CFM) and
[SL-CBM](https://github.com/Uzukidd/sl-cbm) (all in `third_party/`), and on
[SALF-CBM](https://github.com/itaybenou/show-and-tell), [CLIP](https://github.com/openai/CLIP),
[OpenCLIP](https://github.com/mlfoundations/open_clip), [SAM2](https://github.com/facebookresearch/sam2),
[LeGrad](https://github.com/WalBouss/LeGrad), [CONDA](https://github.com/jihyechoi77/CONDA) and
[ImageNet-C](https://github.com/hendrycks/robustness). The experiments were run on bwHPC resources.

Released under the MIT license.
