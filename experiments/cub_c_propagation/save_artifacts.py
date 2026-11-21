"""Save the deployed CUB-200 DCBM artifacts for corruption evaluation.

Rebuilds ONE model with the best-val cell from the cub_baseline sweep
(K=1024, λ1=1e-4, lr=1e-4, seed=0; experiments/cub_baseline/summary.json →
mean test 0.7562 ± 0.0013) and persists the deployed CBM to::

    data/checkpoints/cub_baseline/{linear_head.pt, centroids.pt,
                                   scaler.pkl, manifest.json}

This is the exact mechanism the ImageNet / CIFAR-RN50 propagation stages use
(cf. experiments/cifar10_rn50_c_propagation/save_artifacts.py): the corruption
cells load the deployed bank+head via `persistence.load_cbm_artifacts` — they do
NOT rebuild from config at eval time. So this MUST run once before the propagation
array (and before the selection and recovery runs, which read the same checkpoint).

Skip-if-exists: no-op when manifest.json already present.

The concept bank is rebuilt deterministically from the frozen upstream artifacts
(segcrop_CUB_200_2011_SAM2_CLIP-ViT-B16.torch + subsets/CUB/CUB_rand_30.txt); this
does NOT regenerate any embeddings/segments/subsets — it only reads them and fits
the K-means bank + linear head, then saves the resulting deployed CBM.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402

BASELINE_DIR = CHECKPOINT_DIR / "cub_baseline"
DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))

# Best-val cell from experiments/cub_baseline.
BEST_N_CLUSTERS = 1024
BEST_LAMBDA = 1e-4
BEST_LR = 1e-4
BEST_SEED = 0


def _baseline_cfg() -> dict:
    """Read the frozen cub_baseline config so bank-build hyperparams (concept
    subset, clustering, centroid method, batch size, …) match the reproduced
    baseline exactly. Only the sweep grid is unused here.
    """
    with open(REPO_ROOT / "experiments" / "cub_baseline" / "config.yaml") as f:
        return yaml.safe_load(f)


def main() -> None:
    if (BASELINE_DIR / "manifest.json").exists():
        print(f"[save_artifacts] already exists: {BASELINE_DIR}")
        m = load_cbm_artifacts(BASELINE_DIR)["manifest"]
        print(f"  K={m['n_clusters']} D={m['clip_dim']} "
              f"test_acc={m.get('test_accuracy', '?')}")
        return

    from cbm.dcbm.bridge import build_cbm, evaluate_split
    from cbm.dcbm.persistence import save_cbm_artifacts
    from common.seeding import set_all_seeds

    cfg = _baseline_cfg()
    seed = BEST_SEED
    set_all_seeds(seed)

    cbm = build_cbm(cfg=cfg, seed=seed, dcbm_repo=DCBM_REPO)

    segment_path = str(DCBM_REPO / "data" / "Segments") + "/"
    subsets_path = str(DCBM_REPO / "data" / "Embeddings" / "subsets")

    cbm.load_concepts(
        segment_path=segment_path,
        segmentation_technique=cfg["segmentation_technique"],
        concept_name=cfg["concept_name"],
        selected_image_concepts=subsets_path,
        concept_per_class=cfg["concept_per_class"],
        crop=cfg["crop"],
    )
    cbm.cluster_image_concepts(
        clustering_method=cfg["cluster_method"],
        n_clusters=BEST_N_CLUSTERS,
    )
    cbm.centroid_concepts(centroid_method=cfg["centroid_method"])
    cbm.preprocess_data(type_="standard", label_type=cfg["one_hot"])

    set_all_seeds(seed)
    cbm.train(
        num_epochs=cfg["epochs"],
        lambda_1=BEST_LAMBDA,
        lr=BEST_LR,
        device=cfg["device"],
        batch_size=cfg["batch_size"],
        project="cub-save-best",
        to_print=False,
        early_stopping_patience=cfg["early_stopping_patience"],
        one_hot=cfg["one_hot"],
        use_wandb=cfg["use_wandb"],
    )

    val = evaluate_split(
        cbm, cbm.X_val, cbm.y_val,
        device=cfg["device"], batch_size=cfg["batch_size"], one_hot=cfg["one_hot"],
    )
    test = evaluate_split(
        cbm, cbm.X_test, cbm.y_test,
        device=cfg["device"], batch_size=cfg["batch_size"], one_hot=cfg["one_hot"],
    )
    print(f"[save_artifacts] val={val['accuracy']:.4f} test={test['accuracy']:.4f}")

    save_cbm_artifacts(
        cbm, BASELINE_DIR,
        manifest={
            "n_clusters": BEST_N_CLUSTERS,
            "lambda_1": BEST_LAMBDA,
            "lr": BEST_LR,
            "seed": seed,
            "test_accuracy": test["accuracy"],
            "val_accuracy": val["accuracy"],
            "model_name": cfg["model_name"],
        },
    )
    print(f"[save_artifacts] wrote {BASELINE_DIR}")


if __name__ == "__main__":
    main()
