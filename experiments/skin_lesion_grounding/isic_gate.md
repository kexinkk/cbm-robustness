# ISIC-2017 gate: Derm7pt global models on ISIC-2017 test (clean, 2026-10-30)

ISIC-2017 test n = 600 (117 melanoma); embedded as the Derm7pt test cells (Resize(256)+CenterCrop(224), CLIP ViT-B/16). AUROC melanoma vs rest. Gate: AUROC_ISIC - 0.5 >= 0.8 x (AUROC_Derm7pt - 0.5).

| model | AUROC ISIC | AUROC Derm7pt (tab:models) | recomputed | threshold | gate | ISIC, full-image preprocess (secondary) |
|---|---|---|---|---|---|---|
| dcbm | 0.489 | 0.816 | 0.816 | 0.753 | fail | 0.515 |
| lfcbm | 0.548 | 0.777 | 0.777 | 0.722 | fail | 0.569 |
| pcbm | 0.502 | 0.796 | 0.796 | 0.737 | fail | 0.519 |

No ISIC localization was run; the author decides whether (a) proceeds.
