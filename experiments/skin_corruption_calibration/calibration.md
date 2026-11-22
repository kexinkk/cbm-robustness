# Skin corruption calibration check (E15, 2026-10-30)

PSNR / SSIM vs clean (data_range=255, channel_axis=2), mean ± std per cell, on the exact cached cell pixels
(`data/concept_localization_px/<ds>/`). CUB = `experiments/cub_corruption_calibration/summary.json` (500 imgs).
Corridor rule (operational form of the CUB check): sensor sev1 PSNR 22–28, sev5 PSNR 11–14, monotone; natural
(fixed Hendrycks-ImageNet params) within ±3 dB of the CUB cell at every severity, monotone. SSIM beside CUB;
|ΔSSIM| > 0.15 is listed as a flag only (CUB itself passed with sev5 SSIM 0.09–0.75).

## SkinCon (n = 500 of 646 test; labels {'malignant': 74, 'non_malignant': 426})

| corruption | s1 PSNR | s1 SSIM | s2 PSNR | s2 SSIM | s3 PSNR | s3 SSIM | s4 PSNR | s4 SSIM | s5 PSNR | s5 SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| motion_blur | 30.1±3.6 (25.0) | 0.81±0.08 (0.81) | 27.9±3.5 (22.7) | 0.73±0.11 (0.72) | 26.1±3.6 (20.9) | 0.68±0.12 (0.64) | 24.7±3.6 (19.6) | 0.64±0.13 (0.59) | 23.9±3.6 (19.0) | 0.62±0.14 (0.56) |
| gaussian_noise | 22.1±0.2 (22.2) | 0.34±0.10 (0.43) | 18.7±0.2 (18.8) | 0.21±0.08 (0.31) | 15.4±0.2 (15.5) | 0.12±0.06 (0.21) | 12.7±0.2 (12.9) | 0.07±0.04 (0.14) | 10.4±0.2 (10.5) | 0.04±0.02 (0.09) |
| jpeg_compression | 32.0±2.4 (30.3) | 0.83±0.05 (0.89) | 31.0±2.3 (29.2) | 0.79±0.06 (0.86) | 30.3±2.2 (28.6) | 0.77±0.06 (0.85) | 28.7±1.9 (27.0) | 0.71±0.07 (0.80) | 27.1±1.7 (25.6) | 0.66±0.08 (0.75) |
| fog | 15.8±1.8 (15.3) | 0.77±0.06 (0.74) | 14.8±1.9 (14.4) | 0.72±0.07 (0.68) | 14.2±1.9 (13.6) | 0.67±0.07 (0.63) | 14.1±1.7 (13.5) | 0.65±0.07 (0.61) | 13.6±1.5 (13.1) | 0.59±0.07 (0.55) |
| random_pixel_dropout | 25.2±1.6 (26.0) | 0.76±0.05 (0.81) | 20.4±1.6 (21.3) | 0.47±0.10 (0.59) | 16.7±1.5 (17.6) | 0.26±0.11 (0.40) | 14.0±1.5 (14.9) | 0.16±0.09 (0.29) | 11.7±1.5 (12.6) | 0.11±0.08 (0.22) |
| salt_and_pepper | 25.3±0.4 (25.1) | 0.76±0.04 (0.80) | 20.5±0.3 (20.3) | 0.47±0.07 (0.54) | 16.8±0.3 (16.7) | 0.22±0.07 (0.31) | 14.1±0.3 (14.0) | 0.11±0.05 (0.19) | 11.9±0.3 (11.7) | 0.06±0.03 (0.12) |
| sparse_random_occlusion | 22.4±1.7 (23.4) | 0.96±0.01 (0.96) | 18.5±1.7 (19.5) | 0.91±0.01 (0.92) | 15.6±1.6 (16.5) | 0.83±0.01 (0.84) | 13.2±1.6 (14.1) | 0.70±0.02 (0.72) | 11.2±1.6 (12.1) | 0.56±0.03 (0.59) |
| patch_masking | 22.3±2.6 (23.7) | 0.97±0.00 (0.97) | 18.4±2.6 (19.6) | 0.94±0.00 (0.94) | 15.1±2.1 (16.3) | 0.88±0.00 (0.88) | 12.5±2.0 (13.7) | 0.79±0.01 (0.79) | 10.2±1.7 (11.4) | 0.66±0.01 (0.66) |
| row_column_dropout | 22.7±1.6 (23.6) | 0.90±0.02 (0.91) | 18.2±1.6 (19.2) | 0.74±0.03 (0.77) | 15.2±1.6 (16.1) | 0.55±0.05 (0.61) | 12.9±1.6 (13.8) | 0.35±0.07 (0.43) | 11.2±1.6 (12.1) | 0.22±0.07 (0.30) |
| structured_pixel_dropout | 23.2±1.6 (24.1) | 0.54±0.10 (0.65) | 20.2±1.5 (21.1) | 0.40±0.11 (0.53) | 17.2±1.5 (18.1) | 0.25±0.11 (0.39) | 14.2±1.5 (15.1) | 0.16±0.09 (0.29) | 11.2±1.5 (12.1) | 0.10±0.07 (0.20) |

Cells: skin mean±std (CUB mean).

**Verdict.** 6 PSNR-corridor exception(s) on SkinCon; no SSIM flags vs CUB.

Exceptions:

- motion_blur s1: PSNR 30.1 vs CUB 25.0 (d=+5.1 dB)
- motion_blur s2: PSNR 27.9 vs CUB 22.7 (d=+5.2 dB)
- motion_blur s3: PSNR 26.1 vs CUB 20.9 (d=+5.3 dB)
- motion_blur s4: PSNR 24.7 vs CUB 19.6 (d=+5.0 dB)
- motion_blur s5: PSNR 23.9 vs CUB 19.0 (d=+4.9 dB)
- patch_masking s5: PSNR 10.2 outside [11, 14]

## Derm7pt (n = 395 of 395 test; labels {'melanoma': 101, 'non_melanoma': 294})

| corruption | s1 PSNR | s1 SSIM | s2 PSNR | s2 SSIM | s3 PSNR | s3 SSIM | s4 PSNR | s4 SSIM | s5 PSNR | s5 SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| motion_blur | 30.8±2.7 (25.0) | 0.84±0.05 (0.81) | 28.3±2.6 (22.7) | 0.78±0.07 (0.72) | 26.1±2.6 (20.9) | 0.72±0.08 (0.64) | 24.3±2.5 (19.6) | 0.68±0.09 (0.59) | 23.3±2.6 (19.0) | 0.66±0.10 (0.56) |
| gaussian_noise | 22.3±0.3 (22.2) | 0.33±0.07 (0.43) | 19.0±0.4 (18.8) | 0.20±0.05 (0.31) | 15.9±0.5 (15.5) | 0.11±0.04 (0.21) | 13.2±0.5 (12.9) | 0.06±0.02 (0.14) | 10.7±0.3 (10.5) | 0.04±0.01 (0.09) |
| jpeg_compression | 32.4±1.6 (30.3) | 0.84±0.03 (0.89) | 31.2±1.5 (29.2) | 0.81±0.03 (0.86) | 30.5±1.5 (28.6) | 0.79±0.04 (0.85) | 28.9±1.3 (27.0) | 0.73±0.05 (0.80) | 27.3±1.2 (25.6) | 0.68±0.06 (0.75) |
| fog | 14.3±2.1 (15.3) | 0.78±0.05 (0.74) | 13.3±2.2 (14.4) | 0.73±0.05 (0.68) | 12.5±2.0 (13.6) | 0.68±0.06 (0.63) | 12.4±1.9 (13.5) | 0.66±0.06 (0.61) | 12.0±1.9 (13.1) | 0.59±0.06 (0.55) |
| random_pixel_dropout | 23.5±1.9 (26.0) | 0.73±0.05 (0.81) | 18.8±1.9 (21.3) | 0.43±0.09 (0.59) | 15.1±1.9 (17.6) | 0.21±0.10 (0.40) | 12.4±1.9 (14.9) | 0.13±0.08 (0.29) | 10.1±1.9 (12.6) | 0.09±0.06 (0.22) |
| salt_and_pepper | 24.8±0.6 (25.1) | 0.77±0.03 (0.80) | 20.0±0.5 (20.3) | 0.48±0.05 (0.54) | 16.3±0.5 (16.7) | 0.22±0.04 (0.31) | 13.6±0.5 (14.0) | 0.10±0.03 (0.19) | 11.4±0.5 (11.7) | 0.05±0.02 (0.12) |
| sparse_random_occlusion | 21.0±2.2 (23.4) | 0.96±0.00 (0.96) | 17.1±2.1 (19.5) | 0.91±0.01 (0.92) | 14.1±2.0 (16.5) | 0.82±0.01 (0.84) | 11.7±1.9 (14.1) | 0.70±0.02 (0.72) | 9.7±1.9 (12.1) | 0.55±0.02 (0.59) |
| patch_masking | 21.4±3.3 (23.7) | 0.97±0.00 (0.97) | 17.8±3.3 (19.6) | 0.94±0.00 (0.94) | 14.7±2.9 (16.3) | 0.88±0.00 (0.88) | 12.3±2.6 (13.7) | 0.79±0.00 (0.79) | 10.0±2.4 (11.4) | 0.66±0.01 (0.66) |
| row_column_dropout | 21.1±2.1 (23.6) | 0.89±0.01 (0.91) | 16.6±1.9 (19.2) | 0.73±0.03 (0.77) | 13.6±1.9 (16.1) | 0.53±0.05 (0.61) | 11.2±1.9 (13.8) | 0.33±0.06 (0.43) | 9.6±1.9 (12.1) | 0.20±0.06 (0.30) |
| structured_pixel_dropout | 21.6±1.9 (24.1) | 0.49±0.10 (0.65) | 18.6±1.9 (21.1) | 0.35±0.10 (0.53) | 15.6±1.9 (18.1) | 0.20±0.10 (0.39) | 12.6±1.9 (15.1) | 0.13±0.08 (0.29) | 9.5±1.9 (12.1) | 0.08±0.06 (0.20) |

Cells: skin mean±std (CUB mean).

**Verdict.** 14 PSNR-corridor exception(s) on Derm7pt; 7 SSIM flag(s) vs CUB.

Exceptions:

- motion_blur s1: PSNR 30.8 vs CUB 25.0 (d=+5.8 dB)
- motion_blur s2: PSNR 28.3 vs CUB 22.7 (d=+5.6 dB)
- motion_blur s3: PSNR 26.1 vs CUB 20.9 (d=+5.2 dB)
- motion_blur s4: PSNR 24.3 vs CUB 19.6 (d=+4.7 dB)
- motion_blur s5: PSNR 23.3 vs CUB 19.0 (d=+4.3 dB)
- random_pixel_dropout s5: PSNR 10.1 outside [11, 14]
- [SSIM flag] random_pixel_dropout s2: SSIM 0.43 vs CUB 0.59
- [SSIM flag] random_pixel_dropout s3: SSIM 0.21 vs CUB 0.40
- [SSIM flag] random_pixel_dropout s4: SSIM 0.13 vs CUB 0.29
- sparse_random_occlusion s1: PSNR 21.0 outside [22, 28]
- sparse_random_occlusion s5: PSNR 9.7 outside [11, 14]
- patch_masking s1: PSNR 21.4 outside [22, 28]
- patch_masking s5: PSNR 10.0 outside [11, 14]
- row_column_dropout s1: PSNR 21.1 outside [22, 28]
- row_column_dropout s5: PSNR 9.6 outside [11, 14]
- structured_pixel_dropout s1: PSNR 21.6 outside [22, 28]
- structured_pixel_dropout s5: PSNR 9.5 outside [11, 14]
- [SSIM flag] structured_pixel_dropout s1: SSIM 0.49 vs CUB 0.65
- [SSIM flag] structured_pixel_dropout s2: SSIM 0.35 vs CUB 0.53
- [SSIM flag] structured_pixel_dropout s3: SSIM 0.20 vs CUB 0.39
- [SSIM flag] structured_pixel_dropout s4: SSIM 0.13 vs CUB 0.29

CUB under the same rule: all 50 cells pass.
