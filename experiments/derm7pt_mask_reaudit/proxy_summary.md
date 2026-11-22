# Derm7pt mask re-audit, Part 2: Otsu under-coverage proxy (2026-11-15)

**Proxy, not ground truth.** Lesion estimate = Otsu on darkness 255 - mean RGB, central 80 % of the frame (rows/cols 22..201), largest 8-connected component, holes filled. Dark-pixel estimate fails on light lesions, dark skin, hair and dark vignetting; the visual audit (sheets/, audit_template.csv `visual`) is the reference.

Population: 310 kept SAM2 masks (69 melanoma). Per image: IoU(SAM2, Otsu); under-coverage = share of the Otsu estimate outside the SAM2 mask; over-coverage = share of the SAM2 mask outside the Otsu estimate (SAM2 pixels outside the central 80 % always count as over-coverage).

| quantity | q10 | q25 | median | q75 | q90 | mean |
|---|---|---|---|---|---|---|
| IoU(SAM2, Otsu) | 0.302 | 0.516 | 0.745 | 0.873 | 0.926 | 0.669 |
| under-coverage | 0.003 | 0.021 | 0.112 | 0.393 | 0.615 | 0.224 |
| over-coverage | 0.001 | 0.014 | 0.075 | 0.228 | 0.535 | 0.176 |
| SAM2 mask fraction | 0.109 | 0.175 | 0.246 | 0.333 | 0.631 | 0.299 |
| Otsu estimate fraction | 0.107 | 0.183 | 0.289 | 0.400 | 0.495 | 0.295 |

| under-coverage | kept images | melanoma | other |
|---|---|---|---|
| > 0.25 | 104 / 310 | 33 | 71 |
| > 0.5 | 46 / 310 | 20 | 26 |

Kept images with an empty Otsu estimate: 0.

## Mask fraction of the frame, mean over the 310 kept images (Part 3 variants)

| variant | mask fraction | bounding-box fraction (condition d) |
|---|---|---|
| sam2 | 0.299 | 0.424 |
| dil12 | 0.444 | 0.542 |
| dil24 | 0.583 | 0.667 |
| union | 0.368 | 0.514 |
| otsu | 0.295 | 0.432 |

## Twenty kept images with the highest under-coverage

| idx | id | label | under | IoU | over | Otsu frac |
|---|---|---|---|---|---|---|
| 191 | case0801 | melanoma | 0.994 | 0.002 | 0.997 | 0.162 |
| 321 | case0197 | non_melanoma | 0.993 | 0.001 | 0.999 | 0.072 |
| 132 | case0251 | non_melanoma | 0.988 | 0.003 | 0.996 | 0.099 |
| 4 | case0042 | non_melanoma | 0.983 | 0.007 | 0.988 | 0.181 |
| 375 | case0806 | melanoma | 0.976 | 0.001 | 0.998 | 0.046 |
| 329 | case0272 | non_melanoma | 0.949 | 0.008 | 0.991 | 0.048 |
| 273 | case0817 | melanoma | 0.934 | 0.062 | 0.453 | 0.577 |
| 128 | case0201 | non_melanoma | 0.930 | 0.011 | 0.987 | 0.156 |
| 186 | case0745 | melanoma | 0.929 | 0.052 | 0.839 | 0.237 |
| 336 | case0371 | non_melanoma | 0.912 | 0.087 | 0.146 | 0.324 |
| 345 | case0451 | non_melanoma | 0.879 | 0.094 | 0.703 | 0.332 |
| 373 | case0797 | melanoma | 0.861 | 0.091 | 0.793 | 0.298 |
| 267 | case0782 | melanoma | 0.855 | 0.145 | 0.000 | 0.349 |
| 96 | case0954 | non_melanoma | 0.851 | 0.025 | 0.971 | 0.161 |
| 381 | case0840 | non_melanoma | 0.846 | 0.154 | 0.000 | 0.314 |
| 148 | case0391 | non_melanoma | 0.844 | 0.044 | 0.942 | 0.102 |
| 157 | case0481 | non_melanoma | 0.844 | 0.152 | 0.149 | 0.344 |
| 190 | case0796 | melanoma | 0.781 | 0.195 | 0.360 | 0.490 |
| 151 | case0414 | non_melanoma | 0.770 | 0.055 | 0.933 | 0.074 |
| 160 | case0540 | non_melanoma | 0.712 | 0.216 | 0.535 | 0.434 |
