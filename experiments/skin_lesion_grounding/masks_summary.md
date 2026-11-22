# SAM2 pseudo-lesion masks (skin_lesion_grounding, 2026-10-30)

SAM2.1 hiera-large on the RQ2 clean pixels (224, Resize(256)+CenterCrop(224)); prompts = centre point and central-60 % box, 3 candidates each, highest predicted IoU kept. Flags: fraction > 0.9 (lesion fills frame) or < 0.02; flagged images are excluded (obj_mask zeroed, so compute_metrics `ok` drops them). Reference = pseudo-lesion mask, not ground truth.

| dataset | n | frac q10 | q25 | median | q75 | q90 | mean | > 0.9 | < 0.02 | kept | box wins | point wins | pred IoU median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| skincon | 646 | 0.066 | 0.212 | 0.744 | 0.981 | 0.995 | 0.605 | 243 | 31 | 372 (57.6%) | 104 | 542 | 0.957 |
| derm7pt | 395 | 0.099 | 0.183 | 0.267 | 0.638 | 0.990 | 0.403 | 68 | 17 | 310 (78.5%) | 137 | 258 | 0.918 |

Contact sheets: `figures/<ds>_contact.png` (green = mask, FLAG = excluded).

## Quality (visual check of the contact sheets, 24 random images each)
- **Derm7pt: usable.** About 19 of 24 masks follow the lesion. Misses: a partial lesion (191, 316, 365) and a wrong blob next to the lesion (349). The 0.9 / 0.02 flags remove the full-frame and empty cases.
- **SkinCon: weak.** Clinical photos with no single centred lesion. Many unflagged masks (fractions 0.5 to 0.88) cover a whole skin area, a face or clothing (47, 110, 168, 465, 634), and some cover the background around a lesion (25, 397). The fraction flag only catches full-frame masks, so SkinCon grounding numbers have a weak reference. A stricter rule (for example fraction > 0.6) would drop most of these but also leaves under 40 % of images.

