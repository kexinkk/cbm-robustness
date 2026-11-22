"""GPG 2×2 grid composer + distractor sampler.

Implements the Böhle et al. 2021 Grid Pointing Game spatial protocol:

    - The target image is placed in one of 4 quadrants of a 2×2 grid;
      the other 3 quadrants are filled with distractor images from
      different ground-truth classes.
    - The composite is fed to the model at its native input resolution
      (224×224 for CLIP ViT-B/16); each quadrant therefore occupies a
      112×112 pixel region — equivalently, a 7×7 sub-block of the 14×14
      patch grid.
    - GPG metrics (Gini / relative% / abs-max / top-5) are computed on
      attribution maps over this 14×14 grid against the target quadrant.

Determinism is required for reproducible re-evaluation:

    - target quadrant ∈ {0, 1, 2, 3} is hashed from (image_id, concept_idx).
    - distractor sampling RNG is seeded from the same hash.

Both use SHA-256 of `f"{image_id}|{concept_idx}|<purpose>"` (Python's built-in
`hash()` is process-randomized for strings — unsuitable). Different `<purpose>`
suffixes ("quadrant" vs "distractors") decorrelate the two draws.


"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

from PIL import Image, ImageDraw

# Quadrant numbering convention (used everywhere in this module):
#   0 = top-left  (x: 0..½,  y: 0..½)
#   1 = top-right (x: ½..1,  y: 0..½)
#   2 = bot-left  (x: 0..½,  y: ½..1)
#   3 = bot-right (x: ½..1,  y: ½..1)
QUADRANTS = (0, 1, 2, 3)


# -----------------------------------------------------------------------------
# Deterministic seeding
# -----------------------------------------------------------------------------
def _stable_seed(image_id: str, concept_idx: int, purpose: str) -> int:
    """SHA-256 → 32-bit int. Stable across processes and Python versions."""
    h = hashlib.sha256(f"{image_id}|{int(concept_idx)}|{purpose}".encode()).hexdigest()
    return int(h[:8], 16)


def pick_target_quadrant(image_id: str, concept_idx: int) -> int:
    """Deterministic quadrant ∈ {0,1,2,3} for placing the target image."""
    return _stable_seed(image_id, concept_idx, "quadrant") % 4


# -----------------------------------------------------------------------------
# Distractor sampling
# -----------------------------------------------------------------------------
def sample_distractors(
    target_image_id: str,
    target_class: str,
    *,
    candidate_pool: dict[str, list[str]],
    concept_idx: int,
    n: int = 3,
) -> list[tuple[str, str]]:
    """Sample n distractor (image_id, class) pairs deterministically.

    `candidate_pool` maps class label → list of available image_ids in that
    class. Distractors are drawn from classes ≠ target_class, one image per
    distinct class (no two distractors share a class).

    Returns a list of length n.
    """
    seed = _stable_seed(target_image_id, concept_idx, "distractors")
    rng = random.Random(seed)

    other_classes = sorted(c for c in candidate_pool if c != target_class)
    if len(other_classes) < n:
        raise ValueError(
            f"need {n} non-target classes; pool has {len(other_classes)}"
        )
    chosen_classes = rng.sample(other_classes, n)
    return [(rng.choice(candidate_pool[c]), c) for c in chosen_classes]


# -----------------------------------------------------------------------------
# Grid composition
# -----------------------------------------------------------------------------
def compose_grid(
    target_image: Image.Image,
    distractor_images: list[Image.Image],
    *,
    target_quadrant: int,
    output_size: int = 224,
) -> Image.Image:
    """Compose a 2×2 grid (output_size × output_size, RGB).

    Each cell is (output_size // 2)². The target goes in `target_quadrant`;
    distractors fill the other 3 quadrants in their input order.

    Default output_size=224 matches CLIP ViT-B/16's expected input — cells are
    112×112, downsampled from each source image's native resolution.
    """
    if target_quadrant not in QUADRANTS:
        raise ValueError(f"target_quadrant must be in {QUADRANTS}; got {target_quadrant}")
    if len(distractor_images) != 3:
        raise ValueError(f"need exactly 3 distractor_images; got {len(distractor_images)}")

    cell = output_size // 2
    composite = Image.new("RGB", (output_size, output_size))

    # Insert target into quadrant order, then fill remaining slots with distractors.
    images_in_order: list[Image.Image] = list(distractor_images)
    images_in_order.insert(target_quadrant, target_image)
    positions = [(0, 0), (cell, 0), (0, cell), (cell, cell)]  # TL, TR, BL, BR
    for img, (x, y) in zip(images_in_order, positions):
        composite.paste(img.convert("RGB").resize((cell, cell), Image.BILINEAR), (x, y))
    return composite


def render_grid_with_outline(
    composite: Image.Image,
    *,
    target_quadrant: int,
    line_width: int = 3,
    outline_color: tuple[int, int, int] = (0, 255, 0),
) -> Image.Image:
    """Return a copy of `composite` with the target quadrant outlined — for
    visual debug only; do NOT pass to the model (modifies pixels)."""
    out = composite.copy()
    draw = ImageDraw.Draw(out)
    x0, y0, x1, y1 = quadrant_pixel_region(target_quadrant, output_size=composite.size[0])
    # Draw rectangle at quadrant boundary; PIL inclusive-coords adjusted by 1.
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=outline_color, width=line_width)
    return out


# -----------------------------------------------------------------------------
# Quadrant geometry helpers
# -----------------------------------------------------------------------------
def quadrant_pixel_region(quadrant: int, output_size: int = 224) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) pixel coords for one quadrant of an
    output_size × output_size composite."""
    if quadrant not in QUADRANTS:
        raise ValueError(f"quadrant must be in {QUADRANTS}; got {quadrant}")
    half = output_size // 2
    return {
        0: (0, 0, half, half),
        1: (half, 0, output_size, half),
        2: (0, half, half, output_size),
        3: (half, half, output_size, output_size),
    }[quadrant]


def quadrant_patch_slice(
    quadrant: int,
    patch_grid: int = 14,
) -> tuple[slice, slice]:
    """Return (row_slice, col_slice) of the patch_grid × patch_grid attribution
    map that corresponds to one quadrant.

    For CLIP ViT-B/16 at 224×224, patch_grid=14 → each quadrant covers a 7×7
    sub-block; precisely 49 patches per quadrant, 196 total.
    """
    if quadrant not in QUADRANTS:
        raise ValueError(f"quadrant must be in {QUADRANTS}; got {quadrant}")
    if patch_grid % 2 != 0:
        raise ValueError(f"patch_grid must be even; got {patch_grid}")
    half = patch_grid // 2
    return {
        0: (slice(0, half), slice(0, half)),
        1: (slice(0, half), slice(half, patch_grid)),
        2: (slice(half, patch_grid), slice(0, half)),
        3: (slice(half, patch_grid), slice(half, patch_grid)),
    }[quadrant]


def distractor_quadrant(target_quadrant: int, distractor_idx: int) -> int:
    """Quadrant occupied by `distractor_idx` in `compose_grid`'s output.

    `compose_grid` inserts the target into position `target_quadrant` of the
    distractor list (input order). So distractor[i] sits at quadrant
    `i + (1 if i >= target_quadrant else 0)`. Used by the concept-discrimination
    probe: the centroid grounded in distractor[i]'s class should peak here.
    """
    if target_quadrant not in QUADRANTS:
        raise ValueError(f"target_quadrant must be in {QUADRANTS}; got {target_quadrant}")
    if distractor_idx not in (0, 1, 2):
        raise ValueError(f"distractor_idx must be in (0,1,2); got {distractor_idx}")
    return distractor_idx + (1 if distractor_idx >= target_quadrant else 0)
