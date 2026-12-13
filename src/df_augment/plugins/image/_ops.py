"""Image operations and helpers shared by the image plug-ins."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Number of magnitude bins in TrivialAugment Wide. Bin 0 is the no-op strength,
# so sampling starts at bin 1 to make every new image differ from its parent.
_NUM_BINS = 31

# op -> (strength at the top bin, whether the sign is flipped at random).
# Wide's ranges (shear 0.99, rotate 135, factors down to 0.01) wreck small
# images: at a factor of 0.01 Brightness and Contrast give a flat square. These
# are RandAugment's standard ranges, with Brightness and Contrast narrowed to
# a factor of 0.5-1.5. Identity is left out because it would only duplicate
# the original row.
_LINEAR_OPS: dict[str, tuple[float, bool]] = {
    "ShearX": (0.3, True),
    "ShearY": (0.3, True),
    "Rotate": (30.0, True),
    "Brightness": (0.5, True),
    "Color": (0.9, True),
    "Contrast": (0.5, True),
    "Sharpness": (0.9, True),
}
_TRANSLATE_OPS = ("TranslateX", "TranslateY")
_NO_MAGNITUDE_OPS = ("AutoContrast", "Equalize")
OPERATIONS: tuple[str, ...] = (
    *_LINEAR_OPS,
    *_TRANSLATE_OPS,
    "Posterize",
    "Solarize",
    *_NO_MAGNITUDE_OPS,
)

# Largest shift as a fraction of the image side: 5 px on a 28 px image.
_TRANSLATE_FRACTION = 0.15

# Saturation does nothing to a single-channel image.
RGB_ONLY_OPS = ("Color",)

# Draws per new row before keeping an unchanged image. Only an image no
# operation can change, such as a solid black one, uses them all.
MAX_DRAWS = 10


def sample_magnitude(
    op: str, height: int, width: int, rng: np.random.Generator
) -> float | None:
    """Sample a strength for *op*, or ``None`` if it takes no strength."""
    if op in _NO_MAGNITUDE_OPS:
        return None
    if op == "Posterize":
        return int(rng.integers(2, 8))  # bits kept, 8 would be a no-op

    level = int(rng.integers(1, _NUM_BINS)) / (_NUM_BINS - 1)
    if op == "Solarize":
        return 1.0 - level  # threshold, as a fraction of the pixel range

    if op in _TRANSLATE_OPS:
        # Scaled to the image: a fixed 32 px would blank a 32x32 image.
        size = width if op == "TranslateX" else height
        magnitude: float = math.ceil(level * _TRANSLATE_FRACTION * size)
    else:
        magnitude = level * _LINEAR_OPS[op][0]

    return magnitude if rng.random() < 0.5 else -magnitude


def apply_operation(img: Any, op: str, magnitude: float | None) -> Any:
    """Apply *op* to the uint8 image tensor *img* at the given strength.

    ``aug_params`` holds *op* and *magnitude*, so calling this on the parent
    image reproduces the augmented image exactly.
    """
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as F

    if op == "AutoContrast":
        return F.autocontrast(img)
    if op == "Equalize":
        return F.equalize(img)
    if op not in OPERATIONS or magnitude is None:
        raise ValueError(f"Invalid operation {op!r} with strength {magnitude!r}.")

    nearest = InterpolationMode.NEAREST
    affine = {"angle": 0.0, "scale": 1.0, "interpolation": nearest}

    if op in ("ShearX", "ShearY"):
        degrees = math.degrees(math.atan(magnitude))
        shear = [degrees, 0.0] if op == "ShearX" else [0.0, degrees]
        return F.affine(img, translate=[0, 0], shear=shear, center=[0, 0], **affine)
    if op in _TRANSLATE_OPS:
        offset = int(magnitude)
        translate = [offset, 0] if op == "TranslateX" else [0, offset]
        return F.affine(img, translate=translate, shear=[0.0, 0.0], **affine)
    if op == "Rotate":
        return F.rotate(img, angle=magnitude, interpolation=nearest)
    if op == "Brightness":
        return F.adjust_brightness(img, brightness_factor=1.0 + magnitude)
    if op == "Color":
        return F.adjust_saturation(img, saturation_factor=1.0 + magnitude)
    if op == "Contrast":
        return F.adjust_contrast(img, contrast_factor=1.0 + magnitude)
    if op == "Sharpness":
        return F.adjust_sharpness(img, sharpness_factor=1.0 + magnitude)
    if op == "Posterize":
        return F.posterize(img, bits=int(magnitude))
    return F.solarize(img, threshold=255.0 * magnitude)


def check_image_col(df: pd.DataFrame, image_col: str) -> None:
    """Raise a clear error if *image_col* is missing from *df*."""
    if image_col not in df.columns:
        raise ValueError(
            f"Image column {image_col!r} not found. Columns: {list(df.columns)}."
        )


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Columns a plug-in copies into a new row: everything but lineage columns."""
    return [c for c in df.columns if not str(c).startswith("aug_") and c != "_group_id"]


def spread_parents(
    class_df: pd.DataFrame, n_new: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Pick *n_new* parent rows from *class_df*, spread evenly.

    Shuffled passes over the class, so no parent is picked twice before every
    parent has been picked once.
    """
    passes = -(-n_new // len(class_df))
    order = np.concatenate([rng.permutation(len(class_df)) for _ in range(passes)])
    return class_df.iloc[order[:n_new]]
