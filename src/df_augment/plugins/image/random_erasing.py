"""Random Erasing plug-in: blank one random rectangle per new image."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from df_augment.io.images import decode_image, encode_image_like
from df_augment.plugins.base import Row
from df_augment.plugins.image._ops import (
    check_image_col,
    feature_columns,
    spread_parents,
)
from df_augment.registry import register

# Paper defaults (Zhong et al. 2020, Sec. 3.1): erased area is 2-40% of the
# image, aspect ratio between 0.3 and 1/0.3, up to 100 tries to fit the box.
AREA_RANGE = (0.02, 0.4)
MIN_ASPECT = 0.3
_MAX_TRIES = 100


def sample_box(
    height: int, width: int, rng: np.random.Generator
) -> tuple[int, int, int, int]:
    """Return an erase box ``(x, y, w, h)`` that fits inside the image.

    Follows the paper's rejection loop. If no box fits within the tries, the
    last box is shrunk to fit rather than skipping the erase, which would
    duplicate the parent.
    """
    area = height * width
    for _ in range(_MAX_TRIES):
        target = rng.uniform(*AREA_RANGE) * area
        aspect = math.exp(rng.uniform(math.log(MIN_ASPECT), -math.log(MIN_ASPECT)))
        h = round(math.sqrt(target * aspect))
        w = round(math.sqrt(target / aspect))
        if 0 < h < height and 0 < w < width:
            break
    else:
        h = max(1, min(h, height - 1))
        w = max(1, min(w, width - 1))
    y = int(rng.integers(0, height - h + 1))
    x = int(rng.integers(0, width - w + 1))
    return x, y, w, h


def erase(
    pixels: np.ndarray, x: int, y: int, w: int, h: int, fill_seed: int
) -> np.ndarray:
    """Return a copy of *pixels* with the box filled by random uint8 noise.

    ``aug_params`` holds the box and *fill_seed*, so this replays the
    augmented image exactly from its parent.
    """
    out = pixels.copy()
    noise_rng = np.random.default_rng(fill_seed)
    out[y : y + h, x : x + w] = noise_rng.integers(
        0, 256, size=(h, w, *pixels.shape[2:]), dtype=np.uint8
    )
    return out


@register
class RandomErasingImage:
    """Random Erasing (Zhong et al., AAAI 2020) for images.

    Each new row is one parent image with one rectangle replaced by random
    pixel values. Box area and shape follow the paper's defaults. Parents are
    spread evenly within each class, as in ``trivial_augment``.

    Offline, every new row is erased (the paper's p = 0.5 would make half the
    new rows exact copies of their parents).

    Parameters
    ----------
    image_col:
        Name of the column holding encoded image bytes.
    """

    name = "random_erasing"
    modality = "image"
    parents_per_row = 1
    sizing = "multiplier"
    needs_fit = False

    def __init__(self, image_col: str = "image") -> None:
        self.image_col = image_col

    def generate(
        self,
        df: pd.DataFrame,
        n_per_class: dict[int | str, int],
        rng: np.random.Generator,
        pairs: list[tuple[str, str]] | None = None,
        target_col: str = "target",
    ) -> tuple[list[Row], list[list[str]], list[dict[str, Any]]]:
        """Make *n_per_class* new images per class, one erased box each.

        Parameters
        ----------
        df:
            Source DataFrame. Must already have ``aug_row_id`` on every row.
        n_per_class:
            How many new rows to produce per class label.
        rng:
            Seeded NumPy Generator for this technique.
        pairs:
            Unused (single-parent technique).
        target_col:
            Name of the target column. Labels are copied from the parent.
        """
        check_image_col(df, self.image_col)
        feature_cols = feature_columns(df)

        new_rows: list[Row] = []
        parent_ids_per_row: list[list[str]] = []
        params_per_row: list[dict[str, Any]] = []

        for cls, n_new in n_per_class.items():
            class_df = df[df[target_col] == cls]
            if n_new <= 0 or class_df.empty:
                continue

            for _, src_row in spread_parents(class_df, n_new, rng).iterrows():
                pil_img = decode_image(src_row[self.image_col])
                pixels = np.asarray(pil_img)
                height, width = pixels.shape[:2]

                x, y, w, h = sample_box(height, width, rng)
                fill_seed = int(rng.integers(0, 2**31))
                erased = erase(pixels, x, y, w, h, fill_seed)

                features: Row = {col: src_row[col] for col in feature_cols}
                features[self.image_col] = encode_image_like(
                    Image.fromarray(erased, mode=pil_img.mode),
                    src_row[self.image_col],
                )

                new_rows.append(features)
                parent_ids_per_row.append([str(src_row["aug_row_id"])])
                params_per_row.append(
                    {"x": x, "y": y, "w": w, "h": h, "fill_seed": fill_seed}
                )

        return new_rows, parent_ids_per_row, params_per_row
