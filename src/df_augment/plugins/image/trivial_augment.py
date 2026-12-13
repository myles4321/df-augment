"""TrivialAugment plug-in: one random operation per new image."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from df_augment.io.images import decode_image, encode_image_like
from df_augment.plugins.base import Row
from df_augment.plugins.image._ops import (
    MAX_DRAWS,
    OPERATIONS,
    RGB_ONLY_OPS,
    apply_operation,
    check_image_col,
    feature_columns,
    sample_magnitude,
    spread_parents,
)
from df_augment.registry import register

__all__ = ["OPERATIONS", "TrivialAugmentImage", "apply_operation", "sample_magnitude"]


@register
class TrivialAugmentImage:
    """TrivialAugment (Müller & Hutter, ICCV 2021) for images.

    Each new row is one parent image with one operation, drawn uniformly at
    random, applied at a random strength. Parents are spread evenly within
    each class: with ``--multiplier 2`` every original gets exactly one new
    row. Grayscale images never draw ``Color``.

    A draw that leaves the image unchanged, such as AutoContrast on an image
    that already spans 0-255, is thrown away and drawn again.

    Parameters
    ----------
    image_col:
        Name of the column holding encoded image bytes.
    """

    name = "trivial_augment"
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
        """Make *n_per_class* new images per class, one operation each.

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
        from torchvision.transforms.v2 import functional as F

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
                tensor = F.pil_to_tensor(pil_img)
                height, width = tensor.shape[-2:]
                ops = [
                    op
                    for op in OPERATIONS
                    if not (pil_img.mode == "L" and op in RGB_ONLY_OPS)
                ]

                for _ in range(MAX_DRAWS):
                    op = ops[int(rng.integers(len(ops)))]
                    magnitude = sample_magnitude(op, height, width, rng)
                    augmented = apply_operation(tensor, op, magnitude)
                    if not augmented.equal(tensor):
                        break

                features: Row = {col: src_row[col] for col in feature_cols}
                features[self.image_col] = encode_image_like(
                    F.to_pil_image(augmented), src_row[self.image_col]
                )

                new_rows.append(features)
                parent_ids_per_row.append([str(src_row["aug_row_id"])])
                params_per_row.append({"op": op, "magnitude": magnitude})

        return new_rows, parent_ids_per_row, params_per_row
