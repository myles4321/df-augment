"""MixUp plug-in: blend two images from a paired source group, and their labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from df_augment.io.images import decode_image, encode_image_like
from df_augment.labels import class_order, mix
from df_augment.plugins.base import Row
from df_augment.plugins.image._mixing import plan_mixes
from df_augment.plugins.image._ops import check_image_col, feature_columns
from df_augment.registry import register

# Zhang et al. use alpha = 1 on CIFAR-10, the closest of their settings to
# small datasets like Fashion-MNIST (0.1-0.4 is their ImageNet range).
DEFAULT_ALPHA = 1.0


def match_partner(
    partner: Image.Image, anchor: Image.Image
) -> tuple[Image.Image, bool]:
    """Return *partner* in the anchor's mode and size, and whether it changed."""
    changed = partner.mode != anchor.mode or partner.size != anchor.size
    if partner.mode != anchor.mode:
        partner = partner.convert(anchor.mode)
    if partner.size != anchor.size:
        partner = partner.resize(anchor.size, Image.Resampling.BILINEAR)
    return partner, changed


def mixup_pixels(anchor: np.ndarray, partner: np.ndarray, lam: float) -> np.ndarray:
    """``lam * anchor + (1 - lam) * partner``, rounded back to uint8.

    ``aug_params`` holds *lam*, so this replays the new image exactly from its
    two parents.
    """
    blended = lam * anchor.astype(np.float64) + (1.0 - lam) * partner.astype(np.float64)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


@register
class MixUpImage:
    """MixUp (Zhang et al., ICLR 2018) for images.

    Each new row blends an *anchor* image with a *partner* image from the
    source group paired with the anchor's group:
    ``x = lam * anchor + (1 - lam) * partner``. The soft label gives ``lam``
    to the anchor's class and ``1 - lam`` to the partner's.

    ``lam`` is drawn from Beta(alpha, alpha) and folded to
    ``max(lam, 1 - lam)`` (as in MixMatch, Berthelot et al. 2019), so the
    anchor always dominates and its class is the new row's hard ``target``.
    Partners may be any class.

    Lineage: every original row is a parent of at most one MixUp row, and the
    two parents' groups merge into one ``pair:A|B`` group (set by the group
    resolver), so a child never sits on the other side of a train/test split
    from either parent. Feature columns other than the image (target, IDs,
    metadata) are copied from the anchor.

    Parameters
    ----------
    image_col:
        Name of the column holding encoded image bytes.
    alpha:
        Beta distribution parameter.
    """

    name = "mixup"
    modality = "image"
    parents_per_row = 2
    sizing = "multiplier"
    needs_fit = False

    def __init__(self, image_col: str = "image", alpha: float = DEFAULT_ALPHA) -> None:
        self.image_col = image_col
        self.alpha = alpha

    def generate(
        self,
        df: pd.DataFrame,
        n_per_class: dict[int | str, int],
        rng: np.random.Generator,
        pairs: list[tuple[str, str]] | None = None,
        target_col: str = "target",
    ) -> tuple[list[Row], list[list[str]], list[dict[str, Any]], list[list[float]]]:
        """Make *n_per_class* MixUp rows per class (class = anchor's class).

        Parameters
        ----------
        df:
            Source DataFrame with ``aug_row_id`` and ``_group_id`` on every row.
        n_per_class:
            How many new rows to produce per class label.
        rng:
            Seeded NumPy Generator for this technique.
        pairs:
            Disjoint source-group pairs from the orchestrator.
        target_col:
            Name of the target column.
        """
        check_image_col(df, self.image_col)
        feature_cols = feature_columns(df)
        classes = class_order(df[target_col])

        new_rows: list[Row] = []
        parent_ids_per_row: list[list[str]] = []
        params_per_row: list[dict[str, Any]] = []
        soft_labels: list[list[float]] = []

        for anchor_pos, partner_pos in plan_mixes(
            df, n_per_class, pairs, rng, target_col, self.name
        ):
            anchor_row, partner_row = df.iloc[anchor_pos], df.iloc[partner_pos]
            anchor_img = decode_image(anchor_row[self.image_col])
            partner_img, matched = match_partner(
                decode_image(partner_row[self.image_col]), anchor_img
            )

            lam = float(rng.beta(self.alpha, self.alpha))
            lam = max(lam, 1.0 - lam)
            pixels = mixup_pixels(np.asarray(anchor_img), np.asarray(partner_img), lam)

            features: Row = {col: anchor_row[col] for col in feature_cols}
            features[self.image_col] = encode_image_like(
                Image.fromarray(pixels, mode=anchor_img.mode),
                anchor_row[self.image_col],
            )

            new_rows.append(features)
            parent_ids_per_row.append(
                [str(anchor_row["aug_row_id"]), str(partner_row["aug_row_id"])]
            )
            params_per_row.append(
                {"lam": lam, "class_order": classes, "partner_resized": matched}
            )
            soft_labels.append(
                mix(anchor_row[target_col], partner_row[target_col], lam, classes)
            )

        return new_rows, parent_ids_per_row, params_per_row, soft_labels
