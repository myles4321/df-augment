"""CutMix plug-in: paste a box from a paired image, label weighted by box area."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from df_augment.io.images import decode_image, encode_image_like
from df_augment.labels import class_order, mix
from df_augment.plugins.base import Row
from df_augment.plugins.image._mixing import plan_mixes
from df_augment.plugins.image._ops import MAX_DRAWS, check_image_col, feature_columns
from df_augment.plugins.image.mixup import match_partner
from df_augment.registry import register

# Yun et al. use alpha = 1 (lambda uniform) for CIFAR and ImageNet.
DEFAULT_ALPHA = 1.0


def sample_box(
    height: int, width: int, lam: float, rng: np.random.Generator
) -> tuple[int, int, int, int]:
    """Return a paste box ``(x1, y1, x2, y2)`` covering about ``1 - lam``.

    As in the reference code: side lengths scale with ``sqrt(1 - lam)``, the
    centre is uniform over the image, and the box is clipped to the image.
    """
    cut = math.sqrt(1.0 - lam)
    cut_w, cut_h = int(width * cut), int(height * cut)
    cx, cy = int(rng.integers(width)), int(rng.integers(height))
    x1 = int(np.clip(cx - cut_w // 2, 0, width))
    x2 = int(np.clip(cx + cut_w // 2, 0, width))
    y1 = int(np.clip(cy - cut_h // 2, 0, height))
    y2 = int(np.clip(cy + cut_h // 2, 0, height))
    return x1, y1, x2, y2


def cutmix_pixels(
    anchor: np.ndarray, partner: np.ndarray, box: tuple[int, int, int, int]
) -> np.ndarray:
    """Return *anchor* with the *box* region taken from *partner*.

    ``aug_params`` holds the box, so this replays the new image exactly from
    its two parents.
    """
    x1, y1, x2, y2 = box
    out = anchor.copy()
    out[y1:y2, x1:x2] = partner[y1:y2, x1:x2]
    return out


@register
class CutMixImage:
    """CutMix (Yun et al., ICCV 2019) for images.

    Each new row is an *anchor* image with one rectangle replaced by the same
    region of a *partner* image from the source group paired with the
    anchor's group. The soft label gives the anchor's class the share of the
    image it still covers, ``lam = 1 - box_area / image_area``, and the
    partner's class the rest.

    ``lam`` is drawn from Beta(alpha, alpha) and folded to
    ``max(lam, 1 - lam)`` (as in MixMatch, Berthelot et al. 2019) before the
    box is placed. Clipping at the border only shrinks the box, so the anchor
    always covers at least half the image and sets the hard ``target``. As in
    the paper, ``lam`` is recomputed from the clipped box.

    Lineage is the same as ``mixup``: every original row parents at most one
    CutMix row, and the two parents' groups merge into one ``pair:A|B`` group.

    Parameters
    ----------
    image_col:
        Name of the column holding encoded image bytes.
    alpha:
        Beta distribution parameter.
    """

    name = "cutmix"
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
        """Make *n_per_class* CutMix rows per class (class = anchor's class).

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
            width, height = anchor_img.size

            # An empty box would copy the anchor, so redraw it (only likely
            # when lam is close to 1 on a small image).
            for _ in range(MAX_DRAWS):
                sampled = float(rng.beta(self.alpha, self.alpha))
                sampled = max(sampled, 1.0 - sampled)
                box = sample_box(height, width, sampled, rng)
                area = (box[2] - box[0]) * (box[3] - box[1])
                if area > 0:
                    break
            lam = 1.0 - area / (width * height)

            pixels = cutmix_pixels(np.asarray(anchor_img), np.asarray(partner_img), box)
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
                {
                    "box": list(box),
                    "lam": lam,
                    "lam_sampled": sampled,
                    "class_order": classes,
                    "partner_resized": matched,
                }
            )
            soft_labels.append(
                mix(anchor_row[target_col], partner_row[target_col], lam, classes)
            )

        return new_rows, parent_ids_per_row, params_per_row, soft_labels
