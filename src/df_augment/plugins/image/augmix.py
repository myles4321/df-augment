"""AugMix plug-in: blend several short augmentation chains with the original."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from df_augment.io.images import decode_image, encode_image_like
from df_augment.plugins.base import Row
from df_augment.plugins.image._ops import (
    MAX_DRAWS,
    apply_operation,
    check_image_col,
    feature_columns,
    spread_parents,
)
from df_augment.registry import register

# The paper's operation list (Hendrycks et al. 2020, Appendix C). Brightness,
# Color, Contrast and Sharpness are left out because they overlap with the
# ImageNet-C test corruptions.
AUGMIX_OPS: tuple[str, ...] = (
    "AutoContrast",
    "Equalize",
    "Posterize",
    "Rotate",
    "Solarize",
    "ShearX",
    "ShearY",
    "TranslateX",
    "TranslateY",
)

# Paper defaults: mixture width 3, chain depth 1-3, severity 3 (of 10),
# Dirichlet and Beta concentration 1.
WIDTH = 3
MAX_DEPTH = 3
SEVERITY = 3
ALPHA = 1.0


def sample_augmix_magnitude(
    op: str, height: int, width: int, rng: np.random.Generator
) -> float | None:
    """Sample *op*'s strength the way the reference AugMix code does.

    The level is uniform in [0.1, severity] / 10, then scaled to each op's
    range: rotate 30 degrees, shear 0.3, translate a third of the side,
    posterize 4 bits and solarize 256 levels. Values are in the units
    :func:`apply_operation` takes.
    """
    if op in ("AutoContrast", "Equalize"):
        return None
    level = rng.uniform(0.1, SEVERITY) / 10
    if op == "Posterize":
        return 4 - int(level * 4)  # bits kept: 3 or 4
    if op == "Solarize":
        return (256 - int(level * 256)) / 255  # threshold as a fraction
    if op == "Rotate":
        magnitude = level * 30.0
    elif op in ("ShearX", "ShearY"):
        magnitude = level * 0.3
    else:  # TranslateX / TranslateY
        size = width if op == "TranslateX" else height
        magnitude = float(int(level * size / 3))
    return magnitude if rng.random() < 0.5 else -magnitude


def augmix_image(
    img: Any, chains: list[list[list[Any]]], weights: list[float], m: float
) -> Any:
    """Return the AugMix blend of the uint8 tensor *img*.

    Each chain applies its ``[op, magnitude]`` steps in order. The chain
    outputs are averaged with *weights*, and the result is blended with the
    original: ``(1 - m) * img + m * mix``. ``aug_params`` holds *chains*,
    *weights* and *m*, so this replays the augmented image exactly.
    """
    import torch

    mix = torch.zeros(img.shape, dtype=torch.float32)
    for chain, weight in zip(chains, weights, strict=True):
        out = img
        for op, magnitude in chain:
            out = apply_operation(out, op, magnitude)
        mix += weight * out.to(torch.float32)
    blended = (1.0 - m) * img.to(torch.float32) + m * mix
    return blended.round().clamp(0, 255).to(torch.uint8)


def sample_augmix(
    height: int, width: int, rng: np.random.Generator
) -> tuple[list[list[list[Any]]], list[float], float]:
    """Draw one set of AugMix chains, chain weights and blend weight."""
    chains: list[list[list[Any]]] = []
    for _ in range(WIDTH):
        depth = int(rng.integers(1, MAX_DEPTH + 1))
        chain = []
        for _ in range(depth):
            op = AUGMIX_OPS[int(rng.integers(len(AUGMIX_OPS)))]
            chain.append([op, sample_augmix_magnitude(op, height, width, rng)])
        chains.append(chain)
    weights = [float(w) for w in rng.dirichlet([ALPHA] * WIDTH)]
    m = float(rng.beta(ALPHA, ALPHA))
    return chains, weights, m


@register
class AugMixImage:
    """AugMix (Hendrycks et al., ICLR 2020) for images.

    Each new row blends three short chains of random operations (1-3 ops
    each), mixed with Dirichlet weights, back into the parent image with a
    Beta-distributed weight. The result stays close to the parent while
    varying in many small ways at once. Parents are spread evenly within each
    class, as in ``trivial_augment``.

    The paper also trains with a Jensen-Shannon consistency loss. That is a
    training-time loss, so it is out of scope for offline augmentation.

    A draw that leaves the image unchanged is thrown away and drawn again.

    Parameters
    ----------
    image_col:
        Name of the column holding encoded image bytes.
    """

    name = "augmix"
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
        """Make *n_per_class* new AugMix images per class.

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

                for _ in range(MAX_DRAWS):
                    chains, weights, m = sample_augmix(height, width, rng)
                    augmented = augmix_image(tensor, chains, weights, m)
                    if not augmented.equal(tensor):
                        break

                features: Row = {col: src_row[col] for col in feature_cols}
                features[self.image_col] = encode_image_like(
                    F.to_pil_image(augmented), src_row[self.image_col]
                )

                new_rows.append(features)
                parent_ids_per_row.append([str(src_row["aug_row_id"])])
                params_per_row.append({"chains": chains, "weights": weights, "m": m})

        return new_rows, parent_ids_per_row, params_per_row
