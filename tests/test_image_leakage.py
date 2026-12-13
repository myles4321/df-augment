"""No child row may be split from its parents by a group-aware train/test split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

import df_augment
from df_augment.config import AugmentConfig
from df_augment.io.images import encode_image
from df_augment.io.loader import load

IMAGE_TECHNIQUES = ["trivial_augment", "random_erasing", "augmix", "mixup", "cutmix"]


def _image_df() -> pd.DataFrame:
    """40 images from 20 patients (two scans each), two classes."""
    rng = np.random.default_rng(0)
    images = [
        encode_image(Image.fromarray(rng.integers(20, 236, (32, 32), np.uint8), "L"))
        for _ in range(40)
    ]
    patients = [f"P{i:02d}" for i in range(20) for _ in range(2)]
    return pd.DataFrame(
        {"image": images, "patient_id": patients, "target": [i % 2 for i in range(40)]}
    )


@pytest.mark.parametrize("technique", IMAGE_TECHNIQUES)
def test_children_never_land_opposite_their_parents(
    tmp_path: Path, technique: str
) -> None:
    path = tmp_path / "in.parquet"
    _image_df().to_parquet(path, index=False)
    config = AugmentConfig(
        data=path,
        out=tmp_path / "out.parquet",
        techniques=[technique],
        group_col="patient_id",
        multiplier=1.5,
    )
    result = df_augment.augment(load(path, "patient_id"), config)

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0)
    for train_idx, test_idx in splitter.split(
        result, result["target"], groups=result["aug_source_group"]
    ):
        train, test = result.iloc[train_idx], result.iloc[test_idx]
        train_ids = set(train["aug_row_id"])
        test_ids = set(test["aug_row_id"])
        for side_rows, other_ids in ((train, test_ids), (test, train_ids)):
            for parents in side_rows["aug_parent_ids"]:
                assert not set(parents) & other_ids
        # Every scan of one patient stays on one side.
        assert not set(train["patient_id"]) & set(test["patient_id"])
