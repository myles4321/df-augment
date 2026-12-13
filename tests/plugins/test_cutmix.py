"""Tests for the CutMix plug-in and its two-parent lineage."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import df_augment
from df_augment.config import AugmentConfig
from df_augment.io.images import decode_image, encode_image
from df_augment.io.loader import load
from df_augment.plugins.image.cutmix import CutMixImage, cutmix_pixels, sample_box
from tests.plugins.test_mixup import _check_lineage, _image_df


def _run(
    tmp_path: Path,
    df: pd.DataFrame,
    multiplier: float | None = 1.5,
    seed: int = 42,
) -> pd.DataFrame:
    path = tmp_path / "in.parquet"
    df.to_parquet(path, index=False)
    config = AugmentConfig(
        data=path,
        out=tmp_path / "out.parquet",
        techniques=["cutmix"],
        group_col="patient_id",
        seed=seed,
        multiplier=multiplier,
    )
    return df_augment.augment(load(config.data, config.group_col), config)


def _synthetic(result: pd.DataFrame) -> pd.DataFrame:
    return result[~result["aug_is_original"]]


def test_multiplier_one_and_a_half_uses_every_row_once(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    synthetic = _synthetic(result)
    assert Counter(synthetic["target"]) == {0: 10, 1: 10}
    used = {pid for pids in synthetic["aug_parent_ids"] for pid in pids}
    assert used == set(result[result["aug_is_original"]]["aug_row_id"])
    _check_lineage(result, "patient_id")


def test_box_comes_from_partner_and_rest_from_anchor(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    by_id = result.set_index("aug_row_id")["image"]
    for _, row in _synthetic(result).iterrows():
        x1, y1, x2, y2 = json.loads(row["aug_params"])["box"]
        anchor, partner = (
            np.asarray(decode_image(by_id[i])) for i in row["aug_parent_ids"]
        )
        child = np.asarray(decode_image(row["image"]))
        inside = np.zeros(child.shape, dtype=bool)
        inside[y1:y2, x1:x2] = True
        assert np.array_equal(child[inside], partner[inside])
        assert np.array_equal(child[~inside], anchor[~inside])


def test_lam_is_the_anchor_share_and_at_least_half(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    for _, row in _synthetic(result).iterrows():
        p = json.loads(row["aug_params"])
        x1, y1, x2, y2 = p["box"]
        area = (x2 - x1) * (y2 - y1)
        assert area > 0
        assert p["lam"] == pytest.approx(1 - area / 64)  # 8x8 images
        assert 0.5 <= p["lam_sampled"] <= p["lam"] < 1.0
        assert row["aug_label_soft"][row["target"]] >= p["lam"] - 1e-12


def test_soft_labels_on_every_row(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    assert all(sum(s) == pytest.approx(1.0) for s in result["aug_label_soft"])
    originals = result[result["aug_is_original"]]
    for soft, target in zip(originals["aug_label_soft"], originals["target"]):
        assert list(soft) == [1.0 if c == target else 0.0 for c in (0, 1)]


def test_aug_params_replay_the_exact_image(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    by_id = result.set_index("aug_row_id")["image"]
    for _, row in _synthetic(result).iterrows():
        box = tuple(json.loads(row["aug_params"])["box"])
        a, b = (np.asarray(decode_image(by_id[i])) for i in row["aug_parent_ids"])
        pixels = cutmix_pixels(a, b, box)
        assert encode_image(Image.fromarray(pixels, "L")) == row["image"]


def test_boxes_stay_inside_and_shrink_with_lam() -> None:
    rng = np.random.default_rng(0)
    for lam in (0.5, 0.75, 0.95):
        for _ in range(300):
            x1, y1, x2, y2 = sample_box(28, 28, lam, rng)
            assert 0 <= x1 <= x2 <= 28 and 0 <= y1 <= y2 <= 28
            assert (x2 - x1) * (y2 - y1) <= (1 - lam) * 28 * 28 + 1e-9


def test_multiplier_two_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="without reusing a parent"):
        _run(tmp_path, _image_df(), multiplier=2.0)


def test_same_seed_gives_identical_table(tmp_path: Path) -> None:
    df = _image_df()
    pd.testing.assert_frame_equal(_run(tmp_path, df), _run(tmp_path, df))


def test_missing_image_column_is_a_clear_error() -> None:
    df = pd.DataFrame({"f0": [1.0], "target": [0], "aug_row_id": ["orig:S1:0"]})
    with pytest.raises(ValueError, match="Image column"):
        CutMixImage().generate(df, {0: 1}, np.random.default_rng(0))
