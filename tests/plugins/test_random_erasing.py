"""Tests for the Random Erasing plug-in."""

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
from df_augment.plugins.image.random_erasing import (
    AREA_RANGE,
    MIN_ASPECT,
    RandomErasingImage,
    erase,
    sample_box,
)


def _png(rng: np.random.Generator, mode: str, size: int = 32) -> bytes:
    shape = (size, size, 3) if mode == "RGB" else (size, size)
    return encode_image(Image.fromarray(rng.integers(0, 256, shape, np.uint8), mode))


def _image_df(mode: str = "RGB") -> pd.DataFrame:
    """Six images from three patients (two scans each), two classes."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "image": [_png(rng, mode) for _ in range(6)],
            "patient_id": ["P1", "P1", "P2", "P2", "P3", "P3"],
            "target": [0, 0, 1, 1, 0, 0],
        }
    )


def _run(
    tmp_path: Path,
    df: pd.DataFrame,
    seed: int = 42,
    multiplier: float | None = 2.0,
    balance: bool = False,
) -> pd.DataFrame:
    path = tmp_path / "in.parquet"
    df.to_parquet(path, index=False)
    config = AugmentConfig(
        data=path,
        out=tmp_path / "out.parquet",
        techniques=["random_erasing"],
        group_col="patient_id",
        seed=seed,
        multiplier=multiplier,
        balance=balance,
    )
    return df_augment.augment(load(config.data, config.group_col), config)


def _synthetic(result: pd.DataFrame) -> pd.DataFrame:
    return result[~result["aug_is_original"]]


def test_multiplier_two_gives_every_original_one_child(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    children = Counter(_synthetic(result)["aug_parent_ids"].str[0])
    assert len(_synthetic(result)) == 6
    assert set(children.values()) == {1}


def test_balance_fills_the_smaller_class(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=None, balance=True)
    assert Counter(result["target"]) == {0: 4, 1: 4}


def test_new_rows_map_to_exact_parent_and_its_source_group(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=3.0)
    originals = result[result["aug_is_original"]].set_index("aug_row_id")
    for _, row in _synthetic(result).iterrows():
        assert len(row["aug_parent_ids"]) == 1
        parent = originals.loc[row["aug_parent_ids"][0]]
        assert row["aug_source_group"] == parent["aug_source_group"]
        assert row["aug_source_group"] == parent["patient_id"]
        assert row["target"] == parent["target"]


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_only_the_box_changes_and_mode_is_kept(tmp_path: Path, mode: str) -> None:
    result = _run(tmp_path, _image_df(mode), multiplier=5.0)
    by_id = result.set_index("aug_row_id")["image"]
    for _, row in _synthetic(result).iterrows():
        p = json.loads(row["aug_params"])
        child_img = decode_image(row["image"])
        assert child_img.mode == mode
        parent = np.array(decode_image(by_id[row["aug_parent_ids"][0]]))
        child = np.array(child_img)
        assert not np.array_equal(parent, child)
        outside = np.ones(parent.shape[:2], dtype=bool)
        outside[p["y"] : p["y"] + p["h"], p["x"] : p["x"] + p["w"]] = False
        assert np.array_equal(parent[outside], child[outside])


def test_aug_params_replay_the_exact_image(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=5.0)
    by_id = result.set_index("aug_row_id")["image"]
    for _, row in _synthetic(result).iterrows():
        p = json.loads(row["aug_params"])
        parent_img = decode_image(by_id[row["aug_parent_ids"][0]])
        replayed = erase(
            np.asarray(parent_img), p["x"], p["y"], p["w"], p["h"], p["fill_seed"]
        )
        assert encode_image(Image.fromarray(replayed, parent_img.mode)) == row["image"]


def test_boxes_follow_the_paper_ranges() -> None:
    rng = np.random.default_rng(0)
    for _ in range(2000):
        x, y, w, h = sample_box(224, 224, rng)
        assert 0 <= x and x + w <= 224 and 0 <= y and y + h <= 224
        # Rounding to whole pixels loosens the bounds slightly.
        assert AREA_RANGE[0] * 0.8 <= (w * h) / 224**2 <= AREA_RANGE[1] * 1.1
        assert MIN_ASPECT * 0.8 <= h / w <= (1 / MIN_ASPECT) * 1.25


def test_tiny_image_still_gets_a_box() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        x, y, w, h = sample_box(2, 2, rng)
        assert w == 1 and h == 1 and 0 <= x <= 1 and 0 <= y <= 1


def test_originals_are_unchanged(tmp_path: Path) -> None:
    df = _image_df()
    originals = _run(tmp_path, df).iloc[: len(df)]
    assert list(originals["image"]) == list(df["image"])


def test_same_seed_gives_identical_table(tmp_path: Path) -> None:
    df = _image_df()
    pd.testing.assert_frame_equal(_run(tmp_path, df), _run(tmp_path, df))


def test_different_seed_changes_boxes(tmp_path: Path) -> None:
    df = _image_df()
    first = _run(tmp_path, df, seed=1)["aug_params"]
    assert list(first) != list(_run(tmp_path, df, seed=2)["aug_params"])


def test_struct_image_column_round_trips(tmp_path: Path) -> None:
    df = _image_df("L")
    df["image"] = [{"bytes": b, "path": f"{i}.png"} for i, b in enumerate(df["image"])]
    out = _synthetic(_run(tmp_path, df))
    assert all(isinstance(c, dict) and c["path"] is None for c in out["image"])


def test_missing_image_column_is_a_clear_error() -> None:
    df = pd.DataFrame({"f0": [1.0], "target": [0], "aug_row_id": ["orig:S1:0"]})
    with pytest.raises(ValueError, match="Image column"):
        RandomErasingImage().generate(df, {0: 1}, np.random.default_rng(0))
