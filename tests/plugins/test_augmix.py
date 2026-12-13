"""Tests for the AugMix plug-in."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from torchvision.transforms.v2 import functional as F

import df_augment
from df_augment.config import AugmentConfig
from df_augment.io.images import decode_image, encode_image
from df_augment.io.loader import load
from df_augment.plugins.image.augmix import (
    AUGMIX_OPS,
    MAX_DEPTH,
    WIDTH,
    AugMixImage,
    augmix_image,
    sample_augmix_magnitude,
)


def _png(rng: np.random.Generator, mode: str, size: int = 32) -> bytes:
    shape = (size, size, 3) if mode == "RGB" else (size, size)
    pixels = rng.integers(20, 236, size=shape, dtype=np.uint8)
    return encode_image(Image.fromarray(pixels, mode=mode))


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
        techniques=["augmix"],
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


def test_params_follow_the_paper_shape(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=11.0)
    for raw in _synthetic(result)["aug_params"]:
        p = json.loads(raw)
        assert len(p["chains"]) == WIDTH == len(p["weights"])
        assert all(1 <= len(chain) <= MAX_DEPTH for chain in p["chains"])
        assert all(op in AUGMIX_OPS for chain in p["chains"] for op, _ in chain)
        assert sum(p["weights"]) == pytest.approx(1.0)
        assert 0.0 <= p["m"] <= 1.0


def test_aug_params_replay_the_exact_image(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=5.0)
    by_id = result.set_index("aug_row_id")["image"]
    for _, row in _synthetic(result).iterrows():
        p = json.loads(row["aug_params"])
        parent = F.pil_to_tensor(decode_image(by_id[row["aug_parent_ids"][0]]))
        replayed = augmix_image(parent, p["chains"], p["weights"], p["m"])
        assert encode_image(F.to_pil_image(replayed)) == row["image"]


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_every_new_image_differs_and_keeps_mode(tmp_path: Path, mode: str) -> None:
    result = _run(tmp_path, _image_df(mode), multiplier=6.0)
    by_id = result.set_index("aug_row_id")["image"]
    for _, row in _synthetic(result).iterrows():
        child = decode_image(row["image"])
        assert child.mode == mode
        parent = np.array(decode_image(by_id[row["aug_parent_ids"][0]]))
        assert not np.array_equal(parent, np.array(child))


def test_m_zero_returns_the_parent_and_m_one_the_mix() -> None:
    img = F.pil_to_tensor(Image.fromarray(np.full((8, 8), 100, np.uint8), "L"))
    chains = [[["Posterize", 3]]] * 3
    weights = [0.2, 0.3, 0.5]
    assert augmix_image(img, chains, weights, 0.0).equal(img)
    posterized = F.posterize(img, bits=3)
    assert augmix_image(img, chains, weights, 1.0).equal(posterized)


@pytest.mark.parametrize("op", AUGMIX_OPS)
def test_strengths_stay_in_the_paper_range(op: str) -> None:
    rng = np.random.default_rng(0)
    values = [sample_augmix_magnitude(op, 30, 30, rng) for _ in range(500)]
    if op in ("AutoContrast", "Equalize"):
        assert set(values) == {None}
    elif op == "Posterize":
        assert set(values) <= {3, 4}
    elif op == "Solarize":
        assert all(179 / 255 <= v <= 256 / 255 for v in values)
    else:
        limit = {"Rotate": 9.0, "ShearX": 0.09, "ShearY": 0.09}.get(op, 3.0)
        assert all(abs(v) <= limit + 1e-9 for v in values)
        assert min(values) < 0 < max(values)


def test_originals_are_unchanged(tmp_path: Path) -> None:
    df = _image_df()
    originals = _run(tmp_path, df).iloc[: len(df)]
    assert list(originals["image"]) == list(df["image"])


def test_same_seed_gives_identical_table(tmp_path: Path) -> None:
    df = _image_df()
    pd.testing.assert_frame_equal(_run(tmp_path, df), _run(tmp_path, df))


def test_struct_image_column_round_trips(tmp_path: Path) -> None:
    df = _image_df("L")
    df["image"] = [{"bytes": b, "path": f"{i}.png"} for i, b in enumerate(df["image"])]
    out = _synthetic(_run(tmp_path, df))
    assert all(isinstance(c, dict) and c["path"] is None for c in out["image"])


def test_missing_image_column_is_a_clear_error() -> None:
    df = pd.DataFrame({"f0": [1.0], "target": [0], "aug_row_id": ["orig:S1:0"]})
    with pytest.raises(ValueError, match="Image column"):
        AugMixImage().generate(df, {0: 1}, np.random.default_rng(0))
