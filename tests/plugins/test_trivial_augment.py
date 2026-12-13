"""Tests for the TrivialAugment plug-in."""

from __future__ import annotations

import json
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from torchvision.transforms.v2 import functional as F
from typer.testing import CliRunner

import df_augment
from df_augment.cli import app
from df_augment.config import AugmentConfig
from df_augment.io.images import decode_image, encode_image
from df_augment.io.loader import load
from df_augment.plugins.image.trivial_augment import (
    OPERATIONS,
    TrivialAugmentImage,
    apply_operation,
    sample_magnitude,
)


def _png(rng: np.random.Generator, mode: str, size: int = 64) -> bytes:
    # 20-235 rather than 0-255, so AutoContrast has something to stretch.
    # 64 px, because the weakest Rotate and Shear move no pixel of a 32 px image.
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
    group_col: str | None = "patient_id",
    seed: int = 42,
    multiplier: float | None = 2.0,
    balance: bool = False,
) -> pd.DataFrame:
    path = tmp_path / "in.parquet"
    df.to_parquet(path, index=False)
    config = AugmentConfig(
        data=path,
        out=tmp_path / "out.parquet",
        techniques=["trivial_augment"],
        group_col=group_col,
        seed=seed,
        multiplier=multiplier,
        balance=balance,
    )
    return df_augment.augment(load(config.data, config.group_col), config)


def _synthetic(result: pd.DataFrame) -> pd.DataFrame:
    return result[~result["aug_is_original"]]


def _ops(result: pd.DataFrame) -> list[str]:
    return [json.loads(p)["op"] for p in _synthetic(result)["aug_params"]]


def test_operations_match_torchvision_space() -> None:
    from torchvision.transforms.v2 import TrivialAugmentWide

    assert set(OPERATIONS) == set(TrivialAugmentWide._AUGMENTATION_SPACE) - {"Identity"}


def test_each_new_row_has_one_operation(tmp_path: Path) -> None:
    for params in _synthetic(_run(tmp_path, _image_df()))["aug_params"]:
        assert set(json.loads(params)) == {"op", "magnitude"}
        assert json.loads(params)["op"] in OPERATIONS


def test_multiplier_two_gives_every_original_one_child(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    children = Counter(_synthetic(result)["aug_parent_ids"].str[0])

    assert len(_synthetic(result)) == 6
    assert set(children.values()) == {1}


def test_parents_are_spread_evenly(tmp_path: Path) -> None:
    # Class 0 has 4 images, class 1 has 2: 2.5x gives 10 and 5 new rows.
    result = _run(tmp_path, _image_df(), multiplier=3.5)
    synthetic = _synthetic(result)
    children = Counter(synthetic["aug_parent_ids"].str[0])

    assert Counter(synthetic["target"]) == {0: 10, 1: 5}
    assert len(children) == 6
    assert set(children.values()) <= {2, 3}


def test_balance_fills_the_smaller_class(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=None, balance=True)
    assert Counter(result["target"]) == {0: 4, 1: 4}


def test_operations_are_drawn_at_random(tmp_path: Path) -> None:
    ops = _ops(_run(tmp_path, _image_df(), multiplier=31.0))
    assert set(ops) == set(OPERATIONS)


def test_grayscale_never_draws_color_and_keeps_mode(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(mode="L"), multiplier=31.0)

    assert set(_ops(result)) == set(OPERATIONS) - {"Color"}
    assert {decode_image(b).mode for b in _synthetic(result)["image"]} == {"L"}


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_every_new_image_differs_from_its_parent(tmp_path: Path, mode: str) -> None:
    result = _run(tmp_path, _image_df(mode=mode), multiplier=11.0)
    by_id = result.set_index("aug_row_id")["image"]
    synthetic = _synthetic(result)

    for parent_ids, image, params in zip(
        synthetic["aug_parent_ids"], synthetic["image"], synthetic["aug_params"]
    ):
        parent = np.array(decode_image(by_id[parent_ids[0]]))
        assert not np.array_equal(parent, np.array(decode_image(image))), params


def _single_image_df(pixels: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"image": [encode_image(Image.fromarray(pixels, mode="L"))]})
    df["target"] = 0
    return df


def test_no_op_draw_is_redrawn(tmp_path: Path) -> None:
    # A full-range image is left as it is by AutoContrast, as in Fashion-MNIST.
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    result = _run(tmp_path, _single_image_df(pixels), group_col=None, multiplier=61.0)

    assert len(_synthetic(result)) == 60
    assert "AutoContrast" not in _ops(result)


def test_unchangeable_image_still_fills_its_rows(tmp_path: Path) -> None:
    pixels = np.zeros((16, 16), dtype=np.uint8)
    result = _run(tmp_path, _single_image_df(pixels), group_col=None, multiplier=4.0)
    assert len(_synthetic(result)) == 3


def test_autocontrast_stretches_a_low_contrast_image() -> None:
    pixels = np.random.default_rng(0).integers(100, 150, (32, 32), dtype=np.uint8)
    img = F.pil_to_tensor(Image.fromarray(pixels, mode="L"))

    stretched = apply_operation(img, "AutoContrast", None)

    assert stretched.min() == 0
    assert stretched.max() >= 254  # torchvision truncates when casting to uint8


def test_unknown_operation_is_refused() -> None:
    img = F.pil_to_tensor(Image.new("L", (8, 8)))
    with pytest.raises(ValueError, match="Invalid operation"):
        apply_operation(img, "Flip", 1.0)


def test_new_rows_map_to_exact_parent_and_its_source_group(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=3.0)
    originals = result[result["aug_is_original"]].set_index("aug_row_id")

    assert result["aug_source_group"].notna().all()
    for _, row in _synthetic(result).iterrows():
        assert len(row["aug_parent_ids"]) == 1
        parent = originals.loc[row["aug_parent_ids"][0]]
        assert row["aug_source_group"] == parent["aug_source_group"]
        assert row["aug_source_group"] == parent["patient_id"]
        assert row["patient_id"] == parent["patient_id"]
        assert row["target"] == parent["target"]


def test_without_group_col_each_image_is_its_own_group(tmp_path: Path) -> None:
    df = _image_df().drop(columns=["patient_id"])
    result = _run(tmp_path, df, group_col=None)

    assert result["aug_source_group"].nunique() == 6
    assert (result.groupby("aug_source_group").size() == 2).all()


def test_originals_are_unchanged(tmp_path: Path) -> None:
    df = _image_df()
    result = _run(tmp_path, df)
    originals = result[result["aug_is_original"]]

    assert list(originals["image"]) == list(df["image"])
    assert list(originals["target"]) == list(df["target"])


def test_aug_params_replay_the_exact_image(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df(), multiplier=5.0)
    by_id = result.set_index("aug_row_id")["image"]

    for _, row in _synthetic(result).iterrows():
        params = json.loads(row["aug_params"])
        parent = F.pil_to_tensor(decode_image(by_id[row["aug_parent_ids"][0]]))
        replayed = apply_operation(parent, params["op"], params["magnitude"])
        assert encode_image(F.to_pil_image(replayed)) == row["image"]


def test_same_seed_gives_identical_table(tmp_path: Path) -> None:
    df = _image_df()
    pd.testing.assert_frame_equal(_run(tmp_path, df), _run(tmp_path, df))


def test_different_seed_changes_draws(tmp_path: Path) -> None:
    df = _image_df()
    first = _run(tmp_path, df, seed=1)["aug_params"]
    second = _run(tmp_path, df, seed=2)["aug_params"]
    assert list(first) != list(second)


@pytest.mark.parametrize("op", OPERATIONS)
def test_sampled_strengths_stay_in_range(op: str) -> None:
    rng = np.random.default_rng(0)
    values = [sample_magnitude(op, 224, 224, rng) for _ in range(500)]

    if op in ("AutoContrast", "Equalize"):
        assert set(values) == {None}
    elif op == "Posterize":
        assert set(values) == set(range(2, 8))
    elif op == "Solarize":
        assert all(0.0 <= v < 1.0 for v in values)
    else:
        limits = {"Rotate": 30.0, "ShearX": 0.3, "ShearY": 0.3, "TranslateX": 34,
                  "TranslateY": 34, "Brightness": 0.5, "Contrast": 0.5}  # fmt: skip
        limit = limits.get(op, 0.9)
        assert all(0 < abs(v) <= limit for v in values)
        assert min(values) < 0 < max(values)


def test_translate_keeps_a_small_image_in_frame() -> None:
    rng = np.random.default_rng(0)
    values = [sample_magnitude("TranslateX", 28, 28, rng) for _ in range(500)]
    assert max(abs(v) for v in values) == 5


def test_missing_image_column_is_a_clear_error() -> None:
    df = pd.DataFrame({"f0": [1.0], "target": [0], "aug_row_id": ["orig:S1:0"]})
    with pytest.raises(ValueError, match="Image column"):
        TrivialAugmentImage().generate(df, {0: 1}, np.random.default_rng(0))


def test_16_bit_image_is_refused() -> None:
    buf = BytesIO()
    Image.fromarray(np.zeros((8, 8), dtype=np.uint16)).save(buf, format="PNG")
    with pytest.raises(ValueError, match="image mode"):
        decode_image(buf.getvalue())


def test_non_bytes_image_is_refused() -> None:
    with pytest.raises(TypeError, match="Expected image bytes"):
        decode_image("not-bytes")  # type: ignore[arg-type]


def test_struct_image_is_decoded() -> None:
    png = _png(np.random.default_rng(0), "L")
    img = decode_image({"bytes": png, "path": "0.png"})
    assert np.array_equal(np.array(img), np.array(decode_image(png)))


def test_struct_without_bytes_is_refused() -> None:
    with pytest.raises(TypeError, match="Expected image bytes, got NoneType"):
        decode_image({"bytes": None, "path": "0.png"})


def test_struct_image_column_round_trips(tmp_path: Path) -> None:
    """Hugging Face-style ``{bytes, path}`` cells in, same layout out."""
    df = _image_df("L")
    df["image"] = [{"bytes": b, "path": f"{i}.png"} for i, b in enumerate(df["image"])]

    out = _run(tmp_path, df)

    assert len(out) == 12
    assert all(isinstance(cell, dict) for cell in out["image"])
    synthetic = _synthetic(out)
    assert synthetic["image"].map(lambda c: c["path"]).isna().all()
    assert {decode_image(c).mode for c in synthetic["image"]} == {"L"}


def test_cli_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "in.parquet"
    out = tmp_path / "out.parquet"
    _image_df().to_parquet(path, index=False)

    result = CliRunner().invoke(
        app,
        [
            "--data", str(path), "--out", str(out), "--techniques", "trivial_augment",
            "--multiplier", "3", "--group-col", "patient_id",
        ],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    written = pd.read_parquet(out)
    assert len(written) == 18
    assert set(written["aug_method"]) == {"original", "trivial_augment"}
    assert set(written["aug_source_group"]) == {"P1", "P2", "P3"}
    assert (written.groupby("aug_source_group").size() == 6).all()
