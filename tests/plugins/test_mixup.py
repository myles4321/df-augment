"""Tests for the MixUp plug-in and its two-parent lineage."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

import df_augment
from df_augment.config import AugmentConfig
from df_augment.io.images import decode_image, encode_image
from df_augment.io.loader import load
from df_augment.plugins.image.mixup import MixUpImage, match_partner, mixup_pixels


def _png(rng: np.random.Generator, mode: str = "L", size: int = 8) -> bytes:
    shape = (size, size, 3) if mode == "RGB" else (size, size)
    return encode_image(Image.fromarray(rng.integers(0, 256, shape, np.uint8), mode))


def _image_df(n_patients: int = 20, scans: int = 2) -> pd.DataFrame:
    """*n_patients* patients with *scans* images each, classes alternate per row."""
    rng = np.random.default_rng(0)
    n = n_patients * scans
    return pd.DataFrame(
        {
            "image": [_png(rng) for _ in range(n)],
            "patient_id": [
                f"P{i:02d}" for i in range(n_patients) for _ in range(scans)
            ],
            "target": [i % 2 for i in range(n)],
        }
    )


def _run(
    tmp_path: Path,
    df: pd.DataFrame,
    multiplier: float | None = 1.5,
    seed: int = 42,
    group_col: str | None = "patient_id",
    balance: bool = False,
) -> pd.DataFrame:
    path = tmp_path / "in.parquet"
    df.to_parquet(path, index=False)
    config = AugmentConfig(
        data=path,
        out=tmp_path / "out.parquet",
        techniques=["mixup"],
        group_col=group_col,
        seed=seed,
        multiplier=multiplier,
        balance=balance,
    )
    return df_augment.augment(load(config.data, config.group_col), config)


def _synthetic(result: pd.DataFrame) -> pd.DataFrame:
    return result[~result["aug_is_original"]]


def _check_lineage(result: pd.DataFrame, group_col: str) -> None:
    """The two-parent lineage rules, asserted on one output table."""
    originals = result[result["aug_is_original"]].set_index("aug_row_id")
    synthetic = _synthetic(result)

    # R1: each original parents at most one mixed row.
    uses = Counter(pid for pids in synthetic["aug_parent_ids"] for pid in pids)
    assert not uses or max(uses.values()) == 1

    partners: dict[str, set[str]] = defaultdict(set)
    for _, row in synthetic.iterrows():
        a, b = row["aug_parent_ids"]
        ga, gb = originals.loc[a, group_col], originals.loc[b, group_col]
        assert ga != gb
        partners[ga].add(gb)
        partners[gb].add(ga)
        merged = f"pair:{min(ga, gb)}|{max(ga, gb)}"
        assert row["aug_source_group"] == merged
        # R2: both parents' originals carry the child's group.
        assert originals.loc[a, "aug_source_group"] == merged
        assert originals.loc[b, "aug_source_group"] == merged
        assert row["target"] == originals.loc[a, "target"]
    # Each source group mixes with exactly one other group.
    assert all(len(p) == 1 for p in partners.values())


def test_multiplier_one_and_a_half_uses_every_row_once(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    synthetic = _synthetic(result)
    assert Counter(synthetic["target"]) == {0: 10, 1: 10}
    used = {pid for pids in synthetic["aug_parent_ids"] for pid in pids}
    assert used == set(result[result["aug_is_original"]]["aug_row_id"])
    _check_lineage(result, "patient_id")


def test_soft_labels_on_every_row(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    for _, row in result.iterrows():
        soft = row["aug_label_soft"]
        assert len(soft) == 2 and sum(soft) == pytest.approx(1.0)
        if row["aug_is_original"]:
            assert list(soft) == [1.0 if c == row["target"] else 0.0 for c in (0, 1)]
        else:
            lam = json.loads(row["aug_params"])["lam"]
            assert 0.5 <= lam <= 1.0
            assert soft[row["target"]] >= lam - 1e-12


def test_aug_params_replay_the_exact_image(tmp_path: Path) -> None:
    result = _run(tmp_path, _image_df())
    by_id = result.set_index("aug_row_id")["image"]
    for _, row in _synthetic(result).iterrows():
        p = json.loads(row["aug_params"])
        assert p["class_order"] == [0, 1]
        a, b = (np.asarray(decode_image(by_id[i])) for i in row["aug_parent_ids"])
        pixels = mixup_pixels(a, b, p["lam"])
        assert encode_image(Image.fromarray(pixels, "L")) == row["image"]


def test_multiplier_two_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="without reusing a parent"):
        _run(tmp_path, _image_df(), multiplier=2.0)


def test_single_group_is_refused(tmp_path: Path) -> None:
    df = _image_df()
    df["patient_id"] = "P00"
    with pytest.raises(ValueError, match="at least 2"):
        _run(tmp_path, df)


def test_balance_uses_anchors_of_the_small_class(tmp_path: Path) -> None:
    # Balance asks for 2 class-1 rows from 6 class-1 images. (Asking for every
    # minority image as an anchor can fail if two minority patients get paired.)
    df = _image_df(n_patients=14, scans=1)
    df["target"] = [0] * 8 + [1] * 6
    result = _run(tmp_path, df, multiplier=None, balance=True)
    assert Counter(result["target"]) == {0: 8, 1: 8}
    _check_lineage(result, "patient_id")


def test_without_group_col_each_image_is_its_own_group(tmp_path: Path) -> None:
    df = _image_df().drop(columns=["patient_id"])
    result = _run(tmp_path, df, group_col=None)
    assert len(_synthetic(result)) == 20
    assert result["aug_source_group"].str.startswith("pair:").all()


def test_mismatched_partner_is_converted_and_resized() -> None:
    rng = np.random.default_rng(0)
    anchor = decode_image(_png(rng, "L", 8))
    partner = decode_image(_png(rng, "RGB", 12))
    matched, changed = match_partner(partner, anchor)
    assert changed and matched.mode == "L" and matched.size == (8, 8)
    assert match_partner(anchor, anchor)[1] is False


def test_same_seed_gives_identical_table(tmp_path: Path) -> None:
    df = _image_df()
    pd.testing.assert_frame_equal(_run(tmp_path, df), _run(tmp_path, df))


def test_missing_pairs_is_a_clear_error() -> None:
    df = _image_df().assign(aug_row_id=lambda d: [f"orig:{i}" for i in range(len(d))])
    df["_group_id"] = df["patient_id"]
    with pytest.raises(ValueError, match="needs group pairs"):
        MixUpImage().generate(df, {0: 1}, np.random.default_rng(0))


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    group_sizes=st.lists(st.integers(1, 3), min_size=2, max_size=14),
    labels_seed=st.integers(0, 10_000),
    n_classes=st.integers(1, 3),
    multiplier=st.sampled_from([1.1, 1.25, 1.5]),
    seed=st.integers(0, 10_000),
)
def test_lineage_holds_or_capacity_error(
    tmp_path: Path,
    group_sizes: list[int],
    labels_seed: int,
    n_classes: int,
    multiplier: float,
    seed: int,
) -> None:
    """Any data: either a valid table with exact counts, or the capacity error."""
    rng = np.random.default_rng(labels_seed)
    patients = [f"G{g:02d}" for g, k in enumerate(group_sizes) for _ in range(k)]
    df = pd.DataFrame(
        {
            "image": [_png(rng, size=4) for _ in patients],
            "patient_id": patients,
            "target": rng.integers(0, n_classes, len(patients)),
        }
    )
    try:
        result = _run(tmp_path, df, multiplier=multiplier, seed=seed)
    except ValueError as err:
        assert "without reusing a parent" in str(err)
        return
    wanted = {c: round((multiplier - 1) * n) for c, n in Counter(df["target"]).items()}
    got = Counter(_synthetic(result)["target"])
    assert {c: got.get(c, 0) for c in wanted} == wanted
    _check_lineage(result, "patient_id")


@pytest.mark.parametrize("seed", range(5))
def test_balanced_single_scan_data_always_fits_at_one_and_a_half(
    tmp_path: Path, seed: int
) -> None:
    """Every row must be used; the flow assignment always finds a way."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), 10)
    rng.shuffle(labels)
    df = pd.DataFrame(
        {
            "image": [_png(rng, size=4) for _ in labels],
            "patient_id": [f"S{i:02d}" for i in range(len(labels))],
            "target": labels,
        }
    )
    result = _run(tmp_path, df, seed=seed)
    assert len(_synthetic(result)) == 20
    _check_lineage(result, "patient_id")
