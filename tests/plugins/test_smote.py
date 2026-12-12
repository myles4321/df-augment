"""Tests for the SmoteTabular plug-in."""

from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import df_augment
from df_augment.config import AugmentConfig
from df_augment.io.loader import load
from df_augment.plugins.tabular.smote import SmoteTabular

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_realistic_df_with_ids() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n_subjects, rows_per = 10, 2
    subject_ids = [
        f"S{i:02d}" for i in range(1, n_subjects + 1) for _ in range(rows_per)
    ]
    cities = ["Halifax", "Sydney", "Antigonish", "Truro", "Dartmouth"]
    n = n_subjects * rows_per
    df = pd.DataFrame(
        {
            "subject_id": subject_ids,
            "age": rng.integers(25, 65, size=n),
            "income": rng.uniform(30_000.0, 120_000.0, size=n),
            "city": [cities[i % len(cities)] for i in range(n)],
            "target": rng.integers(0, 2, size=n),
            "_group_id": subject_ids,
        }
    )
    df["aug_row_id"] = [f"orig:{sid}:{i}" for i, sid in enumerate(subject_ids)]
    return df


def _run_augment_smote(source_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
        tmp_path = f.name
    pq.write_table(pa.Table.from_pandas(source_df, preserve_index=False), tmp_path)
    config = AugmentConfig(
        data=tmp_path,
        out="/tmp/aug_smote_out.parquet",
        techniques=["smote"],
        multiplier=2.0,
        seed=seed,
    )
    df_loaded = load(config.data, config.group_col)
    return df_augment.augment(df_loaded, config)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_interpolated_float_value_between_parents() -> None:
    """Every synthetic float value must lie in [min(a, b), max(a, b)]."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(0)
    plugin = SmoteTabular()

    new_rows, parent_ids, _ = plugin.generate(
        df, {0: 20, 1: 20}, rng, target_col="target"
    )

    id_to_row = {str(row["aug_row_id"]): row for _, row in df.iterrows()}
    for row_dict, pids in zip(new_rows, parent_ids):
        if len(pids) != 2:
            continue
        for c in ["income"]:
            a_val = float(id_to_row[pids[0]][c])
            b_val = float(id_to_row[pids[1]][c])
            synth_val = float(row_dict[c])
            lo, hi = min(a_val, b_val), max(a_val, b_val)
            assert lo <= synth_val <= hi, (
                f"income {synth_val:.2f} is outside [{lo:.2f}, {hi:.2f}]"
            )


def test_integer_interpolation_stays_integer() -> None:
    """Interpolated age values must remain integer-typed."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(1)
    plugin = SmoteTabular()

    new_rows, parent_ids, _ = plugin.generate(
        df, {0: 10, 1: 10}, rng, target_col="target"
    )

    for row_dict, pids in zip(new_rows, parent_ids):
        if len(pids) != 2:
            continue
        assert isinstance(row_dict["age"], (int, np.integer)), (
            f"Expected integer age, got {type(row_dict['age']).__name__!r}"
        )


def test_integer_interpolated_value_between_parents() -> None:
    """Rounded integer result must be in [min(a,b)-1, max(a,b)+1] after rounding."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(2)
    plugin = SmoteTabular()

    new_rows, parent_ids, _ = plugin.generate(
        df, {0: 10, 1: 10}, rng, target_col="target"
    )

    id_to_row = {str(row["aug_row_id"]): row for _, row in df.iterrows()}
    for row_dict, pids in zip(new_rows, parent_ids):
        if len(pids) != 2:
            continue
        a_age = int(id_to_row[pids[0]]["age"])
        b_age = int(id_to_row[pids[1]]["age"])
        synth_age = int(row_dict["age"])
        lo, hi = min(a_age, b_age), max(a_age, b_age)
        # Allow ±1 for rounding at the boundary.
        assert lo - 1 <= synth_age <= hi + 1, (
            f"age {synth_age} is well outside [{lo}, {hi}]"
        )


def test_non_numeric_from_closer_parent() -> None:
    """City must come from parent A when λ < 0.5, from parent B when λ >= 0.5."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(3)
    plugin = SmoteTabular()

    new_rows, parent_ids, params = plugin.generate(
        df, {0: 20, 1: 20}, rng, target_col="target"
    )

    id_to_row = {str(row["aug_row_id"]): row for _, row in df.iterrows()}
    for row_dict, pids, p in zip(new_rows, parent_ids, params):
        if len(pids) != 2:
            continue
        lam = p["lam"]
        city_a = id_to_row[pids[0]]["city"]
        city_b = id_to_row[pids[1]]["city"]
        expected = city_a if lam < 0.5 else city_b
        assert row_dict["city"] == expected, (
            f"λ={lam:.4f}: expected city={expected!r}, got {row_dict['city']!r}"
        )


def test_target_matches_closer_parent() -> None:
    """Target label must be copied from the closer parent (always same class)."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(4)
    plugin = SmoteTabular()

    new_rows, parent_ids, params = plugin.generate(
        df, {0: 10, 1: 10}, rng, target_col="target"
    )

    id_to_row = {str(row["aug_row_id"]): row for _, row in df.iterrows()}
    for row_dict, pids, p in zip(new_rows, parent_ids, params):
        if len(pids) != 2:
            continue
        lam = p["lam"]
        target_a = id_to_row[pids[0]]["target"]
        target_b = id_to_row[pids[1]]["target"]
        # Both parents share the same class, so either answer is correct.
        expected = target_a if lam < 0.5 else target_b
        assert row_dict["target"] == expected


def test_two_parents_returned_per_interpolated_row() -> None:
    """Every interpolated (non-fallback) row must have exactly two parent IDs."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(5)
    plugin = SmoteTabular()

    _, parent_ids, params = plugin.generate(
        df, {0: 10, 1: 10}, rng, target_col="target"
    )

    for pids, p in zip(parent_ids, params):
        if p.get("lam") is None:
            continue  # fallback row — single parent is expected
        assert len(pids) == 2, f"Expected 2 parents, got {len(pids)}: {pids}"


def test_params_records_lambda() -> None:
    """Each non-fallback params dict must have a 'lam' key with a float in [0, 1]."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(6)
    plugin = SmoteTabular()

    _, _, params = plugin.generate(df, {0: 8, 1: 8}, rng, target_col="target")

    for p in params:
        assert "lam" in p
        if p["lam"] is not None:
            assert 0.0 <= p["lam"] <= 1.0, f"lam={p['lam']} outside [0, 1]"


def test_no_aug_columns_in_returned_rows() -> None:
    """Returned feature dicts must contain no aug_* keys."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(7)
    plugin = SmoteTabular()

    new_rows, _, _ = plugin.generate(df, {0: 4, 1: 4}, rng, target_col="target")

    for row_dict in new_rows:
        aug_keys = [k for k in row_dict if str(k).startswith("aug_")]
        assert not aug_keys, f"Found aug_* keys in output row: {aug_keys}"


def test_zero_n_per_class_returns_empty() -> None:
    """With all-zero counts, generate() must return three empty lists."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(8)
    plugin = SmoteTabular()

    new_rows, parent_ids, params = plugin.generate(
        df, {0: 0, 1: 0}, rng, target_col="target"
    )

    assert new_rows == []
    assert parent_ids == []
    assert params == []


def test_disjoint_pairing_no_group_reuse() -> None:
    """Every source group must appear in at most one pair across all classes."""
    df = _make_realistic_df_with_ids()
    rng = np.random.default_rng(9)
    plugin = SmoteTabular()

    _, parent_ids, params = plugin.generate(
        df, {0: 20, 1: 20}, rng, target_col="target"
    )

    # Collect all (parent_a_group, parent_b_group) pairs that appear.
    # A group appearing in two *different* pairs violates disjoint pairing.
    group_to_pair: dict[str, tuple[str, str]] = {}
    id_to_group = {str(row["aug_row_id"]): str(row["_group_id"]) for _, row in df.iterrows()}

    for pids, p in zip(parent_ids, params):
        if p.get("lam") is None or len(pids) != 2:
            continue
        gid_a = id_to_group[pids[0]]
        gid_b = id_to_group[pids[1]]
        canonical = (min(gid_a, gid_b), max(gid_a, gid_b))
        for gid in (gid_a, gid_b):
            if gid in group_to_pair:
                assert group_to_pair[gid] == canonical, (
                    f"Group {gid!r} appeared in two different pairs: "
                    f"{group_to_pair[gid]} and {canonical}"
                )
            else:
                group_to_pair[gid] = canonical


# ---------------------------------------------------------------------------
# Lineage invariants — all three fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name", ["small_tabular_df", "grouped_tabular_df", "realistic_tabular_df"]
)
def test_all_lineage_invariants_smote(
    request: pytest.FixtureRequest, fixture_name: str
) -> None:
    """All eight lineage invariants must hold when using smote."""
    source_df = request.getfixturevalue(fixture_name)
    result = _run_augment_smote(source_df)
    original_counts = source_df["target"].value_counts().to_dict()
    known_ids = set(result["aug_row_id"])
    id_to_group = dict(zip(result["aug_row_id"], result["aug_source_group"]))
    synthetic = result[~result["aug_is_original"]]

    # 1. Every row has a non-empty aug_source_group.
    assert result["aug_source_group"].notna().all()
    assert (result["aug_source_group"] != "").all()

    # 2. Every row has at least one parent ID.
    assert result["aug_parent_ids"].apply(lambda p: len(p) >= 1).all()

    # 3. Every parent ID exists in the output.
    for pids in result["aug_parent_ids"]:
        for pid in pids:
            assert pid in known_ids, f"Parent {pid!r} not found in output"

    # 4. Each synthetic row's aug_source_group matches ALL its parents' groups.
    #    For two-parent SMOTE both parents are relabeled to the same pair label.
    for _, row in synthetic.iterrows():
        for pid in row["aug_parent_ids"]:
            assert row["aug_source_group"] == id_to_group[pid], (
                f"Synthetic row {row['aug_row_id']!r} has group "
                f"{row['aug_source_group']!r} but parent {pid!r} has "
                f"{id_to_group[pid]!r}"
            )

    # 5. No group references more than 2 distinct original sources.
    for group, sub in result.groupby("aug_source_group"):
        orig_parent_ids = {
            pid
            for pids in sub["aug_parent_ids"]
            for pid in pids
            if pid.startswith("orig:")
        }
        assert len(orig_parent_ids) <= 2, (
            f"Group {group!r} references {len(orig_parent_ids)} original sources"
        )

    # 6. multiplier=2 exactly doubles each class (within rounding).
    result_counts = result.groupby("target").size().to_dict()
    for cls, n_orig in original_counts.items():
        assert result_counts[cls] == round(2.0 * n_orig), (
            f"Class {cls}: expected {round(2.0 * n_orig)}, got {result_counts[cls]}"
        )

    # 7. Original rows are byte-for-byte unchanged.
    feature_cols = [
        c
        for c in source_df.columns
        if c not in ("subject_id",) and not str(c).startswith("aug_")
    ]
    originals = result[result["aug_is_original"]].reset_index(drop=True)
    for col in feature_cols:
        pd.testing.assert_series_equal(
            originals[col].reset_index(drop=True),
            source_df[col].reset_index(drop=True),
            check_names=False,
        )

    # 8. Same seed produces identical output.
    result2 = _run_augment_smote(source_df, seed=42)
    pd.testing.assert_frame_equal(result, result2)
