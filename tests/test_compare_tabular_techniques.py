"""Checks for the helpers in compare_tabular_techniques.py (no df-analyze needed)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import compare_tabular_techniques as ctt


def _train(
    ids: list[str], groups: list[str], parents: list[list[str]], original: list[bool]
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aug_row_id": ids,
            "aug_source_group": groups,
            "aug_parent_ids": parents,
            "aug_is_original": original,
        }
    )


def test_check_passes_when_test_rows_are_untouched() -> None:
    train = _train(
        ["orig:A:0", "orig:B:1", "smote:orig:A:0:orig:B:1:0"],
        ["pair:A|B", "pair:A|B", "pair:A|B"],
        [["orig:A:0"], ["orig:B:1"], ["orig:A:0", "orig:B:1"]],
        [True, True, False],
    )
    report = ctt.check_train_test(train, ["C", "D"])
    assert report["passed"]
    assert report["train_synthetic"] == 1


def test_check_flags_a_test_row_inside_a_training_pair() -> None:
    train = _train(
        ["orig:A:0", "smote:orig:A:0:orig:C:9:0"],
        ["pair:A|C", "pair:A|C"],
        [["orig:A:0"], ["orig:A:0", "orig:C:9"]],
        [True, False],
    )
    report = ctt.check_train_test(train, ["C"])
    assert not report["passed"]
    assert report["test_rows_in_a_train_group"] == 1
    assert report["parents_outside_train"] == 1


def test_plan_runs_original_once_at_x1() -> None:
    runs = ctt._plan(["original", "smote"], [1.5, 2.0])
    assert runs == [("original", 1.0), ("smote", 1.5), ("smote", 2.0)]


def test_split_is_fixed_and_only_the_pool_is_augmented(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "sid": [f"S{i:03d}" for i in range(100)],
            "x": [float(i) for i in range(100)],
            "n": list(range(100)),
            ctt.TARGET: [i % 2 for i in range(100)],
        }
    )
    ds = ctt.Dataset(load=lambda: df.copy(), id_col="sid", work_dir=tmp_path)
    pool, test = ctt._splits(ds)
    assert (len(pool), len(test)) == (80, 20)
    assert set(pool["sid"]).isdisjoint(test["sid"])
    # A second call reuses the saved split.
    _, test2 = ctt._splits(ds)
    assert test2["sid"].tolist() == test["sid"].tolist()

    for technique in ctt.TECHNIQUES:
        train = ctt._augmented(ds, technique, pool, 1.5, seed=42)
        expected = 80 if technique == "original" else 120
        assert len(train) == expected
        assert ctt.check_train_test(train, test["sid"].tolist())["passed"]

    out = ctt._for_df_analyze(train, "sid", train[ctt.GROUP_COL])
    assert sorted(out.columns) == sorted(["x", "n", ctt.TARGET, ctt.GROUP_COL])


def test_summary_averages_holdout_over_seeds_without_selection() -> None:
    rows = []
    for seed, score in [(42, 0.80), (43, 0.82)]:
        for selection in ("none", "assoc"):
            rows.append(
                {
                    "technique": "smote",
                    "multiplier": 1.5,
                    "seed": seed,
                    "model": "lgbm",
                    "selection": selection,
                    "metric": "auroc",
                    "holdout": score if selection == "none" else 0.99,
                }
            )
    summary = ctt.summarize(pd.DataFrame(rows))
    row = summary.iloc[0]
    assert row["holdout_mean"] == 0.81
    assert row["seeds"] == 2
