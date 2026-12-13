"""Checks for the helpers in compare_image_techniques.py (no DeepTune needed)."""

from __future__ import annotations

import pandas as pd

from compare_image_techniques import _plan, check_grouped_split, summarize


def _rows(ids: list[str], groups: list[str], parents: list[list[str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {"aug_row_id": ids, "aug_source_group": groups, "aug_parent_ids": parents}
    )


def test_grouped_split_passes_when_lineage_stays_together() -> None:
    splits = {
        "train": _rows(["a", "a1"], ["g1", "g1"], [[], ["a"]]),
        "val": _rows(["b"], ["g2"], [[]]),
        "test": _rows(["c", "c1"], ["g3", "g3"], [[], ["c"]]),
    }
    report = check_grouped_split(splits)
    assert report["passed"]
    assert report["groups"] == 3


def test_grouped_split_flags_a_child_opposite_its_parent() -> None:
    splits = {
        "train": _rows(["a"], ["g1"], [[]]),
        "val": _rows([], [], []),
        "test": _rows(["a1"], ["g1"], [["a"]]),
    }
    report = check_grouped_split(splits)
    assert not report["passed"]
    assert report["groups_in_two_splits"] == 1
    assert report["children_split_from_a_parent"] == 1


def test_plan_skips_mixing_above_one_and_a_half() -> None:
    runs = _plan(["baseline", "augmix", "cutmix"], [1.5, 2.0])
    assert runs == [
        ("baseline", 1.0),
        ("augmix", 1.5),
        ("augmix", 2.0),
        ("cutmix", 1.5),
    ]


def test_summary_averages_seeds_and_ignores_smoke_tests() -> None:
    results = pd.DataFrame(
        {
            "condition": ["baseline"] * 3,
            "multiplier": [1.0] * 3,
            "seed": [42, 43, 42],
            "epochs": [10, 10, 1],
            "test_accuracy": [0.90, 0.92, 0.10],
            "test_macro_f1": [0.89, 0.91, 0.10],
            "test_loss": [0.4, 0.3, 2.0],
        }
    )
    summary = summarize(results)
    row = summary.loc[("baseline", 1.0)]
    assert row["seeds"] == 2
    assert row["test_accuracy_mean"] == 0.91
