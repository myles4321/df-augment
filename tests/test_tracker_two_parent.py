"""Tracker rules for two-parent rows and soft labels."""

from __future__ import annotations

import pandas as pd
import pytest

from df_augment.lineage.groups import GroupResolver
from df_augment.lineage.tracker import LineageTracker


def _setup() -> tuple[LineageTracker, GroupResolver, list[str]]:
    """Six rows: patients P1, P2, P3 with two scans each, classes 0/1."""
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "target": [0, 0, 1, 1, 0, 1],
            "_group_id": ["P1", "P1", "P2", "P2", "P3", "P3"],
        }
    )
    tracker = LineageTracker(df, seed=0, method="mix", target_col="target")
    resolver = GroupResolver(df["_group_id"].tolist())
    ids = [tracker.record_original(i)["aug_row_id"] for i in range(len(df))]
    return tracker, resolver, ids


def _mix(
    tracker: LineageTracker,
    resolver: GroupResolver,
    parents: list[str],
    soft: list[float] | None = None,
) -> None:
    tracker.record_synthetic(
        {"x": 0.0, "target": 0}, parents, {}, 1, resolver, soft_label=soft
    )


def test_child_and_both_parent_groups_share_one_merged_group() -> None:
    tracker, resolver, ids = _setup()
    _mix(tracker, resolver, [ids[0], ids[2]], [0.7, 0.3])
    out = tracker.build_output(resolver)
    merged = "pair:P1|P2"
    # All four originals of P1 and P2, and the child, carry the pair group.
    assert set(out.iloc[[0, 1, 2, 3, 6]]["aug_source_group"]) == {merged}
    assert set(out.iloc[[4, 5]]["aug_source_group"]) == {"P3"}


def test_parents_from_the_same_group_are_refused() -> None:
    tracker, resolver, ids = _setup()
    with pytest.raises(ValueError, match="different source groups"):
        _mix(tracker, resolver, [ids[0], ids[1]])


def test_a_parent_cannot_make_a_second_mixed_child() -> None:
    tracker, resolver, ids = _setup()
    _mix(tracker, resolver, [ids[0], ids[2]])
    with pytest.raises(ValueError, match="at most one mixed row"):
        _mix(tracker, resolver, [ids[0], ids[3]])


def test_repeat_children_allowed_when_rule_is_off() -> None:
    df = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "target": [0, 0, 0], "_group_id": ["P1", "P2", "P3"]}
    )
    tracker = LineageTracker(
        df, seed=0, method="smote", target_col="target", one_child_per_parent=False
    )
    resolver = GroupResolver(df["_group_id"].tolist())
    ids = [tracker.record_original(i)["aug_row_id"] for i in range(len(df))]
    _mix(tracker, resolver, [ids[0], ids[1]])
    _mix(tracker, resolver, [ids[0], ids[1]])  # same pair, second child: allowed
    with pytest.raises(ValueError, match="already part of a pair"):
        _mix(tracker, resolver, [ids[0], ids[2]])  # new partner: still refused
    out = tracker.build_output(resolver)
    assert set(out.iloc[[0, 1, 3, 4]]["aug_source_group"]) == {"pair:P1|P2"}


def test_other_rows_of_a_used_pair_may_still_mix() -> None:
    tracker, resolver, ids = _setup()
    _mix(tracker, resolver, [ids[0], ids[2]])
    _mix(tracker, resolver, [ids[1], ids[3]])  # same group pair, fresh rows


def test_group_cannot_join_a_second_pair() -> None:
    tracker, resolver, ids = _setup()
    _mix(tracker, resolver, [ids[0], ids[2]])
    with pytest.raises(ValueError, match="already part of a pair"):
        _mix(tracker, resolver, [ids[1], ids[4]])


def test_three_parents_are_refused() -> None:
    tracker, resolver, ids = _setup()
    with pytest.raises(ValueError, match="1 or 2 parents"):
        _mix(tracker, resolver, [ids[0], ids[2], ids[4]])


@pytest.mark.parametrize(
    ("soft", "match"),
    [([1.0], "expected 2"), ([1.2, -0.2], "negative"), ([0.6, 0.6], "sum to 1")],
)
def test_bad_soft_label_is_refused(soft: list[float], match: str) -> None:
    tracker, resolver, ids = _setup()
    with pytest.raises(ValueError, match=match):
        _mix(tracker, resolver, [ids[0], ids[2]], soft)


def test_soft_labels_fill_originals_with_one_hot() -> None:
    tracker, resolver, ids = _setup()
    _mix(tracker, resolver, [ids[0], ids[2]], [0.7, 0.3])
    out = tracker.build_output(resolver)
    soft = out["aug_label_soft"].tolist()
    assert soft[:6] == [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]] + [
        [1.0, 0.0],
        [0.0, 1.0],
    ]
    assert soft[6] == [0.7, 0.3]


def test_no_soft_label_column_without_soft_labels() -> None:
    tracker, resolver, ids = _setup()
    tracker.record_synthetic({"x": 0.0, "target": 0}, [ids[0]], {}, 1, resolver)
    assert "aug_label_soft" not in tracker.build_output(resolver).columns
