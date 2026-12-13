"""SMOTE plug-in: interpolates between disjoint pairs of same-class rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from df_augment.plugins.base import Row
from df_augment.registry import register


def _form_disjoint_pairs(
    class_df: pd.DataFrame,
    rng: np.random.Generator,
    used_groups: set[str],
) -> list[tuple[str, str, pd.Series, pd.Series]]:
    """Form disjoint cross-group row pairs within a single class.

    Uses the ``_group_id`` column when present; falls back to ``aug_row_id``
    (treating every row as its own group) when it is absent.

    Groups already present in *used_groups* are excluded before pairing.
    Newly paired groups are added to *used_groups* in-place, preventing
    cross-class reuse — a group that appears in both class 0 and class 1 will
    only ever be paired in the first class it is processed.

    Groups are shuffled deterministically with *rng*, then zipped into
    consecutive (even, odd) index pairs.  If the number of available groups is
    odd, the last group is left unpaired and does not contribute to synthesis.
    One representative row is chosen at random from each group.

    Parameters
    ----------
    class_df:
        Rows belonging to one class label. Must contain ``aug_row_id``.
    rng:
        Seeded NumPy Generator — consumed for the shuffle and row selection.
    used_groups:
        Mutable set of group IDs already committed to a pair in a previous
        class. Updated in-place as new pairs are formed.

    Returns
    -------
    list of (aug_row_id_A, aug_row_id_B, row_A, row_B) tuples.
    """
    group_col = "_group_id" if "_group_id" in class_df.columns else "aug_row_id"

    # Preserve insertion order, deduplicate, exclude already-paired groups.
    all_groups: list[str] = list(dict.fromkeys(class_df[group_col].astype(str)))
    available: list[str] = [g for g in all_groups if g not in used_groups]

    # Shuffle deterministically with the caller's seeded RNG.
    perm = rng.permutation(len(available))
    available = [available[int(i)] for i in perm]

    pairs: list[tuple[str, str, pd.Series, pd.Series]] = []
    for k in range(0, len(available) - 1, 2):
        gid_a = available[k]
        gid_b = available[k + 1]
        rows_a = class_df[class_df[group_col].astype(str) == gid_a]
        rows_b = class_df[class_df[group_col].astype(str) == gid_b]
        # Pick one representative row from each group.
        row_a = rows_a.iloc[int(rng.integers(0, len(rows_a)))]
        row_b = rows_b.iloc[int(rng.integers(0, len(rows_b)))]
        pairs.append(
            (
                str(row_a["aug_row_id"]),
                str(row_b["aug_row_id"]),
                row_a,
                row_b,
            )
        )
        # Commit these groups so no later class can re-pair them.
        used_groups.add(gid_a)
        used_groups.add(gid_b)

    return pairs


@register
class SmoteTabular:
    """Leakage-free SMOTE: interpolate between disjoint pairs of same-class rows.

    For each pair (A, B) drawn from the same class, synthetic rows are
    produced by:

        x_new = x_A + λ × (x_B − x_A),   λ ~ Uniform[0, 1]

    **Leakage guarantee**: pairs are disjoint — once two source groups are
    locked into a pair, neither group can appear in any other pair across any
    class.  Every synthetic row from pair (A, B) receives
    ``aug_source_group = "pair:<min(A,B)>|<max(A,B)>"``, so a GroupKFold
    splitter will always keep both original rows and all their synthetic
    children on the same side of every split.

    Column handling
    ---------------
    * **Float columns** — direct linear interpolation.
    * **Integer columns** — interpolated in float space, then ``round()``
      and cast back to the original dtype.
    * **Non-numeric / text columns (including the target)** — copied from the
      closer parent: parent A when λ < 0.5, parent B when λ ≥ 0.5.  Because
      pairs are always same-class, the target label is identical on both
      parents regardless of which parent is chosen.
    * ``aug_*`` columns and ``_group_id`` are never included in output rows.

    When a class contains only one unique group (no cross-group pair is
    possible), the technique falls back to copying rows verbatim — identical
    to random oversampling — so the requested synthetic-row count is still met.

    Parameters
    ----------
    (none — λ is drawn fresh for every synthetic row from the caller's RNG)
    """

    name = "smote"
    modality = "tabular"
    parents_per_row = 2
    # A disjoint pair may make several children (different λ); they all share
    # the pair's merged group, so this stays leakage-free.
    one_child_per_parent = False
    sizing = "multiplier"
    needs_fit = False

    def generate(
        self,
        df: pd.DataFrame,
        n_per_class: dict[int | str, int],
        rng: np.random.Generator,
        pairs: list[tuple[str, str]] | None = None,
        target_col: str = "target",
    ) -> tuple[list[Row], list[list[str]], list[dict[str, Any]]]:
        """Sample disjoint same-class pairs and interpolate between them.

        Parameters
        ----------
        df:
            Source DataFrame. Must already have ``aug_row_id`` on every row.
            ``_group_id`` is used for group-aware disjoint pairing when present.
        n_per_class:
            How many synthetic rows to produce per class label.
        rng:
            Seeded NumPy Generator for this technique.
        pairs:
            Unused — SMOTE computes its own disjoint pairs internally from
            ``_group_id`` so that the caller's ``GroupResolver`` receives
            two-parent ``parent_ids`` and enforces the disjoint-pairing rule.
        target_col:
            Name of the target/label column — never interpolated numerically.
        """
        feature_cols = [
            c for c in df.columns if not str(c).startswith("aug_") and c != "_group_id"
        ]

        numeric_cols = [
            c
            for c in feature_cols
            if c != target_col and pd.api.types.is_numeric_dtype(df[c])
        ]
        float_cols = [c for c in numeric_cols if pd.api.types.is_float_dtype(df[c])]
        int_cols = [c for c in numeric_cols if pd.api.types.is_integer_dtype(df[c])]

        new_rows: list[Row] = []
        parent_ids_per_row: list[list[str]] = []
        params_per_row: list[dict[str, Any]] = []

        # Track paired groups globally across all classes — a group that
        # appears in multiple classes must only be paired once.
        used_groups: set[str] = set()

        for cls, n_new in n_per_class.items():
            if n_new <= 0:
                continue
            class_df = df[df[target_col] == cls]
            if class_df.empty:
                continue

            class_pairs = _form_disjoint_pairs(class_df, rng, used_groups)

            if not class_pairs:
                # Fallback: class has only one unique unpaired group — no
                # cross-group interpolation is possible.  Copy rows verbatim
                # so that the requested count is still produced (single-parent).
                indices = rng.integers(0, len(class_df), size=n_new)
                for idx_val in indices:
                    src_row = class_df.iloc[int(idx_val)]
                    new_rows.append({col: src_row[col] for col in feature_cols})
                    parent_ids_per_row.append([str(src_row["aug_row_id"])])
                    params_per_row.append({"lam": None})
                continue

            # Cycle through available pairs to meet the requested count.
            # Multiple synthetic rows from the same pair use different λ values.
            for i in range(n_new):
                id_a, id_b, row_a, row_b = class_pairs[i % len(class_pairs)]
                lam = float(rng.random())

                features: Row = {}

                # Float columns: direct linear interpolation.
                for c in float_cols:
                    features[c] = float(row_a[c]) + lam * (
                        float(row_b[c]) - float(row_a[c])
                    )

                # Integer columns: interpolate in float space, round, cast back.
                for c in int_cols:
                    val = float(row_a[c]) + lam * (float(row_b[c]) - float(row_a[c]))
                    features[c] = df[c].dtype.type(round(val))

                # Non-numeric columns (including the target): copy from the
                # closer parent — A when λ < 0.5, B when λ ≥ 0.5.
                closer = row_a if lam < 0.5 else row_b
                for c in feature_cols:
                    if c not in float_cols and c not in int_cols:
                        features[c] = closer[c]

                new_rows.append(features)
                parent_ids_per_row.append([id_a, id_b])
                params_per_row.append({"lam": round(lam, 6)})

        return new_rows, parent_ids_per_row, params_per_row
