"""df-augment: lineage-tracked tabular and image data augmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Importing the plug-in sub-packages triggers @register decorators.
import df_augment.plugins.image
import df_augment.plugins.tabular  # noqa: F401
from df_augment import registry
from df_augment.cli import main
from df_augment.config import AugmentConfig
from df_augment.lineage.groups import GroupResolver
from df_augment.lineage.pairing import random_pairs
from df_augment.lineage.tracker import LineageTracker
from df_augment.sizing import rows_to_generate

__all__ = ["AugmentConfig", "augment", "main"]


def augment(df: pd.DataFrame, config: AugmentConfig) -> pd.DataFrame:
    """Augment *df* according to *config* and return the lineage-tracked result.

    The returned DataFrame contains all original rows (unchanged) followed by
    all synthetic rows, each with the full set of ``aug_*`` columns populated.

    Parameters
    ----------
    df:
        Input DataFrame. Must already have a ``_group_id`` column (added by
        :func:`df_augment.io.loader.load`).
    config:
        Validated augmentation configuration.

    Returns
    -------
    pd.DataFrame
        Originals + synthetic rows with all reserved ``aug_*`` columns.
    """
    target_col = config.target

    # --- Sizing -----------------------------------------------------------------
    class_counts: dict[int | str, int] = df[target_col].value_counts().to_dict()
    n_per_class = rows_to_generate(
        class_counts,
        multiplier=config.multiplier,
        balance=config.balance,
    )

    # --- Apply first technique (multi-technique support is future work) --------
    technique_name = config.techniques[0]
    plugin_cls = registry.get(technique_name)
    plugin = plugin_cls()

    # --- Seed sequence ---------------------------------------------------------
    ss = np.random.SeedSequence(config.seed)
    (child_ss,) = ss.spawn(1)
    rng = np.random.default_rng(child_ss)

    # --- Group resolver --------------------------------------------------------
    group_ids: list[str] = df["_group_id"].astype(str).tolist()
    resolver = GroupResolver(group_ids)

    # --- Tracker ---------------------------------------------------------------
    tracker = LineageTracker(
        source_df=df,
        seed=config.seed,
        method=technique_name,
        target_col=target_col,
        one_child_per_parent=getattr(plugin, "one_child_per_parent", True),
    )

    # Record all originals and attach aug_row_id so the plug-in can reference
    # them as parents.
    aug_row_ids: list[str] = []
    for i in range(len(df)):
        rec = tracker.record_original(i)
        aug_row_ids.append(rec["aug_row_id"])

    # Attach aug_row_id to a working copy for the plug-in.
    df_with_ids = df.copy()
    df_with_ids["aug_row_id"] = aug_row_ids

    # --- Pairs for two-parent techniques ---------------------------------------
    # Pairs are made between source groups, never rows, and each group joins at
    # most one pair. A child of a pair then shares one merged group with every
    # original of both groups, so a group-aware split cannot separate them.
    pairs = None
    if plugin.parents_per_row == 2:
        unique_groups = sorted(set(group_ids))
        if len(unique_groups) < 2:
            raise ValueError(
                f"{technique_name!r} mixes two source groups, but the data has "
                f"{len(unique_groups)} group. It needs at least 2."
            )
        pairs = random_pairs(
            unique_groups, np.zeros(len(unique_groups)), same_class=False, rng=rng
        )

    # --- Generate rows --------------------------------------------------------
    result = plugin.generate(
        df_with_ids, n_per_class, rng, pairs=pairs, target_col=config.target
    )
    new_rows, parent_ids_per_row, params_per_row = result[:3]
    soft_labels_per_row = result[3] if len(result) > 3 else [None] * len(new_rows)

    # --- Record synthetic rows via tracker ------------------------------------
    child_seeds = iter(rng.integers(0, 2**31, size=len(new_rows)))
    for features, parent_ids, params, soft_label in zip(
        new_rows, parent_ids_per_row, params_per_row, soft_labels_per_row, strict=True
    ):
        child_seed = int(next(child_seeds))
        tracker.record_synthetic(
            features=features,
            parent_ids=parent_ids,
            params=params,
            child_seed=child_seed,
            resolver=resolver,
            soft_label=soft_label,
        )

    return tracker.build_output(resolver)
