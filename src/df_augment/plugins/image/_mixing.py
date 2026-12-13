"""Choose (anchor, partner) rows for two-parent techniques (MixUp, CutMix).

Rules
-----
* The two rows of a mix come from the two groups of one pre-computed group
  pair, one row from each side.
* Each original row is used in at most one mix, as anchor or as partner.
* The anchor sets the new row's class, so each class ``c`` needs exactly
  ``n_per_class[c]`` anchors of class ``c``.

Finding anchors and partners that meet all three rules at once is a flow
problem. At ``--multiplier 1.5`` on a balanced set, every row must be used
exactly once, which a greedy pass rarely manages. The flow network is:

    source -> class c        capacity n_per_class[c]   (anchors wanted)
    class c -> side (p, S)   capacity class-c rows on side S of pair p
    side (p, S) -> pair p    unbounded
    pair p -> sink           capacity min(|A_p|, |B_p|) (mixes pair p can hold)

Pair *p* making *m* mixes uses *m* rows on each side: its anchors on that side
plus partners for the other side's anchors. Any leftover row can be a partner,
so these capacities are exactly the conditions for a valid choice.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


def plan_mixes(
    df: pd.DataFrame,
    n_per_class: dict[Any, int],
    pairs: list[tuple[str, str]] | None,
    rng: np.random.Generator,
    target_col: str,
    technique: str,
) -> list[tuple[int, int]]:
    """Return ``(anchor_pos, partner_pos)`` positional row indices into *df*.

    Raises
    ------
    ValueError
        If *pairs* is missing, or if some class cannot get its anchors without
        reusing a row.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    if pairs is None:
        raise ValueError(f"{technique!r} needs group pairs; none were passed.")

    wanted = {c: n for c, n in n_per_class.items() if n > 0}
    if not wanted:
        return []

    groups = df["_group_id"].astype(str).to_numpy()
    labels = df[target_col].to_numpy()
    rows_of: dict[str, list[int]] = defaultdict(list)
    for pos, gid in enumerate(groups):
        rows_of[gid].append(pos)

    # Shuffle so that, when there is slack, which pairs and rows get used is
    # random rather than set by row order.
    pair_order = [pairs[i] for i in rng.permutation(len(pairs))]
    for gid, rows in rows_of.items():
        rows_of[gid] = [rows[i] for i in rng.permutation(len(rows))]

    classes = sorted(wanted, key=str)
    class_node = {c: 2 + i for i, c in enumerate(classes)}
    next_node = 2 + len(classes)
    side_node: dict[tuple[int, str], int] = {}  # (pair index, group id) -> node
    edges: dict[tuple[int, int], int] = {}

    for c, n in wanted.items():
        edges[(0, class_node[c])] = n
    for p, (gid_a, gid_b) in enumerate(pair_order):
        pair_node = next_node
        next_node += 1
        edges[(pair_node, 1)] = min(len(rows_of[gid_a]), len(rows_of[gid_b]))
        for gid in (gid_a, gid_b):
            side = next_node
            next_node += 1
            side_node[(p, gid)] = side
            edges[(side, pair_node)] = len(rows_of[gid])
            counts = pd.Series(labels[rows_of[gid]]).value_counts()
            for c, k in counts.items():
                if c in class_node:
                    edges[(class_node[c], side)] = int(k)

    src, dst = zip(*edges, strict=True)
    graph = csr_matrix(
        (list(edges.values()), (src, dst)), shape=(next_node, next_node), dtype=np.int32
    )
    flow = maximum_flow(graph, 0, 1).flow.tocsr()

    shortfalls = []
    for c, n in wanted.items():
        made = int(flow[0, class_node[c]])
        if made < n:
            shortfalls.append(f"class {c!r}: {made} of {n}")
    if shortfalls:
        raise ValueError(
            f"{technique!r} cannot make the requested rows without reusing a "
            f"parent (each original may parent one mixed row): "
            f"{'; '.join(shortfalls)}. A mixing technique can add at most about "
            "half the rows, so use --multiplier 1.5 or less."
        )

    # Read off how many class-c anchors each side supplies, then pick rows.
    anchors_on: dict[tuple[int, str], list[int]] = defaultdict(list)
    for (p, gid), side in side_node.items():
        for c in classes:
            k = int(flow[class_node[c], side])
            if k > 0:
                of_class = [r for r in rows_of[gid] if labels[r] == c][:k]
                anchors_on[(p, gid)].extend(of_class)

    mixes: list[tuple[int, int]] = []
    for p, (gid_a, gid_b) in enumerate(pair_order):
        a_anchors, b_anchors = anchors_on[(p, gid_a)], anchors_on[(p, gid_b)]
        a_used, b_used = set(a_anchors), set(b_anchors)
        a_free = [r for r in rows_of[gid_a] if r not in a_used]
        b_free = [r for r in rows_of[gid_b] if r not in b_used]
        mixes.extend(zip(a_anchors, b_free[: len(a_anchors)], strict=True))
        mixes.extend(zip(b_anchors, a_free[: len(b_anchors)], strict=True))
    return mixes
