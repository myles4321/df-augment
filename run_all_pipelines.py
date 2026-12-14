"""
Run the leakage-free evaluation pipeline across all 4 datasets and write
clean results to datasets/{name}/ for submission.

Output layout
-------------
datasets/
    telco/
        original.csv          full raw dataset (before split)
        train_pool.csv        80% split used for training
        test.csv              fixed 20% real-only test set
        gaussian_noise.csv    augmented train pool
        random_oversample.csv
        scaling_jitter.csv
        feature_masking.csv
        smote.csv
        comparison_summary.csv   AUROC per technique vs original baseline
    diabetes/   (same structure)
    adult/      (same structure)
    heart/      (same structure)
    all_datasets_summary.csv     cross-dataset AUROC table

Usage
-----
    uv run python run_all_pipelines.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import compare_tabular_techniques as ctt

HERE = Path(__file__).resolve().parent
DATASETS_DIR = HERE / "datasets"
TECHNIQUES = ctt.TECHNIQUES  # original + 5 augmentation techniques
MULTIPLIER = 1.5
SEED = 42

# Per-dataset settings: large datasets use fewer classifiers and trials
# to keep runtime reasonable (adult has 45K+ rows)
DATASET_CONFIG: dict[str, dict] = {
    "telco": {"htune_trials": 20, "classifiers": ["lgbm", "rf", "lr", "dummy"]},
    "diabetes": {"htune_trials": 20, "classifiers": ["lgbm", "rf", "lr", "dummy"]},
    "adult": {"htune_trials": 10, "classifiers": ["lgbm", "lr", "dummy"]},
    "heart": {"htune_trials": 20, "classifiers": ["lgbm", "rf", "lr", "dummy"]},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_submission_csvs(name: str, ds: ctt.Dataset) -> None:
    """Write original, train_pool, test, and one CSV per technique to datasets/{name}/."""
    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    pool, test = ctt._splits(ds)

    # Full original dataset (pool + test combined, no augmentation)
    full = pd.concat([pool, test], ignore_index=True)
    id_col = ds.id_col
    _strip = lambda df: df.drop(columns=[id_col], errors="ignore")

    _strip(full).to_csv(out_dir / "original.csv", index=False)
    _strip(pool).to_csv(out_dir / "train_pool.csv", index=False)
    _strip(test).to_csv(out_dir / "test.csv", index=False)
    print(
        f"  Saved original.csv ({len(full):,} rows), train_pool.csv ({len(pool):,}), test.csv ({len(test):,})"
    )

    for technique in TECHNIQUES[1:]:  # skip "original" — that's already saved above
        train_aug = ctt._augmented(ds, technique, pool, MULTIPLIER, SEED)
        feature_df = ctt._for_df_analyze(train_aug, id_col, train_aug[ctt.GROUP_COL])
        # Drop the aug_source_group grouper column — the submission CSVs are plain features + target
        feature_df = feature_df.drop(columns=[ctt.GROUP_COL], errors="ignore")
        feature_df.to_csv(out_dir / f"{technique}.csv", index=False)
        print(f"  Saved {technique}.csv ({len(feature_df):,} rows)")


def _build_comparison_summary(name: str, ds: ctt.Dataset) -> pd.DataFrame | None:
    """Read tabular_eval/{name}/results.csv and build a tidy AUROC summary."""
    results_path = ds.work_dir / "results.csv"
    if not results_path.exists():
        print(f"  [WARN] No results.csv for {name} — skipping summary")
        return None

    results = pd.read_csv(results_path)
    # Best holdout AUROC per technique (across models, no feature selection)
    auroc = results[
        (results["metric"] == "auroc")
        & (results["selection"] == "none")
        & (results["model"] != "dummy")
    ]
    best = auroc.groupby("technique")["holdout"].max().reindex(TECHNIQUES).dropna()

    baseline = best.get("original")
    rows = []
    for technique, score in best.items():
        rows.append(
            {
                "dataset": name,
                "technique": technique,
                "auroc": round(float(score), 4),
                "vs_baseline": "—"
                if technique == "original"
                else f"{score - baseline:+.4f}",
            }
        )

    summary = pd.DataFrame(rows)
    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "comparison_summary.csv", index=False)
    return summary


def _print_table(summary: pd.DataFrame, name: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {name.upper()} — AUROC on fixed real test set (holdout)")
    print(f"{'=' * 60}")
    print(f"  {'Technique':<24} {'AUROC':>7}  {'vs baseline':>12}")
    print(f"  {'-' * 46}")
    for _, row in summary.iterrows():
        star = " ★" if str(row["vs_baseline"]).startswith("+") else ""
        print(
            f"  {row['technique']:<24} {row['auroc']:>7.4f}  {row['vs_baseline']!s:>12}{star}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    DATASETS_DIR.mkdir(exist_ok=True)
    all_summaries: list[pd.DataFrame] = []

    for name, ds in ctt.DATASETS.items():
        print(f"\n{'#' * 60}")
        print(f"#  DATASET: {name.upper()}")
        print(f"{'#' * 60}")

        # Run the fixed-protocol evaluation (resume-safe)
        print("\n[1/3] Running leakage-free evaluation ...")
        cfg = DATASET_CONFIG.get(name, {"htune_trials": 20, "classifiers": None})
        ctt.run(
            dataset=name,
            techniques=TECHNIQUES,
            multipliers=[MULTIPLIER],
            seeds=[SEED],
            htune_trials=cfg["htune_trials"],
            classifiers=cfg["classifiers"],
        )

        # Save the submission CSVs
        print(f"\n[2/3] Saving submission CSVs to datasets/{name}/ ...")
        _save_submission_csvs(name, ds)

        # Build comparison_summary.csv
        print("\n[3/3] Building comparison_summary.csv ...")
        summary = _build_comparison_summary(name, ds)
        if summary is not None:
            _print_table(summary, name)
            all_summaries.append(summary)

    # Cross-dataset AUROC table
    if all_summaries:
        combined = pd.concat(all_summaries, ignore_index=True)
        pivot = combined.pivot(index="technique", columns="dataset", values="auroc")
        pivot = pivot.reindex(TECHNIQUES)

        print(f"\n{'=' * 70}")
        print("  FULL CROSS-DATASET AUROC SUMMARY (leakage-free, fixed test set)")
        print(f"{'=' * 70}")
        print(pivot.to_string())

        combined.to_csv(DATASETS_DIR / "all_datasets_summary.csv", index=False)
        print("\nSaved: datasets/all_datasets_summary.csv")


if __name__ == "__main__":
    main()
