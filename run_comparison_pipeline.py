"""
Full pipeline: Telco Churn → augment with 5 techniques → df-analyze → compare results.

Usage:
    uv run python run_comparison_pipeline.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
EXCEL = HERE / "Telco_customer_churn.xlsx"
DATA_DIR = HERE / "pipeline_data"
RESULTS_DIR = HERE / "pipeline_results"
DF_ANALYZE = Path(__file__).resolve().parent.parent / "df-analyze" / "df-analyze.py"
DF_ANALYZE_PYTHON = DF_ANALYZE.parent / ".venv" / "bin" / "python"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

TECHNIQUES = ["original", "gaussian_noise", "random_oversample", "scaling_jitter", "feature_masking", "smote"]

# ---------------------------------------------------------------------------
# Step 1: Load and clean the dataset
# ---------------------------------------------------------------------------
def load_clean() -> pd.DataFrame:
    print("Loading Telco_customer_churn.xlsx ...")
    df = pd.read_excel(EXCEL)

    # Drop columns that are irrelevant (geo info, redundant churn columns, ID meta)
    drop_cols = [
        "Count", "Country", "State", "City", "Zip Code",
        "Lat Long", "Latitude", "Longitude",
        "Churn Label",    # duplicate of Churn Value (string version)
        "Churn Score",    # future-leaking score
        "CLTV",           # customer lifetime value (derived metric)
        "Churn Reason",   # only filled for churned customers → leaks target
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Fix Total Charges: has a few rows with " " (whitespace) → convert to float
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())

    # Rename target column to something simple
    df = df.rename(columns={"Churn Value": "target"})

    print(f"  Shape after cleaning: {df.shape}")
    print(f"  Target distribution: {df['target'].value_counts().to_dict()}")
    return df


# ---------------------------------------------------------------------------
# Step 2: Augment with each technique
# ---------------------------------------------------------------------------
def build_augmented(df_clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return a dict of {technique_name: DataFrame} for all 6 datasets."""
    from df_augment import AugmentConfig, augment
    from df_augment.io.loader import load as df_load

    datasets: dict[str, pd.DataFrame] = {}

    # Save clean CSV temporarily so we can use the loader (adds _group_id)
    tmp_csv = DATA_DIR / "_tmp_clean.csv"
    df_clean.to_csv(tmp_csv, index=False)

    # original — no augmentation
    df_with_ids = df_load(tmp_csv, group_col="CustomerID")
    # Strip aug_* and internal columns for df-analyze
    orig_out = df_with_ids.drop(columns=["_group_id"])
    datasets["original"] = orig_out
    print(f"  original: {orig_out.shape}")

    # Augmented variants
    for technique in TECHNIQUES[1:]:  # skip "original"
        print(f"  Augmenting with {technique} ...")
        df_with_ids = df_load(tmp_csv, group_col="CustomerID")

        config = AugmentConfig(
            data=tmp_csv,
            out=DATA_DIR / f"_tmp_{technique}.parquet",
            techniques=[technique],
            multiplier=1.5,   # 50% more rows per class
            target="target",
            group_col="CustomerID",
            seed=42,
        )
        result = augment(df_with_ids, config)

        # Drop lineage columns — df-analyze doesn't need them
        aug_cols = [c for c in result.columns if str(c).startswith("aug_") or c == "_group_id"]
        result = result.drop(columns=aug_cols)
        # Also drop CustomerID from augmented rows (synthetic rows have no real ID)
        # Keep it in — df-analyze will just treat it as a categorical feature or ignore it
        # Actually CustomerID is unique per row so it would confuse the model — drop it
        if "CustomerID" in result.columns:
            result = result.drop(columns=["CustomerID"])

        datasets[technique] = result
        print(f"  {technique}: {result.shape}")

    tmp_csv.unlink(missing_ok=True)
    return datasets


# ---------------------------------------------------------------------------
# Step 3: Save CSVs for df-analyze
# ---------------------------------------------------------------------------
def save_csvs(datasets: dict[str, pd.DataFrame]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, df in datasets.items():
        # For original, also drop CustomerID
        if "CustomerID" in df.columns:
            df = df.drop(columns=["CustomerID"])
        path = DATA_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        paths[name] = path
        print(f"  Saved {path.name}  ({len(df)} rows, {len(df.columns)} cols)")
    return paths


# ---------------------------------------------------------------------------
# Step 4: Run df-analyze on each dataset
# ---------------------------------------------------------------------------
def run_df_analyze(csv_path: Path, outdir: Path) -> None:
    cmd = [
        str(DF_ANALYZE_PYTHON),
        str(DF_ANALYZE),
        f"--df={csv_path}",
        f"--outdir={outdir}",
        "--mode=classify",
        "--target=target",
        "--classifiers", "lgbm", "rf", "lr", "dummy",
        "--feat-select", "filter",
        "--embed-select", "none",
        "--htune-trials", "20",
    ]
    print(f"  Running df-analyze on {csv_path.name} ...")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DF_ANALYZE.parent))
    if result.returncode != 0:
        print(f"  [ERROR] df-analyze failed for {csv_path.name}:")
        print(result.stderr[-2000:])  # last 2000 chars of stderr
    else:
        print(f"  Done: {csv_path.name}")


# ---------------------------------------------------------------------------
# Step 5: Parse results
# ---------------------------------------------------------------------------
def find_results_csv(outdir: Path) -> Path | None:
    """Find final_performances.csv inside the hashed subdirectory."""
    for p in outdir.rglob("final_performances.csv"):
        return p
    return None


def parse_results(outdir: Path, name: str) -> pd.DataFrame | None:
    csv = find_results_csv(outdir)
    if csv is None:
        print(f"  [WARN] No results found for {name}")
        return None
    df = pd.read_csv(csv)
    df["dataset"] = name
    return df


def print_comparison_table(all_results: list[pd.DataFrame]) -> None:
    combined = pd.concat(all_results, ignore_index=True)

    print("\n" + "=" * 80)
    print("RESULTS COMPARISON — Holdout Performance")
    print("=" * 80)

    for metric in ["acc", "auroc"]:
        metric_df = combined[combined["metric"] == metric].copy()
        if metric_df.empty:
            continue

        # Best holdout score per dataset (across all models + selection methods)
        best = (
            metric_df.groupby("dataset")["holdout"]
            .max()
            .reindex(TECHNIQUES)
            .dropna()
        )
        print(f"\n{metric.upper()} — Best holdout score per dataset:")
        print(f"  {'Dataset':<22} {'Holdout':>10}  {'vs Original':>12}")
        orig_score = best.get("original", None)
        for dataset, score in best.items():
            diff = f"{score - orig_score:+.4f}" if orig_score is not None and dataset != "original" else "  (baseline)"
            print(f"  {dataset:<22} {score:>10.4f}  {diff:>12}")

    print("\n" + "=" * 80)
    print("DETAILED — Best holdout AUROC per model per dataset")
    print("=" * 80)
    auroc_df = combined[combined["metric"] == "auroc"]
    pivot = (
        auroc_df.groupby(["dataset", "model"])["holdout"]
        .max()
        .unstack("model")
        .reindex(TECHNIQUES)
        .dropna(how="all")
    )
    print(pivot.round(4).to_string())
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not EXCEL.exists():
        print(f"ERROR: Dataset not found at {EXCEL}")
        sys.exit(1)

    if not DF_ANALYZE.exists():
        print(f"ERROR: df-analyze not found at {DF_ANALYZE}")
        sys.exit(1)

    # Step 1: Clean
    print("\n--- Step 1: Load & clean dataset ---")
    df_clean = load_clean()

    # Step 2 & 3: Augment and save CSVs (skip if already done)
    csv_paths: dict[str, Path] = {
        name: DATA_DIR / f"{name}.csv" for name in TECHNIQUES
    }
    already_done = all(p.exists() for p in csv_paths.values())
    if already_done:
        print("\n--- Step 2 & 3: CSVs already exist, skipping augmentation ---")
        for name, p in csv_paths.items():
            df_check = pd.read_csv(p)
            print(f"  {p.name}  ({len(df_check)} rows)")
    else:
        print("\n--- Step 2: Augment with each technique ---")
        datasets = build_augmented(df_clean)
        print("\n--- Step 3: Save CSVs ---")
        csv_paths = save_csvs(datasets)

    # Step 4: Run df-analyze
    print("\n--- Step 4: Run df-analyze (this will take a while) ---")
    outdirs: dict[str, Path] = {}
    for name, csv_path in csv_paths.items():
        outdir = RESULTS_DIR / name
        outdir.mkdir(exist_ok=True)
        outdirs[name] = outdir
        run_df_analyze(csv_path, outdir)

    # Step 5: Compare
    print("\n--- Step 5: Comparing results ---")
    all_results = []
    for name, outdir in outdirs.items():
        df_res = parse_results(outdir, name)
        if df_res is not None:
            all_results.append(df_res)

    if all_results:
        print_comparison_table(all_results)
        # Save combined CSV
        combined = pd.concat(all_results, ignore_index=True)
        out_csv = RESULTS_DIR / "comparison_summary.csv"
        combined.to_csv(out_csv, index=False)
        print(f"Full results saved to: {out_csv}")
    else:
        print("No results to compare — check errors above.")


if __name__ == "__main__":
    main()
