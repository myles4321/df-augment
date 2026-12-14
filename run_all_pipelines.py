"""
Unified pipeline: run all 5 tabular augmentation techniques on 4 datasets,
then evaluate each with df-analyze and store results.

Output layout:
    datasets/
        telco/
            original.csv, gaussian_noise.csv, ..., smote.csv
            comparison_summary.csv
        diabetes/
            original.csv, gaussian_noise.csv, ..., smote.csv
            comparison_summary.csv
        adult/
            original.csv, gaussian_noise.csv, ..., smote.csv
            comparison_summary.csv
        heart/
            original.csv, gaussian_noise.csv, ..., smote.csv
            comparison_summary.csv

Usage:
    uv run python run_all_pipelines.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATASETS_DIR = HERE / "datasets"
DF_ANALYZE = HERE.parent / "df-analyze" / "df-analyze.py"
DF_ANALYZE_PYTHON = DF_ANALYZE.parent / ".venv" / "bin" / "python"

TECHNIQUES = [
    "original",
    "gaussian_noise",
    "random_oversample",
    "scaling_jitter",
    "feature_masking",
    "smote",
]


# ---------------------------------------------------------------------------
# Dataset loaders  (one function per dataset)
# ---------------------------------------------------------------------------

def load_telco() -> tuple[pd.DataFrame, str, str]:
    """Returns (df, group_col, target_col)."""
    excel = HERE / "Telco_customer_churn.xlsx"
    if not excel.exists():
        raise FileNotFoundError(
            f"Telco dataset not found at {excel}.\n"
            "Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
        )
    print("  Loading Telco_customer_churn.xlsx ...")
    df = pd.read_excel(excel)

    drop_cols = [
        "Count", "Country", "State", "City", "Zip Code",
        "Lat Long", "Latitude", "Longitude",
        "Churn Label", "Churn Score", "CLTV", "Churn Reason",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())
    df = df.rename(columns={"Churn Value": "target"})
    return df, "CustomerID", "target"


def load_diabetes() -> tuple[pd.DataFrame, str, str]:
    print("  Downloading Pima Diabetes from OpenML ...")
    from sklearn.datasets import fetch_openml
    data = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = data.frame.copy()
    df["target"] = (df["class"] == "tested_positive").astype(int)
    df = df.drop(columns=["class"])
    df.insert(0, "subject_id", [f"P{i+1:04d}" for i in range(len(df))])
    return df, "subject_id", "target"


def load_adult() -> tuple[pd.DataFrame, str, str]:
    """Adult Income dataset — binary: income >50K (1) or <=50K (0)."""
    print("  Downloading Adult Income from OpenML ...")
    from sklearn.datasets import fetch_openml
    data = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    df = data.frame.copy()

    # Target: ">50K" → 1, "<=50K" → 0
    df["target"] = (df["class"].str.strip().isin([">50K", ">50K."])).astype(int)
    df = df.drop(columns=["class"])

    # Drop education-num (redundant with education string) and fnlwgt (census weight)
    df = df.drop(columns=["education-num", "fnlwgt"], errors="ignore")

    # Drop rows with missing values (native-country and occupation have some)
    df = df.dropna().reset_index(drop=True)

    df.insert(0, "subject_id", [f"A{i+1:05d}" for i in range(len(df))])
    print(f"  Shape: {df.shape}")
    print(f"  Target distribution: {df['target'].value_counts().to_dict()}")
    return df, "subject_id", "target"


def load_heart() -> tuple[pd.DataFrame, str, str]:
    """Heart Disease (Cleveland) — binary: disease present (1) or absent (0)."""
    print("  Downloading Heart Disease from OpenML ...")
    from sklearn.datasets import fetch_openml
    data = fetch_openml("heart-disease", version=1, as_frame=True, parser="auto")
    df = data.frame.copy()

    # Target: 0 = no disease, 1-4 = disease present → binarise
    df["target"] = (df["target"] > 0).astype(int)

    # Drop rows with missing values (a few '?' values exist)
    df = df.dropna().reset_index(drop=True)

    df.insert(0, "subject_id", [f"H{i+1:03d}" for i in range(len(df))])
    print(f"  Shape: {df.shape}")
    print(f"  Target distribution: {df['target'].value_counts().to_dict()}")
    return df, "subject_id", "target"


DATASET_LOADERS: dict[str, tuple] = {
    "telco":    (load_telco,    "telco"),
    "diabetes": (load_diabetes, "diabetes"),
    "adult":    (load_adult,    "adult"),
    "heart":    (load_heart,    "heart"),
}


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def build_augmented(
    df_clean: pd.DataFrame,
    group_col: str,
    target_col: str,
    tmp_dir: Path,
) -> dict[str, pd.DataFrame]:
    from df_augment import AugmentConfig, augment
    from df_augment.io.loader import load as df_load

    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_csv = tmp_dir / "_source.csv"
    df_clean.to_csv(tmp_csv, index=False)

    datasets: dict[str, pd.DataFrame] = {}

    # Original — load with group IDs then strip internal columns
    df_with_ids = df_load(tmp_csv, group_col=group_col)
    orig = df_with_ids.drop(columns=["_group_id"])
    # Drop group col from original too — not a feature
    if group_col in orig.columns:
        orig = orig.drop(columns=[group_col])
    datasets["original"] = orig
    print(f"    original: {orig.shape}")

    for technique in TECHNIQUES[1:]:
        print(f"    {technique} ...")
        df_with_ids = df_load(tmp_csv, group_col=group_col)
        config = AugmentConfig(
            data=tmp_csv,
            out=tmp_dir / f"_{technique}.parquet",
            techniques=[technique],
            multiplier=1.5,
            target=target_col,
            group_col=group_col,
            seed=42,
        )
        result = augment(df_with_ids, config)

        drop_cols = [
            c for c in result.columns
            if str(c).startswith("aug_") or c in ("_group_id", group_col)
        ]
        result = result.drop(columns=drop_cols)
        datasets[technique] = result
        print(f"    {technique}: {result.shape}")

    tmp_csv.unlink(missing_ok=True)
    return datasets


# ---------------------------------------------------------------------------
# Save CSVs into datasets/{name}/
# ---------------------------------------------------------------------------

def save_csvs(
    datasets: dict[str, pd.DataFrame],
    out_dir: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for technique, df in datasets.items():
        path = out_dir / f"{technique}.csv"
        df.to_csv(path, index=False)
        paths[technique] = path
        print(f"    Saved {path.name}  ({len(df):,} rows × {len(df.columns)} cols)")
    return paths


# ---------------------------------------------------------------------------
# df-analyze
# ---------------------------------------------------------------------------

def run_df_analyze(
    csv_path: Path,
    outdir: Path,
    target_col: str,
    n_rows: int,
) -> None:
    # Tune classifiers and trials based on dataset size
    if n_rows >= 10_000:
        classifiers = ["lgbm", "lr", "dummy"]
        trials = "10"
    else:
        classifiers = ["lgbm", "rf", "lr", "dummy"]
        trials = "20"

    cmd = [
        str(DF_ANALYZE_PYTHON),
        str(DF_ANALYZE),
        f"--df={csv_path}",
        f"--outdir={outdir}",
        "--mode=classify",
        f"--target={target_col}",
        "--classifiers", *classifiers,
        "--feat-select", "filter",
        "--embed-select", "none",
        "--htune-trials", trials,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DF_ANALYZE.parent))
    if result.returncode != 0:
        print(f"    [ERROR] df-analyze failed for {csv_path.name}:")
        print(result.stderr[-2000:])
    else:
        print(f"    Done: {csv_path.name}")


# ---------------------------------------------------------------------------
# Parse results and build comparison_summary.csv
# ---------------------------------------------------------------------------

def find_final_performances(outdir: Path) -> Path | None:
    for p in outdir.rglob("final_performances.csv"):
        return p
    return None


def build_comparison_summary(
    result_dirs: dict[str, Path],
    out_dir: Path,
    dataset_name: str,
) -> pd.DataFrame | None:
    rows = []
    baseline_auroc: float | None = None

    for technique in TECHNIQUES:
        outdir = result_dirs.get(technique)
        if outdir is None:
            continue
        perf_csv = find_final_performances(outdir)
        if perf_csv is None:
            print(f"    [WARN] No final_performances.csv for {technique}")
            continue

        df = pd.read_csv(perf_csv)
        auroc_rows = df[df["metric"] == "auroc"]
        if auroc_rows.empty:
            continue
        best_auroc = auroc_rows["holdout"].max()

        if technique == "original":
            baseline_auroc = best_auroc

        rows.append({
            "dataset": dataset_name,
            "technique": technique,
            "auroc": round(best_auroc, 4),
        })

    if not rows:
        return None

    summary = pd.DataFrame(rows)
    if baseline_auroc is not None:
        summary["vs_baseline"] = summary["auroc"].apply(
            lambda x: "—" if x == baseline_auroc else f"{x - baseline_auroc:+.4f}"
        )

    out_path = out_dir / "comparison_summary.csv"
    summary.to_csv(out_path, index=False)
    return summary


def print_summary_table(summary: pd.DataFrame, dataset_name: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {dataset_name.upper()} — AUROC Comparison (holdout)")
    print(f"{'=' * 60}")
    print(f"  {'Technique':<22} {'AUROC':>7}  {'vs baseline':>12}")
    print(f"  {'-' * 44}")
    for _, row in summary.iterrows():
        marker = " ★" if row["technique"] != "original" and not str(row["vs_baseline"]).startswith("-") and row["vs_baseline"] != "—" else ""
        print(f"  {row['technique']:<22} {row['auroc']:>7.4f}  {str(row['vs_baseline']):>12}{marker}")


# ---------------------------------------------------------------------------
# Single dataset pipeline
# ---------------------------------------------------------------------------

def run_dataset(name: str, loader_fn) -> pd.DataFrame | None:
    out_dir = DATASETS_DIR / name
    tmp_dir = HERE / "_tmp" / name

    print(f"\n{'#' * 60}")
    print(f"#  DATASET: {name.upper()}")
    print(f"{'#' * 60}")

    # Step 1: load
    print(f"\n[1/4] Loading {name} ...")
    df_clean, group_col, target_col = loader_fn()
    print(f"  Shape: {df_clean.shape}  |  target: {target_col}  |  group: {group_col}")

    # Step 2 & 3: augment + save CSVs (skip if already done)
    csv_paths: dict[str, Path] = {t: out_dir / f"{t}.csv" for t in TECHNIQUES}
    if all(p.exists() for p in csv_paths.values()):
        print(f"\n[2/4] CSVs already exist in datasets/{name}/ — skipping augmentation.")
        for t, p in csv_paths.items():
            rows = len(pd.read_csv(p))
            print(f"  {p.name}  ({rows:,} rows)")
    else:
        print(f"\n[2/4] Augmenting with all 5 techniques ...")
        datasets = build_augmented(df_clean, group_col, target_col, tmp_dir)

        print(f"\n[3/4] Saving CSVs to datasets/{name}/ ...")
        csv_paths = save_csvs(datasets, out_dir)

    # Clean up tmp dir
    if tmp_dir.exists():
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Step 4: df-analyze
    print(f"\n[4/4] Running df-analyze on each variant ...")
    n_rows = len(pd.read_csv(csv_paths["original"]))
    result_dirs: dict[str, Path] = {}

    for technique in TECHNIQUES:
        csv_path = csv_paths[technique]
        outdir = HERE / "_dfanalyze_results" / name / technique
        result_dirs[technique] = outdir

        perf = find_final_performances(outdir)
        if perf is not None:
            print(f"    {technique}: already done (skipping)")
            continue

        outdir.mkdir(parents=True, exist_ok=True)
        print(f"    Running df-analyze: {technique} ...")
        run_df_analyze(csv_path, outdir, target_col, n_rows)

    # Step 5: build summary
    summary = build_comparison_summary(result_dirs, out_dir, name)
    if summary is not None:
        print_summary_table(summary, name)

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not DF_ANALYZE.exists():
        print(f"ERROR: df-analyze not found at {DF_ANALYZE}")
        print("Expected location: ../df-analyze/df-analyze.py")
        sys.exit(1)
    if not DF_ANALYZE_PYTHON.exists():
        print(f"ERROR: df-analyze venv not found at {DF_ANALYZE_PYTHON}")
        sys.exit(1)

    DATASETS_DIR.mkdir(exist_ok=True)

    all_summaries: list[pd.DataFrame] = []

    for name, (loader_fn, _) in DATASET_LOADERS.items():
        summary = run_dataset(name, loader_fn)
        if summary is not None:
            all_summaries.append(summary)

    # Print final cross-dataset overview
    if all_summaries:
        combined = pd.concat(all_summaries, ignore_index=True)
        print(f"\n{'=' * 60}")
        print("  FULL CROSS-DATASET AUROC SUMMARY")
        print(f"{'=' * 60}")
        pivot = combined.pivot(index="technique", columns="dataset", values="auroc")
        pivot = pivot.reindex(TECHNIQUES)
        print(pivot.to_string())
        combined.to_csv(DATASETS_DIR / "all_datasets_summary.csv", index=False)
        print(f"\nFull summary saved to: datasets/all_datasets_summary.csv")


if __name__ == "__main__":
    main()
