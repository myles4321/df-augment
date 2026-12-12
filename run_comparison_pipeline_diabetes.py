"""
Full pipeline: Pima Diabetes → augment with 5 techniques → df-analyze → compare results.

Usage:
    uv run python run_comparison_pipeline_diabetes.py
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
DATA_DIR = HERE / "pipeline_data_diabetes"
RESULTS_DIR = HERE / "pipeline_results_diabetes"
DF_ANALYZE = Path(__file__).resolve().parent.parent / "df-analyze" / "df-analyze.py"
DF_ANALYZE_PYTHON = DF_ANALYZE.parent / ".venv" / "bin" / "python"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

TECHNIQUES = ["original", "gaussian_noise", "random_oversample", "scaling_jitter", "feature_masking", "smote"]

# ---------------------------------------------------------------------------
# Step 1: Load dataset
# ---------------------------------------------------------------------------
def load_clean() -> pd.DataFrame:
    print("Downloading Pima Indians Diabetes from OpenML ...")
    from sklearn.datasets import fetch_openml
    data = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = data.frame.copy()

    # Target: "tested_positive" / "tested_negative" → 1 / 0
    df["target"] = (df["class"] == "tested_positive").astype(int)
    df = df.drop(columns=["class"])

    # All 8 features are already numeric — no cleaning needed
    # Add a subject ID as the group column
    df.insert(0, "subject_id", [f"P{i+1:04d}" for i in range(len(df))])

    print(f"  Shape: {df.shape}")
    print(f"  Features: {[c for c in df.columns if c not in ('subject_id', 'target')]}")
    print(f"  Target distribution: {df['target'].value_counts().to_dict()}")
    return df


# ---------------------------------------------------------------------------
# Step 2: Augment with each technique
# ---------------------------------------------------------------------------
def build_augmented(df_clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from df_augment import AugmentConfig, augment
    from df_augment.io.loader import load as df_load

    datasets: dict[str, pd.DataFrame] = {}

    tmp_csv = DATA_DIR / "_tmp_clean.csv"
    df_clean.to_csv(tmp_csv, index=False)

    # original
    df_with_ids = df_load(tmp_csv, group_col="subject_id")
    datasets["original"] = df_with_ids.drop(columns=["_group_id"])
    print(f"  original: {datasets['original'].shape}")

    for technique in TECHNIQUES[1:]:
        print(f"  Augmenting with {technique} ...")
        df_with_ids = df_load(tmp_csv, group_col="subject_id")

        config = AugmentConfig(
            data=tmp_csv,
            out=DATA_DIR / f"_tmp_{technique}.parquet",
            techniques=[technique],
            multiplier=1.5,
            target="target",
            group_col="subject_id",
            seed=42,
        )
        result = augment(df_with_ids, config)

        drop_cols = [c for c in result.columns if str(c).startswith("aug_") or c in ("_group_id", "subject_id")]
        result = result.drop(columns=drop_cols)
        datasets[technique] = result
        print(f"  {technique}: {result.shape}")

    tmp_csv.unlink(missing_ok=True)
    return datasets


# ---------------------------------------------------------------------------
# Step 3: Save CSVs
# ---------------------------------------------------------------------------
def save_csvs(datasets: dict[str, pd.DataFrame]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, df in datasets.items():
        if "subject_id" in df.columns:
            df = df.drop(columns=["subject_id"])
        path = DATA_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        paths[name] = path
        print(f"  Saved {path.name}  ({len(df)} rows, {len(df.columns)} cols)")
    return paths


# ---------------------------------------------------------------------------
# Step 4: Run df-analyze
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
        print(result.stderr[-2000:])
    else:
        print(f"  Done: {csv_path.name}")


# ---------------------------------------------------------------------------
# Step 5: Parse and compare results
# ---------------------------------------------------------------------------
def find_results_csv(outdir: Path) -> Path | None:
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
    print("PIMA DIABETES — Results Comparison (Holdout Performance)")
    print("=" * 80)

    for metric in ["acc", "auroc", "bal-acc", "f1"]:
        m = combined[combined["metric"] == metric].copy()
        if m.empty:
            continue
        best = m.groupby("dataset")["holdout"].max().reindex(TECHNIQUES).dropna()
        orig = best.get("original", None)
        print(f"\n{metric.upper()}:")
        for name, score in best.items():
            diff = f"{score - orig:+.4f}" if name != "original" and orig is not None else "(baseline)"
            print(f"  {name:<22} {score:.4f}  {diff}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not DF_ANALYZE.exists():
        print(f"ERROR: df-analyze not found at {DF_ANALYZE}")
        sys.exit(1)

    # Step 1
    print("\n--- Step 1: Load dataset ---")
    df_clean = load_clean()

    # Steps 2 & 3: skip if CSVs already exist
    csv_paths: dict[str, Path] = {name: DATA_DIR / f"{name}.csv" for name in TECHNIQUES}
    if all(p.exists() for p in csv_paths.values()):
        print("\n--- Steps 2 & 3: CSVs already exist, skipping augmentation ---")
        for name, p in csv_paths.items():
            rows = len(pd.read_csv(p))
            print(f"  {p.name}  ({rows} rows)")
    else:
        print("\n--- Step 2: Augment ---")
        datasets = build_augmented(df_clean)
        print("\n--- Step 3: Save CSVs ---")
        csv_paths = save_csvs(datasets)

    # Step 4
    print("\n--- Step 4: Run df-analyze (this will take a while) ---")
    outdirs: dict[str, Path] = {}
    for name, csv_path in csv_paths.items():
        outdir = RESULTS_DIR / name
        outdir.mkdir(exist_ok=True)
        outdirs[name] = outdir
        run_df_analyze(csv_path, outdir)

    # Step 5
    print("\n--- Step 5: Comparing results ---")
    all_results = []
    for name, outdir in outdirs.items():
        df_res = parse_results(outdir, name)
        if df_res is not None:
            all_results.append(df_res)

    if all_results:
        print_comparison_table(all_results)
        combined = pd.concat(all_results, ignore_index=True)
        out_csv = RESULTS_DIR / "comparison_summary.csv"
        combined.to_csv(out_csv, index=False)
        print(f"\nFull results saved to: {out_csv}")
    else:
        print("No results to compare — check errors above.")


if __name__ == "__main__":
    main()
