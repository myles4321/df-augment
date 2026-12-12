"""
Multiplier sweep: test each technique at multipliers 1.5, 2.0, 3.0, 5.0
across both Telco Churn and Pima Diabetes datasets, then compare.

Runs: 2 originals + (5 techniques × 4 multipliers × 2 datasets) = 42 total df-analyze runs.

Usage:
    uv run python run_multiplier_sweep.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "pipeline_sweep_data"
RESULTS_DIR = HERE / "pipeline_sweep_results"
DF_ANALYZE = HERE.parent / "df-analyze" / "df-analyze.py"
DF_ANALYZE_PYTHON = DF_ANALYZE.parent / ".venv" / "bin" / "python"

TECHNIQUES = ["gaussian_noise", "random_oversample", "scaling_jitter", "feature_masking", "smote"]
MULTIPLIERS = [1.5, 2.0, 3.0, 5.0]
DATASETS = ["telco", "diabetes"]

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
for ds in DATASETS:
    (DATA_DIR / ds).mkdir(exist_ok=True)
    (RESULTS_DIR / ds).mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------
def load_telco() -> pd.DataFrame:
    df = pd.read_excel(HERE / "Telco_customer_churn.xlsx")
    drop_cols = ["Count", "Country", "State", "City", "Zip Code", "Lat Long",
                 "Latitude", "Longitude", "Churn Label", "Churn Score", "CLTV", "Churn Reason"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())
    df = df.rename(columns={"Churn Value": "target"})
    return df


def load_diabetes() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml
    data = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = data.frame.copy()
    df["target"] = (df["class"] == "tested_positive").astype(int)
    df = df.drop(columns=["class"])
    df.insert(0, "subject_id", [f"P{i+1:04d}" for i in range(len(df))])
    return df


LOADERS = {"telco": load_telco, "diabetes": load_diabetes}
GROUP_COLS = {"telco": "CustomerID", "diabetes": "subject_id"}

# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
def augment_df(df_clean: pd.DataFrame, group_col: str, technique: str,
               multiplier: float, tmp_csv: Path, out_path: Path) -> pd.DataFrame:
    from df_augment import AugmentConfig, augment
    from df_augment.io.loader import load as df_load

    df_clean.to_csv(tmp_csv, index=False)
    df_with_ids = df_load(tmp_csv, group_col=group_col)

    config = AugmentConfig(
        data=tmp_csv,
        out=out_path,
        techniques=[technique],
        multiplier=multiplier,
        target="target",
        group_col=group_col,
        seed=42,
    )
    result = augment(df_with_ids, config)

    drop_cols = [c for c in result.columns
                 if str(c).startswith("aug_") or c in ("_group_id", group_col)]
    return result.drop(columns=drop_cols)


# ---------------------------------------------------------------------------
# df-analyze runner
# ---------------------------------------------------------------------------
def run_df_analyze(csv_path: Path, outdir: Path) -> bool:
    # Use fewer classifiers and trials for large datasets to keep runtime reasonable
    n_rows = sum(1 for _ in open(csv_path)) - 1
    if n_rows >= 10_000:
        classifiers = ["lgbm", "lr", "dummy"]
        trials = "10"
    else:
        classifiers = ["lgbm", "rf", "lr", "dummy"]
        trials = "15"

    cmd = [
        str(DF_ANALYZE_PYTHON), str(DF_ANALYZE),
        f"--df={csv_path}",
        f"--outdir={outdir}",
        "--mode=classify",
        "--target=target",
        "--classifiers", *classifiers,
        "--feat-select", "filter",
        "--embed-select", "none",
        "--htune-trials", trials,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DF_ANALYZE.parent))
    if result.returncode != 0:
        print(f"    [ERROR] {result.stderr[-500:]}")
        return False
    return True


def find_results_csv(outdir: Path) -> Path | None:
    for p in outdir.rglob("final_performances.csv"):
        return p
    return None


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------
def main() -> None:
    total_runs = 2 + len(TECHNIQUES) * len(MULTIPLIERS) * len(DATASETS)
    run_num = 0

    all_records: list[dict] = []

    for ds_name in DATASETS:
        print(f"\n{'='*70}")
        print(f"DATASET: {ds_name.upper()}")
        print(f"{'='*70}")

        df_clean = LOADERS[ds_name]()
        group_col = GROUP_COLS[ds_name]
        tmp_csv = DATA_DIR / ds_name / "_tmp.csv"

        # --- Original (no augmentation) ---
        run_num += 1
        orig_csv = DATA_DIR / ds_name / "original.csv"
        orig_outdir = RESULTS_DIR / ds_name / "original"
        orig_outdir.mkdir(exist_ok=True)

        if not find_results_csv(orig_outdir):
            print(f"\n[{run_num}/{total_runs}] {ds_name} / original ({len(df_clean)} rows)")
            df_orig = df_clean.drop(columns=[group_col], errors="ignore")
            df_orig.to_csv(orig_csv, index=False)
            ok = run_df_analyze(orig_csv, orig_outdir)
            print(f"    {'done' if ok else 'FAILED'}")
        else:
            print(f"\n[{run_num}/{total_runs}] {ds_name} / original — cached")

        rc = find_results_csv(orig_outdir)
        if rc:
            df_res = pd.read_csv(rc)
            df_res["dataset"] = ds_name
            df_res["technique"] = "original"
            df_res["multiplier"] = 1.0
            all_records.append(df_res)

        # --- Augmented runs ---
        for technique in TECHNIQUES:
            for multiplier in MULTIPLIERS:
                run_num += 1
                tag = f"{technique}_m{multiplier}"
                csv_path = DATA_DIR / ds_name / f"{tag}.csv"
                outdir = RESULTS_DIR / ds_name / tag
                outdir.mkdir(exist_ok=True)

                if not find_results_csv(outdir):
                    print(f"\n[{run_num}/{total_runs}] {ds_name} / {technique} @ {multiplier}x")
                    result_df = augment_df(df_clean, group_col, technique,
                                           multiplier, tmp_csv, outdir / "aug.parquet")
                    result_df.to_csv(csv_path, index=False)
                    print(f"    augmented: {result_df.shape[0]} rows")
                    ok = run_df_analyze(csv_path, outdir)
                    print(f"    df-analyze: {'done' if ok else 'FAILED'}")
                else:
                    print(f"[{run_num}/{total_runs}] {ds_name} / {tag} — cached")

                rc = find_results_csv(outdir)
                if rc:
                    df_res = pd.read_csv(rc)
                    df_res["dataset"] = ds_name
                    df_res["technique"] = technique
                    df_res["multiplier"] = multiplier
                    all_records.append(df_res)

        tmp_csv.unlink(missing_ok=True)

    # ---------------------------------------------------------------------------
    # Results
    # ---------------------------------------------------------------------------
    if not all_records:
        print("\nNo results collected.")
        return

    combined = pd.concat(all_records, ignore_index=True)
    out_csv = RESULTS_DIR / "sweep_summary.csv"
    combined.to_csv(out_csv, index=False)
    print(f"\n\nFull results saved to: {out_csv}")

    print_sweep_results(combined)


def print_sweep_results(combined: pd.DataFrame) -> None:
    auroc = combined[combined["metric"] == "auroc"].copy()
    best = auroc.groupby(["dataset", "technique", "multiplier"])["holdout"].max().reset_index()

    for ds_name in DATASETS:
        ds = best[best["dataset"] == ds_name]
        orig_score = ds[ds["technique"] == "original"]["holdout"].values
        orig = orig_score[0] if len(orig_score) else None

        print(f"\n{'='*70}")
        print(f"AUROC — {ds_name.upper()} (holdout, best model per run)")
        print(f"{'='*70}")
        print(f"  Original baseline: {orig:.4f}" if orig else "  Original: N/A")
        print(f"\n  {'Technique':<22} {'1.5x':>8} {'2.0x':>8} {'3.0x':>8} {'5.0x':>8}  {'peak':>8}")
        print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8}  {'-'*8}")

        for tech in TECHNIQUES:
            row = ds[ds["technique"] == tech]
            scores = []
            for m in MULTIPLIERS:
                s = row[row["multiplier"] == m]["holdout"].values
                scores.append(s[0] if len(s) else float("nan"))
            peak = max((s for s in scores if s == s), default=float("nan"))
            diff = f"+{peak - orig:.4f}" if orig and peak == peak else "N/A"
            score_str = "  ".join(f"{s:.4f}" if s == s else "  N/A " for s in scores)
            print(f"  {tech:<22} {score_str}  {diff:>8}")

    print()


if __name__ == "__main__":
    main()
