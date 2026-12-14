"""Compare tabular augmentation techniques on a fixed, all-real test set.

Usage
-----
    uv run python run_comparison_pipeline.py               # Telco churn
    uv run python run_comparison_pipeline_diabetes.py      # Pima diabetes
    uv run python run_comparison_pipeline.py --seeds 42 --seeds 43 --seeds 44
    uv run python run_comparison_pipeline.py smote --multipliers 2
    uv run python run_comparison_pipeline.py --no-analyze  # data checks only

Protocol (the same as ``compare_image_techniques.py``)
--------
1. The real rows are split once (seed 0, stratified) into an 80% train pool and
   a 20% test set. The test set holds real rows only and is the same for every
   condition, so all scores compare directly.
2. ``original`` trains on the train pool as it is. Every other condition runs
   df-augment on the train pool only, so no test row (or anything made from
   one) reaches training.
3. Before training, each training set is checked: no test row may be the
   source of any training group, and every synthetic row's parents must be
   training originals. The run stops if either check fails.
4. df-analyze is given the training set with ``--df-train`` and the real test
   set with ``--df-tests``, so its holdout score comes from the real test rows
   and not from a random split of augmented data. ``--grouper
   aug_source_group`` also keeps every synthetic row with its parent(s) inside
   df-analyze's internal tuning folds.
5. One df-analyze table per (technique, multiplier, seed) goes to
   ``results.csv``; the mean and std over seeds of the holdout scores, without
   feature selection, go to ``summary.csv``. Runs already scored are skipped
   unless ``--force`` is given, so rerunning a command resumes it.

Only the ``holdout`` column is comparable across conditions. df-analyze's
``5-fold`` column is cross-validation inside the training set, which holds
synthetic rows for every condition but ``original``.

df-analyze runs in its own virtualenv. Set ``DF_ANALYZE_DIR`` if it does not
live next to this repo.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from sklearn.model_selection import train_test_split

import df_augment
from df_augment.config import AugmentConfig
from df_augment.io.loader import load

REPO_ROOT = Path(__file__).parent
DF_ANALYZE_DIR = Path(os.environ.get("DF_ANALYZE_DIR", REPO_ROOT.parent / "df-analyze"))
SPLIT_SEED = 0
TEST_SIZE = 0.2
TARGET = "target"
GROUP_COL = "aug_source_group"
TECHNIQUES = [
    "original",
    "gaussian_noise",
    "random_oversample",
    "scaling_jitter",
    "feature_masking",
    "smote",
]
DEFAULT_HTUNE_TRIALS = 20


def load_telco() -> pd.DataFrame:
    """Telco Customer Churn, cleaned, with ``target`` and a ``CustomerID`` column."""
    df = pd.read_excel(REPO_ROOT / "Telco_customer_churn.xlsx")
    drop_cols = [
        "Count", "Country", "State", "City", "Zip Code", "Lat Long", "Latitude",
        "Longitude",
        "Churn Label",  # string copy of the target
        "Churn Score",  # model score derived from the outcome
        "CLTV",  # derived metric
        "Churn Reason",  # only filled for churned customers
    ]  # fmt: skip
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    # A few rows hold " " instead of a number.
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())
    return df.rename(columns={"Churn Value": TARGET})


def load_diabetes() -> pd.DataFrame:
    """Pima Indians Diabetes from OpenML, with ``target`` and a ``subject_id`` column."""
    from sklearn.datasets import fetch_openml

    df = fetch_openml("diabetes", version=1, as_frame=True, parser="auto").frame.copy()
    df[TARGET] = (df["class"] == "tested_positive").astype(int)
    df = df.drop(columns=["class"])
    df.insert(0, "subject_id", [f"P{i + 1:04d}" for i in range(len(df))])
    return df


def load_adult() -> pd.DataFrame:
    """Adult Income from OpenML — binary: income >50K (1) or <=50K (0)."""
    from sklearn.datasets import fetch_openml

    df = fetch_openml("adult", version=2, as_frame=True, parser="auto").frame.copy()
    df[TARGET] = (df["class"].str.strip().isin([">50K", ">50K."])).astype(int)
    df = df.drop(columns=["class"])
    # education-num duplicates education string; fnlwgt is a census weight, not a feature
    df = df.drop(columns=["education-num", "fnlwgt"], errors="ignore")
    df = df.dropna().reset_index(drop=True)
    df.insert(0, "subject_id", [f"A{i + 1:05d}" for i in range(len(df))])
    return df


def load_heart() -> pd.DataFrame:
    """Heart Disease (Cleveland) from OpenML — binary: disease present (1) or absent (0)."""
    from sklearn.datasets import fetch_openml

    df = fetch_openml(
        "heart-disease", version=1, as_frame=True, parser="auto"
    ).frame.copy()
    df[TARGET] = (df["target"] > 0).astype(int)
    df = df.dropna().reset_index(drop=True)
    df.insert(0, "subject_id", [f"H{i + 1:03d}" for i in range(len(df))])
    return df


@dataclass(frozen=True)
class Dataset:
    load: Callable[[], pd.DataFrame]
    id_col: str  # one value per source row: the group each row starts in
    work_dir: Path


DATASETS = {
    "telco": Dataset(load_telco, "CustomerID", REPO_ROOT / "tabular_eval" / "telco"),
    "diabetes": Dataset(
        load_diabetes, "subject_id", REPO_ROOT / "tabular_eval" / "diabetes"
    ),
    "adult": Dataset(load_adult, "subject_id", REPO_ROOT / "tabular_eval" / "adult"),
    "heart": Dataset(load_heart, "subject_id", REPO_ROOT / "tabular_eval" / "heart"),
}


def _df_analyze_python() -> Path:
    return DF_ANALYZE_DIR / ".venv" / "bin" / "python"


def _splits(ds: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the train pool and the fixed real test set, saving them once."""
    ds.work_dir.mkdir(parents=True, exist_ok=True)
    pool_path = ds.work_dir / "train_pool.parquet"
    test_path = ds.work_dir / "test.parquet"
    if not pool_path.exists():
        df = ds.load()
        df[ds.id_col] = df[ds.id_col].astype(str)
        pool, test = train_test_split(
            df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SPLIT_SEED
        )
        pool.reset_index(drop=True).to_parquet(pool_path, index=False)
        test.reset_index(drop=True).to_parquet(test_path, index=False)
    return pd.read_parquet(pool_path), pd.read_parquet(test_path)


def _augmented(
    ds: Dataset, technique: str, pool: pd.DataFrame, multiplier: float, seed: int
) -> pd.DataFrame:
    """Return df-augment's output for the train pool, with all lineage columns.

    ``original`` uses the identity technique at x1, which adds no rows but still
    gives every original its ``aug_source_group``.
    """
    name, mult = (
        ("identity", 1.0) if technique == "original" else (technique, multiplier)
    )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "pool.parquet"
        pool.to_parquet(src, index=False)
        config = AugmentConfig(
            data=src,
            out=Path(tmp) / "out.parquet",
            techniques=[name],
            multiplier=mult,
            target=TARGET,
            group_col=ds.id_col,
            seed=seed,
        )
        return df_augment.augment(load(src, ds.id_col), config)


def _sources(group: str) -> list[str]:
    """Source IDs behind a group label: ``pair:A|B`` -> ``[A, B]``."""
    if group.startswith("pair:"):
        return group.removeprefix("pair:").split("|")
    return [group]


def check_train_test(train: pd.DataFrame, test_ids: list[str]) -> dict[str, object]:
    """Check *train* (df-augment output) shares no lineage with the test rows.

    *test_ids* are the source IDs of the real test rows. Fails if a test row is
    the source of any training group, or if a synthetic training row has a
    parent that is not a training original.
    """
    train_sources = {s for g in train[GROUP_COL].unique() for s in _sources(str(g))}
    shared = train_sources & set(test_ids)
    originals = set(train.loc[train["aug_is_original"], "aug_row_id"])
    synthetic = train[~train["aug_is_original"]]
    foreign_parents = sum(
        p not in originals for parents in synthetic["aug_parent_ids"] for p in parents
    )
    return {
        "train_rows": len(train),
        "train_synthetic": len(synthetic),
        "test_rows": len(test_ids),
        "test_rows_in_a_train_group": len(shared),
        "parents_outside_train": int(foreign_parents),
        "passed": not shared and foreign_parents == 0,
    }


def _for_df_analyze(df: pd.DataFrame, id_col: str, groups: pd.Series) -> pd.DataFrame:
    """Features and target, plus the group column df-analyze's ``--grouper`` reads.

    Lineage columns and the row ID are dropped: an ID unique to each row is
    not a feature.
    """
    keep = [
        c
        for c in df.columns
        if not str(c).startswith("aug_") and c not in ("_group_id", id_col)
    ]
    out = df[keep].copy()
    out[GROUP_COL] = groups.astype(str).to_numpy()
    return out


def _run_df_analyze(
    train_csv: Path,
    test_csv: Path,
    out: Path,
    seed: int,
    htune_trials: int,
    classifiers: list[str] | None = None,
) -> pd.DataFrame:
    """Tune on *train_csv*, score on *test_csv*; return df-analyze's final table."""
    clfs = classifiers or ["lgbm", "rf", "lr", "dummy"]
    cmd = [
        str(_df_analyze_python()),
        str(DF_ANALYZE_DIR / "df-analyze.py"),
        f"--df-train={train_csv}",
        f"--df-tests={test_csv}",
        f"--outdir={out}",
        "--mode=classify",
        f"--target={TARGET}",
        f"--grouper={GROUP_COL}",
        f"--seed={seed}",
        "--classifiers", *clfs,
        "--feat-select", "filter",
        "--embed-select", "none",
        "--htune-trials", str(htune_trials),
    ]  # fmt: skip
    log = out / "df-analyze.log"
    with log.open("w") as fh:
        proc = subprocess.run(
            cmd, cwd=DF_ANALYZE_DIR, stdout=fh, stderr=subprocess.STDOUT, check=False
        )
    if proc.returncode != 0:
        raise RuntimeError(f"df-analyze failed (exit {proc.returncode}); see {log}")
    tables = sorted(
        p for p in out.rglob("*final_performances*.csv") if "per_target" not in p.stem
    )
    if not tables:
        raise RuntimeError(f"df-analyze wrote no final_performances table; see {log}")
    df = pd.read_csv(tables[0])
    return df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds of the holdout scores, without feature selection."""
    rows = results[(results["selection"] == "none") & (results["model"] != "dummy")]
    keys = ["technique", "multiplier", "model", "metric"]
    summary = rows.groupby(keys)["holdout"].agg(["mean", "std", "count"])
    summary = summary.rename(
        columns={"mean": "holdout_mean", "std": "holdout_std", "count": "seeds"}
    )
    return summary.round(4).reset_index()


def _auroc_table(summary: pd.DataFrame) -> pd.DataFrame:
    """AUROC as ``mean ± std`` per condition (rows) and model (columns)."""
    auroc = summary[summary["metric"] == "auroc"].copy()
    auroc["condition"] = (
        auroc["technique"] + " x" + auroc["multiplier"].map("{:g}".format)
    )
    auroc["cell"] = auroc.apply(
        lambda r: (
            f"{r.holdout_mean:.4f}"
            + ("" if pd.isna(r.holdout_std) else f" ± {r.holdout_std:.4f}")
        ),
        axis=1,
    )
    return auroc.pivot(index="condition", columns="model", values="cell")


def _plan(techniques: list[str], multipliers: list[float]) -> list[tuple[str, float]]:
    """Expand techniques x multipliers; ``original`` runs once, at x1."""
    runs: list[tuple[str, float]] = []
    for technique in techniques:
        if technique == "original":
            runs.append((technique, 1.0))
        else:
            runs.extend((technique, mult) for mult in multipliers)
    return runs


def run(
    dataset: str,
    techniques: list[str],
    multipliers: list[float],
    seeds: list[int],
    htune_trials: int = DEFAULT_HTUNE_TRIALS,
    classifiers: list[str] | None = None,
    no_analyze: bool = False,
    force: bool = False,
) -> None:
    """Run the comparison for *dataset*; see the module docstring."""
    if dataset not in DATASETS:
        raise typer.BadParameter(f"dataset must be one of {sorted(DATASETS)}")
    unknown = sorted(set(techniques) - set(TECHNIQUES))
    if unknown:
        raise typer.BadParameter(f"unknown technique(s) {unknown}; use {TECHNIQUES}")
    if not no_analyze and not _df_analyze_python().exists():
        raise typer.BadParameter(
            f"df-analyze virtualenv not found under {DF_ANALYZE_DIR}"
        )

    ds = DATASETS[dataset]
    results_path = ds.work_dir / "results.csv"
    pool, test = _splits(ds)
    test_ids = test[ds.id_col].astype(str).tolist()
    done = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    scored = (
        set()
        if done.empty
        else set(
            done[["technique", "multiplier", "seed"]].itertuples(index=False, name=None)
        )
    )
    runs = [(t, m, s) for t, m in _plan(techniques, multipliers) for s in seeds]
    print(f"{dataset}: train pool {len(pool)} rows, real test set {len(test)} rows.")

    for i, (technique, mult, seed) in enumerate(runs, start=1):
        key = f"{technique}_x{mult:g}_s{seed}"
        tag = f"[{i}/{len(runs)}] {key}"
        if not force and not no_analyze and (technique, mult, seed) in scored:
            print(f"{tag}: already scored, skipping (use --force).")
            continue

        start = time.time()
        train = _augmented(ds, technique, pool, mult, seed)
        report = check_train_test(train, test_ids)
        print(f"{tag}: train/test lineage check {report}", flush=True)
        if not report["passed"]:
            raise typer.Exit(code=1)
        if no_analyze:
            continue

        out = ds.work_dir / key
        out.mkdir(exist_ok=True)
        train_csv, test_csv = out / "train.csv", out / "test.csv"
        _for_df_analyze(train, ds.id_col, train[GROUP_COL]).to_csv(
            train_csv, index=False
        )
        _for_df_analyze(test, ds.id_col, test[ds.id_col]).to_csv(test_csv, index=False)

        print(f"{tag}: df-analyze on {len(train)} rows (log: {out / 'df-analyze.log'})")
        table = _run_df_analyze(
            train_csv, test_csv, out, seed, htune_trials, classifiers
        )
        table.insert(0, "dataset", dataset)
        table.insert(1, "technique", technique)
        table.insert(2, "multiplier", mult)
        table.insert(3, "seed", seed)
        table["train_rows"] = len(train)
        table["test_rows"] = len(test)
        table["minutes"] = round((time.time() - start) / 60, 1)

        if not done.empty:
            same = (
                (done["technique"] == technique)
                & (done["multiplier"] == mult)
                & (done["seed"] == seed)
            )
            done = done[~same]
        done = pd.concat([done, table], ignore_index=True)
        done.to_csv(results_path, index=False)

    if done.empty:
        return
    summary = summarize(done)
    summary.to_csv(ds.work_dir / "summary.csv", index=False)
    print(f"\nHoldout AUROC on the real {dataset} test set (mean ± std over seeds):")
    print(_auroc_table(summary).to_string())
    print(f"\nAll scores: {results_path}\nSummary: {ds.work_dir / 'summary.csv'}")


def make_app(dataset: str | None = None) -> typer.Typer:
    """CLI for one dataset, or with a ``--dataset`` option when *dataset* is None."""
    app = typer.Typer(add_completion=False)

    @app.command()
    def main(
        techniques: list[str] = typer.Argument(
            None, help=f"Default: all of {TECHNIQUES}."
        ),
        dataset_opt: str = typer.Option(
            dataset or "telco",
            "--dataset",
            help=f"One of {sorted(DATASETS)}.",
            hidden=dataset is not None,
        ),
        multipliers: list[float] = typer.Option(
            [1.5], help="Repeat for several sizes."
        ),
        seeds: list[int] = typer.Option([42], help="Repeat for several seeds."),
        htune_trials: int = typer.Option(
            DEFAULT_HTUNE_TRIALS, help="df-analyze trials."
        ),
        no_analyze: bool = typer.Option(
            False, "--no-analyze", help="Build data and run checks only."
        ),
        force: bool = typer.Option(
            False, "--force", help="Re-run conditions already scored."
        ),
    ) -> None:
        run(
            dataset_opt,
            techniques or TECHNIQUES,
            multipliers,
            seeds,
            htune_trials=htune_trials,
            no_analyze=no_analyze,
            force=force,
        )

    return app


if __name__ == "__main__":
    make_app()()
