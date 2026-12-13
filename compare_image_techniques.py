"""Compare image augmentation techniques on a fixed, all-real test set.

Usage
-----
    uv run python download_cifar10.py      # once, for --dataset cifar10
    uv run python compare_image_techniques.py baseline trivial_augment random_erasing \\
        augmix mixup cutmix --dataset cifar10 --multipliers 1.5 2 --seeds 42 43 44
    uv run python compare_image_techniques.py baseline cutmix --dataset cifar10 \\
        --multipliers 1.5 --epochs 1                       # quick smoke test
    uv run python compare_image_techniques.py mixup --no-train   # data checks only

Protocol
--------
1. The source images are split once (seed 0, stratified) into 70% train pool,
   10% validation and 20% test. Validation and test hold real images only and
   are the same for every condition, so all scores compare directly.
2. ``baseline`` trains on the train pool as it is. Every other condition runs
   df-augment on the train pool only, so no test image (or anything made from
   one) reaches training. Two-parent techniques (MixUp, CutMix) can add at most
   one new row per two originals, so they are skipped above ``--multiplier`` 1.5.
3. Each augmented parquet is first split by DeepTune's own ``split_dataset``
   with ``--grouper aug_source_group``; the run stops if any source group, or
   any child and its parent, land in different splits.
4. Training and scoring use DeepTune's own image functions with its one-call
   defaults: ResNet-18, 10 epochs, lr 1e-4, batch 32. Each ``--seeds`` value
   seeds both df-augment and DeepTune (seed 42 matches DeepTune's own default).
5. One row per (condition, multiplier, seed, epochs) goes to ``results.csv``,
   per-class F1 to ``per_class.csv``, and mean +/- std over seeds of the
   10-epoch runs to ``summary.csv``. Runs already scored are skipped unless
   ``--force`` is given, so rerunning a command resumes it.

DeepTune runs in its own virtualenv. Set ``DEEPTUNE_DIR`` if it does not live
next to this repo.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from sklearn.model_selection import train_test_split

import df_augment
from df_augment import registry
from df_augment.config import AugmentConfig
from df_augment.io.loader import load

REPO_ROOT = Path(__file__).parent
DEEPTUNE_DIR = Path(os.environ.get("DEEPTUNE_DIR", REPO_ROOT.parent / "deeptune"))
IMAGE_COL = "image"
SPLIT_SEED = 0
DEFAULT_EPOCHS = 10  # DeepTune's one-call default
MAX_MIXING_MULTIPLIER = 1.5
GROUP_COL = "aug_source_group"


@dataclass(frozen=True)
class Dataset:
    source: Path
    work_dir: Path
    target_col: str
    class_names: tuple[str, ...]


DATASETS = {
    "fashion_mnist": Dataset(
        source=REPO_ROOT / "sample_data" / "test-00000-of-00001.parquet",
        work_dir=REPO_ROOT / "sample_data" / "image_eval",
        target_col="label",
        class_names=(
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot",
        ),
    ),
    "cifar10": Dataset(
        source=REPO_ROOT / "sample_data" / "cifar10" / "cifar10_test.parquet",
        work_dir=REPO_ROOT / "sample_data" / "image_eval_cifar10",
        target_col="label",
        class_names=(
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ),
    ),
}

# Runs inside DeepTune's virtualenv with DeepTune as the working directory.
# DeepTune's set_seed() always uses 42 when seeding is on, so the driver swaps
# in DeepTune's own fixed_seed() with the requested seed.
_TRAIN_DRIVER = """
import json, sys
from pathlib import Path
train_df, val_df, test_df, out, metrics_path, num_classes, seed, epochs = sys.argv[1:9]
sys.argv = ["deeptune", "--modality", "images", "--df", train_df, "--out", out,
            "--model_version", "resnet18", "--num_classes", num_classes,
            "--batch_size", "32", "--target", "labels"]
import trainers.vision.train as vision_train
from cli import DeepTuneVisionOptions
from deeptune import defaults as d
from evaluators.vision.evaluate import evaluate
from helpers import fixed_seed
from utils import RunType

vision_train.set_seed = lambda _: fixed_seed(int(seed))
args = DeepTuneVisionOptions(RunType.ONECALL)
common = dict(out=Path(out), model_version="resnet18", model_str="resnet18",
              num_classes=int(num_classes), added_layers=d["added_layers"],
              embed_size=d["embed_size"], batch_size=32, freeze_backbone=False,
              use_peft=False, mode=d["mode"], args=args)
ckpt = vision_train.train(train_df=Path(train_df), val_df=Path(val_df),
                          num_epochs=int(epochs), learning_rate=d["learning_rate"],
                          fixed_seed=True, **common)
metrics = evaluate(eval_df=Path(test_df), model_weights=ckpt, **common)
Path(metrics_path).write_text(json.dumps(metrics, default=float))
"""

# Splits one parquet exactly as DeepTune's one-call CLI does with --grouper.
_SPLIT_DRIVER = """
import sys
from pathlib import Path
from deeptune import defaults as d
from handlers.split_dataset import split_dataset
df_path, out_dir, grouper = sys.argv[1:4]
split_dataset(train_size=d["train_size"], val_size=d["val_size"],
              test_size=d["test_size"], df_path=Path(df_path), out_dir=Path(out_dir),
              fixed_seed=True, disable_numerical_encoding=False,
              target_column="labels", modality="images", grouper=grouper)
"""


def _deeptune_python() -> Path:
    return DEEPTUNE_DIR / ".venv" / "bin" / "python"


def _to_deeptune(
    df: pd.DataFrame, target_col: str, keep: list[str] | None = None
) -> pd.DataFrame:
    """DeepTune reads raw bytes from ``images`` and an int ``labels`` column."""
    images = df[IMAGE_COL].map(lambda c: c["bytes"] if isinstance(c, dict) else c)
    out = pd.DataFrame({"images": images, "labels": df[target_col].astype("int64")})
    for col in keep or []:
        out[col] = df[col].to_numpy()
    return out


def _splits(ds: Dataset) -> tuple[pd.DataFrame, Path, Path]:
    """Return the train pool and the paths of the fixed real val/test sets."""
    if not ds.source.exists():
        raise typer.BadParameter(f"{ds.source} not found (run download_cifar10.py?)")
    ds.work_dir.mkdir(parents=True, exist_ok=True)
    pool_path = ds.work_dir / "train_pool.parquet"
    val_path, test_path = ds.work_dir / "val.parquet", ds.work_dir / "test.parquet"
    if not pool_path.exists():
        df = pd.read_parquet(ds.source)
        rest, test = train_test_split(
            df, test_size=0.2, stratify=df[ds.target_col], random_state=SPLIT_SEED
        )
        pool, val = train_test_split(
            rest,
            test_size=0.125,  # 0.125 of 80% = 10% of the whole
            stratify=rest[ds.target_col],
            random_state=SPLIT_SEED,
        )
        pool.reset_index(drop=True).to_parquet(pool_path, index=False)
        _to_deeptune(val, ds.target_col).to_parquet(val_path, index=False)
        _to_deeptune(test, ds.target_col).to_parquet(test_path, index=False)
    return pd.read_parquet(pool_path), val_path, test_path


def _augmented(
    ds: Dataset, condition: str, pool: pd.DataFrame, multiplier: float, seed: int
) -> pd.DataFrame:
    """Return df-augment's output for *condition*, reusing a saved copy."""
    path = ds.work_dir / f"augmented_{condition}_x{multiplier:g}_s{seed}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "pool.parquet"
        pool.to_parquet(src, index=False)
        config = AugmentConfig(
            data=src,
            out=Path(tmp) / "out.parquet",
            techniques=[condition],
            target=ds.target_col,
            multiplier=multiplier,
            seed=seed,
        )
        augmented = df_augment.augment(load(src), config)
    augmented.to_parquet(path, index=False)
    return augmented


def check_grouped_split(splits: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Check DeepTune's grouped split kept every group and lineage on one side.

    *splits* maps ``train``/``val``/``test`` to the split files' rows, which
    must hold ``aug_source_group``, ``aug_row_id`` and ``aug_parent_ids``.
    """
    side_of_group: dict[str, str] = {}
    side_of_row: dict[str, str] = {}
    shared_groups: set[str] = set()
    for side, rows in splits.items():
        for group in rows[GROUP_COL]:
            if side_of_group.setdefault(group, side) != side:
                shared_groups.add(group)
        side_of_row.update(dict.fromkeys(rows["aug_row_id"], side))

    split_lineage = 0
    for side, rows in splits.items():
        for parents in rows["aug_parent_ids"]:
            split_lineage += sum(side_of_row.get(p, side) != side for p in parents)

    return {
        "rows": {side: len(rows) for side, rows in splits.items()},
        "groups": len(side_of_group),
        "groups_in_two_splits": len(shared_groups),
        "children_split_from_a_parent": split_lineage,
        "passed": not shared_groups and split_lineage == 0,
    }


def _check_deeptune_grouper(
    ds: Dataset, augmented: pd.DataFrame, out: Path
) -> dict[str, object]:
    """Split *augmented* with DeepTune's ``--grouper`` path and verify it."""
    keep = [GROUP_COL, "aug_row_id", "aug_parent_ids"]
    with tempfile.TemporaryDirectory() as tmp:
        df_path = Path(tmp) / "augmented.parquet"
        _to_deeptune(augmented, ds.target_col, keep).to_parquet(df_path, index=False)
        subprocess.run(
            [str(_deeptune_python()), "-c", _SPLIT_DRIVER, str(df_path), tmp, GROUP_COL],
            cwd=DEEPTUNE_DIR, check=True, capture_output=True,
        )  # fmt: skip
        split_dir = next(Path(tmp).glob("data_splits_*"))
        splits = {
            side: pd.read_parquet(split_dir / f"{side}_split.parquet", columns=keep)
            for side in ("train", "val", "test")
        }
    report = check_grouped_split(splits)
    (out / "grouper_check.json").write_text(json.dumps(report, indent=2))
    return report


def _run_deeptune(
    train_path: Path,
    val: Path,
    test: Path,
    out: Path,
    seed: int,
    epochs: int,
    quiet: bool,
) -> dict:
    """Train and score with DeepTune, writing its output to ``deeptune.log``.

    Unless *quiet*, the output is also streamed to the terminal as raw bytes,
    so DeepTune's progress bars (which redraw with ``\\r``) update live.
    """
    metrics_path = out / "metrics.json"
    cmd = [str(_deeptune_python()), "-c", _TRAIN_DRIVER, str(train_path), str(val),
           str(test), str(out), str(metrics_path), "10", str(seed), str(epochs)]  # fmt: skip
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with (out / "deeptune.log").open("wb") as log:
        proc = subprocess.Popen(
            cmd, cwd=DEEPTUNE_DIR, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        for chunk in iter(lambda: os.read(fd, 4096), b""):
            log.write(chunk)
            if not quiet:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd[:2])
    return json.loads(metrics_path.read_text())


def _read_results(path: Path, dataset: str) -> pd.DataFrame:
    """Load *path*; rows from before seeds were tracked used seed 42, 10 epochs."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    defaults = {"dataset": dataset, "seed": 42, "epochs": DEFAULT_EPOCHS}
    for col, value in defaults.items():
        if col not in df.columns:
            df[col] = value
    return df


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds of the full-length runs, best first."""
    full = results[results["epochs"] == DEFAULT_EPOCHS]
    metrics = ["test_accuracy", "test_macro_f1", "test_loss"]
    summary = full.groupby(["condition", "multiplier"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary["seeds"] = full.groupby(["condition", "multiplier"]).size()
    return summary.round(4).sort_values("test_accuracy_mean", ascending=False)


def _plan(conditions: list[str], multipliers: list[float]) -> list[tuple[str, float]]:
    """Expand conditions x multipliers, dropping sizes a technique cannot reach."""
    runs: list[tuple[str, float]] = []
    for condition in conditions:
        if condition == "baseline":
            runs.append((condition, 1.0))
            continue
        two_parent = registry.get(condition).parents_per_row == 2
        for mult in multipliers:
            if two_parent and mult > MAX_MIXING_MULTIPLIER:
                print(f"{condition} x{mult:g}: skipped, mixing tops out at x1.5.")
            else:
                runs.append((condition, mult))
    return runs


def main(
    conditions: list[str] = typer.Argument(..., help="baseline and/or techniques."),
    dataset: str = typer.Option("fashion_mnist", help=f"One of {sorted(DATASETS)}."),
    multipliers: list[float] = typer.Option([2.0], help="Repeat for several sizes."),
    seeds: list[int] = typer.Option([42], help="Repeat for several seeds."),
    epochs: int = typer.Option(DEFAULT_EPOCHS, help="Use 1 for a smoke test."),
    no_train: bool = typer.Option(False, help="Build data and run checks only."),
    quiet: bool = typer.Option(False, help="Send DeepTune output to the log only."),
    force: bool = typer.Option(False, help="Re-run conditions already scored."),
) -> None:
    if dataset not in DATASETS:
        raise typer.BadParameter(f"--dataset must be one of {sorted(DATASETS)}")
    if not _deeptune_python().exists():
        raise typer.BadParameter(f"DeepTune virtualenv not found under {DEEPTUNE_DIR}")
    ds = DATASETS[dataset]
    results_path = ds.work_dir / "results.csv"
    per_class_path = ds.work_dir / "per_class.csv"

    pool, val_path, test_path = _splits(ds)
    done = _read_results(results_path, dataset)
    runs = [(c, m, s) for c, m in _plan(conditions, multipliers) for s in seeds]

    for i, (condition, mult, seed) in enumerate(runs, start=1):
        key = f"{condition}_x{mult:g}_s{seed}" + (
            "" if epochs == DEFAULT_EPOCHS else f"_e{epochs}"
        )
        tag = f"[{i}/{len(runs)}] {key}"
        run_id = (condition, mult, seed, epochs)
        if not force and not no_train and not done.empty:
            cols = ["condition", "multiplier", "seed", "epochs"]
            if run_id in set(done[cols].itertuples(index=False, name=None)):
                print(f"{tag}: already scored, skipping (use --force).")
                continue

        start = time.time()
        out = ds.work_dir / key
        out.mkdir(exist_ok=True)
        if condition == "baseline":
            train = pool
        else:
            train = _augmented(ds, condition, pool, mult, seed)
            report = _check_deeptune_grouper(ds, train, out)
            print(f"{tag}: DeepTune --grouper split check {report}", flush=True)
            if not report["passed"]:
                raise typer.Exit(code=1)
        if no_train:
            print(f"{tag}: built {len(train)} rows (no training).")
            continue

        print(
            f"\n=== {tag}: training on {len(train)} rows "
            f"(log: {out / 'deeptune.log'}) ===",
            flush=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            train_path = Path(tmp) / "train.parquet"
            _to_deeptune(train, ds.target_col).to_parquet(train_path, index=False)
            metrics = _run_deeptune(
                train_path, val_path, test_path, out, seed, epochs, quiet
            )

        row = {
            "dataset": dataset,
            "condition": condition,
            "multiplier": mult,
            "seed": seed,
            "epochs": epochs,
            "train_rows": len(train),
            "test_accuracy": round(float(metrics["accuracy"]), 4),
            "test_macro_f1": round(float(metrics["macro avg"]["f1-score"]), 4),
            "test_loss": round(float(metrics["loss"]), 4),
            "minutes": round((time.time() - start) / 60, 1),
        }
        print(f"{tag}: {row}", flush=True)
        if not done.empty:
            same = (
                (done["condition"] == condition)
                & (done["multiplier"] == mult)
                & (done["seed"] == seed)
                & (done["epochs"] == epochs)
            )
            done = done[~same]
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(results_path, index=False)

        per_class = pd.DataFrame(
            {
                **{k: row[k] for k in ("dataset", "condition", "multiplier", "seed")},
                "epochs": epochs,
                "class": name,
                "f1": round(float(metrics[str(idx)]["f1-score"]), 4),
            }
            for idx, name in enumerate(ds.class_names)
            if str(idx) in metrics
        )
        per_class.to_csv(
            per_class_path, mode="a", header=not per_class_path.exists(), index=False
        )

    if done.empty:
        return
    summary = summarize(done)
    summary.to_csv(ds.work_dir / "summary.csv")
    print("\nMean over seeds (10-epoch runs):\n" + summary.to_string())


if __name__ == "__main__":
    typer.run(main)
