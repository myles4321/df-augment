# df-augment

A Python package for lineage-tracked data augmentation of tabular and image
datasets. Every synthetic row records which original sample(s) it came from,
so augmented data can never leak across a train/test split when used with
[df-analyze](https://github.com/stfxecutables/df-analyze) (tabular) or
DeepTune (images).

## Techniques

### Tabular

| Technique | What it does |
|---|---|
| `gaussian_noise` | Adds small random noise drawn from N(0, σ²) to each numeric feature |
| `random_oversample` | Copies existing rows verbatim with replacement |
| `scaling_jitter` | Multiplies each numeric feature by a random scale factor near 1.0 |
| `feature_masking` | Randomly replaces features with their column mean |
| `smote` | Interpolates between disjoint pairs of same-class rows (leakage-free) |

### Image

Image datasets are a parquet file with an `image` column (PIL-readable bytes)
and a target column.

| Technique | Method | Parents per new row |
|---|---|---|
| `trivial_augment` | TrivialAugment — Müller & Hutter, ICCV 2021 | 1 |
| `random_erasing` | Random Erasing — Zhong et al., AAAI 2020 | 1 |
| `augmix` | AugMix — Hendrycks et al., ICLR 2020 | 1 |
| `mixup` | MixUp — Zhang et al., ICLR 2018 (`--multiplier` ≤ 1.5) | 2 |
| `cutmix` | CutMix — Yun et al., ICCV 2019 (`--multiplier` ≤ 1.5) | 2 |

MixUp and CutMix use each original image in at most one mixed image, so they
can add at most about one new row per two originals. Their mixed class
probabilities are stored in `aug_label_soft`. Full citations:
[docs/references.md](docs/references.md). Departures from the papers:
[docs/decisions.md](docs/decisions.md).

## Leakage-free SMOTE

Standard SMOTE generates synthetic rows before the train/test split, which
means a synthetic child can land in the test set while its parent sits in
training — inflating evaluation metrics. Our implementation fixes this with
**disjoint pairing**: each source sample is locked into at most one pair
before any data is generated. All synthetic children of a pair share a
group label (`pair:A|B`), so GroupKFold always keeps the pair and all its
children on the same side of the split.

## Install

df-augment is not on PyPI yet. Install it from GitHub:

```bash
pip install git+https://github.com/myles4321/df-augment.git
```

Or with uv:

```bash
uv add git+https://github.com/myles4321/df-augment.git
```

## Quick start

Tabular (SMOTE, doubling each class):

```bash
df-augment \
  --data input.parquet \
  --out output.parquet \
  --techniques smote \
  --multiplier 2.0 \
  --target target \
  --group-col subject_id
```

Images (TrivialAugment, one new image per original):

```bash
df-augment \
  --data images.parquet \
  --out images_aug.parquet \
  --techniques trivial_augment \
  --multiplier 2.0 \
  --target label \
  --group-col patient_id
```

Use `--balance` instead of `--multiplier` to grow every class to the size of
the largest one. `--group-col` names the column that identifies a source
(e.g. one patient with several scans). Without it, every row is its own
source.

## Comparing image techniques

Image techniques are scored on a fixed, all-real test set with DeepTune
(see the docstring in `compare_image_techniques.py` for the protocol):

```bash
uv run python download_cifar10.py
uv run python compare_image_techniques.py baseline trivial_augment random_erasing augmix mixup cutmix \
    --dataset cifar10 --multipliers 1.5 --multipliers 2 --seeds 42 --seeds 43 --seeds 44
```

## Comparing tabular techniques

Tabular techniques are scored the same way as image techniques: on a fixed,
all-real test set, with df-analyze (see the docstring in
`compare_tabular_techniques.py` for the protocol):

```bash
uv run python run_comparison_pipeline_diabetes.py --seeds 42 --seeds 43 --seeds 44
uv run python run_comparison_pipeline.py --seeds 42 --seeds 43 --seeds 44   # Telco
```

The real rows are split once (seed 0, stratified) into an 80% train pool and
a 20% test set. Only the train pool is augmented, each training set is
checked so that no test row is the source of any training row, and df-analyze
gets the training set with `--df-train` and the real test set with
`--df-tests`, plus `--grouper aug_source_group`. Results go to
`tabular_eval/<dataset>/results.csv` and `summary.csv` (holdout scores,
mean ± std over seeds). Add `--no-analyze` to build the data and run the
checks without df-analyze.

### Earlier tabular results withdrawn

Earlier versions of these scripts augmented the whole dataset, dropped the
`aug_*` columns, and let df-analyze split the result at random. Synthetic
copies of training rows then landed in the holdout set: more than half of the
synthetic holdout rows had a parent in training, and with
`random_oversample` about 40% of Telco holdout rows were exact copies of a
training row. The reported gains (e.g. random oversampling +0.04 AUROC on
Telco, +0.07 on diabetes) came from that leak; a quick check on the fixed
real test set showed every technique within about ±0.006 AUROC of no
augmentation. The results in `pipeline_results/` and
`pipeline_results_diabetes/` should not be used. New results will be added
here once the runs above finish.

## Tests

```bash
uv run pytest          # 217 tests
uv run ruff check      # lint
uv run mypy            # types
```

## Lineage rules

1. **Only the tracker writes rows.** Plugins return row data; the tracker writes it.
2. **Every new row must have a known parent.** Orphan rows are a hard error.
3. **`aug_source_group` is set by `groups.py` only.** Plugins return parent IDs; the group resolver derives the group.

## Status

Tabular: five techniques implemented and tested. The comparison on Telco and
Pima diabetes is being rerun on a fixed, all-real test set (earlier results
leaked; see above). `run_multiplier_sweep.py` and `run_all_pipelines.py`
still use the old, leaky protocol.

Image: five techniques implemented and tested. The main evaluation is a
3-seed comparison on CIFAR-10.
