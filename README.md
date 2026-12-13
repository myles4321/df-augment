# df-augment

A Python package for lineage-tracked tabular data augmentation. Every
synthetic row records which original sample(s) it came from, so augmented
data can never leak across a train/test split when used with
[df-analyze](https://github.com/stfxecutables/df-analyze).

## Techniques

| Technique | What it does |
|---|---|
| `gaussian_noise` | Adds small random noise drawn from N(0, σ²) to each numeric feature |
| `random_oversample` | Copies existing rows verbatim with replacement |
| `scaling_jitter` | Multiplies each numeric feature by a random scale factor near 1.0 |
| `feature_masking` | Randomly replaces features with their column mean |
| `smote` | Interpolates between disjoint pairs of same-class rows (leakage-free) |

## Leakage-free SMOTE

Standard SMOTE generates synthetic rows before the train/test split, which
means a synthetic child can land in the test set while its parent sits in
training — inflating evaluation metrics. Our implementation fixes this with
**disjoint pairing**: each source sample is locked into at most one pair
before any data is generated. All synthetic children of a pair share a
group label (`pair:A|B`), so GroupKFold always keeps the pair and all its
children on the same side of the split.

## Install

```bash
pip install df-augment
```

Or with uv:

```bash
uv add df-augment
```

## Quick start

```bash
df-augment --data input.parquet --out output.parquet --techniques trivial_augment --multiplier 2 --group-col patient_id
```

## Image techniques

| Name | Method | Parents per new row |
|---|---|---|
| `trivial_augment` | TrivialAugment — Müller & Hutter, ICCV 2021 | 1 |
| `random_erasing` | Random Erasing — Zhong et al., AAAI 2020 | 1 |
| `augmix` | AugMix — Hendrycks et al., ICLR 2020 | 1 |
| `mixup` | MixUp — Zhang et al., ICLR 2018 (`--multiplier` ≤ 1.5) | 2 |
| `cutmix` | CutMix — Yun et al., ICCV 2019 (`--multiplier` ≤ 1.5) | 2 |

Full citations: [docs/references.md](docs/references.md).

Image techniques are compared on a fixed real test set with DeepTune:

```bash
uv run python download_cifar10.py
uv run python compare_image_techniques.py baseline trivial_augment random_erasing augmix mixup cutmix \
    --dataset cifar10 --multipliers 1.5 --multipliers 2 --seeds 42 --seeds 43 --seeds 44
df-augment \
  --data input.parquet \
  --out output.parquet \
  --techniques smote \
  --multiplier 2.0 \
  --target target \
  --group-col subject_id
```

## Real-world results

Both datasets tested at multiplier = 1.5×, evaluated with df-analyze
(LightGBM classifier, holdout AUROC).

### Telco Customer Churn (7,043 rows, mostly categorical)

| Technique | AUROC | vs baseline |
|---|---|---|
| original | 0.8751 | — |
| random_oversample | **0.9157** | +0.041 |
| feature_masking | 0.9056 | +0.031 |
| gaussian_noise | 0.8898 | +0.015 |
| scaling_jitter | 0.8899 | +0.015 |
| smote | 0.8687 | −0.006 |

### Pima Indians Diabetes (768 rows, all numeric)

| Technique | AUROC | vs baseline |
|---|---|---|
| original | 0.8350 | — |
| random_oversample | **0.9052** | +0.070 |
| gaussian_noise | 0.8989 | +0.064 |
| feature_masking | 0.8802 | +0.045 |
| scaling_jitter | 0.8785 | +0.044 |
| smote | 0.8637 | +0.029 |

Random oversampling won both datasets. SMOTE underperformed because
(a) the leakage-free disjoint pairing constraint limits synthetic diversity,
(b) Pima contains impossible zero values that SMOTE interpolates into
unrealistic samples, and (c) class imbalance was not severe enough (65/35,
73/27) for SMOTE's minority-class focus to outweigh these costs.

## Tests

```bash
uv run pytest          # 91 tests
uv run ruff check      # lint
uv run mypy            # types
```

## Lineage rules

1. **Only the tracker writes rows.** Plugins return row data; the tracker writes it.
2. **Every new row must have a known parent.** Orphan rows are a hard error.
3. **`aug_source_group` is set by `groups.py` only.** Plugins return parent IDs; the group resolver derives the group.

## Status

Phase 1b complete — five techniques implemented, tested, and benchmarked
against two real-world datasets. Multiplier sweep (1.5×→5.0×) in progress.
