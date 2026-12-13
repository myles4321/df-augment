# df-augment

A standalone Python package that turns one parquet dataset into a larger,
augmented parquet dataset. Every synthetic row records which original
sample(s) it came from, so augmented data can never leak into test sets
when used with [df-analyze](https://github.com/stfxecutables/df-analyze)
or [DeepTune](https://github.com/moayadeldin/deeptune).

## Install

```bash
pip install df-augment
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
```

## Status

Under active development — Phase 0 setup.
