# df-augment — Decisions & Open Questions

Answers are written here with the date decided. Open items are marked TBD — bring to Jacob.

---

## Decided

| Date | Decision |
|------|----------|
| 2026-10-13 | Repo name: `df-augment`. PyPI name: `df-augment`. Import name: `df_augment`. CLI command: `df-augment`. |
| 2026-10-13 | Licence: TBD — MIT or BSD-3, to be confirmed with Jacob at kickoff. |
| 2026-10-13 | Repo is public from day one (JOSS requires 6+ months of public history). |
| 2026-10-13 | Branch protection: PRs required to merge to `main`, 1 required approval (Jacob reviews). |
| 2026-10-13 | `aug_source_group` feeds `--grouper` in both df-analyze and DeepTune, which passes it to scikit-learn `StratifiedGroupKFold`. All copies of one patient share the same group ID and can never split across train/test. |
| 2026-10-13 | SMOTE rows have two parents — both listed in `aug_parent_ids`, both merged into one `aug_source_group`. |
| 2026-10-13 | MixUp rows have two parents and produce soft labels stored in `aug_label_soft`. |
| 2026-10-13 | SMOTE cannot interpolate categorical columns — constrained SMOTE will raise a clear error on datasets with categoricals until SMOTE-NC arrives in Phase 2. |
| 2026-10-13 | Image format for df-embed: two-column parquet with `image` (PIL-readable bytes) and `label` (int 0..c-1). |
| 2026-10-13 | DeepTune split files: `data_splits_*/train_split.parquet` and `test_split.parquet`. |
| 2026-11-02 | `trivial_augment` departs from the published method in four ways: Identity is dropped (it duplicates the original), strength bin 0 is never drawn (it is a no-op), translation is capped (see below), and grayscale skips `Color` (a no-op). |
| 2026-11-03 | `trivial_augment` follows the standard method: one random operation per new row, sized by `--multiplier` / `--balance`. Parents are spread evenly within each class (shuffled passes), so `--multiplier 2` gives every original exactly one new row. This replaces the short-lived exhaustive mode (every operation on every original). |
| 2026-11-03 | Wide's strength ranges replaced after a Fashion-MNIST audit (~1,300 near-blank Brightness and Contrast images each, garments sheared or shifted out of frame). Now RandAugment's standard ranges (shear 0.3, rotate 30°, Color/Sharpness 0.9), Brightness and Contrast 0.5, and translation up to 15% of the side (5 px at 28 px). |
| 2026-11-03 | A draw whose output equals its parent is redrawn (up to 10 times), since a duplicate teaches nothing; AutoContrast leaves every Fashion-MNIST image unchanged. An image no operation can change (e.g. solid black) keeps its 10th draw, so row counts always match the sizing. |
| 2026-11-16 | Next image techniques, in order: Random Erasing (Zhong et al., AAAI 2020), AugMix (Hendrycks et al., ICLR 2020), MixUp (Zhang et al., ICLR 2018), CutMix (Yun et al., ICCV 2019). Each is evaluated on Fashion-MNIST before the next is built. |
| 2026-11-16 | Image evaluation protocol (`compare_image_techniques.py`): one fixed stratified split (seed 0) into 70% train pool / 10% real validation / 20% real test. Only the train pool is augmented, and every condition, including a no-augmentation baseline, is scored on the same real test images with DeepTune ResNet-18 at its one-call defaults. This replaces the 2026-11-03 run, whose holdout was half synthetic images. |
| 2026-11-16 | Two-parent rows (MixUp/CutMix): source groups are paired, each group joins at most one pair, and each original row parents **at most one** mixed row. The tracker enforces both rules, plus "the two parents come from different groups". Mixed children and every original of both groups share `pair:A\|B`, so a group-aware split never separates a child from a parent. Consequence: a mixing technique can add at most about N/2 rows (`--multiplier` ≤ ~1.5), and it roughly halves the number of groups. |
| 2026-11-16 | `aug_label_soft`: indexed by the sorted class labels. If any row in a run has a soft label, every other row gets its one-hot label, so the column is never null. Otherwise the column is left out. |
| 2026-11-16 | `random_erasing` departs from the paper in two ways: every new row is erased (the paper's p = 0.5 would make half the new rows copies of their parents), and if no box fits in 100 tries the last box is shrunk to fit rather than skipped. The fill is per-pixel uniform noise from a stored `fill_seed`, so `aug_params` replays the image exactly. |
| 2026-11-16 | First image evaluation (single run each, fixed real test set of 2,000): baseline 91.35%, `trivial_augment` 91.45%, `random_erasing` 92.45%, `augmix` 92.50% test accuracy at `--multiplier 2`. Random Erasing's gain came mostly from the Shirt class (F1 0.715 → 0.783). A 3-seed check across all techniques is planned once all four are built. |
| 2026-11-16 | `augmix` follows the paper's defaults: width 3, depth 1–3, severity 3, α = 1, and the paper's operation list (no Brightness/Color/Contrast/Sharpness). Departures: the Jensen–Shannon consistency loss is training-time and out of scope offline, and a draw that leaves the image unchanged is redrawn, as in `trivial_augment`. |
| 2026-11-16 | `mixup`: λ ~ Beta(1, 1), folded to max(λ, 1 − λ) so the anchor dominates and sets the hard `target`. α = 1 is the paper's CIFAR-10 setting (0.1–0.4 is its ImageNet range). A partner with a different size or mode is converted to the anchor's. Non-image columns are copied from the anchor. |
| 2026-11-16 | Anchors and partners for mixing techniques are assigned by max-flow (`_mixing.py`, scipy), not greedily. At `--multiplier 1.5` every row must be used exactly once, which a greedy pass rarely achieves. Group pairs stay random (`random_pairs`, cross-class allowed). Consequence: `--balance` can fail with a clear error when it needs nearly every minority image as an anchor and two minority groups were paired together. |
| 2026-11-16 | Image comparisons now include `--multiplier 1.5` runs, because mixing techniques cannot reach 2.0 under the one-use rule. DeepTune reads only hard `labels`, so MixUp/CutMix are evaluated with the anchor's hard label and `aug_label_soft` is not used in training (open question 10). This understates their effect relative to the papers. |
| 2026-11-16 | `cutmix`: λ ~ Beta(1, 1) (the paper's setting), folded to max(λ, 1 − λ), then a box of sides ∝ √(1 − λ) is centred uniformly and clipped to the image. λ is recomputed from the clipped box area, as in the paper. Departure: a box with zero area (which would copy the anchor) is redrawn, up to 10 times. On the Fashion-MNIST train pool the anchor keeps 0.835 of the image on average (min 0.587). Pairing and lineage are shared with `mixup`. |
| 2026-11-18 | The Fashion-MNIST comparison (single run each) cannot rank techniques. DeepTune scores the last-epoch model, validation accuracy swings 2–5 points between epochs, and AugMix went from best (×2, 92.50%) to worst (×1.5, 89.40%). What holds up: Shirt F1 improved in 6 of 7 augmented runs. |
| 2026-11-18 | Main image comparison moves to CIFAR-10 (10,000-image test split, colour 32×32; the benchmark all five papers use), with the same 70/10/20 fixed real split. Each condition runs with 3 seeds (42, 43, 44) and is reported as mean ± std. The seed drives both df-augment and DeepTune; DeepTune's `set_seed()` always uses 42, so the driver calls DeepTune's `fixed_seed(seed)` instead, with no DeepTune change. Single-parent techniques run at ×1.5 and ×2, MixUp/CutMix at ×1.5 only. Before training, every augmented parquet is split by DeepTune's own `split_dataset(--grouper aug_source_group)` and checked: no group in two splits, no child apart from a parent. Accuracy still comes from the fixed real test set, since DeepTune's own split of an augmented file would put synthetic images in its test set. |
| 2026-12-13 | Tabular comparison moves to the image protocol (`compare_tabular_techniques.py`, used by `run_comparison_pipeline.py` and `run_comparison_pipeline_diabetes.py`). The old scripts augmented every row, dropped `aug_*` and let df-analyze split at random, so children landed in the holdout with their parents in training (Telco: 842–1,191 of 1,421 synthetic holdout rows; 1,721 holdout rows identical to a training row under `random_oversample`). Now: one fixed stratified split (seed 0) into 80% train pool / 20% real test; only the pool is augmented; a check fails the run if any test row is a source of a training group or a training child has a parent outside training; df-analyze runs with `--df-train`/`--df-tests` (the holdout is the real test file) and `--grouper aug_source_group` (internal tuning folds keep lineage together). Results: mean ± std over seeds of holdout scores with no feature selection. Earlier tabular results are withdrawn. |
| 2026-11-02 | `--group-col` naming a missing column is a hard error. It used to fall back to one group per row, which would split a patient across train and test. |
| 2026-10-13 | df-analyze output splits: `results/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`. |

---

## Open — Bring to Jacob at Kickoff

| # | Question |
|---|----------|
| 1 | **Licence**: MIT or BSD-3? |
| 2 | **Parquet input for df-analyze**: `--df` help text lists `.xlsx`, `.json`, `.csv`, `.npy` only. Does the current version accept `.parquet`? If not, does the package need a CSV export path, or should we patch df-analyze? |
| 3 | **`--grouper` type constraints**: Does `--grouper` in both tools accept any string column, or are there type/cardinality constraints? |
| 4 | **test/validation pools**: Should they hold original rows only (`aug_is_original == True`)? This needs a change in both tools — decide early. |
| 5 | **Default `--multiplier`**: 2x or 5x? |
| 6 | **`--balance` target ratio**: does it take a target ratio (e.g. 1.0 = fully balanced)? |
| 7 | **SMOTE pairing strategy**: greedy nearest-neighbour (simple, fast) or optimal matching? |
| 8 | **Datasets for leakage demo and benefit study**: which ones? |
| 9 | **3D MRI/CT path**: needed in year one? |
| 10 | **MixUp/CutMix soft labels in DeepTune**: does DeepTune's loss function accept soft labels? (Required for MixUp to work end-to-end.) |
| 11 | **PR reviewers and meeting cadence**: who reviews PRs, and how often do we meet? |
| 12 | **Compute Canada / DRAC access**: needed for later experiments — arrange early. |

---

## Reading Log (Phase 0a Step 1)

| Item | Status | Key notes |
|------|--------|-----------|
| Project plan (df-augment) | Done | Read twice. Open questions logged above. |
| CSCI 555 crash course slides | Done | Covers ML workflow, df-analyze, DeepTune, supervised/unsupervised learning, model validation, KNN, SVM, trees, forests, boosting, stacking. |
| df-analyze README + argument list | Done | `--grouper` -> StratifiedGroupKFold. `--drops` removes columns entirely. Parquet input TBD (Q2 above). |
| DeepTune README | Done | `--grouper` supported. Splits saved as parquet. Supports images (ResNet/DenseNet/Swin/ViT), NLP (BERT/GPT-2), tabular (GANDALF/TabPFN), time series (DeepAR). |
| SMOTE — Chawla et al. 2002 | Done | Interpolates between k nearest neighbours in minority class. Two parents per row. Cannot handle categoricals. |
| MixUp — Zhang et al. 2018 | Done | x̃ = λxᵢ + (1-λ)xⱼ, ỹ = λyᵢ + (1-λ)yⱼ, λ ~ Beta(α,α). Produces soft labels. Two parents per row. |
| Image augmentation survey — Shorten & Khoshgoftaar 2019 | Done | Key categories: geometric (flip, rotate, crop), photometric (brightness, contrast, hue), erase (CutOut), mix (MixUp, CutMix), learned (AutoAugment). |
| scikit-learn GroupKFold / StratifiedGroupKFold | Done | GroupKFold: group separation only. StratifiedGroupKFold: group separation + class balance. df-analyze uses the latter via `--grouper`. |
