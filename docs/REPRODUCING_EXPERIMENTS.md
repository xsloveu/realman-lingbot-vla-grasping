# Reproducing Experiments

## General Rules

1. Install the base models outside the repository.
2. Use an absolute data path and an absolute output path.
3. Keep the normalization-statistics file paired with the dataset used for training.
4. Do not reuse a checkpoint with a tokenizer or action normalization file from another dataset.
5. Treat checked-in launch scripts as historical records; replace all `/path/to/...` prefixes.

## V0 Seed Reproducibility

Configuration files:

```text
experiments/v0_retrain/v0_200_15_seed7.yaml
experiments/v0_retrain/v0_200_15_seed123.yaml
```

Run each configuration in a separate output directory with a distinct seed value. The two runs differ only in the seed and output path. Compact training logs are under:

```text
experiments/c_v0_seed_variance/training_logs/
```

Offline outputs:

```text
experiments/c_v0_seed_variance/offline_eval/
```

## V2-105/30 Diagnostic

Use `experiments/b_v2_shift/b_offline_eval.py` with the V2-0908 checkpoint and the V2 dataset. `run_b_holdout.sh` records the original invocation order. Generate comparisons with:

```bash
python experiments/b_v2_shift/analyze_b_offline.py \
  --train-dir /path/to/v2_105_train \
  --holdout-dir /path/to/v2_095_holdout \
  --output-dir /path/to/comparison
```

The checked-in CSV/JSON files are completed lightweight outputs, not placeholder values.

## D-Class Blind Review

Required private inputs:

- exactly 145 videos named `B001.mp4` through `B145.mp4`,
- one blank workbook per rater (`experiments/d_blind_review/templates/` provides both),
- a private mapping from blind IDs back to source trials.

Procedure:

1. Install the rating-tool dependency: `pip install -r experiments/d_blind_review/requirements.txt`.
2. Fill neutral log fields from the private mapping into two workbook copies.
3. Give both raters only the videos and their own blank workbook.
4. Require each workbook to contain exactly `B001` through `B145`.
5. Apply the same reach-level boundary on standard and distractor tabletop views.
6. Do not reveal the mapping or draft ratings before both books are locked.
7. Run `compute_kappa_from_workbooks.py`.
8. Review disagreement rows and record adjudication separately.

Example:

```bash
python experiments/d_blind_review/prepare_rating_workbooks.py \
  --mapping /private/blind_mapping_PRIVATE.csv \
  --outdir /private/rating_workbooks

python experiments/d_blind_review/compute_kappa_from_workbooks.py \
  --rater1 /private/Rater1_completed.xlsx \
  --rater2 /private/Rater2_completed.xlsx \
  --outdir /private/kappa_results
```

No kappa value should be reported until both books are complete and validated.

