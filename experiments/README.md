# Experiment Inventory

## `b_v2_shift/`

Compares V2-105/30 policy behavior on data seen in its training prefix and on the held-out remainder. The directory includes evaluation scripts, per-chunk metrics, block-shift predictions, summaries, and comparison tables.

## `c_v0_seed_variance/`

Contains the two completed V0 LoRA seeds (`7` and `123`), compact training logs, and the full and block-shift offline evaluations. Plot images and large raw outputs are omitted.

## `d_blind_review/`

Contains the rating workbook builder, Cohen's kappa implementation, disagreement export, scoring instructions, and blank rating templates. It deliberately excludes:

- the 145 videos,
- the private blind-ID mapping,
- any draft or completed personal ratings,
- any unverified kappa value.

## `v0_retrain/`

Training launch, finalization, and checkpoint-copy helpers for the V0 reproducibility runs. These scripts are historical experiment records and use path variables that must be changed before reuse.

## `configs/`

Small YAML, launch, export, and diagnostic files recovered from the V2 server. They document how the captured V2 checkpoints were trained and exported.

