# Private Assets

The following assets are intentionally outside Git:

## Datasets

- V0 merged LeRobot demonstrations and camera streams.
- V0 stride-2 generated dataset.
- V2-105/30 attention dataset and preprocessing images.
- Optional held-out and V2/V3 prompt datasets.

## Evaluation

- Real-robot videos under the standard and distractor tabletop batches.
- The 145-video blind-review subset.
- Private blind-ID mapping and source-time metadata.
- Human rating workbooks and adjudication notes.

## Weights

- V0 seed-7 and seed-123 LoRA checkpoints.
- V2-0908 and V2-0914 LoRA checkpoints.
- Base VLA, VLM, depth, and YOLO weights.

## Handling

Keep private copies on at least two physical media or institutional storage locations. Verify every copied model directory using `model_sha256.csv` and the original safetensors index before deleting any cloud copy.

