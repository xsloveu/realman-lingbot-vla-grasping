# Data And Weight Inventory

## Git-Safe Material

- YAML training and deployment configurations.
- LeRobot dataset `meta/info.json` and preprocessing manifests.
- Model configuration, tokenizer configuration, safetensors index, and training-source YAML.
- RealMan/RealSense source, calibration scripts, hand-eye transform, and small reference state.
- Compact CSV/JSON experiment outputs.
- Compressed loss and training-launcher logs.

## Private Material Kept Outside Git

### Raw Data

- V0 LeRobot demonstrations and camera frames.
- V2-105/30 generated dataset and source images.
- V2 attention-prefix/held-out splits.
- Other training datasets and rollout videos.
- WSL-side LeRobot datasets and captured camera folders.

### Robot Evaluation

- 145 real-robot trial videos.
- The private blind-ID mapping.
- Source trial metadata tied to dates and robot state.
- Completed human rating books and adjudication notes.

### Model Weights

- V0 LoRA checkpoints for seeds 7 and 123.
- V2-0908 and V2-0914 LoRA checkpoints.
- LingBot-VLA-4B, Qwen2.5-VL-3B-Instruct, MoGe, and LingBot-Depth base weights.
- YOLO detector weights used by the V2 image enhancer.

## Integrity

SHA-256 values for the captured V2 and YOLO tensors are in `artifacts/manifests/model_sha256.csv`. The V0 checkpoint files are not represented as present because their bit-exact files were not captured in this repository.

Do not infer a model identity from a filename alone. Verify the complete set of shards, `model.safetensors.index.json`, configuration files, and normalization statistics together.

