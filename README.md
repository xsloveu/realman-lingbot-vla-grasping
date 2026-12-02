# RealMan 7-DoF LingBot-VLA Grasping

This repository collects the source code, training configurations, deployment utilities, and lightweight evaluation artifacts used for few-demonstration LoRA fine-tuning of LingBot-VLA on a RealMan 7-DoF robot arm.

The repository is intentionally code-first. Training demonstrations, evaluation videos, generated datasets, and model weights are not committed because they are large or contain private laboratory material.

## Included

- `code/lingbot-vla/`: LingBot-VLA source snapshot with the local training, LoRA export, data-loading, and deployment changes used in the experiments.
- `code/lerobot/`: LeRobot source snapshot and the RealMan calibration, teleoperation, recording, replay, and inference examples.
- `code/client_vla/`: RealMan/RealSense client, V2 execution loop, camera calibration, hand-eye calibration, gripper tools, and LeRobot robot-side examples.
- `code/vision_v2/`: server-side YOLO-Attention dataset construction and evaluation utilities.
- `experiments/b_v2_shift/`: V2-105/30 training-prefix versus held-out diagnostic scripts and result tables.
- `experiments/c_v0_seed_variance/`: two-seed V0 LoRA training configuration, loss logs, and offline evaluation outputs.
- `experiments/d_blind_review/`: manifest-blind rating and Cohen's kappa tooling. The private video set and completed rater books are not included.
- `data/manifests/`: small dataset metadata files, without demonstrations or camera frames.
- `models/metadata/`: model and tokenizer configuration files for the captured V2 checkpoints, without weight tensors.
- `artifacts/`: SHA-256 manifests and the local LingBot-VLA source patch.

## Not Included

- Raw LeRobot demonstration datasets and extracted camera images.
- The 145 real-robot evaluation videos and per-trial source mapping.
- Completed or in-progress human rating books.
- Base models such as LingBot-VLA-4B and Qwen2.5-VL-3B-Instruct.
- LoRA or YOLO weight tensors.
- AutoDL credentials, SSH endpoints, API keys, and local absolute paths.

See [docs/DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md) for the private-asset inventory and checksums. The robot-side client is documented in [code/client_vla/README.md](code/client_vla/README.md).

## Environment

The captured server environment used Python 3.12, PyTorch 2.8, and CUDA 12.8. A Linux machine with an NVIDIA GPU is required for training and policy inference. Client-side camera capture can run through LeRobot examples on the robot workstation.

```bash
python -m venv .venv
source .venv/bin/activate

pip install -e code/lerobot
pip install -r code/lingbot-vla/requirements.txt
```

The original LeRobot examples use platform-specific camera and serial-port settings. Check the scripts under `code/lerobot/lerobot_example/` before running on a new workstation.

## Model And Data Setup

Download the upstream base checkpoints separately:

- `robbyant/lingbot-vla-4b`
- `Qwen/Qwen2.5-VL-3B-Instruct`

Place them outside this repository and update the paths in the selected YAML file or pass the corresponding command-line overrides. The captured YAML files retain the original AutoDL directory layout as reference; replace every `/path/to/...` prefix with the local environment.

The task data must be in the LeRobot layout expected by LingBot-VLA. Small metadata examples are in `data/manifests/`; raw demonstrations are not distributed here.

## Training

Run LingBot-VLA from its source directory so that package-relative imports and `train.sh` resolve correctly:

```bash
cd code/lingbot-vla
bash train.sh tasks/vla/train_lingbotvla.py \
  configs/vla/v0_retrain/v0_200_15_seed7.yaml \
  --data.train_path /path/to/v0_dataset \
  --train.output_dir /path/to/output/v0_seed7
```

The two completed V0 seed runs used the same 200 demonstrations, 15-frame action chunks, and LoRA configuration. Their compact loss summaries are kept under `experiments/c_v0_seed_variance/training_logs/`.

## Inference And Deployment

The websocket policy server and client utilities are under:

```text
code/lingbot-vla/deploy/
code/lerobot/lerobot_example/scripts/
```

Start from the deployment scripts in `code/lingbot-vla/`, then replace model, normalization-statistics, and environment paths. Do not commit an SSH key or service API key to the repository.

## V2 Vision Preprocessing

The client-side V2 package keeps the original image inside YOLO-detected task-relevant boxes and suppresses the background before sending the image to the action policy.

```bash
pip install ultralytics
python code/client_vla/vision_v2/test_v2_preprocess_image.py \
  --image /path/to/frame.jpg \
  --v2_config code/client_vla/vision_v2/config_v2_client.yaml \
  --output /path/to/debug.jpg
```

Place the YOLO weight file in `code/client_vla/vision_v2/weights/best.pt`. Weight files are excluded from Git; checksums of the captured files are recorded in `artifacts/manifests/model_sha256.csv`.

## Experiments

Brief commands and input/output contracts are documented in [docs/REPRODUCING_EXPERIMENTS.md](docs/REPRODUCING_EXPERIMENTS.md).

The D-class blind-review tooling is included. The completed rating books, kappa outputs, adjudication records, and private blind-ID mapping are not included in this public repository; they form the editorial-verification portion of the submission package and remain private because they contain the private blind-ID mapping. The public tooling alone cannot reproduce the completed result without the 145 trial videos and the locked rating books.

## Provenance And Licensing

LingBot-VLA and LeRobot retain their upstream notices and Apache-2.0 license. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/SOURCE_PROVENANCE.md](docs/SOURCE_PROVENANCE.md).

