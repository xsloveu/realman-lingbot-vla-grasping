# Code Map

## `lingbot-vla/`

Captured from the AutoDL server on 2026-11-30. The upstream Git revision is recorded in `docs/SOURCE_PROVENANCE.md`. Local changes cover:

- LoRA training and checkpointing,
- Hugging Face export,
- data loading and normalization handling,
- policy inference and websocket deployment,
- RealMan robot configuration and experiment YAML files.

The patch against the captured upstream revision is in `artifacts/patches/lingbot-vla-local-changes.patch`. Untracked configuration and helper files are included directly because a Git patch does not contain them.

## `lerobot/`

LeRobot source snapshot plus the `lerobot_example/` directory used for:

- serial-port and camera checks,
- RealMan arm calibration,
- single- and dual-arm teleoperation,
- dataset recording, replay, and visualization,
- LingBot-VLA websocket inference.

The directory is included as a vendored source snapshot. Its original Git metadata was not present on the server, so an upstream commit hash cannot be reported safely.

## `vision_v2/`

The V2 YOLO-Attention package. It contains preprocessing code, dataset builders, configuration, and test scripts. Weight tensors and test image folders are intentionally absent.

All checked-in scripts are reference implementations from the experiment environment. Adjust the `/path/to/...` variables to the deployment paths before running.

## `client_vla/`

Robot-side source recovered from the second WSL host. It includes the RealMan execution loop, V2 deployment wrapper, LeRobot examples, RealSense helpers, camera calibration, hand-eye calibration, gripper diagnostics, and small calibration records. See its local README for dependencies and execution order.

