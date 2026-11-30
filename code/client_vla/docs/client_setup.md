# Robot Client Setup

## Hardware Side

The client machine is responsible for:

1. reading Intel RealSense color frames,
2. reading RealMan joint state and gripper state,
3. optionally applying the V2 YOLO-Attention preprocessing,
4. sending observations to the LingBot-VLA websocket policy server,
5. checking action dimensions and safety limits before robot motion.

The policy server performs model inference only. It does not command the robot directly.

## Recommended Order

```text
check serial ports/cameras
  -> read RealMan state
  -> run dry-run with robot motion disabled
  -> verify policy action shape and units
  -> verify YOLO-Attention on one image
  -> run low-speed execution with one action step
  -> record video/log for every evaluated trial
```

## Calibration

The repository contains two calibration paths:

- `robot_vision/lsy/`: chessboard and camera-to-base calibration utilities.
- `robot_vision/demo_vis/vis/`: point-pair eye-to-hand calibration and the captured `T_robot_camera`.

The captured hand-eye data are reference values for the specific camera/arm arrangement used in the paper. Recalibrate after moving the camera, changing the board, or changing the tool flange.

## V2

The V2 entry point is:

```text
code/client_vla/vision_v2/lingbotvla_realsense_robot_execute_loop_v2.py
```

It loads `config_v2_client.yaml`, injects the deployed YOLO-Attention image enhancer, and forwards all other arguments to:

```text
code/client_vla/robot_runtime/my_code/lingbotvla_realsense_robot_execute_loop_laoshi2.py
```

The wrapper writes process figures and debug frames below `--v2-process-dir` and execution videos below `--run-video-dir`.

## Safety

- Do not enable arm motion until joint units and action ordering are verified.
- Start with `--count 1` or `--execute-chunk-steps 1`.
- Keep the per-step delta limit enabled while validating a checkpoint.
- Keep the physical emergency stop available.
- Do not commit SSH endpoints, service credentials, recorded videos, or model weights.

