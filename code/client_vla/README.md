# RealMan Robot Client

This directory is the robot-side code recovered from the WSL environment at `~/robort_vla`. It covers the complete path from RealSense images and RealMan robot state to policy inference and low-speed action execution.

## Components

- `vision_v2/`: the exact deployed V2 YOLO-Attention client wrapper and preprocessing code.
- `robot_runtime/my_code/`: RealMan/RealSense dry-run and execution-loop code. The canonical V2 base script is `lingbotvla_realsense_robot_execute_loop_laoshi2.py`.
- `lerobot_example/`: single-arm RealMan recording, replay, visualization, websocket inference, gripper checks, and RealSense helpers.
- `robot_vision/lsy/`: chessboard calibration and camera-to-robot calibration utilities.
- `robot_vision/demo_vis/`: point-based eye-to-hand calibration, YOLO grasp demos, safety-range sampling, and the captured hand-eye transform.
- `robot_vision/configs/realman_reference_state.json`: a lightweight reference-state record used to verify the state vector.
- `docs/client_setup.md`: client architecture, dependencies, and execution order.

## Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r code/client_vla/requirements.txt
pip install -e code/lerobot
```

Install the RealMan Python API from the vendor repository or package:

```bash
git clone https://github.com/RealManRobot/RM_API2.git
export RM_API2_ROOT=/path/to/RM_API2
```

The vendor `.so`/`.dll` files are not redistributed here. The captured API revision and local Python compatibility patch are recorded in `docs/SOURCE_PROVENANCE.md` and `artifacts/patches/rm_api2-local-python.patch`.

The captured environment used Python 3.10.20 with NumPy 2.2.6, OpenCV 5.0.0.93, pyrealsense2 2.58.3.10794, Ultralytics 8.4.117, websockets 16.1.1, msgpack 1.2.1, PyYAML 6.0.3, and Pillow 12.3.0.

## Configuration

Set at least:

```bash
export REALMAN_IP=192.168.1.18
export REALMAN_PORT=8080
export LINGBOT_POLICY_HOST=127.0.0.1
export LINGBOT_RUN_LOG_DIR="$PWD/code/client_vla/runs"
export ROBOT_VISION_ROOT="$PWD/code/client_vla/robot_vision"
export LEROBOT_ROOT="$PWD/code/lerobot"
```

For the Changingtek gripper, set `CHANGINGTEK_SDK` to its vendor Python module. The YOLO weight file belongs in `vision_v2/weights/best.pt`.
The deployed `best.pt` has the same SHA-256 as the `best_0915_plus_gripper_red.pt` row in `artifacts/manifests/model_sha256.csv`.

## Execution

Start the policy server as described in the repository README. For a local SSH tunnel, run the V2 wrapper with:

```bash
python code/client_vla/vision_v2/lingbotvla_realsense_robot_execute_loop_v2.py \
  --host 127.0.0.1 \
  --port 8006 \
  --task "pick up the red block"
```

The wrapper forwards unknown arguments to the canonical execution loop and enables V2 image enhancement. Start with a dry run and confirm action shape, joint units, gripper scale, and safety limits before enabling robot motion.

## Data

The source machine also contained recorded LeRobot datasets and model files. Those were excluded from Git. Only code, calibration parameters, and small reference metadata are included.

