#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from scripts.Params import (
    DATASET_EPISODE_TIME_S,
    DATASET_FPS,
    DATASET_NUM_EPISODES,
    DATASET_REPO_ID,
    DATASET_RESET_TIME_S,
    DATASET_TASK,
    REALMAN_IP,
    REALMAN_LEVEL,
    REALMAN_PORT,
    REALMAN_STATE_SOURCE,
    REALMAN_THREAD_MODE,
    REALSENSE_CAMERA_NAME,
    REALSENSE_FPS,
    REALSENSE_HEIGHT,
    REALSENSE_SERIAL,
    REALSENSE_WIDTH,
    GRIPPER_SOURCE,
    CHANGINGTEK_GRIPPER_PORT,
    CHANGINGTEK_GRIPPER_SLAVE_ID,
    CHANGINGTEK_GRIPPER_BAUDRATE,
    CHANGINGTEK_GRIPPER_TIMEOUT,
    GRIPPER_COMMAND_FILE,
    REALMAN_GRIPPER_MODBUS_PORT,
    REALMAN_GRIPPER_MODBUS_TIMEOUT_100MS,
)
from scripts.realman_realsense_utils import (
    ChangingtekGripperReader,
    GripperCommandFileReader,
    RealManToolModbusGripperReader,
    RealManReader,
    open_realsense_with_fallback,
    setup_import_paths,
)


def add_bool_optional(parser: argparse.ArgumentParser, name: str, default: bool, help: str) -> None:
    parser.add_argument(name, action=argparse.BooleanOptionalAction, default=default, help=help)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record single-arm RealMan + RealSense demonstrations into a local LeRobot dataset. "
            "Move the arm by drag teaching/manual control during each episode; the next observed state is saved as action."
        )
    )
    parser.add_argument("--ip", default=REALMAN_IP)
    parser.add_argument("--robot-port", type=int, default=REALMAN_PORT)
    parser.add_argument("--level", type=int, default=REALMAN_LEVEL)
    parser.add_argument("--thread-mode", type=int, default=REALMAN_THREAD_MODE)
    parser.add_argument("--state-source", choices=["joint_deg", "joint_rad", "pose"], default=REALMAN_STATE_SOURCE)
    parser.add_argument("--gripper-source", choices=["gripper_file", "realman", "realman_modbus", "changingtek", "none"], default=GRIPPER_SOURCE)
    parser.add_argument("--gripper-port", default=CHANGINGTEK_GRIPPER_PORT)
    parser.add_argument("--gripper-slave-id", type=int, default=CHANGINGTEK_GRIPPER_SLAVE_ID)
    parser.add_argument("--gripper-baudrate", type=int, default=CHANGINGTEK_GRIPPER_BAUDRATE)
    parser.add_argument("--gripper-timeout", type=float, default=CHANGINGTEK_GRIPPER_TIMEOUT)
    parser.add_argument("--gripper-command-file", default=GRIPPER_COMMAND_FILE)
    parser.add_argument("--realman-gripper-modbus-port", type=int, default=REALMAN_GRIPPER_MODBUS_PORT)
    parser.add_argument("--realman-gripper-modbus-timeout-100ms", type=int, default=REALMAN_GRIPPER_MODBUS_TIMEOUT_100MS)
    parser.add_argument("--serial", default=REALSENSE_SERIAL or None)
    parser.add_argument("--camera-name", default=REALSENSE_CAMERA_NAME)
    parser.add_argument("--width", type=int, default=REALSENSE_WIDTH)
    parser.add_argument("--height", type=int, default=REALSENSE_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=REALSENSE_FPS)
    parser.add_argument("--camera-timeout-ms", type=int, default=3000)
    parser.add_argument("--camera-read-retries", type=int, default=1)
    parser.add_argument("--camera-restart-retries", type=int, default=1)
    parser.add_argument("--camera-warmup-frames", type=int, default=2)
    parser.add_argument("--robot-state-retries", type=int, default=2)
    parser.add_argument("--robot-state-retry-sleep", type=float, default=0.03)
    parser.add_argument("--fps", type=int, default=DATASET_FPS)
    parser.add_argument("--num-episodes", type=int, default=DATASET_NUM_EPISODES)
    parser.add_argument("--episode-time-s", type=float, default=DATASET_EPISODE_TIME_S)
    parser.add_argument("--reset-time-s", type=float, default=DATASET_RESET_TIME_S)
    parser.add_argument("--task", default=DATASET_TASK)
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--root", default=None, help="Dataset output path. Default: dataset/realman_YYmmddHHMM")
    add_bool_optional(parser, "--video", True, "Store camera as mp4 video in LeRobot dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Remove output dataset path if it already exists.")
    return parser.parse_args()


def make_dataset(root: Path, args: argparse.Namespace, state_dim: int):
    setup_import_paths(include_lerobot=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if state_dim < 2:
        raise ValueError(f"Expected arm state plus gripper, got state_dim={state_dim}")
    arm_dim = state_dim - 1
    state_names = [f"joint_{idx + 1}.pos" for idx in range(arm_dim)] + ["gripper.pos"]
    if args.state_source == "pose":
        state_names = ["x", "y", "z", "rx", "ry", "rz"][:arm_dim] + ["gripper.pos"]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_names,
        },
        f"observation.images.{args.camera_name}": {
            "dtype": "video" if args.video else "image",
            "shape": (args.height, args.width, 3),
            "names": ["height", "width", "channels"],
        },
    }
    return LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=root,
        robot_type="realman_realsense_single_arm",
        features=features,
        use_videos=args.video,
        image_writer_threads=2,
    )



def read_robot_vector_resilient(robot, gripper_reader, args: argparse.Namespace) -> tuple[np.ndarray | None, bool]:
    attempts = max(1, int(args.robot_state_retries))
    last_error = None
    for attempt in range(attempts):
        try:
            return robot.read_vector(args.state_source, gripper_reader), False
        except Exception as exc:
            last_error = exc
            print(
                f"\n[WARN] RealMan state read failed, retry {attempt + 1}/{attempts}: {exc}",
                flush=True,
            )
            if attempt + 1 < attempts and args.robot_state_retry_sleep > 0:
                time.sleep(args.robot_state_retry_sleep)
    print(f"\n[WARN] Discarding current episode: RealMan state read failed: {last_error}", flush=True)
    return None, True

def sleep_with_countdown(seconds: float, message: str) -> None:
    if seconds <= 0:
        return
    end = time.monotonic() + seconds
    while True:
        remaining = end - time.monotonic()
        if remaining <= 0:
            print()
            return
        print(f"\r{message}: {remaining:5.1f}s", end="", flush=True)
        time.sleep(min(0.2, remaining))


def record_episode(
    dataset,
    robot: RealManReader,
    gripper_reader,
    camera,
    args: argparse.Namespace,
    episode_index: int,
) -> int:
    period = 1.0 / args.fps
    frame_count = max(2, int(round(args.episode_time_s * args.fps)))
    image_key = f"observation.images.{args.camera_name}"

    print(f"\nEpisode {episode_index}: recording {frame_count} frames at {args.fps} fps.")
    print("Move the RealMan arm now. Press Ctrl+C to stop safely.")

    states: list[np.ndarray] = []
    images: list[np.ndarray] = []
    discard_episode = False
    start = time.monotonic()
    for frame_idx in range(frame_count):
        target_time = start + frame_idx * period
        now = time.monotonic()
        if target_time > now:
            time.sleep(target_time - now)

        state, state_failed = read_robot_vector_resilient(robot, gripper_reader, args)
        if state_failed:
            return 0, True
        image = camera.read_rgb_resilient(
            timeout_ms=args.camera_timeout_ms,
            retries=args.camera_read_retries,
            restart_retries=args.camera_restart_retries,
            warmup_frames=args.camera_warmup_frames,
        )
        if getattr(camera, "last_read_restarted", False):
            print(
                f"\n[WARN] Discarding episode {episode_index}: RealSense pipeline restarted during recording.",
                flush=True,
            )
            return 0, True
        states.append(state)
        images.append(image)
        print(f"\r  captured {frame_idx + 1}/{frame_count}", end="", flush=True)
    print()
    if discard_episode:
        return 0, True

    while True:
        choice = input(f"Save episode {episode_index}? [Y/n] ").strip().lower()
        if choice in ("", "y", "yes"):
            break
        if choice in ("n", "no", "d", "discard"):
            print(f"Discarded episode {episode_index} by user.")
            return 0, True
        print("Please press Enter/y to save, or n to discard.")

    for frame_idx, state in enumerate(states):
        next_state = states[frame_idx + 1] if frame_idx + 1 < len(states) else states[frame_idx]
        dataset.add_frame(
            {
                "observation.state": state.astype(np.float32),
                "action": next_state.astype(np.float32),
                image_key: images[frame_idx],
            },
            task=args.task,
            timestamp=frame_idx / args.fps,
        )

    dataset.save_episode()
    return len(states), False


def main() -> None:
    args = parse_args()
    root = Path(args.root) if args.root else Path("dataset") / time.strftime("realman_%y%m%d%H%M")
    if root.exists() and args.overwrite:
        shutil.rmtree(root)
    if root.exists():
        raise SystemExit(f"Dataset path already exists: {root}. Use --root or --overwrite.")

    robot = None
    camera = None
    gripper_reader = None
    try:
        robot = RealManReader(args.ip, args.robot_port, args.level, args.thread_mode, verbose=True)
        if args.gripper_source == "gripper_file":
            gripper_reader = GripperCommandFileReader(args.gripper_command_file)
            print(f"[INFO] Using gripper command file: {args.gripper_command_file}")
        elif args.gripper_source == "realman_modbus":
            gripper_reader = RealManToolModbusGripperReader(
                robot.arm,
                rm_port=args.realman_gripper_modbus_port,
                slave_id=args.gripper_slave_id,
                baudrate=args.gripper_baudrate,
                timeout_100ms=args.realman_gripper_modbus_timeout_100ms,
            )
            print(
                f"[INFO] Using RealMan tool Modbus gripper, rm_port={args.realman_gripper_modbus_port}, "
                f"slave={args.gripper_slave_id}, baudrate={args.gripper_baudrate}"
            )
        elif args.gripper_source == "changingtek":
            gripper_reader = ChangingtekGripperReader(
                args.gripper_port,
                slave_id=args.gripper_slave_id,
                baudrate=args.gripper_baudrate,
                timeout=args.gripper_timeout,
            )
            print(f"[INFO] Using Changingtek gripper on {args.gripper_port}, slave={args.gripper_slave_id}")
        elif args.gripper_source == "realman":
            print("[INFO] Using RealMan standard gripper state.")
        elif args.gripper_source == "none":
            print("[WARN] Gripper source is none; gripper.pos will be fixed at 0.")
        if args.gripper_source == "none":
            first_state = np.concatenate([robot.read_arm_vector(args.state_source), np.asarray([0.0], dtype=np.float32)])
        else:
            first_state = robot.read_vector(args.state_source, gripper_reader)
        if first_state.size == 0:
            raise RuntimeError("RealMan state vector is empty")
        camera, active_profile = open_realsense_with_fallback(
            width=args.width,
            height=args.height,
            fps=args.camera_fps,
            serial=args.serial,
            enable_depth=False,
        )
        args.width, args.height, args.camera_fps = active_profile

        dataset = make_dataset(root, args, int(first_state.size))
        print(f"Dataset root: {root.resolve()}")
        print(f"Task: {args.task}")
        print(f"State source: {args.state_source}, dim={first_state.size}")

        ep_idx = 0
        while ep_idx < args.num_episodes:
            input(f"\nPrepare episode {ep_idx}, then press Enter to start recording.")
            frames, discarded = record_episode(dataset, robot, gripper_reader, camera, args, ep_idx)
            if discarded:
                print(f"Episode {ep_idx} discarded. Reset and record this episode again.")
                sleep_with_countdown(args.reset_time_s, "Reset scene")
                continue
            print(f"Saved episode {ep_idx}: {frames} frames")
            ep_idx += 1
            if ep_idx < args.num_episodes:
                sleep_with_countdown(args.reset_time_s, "Reset scene")

        print(f"\nDone. LeRobot dataset saved at: {root.resolve()}")
    except KeyboardInterrupt:
        print("\nInterrupted. Already saved episodes remain on disk.")
    finally:
        if camera is not None:
            camera.close()
        if gripper_reader is not None:
            gripper_reader.close()
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    main()
