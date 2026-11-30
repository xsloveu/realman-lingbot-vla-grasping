#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from sys import executable as PYTHON

from scripts.cli_utils import run_command
from scripts.realman_realsense_utils import setup_import_paths


DATASET_ROOT = Path(os.environ.get("LEROBOT_DATASET_ROOT", "dataset/realman_2608191843")).expanduser()
REPO_ID = "local/realman_2608191843"
HF_DATASETS_CACHE = Path(os.environ.get("HF_DATASETS_CACHE", "/tmp/hf_datasets_cache")).expanduser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay or inspect a local LeRobot episode.")
    parser.add_argument("--root", type=Path, default=DATASET_ROOT, help="Local LeRobot dataset root.")
    parser.add_argument("--repo-id", default=REPO_ID, help="Dataset repo id used by LeRobotDataset.")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to replay.")
    parser.add_argument("--fps", type=float, default=None, help="Print replay FPS. Default: dataset fps.")
    parser.add_argument(
        "--execute-robot",
        action="store_true",
        help="Send actions to a LeRobot-supported robot with lerobot.replay.",
    )
    parser.add_argument("--robot-type", default="koch_follower", help="LeRobot robot type for --execute-robot.")
    parser.add_argument("--robot-port", default=None, help="Robot serial port for --execute-robot.")
    parser.add_argument("--robot-id", default="follower1", help="Robot id for --execute-robot.")
    return parser.parse_args()


def load_info(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot metadata: {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))


def validate_episode_files(root: Path, info: dict, episode: int) -> None:
    if episode < 0 or episode >= int(info["total_episodes"]):
        raise ValueError(f"Episode {episode} is out of range. Valid range: 0-{info['total_episodes'] - 1}.")

    chunk = episode // int(info["chunks_size"])
    data_path = root / info["data_path"].format(episode_chunk=chunk, episode_index=episode)
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing episode parquet: {data_path}")

    for key, feature in info["features"].items():
        if feature.get("dtype") != "video":
            continue
        video_path = root / info["video_path"].format(
            episode_chunk=chunk,
            video_key=key,
            episode_index=episode,
        )
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video for {key}: {video_path}")


def inspect_replay(root: Path, repo_id: str, episode: int, fps: float | None) -> None:
    os.environ.setdefault("HF_DATASETS_CACHE", str(HF_DATASETS_CACHE))
    setup_import_paths(include_lerobot=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id=repo_id, root=root, episodes=[episode], video_backend="pyav")
    target_fps = fps or dataset.fps
    names = dataset.features["action"]["names"]
    actions = dataset.hf_dataset.select_columns("action")

    print(f"Dataset: {root}")
    print(f"Robot type recorded in dataset: {dataset.meta.robot_type}")
    print(f"Episode: {episode}, frames: {dataset.num_frames}, fps: {target_fps}")
    print("This is a data-level replay preview. Use --execute-robot only for LeRobot-supported robot types.")

    period = 1.0 / target_fps
    for idx in range(dataset.num_frames):
        start = time.perf_counter()
        action_array = actions[idx]["action"]
        action = {name: float(action_array[i]) for i, name in enumerate(names)}
        if idx == 0 or idx == dataset.num_frames - 1 or idx % max(1, int(target_fps)) == 0:
            print(f"frame {idx:04d}: {action}")
        elapsed = time.perf_counter() - start
        time.sleep(max(0.0, period - elapsed))


def execute_robot_replay(args: argparse.Namespace) -> None:
    if not args.robot_port:
        raise ValueError("--robot-port is required with --execute-robot")
    setup_import_paths(include_lerobot=True)
    env = os.environ.copy()
    env.setdefault("HF_DATASETS_CACHE", str(HF_DATASETS_CACHE))
    command = [
        PYTHON,
        "-m",
        "lerobot.replay",
        f"--robot.type={args.robot_type}",
        f"--robot.port={args.robot_port}",
        f"--robot.id={args.robot_id}",
        f"--dataset.repo_id={args.repo_id}",
        f"--dataset.root={args.root}",
        f"--dataset.episode={args.episode}",
    ]
    result = run_command(command, env=env, new_window=False)
    if not result.success:
        raise SystemExit(result.exit_code)


def main() -> None:
    args = parse_args()
    info = load_info(args.root)
    validate_episode_files(args.root, info, args.episode)
    if args.execute_robot:
        execute_robot_replay(args)
    else:
        inspect_replay(args.root, args.repo_id, args.episode, args.fps)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
