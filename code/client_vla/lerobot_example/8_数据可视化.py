#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from scripts.realman_realsense_utils import setup_import_paths


DATASET_ROOT = Path(os.environ.get("LEROBOT_DATASET_ROOT", "dataset/realman_2608191843")).expanduser()
REPO_ID = "local/realman_2608191843"
OUTPUT_DIR = Path(os.environ.get("LEROBOT_VIS_DIR", "outputs/visualize_dataset")).expanduser()
HF_DATASETS_CACHE = Path(os.environ.get("HF_DATASETS_CACHE", "/tmp/hf_datasets_cache")).expanduser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a local LeRobot dataset episode.")
    parser.add_argument("--root", type=Path, default=DATASET_ROOT, help="Local LeRobot dataset root.")
    parser.add_argument("--repo-id", default=REPO_ID, help="Dataset repo id used by LeRobotDataset.")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to visualize.")
    parser.add_argument("--mode", choices=["local", "distant"], default="local")
    parser.add_argument("--save", action="store_true", help="Save an .rrd file instead of opening rerun viewer.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--web-port", type=int, default=9090)
    parser.add_argument("--ws-port", type=int, default=9087)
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


def main() -> None:
    args = parse_args()
    info = load_info(args.root)
    validate_episode_files(args.root, info, args.episode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE", str(HF_DATASETS_CACHE))
    setup_import_paths(include_lerobot=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.visualize_dataset import visualize_dataset

    dataset = LeRobotDataset(args.repo_id, root=args.root, tolerance_s=1e-4, video_backend="pyav")
    rrd_path = visualize_dataset(
        dataset,
        episode_index=args.episode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mode=args.mode,
        web_port=args.web_port,
        ws_port=args.ws_port,
        save=args.save,
        output_dir=args.output_dir,
    )
    if rrd_path is not None:
        print(f"Saved visualization: {rrd_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
