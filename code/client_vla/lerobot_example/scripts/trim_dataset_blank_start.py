#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
裁剪 LeRobot 数据集每个 episode 开头的空白帧（机械臂无动作部分）。

用法:
    python trim_dataset_blank_start.py \
        --input dataset/260526185810 \
        --output dataset/260526185810_trimmed \
        --threshold 0.3 \
        --window 5

参数说明:
    --input:    原始数据集路径
    --output:   输出数据集路径（会自动创建）
    --threshold: action 变化阈值（默认 0.3）。滑动窗口内平均相邻 action 差值超过此值时，
                认为动作开始。值越大，保留的空白帧越多。
    --window:   滑动窗口大小（默认 5）。用于平滑噪声，避免误检。
    --min-trim: 最少去除的帧数（默认 0）。即使检测不到空白，也至少去除这么多帧。
    --max-trim: 最多去除的帧数（默认 1000）。防止误检去除过多数据。
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


def find_trim_start(actions: np.ndarray, window: int = 5, threshold: float = 0.3) -> int:
    """
    找到 action 开始持续变化的帧索引。

    计算相邻帧 action 的差值范数，使用滑动窗口平均来平滑噪声。
    当窗口平均差值首次超过阈值时，认为动作开始。

    Returns:
        需要去除的帧数（从 0 开始计数）。返回 0 表示不去除。
    """
    if len(actions) <= window + 1:
        return 0

    diffs = np.linalg.norm(np.diff(actions, axis=0), axis=1)
    for i in range(len(diffs) - window + 1):
        if np.mean(diffs[i : i + window]) > threshold:
            return i + 1  # +1 因为 diff 比 actions 少一帧
    return 0


def compute_episode_stats(data_dict: dict) -> dict:
    """计算单个 episode 的统计信息，格式与 LeRobot 一致。"""
    ep_stats = {}
    for key, arr in data_dict.items():
        if not isinstance(arr, np.ndarray):
            continue
        if arr.ndim < 2:
            # 标量特征（如 timestamp 等），通常不计入 stats
            continue
        ep_stats[key] = {
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "count": [len(arr)],
        }
    return ep_stats


def trim_video_ffmpeg(input_path: Path, output_path: Path, start_time: float, duration: float):
    """
    使用 ffmpeg 裁剪视频。
    使用 -c copy 快速复制，配合 avoid_negative_ts make_zero 确保时间戳从 0 开始。
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start_time),
        "-i",
        str(input_path),
        "-t",
        str(duration),
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as e:
        print(f"\n[警告] 视频裁剪失败: {input_path}")
        print(f"      命令: {' '.join(cmd)}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="去除 LeRobot 数据集每个 episode 开头的机械臂无动作空白部分"
    )
    parser.add_argument("--input", required=True, help="原始数据集路径")
    parser.add_argument("--output", required=True, help="输出数据集路径")
    parser.add_argument("--threshold", type=float, default=0.3, help="动作变化阈值 (默认: 0.3)")
    parser.add_argument("--window", type=int, default=5, help="滑动窗口大小 (默认: 5)")
    parser.add_argument("--min-trim", type=int, default=0, help="最少去除帧数 (默认: 0)")
    parser.add_argument("--max-trim", type=int, default=1000, help="最多去除帧数 (默认: 1000)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        print(f"错误: 输入路径不存在: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取 meta/info.json
    with open(input_dir / "meta" / "info.json", encoding="utf-8") as f:
        info = json.load(f)

    fps = info["fps"]
    features = info["features"]
    data_path_template = info["data_path"]
    video_path_template = info["video_path"]
    chunks_size = info["chunks_size"]

    # 找出所有视频/图像特征键
    video_keys = [k for k, v in features.items() if v.get("dtype") in ("video", "image")]

    # 复制整个 meta 目录（之后覆盖需要修改的文件）
    shutil.copytree(input_dir / "meta", output_dir / "meta", dirs_exist_ok=True)

    # 读取 episodes.jsonl
    episodes = []
    with open(input_dir / "meta" / "episodes.jsonl", encoding="utf-8") as f:
        for line in f:
            episodes.append(json.loads(line))

    # 创建输出目录结构
    (output_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    for vk in video_keys:
        (output_dir / "videos" / "chunk-000" / vk).mkdir(parents=True, exist_ok=True)

    new_episodes = []
    new_episodes_stats = []
    global_index = 0

    for ep in tqdm(episodes, desc="Trimming episodes"):
        ep_idx = ep["episode_index"]
        ep_chunk = ep_idx // chunks_size

        # 读取 parquet
        ep_data_path = input_dir / data_path_template.format(
            episode_chunk=ep_chunk, episode_index=ep_idx
        )
        table = pq.read_table(str(ep_data_path))

        # 提取 action 并计算裁剪点
        actions = np.array(table.column("action").to_pylist())
        trim_start = find_trim_start(actions, args.window, args.threshold)
        trim_start = max(trim_start, args.min_trim)
        trim_start = min(trim_start, args.max_trim)
        trim_start = min(trim_start, table.num_rows - 1)  # 至少保留 1 帧

        # 裁剪行
        trimmed_table = table.slice(trim_start)

        # 更新 timestamp, frame_index, index, episode_index
        n_rows = trimmed_table.num_rows
        timestamps = pa.array(np.arange(n_rows, dtype=np.float32) * (1.0 / fps), type=pa.float32())
        frame_indices = pa.array(np.arange(n_rows, dtype=np.int64), type=pa.int64())
        indices = pa.array(
            np.arange(global_index, global_index + n_rows, dtype=np.int64), type=pa.int64()
        )
        episode_indices = pa.array(np.full(n_rows, ep_idx, dtype=np.int64), type=pa.int64())

        new_columns = []
        for col_name in trimmed_table.column_names:
            if col_name == "timestamp":
                new_columns.append(timestamps)
            elif col_name == "frame_index":
                new_columns.append(frame_indices)
            elif col_name == "index":
                new_columns.append(indices)
            elif col_name == "episode_index":
                new_columns.append(episode_indices)
            else:
                new_columns.append(trimmed_table.column(col_name))

        final_table = pa.Table.from_arrays(new_columns, names=trimmed_table.column_names)

        # 保存 parquet
        out_data_path = output_dir / data_path_template.format(
            episode_chunk=ep_chunk, episode_index=ep_idx
        )
        out_data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(final_table, str(out_data_path))

        # 裁剪视频（如果存在）
        for vk in video_keys:
            in_video_path = input_dir / video_path_template.format(
                episode_chunk=ep_chunk, video_key=vk, episode_index=ep_idx
            )
            out_video_path = output_dir / video_path_template.format(
                episode_chunk=ep_chunk, video_key=vk, episode_index=ep_idx
            )
            if in_video_path.exists():
                start_time = trim_start / fps
                duration = n_rows / fps
                trim_video_ffmpeg(in_video_path, out_video_path, start_time, duration)

        # 计算 stats
        data_dict = {}
        for key in features:
            if key in final_table.column_names:
                arr = np.array(final_table.column(key).to_pylist())
                if arr.ndim >= 2:  # 只处理多维特征（action, observation.state 等）
                    data_dict[key] = arr

        ep_stats = compute_episode_stats(data_dict)
        new_episodes_stats.append({"episode_index": ep_idx, "stats": ep_stats})

        # 更新 episode meta
        new_ep = dict(ep)
        new_ep["length"] = n_rows
        new_episodes.append(new_ep)

        global_index += n_rows

    # 写入 episodes.jsonl
    with open(output_dir / "meta" / "episodes.jsonl", "w", encoding="utf-8") as f:
        for ep in new_episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # 写入 episodes_stats.jsonl
    with open(output_dir / "meta" / "episodes_stats.jsonl", "w", encoding="utf-8") as f:
        for ep_stat in new_episodes_stats:
            f.write(json.dumps(ep_stat, ensure_ascii=False) + "\n")

    # 更新 info.json
    info["total_frames"] = global_index
    info["total_episodes"] = len(new_episodes)
    info["total_videos"] = len(new_episodes) * len(video_keys)
    info["splits"] = {"train": f"0:{len(new_episodes)}"}
    with open(output_dir / "meta" / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4, ensure_ascii=False)

    original_frames = sum(e["length"] for e in episodes)
    print(f"\n[OK] 处理完成!")
    print(f"   原始总帧数: {original_frames}")
    print(f"   裁剪后总帧数: {global_index}")
    print(f"   去除帧数: {original_frames - global_index}")
    print(f"   输出路径: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
