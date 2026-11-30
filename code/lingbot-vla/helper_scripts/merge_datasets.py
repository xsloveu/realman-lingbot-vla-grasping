#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
合并多个同类型机器人的 LeRobot 数据集为一个。

用法:
    python merge_datasets.py \
        --inputs dataset/A dataset/B \
        --output dataset/merged

支持合并两个或更多数据集。脚本会自动检查兼容性（robot_type、fps、features 结构），
并重排 episode_index、task_index、index 等全局索引。
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# 将项目 src 目录加入 Python 路径，以便导入 LeRobot 的 compute_stats
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if SRC_PATH.exists():
    sys.path.insert(0, str(SRC_PATH))

try:
    from lerobot.datasets.compute_stats import aggregate_stats as _aggregate_stats
except ImportError:
    _aggregate_stats = None


def load_jsonl(path: Path) -> list[dict]:
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(path: Path, data: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def check_compatibility(infos: list[dict]) -> dict:
    """检查所有数据集的兼容性，返回合并后的基础 info。"""
    base = infos[0]
    required_keys = ["robot_type", "fps", "features", "chunks_size"]

    for i, info in enumerate(infos[1:], 1):
        for key in required_keys:
            if info[key] != base[key]:
                raise ValueError(
                    f"Dataset 0 and dataset {i} have mismatched '{key}':\n"
                    f"  Dataset 0: {info[key]}\n"
                    f"  Dataset {i}: {base[key]}"
                )
    return base


def merge_tasks(datasets: list[Path]) -> tuple[list[dict], list[dict], dict]:
    """
    合并所有数据集的 tasks，去重。

    Returns:
        - 合并后的 tasks 列表（用于写入 tasks.jsonl）
        - 每个数据集的 task 映射表列表（旧 task_index -> 新 task_index）
        - task 字符串 -> 新 task_index 的全局映射
    """
    all_tasks = []
    task_to_index = {}
    dataset_task_maps = []

    for ds_dir in datasets:
        tasks_path = ds_dir / "meta" / "tasks.jsonl"
        tasks = load_jsonl(tasks_path)

        old_to_new = {}
        for task_item in tasks:
            old_idx = task_item["task_index"]
            task_str = task_item["task"]
            if task_str not in task_to_index:
                task_to_index[task_str] = len(all_tasks)
                all_tasks.append({"task_index": len(all_tasks), "task": task_str})
            old_to_new[old_idx] = task_to_index[task_str]

        dataset_task_maps.append(old_to_new)

    return all_tasks, dataset_task_maps, task_to_index


def stats_dict_to_numpy(stats: dict) -> dict:
    """将 JSON 格式的 stats 转换为 numpy 格式（用于 aggregate_stats）。"""
    np_stats = {}
    for key, values in stats.items():
        np_stats[key] = {
            "min": np.array(values["min"]),
            "max": np.array(values["max"]),
            "mean": np.array(values["mean"]),
            "std": np.array(values["std"]),
            "count": np.array(values["count"]),
        }
    return np_stats


def stats_numpy_to_dict(np_stats: dict) -> dict:
    """将 numpy 格式的 stats 转换回 JSON 格式。"""
    stats = {}
    for key, values in np_stats.items():
        stats[key] = {
            "min": values["min"].tolist(),
            "max": values["max"].tolist(),
            "mean": values["mean"].tolist(),
            "std": values["std"].tolist(),
            "count": values["count"].tolist(),
        }
    return stats


def aggregate_stats_safe(stats_list: list[dict]) -> dict:
    """安全地聚合多个 episode 的 stats。"""
    if not stats_list:
        return {}
    if _aggregate_stats is None:
        raise ImportError(
            "Cannot import aggregate_stats from lerobot.datasets.compute_stats. "
            "Please run this script from the project root or ensure src/ is in PYTHONPATH."
        )
    np_stats_list = [stats_dict_to_numpy(s) for s in stats_list]
    aggregated = _aggregate_stats(np_stats_list)
    return stats_numpy_to_dict(aggregated)


def main():
    parser = argparse.ArgumentParser(description="Merge multiple LeRobot datasets into one")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input dataset paths (2 or more)")
    parser.add_argument("--output", required=True, help="Output dataset path")
    args = parser.parse_args()

    datasets = [Path(p) for p in args.inputs]
    output_dir = Path(args.output)

    if len(datasets) < 2:
        print("Error: At least 2 input datasets are required.")
        sys.exit(1)

    # 检查数据集是否存在
    for ds in datasets:
        if not ds.exists():
            print(f"Error: Dataset not found: {ds}")
            sys.exit(1)
        if not (ds / "meta" / "info.json").exists():
            print(f"Error: Dataset missing info.json: {ds}")
            sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取所有 info.json
    infos = []
    for ds in datasets:
        with open(ds / "meta" / "info.json", encoding="utf-8") as f:
            infos.append(json.load(f))

    # 兼容性检查
    base_info = check_compatibility(infos)
    fps = base_info["fps"]
    features = base_info["features"]
    data_path_template = base_info["data_path"]
    video_path_template = base_info["video_path"]
    chunks_size = base_info["chunks_size"]
    video_keys = [k for k, v in features.items() if v.get("dtype") == "video"]

    # 合并 tasks
    all_tasks, dataset_task_maps, task_to_index = merge_tasks(datasets)

    # 创建输出目录
    (output_dir / "meta").mkdir(parents=True, exist_ok=True)

    new_episodes = []
    new_episodes_stats = []
    global_index = 0
    new_episode_idx = 0

    for ds_idx, ds_dir in enumerate(datasets):
        info = infos[ds_idx]
        task_map = dataset_task_maps[ds_idx]
        old_chunks_size = info["chunks_size"]

        episodes = load_jsonl(ds_dir / "meta" / "episodes.jsonl")
        episodes_stats = load_jsonl(ds_dir / "meta" / "episodes_stats.jsonl")
        stats_by_ep = {s["episode_index"]: s for s in episodes_stats}

        for ep in tqdm(episodes, desc=f"Merging dataset {ds_idx}"):
            old_ep_idx = ep["episode_index"]
            ep_chunk = new_episode_idx // chunks_size

            # 读取 parquet
            old_data_path = ds_dir / info["data_path"].format(
                episode_chunk=old_ep_idx // old_chunks_size, episode_index=old_ep_idx
            )
            if not old_data_path.exists():
                raise FileNotFoundError(f"Parquet not found: {old_data_path}")

            table = pq.read_table(str(old_data_path))
            n_rows = table.num_rows

            # 确定新的 task_index
            ep_tasks = ep.get("tasks", [])
            if ep_tasks:
                task_str = ep_tasks[0]
                new_task_idx = task_to_index.get(task_str, 0)
            else:
                new_task_idx = 0

            # 构建新列
            timestamps = pa.array(
                np.arange(n_rows, dtype=np.float32) * (1.0 / fps), type=pa.float32()
            )
            frame_indices = pa.array(np.arange(n_rows, dtype=np.int64), type=pa.int64())
            indices = pa.array(
                np.arange(global_index, global_index + n_rows, dtype=np.int64),
                type=pa.int64(),
            )
            episode_indices = pa.array(
                np.full(n_rows, new_episode_idx, dtype=np.int64), type=pa.int64()
            )
            task_indices = pa.array(
                np.full(n_rows, new_task_idx, dtype=np.int64), type=pa.int64()
            )

            new_columns = []
            for col_name in table.column_names:
                if col_name == "timestamp":
                    new_columns.append(timestamps)
                elif col_name == "frame_index":
                    new_columns.append(frame_indices)
                elif col_name == "index":
                    new_columns.append(indices)
                elif col_name == "episode_index":
                    new_columns.append(episode_indices)
                elif col_name == "task_index":
                    new_columns.append(task_indices)
                else:
                    new_columns.append(table.column(col_name))

            final_table = pa.Table.from_arrays(new_columns, names=table.column_names)

            # 保存 parquet
            out_data_path = output_dir / data_path_template.format(
                episode_chunk=ep_chunk, episode_index=new_episode_idx
            )
            out_data_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(final_table, str(out_data_path))

            # 复制视频（如果存在）
            for vk in video_keys:
                in_video_path = ds_dir / video_path_template.format(
                    episode_chunk=old_ep_idx // old_chunks_size,
                    video_key=vk,
                    episode_index=old_ep_idx,
                )
                out_video_path = output_dir / video_path_template.format(
                    episode_chunk=ep_chunk, video_key=vk, episode_index=new_episode_idx
                )
                if in_video_path.exists():
                    out_video_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(in_video_path, out_video_path)

            # 更新 episode meta
            new_ep = dict(ep)
            new_ep["episode_index"] = new_episode_idx
            new_episodes.append(new_ep)

            # 更新 stats（只改 episode_index，stats 内容不变）
            old_stat = stats_by_ep.get(old_ep_idx, {"episode_index": old_ep_idx, "stats": {}})
            new_stat = {
                "episode_index": new_episode_idx,
                "stats": old_stat.get("stats", {}),
            }
            new_episodes_stats.append(new_stat)

            global_index += n_rows
            new_episode_idx += 1

    # 计算全局 stats
    stats_list = [s["stats"] for s in new_episodes_stats if s["stats"]]
    global_stats = aggregate_stats_safe(stats_list)

    # 写入 meta 文件
    save_jsonl(output_dir / "meta" / "episodes.jsonl", new_episodes)
    save_jsonl(output_dir / "meta" / "episodes_stats.jsonl", new_episodes_stats)
    save_jsonl(output_dir / "meta" / "tasks.jsonl", all_tasks)

    # 如果有全局 stats，可以写入一个单独的 stats.json（LeRobot v2.1 使用 episodes_stats.jsonl，
    # 但某些旧版本可能期望 stats.json。我们保持与 v2.1 一致即可。）

    # 更新 info.json
    output_info = dict(base_info)
    output_info["total_episodes"] = new_episode_idx
    output_info["total_frames"] = global_index
    output_info["total_tasks"] = len(all_tasks)
    output_info["total_videos"] = new_episode_idx * len(video_keys)
    output_info["total_chunks"] = max(1, (new_episode_idx + chunks_size - 1) // chunks_size)
    output_info["splits"] = {"train": f"0:{new_episode_idx}"}

    with open(output_dir / "meta" / "info.json", "w", encoding="utf-8") as f:
        json.dump(output_info, f, indent=4, ensure_ascii=False)

    print("\n[OK] Merge complete!")
    print(f"   Total episodes: {new_episode_idx}")
    print(f"   Total frames: {global_index}")
    print(f"   Total tasks: {len(all_tasks)}")
    print(f"   Total chunks: {output_info['total_chunks']}")
    print(f"   Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
