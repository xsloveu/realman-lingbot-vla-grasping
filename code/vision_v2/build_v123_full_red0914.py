#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import shutil
import time
from pathlib import Path


PACKAGE_DIR = Path("/path/to/robort_vla/code/lingbot-vla/v2_yolo_attention_client_package")
SOURCE = Path("/path/to/robort_vla/cangku/dataset/机械臂轨迹/realman_7d_red_0914_merged")
WEIGHT = Path("/path/to/robort_vla/code/my_code/yolo11n/runs/train_yolo0915_plus_gripper_red_768_100e/weights/best.pt")
DATASET_ROOT = Path("/path/to/robort_vla/cangku/dataset")
VIDEO_KEY = "observation.images.front"


def load_builder():
    module_path = PACKAGE_DIR / "build_v123_test5_red0914.py"
    spec = importlib.util.spec_from_file_location("build_v123_test5_red0914", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--weight", type=Path, default=WEIGHT)
    p.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    p.add_argument("--seed", type=int, default=9153)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=768)
    p.add_argument("--device", default="0")
    p.add_argument("--expand", type=float, default=1.35)
    p.add_argument("--gripper-carry", type=int, default=20)
    p.add_argument("--codec", default="mpeg4")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--resume", action="store_true", default=True)
    return p.parse_args()


def copy_existing_test5(outputs: dict[str, Path]) -> list[str]:
    test5 = {
        "V1": DATASET_ROOT / "V1_VLA_dataset/realman_7d_red_0914_merged_test5_0915_v1_strong",
        "V2": DATASET_ROOT / "V2_VLA_dataset/realman_7d_red_0914_merged_test5_0915_v2_attention",
        "V3": DATASET_ROOT / "V3_VLA_dataset/realman_7d_red_0914_merged_test5_0915_v3_strong_attention",
    }
    copied = []
    for version, src_root in test5.items():
        src_dir = src_root / "videos/chunk-000/observation.images.front"
        dst_dir = outputs[version] / "videos/chunk-000/observation.images.front"
        if not src_dir.exists():
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src_video in sorted(src_dir.glob("*.mp4")):
            dst_video = dst_dir / src_video.name
            if not dst_video.exists() or dst_video.stat().st_size == 0:
                shutil.copy2(src_video, dst_video)
            copied.append(src_video.name)
    return sorted(set(copied))


def video_done(video: Path, outputs: dict[str, Path], source: Path) -> bool:
    rel = video.relative_to(source)
    for out in outputs.values():
        dst = out / rel
        if not dst.exists() or dst.stat().st_size == 0:
            return False
    return True


def write_summary(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    builder = load_builder()
    rng = random.Random(args.seed)
    stamp = "realman_7d_red_0914_merged"
    outputs = {
        "V1": args.dataset_root / "V1_VLA_dataset" / f"{stamp}_v1_strong",
        "V2": args.dataset_root / "V2_VLA_dataset" / f"{stamp}_v2_attention",
        "V3": args.dataset_root / "V3_VLA_dataset" / f"{stamp}_v3_strong_attention",
    }

    for out in outputs.values():
        builder.copy_static(args.source, out, args.clean)

    copied_test5 = copy_existing_test5(outputs)
    videos = sorted((args.source / "videos").rglob("*.mp4"))
    videos = [p for p in videos if f"/{VIDEO_KEY}/" in str(p)]
    model = builder.YOLO(str(args.weight))

    summary_path = args.dataset_root / "V123_red0914_full_0915_summary.json"
    summary = {
        "source": str(args.source),
        "weight": str(args.weight),
        "outputs": {k: str(v) for k, v in outputs.items()},
        "total_source_videos": len(videos),
        "copied_from_test5": copied_test5,
        "processed": [],
        "skipped_existing": [],
        "failed": [],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": None,
    }
    write_summary(summary_path, summary)

    start = time.time()
    for idx, video in enumerate(videos, 1):
        if video_done(video, outputs, args.source):
            item = {"video": video.name, "index": idx}
            summary["skipped_existing"].append(item)
            print(f"skip existing {idx}/{len(videos)} {video.name}", flush=True)
            write_summary(summary_path, summary)
            continue
        try:
            item = builder.process_one(video, outputs, model, args, rng)
            item["index"] = idx
            summary["processed"].append(item)
            elapsed = (time.time() - start) / 60
            print(f"processed {idx}/{len(videos)} {video.name} frames={item['frames']} elapsed={elapsed:.1f}min", flush=True)
            write_summary(summary_path, summary)
        except Exception as exc:
            fail = {"video": video.name, "index": idx, "error": repr(exc)}
            summary["failed"].append(fail)
            write_summary(summary_path, summary)
            print(f"FAILED {idx}/{len(videos)} {video.name}: {exc!r}", flush=True)
            raise

    for version, out in outputs.items():
        builder.write_meta(out, args.source, version, videos, args, summary["processed"])

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["total_done_per_version"] = {}
    for version, out in outputs.items():
        out_videos = sorted((out / "videos/chunk-000/observation.images.front").glob("*.mp4"))
        summary["total_done_per_version"][version] = len(out_videos)
    write_summary(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
