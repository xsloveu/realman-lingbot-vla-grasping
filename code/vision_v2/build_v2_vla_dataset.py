#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a V2 VLA dataset by applying YOLO attention prompts to every video frame."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path

import av
import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from yolo_attention_preprocess import YoloAttentionConfig, YoloAttentionPreprocessor

DEFAULT_SOURCE = Path("/path/to/robort_vla/cangku/dataset/机械臂轨迹/realman_7d_red_0908_merged")
DEFAULT_OUTPUT = Path("/path/to/robort_vla/cangku/dataset/V2_VLA_dataset")
DEFAULT_CONFIG = PACKAGE_DIR / "config_v2_train_dataset.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create V2_VLA_dataset with YOLO-guided dimmed visual prompts.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Original LeRobot/VLA dataset")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output V2 dataset")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YOLO attention config")
    parser.add_argument("--video-key", default="observation.images.front", help="Video key folder to process")
    parser.add_argument("--codec", default="mpeg4", help="PyAV/FFmpeg encoder name, e.g. mpeg4 or libx264")
    parser.add_argument("--limit-videos", type=int, default=0, help="Debug only: process first N videos")
    parser.add_argument("--clean", action="store_true", help="Remove output dataset before rebuilding")
    return parser.parse_args()


def copy_static_dataset_parts(source: Path, output: Path, clean: bool) -> None:
    if clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("meta", "data"):
        src = source / name
        dst = output / name
        if clean and dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, dirs_exist_ok=True)


def resolve_config(config_path: Path) -> YoloAttentionConfig:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for key in ("yolo_weight", "debug_dir"):
        if key in data and not Path(str(data[key])).is_absolute():
            data[key] = str((config_path.parent / str(data[key])).resolve())
    data["protect_classes"] = tuple(data.get("protect_classes") or ())
    if "box_color" in data:
        data["box_color"] = tuple(int(v) for v in data["box_color"])
    overrides = data.get("class_name_overrides") or {}
    data["class_name_overrides"] = {int(k): str(v) for k, v in overrides.items()}
    return YoloAttentionConfig(**data)


def update_meta_video_codec(output: Path, video_key: str, codec: str) -> None:
    info_path = output / "meta/info.json"
    if not info_path.exists():
        return
    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.get("features", {})
    feature = features.get(video_key)
    if isinstance(feature, dict):
        video_info = feature.setdefault("info", {})
        video_info["video.codec"] = codec
        video_info["v2_yolo_attention"] = True
    info["v2_yolo_attention_dataset"] = {
        "source_dataset": str(DEFAULT_SOURCE),
        "method": "draw YOLO boxes, keep protected regions, dim/desaturate/blur outside regions",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=4), encoding="utf-8")


def _fps_to_rate(stream) -> Fraction:
    if stream.average_rate is not None:
        return stream.average_rate
    if stream.base_rate is not None:
        return stream.base_rate
    return Fraction(30, 1)


def process_video(src_video: Path, dst_video: Path, preprocessor: YoloAttentionPreprocessor, codec_name: str) -> dict:
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    in_container = av.open(str(src_video))
    in_stream = in_container.streams.video[0]
    fps = _fps_to_rate(in_stream)
    width = int(in_stream.width)
    height = int(in_stream.height)
    frame_count = int(in_stream.frames or 0)

    out_container = av.open(str(dst_video), mode="w")
    out_stream = out_container.add_stream(codec_name, rate=fps)
    out_stream.width = width
    out_stream.height = height
    out_stream.pix_fmt = "yuv420p"
    if codec_name == "libx264":
        out_stream.options = {"preset": "veryfast", "crf": "20"}

    processed = 0
    for frame in in_container.decode(in_stream):
        frame_rgb = frame.to_ndarray(format="rgb24")
        enhanced_rgb = preprocessor(frame_rgb, image_key=src_video.stem)
        out_frame = av.VideoFrame.from_ndarray(enhanced_rgb, format="rgb24")
        out_frame.pts = None
        for packet in out_stream.encode(out_frame):
            out_container.mux(packet)
        processed += 1

    for packet in out_stream.encode():
        out_container.mux(packet)
    in_container.close()
    out_container.close()
    if processed == 0:
        raise RuntimeError(f"decoded 0 frames from video: {src_video}")
    return {"video": str(src_video), "frames_expected": frame_count, "frames_processed": processed}


def main() -> int:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    copy_static_dataset_parts(source, output, clean=args.clean)
    preprocessor = YoloAttentionPreprocessor(resolve_config(config_path))

    src_video_root = source / "videos"
    videos = sorted((src_video_root).rglob("*.mp4"))
    videos = [p for p in videos if f"/{args.video_key}/" in str(p)]
    if args.limit_videos > 0:
        videos = videos[: args.limit_videos]
    if not videos:
        raise RuntimeError(f"no videos found for key {args.video_key} under {src_video_root}")

    manifest = []
    started = time.time()
    for idx, src_video in enumerate(videos, start=1):
        rel = src_video.relative_to(source)
        dst_video = output / rel
        item = process_video(src_video, dst_video, preprocessor, args.codec)
        item["output_video"] = str(dst_video)
        manifest.append(item)
        elapsed = time.time() - started
        print(
            f"processed video {idx}/{len(videos)}: {src_video.name}, "
            f"frames={item['frames_processed']}, elapsed={elapsed/60:.1f}min",
            flush=True,
        )

    update_meta_video_codec(output, args.video_key, args.codec)
    manifest_path = output / "v2_yolo_attention_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done")
    print(f"source: {source}")
    print(f"output: {output}")
    print(f"videos: {len(videos)}")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
