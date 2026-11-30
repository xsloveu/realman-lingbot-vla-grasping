#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from ultralytics import YOLO

SOURCE = Path("/path/to/robort_vla/cangku/dataset/机械臂轨迹/realman_7d_red_0914_merged")
WEIGHT = Path("/path/to/robort_vla/code/my_code/yolo11n/runs/train_yolo0915_plus_gripper_red_768_100e/weights/best.pt")
DATASET_ROOT = Path("/path/to/robort_vla/cangku/dataset")
VIDEO_KEY = "observation.images.front"

NAMES = {
    0: "red_block",
    1: "blue_block",
    2: "yellow_block",
    3: "green_block",
    4: "orange_block",
    5: "black_block",
    6: "white_block",
    7: "purple_block",
    8: "big_block",
    9: "block",
    10: "gripper",
    11: "yellow_basket",
}

BOX_COLORS = {
    "red_block": (255, 30, 30),
    "yellow_basket": (255, 240, 20),
    "gripper": (20, 255, 40),
    "big_block": (20, 220, 255),
    "blue_block": (40, 140, 255),
    "yellow_block": (255, 220, 20),
    "block": (255, 40, 255),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--weight", type=Path, default=WEIGHT)
    p.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    p.add_argument("--videos", type=int, default=5)
    p.add_argument("--seed", type=int, default=9153)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=768)
    p.add_argument("--device", default="0")
    p.add_argument("--expand", type=float, default=1.35)
    p.add_argument("--gripper-carry", type=int, default=20)
    p.add_argument("--codec", default="mpeg4")
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def fps(stream) -> Fraction:
    return stream.average_rate or stream.base_rate or Fraction(30, 1)


def copy_static(source: Path, output: Path, clean: bool) -> None:
    if clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("meta", "data"):
        src = source / name
        dst = output / name
        if clean and dst.exists():
            shutil.rmtree(dst)
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)


def expand_box(xyxy, width: int, height: int, ratio: float):
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw, bh = max(1.0, x2 - x1) * ratio, max(1.0, y2 - y1) * ratio
    return (
        max(0, int(round(cx - bw / 2.0))),
        max(0, int(round(cy - bh / 2.0))),
        min(width - 1, int(round(cx + bw / 2.0))),
        min(height - 1, int(round(cy + bh / 2.0))),
    )


def detect_boxes(model: YOLO, rgb: np.ndarray, args: argparse.Namespace, state: dict):
    h, w = rgb.shape[:2]
    # Ultralytics treats numpy arrays as OpenCV/BGR images. PyAV gives us RGB,
    # so convert only for detection; all generated dataset videos remain RGB.
    detect_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    result = model.predict(detect_bgr, conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device, verbose=False)[0]
    boxes = []
    grippers = []
    if result.boxes is not None:
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        cls_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        confs = result.boxes.conf.detach().cpu().numpy()
        for box, cls_id, conf in zip(xyxy, cls_ids, confs):
            name = NAMES.get(int(cls_id), str(cls_id))
            x1, y1, x2, y2 = expand_box(box, w, h, args.expand)
            item = (x1, y1, x2, y2, name, float(conf), False)
            boxes.append(item)
            if name == "gripper":
                grippers.append(item)
    if grippers:
        state["last_gripper"] = max(grippers, key=lambda item: item[5])
        state["missed_gripper"] = 0
    elif args.gripper_carry > 0 and state.get("last_gripper") is not None and state.get("missed_gripper", 0) < args.gripper_carry:
        x1, y1, x2, y2, name, conf, _ = state["last_gripper"]
        boxes.append((x1, y1, x2, y2, name, conf, True))
        state["missed_gripper"] = state.get("missed_gripper", 0) + 1
    else:
        state["missed_gripper"] = state.get("missed_gripper", 0) + 1
    return boxes


def make_mask(shape, boxes, blur: int = 9):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2, *_ in boxes:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    k = max(1, int(blur))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32)[..., None] / 255.0


def draw_boxes(rgb: np.ndarray, boxes):
    out = rgb.copy()
    for x1, y1, x2, y2, name, _conf, _carried in boxes:
        color = BOX_COLORS.get(name, (255, 40, 40))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    return out


def strong_background(rgb: np.ndarray, rng: random.Random):
    h, w = rgb.shape[:2]
    tint = np.array([rng.randint(45, 125), rng.randint(145, 230), rng.randint(135, 230)], dtype=np.uint8)
    bg = np.empty_like(rgb)
    bg[:] = tint
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 20, size=rgb.shape)
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    bg = cv2.addWeighted(bg, 0.78, rgb, 0.22, 0)
    bg = cv2.GaussianBlur(bg, (9, 9), 0)
    for _ in range(rng.randint(8, 18)):
        color = tuple(rng.randint(15, 245) for _ in range(3))
        r = rng.random()
        if r < 0.45:
            cv2.line(bg, (rng.randint(0, w - 1), rng.randint(0, h - 1)), (rng.randint(0, w - 1), rng.randint(0, h - 1)), color, rng.randint(1, 3))
        elif r < 0.78:
            cv2.circle(bg, (rng.randint(0, w - 1), rng.randint(0, h - 1)), rng.randint(3, 16), color, -1)
        else:
            cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
            rect = ((cx, cy), (rng.randint(10, 55), rng.randint(6, 40)), rng.uniform(-40, 40))
            cv2.fillPoly(bg, [cv2.boxPoints(rect).astype(np.int32)], color)
    return bg


def v1_frame(rgb: np.ndarray, boxes, rng: random.Random):
    if not boxes:
        return rgb.copy()
    mask = make_mask(rgb.shape, boxes, blur=17)
    bg = strong_background(rgb, rng)
    return np.clip(rgb.astype(np.float32) * mask + bg.astype(np.float32) * (1 - mask), 0, 255).astype(np.uint8)


def v2_frame(rgb: np.ndarray, boxes):
    if not boxes:
        return rgb.copy()
    mask = make_mask(rgb.shape, boxes, blur=7)
    bg = cv2.GaussianBlur(rgb, (7, 7), 0)
    bg = np.clip(bg.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    out = np.clip(rgb.astype(np.float32) * mask + bg.astype(np.float32) * (1 - mask), 0, 255).astype(np.uint8)
    return draw_boxes(out, boxes)


def v3_frame(v1_rgb: np.ndarray, boxes):
    if not boxes:
        return v1_rgb.copy()
    mask = make_mask(v1_rgb.shape, boxes, blur=7)
    bg = cv2.GaussianBlur(v1_rgb, (7, 7), 0)
    bg = np.clip(bg.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    out = np.clip(v1_rgb.astype(np.float32) * mask + bg.astype(np.float32) * (1 - mask), 0, 255).astype(np.uint8)
    return draw_boxes(out, boxes)


def encode_frame(out_container, out_stream, rgb: np.ndarray) -> None:
    vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    vf.pts = None
    for pkt in out_stream.encode(vf):
        out_container.mux(pkt)


def process_one(src_video: Path, outputs: dict[str, Path], model: YOLO, args: argparse.Namespace, rng: random.Random):
    ic = av.open(str(src_video))
    ist = ic.streams.video[0]
    output_containers = {}
    for version, out_root in outputs.items():
        dst = out_root / src_video.relative_to(args.source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        oc = av.open(str(dst), "w")
        os = oc.add_stream(args.codec, rate=fps(ist))
        os.width, os.height, os.pix_fmt = ist.width, ist.height, "yuv420p"
        output_containers[version] = (oc, os, dst)

    state = {"last_gripper": None, "missed_gripper": 999999}
    counts = {name: 0 for name in NAMES.values()}
    frames_with = {name: 0 for name in NAMES.values()}
    carried_gripper_frames = 0
    processed = 0
    for frame in ic.decode(ist):
        rgb = frame.to_ndarray(format="rgb24")
        boxes = detect_boxes(model, rgb, args, state)
        seen = set()
        for *_, name, _conf, carried in boxes:
            counts[name] = counts.get(name, 0) + 1
            seen.add(name)
            if name == "gripper" and carried:
                carried_gripper_frames += 1
        for name in seen:
            frames_with[name] = frames_with.get(name, 0) + 1
        v1_out = v1_frame(rgb, boxes, rng)
        frames = {
            "V1": v1_out,
            "V2": v2_frame(rgb, boxes),
            "V3": v3_frame(v1_out, boxes),
        }
        for version, out_rgb in frames.items():
            oc, os, _ = output_containers[version]
            encode_frame(oc, os, out_rgb)
        processed += 1

    for oc, os, _ in output_containers.values():
        for pkt in os.encode():
            oc.mux(pkt)
        oc.close()
    ic.close()
    return {
        "video": src_video.name,
        "frames": processed,
        "output_videos": {v: str(item[2]) for v, item in output_containers.items()},
        "frames_with_class": {k: v for k, v in frames_with.items() if v},
        "detections_by_class": {k: v for k, v in counts.items() if v},
        "carried_gripper_frames": carried_gripper_frames,
        "red_block_ratio": f"{frames_with.get('red_block', 0)}/{processed}",
        "yellow_basket_ratio": f"{frames_with.get('yellow_basket', 0)}/{processed}",
        "gripper_ratio_with_carry": f"{frames_with.get('gripper', 0)}/{processed}",
    }


def write_meta(output: Path, source: Path, version: str, selected, args: argparse.Namespace, reports) -> None:
    manifest = {
        "version": version,
        "source_dataset": str(source),
        "weight": str(args.weight),
        "selected_videos": [p.name for p in selected],
        "conf": args.conf,
        "imgsz": args.imgsz,
        "gripper_carry_frames": args.gripper_carry,
        "method": {
            "V1": "protect YOLO regions, strongly disturb background, no boxes",
            "V2": "draw YOLO boxes, dim/blur outside boxes",
            "V3": "same V1 disturbed frame, then dim outside YOLO boxes and draw box outlines only",
        }[version],
        "reports": reports,
    }
    (output / f"{version.lower()}_test5_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    rng = random.Random(args.seed)
    videos = sorted((args.source / "videos").rglob("*.mp4"))
    videos = [p for p in videos if f"/{VIDEO_KEY}/" in str(p)]
    selected = random.sample(videos, min(args.videos, len(videos)))
    stamp = "realman_7d_red_0914_merged_test5_0915"
    outputs = {
        "V1": args.dataset_root / "V1_VLA_dataset" / f"{stamp}_v1_strong",
        "V2": args.dataset_root / "V2_VLA_dataset" / f"{stamp}_v2_attention",
        "V3": args.dataset_root / "V3_VLA_dataset" / f"{stamp}_v3_strong_attention",
    }
    for out in outputs.values():
        copy_static(args.source, out, args.clean)
    model = YOLO(str(args.weight))
    reports = []
    start = time.time()
    for idx, video in enumerate(selected, 1):
        item = process_one(video, outputs, model, args, rng)
        reports.append(item)
        print(f"processed {idx}/{len(selected)} {video.name} frames={item['frames']} elapsed={(time.time() - start) / 60:.1f}min", flush=True)
    for version, out in outputs.items():
        write_meta(out, args.source, version, selected, args, reports)
    summary = {"outputs": {k: str(v) for k, v in outputs.items()}, "selected_videos": [p.name for p in selected], "reports": reports}
    summary_path = args.dataset_root / "V123_red0914_test5_0915_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
