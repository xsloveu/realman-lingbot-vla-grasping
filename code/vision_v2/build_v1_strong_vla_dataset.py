#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

YOLO_ROOT = Path("/path/to/robort_vla/code/my_code/yolo11n")
if str(YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(YOLO_ROOT))

from ultralytics import YOLO

DEFAULT_SOURCE = Path("/path/to/robort_vla/cangku/dataset/机械臂轨迹/realman_7d_red_0908_merged")
DEFAULT_OUTPUT = Path(
    "/path/to/robort_vla/cangku/dataset/V1_VLA_dataset/"
    "realman_7d_red_0908_merged_v1_yolo_aug_strong"
)
DEFAULT_WEIGHT = Path(
    "/path/to/robort_vla/code/my_code/yolo11n/"
    "runs/train_yolo0910_relabel_00_yolov8s_clean_768_150e/weights/best.pt"
)
NAMES = {
    0: "red_block",
    1: "blue_block",
    2: "yellow_block",
    3: "green_block",
    4: "orange_block",
    5: "black_block",
    6: "white_block",
    7: "purple_block",
    8: "gripper",
    9: "block",
    10: "big_block",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build strong V1 YOLO-protected VLA augmentation dataset.")
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHT)
    p.add_argument("--video-key", default="observation.images.front")
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.22)
    p.add_argument("--iou", type=float, default=0.50)
    p.add_argument("--imgsz", type=int, default=768)
    p.add_argument("--expand", type=float, default=1.35)
    p.add_argument("--outside-alpha", type=float, default=0.12)
    p.add_argument("--strong", action="store_true", help="Use strong outside-background disturbance.")
    p.add_argument("--draw-boxes", action="store_true", help="Draw YOLO boxes on the final image.")
    p.add_argument("--seed", type=int, default=20260911)
    p.add_argument("--codec", default="mpeg4")
    p.add_argument("--limit-videos", type=int, default=0)
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def copy_static(source: Path, output: Path, clean: bool) -> None:
    if clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("meta", "data"):
        src, dst = source / name, output / name
        if clean and dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, dirs_exist_ok=True)


def fps(stream) -> Fraction:
    return stream.average_rate or stream.base_rate or Fraction(30, 1)


def detect_boxes(model: YOLO, rgb: np.ndarray, args: argparse.Namespace) -> list[tuple[int, int, int, int, str, float]]:
    h, w = rgb.shape[:2]
    result = model.predict(rgb, conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device, verbose=False)[0]
    boxes = []
    if result.boxes is None:
        return boxes
    for xyxy, cls_id, conf in zip(
        result.boxes.xyxy.detach().cpu().numpy(),
        result.boxes.cls.detach().cpu().numpy().astype(int),
        result.boxes.conf.detach().cpu().numpy(),
    ):
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = max(1, x2 - x1) * args.expand, max(1, y2 - y1) * args.expand
        ex1, ey1 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
        ex2, ey2 = min(w - 1, int(cx + bw / 2)), min(h - 1, int(cy + bh / 2))
        boxes.append((ex1, ey1, ex2, ey2, NAMES.get(int(cls_id), str(cls_id)), float(conf)))
    return boxes


def make_mask(shape: tuple[int, int, int], boxes: list[tuple[int, int, int, int, str, float]]) -> np.ndarray:
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2, _, _ in boxes:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return cv2.GaussianBlur(mask, (17, 17), 0)


def strong_background(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = rgb.shape[:2]
    base = np.zeros_like(rgb)
    tint = np.array([rng.randint(55, 120), rng.randint(150, 230), rng.randint(145, 230)], dtype=np.uint8)
    base[:] = tint
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 18, size=rgb.shape)
    bg = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    bg = cv2.addWeighted(bg, 0.78, rgb, 0.22, 0)
    bg = cv2.GaussianBlur(bg, (9, 9), 0)

    for _ in range(rng.randint(8, 18)):
        color = tuple(rng.randint(20, 240) for _ in range(3))
        if rng.random() < 0.45:
            x1, y1 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            x2, y2 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            cv2.line(bg, (x1, y1), (x2, y2), color, rng.randint(1, 3))
        elif rng.random() < 0.7:
            cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
            cv2.circle(bg, (cx, cy), rng.randint(3, 16), color, -1)
        else:
            cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
            rw, rh = rng.randint(10, 55), rng.randint(6, 40)
            rect = ((cx, cy), (rw, rh), rng.uniform(-35, 35))
            cv2.fillPoly(bg, [cv2.boxPoints(rect).astype(np.int32)], color)
    return bg


def apply_v1(rgb: np.ndarray, boxes: list[tuple[int, int, int, int, str, float]], args: argparse.Namespace, rng: random.Random) -> np.ndarray:
    if not boxes:
        return rgb.copy()
    mask = make_mask(rgb.shape, boxes).astype(np.float32)[..., None] / 255.0
    bg = strong_background(rgb, rng) if args.strong else cv2.GaussianBlur(rgb, (7, 7), 0)
    out = np.clip(rgb.astype(np.float32) * mask + bg.astype(np.float32) * (1 - mask), 0, 255).astype(np.uint8)
    if args.draw_boxes:
        for x1, y1, x2, y2, name, conf in boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 40, 40), 2)
            cv2.putText(out, f"{name} {conf:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 40, 40), 1)
    return out


def process_video(src: Path, dst: Path, model: YOLO, args: argparse.Namespace, rng: random.Random) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    ic = av.open(str(src))
    ist = ic.streams.video[0]
    oc = av.open(str(dst), "w")
    ost = oc.add_stream(args.codec, rate=fps(ist))
    ost.width, ost.height, ost.pix_fmt = ist.width, ist.height, "yuv420p"
    processed = frames_with_boxes = total_boxes = 0
    for frame in ic.decode(ist):
        rgb = frame.to_ndarray(format="rgb24")
        boxes = detect_boxes(model, rgb, args)
        out = apply_v1(rgb, boxes, args, rng)
        vf = av.VideoFrame.from_ndarray(out, format="rgb24")
        vf.pts = None
        for pkt in ost.encode(vf):
            oc.mux(pkt)
        processed += 1
        frames_with_boxes += int(bool(boxes))
        total_boxes += len(boxes)
    for pkt in ost.encode():
        oc.mux(pkt)
    ic.close()
    oc.close()
    if processed == 0:
        raise RuntimeError(f"decoded 0 frames: {src}")
    return {"episode_video": src.name, "frames": processed, "frames_with_protection": frames_with_boxes, "total_protected_boxes": total_boxes}


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    copy_static(source, output, args.clean)
    model = YOLO(str(args.weights.expanduser().resolve()))

    videos = sorted((source / "videos").rglob("*.mp4"))
    videos = [p for p in videos if f"/{args.video_key}/" in str(p)]
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    manifest = {
        "source_dataset": str(source),
        "output_dataset": str(output),
        "yolo_weight": str(args.weights),
        "method": "V1 strong disturbance outside YOLO protected regions",
        "strong": args.strong,
        "draw_boxes": args.draw_boxes,
        "episodes": [],
    }
    start = time.time()
    for idx, src in enumerate(videos, 1):
        rel = src.relative_to(source)
        item = process_video(src, output / rel, model, args, rng)
        manifest["episodes"].append(item)
        print(f"processed {idx}/{len(videos)} {src.name} frames={item['frames']} elapsed={(time.time()-start)/60:.1f}min", flush=True)

    manifest["total_videos"] = len(manifest["episodes"])
    manifest["total_frames_processed"] = sum(x["frames"] for x in manifest["episodes"])
    manifest["total_frames_with_protection"] = sum(x["frames_with_protection"] for x in manifest["episodes"])
    manifest["total_protected_boxes"] = sum(x["total_protected_boxes"] for x in manifest["episodes"])
    (output / "v1_yolo_strong_augmentation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
