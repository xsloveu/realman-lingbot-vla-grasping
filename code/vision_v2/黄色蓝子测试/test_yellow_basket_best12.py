#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run best_12.pt on yellow basket test images and summarize detections."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


DEFAULT_WEIGHTS = Path(
    "/path/to/robort_vla/code/lingbot-vla/"
    "v2_yolo_attention_client_package/weights/best_12.pt"
)
DEFAULT_SOURCE = Path("/path/to/desktop/yellow_basket/黄色篮子")
DEFAULT_OUTPUT = Path(
    "/path/to/robort_vla/code/lingbot-vla/"
    "v2_yolo_attention_client_package/黄色蓝子测试"
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAME_OVERRIDES = {
    8: "gripper",
    10: "big_block",
}
COLORS = {
    "yellow_basket": (255, 210, 0),
    "big_block": (0, 180, 255),
    "gripper": (0, 255, 90),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test yellow basket detection with best_12.pt.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def list_images(source: Path) -> list[Path]:
    return sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def normalize_names(names) -> dict[int, str]:
    if isinstance(names, dict):
        out = {int(k): str(v) for k, v in names.items()}
    else:
        out = {i: str(v) for i, v in enumerate(names)}
    out.update(CLASS_NAME_OVERRIDES)
    return out


def draw_detections(image_path: Path, detections: list[dict], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        name = det["name"]
        conf = det["conf"]
        color = COLORS.get(name, (255, 40, 160))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = f"{name} {conf:.2f}"
        bbox = draw.textbbox((x1, max(0, y1 - 14)), label, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((x1, max(0, y1 - 14)), label, fill=(0, 0, 0), font=font)
    image.save(output_path, quality=92)


def main() -> int:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    annotated_dir = output / "annotated_images"
    labels_dir = output / "labels"
    output.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        raise FileNotFoundError(source)
    if not args.weights.exists():
        raise FileNotFoundError(args.weights)

    images = list_images(source)
    if not images:
        raise RuntimeError(f"No images found in {source}")

    model = YOLO(str(args.weights))
    names = normalize_names(getattr(model, "names", {}))
    rows = []
    class_counter = Counter()
    image_hit_counter = Counter()
    conf_by_class = defaultdict(list)

    print(f"weights: {args.weights}")
    print(f"source: {source}")
    print(f"output: {output}")
    print(f"images: {len(images)}")
    print(f"classes: {names}")

    for idx, image_path in enumerate(images, start=1):
        result = model.predict(
            source=str(image_path),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        width, height = Image.open(image_path).size
        detections = []
        label_lines = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            cls_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
            confs = result.boxes.conf.detach().cpu().numpy()
            for box, cls_id, conf in zip(xyxy, cls_ids, confs):
                x1, y1, x2, y2 = [float(v) for v in box]
                name = names.get(int(cls_id), str(cls_id))
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                cx = x1 + bw / 2.0
                cy = y1 + bh / 2.0
                detections.append(
                    {
                        "image": image_path.name,
                        "class_id": int(cls_id),
                        "name": name,
                        "conf": float(conf),
                        "xyxy": [x1, y1, x2, y2],
                    }
                )
                label_lines.append(
                    f"{int(cls_id)} {cx / width:.6f} {cy / height:.6f} "
                    f"{bw / width:.6f} {bh / height:.6f} {float(conf):.6f}"
                )
                rows.append(
                    {
                        "image": image_path.name,
                        "class_id": int(cls_id),
                        "class_name": name,
                        "conf": f"{float(conf):.6f}",
                        "x1": f"{x1:.2f}",
                        "y1": f"{y1:.2f}",
                        "x2": f"{x2:.2f}",
                        "y2": f"{y2:.2f}",
                    }
                )
                class_counter[name] += 1
                conf_by_class[name].append(float(conf))
        for name in {d["name"] for d in detections}:
            image_hit_counter[name] += 1
        draw_detections(image_path, detections, annotated_dir / image_path.name)
        (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(label_lines), encoding="utf-8")
        if idx % 20 == 0 or idx == len(images):
            print(f"processed {idx}/{len(images)}")

    with (output / "detections.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "class_id", "class_name", "conf", "x1", "y1", "x2", "y2"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "weights": str(args.weights),
        "source": str(source),
        "output": str(output),
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "device": args.device,
        "image_count": len(images),
        "total_detections": len(rows),
        "detections_by_class": dict(class_counter),
        "images_with_class": dict(image_hit_counter),
        "mean_conf_by_class": {
            name: sum(vals) / len(vals) for name, vals in sorted(conf_by_class.items())
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
