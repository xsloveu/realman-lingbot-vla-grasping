#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_MODEL = os.environ.get("YOLO_MODEL", "best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO detection on Intel RealSense RGB/depth stream."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--no-depth", action="store_true", help="Use color-only stream. Depth z will be NA.")
    parser.add_argument("--camera-timeout-ms", type=int, default=3000)
    parser.add_argument("--warmup-frames", type=int, default=3)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="YOLO device, for example cpu, 0, cuda:0. Empty uses ultralytics default.")
    parser.add_argument("--classes", default="", help="Comma-separated class ids to keep, for example 0,2.")
    parser.add_argument("--count", type=int, default=0, help="Frames to process. 0 means run until q/Ctrl+C.")
    parser.add_argument("--no-window", action="store_true", help="Do not open OpenCV preview window.")
    parser.add_argument("--save-dir", default="", help="Optional directory to save annotated frames.")
    parser.add_argument("--save-every", type=int, default=30, help="Save one annotated frame every N processed frames.")
    parser.add_argument("--csv", default="", help="Optional CSV file to record detections.")
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--depth-unit", choices=["m", "mm"], default="m")
    return parser.parse_args()


def parse_classes(text: str) -> list[int] | None:
    if not text.strip():
        return None
    return [int(x.strip()) for x in text.split(",") if x.strip()]


class RealSenseStream:
    def __init__(
        self,
        width: int,
        height: int,
        fps: int,
        serial: str | None = None,
        enable_depth: bool = True,
        timeout_ms: int = 3000,
        warmup_frames: int = 3,
    ):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipeline = None
        self.config = None
        self.profile = None
        self.align = None
        self.depth_scale = 0.0
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_depth = enable_depth

        candidates: list[tuple[int, int, int, bool]] = [(width, height, fps, enable_depth)]
        for cand in [
            (640, 480, 30, enable_depth),
            (640, 480, 15, enable_depth),
            (640, 480, 30, False),
            (640, 480, 15, False),
            (424, 240, 15, False),
        ]:
            if cand not in candidates:
                candidates.append(cand)

        errors: list[str] = []
        for cand_width, cand_height, cand_fps, cand_depth in candidates:
            try:
                print(f"[INFO] Trying RealSense stream: {cand_width}x{cand_height}@{cand_fps}, depth={cand_depth}")
                self._start(cand_width, cand_height, cand_fps, serial, cand_depth)
                ok = self._warmup(timeout_ms=timeout_ms, warmup_frames=warmup_frames)
                if not ok:
                    raise RuntimeError(f"no frames during warmup within {timeout_ms} ms")
                self.width = cand_width
                self.height = cand_height
                self.fps = cand_fps
                self.enable_depth = cand_depth
                print(f"[INFO] RealSense stream OK: {cand_width}x{cand_height}@{cand_fps}, depth={cand_depth}")
                return
            except Exception as exc:
                errors.append(f"{cand_width}x{cand_height}@{cand_fps}, depth={cand_depth}: {exc}")
                self.close()
                time.sleep(0.3)

        raise RuntimeError("Could not receive RealSense frames. Tried:\n  " + "\n  ".join(errors))

    def _start(self, width: int, height: int, fps: int, serial: str | None, enable_depth: bool) -> None:
        self.pipeline = self.rs.pipeline()
        self.config = self.rs.config()
        if serial:
            self.config.enable_device(serial)
        self.config.enable_stream(self.rs.stream.color, width, height, self.rs.format.bgr8, fps)
        if enable_depth:
            self.config.enable_stream(self.rs.stream.depth, width, height, self.rs.format.z16, fps)
            self.align = self.rs.align(self.rs.stream.color)
        else:
            self.align = None
        self.profile = self.pipeline.start(self.config)
        if enable_depth:
            depth_sensor = self.profile.get_device().first_depth_sensor()
            self.depth_scale = float(depth_sensor.get_depth_scale())

    def _warmup(self, timeout_ms: int, warmup_frames: int) -> bool:
        got_frame = False
        for idx in range(max(1, warmup_frames)):
            try:
                self.pipeline.wait_for_frames(timeout_ms)
                got_frame = True
            except Exception as exc:
                print(f"[WARN] RealSense warmup failed {idx + 1}/{max(1, warmup_frames)}: {exc}")
                break
        return got_frame

    def read(self, timeout_ms: int = 3000) -> tuple[np.ndarray, np.ndarray]:
        frames = self.pipeline.wait_for_frames(timeout_ms)
        if self.enable_depth and self.align is not None:
            frames = self.align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame() if self.enable_depth else None
        if not color_frame:
            raise RuntimeError("RealSense color frame is not available")
        color_bgr = np.asanyarray(color_frame.get_data())
        if depth_frame:
            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_m = depth_raw.astype(np.float32) * self.depth_scale
        else:
            depth_m = np.zeros(color_bgr.shape[:2], dtype=np.float32)
        return color_bgr, depth_m

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        self.pipeline = None


def median_depth(depth_m: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    h, w = depth_m.shape[:2]
    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = depth_m[y1:y2, x1:x2]
    valid = crop[np.isfinite(crop) & (crop > 0.05)]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


def draw_detections(
    image: np.ndarray,
    detections: list[dict[str, Any]],
    fps_text: str,
) -> np.ndarray:
    out = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        cls_name = det["name"]
        conf = det["conf"]
        depth = det["depth_m"]
        color = (0, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f} z={depth:.3f}m" if depth > 0 else f"{cls_name} {conf:.2f} z=NA"
        cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        cv2.circle(out, (cx, cy), 3, (0, 255, 255), -1)
    cv2.putText(out, fps_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).expanduser()
    if not model_path.exists():
        raise SystemExit(f"YOLO model not found: {model_path}")

    from ultralytics import YOLO

    classes = parse_classes(args.classes)
    save_dir = Path(args.save_dir).expanduser() if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    csv_file = None
    csv_writer = None
    if args.csv:
        csv_path = Path(args.csv).expanduser()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=["frame", "time", "class_id", "name", "conf", "x1", "y1", "x2", "y2", "cx", "cy", "depth_m"],
        )
        csv_writer.writeheader()

    model = YOLO(str(model_path))
    stream = RealSenseStream(
        args.width,
        args.height,
        args.fps,
        args.serial,
        enable_depth=not args.no_depth,
        timeout_ms=args.camera_timeout_ms,
        warmup_frames=args.warmup_frames,
    )
    print(f"[INFO] model: {model_path}")
    print(f"[INFO] RealSense: {stream.width}x{stream.height}@{stream.fps}, depth={stream.enable_depth}, depth_scale={stream.depth_scale}")
    print("[INFO] Press q in preview window to quit." if not args.no_window else "[INFO] Running without preview window.")

    frame_idx = 0
    t0 = time.monotonic()
    last_print = t0
    try:
        while args.count <= 0 or frame_idx < args.count:
            color_bgr, depth_m = stream.read(timeout_ms=args.camera_timeout_ms)
            result = model.predict(
                source=color_bgr,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device or None,
                classes=classes,
                verbose=False,
            )[0]

            names = result.names
            detections: list[dict[str, Any]] = []
            if result.boxes is not None:
                boxes = result.boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for box, conf, cls_id in zip(xyxy, confs, clss):
                    x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    depth = median_depth(depth_m, cx - 5, cy - 5, cx + 6, cy + 6)
                    name = str(names.get(int(cls_id), cls_id)) if isinstance(names, dict) else str(cls_id)
                    det = {
                        "xyxy": (x1, y1, x2, y2),
                        "class_id": int(cls_id),
                        "name": name,
                        "conf": float(conf),
                        "cx": cx,
                        "cy": cy,
                        "depth_m": depth,
                    }
                    detections.append(det)
                    if csv_writer is not None:
                        csv_writer.writerow(
                            {
                                "frame": frame_idx,
                                "time": time.time(),
                                "class_id": det["class_id"],
                                "name": det["name"],
                                "conf": det["conf"],
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                                "cx": cx,
                                "cy": cy,
                                "depth_m": depth,
                            }
                        )

            now = time.monotonic()
            fps = (frame_idx + 1) / max(now - t0, 1e-6)
            annotated = draw_detections(color_bgr, detections, f"FPS {fps:.1f} det {len(detections)}")

            if args.print_every > 0 and (frame_idx % args.print_every == 0 or detections):
                brief = ", ".join(f"{d['name']}:{d['conf']:.2f}@{d['depth_m']:.3f}m" for d in detections) or "none"
                print(f"frame={frame_idx:05d} fps={fps:.1f} detections={brief}", flush=True)
                last_print = now

            if save_dir and args.save_every > 0 and frame_idx % args.save_every == 0:
                cv2.imwrite(str(save_dir / f"frame_{frame_idx:06d}.jpg"), annotated)

            if not args.no_window:
                cv2.imshow("RealSense YOLO detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        stream.close()
        if csv_file is not None:
            csv_file.close()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
