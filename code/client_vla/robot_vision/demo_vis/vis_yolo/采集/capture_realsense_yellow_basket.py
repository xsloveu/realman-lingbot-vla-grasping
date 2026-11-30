#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np


DEFAULT_SAVE_DIR = os.environ.get("YOLO_CAPTURE_DIR", "outputs/yolo_capture")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture RealSense RGB images for YOLO dataset.")
    parser.add_argument("--save-dir", default=DEFAULT_SAVE_DIR)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--camera-timeout-ms", type=int, default=3000)
    parser.add_argument("--warmup-frames", type=int, default=3)
    parser.add_argument("--read-retries", type=int, default=3, help="Restart RealSense after this many consecutive read failures.")
    parser.add_argument("--restart-sleep", type=float, default=1.0, help="Seconds to wait after restarting RealSense.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-index", type=int, default=200, help="Last image index to save, inclusive. Default saves 0.jpg through 200.jpg.")
    parser.add_argument("--ext", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--no-depth", action="store_true", help="Use color-only stream. Usually enough for YOLO image collection.")
    parser.add_argument("--mirror", action="store_true", help="Mirror preview and saved images horizontally.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing numbered images.")
    return parser.parse_args()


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
    ) -> None:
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
        for candidate in [
            (640, 480, 30, enable_depth),
            (640, 480, 15, enable_depth),
            (640, 480, 30, False),
            (640, 480, 15, False),
            (424, 240, 15, False),
        ]:
            if candidate not in candidates:
                candidates.append(candidate)

        errors: list[str] = []
        for cand_width, cand_height, cand_fps, cand_depth in candidates:
            try:
                print(f"[INFO] Trying RealSense stream: {cand_width}x{cand_height}@{cand_fps}, depth={cand_depth}")
                self._start(cand_width, cand_height, cand_fps, serial, cand_depth)
                self._warmup(timeout_ms, warmup_frames)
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

    def _warmup(self, timeout_ms: int, warmup_frames: int) -> None:
        for idx in range(max(1, warmup_frames)):
            self.pipeline.wait_for_frames(timeout_ms)

    def read(self, timeout_ms: int) -> tuple[np.ndarray, np.ndarray | None]:
        frames = self.pipeline.wait_for_frames(timeout_ms)
        if self.enable_depth and self.align is not None:
            frames = self.align.process(frames)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("RealSense color frame is not available")
        color_bgr = np.asanyarray(color_frame.get_data())
        depth_m = None
        if self.enable_depth:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                depth_raw = np.asanyarray(depth_frame.get_data())
                depth_m = depth_raw.astype(np.float32) * self.depth_scale
        return color_bgr, depth_m

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        self.pipeline = None


def first_available_index(save_dir: Path, start_index: int, max_index: int, ext: str, overwrite: bool) -> int:
    if overwrite:
        return start_index
    for idx in range(start_index, max_index + 1):
        if not (save_dir / f"{idx}.{ext}").exists():
            return idx
    return max_index + 1


def put_status(frame: np.ndarray, text: str, line: int = 0, color: tuple[int, int, int] = (0, 255, 255)) -> None:
    cv2.putText(
        frame,
        text,
        (12, 28 + 28 * line),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    if args.start_index < 0:
        raise SystemExit("--start-index must be non-negative")
    if args.max_index < args.start_index:
        raise SystemExit("--max-index must be >= --start-index")
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("--jpeg-quality must be in [1, 100]")
    if args.read_retries <= 0:
        raise SystemExit("--read-retries must be positive")
    if args.restart_sleep < 0:
        raise SystemExit("--restart-sleep must be non-negative")

    save_dir = Path(args.save_dir).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)
    next_idx = first_available_index(save_dir, args.start_index, args.max_index, args.ext, args.overwrite)

    print(f"[INFO] Save dir: {save_dir}")
    print(f"[INFO] Press 's' to save, 'q' or ESC to quit.")
    print(f"[INFO] Image index range: {args.start_index}..{args.max_index} ({args.max_index - args.start_index + 1} files if full).")
    if next_idx > args.max_index:
        print("[WARN] All requested filenames already exist. Use --overwrite or choose another --start-index/--max-index.")

    def open_stream() -> RealSenseStream:
        return RealSenseStream(
            args.width,
            args.height,
            args.fps,
            serial=args.serial,
            enable_depth=not args.no_depth,
            timeout_ms=args.camera_timeout_ms,
            warmup_frames=args.warmup_frames,
        )

    stream = open_stream()

    saved_count = 0
    last_save_msg = ""
    last_save_t = 0.0
    consecutive_read_failures = 0
    window_name = "RealSense YOLO capture - yellow basket"

    try:
        while True:
            try:
                frame, depth_m = stream.read(args.camera_timeout_ms)
                consecutive_read_failures = 0
            except Exception as exc:
                consecutive_read_failures += 1
                print(f"[WARN] RealSense read failed {consecutive_read_failures}/{args.read_retries}: {exc}")
                if consecutive_read_failures >= args.read_retries:
                    print("[WARN] Restarting RealSense pipeline ...")
                    try:
                        stream.close()
                    except Exception:
                        pass
                    time.sleep(args.restart_sleep)
                    try:
                        stream = open_stream()
                        consecutive_read_failures = 0
                        print("[INFO] RealSense restarted.")
                    except Exception as restart_exc:
                        print(f"[WARN] RealSense restart failed: {restart_exc}")
                        time.sleep(args.restart_sleep)
                else:
                    time.sleep(0.1)
                continue

            if args.mirror:
                frame = cv2.flip(frame, 1)
                if depth_m is not None:
                    depth_m = cv2.flip(depth_m, 1)

            preview = frame.copy()
            remaining = max(0, args.max_index - next_idx + 1)
            put_status(preview, f"s: save  q/ESC: quit  next: {next_idx}.{args.ext}  left: {remaining}", 0)
            put_status(preview, f"saved this run: {saved_count}  stream: {stream.width}x{stream.height}@{stream.fps} depth={stream.enable_depth}", 1)
            if depth_m is not None:
                h, w = depth_m.shape[:2]
                center_depth = float(depth_m[h // 2, w // 2])
                put_status(preview, f"center depth: {center_depth:.3f} m", 2)
            if last_save_msg and time.monotonic() - last_save_t < 1.2:
                put_status(preview, last_save_msg, 3, (0, 255, 0))

            cv2.imshow(window_name, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                if next_idx > args.max_index:
                    last_save_msg = "Reached max index. No more images saved."
                    last_save_t = time.monotonic()
                    print(f"[WARN] {last_save_msg}")
                    continue

                out_path = save_dir / f"{next_idx}.{args.ext}"
                params: list[int] = []
                if args.ext == "jpg":
                    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)]
                ok = cv2.imwrite(str(out_path), frame, params)
                if not ok:
                    print(f"[ERROR] Failed to save: {out_path}")
                    continue
                saved_count += 1
                last_save_msg = f"Saved {out_path.name}"
                last_save_t = time.monotonic()
                print(f"[SAVE] {out_path}")
                next_idx = first_available_index(save_dir, next_idx + 1, args.max_index, args.ext, args.overwrite)

    finally:
        stream.close()
        cv2.destroyAllWindows()
        print(f"[INFO] Done. Saved {saved_count} images in this run.")


if __name__ == "__main__":
    main()
