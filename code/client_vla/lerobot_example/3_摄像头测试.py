#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.Params import REALSENSE_FPS, REALSENSE_HEIGHT, REALSENSE_SERIAL, REALSENSE_WIDTH
from scripts.realman_realsense_utils import open_realsense_with_fallback, summarize_array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RealSense RGB preview and sample capture.")
    parser.add_argument("--serial", default=REALSENSE_SERIAL or None)
    parser.add_argument("--width", type=int, default=REALSENSE_WIDTH)
    parser.add_argument("--height", type=int, default=REALSENSE_HEIGHT)
    parser.add_argument("--fps", type=int, default=REALSENSE_FPS)
    parser.add_argument("--depth", action="store_true", help="Also enable depth. Default is RGB only for stability.")
    parser.add_argument("--timeout-ms", type=int, default=10000)
    parser.add_argument("--seconds", type=float, default=0.0, help="Auto-exit after N seconds. 0 means wait for q.")
    parser.add_argument("--save-dir", default="outputs/realsense_test")
    return parser.parse_args()


def colorize_depth(depth: np.ndarray | None, width: int, height: int) -> np.ndarray:
    if depth is None:
        return np.zeros((height, width, 3), dtype=np.uint8)
    depth_8u = cv2.convertScaleAbs(depth, alpha=0.03)
    return cv2.applyColorMap(depth_8u, cv2.COLORMAP_JET)


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    camera, active_profile = open_realsense_with_fallback(
        width=args.width,
        height=args.height,
        fps=args.fps,
        serial=args.serial,
        enable_depth=args.depth,
        timeout_ms=args.timeout_ms,
    )
    active_width, active_height, active_fps = active_profile
    print("RealSense stream started. Press 's' to save a frame, 'q' to quit.")
    print("This script uses pyrealsense2, not OpenCV /dev/video* nodes.")
    print(f"Active stream: {active_width}x{active_height}@{active_fps}, depth={args.depth}")

    start = time.monotonic()
    saved = 0
    try:
        while True:
            color_bgr, depth = camera.read(timeout_ms=args.timeout_ms)
            depth_view = colorize_depth(depth, active_width, active_height)
            view = np.hstack([color_bgr, depth_view])
            cv2.putText(view, "RGB", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(
                view,
                "Depth" if depth is not None else "Depth disabled",
                (active_width + 12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("RealSense D435i test (s=save, q=quit)", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                color_path = save_dir / f"color_{stamp}_{saved:03d}.png"
                cv2.imwrite(str(color_path), color_bgr)
                if depth is not None:
                    depth_path = save_dir / f"depth_{stamp}_{saved:03d}.png"
                    cv2.imwrite(str(depth_path), depth)
                print(f"Saved frame #{saved}: color {summarize_array(color_bgr)}")
                saved += 1
            if key == ord("q"):
                break
            if args.seconds > 0 and time.monotonic() - start >= args.seconds:
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
