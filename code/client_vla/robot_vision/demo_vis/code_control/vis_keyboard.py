from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs

import keyboard_arm_gripper_control as base


DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
DEFAULT_COLOR_FPS = 30
DEFAULT_DEPTH_FPS = 6
DEFAULT_FRAME_TIMEOUT_MS = 5000


def rs_info(device: rs.device, key: rs.camera_info) -> str:
    try:
        return device.get_info(key)
    except RuntimeError:
        return "unknown"


class RealSenseViewer:
    def __init__(self, args: argparse.Namespace, stop_event: threading.Event):
        self.args = args
        self.stop_event = stop_event
        self.pipeline: rs.pipeline | None = None
        self.align: rs.align | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.args.no_camera:
            return
        if self.args.camera_window and not os.environ.get("DISPLAY"):
            print("Warning: DISPLAY is not set; camera window may not open.", file=sys.stderr)

        context = rs.context()
        devices = list(context.query_devices())
        if not devices:
            raise RuntimeError("No RealSense camera found by librealsense.")

        print(f"RealSense devices found: {len(devices)}")
        for index, device in enumerate(devices):
            print(
                f"  [{index}] {rs_info(device, rs.camera_info.name)}, "
                f"serial={rs_info(device, rs.camera_info.serial_number)}, "
                f"usb={rs_info(device, rs.camera_info.usb_type_descriptor)}"
            )

        self.pipeline = rs.pipeline(context)
        config = rs.config()
        if self.args.camera_serial:
            config.enable_device(self.args.camera_serial)
        config.enable_stream(
            rs.stream.color,
            self.args.camera_width,
            self.args.camera_height,
            rs.format.bgr8,
            self.args.color_fps,
        )
        if self.args.camera_view in ("depth", "both"):
            config.enable_stream(
                rs.stream.depth,
                self.args.camera_width,
                self.args.camera_height,
                rs.format.z16,
                self.args.depth_fps,
            )

        profile = self.pipeline.start(config)
        device = profile.get_device()
        print(
            "Started RealSense: "
            f"{rs_info(device, rs.camera_info.name)}, "
            f"serial={rs_info(device, rs.camera_info.serial_number)}"
        )
        for stream_profile in profile.get_streams():
            try:
                video = stream_profile.as_video_stream_profile()
                print(
                    f"  active {stream_profile.stream_name()} "
                    f"{video.width()}x{video.height()} {stream_profile.format()} {video.fps()}fps"
                )
            except RuntimeError:
                print(f"  active {stream_profile.stream_name()} {stream_profile.format()}")

        if self.args.camera_view in ("depth", "both"):
            self.align = rs.align(rs.stream.color)

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        assert self.pipeline is not None
        window_name = "RealSense keyboard view"
        if self.args.camera_window:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while not self.stop_event.is_set():
                try:
                    frames = self.pipeline.wait_for_frames(self.args.frame_timeout_ms)
                except RuntimeError as exc:
                    print(f"Waiting for RealSense frames: {exc}", file=sys.stderr)
                    continue

                if self.align is not None:
                    frames = self.align.process(frames)

                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue

                color_image = np.asanyarray(color_frame.get_data())
                display_image = color_image

                if self.args.camera_view in ("depth", "both"):
                    depth_frame = frames.get_depth_frame()
                    if depth_frame:
                        depth_image = np.asanyarray(depth_frame.get_data())
                        depth_color = cv2.applyColorMap(
                            cv2.convertScaleAbs(depth_image, alpha=self.args.depth_alpha),
                            cv2.COLORMAP_JET,
                        )
                        if self.args.camera_view == "depth":
                            display_image = depth_color
                        else:
                            display_image = np.hstack((color_image, depth_color))

                if self.args.camera_window:
                    cv2.imshow(window_name, display_image)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        self.stop_event.set()
                        break
        finally:
            if self.args.camera_window:
                cv2.destroyWindow(window_name)

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None


def build_parser() -> argparse.ArgumentParser:
    parser = base.build_parser()
    parser.description = "Keyboard teleop for RealMan arm + gripper with RealSense camera preview."
    parser.add_argument("--camera-serial", default="", help="RealSense serial number to open.")
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--color-fps", type=int, default=DEFAULT_COLOR_FPS)
    parser.add_argument("--depth-fps", type=int, default=DEFAULT_DEPTH_FPS)
    parser.add_argument("--frame-timeout-ms", type=int, default=DEFAULT_FRAME_TIMEOUT_MS)
    parser.add_argument("--camera-view", choices=("color", "depth", "both"), default="color")
    parser.add_argument("--depth-alpha", type=float, default=0.03, help="Depth color-map scale.")
    parser.add_argument("--no-camera", action="store_true", help="Run keyboard control without opening RealSense.")
    parser.add_argument("--no-camera-window", dest="camera_window", action="store_false", default=True)
    return parser


def handle_key(key: str, controller: base.RobotKeyboardController, args: argparse.Namespace) -> bool:
    if key == "q":
        return False
    if key in ("h", "?"):
        base.print_help()
        print("Camera window: q or Esc closes the whole program.")
        return True
    if key == "p":
        controller.print_state()
        return True
    if key == "t":
        controller.gripper_state()
        return True
    if key == "w":
        controller.move_relative(args.step, 0.0, 0.0, 0.0, 0.0, 0.0)
        return True
    if key == "s":
        controller.move_relative(-args.step, 0.0, 0.0, 0.0, 0.0, 0.0)
        return True
    if key == "a":
        controller.move_relative(0.0, args.step, 0.0, 0.0, 0.0, 0.0)
        return True
    if key == "d":
        controller.move_relative(0.0, -args.step, 0.0, 0.0, 0.0, 0.0)
        return True
    if key == "r":
        controller.move_relative(0.0, 0.0, args.step, 0.0, 0.0, 0.0)
        return True
    if key == "f":
        controller.move_relative(0.0, 0.0, -args.step, 0.0, 0.0, 0.0)
        return True
    if key == "i":
        controller.move_relative(0.0, 0.0, 0.0, args.rot_step, 0.0, 0.0)
        return True
    if key == "k":
        controller.move_relative(0.0, 0.0, 0.0, -args.rot_step, 0.0, 0.0)
        return True
    if key == "j":
        controller.move_relative(0.0, 0.0, 0.0, 0.0, args.rot_step, 0.0)
        return True
    if key == "l":
        controller.move_relative(0.0, 0.0, 0.0, 0.0, -args.rot_step, 0.0)
        return True
    if key == "u":
        controller.move_relative(0.0, 0.0, 0.0, 0.0, 0.0, args.rot_step)
        return True
    if key == "o":
        controller.move_relative(0.0, 0.0, 0.0, 0.0, 0.0, -args.rot_step)
        return True
    if key == "[":
        controller.set_gripper_position(controller.gripper_position - args.gripper_step)
        return True
    if key == "]":
        controller.set_gripper_position(controller.gripper_position + args.gripper_step)
        return True
    if key == "g":
        controller.close_gripper()
        return True
    if key == "v":
        controller.open_gripper()
        return True
    if key in ("x", " "):
        controller.stop_arm()
        return True
    return True


def main() -> None:
    args = build_parser().parse_args()
    if args.gripper_timeout_ms is not None:
        args.gripper_timeout_s = max(1, math.ceil(args.gripper_timeout_ms / 1000))
    args.rot_step = math.radians(args.rot_step_deg)
    if args.test_gripper:
        args.skip_motion_init = True
        args.skip_pose_refresh = True
        if args.test_gripper == "cycle":
            args.gripper_block = True

    stop_event = threading.Event()
    viewer = RealSenseViewer(args, stop_event)
    controller: base.RobotKeyboardController | None = None

    def handle_sigint(signum: int, frame: Any) -> None:
        print("\n[Ctrl+C detected] Exiting ...")
        stop_event.set()

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        viewer.start()
        controller = base.RobotKeyboardController(args)

        if args.test_gripper:
            assert controller is not None
            if args.test_gripper in ("state", "plus-state"):
                controller.gripper_state()
            elif args.test_gripper == "open":
                controller.open_gripper()
                time.sleep(0.3)
                controller.gripper_state()
            elif args.test_gripper == "close":
                controller.close_gripper()
                time.sleep(0.3)
                controller.gripper_state()
            elif args.test_gripper == "cycle":
                if controller.open_gripper():
                    time.sleep(1.0)
                    controller.close_gripper()
                controller.gripper_state()
            return

        base.print_help()
        assert controller is not None
        print("Camera window: q or Esc closes the whole program.")
        print(f"Ready. Press keys in the terminal. Cached pose: {base.fmt_pose(controller.pose)}")

        with base.raw_terminal():
            while not stop_event.is_set():
                try:
                    key = base.read_key(0.1)
                except KeyboardInterrupt:
                    print("\n[KeyboardInterrupt] Exit")
                    stop_event.set()
                    break
                if key is None:
                    continue
                key = base.coalesce_pending_keys(key)
                if not handle_key(key, controller, args):
                    stop_event.set()
                    break
    finally:
        print("\nExiting: stopping camera and arm")
        viewer.stop()
        if controller is not None:
            controller.stop_arm()
            controller.disconnect()


if __name__ == "__main__":
    main()
