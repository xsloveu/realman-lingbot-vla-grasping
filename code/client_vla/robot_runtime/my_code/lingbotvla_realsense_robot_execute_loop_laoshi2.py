from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from lingbotvla_realsense_robot_dryrun import (
    PolicyClient,
    RealManStateReader,
    RealSenseColorCamera,
    build_observation,
    build_state_vector,
    parse_image_keys,
    summarize_value,
)

CLIENT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_LOG_DIR = os.environ.get("LINGBOT_RUN_LOG_DIR", str(CLIENT_ROOT / "runs"))
DEFAULT_V2_PACKAGE_DIR = CLIENT_ROOT / "vision_v2"


def extract_action(result: Any) -> np.ndarray:
    if isinstance(result, dict):
        if "action" not in result:
            raise RuntimeError(f"Policy result has no 'action' key: {summarize_value(result)}")
        result = result["action"]

    action = np.asarray(result, dtype=np.float32)
    if action.ndim == 1:
        action = action[None, :]
    if action.ndim != 2 or action.shape[1] < 6 or action.shape[0] == 0:
        raise RuntimeError(f"Invalid action shape: {action.shape}")
    if not np.all(np.isfinite(action)):
        raise RuntimeError("Policy returned non-finite action values; refusing to dispatch")
    return action



def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def read_gripper_command_file(path: str, default: float = 0.0) -> float:
    try:
        return float(Path(path).read_text().strip().split()[0])
    except Exception:
        return float(default)


def read_initial_gripper_state(path: str, low: float, high: float) -> float | None:
    """Return the last commanded gripper position from the command file, or None when it is
    missing, unreadable, non-finite or outside [low, high]. None means the jaw state is unknown."""
    try:
        value = float(Path(path).read_text().strip().split()[0])
    except Exception:
        return None
    if not np.isfinite(value) or value < low or value > high:
        return None
    return value


def write_gripper_command_file(path: str, value: float) -> None:
    try:
        Path(path).write_text(f"{int(round(value))}\n")
    except Exception as exc:
        raise RuntimeError(f"gripper command file write failed ({path}); stopping so the policy state cannot drift: {exc}") from exc


class TeeStream:
    def __init__(self, primary: Any, log_file: Any) -> None:
        self.primary = primary
        self.log_file = log_file

    def write(self, data: str) -> int:
        written = self.primary.write(data)
        self.log_file.write(data)
        return written

    def flush(self) -> None:
        self.primary.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.primary, "isatty", lambda: False)())

    @property
    def encoding(self) -> str | None:
        return getattr(self.primary, "encoding", None)


class RunVideoRecorder:
    def __init__(self, output_dir: str, fps: float, save_mode: str) -> None:
        self.output_dir = Path(output_dir).expanduser()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir = self.output_dir
        self.save_mode = save_mode
        self.fps = float(fps) if np.isfinite(fps) and fps > 0 else 15.0
        self._writer = None
        self._cv2 = None
        self._frame_size = None
        self._frame_count = 0
        self._log_file = None
        self._old_stdout = None
        self._old_stderr = None
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.tmp_path = self.temp_dir / f"run_{stamp}.tmp.mp4"
        self.tmp_log_path = self.temp_dir / f"run_{stamp}.tmp.log"
        self.final_path = self.output_dir / f"run_{stamp}.mp4"
        self.final_log_path = self.output_dir / f"run_{stamp}.log"

    def start_log_capture(self) -> None:
        if self._log_file is not None:
            return
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr
        self._log_file = self.tmp_log_path.open("w", encoding="utf-8", buffering=1)
        sys.stdout = TeeStream(self._old_stdout, self._log_file)
        sys.stderr = TeeStream(self._old_stderr, self._log_file)
        print(f"[log] recording this run log to temporary file: {self.tmp_log_path}")

    def stop_log_capture(self) -> None:
        if self._log_file is None:
            return
        sys.stdout = self._old_stdout
        sys.stderr = self._old_stderr
        self._log_file.flush()
        self._log_file.close()
        self._log_file = None

    def add_frame(self, image: Any) -> None:
        try:
            import cv2

            frame = np.asarray(image)
            if frame.ndim != 3 or frame.shape[2] < 3:
                print(f"[WARN] run video skipped invalid frame shape: {frame.shape}")
                return
            frame = frame[:, :, :3].copy()
            height, width = frame.shape[:2]
            if self._writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._writer = cv2.VideoWriter(str(self.tmp_path), fourcc, self.fps, (width, height))
                if not self._writer.isOpened():
                    self._writer.release()
                    self._writer = None
                    print(f"[WARN] run video writer failed to open: {self.tmp_path}")
                    return
                self._cv2 = cv2
                self._frame_size = (width, height)
                print(f"[video] recording model input frames to temporary file: {self.tmp_path}")
            elif self._frame_size != (width, height):
                frame = self._cv2.resize(frame, self._frame_size)
            bgr = self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR)
            self._writer.write(bgr)
            self._frame_count += 1
        except Exception as exc:
            print(f"[WARN] run video write failed: {exc}")

    def finalize(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._frame_count <= 0:
            try:
                self.tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            return
        keep = self.save_mode == "save"
        if self.save_mode == "ask":
            try:
                answer = input(
                    f"Save this run video and log ({self._frame_count} frames) to {self.output_dir}? [Y/n] "
                ).strip().lower()
                keep = answer in ("", "y", "yes", "1", "s", "save")
            except EOFError:
                keep = True
        self.stop_log_capture()
        if keep:
            shutil.move(str(self.tmp_path), str(self.final_path))
            if self.tmp_log_path.exists():
                shutil.move(str(self.tmp_log_path), str(self.final_log_path))
            print(f"[video] saved: {self.final_path}")
            print(f"[log] saved: {self.final_log_path}")
        else:
            try:
                self.tmp_path.unlink(missing_ok=True)
                self.tmp_log_path.unlink(missing_ok=True)
            except Exception:
                pass
            print("[video] discarded this run video and log")


class ChangingtekModbusGripper:
    def __init__(
        self,
        arm: Any,
        rm_port: int,
        slave_id: int,
        baudrate: int,
        timeout_100ms: int,
        speed: int,
        force: int,
        accel: int,
        decel: int,
    ) -> None:
        self.arm = arm
        self.rm_port = int(rm_port)
        self.slave_id = int(slave_id)
        self.speed = int(speed)
        self.force = int(force)
        self.accel = int(accel)
        self.decel = int(decel)
        self._modbus_enabled = False
        ret = self.arm.rm_set_modbus_mode(self.rm_port, int(baudrate), int(timeout_100ms))
        print(f"Changingtek tool modbus mode ret={ret}, port={self.rm_port}, baudrate={baudrate}")
        if ret != 0:
            raise RuntimeError(f"rm_set_modbus_mode failed with ret={ret}")
        self._modbus_enabled = True

    def _write_register(self, address: int, value: int) -> int:
        from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

        params = rm_peripheral_read_write_params_t(self.rm_port, int(address), self.slave_id, 1)
        return self.arm.rm_write_single_register(params, int(value) & 0xFFFF)

    def set_position(self, target: int) -> int:
        target = int(target)
        hi = (target >> 16) & 0xFFFF
        lo = target & 0xFFFF
        writes = [
            (0x0102, hi),
            (0x0103, lo),
            (0x0104, self.speed),
            (0x0105, self.force),
            (0x0106, self.accel),
            (0x0107, self.decel),
            (0x0108, 1),
        ]
        for address, value in writes:
            ret = self._write_register(address, value)
            if ret != 0:
                print(f"    changingtek write failed address=0x{address:04X}, value={value}, ret={ret}")
                return ret
        return 0

    def close(self) -> None:
        if self._modbus_enabled:
            try:
                self.arm.rm_close_modbus_mode(self.rm_port)
            except Exception:
                pass
            self._modbus_enabled = False


def read_gripper_state(robot: RealManStateReader, args: argparse.Namespace, last_value: float) -> float | None:
    if args.state_dim <= 6:
        return None
    if args.gripper_state_source == "command_file":
        return read_gripper_command_file(args.gripper_command_file, last_value)
    return robot.read_gripper_position()




def collect_observation(
    camera: RealSenseColorCamera,
    robot: RealManStateReader,
    args: argparse.Namespace,
    image_keys: tuple[str, ...],
    enhancer: Any,
    last_gripper_pos: float,
) -> tuple[dict[str, Any], np.ndarray, Any, float]:
    image = camera.read_rgb()
    pose, joints, _raw_state = robot.read()
    gripper_pos = read_gripper_state(robot, args, last_gripper_pos)
    if gripper_pos is not None:
        last_gripper_pos = float(gripper_pos)
    joints_now = np.asarray(joints, dtype=np.float32)[:6]
    if joints_now.shape[0] < 6:
        raise RuntimeError(f"Invalid current joints: {joints}")

    state = build_state_vector(pose, joints, args.state_source, args.state_dim, gripper_pos)
    observation = build_observation(image, state, args.task, image_keys)
    if enhancer is not None:
        observation = enhancer.enhance_observation(observation)
    debug_image = observation.get(image_keys[0], image) if image_keys else image
    return observation, state, debug_image, last_gripper_pos

def lift_tcp_before_gripper_close(robot: RealManStateReader, args: argparse.Namespace, should_log: bool) -> bool:
    try:
        pose, _joints, _raw_state = robot.read()
        lifted_pose = [float(v) for v in pose[:6]]
        if len(lifted_pose) < 6:
            print("    safe lift skipped: invalid current pose")
            return False
        current_z = lifted_pose[2]
        target_z = min(current_z + args.gripper_safe_lift_dz, args.gripper_safe_lift_max_z)
        if target_z <= current_z + 1e-4:
            if should_log:
                print(f"    safe lift skipped: z={current_z:.4f}, max_z={args.gripper_safe_lift_max_z:.4f}")
            return False
        lifted_pose[2] = target_z
        ret = robot.arm.rm_movel(lifted_pose, args.gripper_safe_lift_velocity, 0, 0, 1)
        print(
            f"    safe lift before gripper close: z {current_z:.4f} -> {target_z:.4f}, "
            f"ret={ret}"
        )
        if ret != 0:
            raise RuntimeError(f"safe lift before gripper close failed with ret={ret}")
        time.sleep(args.gripper_safe_lift_settle)
        return True
    except Exception:
        raise

def maybe_write_vision_debug(
    step: int,
    image: Any,
    state: np.ndarray,
    action: np.ndarray,
    args: argparse.Namespace,
) -> None:
    should_save = bool(args.debug_vision_dir) and args.debug_save_every > 0 and step % args.debug_save_every == 0
    should_show = bool(args.show_camera)
    if not should_save and not should_show:
        return

    frame = np.asarray(image)
    if frame.ndim != 3 or frame.shape[2] < 3:
        print(f"[WARN] debug image has invalid shape: {frame.shape}")
        return
    frame = frame[:, :, :3].copy()

    try:
        import cv2

        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        overlay = bgr.copy()
        first = action[0].tolist() if action.size else []
        lines = [
            f"inference={step + 1}",
            f"state_dim={state.shape[0]} action_shape={tuple(action.shape)}",
            "action0[:6]=" + ",".join(f"{float(v):.2f}" for v in first[:6]),
        ]
        if len(first) >= 7:
            lines.append(f"action0 gripper={float(first[6]):.1f}")
        for i, text in enumerate(lines):
            cv2.putText(
                overlay,
                text,
                (12, 28 + i * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if should_save:
            out_dir = Path(args.debug_vision_dir).expanduser()
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = f"infer_{step + 1:04d}"
            cv2.imwrite(str(out_dir / f"{stem}.jpg"), overlay)
            np.save(out_dir / f"{stem}_action.npy", action)
            meta = {
                "step": step + 1,
                "state": state.astype(float).tolist(),
                "action_shape": list(action.shape),
                "action_first": action[0].astype(float).tolist() if action.shape[0] else [],
            }
            (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
            print(f"[debug] saved vision/action: {out_dir / (stem + '.jpg')}")

        if should_show:
            cv2.imshow("LingBot-VLA input image", overlay)
            cv2.waitKey(1)
    except Exception as exc:
        print(f"[WARN] vision debug output failed: {exc}")

def configure_camera_color(camera: RealSenseColorCamera, args: argparse.Namespace) -> None:
    """Ask the RealSense color sensor for auto white balance / auto exposure and let it settle.

    The training episodes were recorded through the same pipeline start with no options set, i.e.
    librealsense defaults (auto). A sensor left in a fixed or drifted manual state can give an image
    tinted differently from the training footage; re-enabling the automatic controls is one attempt
    to reduce that mismatch, not a guarantee of equal colour. Failures here are reported, never fatal.
    The log line reports only what was actually applied and how many frames were really discarded.
    """
    if not args.camera_auto_color:
        print("camera auto color: off (sensor settings left as is)")
        return
    rs = camera.rs
    applied: list[str] = []
    skipped: list[str] = []
    try:
        device = camera.pipeline.get_active_profile().get_device()
        color_sensor = None
        for sensor in device.query_sensors():
            if sensor.get_info(rs.camera_info.name).lower().find("rgb") >= 0:
                color_sensor = sensor
                break
        if color_sensor is None:
            color_sensor = device.first_color_sensor()
        for label, option, value in (
            ("auto_white_balance", rs.option.enable_auto_white_balance, 1.0),
            ("auto_exposure", rs.option.enable_auto_exposure, 1.0),
            # 0 keeps the stream at the configured fps instead of letting AE stretch exposure time
            ("auto_exposure_priority=0", rs.option.auto_exposure_priority, 0.0),
        ):
            if color_sensor.supports(option):
                color_sensor.set_option(option, value)
                applied.append(label)
            else:
                skipped.append(label)
    except Exception as exc:
        print(f"camera auto color: could not set sensor options ({exc}); continuing with current settings")
        return
    requested = max(0, int(args.camera_warmup_frames))
    discarded = 0
    for _ in range(requested):
        try:
            camera.pipeline.wait_for_frames(5000)
            discarded += 1
        except Exception as exc:
            print(f"camera auto color: warm-up stopped early after {discarded}/{requested} frames ({exc})")
            break
    try:
        wb = color_sensor.get_option(rs.option.white_balance) if color_sensor.supports(rs.option.white_balance) else float("nan")
        exp = color_sensor.get_option(rs.option.exposure) if color_sensor.supports(rs.option.exposure) else float("nan")
        readback = f"now white_balance={wb:.0f} exposure={exp:.0f}"
    except Exception as exc:
        readback = f"readback failed: {exc}"
    skipped_text = f"; unsupported, left unchanged: {', '.join(skipped)}" if skipped else ""
    print(f"camera auto color: applied {', '.join(applied) or 'nothing'}{skipped_text}; {discarded}/{requested} warm-up frames discarded; {readback}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute several low-speed LingBot-VLA single-step actions on RM65.")
    parser.add_argument("--host", default=os.environ.get("LINGBOT_POLICY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=8006)
    parser.add_argument("--robo-name", default="my_robot")
    parser.add_argument("--task", default="pick up the red block")
    parser.add_argument("--count", type=int, default=5, help="Number of loop steps. Use 0 to run until Ctrl+C.")
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--state-source", choices=["pose", "joint_deg", "joint_rad"], default="joint_deg")
    parser.add_argument("--state-dim", type=int, default=6)
    parser.add_argument("--image-keys", default="observation.images.front")
    parser.add_argument("--enable-v2-image-enhancer", action="store_true", help="Apply client-side V2 YOLO attention enhancement before VLA inference.")
    parser.add_argument("--v2-package-dir", default=str(DEFAULT_V2_PACKAGE_DIR))
    parser.add_argument("--v2-config", default=None, help="Default: <v2-package-dir>/config_v2_client.yaml")
    parser.add_argument("--v2-image-keys", default=None, help="Comma-separated image keys to enhance. Default: --image-keys.")
    parser.add_argument("--debug-vision-dir", default="", help="Save model input image overlays and action chunks to this directory.")
    parser.add_argument("--debug-save-every", type=int, default=1, help="Save one debug sample every N inferences when --debug-vision-dir is set.")
    parser.add_argument("--show-camera", action="store_true", help="Show a live OpenCV preview of the model input image if WSL GUI is available.")
    parser.add_argument("--record-run-video", action="store_true", help="Record the exact model-input frames for this run, then ask whether to keep the video at exit.")
    parser.add_argument(
        "--run-video-dir",
        default=DEFAULT_RUN_LOG_DIR,
        help="Directory for per-run mp4 and log files. Used as-is; no date subdirectory is created.",
    )
    parser.add_argument("--run-video-fps", type=float, default=0.0, help="FPS written into the run video. Default 0 means infer from --interval.")
    parser.add_argument("--video-save-mode", choices=["ask", "save", "discard"], default="ask", help="What to do with the run video at exit.")
    parser.add_argument("--ip", default=os.environ.get("REALMAN_IP", "192.168.1.18"))
    parser.add_argument("--robot-port", type=int, default=8080)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--action-index", type=int, default=0)
    parser.add_argument("--action-mode", choices=["auto", "absolute", "delta"], default="absolute", help="How to interpret action[:6]. Use absolute for joint targets in degrees.")
    parser.add_argument("--execute-chunk-steps", type=int, default=1, help="Execute this many consecutive action frames per policy inference.")
    parser.add_argument("--chunk-interval", type=float, default=None, help="Seconds between chunk frames. Default: --interval.")
    parser.add_argument("--print-action-summary", action="store_true")
    parser.add_argument("--max-delta-deg", type=float, default=1.0)
    parser.add_argument("--disable-delta-clip", action="store_true", default=True, help="Disable per-step joint delta clipping and send the scaled policy target directly.")
    parser.add_argument("--enable-delta-clip", dest="disable_delta_clip", action="store_false", help="Re-enable per-step joint delta clipping for safety debugging.")
    parser.add_argument("--delta-scale", type=float, default=1.0)
    parser.add_argument("--velocity", type=int, default=3)
    parser.add_argument("--arm-command-mode", choices=["movej", "movej_canfd"], default="movej_canfd")
    parser.add_argument("--canfd-follow", action="store_true", help="Use high-follow mode for rm_movej_canfd. Default is low-follow.")
    parser.add_argument("--log-every", type=int, default=1, help="Print detailed action logs every N chunk steps. Use 0 to print only errors.")
    parser.add_argument("--enable-gripper", action="store_true", help="Execute action[6] as absolute gripper position.")
    parser.add_argument("--gripper-backend", choices=["none", "realman", "changingtek-modbus"], default="changingtek-modbus")
    parser.add_argument("--gripper-state-source", choices=["command_file", "realman"], default="command_file")
    parser.add_argument("--gripper-command-file", default="/tmp/realman_gripper_target.txt")
    parser.add_argument("--gripper-min", type=float, default=0.0)
    parser.add_argument("--gripper-max", type=float, default=9000.0)
    parser.add_argument("--changingtek-rm-port", type=int, default=1)
    parser.add_argument("--gripper-slave-id", type=int, default=1)
    parser.add_argument("--gripper-baudrate", type=int, default=115200)
    parser.add_argument("--changingtek-timeout-100ms", type=int, default=5)
    parser.add_argument("--gripper-speed", type=int, default=50)
    parser.add_argument("--gripper-force", type=int, default=25)
    parser.add_argument("--changingtek-accel", type=int, default=60)
    parser.add_argument("--changingtek-decel", type=int, default=60)
    parser.add_argument("--gripper-timeout", type=int, default=1)
    parser.add_argument("--enable-gripper-safe-lift", action="store_true", help="Lift TCP before a close gripper command. Disabled by default to avoid modifying model action.")
    parser.add_argument("--disable-gripper-safe-lift", action="store_true", help="Deprecated compatibility flag; safe lift is already disabled unless --enable-gripper-safe-lift is set.")
    parser.add_argument("--gripper-safe-lift-threshold", type=float, default=4500.0, help="Treat gripper targets >= this value as close commands.")
    parser.add_argument("--gripper-safe-lift-dz", type=float, default=0.03, help="Meters to lift TCP before closing the gripper.")
    parser.add_argument("--gripper-safe-lift-max-z", type=float, default=0.45, help="Maximum TCP z after safe lift.")
    parser.add_argument("--gripper-safe-lift-velocity", type=int, default=10)
    parser.add_argument("--gripper-safe-lift-settle", type=float, default=0.15)
    parser.add_argument("--max-consecutive-stop", type=int, default=3)
    parser.add_argument("--gripper-deadband", type=float, default=200.0,
                        help="Skip the gripper write when the target moves less than this and does not cross the close threshold. 0 disables the check.")
    parser.add_argument("--disable-fast-state", action="store_true",
                        help="Always read arm state every chunk step, even when the action is already an absolute joint target.")
    parser.add_argument("--async-infer", action="store_true",
                        help="EXPERIMENTAL: prefetch the next inference while the current chunk executes. Frames executed after the observation are skipped in the next chunk; results older than --max-obs-age are discarded.")
    parser.add_argument("--prefetch-ratio", type=float, default=0.6,
                        help="With --async-infer: fraction of the current chunk after which the next inference is submitted.")
    parser.add_argument("--max-obs-age", type=float, default=1.5,
                        help="With --async-infer: discard a prefetched result whose observation is older than this many seconds.")
    parser.add_argument("--gripper-binarize", action="store_true", default=None,
                        help="Send only fully open/closed gripper commands: close when action[6] stays above --gripper-close-at for --gripper-hold frames, reopen when it stays below --gripper-open-at. Matches 0/9000 demo labels and stops half-closed jaws. Default: on for the changingtek-modbus backend (0..9000, larger = more closed), off for other backends whose position scale differs.")
    parser.add_argument("--no-gripper-binarize", dest="gripper_binarize", action="store_false",
                        help="Send the raw model gripper value every frame (old behaviour).")
    parser.add_argument("--gripper-close-at", type=float, default=8000.0)
    parser.add_argument("--gripper-open-at", type=float, default=2000.0)
    parser.add_argument("--gripper-hold", type=int, default=2,
                        help="Consecutive frames the model output must stay past a threshold before the binarized command flips.")
    parser.add_argument("--ensemble-k", type=int, default=3,
                        help="(default 3) Temporal ensembling: average the joint targets of the last K chunk predictions that cover the same time step (1 = off). Gripper channel is never averaged.")
    parser.add_argument("--ensemble-m", type=float, default=0.3,
                        help="Exponential decay per older prediction: weight = exp(-m * age), age 0 = newest.")
    parser.add_argument("--camera-auto-color", action="store_true", default=True,
                        help="(default on) Re-enable RealSense color auto white balance + auto exposure and discard --camera-warmup-frames before the first inference, so a fixed or drifted manual sensor state is less likely to tint the live image differently from the training footage.")
    parser.add_argument("--no-camera-auto-color", dest="camera_auto_color", action="store_false",
                        help="Leave the RealSense color sensor settings untouched.")
    parser.add_argument("--camera-warmup-frames", type=int, default=30,
                        help="Frames to discard after starting the camera so auto exposure / white balance settle.")
    parser.add_argument("--infer-join-timeout", type=float, default=30.0,
                        help="Seconds to wait for an in-flight inference before giving up on closing the policy client.")
    parser.add_argument("--confirm", action="store_true")
    return parser.parse_args()


class _InferJob:
    """One policy inference on a daemon thread, so a stuck request cannot block interpreter exit."""

    def __init__(self, fn, observation):
        self._done = threading.Event()
        self._result = None
        self._exc = None
        self._started = False
        self._thread = threading.Thread(target=self._run, args=(fn, observation), daemon=True)

    def start(self) -> None:
        self._started = True
        self._thread.start()

    def _run(self, fn, observation):
        try:
            self._result = fn(observation)
        except BaseException as exc:  # noqa: BLE001
            self._exc = exc
        finally:
            self._done.set()

    def done(self) -> bool:
        return (not self._started) or self._done.is_set()

    def get(self, timeout=None):
        if not self._done.wait(timeout):
            raise TimeoutError("inference still running")
        if self._exc is not None:
            raise self._exc
        return self._result


def main() -> None:
    args = parse_args()
    if not args.confirm:
        raise SystemExit("Safety stop: add --confirm to send low-speed commands to the robot.")
    if args.count < 0:
        raise SystemExit("--count must be non-negative; use 0 to run until Ctrl+C")
    if args.interval < 0:
        raise SystemExit("--interval must be non-negative")
    if args.action_index < 0:
        raise SystemExit("--action-index must be non-negative")
    if args.execute_chunk_steps <= 0:
        raise SystemExit("--execute-chunk-steps must be positive")
    if args.chunk_interval is not None and args.chunk_interval < 0:
        raise SystemExit("--chunk-interval must be non-negative")
    if args.max_delta_deg <= 0 and not args.disable_delta_clip:
        raise SystemExit("--max-delta-deg must be positive")
    if args.delta_scale <= 0:
        raise SystemExit("--delta-scale must be positive")
    if not 1 <= args.velocity <= 100:
        raise SystemExit("--velocity must be in [1, 100]")
    if args.log_every < 0:
        raise SystemExit("--log-every must be non-negative")
    if args.max_consecutive_stop <= 0:
        raise SystemExit("--max-consecutive-stop must be positive")
    if args.debug_save_every < 0:
        raise SystemExit("--debug-save-every must be non-negative")
    if args.run_video_fps < 0:
        raise SystemExit("--run-video-fps must be non-negative")
    if args.gripper_safe_lift_dz < 0:
        raise SystemExit("--gripper-safe-lift-dz must be non-negative")
    if not 1 <= args.gripper_safe_lift_velocity <= 100:
        raise SystemExit("--gripper-safe-lift-velocity must be in [1, 100]")
    if args.gripper_safe_lift_settle < 0:
        raise SystemExit("--gripper-safe-lift-settle must be non-negative")
    if args.enable_gripper and args.gripper_backend == "none":
        raise SystemExit("--enable-gripper requires --gripper-backend realman or changingtek-modbus")
    if args.gripper_min >= args.gripper_max:
        raise SystemExit("--gripper-min must be less than --gripper-max")
    if args.ensemble_k < 1:
        raise SystemExit("--ensemble-k must be >= 1")
    if not np.isfinite(args.ensemble_m) or args.ensemble_m < 0:
        raise SystemExit("--ensemble-m must be a finite non-negative number")
    if args.ensemble_k > 1 and args.action_mode == "auto":
        raise SystemExit("--ensemble-k > 1 requires --action-mode absolute or delta (auto classifies the blended vector, which is unsafe)")
    if args.gripper_binarize is None:
        args.gripper_binarize = bool(args.enable_gripper and args.gripper_backend == "changingtek-modbus")
        if args.enable_gripper and not args.gripper_binarize:
            print(f"gripper binarize left off: only supported for --gripper-backend changingtek-modbus (backend {args.gripper_backend} uses a different position scale)")
    if args.gripper_binarize and args.gripper_backend != "changingtek-modbus":
        raise SystemExit("--gripper-binarize is only validated for --gripper-backend changingtek-modbus (0..9000, larger = closed); "
                         "the realman backend uses 1..1000 with larger = more open, so the binary endpoints would be wrong")
    if args.gripper_binarize:
        if args.gripper_hold < 1:
            raise SystemExit("--gripper-hold must be >= 1")
        if not (args.gripper_min <= args.gripper_open_at < args.gripper_close_at <= args.gripper_max):
            raise SystemExit("--gripper-open-at must be < --gripper-close-at, both inside [--gripper-min, --gripper-max]")

    image_keys = parse_image_keys(args.image_keys)
    enhancer = None
    if args.enable_v2_image_enhancer:
        v2_package_dir = Path(args.v2_package_dir).expanduser().resolve()
        v2_config = Path(args.v2_config).expanduser().resolve() if args.v2_config else v2_package_dir / "config_v2_client.yaml"
        if not v2_config.exists():
            raise SystemExit(f"V2 config not found: {v2_config}")
        if str(v2_package_dir) not in sys.path:
            sys.path.insert(0, str(v2_package_dir))
        from v2_client_image_enhancer import V2ClientImageEnhancer

        v2_image_keys = parse_image_keys(args.v2_image_keys) if args.v2_image_keys else image_keys
        enhancer = V2ClientImageEnhancer(v2_config, image_keys=v2_image_keys)
        print(f"V2 image enhancer enabled: config={v2_config}, image_keys={v2_image_keys}")
    camera = None
    robot = None
    client = None
    gripper_controller = None
    video_recorder = None
    skip_client_close = False
    last_gripper_pos = read_gripper_command_file(args.gripper_command_file, args.gripper_min)
    if args.record_run_video:
        video_fps = args.run_video_fps if args.run_video_fps > 0 else (1.0 / args.interval if args.interval > 0 else 15.0)
        video_recorder = RunVideoRecorder(args.run_video_dir, video_fps, args.video_save_mode)
        video_recorder.start_log_capture()
        print("[log] command:", " ".join(sys.argv))

    try:
        camera = RealSenseColorCamera()
        configure_camera_color(camera, args)
        robot = RealManStateReader(args.ip, args.robot_port, args.level)
        if args.enable_gripper and args.gripper_backend == "changingtek-modbus":
            gripper_controller = ChangingtekModbusGripper(
                robot.arm,
                args.changingtek_rm_port,
                args.gripper_slave_id,
                args.gripper_baudrate,
                args.changingtek_timeout_100ms,
                args.gripper_speed,
                args.gripper_force,
                args.changingtek_accel,
                args.changingtek_decel,
            )
        client = PolicyClient(args.host, args.port)
        client.reset(args.robo_name)

        step = 0
        consecutive_stop = 0
        safe_lift_applied_for_close = False
        last_sent_gripper = None
        initial_gripper_pos = None
        if args.enable_gripper and args.gripper_binarize and args.gripper_state_source == "realman":
            try:
                last_gripper_pos = float(robot.read_gripper_position())
                initial_gripper_pos = last_gripper_pos
            except Exception as exc:
                raise RuntimeError(f"--gripper-binarize needs the initial gripper state from the arm, read failed: {exc}")
        elif args.enable_gripper and args.gripper_binarize:
            initial_gripper_pos = read_initial_gripper_state(args.gripper_command_file, args.gripper_min, args.gripper_max)
        # None = unknown jaw state: no gripper command is sent until the model output has stayed on one
        # side of the thresholds for --gripper-hold frames, so a restart while holding an object does not
        # open the jaw on the first frame.
        gripper_closed = None if initial_gripper_pos is None else bool(initial_gripper_pos >= args.gripper_safe_lift_threshold)
        gripper_streak = 0
        gripper_init_side = None
        if args.enable_gripper and args.gripper_binarize:
            if gripper_closed is None:
                init_text = f"initial state UNKNOWN (no valid value in {args.gripper_command_file}); waiting for {args.gripper_hold} consistent model frames before the first gripper command"
            else:
                init_text = f"initial state {'CLOSED' if gripper_closed else 'OPEN'} from last known position {initial_gripper_pos:.0f}"
            print(f"gripper binarize on: close when action[6] > {args.gripper_close_at} for {args.gripper_hold} frames, "
                  f"open when < {args.gripper_open_at} for {args.gripper_hold} frames; {init_text}")
        fast_state = (
            not args.disable_fast_state
            and args.action_mode == "absolute"
            and args.disable_delta_clip
            and abs(args.delta_scale - 1.0) < 1e-9
        )
        if fast_state:
            print("fast-state on: per-step arm read skipped (absolute target, no clip, scale=1)")
        if args.enable_gripper and args.gripper_deadband > 0:
            print(f"gripper deadband: {args.gripper_deadband} (threshold crossings always sent)")
        use_async = bool(args.async_infer)
        if use_async:
            print("async prefetch on (experimental): next inference submitted mid-chunk, executed frames skipped")
        pending_future = None
        pending_meta = None
        chunk_interval = args.interval if args.chunk_interval is None else args.chunk_interval
        next_send = time.perf_counter()
        global_t = 0            # executed frame counter, the common time axis for ensembling
        ens_buf = []            # [(base_t, action_chunk)]: action_chunk[i] targets frame base_t + i
        if args.ensemble_k > 1:
            print(f"temporal ensemble on: last {args.ensemble_k} predictions, weight exp(-{args.ensemble_m} * age), joints only")

        def drain_pending() -> None:
            nonlocal pending_future, pending_meta
            if pending_future is None:
                return
            try:
                pending_future.get(timeout=args.infer_join_timeout)
            except TimeoutError:
                raise RuntimeError(
                    "a prefetched inference is still running after the interruption; "
                    "stopping so a second request is never issued on the same client"
                )
            except Exception as exc:
                print(f"  discarded inference failed: {exc}")
            pending_future = None
            pending_meta = None

        try:
            while args.count == 0 or step < args.count:
                start_index = args.action_index
                chunk_captured_at = None
                if pending_future is not None:
                    result = pending_future.get()
                    state, debug_image, frames_after_capture, captured_at = pending_meta
                    pending_future = None
                    pending_meta = None
                    action = extract_action(result)
                    start_index = args.action_index + frames_after_capture
                    obs_age = time.perf_counter() - captured_at
                    if start_index >= action.shape[0] - 1 or obs_age > args.max_obs_age:
                        print(
                            f"  prefetched chunk discarded (skip {frames_after_capture} of {action.shape[0]}, "
                            f"obs age {obs_age:.2f}s), re-inferring"
                        )
                        observation, state, debug_image, last_gripper_pos = collect_observation(
                            camera, robot, args, image_keys, enhancer, last_gripper_pos
                        )
                        result = client.infer(observation)
                        action = extract_action(result)
                        start_index = args.action_index
                    else:
                        chunk_captured_at = captured_at
                else:
                    observation, state, debug_image, last_gripper_pos = collect_observation(
                        camera, robot, args, image_keys, enhancer, last_gripper_pos
                    )
                    result = client.infer(observation)
                    action = extract_action(result)
                maybe_write_vision_debug(step, debug_image, state, action, args)
                if video_recorder is not None:
                    video_recorder.add_frame(debug_image)
                if args.action_index >= action.shape[0]:
                    raise RuntimeError(f"--action-index {args.action_index} out of range for action shape {action.shape}")
                if args.enable_gripper and action.shape[1] < 7:
                    raise RuntimeError(f"--enable-gripper needs a 7-channel action, got shape {action.shape}")
                if args.ensemble_k > 1:
                    ens_buf.append((global_t - start_index, np.asarray(action[:, :6], dtype=np.float32)))
                    del ens_buf[:-args.ensemble_k]

                if args.print_action_summary:
                    summary_joints = np.asarray(state[:6], dtype=np.float32)
                    action_delta = action[:, :6] - summary_joints
                    delta_abs_max = np.max(np.abs(action_delta), axis=1)
                    delta_l2 = np.linalg.norm(action_delta, axis=1)
                    best_index = int(np.argmax(delta_abs_max))
                    print("action chunk summary:")
                    print("  max_abs_by_index:", [round(float(x), 4) for x in delta_abs_max.tolist()])
                    print("  l2_by_index:", [round(float(x), 4) for x in delta_l2.tolist()])
                    print("  largest index:", best_index, "max_abs:", float(delta_abs_max[best_index]))

                chunk_stop = min(action.shape[0], start_index + args.execute_chunk_steps)
                total = "inf" if args.count == 0 else str(args.count)
                print(f"\nInference #{step + 1}/{total}: executing action[{start_index}:{chunk_stop}]")

                chunk_len = max(chunk_stop - start_index, 1)
                prefetch_at = start_index + min(max(int(chunk_len * args.prefetch_ratio), 0), chunk_len - 1)
                chunk_started = time.perf_counter()
                interrupted = False
                stale = False

                for chunk_i in range(start_index, chunk_stop):
                    # 发送节拍：欠账超过一个周期就重置基准，避免补发突发；跨 chunk 同样生效
                    remaining = next_send - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    elif remaining < -chunk_interval:
                        next_send = time.perf_counter()

                    should_log = args.log_every > 0 and ((chunk_i - start_index) % args.log_every == 0)
                    selected = action[chunk_i, :6]
                    if args.ensemble_k > 1:
                        acc = np.zeros(6, dtype=np.float64)
                        wsum = 0.0
                        newest = len(ens_buf) - 1
                        for k_i, (base_t, chunk_pred) in enumerate(ens_buf):
                            idx = global_t - base_t
                            if 0 <= idx < chunk_pred.shape[0]:
                                w = float(np.exp(-args.ensemble_m * (newest - k_i)))
                                acc += w * chunk_pred[idx]
                                wsum += w
                        if wsum > 0:
                            selected = (acc / wsum).astype(np.float32)
                    joints_now = None
                    raw_delta = None
                    clipped_delta = None

                    if fast_state and not should_log:
                        safe_target = np.asarray(selected, dtype=np.float32)
                        mode = "absolute joint target"
                    else:
                        pose, joints, _raw_state = robot.read()
                        gripper_pos = read_gripper_state(robot, args, last_gripper_pos)
                        if gripper_pos is not None:
                            last_gripper_pos = float(gripper_pos)
                        joints_now = np.asarray(joints, dtype=np.float32)[:6]

                        if args.action_mode == "absolute":
                            raw_delta = selected - joints_now
                            mode = "absolute joint target"
                        elif args.action_mode == "delta":
                            raw_delta = selected
                            mode = "delta joint"
                        elif float(np.max(np.abs(selected))) > args.max_delta_deg * 5:
                            raw_delta = selected - joints_now
                            mode = "absolute joint target (auto)"
                        else:
                            raw_delta = selected
                            mode = "delta joint (auto)"

                        delta = raw_delta * args.delta_scale
                        if args.disable_delta_clip:
                            clipped_delta = delta
                        else:
                            clipped_delta = np.clip(delta, -args.max_delta_deg, args.max_delta_deg)
                        safe_target = joints_now + clipped_delta

                    target_list = np.asarray(safe_target, dtype=np.float32).tolist()

                    if should_log:
                        print(f"  chunk action[{chunk_i}]")
                        if joints_now is not None:
                            print("    current joints:", joints_now.tolist())
                        print("    raw selected action:", selected.tolist())
                        print("    action mode:", mode)
                        print("    delta scale:", args.delta_scale)
                        if raw_delta is not None:
                            print("    raw delta:", raw_delta.tolist())
                            print("    clipped delta:", clipped_delta.tolist())
                        print("    safe target:", target_list)

                    # 预取块发第一条指令前（状态读、日志都做完之后）再核一次观测年龄，过期就整块作废重新观测
                    if chunk_i == start_index and chunk_captured_at is not None:
                        obs_age = time.perf_counter() - chunk_captured_at
                        if obs_age > args.max_obs_age:
                            print(f"  prefetched chunk expired at dispatch (obs age {obs_age:.2f}s), re-inferring")
                            stale = True
                            gripper_streak = 0
                            gripper_init_side = None
                            ens_buf.clear()  # 作废的预测不得混进重推后的平均
                            break

                    if args.arm_command_mode == "movej_canfd":
                        ret = robot.arm.rm_movej_canfd(target_list, args.canfd_follow)
                        if should_log:
                            print("    rm_movej_canfd ret:", ret)
                    else:
                        ret = robot.arm.rm_movej(target_list, args.velocity, 0, 0, 1)
                        if should_log:
                            print("    rm_movej ret:", ret)
                    next_send = time.perf_counter() + chunk_interval
                    if ret == -6:
                        consecutive_stop += 1
                        print(
                            "    rm_movej ret -6: robot motion planning was stopped by an external stop command "
                            f"({consecutive_stop}/{args.max_consecutive_stop})."
                        )
                        if consecutive_stop >= args.max_consecutive_stop:
                            raise RuntimeError(
                                "rm_movej returned -6 repeatedly. Check teach pendant/emergency stop/controller state, "
                                "then restart this script."
                            )
                        time.sleep(max(chunk_interval, 0.5))
                        interrupted = True
                        gripper_streak = 0
                        gripper_init_side = None
                        ens_buf.clear()  # 中断后的轨迹不再与中断前的预测平均
                        break
                    if ret != 0:
                        raise RuntimeError(f"{args.arm_command_mode} failed with ret={ret}")
                    consecutive_stop = 0
                    global_t += 1

                    if args.enable_gripper and action.shape[1] >= 7 and args.gripper_binarize and gripper_closed is None:
                        # unknown jaw state: adopt the side the model output holds for --gripper-hold frames, send nothing until then
                        raw_gripper = float(action[chunk_i, 6])
                        if raw_gripper > args.gripper_close_at:
                            side = True
                        elif raw_gripper < args.gripper_open_at:
                            side = False
                        else:
                            side = None
                        if side is None or side != gripper_init_side:
                            gripper_init_side = side
                            gripper_streak = 1 if side is not None else 0
                        else:
                            gripper_streak += 1
                        if side is not None and gripper_streak >= args.gripper_hold:
                            # adopt and fall through to the normal dispatch below in this same frame, so the
                            # adopted state is never left unsent across a stop or the end of the run
                            gripper_closed = side
                            gripper_streak = 0
                            gripper_init_side = None
                            print(f"    gripper binarize initial state -> {'CLOSED' if gripper_closed else 'OPEN'} from model output (raw {raw_gripper:.0f}); sending it now")
                        elif should_log:
                            print(f"    raw gripper: {raw_gripper:.1f}; gripper state unknown, command withheld ({gripper_streak}/{args.gripper_hold})")
                    if args.enable_gripper and action.shape[1] >= 7 and not (args.gripper_binarize and gripper_closed is None):
                        raw_gripper = float(action[chunk_i, 6])
                        # on the adopting frame the raw value is on the adopted side, so the hysteresis below
                        # resets the streak to 0 instead of counting it again
                        if args.gripper_binarize:
                            if not gripper_closed and raw_gripper > args.gripper_close_at:
                                gripper_streak += 1
                            elif gripper_closed and raw_gripper < args.gripper_open_at:
                                gripper_streak += 1
                            else:
                                gripper_streak = 0
                            if gripper_streak >= args.gripper_hold:
                                gripper_closed = not gripper_closed
                                gripper_streak = 0
                                print(f"    gripper binarize -> {'CLOSE' if gripper_closed else 'OPEN'} (raw {raw_gripper:.0f})")
                            target_gripper = int(args.gripper_max if gripper_closed else args.gripper_min)
                        else:
                            target_gripper = int(round(_clamp(raw_gripper, args.gripper_min, args.gripper_max)))
                        is_close_command = target_gripper >= args.gripper_safe_lift_threshold
                        if last_sent_gripper is None or args.gripper_deadband <= 0:
                            need_write = True
                        else:
                            last_is_close = last_sent_gripper >= args.gripper_safe_lift_threshold
                            need_write = (
                                abs(target_gripper - last_sent_gripper) >= args.gripper_deadband
                                or is_close_command != last_is_close
                            )
                        if should_log:
                            print("    raw gripper:", round(raw_gripper, 1))
                            print("    target gripper:", target_gripper)
                            print("    gripper close command:", is_close_command)
                            if not need_write:
                                print("    gripper write skipped (inside deadband)")
                        if need_write:
                            if (
                                is_close_command
                                and not safe_lift_applied_for_close
                                and args.enable_gripper_safe_lift
                                and not args.disable_gripper_safe_lift
                                and args.gripper_safe_lift_dz > 0
                            ):
                                lift_tcp_before_gripper_close(robot, args, should_log)
                                safe_lift_applied_for_close = True
                            elif not is_close_command:
                                safe_lift_applied_for_close = False
                            if args.gripper_backend == "changingtek-modbus":
                                if gripper_controller is None:
                                    raise RuntimeError("Changingtek gripper controller is not initialized")
                                gripper_ret = gripper_controller.set_position(target_gripper)
                                if should_log:
                                    print("    changingtek gripper ret:", gripper_ret)
                            else:
                                gripper_ret = robot.arm.rm_set_gripper_position(target_gripper, False, args.gripper_timeout)
                                if should_log:
                                    print("    rm_set_gripper_position ret:", gripper_ret)
                            if gripper_ret != 0:
                                raise RuntimeError(f"gripper command failed with ret={gripper_ret}")
                            last_sent_gripper = float(target_gripper)
                            last_gripper_pos = float(target_gripper)
                            write_gripper_command_file(args.gripper_command_file, target_gripper)

                    if (
                        use_async
                        and pending_future is None
                        and chunk_i == prefetch_at
                        and (args.count == 0 or step + 1 < args.count)
                    ):
                        captured_at = time.perf_counter()  # 取图之前打时间戳，年龄按保守值算
                        next_obs, next_state, next_debug, last_gripper_pos = collect_observation(
                            camera, robot, args, image_keys, enhancer, last_gripper_pos
                        )
                        # 先挂到 pending_future 再启动线程，Ctrl+C 落在中间也能被收尾逻辑看见
                        pending_meta = (next_state, next_debug, chunk_stop - chunk_i - 1, captured_at)
                        pending_future = _InferJob(client.infer, next_obs)
                        pending_future.start()

                if stale:
                    continue  # step 不计数，下一轮同步取新观测
                if interrupted:
                    drain_pending()

                elapsed = time.perf_counter() - chunk_started
                print(f"  chunk done in {elapsed:.2f}s ({elapsed / chunk_len * 1000:.0f} ms/step)")

                step += 1
                if pending_future is None and (args.count == 0 or step < args.count):
                    time.sleep(args.interval)
        finally:
            if pending_future is not None:
                try:
                    pending_future.get(timeout=args.infer_join_timeout)
                except BaseException as exc:  # noqa: BLE001  a second Ctrl+C lands here too
                    print(f"inference join on exit: {exc!r}")
                finally:
                    if not pending_future.done():
                        skip_client_close = True
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        if client is not None and not skip_client_close:
            try:
                client.close()
            except Exception as exc:
                print(f"client close warning: {exc}")
        elif client is not None:
            print("client close skipped: inference thread still running")
        if gripper_controller is not None:
            try:
                gripper_controller.close()
            except Exception as exc:
                print(f"gripper close warning: {exc}")
        if robot is not None:
            try:
                robot.close()
            except Exception as exc:
                print(f"robot close warning: {exc}")
        if camera is not None:
            try:
                camera.close()
            except Exception as exc:
                print(f"camera close warning: {exc}")
        if video_recorder is not None:
            try:
                video_recorder.finalize()
            except Exception as exc:
                print(f"video finalize warning: {exc}")


if __name__ == "__main__":
    main()
