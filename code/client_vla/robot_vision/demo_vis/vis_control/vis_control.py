from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs


SCRIPT_DIR = Path(__file__).resolve().parent
DEMO_VIS_DIR = SCRIPT_DIR.parent
WS_ROOT = DEMO_VIS_DIR.parents[1]
RM_API2_PYTHON = WS_ROOT / "tools" / "RM_API2" / "Python"
MODELS_DIR = DEMO_VIS_DIR / "models"
DEFAULT_WORLD_MODEL = MODELS_DIR / "yolov8s-worldv2.pt"
DEFAULT_WEIGHTS_DIR = MODELS_DIR / "weights"

for path in (RM_API2_PYTHON, WS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

for path in (DEFAULT_WEIGHTS_DIR, DEFAULT_WEIGHTS_DIR / "clip", DEFAULT_WEIGHTS_DIR / "ultralytics"):
    path.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_WEIGHTS_DIR / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(DEFAULT_WEIGHTS_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(DEFAULT_WEIGHTS_DIR / "huggingface"))


ROBOT_IP = "192.168.1.18"
ROBOT_PORT = 8080
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2

SAFE_X_RANGE = (0.02682, 0.44073)
SAFE_Y_RANGE = (-0.42370, 0.01000)
SAFE_Z_RANGE = (0.02, 0.70)

COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30
DEPTH_FPS = 6
DEFAULT_RS_FRAME_TIMEOUT_MS = 10000
DEFAULT_RS_MAX_TIMEOUTS = 3
DEFAULT_MIN_DEPTH_M = 0.15
DEFAULT_MAX_DEPTH_M = 1.50
DEFAULT_MIN_DEPTH_SAMPLES = 12

GRASP_RX = 3.14
GRASP_RY = 0.0
GRASP_RZ = 0.0
APPROACH_HEIGHT_M = 0.12
GRASP_Z_OFFSET_M = 0.025
LIFT_HEIGHT_M = 0.16

# Your current calibration reports cup x around -0.03m, just outside the measured
# arm range. Keep the correction explicit and printed; set --robot-offset-x 0 if
# you want raw calibration output.
DEFAULT_ROBOT_OFFSET = np.array([0.065, 0.0, 0.0], dtype=float)

DEFAULT_GRIPPER_OPEN = 9000
DEFAULT_GRIPPER_CLOSE = 0
DEFAULT_GRIPPER_BLOCK = False
DEFAULT_TOOL_VOLTAGE = 3

CUSTOM_CAMERA_MATRIX = np.array(
    [
        [681.38854885293, 0.0, 330.9780572933537],
        [0.0, 694.9125928702474, 283.65866220138327],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

CUSTOM_DIST_COEFFS = np.array(
    [
        0.23689614306834572,
        -0.44815504581667875,
        0.014896013451133375,
        0.003279042541217016,
        0.0,
    ],
    dtype=np.float64,
)

T_ROBOT_CAMERA = np.array(
    [
        [0.8989427888872843, -0.3396078388755051, 0.27670991684769924, -0.12182894924377038],
        [-0.42938544452080313, -0.808214649817008, 0.4030101982020345, -0.6501702950497991],
        [0.08677558608977476, -0.4810983221707176, -0.8723613941843688, 0.8610863226676609],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class YoloCandidate:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class DetectionResult:
    label: str
    confidence: float
    pixel_u: int
    pixel_v: int
    depth_m: float
    point_camera: np.ndarray
    point_robot_raw: np.ndarray
    point_robot: np.ndarray
    above_pose: list[float]
    grasp_pose: list[float]
    lift_pose: list[float]
    bbox: tuple[int, int, int, int]


def has_clip_module() -> bool:
    return importlib.util.find_spec("clip") is not None


def configure_ultralytics_paths(weights_dir: Path) -> None:
    from ultralytics import utils as yolo_utils

    weights_dir.mkdir(parents=True, exist_ok=True)
    yolo_utils.SETTINGS.update({"weights_dir": str(weights_dir)})
    yolo_utils.WEIGHTS_DIR = weights_dir

    text_model_module = sys.modules.get("ultralytics.nn.text_model")
    if text_model_module is not None:
        text_model_module.WEIGHTS_DIR = weights_dir


def deproject_pixel_to_point_custom(u: float, v: float, depth_m: float) -> np.ndarray:
    pixel = np.array([[[u, v]]], dtype=np.float64)
    normalized = cv2.undistortPoints(pixel, CUSTOM_CAMERA_MATRIX, CUSTOM_DIST_COEFFS)
    return np.array([float(normalized[0, 0, 0]) * depth_m, float(normalized[0, 0, 1]) * depth_m, depth_m], dtype=float)


def camera_to_robot(point_camera: np.ndarray) -> np.ndarray:
    point_h = np.array([point_camera[0], point_camera[1], point_camera[2], 1.0], dtype=float)
    return (T_ROBOT_CAMERA @ point_h)[:3]


def build_pose(point_robot: np.ndarray, z_offset: float) -> list[float]:
    x, y, z = point_robot.tolist()
    return [x, y, z + z_offset, GRASP_RX, GRASP_RY, GRASP_RZ]


def pose_safe_reason(pose: list[float]) -> str | None:
    x, y, z = pose[:3]
    if not SAFE_X_RANGE[0] <= x <= SAFE_X_RANGE[1]:
        return f"Unsafe x: {x:.4f}, allowed range: {SAFE_X_RANGE}"
    if not SAFE_Y_RANGE[0] <= y <= SAFE_Y_RANGE[1]:
        return f"Unsafe y: {y:.4f}, allowed range: {SAFE_Y_RANGE}"
    if not SAFE_Z_RANGE[0] <= z <= SAFE_Z_RANGE[1]:
        return f"Unsafe z: {z:.4f}, allowed range: {SAFE_Z_RANGE}"
    return None


def depth_is_valid(depth_m: float, min_depth_m: float, max_depth_m: float) -> bool:
    return bool(np.isfinite(depth_m) and min_depth_m <= depth_m <= max_depth_m)


def _rs_info(device: rs.device, key: rs.camera_info) -> str:
    try:
        return device.get_info(key)
    except RuntimeError:
        return "unknown"


def _profile_summary(profile: Any) -> str:
    try:
        video = profile.as_video_stream_profile()
        return f"{profile.stream_name()} {video.width()}x{video.height()} {profile.format()} {video.fps()}fps"
    except RuntimeError:
        return f"{profile.stream_name()} {profile.format()}"


def list_realsense_devices(context: rs.context | None = None) -> list[rs.device]:
    context = context or rs.context()
    devices = list(context.query_devices())
    if not devices:
        print("No RealSense devices found by librealsense.")
        return []

    print(f"RealSense devices found: {len(devices)}")
    for index, device in enumerate(devices):
        name = _rs_info(device, rs.camera_info.name)
        serial = _rs_info(device, rs.camera_info.serial_number)
        firmware = _rs_info(device, rs.camera_info.firmware_version)
        usb_type = _rs_info(device, rs.camera_info.usb_type_descriptor)
        print(f"  [{index}] {name}, serial={serial}, firmware={firmware}, usb={usb_type}")
        for sensor in device.query_sensors():
            sensor_name = _rs_info(sensor, rs.camera_info.name)
            wanted_profiles = []
            for profile in sensor.get_stream_profiles():
                if profile.stream_type() in (rs.stream.depth, rs.stream.color):
                    wanted_profiles.append(_profile_summary(profile))
            print(f"      sensor={sensor_name}")
            for summary in sorted(set(wanted_profiles))[:16]:
                print(f"        {summary}")
    return devices


def reset_realsense_devices(context: rs.context | None = None) -> None:
    devices = list_realsense_devices(context)
    if not devices:
        return
    for device in devices:
        name = _rs_info(device, rs.camera_info.name)
        serial = _rs_info(device, rs.camera_info.serial_number)
        print(f"Hardware reset RealSense: {name}, serial={serial}")
        device.hardware_reset()


def print_active_realsense_profile(profile: rs.pipeline_profile) -> None:
    device = profile.get_device()
    print(
        "Started RealSense: "
        f"{_rs_info(device, rs.camera_info.name)}, "
        f"serial={_rs_info(device, rs.camera_info.serial_number)}, "
        f"usb={_rs_info(device, rs.camera_info.usb_type_descriptor)}"
    )
    for stream_profile in profile.get_streams():
        print(f"  active {_profile_summary(stream_profile)}")


def start_realsense_pipeline(args: argparse.Namespace) -> tuple[rs.pipeline, rs.align]:
    context = rs.context()
    devices = list_realsense_devices(context)
    if not devices:
        raise RuntimeError("No RealSense camera is visible to librealsense; `lsusb` alone is not enough for frame capture.")

    pipeline = rs.pipeline(context)
    config = rs.config()
    if args.rs_serial:
        config.enable_device(args.rs_serial)
    config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, args.rs_depth_fps)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, args.rs_color_fps)

    wrapper = rs.pipeline_wrapper(pipeline)
    if not config.can_resolve(wrapper):
        raise RuntimeError(
            "Requested RealSense stream profile is not available. "
            f"Requested depth={COLOR_WIDTH}x{COLOR_HEIGHT}@{args.rs_depth_fps} z16, "
            f"color={COLOR_WIDTH}x{COLOR_HEIGHT}@{args.rs_color_fps} bgr8. "
            "Run with `--rs-list-only` and choose supported FPS values."
        )

    try:
        profile = pipeline.start(config)
    except RuntimeError as exc:
        raise RuntimeError(f"Failed to start RealSense pipeline: {exc}") from exc
    print_active_realsense_profile(profile)
    return pipeline, rs.align(rs.stream.color)


def get_median_depth(
    depth_frame: rs.depth_frame,
    u: int,
    v: int,
    radius: int,
    min_depth_m: float,
    max_depth_m: float,
    min_samples: int,
) -> float:
    values: list[float] = []
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    for y in range(max(0, v - radius), min(height, v + radius + 1)):
        for x in range(max(0, u - radius), min(width, u + radius + 1)):
            depth = depth_frame.get_distance(x, y)
            if depth_is_valid(depth, min_depth_m, max_depth_m):
                values.append(depth)
    return float(np.median(values)) if len(values) >= min_samples else 0.0


def get_bbox_depth(
    depth_frame: rs.depth_frame,
    bbox: tuple[int, int, int, int],
    u: int,
    v: int,
    min_depth_m: float,
    max_depth_m: float,
    min_samples: int,
) -> float:
    depth = get_median_depth(
        depth_frame,
        u,
        v,
        radius=6,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        min_samples=min_samples,
    )
    if depth > 0:
        return depth

    x1, y1, x2, y2 = bbox
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    xs = np.linspace(max(0, x1), min(width - 1, x2), num=9, dtype=int)
    ys = np.linspace(max(0, y1), min(height - 1, y2), num=9, dtype=int)
    values = []
    for yy in ys:
        for xx in xs:
            sample = depth_frame.get_distance(int(xx), int(yy))
            if depth_is_valid(sample, min_depth_m, max_depth_m):
                values.append(sample)
    return float(np.median(values)) if len(values) >= min_samples else 0.0


class CupDetector:
    def __init__(self, model_path: str, conf: float, iou: float, imgsz: int, device: str | None):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Missing dependency: ultralytics") from exc

        configure_ultralytics_paths(DEFAULT_WEIGHTS_DIR)
        if has_clip_module():
            try:
                from ultralytics import YOLOWorld

                self.model = YOLOWorld(model_path)
                self.model.set_classes(["paper cup","cup","disposable cup"])
            except (ImportError, AttributeError):
                self.model = YOLO(model_path)
        else:
            print("Warning: local `clip` module is missing; using model default classes and filtering label=cup.")
            self.model = YOLO(model_path)

        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

    def detect(self, color_image: np.ndarray) -> list[YoloCandidate]:
        kwargs: dict[str, Any] = {
            "source": color_image,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        results = self.model.predict(**kwargs)
        if not results:
            return []

        result = results[0]
        names = result.names or getattr(self.model, "names", {})
        candidates: list[YoloCandidate] = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            if label.lower() != "cup":
                continue
            x1, y1, x2, y2 = [int(round(value)) for value in box.xyxy[0].tolist()]
            candidates.append(YoloCandidate(label=label, confidence=float(box.conf[0]), bbox=(x1, y1, x2, y2)))
        return candidates


def choose_candidate(candidates: list[YoloCandidate], image_shape: tuple[int, int, int]) -> YoloCandidate | None:
    if not candidates:
        return None
    height, width = image_shape[:2]
    roi_x1 = int(width * 0.08)
    roi_x2 = int(width * 0.92)
    roi_y1 = int(height * 0.08)
    roi_y2 = int(height * 0.95)
    valid = []
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        u = (x1 + x2) // 2
        v = (y1 + y2) // 2
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area > 0 and roi_x1 <= u <= roi_x2 and roi_y1 <= v <= roi_y2:
            valid.append(candidate)
    return max(valid, key=lambda item: item.confidence) if valid else None


def get_detection(
    detector: CupDetector,
    depth_frame: rs.depth_frame,
    color_image: np.ndarray,
    robot_offset: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
    min_depth_samples: int,
) -> tuple[DetectionResult | None, list[YoloCandidate]]:
    candidates = detector.detect(color_image)
    selected = choose_candidate(candidates, color_image.shape)
    if selected is None:
        return None, candidates

    x1, y1, x2, y2 = selected.bbox
    u = int((x1 + x2) / 2)
    v = int((y1 + y2) / 2)
    depth_m = get_bbox_depth(
        depth_frame,
        selected.bbox,
        u,
        v,
        min_depth_m,
        max_depth_m,
        min_depth_samples,
    )
    if depth_m <= 0:
        return None, candidates

    point_camera = deproject_pixel_to_point_custom(u, v, depth_m)
    point_robot_raw = camera_to_robot(point_camera)
    point_robot = point_robot_raw + robot_offset
    above_pose = build_pose(point_robot, APPROACH_HEIGHT_M)
    grasp_pose = build_pose(point_robot, GRASP_Z_OFFSET_M)
    lift_pose = build_pose(point_robot, LIFT_HEIGHT_M)
    return (
        DetectionResult(
            label=selected.label,
            confidence=selected.confidence,
            pixel_u=u,
            pixel_v=v,
            depth_m=depth_m,
            point_camera=point_camera,
            point_robot_raw=point_robot_raw,
            point_robot=point_robot,
            above_pose=above_pose,
            grasp_pose=grasp_pose,
            lift_pose=lift_pose,
            bbox=selected.bbox,
        ),
        candidates,
    )


def print_detection(result: DetectionResult) -> None:
    print("Cup detection:")
    print(f"  confidence={result.confidence:.3f}, bbox={result.bbox}, pixel=({result.pixel_u},{result.pixel_v}), depth={result.depth_m:.4f}m")
    print(f"  P_camera={result.point_camera.round(5).tolist()} m")
    print(f"  P_robot_raw={result.point_robot_raw.round(5).tolist()} m")
    print(f"  P_robot_used={result.point_robot.round(5).tolist()} m")
    print(f"  above_pose={[round(v, 5) for v in result.above_pose]}")
    print(f"  grasp_pose={[round(v, 5) for v in result.grasp_pose]}")
    print(f"  lift_pose={[round(v, 5) for v in result.lift_pose]}")


def draw_preview(color_image: np.ndarray, candidates: list[YoloCandidate], selected: DetectionResult | None) -> np.ndarray:
    preview = color_image.copy()
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        is_selected = selected is not None and candidate.bbox == selected.bbox
        color = (0, 255, 0) if is_selected else (120, 120, 120)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2 if is_selected else 1)
        cv2.putText(preview, f"cup {candidate.confidence:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    if selected is None:
        cv2.putText(preview, "No cup", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        cv2.circle(preview, (selected.pixel_u, selected.pixel_v), 5, (0, 255, 255), -1)
        cv2.putText(preview, f"cup depth={selected.depth_m:.3f}m", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(preview, f"raw={selected.point_robot_raw.round(3).tolist()}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(preview, f"used={selected.point_robot.round(3).tolist()}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(preview, "G grasp  P print  Q quit", (20, COLOR_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return preview


class RobotCupController:
    def __init__(self, args: argparse.Namespace):
        from Robotic_Arm.rm_robot_interface import RoboticArm, rm_inverse_kinematics_params_t, rm_thread_mode_e

        log_context = nullcontext() if args.verbose else open(os.devnull, "w", encoding="utf-8")
        with log_context as sink:
            stdout_context = nullcontext() if args.verbose else redirect_stdout(sink)
            with stdout_context:
                self.robot = RoboticArm(rm_thread_mode_e(args.thread_mode))
        self._ik_params_type = rm_inverse_kinematics_params_t
        self.args = args
        self.handle = None

        try:
            self.robot.rm_set_timeout(args.sdk_timeout_ms)
        except Exception:
            pass

        for attempt in range(1, args.connect_retries + 1):
            self.handle = self.robot.rm_create_robot_arm(args.ip, args.port, args.level)
            if self.handle and self.handle.id != -1:
                print(f"Connected to robot arm, handle id: {self.handle.id}")
                break
            print(f"Connect attempt {attempt}/{args.connect_retries} failed")
            time.sleep(1.0)
        if self.handle is None or self.handle.id == -1:
            raise RuntimeError("Failed to connect to the robot arm")

        self.ensure_motion_ready()
        self.ensure_gripper_ready()

    def ensure_motion_ready(self) -> None:
        try:
            ret, state = self.robot.rm_get_arm_power_state()
            print(f"Arm power state: ret={ret}, state={state}")
            if state != 1:
                print(f"Set arm power on: ret={self.robot.rm_set_arm_power(1)}")
        except Exception as exc:
            print(f"Warning: arm power setup failed: {exc}")

        try:
            ret, mode = self.robot.rm_get_arm_run_mode()
            print(f"Arm run mode: ret={ret}, mode={mode}")
            if mode != 1:
                print(f"Set arm run mode real: ret={self.robot.rm_set_arm_run_mode(1)}")
        except Exception as exc:
            print(f"Warning: arm run mode setup failed: {exc}")

    def ensure_gripper_ready(self) -> None:
        try:
            print(f"Set tool voltage: ret={self.robot.rm_set_tool_voltage(DEFAULT_TOOL_VOLTAGE)}, value={DEFAULT_TOOL_VOLTAGE}")
        except Exception as exc:
            print(f"Warning: tool voltage setup failed: {exc}")

        if hasattr(self.robot, "rm_get_rm_plus_mode"):
            try:
                ret, mode = self.robot.rm_get_rm_plus_mode()
                print(f"RM_PLUS mode: ret={ret}, mode={mode}")
                if ret == 0 and mode != 115200:
                    print(f"Set RM_PLUS mode: ret={self.robot.rm_set_rm_plus_mode(115200)}")
                ret, base = self.robot.rm_get_rm_plus_base_info()
                print(f"RM_PLUS base: ret={ret}, data={base}")
            except Exception as exc:
                print(f"Warning: RM_PLUS query/setup failed: {exc}")

    def _current_joints(self) -> list[float]:
        try:
            ret, joints = self.robot.rm_get_joint_degree()
            if ret == 0 and isinstance(joints, list):
                values = list(joints[:7])
                values.extend([0.0] * (7 - len(values)))
                return values
        except Exception as exc:
            print(f"Warning: joint query failed: {exc}")
        return [0.0] * 7

    def _solve_pose_to_joints(self, pose: list[float]) -> list[float] | None:
        try:
            params = self._ik_params_type(self._current_joints(), pose, 1)
            ret, joints = self.robot.rm_algo_inverse_kinematics(params)
            print(f"IK ret={ret}, joints={joints}")
            if ret == 0:
                return list(joints)
        except Exception as exc:
            print(f"Warning: IK failed: {exc}")
        return None

    def move_pose(self, pose: list[float], speed: int) -> bool:
        reason = pose_safe_reason(pose)
        if reason:
            print(f"Refusing move: {reason}; pose={[round(v, 5) for v in pose]}")
            return False

        joints = self._solve_pose_to_joints(pose)
        if joints is None:
            print(f"Refusing move: no IK solution for pose={[round(v, 5) for v in pose]}")
            return False

        ret = self.robot.rm_movej(joints, speed, 0, 0, 1)
        if ret != 0:
            print(f"movej failed: ret={ret}, pose={[round(v, 5) for v in pose]}")
            return False
        print(f"Moved to pose: {[round(v, 5) for v in pose]}")
        return True

    def open_gripper(self) -> bool:
        return self.set_gripper(DEFAULT_GRIPPER_OPEN)

    def close_gripper(self) -> bool:
        return self.set_gripper(DEFAULT_GRIPPER_CLOSE)

    def set_gripper(self, position: int) -> bool:
        position = int(max(0, min(9000, position)))
        if hasattr(self.robot, "rm_set_hand_follow_pos"):
            ret = self.robot.rm_set_hand_follow_pos([position, 0, 0, 0, 0, 0], DEFAULT_GRIPPER_BLOCK)
            print(f"Gripper follow pos={position}, ret={ret}")
            return ret == 0
        print("Gripper control unavailable: rm_set_hand_follow_pos not found in RM SDK")
        return False

    def grasp(self, result: DetectionResult) -> bool:
        print_detection(result)
        for name, pose in (("above", result.above_pose), ("grasp", result.grasp_pose), ("lift", result.lift_pose)):
            reason = pose_safe_reason(pose)
            if reason:
                print(f"Refusing grasp: {name} pose unsafe: {reason}")
                return False

        if not self.open_gripper():
            return False
        time.sleep(0.5)
        if not self.move_pose(result.above_pose, self.args.move_speed):
            return False
        time.sleep(0.2)
        if not self.move_pose(result.grasp_pose, max(5, self.args.move_speed // 2)):
            return False
        time.sleep(0.2)
        if not self.close_gripper():
            return False
        time.sleep(self.args.gripper_wait_s)
        if not self.move_pose(result.lift_pose, self.args.move_speed):
            return False
        print("Grasp sequence completed.")
        return True

    def stop(self) -> None:
        try:
            print(f"Stop arm: ret={self.robot.rm_set_arm_stop()}")
        except Exception as exc:
            print(f"Warning: stop failed: {exc}")

    def disconnect(self) -> None:
        try:
            print(f"Disconnect ret={self.robot.rm_delete_robot_arm()}")
        except Exception as exc:
            print(f"Warning: disconnect failed: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect and grasp one cup with YOLO + RealSense + RealMan arm.")
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--port", type=int, default=ROBOT_PORT)
    parser.add_argument("--level", type=int, default=ROBOT_LEVEL)
    parser.add_argument("--thread-mode", type=int, default=ROBOT_THREAD_MODE)
    parser.add_argument("--connect-retries", type=int, default=5)
    parser.add_argument("--sdk-timeout-ms", type=int, default=3000)
    parser.add_argument("--move-speed", type=int, default=10)
    parser.add_argument("--model", default=str(DEFAULT_WORLD_MODEL))
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--auto-grasp-once", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Detect and print poses, but do not connect or move robot.")
    parser.add_argument("--rs-serial", default="", help="RealSense serial number to open when multiple cameras are connected.")
    parser.add_argument("--rs-depth-fps", type=int, default=DEPTH_FPS)
    parser.add_argument("--rs-color-fps", type=int, default=COLOR_FPS)
    parser.add_argument("--rs-frame-timeout-ms", type=int, default=DEFAULT_RS_FRAME_TIMEOUT_MS)
    parser.add_argument("--rs-max-timeouts", type=int, default=DEFAULT_RS_MAX_TIMEOUTS, help="Abort after this many consecutive RealSense frame timeouts. Use 0 to keep waiting forever.")
    parser.add_argument("--rs-list-only", action="store_true", help="List RealSense devices/profiles and exit before loading YOLO or connecting the robot.")
    parser.add_argument("--rs-reset", action="store_true", help="Hardware-reset visible RealSense devices and exit. Replugging may still be required.")
    parser.add_argument("--robot-offset-x", type=float, default=float(DEFAULT_ROBOT_OFFSET[0]))
    parser.add_argument("--robot-offset-y", type=float, default=float(DEFAULT_ROBOT_OFFSET[1]))
    parser.add_argument("--robot-offset-z", type=float, default=float(DEFAULT_ROBOT_OFFSET[2]))
    parser.add_argument("--min-depth-m", type=float, default=DEFAULT_MIN_DEPTH_M)
    parser.add_argument("--max-depth-m", type=float, default=DEFAULT_MAX_DEPTH_M)
    parser.add_argument("--min-depth-samples", type=int, default=DEFAULT_MIN_DEPTH_SAMPLES)
    parser.add_argument("--gripper-wait-s", type=float, default=0.8)
    parser.add_argument("--verbose", action="store_true", help="Enable verbose SDK print output")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.rs_list_only:
        list_realsense_devices()
        return
    if args.rs_reset:
        reset_realsense_devices()
        print("RealSense reset requested. Wait a few seconds, then run again.")
        return

    if not Path(args.model).exists():
        raise FileNotFoundError(f"YOLO model not found: {args.model}")

    robot_offset = np.array([args.robot_offset_x, args.robot_offset_y, args.robot_offset_z], dtype=float)
    print(f"Using robot point offset: {robot_offset.tolist()} m")
    print(f"Using depth filter: {args.min_depth_m:.3f}m <= depth <= {args.max_depth_m:.3f}m, min samples={args.min_depth_samples}")
    print("Only class enabled: cup")

    detector = CupDetector(args.model, args.conf, args.iou, args.imgsz, args.device or None)
    pipeline, align = start_realsense_pipeline(args)

    show_preview = bool(os.environ.get("DISPLAY")) and not args.headless
    controller = None if args.dry_run else RobotCupController(args)
    last_result: DetectionResult | None = None
    last_print_time = 0.0
    moved_once = False
    consecutive_timeouts = 0

    print("Keys: G grasp cup, P print current target, Q quit" if show_preview else "Headless mode. Ctrl+C to quit.")
    if args.auto_grasp_once:
        print("auto-grasp-once enabled: will grasp first safe cup detection.")
    if args.dry_run:
        print("dry-run enabled: robot commands are disabled.")

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(args.rs_frame_timeout_ms)
                consecutive_timeouts = 0
            except RuntimeError as exc:
                consecutive_timeouts += 1
                print(f"Waiting for RealSense frames ({consecutive_timeouts}): {exc}")
                if args.rs_max_timeouts and consecutive_timeouts >= args.rs_max_timeouts:
                    raise RuntimeError(
                        "RealSense pipeline started but no frames arrived. "
                        "Check that no other process is using the camera, try `--rs-reset`, replug the camera into a USB3 port, "
                        "and verify profiles with `--rs-list-only`. In WSL, make sure the device is attached to WSL with usbipd."
                    ) from exc
                continue
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            result, candidates = get_detection(
                detector,
                depth_frame,
                color_image,
                robot_offset,
                args.min_depth_m,
                args.max_depth_m,
                args.min_depth_samples,
            )
            if result is not None:
                last_result = result

            if show_preview:
                cv2.imshow("cup grasp control", draw_preview(color_image, candidates, result))
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 0
                now = time.monotonic()
                if last_result is not None and now - last_print_time >= 1.0:
                    print_detection(last_result)
                    last_print_time = now

            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("p"), ord("P")) and last_result is not None:
                print_detection(last_result)
            if key in (ord("g"), ord("G")) and last_result is not None:
                if args.dry_run:
                    print_detection(last_result)
                    print("dry-run: not grasping.")
                elif controller is not None:
                    controller.grasp(last_result)
            if args.auto_grasp_once and last_result is not None and not moved_once:
                if args.dry_run:
                    print_detection(last_result)
                    moved_once = True
                    break
                if controller is not None and controller.grasp(last_result):
                    moved_once = True
                    break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        pipeline.stop()
        if show_preview:
            cv2.destroyAllWindows()
        if controller is not None:
            controller.stop()
            controller.disconnect()


if __name__ == "__main__":
    main()
