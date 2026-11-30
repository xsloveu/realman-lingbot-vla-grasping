from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


DEMO_VIS_DIR = Path(__file__).resolve().parent
MODELS_DIR = DEMO_VIS_DIR / "models"
DEFAULT_WORLD_MODEL = MODELS_DIR / "yolov8s-worldv2.pt"
DEFAULT_WEIGHTS_DIR = MODELS_DIR / "weights"

for path in (DEFAULT_WEIGHTS_DIR, DEFAULT_WEIGHTS_DIR / "clip", DEFAULT_WEIGHTS_DIR / "ultralytics"):
    path.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_WEIGHTS_DIR / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(DEFAULT_WEIGHTS_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(DEFAULT_WEIGHTS_DIR / "huggingface"))

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


ROBOT_IP = os.environ.get("REALMAN_IP", "192.168.1.18")
ROBOT_PORT = int(os.environ.get("REALMAN_PORT", "8080"))
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2
MOVE_SPEED = 15

ENABLE_ROBOT_MOTION = False
GRASP_RX = 3.14
GRASP_RY = 0.0
GRASP_RZ = 0.0
APPROACH_HEIGHT_M = 0.10

SAFE_X_RANGE = (0.02682, 0.44073)
SAFE_Y_RANGE = (-0.42370, 0.01000)
SAFE_Z_RANGE = (0.02, 0.70)

COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30
DEPTH_FPS = 6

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
class DetectionResult:
    label: str
    confidence: float
    pixel_u: int
    pixel_v: int
    depth_m: float
    point_camera: np.ndarray
    point_robot: np.ndarray
    above_pose: list[float]
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class YoloCandidate:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]


def parse_classes(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def has_clip_module() -> bool:
    return importlib.util.find_spec("clip") is not None


def deproject_pixel_to_point_custom(u: float, v: float, depth_m: float) -> np.ndarray:
    pixel = np.array([[[u, v]]], dtype=np.float64)
    normalized = cv2.undistortPoints(pixel, CUSTOM_CAMERA_MATRIX, CUSTOM_DIST_COEFFS)
    x_norm = float(normalized[0, 0, 0])
    y_norm = float(normalized[0, 0, 1])
    return np.array([x_norm * depth_m, y_norm * depth_m, depth_m], dtype=float)


def camera_to_robot(point_camera: np.ndarray) -> np.ndarray:
    point_h = np.array([point_camera[0], point_camera[1], point_camera[2], 1.0], dtype=float)
    point_robot_h = T_ROBOT_CAMERA @ point_h
    return point_robot_h[:3]


def build_above_object_pose(point_robot: np.ndarray) -> list[float]:
    x, y, z = point_robot.tolist()
    return [x, y, z + APPROACH_HEIGHT_M, GRASP_RX, GRASP_RY, GRASP_RZ]


def assert_pose_is_safe(pose: list[float]) -> None:
    x, y, z = pose[:3]
    if not SAFE_X_RANGE[0] <= x <= SAFE_X_RANGE[1]:
        raise ValueError(f"Unsafe x: {x:.3f}, allowed range: {SAFE_X_RANGE}")
    if not SAFE_Y_RANGE[0] <= y <= SAFE_Y_RANGE[1]:
        raise ValueError(f"Unsafe y: {y:.3f}, allowed range: {SAFE_Y_RANGE}")
    if not SAFE_Z_RANGE[0] <= z <= SAFE_Z_RANGE[1]:
        raise ValueError(f"Unsafe z: {z:.3f}, allowed range: {SAFE_Z_RANGE}")


def get_median_depth(depth_frame: rs.depth_frame, u: int, v: int, radius: int = 5) -> float:
    values: list[float] = []
    width = depth_frame.get_width()
    height = depth_frame.get_height()

    for y in range(max(0, v - radius), min(height, v + radius + 1)):
        for x in range(max(0, u - radius), min(width, u + radius + 1)):
            depth = depth_frame.get_distance(x, y)
            if depth > 0:
                values.append(depth)

    return float(np.median(values)) if values else 0.0


def get_bbox_depth(depth_frame: rs.depth_frame, bbox: tuple[int, int, int, int], u: int, v: int) -> float:
    depth = get_median_depth(depth_frame, u, v, radius=6)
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
            if sample > 0:
                values.append(sample)
    return float(np.median(values)) if values else 0.0


class YoloDetector:
    def __init__(
        self,
        backend: str,
        model_path: str,
        class_prompts: list[str],
        conf: float,
        iou: float,
        imgsz: int,
        device: str | None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency: ultralytics. Install with: "
                "python -m pip install ultralytics"
            ) from exc

        configure_ultralytics_paths(DEFAULT_WEIGHTS_DIR)

        self.backend = backend
        self.class_prompts = class_prompts
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

        if backend == "world":
            if has_clip_module():
                try:
                    from ultralytics import YOLOWorld

                    self.model = YOLOWorld(model_path)
                except (ImportError, AttributeError):
                    self.model = YOLO(model_path)
                if class_prompts:
                    self.model.set_classes(class_prompts)
            else:
                self.model = YOLO(model_path)
                if class_prompts:
                    print(
                        "Warning: local `clip` module is missing, so YOLO-World text prompts are disabled "
                        "to avoid an online install attempt."
                    )
        elif backend == "yolo11":
            self.model = YOLO(model_path)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def detect(self, color_image: np.ndarray) -> list[YoloCandidate]:
        kwargs = {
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
        allowed = {name.lower() for name in self.class_prompts}
        candidates: list[YoloCandidate] = []

        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            if allowed and label.lower() not in allowed:
                continue

            x1, y1, x2, y2 = [int(round(value)) for value in box.xyxy[0].tolist()]
            confidence = float(box.conf[0])
            candidates.append(YoloCandidate(label=label, confidence=confidence, bbox=(x1, y1, x2, y2)))

        return candidates


def choose_candidate(candidates: list[YoloCandidate], image_shape: tuple[int, int, int]) -> YoloCandidate | None:
    if not candidates:
        return None

    height, width = image_shape[:2]
    roi_x1 = int(width * 0.10)
    roi_x2 = int(width * 0.90)
    roi_y1 = int(height * 0.08)
    roi_y2 = int(height * 0.95)

    valid = []
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        u = (x1 + x2) // 2
        v = (y1 + y2) // 2
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area <= 0:
            continue
        if roi_x1 <= u <= roi_x2 and roi_y1 <= v <= roi_y2:
            valid.append(candidate)

    if not valid:
        return None
    return max(valid, key=lambda item: item.confidence)


def get_detection_from_frames(
    detector: YoloDetector,
    depth_frame: rs.depth_frame,
    color_image: np.ndarray,
) -> tuple[DetectionResult | None, list[YoloCandidate]]:
    candidates = detector.detect(color_image)
    selected = choose_candidate(candidates, color_image.shape)
    if selected is None:
        return None, candidates

    x1, y1, x2, y2 = selected.bbox
    u = int((x1 + x2) / 2)
    v = int((y1 + y2) / 2)
    depth_m = get_bbox_depth(depth_frame, selected.bbox, u, v)
    if depth_m <= 0:
        return None, candidates

    point_camera = deproject_pixel_to_point_custom(u, v, depth_m)
    point_robot = camera_to_robot(point_camera)
    above_pose = build_above_object_pose(point_robot)

    return (
        DetectionResult(
            label=selected.label,
            confidence=selected.confidence,
            pixel_u=u,
            pixel_v=v,
            depth_m=depth_m,
            point_camera=point_camera,
            point_robot=point_robot,
            above_pose=above_pose,
            bbox=selected.bbox,
        ),
        candidates,
    )


def draw_preview(
    color_image: np.ndarray,
    candidates: list[YoloCandidate],
    selected: DetectionResult | None,
) -> np.ndarray:
    preview = color_image.copy()

    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        color = (120, 120, 120)
        thickness = 1
        if selected is not None and candidate.bbox == selected.bbox:
            color = (0, 255, 0)
            thickness = 2
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            preview,
            f"{candidate.label} {candidate.confidence:.2f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if selected is None:
        cv2.putText(preview, "No target", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return preview

    u, v = selected.pixel_u, selected.pixel_v
    cv2.circle(preview, (u, v), 5, (0, 255, 255), -1)
    cv2.putText(preview, f"target={selected.label} depth={selected.depth_m:.3f}m", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(preview, f"P_camera={selected.point_camera.round(4).tolist()}m", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(preview, f"P_robot={selected.point_robot.round(4).tolist()}m", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(preview, f"above={np.array(selected.above_pose[:3]).round(4).tolist()}m", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(preview, "keys: P print, M move, Q quit", (20, COLOR_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return preview


def print_detection_result(result: DetectionResult) -> None:
    print("YOLO object detection result:")
    print(f"  label={result.label}, confidence={result.confidence:.3f}")
    print(f"  bbox={result.bbox}, pixel=({result.pixel_u}, {result.pixel_v}), depth={result.depth_m:.4f} m")
    print(f"  P_camera={result.point_camera.round(5).tolist()} m")
    print(f"  P_robot={result.point_robot.round(5).tolist()} m")
    print(f"  above_pose={[round(v, 5) for v in result.above_pose]}")


class RobotArmController:
    def __init__(self, ip: str, port: int, level: int = 3, mode: int = 2):
        from Robotic_Arm.rm_robot_interface import (
            RoboticArm,
            rm_inverse_kinematics_params_t,
            rm_thread_mode_e,
        )

        self.robot = RoboticArm(rm_thread_mode_e(mode))
        self._ik_params_type = rm_inverse_kinematics_params_t
        self.handle = None
        for attempt in range(1, 4):
            self.handle = self.robot.rm_create_robot_arm(ip, port, level)
            if self.handle.id != -1:
                break
            print(f"Connect attempt {attempt} failed, retrying...")
            time.sleep(1)
        if self.handle is None or self.handle.id == -1:
            raise RuntimeError("Failed to connect to the robot arm")
        print(f"Connected to robot arm, handle id: {self.handle.id}")
        self.ensure_motion_ready()

    def ensure_motion_ready(self) -> None:
        try:
            power_ret, power_state = self.robot.rm_get_arm_power_state()
            print(f"Arm power state: ret={power_ret}, state={power_state}")
            if power_state != 1:
                ret = self.robot.rm_set_arm_power(1)
                print(f"Set arm power on: ret={ret}")
        except Exception as exc:
            print(f"Warning: failed to query/set arm power: {exc}")

        try:
            mode_ret, run_mode = self.robot.rm_get_arm_run_mode()
            print(f"Arm run mode: ret={mode_ret}, mode={run_mode}")
            if run_mode != 1:
                ret = self.robot.rm_set_arm_run_mode(1)
                print(f"Set arm run mode to real: ret={ret}")
        except Exception as exc:
            print(f"Warning: failed to query/set arm run mode: {exc}")

    def _solve_pose_to_joints(self, pose: list[float]) -> list[float] | None:
        try:
            joint_ret, current_joints = self.robot.rm_get_joint_degree()
            print(f"Current joints query: ret={joint_ret}, joints={current_joints}")
            if joint_ret != 0:
                current_joints = [0.0] * 7
        except Exception as exc:
            print(f"Warning: failed to read current joints: {exc}")
            current_joints = [0.0] * 7

        current_joints = list(current_joints[:7])
        if len(current_joints) < 7:
            current_joints.extend([0.0] * (7 - len(current_joints)))

        try:
            params = self._ik_params_type(current_joints, pose, 1)
            ik_ret, ik_joints = self.robot.rm_algo_inverse_kinematics(params)
            print(f"IK result: ret={ik_ret}, joints={ik_joints}")
            if ik_ret == 0:
                return ik_joints
        except Exception as exc:
            print(f"Warning: IK solve failed: {exc}")

        return None

    def disconnect(self) -> None:
        result = self.robot.rm_delete_robot_arm()
        if result == 0:
            print("Disconnected from robot arm")
        else:
            print(f"Failed to disconnect, error code: {result}")

    def movej_pose(self, pose: list[float], speed: int = MOVE_SPEED) -> bool:
        ik_joints = self._solve_pose_to_joints(pose)
        if ik_joints is None:
            print(f"Refusing to move: target pose has no IK solution: {pose}")
            return False

        result = self.robot.rm_movej(ik_joints, speed, 0, 0, 1)
        if result != 0:
            print(f"Refusing to move: IK+movej failed, error code: {result}, pose: {pose}")
            return False

        print(f"Moved via IK+movej to pose: {pose}")
        return True


def move_to_above_pose(controller: RobotArmController | None, result: DetectionResult) -> bool:
    try:
        assert_pose_is_safe(result.above_pose)
    except ValueError as exc:
        print(f"Refusing to move: {exc}")
        return False
    if not ENABLE_ROBOT_MOTION or controller is None:
        print("Robot motion disabled.")
        return False
    return controller.movej_pose(result.above_pose, MOVE_SPEED)


def configure_ultralytics_paths(weights_dir: Path) -> None:
    weights_dir.mkdir(parents=True, exist_ok=True)
    (weights_dir / "clip").mkdir(parents=True, exist_ok=True)

    from ultralytics import utils as yolo_utils

    yolo_utils.SETTINGS.update({"weights_dir": str(weights_dir)})
    yolo_utils.WEIGHTS_DIR = weights_dir

    text_model_module = sys.modules.get("ultralytics.nn.text_model")
    if text_model_module is not None:
        text_model_module.WEIGHTS_DIR = weights_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO object detection + RealSense 3D localization + RealMan robot move.")
    parser.add_argument("--backend", choices=["world", "yolo11"], default="world")
    parser.add_argument("--model", default="", help="Default: models/yolov8s-worldv2.pt for world, yolo11n.pt for yolo11.")
    parser.add_argument("--classes", default="cup,box,pen", help="Comma-separated target labels. English prompts work best for YOLO-World.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="Ultralytics device, e.g. cpu, 0, cuda:0. Empty means auto.")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV windows and print target pose periodically.")
    parser.add_argument("--auto-move-once", action="store_true", help="Move once after the first safe detection, then exit.")
    parser.add_argument("--enable-motion", default=True,action="store_true", help="Enable robot motion. Default is detection and print only.")
    parser.add_argument("--no-motion", action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> None:
    global ENABLE_ROBOT_MOTION

    args = build_arg_parser().parse_args()
    ENABLE_ROBOT_MOTION = args.enable_motion and not args.no_motion

    model_path = args.model
    if not model_path:
        model_path = str(DEFAULT_WORLD_MODEL) if args.backend == "world" else "yolo11n.pt"

    if args.backend == "world" and not Path(model_path).exists():
        raise FileNotFoundError(f"YOLO-World model not found: {model_path}")

    class_prompts = parse_classes(args.classes)
    show_preview = bool(os.environ.get("DISPLAY")) and not args.headless
    auto_move_once = args.auto_move_once
    detector = YoloDetector(
        backend=args.backend,
        model_path=model_path,
        class_prompts=class_prompts,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device or None,
    )

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, DEPTH_FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)

    pipeline.start(config)
    align = rs.align(rs.stream.color)
    last_result: DetectionResult | None = None

    controller = None
    if ENABLE_ROBOT_MOTION:
        controller = RobotArmController(ROBOT_IP, ROBOT_PORT, ROBOT_LEVEL, ROBOT_THREAD_MODE)

    print(f"Running YOLO detection: backend={args.backend}, model={model_path}, classes={class_prompts}")
    if show_preview:
        print("Keys: P print pose, M move to above-object pose if enabled, Q quit")
    else:
        print("Headless mode: preview windows are disabled. Press Ctrl+C to quit.")
    if not ENABLE_ROBOT_MOTION:
        print("Robot motion disabled. Use --enable-motion to allow M/auto-move to command the arm.")
    if auto_move_once:
        print("auto-move-once: will move once after the first safe detection, then exit.")

    try:
        moved_once = False
        last_print_time = 0.0
        last_auto_attempt_time = 0.0
        while True:
            try:
                frames = pipeline.wait_for_frames(5000)
            except RuntimeError as exc:
                print(f"Waiting for RealSense frames: {exc}")
                continue

            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            result, candidates = get_detection_from_frames(detector, depth_frame, color_image)
            if result is not None:
                last_result = result

            if show_preview:
                preview = draw_preview(color_image, candidates, result)
                cv2.imshow("YOLO object robot pose", preview)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 0
                now = time.monotonic()
                if last_result is not None and now - last_print_time >= 1.0:
                    print_detection_result(last_result)
                    last_print_time = now

            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("p"), ord("P")) and last_result is not None:
                print_detection_result(last_result)
            if key in (ord("m"), ord("M")) and last_result is not None:
                move_to_above_pose(controller, last_result)
            if auto_move_once and last_result is not None and not moved_once:
                now = time.monotonic()
                if now - last_auto_attempt_time < 1.0:
                    continue
                last_auto_attempt_time = now
                if move_to_above_pose(controller, last_result):
                    moved_once = True
                    break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        pipeline.stop()
        if show_preview:
            cv2.destroyAllWindows()
        if controller is not None:
            time.sleep(0.2)
            controller.disconnect()


if __name__ == "__main__":
    main()




