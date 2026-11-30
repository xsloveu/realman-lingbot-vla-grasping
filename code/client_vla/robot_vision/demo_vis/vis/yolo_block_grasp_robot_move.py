#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


SCRIPT_DIR = Path(__file__).resolve().parent
DEMO_VIS_DIR = SCRIPT_DIR.parent
MODELS_DIR = DEMO_VIS_DIR / "models"
DEFAULT_MODEL = MODELS_DIR / "best.pt"

WS_ROOT = SCRIPT_DIR.parents[2]
RM_API2_PYTHON = WS_ROOT / "tools" / "RM_API2" / "Python"
for path in (RM_API2_PYTHON, WS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from Robotic_Arm.rm_robot_interface import RoboticArm, rm_inverse_kinematics_params_t, rm_thread_mode_e


ROBOT_IP = "192.168.1.18"
ROBOT_PORT = 8080
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2
MOVE_SPEED = 15

COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30
DEPTH_FPS = 6

GRASP_RX = 3.14
GRASP_RY = 0.0
GRASP_RZ = 0.0
VERIFY_ABOVE_HEIGHT_M = 0.03
PRE_APPROACH_HEIGHT_M = 0.12
LOW_APPROACH_HEIGHT_M = 0.03
GRASP_CLEARANCE_M = 0.012
LIFT_HEIGHT_M = 0.14

SAFE_X_RANGE = (0.02682, 0.44073)
SAFE_Y_RANGE = (-0.42370, 0.01000)
SAFE_Z_RANGE = (0.02, 0.70)

CUSTOM_CAMERA_MATRIX = np.array(
    [
        [681.38854885293, 0.0, 330.9780572933537],
        [0.0, 694.9125928702474, 283.65866220138327],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

CUSTOM_DIST_COEFFS = np.array(
    [0.23689614306834572, -0.44815504581667875, 0.014896013451133375, 0.003279042541217016, 0.0],
    dtype=np.float64,
)

T_ROBOT_CAMERA = np.array(
    [
        [-0.08448935439314045, -0.995729940994775, 0.03719453724368467, 0.023269422538519463],
        [-0.9814045738207939, 0.08961458630107297, 0.16974771988369267, -0.5935617240433793],
        [-0.17235606017153957, -0.022161013709419176, -0.9847853969233681, 1.0827810103575124],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class YoloBox:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    mask: np.ndarray | None = None


@dataclass(frozen=True)
class BlockTarget:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    pixel_u: int
    pixel_v: int
    depth_m: float
    point_camera: np.ndarray
    point_robot: np.ndarray
    verify_pose: list[float]
    pre_approach_pose: list[float]
    low_approach_pose: list[float]
    grasp_pose: list[float]
    lift_pose: list[float]


def load_extrinsic(path: str) -> np.ndarray:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Extrinsic file not found: {p}")
    if p.suffix.lower() == ".npy":
        matrix = np.load(str(p))
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            matrix = data.get("T_robot_camera") or data.get("T_ROBOT_CAMERA")
            if matrix is None:
                raise ValueError(f"JSON file has no T_robot_camera field: {p}")
        else:
            matrix = data
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError(f"Extrinsic matrix must be 4x4, got {matrix.shape}")
    return matrix


def parse_csv(raw: str) -> list[str]:
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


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


def build_target_poses(point_robot: np.ndarray) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    return (
        build_pose(point_robot, VERIFY_ABOVE_HEIGHT_M),
        build_pose(point_robot, PRE_APPROACH_HEIGHT_M),
        build_pose(point_robot, LOW_APPROACH_HEIGHT_M),
        build_pose(point_robot, GRASP_CLEARANCE_M),
        build_pose(point_robot, LIFT_HEIGHT_M),
    )


def clamp_bbox(bbox: tuple[int, int, int, int], width: int, height: int, shrink: float = 0.18) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return x1, y1, x2, y2
    dx = int((x2 - x1) * shrink)
    dy = int((y2 - y1) * shrink)
    return x1 + dx, y1 + dy, x2 - dx, y2 - dy


def get_depth_from_region(depth_frame: rs.depth_frame, bbox: tuple[int, int, int, int], mask: np.ndarray | None) -> float:
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    x1, y1, x2, y2 = clamp_bbox(bbox, width, height)

    values: list[float] = []
    if mask is not None:
        roi_mask = mask[y1 : y2 + 1, x1 : x2 + 1]
        ys, xs = np.where(roi_mask > 0)
        if len(xs):
            step = max(1, len(xs) // 500)
            for xx, yy in zip(xs[::step], ys[::step]):
                d = float(depth_frame.get_distance(int(x1 + xx), int(y1 + yy)))
                if 0.05 < d < 2.5:
                    values.append(d)

    if not values:
        xs = np.linspace(x1, x2, num=max(3, min(12, x2 - x1 + 1)), dtype=int)
        ys = np.linspace(y1, y2, num=max(3, min(12, y2 - y1 + 1)), dtype=int)
        for yy in ys:
            for xx in xs:
                d = float(depth_frame.get_distance(int(xx), int(yy)))
                if 0.05 < d < 2.5:
                    values.append(d)

    if not values:
        return 0.0
    arr = np.array(values, dtype=float)
    lo, hi = np.percentile(arr, [15, 85])
    trimmed = arr[(arr >= lo) & (arr <= hi)]
    return float(np.median(trimmed if len(trimmed) else arr))


def center_from_box_or_mask(box: YoloBox) -> tuple[int, int]:
    if box.mask is not None and np.any(box.mask > 0):
        moments = cv2.moments(box.mask.astype(np.uint8))
        if abs(moments["m00"]) > 1e-6:
            return int(round(moments["m10"] / moments["m00"])), int(round(moments["m01"] / moments["m00"]))
    x1, y1, x2, y2 = box.bbox
    return int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))


class YoloBlockDetector:
    def __init__(self, model_path: str, conf: float, iou: float, imgsz: int, device: str | None, classes: list[str]):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Missing dependency: ultralytics. Install it in ros2_vla env first.") from exc
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.allowed_classes = {name.lower() for name in classes}
        print(f"Loaded YOLO model: {model_path}")
        print(f"Model classes: {self.model.names}")

    def detect(self, color_image: np.ndarray) -> list[YoloBox]:
        kwargs = {"source": color_image, "conf": self.conf, "iou": self.iou, "imgsz": self.imgsz, "verbose": False}
        if self.device:
            kwargs["device"] = self.device
        results = self.model.predict(**kwargs)
        if not results:
            return []

        result = results[0]
        names = result.names or getattr(self.model, "names", {})
        boxes: list[YoloBox] = []
        masks = None
        if getattr(result, "masks", None) is not None and result.masks is not None:
            masks = result.masks.data.cpu().numpy()

        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            if self.allowed_classes and label.lower() not in self.allowed_classes:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            mask = None
            if masks is not None and i < len(masks):
                mask = (cv2.resize(masks[i], (color_image.shape[1], color_image.shape[0])) > 0.5).astype(np.uint8) * 255
            boxes.append(YoloBox(label=label, confidence=float(box.conf[0]), bbox=(x1, y1, x2, y2), mask=mask))
        return boxes


def choose_box(boxes: list[YoloBox], image_shape: tuple[int, int, int]) -> YoloBox | None:
    if not boxes:
        return None
    height, width = image_shape[:2]
    cx, cy = width / 2.0, height / 2.0
    valid = []
    for box in boxes:
        x1, y1, x2, y2 = box.bbox
        u, v = center_from_box_or_mask(box)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area <= 0:
            continue
        if width * 0.05 <= u <= width * 0.95 and height * 0.05 <= v <= height * 0.95:
            valid.append(box)
    if not valid:
        return None
    return max(valid, key=lambda b: (b.confidence, -np.hypot(center_from_box_or_mask(b)[0] - cx, center_from_box_or_mask(b)[1] - cy)))


def build_block_target(
    box: YoloBox,
    depth_frame: rs.depth_frame,
    table_z: float | None,
    block_height: float | None,
    robot_z_offset: float,
) -> BlockTarget | None:
    u, v = center_from_box_or_mask(box)
    depth_m = get_depth_from_region(depth_frame, box.bbox, box.mask)
    if depth_m <= 0:
        return None
    point_camera = deproject_pixel_to_point_custom(u, v, depth_m)
    point_robot = camera_to_robot(point_camera)
    if table_z is not None and block_height is not None:
        point_robot[2] = table_z + block_height
    point_robot[2] += robot_z_offset
    verify_pose, pre_pose, low_pose, grasp_pose, lift_pose = build_target_poses(point_robot)
    return BlockTarget(
        label=box.label,
        confidence=box.confidence,
        bbox=box.bbox,
        pixel_u=u,
        pixel_v=v,
        depth_m=depth_m,
        point_camera=point_camera,
        point_robot=point_robot,
        verify_pose=verify_pose,
        pre_approach_pose=pre_pose,
        low_approach_pose=low_pose,
        grasp_pose=grasp_pose,
        lift_pose=lift_pose,
    )


def stable_target(history: list[BlockTarget], required_frames: int, pixel_threshold: float, robot_threshold: float) -> BlockTarget | None:
    if len(history) < required_frames:
        return None
    recent = history[-required_frames:]
    labels = {item.label for item in recent}
    if len(labels) != 1:
        return None
    pixels = np.array([[item.pixel_u, item.pixel_v] for item in recent], dtype=float)
    robots = np.array([item.point_robot for item in recent], dtype=float)
    if float(np.max(np.ptp(pixels, axis=0))) > pixel_threshold:
        return None
    if float(np.max(np.ptp(robots, axis=0))) > robot_threshold:
        return None
    last = recent[-1]
    mean_pixel = np.mean(pixels, axis=0)
    mean_robot = np.mean(robots, axis=0)
    mean_robot[2] = last.point_robot[2]
    mean_camera = np.mean(np.array([item.point_camera for item in recent], dtype=float), axis=0)
    verify_pose, pre_pose, low_pose, grasp_pose, lift_pose = build_target_poses(mean_robot)
    return BlockTarget(
        label=last.label,
        confidence=float(np.mean([item.confidence for item in recent])),
        bbox=last.bbox,
        pixel_u=int(round(mean_pixel[0])),
        pixel_v=int(round(mean_pixel[1])),
        depth_m=float(np.mean([item.depth_m for item in recent])),
        point_camera=mean_camera,
        point_robot=mean_robot,
        verify_pose=verify_pose,
        pre_approach_pose=pre_pose,
        low_approach_pose=low_pose,
        grasp_pose=grasp_pose,
        lift_pose=lift_pose,
    )


def pose_safe_reason(pose: list[float]) -> str | None:
    x, y, z = pose[:3]
    if not SAFE_X_RANGE[0] <= x <= SAFE_X_RANGE[1]:
        return f"unsafe x={x:.4f}, allowed={SAFE_X_RANGE}"
    if not SAFE_Y_RANGE[0] <= y <= SAFE_Y_RANGE[1]:
        return f"unsafe y={y:.4f}, allowed={SAFE_Y_RANGE}"
    if not SAFE_Z_RANGE[0] <= z <= SAFE_Z_RANGE[1]:
        return f"unsafe z={z:.4f}, allowed={SAFE_Z_RANGE}"
    return None


def target_safe_reason(target: BlockTarget, pick_mode: bool) -> str | None:
    poses = [("verify", target.verify_pose)]
    if pick_mode:
        poses += [
            ("pre_approach", target.pre_approach_pose),
            ("low_approach", target.low_approach_pose),
            ("grasp", target.grasp_pose),
            ("lift", target.lift_pose),
        ]
    for name, pose in poses:
        reason = pose_safe_reason(pose)
        if reason:
            return f"{name} pose {reason}"
    return None


def print_target(target: BlockTarget) -> None:
    print("YOLO block detection result:")
    print(f"  label={target.label}, conf={target.confidence:.3f}, bbox={target.bbox}")
    print(f"  pixel=({target.pixel_u}, {target.pixel_v}), depth={target.depth_m:.4f} m")
    print(f"  P_camera={target.point_camera.round(5).tolist()} m")
    print(f"  P_robot={target.point_robot.round(5).tolist()} m")
    print(f"  verify_pose_3cm={[round(v, 5) for v in target.verify_pose]}")
    print(f"  pre_approach_pose={[round(v, 5) for v in target.pre_approach_pose]}")
    print(f"  low_approach_pose={[round(v, 5) for v in target.low_approach_pose]}")
    print(f"  grasp_pose={[round(v, 5) for v in target.grasp_pose]}")
    print(f"  lift_pose={[round(v, 5) for v in target.lift_pose]}")


class RobotArmController:
    def __init__(self, ip: str, port: int, level: int = 3, mode: int = 2, gripper_baudrate: int = 115200):
        self.robot = RoboticArm(rm_thread_mode_e(mode))
        self._ik_params_type = rm_inverse_kinematics_params_t
        self.gripper_baudrate = gripper_baudrate
        self.handle = self.robot.rm_create_robot_arm(ip, port, level)
        if self.handle.id == -1:
            raise RuntimeError("Failed to connect to robot arm")
        print(f"Connected to robot arm, handle id: {self.handle.id}")
        self.ensure_gripper_ready()

    def ensure_gripper_ready(self) -> None:
        for desc, fn in (
            ("set tool voltage", lambda: self.robot.rm_set_tool_voltage(3)),
            ("set tool RS485 gripper mode", lambda: self.robot.rm_set_tool_rs485_mode(2, self.gripper_baudrate)),
        ):
            try:
                print(f"{desc}: ret={fn()}")
            except Exception as exc:
                print(f"Warning: failed to {desc}: {exc}")

    def _solve_pose_to_joints(self, pose: list[float]) -> list[float] | None:
        try:
            joint_ret, current_joints = self.robot.rm_get_joint_degree()
            if joint_ret != 0:
                current_joints = [0.0] * 7
        except Exception:
            current_joints = [0.0] * 7
        current_joints = list(current_joints[:7])
        current_joints += [0.0] * max(0, 7 - len(current_joints))
        try:
            params = self._ik_params_type(current_joints, pose, 1)
            ik_ret, ik_joints = self.robot.rm_algo_inverse_kinematics(params)
            print(f"IK result: ret={ik_ret}, joints={ik_joints}")
            return ik_joints if ik_ret == 0 else None
        except Exception as exc:
            print(f"Warning: IK solve failed: {exc}")
            return None

    def movej_pose(self, pose: list[float], speed: int) -> bool:
        joints = self._solve_pose_to_joints(pose)
        if joints is None:
            print(f"Refusing to move: no IK solution for pose {pose}")
            return False
        ret = self.robot.rm_movej(joints, speed, 0, 0, 1)
        print(f"movej ret={ret}, pose={pose}")
        return ret == 0

    def open_gripper(self) -> bool:
        try:
            ret = self.robot.rm_set_gripper_release(500, True, 8000)
            print(f"Open gripper: ret={ret}")
            return ret == 0
        except Exception as exc:
            print(f"Warning: open gripper failed: {exc}")
            return False

    def close_gripper(self) -> bool:
        try:
            ret = self.robot.rm_set_gripper_pick(300, 220, True, 8000)
            print(f"Close gripper: ret={ret}")
            return ret == 0
        except Exception as exc:
            print(f"Warning: close gripper failed: {exc}")
            return False

    def execute_verify_above(self, target: BlockTarget) -> bool:
        reason = pose_safe_reason(target.verify_pose)
        if reason:
            print(f"Refusing verify move: {reason}")
            return False
        print("Moving to verification pose 3 cm above target. Measure horizontal error before grasping.")
        return self.movej_pose(target.verify_pose, max(6, MOVE_SPEED // 2))

    def execute_pick_and_lift(self, target: BlockTarget) -> bool:
        for name, pose in (
            ("pre_approach", target.pre_approach_pose),
            ("low_approach", target.low_approach_pose),
            ("grasp", target.grasp_pose),
            ("lift", target.lift_pose),
        ):
            reason = pose_safe_reason(pose)
            if reason:
                print(f"Refusing pick: {name} {reason}")
                return False
        if not self.movej_pose(target.pre_approach_pose, MOVE_SPEED):
            return False
        time.sleep(0.3)
        self.open_gripper()
        time.sleep(0.2)
        if not self.movej_pose(target.low_approach_pose, max(8, MOVE_SPEED // 2)):
            return False
        time.sleep(0.2)
        if not self.movej_pose(target.grasp_pose, max(5, MOVE_SPEED // 3)):
            return False
        time.sleep(0.2)
        if not self.close_gripper():
            return False
        time.sleep(0.5)
        return self.movej_pose(target.lift_pose, MOVE_SPEED)

    def disconnect(self) -> None:
        try:
            ret = self.robot.rm_delete_robot_arm()
            print(f"Disconnected robot arm: ret={ret}")
        except Exception as exc:
            print(f"Warning: disconnect failed: {exc}")


def draw_preview(color_image: np.ndarray, boxes: list[YoloBox], target: BlockTarget | None) -> np.ndarray:
    preview = color_image.copy()
    for box in boxes:
        x1, y1, x2, y2 = box.bbox
        color = (0, 255, 0) if target is not None and target.bbox == box.bbox else (160, 160, 160)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
        cv2.putText(preview, f"{box.label} {box.confidence:.2f}", (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    if target is None:
        cv2.putText(preview, "No YOLO block", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.circle(preview, (target.pixel_u, target.pixel_v), 5, (0, 255, 255), -1)
        cv2.putText(preview, f"target={target.label} depth={target.depth_m:.3f}m", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        cv2.putText(preview, f"P_robot={target.point_robot.round(4).tolist()}m", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(preview, f"verify={np.array(target.verify_pose[:3]).round(4).tolist()}m", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(preview, "keys: P print, G verify/pick, S save, Q quit", (20, COLOR_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return preview


def append_ledger(path: Path, target: BlockTarget, action: str, success: bool | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "label", "conf", "pixel_u", "pixel_v", "depth_m", "robot_x", "robot_y", "robot_z", "action", "success"])
        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            target.label,
            f"{target.confidence:.4f}",
            target.pixel_u,
            target.pixel_v,
            f"{target.depth_m:.5f}",
            f"{target.point_robot[0]:.5f}",
            f"{target.point_robot[1]:.5f}",
            f"{target.point_robot[2]:.5f}",
            action,
            "" if success is None else int(success),
        ])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO block detection + RealSense 3D localization + safe RM robot verification/pick.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--classes", default="", help="Comma-separated class names to keep. Empty means all model classes.")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="YOLO device, e.g. 0, cpu. Empty lets ultralytics decide.")
    parser.add_argument("--extrinsic", default="", help="Optional .npy or JSON containing T_robot_camera.")
    parser.add_argument("--table-z", type=float, default=None)
    parser.add_argument("--block-height", type=float, default=None)
    parser.add_argument("--robot-z-offset", type=float, default=0.0)
    parser.add_argument("--verify-above-height", type=float, default=VERIFY_ABOVE_HEIGHT_M)
    parser.add_argument("--pre-approach-height", type=float, default=PRE_APPROACH_HEIGHT_M)
    parser.add_argument("--low-approach-height", type=float, default=LOW_APPROACH_HEIGHT_M)
    parser.add_argument("--grasp-clearance", type=float, default=GRASP_CLEARANCE_M)
    parser.add_argument("--stable-frames", type=int, default=8)
    parser.add_argument("--stable-pixel-threshold", type=float, default=8.0)
    parser.add_argument("--stable-robot-threshold", type=float, default=0.01)
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--allow-pick", action="store_true", help="Without this, G/auto only moves to 3 cm above target.")
    parser.add_argument("--auto-pick-once", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--ledger", default=str(SCRIPT_DIR / "handeye_data" / "yolo_block_grasp_ledger.csv"))
    parser.add_argument("--save-dir", default=str(SCRIPT_DIR / "yolo_block_frames"))
    parser.add_argument("--gripper-baudrate", type=int, default=115200)
    return parser


def main() -> None:
    global T_ROBOT_CAMERA, VERIFY_ABOVE_HEIGHT_M, PRE_APPROACH_HEIGHT_M, LOW_APPROACH_HEIGHT_M, GRASP_CLEARANCE_M
    args = build_parser().parse_args()

    VERIFY_ABOVE_HEIGHT_M = args.verify_above_height
    PRE_APPROACH_HEIGHT_M = args.pre_approach_height
    LOW_APPROACH_HEIGHT_M = args.low_approach_height
    GRASP_CLEARANCE_M = args.grasp_clearance

    if args.extrinsic:
        T_ROBOT_CAMERA = load_extrinsic(args.extrinsic)
        print(f"Loaded extrinsic: {args.extrinsic}")
    else:
        print("Using built-in T_ROBOT_CAMERA from handeye_data/40_handeye_20260901_214350.")
    print(np.array2string(T_ROBOT_CAMERA, precision=6, suppress_small=False))

    if args.allow_pick and (args.table_z is None or args.block_height is None):
        raise ValueError("--allow-pick requires --table-z and --block-height to avoid touching the table.")

    detector = YoloBlockDetector(args.model, args.conf, args.iou, args.imgsz, args.device or None, parse_csv(args.classes))

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, DEPTH_FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    controller = None
    if args.enable_motion:
        controller = RobotArmController(ROBOT_IP, ROBOT_PORT, ROBOT_LEVEL, ROBOT_THREAD_MODE, args.gripper_baudrate)
    elif args.auto_pick_once:
        print("Warning: --auto-pick-once will not move unless --enable-motion is set.")

    print("Safety mode: G/auto verifies 3 cm above target unless --allow-pick is set.")
    if args.allow_pick:
        print(f"Pick mode enabled: table_z={args.table_z}, block_height={args.block_height}, grasp_clearance={GRASP_CLEARANCE_M}")

    show_preview = bool(os.environ.get("DISPLAY")) and not args.headless
    history: list[BlockTarget] = []
    last_target: BlockTarget | None = None
    last_print = 0.0
    picked_once = False

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(5000)
            except RuntimeError as exc:
                print(f"Waiting for RealSense frames: {exc}")
                continue
            frames = align.process(frames)
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            boxes = detector.detect(color_image)
            selected_box = choose_box(boxes, color_image.shape)
            target = build_block_target(selected_box, depth_frame, args.table_z, args.block_height, args.robot_z_offset) if selected_box else None

            if target is not None:
                last_target = target
                history.append(target)
                history = history[-max(1, args.stable_frames):]
                target = stable_target(history, args.stable_frames, args.stable_pixel_threshold, args.stable_robot_threshold) or target
            else:
                history.clear()

            if show_preview:
                preview = draw_preview(color_image, boxes, target)
                cv2.imshow("YOLO block grasp", preview)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 0
                now = time.monotonic()
                if last_target is not None and now - last_print >= 1.0:
                    print_target(last_target)
                    last_print = now

            action_target = target or last_target
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("p"), ord("P")) and action_target is not None:
                print_target(action_target)
            if key in (ord("s"), ord("S")):
                Path(args.save_dir).mkdir(parents=True, exist_ok=True)
                out = Path(args.save_dir) / f"yolo_block_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(out), draw_preview(color_image, boxes, action_target))
                print(f"Saved frame: {out}")
            if key in (ord("g"), ord("G")) and action_target is not None and controller is not None:
                reason = target_safe_reason(action_target, pick_mode=args.allow_pick)
                if reason:
                    print(f"Refusing motion: {reason}")
                else:
                    ok = controller.execute_pick_and_lift(action_target) if args.allow_pick else controller.execute_verify_above(action_target)
                    append_ledger(Path(args.ledger), action_target, "pick" if args.allow_pick else "verify_3cm", ok)

            if args.auto_pick_once and not picked_once and action_target is not None and controller is not None:
                stable = stable_target(history, args.stable_frames, args.stable_pixel_threshold, args.stable_robot_threshold)
                if stable is None:
                    continue
                reason = target_safe_reason(stable, pick_mode=args.allow_pick)
                if reason:
                    print(f"Stable target unsafe: {reason}")
                    continue
                print_target(stable)
                ok = controller.execute_pick_and_lift(stable) if args.allow_pick else controller.execute_verify_above(stable)
                append_ledger(Path(args.ledger), stable, "pick" if args.allow_pick else "verify_3cm", ok)
                if ok:
                    picked_once = True
                    break
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        try:
            pipeline.stop()
        except Exception:
            pass
        if show_preview:
            cv2.destroyAllWindows()
        if controller is not None:
            time.sleep(0.2)
            controller.disconnect()


if __name__ == "__main__":
    main()
