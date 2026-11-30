from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


SCRIPT_DIR = Path(__file__).resolve().parent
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

ENABLE_ROBOT_MOTION = False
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
        [-0.08448935439314045, -0.995729940994775, 0.03719453724368467, 0.023269422538519463],
        [-0.9814045738207939, 0.08961458630107297, 0.16974771988369267, -0.5935617240433793],
        [-0.17235606017153957, -0.022161013709419176, -0.9847853969233681, 1.0827810103575124],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

COLOR_RANGES = {
    "red": [
        ((0, 80, 45), (12, 255, 255)),
        ((168, 80, 45), (180, 255, 255)),
    ],
    "orange": [((8, 80, 50), (24, 255, 255))],
    "yellow": [((18, 60, 60), (40, 255, 255))],
    "green": [((35, 45, 35), (90, 255, 255))],
    "cyan": [((80, 45, 45), (100, 255, 255))],
    "blue": [((95, 45, 35), (135, 255, 255))],
    "purple": [((125, 40, 35), (168, 255, 255))],
    "white": [((0, 0, 135), (180, 65, 255))],
    "black": [((0, 0, 0), (180, 255, 75))],
}


@dataclass(frozen=True)
class ColorCandidate:
    color_name: str
    area: float
    bbox: tuple[int, int, int, int]
    center_u: int
    center_v: int
    depth_m: float
    point_camera: np.ndarray
    point_robot: np.ndarray
    verify_pose: list[float]
    pre_approach_pose: list[float]
    low_approach_pose: list[float]
    grasp_pose: list[float]
    lift_pose: list[float]


def parse_csv(raw: str) -> list[str]:
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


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


def load_extrinsic(path: str) -> np.ndarray:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Extrinsic file not found: {p}")
    if p.suffix.lower() == ".npy":
        matrix = np.load(str(p))
    else:
        import json

        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            matrix = data.get("T_robot_camera") or data.get("T_ROBOT_CAMERA")
            if matrix is None:
                raise ValueError(f"JSON file has no T_robot_camera field: {p}")
        else:
            matrix = data
    matrix = np.array(matrix, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError(f"Extrinsic matrix must be 4x4, got {matrix.shape}")
    return matrix


def build_pose(point_robot: np.ndarray, z_offset: float) -> list[float]:
    x, y, z = point_robot.tolist()
    return [x, y, z + z_offset, GRASP_RX, GRASP_RY, GRASP_RZ]


def build_verify_pose(point_robot: np.ndarray) -> list[float]:
    return build_pose(point_robot, VERIFY_ABOVE_HEIGHT_M)


def build_pre_approach_pose(point_robot: np.ndarray) -> list[float]:
    return build_pose(point_robot, PRE_APPROACH_HEIGHT_M)


def build_low_approach_pose(point_robot: np.ndarray) -> list[float]:
    return build_pose(point_robot, LOW_APPROACH_HEIGHT_M)


def build_grasp_pose(point_robot: np.ndarray) -> list[float]:
    return build_pose(point_robot, GRASP_CLEARANCE_M)


def build_lift_pose(point_robot: np.ndarray) -> list[float]:
    return build_pose(point_robot, LIFT_HEIGHT_M)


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


def get_mask_depth(
    depth_frame: rs.depth_frame,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    u: int,
    v: int,
) -> float:
    x1, y1, x2, y2 = bbox
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height - 1, y2))

    values: list[float] = []
    roi_mask = mask[y1 : y2 + 1, x1 : x2 + 1]
    if roi_mask.size:
        ys, xs = np.where(roi_mask > 0)
        if len(xs):
            step = max(1, len(xs) // 500)
            for xx, yy in zip(xs[::step], ys[::step]):
                depth = depth_frame.get_distance(int(x1 + xx), int(y1 + yy))
                if 0.05 < depth < 2.5:
                    values.append(depth)

    if not values:
        depth = get_median_depth(depth_frame, u, v, radius=8)
        if depth > 0:
            return depth
    if not values:
        return 0.0

    arr = np.array(values, dtype=float)
    lo, hi = np.percentile(arr, [15, 85])
    trimmed = arr[(arr >= lo) & (arr <= hi)]
    return float(np.median(trimmed if len(trimmed) else arr))


def build_mask(hsv: np.ndarray, color_name: str) -> np.ndarray:
    ranges = COLOR_RANGES[color_name]
    mask = None
    for lower, upper in ranges:
        part = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def detect_color_blocks(
    color_image: np.ndarray,
    depth_frame: rs.depth_frame,
    allowed_colors: list[str],
    min_area: int,
    robot_z_offset: float = 0.0,
    table_z: float | None = None,
    block_height: float | None = None,
) -> list[ColorCandidate]:
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    candidates: list[ColorCandidate] = []

    for color_name in allowed_colors:
        if color_name not in COLOR_RANGES:
            continue
        mask = build_mask(hsv, color_name)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            moments = cv2.moments(contour)
            if abs(moments["m00"]) > 1e-6:
                u = int(round(moments["m10"] / moments["m00"]))
                v = int(round(moments["m01"] / moments["m00"]))
            else:
                u = int(x + w / 2)
                v = int(y + h / 2)
            contour_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1)
            contour_mask = cv2.erode(contour_mask, np.ones((3, 3), np.uint8), iterations=1)
            depth_m = get_mask_depth(depth_frame, contour_mask, (x, y, x + w, y + h), u, v)
            if depth_m <= 0:
                continue

            point_camera = deproject_pixel_to_point_custom(u, v, depth_m)
            point_robot = camera_to_robot(point_camera)
            if table_z is not None and block_height is not None:
                point_robot[2] = table_z + block_height
            point_robot[2] += robot_z_offset
            verify_pose = build_verify_pose(point_robot)
            pre_approach_pose = build_pre_approach_pose(point_robot)
            low_approach_pose = build_low_approach_pose(point_robot)
            grasp_pose = build_grasp_pose(point_robot)
            lift_pose = build_lift_pose(point_robot)
            candidates.append(
                ColorCandidate(
                    color_name=color_name,
                    area=float(area),
                    bbox=(x, y, x + w, y + h),
                    center_u=u,
                    center_v=v,
                    depth_m=depth_m,
                    point_camera=point_camera,
                    point_robot=point_robot,
                    verify_pose=verify_pose,
                    pre_approach_pose=pre_approach_pose,
                    low_approach_pose=low_approach_pose,
                    grasp_pose=grasp_pose,
                    lift_pose=lift_pose,
                )
            )

    return candidates


def choose_candidate(candidates: list[ColorCandidate], image_shape: tuple[int, int, int]) -> ColorCandidate | None:
    if not candidates:
        return None

    height, width = image_shape[:2]
    center_u = width / 2.0
    center_v = height / 2.0

    def score(candidate: ColorCandidate) -> tuple[float, float]:
        du = candidate.center_u - center_u
        dv = candidate.center_v - center_v
        distance = float(np.hypot(du, dv))
        return (candidate.area, -distance)

    return max(candidates, key=score)


def draw_preview(
    color_image: np.ndarray,
    candidates: list[ColorCandidate],
    selected: ColorCandidate | None,
    headless: bool,
) -> np.ndarray:
    preview = color_image.copy()

    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        color = (180, 180, 180)
        thickness = 1
        if selected is not None and candidate.bbox == selected.bbox:
            color = (0, 255, 0)
            thickness = 2
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            preview,
            f"{candidate.color_name} {candidate.area:.0f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if selected is None:
        cv2.putText(preview, "No block", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.circle(preview, (selected.center_u, selected.center_v), 5, (0, 255, 255), -1)
        cv2.putText(
            preview,
            f"target={selected.color_name} depth={selected.depth_m:.3f}m",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            preview,
            f"P_robot={selected.point_robot.round(4).tolist()}m",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    help_text = "keys: P print, G grasp, Q quit" if not headless else "headless mode"
    cv2.putText(
        preview,
        help_text,
        (20, COLOR_HEIGHT - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )
    return preview


def pose_safe_reason(pose: list[float]) -> str | None:
    x, y, z = pose[:3]
    if not SAFE_X_RANGE[0] <= x <= SAFE_X_RANGE[1]:
        return f"unsafe x={x:.4f}, allowed={SAFE_X_RANGE}"
    if not SAFE_Y_RANGE[0] <= y <= SAFE_Y_RANGE[1]:
        return f"unsafe y={y:.4f}, allowed={SAFE_Y_RANGE}"
    if not SAFE_Z_RANGE[0] <= z <= SAFE_Z_RANGE[1]:
        return f"unsafe z={z:.4f}, allowed={SAFE_Z_RANGE}"
    return None


def candidate_safe_reason(candidate: ColorCandidate, pick_mode: bool = True) -> str | None:
    poses = [("verify", candidate.verify_pose)]
    if pick_mode:
        poses.extend(
            [
                ("pre_approach", candidate.pre_approach_pose),
                ("low_approach", candidate.low_approach_pose),
                ("grasp", candidate.grasp_pose),
                ("lift", candidate.lift_pose),
            ]
        )
    for pose_name, pose in poses:
        reason = pose_safe_reason(pose)
        if reason:
            return f"{pose_name} pose {reason}"
    return None


def stable_candidate(
    history: list[ColorCandidate],
    required_frames: int,
    pixel_threshold: float,
    robot_threshold: float,
) -> ColorCandidate | None:
    if required_frames <= 1:
        return history[-1] if history else None
    if len(history) < required_frames:
        return None

    recent = history[-required_frames:]
    colors = {item.color_name for item in recent}
    if len(colors) != 1:
        return None

    pixels = np.array([[item.center_u, item.center_v] for item in recent], dtype=float)
    robots = np.array([item.point_robot for item in recent], dtype=float)
    pixel_spread = np.ptp(pixels, axis=0)
    robot_spread = np.ptp(robots, axis=0)

    if float(np.max(pixel_spread)) > pixel_threshold:
        return None
    if float(np.max(robot_spread)) > robot_threshold:
        return None
    latest = recent[-1]
    mean_pixel = np.mean(pixels, axis=0)
    mean_robot = np.mean(robots, axis=0)
    mean_camera = np.mean(np.array([item.point_camera for item in recent], dtype=float), axis=0)
    mean_depth = float(np.mean([item.depth_m for item in recent]))
    mean_area = float(np.mean([item.area for item in recent]))
    mean_robot[2] = latest.point_robot[2]
    return ColorCandidate(
        color_name=latest.color_name,
        area=mean_area,
        bbox=latest.bbox,
        center_u=int(round(mean_pixel[0])),
        center_v=int(round(mean_pixel[1])),
        depth_m=mean_depth,
        point_camera=mean_camera,
        point_robot=mean_robot,
        verify_pose=build_verify_pose(mean_robot),
        pre_approach_pose=build_pre_approach_pose(mean_robot),
        low_approach_pose=build_low_approach_pose(mean_robot),
        grasp_pose=build_grasp_pose(mean_robot),
        lift_pose=build_lift_pose(mean_robot),
    )


def print_candidate(candidate: ColorCandidate) -> None:
    print("Color block detection result:")
    print(f"  color={candidate.color_name}, area={candidate.area:.1f}")
    print(f"  bbox={candidate.bbox}, pixel=({candidate.center_u}, {candidate.center_v}), depth={candidate.depth_m:.4f} m")
    print(f"  P_camera={candidate.point_camera.round(5).tolist()} m")
    print(f"  P_robot={candidate.point_robot.round(5).tolist()} m")
    print(f"  verify_pose_3cm={[round(v, 5) for v in candidate.verify_pose]}")
    print(f"  pre_approach_pose={[round(v, 5) for v in candidate.pre_approach_pose]}")
    print(f"  low_approach_pose={[round(v, 5) for v in candidate.low_approach_pose]}")
    print(f"  grasp_pose={[round(v, 5) for v in candidate.grasp_pose]}")
    print(f"  lift_pose={[round(v, 5) for v in candidate.lift_pose]}")


class RobotArmController:
    def __init__(self, ip: str, port: int, level: int = 3, mode: int = 2, gripper_baudrate: int = 115200):
        self.robot = RoboticArm(rm_thread_mode_e(mode))
        self._ik_params_type = rm_inverse_kinematics_params_t
        self.handle = None
        self.gripper_baudrate = gripper_baudrate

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
        self.ensure_gripper_ready()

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

    def ensure_gripper_ready(self) -> None:
        try:
            ret = self.robot.rm_set_tool_voltage(3)
            print(f"Set tool voltage to 24V: ret={ret}")
        except Exception as exc:
            print(f"Warning: failed to set tool voltage: {exc}")

        try:
            ret = self.robot.rm_set_tool_rs485_mode(2, self.gripper_baudrate)
            print(f"Set tool RS485 gripper mode: ret={ret}, baudrate={self.gripper_baudrate}")
        except Exception as exc:
            print(f"Warning: failed to set tool RS485 gripper mode: {exc}")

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

    def gripper_state(self) -> None:
        try:
            ret, state = self.robot.rm_get_gripper_state()
            print(f"Gripper state: ret={ret}, state={state}")
        except Exception as exc:
            print(f"Warning: failed to query gripper state: {exc}")

    def execute_verify_above(self, target: ColorCandidate) -> bool:
        try:
            assert_pose_is_safe(target.verify_pose)
        except ValueError as exc:
            print(f"Refusing verify move: {exc}")
            return False
        if not ENABLE_ROBOT_MOTION:
            print("Robot motion disabled.")
            return False
        print("Moving to verification pose 3 cm above target. Measure horizontal error before any grasp test.")
        return self.movej_pose(target.verify_pose, max(6, MOVE_SPEED // 2))

    def execute_pick_and_lift(self, target: ColorCandidate) -> bool:
        for pose_name, pose in (
            ("pre_approach", target.pre_approach_pose),
            ("low_approach", target.low_approach_pose),
            ("grasp", target.grasp_pose),
            ("lift", target.lift_pose),
        ):
            try:
                assert_pose_is_safe(pose)
            except ValueError as exc:
                print(f"Refusing to move: {pose_name} pose unsafe: {exc}")
                return False

        if not ENABLE_ROBOT_MOTION:
            print("Robot motion disabled.")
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
        if not self.movej_pose(target.lift_pose, MOVE_SPEED):
            return False
        self.gripper_state()
        return True

    def disconnect(self) -> None:
        result = self.robot.rm_delete_robot_arm()
        if result == 0:
            print("Disconnected from robot arm")
        else:
            print(f"Failed to disconnect, error code: {result}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Color block detection + RealSense 3D localization + gripper pick demo.")
    parser.add_argument("--colors", default="red,yellow,green,blue,purple,white", help="Comma-separated color names to detect.")
    parser.add_argument("--extrinsic", default="", help="Optional .npy or JSON file containing T_robot_camera.")
    parser.add_argument("--robot-z-offset", type=float, default=0.0, help="Add this offset to detected robot z, in meters.")
    parser.add_argument("--table-z", type=float, default=None, help="Known table height in robot base frame. If set with --block-height, z uses table_z + block_height.")
    parser.add_argument("--block-height", type=float, default=None, help="Block height in meters, used with --table-z.")
    parser.add_argument("--verify-above-height", type=float, default=VERIFY_ABOVE_HEIGHT_M, help="Verification height above detected/top point, meters. Default 0.03.")
    parser.add_argument("--pre-approach-height", type=float, default=PRE_APPROACH_HEIGHT_M, help="High hover before descent, meters.")
    parser.add_argument("--low-approach-height", type=float, default=LOW_APPROACH_HEIGHT_M, help="Low hover before vertical descent, meters.")
    parser.add_argument("--grasp-clearance", type=float, default=GRASP_CLEARANCE_M, help="Grasp TCP clearance above block top, meters.")
    parser.add_argument("--allow-pick", action="store_true", help="Allow G/auto mode to descend and close the gripper. Without this, motion only verifies 3 cm above target.")
    parser.add_argument("--min-area", type=int, default=1500, help="Minimum contour area for a block.")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV windows and print target pose periodically.")
    parser.add_argument("--auto-pick-once", action="store_true", help="Pick one block after a stable safe detection, then exit.")
    parser.add_argument("--stable-frames", type=int, default=5, help="Consecutive detections required before auto picking.")
    parser.add_argument("--stable-pixel-threshold", type=float, default=8.0, help="Max center-pixel spread for stable auto picking.")
    parser.add_argument("--stable-robot-threshold", type=float, default=0.015, help="Max robot xyz spread in meters for stable auto picking.")
    parser.add_argument("--auto-attempt-interval", type=float, default=1.0, help="Seconds between automatic grasp attempts.")
    parser.add_argument("--enable-motion", action="store_true", help="Enable robot motion and gripper control.")
    parser.add_argument("--no-motion", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gripper-baudrate", type=int, default=115200, help="Tool RS485 baudrate for the gripper.")
    return parser


def main() -> None:
    global ENABLE_ROBOT_MOTION, T_ROBOT_CAMERA, VERIFY_ABOVE_HEIGHT_M, PRE_APPROACH_HEIGHT_M, LOW_APPROACH_HEIGHT_M, GRASP_CLEARANCE_M

    args = build_arg_parser().parse_args()
    ENABLE_ROBOT_MOTION = args.enable_motion and not args.no_motion
    VERIFY_ABOVE_HEIGHT_M = args.verify_above_height
    PRE_APPROACH_HEIGHT_M = args.pre_approach_height
    LOW_APPROACH_HEIGHT_M = args.low_approach_height
    GRASP_CLEARANCE_M = args.grasp_clearance

    if args.extrinsic:
        T_ROBOT_CAMERA = load_extrinsic(args.extrinsic)
        print(f"Loaded extrinsic from: {args.extrinsic}")
    else:
        print("Using built-in T_ROBOT_CAMERA from handeye_data/40_handeye_20260901_214350.")
    print(np.array2string(T_ROBOT_CAMERA, precision=6, suppress_small=False))

    allowed_colors = parse_csv(args.colors)
    show_preview = bool(os.environ.get("DISPLAY")) and not args.headless
    auto_pick_once = args.auto_pick_once

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, DEPTH_FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    controller = None
    if ENABLE_ROBOT_MOTION:
        controller = RobotArmController(ROBOT_IP, ROBOT_PORT, ROBOT_LEVEL, ROBOT_THREAD_MODE, args.gripper_baudrate)

    print(f"Running color block detection: colors={allowed_colors}")
    if show_preview:
        print("Keys: P print pose, G verify-above/pick, Q quit")
    else:
        print("Headless mode: preview windows are disabled. Press Ctrl+C to quit.")
    if not ENABLE_ROBOT_MOTION:
        print("Robot motion disabled. Use --enable-motion to allow grasping.")
        if auto_pick_once:
            print("Warning: --auto-pick-once was set, but it will not move unless --enable-motion is also set.")
    elif auto_pick_once and args.allow_pick:
        print("Robot motion enabled: automatic pick will wait for a stable target before moving.")
    elif auto_pick_once:
        print("Robot motion enabled: auto-pick-once will ONLY verify 3 cm above target unless --allow-pick is set.")
    if args.allow_pick and (args.table_z is None or args.block_height is None):
        raise ValueError("--allow-pick requires --table-z and --block-height so the script never uses noisy depth as grasp height.")
    if auto_pick_once:
        print("auto-pick-once: stable target action will run once, then exit.")

    last_result: ColorCandidate | None = None
    stable_result: ColorCandidate | None = None
    detection_history: list[ColorCandidate] = []
    last_print_time = 0.0
    last_auto_attempt_time = 0.0
    last_waiting_print_time = 0.0
    picked_once = False

    try:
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
            candidates = detect_color_blocks(
                color_image,
                depth_frame,
                allowed_colors,
                args.min_area,
                robot_z_offset=args.robot_z_offset,
                table_z=args.table_z,
                block_height=args.block_height,
            )
            selected = choose_candidate(candidates, color_image.shape)
            if selected is not None:
                last_result = selected
                detection_history.append(selected)
                max_history = max(1, args.stable_frames)
                detection_history = detection_history[-max_history:]
                stable_result = stable_candidate(
                    detection_history,
                    args.stable_frames,
                    args.stable_pixel_threshold,
                    args.stable_robot_threshold,
                )
            else:
                detection_history.clear()
                stable_result = None

            if show_preview:
                preview = draw_preview(color_image, candidates, selected, args.headless)
                cv2.imshow("Color block grasp", preview)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 0
                now = time.monotonic()
                if last_result is not None and now - last_print_time >= 1.0:
                    print_candidate(last_result)
                    last_print_time = now

            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("p"), ord("P")) and last_result is not None:
                print_candidate(last_result)
            if key in (ord("g"), ord("G")) and last_result is not None:
                if controller is not None:
                    if args.allow_pick:
                        controller.execute_pick_and_lift(last_result)
                    else:
                        controller.execute_verify_above(last_result)

            if auto_pick_once and not picked_once:
                now = time.monotonic()
                if stable_result is None:
                    if now - last_waiting_print_time >= 1.0:
                        print(f"Waiting for stable target: {len(detection_history)}/{args.stable_frames} frames")
                        last_waiting_print_time = now
                    continue
                safe_reason = candidate_safe_reason(stable_result, pick_mode=args.allow_pick)
                if safe_reason:
                    if now - last_waiting_print_time >= 1.0:
                        print(f"Stable target is unsafe, not picking: {safe_reason}")
                        print_candidate(stable_result)
                        last_waiting_print_time = now
                    continue
                if now - last_auto_attempt_time < args.auto_attempt_interval:
                    continue
                last_auto_attempt_time = now
                action = "automatic grasp" if args.allow_pick else "3 cm verification move"
                print(f"Stable safe target found. Starting {action}.")
                print_candidate(stable_result)
                if controller is not None:
                    ok = controller.execute_pick_and_lift(stable_result) if args.allow_pick else controller.execute_verify_above(stable_result)
                    if ok:
                        picked_once = True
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
