from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# -----------------------------
# User configuration
# -----------------------------

TARGET_COLOR = "red"  # red, green, blue, yellow

# Keep this False for first validation. Set True only after coordinates are verified.
ENABLE_ROBOT_MOTION = True

ROBOT_IP = "192.168.1.18"
ROBOT_PORT = 8080
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2
MOVE_SPEED = 15

# Robot end-effector orientation for vertical top-down approach.
GRASP_RX = 3.14
GRASP_RY = 0.0
GRASP_RZ = 0.0

# Move to this height above the detected object.
APPROACH_HEIGHT_M = 0.10

# Safety limits in robot/work frame, unit: meters.
SAFE_X_RANGE = (0.05, 0.75)
SAFE_Y_RANGE = (-0.60, 0.10)
SAFE_Z_RANGE = (0.02, 0.70)

# These intrinsics are calibrated for 640 x 480. Keep the RealSense stream
# resolution exactly the same as the calibration resolution.
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30
SHOW_PREVIEW = bool(os.environ.get("DISPLAY")) and os.environ.get("ROBOT_VISION_HEADLESS", "0") != "1"
AUTO_MOVE_ONCE = os.environ.get("ROBOT_VISION_AUTO_MOVE", "0").lower() in {"1", "true", "yes", "on"}
HEADLESS_PRINT_INTERVAL_SEC = 1.0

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

# Temporary extrinsic from camera frame to robot/work frame.
# P_robot = T_ROBOT_CAMERA @ [Xc, Yc, Zc, 1]

T_ROBOT_CAMERA = np.array(
    [
        [ 0.336228483, -0.925386122,  0.174959804, -0.041083675],
        [-0.934558697, -0.304879784,  0.183434889, -0.591831954],
        [-0.116406393, -0.225186240, -0.967336916,  0.738390942],
        [ 0.000000000,  0.000000000,  0.000000000,  1.000000000],
    ], 
    dtype=float
)


@dataclass(frozen=True)
class DetectionResult:
    pixel_u: int
    pixel_v: int
    depth_m: float
    point_camera: np.ndarray
    point_robot: np.ndarray
    above_pose: list[float]
    bbox: tuple[int, int, int, int]
    area: float


def deproject_pixel_to_point_custom(u: float, v: float, depth_m: float) -> np.ndarray:
    """Use ROS2-calibrated K/D instead of RealSense factory intrinsics."""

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


def print_detection_result(result: DetectionResult) -> None:
    print("Object detection result:")
    print(f"  pixel=({result.pixel_u}, {result.pixel_v}), depth={result.depth_m:.4f} m")
    print(f"  P_camera={result.point_camera.round(5).tolist()} m")
    print(f"  P_robot={result.point_robot.round(5).tolist()} m")
    print(f"  above_pose={[round(v, 5) for v in result.above_pose]}")


def move_to_above_pose(controller: RobotArmController | None, result: DetectionResult) -> bool:
    try:
        assert_pose_is_safe(result.above_pose)
    except ValueError as exc:
        print(f"Refusing to move: {exc}")
        return False
    if not ENABLE_ROBOT_MOTION or controller is None:
        print("Robot motion disabled. Set ENABLE_ROBOT_MOTION=True only after validation.")
        return False
    return controller.movej_p(result.above_pose, MOVE_SPEED)


def get_color_mask(color_image: np.ndarray, target_color: str) -> np.ndarray:
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

    if target_color == "red":
        lower1 = np.array([0, 120, 100])
        upper1 = np.array([8, 255, 255])
        lower2 = np.array([172, 120, 100])
        upper2 = np.array([180, 255, 255])
        mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    elif target_color == "green":
        mask = cv2.inRange(hsv, np.array([35, 80, 80]), np.array([85, 255, 255]))
    elif target_color == "blue":
        mask = cv2.inRange(hsv, np.array([100, 100, 80]), np.array([130, 255, 255]))
    elif target_color == "yellow":
        mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([35, 255, 255]))
    else:
        raise ValueError(f"Unsupported target color: {target_color}")

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def get_median_depth(depth_frame: rs.depth_frame, u: int, v: int, radius: int = 4) -> float:
    values: list[float] = []
    width = depth_frame.get_width()
    height = depth_frame.get_height()

    for y in range(max(0, v - radius), min(height, v + radius + 1)):
        for x in range(max(0, u - radius), min(width, u + radius + 1)):
            depth = depth_frame.get_distance(x, y)
            if depth > 0:
                values.append(depth)

    return float(np.median(values)) if values else 0.0


def detect_colored_object(color_image: np.ndarray, target_color: str) -> tuple[tuple[int, int, int, int, int, int, float] | None, np.ndarray]:
    height, width = color_image.shape[:2]

    # Limit detection to central work area to reduce background false positives.
    roi_x1 = int(width * 0.15)
    roi_x2 = int(width * 0.85)
    roi_y1 = int(height * 0.10)
    roi_y2 = int(height * 0.92)
    roi = color_image[roi_y1:roi_y2, roi_x1:roi_x2]

    mask_roi = get_color_mask(roi, target_color)
    contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[roi_y1:roi_y2, roi_x1:roi_x2] = mask_roi

    if not contours:
        return None, full_mask

    valid_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 300.0 < area < 30000.0:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / float(h)
        if 0.25 <= aspect <= 4.0:
            valid_contours.append(contour)

    if not valid_contours:
        return None, full_mask

    contour = max(valid_contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None, full_mask

    u_roi = int(moments["m10"] / moments["m00"])
    v_roi = int(moments["m01"] / moments["m00"])
    x_roi, y_roi, w, h = cv2.boundingRect(contour)

    u = u_roi + roi_x1
    v = v_roi + roi_y1
    x = x_roi + roi_x1
    y = y_roi + roi_y1
    return (u, v, x, y, w, h, area), full_mask


def get_detection_from_frames(depth_frame: rs.depth_frame, color_image: np.ndarray) -> tuple[DetectionResult | None, np.ndarray]:
    detected, mask = detect_colored_object(color_image, TARGET_COLOR)
    preview = color_image.copy()

    if detected is None:
        cv2.putText(preview, f"No {TARGET_COLOR} object", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        return None, mask

    u, v, bx, by, bw, bh, area = detected
    depth_m = get_median_depth(depth_frame, u, v, radius=5)
    if depth_m <= 0:
        cv2.putText(preview, "Invalid depth", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        return None, mask

    point_camera = deproject_pixel_to_point_custom(u, v, depth_m)
    point_robot = camera_to_robot(point_camera)
    above_pose = build_above_object_pose(point_robot)

    result = DetectionResult(
        pixel_u=u,
        pixel_v=v,
        depth_m=depth_m,
        point_camera=point_camera,
        point_robot=point_robot,
        above_pose=above_pose,
        bbox=(bx, by, bw, bh),
        area=area,
    )

    cv2.rectangle(preview, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
    cv2.circle(preview, (u, v), 5, (0, 255, 255), -1)
    cv2.putText(preview, f"pixel=({u},{v}) depth={depth_m:.3f}m", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(preview, f"P_camera=({point_camera[0]:.3f},{point_camera[1]:.3f},{point_camera[2]:.3f})m", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.putText(preview, f"P_robot=({point_robot[0]:.3f},{point_robot[1]:.3f},{point_robot[2]:.3f})m", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
    cv2.putText(preview, f"above=({above_pose[0]:.3f},{above_pose[1]:.3f},{above_pose[2]:.3f})m", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
    return result, mask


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

    def movej_p(self, pose: list[float], speed: int = MOVE_SPEED) -> bool:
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


def main() -> None:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, COLOR_FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)

    pipeline.start(config)
    align = rs.align(rs.stream.color)
    last_result: DetectionResult | None = None

    controller = None
    if ENABLE_ROBOT_MOTION:
        controller = RobotArmController(ROBOT_IP, ROBOT_PORT, ROBOT_LEVEL, ROBOT_THREAD_MODE)

    print("Running color-object detection with custom intrinsics and temporary extrinsic.")
    if SHOW_PREVIEW:
        print("Keys: p print pose, m move to above-object pose if enabled, q quit")
    else:
        print("Headless mode: no DISPLAY found, preview windows are disabled.")
        print("Press Ctrl+C to quit. Set ROBOT_VISION_AUTO_MOVE=1 to move once after the first safe detection.")
    if AUTO_MOVE_ONCE:
        print("ROBOT_VISION_AUTO_MOVE=1: will move once after the first safe detection, then exit.")

    try:
        moved_once = False
        last_print_time = 0.0
        last_auto_attempt_time = 0.0
        while True:
            try:
                frames = pipeline.wait_for_frames()
            except RuntimeError as exc:
                print(f"Waiting for RealSense frames: {exc}")
                continue
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            result, mask = get_detection_from_frames(depth_frame, color_image)
            if result is not None:
                last_result = result

            if SHOW_PREVIEW:
                # Rebuild preview for display because get_detection_from_frames keeps it local.
                result_for_preview, _ = get_detection_from_frames(depth_frame, color_image)
                if result_for_preview is not None:
                    last_result = result_for_preview
                    _, preview_mask = detect_colored_object(color_image, TARGET_COLOR)
                    preview = color_image.copy()
                    u, v = result_for_preview.pixel_u, result_for_preview.pixel_v
                    bx, by, bw, bh = result_for_preview.bbox
                    cv2.rectangle(preview, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                    cv2.circle(preview, (u, v), 5, (0, 255, 255), -1)
                    cv2.putText(preview, f"pixel=({u},{v}) depth={result_for_preview.depth_m:.3f}m", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                    cv2.putText(preview, f"P_camera={result_for_preview.point_camera.round(4).tolist()}m", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                    cv2.putText(preview, f"P_robot={result_for_preview.point_robot.round(4).tolist()}m", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    cv2.putText(preview, f"above={np.array(result_for_preview.above_pose[:3]).round(4).tolist()}m", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    cv2.putText(preview, "keys: p print, m move if enabled, q quit", (20, COLOR_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.imshow("color object robot pose", preview)
                    cv2.imshow("color mask", preview_mask)
                else:
                    cv2.imshow("color object robot pose", color_image)
                    cv2.imshow("color mask", mask)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 0
                now = time.monotonic()
                if last_result is not None and now - last_print_time >= HEADLESS_PRINT_INTERVAL_SEC:
                    print_detection_result(last_result)
                    last_print_time = now

            if key == ord("q"):
                break
            if key == ord("p") and last_result is not None:
                print_detection_result(last_result)
            if key == ord("m") and last_result is not None:
                move_to_above_pose(controller, last_result)
            if AUTO_MOVE_ONCE and last_result is not None and not moved_once:
                now = time.monotonic()
                if now - last_auto_attempt_time < HEADLESS_PRINT_INTERVAL_SEC:
                    continue
                last_auto_attempt_time = now
                if move_to_above_pose(controller, last_result):
                    moved_once = True
                    break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        pipeline.stop()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()
        if controller is not None:
            time.sleep(0.2)
            controller.disconnect()


if __name__ == "__main__":
    main()
