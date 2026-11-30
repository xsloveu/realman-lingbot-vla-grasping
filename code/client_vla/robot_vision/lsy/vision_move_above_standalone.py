"""
使用 RealSense 检测一个有颜色的物体，并让机械臂移动到该物体上方。

这个脚本把第一阶段流程保持得尽量简单：
1. 在彩色图像中检测一个有颜色的物体。
2. 读取该物体中心点处的对齐深度。
3. 将像素坐标 + 深度值转换为相机坐标系下的三维点。
4. 将相机坐标系下的点转换为机械臂基坐标系下的点。
5. 只移动到物体上方的预抓取位姿。

在启用机械臂运动之前，需要先把 T_BASE_CAMERA 替换为你标定得到的
“相机坐标系到机械臂基坐标系”的变换矩阵，并且将 ENABLE_ROBOT_MOTION 设置为 True。
"""


from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Robotic_Arm.rm_robot_interface import (  # noqa: E402
    RoboticArm,
    rm_api_version,
    rm_thread_mode_e,
)


# -----------------------------
# User configuration
# -----------------------------

ROBOT_IP = "192.168.1.18"
ROBOT_PORT = 8080
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2

TARGET_COLOR = "red"

# Keep this False until T_BASE_CAMERA is calibrated and safety limits are checked.
ENABLE_ROBOT_MOTION = False

# Robot end-effector orientation for vertical top-down approach.
GRASP_RX = 3.14
GRASP_RY = 0.0
GRASP_RZ = 0.0

# Move to this height above the detected object.
APPROACH_HEIGHT_M = 0.08

MOVE_SPEED = 15

# Safety limits in robot base frame. Adjust to your real workcell before motion.
SAFE_X_RANGE = (0.10, 0.70)
SAFE_Y_RANGE = (-0.45, 0.45)
SAFE_Z_RANGE = (0.05, 0.60)

# TODO: Replace this with your calibrated T_base_camera.
# This matrix maps a homogeneous camera point [Xc, Yc, Zc, 1] to
# robot-base coordinates [Xb, Yb, Zb, 1].
T_BASE_CAMERA = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class DetectionResult:
    pixel_u: int
    pixel_v: int
    depth_m: float
    point_camera: np.ndarray
    bbox: tuple[int, int, int, int]
    area: float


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

    if not values:
        return 0.0

    return float(np.median(values))


def detect_colored_object(color_image: np.ndarray, target_color: str) -> tuple[tuple[int, int, int, int, float] | None, np.ndarray]:
    height, width = color_image.shape[:2]

    # Limit detection to the central work area to avoid people/background.
    roi_x1 = int(width * 0.20)
    roi_x2 = int(width * 0.80)
    roi_y1 = int(height * 0.20)
    roi_y2 = int(height * 0.90)
    roi = color_image[roi_y1:roi_y2, roi_x1:roi_x2]

    mask_roi = get_color_mask(roi, target_color)
    contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        full_mask = np.zeros((height, width), dtype=np.uint8)
        full_mask[roi_y1:roi_y2, roi_x1:roi_x2] = mask_roi
        return None, full_mask

    valid_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 500.0 < area < 12000.0:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / float(h)
        if 0.4 <= aspect <= 2.5:
            valid_contours.append(contour)

    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[roi_y1:roi_y2, roi_x1:roi_x2] = mask_roi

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


def get_object_point_camera(
    target_color: str = TARGET_COLOR,
    sample_count: int = 8,
    preview: bool = True,
) -> DetectionResult:
    """Detect the object and return its 3D point in the camera frame."""

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    pipeline.start(config)
    align = rs.align(rs.stream.color)

    samples: list[DetectionResult] = []

    try:
        while len(samples) < sample_count:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            detected, mask = detect_colored_object(color_image, target_color)

            if detected is not None:
                u, v, bx, by, bw, bh, area = detected
                depth_m = get_median_depth(depth_frame, u, v, radius=4)

                if depth_m > 0:
                    intrinsics = color_frame.profile.as_video_stream_profile().get_intrinsics()
                    point_camera = np.array(
                        rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth_m),
                        dtype=float,
                    )

                    result = DetectionResult(
                        pixel_u=u,
                        pixel_v=v,
                        depth_m=depth_m,
                        point_camera=point_camera,
                        bbox=(bx, by, bw, bh),
                        area=area,
                    )
                    samples.append(result)

                    cv2.rectangle(color_image, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                    cv2.circle(color_image, (u, v), 5, (0, 255, 0), -1)
                    cv2.putText(
                        color_image,
                        f"camera=({point_camera[0]:.3f},{point_camera[1]:.3f},{point_camera[2]:.3f})m",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

            if preview:
                cv2.imshow("color detection", color_image)
                cv2.imshow("color mask", mask)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt

        points = np.array([sample.point_camera for sample in samples])
        median_point = np.median(points, axis=0)
        last = samples[-1]

        return DetectionResult(
            pixel_u=last.pixel_u,
            pixel_v=last.pixel_v,
            depth_m=float(np.median([sample.depth_m for sample in samples])),
            point_camera=median_point,
            bbox=last.bbox,
            area=last.area,
        )

    finally:
        pipeline.stop()
        if preview:
            cv2.destroyAllWindows()


def camera_to_base(point_camera: np.ndarray) -> np.ndarray:
    point_h = np.array([point_camera[0], point_camera[1], point_camera[2], 1.0], dtype=float)
    point_base_h = T_BASE_CAMERA @ point_h
    return point_base_h[:3]


def build_above_object_pose(point_base: np.ndarray) -> list[float]:
    x, y, z = point_base.tolist()
    return [x, y, z + APPROACH_HEIGHT_M, GRASP_RX, GRASP_RY, GRASP_RZ]


def assert_pose_is_safe(pose: list[float]) -> None:
    x, y, z = pose[:3]
    if not SAFE_X_RANGE[0] <= x <= SAFE_X_RANGE[1]:
        raise ValueError(f"Unsafe x: {x:.3f}, allowed range: {SAFE_X_RANGE}")
    if not SAFE_Y_RANGE[0] <= y <= SAFE_Y_RANGE[1]:
        raise ValueError(f"Unsafe y: {y:.3f}, allowed range: {SAFE_Y_RANGE}")
    if not SAFE_Z_RANGE[0] <= z <= SAFE_Z_RANGE[1]:
        raise ValueError(f"Unsafe z: {z:.3f}, allowed range: {SAFE_Z_RANGE}")


class RobotArmController:
    def __init__(self, ip: str, port: int, level: int = 3, mode: int = 2):
        self.robot = RoboticArm(rm_thread_mode_e(mode))
        self.handle = self.robot.rm_create_robot_arm(ip, port, level)
        if self.handle.id == -1:
            raise RuntimeError("Failed to connect to the robot arm")
        print(f"Connected to robot arm, handle id: {self.handle.id}")

    def disconnect(self) -> None:
        result = self.robot.rm_delete_robot_arm()
        if result == 0:
            print("Disconnected from robot arm")
        else:
            print(f"Failed to disconnect, error code: {result}")

    def movej_p(self, pose: list[float], speed: int = MOVE_SPEED) -> None:
        result = self.robot.rm_movej_p(pose, speed, 0, 0, 1)
        if result != 0:
            raise RuntimeError(f"rm_movej_p failed, error code: {result}, pose: {pose}")
        print(f"Moved to pose: {pose}")


def main() -> None:
    print(f"RealMan API version: {rm_api_version()}")
    print("Detecting object...")

    detection = get_object_point_camera(target_color=TARGET_COLOR, sample_count=8, preview=True)
    print(
        "Object in camera frame: "
        f"pixel=({detection.pixel_u}, {detection.pixel_v}), "
        f"depth={detection.depth_m:.3f} m, "
        f"point={detection.point_camera.round(4).tolist()}"
    )

    point_base = camera_to_base(detection.point_camera)
    above_pose = build_above_object_pose(point_base)

    print(f"Object in robot base frame: {point_base.round(4).tolist()}")
    print(f"Above-object pose: {[round(v, 4) for v in above_pose]}")

    # assert_pose_is_safe(above_pose)

    if not ENABLE_ROBOT_MOTION:
        print(
            "Robot motion is disabled. Set ENABLE_ROBOT_MOTION=True only after "
            "T_BASE_CAMERA is calibrated and the printed pose is safe."
        )
        return

    controller = RobotArmController(
        ROBOT_IP,
        ROBOT_PORT,
        ROBOT_LEVEL,
        ROBOT_THREAD_MODE,
    )
    try:
        time.sleep(0.5)
        controller.movej_p(above_pose, MOVE_SPEED)
    finally:
        controller.disconnect()


if __name__ == "__main__":
    main()
