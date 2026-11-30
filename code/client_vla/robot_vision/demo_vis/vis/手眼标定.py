#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Point-based eye-to-hand calibration for RealSense + RM robot arm.

Workflow:
1. Keep the calibration board fixed in the camera view.
2. Move the gripper/TCP center to the highlighted board point.
3. Press S to record one camera point + robot TCP point pair.
4. Collect many well-distributed points, then press C to compute T_robot_camera.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# OpenCV Qt in the ros2_vla env may point to a missing cv2/qt/fonts directory.
# Point it to system fonts before importing cv2 to avoid noisy QFont warnings.
os.environ.setdefault('QT_QPA_FONTDIR', '/usr/share/fonts/truetype/dejavu')
os.environ.setdefault('QT_LOGGING_RULES', '*.debug=false;qt.qpa.fonts=false')

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except Exception as exc:  # pragma: no cover - hardware dependency
    rs = None
    RS_IMPORT_ERROR = exc
else:
    RS_IMPORT_ERROR = None


SCRIPT_DIR = Path(__file__).resolve().parent
WS_ROOT = SCRIPT_DIR.parents[2]
RM_API2_PYTHON = WS_ROOT / "tools" / "RM_API2" / "Python"
LEGACY_ROBOT_PATH = Path(
    os.environ.get("ROBOT_VISION_ROOT", Path(__file__).resolve().parents[2])
).expanduser()
for path in (RM_API2_PYTHON, WS_ROOT, LEGACY_ROBOT_PATH):
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
except Exception as exc:  # pragma: no cover - robot SDK dependency
    RoboticArm = None
    rm_thread_mode_e = None
    ROBOT_IMPORT_ERROR = exc
else:
    ROBOT_IMPORT_ERROR = None


DEFAULT_CAMERA_MATRIX = np.array(
    [
        [681.38854885293, 0.0, 330.9780572933537],
        [0.0, 694.9125928702474, 283.65866220138327],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DEFAULT_DIST_COEFFS = np.array(
    [0.23689614306834572, -0.44815504581667875, 0.014896013451133375, 0.003279042541217016, 0.0],
    dtype=np.float64,
)


@dataclass
class Sample:
    index: int
    timestamp: float
    corner_index: int
    corner_uv: list[float]
    board_point_m: list[float]
    camera_point_pnp_m: list[float]
    camera_point_depth_m: list[float] | None
    depth_m: float | None
    robot_point_m: list[float]
    robot_pose: list[float]


@dataclass
class LockedTarget:
    corner_index: int
    corner_uv: list[float]
    board_point_m: list[float]
    camera_point_pnp_m: list[float]
    camera_point_depth_m: list[float] | None
    depth_m: float | None
    reproj_error_px: float | None
    locked_at: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RealSense + RM robot point-based hand-eye calibration.")
    parser.add_argument("--board-cols", type=int, default=8, help="Chessboard inner corners per row.")
    parser.add_argument("--board-rows", type=int, default=5, help="Chessboard inner corners per column.")
    parser.add_argument("--square-size", type=float, default=0.03, help="Chessboard square size in meters.")
    parser.add_argument("--target-corner", default="center", help="Corner index, or center, or next.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-fps", type=int, default=6, help="Use low depth FPS to reduce USB bandwidth on D435i/WSL.")
    parser.add_argument("--frame-timeout-ms", type=int, default=15000, help="RealSense wait_for_frames timeout.")
    parser.add_argument("--max-frame-failures", type=int, default=5, help="Restart RealSense after this many frame timeouts.")
    parser.add_argument("--robot-ip", default="192.168.1.18")
    parser.add_argument("--robot-port", type=int, default=8080)
    parser.add_argument("--robot-level", type=int, default=3)
    parser.add_argument("--robot-thread-mode", type=int, default=2)
    parser.add_argument("--manual-robot", action="store_true", help="Type robot x y z manually instead of reading RM arm.")
    parser.add_argument("--camera-matrix", default="", help="Optional .npy or JSON 3x3 camera matrix.")
    parser.add_argument("--dist-coeffs", default="", help="Optional .npy or JSON distortion coefficients.")
    parser.add_argument("--save-dir", default=str(SCRIPT_DIR / "handeye_data"))
    parser.add_argument("--session-name", default=time.strftime("handeye_%Y%m%d_%H%M%S"))
    parser.add_argument("--min-samples", type=int, default=8)
    parser.add_argument("--outlier-threshold", type=float, default=0.012, help="Residual threshold in meters.")
    parser.add_argument("--no-depth-check", action="store_true", help="Skip RealSense depth validation for board point.")
    parser.add_argument("--detector", default="classic", choices=["classic", "sb", "auto"], help="Chessboard detector. classic is much faster; sb is more robust but slow.")
    parser.add_argument("--detect-every", type=int, default=3, help="Run chessboard detection every N frames to keep the UI responsive.")
    parser.add_argument("--detect-scale", type=float, default=0.75, help="Downscale image for detection. Use 1.0 for maximum accuracy if it is fast enough.")
    parser.add_argument("--status-interval", type=float, default=2.0, help="Print board detection status every N seconds.")
    parser.add_argument("--window-name", default="hand-eye calibration")
    parser.add_argument("--window-x", type=int, default=60)
    parser.add_argument("--window-y", type=int, default=60)
    parser.add_argument("--window-width", type=int, default=960)
    parser.add_argument("--window-height", type=int, default=720)
    return parser.parse_args()


def load_array(path: str, fallback: np.ndarray) -> np.ndarray:
    if not path:
        return fallback.copy()
    p = Path(path).expanduser()
    if p.suffix.lower() == ".npy":
        return np.load(str(p)).astype(np.float64)
    data = json.loads(p.read_text(encoding="utf-8"))
    return np.array(data, dtype=np.float64)


def make_object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return objp


def select_corner_index(mode: str, total: int, sample_count: int) -> int:
    if mode == "center":
        return total // 2
    if mode == "next":
        return sample_count % total
    index = int(mode)
    if not 0 <= index < total:
        raise ValueError(f"target corner index must be in [0, {total - 1}], got {index}")
    return index


def detect_chessboard(
    color: np.ndarray,
    obj_points: np.ndarray,
    cols: int,
    rows: int,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    detector: str = "classic",
    detect_scale: float = 1.0,
) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None]:
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    scale = float(np.clip(detect_scale, 0.25, 1.0))
    if scale < 0.999:
        gray_for_detect = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        gray_for_detect = gray

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray_for_detect)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    corners = None
    ok = False

    if detector in ("classic", "auto"):
        ok, corners = cv2.findChessboardCorners(gray_eq, (cols, rows), flags=flags)

    if (not ok) and detector in ("sb", "auto"):
        sb_flags = cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCornersSB(gray_eq, (cols, rows), flags=sb_flags)

    if not ok or corners is None:
        return False, None, None, None, None

    if scale < 0.999:
        corners = corners.astype(np.float32) / scale

    gray_refine = cv2.equalizeHist(gray)
    if detector != "sb":
        corners = cv2.cornerSubPix(
            gray_refine,
            corners.astype(np.float32),
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
        )

    ok, rvec, tvec = cv2.solvePnP(obj_points, corners, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return False, corners, None, None, None

    projected, _ = cv2.projectPoints(obj_points, rvec, tvec, camera_matrix, dist_coeffs)
    reproj = np.linalg.norm(projected.reshape(-1, 2) - corners.reshape(-1, 2), axis=1)
    return True, corners, rvec, tvec, float(np.mean(reproj))


def rvec_tvec_to_transform(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rot, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rot
    transform[:3, 3] = tvec.reshape(3)
    return transform


def get_depth_median(depth_frame, u: float, v: float, radius: int = 4) -> float | None:
    values = []
    width = depth_frame.get_width()
    height = depth_frame.get_height()
    cx = int(round(u))
    cy = int(round(v))
    for yy in range(max(0, cy - radius), min(height, cy + radius + 1)):
        for xx in range(max(0, cx - radius), min(width, cx + radius + 1)):
            depth = float(depth_frame.get_distance(xx, yy))
            if 0.05 < depth < 5.0:
                values.append(depth)
    return float(np.median(values)) if values else None


def deproject(camera_matrix: np.ndarray, dist_coeffs: np.ndarray, u: float, v: float, depth_m: float) -> np.ndarray:
    pixel = np.array([[[u, v]]], dtype=np.float64)
    normalized = cv2.undistortPoints(pixel, camera_matrix, dist_coeffs)
    x = float(normalized[0, 0, 0]) * depth_m
    y = float(normalized[0, 0, 1]) * depth_m
    return np.array([x, y, depth_m], dtype=np.float64)


def solve_rigid_transform(camera_points: np.ndarray, robot_points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if camera_points.shape != robot_points.shape or camera_points.shape[0] < 3:
        raise ValueError("Need at least 3 paired 3D points.")
    cam_mean = camera_points.mean(axis=0)
    rob_mean = robot_points.mean(axis=0)
    cam_centered = camera_points - cam_mean
    rob_centered = robot_points - rob_mean
    h = cam_centered.T @ rob_centered
    u, _, vt = np.linalg.svd(h)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1
        rot = vt.T @ u.T
    trans = rob_mean - rot @ cam_mean
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rot
    transform[:3, 3] = trans
    pred = (rot @ camera_points.T).T + trans
    residuals = np.linalg.norm(pred - robot_points, axis=1)
    return transform, pred, residuals


def rotation_to_rpy_deg(rot: np.ndarray) -> np.ndarray:
    sy = math.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0])
    singular = sy < 1e-8
    if not singular:
        x = math.atan2(rot[2, 1], rot[2, 2])
        y = math.atan2(-rot[2, 0], sy)
        z = math.atan2(rot[1, 0], rot[0, 0])
    else:
        x = math.atan2(-rot[1, 2], rot[1, 1])
        y = math.atan2(-rot[2, 0], sy)
        z = 0.0
    return np.rad2deg([x, y, z])


def leave_one_out_errors(camera_points: np.ndarray, robot_points: np.ndarray) -> np.ndarray:
    if len(camera_points) < 4:
        return np.array([], dtype=np.float64)
    errors = []
    for i in range(len(camera_points)):
        mask = np.ones(len(camera_points), dtype=bool)
        mask[i] = False
        transform, _, _ = solve_rigid_transform(camera_points[mask], robot_points[mask])
        pred = transform[:3, :3] @ camera_points[i] + transform[:3, 3]
        errors.append(float(np.linalg.norm(pred - robot_points[i])))
    return np.array(errors, dtype=np.float64)


def get_current_tcp_pose(arm) -> tuple[int, list[float] | None]:
    ret, state = arm.rm_get_current_arm_state()
    if ret != 0:
        return ret, None
    pose = state.get("pose") if isinstance(state, dict) else None
    if pose is None or len(pose) < 6:
        print(f"Robot state has no valid pose field: {state}")
        return -3, None
    return 0, [float(v) for v in pose[:6]]


def read_manual_robot_pose() -> list[float] | None:
    raw = input("Input robot TCP x y z in meters, optional rx ry rz: ").strip()
    if not raw:
        return None
    values = [float(x) for x in raw.replace(",", " ").split()]
    if len(values) == 3:
        values += [0.0, 0.0, 0.0]
    if len(values) < 6:
        raise ValueError("Need x y z or x y z rx ry rz.")
    return values[:6]


def build_locked_target(
    target_index: int,
    corners: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    obj_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    depth_frame,
    reproj_error_px: float | None,
) -> LockedTarget:
    t_cam_board = rvec_tvec_to_transform(rvec, tvec)
    board_point = obj_points[target_index].astype(np.float64)
    camera_point_pnp = t_cam_board[:3, :3] @ board_point + t_cam_board[:3, 3]
    uv = corners.reshape(-1, 2)[target_index].astype(float)

    depth_m = None
    camera_point_depth = None
    if depth_frame is not None:
        depth_m = get_depth_median(depth_frame, uv[0], uv[1], radius=5)
        if depth_m is not None:
            camera_point_depth = deproject(camera_matrix, dist_coeffs, uv[0], uv[1], depth_m)
            depth_delta = float(np.linalg.norm(camera_point_depth - camera_point_pnp))
            if depth_delta > 0.025:
                print(f"Warning: PnP/depth point differs by {depth_delta*1000:.1f} mm. Prefer stable lighting and avoid board edge depth holes.")

    return LockedTarget(
        corner_index=target_index,
        corner_uv=[float(uv[0]), float(uv[1])],
        board_point_m=board_point.tolist(),
        camera_point_pnp_m=camera_point_pnp.tolist(),
        camera_point_depth_m=camera_point_depth.tolist() if camera_point_depth is not None else None,
        depth_m=depth_m,
        reproj_error_px=reproj_error_px,
        locked_at=time.time(),
    )


def connect_robot(args: argparse.Namespace):
    if args.manual_robot:
        return None
    if RoboticArm is None:
        raise RuntimeError(f"Cannot import RM robot SDK: {ROBOT_IMPORT_ERROR}")
    arm = RoboticArm(rm_thread_mode_e(args.robot_thread_mode))
    handle = arm.rm_create_robot_arm(args.robot_ip, args.robot_port, args.robot_level)
    if handle.id == -1:
        raise RuntimeError(f"Failed to connect RM robot at {args.robot_ip}:{args.robot_port}")
    print(f"Connected RM robot: {args.robot_ip}:{args.robot_port}")
    return arm


def build_pipeline(args: argparse.Namespace):
    if rs is None:
        raise RuntimeError(f"Cannot import pyrealsense2: {RS_IMPORT_ERROR}")
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    if not args.no_depth_check:
        cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.depth_fps)
    profile = pipeline.start(cfg)

    device = profile.get_device()
    try:
        name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        print(f"RealSense started: {name}, serial={serial}, color={args.width}x{args.height}@{args.fps}, depth_fps={args.depth_fps if not args.no_depth_check else 'off'}")
    except Exception:
        print(f"RealSense started: color={args.width}x{args.height}@{args.fps}, depth_fps={args.depth_fps if not args.no_depth_check else 'off'}")

    align = None
    if not args.no_depth_check:
        align = rs.align(rs.stream.color)
    return pipeline, align, profile


def restart_pipeline(pipeline, args: argparse.Namespace):
    print("Restarting RealSense pipeline...")
    try:
        pipeline.stop()
    except Exception:
        pass
    time.sleep(1.0)
    return build_pipeline(args)


def init_preview_window(args: argparse.Namespace) -> None:
    print(
        f"GUI env: DISPLAY={os.environ.get('DISPLAY')}, WAYLAND_DISPLAY={os.environ.get('WAYLAND_DISPLAY')}, "
        f"QT_QPA_PLATFORM={os.environ.get('QT_QPA_PLATFORM')}",
        flush=True,
    )
    try:
        cv2.startWindowThread()
    except Exception:
        pass
    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_name, args.window_width, args.window_height)
    cv2.moveWindow(args.window_name, args.window_x, args.window_y)
    try:
        cv2.setWindowProperty(args.window_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    blank = np.zeros((240, 360, 3), dtype=np.uint8)
    cv2.putText(blank, "Waiting for RealSense frame...", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.imshow(args.window_name, blank)
    cv2.waitKey(100)


def safe_destroy_windows() -> None:
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except Exception:
        pass


def safe_stop_pipeline(pipeline) -> None:
    try:
        pipeline.stop()
    except KeyboardInterrupt:
        print("Interrupted while stopping RealSense pipeline; ignored.", flush=True)
    except Exception as exc:
        print(f"RealSense pipeline stop warning: {exc}", flush=True)


def draw_status(
    image: np.ndarray,
    ok: bool,
    corners: np.ndarray | None,
    target_index: int,
    reproj_error_px: float | None,
    sample_count: int,
    last_residual_mm: float | None,
    locked_target: LockedTarget | None,
    cols: int,
    rows: int,
) -> np.ndarray:
    view = image.copy()
    if ok and corners is not None:
        cv2.drawChessboardCorners(view, (cols, rows), corners, ok)
        pts = corners.reshape(-1, 2)
        u, v = pts[target_index]
        cv2.circle(view, (int(round(u)), int(round(v))), 10, (0, 0, 255), 3)
        cv2.circle(view, (int(round(u)), int(round(v))), 3, (0, 255, 255), -1)
        cv2.putText(view, f"target corner #{target_index}", (int(u) + 12, int(v) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        status = f"board OK reproj={reproj_error_px:.3f}px" if reproj_error_px is not None else "board OK"
        color = (0, 220, 0)
    else:
        status = "board NOT found"
        color = (0, 0, 255)
    cv2.putText(view, status, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    if locked_target is not None:
        u, v = locked_target.corner_uv
        cv2.circle(view, (int(round(u)), int(round(v))), 15, (255, 0, 255), 3)
        cv2.putText(view, f"LOCKED corner #{locked_target.corner_index}; move TCP then press S", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 255), 2)
    cv2.putText(view, f"samples={sample_count}  keys: L lock, S sample, C compute, D delete, Q quit", (16, view.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    if last_residual_mm is not None:
        cv2.putText(view, f"last solve mean residual={last_residual_mm:.2f} mm", (16, 92 if locked_target is not None else 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return view


def evaluate_and_save(samples: list[Sample], args: argparse.Namespace, session_dir: Path) -> None:
    if len(samples) < args.min_samples:
        print(f"Need at least {args.min_samples} samples, currently {len(samples)}.")
        return

    camera_points = np.array([s.camera_point_pnp_m for s in samples], dtype=np.float64)
    robot_points = np.array([s.robot_point_m for s in samples], dtype=np.float64)
    transform, pred, residuals = solve_rigid_transform(camera_points, robot_points)
    loo = leave_one_out_errors(camera_points, robot_points)

    inlier_mask = residuals <= args.outlier_threshold
    refined_transform = transform
    refined_residuals = residuals
    if np.count_nonzero(inlier_mask) >= max(3, args.min_samples):
        refined_transform, refined_pred, refined_residuals = solve_rigid_transform(camera_points[inlier_mask], robot_points[inlier_mask])
    else:
        refined_pred = pred

    session_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": "point_pair_rigid_transform_robot_from_camera",
        "T_robot_camera": refined_transform.tolist(),
        "xyz_m": refined_transform[:3, 3].tolist(),
        "rpy_deg_zyx": rotation_to_rpy_deg(refined_transform[:3, :3]).tolist(),
        "num_samples": len(samples),
        "num_inliers": int(np.count_nonzero(inlier_mask)),
        "residual_m": {
            "mean": float(np.mean(refined_residuals)),
            "median": float(np.median(refined_residuals)),
            "max": float(np.max(refined_residuals)),
            "std": float(np.std(refined_residuals)),
            "all_initial": residuals.tolist(),
        },
        "leave_one_out_m": {
            "mean": float(np.mean(loo)) if len(loo) else None,
            "max": float(np.max(loo)) if len(loo) else None,
            "all": loo.tolist(),
        },
        "outlier_threshold_m": args.outlier_threshold,
        "inlier_mask": inlier_mask.tolist(),
        "samples": [asdict(s) for s in samples],
    }

    (session_dir / "handeye_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(session_dir / "T_robot_camera.npy", refined_transform)
    np.savez(
        session_dir / "handeye_points.npz",
        camera_points=camera_points,
        robot_points=robot_points,
        T_robot_camera=refined_transform,
        residuals=residuals,
        inlier_mask=inlier_mask,
    )

    print("\n================ Hand-eye calibration result ================")
    print("T_ROBOT_CAMERA / T_robot_camera: camera point -> robot base point")
    print(np.array2string(refined_transform, precision=10, suppress_small=False))
    print("\nCopy this into grasp scripts:")
    print("T_ROBOT_CAMERA = np.array([")
    for row in refined_transform:
        print("    [" + ", ".join(f"{v:.12f}" for v in row) + "],")
    print("], dtype=float)")
    print(f"\nTranslation xyz(m): {refined_transform[:3, 3]}")
    print(f"Rotation rpy ZYX(deg): {rotation_to_rpy_deg(refined_transform[:3, :3])}")
    print(f"Residual mean/median/max: {np.mean(refined_residuals)*1000:.2f} / {np.median(refined_residuals)*1000:.2f} / {np.max(refined_residuals)*1000:.2f} mm")
    if len(loo):
        print(f"Leave-one-out mean/max: {np.mean(loo)*1000:.2f} / {np.max(loo)*1000:.2f} mm")
    print(f"Inliers: {np.count_nonzero(inlier_mask)}/{len(samples)}, threshold={args.outlier_threshold*1000:.1f} mm")
    print(f"Saved: {session_dir}")


def main() -> None:
    args = parse_args()
    camera_matrix = load_array(args.camera_matrix, DEFAULT_CAMERA_MATRIX)
    dist_coeffs = load_array(args.dist_coeffs, DEFAULT_DIST_COEFFS).reshape(-1)
    obj_points = make_object_points(args.board_cols, args.board_rows, args.square_size)
    total_corners = args.board_cols * args.board_rows
    save_dir = Path(args.save_dir).expanduser() / args.session_name
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=== Hand-eye calibration: point-pair mode ===")
    print("T_robot_camera maps camera coordinates to robot base coordinates.")
    print("Recommended flow: keep gripper away, press L to lock the highlighted board point,")
    print("then move the gripper/TCP center to that point and press S to sample robot pose.")
    print("This lock-then-sample flow still works when the gripper blocks the board.")
    print("Use many points spread over the whole board. Keep the board fixed during one session.")
    print("Default chessboard detector is fast classic mode. Use --detector auto or --detector sb only if classic cannot find the board.")
    print(f"Data will be saved to: {save_dir}")

    init_preview_window(args)
    pipeline, align, _profile = build_pipeline(args)
    frame_failures = 0
    arm = connect_robot(args)
    samples: list[Sample] = []
    locked_target: LockedTarget | None = None
    last_residual_mm = None
    frame_index = 0
    last_detection = (False, None, None, None, None)
    last_status_time = 0.0

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(args.frame_timeout_ms)
                frame_failures = 0
            except RuntimeError as exc:
                frame_failures += 1
                print(f"RealSense frame timeout ({frame_failures}/{args.max_frame_failures}): {exc}")
                if frame_failures >= args.max_frame_failures:
                    pipeline, align, _profile = restart_pipeline(pipeline, args)
                    frame_failures = 0
                continue

            if align is not None:
                frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame() if not args.no_depth_check else None
            if not color_frame:
                continue

            color = np.asanyarray(color_frame.get_data())
            frame_index += 1
            should_detect = frame_index == 1 or frame_index % max(1, args.detect_every) == 0
            if should_detect:
                last_detection = detect_chessboard(
                    color,
                    obj_points,
                    args.board_cols,
                    args.board_rows,
                    camera_matrix,
                    dist_coeffs,
                    detector=args.detector,
                    detect_scale=args.detect_scale,
                )
            ok, corners, rvec, tvec, reproj_error_px = last_detection
            target_index = select_corner_index(args.target_corner, total_corners, len(samples))
            now = time.time()
            if args.status_interval > 0 and now - last_status_time >= args.status_interval:
                if ok:
                    print(f"Board OK: target=#{target_index}, reproj={reproj_error_px:.3f}px, samples={len(samples)}, locked={locked_target is not None}", flush=True)
                else:
                    print(f"Board not found: samples={len(samples)}, locked={locked_target is not None}. Move gripper away / improve lighting / check board size.", flush=True)
                last_status_time = now
            view = draw_status(color, ok, corners, target_index, reproj_error_px, len(samples), last_residual_mm, locked_target, args.board_cols, args.board_rows)
            cv2.imshow(args.window_name, view)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("d"), ord("D")):
                if locked_target is not None:
                    print(f"Cleared locked corner #{locked_target.corner_index}.")
                    locked_target = None
                elif samples:
                    removed = samples.pop()
                    print(f"Deleted sample #{removed.index}. Remaining: {len(samples)}")
                continue
            if key in (ord("l"), ord("L")):
                if not ok or corners is None or rvec is None or tvec is None:
                    print("Cannot lock target: chessboard is not visible. Move gripper away and retry.")
                    continue
                locked_target = build_locked_target(
                    target_index, corners, rvec, tvec, obj_points, camera_matrix, dist_coeffs, depth_frame, reproj_error_px
                )
                print(
                    f"Locked corner #{locked_target.corner_index}: "
                    f"uv=({locked_target.corner_uv[0]:.1f},{locked_target.corner_uv[1]:.1f}), "
                    f"P_cam={np.round(locked_target.camera_point_pnp_m, 5).tolist()}. "
                    "Now move TCP to this board point and press S."
                )
                continue
            if key in (ord("c"), ord("C")):
                evaluate_and_save(samples, args, save_dir)
                if len(samples) >= args.min_samples:
                    cam_pts = np.array([s.camera_point_pnp_m for s in samples], dtype=np.float64)
                    rob_pts = np.array([s.robot_point_m for s in samples], dtype=np.float64)
                    _, _, res = solve_rigid_transform(cam_pts, rob_pts)
                    last_residual_mm = float(np.mean(res) * 1000.0)
                continue
            if key not in (ord("s"), ord("S")):
                continue

            if locked_target is None:
                if not ok or corners is None or rvec is None or tvec is None:
                    print("No locked target and chessboard is not visible. Press L before moving the gripper into the view.")
                    continue
                locked_target = build_locked_target(
                    target_index, corners, rvec, tvec, obj_points, camera_matrix, dist_coeffs, depth_frame, reproj_error_px
                )
                print(f"Auto-locked visible corner #{locked_target.corner_index} for this sample.")

            if args.manual_robot:
                pose = read_manual_robot_pose()
                if pose is None:
                    print("Manual robot input skipped.")
                    continue
            else:
                ret, pose = get_current_tcp_pose(arm)
                if ret != 0 or pose is None:
                    print(f"Failed to read robot TCP pose, ret={ret}")
                    continue

            target = locked_target
            sample = Sample(
                index=len(samples) + 1,
                timestamp=time.time(),
                corner_index=target.corner_index,
                corner_uv=target.corner_uv,
                board_point_m=target.board_point_m,
                camera_point_pnp_m=target.camera_point_pnp_m,
                camera_point_depth_m=target.camera_point_depth_m,
                depth_m=target.depth_m,
                robot_point_m=[float(pose[0]), float(pose[1]), float(pose[2])],
                robot_pose=[float(x) for x in pose[:6]],
            )
            samples.append(sample)
            (save_dir / "samples.json").write_text(
                json.dumps([asdict(s) for s in samples], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"Saved sample #{sample.index}: corner={sample.corner_index}, "
                f"uv=({sample.corner_uv[0]:.1f},{sample.corner_uv[1]:.1f}), "
                f"P_cam={np.round(sample.camera_point_pnp_m, 5).tolist()}, "
                f"P_robot={np.round(sample.robot_point_m, 5).tolist()}, "
                f"reproj={(target.reproj_error_px if target.reproj_error_px is not None else -1):.3f}px"
            )
            locked_target = None
    finally:
        safe_stop_pipeline(pipeline)
        safe_destroy_windows()
        if arm is not None:
            try:
                arm.rm_delete_robot_arm()
            except Exception:
                pass

    if len(samples) >= args.min_samples:
        evaluate_and_save(samples, args, save_dir)
    else:
        print(f"Collected {len(samples)} samples. Need at least {args.min_samples} for calibration.")


if __name__ == "__main__":
    main()
