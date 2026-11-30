from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


# Number of inner corners, not number of black/white squares.
# Example: a board with 9 x 6 squares has 8 x 5 inner corners.
CHESSBOARD_INNER_CORNERS = (8, 5)  # columns, rows

# Real square side length in meters. Only needed for solvePnP output.
SQUARE_SIZE_M = 0.025

# Start from a specific inner corner and allow keyboard switching.
SELECTED_POINT_MODE = "corner"
SELECTED_CORNER_COL = 0
SELECTED_CORNER_ROW = 0

OUTPUT_JSON = "chessboard_camera_points.json"

# These intrinsics are calibrated for 640 x 480. Keep the RealSense stream
# resolution exactly the same as the calibration resolution.
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30

# ROS2 camera_calibration result: camera matrix K.
CUSTOM_CAMERA_MATRIX = np.array(
    [
        [681.38854885293, 0.0, 330.9780572933537],
        [0.0, 694.9125928702474, 283.65866220138327],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# ROS2 camera_calibration result: distortion D.
# Model is usually plumb_bob: [k1, k2, t1, t2, k3].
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


@dataclass(frozen=True)
class ChessboardPoint:
    pixel_u: float
    pixel_v: float
    depth_m: float
    point_camera_depth: np.ndarray
    point_camera_pnp: np.ndarray | None
    board_point_m: np.ndarray | None
    selected_corner_col: int
    selected_corner_row: int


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


def make_board_object_points() -> np.ndarray:
    cols, rows = CHESSBOARD_INNER_CORNERS
    object_points = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    object_points[:, :2] = grid * SQUARE_SIZE_M
    return object_points


def corner_index_to_name(col: int, row: int) -> str:
    return f"corner[{row},{col}]"


def select_chessboard_point(corners: np.ndarray, object_points: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, int, int]:
    corners_2d = corners.reshape(-1, 2)

    if SELECTED_POINT_MODE == "center":
        pixel = np.mean(corners_2d, axis=0)
        board_point = np.mean(object_points, axis=0)
        cols, rows = CHESSBOARD_INNER_CORNERS
        return pixel, board_point, cols // 2, rows // 2

    if SELECTED_POINT_MODE == "corner":
        cols, rows = CHESSBOARD_INNER_CORNERS
        if not (0 <= SELECTED_CORNER_COL < cols and 0 <= SELECTED_CORNER_ROW < rows):
            raise ValueError("Selected chessboard corner index is outside CHESSBOARD_INNER_CORNERS")
        index = SELECTED_CORNER_ROW * cols + SELECTED_CORNER_COL
        return corners_2d[index], object_points[index], SELECTED_CORNER_COL, SELECTED_CORNER_ROW

    raise ValueError(f"Unsupported SELECTED_POINT_MODE: {SELECTED_POINT_MODE}")


def deproject_pixel_to_point_custom(u: float, v: float, depth_m: float) -> np.ndarray:
    """Use ROS2-calibrated K/D instead of RealSense factory intrinsics."""

    pixel = np.array([[[u, v]]], dtype=np.float64)
    normalized = cv2.undistortPoints(pixel, CUSTOM_CAMERA_MATRIX, CUSTOM_DIST_COEFFS)
    x_norm = float(normalized[0, 0, 0])
    y_norm = float(normalized[0, 0, 1])
    return np.array([x_norm * depth_m, y_norm * depth_m, depth_m], dtype=float)


def draw_corner_labels(preview: np.ndarray, corners: np.ndarray, selected_index: int) -> None:
    cols, rows = CHESSBOARD_INNER_CORNERS
    corners_2d = corners.reshape(-1, 2)
    for row in range(rows):
        for col in range(cols):
            index = row * cols + col
            x, y = corners_2d[index]
            color = (0, 255, 255) if index == selected_index else (255, 200, 0)
            cv2.circle(preview, (int(round(x)), int(round(y))), 4, color, -1)
            cv2.putText(
                preview,
                f"{row},{col}",
                (int(round(x)) + 4, int(round(y)) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )


def detect_chessboard_point(
    color_image: np.ndarray,
    depth_frame: rs.depth_frame,
) -> tuple[ChessboardPoint | None, np.ndarray]:
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    cols, rows = CHESSBOARD_INNER_CORNERS

    found, corners = cv2.findChessboardCorners(
        gray,
        (cols, rows),
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    preview = color_image.copy()

    if not found:
        cv2.putText(preview, "Chessboard not found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, preview

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    cv2.drawChessboardCorners(preview, (cols, rows), corners, found)

    object_points = make_board_object_points()
    pixel, board_point, selected_col, selected_row = select_chessboard_point(corners, object_points)
    selected_index = selected_row * cols + selected_col
    draw_corner_labels(preview, corners, selected_index)

    u, v = float(pixel[0]), float(pixel[1])
    depth_m = get_median_depth(depth_frame, int(round(u)), int(round(v)), radius=4)
    if depth_m <= 0:
        cv2.circle(preview, (int(round(u)), int(round(v))), 6, (0, 0, 255), -1)
        cv2.putText(preview, "Invalid depth", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return None, preview

    point_camera_depth = deproject_pixel_to_point_custom(u, v, depth_m)

    point_camera_pnp: np.ndarray | None = None
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        CUSTOM_CAMERA_MATRIX,
        CUSTOM_DIST_COEFFS,
    )
    if ok and board_point is not None:
        rotation, _ = cv2.Rodrigues(rvec)
        point_camera_pnp = (rotation @ board_point.reshape(3, 1) + tvec).reshape(3)

    cv2.circle(preview, (int(round(u)), int(round(v))), 7, (0, 255, 0), -1)
    cv2.putText(
        preview,
        f"selected {corner_index_to_name(selected_col, selected_row)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        preview,
        f"depth=({point_camera_depth[0]:.3f},{point_camera_depth[1]:.3f},{point_camera_depth[2]:.3f})m",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    if point_camera_pnp is not None:
        cv2.putText(
            preview,
            f"pnp=({point_camera_pnp[0]:.3f},{point_camera_pnp[1]:.3f},{point_camera_pnp[2]:.3f})m",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

    return (
        ChessboardPoint(
            pixel_u=u,
            pixel_v=v,
            depth_m=depth_m,
            point_camera_depth=point_camera_depth,
            point_camera_pnp=point_camera_pnp,
            board_point_m=board_point,
            selected_corner_col=selected_col,
            selected_corner_row=selected_row,
        ),
        preview,
    )


def append_capture_to_json(point: ChessboardPoint, output_path: str = OUTPUT_JSON) -> None:
    path = Path(output_path)
    if path.exists():
        captures = json.loads(path.read_text(encoding="utf-8"))
    else:
        captures = []

    captures.append(
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "intrinsics_source": "ROS2 camera_calibration custom K/D",
            "selected_point_mode": SELECTED_POINT_MODE,
            "selected_corner_col": point.selected_corner_col,
            "selected_corner_row": point.selected_corner_row,
            "chessboard_inner_corners": list(CHESSBOARD_INNER_CORNERS),
            "square_size_m": SQUARE_SIZE_M,
            "image_size": [COLOR_WIDTH, COLOR_HEIGHT],
            "camera_matrix": CUSTOM_CAMERA_MATRIX.tolist(),
            "distortion_coeffs": CUSTOM_DIST_COEFFS.tolist(),
            "pixel": [point.pixel_u, point.pixel_v],
            "depth_m": point.depth_m,
            "point_camera_depth_m": point.point_camera_depth.tolist(),
            "point_camera_pnp_m": point.point_camera_pnp.tolist() if point.point_camera_pnp is not None else None,
            "board_point_m": point.board_point_m.tolist() if point.board_point_m is not None else None,
            "point_robot_m": None,
        }
    )
    path.write_text(json.dumps(captures, indent=2), encoding="utf-8")
    print(f"Saved capture #{len(captures)} to {path.resolve()}")


def adjust_selected_corner(key: int) -> bool:
    global SELECTED_CORNER_COL, SELECTED_CORNER_ROW
    cols, rows = CHESSBOARD_INNER_CORNERS

    if key in (ord("a"), 81):
        SELECTED_CORNER_COL = max(0, SELECTED_CORNER_COL - 1)
        return True
    if key in (ord("d"), 83):
        SELECTED_CORNER_COL = min(cols - 1, SELECTED_CORNER_COL + 1)
        return True
    if key in (ord("w"), 82):
        SELECTED_CORNER_ROW = max(0, SELECTED_CORNER_ROW - 1)
        return True
    if key in (ord("s"), 84):
        SELECTED_CORNER_ROW = min(rows - 1, SELECTED_CORNER_ROW + 1)
        return True
    return False


def main() -> None:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, COLOR_FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    last_point: ChessboardPoint | None = None

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            detected, preview = detect_chessboard_point(color_image, depth_frame)

            if detected is not None:
                last_point = detected
                cv2.putText(
                    preview,
                    f"showing {corner_index_to_name(detected.selected_corner_col, detected.selected_corner_row)}",
                    (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
            else:
                cv2.putText(
                    preview,
                    "no valid point, keep board visible",
                    (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

            cv2.putText(
                preview,
                "keys: w/a/s/d move selected corner, p print/save, q quit",
                (20, COLOR_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow("chessboard camera point", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if adjust_selected_corner(key):
                print(f"Selected {corner_index_to_name(SELECTED_CORNER_COL, SELECTED_CORNER_ROW)}")
            if key == ord("p") and last_point is not None:
                print("Selected chessboard point in camera frame:")
                print(f"  corner: {corner_index_to_name(last_point.selected_corner_col, last_point.selected_corner_row)}")
                print(f"  pixel: ({last_point.pixel_u:.2f}, {last_point.pixel_v:.2f})")
                print(f"  depth: {last_point.depth_m:.4f} m")
                print(f"  depth-based P_camera: {last_point.point_camera_depth.round(5).tolist()} m")
                if last_point.point_camera_pnp is not None:
                    print(f"  solvePnP P_camera: {last_point.point_camera_pnp.round(5).tolist()} m")
                append_capture_to_json(last_point)

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
