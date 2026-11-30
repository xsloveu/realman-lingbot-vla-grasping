import cv2
import sys
import numpy as np
from pathlib import Path
import pyrealsense2 as rs
import time

# ====================== 【配置区，根据你的硬件修改】 ======================
# 棋盘格参数：横向8个内角点，纵向5个内角点
CHESSBOARD_W = 8
CHESSBOARD_H = 5
SQUARE_SIZE = 0.03  # 棋盘格子边长(m)

# RealSense分辨率
COLOR_W = 640
COLOR_H = 480

# 相机内参、畸变系数
CAM_MATRIX = np.array([
    [681.38854885293, 0.0, 330.9780572933537],
    [0.0, 694.9125928702474, 283.65866220138327],
    [0.0, 0.0, 1.0]
], dtype=np.float64)
DIST_COEFFS = np.array([0.23689614306834572,
                        -0.44815504581667875,
                        0.014896013451133375,
                        0.003279042541217016,
                        0.0], dtype=np.float64)

# 机械臂SDK路径
ROBOT_SDK_PATH = Path(os.environ.get("ROBOT_VISION_ROOT", Path(__file__).resolve().parents[2])).resolve()
if ROBOT_SDK_PATH.is_dir() and str(ROBOT_SDK_PATH) not in sys.path:
    sys.path.insert(0, str(ROBOT_SDK_PATH))

# 睿曼机械臂接口
from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
ROBOT_IP = os.environ.get("REALMAN_IP", "192.168.1.18")
ROBOT_PORT = int(os.environ.get("REALMAN_PORT", "8080"))
# =========================================================================

def rot2eul(R):
    """旋转矩阵 -> ZYX欧拉角(度)"""
    sy = np.sqrt(R[0,0] * R[0,0] + R[1,0] * R[1,0])
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2,1], R[2,2])
        y = np.arctan2(-R[2,0], sy)
        z = np.arctan2(R[1,0], R[0,0])
    else:
        x = np.arctan2(-R[1,2], R[1,1])
        y = np.arctan2(-R[2,0], sy)
        z = 0
    return np.rad2deg(np.array([x, y, z]))

def eul2rot(rx, ry, rz):
    """ZYX欧拉角(弧度) -> 旋转矩阵"""
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz), np.cos(rz), 0],
                   [0, 0, 1]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                   [0, 1, 0],
                   [-np.sin(ry), 0, np.cos(ry)]])
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx), np.cos(rx)]])
    return Rz @ Ry @ Rx

def pose2matrix(xyz, rpy):
    """平移xyz(m) + rpy(rad ZYX) → 4x4齐次变换矩阵"""
    T = np.eye(4)
    T[:3, :3] = eul2rot(*rpy)
    T[:3, 3] = xyz
    return T

def invert_transform(T):
    """4x4齐次变换矩阵求逆。"""
    T_inv = np.eye(4)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv

def matrix2pose(T):
    """4x4矩阵 → xyz(m), rpy(deg ZYX)"""
    xyz = T[:3, 3].copy()
    rpy = rot2eul(T[:3, :3])
    return xyz, rpy

def rotation_error_deg(R_a, R_b):
    """两个旋转矩阵之间的夹角误差，单位deg。"""
    R_delta = R_a.T @ R_b
    cos_theta = (np.trace(R_delta) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cos_theta)))

def project_to_rotation(R):
    """将数值求解得到的3x3矩阵投影到合法旋转矩阵SO(3)。"""
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0:
        U[:, -1] *= -1
        R_proj = U @ Vt
    return R_proj

def average_transforms(transforms):
    """对多组齐次变换做简单平均，并将旋转部分投影回SO(3)。"""
    T_avg = np.eye(4)
    T_avg[:3, :3] = project_to_rotation(np.mean([T[:3, :3] for T in transforms], axis=0))
    T_avg[:3, 3] = np.mean([T[:3, 3] for T in transforms], axis=0)
    return T_avg

def solve_ax_xb(A_list, B_list):
    """求解 A_i X = X B_i，返回X。"""
    if len(A_list) < 2 or len(B_list) < 2:
        raise ValueError("AX=XB至少需要2组相对运动")

    rot_rows = []
    trans_rows = []
    trans_rhs = []
    for A, B in zip(A_list, B_list):
        RA = A[:3, :3]
        RB = B[:3, :3]
        rot_rows.append(np.kron(np.eye(3), RA) - np.kron(RB.T, np.eye(3)))

    M = np.vstack(rot_rows)
    _, _, Vt = np.linalg.svd(M)
    RX = Vt[-1].reshape(3, 3, order="F")
    RX = project_to_rotation(RX)

    for A, B in zip(A_list, B_list):
        RA = A[:3, :3]
        tA = A[:3, 3]
        tB = B[:3, 3]
        trans_rows.append(RA - np.eye(3))
        trans_rhs.append(RX @ tB - tA)

    tx, _, _, _ = np.linalg.lstsq(np.vstack(trans_rows), np.concatenate(trans_rhs), rcond=None)

    X = np.eye(4)
    X[:3, :3] = RX
    X[:3, 3] = tx
    return X

def solve_eye_to_hand(T_base_end_list, T_camera_board_list):
    """求解固定相机到机械臂基座的外参 T_base_camera。"""
    motion_a = []
    motion_b = []
    for i in range(len(T_base_end_list)):
        for j in range(i + 1, len(T_base_end_list)):
            # G_i * Y = X * C_i，其中G=T_base_end, C=T_camera_board。
            # 消去X得到：inv(G_j) * G_i * Y = Y * inv(C_j) * C_i。
            motion_a.append(invert_transform(T_base_end_list[j]) @ T_base_end_list[i])
            motion_b.append(invert_transform(T_camera_board_list[j]) @ T_camera_board_list[i])

    T_end_board = solve_ax_xb(motion_a, motion_b)
    T_base_camera_candidates = []
    for T_base_end, T_camera_board in zip(T_base_end_list, T_camera_board_list):
        T_base_camera_candidates.append(T_base_end @ T_end_board @ invert_transform(T_camera_board))

    T_base_camera = average_transforms(T_base_camera_candidates)
    return T_base_camera, T_end_board, T_base_camera_candidates

def collect_camera_board_pose(color_img):
    """检测棋盘格，增加抗反光优化，返回 T_camera_board (棋盘格→相机)"""
    objp = np.zeros((CHESSBOARD_H*CHESSBOARD_W,3), np.float32)
    objp[:,:2] = np.mgrid[0:CHESSBOARD_W,0:CHESSBOARD_H].T.reshape(-1,2)*SQUARE_SIZE
    gray = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
    # 自适应直方图均衡，解决反光、明暗不均
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    # 开启多重检测标志，大幅提升检出率
    detect_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    ret, corners = cv2.findChessboardCorners(gray, (CHESSBOARD_W, CHESSBOARD_H), flags=detect_flags)
    if not ret:
        return None, color_img
    corners_ref = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    # PnP求解棋盘格在相机坐标系位姿
    _, rvec, tvec = cv2.solvePnP(objp, corners_ref, CAM_MATRIX, DIST_COEFFS)
    R, _ = cv2.Rodrigues(rvec)
    T_cam_board = np.eye(4)
    T_cam_board[:3,:3] = R
    T_cam_board[:3,3] = tvec.reshape(3)
    cv2.drawChessboardCorners(color_img, (CHESSBOARD_W,CHESSBOARD_H), corners_ref, ret)
    return T_cam_board, color_img

def get_current_tcp_pose(arm):
    """读取当前末端位姿，返回[x, y, z, rx, ry, rz]，单位为m和rad。"""
    ret, state = arm.rm_get_current_arm_state()
    if ret != 0:
        return ret, None

    pose = state.get("pose") if isinstance(state, dict) else None
    if pose is None or len(pose) < 6:
        print(f"机械臂状态中没有有效pose字段: {state}")
        return -3, None

    return 0, pose[:6]

def main():
    # 1. 连接RealSense
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, 30)
    pipeline.start(cfg)

    # 2. 连接睿曼机械臂
    arm = RoboticArm(rm_thread_mode_e(2))
    handle = arm.rm_create_robot_arm(ROBOT_IP, ROBOT_PORT, 3)
    if handle.id == -1:
        raise RuntimeError("机械臂连接失败，请检查IP与网线")
    print("机械臂连接成功！")

    A_list = []   # T_camera_board 棋盘格→相机
    B_list = []   # T_base_end 末端法兰→机械臂基坐标系
    print("=====标定操作说明=====")
    print("1. 移动机械臂，棋盘格完整出现在画面，画面出现彩色连线代表识别成功")
    print("2. 稳定不动后按【s】采集一组数据")
    print("3. 至少采集15组，姿态俯仰、旋转尽量分散，不要同一平面")
    print("4. 采集完成按【q】结束采集，计算外参")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            c_frame = frames.get_color_frame()
            if not c_frame:
                print("未获取到RealSense彩色帧，跳过当前帧")
                continue

            img = np.asanyarray(c_frame.get_data())
            T_cb, draw_img = collect_camera_board_pose(img)

            cv2.imshow("calib view", draw_img)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                if T_cb is None:
                    print("未识别棋盘格，采集失败！调整角度/光照重试")
                    continue
                # 读取机械臂当前末端TCP位姿 x,y,z,rx,ry,rz (米,弧度)
                ret, pose = get_current_tcp_pose(arm)
                if ret != 0:
                    print("读取机械臂位姿失败！")
                    continue
                xyz = np.array(pose[:3])
                rpy = np.array(pose[3:])
                T_base_end = pose2matrix(xyz, rpy)

                A_list.append(T_cb)
                B_list.append(T_base_end)
                print(f"采集成功！当前组数：{len(A_list)}")

            if key == ord("q"):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        time.sleep(0.2)
        arm.rm_delete_robot_arm()

    if len(A_list) < 10:
        print(f"样本过少({len(A_list)}组)，建议至少15组！")
        return

    # ========== AX=XB 眼在手外求解 ==========
    # 几何关系：T_base_camera * T_camera_board = T_base_end * T_end_board
    X, T_end_board, X_candidates = solve_eye_to_hand(B_list, A_list)
    trans_errors = [np.linalg.norm(candidate[:3, 3] - X[:3, 3]) for candidate in X_candidates]
    rot_errors = [rotation_error_deg(X[:3, :3], candidate[:3, :3]) for candidate in X_candidates]

    print("\n====================标定结果====================")
    print("T_ROBOT_CAMERA (相机坐标系 → 机械臂基坐标系 4x4矩阵)")
    print(X)
    print("\n采集残差，用于判断标定质量：")
    print(f"平移误差 mean/max(m): {np.mean(trans_errors):.6f} / {np.max(trans_errors):.6f}")
    print(f"旋转误差 mean/max(deg): {np.mean(rot_errors):.6f} / {np.max(rot_errors):.6f}")
    print("\nT_END_BOARD (棋盘格坐标系 → 末端法兰坐标系，仅用于检查安装是否稳定)")
    print(T_end_board)
    print("\n直接复制下方代码替换抓取程序内 T_ROBOT_CAMERA：")
    print("T_ROBOT_CAMERA = np.array([")
    for row in X:
        print(f"    {list(row)},")
    print("], dtype=float)")

    # 输出平移与欧拉角方便直观查看
    xyz, rpy = matrix2pose(X)
    print(f"\n平移 xyz(m): {xyz}")
    print(f"旋转 rpy(deg): {rpy}")

if __name__ == "__main__":
    main()
