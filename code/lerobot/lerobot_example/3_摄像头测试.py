#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四摄像头 (ID 0~3) 2×2 预览工具
- 每个格子标注摄像头 ID 和实际像素格式 (MJPEG/YUY2 等)
- 未识别到的摄像头自动黑屏，程序不退出
- 按 'q' 退出
 tested on OpenCV ≥ 4.5, Linux/Windows, USB-UVC 摄像头
"""

import cv2
import numpy as np

# ----------------- 参数 -----------------
CAM_IDS      = [0, 1, 2, 3]          # 要检查的摄像头 ID
CELL_W       = 640                   # 单格画面宽度
CELL_H       = 480                   # 单格画面高度
FPS          = 30
WIN_NAME     = "Quad Camera Test 2×2  (press 'q' to quit)"
SHOW_SCALE   = 0.75                  # 整体缩放，防止窗口太大超出屏幕

# ----------------- 工具函数 -----------------
def decode_fourcc(code):
    """把 fourcc 数字转回 4 字符字符串"""
    return "".join([chr((code >> 8 * i) & 0xFF) for i in range(4)])


def open_cam(cam_id):
    """
    尝试打开摄像头并尽量设为 MJPEG。
    若失败返回 None，程序继续运行（该格显示黑屏）。
    """
    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[WARN] 摄像头 {cam_id} 无法打开，将显示黑屏")
        return None

    # 先设置分辨率 & 帧率（Windows DSHOW 必须先设，否则驱动可能自动重置回 YUY2）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CELL_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CELL_H)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    # 尝试设置 MJPEG
    mjpg_code = cv2.VideoWriter_fourcc('M', 'J', 'P', 'G')
    cap.set(cv2.CAP_PROP_FOURCC, mjpg_code)

    # 缓冲区尽量小，降低延迟
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # 读取实际参数
    real_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    real_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    real_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    real_fps    = int(cap.get(cv2.CAP_PROP_FPS))
    fmt_str     = decode_fourcc(real_fourcc)

    print(f"[INFO] Cam {cam_id}: {fmt_str}  {real_w}x{real_h} @ {real_fps} fps")
    return cap


def draw_label(frame, cam_id, fmt_str):
    """在画面左上角绘制 ID 和像素格式，带黑色半透明衬底增强可读性"""
    h, w = frame.shape[:2]

    # 构建文字
    text = f"Cam {cam_id} | {fmt_str}"

    # 文字位置
    margin = 10
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2

    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = margin, margin + th + 4

    # 黑色衬底
    overlay = frame.copy()
    cv2.rectangle(overlay, (margin - 4, margin - 2), (margin + tw + 8, margin + th + 10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # 绿色文字
    cv2.putText(frame, text, (x, y), font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)
    return frame


def get_frame(cap, cam_id, fmt_cache):
    """
    读取一帧并缩放到 CELL_W x CELL_H。
    若摄像头未打开或读取失败，返回黑屏。
    fmt_cache 用来缓存该摄像头的 fourcc 字符串，避免重复查询。
    """
    if cap is None:
        frame = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        fmt_str = "N/A"
    else:
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
            fmt_str = fmt_cache.get(cam_id, "N/A")
        else:
            # 统一尺寸
            if frame.shape[1] != CELL_W or frame.shape[0] != CELL_H:
                frame = cv2.resize(frame, (CELL_W, CELL_H))
            # 获取/缓存 fourcc
            if cam_id not in fmt_cache:
                real_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
                fmt_cache[cam_id] = decode_fourcc(real_fourcc)
            fmt_str = fmt_cache[cam_id]

    draw_label(frame, cam_id, fmt_str)
    return frame


# ----------------- 初始化 -----------------
caps = {cid: open_cam(cid) for cid in CAM_IDS}
fmt_cache = {}          # {cam_id: "MJPG" / "YUY2" ...}

# 构建 2×2 画布
CANVAS_W = CELL_W * 2
CANVAS_H = CELL_H * 2

# ----------------- 主循环 -----------------
while True:
    frames = [get_frame(caps[cid], cid, fmt_cache) for cid in CAM_IDS]

    # 2×2 拼接
    top    = np.hstack([frames[0], frames[1]])
    bottom = np.hstack([frames[2], frames[3]])
    canvas = np.vstack([top, bottom])

    # 整体缩放（可选，防止高分屏放不下）
    if SHOW_SCALE != 1.0:
        canvas = cv2.resize(canvas, (0, 0), fx=SHOW_SCALE, fy=SHOW_SCALE)

    cv2.imshow(WIN_NAME, canvas)

    if cv2.waitKey(1000 // FPS) & 0xFF == ord('q'):
        break

# ----------------- 清理 -----------------
for cap in caps.values():
    if cap is not None:
        cap.release()
cv2.destroyAllWindows()
