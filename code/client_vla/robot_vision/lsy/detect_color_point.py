import cv2
import numpy as np
import pyrealsense2 as rs


def get_median_depth(depth_frame, u, v, radius=4):
    values = []
    h = depth_frame.get_height()
    w = depth_frame.get_width()

    for y in range(max(0, v - radius), min(h, v + radius + 1)):
        for x in range(max(0, u - radius), min(w, u + radius + 1)):
            d = depth_frame.get_distance(x, y)
            if d > 0:
                values.append(d)

    return float(np.median(values)) if values else 0.0


def detect_red_object(color_image):
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 120, 100])
    upper_red1 = np.array([8, 255, 255])
    lower_red2 = np.array([172, 120, 100])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 | mask2

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)

    if area < 500:
        return None, mask

    M = cv2.moments(contour)
    if M["m00"] == 0:
        return None, mask

    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])

    x, y, w, h = cv2.boundingRect(contour)
    return (u, v, x, y, w, h, area), mask


pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)
align = rs.align(rs.stream.color)

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        result, mask = detect_red_object(color_image)

        if result is not None:
            u, v, bx, by, bw, bh, area = result
            depth = get_median_depth(depth_frame, u, v)

            if depth > 0:
                intrinsics = color_frame.profile.as_video_stream_profile().get_intrinsics()
                x_c, y_c, z_c = rs.rs2_deproject_pixel_to_point(
                    intrinsics,
                    [u, v],
                    depth
                )

                print(f"pixel=({u},{v}), depth={depth:.3f} m, camera=({x_c:.3f}, {y_c:.3f}, {z_c:.3f}) m")

                cv2.rectangle(color_image, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                cv2.circle(color_image, (u, v), 5, (0, 255, 0), -1)
                cv2.putText(color_image, f"({x_c:.3f}, {y_c:.3f}, {z_c:.3f})m",
                            (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 1)

        cv2.imshow("color", color_image)
        cv2.imshow("mask", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()