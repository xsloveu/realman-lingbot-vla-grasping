import cv2
import numpy as np
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)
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

        h, w, _ = color_image.shape
        u = w // 2
        v = h // 2

        depth = depth_frame.get_distance(u, v)

        intrinsics = color_frame.profile.as_video_stream_profile().get_intrinsics()
        x, y, z = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth)

        cv2.circle(color_image, (u, v), 5, (0, 255, 0), -1)
        cv2.putText(
            color_image,
            f"X={x:.3f}, Y={y:.3f}, Z={z:.3f} m",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        print(f"pixel=({u},{v}), depth={depth:.3f} m, point=({x:.3f}, {y:.3f}, {z:.3f}) m")

        cv2.imshow("color", color_image)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()