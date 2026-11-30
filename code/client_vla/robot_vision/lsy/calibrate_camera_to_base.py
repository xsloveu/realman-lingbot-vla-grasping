import numpy as np

camera_points = np.array([
    [0.023, -0.041, 0.512],
    [0.105, -0.036, 0.560],
    [-0.082, -0.020, 0.590],
], dtype=float)

base_points = np.array([
    [0.3562, -0.1254, 0.0820],
    [0.4201, -0.1802, 0.0815],
    [0.3180, -0.2204, 0.1200],
], dtype=float)

def rigid_transform_3d(A, B):
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    AA = A - centroid_A
    BB = B - centroid_B

    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_B - R @ centroid_A
    return R, t

R, t = rigid_transform_3d(camera_points, base_points)

T = np.eye(4)
T[:3, :3] = R
T[:3, 3] = t

print("T_BASE_CAMERA = np.array(")
print(np.array2string(T, precision=6, suppress_small=False, separator=", "))
print(", dtype=float)")