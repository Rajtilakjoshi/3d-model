from __future__ import annotations

from typing import Iterable

import numpy as np

from .models import CameraIntrinsics, CameraPose


def projection_matrix(intrinsics: CameraIntrinsics, pose: CameraPose) -> np.ndarray:
    return intrinsics.matrix @ pose.extrinsic


def triangulate_points(
    intrinsics: CameraIntrinsics,
    pose_a: CameraPose,
    pose_b: CameraPose,
    points_a: np.ndarray,
    points_b: np.ndarray,
) -> np.ndarray:
    cv2 = __import__("cv2")

    points_a = np.asarray(points_a, dtype=float)
    points_b = np.asarray(points_b, dtype=float)
    if points_a.shape != points_b.shape:
        raise ValueError("matched point arrays must have identical shapes")
    if points_a.ndim != 2 or points_a.shape[1] != 2:
        raise ValueError("matched points must be shaped (N, 2)")

    projection_a = projection_matrix(intrinsics, pose_a)
    projection_b = projection_matrix(intrinsics, pose_b)

    points_h = cv2.triangulatePoints(
        projection_a,
        projection_b,
        points_a.T.astype(np.float64),
        points_b.T.astype(np.float64),
    )

    points_3d = (points_h[:3] / points_h[3]).T
    return points_3d


def positive_depth_mask(points_3d: np.ndarray, pose: CameraPose) -> np.ndarray:
    points_3d = np.asarray(points_3d, dtype=float)
    camera_space = (pose.rotation @ points_3d.T) + pose.translation.reshape(3, 1)
    return camera_space[2] > 0.0
