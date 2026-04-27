from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .calibration import CameraIntrinsics
from .models import SparseReconstruction


def bundle_adjustment(
    intrinsics: CameraIntrinsics,
    sparse: SparseReconstruction,
) -> SparseReconstruction:
    """
    Perform bundle adjustment to refine 3D points by minimizing reprojection error.
    Poses are kept fixed.

    Args:
        intrinsics: Camera intrinsics.
        sparse: Initial sparse reconstruction with points, poses, and observations.

    Returns:
        Refined SparseReconstruction.
    """
    if len(sparse.points) == 0 or not sparse.observations:
        return sparse

    # Initial parameters: flatten 3D points
    x0 = sparse.points.flatten()

    def residuals(params):
        points_3d = params.reshape(-1, 3)
        res = []
        for image_path, point_2d, point_idx in sparse.observations:
            pose = sparse.poses[image_path]
            projected = project_points(intrinsics, pose, points_3d[point_idx:point_idx+1])
            res.extend((point_2d - projected[0]).flatten())
        return np.array(res)

    result = least_squares(residuals, x0, method='lm', ftol=1e-6, xtol=1e-6)
    refined_points = result.x.reshape(-1, 3)

    return SparseReconstruction(points=refined_points, poses=sparse.poses, observations=sparse.observations, colors=sparse.colors, metadata=sparse.metadata)


def project_points(intrinsics: CameraIntrinsics, pose, points_3d: np.ndarray) -> np.ndarray:
    """Project 3D points to 2D using camera intrinsics and pose."""
    cv2 = __import__("cv2")
    if hasattr(pose, 'extrinsic'):
        extrinsic = pose.extrinsic
    else:
        extrinsic = pose
    rvec, _ = cv2.Rodrigues(extrinsic[:3, :3])
    tvec = extrinsic[:3, 3]
    points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, intrinsics.matrix, intrinsics.distortion)
    return points_2d.squeeze()