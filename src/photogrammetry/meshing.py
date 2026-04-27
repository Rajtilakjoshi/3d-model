from __future__ import annotations

from pathlib import Path

import numpy as np


def point_cloud_from_arrays(points: np.ndarray, colors: np.ndarray | None = None):
    o3d = __import__("open3d")

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))

    if colors is not None:
        normalized = np.clip(np.asarray(colors, dtype=float), 0.0, 1.0)
        cloud.colors = o3d.utility.Vector3dVector(normalized)

    return cloud


def poisson_mesh_from_point_cloud(point_cloud, depth: int = 9):
    o3d = __import__("open3d")

    if not point_cloud.has_normals():
        point_cloud.estimate_normals()
        point_cloud.orient_normals_consistent_tangent_plane(30)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        point_cloud,
        depth=depth,
    )
    return mesh, densities


def write_point_cloud(path: str | Path, point_cloud) -> None:
    o3d = __import__("open3d")
    o3d.io.write_point_cloud(str(path), point_cloud)


def write_mesh(path: str | Path, mesh) -> None:
    o3d = __import__("open3d")
    o3d.io.write_triangle_mesh(str(path), mesh)
