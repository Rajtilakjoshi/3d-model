from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraPose:
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=float)
        translation = np.asarray(self.translation, dtype=float).reshape(3)

        if rotation.shape != (3, 3):
            raise ValueError(f"rotation must be 3x3, got {rotation.shape}")

        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @property
    def matrix(self) -> np.ndarray:
        pose = np.eye(4, dtype=float)
        pose[:3, :3] = self.rotation
        pose[:3, 3] = self.translation
        return pose

    @property
    def extrinsic(self) -> np.ndarray:
        return self.matrix[:3, :]


@dataclass(frozen=True)
class CameraIntrinsics:
    matrix: np.ndarray
    distortion: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=float))
    image_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=float)
        distortion = np.asarray(self.distortion, dtype=float).reshape(-1)

        if matrix.shape != (3, 3):
            raise ValueError(f"intrinsic matrix must be 3x3, got {matrix.shape}")

        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "distortion", distortion)

    @property
    def projection_identity(self) -> np.ndarray:
        return self.matrix @ np.eye(3, 4, dtype=float)


@dataclass(frozen=True)
class ReconstructionConfig:
    feature_method: str = "sift"
    matcher: str = "flann"
    match_ratio: float = 0.75
    min_match_count: int = 30
    triangulation_min_depth: float = 0.0
    poisson_depth: int = 9
    mvs_enabled: bool = False


@dataclass(frozen=True)
class SparseReconstruction:
    points: np.ndarray
    colors: np.ndarray | None = None
    poses: dict[str, CameraPose] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    observations: list[tuple[str, np.ndarray, int]] = field(default_factory=list)  # (image_path, 2d_point, point_index)

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be shaped (N, 3), got {points.shape}")
        object.__setattr__(self, "points", points)

        if self.colors is not None:
            colors = np.asarray(self.colors, dtype=float)
            if colors.ndim != 2 or colors.shape[1] != 3:
                raise ValueError(f"colors must be shaped (N, 3), got {colors.shape}")
            object.__setattr__(self, "colors", colors)
