from __future__ import annotations

from math import cos, radians, sin
from pathlib import Path
import re

import numpy as np

from .models import CameraPose

_NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _rotation_matrix_from_euler(yaw_degrees: float, pitch_degrees: float, roll_degrees: float = 0.0) -> np.ndarray:
    yaw = radians(yaw_degrees)
    pitch = radians(pitch_degrees)
    roll = radians(roll_degrees)

    cz, sz = cos(yaw), sin(yaw)
    cy, sy = cos(pitch), sin(pitch)
    cx, sx = cos(roll), sin(roll)

    rotation_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    rotation_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    return rotation_z @ rotation_y @ rotation_x


def parse_pose_from_filename(path: str | Path) -> CameraPose:
    """Parse a filename like IMG_X_Y_Z_yaw_pitch.jpg into a camera pose.

    The current convention treats the first three numeric tokens as translation
    in world units and the next two or three numeric tokens as yaw, pitch, and
    optional roll in degrees. If only two angles are provided, roll defaults to 0.
    """

    stem = Path(path).stem
    numbers = [float(token) for token in _NUMBER_PATTERN.findall(stem)]

    if len(numbers) < 5:
        raise ValueError(
            "filename must contain at least five numeric tokens: x, y, z, yaw, pitch"
        )

    translation = np.array(numbers[:3], dtype=float)
    yaw, pitch = numbers[3:5]
    roll = numbers[5] if len(numbers) > 5 else 0.0
    rotation = _rotation_matrix_from_euler(yaw, pitch, roll)
    return CameraPose(rotation=rotation, translation=translation)
