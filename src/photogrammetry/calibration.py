from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
from typing import Iterable

import numpy as np

from .models import CameraIntrinsics


def calibrate_from_chessboard(
    image_paths: Iterable[str | Path],
    board_size: tuple[int, int],
    square_size: float,
) -> CameraIntrinsics:
    cv2 = __import__("cv2")

    object_points = []
    image_points = []
    object_template = np.zeros((board_size[0] * board_size[1], 3), dtype=np.float32)
    grid = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    object_template[:, :2] = grid * float(square_size)

    image_size: tuple[int, int] | None = None

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(grayscale, board_size)
        if not found:
            continue

        corners = cv2.cornerSubPix(
            grayscale,
            corners,
            (11, 11),
            (-1, -1),
            (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001,
            ),
        )

        object_points.append(object_template)
        image_points.append(corners)
        image_size = (grayscale.shape[1], grayscale.shape[0])

    if not object_points or image_size is None:
        raise ValueError("no chessboard detections were found for calibration")

    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    return CameraIntrinsics(matrix=matrix, distortion=distortion.reshape(-1), image_size=image_size)


def load_intrinsics_from_json(path: str | Path) -> CameraIntrinsics:
    data = json.loads(Path(path).read_text())
    return CameraIntrinsics(
        matrix=np.asarray(data["matrix"], dtype=float),
        distortion=np.asarray(data.get("distortion", []), dtype=float),
        image_size=tuple(data["image_size"]) if data.get("image_size") else None,
    )


def save_intrinsics_to_json(intrinsics: CameraIntrinsics, path: str | Path) -> None:
    payload = {
        "matrix": intrinsics.matrix.tolist(),
        "distortion": intrinsics.distortion.tolist(),
        "image_size": list(intrinsics.image_size) if intrinsics.image_size else None,
    }
    Path(path).write_text(json.dumps(payload, indent=2))
