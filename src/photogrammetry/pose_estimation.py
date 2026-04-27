from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import math

import numpy as np

from .calibration import CameraIntrinsics
from .features import extract_features, match_descriptors


@dataclass(frozen=True)
class PoseEstimationResult:
    manifest_path: Path
    frames_processed: int
    successful_pairs: int


def estimate_poses_for_frames(
    frames_directory: str | Path,
    intrinsics: CameraIntrinsics,
    manifest_path: str | Path,
    feature_method: str = "sift",
    matcher: str = "flann",
    match_ratio: float = 0.9,
    min_match_count: int = 30,
) -> PoseEstimationResult:
    cv2 = __import__("cv2")

    frames_directory = Path(frames_directory)
    manifest_path = Path(manifest_path)

    frame_paths = sorted(frames_directory.glob("*.jpg"))
    if not frame_paths:
        raise ValueError(f"no .jpg files found in {frames_directory}")

    poses: list[tuple[np.ndarray, np.ndarray]] = [(np.eye(3, dtype=float), np.zeros(3, dtype=float))]
    successful_pairs = 0

    for first_path, second_path in zip(frame_paths, frame_paths[1:]):
        first_image = cv2.imread(str(first_path))
        second_image = cv2.imread(str(second_path))
        if first_image is None or second_image is None:
            poses.append(poses[-1])
            continue

        features_a = extract_features(first_image, method=feature_method)
        features_b = extract_features(second_image, method=feature_method)
        matches = match_descriptors(
            features_a.descriptors,
            features_b.descriptors,
            matcher=matcher,
            ratio=match_ratio,
        )

        if len(matches) < min_match_count:
            poses.append(poses[-1])
            continue

        points_a = np.float32([features_a.keypoints[m.queryIdx].pt for m in matches])
        points_b = np.float32([features_b.keypoints[m.trainIdx].pt for m in matches])

        essential, mask = cv2.findEssentialMat(
            points_a,
            points_b,
            intrinsics.matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
        )
        if essential is None:
            poses.append(poses[-1])
            continue

        _, rotation_rel, translation_rel, _ = cv2.recoverPose(
            essential,
            points_a,
            points_b,
            intrinsics.matrix,
        )

        prev_rotation, prev_translation = poses[-1]
        rotation_world = rotation_rel @ prev_rotation
        translation_world = prev_translation + (prev_rotation.T @ translation_rel.reshape(3))

        poses.append((rotation_world, translation_world))
        successful_pairs += 1

    _write_manifest(frame_paths, poses, manifest_path)
    return PoseEstimationResult(
        manifest_path=manifest_path,
        frames_processed=len(frame_paths),
        successful_pairs=successful_pairs,
    )


def _rotation_to_ypr(rotation: np.ndarray) -> tuple[float, float, float]:
    # ZYX convention: R = Rz(yaw) * Ry(pitch) * Rx(roll)
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        pitch = math.atan2(-rotation[2, 0], sy)
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
    else:
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
        pitch = math.atan2(-rotation[2, 0], sy)
        roll = 0.0

    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def _write_manifest(
    frame_paths: list[Path],
    poses: list[tuple[np.ndarray, np.ndarray]],
    manifest_path: Path,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=["frame_file", "pose_name", "x", "y", "z", "yaw", "pitch", "roll", "notes"],
        )
        writer.writeheader()

        for index, (frame_path, (rotation, translation)) in enumerate(zip(frame_paths, poses)):
            yaw, pitch, roll = _rotation_to_ypr(rotation)
            writer.writerow(
                {
                    "frame_file": frame_path.name,
                    "pose_name": f"estimated_pose_{index:04d}",
                    "x": f"{float(translation[0]):.6f}",
                    "y": f"{float(translation[1]):.6f}",
                    "z": f"{float(translation[2]):.6f}",
                    "yaw": f"{yaw:.6f}",
                    "pitch": f"{pitch:.6f}",
                    "roll": f"{roll:.6f}",
                    "notes": "estimated_from_essential_matrix",
                }
            )