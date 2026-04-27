from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .calibration import CameraIntrinsics
from .features import extract_features, match_descriptors
from .models import ReconstructionConfig, SparseReconstruction
from .poses import parse_pose_from_filename
from .triangulation import positive_depth_mask, triangulate_points


@dataclass
class ReconstructionResult:
    sparse: SparseReconstruction
    pair_count: int
    match_count: int


class ReconstructionPipeline:
    def __init__(self, intrinsics: CameraIntrinsics, config: ReconstructionConfig | None = None) -> None:
        self.intrinsics = intrinsics
        self.config = config or ReconstructionConfig()

    def reconstruct(self, image_paths: Iterable[str | Path]) -> ReconstructionResult:
        cv2 = __import__("cv2")

        ordered_paths = [Path(path) for path in image_paths]
        ordered_paths.sort()
        if len(ordered_paths) < 2:
            empty = SparseReconstruction(points=np.zeros((0, 3), dtype=float))
            return ReconstructionResult(sparse=empty, pair_count=0, match_count=0)

        cached_images: dict[Path, np.ndarray] = {}
        cached_features = {}
        cached_poses = {}

        for path in ordered_paths:
            image = cv2.imread(str(path))
            if image is None:
                continue
            cached_images[path] = image
            cached_features[path] = extract_features(image, self.config.feature_method)
            cached_poses[str(path)] = parse_pose_from_filename(path)

        all_points = []
        observations = []
        all_colors = []
        point_index = 0
        pair_count = 0
        match_count = 0

        for first_path, second_path in zip(ordered_paths, ordered_paths[1:]):
            if first_path not in cached_features or second_path not in cached_features:
                continue

            features_a = cached_features[first_path]
            features_b = cached_features[second_path]
            matches = match_descriptors(
                features_a.descriptors,
                features_b.descriptors,
                matcher=self.config.matcher,
                ratio=self.config.match_ratio,
            )
            if len(matches) < self.config.min_match_count:
                continue

            points_a = np.float32([features_a.keypoints[match.queryIdx].pt for match in matches])
            points_b = np.float32([features_b.keypoints[match.trainIdx].pt for match in matches])
            points_3d = triangulate_points(
                self.intrinsics,
                cached_poses[str(first_path)],
                cached_poses[str(second_path)],
                points_a,
                points_b,
            )
            mask = positive_depth_mask(points_3d, cached_poses[str(first_path)]) & positive_depth_mask(
                points_3d, cached_poses[str(second_path)]
            )
            points_3d = points_3d[mask]
            points_a = points_a[mask]
            points_b = points_b[mask]

            all_points.append(points_3d)

            # Collect colors from first view
            colors = []
            for pt in points_a:
                x, y = pt
                color = cached_images[first_path][int(y), int(x)]  # BGR
                colors.append(color[::-1])  # RGB
            if colors:
                all_colors.append(np.array(colors))

            # Add observations
            for i, (pt_a, pt_b) in enumerate(zip(points_a, points_b)):
                observations.append((str(first_path), pt_a, point_index + i))
                observations.append((str(second_path), pt_b, point_index + i))
            point_index += len(points_3d)

            pair_count += 1
            match_count += len(matches)

        points = np.vstack(all_points) if all_points else np.zeros((0, 3), dtype=float)
        colors = np.vstack(all_colors) if all_colors else None
        sparse = SparseReconstruction(points=points, colors=colors, poses=cached_poses, observations=observations)
        return ReconstructionResult(sparse=sparse, pair_count=pair_count, match_count=match_count)

    def reconstruct_with_known_poses(self, image_paths: Iterable[str | Path], known_poses: list[tuple[np.ndarray, np.ndarray]]) -> ReconstructionResult:
        """Reconstruct using provided poses instead of parsing from filenames."""
        cv2 = __import__("cv2")

        ordered_paths = [Path(path) for path in image_paths]
        if len(ordered_paths) < 2:
            empty = SparseReconstruction(points=np.zeros((0, 3), dtype=float))
            return ReconstructionResult(sparse=empty, pair_count=0, match_count=0)

        cached_images: dict[Path, np.ndarray] = {}
        cached_features = {}

        for path in ordered_paths:
            image = cv2.imread(str(path))
            if image is None:
                continue
            cached_images[path] = image
            cached_features[path] = extract_features(image, self.config.feature_method)

        all_points = []
        observations = []
        all_colors = []
        point_index = 0
        pair_count = 0
        match_count = 0

        for i, (first_path, second_path) in enumerate(zip(ordered_paths, ordered_paths[1:])):
            if first_path not in cached_features or second_path not in cached_features:
                continue

            pose_a = known_poses[i]  # R, t for first frame
            pose_b = known_poses[i+1]  # R, t for second frame

            features_a = cached_features[first_path]
            features_b = cached_features[second_path]
            matches = match_descriptors(
                features_a.descriptors,
                features_b.descriptors,
                matcher=self.config.matcher,
                ratio=self.config.match_ratio,
            )
            if len(matches) < self.config.min_match_count:
                continue

            points_a = np.float32([features_a.keypoints[match.queryIdx].pt for match in matches])
            points_b = np.float32([features_b.keypoints[match.trainIdx].pt for match in matches])
            points_3d = triangulate_points(
                self.intrinsics,
                pose_a,
                pose_b,
                points_a,
                points_b,
            )
            mask = positive_depth_mask(points_3d, pose_a) & positive_depth_mask(
                points_3d, pose_b
            )
            points_3d = points_3d[mask]
            points_a = points_a[mask]
            points_b = points_b[mask]

            all_points.append(points_3d)

            # Collect colors from first view
            colors = []
            for pt in points_a:
                x, y = pt
                color = cached_images[first_path][int(y), int(x)]  # BGR
                colors.append(color[::-1])  # RGB
            if colors:
                all_colors.append(np.array(colors))

            # Add observations
            for j, (pt_a, pt_b) in enumerate(zip(points_a, points_b)):
                observations.append((str(first_path), pt_a, point_index + j))
                observations.append((str(second_path), pt_b, point_index + j))
            point_index += len(points_3d)

            pair_count += 1
            match_count += len(matches)

        points = np.vstack(all_points) if all_points else np.zeros((0, 3), dtype=float)
        colors = np.vstack(all_colors) if all_colors else None
        # Create poses dict for compatibility
        poses = {str(path): pose for path, pose in zip(ordered_paths, known_poses)}
        sparse = SparseReconstruction(points=points, colors=colors, poses=poses, observations=observations)
        return ReconstructionResult(sparse=sparse, pair_count=pair_count, match_count=match_count)
