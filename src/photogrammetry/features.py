from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class FeatureSet:
    keypoints: list
    descriptors: np.ndarray | None


def create_feature_detector(method: str = "sift"):
    cv2 = __import__("cv2")
    method = method.lower()

    if method == "sift":
        if hasattr(cv2, "SIFT_create"):
            return cv2.SIFT_create()
        raise RuntimeError("SIFT is unavailable in the installed OpenCV build")
    if method == "orb":
        return cv2.ORB_create(nfeatures=4000)
    raise ValueError(f"unsupported feature method: {method}")


def extract_features(image: np.ndarray, method: str = "sift") -> FeatureSet:
    cv2 = __import__("cv2")
    detector = create_feature_detector(method)

    if image.ndim == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        grayscale = image

    keypoints, descriptors = detector.detectAndCompute(grayscale, None)
    return FeatureSet(keypoints=keypoints or [], descriptors=descriptors)


def match_descriptors(
    descriptors_a: np.ndarray | None,
    descriptors_b: np.ndarray | None,
    matcher: str = "flann",
    ratio: float = 0.75,
) -> list:
    cv2 = __import__("cv2")

    if descriptors_a is None or descriptors_b is None:
        return []

    matcher = matcher.lower()
    ratio = float(ratio)

    if matcher == "flann" and descriptors_a.dtype != np.uint8 and descriptors_b.dtype != np.uint8:
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=64)
        matcher_impl = cv2.FlannBasedMatcher(index_params, search_params)
        pairs = matcher_impl.knnMatch(descriptors_a.astype(np.float32), descriptors_b.astype(np.float32), k=2)
    else:
        norm = cv2.NORM_HAMMING if descriptors_a.dtype == np.uint8 else cv2.NORM_L2
        matcher_impl = cv2.BFMatcher(norm)
        pairs = matcher_impl.knnMatch(descriptors_a, descriptors_b, k=2)

    good_matches = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < ratio * second.distance:
            good_matches.append(first)
    return good_matches
