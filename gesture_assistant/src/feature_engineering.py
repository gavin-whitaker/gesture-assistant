"""Keypoint feature engineering for hand gesture recognition.

Converts the 21 raw MediaPipe hand landmarks P_i = (x_i, y_i, z_i) into a
fixed-length feature vector made of three blocks:

1. Normalized coordinates (63): wrist-centered (translation invariant) and
   divided by the max wrist-to-landmark distance (scale invariant).
2. Pairwise distances (15): Euclidean distances among the wrist and the five
   fingertips, computed on the normalized coordinates. These are translation,
   scale, and rotation invariant.
3. Joint angles (15): 3D articulation angles at the three inner joints of each
   finger, computed via arccos of the normalized dot product. These are
   translation, scale, and rotation invariant.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from src import config

_EPS = 1e-8
_DISTANCE_PAIRS = list(combinations(config.DISTANCE_LANDMARKS, 2))


def landmarks_to_array(
    landmarks: Any,
    image_size: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Convert MediaPipe landmarks (or array-like) into a (21, 3) float array.

    Args:
        landmarks: A MediaPipe ``NormalizedLandmarkList``, an iterable of
            objects exposing ``.x/.y/.z``, or an array-like of shape (21, 3)
            or (63,).
        image_size: Optional ``(width, height)``. MediaPipe normalizes x by
            width and y by height, so multiplying by the image size restores
            the true aspect ratio (z uses the width scale, as in MediaPipe).

    Returns:
        Array of shape (21, 3) with dtype float64.
    """
    if hasattr(landmarks, "landmark"):
        landmarks = landmarks.landmark

    if isinstance(landmarks, np.ndarray) or (
        isinstance(landmarks, (list, tuple))
        and len(landmarks) > 0
        and not hasattr(landmarks[0], "x")
    ):
        arr = np.asarray(landmarks, dtype=np.float64).reshape(-1, 3)
    else:
        arr = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64
        )

    if arr.shape != (config.NUM_LANDMARKS, 3):
        raise ValueError(
            f"Expected {config.NUM_LANDMARKS} landmarks with 3 coords, "
            f"got shape {arr.shape}"
        )

    if image_size is not None:
        width, height = image_size
        arr = arr * np.array([width, height, width], dtype=np.float64)
    return arr


def normalize_landmarks(points: np.ndarray) -> np.ndarray:
    """Apply wrist-centering and max-distance scale normalization.

    P_i' = P_i - P_0 ;  S = max_i ||P_i'||_2 ;  P_hat_i = P_i' / S

    Args:
        points: Array of shape (21, 3).

    Returns:
        Normalized array of shape (21, 3). If the hand is degenerate (all
        points coincide) the centered points are returned unscaled (zeros).
    """
    centered = points - points[config.WRIST]
    scale = np.max(np.linalg.norm(centered, axis=1))
    if scale < _EPS:
        return centered
    return centered / scale


def pairwise_distances(normalized: np.ndarray) -> np.ndarray:
    """Euclidean distances between wrist and fingertip landmark pairs.

    Args:
        normalized: Normalized landmark array of shape (21, 3).

    Returns:
        Array of shape (15,).
    """
    return np.array(
        [np.linalg.norm(normalized[i] - normalized[j]) for i, j in _DISTANCE_PAIRS],
        dtype=np.float64,
    )


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex ``b`` formed by points ``a`` and ``c`` (radians).

    theta = arccos( (v1 . v2) / (||v1|| ||v2||) ),  v1 = a - b, v2 = c - b
    """
    v1 = a - b
    v2 = c - b
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < _EPS:
        return 0.0
    cos_theta = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
    return float(np.arccos(cos_theta))


def joint_angles(points: np.ndarray) -> np.ndarray:
    """3D articulation angles at the three inner joints of every finger.

    For each chain (wrist, j1, j2, j3, tip) the angles at j1, j2 and j3 are
    computed, i.e. MCP/PIP/DIP for fingers and CMC/MCP/IP for the thumb.

    Args:
        points: Landmark array of shape (21, 3) (raw or normalized).

    Returns:
        Array of shape (15,) with values in [0, pi].
    """
    angles = []
    for chain in config.FINGER_CHAINS:
        for k in range(1, 4):
            angles.append(
                joint_angle(points[chain[k - 1]], points[chain[k]], points[chain[k + 1]])
            )
    return np.array(angles, dtype=np.float64)


def extract_features_from_points(points: np.ndarray) -> np.ndarray:
    """Build the full feature vector from a (21, 3) landmark array.

    Returns:
        1D array of length ``config.FEATURE_DIM`` (93).
    """
    normalized = normalize_landmarks(points)
    features = np.concatenate(
        [
            normalized.flatten(),
            pairwise_distances(normalized),
            joint_angles(normalized),
        ]
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_features_from_landmarks(
    landmarks: Any,
    image_size: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Convert MediaPipe landmarks into a flat 1D feature vector.

    Args:
        landmarks: MediaPipe landmark list or array-like of shape (21, 3).
        image_size: Optional ``(width, height)`` to correct aspect ratio.

    Returns:
        Feature vector of shape (93,) combining normalized coordinates,
        pairwise distances, and joint angles.
    """
    return extract_features_from_points(landmarks_to_array(landmarks, image_size))


def batch_extract(points_list: Iterable[np.ndarray]) -> np.ndarray:
    """Vectorize feature extraction over many (21, 3) landmark arrays."""
    return np.stack([extract_features_from_points(p) for p in points_list])
