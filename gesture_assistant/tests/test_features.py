"""Unit tests for feature_engineering invariances and edge cases."""

import numpy as np
import pytest

from src import config
from src.feature_engineering import (
    extract_features_from_landmarks,
    joint_angle,
    joint_angles,
    landmarks_to_array,
    normalize_landmarks,
    pairwise_distances,
)

COORD_END = config.NUM_COORD_FEATURES
DIST_END = COORD_END + config.NUM_DISTANCE_FEATURES


def _random_hand(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.2, 0.8, size=(21, 3))


def _rotation_matrix(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


class _FakeLandmark:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def test_feature_shape_and_dtype():
    feats = extract_features_from_landmarks(_random_hand())
    assert feats.shape == (config.FEATURE_DIM,)
    assert feats.dtype == np.float32


def test_accepts_landmark_objects():
    hand = _random_hand()
    objs = [_FakeLandmark(*p) for p in hand]
    np.testing.assert_allclose(
        extract_features_from_landmarks(objs), extract_features_from_landmarks(hand)
    )


def test_wrong_shape_raises():
    with pytest.raises(ValueError):
        landmarks_to_array(np.zeros((20, 3)))


def test_normalization_properties():
    norm = normalize_landmarks(_random_hand())
    np.testing.assert_allclose(norm[config.WRIST], 0.0)
    assert np.isclose(np.max(np.linalg.norm(norm, axis=1)), 1.0)


def test_translation_invariance():
    hand = _random_hand()
    shifted = hand + np.array([0.3, -0.7, 1.2])
    np.testing.assert_allclose(
        extract_features_from_landmarks(hand),
        extract_features_from_landmarks(shifted),
        atol=1e-5,
    )


@pytest.mark.parametrize("scale", [0.1, 2.5, 100.0])
def test_scale_invariance(scale):
    hand = _random_hand()
    np.testing.assert_allclose(
        extract_features_from_landmarks(hand),
        extract_features_from_landmarks(hand * scale),
        atol=1e-5,
    )


def test_rotation_invariance_of_distances_and_angles():
    hand = _random_hand()
    rot = _rotation_matrix()
    rotated = (hand - hand[0]) @ rot.T + hand[0]
    a = extract_features_from_landmarks(hand)
    b = extract_features_from_landmarks(rotated)
    np.testing.assert_allclose(a[COORD_END:], b[COORD_END:], atol=1e-5)
    # Coordinates themselves are expected to change under rotation.
    assert not np.allclose(a[:COORD_END], b[:COORD_END])


def test_angles_in_valid_range():
    angles = joint_angles(_random_hand(3))
    assert angles.shape == (config.NUM_ANGLE_FEATURES,)
    assert np.all(angles >= 0.0) and np.all(angles <= np.pi)


def test_joint_angle_known_values():
    b = np.zeros(3)
    assert np.isclose(joint_angle(np.array([1, 0, 0]), b, np.array([0, 1, 0])), np.pi / 2)
    assert np.isclose(joint_angle(np.array([1, 0, 0]), b, np.array([-1, 0, 0])), np.pi)
    assert np.isclose(joint_angle(np.array([1, 0, 0]), b, np.array([2, 0, 0])), 0.0)


def test_pairwise_distance_count_and_symmetry():
    norm = normalize_landmarks(_random_hand())
    d = pairwise_distances(norm)
    assert d.shape == (config.NUM_DISTANCE_FEATURES,)
    assert np.all(d >= 0)
    assert np.all(d <= 2.0 + 1e-9)  # all points lie in the unit ball


def test_degenerate_input_has_no_nans():
    feats = extract_features_from_landmarks(np.zeros((21, 3)))
    assert np.all(np.isfinite(feats))


def test_image_size_rescaling():
    hand = _random_hand()
    arr = landmarks_to_array(hand, image_size=(640, 480))
    np.testing.assert_allclose(arr[:, 0], hand[:, 0] * 640)
    np.testing.assert_allclose(arr[:, 1], hand[:, 1] * 480)
    np.testing.assert_allclose(arr[:, 2], hand[:, 2] * 640)
