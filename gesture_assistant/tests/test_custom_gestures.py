"""Tests for custom gesture storage, recording and retraining."""

import numpy as np
import pytest

from src import config
from src.custom_gestures import (
    SampleRecorder,
    SampleStore,
    train_custom_model,
    validate_gesture_name,
)
from src.models import TorchMLPClassifier
from tests.test_models import make_pose


def jitter(pose, n, rng, scale=0.03):
    return np.stack([pose + rng.normal(0, scale, pose.shape) for _ in range(n)]).astype(np.float32)


@pytest.fixture
def base_npz(tmp_path):
    rng = np.random.default_rng(0)
    points = np.concatenate([jitter(make_pose(c), 40, rng) for c in config.CLASSES])
    labels = np.repeat(config.CLASSES, 40)
    path = tmp_path / "base.npz"
    np.savez_compressed(path, points=points, labels=labels)
    return path


def test_gesture_name_validation():
    assert validate_gesture_name("rock") is None
    assert validate_gesture_name("three_fingers") is None
    for bad in ("Rock", "1abc", "a", "has space", "x" * 30):
        assert validate_gesture_name(bad)


def test_store_add_count_delete(tmp_path):
    store = SampleStore(tmp_path / "samples")
    assert store.counts() == {}
    assert store.add("rock", np.zeros((5, 21, 3))) == 5
    assert store.add("rock", np.zeros((3, 63))) == 8
    store.add("palm", np.zeros((2, 21, 3)))
    assert store.counts() == {"palm": 2, "rock": 8}
    assert store.custom_gestures() == ["rock"]
    store.delete("rock")
    assert store.counts() == {"palm": 2}
    with pytest.raises(ValueError):
        store.add("Bad Name", np.zeros((1, 21, 3)))


def test_recorder_ignores_missing_hands():
    rec = SampleRecorder("rock", target=3)
    for p in [None, np.zeros((21, 3)), None, np.zeros((21, 3)), np.zeros((21, 3)), np.zeros((21, 3))]:
        rec.add(p)
    assert rec.done and rec.points.shape == (3, 21, 3)


def test_train_requires_samples(tmp_path, base_npz):
    with pytest.raises(ValueError, match="No recorded samples"):
        train_custom_model(SampleStore(tmp_path / "empty"), base_npz, tmp_path / "m.pt", epochs=2)
    store = SampleStore(tmp_path / "s")
    store.add("rock", np.zeros((5, 21, 3)))
    with pytest.raises(ValueError, match="at least"):
        train_custom_model(store, base_npz, tmp_path / "m.pt", epochs=2)


def test_train_adds_new_gesture(tmp_path, base_npz):
    rng = np.random.default_rng(1)
    rock = make_pose("palm").copy()
    rock[[12, 16]] = rock[[10, 14]] + np.array([0, 0.4, 0])   # fold middle + ring
    rock[[11, 15]] = rock[[10, 14]] + np.array([0, 0.2, 0])
    store = SampleStore(tmp_path / "s")
    store.add("rock", jitter(rock, 60, rng))

    result = train_custom_model(store, base_npz, tmp_path / "m.pt", epochs=40)
    assert result.classes == config.CLASSES + ["rock"]
    assert result.val_accuracy > 0.9
    assert result.per_class_accuracy["rock"] > 0.8

    clf = TorchMLPClassifier.load(tmp_path / "m.pt")
    assert clf.class_names == result.classes
