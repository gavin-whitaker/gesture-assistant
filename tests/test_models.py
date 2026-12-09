"""Tests for ML model wrappers and the heuristic baseline."""

import numpy as np
import pytest

from src import config
from src.baseline_heuristic import HeuristicClassifier
from src.feature_engineering import extract_features_from_points
from src.models import TorchMLPClassifier, build_random_forest, build_svm

# ---------------------------------------------------------------------------
# Synthetic hand poses in image coordinates (y grows downward, wrist at origin)
# ---------------------------------------------------------------------------
MCP_X = {5: -0.3, 9: 0.0, 13: 0.3, 17: 0.6}


def _finger(p, mcp, extended):
    x = MCP_X[mcp]
    p[mcp] = [x, -1.0, 0]
    if extended:
        p[mcp + 1], p[mcp + 2], p[mcp + 3] = [x, -1.5, 0], [x, -1.8, 0], [x, -2.1, 0]
    else:
        p[mcp + 1], p[mcp + 2], p[mcp + 3] = [x, -1.4, 0], [x, -1.1, 0], [x, -0.9, 0]


def make_hand(index, middle, ring, pinky, thumb="folded"):
    p = np.zeros((21, 3))
    for mcp, ext in zip((5, 9, 13, 17), (index, middle, ring, pinky)):
        _finger(p, mcp, ext)
    p[1], p[2] = [-0.4, -0.3, 0], [-0.7, -0.6, 0]
    if thumb == "folded":
        p[3], p[4] = [-0.4, -0.8, 0], [-0.1, -0.9, 0]
    elif thumb == "up":
        p[3], p[4] = [-0.8, -1.1, 0], [-0.9, -1.6, 0]
    elif thumb == "out":
        p[3], p[4] = [-1.0, -0.9, 0], [-1.3, -1.2, 0]
    return p


def make_pose(name):
    if name == "palm":
        return make_hand(1, 1, 1, 1, "out")
    if name == "fist":
        return make_hand(0, 0, 0, 0, "folded")
    if name == "like":
        return make_hand(0, 0, 0, 0, "up")
    if name == "dislike":
        return make_hand(0, 0, 0, 0, "up") * np.array([1, -1, 1])
    if name == "peace":
        return make_hand(1, 1, 0, 0, "folded")
    if name == "ok":
        p = make_hand(1, 1, 1, 1, "out")
        p[8] = p[4] + np.array([0.05, 0.05, 0])
        return p
    raise ValueError(name)


@pytest.mark.parametrize("gesture", config.CLASSES)
def test_heuristic_on_synthetic_poses(gesture):
    clf = HeuristicClassifier()
    assert clf.predict_one(make_pose(gesture)) == gesture


def test_heuristic_batch_and_proba():
    clf = HeuristicClassifier()
    batch = np.stack([make_pose(g) for g in config.CLASSES])
    assert list(clf.predict(batch)) == config.CLASSES
    proba = clf.predict_proba(batch)
    assert proba.shape == (6, 6)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# ML models on a small synthetic dataset built from jittered poses
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_data():
    rng = np.random.default_rng(0)
    X, y = [], []
    for cid, name in config.ID_TO_CLASS.items():
        base = make_pose(name)
        for _ in range(40):
            X.append(extract_features_from_points(base + rng.normal(0, 0.04, base.shape)))
            y.append(cid)
    return np.array(X), np.array(y)


@pytest.mark.parametrize("builder", [build_svm, build_random_forest])
def test_sklearn_models_fit(builder, synthetic_data):
    X, y = synthetic_data
    model = builder().fit(X, y)
    assert (model.predict(X) == y).mean() > 0.95
    assert model.predict_proba(X[:3]).shape == (3, config.NUM_CLASSES)


def test_mlp_fit_and_roundtrip(synthetic_data, tmp_path):
    X, y = synthetic_data
    clf = TorchMLPClassifier(epochs=60).fit(X, y)
    assert (clf.predict(X) == y).mean() > 0.95
    proba = clf.predict_proba(X[:5])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)

    path = tmp_path / "mlp.pt"
    clf.save(path)
    loaded = TorchMLPClassifier.load(path)
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(X), atol=1e-6)


def test_mlp_architecture():
    clf = TorchMLPClassifier()
    layers = [m for m in clf.model.net]
    assert layers[0].in_features == config.FEATURE_DIM and layers[0].out_features == 128
    assert layers[3].out_features == 64
    assert layers[-1].out_features == config.NUM_CLASSES


def test_mlp_class_names_roundtrip(synthetic_data, tmp_path):
    X, y = synthetic_data
    names = ["a", "b", "c", "d", "e", "f", "g"]
    y7 = np.concatenate([y, np.full(10, 6)])
    X7 = np.vstack([X, X[:10] + 0.5])
    clf = TorchMLPClassifier(num_classes=7, class_names=names, epochs=5).fit(X7, y7)
    clf.save(tmp_path / "m.pt")
    loaded = TorchMLPClassifier.load(tmp_path / "m.pt")
    assert loaded.class_names == names
    assert loaded.predict_proba(X7[:2]).shape == (2, 7)


def test_default_class_names_for_six_classes():
    assert TorchMLPClassifier().class_names == config.CLASSES
