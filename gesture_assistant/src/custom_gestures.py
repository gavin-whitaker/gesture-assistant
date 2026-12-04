"""Record, store and train user-defined gestures.

Samples are raw (21, 3) aspect-corrected landmarks captured from the webcam
and stored per gesture in ``config.USER_SAMPLES_DIR/<gesture>.npz``. Samples
can be for brand-new gestures or extra examples of the built-in ones
(personalization).

Retraining combines the bundled HaGRID base set (``base_landmarks.npz``) with
the user's samples, applies mirror augmentation and trains the MLP with one
output per gesture. The result is saved to ``config.USER_MLP_PATH`` and is
picked up by the "auto" model setting.

Usage (export the base set bundled with the app):
    python -m src.custom_gestures --export-base
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from sklearn.model_selection import train_test_split

from src import config
from src.feature_engineering import batch_extract
from src.models import TorchMLPClassifier

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,23}$")
MIN_SAMPLES = 30
DEFAULT_RECORD_COUNT = 150


def validate_gesture_name(name: str) -> Optional[str]:
    """Return an error message, or None if the name is usable."""
    if not NAME_RE.match(name):
        return ("Use 2-24 lowercase letters, digits or underscores, "
                "starting with a letter (e.g. 'rock' or 'three_fingers').")
    return None


class SampleStore:
    """Per-gesture landmark samples on disk."""

    def __init__(self, root: Path = config.USER_SAMPLES_DIR):
        self.root = root

    def _path(self, gesture: str) -> Path:
        return self.root / f"{gesture}.npz"

    def load(self, gesture: str) -> np.ndarray:
        path = self._path(gesture)
        if not path.exists():
            return np.zeros((0, 21, 3), dtype=np.float32)
        with np.load(path) as data:
            return data["points"]

    def add(self, gesture: str, points: np.ndarray) -> int:
        """Append samples; return the new total for the gesture."""
        error = validate_gesture_name(gesture)
        if error:
            raise ValueError(error)
        points = np.asarray(points, dtype=np.float32).reshape(-1, 21, 3)
        merged = np.concatenate([self.load(gesture), points])
        self.root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._path(gesture), points=merged)
        return len(merged)

    def delete(self, gesture: str) -> None:
        self._path(gesture).unlink(missing_ok=True)

    def counts(self) -> dict[str, int]:
        if not self.root.exists():
            return {}
        return {p.stem: len(self.load(p.stem)) for p in sorted(self.root.glob("*.npz"))}

    def custom_gestures(self) -> list[str]:
        return [g for g in self.counts() if g not in config.CLASSES]


class SampleRecorder:
    """Collects a fixed number of hand samples from consecutive frames."""

    def __init__(self, gesture: str, target: int = DEFAULT_RECORD_COUNT):
        self.gesture = gesture
        self.target = target
        self.samples: list[np.ndarray] = []

    def add(self, points: Optional[np.ndarray]) -> bool:
        """Add one frame's landmarks (None if no hand); True when complete."""
        if points is not None and not self.done:
            self.samples.append(np.asarray(points, dtype=np.float32))
        return self.done

    @property
    def done(self) -> bool:
        return len(self.samples) >= self.target

    @property
    def points(self) -> np.ndarray:
        return np.stack(self.samples) if self.samples else np.zeros((0, 21, 3), np.float32)


def export_base_dataset(csv_path: Path = config.HAGRID_CSV,
                        out_path: Path = config.BASE_LANDMARKS_PATH) -> Path:
    """Write the HaGRID landmarks as a compact npz for bundling with the app."""
    import pandas as pd

    df = pd.read_csv(csv_path, usecols=["label"] + config.RAW_COLUMNS)
    points = df[config.RAW_COLUMNS].to_numpy(np.float32).reshape(-1, 21, 3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, points=points, labels=df["label"].to_numpy(str))
    return out_path


def load_base_dataset(path: Path = config.BASE_LANDMARKS_PATH) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["points"], data["labels"]


@dataclass
class TrainResult:
    classes: list[str]
    val_accuracy: float
    per_class_accuracy: dict[str, float]
    n_base: int
    n_user: int
    model_path: Path


def _mirror(points: np.ndarray) -> np.ndarray:
    mirrored = points.copy()
    mirrored[:, :, 0] *= -1.0
    return mirrored


def train_custom_model(
    store: Optional[SampleStore] = None,
    base_path: Path = config.BASE_LANDMARKS_PATH,
    out_path: Path = config.USER_MLP_PATH,
    epochs: int = 60,
    user_weight: int = 3,
    on_progress: Optional[Callable[[int, int, float], None]] = None,
    seed: int = config.SEED,
) -> TrainResult:
    """Train an MLP on base + user gestures and save it to ``out_path``.

    User samples are repeated ``user_weight`` times in training so a few
    hundred personal samples matter next to thousands of HaGRID samples.
    """
    store = store or SampleStore()
    user = {g: store.load(g) for g in store.counts()}
    user = {g: p for g, p in user.items() if len(p)}
    if not user:
        raise ValueError("No recorded samples yet. Record a gesture first.")
    too_few = [g for g, p in user.items() if g not in config.CLASSES and len(p) < MIN_SAMPLES]
    if too_few:
        raise ValueError(f"Need at least {MIN_SAMPLES} samples for: {', '.join(too_few)}.")

    base_points, base_labels = load_base_dataset(base_path)
    classes = list(config.CLASSES) + sorted(g for g in user if g not in config.CLASSES)
    class_id = {c: i for i, c in enumerate(classes)}

    def split(points: np.ndarray, labels: np.ndarray):
        return train_test_split(points, labels, test_size=0.15, random_state=seed,
                                stratify=labels if len(set(labels)) > 1 else None)

    bp_tr, bp_va, bl_tr, bl_va = split(base_points, base_labels)
    up = np.concatenate(list(user.values()))
    ul = np.concatenate([[g] * len(p) for g, p in user.items()])
    up_tr, up_va, ul_tr, ul_va = split(up, ul)

    train_points = np.concatenate([bp_tr] + [up_tr] * user_weight)
    train_labels = np.concatenate([bl_tr] + [ul_tr] * user_weight)
    train_points = np.concatenate([train_points, _mirror(train_points)])
    train_labels = np.concatenate([train_labels, train_labels])

    X = batch_extract(train_points)
    y = np.array([class_id[c] for c in train_labels])
    clf = TorchMLPClassifier(num_classes=len(classes), class_names=classes,
                             epochs=epochs, seed=seed, on_epoch=on_progress).fit(X, y)

    val_points = np.concatenate([bp_va, up_va])
    val_labels = np.concatenate([bl_va, ul_va])
    pred = clf.predict(batch_extract(val_points))
    true = np.array([class_id[c] for c in val_labels])
    per_class = {c: float((pred[true == i] == i).mean())
                 for i, c in enumerate(classes) if (true == i).any()}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    clf.save(out_path)
    return TrainResult(classes, float((pred == true).mean()), per_class,
                       len(base_points), len(up), out_path)


def reset_custom_model(path: Path = config.USER_MLP_PATH) -> None:
    """Delete the retrained model so 'auto' falls back to the default MLP."""
    path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom gesture utilities.")
    parser.add_argument("--export-base", action="store_true",
                        help="Export data/processed/hagrid_landmarks.csv to models/base_landmarks.npz")
    args = parser.parse_args()
    if args.export_base:
        path = export_base_dataset()
        print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
