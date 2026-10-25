"""Rule-based (non-ML) gesture classifier used as a baseline.

Rules operate on raw landmarks in image coordinates (y grows downward):

* Finger extension: a fingertip (8, 12, 16, 20) is "extended" if it lies
  beyond its PIP joint (6, 10, 14, 18) along the hand's up axis. For an
  upright hand the up axis is the image -y direction, so this reduces to the
  classic ``tip.y < pip.y`` comparison; using the wrist -> middle-MCP axis
  instead keeps the rule usable for tilted hands.
* Thumb extension: distance between the thumb tip (4) and the pinky MCP (17),
  normalized by palm size (wrist -> middle MCP).
* Thumb direction (image y of tip vs. thumb MCP) separates like / dislike.
* Thumb-index tip proximity identifies the OK sign.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from src import config
from src.feature_engineering import landmarks_to_array

FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = config.PIP_JOINTS
THUMB_TIP, THUMB_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 4, 2, 8, 9, 17

# Chosen from the training split: fist 95th pct ~1.27, like/dislike 5th pct ~1.35+.
THUMB_EXTENDED_RATIO = 1.3
OK_TOUCH_RATIO = 0.35
THUMB_DIRECTION_RATIO = 0.25


class HeuristicClassifier:
    """Hand-crafted gesture classifier with a scikit-learn-like interface."""

    classes_ = np.array(config.CLASSES)

    @staticmethod
    def _palm_size(p: np.ndarray) -> float:
        return float(np.linalg.norm(p[MIDDLE_MCP, :2] - p[config.WRIST, :2])) + 1e-8

    @staticmethod
    def finger_states(p: np.ndarray) -> list[bool]:
        """Extension state of index, middle, ring and pinky fingers."""
        axis = p[MIDDLE_MCP, :2] - p[config.WRIST, :2]
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        return [
            float(np.dot(p[tip, :2] - p[pip, :2], axis)) > 0.0
            for tip, pip in zip(FINGER_TIPS, FINGER_PIPS)
        ]

    def thumb_extended(self, p: np.ndarray) -> bool:
        """Thumb is extended if its tip is far from the pinky MCP."""
        dist = np.linalg.norm(p[THUMB_TIP, :2] - p[PINKY_MCP, :2])
        return dist / self._palm_size(p) > THUMB_EXTENDED_RATIO

    def thumb_direction(self, p: np.ndarray) -> str:
        """'up', 'down' or 'side' based on the thumb tip vs. its MCP."""
        dy = (p[THUMB_TIP, 1] - p[THUMB_MCP, 1]) / self._palm_size(p)
        if dy < -THUMB_DIRECTION_RATIO:
            return "up"
        if dy > THUMB_DIRECTION_RATIO:
            return "down"
        return "side"

    def predict_one(self, landmarks) -> str:
        """Classify a single hand given (21, 3) raw landmarks."""
        p = landmarks_to_array(landmarks)
        index, middle, ring, pinky = self.finger_states(p)
        n_extended = sum((index, middle, ring, pinky))
        palm = self._palm_size(p)
        thumb_index_gap = np.linalg.norm(p[THUMB_TIP, :2] - p[INDEX_TIP, :2]) / palm

        if thumb_index_gap < OK_TOUCH_RATIO and middle and ring and pinky:
            return "ok"
        if n_extended == 4:
            return "palm"
        if index and middle and not ring and not pinky:
            return "peace"
        if n_extended == 0:
            if self.thumb_extended(p):
                direction = self.thumb_direction(p)
                if direction == "up":
                    return "like"
                if direction == "down":
                    return "dislike"
            return "fist"
        if n_extended >= 3:
            return "palm"
        if n_extended == 2:
            return "peace"
        return "fist"

    def predict(self, landmarks_batch: Iterable) -> np.ndarray:
        """Classify a batch of raw landmark arrays (N, 21, 3) or (N, 63)."""
        return np.array([self.predict_one(np.asarray(lm).reshape(21, 3))
                         for lm in landmarks_batch])

    def predict_proba(self, landmarks_batch: Iterable) -> np.ndarray:
        """One-hot pseudo-probabilities for interface compatibility."""
        preds = self.predict(landmarks_batch)
        proba = np.zeros((len(preds), config.NUM_CLASSES), dtype=np.float32)
        for i, label in enumerate(preds):
            proba[i, config.CLASS_TO_ID[label]] = 1.0
        return proba
