"""Per-frame gesture recognition shared by the CLI and the desktop app.

``GestureRecognizer`` turns a BGR camera frame into a :class:`FrameResult`
(label, confidence, handedness, raw detection). Class names come from the
loaded model, so retrained models with custom gestures work unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from src.dataset_extractor import HandDetection, create_hands, detect_hand
from src.feature_engineering import extract_features_from_points
from src.models import load_model, model_class_names, resolve_model_name


@dataclass
class FrameResult:
    """Recognition output for one frame."""

    label: Optional[str]            # None if no hand or below min confidence
    confidence: float
    handedness: Optional[str]       # "left" / "right" (frame is mirrored)
    detection: Optional[HandDetection]
    raw_label: Optional[str] = None  # best guess even when below threshold


class GestureRecognizer:
    """MediaPipe hand detection + gesture classification for video frames."""

    def __init__(self, model_name: str = "auto", min_confidence: float = 0.6):
        self.min_confidence = min_confidence
        self.model_name = resolve_model_name(model_name)
        self.model = load_model(self.model_name)
        self.classes = model_class_names(self.model)
        self._hands: Any = None

    def open(self) -> "GestureRecognizer":
        if self._hands is None:
            self._hands = create_hands(static=False)
        return self

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def __enter__(self) -> "GestureRecognizer":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    def classify(self, points: np.ndarray) -> tuple[str, float]:
        """Classify one hand given (21, 3) aspect-corrected landmarks."""
        if self.model_name == "heuristic":
            return self.model.predict_one(points), 1.0
        feats = extract_features_from_points(points).reshape(1, -1)
        proba = np.asarray(self.model.predict_proba(feats))[0]
        idx = int(np.argmax(proba))
        return self.classes[idx], float(proba[idx])

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        """Detect and classify the hand in an (already mirrored) frame.

        MediaPipe assumes mirrored (selfie) input when reporting handedness,
        so on a mirrored frame "left"/"right" match the user's real hand.
        """
        self.open()
        det = detect_hand(self._hands, frame_bgr)
        if det is None:
            return FrameResult(None, 0.0, None, None)
        label, conf = self.classify(det.points)
        hand = det.handedness.lower()
        accepted = label if conf >= self.min_confidence else None
        return FrameResult(accepted, conf, hand, det, raw_label=label)
