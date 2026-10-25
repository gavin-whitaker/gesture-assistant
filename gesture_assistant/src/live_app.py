"""Real-time webcam gesture recognition driving desktop actions.

Pipeline per frame: mirror -> MediaPipe Hands -> feature extraction ->
classifier -> TemporalDebouncer -> DesktopActions, with an overlay showing
the bounding box, hand skeleton, prediction, confidence, and FPS.

Usage:
    python -m src.live_app [--model {heuristic,svm,rf,mlp}] [--dry-run]
                           [--camera 0] [--min-confidence 0.6]
Press 'q' (or Esc) to quit.
"""

from __future__ import annotations

import argparse
import time
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from src import config
from src.dataset_extractor import create_hands, detect_hand
from src.debouncer import HoldDetector, TemporalDebouncer
from src.desktop_actions import DesktopActions
from src.feature_engineering import extract_features_from_points
from src.models import MODEL_NAMES, load_model

REPEATABLE_GESTURES = {"like", "dislike"}
GREEN, WHITE, YELLOW, GRAY = (80, 220, 80), (255, 255, 255), (0, 220, 255), (160, 160, 160)


class GesturePredictor:
    """Wrap any model so it returns (label, confidence) for one hand."""

    def __init__(self, name: str):
        self.name = name
        self.model = load_model(name)

    def predict(self, points: np.ndarray) -> tuple[str, float]:
        if self.name == "heuristic":
            return self.model.predict_one(points), 1.0
        feats = extract_features_from_points(points).reshape(1, -1)
        proba = np.asarray(self.model.predict_proba(feats))[0]
        cid = int(np.argmax(proba))
        return config.ID_TO_CLASS[cid], float(proba[cid])


def draw_text(frame, text: str, org, color=WHITE, scale: float = 0.7, thickness: int = 2) -> None:
    """Draw outlined text for readability on any background."""
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def landmark_bbox(landmarks, width: int, height: int, pad: int = 20) -> tuple[int, int, int, int]:
    xs = [lm.x * width for lm in landmarks.landmark]
    ys = [lm.y * height for lm in landmarks.landmark]
    return (max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
            min(width, int(max(xs)) + pad), min(height, int(max(ys)) + pad))


def draw_overlay(frame, detection, label: Optional[str], confidence: float,
                 stable: Optional[str], fps: float, model_name: str,
                 last_action: Optional[str], dry_run: bool,
                 exit_progress: float = 0.0) -> None:
    h, w = frame.shape[:2]
    if detection is not None:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, detection.landmarks, mp.solutions.hands.HAND_CONNECTIONS,
            mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
            mp.solutions.drawing_styles.get_default_hand_connections_style(),
        )
        x0, y0, x1, y1 = landmark_bbox(detection.landmarks, w, h)
        color = GREEN if label else GRAY
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        text = f"{label} ({confidence:.2f})" if label else f"uncertain ({confidence:.2f})"
        draw_text(frame, text, (x0, max(25, y0 - 10)), color)

    draw_text(frame, f"FPS: {fps:5.1f}", (10, 30))
    draw_text(frame, f"Model: {model_name}{'  [DRY RUN]' if dry_run else ''}", (10, 60), scale=0.6)
    draw_text(frame, f"Stable: {stable or '-'}", (10, 90), YELLOW, scale=0.6)
    if last_action:
        draw_text(frame, f"Action: {last_action}", (10, h - 20), YELLOW)
    draw_text(frame, f"q or hold {config.EXIT_GESTURE}: quit", (w - 260, 30), GRAY, scale=0.6)
    if exit_progress > 0:
        x0, y0, bar_w = w // 2 - 150, h // 2, 300
        draw_text(frame, "Closing...", (x0, y0 - 15), YELLOW, scale=0.9)
        cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + 20), WHITE, 2)
        cv2.rectangle(frame, (x0, y0), (x0 + int(bar_w * exit_progress), y0 + 20), YELLOW, -1)


def open_camera(preferred: int, max_index: int = 3) -> cv2.VideoCapture:
    """Open the preferred camera, falling back to any other working index."""
    for index in [preferred] + [i for i in range(max_index) if i != preferred]:
        cap = cv2.VideoCapture(index)
        if cap.isOpened() and cap.read()[0]:
            if index != preferred:
                print(f"Camera {preferred} unavailable; using camera {index}.")
            return cap
        cap.release()
    raise RuntimeError("Could not open any camera. On macOS, grant camera "
                       "access to your terminal in System Settings.")


def run(model_name: str, camera: int, dry_run: bool, min_confidence: float) -> None:
    predictor = GesturePredictor(model_name)
    debouncer = TemporalDebouncer(repeat_labels=REPEATABLE_GESTURES)
    exit_hold = HoldDetector()
    actions = DesktopActions(dry_run=dry_run)

    cap = open_camera(camera)
    cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)

    fps, prev_time = 0.0, time.perf_counter()
    last_action, last_action_time = None, 0.0
    window = "Gesture Assistant"
    first_frame = True
    try:
        with create_hands(static=False) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame grab failed; exiting.")
                    break
                frame = cv2.flip(frame, 1)

                detection = detect_hand(hands, frame)
                label, confidence = None, 0.0
                if detection is not None:
                    label, confidence = predictor.predict(detection.points)
                    if confidence < min_confidence:
                        label = None

                fired = debouncer.update(label)
                exit_progress = exit_hold.update(debouncer.stable_label)
                if exit_progress >= 1.0:
                    print("Exit gesture held; closing.")
                    break
                if fired and fired != config.EXIT_GESTURE:
                    last_action = actions.execute(fired)
                    last_action_time = time.perf_counter()
                if last_action and time.perf_counter() - last_action_time > 2.0:
                    last_action = None

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if dt > 0 else fps

                draw_overlay(frame, detection, label, confidence, debouncer.stable_label,
                             fps, model_name, last_action, dry_run, exit_progress)
                cv2.imshow(window, frame)
                if first_frame:
                    cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
                    first_frame = False
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time gesture-controlled desktop assistant.")
    parser.add_argument("--model", choices=MODEL_NAMES, default="mlp")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--dry-run", action="store_true",
                        help="Log actions instead of sending OS key events.")
    parser.add_argument("--min-confidence", type=float, default=config.MIN_CONFIDENCE)
    args = parser.parse_args()
    run(args.model, args.camera, args.dry_run, args.min_confidence)


if __name__ == "__main__":
    main()
