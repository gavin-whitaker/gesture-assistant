"""Draw the recognition overlay (skeleton, box, labels) onto a BGR frame."""

from __future__ import annotations

from typing import Optional

import cv2
import mediapipe as mp

from src.assistant import FrameState

GREEN, WHITE, YELLOW, GRAY = (80, 220, 80), (255, 255, 255), (0, 220, 255), (160, 160, 160)


def draw_text(frame, text: str, org, color=WHITE, scale: float = 0.7, thickness: int = 2) -> None:
    """Outlined text that stays readable on any background."""
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def landmark_bbox(landmarks, width: int, height: int, pad: int = 20) -> tuple[int, int, int, int]:
    xs = [lm.x * width for lm in landmarks.landmark]
    ys = [lm.y * height for lm in landmarks.landmark]
    return (max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
            min(width, int(max(xs)) + pad), min(height, int(max(ys)) + pad))


def draw_hand(frame, state: FrameState) -> None:
    """Skeleton, bounding box and label for the detected hand."""
    res = state.result
    if res.detection is None:
        return
    h, w = frame.shape[:2]
    mp.solutions.drawing_utils.draw_landmarks(
        frame, res.detection.landmarks, mp.solutions.hands.HAND_CONNECTIONS,
        mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
        mp.solutions.drawing_styles.get_default_hand_connections_style(),
    )
    x0, y0, x1, y1 = landmark_bbox(res.detection.landmarks, w, h)
    color = GREEN if res.label else GRAY
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
    name = res.label or f"{res.raw_label}?"
    draw_text(frame, f"{res.handedness or ''} {name} ({res.confidence:.2f})".strip(),
              (x0, max(25, y0 - 10)), color)


def draw_hold_bar(frame, progress: float, label: str) -> None:
    if progress <= 0:
        return
    h, w = frame.shape[:2]
    x0, y0, bar_w = w // 2 - 150, h - 60, 300
    draw_text(frame, label, (x0, y0 - 12), YELLOW, scale=0.7)
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + 18), WHITE, 2)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bar_w * progress), y0 + 18), YELLOW, -1)


def draw_overlay(frame, state: FrameState, fps: float, model_name: str,
                 last_action: Optional[str], dry_run: bool) -> None:
    """Full overlay used by the standalone OpenCV window."""
    h, w = frame.shape[:2]
    draw_hand(frame, state)
    draw_text(frame, f"FPS: {fps:5.1f}", (10, 30))
    draw_text(frame, f"Model: {model_name}{'  [DRY RUN]' if dry_run else ''}", (10, 60), scale=0.6)
    draw_text(frame, f"Stable: {state.stable or '-'} ({state.hand or '-'})", (10, 90), YELLOW, scale=0.6)
    if last_action:
        draw_text(frame, f"Action: {last_action}", (10, h - 20), YELLOW)
    draw_text(frame, "q: quit", (w - 110, 30), GRAY, scale=0.6)
    if state.hold_binding is not None:
        draw_hold_bar(frame, state.hold_progress, state.hold_binding.describe())
