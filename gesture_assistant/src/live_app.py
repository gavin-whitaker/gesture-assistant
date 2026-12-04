"""Real-time webcam gesture assistant in a plain OpenCV window (CLI).

Uses the same profile (settings, macros, bindings) as the desktop app:
``~/Library/Application Support/GestureAssistant/profile.json``.

Usage:
    python -m src.live_app [--model {auto,custom,heuristic,svm,rf,mlp}]
                           [--camera N] [--dry-run] [--min-confidence X]
Press 'q' (or Esc) to quit, or use a binding whose macro closes the camera
(by default: hold the OK sign for 1 second).
"""

from __future__ import annotations

import argparse
import time

import cv2

from src import config
from src.assistant import AssistantCore
from src.models import APP_MODEL_CHOICES
from src.overlay import draw_overlay
from src.profile import load_profile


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


def run(profile) -> None:
    quit_requested = False

    def request_quit() -> None:
        nonlocal quit_requested
        quit_requested = True

    core = AssistantCore(profile, logger=print, on_quit=request_quit)
    cap = open_camera(profile.settings.camera)
    cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)

    fps, prev = 0.0, time.perf_counter()
    last_action, last_action_time = None, 0.0
    window, first_frame = "Gesture Assistant", True
    try:
        while not quit_requested:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame grab failed; exiting.")
                break
            frame = cv2.flip(frame, 1)
            state = core.process(frame)
            if state.events:
                b = state.events[-1].binding
                last_action = core.profile.macros[b.macro].name
                last_action_time = time.perf_counter()
            if last_action and time.perf_counter() - last_action_time > 2.0:
                last_action = None

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            draw_overlay(frame, state, fps, core.recognizer.model_name,
                         last_action, profile.settings.dry_run)
            cv2.imshow(window, frame)
            if first_frame:
                cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
                first_frame = False
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        core.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time gesture-controlled desktop assistant.")
    parser.add_argument("--model", choices=APP_MODEL_CHOICES, default=None)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Log actions instead of sending OS key events.")
    parser.add_argument("--min-confidence", type=float, default=None)
    args = parser.parse_args()

    profile = load_profile()
    s = profile.settings
    s.model = args.model or s.model
    s.camera = s.camera if args.camera is None else args.camera
    s.min_confidence = s.min_confidence if args.min_confidence is None else args.min_confidence
    s.dry_run = s.dry_run or args.dry_run
    run(profile)


if __name__ == "__main__":
    main()
