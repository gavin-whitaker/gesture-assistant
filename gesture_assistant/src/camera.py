"""Camera opening with fallback across device indices."""

from __future__ import annotations

import cv2

from src import config

CAPTURE_SIZE = (1280, 720)


def open_camera(preferred: int, max_index: int = 3) -> tuple[cv2.VideoCapture, int]:
    """Open the preferred camera, falling back to any other working index.

    Returns the capture and the index actually used. Capture is requested at
    720p: MediaPipe gains nothing from 1080p and it roughly halves FPS.
    """
    for index in [preferred] + [i for i in range(max_index) if i != preferred]:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
            cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
            if cap.read()[0]:
                return cap, index
        cap.release()
    raise RuntimeError("Could not open any camera. On macOS, allow camera access in "
                       "System Settings > Privacy & Security > Camera.")
