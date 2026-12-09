"""Background camera + recognition loop for the desktop app."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src.assistant import AssistantCore
from src.camera import open_camera
from src.custom_gestures import SampleRecorder, SampleStore
from src.overlay import draw_hand
from src.profile import Profile

log = logging.getLogger(__name__)
PREVIEW_WIDTH = 720
STATE_INTERVAL = 1 / 15


class EngineThread(QThread):
    """Runs the camera loop; communicates with the UI only through signals."""

    frame_ready = Signal(QImage)
    state_changed = Signal(dict)
    log_message = Signal(str)
    running_changed = Signal(bool)
    recording_progress = Signal(str, int, int)   # message, done, total
    recording_finished = Signal(str, int)        # gesture, total samples stored
    error = Signal(str)

    def __init__(self, profile: Profile, samples: SampleStore):
        super().__init__()
        self._profile = profile
        self._samples = samples
        self._lock = threading.Lock()
        self._pending: Optional[tuple[Profile, bool]] = None
        self._stop_flag = False
        self._recorder: Optional[SampleRecorder] = None
        self._record_start = 0.0
        self.preview_enabled = True

    # ------------------------------------------------------ control (UI thread)
    def start_engine(self) -> None:
        if not self.isRunning():
            self._stop_flag = False
            self.start()

    def stop_engine(self, wait: bool = True) -> None:
        self._stop_flag = True
        if wait:
            self.wait(5000)

    def update_profile(self, profile: Profile, reload_model: bool = False) -> None:
        with self._lock:
            prev_reload = self._pending[1] if self._pending else False
            self._pending = (profile, reload_model or prev_reload)
            self._profile = profile

    def start_recording(self, gesture: str, count: int, delay: float = 3.0) -> None:
        with self._lock:
            self._recorder = SampleRecorder(gesture, count)
            self._record_start = time.monotonic() + delay
        self.start_engine()

    def cancel_recording(self) -> None:
        with self._lock:
            self._recorder = None
        self.recording_progress.emit("Recording cancelled.", 0, 0)

    # ------------------------------------------------------- loop (worker thread)
    def _request_stop(self) -> None:
        self.log_message.emit("Camera closed by gesture.")
        self._stop_flag = True

    def run(self) -> None:
        cap = None
        core = None
        try:
            with self._lock:
                profile, self._pending = self._profile, None
            self.log_message.emit("Starting camera...")
            core = AssistantCore(profile, logger=self.log_message.emit, on_quit=self._request_stop)
            cap, index = open_camera(profile.settings.camera)
            if index != profile.settings.camera:
                self.log_message.emit(f"Camera {profile.settings.camera} unavailable; "
                                      f"using camera {index}.")
            self.running_changed.emit(True)
            self.log_message.emit(f"Assistant running (model: {core.recognizer.model_name}).")
            self._loop(cap, core)
        except Exception as exc:
            log.exception("Engine failed")
            self.error.emit(str(exc))
        finally:
            if cap is not None:
                cap.release()
            if core is not None:
                core.close()
            self.running_changed.emit(False)

    def _loop(self, cap, core: AssistantCore) -> None:
        fps, prev, last_state = 0.0, time.perf_counter(), 0.0
        while not self._stop_flag:
            with self._lock:
                pending, self._pending = self._pending, None
                recorder = self._recorder
            if pending is not None:
                core.apply_profile(pending[0], reload_model=pending[1])
                self.log_message.emit("Settings applied.")

            ok, frame = cap.read()
            if not ok:
                self.error.emit("Lost the camera feed.")
                break
            frame = cv2.flip(frame, 1)
            if core.triggers_enabled != (recorder is None):
                core.set_triggers_enabled(recorder is None)
            state = core.process(frame)

            if recorder is not None:
                self._step_recording(recorder, state)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            if self.preview_enabled:
                draw_hand(frame, state)
                self.frame_ready.emit(self._to_qimage(frame))
            if now - last_state >= STATE_INTERVAL or state.events:
                last_state = now
                res = state.result
                self.state_changed.emit({
                    "label": res.label, "raw_label": res.raw_label,
                    "confidence": res.confidence, "hand": res.handedness,
                    "stable": state.stable, "stable_hand": state.hand,
                    "hold_progress": state.hold_progress,
                    "hold_label": state.hold_binding.describe() if state.hold_binding else "",
                    "fps": fps, "model": core.recognizer.model_name,
                    "fired": [core.profile.macros[e.binding.macro].name
                              for e in state.events if e.binding.macro in core.profile.macros],
                })

    def _step_recording(self, recorder: SampleRecorder, state) -> None:
        remaining = self._record_start - time.monotonic()
        if remaining > 0:
            self.recording_progress.emit(f"Get ready: show '{recorder.gesture}' in "
                                         f"{remaining:.0f}...", 0, recorder.target)
            return
        det = state.result.detection
        recorder.add(det.points if det is not None else None)
        n = len(recorder.samples)
        hint = "" if det is not None else " (no hand visible)"
        self.recording_progress.emit(f"Recording '{recorder.gesture}': {n}/{recorder.target}"
                                     f" - move your hand slightly{hint}", n, recorder.target)
        if recorder.done:
            total = self._samples.add(recorder.gesture, recorder.points)
            with self._lock:
                self._recorder = None
            self.recording_finished.emit(recorder.gesture, total)

    @staticmethod
    def _to_qimage(frame_bgr: np.ndarray) -> QImage:
        h, w = frame_bgr.shape[:2]
        if w > PREVIEW_WIDTH:
            frame_bgr = cv2.resize(frame_bgr, (PREVIEW_WIDTH, int(h * PREVIEW_WIDTH / w)))
            h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
