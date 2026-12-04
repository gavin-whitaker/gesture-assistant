"""Live tab: camera preview, recognition status and activity log."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from app.engine import EngineThread


class PreviewLabel(QLabel):
    """Shows frames scaled to fit while keeping the aspect ratio."""

    def __init__(self, placeholder: str):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: #111; color: #aaa; border-radius: 8px;")
        self.placeholder = placeholder

    def show_frame(self, image: QImage) -> None:
        self.setPixmap(QPixmap.fromImage(image).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def clear_frame(self) -> None:
        self.clear()
        self.setText(self.placeholder)


class LiveView(QWidget):
    def __init__(self, controller: ProfileController, engine: EngineThread):
        super().__init__()
        self.controller = controller
        self.engine = engine

        self.preview = PreviewLabel("Camera is off. Press Start.")
        self.start_btn = QPushButton("Start")
        self.start_btn.setMinimumHeight(36)
        self.start_btn.clicked.connect(self.toggle)
        self.dry_run = QCheckBox("Dry run (log actions only)")
        self.dry_run.setChecked(controller.profile.settings.dry_run)
        self.dry_run.toggled.connect(self._dry_run_toggled)

        self.status = QLabel("Stopped")
        self.gesture = QLabel("-")
        self.gesture.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.confidence = QProgressBar()
        self.confidence.setRange(0, 100)
        self.confidence.setFormat("%v%")
        self.hand = QLabel("-")
        self.stable = QLabel("-")
        self.fps = QLabel("-")
        self.model = QLabel("-")
        self.hold = QProgressBar()
        self.hold.setRange(0, 100)
        self.hold.setFormat("")
        self.hold_label = QLabel(" ")
        self.last_action = QLabel("-")
        self.last_action.setWordWrap(True)

        status_box = QGroupBox("Recognition")
        form = QFormLayout(status_box)
        form.addRow("Status", self.status)
        form.addRow("Gesture", self.gesture)
        form.addRow("Confidence", self.confidence)
        form.addRow("Hand", self.hand)
        form.addRow("Confirmed", self.stable)
        form.addRow("Hold", self.hold)
        form.addRow("", self.hold_label)
        form.addRow("Last action", self.last_action)
        form.addRow("Model", self.model)
        form.addRow("FPS", self.fps)

        side = QVBoxLayout()
        side.addWidget(self.start_btn)
        side.addWidget(self.dry_run)
        side.addWidget(status_box)
        side.addStretch(1)
        side_w = QWidget()
        side_w.setLayout(side)
        side_w.setFixedWidth(300)

        top = QHBoxLayout()
        top.addWidget(self.preview, 1)
        top.addWidget(side_w)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMaximumHeight(160)
        self.log.setPlaceholderText("Activity log")

        layout = QVBoxLayout(self)
        layout.addLayout(top, 1)
        layout.addWidget(self.log)

        engine.frame_ready.connect(self.preview.show_frame)
        engine.state_changed.connect(self._on_state)
        engine.running_changed.connect(self._on_running)
        engine.log_message.connect(self.append_log)
        engine.error.connect(lambda msg: self.append_log(f"Error: {msg}"))
        controller.changed.connect(self._on_profile_changed)

    def toggle(self) -> None:
        if self.engine.isRunning():
            self.engine.stop_engine(wait=False)
            self.start_btn.setEnabled(False)
        else:
            self.engine.update_profile(self.controller.profile)
            self.engine.start_engine()
            self.start_btn.setEnabled(False)

    def append_log(self, message: str) -> None:
        self.log.appendPlainText(f"{time.strftime('%H:%M:%S')}  {message}")

    def _dry_run_toggled(self, checked: bool) -> None:
        self.controller.profile.settings.dry_run = checked
        self.controller.save()

    def _on_profile_changed(self, _reload: bool) -> None:
        self.dry_run.blockSignals(True)
        self.dry_run.setChecked(self.controller.profile.settings.dry_run)
        self.dry_run.blockSignals(False)

    def _on_running(self, running: bool) -> None:
        self.start_btn.setEnabled(True)
        self.start_btn.setText("Stop" if running else "Start")
        self.status.setText("Running" if running else "Stopped")
        if not running:
            self.preview.clear_frame()
            for w in (self.gesture, self.hand, self.stable, self.fps):
                w.setText("-")
            self.confidence.setValue(0)
            self.hold.setValue(0)

    def _on_state(self, s: dict) -> None:
        label = s["label"] or (f"{s['raw_label']}?" if s["raw_label"] else "no hand")
        self.gesture.setText(label)
        self.confidence.setValue(int(round(s["confidence"] * 100)))
        self.hand.setText(s["hand"] or "-")
        self.stable.setText(f"{s['stable']} ({s['stable_hand']})" if s["stable"] else "-")
        self.fps.setText(f"{s['fps']:.1f}")
        self.model.setText(s["model"])
        self.hold.setValue(int(s["hold_progress"] * 100))
        self.hold_label.setText(s["hold_label"] or " ")
        if s["fired"]:
            self.last_action.setText(", ".join(s["fired"]))
