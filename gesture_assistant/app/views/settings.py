"""Settings tab: camera, model, timing, startup and permissions."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app import system
from app.controller import ProfileController
from src import config
from src.models import APP_MODEL_CHOICES

MODEL_LABELS = {
    "auto": "Automatic (your retrained model if you have one, otherwise MLP)",
    "custom": "Your retrained model",
    "mlp": "MLP (default 6 gestures)",
    "svm": "SVM (default 6 gestures)",
    "rf": "Random Forest (default 6 gestures)",
    "heuristic": "Rule-based heuristic (default 6 gestures)",
}


class SettingsView(QWidget):
    def __init__(self, controller: ProfileController):
        super().__init__()
        self.controller = controller
        s = controller.profile.settings

        self.camera = QSpinBox()
        self.camera.setRange(0, 4)
        self.camera.setToolTip("With an iPhone nearby, 0 is usually the iPhone and 1 the "
                               "MacBook camera. Falls back to another camera if unavailable.")
        self.model = QComboBox()
        for m in APP_MODEL_CHOICES:
            self.model.addItem(MODEL_LABELS[m], m)
        self.min_conf = QDoubleSpinBox()
        self.min_conf.setRange(0.0, 0.99)
        self.min_conf.setSingleStep(0.05)
        self.window = QSpinBox()
        self.window.setRange(1, 30)
        self.window.setSuffix(" frames")
        self.threshold = QSpinBox()
        self.threshold.setRange(1, 30)
        self.threshold.setSuffix(" frames")
        self.cooldown = QDoubleSpinBox()
        self.cooldown.setRange(0.1, 10.0)
        self.cooldown.setSingleStep(0.1)
        self.cooldown.setSuffix(" s")
        self.dry_run = QCheckBox("Dry run: log actions instead of performing them")
        self.start_on_launch = QCheckBox("Start the camera when the app opens")
        self.login = QCheckBox("Open Gesture Assistant at login (in the menu bar)")

        rec = QGroupBox("Recognition")
        f = QFormLayout(rec)
        f.addRow("Camera", self.camera)
        f.addRow("Model", self.model)
        f.addRow("Minimum confidence", self.min_conf)
        f.addRow("Frames considered", self.window)
        f.addRow("Frames that must agree", self.threshold)
        f.addRow("Cooldown / repeat interval", self.cooldown)
        f.addRow("", self.dry_run)

        startup = QGroupBox("Startup")
        sv = QVBoxLayout(startup)
        sv.addWidget(self.start_on_launch)
        sv.addWidget(self.login)

        perms = QGroupBox("Permissions")
        pv = QVBoxLayout(perms)
        self.ax_status = QLabel()
        pv.addWidget(self.ax_status)
        pv.addWidget(QLabel("Camera: macOS asks the first time the camera starts. "
                            "Window moves and AppleScript may also ask to control other apps."))
        prow = QHBoxLayout()
        for text, pane in (("Accessibility settings", "accessibility"),
                           ("Camera settings", "camera"), ("Automation settings", "automation")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, p=pane: system.open_settings_pane(p))
            prow.addWidget(b)
        refresh = QPushButton("Re-check")
        refresh.clicked.connect(self._refresh_permissions)
        prow.addWidget(refresh)
        prow.addStretch(1)
        pv.addLayout(prow)

        data = QGroupBox("Data")
        drow = QHBoxLayout(data)
        for text, slot in (("Open data folder", lambda: system.reveal_in_finder(config.APP_SUPPORT_DIR)),
                           ("Open log file", lambda: system.reveal_in_finder(config.LOG_PATH)),
                           ("Reset everything to defaults", self._reset)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            drow.addWidget(b)
        drow.addStretch(1)

        layout = QVBoxLayout(self)
        for w in (rec, startup, perms, data):
            layout.addWidget(w)
        layout.addStretch(1)

        self._load(s)
        for w in (self.camera, self.window, self.threshold):
            w.valueChanged.connect(self._save)
        for w in (self.min_conf, self.cooldown):
            w.valueChanged.connect(self._save)
        self.model.currentIndexChanged.connect(lambda _: self._save(reload_model=True))
        for w in (self.dry_run, self.start_on_launch):
            w.toggled.connect(self._save)
        self.login.toggled.connect(self._toggle_login)
        controller.changed.connect(lambda _: self._load(controller.profile.settings))
        self._refresh_permissions()

    def _load(self, s) -> None:
        widgets = (self.camera, self.model, self.min_conf, self.window, self.threshold,
                   self.cooldown, self.dry_run, self.start_on_launch, self.login)
        for w in widgets:
            w.blockSignals(True)
        self.camera.setValue(s.camera)
        self.model.setCurrentIndex(max(0, self.model.findData(s.model)))
        self.min_conf.setValue(s.min_confidence)
        self.window.setValue(s.window_size)
        self.threshold.setValue(s.consistency_threshold)
        self.cooldown.setValue(s.cooldown_seconds)
        self.dry_run.setChecked(s.dry_run)
        self.start_on_launch.setChecked(s.start_on_launch)
        self.login.setChecked(system.launch_at_login_enabled())
        for w in widgets:
            w.blockSignals(False)

    def _save(self, *_args, reload_model: bool = False) -> None:
        s = self.controller.profile.settings
        s.camera = self.camera.value()
        s.model = self.model.currentData()
        s.min_confidence = round(self.min_conf.value(), 2)
        s.window_size = self.window.value()
        s.consistency_threshold = min(self.threshold.value(), s.window_size)
        s.cooldown_seconds = round(self.cooldown.value(), 2)
        s.dry_run = self.dry_run.isChecked()
        s.start_on_launch = self.start_on_launch.isChecked()
        if s.model == "custom" and not config.USER_MLP_PATH.exists():
            QMessageBox.information(self, "No retrained model",
                                    "Record a gesture and retrain in the Gestures tab first.")
            s.model = "auto"
        self.controller.save(reload_model=reload_model)

    def _toggle_login(self, enabled: bool) -> None:
        try:
            system.set_launch_at_login(enabled)
            self.controller.profile.settings.launch_at_login = enabled
            self.controller.save()
        except OSError as exc:
            QMessageBox.warning(self, "Launch at login", str(exc))

    def _refresh_permissions(self) -> None:
        if system.accessibility_trusted():
            self.ax_status.setText("Accessibility: allowed (key presses and window control work).")
            self.ax_status.setStyleSheet("color: #27ae60")
        else:
            self.ax_status.setText("Accessibility: NOT allowed. Shortcuts and window moves won't "
                                   "work. Add this app in Accessibility settings, then re-check.")
            self.ax_status.setStyleSheet("color: #e67e22")

    def _reset(self) -> None:
        if QMessageBox.question(self, "Reset", "Replace all settings, macros and bindings with "
                                "the defaults? Recorded gesture samples are kept.") \
                == QMessageBox.StandardButton.Yes:
            self.controller.reset_to_defaults()
