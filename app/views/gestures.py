"""Gestures tab: record samples, add new gestures and retrain the model."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from app.engine import EngineThread
from app.views.live import PreviewLabel
from src import config
from src.custom_gestures import (
    DEFAULT_RECORD_COUNT,
    MIN_SAMPLES,
    reset_custom_model,
    train_custom_model,
    validate_gesture_name,
)


class TrainWorker(QThread):
    progress = Signal(int, int, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def run(self) -> None:
        try:
            result = train_custom_model(on_progress=lambda e, n, acc: self.progress.emit(e, n, acc))
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class GesturesView(QWidget):
    def __init__(self, controller: ProfileController, engine: EngineThread):
        super().__init__()
        self.controller = controller
        self.engine = engine
        self.worker: TrainWorker | None = None

        intro = QLabel(
            "Record a brand-new gesture, or add your own samples to a built-in one to make "
            "it recognize your hand better. Then retrain the model (about a minute). "
            f"Aim for {DEFAULT_RECORD_COUNT}+ samples per gesture and vary the angle and "
            "distance a little while recording.")
        intro.setWordWrap(True)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Gesture", "Type", "Your samples", "In current model"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.record_new_btn = QPushButton("Record new gesture...")
        self.record_new_btn.clicked.connect(self.record_new)
        self.add_samples_btn = QPushButton("Add samples to selected")
        self.add_samples_btn.clicked.connect(self.add_samples)
        self.delete_btn = QPushButton("Delete my samples")
        self.delete_btn.clicked.connect(self.delete_samples)
        self.cancel_btn = QPushButton("Cancel recording")
        self.cancel_btn.clicked.connect(self.engine.cancel_recording)
        self.cancel_btn.setEnabled(False)
        row1 = QHBoxLayout()
        for b in (self.record_new_btn, self.add_samples_btn, self.delete_btn, self.cancel_btn):
            row1.addWidget(b)
        row1.addStretch(1)

        self.train_btn = QPushButton("Retrain model")
        self.train_btn.clicked.connect(self.retrain)
        self.reset_btn = QPushButton("Reset to default model")
        self.reset_btn.clicked.connect(self.reset_model)
        row2 = QHBoxLayout()
        row2.addWidget(self.train_btn)
        row2.addWidget(self.reset_btn)
        row2.addStretch(1)

        self.status = QLabel(" ")
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.preview = PreviewLabel("The camera preview appears here while recording.")
        self.preview.setMaximumHeight(260)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(self.table, 1)
        layout.addLayout(row1)
        layout.addLayout(row2)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addWidget(self.preview)

        engine.recording_progress.connect(self._on_record_progress)
        engine.recording_finished.connect(self._on_record_finished)
        engine.frame_ready.connect(self._on_frame)
        engine.running_changed.connect(lambda r: None if r else self.preview.clear_frame())
        controller.changed.connect(lambda _: self.refresh())
        self.refresh()

    # ------------------------------------------------------------------ table
    def refresh(self) -> None:
        counts = self.controller.samples.counts()
        in_model = set(self.controller.model_gestures())
        gestures = list(config.CLASSES) + [g for g in counts if g not in config.CLASSES]
        self.table.setRowCount(len(gestures))
        for row, g in enumerate(gestures):
            built_in = g in config.CLASSES
            values = [g, "Built-in" if built_in else "Custom", str(counts.get(g, 0)),
                      "Yes" if g in in_model else "No - retrain"]
            for col, v in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(v))

    def _selected_gesture(self) -> str | None:
        row = self.table.currentRow()
        item = self.table.item(row, 0) if row >= 0 else None
        return item.text() if item else None

    # -------------------------------------------------------------- recording
    def _start_recording(self, gesture: str) -> None:
        count, ok = QInputDialog.getInt(self, "Record samples", f"Samples to record for '{gesture}':",
                                        DEFAULT_RECORD_COUNT, MIN_SAMPLES, 1000, 10)
        if not ok:
            return
        self.cancel_btn.setEnabled(True)
        self.record_new_btn.setEnabled(False)
        self.add_samples_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, count)
        self.progress.setValue(0)
        self.engine.update_profile(self.controller.profile)
        self.engine.start_recording(gesture, count)

    def record_new(self) -> None:
        name, ok = QInputDialog.getText(self, "New gesture",
                                        "Name for the new gesture (e.g. rock, call, three):")
        if not ok:
            return
        name = name.strip().lower()
        error = validate_gesture_name(name)
        if error:
            QMessageBox.warning(self, "Invalid name", error)
            return
        self._start_recording(name)

    def add_samples(self) -> None:
        g = self._selected_gesture()
        if g:
            self._start_recording(g)

    def delete_samples(self) -> None:
        g = self._selected_gesture()
        if not g or not self.controller.samples.counts().get(g):
            return
        extra = "" if g in config.CLASSES else " The gesture disappears after retraining."
        if QMessageBox.question(self, "Delete samples",
                                f"Delete all your samples for '{g}'?{extra}") \
                == QMessageBox.StandardButton.Yes:
            self.controller.samples.delete(g)
            self.refresh()

    def _on_frame(self, image) -> None:
        if self.cancel_btn.isEnabled():
            self.preview.show_frame(image)

    def _on_record_progress(self, message: str, done: int, total: int) -> None:
        self.status.setText(message)
        if total:
            self.progress.setValue(done)
        else:
            self._recording_ended()

    def _on_record_finished(self, gesture: str, total: int) -> None:
        self._recording_ended()
        self.status.setText(f"Saved. '{gesture}' now has {total} samples. "
                            "Press 'Retrain model' when you're done recording.")
        self.refresh()

    def _recording_ended(self) -> None:
        self.cancel_btn.setEnabled(False)
        self.record_new_btn.setEnabled(True)
        self.add_samples_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.preview.clear_frame()

    # --------------------------------------------------------------- training
    def retrain(self) -> None:
        if self.worker and self.worker.isRunning():
            return
        self.worker = TrainWorker()
        self.worker.progress.connect(self._on_train_progress)
        self.worker.finished_ok.connect(self._on_trained)
        self.worker.failed.connect(self._on_train_failed)
        self.train_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("Preparing training data...")
        self.worker.start()

    def _on_train_progress(self, epoch: int, total: int, acc: float) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(epoch)
        self.status.setText(f"Training... epoch {epoch}/{total} (validation accuracy {acc:.1%})")

    def _on_trained(self, result) -> None:
        self.train_btn.setEnabled(True)
        self.progress.setVisible(False)
        custom = [c for c in result.classes if c not in config.CLASSES]
        details = ", ".join(f"{c} {result.per_class_accuracy.get(c, 0):.0%}" for c in custom)
        self.status.setText(
            f"Done. Overall accuracy on held-out samples: {result.val_accuracy:.1%}"
            + (f". New gestures: {details}." if details else ".")
            + " The assistant now uses this model.")
        s = self.controller.profile.settings
        if s.model not in ("auto", "custom"):
            s.model = "auto"
        self.controller.save(reload_model=True)

    def _on_train_failed(self, message: str) -> None:
        self.train_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.status.setText(f"Training failed: {message}")

    def reset_model(self) -> None:
        if not config.USER_MLP_PATH.exists():
            self.status.setText("Already using the default model.")
            return
        if QMessageBox.question(self, "Reset model",
                                "Go back to the original 6-gesture model? Your recorded "
                                "samples are kept.") == QMessageBox.StandardButton.Yes:
            reset_custom_model()
            self.controller.save(reload_model=True)
            self.status.setText("Using the default model.")
