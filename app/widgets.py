"""Reusable widgets: shortcut recorder, app picker, macro step editor."""

from __future__ import annotations

import sys

from PySide6.QtCore import QKeyCombination, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.system import list_applications
from src.macros import MEDIA_KEY_LABELS, STEP_TYPES, validate_step

K = Qt.Key
SPECIAL_KEYS = {
    K.Key_Left: "left", K.Key_Right: "right", K.Key_Up: "up", K.Key_Down: "down",
    K.Key_Return: "enter", K.Key_Enter: "enter", K.Key_Tab: "tab", K.Key_Backtab: "tab",
    K.Key_Space: "space", K.Key_Escape: "esc", K.Key_Backspace: "backspace",
    K.Key_Delete: "delete", K.Key_Home: "home", K.Key_End: "end",
    K.Key_PageUp: "pageup", K.Key_PageDown: "pagedown",
    **{getattr(K, f"Key_F{i}"): f"f{i}" for i in range(1, 21)},
}
SHIFTED = dict(zip('!@#$%^&*()_+{}|:"<>?~', "1234567890-=[]\\;',./`"))


def combination_to_keys(comb: QKeyCombination, mac: bool = sys.platform == "darwin") -> list[str]:
    """Convert a recorded Qt key combination to PyAutoGUI key names.

    On macOS Qt reports Cmd as ControlModifier and Ctrl as MetaModifier.
    """
    mods = comb.keyboardModifiers()
    M = Qt.KeyboardModifier
    keys = []
    if mac:
        if mods & M.MetaModifier:
            keys.append("ctrl")
        if mods & M.AltModifier:
            keys.append("option")
        if mods & M.ShiftModifier:
            keys.append("shift")
        if mods & M.ControlModifier:
            keys.append("command")
    else:
        if mods & M.ControlModifier:
            keys.append("ctrl")
        if mods & M.AltModifier:
            keys.append("alt")
        if mods & M.ShiftModifier:
            keys.append("shift")
        if mods & M.MetaModifier:
            keys.append("win")
    key = comb.key()
    if key in SPECIAL_KEYS:
        keys.append(SPECIAL_KEYS[key])
    elif 0x20 < int(key.value) < 0x7F:
        ch = chr(int(key.value)).lower()
        keys.append(SHIFTED.get(ch, ch))
    return keys


def parse_keys(text: str) -> list[str]:
    return [k.strip().lower() for k in text.replace(",", "+").split("+") if k.strip()]


class KeysEdit(QWidget):
    """Editable 'command+shift+4' field with a click-to-record button."""

    def __init__(self, keys: list[str], parent=None):
        super().__init__(parent)
        self.text = QLineEdit("+".join(keys))
        self.text.setPlaceholderText("e.g. command+shift+4")
        self.recorder = QKeySequenceEdit()
        self.recorder.setMaximumSequenceLength(1)
        self.recorder.setToolTip("Click, then press the shortcut to record it.\n"
                                 "System shortcuts like Cmd+Tab can't be recorded; type them.")
        self.recorder.keySequenceChanged.connect(self._recorded)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.text, 2)
        row.addWidget(QLabel("or record:"))
        row.addWidget(self.recorder, 1)

    def _recorded(self, seq: QKeySequence) -> None:
        if seq.count():
            self.text.setText("+".join(combination_to_keys(seq[0])))

    def keys(self) -> list[str]:
        return parse_keys(self.text.text())


class StepDialog(QDialog):
    """Edit one macro step; the form is generated from STEP_TYPES."""

    def __init__(self, step: dict, parent=None):
        super().__init__(parent)
        self.step = dict(step)
        spec = STEP_TYPES[step["type"]]
        self.setWindowTitle(spec.label)
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.inputs = {}
        for f in spec.fields:
            value = self.step.get(f.name, f.default)
            if f.kind == "keys":
                w = KeysEdit(value or [])
            elif f.kind == "text":
                w = QPlainTextEdit(str(value or ""))
                w.setMinimumHeight(110)
            elif f.kind == "int":
                w = QSpinBox()
                w.setRange(0, 600_000)
                w.setValue(int(value or 0))
            elif f.kind == "float":
                w = QDoubleSpinBox()
                w.setRange(0, 600)
                w.setValue(float(value or 0))
            elif f.kind == "choice":
                w = QComboBox()
                for c in f.choices:
                    w.addItem(MEDIA_KEY_LABELS.get(c, c.replace("_", " ")), c)
                w.setCurrentIndex(max(0, w.findData(value)))
            elif f.kind == "app":
                w = QComboBox()
                w.setEditable(True)
                w.addItems(list_applications())
                w.setCurrentText(str(value or ""))
            else:
                w = QLineEdit(str(value or ""))
            self.inputs[f.name] = (f, w)
            form.addRow(f.label, w)
        if not spec.fields:
            layout.addWidget(QLabel("This step has no options."))
        self.error = QLabel()
        self.error.setStyleSheet("color: #d9534f")
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def value(self) -> dict:
        step = {"type": self.step["type"]}
        for name, (f, w) in self.inputs.items():
            if f.kind == "keys":
                step[name] = w.keys()
            elif f.kind == "text":
                step[name] = w.toPlainText()
            elif f.kind in ("int", "float"):
                step[name] = w.value()
            elif f.kind == "choice":
                step[name] = w.currentData()
            elif f.kind == "app":
                step[name] = w.currentText().strip()
            else:
                step[name] = w.text()
        return step

    def _accept(self) -> None:
        problems = validate_step(self.value())
        if problems:
            self.error.setText(problems[0])
            return
        self.accept()
