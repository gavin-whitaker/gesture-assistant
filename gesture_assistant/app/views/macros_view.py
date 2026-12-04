"""Macros tab: macro library and step editor."""

from __future__ import annotations

import copy

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from app.widgets import StepDialog
from src.macros import STEP_TYPES, MacroRunner, default_step, describe_step
from src.profile import Macro, new_id

TEST_DELAY_MS = 3000


class MacrosView(QWidget):
    def __init__(self, controller: ProfileController, log=print):
        super().__init__()
        self.controller = controller
        self.log = log
        self.runner = MacroRunner(dry_run=False, logger=log)
        self.current: Macro | None = None

        # left: library
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._select)
        left_buttons = QHBoxLayout()
        for text, slot in (("New", self.new_macro), ("Duplicate", self.duplicate_macro),
                           ("Delete", self.delete_macro)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            left_buttons.addWidget(b)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel("Macros"))
        lv.addWidget(self.list, 1)
        lv.addLayout(left_buttons)

        # right: editor
        self.name = QLineEdit()
        self.name.setPlaceholderText("Macro name")
        self.name.editingFinished.connect(self._rename)
        self.steps = QListWidget()
        self.steps.itemDoubleClicked.connect(lambda *_: self.edit_step())
        self.used_by = QLabel()
        self.used_by.setWordWrap(True)
        self.used_by.setStyleSheet("color: gray")

        add_btn = QPushButton("Add step")
        menu = QMenu(add_btn)
        for stype, spec in STEP_TYPES.items():
            menu.addAction(spec.label).triggered.connect(lambda _=False, t=stype: self.add_step(t))
        add_btn.setMenu(menu)
        step_buttons = QHBoxLayout()
        step_buttons.addWidget(add_btn)
        for text, slot in (("Edit", self.edit_step), ("Remove", self.remove_step),
                           ("Move up", lambda: self.move_step(-1)),
                           ("Move down", lambda: self.move_step(1))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            step_buttons.addWidget(b)
        step_buttons.addStretch(1)
        self.test_btn = QPushButton("Test run (in 3 s)")
        self.test_btn.setToolTip("Waits 3 seconds so you can switch to the app the macro "
                                 "should act on.")
        self.test_btn.clicked.connect(self.test_run)
        step_buttons.addWidget(self.test_btn)

        self.editor = QWidget()
        rv = QVBoxLayout(self.editor)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("Name"))
        rv.addWidget(self.name)
        rv.addWidget(QLabel("Steps (run top to bottom)"))
        rv.addWidget(self.steps, 1)
        rv.addLayout(step_buttons)
        rv.addWidget(self.used_by)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.editor)
        split.setSizes([260, 640])
        layout = QVBoxLayout(self)
        layout.addWidget(split)
        controller.changed.connect(lambda _: self.refresh())
        self.refresh()

    # ----------------------------------------------------------------- list
    def refresh(self) -> None:
        macros = sorted(self.controller.profile.macros.values(), key=lambda m: m.name.lower())
        current_id = self.current.id if self.current else None
        self.list.blockSignals(True)
        self.list.clear()
        for m in macros:
            item = QListWidgetItem(m.name)
            item.setData(256, m.id)
            self.list.addItem(item)
            if m.id == current_id:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        self.current = self.controller.profile.macros.get(current_id)
        if self.current is None:
            if self.list.count():
                self.list.setCurrentRow(0)
        self._show_current()

    def _select(self, item, _prev=None) -> None:
        self.current = self.controller.profile.macros.get(item.data(256)) if item else None
        self._show_current()

    def _show_current(self) -> None:
        m = self.current
        self.editor.setEnabled(m is not None)
        self.name.setText(m.name if m else "")
        row = self.steps.currentRow()
        self.steps.clear()
        if m is None:
            self.used_by.clear()
            return
        for i, step in enumerate(m.steps, 1):
            self.steps.addItem(f"{i}. {describe_step(step)}")
        self.steps.setCurrentRow(min(row, self.steps.count() - 1))
        users = [b.describe() for b in self.controller.profile.bindings if b.macro == m.id]
        self.used_by.setText("Used by: " + ", ".join(users) if users
                             else "Not bound to any gesture yet (see the Bindings tab).")

    def new_macro(self) -> None:
        name, ok = QInputDialog.getText(self, "New macro", "Name:")
        if ok and name.strip():
            self.current = self.controller.profile.add_macro(name.strip(), [])
            self.controller.save()

    def duplicate_macro(self) -> None:
        if self.current:
            m = self.current
            self.current = self.controller.profile.add_macro(f"{m.name} copy",
                                                             copy.deepcopy(m.steps))
            self.controller.save()

    def delete_macro(self) -> None:
        m = self.current
        if m is None:
            return
        users = [b for b in self.controller.profile.bindings if b.macro == m.id]
        msg = f"Delete '{m.name}'?"
        if users:
            msg += f"\n\nThis also removes {len(users)} binding(s) that use it."
        if QMessageBox.question(self, "Delete macro", msg) != QMessageBox.StandardButton.Yes:
            return
        p = self.controller.profile
        p.bindings = [b for b in p.bindings if b.macro != m.id]
        del p.macros[m.id]
        self.current = None
        self.controller.save()

    def _rename(self) -> None:
        if self.current and self.name.text().strip() and self.name.text() != self.current.name:
            self.current.name = self.name.text().strip()
            self.controller.save()

    # ---------------------------------------------------------------- steps
    def add_step(self, step_type: str) -> None:
        if self.current is None:
            return
        step = default_step(step_type)
        if STEP_TYPES[step_type].fields:
            dlg = StepDialog(step, self)
            if not dlg.exec():
                return
            step = dlg.value()
        self.current.steps.append(step)
        self.controller.save()
        self.steps.setCurrentRow(self.steps.count() - 1)

    def edit_step(self) -> None:
        row = self.steps.currentRow()
        if self.current is None or row < 0:
            return
        dlg = StepDialog(self.current.steps[row], self)
        if dlg.exec():
            self.current.steps[row] = dlg.value()
            self.controller.save()

    def remove_step(self) -> None:
        row = self.steps.currentRow()
        if self.current is not None and row >= 0:
            del self.current.steps[row]
            self.controller.save()

    def move_step(self, delta: int) -> None:
        row = self.steps.currentRow()
        steps = self.current.steps if self.current else []
        new = row + delta
        if 0 <= row < len(steps) and 0 <= new < len(steps):
            steps[row], steps[new] = steps[new], steps[row]
            self.controller.save()
            self.steps.setCurrentRow(new)

    def test_run(self) -> None:
        m = self.current
        if m is None or not m.steps:
            return
        self.test_btn.setEnabled(False)
        self.log(f"Testing '{m.name}' in 3 seconds...")
        steps = [s for s in m.steps if s.get("type") != "quit_assistant"]

        def go():
            self.runner.run(f"Test: {m.name}", steps)
            self.test_btn.setEnabled(True)

        QTimer.singleShot(TEST_DELAY_MS, go)
