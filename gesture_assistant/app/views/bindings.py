"""Bindings tab: which gesture trigger runs which macro."""

from __future__ import annotations

import copy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from src.profile import HANDS, Binding, new_id

TRIGGER_LABELS = {"tap": "Show gesture", "hold": "Hold gesture", "combo": "Gesture, then another"}


class BindingDialog(QDialog):
    def __init__(self, binding: Binding, controller: ProfileController, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit binding")
        self.setMinimumWidth(420)
        self.binding = binding
        gestures = controller.all_gestures()
        macros = sorted(controller.profile.macros.values(), key=lambda m: m.name.lower())

        self.gesture = QComboBox()
        self.gesture.addItems(gestures)
        self.gesture.setCurrentText(binding.gesture)
        self.hand = QComboBox()
        for h in HANDS:
            self.hand.addItem({"any": "Either hand", "left": "Left hand", "right": "Right hand"}[h], h)
        self.hand.setCurrentIndex(self.hand.findData(binding.hand))
        self.trigger = QComboBox()
        for t, label in TRIGGER_LABELS.items():
            self.trigger.addItem(label, t)
        self.trigger.setCurrentIndex(self.trigger.findData(binding.trigger))
        self.repeat = QCheckBox("Repeat while held (every cooldown period)")
        self.repeat.setChecked(binding.repeat)
        self.seconds = QDoubleSpinBox()
        self.seconds.setRange(0.2, 10.0)
        self.seconds.setSingleStep(0.1)
        self.seconds.setSuffix(" s")
        self.seconds.setValue(binding.seconds)
        self.then = QComboBox()
        self.then.addItems(gestures)
        if binding.then:
            self.then.setCurrentText(binding.then)
        self.within = QDoubleSpinBox()
        self.within.setRange(0.3, 5.0)
        self.within.setSingleStep(0.1)
        self.within.setSuffix(" s")
        self.within.setValue(binding.within)
        self.macro = QComboBox()
        for m in macros:
            self.macro.addItem(m.name, m.id)
        self.macro.setCurrentIndex(max(0, self.macro.findData(binding.macro)))
        self.enabled = QCheckBox("Enabled")
        self.enabled.setChecked(binding.enabled)

        self.form = QFormLayout()
        self.form.addRow("Gesture", self.gesture)
        self.form.addRow("Hand", self.hand)
        self.form.addRow("Trigger", self.trigger)
        self.form.addRow("", self.repeat)
        self.form.addRow("Hold for", self.seconds)
        self.form.addRow("Then gesture", self.then)
        self.form.addRow("Within", self.within)
        self.form.addRow("Run macro", self.macro)
        self.form.addRow("", self.enabled)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(self.form)
        if not macros:
            layout.addWidget(QLabel("Create a macro in the Macros tab first."))
        layout.addWidget(buttons)
        self.trigger.currentIndexChanged.connect(self._update_visibility)
        self._update_visibility()

    def _update_visibility(self) -> None:
        t = self.trigger.currentData()
        self.form.setRowVisible(self.repeat, t == "tap")
        self.form.setRowVisible(self.seconds, t == "hold")
        self.form.setRowVisible(self.then, t == "combo")
        self.form.setRowVisible(self.within, t == "combo")

    def _accept(self) -> None:
        if self.macro.currentData() is None:
            return
        b = self.binding
        b.gesture = self.gesture.currentText()
        b.hand = self.hand.currentData()
        b.trigger = self.trigger.currentData()
        b.repeat = self.repeat.isChecked() and b.trigger == "tap"
        b.seconds = self.seconds.value()
        b.then = self.then.currentText() if b.trigger == "combo" else None
        b.within = self.within.value()
        b.macro = self.macro.currentData()
        b.enabled = self.enabled.isChecked()
        self.accept()


class BindingsView(QWidget):
    COLUMNS = ["On", "Trigger", "Hand", "Macro"]

    def __init__(self, controller: ProfileController):
        super().__init__()
        self.controller = controller
        intro = QLabel("Each row runs a macro when its gesture trigger happens. "
                       "Double-click a row to edit it.")
        intro.setWordWrap(True)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.cellDoubleClicked.connect(lambda *_: self.edit())
        self.table.itemChanged.connect(self._item_changed)

        buttons = QHBoxLayout()
        for text, slot in (("Add", self.add), ("Edit", self.edit),
                           ("Duplicate", self.duplicate), ("Delete", self.delete)):
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            buttons.addWidget(btn)
        buttons.addStretch(1)

        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        self.warnings.setStyleSheet("color: #e67e22")

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.warnings)
        controller.changed.connect(lambda _: self.refresh())
        self.refresh()

    def _selected(self) -> Binding | None:
        row = self.table.currentRow()
        bindings = self.controller.profile.bindings
        return bindings[row] if 0 <= row < len(bindings) else None

    def refresh(self) -> None:
        p = self.controller.profile
        self.table.blockSignals(True)
        self.table.setRowCount(len(p.bindings))
        for row, b in enumerate(p.bindings):
            on = QTableWidgetItem()
            on.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                        | Qt.ItemFlag.ItemIsSelectable)
            on.setCheckState(Qt.CheckState.Checked if b.enabled else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, on)
            self.table.setItem(row, 1, QTableWidgetItem(b.describe(include_hand=False)))
            self.table.setItem(row, 2, QTableWidgetItem("either" if b.hand == "any" else b.hand))
            macro = p.macros.get(b.macro)
            self.table.setItem(row, 3, QTableWidgetItem(macro.name if macro else "(missing macro)"))
        self.table.blockSignals(False)
        warnings = self.controller.warnings()
        self.warnings.setText("\n".join(f"Warning: {w}" for w in warnings))

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self.controller.profile.bindings[item.row()].enabled = (
                item.checkState() == Qt.CheckState.Checked)
            self.controller.save()

    def add(self) -> None:
        p = self.controller.profile
        first_macro = next(iter(p.macros), "")
        b = Binding(id=new_id(), gesture=self.controller.all_gestures()[0], macro=first_macro)
        if BindingDialog(b, self.controller, self).exec():
            p.bindings.append(b)
            self.controller.save()

    def edit(self) -> None:
        b = self._selected()
        if b is None:
            return
        draft = copy.deepcopy(b)
        if BindingDialog(draft, self.controller, self).exec():
            idx = self.controller.profile.bindings.index(b)
            self.controller.profile.bindings[idx] = draft
            self.controller.save()

    def duplicate(self) -> None:
        b = self._selected()
        if b is None:
            return
        dup = copy.deepcopy(b)
        dup.id = new_id()
        dup.enabled = False
        self.controller.profile.bindings.append(dup)
        self.controller.save()

    def delete(self) -> None:
        b = self._selected()
        if b is None:
            return
        if QMessageBox.question(self, "Delete binding", f"Delete '{b.describe()}'?") \
                == QMessageBox.StandardButton.Yes:
            self.controller.profile.bindings.remove(b)
            self.controller.save()
