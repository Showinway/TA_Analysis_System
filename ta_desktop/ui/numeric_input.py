"""Compact numeric presentation preserving the spin box's stored value."""
from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox

from .formatting import DIGITS


class NumericInput(QDoubleSpinBox):
    """Display five decimals; edit using the existing precision."""

    def __init__(self, parent=None):
        self._editing = False
        super().__init__(parent)
        self.setKeyboardTracking(False)

    def textFromValue(self, value):
        if self._editing:
            return super().textFromValue(value)
        return self.locale().toString(value, "f", DIGITS)

    def valueFromText(self, text):
        if not self._editing and text == self.textFromValue(self.value()):
            return self.value()
        value, valid = self.locale().toDouble(text.strip())
        return value if valid else super().valueFromText(text)

    def validate(self, text, position):
        value, valid = self.locale().toDouble(text.strip())
        if valid and self.minimum() <= value <= self.maximum():
            return QValidator.State.Acceptable, text, position
        return super().validate(text, position)

    def enterEvent(self, event):
        full = self.locale().toString(self.value(), "g", 16)
        low = self.locale().toString(self.minimum(), "g", 4)
        high = self.locale().toString(self.maximum(), "g", 4)
        self.setToolTip(f"完整值 {full}\n合法范围 {low} 至 {high}")
        super().enterEvent(event)

    def focusInEvent(self, event):
        self._editing = True
        with QSignalBlocker(self.lineEdit()):
            self.lineEdit().setText(super().textFromValue(self.value()))
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._editing = False
        with QSignalBlocker(self.lineEdit()):
            self.lineEdit().setText(self.textFromValue(self.value()))
