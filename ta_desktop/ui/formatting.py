"""统一数值显示：默认不使用科学计数法，固定保留小数点后 5 位。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem

DIGITS = 5


def fmt(value, digits: int = DIGITS) -> str:
    """显示用文本；无法解析时原样返回。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number or number in (float("inf"), float("-inf")):
        return str(value)
    return f"{number:.{digits}f}"


def number_cell(value) -> QTableWidgetItem:
    """可编辑单元格：显示 5 位小数，原始值存在 UserRole 里。"""
    item = QTableWidgetItem(fmt(value))
    item.setData(Qt.ItemDataRole.UserRole, float(value))
    return item


def cell_number(item) -> str:
    """读回单元格：文本没被改动就返回原始值，避免显示精度把定义抹平。"""
    text = item.text().strip() if item is not None else ""
    stored = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
    if stored is not None and text == fmt(stored):
        return repr(float(stored))
    return text
