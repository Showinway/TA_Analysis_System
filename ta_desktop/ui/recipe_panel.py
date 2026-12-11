"""数据集级配方面板（迁移范围表第 4、6、7 项）。

面板只负责收集参数并把"已验证可处理"的候选数据集交给主窗口；替换与撤销在主窗口的
撤销栈里完成，因此每次编辑都是一条可撤销命令，且不会留下处理不了的配方。
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QPushButton, QStackedWidget, QVBoxLayout,
                               QWidget)

from .numeric_input import NumericInput as QDoubleSpinBox

from ..project import CANONICAL_ORDER
from ..services import (CHIRP_DEGREES, STEP_LABELS, ServiceError, step_added, step_removed,
                        step_text, with_chirp)

# kind -> ((参数名, 标签, 控件类型, 默认值), ...)；控件类型：float / odd / choice
FIELDS = {
    "time_shift": (("value", "平移量", "float", 0.0),),
    "pump_scatter": (("start", "起点 (nm)", "float", 0.0), ("end", "终点 (nm)", "float", 0.0)),
    "background": (("before", "截止时间", "float", 0.0),),
    "cnr": (("window", "窗口", "odd", 3),),
    "median": (("window", "窗口", "odd", 3),),
    "smooth": (("wavelength", "波长 σ", "float", 0.0), ("time", "时间 σ", "float", 0.0)),
    "sign_flip": (("after", "翻转起点", "float", 0.0),),
    "wavelength": (("action", "方式", "choice", "置零"),
                   ("start", "起点 (nm)", "float", 0.0), ("end", "终点 (nm)", "float", 0.0)),
}
EDITABLE = tuple(FIELDS)  # 啁啾步骤由啁啾设置维护，不在步骤下拉里


def _widget(kind: str, default):
    if kind == "float":
        spin = QDoubleSpinBox()
        spin.setRange(-1e9, 1e9)
        spin.setDecimals(3)
        spin.setValue(float(default))
        return spin
    combo = QComboBox()
    combo.addItems([str(item) for item in (3, 5, 7, 9, 11)] if kind == "odd" else ["置零", "删除"])
    combo.setCurrentText(str(default))
    return combo


def _value(widget):
    if isinstance(widget, QComboBox):
        text = widget.currentText()
        return int(text) if text.isdigit() else text
    return float(widget.value())


class RecipePanel(QWidget):
    edited = Signal(object)  # 候选数据集：配方与啁啾已验证可处理
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset = None
        self.notice = QLabel("配方作用于整个数据集：所有曲线、已有拟合与导出都按它重算，"
                             "改配方会让旧拟合标记为基于旧输入。")
        self.notice.setWordWrap(True)

        self.stack = QStackedWidget()
        self.kind_combo = QComboBox()
        self.kind_combo.addItems([STEP_LABELS[kind] for kind in EDITABLE])
        self.kind_combo.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.fields = {}
        for kind in EDITABLE:
            page = QWidget()
            form = QFormLayout(page)
            self.fields[kind] = {}
            for key, label, widget_kind, default in FIELDS[kind]:
                widget = _widget(widget_kind, default)
                self.fields[kind][key] = widget
                form.addRow(label, widget)
            self.stack.addWidget(page)
        self.apply_step_button = QPushButton("应用步骤")
        self.apply_step_button.clicked.connect(self.apply_step)
        self.steps = QListWidget()
        self.remove_step_button = QPushButton("移除选中步骤")
        self.remove_step_button.clicked.connect(self.remove_step)

        self.chirp_text = QPlainTextEdit()
        self.chirp_text.setPlaceholderText("波长, 时间零点\n450,-0.2\n650,0.0\n800,0.4")
        self.chirp_text.setFixedHeight(72)
        self.chirp_degree = QComboBox()
        self.chirp_degree.addItems(list(CHIRP_DEGREES))
        self.chirp_file_button = QPushButton("读入啁啾文件…")
        self.chirp_file_button.clicked.connect(self.choose_chirp_file)
        self.apply_chirp_button = QPushButton("应用啁啾")
        self.apply_chirp_button.clicked.connect(self.apply_chirp)
        self.clear_chirp_button = QPushButton("清除啁啾")
        self.clear_chirp_button.clicked.connect(self.clear_chirp)

        step_box = QGroupBox("处理步骤（按固定顺序执行）")
        step_box.setProperty("flatSection", True)
        self.steps.setObjectName("processingSteps")
        step_layout = QVBoxLayout(step_box)
        step_layout.setContentsMargins(12, 12, 12, 12)
        step_layout.setSpacing(8)
        step_layout.addWidget(self.kind_combo)
        step_layout.addWidget(self.stack)
        step_layout.addWidget(self.apply_step_button)
        step_layout.addWidget(self.steps)
        step_layout.addWidget(self.remove_step_button)

        chirp_box = QGroupBox("啁啾")
        chirp_form = QFormLayout(chirp_box)
        chirp_form.addRow(self.chirp_text)
        chirp_form.addRow("插值方式", self.chirp_degree)
        chirp_buttons = QHBoxLayout()
        for button in (self.chirp_file_button, self.apply_chirp_button, self.clear_chirp_button):
            chirp_buttons.addWidget(button)
        chirp_form.addRow(chirp_buttons)

        layout = QVBoxLayout(self)
        layout.addWidget(self.notice)
        layout.addWidget(step_box)
        layout.addWidget(chirp_box)

    # ---------- 状态 ----------

    def set_dataset(self, dataset) -> None:
        self.dataset = dataset
        if dataset is None:
            self.steps.clear()
            self.chirp_text.clear()
            return
        low, high = float(dataset.data.wavelength[0]), float(dataset.data.wavelength[-1])
        for kind in ("pump_scatter", "wavelength"):
            self.fields[kind]["start"].setValue(low)
            self.fields[kind]["end"].setValue(high)
        self.chirp_text.setPlainText(dataset.recipe.chirp_text or "")
        self.refresh()

    def refresh(self) -> None:
        """步骤列表与插值方式跟着当前数据集的配方走；手动输入的啁啾点不被覆盖。"""
        self.steps.clear()
        if self.dataset is None:
            return
        recipe = self.dataset.recipe
        for step in sorted(recipe.steps, key=lambda item: CANONICAL_ORDER.index(item.kind)):
            item = QListWidgetItem(step_text(step))
            item.setData(Qt.ItemDataRole.UserRole, step.kind)
            self.steps.addItem(item)
        for label, degree in CHIRP_DEGREES.items():
            if degree == recipe.chirp_degree:
                self.chirp_degree.setCurrentText(label)

    # ---------- 编辑 ----------

    def _emit(self, build) -> None:
        if self.dataset is None:
            self.failed.emit("先选择一个数据集。")
            return
        try:
            candidate = build()
        except ServiceError as exc:
            self.failed.emit(str(exc))
            return
        self.edited.emit(candidate)

    def apply_step(self) -> None:
        kind = EDITABLE[self.kind_combo.currentIndex()]
        params = {key: _value(widget) for key, widget in self.fields[kind].items()}
        self._emit(lambda: step_added(self.dataset, kind, params))

    def remove_step(self) -> None:
        item = self.steps.currentItem()
        if item is None:
            return
        kind = item.data(Qt.ItemDataRole.UserRole)
        self._emit(lambda: step_removed(self.dataset, kind))

    def choose_chirp_file(self) -> None:
        name = QFileDialog.getOpenFileName(self, "读入啁啾文件", "",
                                           "啁啾点 (*.txt *.csv *.dat)")[0]
        if not name:
            return
        try:
            with open(name, encoding="utf-8-sig") as handle:
                self.chirp_text.setPlainText(handle.read())
        except (OSError, UnicodeDecodeError) as exc:
            self.failed.emit(f"啁啾文件无法读取：{exc}")

    def apply_chirp(self) -> None:
        text = self.chirp_text.toPlainText()
        if not text.strip():
            text = self.dataset.recipe.chirp_text if self.dataset else ""
        if not text or not text.strip():
            self.failed.emit("先读入啁啾文件或输入啁啾点。")
            return
        degree = CHIRP_DEGREES[self.chirp_degree.currentText()]
        self._emit(lambda: with_chirp(self.dataset, text, degree))

    def clear_chirp(self) -> None:
        self._emit(lambda: with_chirp(self.dataset, None))
