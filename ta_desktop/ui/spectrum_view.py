"""光谱提取表与显示归一化（范围表 8、10、11、12）。

提取定义（类型、方式、单位）落工程并进撤销栈；归一化只改显示数组，处理矩阵不变。
表里只留一个端点的行按单点处理，整行留空只存在于界面，填好后才进工程。
"""
from __future__ import annotations

import uuid

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from .numeric_input import NumericInput as QDoubleSpinBox

from ..core.analysis import normalize
from ..project import Extraction
from ..services import SPECTRUM_NORMS, TRACE_NORMS, preset_rows, spectrum_curves
from .export_bar import ExportBar, ExportSpec
from .formatting import cell_number, fmt, number_cell


class SpectrumView(QWidget):
    """提取时间范围表 + 时间分辨光谱图；`edited` 发出新的提取定义列表。"""

    edited = Signal(object)
    failed = Signal(str)
    displayChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset = None
        self.processed = None
        self.extractions: list[Extraction] = []
        self._ids: list[str] = []
        self._signature: list | None = None
        self._curves: list = []

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["使用", "起点", "终点（可留空）"])
        self.table.itemChanged.connect(self._table_changed)
        self.add_button = QPushButton("添加行")
        self.remove_button = QPushButton("删除选中行")
        self.preset_button = QPushButton("载入预置时间范围")
        self.add_button.clicked.connect(self._add_row)
        self.remove_button.clicked.connect(self._remove_row)
        self.preset_button.clicked.connect(self._load_preset)

        self.norm_combo = QComboBox()
        self.norm_combo.addItems(SPECTRUM_NORMS)
        self.range_start = QDoubleSpinBox()
        self.range_end = QDoubleSpinBox()
        for spin in (self.range_start, self.range_end):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(9)
        self.columns_spin = QSpinBox()
        self.columns_spin.setRange(1, 1000)
        self.columns_spin.setValue(4)
        self.preview_spin = QDoubleSpinBox()
        self.preview_spin.setRange(-1e12, 1e12)
        self.preview_spin.setDecimals(9)
        self.reference_spin = QDoubleSpinBox()
        self.reference_spin.setRange(-1e9, 1e9)
        self.reference_spin.setDecimals(3)
        self.norm_combo.currentTextChanged.connect(self._display_changed)
        self.reference_spin.valueChanged.connect(self._display_changed)
        self.range_start.valueChanged.connect(self._display_changed)
        self.range_end.valueChanged.connect(self._display_changed)
        self.columns_spin.valueChanged.connect(self._display_changed)
        self.preview_spin.valueChanged.connect(self._preview_changed)
        self.note = QLabel("归一化只影响显示，不改动处理数据。")
        self.message = QLabel("")

        self.plot = pg.PlotWidget(title="时间分辨光谱")
        self.plot.addLegend()
        self.plot.setLabel("bottom", "波长 (nm)")
        self.preview_plot = pg.PlotWidget(title="延迟时间预览")

        table_box = QGroupBox("提取时间范围（数据集级）")
        table_layout = QVBoxLayout(table_box)
        table_layout.addWidget(self.table)
        row = QHBoxLayout()
        row.addWidget(self.add_button)
        row.addWidget(self.remove_button)
        row.addWidget(self.preset_button)
        row.addStretch(1)
        table_layout.addLayout(row)

        norm_box = QGroupBox("显示归一化")
        norm_layout = QHBoxLayout(norm_box)
        norm_layout.addWidget(QLabel("方式"))
        norm_layout.addWidget(self.norm_combo)
        norm_layout.addWidget(QLabel("参考波长 (nm)"))
        norm_layout.addWidget(self.reference_spin)
        norm_layout.addWidget(QLabel("显示范围"))
        norm_layout.addWidget(self.range_start)
        norm_layout.addWidget(self.range_end)
        norm_layout.addWidget(QLabel("显示列数"))
        norm_layout.addWidget(self.columns_spin)
        norm_layout.addStretch(1)
        self.preview_box = QGroupBox("延迟时间预览")
        preview_layout = QHBoxLayout(self.preview_box)
        preview_layout.addWidget(QLabel("延迟"))
        preview_layout.addWidget(self.preview_spin)
        preview_layout.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addWidget(table_box)
        layout.addWidget(norm_box)
        layout.addWidget(self.preview_box)
        layout.addWidget(self.preview_plot)
        layout.addWidget(self.note)
        layout.addWidget(self.message)
        layout.addWidget(self.plot)
        self.export_bar = ExportBar({"时间分辨光谱": self._export_spec})
        layout.addWidget(self.export_bar)
        self._sync_reference()

    def _export_spec(self) -> ExportSpec:
        source = self.dataset.source_filename if self.dataset is not None else ""
        unit = (self.dataset.time_unit if self.dataset is not None else "") or "ps"
        return ExportSpec(
            self.plot, [{"name": name, "x": x, "y": y} for x, y, name in self._curves],
            [source], "spectrum_curves",
            f"来源 {source}｜归一化 {self.norm_combo.currentText()}｜时间单位 {unit}")

    # ---------- 上下文 ----------

    def update(self, dataset, processed, extractions) -> None:
        """数据集、处理矩阵或提取定义变了就重画；定义没变时保留正在编辑的表。"""
        changed = dataset is not self.dataset or processed is not self.processed
        self.dataset, self.processed = dataset, processed
        self.extractions = list(extractions)
        signature = [(item.extraction_id, item.start, item.end, item.enabled)
                     for item in self.extractions]
        if changed or signature != self._signature:
            self._signature = signature
            self._load_table()
            self._configure_mode()
        self._redraw()

    def _configure_mode(self) -> None:
        trace = self.dataset is not None and self.dataset.family == "spectrum"
        self.table.setEnabled(not trace)
        self.add_button.setEnabled(not trace)
        self.remove_button.setEnabled(not trace)
        self.preset_button.setEnabled(not trace)
        self.columns_spin.setEnabled(trace)
        self.reference_spin.setEnabled(not trace)
        self.preview_box.setVisible(not trace)
        self.preview_plot.setVisible(not trace)
        self.norm_combo.blockSignals(True)
        self.norm_combo.clear()
        self.norm_combo.addItems(TRACE_NORMS if trace else SPECTRUM_NORMS)
        self.norm_combo.blockSignals(False)
        data = self.dataset.data if self.dataset is not None else None
        matrix = self.dataset is not None and self.dataset.family == "matrix"
        axis = data.axis if trace else (self.processed.wavelength if matrix else None)
        if axis is not None and len(axis):
            self.range_start.blockSignals(True)
            self.range_end.blockSignals(True)
            self.range_start.setValue(float(axis.min()))
            self.range_end.setValue(float(axis.max()))
            self.range_start.blockSignals(False)
            self.range_end.blockSignals(False)
        if trace and len(data.axis):
            self.preview_spin.blockSignals(True)
            self.preview_spin.setValue(float(data.axis[len(data.axis) // 2]))
            self.preview_spin.blockSignals(False)
        self._sync_reference()
        self._redraw_preview()

    def set_options(self, *, columns: int = 4, bounds=None, preview: float | None = None) -> None:
        if preview is not None:
            self.preview_spin.setValue(float(preview))
        self.columns_spin.setValue(max(1, int(columns)))
        if bounds is not None and len(bounds) == 2:
            self.range_start.setValue(float(bounds[0]))
            self.range_end.setValue(float(bounds[1]))

    def set_display(self, norm: str, reference: float | None) -> None:
        self.norm_combo.setCurrentText(norm if norm in SPECTRUM_NORMS + TRACE_NORMS else "原始值")
        if reference is not None:
            self.reference_spin.setValue(float(reference))
        self._sync_reference()

    # ---------- 提取表 ----------

    def _check_item(self, checked: bool) -> QTableWidgetItem:
        item = QTableWidgetItem()
        item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        return item

    def _load_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.extractions))
        self._ids = [item.extraction_id for item in self.extractions]
        for row, item in enumerate(self.extractions):
            self.table.setItem(row, 0, self._check_item(item.enabled))
            self.table.setItem(row, 1, number_cell(item.start))
            self.table.setItem(row, 2, number_cell(item.end))
        self.table.blockSignals(False)

    def _rows(self) -> list[dict]:
        rows = []
        for row in range(self.table.rowCount()):
            use = self.table.item(row, 0)
            start = self.table.item(row, 1)
            end = self.table.item(row, 2)
            rows.append({"use": use is not None
                         and use.checkState() == Qt.CheckState.Checked,
                         "start": cell_number(start),
                         "end": cell_number(end)})
        return rows

    def _candidate(self) -> list[Extraction] | None:
        """表 → 提取定义；无效输入返回 None 并报原因，表回到工程里的定义。"""
        if self.dataset is None:
            return None
        unit = self.dataset.time_unit or "ps"
        items = []
        for row, values in enumerate(self._rows()):
            start, end = values["start"], values["end"]
            if not start and not end:
                continue  # 整行留空只留在界面里
            if not start:
                start = end
            if not end:
                end = start
            try:
                start_value, end_value = float(start), float(end)
            except ValueError:
                self.failed.emit("范围起点和终点必须是数字")
                return None
            if not np.isfinite([start_value, end_value]).all() or start_value > end_value:
                self.failed.emit("范围必须是有限数，且起点不大于终点")
                return None
            items.append(Extraction(
                self._ids[row] if row < len(self._ids) else uuid.uuid4().hex[:8],
                self.dataset.dataset_id, start_value, end_value, kind="spectrum",
                mode="point" if start_value == end_value else "range", unit=unit,
                enabled=values["use"]))
        return items

    def _commit(self) -> None:
        candidate = self._candidate()
        if candidate is None:
            self._load_table()
            return
        self.edited.emit(candidate)

    def _table_changed(self, _item=None) -> None:
        self._commit()

    def _add_row(self) -> None:
        row = self.table.rowCount()
        self.table.blockSignals(True)
        self.table.insertRow(row)
        self.table.setItem(row, 0, self._check_item(True))
        self.table.setItem(row, 1, QTableWidgetItem(""))
        self.table.setItem(row, 2, QTableWidgetItem(""))
        self.table.blockSignals(False)
        self._ids.append(uuid.uuid4().hex[:8])

    def _remove_row(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        self.table.removeRow(row)
        if row < len(self._ids):
            self._ids.pop(row)
        self._commit()

    def _load_preset(self) -> None:
        if self.dataset is None:
            return
        unit = self.dataset.time_unit or "ps"
        self.edited.emit([
            Extraction(uuid.uuid4().hex[:8], self.dataset.dataset_id,
                       float(row["start"]), float(row["end"]), kind="spectrum",
                       mode="point" if float(row["start"]) == float(row["end"]) else "range",
                       unit=unit, enabled=bool(row["use"]))
            for row in preset_rows()])

    # ---------- 显示 ----------

    def _sync_reference(self) -> None:
        self.reference_spin.setEnabled(self.norm_combo.currentText() == "指定波长")

    def _display_changed(self, *_args) -> None:
        self._sync_reference()
        self._redraw()
        self.displayChanged.emit()

    def _redraw(self) -> None:
        self.plot.clear()
        self.message.setText("")
        self._curves = []
        if self.processed is None or self.dataset is None or self.dataset.family not in ("matrix", "spectrum"):
            return
        norm = self.norm_combo.currentText()
        reference = self.reference_spin.value() if norm == "指定波长" else None
        lower, upper = sorted((self.range_start.value(), self.range_end.value()))
        try:
            if self.dataset.family == "spectrum":
                data = self.dataset.data
                curves = []
                for index in range(min(data.values.shape[1], self.columns_spin.value())):
                    x = data.axis
                    y = normalize(x, data.values[:, index], norm)
                    visible = (x >= lower) & (x <= upper)
                    curves.append((x[visible], y[visible], f"列{index + 1}"))
                notices = []
            else:
                ranges = [(item.start, item.end) for item in self.extractions if item.enabled]
                curves, notices = spectrum_curves(
                    self.processed, ranges, unit=self.dataset.time_unit or "ps",
                    norm=norm, reference=reference)
                curves = [(x[(x >= lower) & (x <= upper)], y[(x >= lower) & (x <= upper)], name)
                          for x, y, name in curves]
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        self._curves = list(curves)
        for index, (x, y, name) in enumerate(curves):
            self.plot.plot(x, y, pen=pg.intColor(index), name=name)
        self.plot.setLabel("left", "信号" if norm == "原始值" else "归一化信号 (a.u.)")
        self.message.setText("；".join(notices))
        self._redraw_preview()

    def _preview_changed(self, *_args) -> None:
        self._redraw_preview()
        self.displayChanged.emit()

    def _redraw_preview(self) -> None:
        self.preview_plot.clear()
        if self.processed is None or self.dataset is None or self.dataset.family != "matrix":
            return
        column = int(np.abs(self.processed.time - self.preview_spin.value()).argmin())
        self.preview_plot.plot(self.processed.wavelength, self.processed.signal[:, column], pen="b")
        self.preview_plot.setLabel("bottom", "波长 (nm)")
        self.preview_plot.setLabel("left", "信号")
        self.preview_plot.setTitle(
            f"延迟时间预览：{fmt(self.processed.time[column])} {self.dataset.time_unit or ''}")
