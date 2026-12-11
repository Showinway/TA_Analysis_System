"""动力学提取表与显示归一化（范围表 8、9、11）。

表直接编辑工程里的 `Curve` 对象（曲线列表、点筛选与拟合输入共用同一份定义）；
归一化只改显示数组，处理矩阵不变。端点留空的行按单点处理，整行留空只存在于界面。
"""
from __future__ import annotations

import uuid

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from .numeric_input import NumericInput as QDoubleSpinBox

from ..core.analysis import normalize
from ..project import Curve
from ..services import KINETIC_NORMS, TRACE_NORMS, forward_axis, kinetic_curves
from .workspace import AxisCombo
from .export_bar import ExportBar, ExportSpec
from .formatting import cell_number, fmt, number_cell
from .heatmap_view import TimeAxisItem

_MODE_LABELS = {"point": "单点", "range": "区间平均"}


class KineticsView(QWidget):
    """波长提取表 + 波长分辨动力学图；增行、改行、删行分别发出 added / edited / removed。"""

    added = Signal(object)
    edited = Signal(object)
    removed = Signal(str)
    failed = Signal(str)
    displayChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset = None
        self.processed = None
        self.curves: list[Curve] = []
        self._ids: list[str | None] = []
        self._signature: list | None = None
        self._drawn: list = []

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["名称", "起点 (nm)", "终点（可留空）", "方式", "单位"])
        self.table.itemChanged.connect(self._table_changed)
        self.add_button = QPushButton("添加行")
        self.remove_button = QPushButton("删除选中行")
        self.add_button.clicked.connect(self._add_row)
        self.remove_button.clicked.connect(self._remove_row)

        self.norm_combo = QComboBox()
        self.norm_combo.addItems(KINETIC_NORMS)
        self.position_spin = QDoubleSpinBox()
        self.position_spin.setRange(-1e9, 1e9)
        self.position_spin.setDecimals(3)
        self.range_start = QDoubleSpinBox()
        self.range_end = QDoubleSpinBox()
        for spin in (self.range_start, self.range_end):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(9)
        self.columns_spin = QSpinBox()
        self.columns_spin.setRange(1, 1000)
        self.columns_spin.setValue(4)
        self.axis_combo = AxisCombo()
        self.axis_combo.addItems(("linear", "log10", "piecewise"))
        self.axis_split = QDoubleSpinBox()
        self.axis_split.setRange(-1e12, 1e12)
        self.axis_split.setDecimals(9)
        self.preview_wavelength = QDoubleSpinBox()
        self.preview_time = QDoubleSpinBox()
        for spin in (self.preview_wavelength, self.preview_time):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(9)
        self.norm_combo.currentTextChanged.connect(self._display_changed)
        self.position_spin.valueChanged.connect(self._display_changed)
        self.range_start.valueChanged.connect(self._display_changed)
        self.range_end.valueChanged.connect(self._display_changed)
        self.columns_spin.valueChanged.connect(self._display_changed)
        self.axis_combo.currentTextChanged.connect(self._display_changed)
        self.axis_split.valueChanged.connect(self._display_changed)
        self.preview_wavelength.valueChanged.connect(self._preview_changed)
        self.preview_time.valueChanged.connect(self._preview_changed)
        self.note = QLabel("归一化只影响显示，不改动处理数据与拟合输入。")
        self.message = QLabel("")

        self.time_axis = TimeAxisItem(orientation="bottom")
        self.plot = pg.PlotWidget(title="波长分辨动力学", axisItems={"bottom": self.time_axis})
        self.plot.addLegend()
        self.plot.setLabel("bottom", "时间")
        self.preview_time_plot = pg.PlotWidget(title="波长范围预览")
        self.preview_wavelength_plot = pg.PlotWidget(title="延迟范围预览")

        table_box = QGroupBox("提取波长范围（曲线级，与曲线列表同一份定义）")
        table_layout = QVBoxLayout(table_box)
        table_layout.addWidget(self.table)
        row = QHBoxLayout()
        row.addWidget(self.add_button)
        row.addWidget(self.remove_button)
        row.addStretch(1)
        table_layout.addLayout(row)

        norm_box = QGroupBox("显示归一化")
        norm_layout = QHBoxLayout(norm_box)
        norm_layout.addWidget(QLabel("方式"))
        norm_layout.addWidget(self.norm_combo)
        norm_layout.addWidget(QLabel("位置 (时间)"))
        norm_layout.addWidget(self.position_spin)
        norm_layout.addWidget(QLabel("时间显示范围"))
        norm_layout.addWidget(self.range_start)
        norm_layout.addWidget(self.range_end)
        norm_layout.addWidget(QLabel("显示列数"))
        norm_layout.addWidget(self.columns_spin)
        norm_layout.addWidget(QLabel("时间轴"))
        norm_layout.addWidget(self.axis_combo)
        norm_layout.addWidget(self.axis_split)
        norm_layout.addStretch(1)
        self.preview_box = QGroupBox("选择范围预览")
        preview_layout = QHBoxLayout(self.preview_box)
        preview_layout.addWidget(QLabel("波长"))
        preview_layout.addWidget(self.preview_wavelength)
        preview_layout.addWidget(QLabel("延迟"))
        preview_layout.addWidget(self.preview_time)
        preview_layout.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addWidget(table_box)
        layout.addWidget(norm_box)
        layout.addWidget(self.preview_box)
        previews = QHBoxLayout()
        previews.addWidget(self.preview_time_plot)
        previews.addWidget(self.preview_wavelength_plot)
        layout.addLayout(previews)
        layout.addWidget(self.note)
        layout.addWidget(self.message)
        layout.addWidget(self.plot)
        self.export_bar = ExportBar({"波长分辨动力学": self._export_spec})
        layout.addWidget(self.export_bar)
        self._sync_position()

    def _export_spec(self) -> ExportSpec:
        source = self.dataset.source_filename if self.dataset is not None else ""
        unit = (self.dataset.time_unit if self.dataset is not None else "") or "ps"
        return ExportSpec(
            self.plot, [{"name": name, "x": x, "y": y} for x, y, name in self._drawn],
            [source], "kinetic_curves",
            f"来源 {source}｜归一化 {self.norm_combo.currentText()}｜时间单位 {unit}")

    # ---------- 上下文 ----------

    def update(self, dataset, processed, curves) -> None:
        """数据集、处理矩阵或曲线定义变了就重画；定义没变时保留正在编辑的表。"""
        changed = dataset is not self.dataset or processed is not self.processed
        self.dataset, self.processed = dataset, processed
        self.curves = list(curves)
        signature = [(curve.curve_id, curve.start, curve.end, curve.label)
                     for curve in self.curves]
        if changed or signature != self._signature:
            self._signature = signature
            self._load_table()
            self._configure_mode()
        self._redraw()

    def _configure_mode(self) -> None:
        trace = self.dataset is not None and self.dataset.family == "kinetics"
        for widget in (self.table, self.add_button, self.remove_button):
            widget.setEnabled(not trace)
        self.columns_spin.setEnabled(trace)
        self.position_spin.setEnabled(not trace)
        self.preview_box.setVisible(not trace)
        self.preview_time_plot.hide()
        self.preview_wavelength_plot.setVisible(not trace)
        self.norm_combo.blockSignals(True)
        self.norm_combo.clear()
        self.norm_combo.addItems(TRACE_NORMS if trace else KINETIC_NORMS)
        self.norm_combo.blockSignals(False)
        matrix = self.dataset is not None and self.dataset.family == "matrix"
        if self.dataset is not None and (trace or matrix):
            axis = self.dataset.data.axis if trace else self.processed.time
            self.range_start.blockSignals(True)
            self.range_end.blockSignals(True)
            self.range_start.setValue(float(axis.min()))
            self.range_end.setValue(float(axis.max()))
            self.range_start.blockSignals(False)
            self.range_end.blockSignals(False)
            if matrix:
                self.preview_wavelength.blockSignals(True)
                self.preview_time.blockSignals(True)
                self.preview_wavelength.setValue(float(self.processed.wavelength[len(self.processed.wavelength) // 2]))
                self.preview_time.setValue(float(self.processed.time[len(self.processed.time) // 2]))
                self.preview_wavelength.blockSignals(False)
                self.preview_time.blockSignals(False)
        self._sync_position()
        self._redraw_previews()

    def set_options(self, *, columns: int = 4, bounds=None, axis_mode: str = "linear",
                    axis_split: float = 0.0, preview: dict | None = None) -> None:
        if preview:
            if "wavelength" in preview:
                self.preview_wavelength.setValue(float(preview["wavelength"]))
            if "time" in preview:
                self.preview_time.setValue(float(preview["time"]))
        self.columns_spin.setValue(max(1, int(columns)))
        if bounds is not None and len(bounds) == 2:
            self.range_start.setValue(float(bounds[0]))
            self.range_end.setValue(float(bounds[1]))
        self.axis_combo.setCurrentText(axis_mode)
        self.axis_split.setValue(float(axis_split))

    def set_display(self, norm: str, at: float | None) -> None:
        self.norm_combo.setCurrentText(norm if norm in KINETIC_NORMS + TRACE_NORMS else "原始值")
        if at is not None:
            self.position_spin.setValue(float(at))
        self._sync_position()

    # ---------- 提取表 ----------

    def _read_only(self, text: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        # 不可选中、不可编辑：方式与单位由端点与数据集决定
        item.setFlags(item.flags() & ~(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable))
        return item

    def _load_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.curves))
        self._ids = [curve.curve_id for curve in self.curves]
        for row, curve in enumerate(self.curves):
            self.table.setItem(row, 0, QTableWidgetItem(curve.label or ""))
            self.table.setItem(row, 1, number_cell(curve.start))
            self.table.setItem(row, 2, number_cell(curve.end))
            self.table.setItem(row, 3, self._read_only(_MODE_LABELS[curve.mode]))
            self.table.setItem(row, 4, self._read_only(curve.unit))
        self.table.blockSignals(False)

    def _rows(self) -> list[dict]:
        rows = []
        for row in range(self.table.rowCount()):
            label = self.table.item(row, 0)
            start = self.table.item(row, 1)
            end = self.table.item(row, 2)
            rows.append({"label": label.text().strip() if label else "",
                         "start": cell_number(start),
                         "end": cell_number(end)})
        return rows

    def _parse(self, values: dict) -> tuple[float, float, str] | None:
        start, end = values["start"], values["end"]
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
        return start_value, end_value, values["label"] or None

    def _commit(self) -> None:
        """表 → 工程：已有曲线改范围与名称，新行加曲线，被清空的行删曲线。"""
        if self.dataset is None:
            return
        existing = {curve.curve_id: curve for curve in self.curves}
        for row, values in enumerate(self._rows()):
            curve_id = self._ids[row] if row < len(self._ids) else None
            if not values["start"] and not values["end"]:
                if curve_id is not None:
                    self.removed.emit(curve_id)
                continue
            parsed = self._parse(values)
            if parsed is None:
                self._load_table()
                return
            start, end, label = parsed
            current = existing.get(curve_id) if curve_id is not None else None
            if current is None:
                self.added.emit(Curve(uuid.uuid4().hex[:8], self.dataset.dataset_id, start, end,
                                      label=label, unit="nm",
                                      mode="point" if start == end else "range"))
            elif (current.start, current.end, current.label) != (start, end, label):
                self.edited.emit(Curve(curve_id, current.dataset_id, start, end, label=label,
                                       excluded_points=list(current.excluded_points),
                                       unit=current.unit, kind=current.kind,
                                       mode="point" if start == end else "range"))

    def _table_changed(self, _item=None) -> None:
        self._commit()

    def _add_row(self) -> None:
        row = self.table.rowCount()
        self.table.blockSignals(True)
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(""))
        self.table.setItem(row, 1, QTableWidgetItem(""))
        self.table.setItem(row, 2, QTableWidgetItem(""))
        self.table.setItem(row, 3, self._read_only("区间平均"))
        self.table.setItem(row, 4, self._read_only("nm"))
        self.table.blockSignals(False)
        self._ids.append(None)

    def _remove_row(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        curve_id = self._ids[row] if row < len(self._ids) else None
        self.table.blockSignals(True)
        self.table.removeRow(row)
        self.table.blockSignals(False)
        if row < len(self._ids):
            self._ids.pop(row)
        if curve_id is not None:
            self.removed.emit(curve_id)

    # ---------- 显示 ----------

    def _sync_position(self) -> None:
        self.position_spin.setEnabled(self.norm_combo.currentText() == "指定位置")

    def _display_changed(self, *_args) -> None:
        self._sync_position()
        self._redraw()
        self.displayChanged.emit()

    def _redraw(self) -> None:
        self.plot.clear()
        self.message.setText("")
        self._drawn = []
        if self.processed is None or self.dataset is None or self.dataset.family not in ("matrix", "kinetics"):
            return
        norm = self.norm_combo.currentText()
        at = self.position_spin.value() if norm == "指定位置" else None
        lower, upper = sorted((self.range_start.value(), self.range_end.value()))
        try:
            if self.dataset.family == "kinetics":
                data = self.dataset.data
                curves = []
                for index in range(min(data.values.shape[1], self.columns_spin.value())):
                    y = normalize(data.axis, data.values[:, index], norm)
                    visible = (data.axis >= lower) & (data.axis <= upper)
                    curves.append((data.axis[visible], y[visible], f"列{index + 1}"))
            else:
                ranges = [(curve.start, curve.end) for curve in self.curves]
                curves = kinetic_curves(self.processed, ranges, unit="nm", norm=norm, at=at)
                curves = [(x[(x >= lower) & (x <= upper)], y[(x >= lower) & (x <= upper)], name)
                          for x, y, name in curves]
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        mode = self.axis_combo.currentText()
        split = self.axis_split.value()
        if getattr(self, "_last_axis_mode", None) != mode:
            self.plot.enableAutoRange()
        self._last_axis_mode = mode
        self.time_axis.set_transform(mode, split)
        self._drawn = list(curves)
        for index, (x, y, name) in enumerate(curves):
            visible = np.isfinite(x) & ((x > 0) if mode == "log10" else True)
            display_x = forward_axis(x[visible], mode, split)
            self.plot.plot(display_x, y[visible], pen=pg.intColor(index), name=name)
        self.plot.setLabel("left", "信号" if norm == "原始值" else "归一化信号 (a.u.)")
        self.plot.setLabel("bottom", f"Time ({self.dataset.time_unit or 'ps'})")
        self._redraw_previews()

    def _preview_changed(self, *_args) -> None:
        self._redraw_previews()
        self.displayChanged.emit()

    def _redraw_previews(self) -> None:
        self.preview_time_plot.clear()
        self.preview_wavelength_plot.clear()
        if self.processed is None or self.dataset is None or self.dataset.family != "matrix":
            return
        column = int(np.abs(self.processed.time - self.preview_time.value()).argmin())
        row = int(np.abs(self.processed.wavelength - self.preview_wavelength.value()).argmin())
        self.preview_time_plot.plot(self.processed.wavelength, self.processed.signal[:, column], pen="b")
        self.preview_wavelength_plot.plot(self.processed.time, self.processed.signal[row, :], pen="r")
        self.preview_time_plot.setLabel("bottom", "波长 (nm)")
        self.preview_wavelength_plot.setLabel("bottom", f"时间 ({self.dataset.time_unit or 'ps'})")
        self.preview_time_plot.setLabel("left", "信号")
        self.preview_wavelength_plot.setLabel("left", "信号")
        self.preview_time_plot.setTitle(f"延迟 {fmt(self.processed.time[column])}")
        self.preview_wavelength_plot.setTitle(f"波长 {fmt(self.processed.wavelength[row])} nm")
