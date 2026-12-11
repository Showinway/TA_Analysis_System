"""多文件对比页签（范围表 24）：逐文件选择、提取范围、显示归一化与时间单位统一。

对比用各文件的原始矩阵（不套用配方），时间轴先换算到对比单位再提取；对比单位取当前
数据集的时间单位。类型、归一化、提取表、已选文件与对比时间范围都是视图状态，随工程保存。
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .formatting import fmt
from .numeric_input import NumericInput as QDoubleSpinBox

from ..core.display_units import TIME_TO_PS
from ..services import (COMPARE_KINDS, COMPARE_NORMS, compare_curves, comparison_color,
                        comparison_dash, default_rows, rows_to_ranges, time_bounds)
from .export_bar import ExportBar, ExportSpec

_DASH_STYLES = {None: Qt.PenStyle.SolidLine, "dash": Qt.PenStyle.DashLine,
                "dot": Qt.PenStyle.DotLine, "dashdot": Qt.PenStyle.DashDotLine}


class CompareView(QWidget):
    """文件勾选 + 提取表 + 归一化 + 叠加图；`changed` 在任一项改动后发出。"""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.candidates: list = []          # [(dataset_id, 名称, TAData, 源单位)]
        self.target_unit = "ps"
        self._signature: tuple | None = None
        self._drawn: list = []
        self._drawn_names: list[str] = []

        self.kind_combo = QComboBox()
        self.kind_combo.addItems(COMPARE_KINDS)
        self.norm_combo = QComboBox()
        self.norm_combo.addItems(COMPARE_NORMS)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["使用", "起点", "终点（可留空）"])
        self.add_button = QPushButton("添加行")
        self.remove_button = QPushButton("删除选中行")
        self.default_button = QPushButton("载入默认范围")
        self.add_button.clicked.connect(self._add_row)
        self.remove_button.clicked.connect(self._remove_row)
        self.default_button.clicked.connect(self._load_default)
        self.time_start = QDoubleSpinBox()
        self.time_end = QDoubleSpinBox()
        for spin in (self.time_start, self.time_end):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(9)  # 精度不够会把边界点裁掉（如 192.04430843 μs）
        self.auto_time_button = QPushButton("自动时间范围")
        self.auto_time_button.clicked.connect(self._auto_time_range)

        self.files = QListWidget()
        self.select_all_button = QPushButton("全选")
        self.clear_button = QPushButton("清空")
        self.select_all_button.clicked.connect(lambda: self._set_all(True))
        self.clear_button.clicked.connect(lambda: self._set_all(False))

        self.source_note = QLabel("")
        self.caption = QLabel("")
        self.caption_check = QCheckBox("显示图下说明")
        self.caption_check.setChecked(True)
        self.reset_size_button = QPushButton("恢复默认图像尺寸")
        self.message = QLabel("")
        self.plot = pg.PlotWidget(title="原始数据对比")
        self.plot.addLegend()

        table_box = QGroupBox("提取范围")
        table_layout = QVBoxLayout(table_box)
        table_layout.addWidget(self.table)
        row = QHBoxLayout()
        row.addWidget(self.add_button)
        row.addWidget(self.remove_button)
        row.addWidget(self.default_button)
        row.addStretch(1)
        table_layout.addLayout(row)
        time_row = QHBoxLayout()
        time_row.addWidget(QLabel("对比时间范围"))
        time_row.addWidget(self.time_start)
        time_row.addWidget(self.time_end)
        time_row.addWidget(self.auto_time_button)
        time_row.addStretch(1)
        table_layout.addLayout(time_row)

        option_box = QGroupBox("对比参数")
        option_layout = QHBoxLayout(option_box)
        option_layout.addWidget(QLabel("对比类型"))
        option_layout.addWidget(self.kind_combo)
        option_layout.addWidget(QLabel("归一化方式"))
        option_layout.addWidget(self.norm_combo)
        option_layout.addStretch(1)

        file_box = QGroupBox("选择对比文件")
        file_layout = QVBoxLayout(file_box)
        file_layout.addWidget(self.files)
        file_row = QHBoxLayout()
        file_row.addWidget(self.select_all_button)
        file_row.addWidget(self.clear_button)
        file_row.addStretch(1)
        file_layout.addLayout(file_row)
        file_layout.addWidget(self.caption)
        self.caption_row = QHBoxLayout()
        self.caption_row.addWidget(self.caption_check)
        self.caption_row.addWidget(self.reset_size_button)
        self.caption_row.addStretch(1)
        file_layout.addLayout(self.caption_row)

        layout = QVBoxLayout(self)
        layout.addWidget(option_box)
        layout.addWidget(self.source_note)
        layout.addWidget(table_box)
        layout.addWidget(file_box)
        layout.addWidget(self.message)
        layout.addWidget(self.plot)
        self.export_bar = ExportBar({"原始数据对比": self._export_spec})
        layout.addWidget(self.export_bar)

        self.kind_combo.currentTextChanged.connect(self._kind_changed)
        self.norm_combo.currentTextChanged.connect(self._redraw_and_emit)
        self.table.itemChanged.connect(lambda _item: self._redraw_and_emit())
        self.files.itemChanged.connect(lambda _item: self._redraw_and_emit())
        self.time_start.valueChanged.connect(lambda _value: self._redraw_and_emit())
        self.time_end.valueChanged.connect(lambda _value: self._redraw_and_emit())
        self.caption_check.toggled.connect(self._caption_changed)
        self.reset_size_button.clicked.connect(self.reset_size)
        self._sync_kind()

    def _caption_changed(self, *_args):
        self.caption.setVisible(self.caption_check.isChecked())
        self.changed.emit()

    def reset_size(self):
        self.plot.resize(900, 500)
        self.plot.setMinimumSize(320, 240)

    # ---------- 上下文 ----------

    def update(self, candidates, view, target_unit: str = "ps") -> None:
        """候选文件或视图状态变了才重载控件；否则只重画，不打断正在编辑的表。"""
        self.target_unit = target_unit
        signature = (tuple((dataset_id, name, unit) for dataset_id, name, _, unit in candidates),
                     target_unit,
                     view.compare_kind, view.compare_norm, tuple(view.compare_files),
                     tuple(sorted((row.get("use"), row.get("start"), row.get("end"))
                                  for row in view.compare_ranges)),
                     tuple(view.compare_time_range or ()), view.compare_caption)
        self.candidates = list(candidates)
        if signature == self._signature:
            self._redraw()
            return
        self._signature = signature
        self._load(view)

    def state(self) -> dict:
        """面板当前状态，字段与 `ViewState` 的对比项一一对应。"""
        time_range = ([self.time_start.value(), self.time_end.value()]
                      if self.kind_combo.currentText() == "动力学" else None)
        return {"compare_kind": self.kind_combo.currentText(),
                "compare_norm": self.norm_combo.currentText(),
                "compare_ranges": self._rows(),
                "compare_files": self._checked_ids(),
                "compare_time_range": time_range,
                "compare_unit": self.target_unit,
                "compare_caption": self.caption_check.isChecked()}

    def _load(self, view) -> None:
        for widget in (self.kind_combo, self.norm_combo, self.table, self.files,
                       self.time_start, self.time_end):
            widget.blockSignals(True)
        self.caption_check.blockSignals(True)
        self.caption_check.setChecked(bool(view.compare_caption))
        self.kind_combo.setCurrentText(
            view.compare_kind if view.compare_kind in COMPARE_KINDS else "光谱")
        self.norm_combo.setCurrentText(
            view.compare_norm if view.compare_norm in COMPARE_NORMS else "原始值")
        self._fill_table(self._loaded_rows(view))
        self._fill_files(view.compare_files)
        self._auto_time_range(blocked=True)
        # 时间范围只在其所属单位下有效；换单位后沿用旧值会裁掉全部数据
        if (view.compare_time_range and len(view.compare_time_range) == 2
                and view.compare_unit == self.target_unit):
            self.time_start.setValue(float(view.compare_time_range[0]))
            self.time_end.setValue(float(view.compare_time_range[1]))
        for widget in (self.kind_combo, self.norm_combo, self.table, self.files,
                       self.time_start, self.time_end):
            widget.blockSignals(False)
        self.caption_check.blockSignals(False)
        self.caption.setVisible(self.caption_check.isChecked())
        self._sync_kind()
        self._redraw()

    # ---------- 控件 ----------

    def _loaded_rows(self, view) -> list[dict]:
        """取视图里的提取表；光谱范围是时间窗，换对比单位时端点跟着换算。"""
        kind = self.kind_combo.currentText()
        rows = view.compare_ranges or default_rows(
            kind, self.candidates[0][2].wavelength if self.candidates else None)
        source_unit = view.compare_unit
        if (kind != "光谱" or not source_unit or source_unit == self.target_unit
                or source_unit not in TIME_TO_PS or self.target_unit not in TIME_TO_PS):
            return rows
        converted = []
        for row in rows:
            entry = dict(row)
            for key in ("start", "end"):
                try:
                    value = float(str(row.get(key, "")).strip())
                except ValueError:
                    continue  # 非数字端点照原样留着，交给解析时报错
                entry[key] = fmt(value * TIME_TO_PS[source_unit] / TIME_TO_PS[self.target_unit])
            converted.append(entry)
        return converted

    def _display_names(self) -> dict:
        """同名文件加数据集 ID 短码，文件列表与编号说明才能一一对应。"""
        counts = {}
        for _, name, _, _ in self.candidates:
            counts[name] = counts.get(name, 0) + 1
        return {dataset_id: (f"{name}（{unit}，#{dataset_id[:6]}）" if counts[name] > 1
                            else f"{name}（{unit}）")
                for dataset_id, name, _, unit in self.candidates}

    def _check_item(self, checked: bool) -> QTableWidgetItem:
        item = QTableWidgetItem()
        item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        return item

    def _fill_table(self, rows) -> None:
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            self.table.setItem(index, 0, self._check_item(bool(row.get("use", True))))
            self.table.setItem(index, 1, QTableWidgetItem(str(row.get("start", ""))))
            self.table.setItem(index, 2, QTableWidgetItem(str(row.get("end", ""))))

    def _rows(self) -> list[dict]:
        rows = []
        for index in range(self.table.rowCount()):
            use = self.table.item(index, 0)
            start = self.table.item(index, 1)
            end = self.table.item(index, 2)
            rows.append({"use": use is not None
                         and use.checkState() == Qt.CheckState.Checked,
                         "start": start.text().strip() if start else "",
                         "end": end.text().strip() if end else ""})
        return rows

    def _fill_files(self, selected) -> None:
        chosen = set(selected)
        names = self._display_names()
        self.files.clear()
        for dataset_id, _, _, _ in self.candidates:
            item = QListWidgetItem(names[dataset_id])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setData(Qt.ItemDataRole.UserRole, dataset_id)
            item.setCheckState(Qt.CheckState.Checked if dataset_id in chosen
                               else Qt.CheckState.Unchecked)
            self.files.addItem(item)

    def _checked_ids(self) -> list[str]:
        return [self.files.item(index).data(Qt.ItemDataRole.UserRole)
                for index in range(self.files.count())
                if self.files.item(index).checkState() == Qt.CheckState.Checked]

    def _set_all(self, checked: bool) -> None:
        self.files.blockSignals(True)
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for index in range(self.files.count()):
            self.files.item(index).setCheckState(state)
        self.files.blockSignals(False)
        self._redraw_and_emit()

    def _add_row(self) -> None:
        row = self.table.rowCount()
        self.table.blockSignals(True)
        self.table.insertRow(row)
        self.table.setItem(row, 0, self._check_item(True))
        self.table.setItem(row, 1, QTableWidgetItem(""))
        self.table.setItem(row, 2, QTableWidgetItem(""))
        self.table.blockSignals(False)
        self._redraw_and_emit()

    def _remove_row(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        self.table.blockSignals(True)
        self.table.removeRow(row)
        self.table.blockSignals(False)
        self._redraw_and_emit()

    def _load_default(self) -> None:
        self.table.blockSignals(True)
        self._fill_table(default_rows(
            self.kind_combo.currentText(),
            self.candidates[0][2].wavelength if self.candidates else None))
        self.table.blockSignals(False)
        self._redraw_and_emit()

    def _auto_time_range(self, blocked: bool = False) -> None:
        """对比时间范围默认取所有候选文件换算后的最小、最大时间。"""
        if not self.candidates:
            return
        low, high = time_bounds([(name, data, unit)
                                 for _, name, data, unit in self.candidates], self.target_unit)
        if not blocked:
            self.time_start.blockSignals(True)
            self.time_end.blockSignals(True)
        self.time_start.setValue(low)
        self.time_end.setValue(high)
        if not blocked:
            self.time_start.blockSignals(False)
            self.time_end.blockSignals(False)
            self._redraw_and_emit()

    def _sync_kind(self) -> None:
        kinetics = self.kind_combo.currentText() == "动力学"
        for widget in (self.time_start, self.time_end, self.auto_time_button):
            widget.setEnabled(kinetics)

    def _kind_changed(self, _text: str) -> None:
        self._sync_kind()
        self.table.blockSignals(True)
        self._fill_table(default_rows(
            self.kind_combo.currentText(),
            self.candidates[0][2].wavelength if self.candidates else None))
        self.table.blockSignals(False)
        self._auto_time_range()
        self._redraw_and_emit()

    def _redraw_and_emit(self, *_args) -> None:
        self._redraw()
        self.changed.emit()

    # ---------- 绘制 ----------

    def _export_spec(self) -> ExportSpec:
        kind = self.kind_combo.currentText()
        suffix = "compare_kinetics" if kind == "动力学" else "compare_spectrum"
        return ExportSpec(
            self.plot, [{"name": label, "x": x, "y": y} for x, y, label in self._drawn],
            list(self._drawn_names), suffix,
            f"来源 {'、'.join(self._drawn_names)}｜对比类型 {kind}｜"
            f"归一化 {self.norm_combo.currentText()}｜时间单位 {self.target_unit}")

    def _redraw(self) -> None:
        self.plot.clear()
        self.message.setText("")
        self._drawn = []
        self._drawn_names = []
        kind = self.kind_combo.currentText()
        selected = [candidate for candidate in self.candidates
                    if candidate[0] in set(self._checked_ids())]
        self.source_note.setText(
            f"数据来源：工程内全部 TA 矩阵的原始数据（不套用配方）；"
            f"时间轴统一换算到 {self.target_unit} 后再提取。")
        self.caption.setText(f"已选 {len(selected)} / {len(self.candidates)} 个文件。")
        if len(self.candidates) < 2:
            self.message.setText("导入至少两个 TA 矩阵后可叠加对比。")
            return
        if not selected:
            self.message.setText("请勾选至少一个对比文件。")
            return
        try:
            ranges = rows_to_ranges(self._rows())
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        if not ranges:
            self.message.setText("请至少勾选或填写一个有效的提取范围。")
            return
        time_range = None
        if kind == "动力学":
            time_range = (self.time_start.value(), self.time_end.value())
        curves, notices, labels = compare_curves(
            [(name, data, unit) for _, name, data, unit in selected], kind=kind, ranges=ranges,
            norm=self.norm_combo.currentText(), target_unit=self.target_unit,
            time_range=time_range)
        for x, y, label, file_index, range_index in curves:
            pen = pg.mkPen(comparison_color(file_index, range_index, len(ranges)),
                           style=_DASH_STYLES[comparison_dash(range_index)], width=2)
            item = self.plot.plot(x, y, pen=pen, name=label)
            item.setProperty("dataIdentity", selected[file_index][0])
        self._drawn = [(x, y, label) for x, y, label, _, _ in curves]
        self._drawn_names = [name for _, name, _, _ in selected]
        self.plot.setLabel("bottom", "波长 (nm)" if kind == "光谱" else f"时间 ({self.target_unit})")
        self.plot.setLabel("left", "信号")
        if curves:
            names = self._display_names()
            self.caption.setText(
                self.caption.text() + "　文件编号："
                + "；".join(f"{code} = {names[dataset_id]}"
                            for (dataset_id, _, _, _), (_, code) in zip(selected, labels)))
        else:
            self.message.setText("所选文件没有可显示的有效曲线。")
        if notices:
            self.message.setText("；".join(notices))
