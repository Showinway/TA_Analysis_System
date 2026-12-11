"""拟合点筛选与排除（迁移范围表第 21 项）。

候选点只存在于界面：框选、套索、单点取点都只加候选，确认后才写入曲线的
`excluded_points`，进而进入拟合、输入签名与工程文件。语义与旧平台一致：
撤销按批次回退，清空候选不动已排除点，全部恢复两者都清。
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from .formatting import fmt
from ..core.analysis import extract_kinetic_curve
from ..services import (add_pending, clear_pending, confirm_pending, empty_filter, reset_filter,
                        undo_exclusion, undo_pending)
from .export_bar import ExportBar, ExportSpec, plot_series
from .theme import token, number

MODES = ("单点", "框选", "套索")
PICK_RADIUS = 12.0  # 像素：单点取点的命中半径


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """射线法：判断点是否落在闭合多边形内（按数据坐标）。"""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        crossing = ((y1 > y) != (y2 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            edge = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crossing & (x < edge)
    return inside


class PointFilterPanel(QGroupBox):
    """按曲线编辑排除点；`confirmed` 发出确认、撤销排除或全部恢复后的排除点下标。"""

    confirmed = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__("拟合点筛选与排除（曲线级）", parent)
        self.dataset = None
        self.processed = None
        self.curves: list = []
        self.time_range = (0.0, 0.0)
        self._states: dict[str, dict] = {}
        self._drag: list[QPointF] | None = None
        self._time = np.array([])
        self._values = np.array([])

        self.curve_combo = QComboBox()
        self.curve_combo.currentIndexChanged.connect(lambda _: self.refresh())
        self.selecting_box = QCheckBox("选择噪声点")
        self.selecting_box.toggled.connect(self._selecting_changed)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(MODES)
        self.caption = QLabel("—")
        self.undo_pending_button = QPushButton("撤销选择")
        self.clear_pending_button = QPushButton("清空候选")
        self.confirm_button = QPushButton("确认排除")
        self.undo_exclusion_button = QPushButton("撤销排除")
        self.reset_button = QPushButton("全部恢复")
        self.undo_pending_button.clicked.connect(self.undo_pending)
        self.clear_pending_button.clicked.connect(self.clear_pending)
        self.confirm_button.clicked.connect(self.confirm)
        self.undo_exclusion_button.clicked.connect(self.undo_exclusion)
        self.reset_button.clicked.connect(self.reset)

        self.plot = pg.PlotWidget()
        self.curve_item = self.plot.plot([], [], pen="k", symbol="o", symbolSize=4)
        self.pending_item = pg.ScatterPlotItem(pen=token("color-danger"), brush=token("color-danger"), size=number("chart-marker-size"))
        self.excluded_item = pg.ScatterPlotItem(pen=token("color-text-secondary"), brush=None, size=number("chart-marker-size"), symbol="x")
        self.path_item = pg.PlotCurveItem(pen=pg.mkPen(token("color-accent"), width=number("chart-roi-border-width"), style=Qt.PenStyle.DashLine))
        for item in (self.pending_item, self.excluded_item, self.path_item):
            self.plot.addItem(item)
        self.plot.viewport().installEventFilter(self)

        top = QHBoxLayout()
        top.addWidget(QLabel("曲线"))
        top.addWidget(self.curve_combo)
        top.addWidget(self.selecting_box)
        top.addWidget(QLabel("方式"))
        top.addWidget(self.mode_combo)
        top.addStretch(1)
        buttons = QHBoxLayout()
        for button in (self.undo_pending_button, self.clear_pending_button, self.confirm_button,
                       self.undo_exclusion_button, self.reset_button):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.caption)
        layout.addWidget(self.plot)
        self.export_bar = ExportBar({"拟合点选择": self._export_spec})
        layout.addWidget(self.export_bar)
        layout.addLayout(buttons)

    def _export_spec(self) -> ExportSpec:
        curve, _ = self._current()
        source = self.dataset.source_filename if self.dataset is not None else ""
        unit = (self.dataset.time_unit if self.dataset is not None else "") or "ps"
        label = curve.label if curve is not None else ""
        suffix = f"{curve.spec().identity}_point_selection" if curve is not None else "point_selection"
        return ExportSpec(
            self.plot, plot_series(self.plot.getPlotItem()), [source], suffix,
            f"来源 {source}｜曲线 {label}｜时间单位 {unit}｜{self.caption.text()}")

    # ---------- 上下文 ----------

    @property
    def selecting(self) -> bool:
        return self.selecting_box.isChecked()

    def _selecting_changed(self, checked: bool) -> None:
        """选择模式下左键留给取点，缩放与平移关掉；查看模式恢复默认。"""
        self.plot.getPlotItem().vb.setMouseEnabled(not checked, not checked)
        self._drag = None
        self.path_item.setData([], [])
        self._update_caption()

    def _map(self, scene_pos) -> QPointF:
        return self.plot.getPlotItem().vb.mapSceneToView(scene_pos)

    def eventFilter(self, watched, event) -> bool:
        """选择模式下左键按下、移动、松开都归面板；查看模式交回 ViewBox 缩放与平移。"""
        kind = event.type()
        if watched is not self.plot.viewport() or not self.selecting or kind not in (
                QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
                QEvent.Type.MouseButtonRelease):
            return super().eventFilter(watched, event)
        if kind == QEvent.Type.MouseMove:
            left = bool(event.buttons() & Qt.MouseButton.LeftButton)
        else:
            left = event.button() == Qt.MouseButton.LeftButton
        if not left:
            return super().eventFilter(watched, event)
        position = self.plot.mapToScene(event.position().toPoint())
        if kind == QEvent.Type.MouseButtonPress:
            self._pressed(position)
        elif kind == QEvent.Type.MouseMove:
            self._moved(position)
        else:
            self._released(position)
        return True

    def _pressed(self, scene_pos) -> None:
        self._drag = None
        if not self.plot.getPlotItem().vb.sceneBoundingRect().contains(scene_pos):
            return
        self._drag = [scene_pos]

    def _moved(self, scene_pos) -> None:
        if not self._drag:
            return
        self._drag.append(scene_pos)
        self.draw_path([self._map(pos) for pos in self._drag])

    def _released(self, scene_pos) -> None:
        path, self._drag = self._drag, None
        if not path:
            return
        self.path_item.setData([], [])
        if len(path) < 2 or (path[-1] - path[0]).manhattanLength() < 4:
            self.pick(scene_pos)  # 没拖动就是单点取点
            return
        self.finish_path([self._map(pos) for pos in path])

    def update(self, dataset, processed, curves, time_range) -> None:
        """数据集或处理矩阵换了就丢弃全部候选；已排除点始终以曲线对象为准。"""
        changed = (dataset is not self.dataset or processed is not self.processed)
        self.dataset, self.processed, self.time_range = dataset, processed, tuple(time_range)
        self.curves = list(curves)
        if changed:
            self._states = {}
        self._states = {curve.curve_id: self._states.get(curve.curve_id, empty_filter())
                        for curve in self.curves}
        current = self.curve_combo.currentData()  # 按 curve_id 保持选中，刷新不清掉用户的选择
        self.curve_combo.blockSignals(True)
        self.curve_combo.clear()
        for curve in self.curves:
            self.curve_combo.addItem(curve.label or f"{fmt(curve.start)}–{fmt(curve.end)} nm",
                                     curve.curve_id)
        index = self.curve_combo.findData(current)
        if index >= 0:
            self.curve_combo.setCurrentIndex(index)
        self.curve_combo.blockSignals(False)
        self.refresh()

    def _current(self):
        if not self.curves or self.processed is None:
            return None, None
        curve = self.curves[self.curve_combo.currentIndex()]
        return curve, self._states.setdefault(curve.curve_id, empty_filter())

    def _sync(self, curve, state: dict) -> None:
        """曲线上的排除点被外部改动（撤销栈、重开工程）时，重建批次历史。"""
        current = sorted(int(index) for index in curve.excluded_points)
        if state["excluded"] != current:
            state["excluded"] = current
            state["excluded_history"] = [current] if current else []

    # ---------- 显示 ----------

    def refresh(self) -> None:
        curve, state = self._current()
        if curve is None:
            self._time = self._values = np.array([])
            self.curve_item.setData([], [])
            self.pending_item.setData([], [])
            self.excluded_item.setData([], [])
            self._update_caption()
            return
        self._sync(curve, state)
        try:
            self._time, self._values = extract_kinetic_curve(self.processed, curve.spec())
        except ValueError as exc:
            # 曲线范围里没有采样点：清空图并说明原因，不让撤销栈或刷新崩掉
            self._time = self._values = np.array([])
            for item in (self.curve_item, self.pending_item, self.excluded_item):
                item.setData([], [])
            self.caption.setText(str(exc))
            for button in (self.undo_pending_button, self.clear_pending_button,
                           self.confirm_button, self.undo_exclusion_button, self.reset_button):
                button.setEnabled(False)
            return
        self.curve_item.setData(self._time, self._values)
        pending = [index for index in state["pending"] if 0 <= index < len(self._time)]
        excluded = [index for index in state["excluded"] if 0 <= index < len(self._time)]
        self.pending_item.setData(self._time[pending], self._values[pending])
        self.excluded_item.setData(self._time[excluded], self._values[excluded])
        self._update_caption()

    def _update_caption(self) -> None:
        curve, state = self._current()
        if curve is None:
            self.caption.setText("先加入曲线并选择数据集。")
            for button in (self.undo_pending_button, self.clear_pending_button,
                           self.confirm_button, self.undo_exclusion_button, self.reset_button):
                button.setEnabled(False)
            return
        lower, upper = sorted(map(float, self.time_range))
        in_window = (np.isfinite(self._time) & np.isfinite(self._values)
                     & (self._time >= lower) & (self._time <= upper))
        excluded = [index for index in state["excluded"] if 0 <= index < len(self._time)]
        excluded_in_window = int(np.count_nonzero(in_window[excluded])) if excluded else 0
        self.caption.setText(
            f"总点数 {len(self._time)} · 当前窗口参与拟合 "
            f"{int(np.count_nonzero(in_window)) - excluded_in_window} · "
            f"候选 {len(state['pending'])} · 已排除 {len(state['excluded'])}")
        self.undo_pending_button.setEnabled(bool(state["pending_history"]))
        self.clear_pending_button.setEnabled(bool(state["pending"]))
        self.confirm_button.setEnabled(bool(state["pending"]))
        self.undo_exclusion_button.setEnabled(bool(state["excluded_history"]))
        self.reset_button.setEnabled(bool(state["pending"] or state["excluded"]))

    # ---------- 选择 ----------

    def draw_path(self, path) -> None:
        polygon = self._polygon(path)
        if polygon is None:
            self.path_item.setData([], [])
            return
        closed = np.vstack([polygon, polygon[:1]])
        self.path_item.setData(closed[:, 0], closed[:, 1])

    def _polygon(self, path):
        points = [(float(point.x()), float(point.y())) for point in path]
        if len(points) < 2:
            return None
        if self.mode_combo.currentText() == "框选":
            (x1, y1), (x2, y2) = points[0], points[-1]
            return np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=float)
        return np.asarray(points, dtype=float)

    def finish_path(self, path) -> None:
        """框选或套索结束：落在区域内的有限点成为一批候选。"""
        polygon = self._polygon(path)
        self.path_item.setData([], [])
        if polygon is None or not len(self._time):
            return
        finite = np.isfinite(self._time) & np.isfinite(self._values)
        points = np.column_stack([self._time, self._values])
        selected = np.flatnonzero(finite & inside_polygon(points, polygon))
        self.add_pending(selected.tolist())

    def pick(self, scene_pos) -> None:
        """单点取点：取命中半径内最近的采样点。"""
        if not len(self._time):
            return
        view = self.plot.getPlotItem().vb
        distances = []
        for index in range(len(self._time)):
            if not (np.isfinite(self._time[index]) and np.isfinite(self._values[index])):
                distances.append(np.inf)
                continue
            mapped = view.mapViewToScene(QPointF(float(self._time[index]), float(self._values[index])))
            distances.append((mapped.x() - scene_pos.x()) ** 2 + (mapped.y() - scene_pos.y()) ** 2)
        nearest = int(np.argmin(distances))
        if np.sqrt(distances[nearest]) > PICK_RADIUS:
            return
        self.add_pending([nearest])

    # ---------- 状态动作 ----------

    def _assign(self, state: dict) -> None:
        curve, _ = self._current()
        self._states[curve.curve_id] = state
        self.refresh()

    def add_pending(self, indices) -> None:
        curve, state = self._current()
        if curve is None:
            return
        self._assign(add_pending(state, indices))

    def undo_pending(self) -> None:
        curve, state = self._current()
        if curve is not None:
            self._assign(undo_pending(state))

    def clear_pending(self) -> None:
        curve, state = self._current()
        if curve is not None:
            self._assign(clear_pending(state))

    def _commit(self, state: dict) -> None:
        curve, _ = self._current()
        self._states[curve.curve_id] = state
        self.confirmed.emit(curve.curve_id, list(state["excluded"]))
        self.refresh()

    def confirm(self) -> None:
        curve, state = self._current()
        if curve is not None and state["pending"]:
            self._commit(confirm_pending(state))

    def undo_exclusion(self) -> None:
        curve, state = self._current()
        if curve is not None and state["excluded_history"]:
            self._commit(undo_exclusion(state))

    def reset(self) -> None:
        curve, state = self._current()
        if curve is not None:
            self._commit(reset_filter(state))
