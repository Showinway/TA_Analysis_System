"""主窗口（阶段 3）：打开工程 → 热图取点 → 区间提取 → 拟合与残差 → 保存。

拟合放后台线程，结果按令牌归属；菜单、工具栏与快捷键统一走 `_act` 动作工厂，
可撤销操作共用一个 `QUndoStack`。
"""
from __future__ import annotations

import copy
import html
import uuid
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QFont, QFontMetrics, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QMenu, QDialog,
                               QProgressBar, QPushButton, QRadioButton, QScrollArea, QSpinBox,
                               QTableWidget, QTableWidgetItem, QTabWidget, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget, QSplitter)
from pyqtgraph.graphicsItems.NonUniformImage import NonUniformImage

from .numeric_input import NumericInput as QDoubleSpinBox

from ..core.analysis import import_group_key
from ..core.ase_palettes import load_library
from ..core.display_units import TIME_TO_PS
from ..project import (Curve, Project, ProjectError, apply_recipe, curve_csv, ensure_trace_curves,
                       export_dataset, import_dataset, load, matrix_export, parameter_csv,
                       record_parameters, save, summary_json)
from ..services import (CURVE_MODELS, ENGINES, MAP_NORMS, MATRIX_CAPTION, TAU_A_DEFINITION,
                        TAU_I_DEFINITION, FitRequest, ServiceError, blocking_reasons,
                        compare_models, failure_row, format_cell, lifetime_summary,
                        mixed_components, mixed_row_count, record_detail_rows, record_formulas,
                        record_matches, record_row, record_warnings, run_fit, suggest_initial,
                        window_stability)
from .appearance_panel import AppearancePanel, DEFAULT_APPEARANCE
from .colormaps import DEFAULT_HEATMAP_PALETTE, DEFAULT_HEATMAP_COLORS, color_map
from .compare_view import CompareView
from .export_bar import ExportBar, ExportSpec, plot_series
from .fit_worker import FitRunner
from .formatting import fmt
from .formula_panel import FormulaPanel
from .workspace import AxisCombo, CurrentPageStack, ModelChoices, arrange_workspace, scroll
from .heatmap_view import HeatmapView
from .kinetics_view import KineticsView
from .math_view import MathView
from .plot_focus import CurveInteraction, install_curve_focus
from .theme import token, number, font as token_font, data_color, style_grid, outside_legend
from .point_filter_panel import PointFilterPanel
from .recipe_panel import RecipePanel
from .spectrum_view import SpectrumView

_UNIT_SOURCES = {"file": "文件声明", "group": "同组文件已确认",
                 "heuristic": "启发式推断，需确认", "user": "用户确认"}

MODE_ITEMS = (("独立动力学拟合", "独立动力学拟合"),
              ("选中曲线共享寿命", "多条共享参数动力学"),
              ("完整二维矩阵全局拟合", "完整二维矩阵"))
MODE_HINTS = {
    "独立动力学拟合": "每条勾选曲线各自拟合；排除点按曲线分别生效。",
    "多条共享参数动力学": "至少两条勾选曲线共用一条时间轴与一组寿命；"
                          "排除点取各曲线排除点的并集（同一时间轴下标）。",
    "完整二维矩阵": "整个处理后矩阵在波长范围内拟合，不使用曲线与曲线排除点；"
                    "时间窗口按零点与 IRF 规则裁剪。",
}
MATRIX_ENGINES = ("shared", "matrix", "global")
MIXED_FAMILIES = (("additive", "线性叠加"), ("modulation", "振荡调制"))


class AddCurve(QUndoCommand):
    """撤销时连同引用该曲线的拟合记录一起移除，重做时一起恢复（否则工程无法保存）。"""

    def __init__(self, window, curve: Curve):
        super().__init__(f"加入曲线 {curve.label or curve.curve_id}")
        self.window, self.curve, self.records = window, curve, {}

    def redo(self) -> None:
        project = self.window.project
        project.curves[self.curve.curve_id] = self.curve
        project.records.update(self.records)
        self.window.mark_dirty()

    def undo(self) -> None:
        project = self.window.project
        project.curves.pop(self.curve.curve_id, None)
        self.records = {record_id: record for record_id, record in project.records.items()
                        if self.curve.curve_id in record.curve_ids}
        for record_id in self.records:
            project.records.pop(record_id)
        if self.window.record is not None and self.window.record.record_id in self.records:
            self.window.record = None
        self.window.mark_dirty()


class RemoveCurve(QUndoCommand):
    """删除曲线时一并移除引用它的拟合记录，撤销时一起恢复（否则工程无法保存）。"""

    def __init__(self, window, curve_id: str):
        super().__init__("删除曲线")
        self.window, self.curve_id, self.curve, self.records = window, curve_id, None, {}

    def redo(self) -> None:
        project = self.window.project
        self.curve = project.curves.pop(self.curve_id, None)
        self.records = {record_id: record for record_id, record in project.records.items()
                        if self.curve_id in record.curve_ids}
        for record_id in self.records:
            project.records.pop(record_id)
        if self.window.record is not None and self.window.record.record_id in self.records:
            self.window.record = None
        self.window.mark_dirty()

    def undo(self) -> None:
        project = self.window.project
        if self.curve is not None:
            project.curves[self.curve_id] = self.curve
        project.records.update(self.records)
        self.window.mark_dirty()


class EditCurve(QUndoCommand):
    """改曲线的范围与名称：曲线 id、排除点与引用它的记录都不动，但输入签名变了。"""

    def __init__(self, window, after: Curve):
        super().__init__("修改曲线")
        self.window, self.curve_id = window, after.curve_id
        self.after = copy.deepcopy(after)
        self.before: Curve | None = None

    def _assign(self, curve) -> None:
        current = self.window.project.curves.get(self.curve_id)
        if current is None:
            return  # 曲线已被删除：命令不再作用，工程保持可保存
        current.start, current.end = curve.start, curve.end
        current.label, current.unit = curve.label, curve.unit
        current.excluded_points = list(curve.excluded_points)
        current.mode = "point" if curve.start == curve.end else "range"
        self.window.curve_changed(current)

    def redo(self) -> None:
        current = self.window.project.curves.get(self.curve_id)
        if current is None:
            return
        self.before = copy.deepcopy(current)
        self._assign(self.after)

    def undo(self) -> None:
        if self.before is not None:
            self._assign(self.before)


class EditRecipe(QUndoCommand):
    """配方与啁啾是数据集级输入：整份替换并可撤销，处理矩阵与过期标记跟着更新。"""

    def __init__(self, window, candidate):
        super().__init__("修改数据集配方")
        self.window, self.dataset_id = window, candidate.dataset_id
        self.after = (copy.deepcopy(candidate.recipe), candidate.chirp)
        self.before = None

    def _assign(self, state) -> None:
        dataset = self.window.project.datasets[self.dataset_id]
        dataset.recipe = copy.deepcopy(state[0])
        dataset.chirp = None if state[1] is None else state[1].copy()
        self.window.recipe_changed(dataset)

    def redo(self) -> None:
        dataset = self.window.project.datasets[self.dataset_id]
        self.before = (copy.deepcopy(dataset.recipe),
                       None if dataset.chirp is None else dataset.chirp.copy())
        self._assign(self.after)

    def undo(self) -> None:
        self._assign(self.before)


class EditExclusions(QUndoCommand):
    """排除点属于曲线：确认排除、撤销排除与全部恢复都走撤销栈，过期标记跟着更新。"""

    def __init__(self, window, curve_id: str, after):
        super().__init__("修改曲线排除点")
        self.window, self.curve_id = window, curve_id
        self.after = sorted(int(index) for index in after)
        self.before: list[int] = []

    def _assign(self, indices) -> None:
        curve = self.window.project.curves.get(self.curve_id)
        if curve is None:
            return  # 曲线已被删除：命令不再作用，工程保持可保存
        curve.excluded_points = list(indices)
        self.window.exclusions_changed(curve)

    def redo(self) -> None:
        curve = self.window.project.curves.get(self.curve_id)
        if curve is None:
            return
        self.before = list(curve.excluded_points)
        self._assign(self.after)

    def undo(self) -> None:
        self._assign(self.before)


class EditExtractions(QUndoCommand):
    """提取定义属于数据集：增删行、改范围与载入预置都整份替换并可撤销。"""

    def __init__(self, window, after):
        super().__init__("修改光谱提取定义")
        self.window = window
        self.dataset_id = window.dataset.dataset_id
        self.after = copy.deepcopy(list(after))
        self.before: list = []

    def _assign(self, items) -> None:
        project = self.window.project
        for key in [key for key, item in project.extractions.items()
                    if item.dataset_id == self.dataset_id]:
            project.extractions.pop(key)
        for item in items:
            project.extractions[item.extraction_id] = copy.deepcopy(item)
        self.window.extractions_changed(self.dataset_id)

    def redo(self) -> None:
        self.before = [copy.deepcopy(item) for item in self.window.project.extractions.values()
                       if item.dataset_id == self.dataset_id]
        self._assign(self.after)

    def undo(self) -> None:
        self._assign(self.before)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = Project()
        self.path: Path | None = None
        self.dataset = None
        self.processed = None
        self.record = None
        self.dirty = False
        self._token = 0
        self._fit_token = 0
        self._curve_checks: dict[str, bool] = {}
        self._curve_colors: dict[str, int] = {}
        self._stability_record = None
        self._residual_image = None
        self._last_failures = []
        self._loading_display = False
        self._runner = FitRunner()
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._poll_fit)
        self.undo_stack = QUndoStack(self)
        pg.setConfigOptions(background=token("color-chart-bg"), foreground=token("color-chart-axis"))
        self._build()
        self.refresh()

    # ---------- 构建 ----------

    def show_commands(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Commands")
        dialog.resize(520, 420)
        layout = QVBoxLayout(dialog)
        search = QLineEdit()
        search.setPlaceholderText("搜索命令或快捷键")
        choices = QListWidget()
        layout.addWidget(search)
        layout.addWidget(choices)
        actions = [action for action in self.findChildren(QAction)
                   if action.text() and not action.isSeparator() and action.isEnabled()
                   and action.menu() is None]
        def update(text):
            choices.clear()
            for action in actions:
                title = action.text().replace("&", "")
                shortcut = action.shortcut().toString()
                label = f"{title}    {shortcut}" if shortcut else title
                if text.casefold() in label.casefold():
                    item = QListWidgetItem(label)
                    item.setData(Qt.ItemDataRole.UserRole, action)
                    choices.addItem(item)
            if choices.count():
                choices.setCurrentRow(0)
        def activate():
            item = choices.currentItem()
            if item is not None:
                action = item.data(Qt.ItemDataRole.UserRole)
                dialog.accept()
                action.trigger()
        search.textChanged.connect(update)
        search.returnPressed.connect(activate)
        choices.itemActivated.connect(lambda _item: activate())
        update("")
        search.setFocus()
        dialog.exec()

    def scale_interface(self, change=None):
        scale = self.project.view.appearance.get("ui_scale", 1.0)
        scale = 1.0 if change is None else max(0.8, min(1.3, scale + change))
        self.project.view.appearance["ui_scale"] = scale
        font = QFont(self.font())
        font = token_font(size=number("font-size-body") * scale)
        self.setFont(font)
        from .workspace import build_qss
        self.setStyleSheet(build_qss(scale))
        self._update_tree_fonts()
        self._layout_resize_filter.resize_docks()
        self._display_dirty()

    def _act(self, text: str, slot, shortcut: str | None = None) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(shortcut)
        action.setToolTip(f"{text} ({shortcut})" if shortcut else text)
        action.triggered.connect(slot)
        return action

    def _build(self) -> None:
        self.heatmap = HeatmapView()
        self.heatmap.cursorChanged.connect(self._cursor_changed)
        self.fit_source = QLabel("未选择拟合记录")
        self.fit_plot = pg.PlotWidget(title="拟合")
        self.residual_plot = pg.PlotWidget(title="残差")
        self.residual_plot.setXLink(self.fit_plot)
        self.fit_table = QTableWidget(0, 4)
        self.fit_table.setHorizontalHeaderLabels(["名称", "数值", "单位", "标准误"])
        self.fit_metrics = QLabel("")
        self.amplitude_table = QTableWidget(0, 0)
        self.das_plot = pg.PlotWidget(title="衰减相关谱（DAS）")
        self.das_plot.setLabel("bottom", "波长 (nm)")
        self.residual_map = pg.PlotWidget(title="残差热图")
        self.component_plot = pg.PlotWidget(title="分量贡献")
        self.component_row = QSpinBox()
        self.component_row.setRange(0, 0)
        self.component_row.valueChanged.connect(self._update_components)
        self.component_row.valueChanged.connect(self._update_details)
        self.component_label = QLabel("分量贡献：—")
        self.component_label.setWordWrap(True)
        self.lifetime_label = QLabel("寿命汇总：—")
        self.lifetime_label.setWordWrap(True)
        self.stability_button = QPushButton("检查窗口稳定性（两端各裁约 10% 时间点）")
        self.stability_button.clicked.connect(self.check_window_stability)
        self.stability_label = QLabel("窗口稳定性：—")
        self.stability_label.setWordWrap(True)
        self.stability_table = QTableWidget(0, 0)
        self.record_table = QTableWidget(0, 8)
        self.record_table.setHorizontalHeaderLabels(
            ["曲线", "模型", "状态", "R²", "RMSE", "AICc", "BIC", "原因"])
        self.record_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.record_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.record_table.itemSelectionChanged.connect(self._record_table_selected)
        self.detail_table = QTableWidget(0, 5)
        self.detail_table.setHorizontalHeaderLabels(
            ["参数", "拟合值", "标准误差", "相对误差", "单位"])
        self.detail_warnings = QLabel("")
        self.detail_warnings.setWordWrap(True)
        self.detail_source = QLabel("")
        self.detail_source.setWordWrap(True)
        self.formula_panel = FormulaPanel()
        self.formula_scroll = QScrollArea()
        self.formula_scroll.setWidget(self.formula_panel)
        self.formula_scroll.setWidgetResizable(True)
        self.formula_scroll.setMinimumHeight(260)
        self.point_filter = PointFilterPanel()
        self.point_filter.confirmed.connect(
            lambda curve_id, indices: self.undo_stack.push(
                EditExclusions(self, curve_id, indices)))
        fit_page = QWidget()
        fit_layout = QVBoxLayout(fit_page)
        fit_layout.addWidget(self.fit_source)
        self.display_start, self.display_end = QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.display_start, self.display_end):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(9)
            spin.valueChanged.connect(self._display_range_changed)
        self.display_all_button = QPushButton("显示全部")
        self.display_all_button.clicked.connect(self._reset_display_range)
        self.display_note = QLabel("")
        self.display_note.setWordWrap(True)
        display_row = QHBoxLayout()
        display_row.addWidget(QLabel("结果图显示时间范围"))
        display_row.addWidget(self.display_start)
        display_row.addWidget(self.display_end)
        display_row.addWidget(self.display_all_button)
        display_row.addStretch(1)
        fit_layout.addLayout(display_row)
        fit_layout.addWidget(self.display_note)
        self.fit_export_bar = ExportBar({
            "拟合": lambda: self._record_spec(self.fit_plot, "kinetic_fit"),
            "残差": lambda: self._record_spec(self.residual_plot, "kinetic_residual"),
            "残差热图": lambda: self._record_spec(self.residual_map, "residual_map"),
            "DAS": lambda: self._record_spec(self.das_plot, "das"),
            "分量贡献": lambda: self._record_spec(self.component_plot, "components"),
        })
        fit_layout.addWidget(self.fit_export_bar)
        fit_layout.addWidget(self.fit_plot)
        fit_layout.addWidget(self.residual_plot)
        fit_layout.addWidget(self.fit_metrics)
        fit_layout.addWidget(self.fit_table)
        fit_layout.addWidget(self.amplitude_table)
        fit_layout.addWidget(self.das_plot)
        fit_layout.addWidget(self.residual_map)
        component_row = QHBoxLayout()
        component_row.addWidget(QLabel("分量所在行（曲线或波长序号，从 0 起）"))
        component_row.addWidget(self.component_row)
        component_row.addStretch(1)
        fit_layout.addLayout(component_row)
        fit_layout.addWidget(self.component_plot)
        fit_layout.addWidget(self.component_label)
        fit_layout.addWidget(self.lifetime_label)
        fit_layout.addWidget(self.stability_button)
        fit_layout.addWidget(self.stability_label)
        fit_layout.addWidget(self.stability_table)
        fit_layout.addWidget(QLabel("拟合记录表（点一行即选中该记录）"))
        fit_layout.addWidget(self.record_table)
        fit_layout.addWidget(QLabel("详细结果（与选中记录、所在行对应）"))
        fit_layout.addWidget(self.detail_source)
        fit_layout.addWidget(self.detail_table)
        fit_layout.addWidget(self.detail_warnings)
        fit_layout.addWidget(QLabel("公式（可复制 LaTeX 源码与高清透明图片）"))
        fit_layout.addWidget(self.formula_scroll)
        fit_layout.addWidget(self.point_filter)

        self.tabs = QTabWidget()
        self.map_norm_combo = QComboBox()
        self.map_norm_combo.addItems(MAP_NORMS)
        self.map_norm_combo.currentTextChanged.connect(self._map_norm_changed)
        map_page = QWidget()
        map_layout = QVBoxLayout(map_page)
        map_row = QHBoxLayout()
        map_row.addWidget(QLabel("颜色归一化（仅影响显示）"))
        map_row.addWidget(self.map_norm_combo)
        self.map_wl_start, self.map_wl_end = self._spin(), self._spin()
        self.map_time_start, self.map_time_end = self._spin(), self._spin()
        self.map_axis_combo = AxisCombo()
        self.map_axis_combo.addItems(("linear", "log10", "piecewise"))
        self.map_axis_split = self._spin()
        self.map_quality_combo = QComboBox()
        self.map_quality_combo.addItems(("原始像素", "平滑"))
        self.map_quality_combo.setCurrentIndex(1)
        display_row = QHBoxLayout()
        display_row.addWidget(QLabel("波长范围"))
        display_row.addWidget(self.map_wl_start)
        display_row.addWidget(self.map_wl_end)
        display_row.addWidget(QLabel("时间范围"))
        display_row.addWidget(self.map_time_start)
        display_row.addWidget(self.map_time_end)
        display_row.addWidget(QLabel("时间轴"))
        display_row.addWidget(self.map_axis_combo)
        display_row.addWidget(self.map_axis_split)
        display_row.addWidget(QLabel("质量"))
        display_row.addWidget(self.map_quality_combo)
        map_layout.addLayout(display_row)
        for widget in (self.map_wl_start, self.map_wl_end, self.map_time_start,
                       self.map_time_end, self.map_axis_split):
            widget.valueChanged.connect(self._heatmap_display_changed)
        self.map_axis_combo.currentTextChanged.connect(self._heatmap_display_changed)
        self.map_quality_combo.currentTextChanged.connect(self._heatmap_display_changed)
        map_row.addStretch(1)
        map_layout.addLayout(map_row)
        self.heatmap_export_bar = ExportBar(self.heatmap.export_targets())
        map_layout.addWidget(self.heatmap_export_bar)
        map_layout.addWidget(self.heatmap)
        self.tabs.addTab(map_page, "热图与提取")
        self.tabs.addTab(fit_page, "拟合与残差")
        self.math_view = MathView()
        self.tabs.addTab(self.math_view, "数学分析")
        self.spectrum_view = SpectrumView()
        self.spectrum_view.edited.connect(
            lambda items: self.undo_stack.push(EditExtractions(self, items)))
        self.spectrum_view.failed.connect(
            lambda text: QMessageBox.warning(self, "提取范围无效", text))
        self.spectrum_view.displayChanged.connect(self._spectrum_display_changed)
        self.tabs.addTab(self.spectrum_view, "光谱提取")
        self.kinetics_view = KineticsView()
        self.kinetics_view.added.connect(lambda curve: self.undo_stack.push(AddCurve(self, curve)))
        self.kinetics_view.edited.connect(lambda curve: self.undo_stack.push(EditCurve(self, curve)))
        self.kinetics_view.removed.connect(
            lambda curve_id: self.undo_stack.push(RemoveCurve(self, curve_id)))
        self.kinetics_view.failed.connect(
            lambda text: QMessageBox.warning(self, "提取范围无效", text))
        self.kinetics_view.displayChanged.connect(self._kinetics_display_changed)
        self.tabs.addTab(self.kinetics_view, "动力学提取")
        self.compare_view = CompareView()
        self.compare_view.changed.connect(self._compare_changed)
        self.tabs.addTab(self.compare_view, "多文件对比")
        export_page = QWidget()
        export_layout = QVBoxLayout(export_page)
        export_layout.addWidget(QLabel("图表图片与数据请使用各页面导出条；工程与记录导出如下。"))
        export_layout.addWidget(QPushButton("导出 JSON 摘要…", clicked=self.export_json))
        export_layout.addWidget(QPushButton("导出 CSV…", clicked=self.export_csv))
        self.export_dataset_button = QPushButton("导出数据集…", clicked=self.export_dataset_files)
        export_layout.addWidget(self.export_dataset_button)
        export_layout.addStretch(1)
        self.tabs.addTab(export_page, "导出")
        self.setCentralWidget(self.tabs)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["对象"])
        self.tree.itemSelectionChanged.connect(self._selection_changed)
        left = QDockWidget("工程")
        left.setMinimumWidth(200)
        left.setMaximumWidth(280)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        self.data_card = QGroupBox("初始数据状态")
        self.data_card.setCheckable(True)
        self.data_card.setChecked(False)
        card_layout = QVBoxLayout(self.data_card)
        self.data_state = QLabel("尚未导入数据。可从文件菜单导入矩阵、Spe 或 Kin。")
        self.data_state.setWordWrap(True)
        card_layout.addWidget(self.data_state)
        metadata_form = QFormLayout()
        self.display_name = QLineEdit()
        self.group_name = QLineEdit()
        self.input_state = QComboBox()
        self.input_state.addItems(("未说明", "原始数据", "已校准", "部分校准"))
        self.signal_definition = QComboBox()
        self.signal_definition.addItems(("未说明", "ΔA (OD)", "ΔA (mOD)", "ΔT/T", "ΔT/T (%)", "其他"))
        self.prior_processing = QLineEdit()
        metadata_form.addRow("显示名称", self.display_name)
        metadata_form.addRow("分组", self.group_name)
        metadata_form.addRow("导入数据处理状态", self.input_state)
        metadata_form.addRow("信号定义与单位", self.signal_definition)
        metadata_form.addRow("校准与符号说明", self.prior_processing)
        prior_label = metadata_form.labelForField(self.prior_processing)
        prior_label.setProperty("singleLine", True)
        prior_label.setToolTip("已有校准与符号约定说明")
        card_layout.addLayout(metadata_form)
        left_layout.addWidget(self.data_card)
        left_layout.addWidget(self.tree)
        left.setWidget(left_widget)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left)

        self.point_radio = QRadioButton("单点")
        self.range_radio = QRadioButton("区间平均")
        self.range_radio.setChecked(True)
        self.start_spin = self._spin()
        self.end_spin = self._spin()
        self.name_edit = QLineEdit()
        self.add_curve_button = QPushButton("加入曲线列表")
        self.add_curve_button.clicked.connect(self.add_curve)
        self.remove_curve_button = QPushButton("删除选中曲线")
        self.remove_curve_button.clicked.connect(self.remove_curve)
        curve_box = QGroupBox("曲线（曲线级）")
        curve_form = QFormLayout(curve_box)
        mode_row = QHBoxLayout()
        mode_row.addWidget(self.point_radio)
        mode_row.addWidget(self.range_radio)
        curve_form.addRow(mode_row)
        curve_form.addRow("起点", self.start_spin)
        curve_form.addRow("终点", self.end_spin)
        curve_form.addRow("名称", self.name_edit)
        curve_form.addRow(self.add_curve_button)
        curve_form.addRow(self.remove_curve_button)

        recipe_box = QGroupBox("数据预处理（数据集级）")
        recipe_layout = QVBoxLayout(recipe_box)
        self.recipe_panel = RecipePanel()
        self.recipe_panel.edited.connect(
            lambda candidate: self.undo_stack.push(EditRecipe(self, candidate)))
        self.recipe_panel.failed.connect(
            lambda text: QMessageBox.warning(self, "配方无法应用", text))
        recipe_layout.addWidget(self.recipe_panel)

        self.model_combo = ModelChoices(CURVE_MODELS)
        self.model_combo.changed.connect(self._fit_input_changed)
        self.engine_combo = QComboBox()
        self.engine_combo.addItems(ENGINES)
        self.engine_combo.currentIndexChanged.connect(self._mode_changed)
        self.mode_combo = QComboBox()
        for label, mode in MODE_ITEMS:
            self.mode_combo.addItem(label, mode)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.mode_hint = QLabel("")
        self.mode_hint.setWordWrap(True)
        self.components_spin = QSpinBox()
        self.components_spin.setRange(1, 4)
        self.wl_start = self._spin()
        self.wl_end = self._spin()
        self.global_search_check = QCheckBox("差分进化全局搜索（仅完整二维矩阵）")
        self.global_search_check.toggled.connect(self._fit_input_changed)
        self.curve_list = QListWidget()
        self.curve_list.itemChanged.connect(self._curve_selection_changed)
        self.select_all_button = QPushButton("全选")
        self.select_all_button.clicked.connect(lambda: self._set_all_curves(True))
        self.clear_button = QPushButton("清空")
        self.clear_button.clicked.connect(lambda: self._set_all_curves(False))
        self.window_start = self._spin()
        self.window_end = self._spin()
        self.time_zero_spin = self._spin()
        self.irf_spin = self._spin()
        self.window_start.valueChanged.connect(self._window_changed)
        self.window_end.valueChanged.connect(self._window_changed)
        self.time_zero_spin.valueChanged.connect(self._fit_input_changed)
        self.irf_spin.valueChanged.connect(self._fit_input_changed)
        self.components_spin.valueChanged.connect(self._fit_input_changed)
        self.wl_start.valueChanged.connect(self._fit_input_changed)
        self.wl_end.valueChanged.connect(self._fit_input_changed)
        self.mixed_exp = self._int_spin(0, 4, 1)
        self.mixed_stretch = self._int_spin(0, 1, 0)
        self.mixed_rise = self._int_spin(0, 1, 0)
        self.mixed_osc = self._int_spin(0, 3, 0)
        self.mixed_offset = QCheckBox("含常数背景项")
        self.mixed_offset.setChecked(True)
        self.family_additive = QCheckBox("线性叠加")
        self.family_additive.setChecked(True)
        self.family_modulation = QCheckBox("振荡调制")
        self.modulated_checks = [QCheckBox(f"指数 {index}") for index in range(1, 5)]
        self.independent_osc = QCheckBox("同时保留独立阻尼振荡项")
        self.period_min = self._fine_spin()
        self.period_max = self._fine_spin()
        self.starts_spin = self._int_spin(1, 20, 4)
        self.period_spins = [self._fine_spin() for _ in range(3)]
        for spin in (self.mixed_exp, self.mixed_stretch, self.mixed_rise, self.mixed_osc,
                     self.period_min, self.period_max, self.starts_spin, *self.period_spins):
            spin.valueChanged.connect(self._mixed_changed)
        for box in (self.mixed_offset, self.family_additive, self.family_modulation,
                    self.independent_osc, *self.modulated_checks):
            box.toggled.connect(self._mixed_changed)
        self.suggestion_label = QLabel("推荐初值：—")
        self.suggestion_label.setWordWrap(True)
        self.compare_button = QPushButton("比较 1–3 指数")
        self.compare_button.clicked.connect(self.compare_exponential_models)
        self.ranking_table = QTableWidget(0, 5)
        self.ranking_table.setHorizontalHeaderLabels(["模型", "AICc", "R²", "RMSE", "状态"])
        self.run_button = QPushButton("运行拟合")
        self.run_button.clicked.connect(self.run_fit)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.cancel_fit)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.staleness = QLabel("—")
        self.window_start_label = QLabel("拟合时间起点")
        self.window_end_label = QLabel("拟合时间终点")
        self.time_zero_label = QLabel("时间零点")
        self.irf_label = QLabel("高斯 IRF FWHM")
        fit_box = QGroupBox("拟合")
        fit_form = QFormLayout(fit_box)
        fit_form.addRow("拟合对象", self.mode_combo)
        fit_form.addRow(self.mode_hint)
        fit_form.addRow("模型体系", self.engine_combo)
        fit_form.addRow("模型", self.model_combo)
        fit_form.addRow("拟合曲线", self.curve_list)
        curve_buttons = QHBoxLayout()
        curve_buttons.addWidget(self.select_all_button)
        curve_buttons.addWidget(self.clear_button)
        fit_form.addRow(curve_buttons)
        fit_form.addRow("指数项数", self.components_spin)
        wl_row = QHBoxLayout()
        wl_row.addWidget(self.wl_start)
        wl_row.addWidget(self.wl_end)
        fit_form.addRow("波长范围（nm）", wl_row)
        fit_form.addRow(self.global_search_check)
        fit_form.addRow(self.window_start_label, self.window_start)
        fit_form.addRow(self.window_end_label, self.window_end)
        fit_form.addRow(self.time_zero_label, self.time_zero_spin)
        fit_form.addRow(self.irf_label, self.irf_spin)
        fit_form.addRow(self.suggestion_label)
        mixed_box = QGroupBox("数学组合模型")
        mixed_form = QFormLayout(mixed_box)
        mixed_form.addRow("指数衰减项数", self.mixed_exp)
        mixed_form.addRow("拉伸指数项数", self.mixed_stretch)
        mixed_form.addRow("上升–衰减项数", self.mixed_rise)
        mixed_form.addRow("阻尼振荡项数", self.mixed_osc)
        mixed_form.addRow(self.mixed_offset)
        family_row = QHBoxLayout()
        family_row.addWidget(self.family_additive)
        family_row.addWidget(self.family_modulation)
        mixed_form.addRow("组合方式", family_row)
        modulated_row = QHBoxLayout()
        for box in self.modulated_checks:
            modulated_row.addWidget(box)
        mixed_form.addRow("被调制的指数", modulated_row)
        mixed_form.addRow(self.independent_osc)
        mixed_form.addRow("振荡周期下界", self.period_min)
        mixed_form.addRow("振荡周期上界", self.period_max)
        for index, spin in enumerate(self.period_spins, 1):
            mixed_form.addRow(f"振荡 {index} 初始周期", spin)
        mixed_form.addRow("多起点次数", self.starts_spin)
        self.mixed_box = mixed_box
        fit_form.addRow(mixed_box)
        button_row = QHBoxLayout()
        button_row.addWidget(self.run_button)
        button_row.addWidget(self.cancel_button)
        button_row.addWidget(self.compare_button)
        fit_form.addRow(button_row)
        fit_form.addRow(self.progress)
        fit_form.addRow("输入状态", self.staleness)
        fit_form.addRow(self.ranking_table)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        curve_box.setParent(panel)
        curve_box.hide()
        self.parameter_tabs = QTabWidget()
        self.analysis_parameters = CurrentPageStack()
        self.parameter_tabs.addTab(self._scroll(self.analysis_parameters), "分析")
        self.parameter_tabs.addTab(self._scroll(recipe_box), "预处理")
        panel_layout.addWidget(self.parameter_tabs)
        right = QDockWidget("当前任务参数")
        right.setMinimumWidth(350)
        right.setMaximumWidth(350)
        right.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right)

        file_menu = self.menuBar().addMenu("File")
        self.new_action = self._act("新建工程", self.new_project, "Ctrl+N")
        self.open_action = self._act("打开工程…", self.open_project, "Ctrl+O")
        self.import_action = self._act("导入数据…", self.import_data)
        self.delete_action = self._act("删除当前数据…", self.delete_dataset)
        self.save_action = self._act("保存工程", self.save_project, "Ctrl+S")
        self.save_as_action = self._act("另存为…", self.save_project_as)
        self.export_json_action = self._act("导出 JSON 摘要…", self.export_json)
        self.export_csv_action = self._act("导出 CSV…", self.export_csv)
        self.export_dataset_action = self._act("导出数据集（矩阵 CSV + 参数 JSON）…",
                                               self.export_dataset_files)
        for action in (self.new_action, self.open_action, self.import_action,
                       self.delete_action, self.save_action,
                       self.save_as_action, self.export_json_action, self.export_csv_action,
                       self.export_dataset_action):
            file_menu.addAction(action)
        edit_menu = self.menuBar().addMenu("Edit")
        self.undo_action = self.undo_stack.createUndoAction(self, "撤销")
        self.undo_action.setShortcut("Ctrl+Z")
        self.redo_action = self.undo_stack.createRedoAction(self, "重做")
        self.redo_action.setShortcut("Ctrl+Shift+Z")
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        analysis_menu = self.menuBar().addMenu("Analysis")
        analysis_menu.addAction(self._act("运行拟合", self.run_fit, "Ctrl+R"))
        analysis_menu.addAction(self._act("取消拟合", self.cancel_fit))
        self.appearance_panel = AppearancePanel()
        self.appearance_panel.setWindowTitle("图表外观与色板")
        self.appearance_panel.resize(360, 620)
        self.appearance_panel.changed.connect(self._appearance_changed)
        self.display_name.editingFinished.connect(self._metadata_changed)
        self.group_name.editingFinished.connect(self._metadata_changed)
        self.input_state.currentTextChanged.connect(self._metadata_changed)
        self.signal_definition.currentTextChanged.connect(self._metadata_changed)
        self.prior_processing.editingFinished.connect(self._metadata_changed)
        view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self._act("刷新当前数据", self.refresh_current, "F5"))
        view_menu.addAction(self._act("图表外观与色板…", self.show_appearance))
        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction(self._act("项目设置", lambda: self._help("项目设置", "设置随工程保存在视图状态中；显示归一化、范围、轴模式与外观不进入拟合输入签名。")))
        help_menu.addAction(self._act("数据管理", lambda: self._help("数据管理", "矩阵、Spe、Kin 可同时导入。Kin 每一列自动建立曲线；删除当前数据会同时删除其曲线、提取定义与拟合记录。")))
        help_menu.addAction(self._act("使用指南", lambda: self._help("使用指南", "导入并确认时间单位后，在热图取点或使用纯曲线页；曲线进入拟合列表后运行拟合。所有图表可导出 PNG/SVG 与 CSV/TXT。")))
        help_menu.addAction(self._act("关于", lambda: self._help("关于", "TAAS(TA-Analysis-System) 0.1.0。PySide6 / pyqtgraph；旧 Streamlit 平台冻结，仅作数值与行为参照。")))
        help_menu.addAction(self._act("SVD 指南…", self.open_svd_guide))

        toolbar = self.addToolBar("主工具栏")
        for action in (self.new_action, self.open_action, self.import_action,
                       self.save_action, self.undo_action, self.redo_action):
            toolbar.addAction(action)
        toolbar.addAction(self._act("刷新", self.refresh_current, "F5"))

        self.cursor_label = QLabel("光标：—")
        self.unit_label = QLabel("单位：—")
        self.state_label = QLabel("就绪")
        self.save_label = QLabel("未保存")
        for widget in (self.cursor_label, self.unit_label, self.state_label, self.save_label):
            self.statusBar().addPermanentWidget(widget)
        for bar in (self.heatmap_export_bar, self.fit_export_bar, self.spectrum_view.export_bar,
                    self.kinetics_view.export_bar, self.compare_view.export_bar,
                    self.math_view.export_bar, self.point_filter.export_bar):
            bar.failed.connect(lambda text: self.state_label.setText(f"导出失败：{text}"))
        for plot in (self.fit_plot, self.residual_plot, self.das_plot, self.component_plot,
                     self.spectrum_view.plot, self.spectrum_view.preview_plot,
                     self.kinetics_view.plot, self.kinetics_view.preview_time_plot,
                     self.kinetics_view.preview_wavelength_plot, self.compare_view.plot):
            install_curve_focus(plot)
        self.appearance_panel.set_state(self.project.view.appearance)
        self._apply_appearance(self.project.view.appearance)
        self._arrange_workspace(map_page, fit_page, fit_box)
        self._setup_curve_interactions()
        self._mode_changed()

    def _setup_curve_interactions(self) -> None:
        from ..services.heatmap import forward_axis

        def kinetics_bounds():
            view = self.kinetics_view
            lower, upper = sorted((view.range_start.value(), view.range_end.value()))
            mode = view.axis_combo.currentText()
            if mode == "log10" and lower <= 0:
                data = view.processed
                axis = (data.time if hasattr(data, "time") else
                        getattr(view.dataset.data, "axis", np.array([])) if view.dataset is not None else np.array([]))
                positive = axis[np.isfinite(axis) & (axis > 0) & (axis <= upper)]
                if not len(positive):
                    return None
                lower = float(positive.min())
            if lower >= upper:
                return None
            return forward_axis(np.array([lower, upper]), mode, view.axis_split.value())

        spectrum = lambda: (self.spectrum_view.range_start.value(), self.spectrum_view.range_end.value())
        kinetics = lambda: (self.kinetics_view.range_start.value(), self.kinetics_view.range_end.value())
        fit = lambda: self._display_bounds() if self.record is not None else None
        wl = lambda: (self.map_wl_start.value(), self.map_wl_end.value())
        time = lambda: (self.map_time_start.value(), self.map_time_end.value())
        definitions = [
            (self.fit_plot, fit), (self.residual_plot, fit), (self.component_plot, fit),
            (self.das_plot, None), (self.spectrum_view.plot, spectrum),
            (self.spectrum_view.preview_plot, spectrum),
            (self.kinetics_view.plot, kinetics_bounds),
            (self.kinetics_view.preview_time_plot, wl),
            (self.kinetics_view.preview_wavelength_plot, kinetics),
            (self.compare_view.plot, lambda: (self.compare_view.time_start.value(),
                                             self.compare_view.time_end.value())
             if self.compare_view.kind_combo.currentText() == "动力学" else None),
            (self.point_filter.plot, lambda: (self.window_start.value(), self.window_end.value())),
            (self.heatmap.spectrum, wl), (self.heatmap.kinetics, time),
            (self.math_view.singular_plot, None),
            (self.math_view.mode_wavelength, lambda: (self.math_view.wavelength_start.value(),
                                                     self.math_view.wavelength_end.value())),
            (self.math_view.mode_time, lambda: (self.math_view.time_start.value(),
                                               self.math_view.time_end.value())),
            (self.math_view.fourier_plot, None), (self.math_view.phase_plot, None),
        ]
        self._curve_interactions = [CurveInteraction(plot, bounds) for plot, bounds in definitions]
        for plot, _bounds in definitions:
            item = getattr(plot, "plotItem", plot)
            if not hasattr(item, "_curve_focus_restore") and plot is not self.point_filter.plot:
                install_curve_focus(plot)
        for signal in (self.spectrum_view.displayChanged, self.kinetics_view.displayChanged,
                       self.compare_view.changed, self.heatmap.cursorChanged,
                       self.math_view.run_button.clicked, self.window_start.valueChanged,
                       self.window_end.valueChanged, self.component_row.valueChanged):
            signal.connect(self._reset_curve_views)
        self._reset_curve_views()

    def _reset_curve_views(self, *_args) -> None:
        for interaction in getattr(self, "_curve_interactions", ()):
            interaction.reset()

    @staticmethod
    def _spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(-1e9, 1e9)
        spin.setDecimals(3)
        return spin

    @staticmethod
    def _fine_spin() -> QDoubleSpinBox:
        """周期类设置要能落到 1e-9；显示精度不够会把小单位（ns、μs）的值抹平。"""
        spin = QDoubleSpinBox()
        spin.setRange(1e-9, 1e9)
        spin.setDecimals(9)
        return spin

    @staticmethod
    def _int_spin(minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        return spin

    _scroll = staticmethod(scroll)
    _arrange_workspace = arrange_workspace

    # ---------- 状态 ----------

    def mark_dirty(self) -> None:
        self.dirty = True
        self.refresh()

    def _update_tree_fonts(self):
        self.tree.setFont(token_font())

    def refresh(self) -> None:
        if hasattr(self, "project_tree"):
            self.project_tree.rebuild()
        name = self.path.name if self.path else "未命名"
        self.setWindowTitle(f"TAAS(TA-Analysis-System) — {name}{' *' if self.dirty else ''}")
        self.save_label.setText("未保存" if self.dirty else "已保存")
        if self.dataset is None:
            self.data_state.setText("尚未导入数据。可从文件菜单导入矩阵、Spe 或 Kin。")
        else:
            shape = (f"{len(self.dataset.data.wavelength)} × {len(self.dataset.data.time)}"
                     if self.dataset.family == "matrix"
                     else f"{len(self.dataset.data.axis)} × {self.dataset.data.values.shape[1]}")
            provenance = self.dataset.provenance
            self.data_state.setText(
                f"当前：{self.dataset.source_filename}\n分组：{provenance.get('group') or '未分组'}\n"
                f"类型：{self.dataset.family}｜形状：{shape}\n"
                f"时间单位：{self.dataset.time_unit or '不适用'}｜信号：{self.dataset.signal_unit}\n"
                f"状态：{_UNIT_SOURCES.get(self.dataset.unit_source, self.dataset.unit_source or '未确认')}"
                f"｜处理：{provenance.get('input_state', '未说明')}\n"
                f"校准与符号：{provenance.get('prior_processing') or '未说明'}")
        self._load_metadata()
        self._sync_panels()
        self._refresh_record_table()
        self._update_staleness()

    def _sync_panels(self) -> None:
        """曲线级筛选面板与数据集级提取面板都按当前数据集与处理矩阵重画。"""
        self._sync_curve_list()
        if self.dataset is not None and self.dataset.family == "matrix":
            self.point_filter.update(self.dataset, self.processed, self._dataset_curves(),
                                     (self.window_start.value(), self.window_end.value()))
        else:
            self.point_filter.update(None, None, [], (0.0, 0.0))
        self.spectrum_view.update(self.dataset, self.processed, self._dataset_extractions())
        self.kinetics_view.update(self.dataset, self.processed, self._dataset_curves())
        view = self.project.view
        if self.dataset is not None and self.dataset.family == "spectrum":
            settings = view.trace_settings.get("spectrum", {})
            self.spectrum_view.set_options(
                columns=settings.get("columns", 4),
                bounds=settings.get("range"),
                preview=view.preview_options.get(f"spectrum:{self.dataset.dataset_id}"))
            self.spectrum_view.set_display(settings.get("norm", "原始值"), None)
        elif self.dataset is not None:
            self.spectrum_view.set_display(view.spectrum_norm, view.spectrum_reference)
            self.spectrum_view.set_options(
                bounds=view.display_ranges.get(f"spectrum:{self.dataset.dataset_id}"),
                preview=view.preview_options.get(f"spectrum:{self.dataset.dataset_id}"))
        if self.dataset is not None and self.dataset.family == "kinetics":
            settings = view.trace_settings.get("kinetics", {})
            self.kinetics_view.set_options(columns=settings.get("columns", 4),
                                           bounds=settings.get("range"),
                                           axis_mode=view.heatmap_axis_mode,
                                           axis_split=view.heatmap_axis_split,
                                           preview=view.preview_options.get(f"kinetics:{self.dataset.dataset_id}"))
            self.kinetics_view.set_display(settings.get("norm", "原始值"), None)
        elif self.dataset is not None:
            self.kinetics_view.set_display(view.kinetics_norm, view.kinetics_at)
            self.kinetics_view.set_options(
                bounds=view.display_ranges.get(f"kinetics:{self.dataset.dataset_id}"),
                axis_mode=view.heatmap_axis_mode, axis_split=view.heatmap_axis_split,
                preview=view.preview_options.get(f"kinetics:{self.dataset.dataset_id}"))
        self.compare_view.update(self._compare_candidates(), self.project.view,
                                 self._compare_unit())
        self._update_suggestion()
        # 面板重载可能重算对比时间范围（如换了对比单位），同步回视图而不标脏
        for key, value in self.compare_view.state().items():
            if getattr(self.project.view, key) != value:
                setattr(self.project.view, key, value)
        self._apply_appearance(self.project.view.appearance)
        if hasattr(self, "_update_task_controls"):
            self._update_task_controls()

    def _load_metadata(self) -> None:
        provenance = self.dataset.provenance if self.dataset is not None else {}
        unit = (provenance.get("signal_definition") or
                (self.dataset.signal_unit if self.dataset is not None and
                 self.dataset.signal_unit != "信号" else "未说明"))
        values = (provenance.get("display_name", ""), provenance.get("group", ""),
                  provenance.get("input_state", "未说明"), unit,
                  provenance.get("prior_processing", ""))
        for widget, value in zip((self.display_name, self.group_name, self.input_state,
                                  self.signal_definition, self.prior_processing), values):
            widget.blockSignals(True)
            if isinstance(widget, QComboBox):
                widget.setCurrentText(value if value in [widget.itemText(i)
                                     for i in range(widget.count())] else "未说明")
            else:
                widget.setText(value)
            widget.blockSignals(False)

    def _metadata_changed(self, *_args) -> None:
        if self.dataset is None or self._loading_display:
            return
        self.dataset.provenance.update({
            "display_name": self.display_name.text().strip(),
            "group": self.group_name.text().strip(),
            "input_state": self.input_state.currentText(),
            "signal_definition": self.signal_definition.currentText(),
            "prior_processing": self.prior_processing.text().strip(),
        })
        definition = self.signal_definition.currentText()
        self.dataset.signal_unit = "信号" if definition in ("未说明", "其他") else definition
        self._update_staleness()
        self.mark_dirty()

    def select_dataset(self, dataset) -> None:
        self._loading_display = True
        self.dataset = dataset
        if hasattr(self, "inspector_object"):
            self.inspector_object.setText(
                f"{dataset.provenance.get('display_name') or dataset.source_filename}\n{dataset.family}"
                if dataset is not None else "")
        self.record = None
        self._last_failures = []
        self._token += 1
        self._clear_fit_view()
        matrix = dataset is not None and dataset.family == "matrix"
        self.recipe_panel.setEnabled(matrix)
        if matrix:
            self.recipe_panel.set_dataset(dataset)
        self._load_display_state()
        if not matrix and self._mode() == "完整二维矩阵":
            self.mode_combo.setCurrentIndex(0)
        if dataset is None:
            self.processed = None
            self._update_fit_labels()
            self._sync_panels()
            self._refresh_record_table()
            self._update_tab_visibility()
            self._loading_display = False
            return
        self._reload_processed()
        axis = self.processed.time if matrix else self.processed.axis
        self.window_start.setValue(float(axis.min()))
        self.window_end.setValue(float(axis.max()))
        if matrix:
            self.wl_start.setValue(float(self.processed.wavelength.min()))
            self.wl_end.setValue(float(self.processed.wavelength.max()))
            self.start_spin.setValue(float(self.processed.wavelength.min()))
            self.end_spin.setValue(float(self.processed.wavelength.max()))
        else:
            self.wl_start.setValue(0.0)
            self.wl_end.setValue(0.0)
            self.start_spin.setValue(1.0)
            self.end_spin.setValue(1.0)
        span = max(float(axis.max() - axis.min()), 1e-8)
        self.period_min.setValue(max(span / 100, 1e-8))
        self.period_max.setValue(span)
        for index, spin in enumerate(self.period_spins):
            spin.setValue(span / (5 + index * 3))
        self.unit_label.setText(f"单位：{dataset.time_unit or '不适用'} / {dataset.signal_unit}")
        self._update_fit_labels()
        self._update_tab_visibility()
        self._sync_panels()
        self._refresh_record_table()
        self._update_staleness()
        self._loading_display = False

    def _update_tab_visibility(self) -> None:
        family = self.dataset.family if self.dataset is not None else None
        visible = (family == "matrix", family in ("matrix", "kinetics"), family == "matrix",
                   family in ("matrix", "spectrum"), family in ("matrix", "kinetics"),
                   True, True)
        for index, show in enumerate(visible):
            self.tabs.setTabVisible(self.tabs.indexOf(self.module_pages[index]), show)
        global_index = self.mode_combo.findData("完整二维矩阵")
        if global_index >= 0:
            self.mode_combo.model().item(global_index).setEnabled(family == "matrix")
        for widget in (self.wl_start, self.wl_end, self.global_search_check,
                       self.start_spin, self.end_spin, self.point_radio, self.range_radio,
                       self.add_curve_button, self.remove_curve_button):
            widget.setEnabled(family == "matrix")
        self.export_dataset_action.setEnabled(family == "matrix")
        self.export_dataset_button.setEnabled(family == "matrix")

    def _reload_processed(self) -> None:
        """矩阵按配方重算；纯曲线直接使用导入数组，所有显示操作不改原始输入。"""
        if self.dataset.family == "matrix":
            self.processed = apply_recipe(self.dataset)
            self.heatmap.source_name = self.dataset.source_filename
            state = self.project.view.display_ranges.get(f"heatmap:{self.dataset.dataset_id}", {})
            self.heatmap.set_data(
                self.processed, time_unit=self.dataset.time_unit or "",
                color_norm=self.project.view.map_norm,
                wavelength_range=state.get("wavelength_range"),
                time_range=state.get("time_range"),
                axis_mode=state.get("axis_mode", self.project.view.heatmap_axis_mode),
                axis_split=state.get("axis_split", self.project.view.heatmap_axis_split),
                quality=state.get("quality", self.project.view.heatmap_quality),
                palette=self.project.view.appearance.get("heatmap_palette", DEFAULT_HEATMAP_PALETTE))
            self.math_view.set_dataset(self.dataset, self.processed.wavelength, self.processed.time)
        else:
            self.processed = self.dataset.data
            self.heatmap.clear_data()

    def recipe_changed(self, dataset) -> None:
        """撤销栈应用了一次配方编辑：数据集级输入变了，处理矩阵、过期标记与面板一起更新。"""
        if self.dataset is not None and self.dataset.dataset_id == dataset.dataset_id:
            self._reload_processed()
        self.recipe_panel.refresh()
        self._clear_ranking()
        self._update_suggestion()
        self.state_label.setText("配方已更新：整个数据集按新配方重算，旧拟合标记为基于旧输入。")
        self.mark_dirty()

    def exclusions_changed(self, curve) -> None:
        """撤销栈应用了一次排除点修改：曲线级输入变了，筛选面板与过期标记一起更新。"""
        self.point_filter.refresh()
        self._clear_ranking()
        self._update_suggestion()
        self._update_staleness()
        self.mark_dirty()

    def curve_changed(self, curve) -> None:
        """撤销栈应用了一次曲线定义修改：曲线列表、提取表与点筛选共用同一份定义。"""
        self._clear_ranking()
        self._update_suggestion()
        self.mark_dirty()

    def _dataset_extractions(self) -> list:
        if self.dataset is None:
            return []
        return [item for item in self.project.extractions.values()
                if item.dataset_id == self.dataset.dataset_id]

    def extractions_changed(self, dataset_id: str) -> None:
        """撤销栈应用了一次提取定义修改：只有当前数据集的表与图跟着重画。"""
        self.mark_dirty()

    def _spectrum_display_changed(self) -> None:
        if self._loading_display:
            return
        view = self.project.view
        norm = self.spectrum_view.norm_combo.currentText()
        bounds = [self.spectrum_view.range_start.value(), self.spectrum_view.range_end.value()]
        if self.dataset is not None and self.dataset.family == "spectrum":
            view.trace_norm = norm
            view.trace_range = bounds
            view.display_columns = self.spectrum_view.columns_spin.value()
            view.trace_settings["spectrum"] = {"norm": norm, "range": bounds,
                                                "columns": view.display_columns}
        else:
            view.spectrum_norm = norm
            view.spectrum_reference = (self.spectrum_view.reference_spin.value()
                                       if norm == "指定波长" else None)
            if self.dataset is not None:
                view.display_ranges[f"spectrum:{self.dataset.dataset_id}"] = bounds
                view.preview_options[f"spectrum:{self.dataset.dataset_id}"] = self.spectrum_view.preview_spin.value()
        self._display_dirty()
        self._apply_appearance(self.project.view.appearance)

    def _kinetics_display_changed(self) -> None:
        if self._loading_display:
            return
        view = self.project.view
        norm = self.kinetics_view.norm_combo.currentText()
        bounds = [self.kinetics_view.range_start.value(), self.kinetics_view.range_end.value()]
        if self.dataset is not None and self.dataset.family == "kinetics":
            view.trace_norm = norm
            view.trace_range = bounds
            view.display_columns = self.kinetics_view.columns_spin.value()
            view.trace_settings["kinetics"] = {"norm": norm, "range": bounds,
                                                "columns": view.display_columns}
        else:
            view.kinetics_norm = norm
            view.kinetics_at = (self.kinetics_view.position_spin.value()
                                if norm == "指定位置" else None)
            if self.dataset is not None:
                view.display_ranges[f"kinetics:{self.dataset.dataset_id}"] = bounds
                view.preview_options[f"kinetics:{self.dataset.dataset_id}"] = {
                    "wavelength": self.kinetics_view.preview_wavelength.value(),
                    "time": self.kinetics_view.preview_time.value(),
                }
        self._display_dirty()
        if not self._loading_display:
            self._apply_appearance(self.project.view.appearance)

    def _heatmap_display_changed(self, *_args) -> None:
        if self.dataset is None or self.dataset.family != "matrix":
            return
        view = self.project.view
        state = {
            "wavelength_range": [self.map_wl_start.value(), self.map_wl_end.value()],
            "time_range": [self.map_time_start.value(), self.map_time_end.value()],
            "axis_mode": self.map_axis_combo.currentText(),
            "axis_split": self.map_axis_split.value(),
            "quality": self.map_quality_combo.currentText(),
        }
        view.display_ranges[f"heatmap:{self.dataset.dataset_id}"] = state
        self.heatmap.set_display(**state)
        self._display_dirty()

    def _display_dirty(self) -> None:
        if not self._loading_display:
            self.dirty = True
            self.save_label.setText("未保存")
            self.setWindowTitle(f"TAAS(TA-Analysis-System) — {self.path.name if self.path else '未命名'} *")

    def _map_norm_changed(self, mode: str) -> None:
        self.project.view.map_norm = mode
        self.heatmap.set_color_norm(mode)
        self._display_dirty()
        self._apply_appearance(self.project.view.appearance)

    def _compare_candidates(self) -> list:
        """对比用原始矩阵：只收已确认时间单位的矩阵数据集，顺序即工程里的顺序。"""
        return [(dataset.dataset_id, dataset.source_filename, dataset.data, dataset.time_unit)
                for dataset in self.project.datasets.values()
                if dataset.family == "matrix" and dataset.unit_confirmed]

    def _compare_unit(self) -> str:
        """对比单位取当前数据集的时间单位；没有当前数据集时取第一个候选的单位。"""
        if self.dataset is not None and self.dataset.time_unit:
            return self.dataset.time_unit
        candidates = self._compare_candidates()
        return candidates[0][3] if candidates else "ps"

    def _compare_changed(self) -> None:
        """多文件对比是视图状态：不进撤销栈、不影响拟合输入，但随工程保存。"""
        state = self.compare_view.state()
        for key, value in state.items():
            setattr(self.project.view, key, value)
        self.mark_dirty()
        self._apply_appearance(self.project.view.appearance)

    def _load_display_state(self) -> None:
        """显示归一化是视图状态：重开工程或切数据集时回到工程里记的值。"""
        view = self.project.view
        self.spectrum_view.set_display(view.spectrum_norm, view.spectrum_reference)
        self.kinetics_view.set_display(view.kinetics_norm, view.kinetics_at)
        self.map_norm_combo.setCurrentText(
            view.map_norm if view.map_norm in MAP_NORMS else "原始值")
        self.heatmap.set_color_norm(self.map_norm_combo.currentText())
        state = (view.display_ranges.get(f"heatmap:{self.dataset.dataset_id}", {})
                 if self.dataset is not None else {})
        for widget, value in ((self.map_axis_combo, state.get("axis_mode", view.heatmap_axis_mode)),
                              (self.map_quality_combo, state.get("quality", view.heatmap_quality))):
            widget.blockSignals(True)
            widget.setCurrentText(value)
            widget.blockSignals(False)
        self.map_axis_split.blockSignals(True)
        self.map_axis_split.setValue(float(state.get("axis_split", view.heatmap_axis_split)))
        self.map_axis_split.blockSignals(False)
        if self.dataset is not None and self.dataset.family == "matrix":
            wavelength = state.get("wavelength_range",
                                   [float(self.dataset.data.wavelength.min()),
                                    float(self.dataset.data.wavelength.max())])
            time = state.get("time_range", [float(self.dataset.data.time.min()),
                                            float(self.dataset.data.time.max())])
            for widget, value in zip((self.map_wl_start, self.map_wl_end,
                                      self.map_time_start, self.map_time_end),
                                     [*wavelength, *time]):
                widget.blockSignals(True)
                widget.setValue(float(value))
                widget.blockSignals(False)

    def _window_changed(self) -> None:
        self.point_filter.time_range = (self.window_start.value(), self.window_end.value())
        self.point_filter.refresh()
        self._fit_input_changed()

    def _fit_input_changed(self) -> None:
        """窗口、零点或 IRF 变了：模型比较结果作废，推荐初值与过期标记重算。"""
        self._clear_ranking()
        self._update_suggestion()
        self._update_staleness()

    def _mode(self) -> str:
        return self.mode_combo.currentData()

    def _engine(self) -> str:
        return self.engine_combo.currentText()

    def _mixed_configs(self) -> tuple[dict, ...]:
        """按旧平台 `fit_ui.py:1560` 的组装顺序给出配置；独立拟合可同时给两种组合方式。"""
        if self._engine() != "数学组合模型":
            return ()
        families = [key for key, box in (("additive", self.family_additive),
                                         ("modulation", self.family_modulation))
                    if box.isChecked()]
        if self._mode() != "独立动力学拟合":
            families = families[:1]  # 共享与二维只用一个组合方式
        modulated = [index for index, box in enumerate(self.modulated_checks, 1)
                     if box.isChecked() and index <= self.mixed_exp.value()]
        osc = self.mixed_osc.value()
        return tuple({
            "exp": self.mixed_exp.value(), "stretch": self.mixed_stretch.value(),
            "rise": self.mixed_rise.value(), "osc": osc,
            "offset": self.mixed_offset.isChecked(),
            "t0": self.time_zero_spin.value(), "irf": self.irf_spin.value(),
            "period_min": self.period_min.value(), "period_max": self.period_max.value(),
            "period_initial": [spin.value() for spin in self.period_spins[:osc]],
            "starts": self.starts_spin.value(),
            "composition": family,
            "modulated_exp": list(modulated) if family == "modulation" else [],
            "independent_osc": bool(self.independent_osc.isChecked()
                                    and family == "modulation"),
        } for family in families)

    def _mixed_changed(self, *_args) -> None:
        self._sync_mixed_widgets()
        self._fit_input_changed()

    def _sync_mixed_widgets(self) -> None:
        """只开放当前组合方式用得上的输入；被调制指数不能超过指数项数。"""
        modulation = self._engine() == "数学组合模型" and self.family_modulation.isChecked()
        for index, box in enumerate(self.modulated_checks, 1):
            box.setEnabled(modulation and index <= self.mixed_exp.value())
        self.independent_osc.setEnabled(modulation)
        for index, spin in enumerate(self.period_spins):
            spin.setEnabled(index < self.mixed_osc.value())

    def _mode_changed(self, *_args) -> None:
        """换拟合对象或模型体系：只开放用得上的输入，并写明数据范围与排除点规则。"""
        mode = self._mode()
        independent = mode == "独立动力学拟合"
        standard = self._engine() == "标准寿命模型"
        self.mode_hint.setText(MODE_HINTS[mode])
        self.model_combo.setEnabled(independent and standard)
        self.curve_list.setEnabled(mode != "完整二维矩阵")
        self.select_all_button.setEnabled(mode != "完整二维矩阵")
        self.clear_button.setEnabled(mode != "完整二维矩阵")
        self.components_spin.setEnabled(standard and not independent)
        self.wl_start.setEnabled(mode == "完整二维矩阵")
        self.wl_end.setEnabled(mode == "完整二维矩阵")
        self.global_search_check.setEnabled(standard and mode == "完整二维矩阵")
        self.compare_button.setEnabled(independent and standard)
        self.mixed_box.setEnabled(not standard)
        self.family_modulation.setEnabled(independent)
        if not independent and self.family_modulation.isChecked():
            self.family_modulation.setChecked(False)
        self._sync_mixed_widgets()
        if hasattr(self, "_fit_form"):
            self._fit_form.setRowVisible(self.model_combo, independent and standard)
            self._fit_form.setRowVisible(self.components_spin, standard and not independent)
            self._fit_form.setRowVisible(self.curve_list, mode != "完整二维矩阵")
            self._fit_form.setRowVisible(self.suggestion_label, independent)
            self._fit_form.setRowVisible(self.global_search_check,
                                         standard and mode == "完整二维矩阵")
            self._fit_form.setRowVisible(self._wavelength_row, mode == "完整二维矩阵")
            self.select_all_button.setVisible(mode != "完整二维矩阵")
            self.clear_button.setVisible(mode != "完整二维矩阵")
            self.compare_button.setVisible(independent and standard)
            self._fit_busy(self._poll.isActive() or self._runner.running())
        self._fit_input_changed()

    def _update_fit_labels(self) -> None:
        """窗口、零点与 IRF 的单位取当前数据集，不靠全局显示单位。"""
        unit = self.dataset.time_unit if self.dataset is not None else ""
        for label, text in ((self.window_start_label, "拟合时间起点"),
                            (self.window_end_label, "拟合时间终点"),
                            (self.time_zero_label, "时间零点"),
                            (self.irf_label, "高斯 IRF FWHM")):
            label.setText(f"{text}（{unit}）" if unit else text)

    def _fit_curve(self) -> Curve | None:
        """推荐初值与模型比较只针对一条曲线：优先树里选中的曲线，否则取第一条已勾选曲线。"""
        curves = self._selected_curves()
        items = self.tree.selectedItems()
        if items:
            selected = items[0].data(0, Qt.ItemDataRole.UserRole)
            if selected is not None:
                kind, object_id = selected
                for curve in curves:
                    if kind == "curve" and curve.curve_id == object_id:
                        return curve
        return curves[0] if curves else None

    def _sync_curve_list(self) -> None:
        """曲线勾选表按当前数据集重画；新曲线默认勾选，已知曲线保持原勾选状态。"""
        self.curve_list.blockSignals(True)
        self.curve_list.clear()
        for curve in self._dataset_curves():
            item = QListWidgetItem(curve.label or f"{fmt(curve.start)}–{fmt(curve.end)} {curve.unit}")
            item.setData(Qt.ItemDataRole.UserRole, curve.curve_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked
                               if self._curve_checks.get(curve.curve_id, True)
                               else Qt.CheckState.Unchecked)
            self.curve_list.addItem(item)
        self.curve_list.blockSignals(False)

    def _selected_curves(self) -> list[Curve]:
        """拟合只吃勾选的曲线；顺序跟工程里的曲线顺序。"""
        checked = {self.curve_list.item(row).data(Qt.ItemDataRole.UserRole)
                   for row in range(self.curve_list.count())
                   if self.curve_list.item(row).checkState() == Qt.CheckState.Checked}
        return [curve for curve in self._dataset_curves() if curve.curve_id in checked]

    def _set_all_curves(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.curve_list.blockSignals(True)
        for row in range(self.curve_list.count()):
            self.curve_list.item(row).setCheckState(state)
        self.curve_list.blockSignals(False)
        self._curve_selection_changed()

    def _curve_selection_changed(self, *_args) -> None:
        """勾选变了：参与拟合的曲线变了，模型比较结果作废，推荐初值重算。"""
        for row in range(self.curve_list.count()):
            item = self.curve_list.item(row)
            self._curve_checks[item.data(Qt.ItemDataRole.UserRole)] = (
                item.checkState() == Qt.CheckState.Checked)
        self._clear_ranking()
        self._update_suggestion()

    def _update_suggestion(self) -> None:
        if self._mode() != "独立动力学拟合":
            self.suggestion_label.setText("推荐初值：仅独立动力学拟合使用。")
            return
        curve = self._fit_curve()
        if self.dataset is None or curve is None:
            self.suggestion_label.setText("推荐初值：—")
            return
        try:
            guess = suggest_initial(self.dataset, curve, self._request())
        except ServiceError as exc:
            self.suggestion_label.setText(f"推荐初值不可用：{exc}")
            return
        unit = self.dataset.time_unit or ""
        self.suggestion_label.setText(
            f"推荐初值（{curve.label or curve.curve_id}）：背景 {fmt(guess['offset'])} · "
            f"振幅 {fmt(guess['amplitude'])} · 寿命 {fmt(guess['tau'])} {unit}")

    def _clear_ranking(self) -> None:
        self.ranking_table.setRowCount(0)

    def compare_exponential_models(self) -> None:
        """按 AICc 比较 1–3 指数；失败的模型也列出并写明原因，排在成功项之后。"""
        curve = self._fit_curve()
        if self.dataset is None or curve is None:
            self.state_label.setText("无法比较：先加入一条动力学曲线。")
            return
        try:
            rows = compare_models(self.dataset, curve, self._request())
        except ServiceError as exc:
            self._clear_ranking()
            self.state_label.setText(f"模型比较失败：{exc}")
            return
        self.ranking_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            failed = "error" in row
            values = [row["model"],
                      "—" if failed else fmt(row['aicc']),
                      "—" if failed else fmt(row['r_squared']),
                      "—" if failed else fmt(row['rmse']),
                      f"失败：{row['error']}" if failed else "成功"]
            for column, value in enumerate(values):
                self.ranking_table.setItem(index, column, QTableWidgetItem(str(value)))
        self.state_label.setText(
            f"模型比较完成：{len(rows)} 个模型，按 AICc 升序，失败项排在后面。")

    def _cursor_changed(self, wavelength: float, time: float, signal: float) -> None:
        unit = self.dataset.time_unit if self.dataset is not None else ""
        self.cursor_label.setText(
            f"光标：{fmt(wavelength)} nm，{fmt(time)} {unit}，{fmt(signal)}")

    def _activate_dataset(self, dataset_id: str) -> None:
        """选择曲线或记录时同步所属数据集，主图与属性面板跟着切。"""
        if self.dataset is not None and self.dataset.dataset_id == dataset_id:
            return
        self.select_dataset(self.project.datasets.get(dataset_id))

    def _selection_changed(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        current = self.tree.currentItem() or items[0]
        selected = current.data(0, Qt.ItemDataRole.UserRole)
        if selected is None:
            return
        kind, object_id = selected
        if kind == "dataset":
            self.select_dataset(self.project.datasets.get(object_id))
        elif kind == "curve":
            curve = self.project.curves[object_id]
            self._activate_dataset(curve.dataset_id)
            self.start_spin.setValue(curve.start)
            self.end_spin.setValue(curve.end)
            self.name_edit.setText(curve.label or "")
        elif kind == "record":
            record = self.project.records[object_id]
            self._activate_dataset(record.dataset_id)
            self.select_record(record)

    # ---------- 工程文件 ----------

    def new_project(self) -> None:
        if self.dirty and QMessageBox.question(
                self, "新建工程", "当前工程有未保存修改，仍要新建吗？") != QMessageBox.StandardButton.Yes:
            return
        self.project = Project()
        self.path = None
        self.dirty = False
        self.undo_stack.clear()
        self._curve_checks.clear()
        self.select_dataset(None)
        self.refresh()
        self.tabs.setCurrentIndex(0)

    def _project_context_menu(self, position):
        item = self.tree.itemAt(position)
        if item is None:
            return
        self.tree.setCurrentItem(item)
        menu = QMenu(self)
        menu.addAction(self.tree_delete_action)
        menu.exec(self.tree.viewport().mapToGlobal(position))

    def delete_selected(self):
        items = self.tree.selectedItems()
        if not items:
            return
        current = self.tree.currentItem() or items[0]
        selected = current.data(0, Qt.ItemDataRole.UserRole)
        if selected is None:
            return
        kind, object_id = selected
        if kind == "curve":
            self.undo_stack.push(RemoveCurve(self, object_id))
            return
        if kind == "dataset":
            self._activate_dataset(object_id)
            self.delete_dataset()
            return
        if kind == "record":
            if QMessageBox.question(self, "删除记录", "删除选中的拟合记录？") != QMessageBox.StandardButton.Yes:
                return
            self.project.records.pop(object_id, None)
            if self.record is not None and self.record.record_id == object_id:
                self.record = None
                self._clear_fit_view()
            self.mark_dirty()
            return
        if kind == "group":
            datasets = [d for d in self.project.datasets.values()
                        if (d.provenance.get("group") or "未分组") == object_id]
            if QMessageBox.question(
                    self, "删除分组", f"删除分组中的 {len(datasets)} 个数据集及关联曲线和记录？") != QMessageBox.StandardButton.Yes:
                return
            ids = {d.dataset_id for d in datasets}
            for mapping in (self.project.curves, self.project.extractions, self.project.records):
                for key in [key for key, value in mapping.items() if value.dataset_id in ids]:
                    mapping.pop(key)
            for key in ids:
                self.project.datasets.pop(key, None)
            self.undo_stack.clear()
            self.select_dataset(next(iter(self.project.datasets.values()), None))
            self.mark_dirty()

    def delete_dataset(self) -> None:
        if self.dataset is None:
            return
        name = self.dataset.source_filename
        if QMessageBox.question(
                self, "删除当前数据", f"删除 {name} 及其曲线、提取定义与拟合记录？") != QMessageBox.StandardButton.Yes:
            return
        dataset_id = self.dataset.dataset_id
        self.project.datasets.pop(dataset_id)
        self.undo_stack.clear()
        for mapping, key in ((self.project.curves, "dataset_id"),
                             (self.project.extractions, "dataset_id"),
                             (self.project.records, "dataset_id")):
            for object_id in [object_id for object_id, item in mapping.items()
                              if getattr(item, key) == dataset_id]:
                mapping.pop(object_id)
        self.select_dataset(next(iter(self.project.datasets.values()), None))
        self.mark_dirty()
        self.state_label.setText(f"已删除 {name}。")

    def refresh_current(self) -> None:
        if self.dataset is None:
            self.refresh()
            return
        self._reload_processed()
        self._sync_panels()
        self.state_label.setText("已按当前工程输入刷新。")

    def _help(self, title: str, text: str) -> None:
        QMessageBox.information(self, title, text)

    def open_svd_guide(self) -> None:
        path = Path(__file__).resolve().parents[2] / "docs" / "SVD_GUIDE.md"
        if not path.exists():
            QMessageBox.warning(self, "SVD 指南", f"缺少指南文件：{path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def show_appearance(self) -> None:
        self.chart_settings.setChecked(True)
        self.appearance_panel.setFocus()

    def _appearance_changed(self, state) -> None:
        appearance = self.project.view.appearance
        pages_in_order = getattr(self, "module_pages", [self.tabs.widget(i) for i in range(self.tabs.count())])
        page = str(pages_in_order.index(self.tabs.currentWidget()))
        pages = dict(appearance.get("pages", {}))
        pages[page] = state
        self.project.view.appearance = {**appearance, "pages": pages}
        self.refresh()
        self._apply_appearance(state)
        self._display_dirty()

    def _apply_appearance(self, state) -> None:
        pages_in_order = getattr(self, "module_pages", [self.tabs.widget(i) for i in range(self.tabs.count())])
        page = str(pages_in_order.index(self.tabs.currentWidget()))
        appearance = self.project.view.appearance
        values = {**DEFAULT_APPEARANCE, **appearance,
                  **appearance.get("pages", {}).get(page, {}), **state}
        values.update(appearance.get("pages", {}).get(page, {}))
        font = QFont(self.font())
        scale = max(0.8, min(1.3, values.get("ui_scale", 1.0)))
        font = token_font(size=number("font-size-body") * scale)
        self.setFont(font)
        from .workspace import build_qss
        self.setStyleSheet(build_qss(scale))
        self._update_tree_fonts()
        if hasattr(self, "_layout_resize_filter"):
            self._layout_resize_filter.resize_docks()
        palettes = load_library()
        colors = (list(DEFAULT_HEATMAP_COLORS) if values["curve_palette"] == DEFAULT_HEATMAP_PALETTE
                  else palettes.get(values["curve_palette"]))
        if values["curve_palette"] == "分类配色":
            colors = [token(f"data-color-{i}") for i in range(1, 9)]
        if not colors:
            try:
                cmap = pg.colormap.get(values["curve_palette"])
                count = 12
                colors = [cmap.map(index / max(1, count - 1), mode="byte") for index in range(count)]
            except ValueError:
                colors = [token("data-color-1")]
        if values["curve_palette"] == "自定义":
            colors = [values["custom_color"]]
        title_items = []
        for plot in (self.fit_plot, self.residual_plot, self.das_plot, self.component_plot,
                     self.spectrum_view.plot, self.spectrum_view.preview_plot,
                     self.kinetics_view.plot, self.kinetics_view.preview_time_plot,
                     self.kinetics_view.preview_wavelength_plot, self.compare_view.plot,
                     self.point_filter.plot, self.heatmap.plot, self.heatmap.spectrum,
                     self.heatmap.kinetics, self.math_view.singular_plot,
                     self.math_view.mode_wavelength, self.math_view.mode_time,
                     self.math_view.reconstruction, self.math_view.residual_plot,
                     self.math_view.fourier_plot, self.math_view.phase_plot, self.math_view.map_plot):
            plot_item = getattr(plot, "plotItem", plot)
            if hasattr(plot, "setBackground"):
                plot.setBackground(token("color-chart-bg"))
            plot.setMinimumWidth(0)
            plot.setMaximumWidth(16777215)
            plot.showGrid(x=values["grid"], y=values["grid"], alpha=0.08)
            font = token_font(mono=True, size=float(values["font_ticks"]))
            title_font = token_font(size=float(values["font_title"]), weight="semibold")
            axes_font = token_font(size=float(values["font_axes"]))
            legend_font = token_font(size=float(values["font_legend"]))
            for axis_name in ("left", "bottom", "top", "right"):
                axis = plot.getAxis(axis_name)
                axis.setPen(pg.mkPen(token("color-chart-axis")))
                axis.setTextPen(pg.mkPen(token("color-chart-axis")))
                axis.setFont(font)
                style_grid(axis)
                axis.setStyle(tickFont=font, maxTickLevel=0)
                axis.setGrid(float(0.08) if values["grid"] else False)
                if axis.label is not None:
                    axis.labelStyle.update(color=token("color-chart-label"),
                                           **{"font-size":f"{axes_font.pixelSize()}px"})
                    axis.label.setHtml(axis.labelString())
                    axis.label.setFont(axes_font)
                    axis.label.document().setDefaultFont(axes_font)
            if plot_item.titleLabel is not None:
                title_items.append(plot_item.titleLabel)
            for index, item in enumerate(plot.listDataItems()):
                if not isinstance(item, pg.PlotDataItem):
                    if hasattr(item, "setSize"):
                        item.setSize(float(values["point_size"]))
                    continue
                name = item.name() or f"series-{index}"
                if name not in self._curve_colors:
                    self._curve_colors[name] = len(self._curve_colors)
                color = colors[self._curve_colors[name] % len(colors)]
                if values["curve_palette"] == "分类配色":
                    identity = item.property("dataIdentity")
                    if not identity:
                        match = next((curve.curve_id for curve in self._dataset_curves()
                                      if name in (curve.label, curve.spec().label)), None)
                        source_id = self.dataset.dataset_id if self.dataset else "none"
                        slices = (self.heatmap.spectrum,self.heatmap.kinetics,
                                  self.spectrum_view.preview_plot,self.kinetics_view.preview_time_plot,
                                  self.kinetics_view.preview_wavelength_plot)
                        identity = match or (source_id if plot in slices else source_id + ":" + name)
                    color = data_color(self, identity)
                if isinstance(color, dict):
                    color = color.get("hex", values["custom_color"])
                style = values.get("plot_style", "原始样式")
                pen = pg.mkPen(color, width=float(values["line_width"]))
                if len(plot.listDataItems()) > 1 and style != "散点":
                    pen.setStyle((Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine,
                                  Qt.PenStyle.DotLine)[self._curve_colors[name] % 3])
                symbol = item.opts.get("symbol") if style == "原始样式" else None
                if style in ("散点", "点线"):
                    symbol = "o"
                if style == "散点":
                    pen = None
                item.setPen(pen)
                if hasattr(item, "setSymbol"):
                    item.setSymbol(symbol)
                if hasattr(item, "setSymbolSize"):
                    item.setSymbolSize(float(values["point_size"]))
                elif hasattr(item, "setSize"):
                    item.setSize(float(values["point_size"]))
            if plot_item.legend is None:
                named=[item for item in plot.listDataItems() if item.name()]
                if len(named)>1:
                    legend=plot_item.addLegend()
                    for item in named:legend.addItem(item,item.name())
            if plot_item.legend is not None:
                columns = int(values["legend_columns"])
                if not columns:
                    items=plot_item.legend.items
                    wanted=max(1,len(items))
                    metrics=QFontMetrics(legend_font)
                    width=max((metrics.horizontalAdvance(label.text)+number("space-8")
                               for sample,label in items),default=1)
                    columns=max(1,min(wanted,int(max(1,plot_item.width())/width)))
                plot_item.legend.setColumnCount(columns)
                outside_legend(plot_item)
                plot_item.legend.setFont(legend_font)
                plot_item.legend.layout.setContentsMargins(*([number("space-2")]*4))
                plot_item.legend.layout.setHorizontalSpacing(number("space-2"))
                plot_item.legend.layout.setVerticalSpacing(number("space-1"))
                plot_item.legend.setPen(None)
                plot_item.legend.setBrush(None)
                for sample,label in plot_item.legend.items:
                    label.setText(label.text,color=token("color-chart-label"),
                                  size=f"{legend_font.pixelSize()}px")
        self.heatmap.plot.showGrid(False, False)
        for crosshair in (self.heatmap.vline,self.heatmap.hline):
            crosshair.setPen(pg.mkPen(token("color-chart-axis"),width=number("border-width-sm")))
        math_palette = appearance.get("pages", {}).get("2", {}).get(
            "heatmap_palette", appearance.get("heatmap_palette", DEFAULT_HEATMAP_PALETTE))
        self.math_view.set_palette(math_palette)
        if self._residual_image is not None:
            fit_palette = appearance.get("pages", {}).get("1", {}).get(
                "heatmap_palette", appearance.get("heatmap_palette", DEFAULT_HEATMAP_PALETTE))
            self._residual_image.setColorMap(color_map(fit_palette))
        caption_text = values.get("caption_text", "").strip()
        self.display_note.setVisible(bool(values["caption"]))
        self.compare_view.source_note.setVisible(bool(values["caption"]))
        self.compare_view.caption.setVisible(bool(values["caption"])
                                             and self.compare_view.caption_check.isChecked())
        for bar in (self.heatmap_export_bar, self.fit_export_bar, self.spectrum_view.export_bar,
                    self.kinetics_view.export_bar, self.compare_view.export_bar,
                    self.math_view.export_bar, self.point_filter.export_bar):
            bar.extra_caption = caption_text if values["caption"] else ""
        if self.dataset is not None and self.dataset.family == "matrix":
            state = self.project.view.display_ranges.get(f"heatmap:{self.dataset.dataset_id}", {})
            self.heatmap.set_display(
                wavelength_range=state.get("wavelength_range"),
                time_range=state.get("time_range"),
                axis_mode=state.get("axis_mode", self.project.view.heatmap_axis_mode),
                axis_split=state.get("axis_split", self.project.view.heatmap_axis_split),
                quality=state.get("quality", self.project.view.heatmap_quality),
                palette=values["heatmap_palette"])
        title_font.setWeight(QFont.Weight.DemiBold)
        for label in title_items:
            label.opts.update(family=token("font-sans"), color=token("color-text"), size=f"{title_font.pixelSize()}px")
            label.opts.pop("bold", None)
            label.item.setFont(title_font)
            document = label.item.document()
            document.setDefaultFont(title_font)
            document.setDefaultStyleSheet('span { font-weight: 600; }')
            option = document.defaultTextOption()
            option.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            document.setDefaultTextOption(option)
            label.item.setHtml(
                '<div align="center"><span style="'
                f'font-size: {title_font.pixelSize()}px; font-weight: 600; '
                f'color: {token("color-text")};">{html.escape(label.text)}</span></div>')

        if hasattr(self, "file_status"):
            dataset=self.dataset
            if dataset is None:
                self.file_status.clear()
            else:
                shape=(dataset.data.signal.shape if dataset.family=="matrix" else dataset.data.values.shape)
                self.file_status.setText(f"{dataset.source_filename}  {shape}  {scale:.0%}")
                self.file_status.setToolTip(dataset.provenance.get("source_path",dataset.source_filename))
        self._reset_curve_views()

    def open_project(self, path=None) -> None:
        path = Path(path) if path else Path(QFileDialog.getOpenFileName(
            self, "打开工程", "", "TA 工程 (*.taproj)")[0])
        if not path.name:
            return
        try:
            project = load(path)
        except ProjectError as exc:
            QMessageBox.warning(self, "打开失败", str(exc))
            return
        self.project, self.path, self.dirty = project, path, False
        self.undo_stack.clear()
        ensure_trace_curves(project)
        dataset = project.datasets.get(project.view.dataset_id)
        self.select_dataset(dataset or next(iter(project.datasets.values()), None))
        geometry = project.view.window_geometry
        if all(key in geometry for key in ("x", "y", "width", "height")):
            self.setGeometry(int(geometry["x"]), int(geometry["y"]),
                             int(geometry["width"]), int(geometry["height"]))
        self.tabs.setCurrentWidget(self.module_pages[min(int(project.view.active_tab), self.tabs.count() - 1)])
        self.appearance_panel.set_state(project.view.appearance)
        self._apply_appearance(project.view.appearance)
        if self.heatmap.grid is not None and project.view.cursor_time is not None:
            column = int(np.abs(self.heatmap.grid.time_source - project.view.cursor_time).argmin())
            row = int(np.abs(self.heatmap.grid.wavelength_source
                             - (project.view.cursor_wavelength or 0.0)).argmin())
            self.heatmap.move_to(row, column)
        self.refresh()

    def _store_view(self) -> None:
        view = self.project.view
        view.dataset_id = self.dataset.dataset_id if self.dataset else None
        view.active_tab = self.module_pages.index(self.tabs.currentWidget())
        view.cursor_time = self.heatmap.cursor_time() if self.processed is not None and self.dataset is not None and self.dataset.family == "matrix" else None
        view.cursor_wavelength = (self.heatmap.cursor_wavelength()
                                  if self.processed is not None and self.dataset is not None
                                  and self.dataset.family == "matrix" else None)
        view.window_geometry = {"x": self.x(), "y": self.y(),
                                "width": self.width(), "height": self.height()}
        view.compare_caption = self.compare_view.caption_check.isChecked()
        self._spectrum_display_changed()
        self._kinetics_display_changed()

    def save_project(self) -> None:
        if self.path is None:
            self.save_project_as()
            return
        self._store_view()
        save(self.project, self.path)
        self.dirty = False
        self.refresh()

    def save_project_as(self) -> None:
        name = QFileDialog.getSaveFileName(self, "另存为", "", "TA 工程 (*.taproj)")[0]
        if not name:
            return
        self.path = Path(name)
        self.save_project()

    def import_data(self) -> None:
        names = QFileDialog.getOpenFileNames(
            self, "导入数据", "", "数据文件 (*.csv *.txt *.dat *.tsv *.cor *.ufs);;所有文件 (*.*)")[0]
        if not names:
            return
        self.import_queue.start(names)

    # ---------- 曲线 ----------

    def add_curve(self) -> None:
        if self.dataset is None:
            return
        start = self.start_spin.value()
        end = start if self.point_radio.isChecked() else self.end_spin.value()
        curve = Curve(uuid.uuid4().hex[:8], self.dataset.dataset_id, start, end,
                      label=self.name_edit.text().strip() or None)
        self.undo_stack.push(AddCurve(self, curve))

    def remove_curve(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        kind, object_id = items[0].data(0, Qt.ItemDataRole.UserRole)
        if kind == "curve":
            self.undo_stack.push(RemoveCurve(self, object_id))

    # ---------- 拟合 ----------

    def _request(self) -> FitRequest:
        mode = self._mode()
        engine = self._engine()
        global_mode = mode == "完整二维矩阵"
        standard = engine == "标准寿命模型"
        return FitRequest(
            mode=mode, engine=engine,
            time_range=(self.window_start.value(), self.window_end.value()),
            models=(self.model_combo.selectedModels()
                    if standard and mode == "独立动力学拟合" else ()),
            mixed_configs=self._mixed_configs(),
            time_zero=self.time_zero_spin.value(), irf=self.irf_spin.value(),
            components=self.components_spin.value(),
            wavelength_range=((self.wl_start.value(), self.wl_end.value())
                              if global_mode else None),
            global_search=bool(self.global_search_check.isChecked()) and global_mode and standard,
            exclusions={curve.curve_id: set(curve.excluded_points)
                        for curve in self._dataset_curves()})

    def _dataset_curves(self) -> list[Curve]:
        if self.dataset is None:
            return []
        return [curve for curve in self.project.curves.values()
                if curve.dataset_id == self.dataset.dataset_id]

    def _fit_busy(self, busy):
        self.run_button.setEnabled(not busy)
        self.run_button.setText("拟合中…" if busy else "运行拟合")
        self.cancel_button.setEnabled(busy)
        self.compare_button.setEnabled(
            not busy and self._mode() == "独立动力学拟合"
            and self._engine() == "标准寿命模型")

    def run_fit(self) -> None:
        if self._poll.isActive() or self._runner.running():
            self.state_label.setText("当前拟合尚未结束。")
            return
        global_mode = self._mode() == "完整二维矩阵"
        curves = [] if global_mode else self._selected_curves()
        if self.dataset is None or (not global_mode and not self._dataset_curves()):
            QMessageBox.information(self, "无法拟合", "先把选区加入曲线列表。")
            return
        request = self._request()
        reasons = blocking_reasons(self.dataset, curves, request)
        if reasons:
            QMessageBox.warning(self, "无法拟合", "；".join(reasons))
            return
        self._token += 1
        self._fit_token = self._token
        self._last_failures = []
        self._runner.start(lambda: run_fit(self.dataset, curves, request))
        self._poll.start()
        self._fit_busy(True)
        self.progress.setRange(0, 0)
        self.state_label.setText("拟合中…（取消在当前计算步骤结束后生效）")

    def cancel_fit(self) -> None:
        if not self._poll.isActive():
            return  # 没有待取回的结果（未开始或已取回）
        self._runner.job.cancel.set()
        self._token += 1
        self.cancel_button.setEnabled(False)
        self.progress.setRange(0, 1)
        self.state_label.setText("取消已请求，等待当前计算步骤结束…")

    def _poll_fit(self) -> None:
        if self._runner.running():
            return
        self._poll.stop()
        self._fit_busy(False)
        taken = self._runner.take()
        self.progress.setRange(0, 1)
        if taken is None or self._fit_token != self._token:
            return  # 晚到结果（已取消或已切换数据）：丢弃，不覆盖当前选择
        outcome, error = taken
        if error is not None:
            self.state_label.setText("拟合失败")
            QMessageBox.warning(self, "拟合失败", error)
            return
        if outcome.records:
            self.project.view.layout.setdefault("fit_batches", []).append(
                [record.record_id for record in outcome.records])
        for record in outcome.records:
            self.project.records[record.record_id] = record
        self._last_failures = list(outcome.failures)
        self.state_label.setText(
            f"完成：{len(outcome.records)} 条记录，{len(outcome.failures)} 项失败")
        self.mark_dirty()
        self._refresh_record_table()
        if outcome.records:
            self.select_record(outcome.records[0])

    def _clear_fit_view(self) -> None:
        self.fit_plot.clear()
        self.residual_plot.clear()
        self.fit_table.setRowCount(0)
        self.fit_metrics.setText("")
        self.fit_source.setText("未选择拟合记录")
        self._clear_matrix_view()
        self.component_plot.clear()
        self.component_label.setText("分量贡献：—")
        self.lifetime_label.setText("寿命汇总：—")
        self._clear_ranking()
        self._clear_stability()
        self._update_details()
        self._update_display_note()

    def _clear_matrix_view(self) -> None:
        self.amplitude_table.setRowCount(0)
        self.amplitude_table.setColumnCount(0)
        self.das_plot.clear()
        self.residual_map.clear()
        self._residual_image = None

    def _mesh(self, plot, x, y, values) -> NonUniformImage:
        """按真实采样坐标画热图：`values` 按 (y, x) 给出，像素中心落在采样点上。"""
        item = NonUniformImage(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                               np.ascontiguousarray(np.asarray(values, dtype=float).T))
        appearance = self.project.view.appearance
        palette = appearance.get("pages", {}).get("1", {}).get(
            "heatmap_palette", appearance.get("heatmap_palette", DEFAULT_HEATMAP_PALETTE))
        item.setColorMap(color_map(palette))
        plot.addItem(item)
        return item

    def _clear_stability(self) -> None:
        self._stability_record = None
        self.stability_table.setRowCount(0)
        self.stability_table.setColumnCount(0)
        self.stability_label.setText("窗口稳定性：—")

    # ---------- 记录表、详细结果与公式 ----------

    def _curve_label(self, curve_id: str) -> str:
        curve = self.project.curves.get(curve_id)
        if curve is None:
            return curve_id
        return curve.label or f"{fmt(curve.start)}–{fmt(curve.end)} {curve.unit}"

    def _record_label(self, record) -> str:
        labels = record.result.get("curve_labels")
        if labels:
            return "、".join(str(item) for item in labels)
        if record.curve_ids:
            return "、".join(self._curve_label(curve_id) for curve_id in record.curve_ids)
        return f"波长 {record.model.get('wavelength_range')} nm"

    def _refresh_record_table(self) -> None:
        """记录表列当前数据集的全部记录与最近一次拟合的失败项；选中行跟着当前记录。"""
        rows = []
        if self.dataset is not None:
            rows.extend(record_row(record, self._record_label(record))
                        for record in self.project.records.values()
                        if record.dataset_id == self.dataset.dataset_id)
        rows.extend(failure_row(failure, failure.curve_label)
                    for failure in self._last_failures)
        self.record_table.blockSignals(True)
        self.record_table.setRowCount(len(rows))
        selected = -1
        for index, row in enumerate(rows):
            values = [row["曲线"], row["模型"], row["状态"], row["R²"], row["RMSE"],
                      row["AICc"], row["BIC"], row["原因"]]
            for column, value in enumerate(values):
                item = QTableWidgetItem(format_cell(value))
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, row["record_id"])
                self.record_table.setItem(index, column, item)
            if (row["record_id"] and self.record is not None
                    and row["record_id"] == self.record.record_id):
                selected = index
        if selected >= 0:
            self.record_table.selectRow(selected)
        self.record_table.blockSignals(False)

    def _record_table_selected(self) -> None:
        items = self.record_table.selectedItems()
        if not items:
            return
        record_id = self.record_table.item(items[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        record = self.project.records.get(record_id) if record_id else None
        if record is not None and record is not self.record:
            self.select_record(record)

    def _detail_source_text(self) -> str:
        record = self.record
        if record is None:
            return ""
        return (f"记录 {record.record_id[:8]}｜{self._record_label(record)}｜"
                f"{record.model.get('model') or record.model.get('family') or record.engine}｜"
                f"第 {self.component_row.value()} 行｜{self.staleness.text()}")

    def _update_details(self) -> None:
        """详细结果、告警与公式一律取自选中记录；输入改动后仍对应原记录。"""
        record = self.record
        if record is None:
            self.detail_table.setRowCount(0)
            self.detail_warnings.setText("")
            self.detail_source.setText("")
            self.formula_panel.clear()
            return
        row_index = self.component_row.value()
        try:
            rows = record_detail_rows(record, row_index)
            formulas = record_formulas(record, row_index)
        except (ServiceError, KeyError, TypeError, ValueError) as exc:
            self.detail_table.setRowCount(0)
            self.detail_warnings.setText(f"详细结果不可用：{exc}")
            self.detail_source.setText(self._detail_source_text())
            self.formula_panel.clear()
            return
        self.detail_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            for column, key in enumerate(("参数", "拟合值", "标准误差", "相对误差", "单位")):
                self.detail_table.setItem(index, column, QTableWidgetItem(str(row[key])))
        notes = record_warnings(record)
        if record.engine == "matrix" and not record.curve_ids:
            notes.append(MATRIX_CAPTION)
        self.detail_warnings.setText("；".join(notes))
        self.detail_source.setText(self._detail_source_text())
        self.formula_panel.set_formulas(formulas)

    def _stability_caption(self) -> str:
        record = self._stability_record
        if record is None:
            return "窗口稳定性：—"
        curves = "、".join(record.curve_ids) or "（二维）"
        return (f"窗口稳定性（记录 {record.record_id[:8]}｜曲线 {curves}｜"
                f"{record.model.get('model', record.engine)}｜"
                f"窗口 {record.model.get('time_range')} {record.result.get('time_unit', '')}｜"
                f"{self.staleness.text()}）")

    def check_window_stability(self) -> None:
        """对当前选中的记录裁掉两端各约 10% 时间点重拟合；结果标明对应的记录。"""
        record = self.record
        if record is None:
            self.state_label.setText("无法检查窗口稳定性：先选择一条拟合记录。")
            return
        try:
            rows = window_stability(record)
        except ServiceError as exc:
            self._clear_stability()
            self.stability_label.setText(f"窗口稳定性不可用：{exc}")
            return
        names: list[str] = []
        for row in rows:
            for name in row.get("参数", {}):
                if name not in names:
                    names.append(name)
        self.stability_table.setColumnCount(4 + len(names))
        self.stability_table.setHorizontalHeaderLabels(["窗口", "状态", "RMSE", "R²"] + names)
        self.stability_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            failed = "错误" in row
            parameters = row.get("参数", {})
            values = [row["窗口"],
                      f"失败：{row['错误']}" if failed
                      else ("收敛" if row["收敛"] else "未收敛"),
                      "—" if failed else fmt(row['rmse']),
                      "—" if failed or "r_squared" not in row else fmt(row['r_squared'])]
            values += ["—" if failed or name not in parameters
                       else fmt(parameters[name]) for name in names]
            for column, value in enumerate(values):
                self.stability_table.setItem(index, column, QTableWidgetItem(str(value)))
        self._stability_record = record
        self.stability_label.setText(self._stability_caption())
        self.state_label.setText(f"窗口稳定性完成：{len(rows)} 个窗口，对应记录 "
                                 f"{record.record_id[:8]}。")

    def _update_lifetime(self, record) -> None:
        """按模型适用性显示寿命汇总；τA、τI 各自带定义与单位，各分量寿命保留。"""
        summary = lifetime_summary(record)
        unit = summary["unit"]
        model = record.model.get("model", record.engine)
        if summary["kind"] == "weighted":
            components = "；".join(
                f"τ{index} = {fmt(item['tau'])} {unit}（A{index} = {fmt(item['amplitude'])}）"
                for index, item in enumerate(summary["components"], 1))
            if "unstable" in summary:
                parts = [summary["unstable"], f"各分量：{components}"]
            else:
                parts = [f"τA = {fmt(summary['tau_a'])} {unit}，{TAU_A_DEFINITION}",
                         f"τI = {fmt(summary['tau_i'])} {unit}，{TAU_I_DEFINITION}",
                         f"各分量：{components}"]
        elif summary["kind"] == "stretched":
            parts = [f"特征时间 τ = {fmt(summary['tau'])} {unit}",
                     f"积分平均时间 τ·Γ(1+1/β) = {fmt(summary['mean'])} {unit}"]
        elif summary["kind"] == "rise_decay":
            parts = [f"衰减时间 τd = {fmt(summary['tau_decay'])} {unit}（上升时间见参数表）"]
        elif summary["kind"] == "single":
            parts = [f"寿命 τ = {fmt(summary['tau'])} {unit}"]
        else:
            self.lifetime_label.setText("寿命汇总：—")
            return
        self.lifetime_label.setText(f"寿命汇总（{model}）：" + "；".join(parts))

    def _show_matrix_record(self, record) -> None:
        """共享寿命与二维全局记录：共享寿命进参数表，振幅、DAS 与残差热图按真实采样坐标画。"""
        arrays = record.arrays
        unit = record.result.get("time_unit", "")
        time = np.asarray(arrays["time"], dtype=float)
        observed = np.atleast_2d(np.asarray(arrays["observed"], dtype=float))
        fitted = np.atleast_2d(np.asarray(arrays["fitted"], dtype=float))
        residual = (np.atleast_2d(np.asarray(arrays["residual"], dtype=float))
                    if "residual" in arrays else observed - fitted)
        mask = self._visible(time)
        if not mask.any():
            return  # 显示范围里没有采样点：图保持清空，导出条会给出原因
        time, observed = time[mask], observed[:, mask]
        fitted, residual = fitted[:, mask], residual[:, mask]
        if record.engine == "global":
            wavelength = np.asarray(arrays["wavelength"], dtype=float)
            das = np.atleast_2d(np.asarray(arrays["das"], dtype=float))
            lifetimes = np.asarray(arrays["lifetimes"], dtype=float).reshape(-1)
            for index, lifetime in enumerate(lifetimes):
                self.das_plot.plot(wavelength, das[index], pen=pg.intColor(index),
                                   name=f"τ{index + 1} = {fmt(lifetime)} {unit}")
            self.residual_map.setLabel("bottom", f"时间 ({unit})" if unit else "时间")
            self.residual_map.setLabel("left", "波长 (nm)")
            self._residual_image = self._mesh(self.residual_map, time, wavelength, residual)
            return
        if not record.curve_ids and "wavelength" in arrays:
            # 二维组合模型：整块矩阵按真实波长与时间画残差，振幅逐波长给在分量图里
            wavelength = np.asarray(arrays["wavelength"], dtype=float)
            self.residual_map.setLabel("bottom", f"时间 ({unit})" if unit else "时间")
            self.residual_map.setLabel("left", "波长 (nm)")
            self._residual_image = self._mesh(self.residual_map, time, wavelength, residual)
            return
        labels = list(record.result.get("curve_labels") or [])
        terms = list(record.result.get("labels") or [])
        coefficients = np.asarray(arrays["coefficients"], dtype=float)
        self.amplitude_table.setRowCount(len(terms))
        self.amplitude_table.setColumnCount(1 + len(labels))
        self.amplitude_table.setHorizontalHeaderLabels(["项"] + labels)
        for row, term in enumerate(terms):
            self.amplitude_table.setItem(row, 0, QTableWidgetItem(str(term)))
            for column in range(len(labels)):
                value = (coefficients[row, column] if coefficients.ndim == 2
                         else coefficients[row])
                self.amplitude_table.setItem(row, column + 1,
                                             QTableWidgetItem(fmt(value)))
        for index, label in enumerate(labels):
            pen = pg.intColor(index)
            self.fit_plot.plot(time, observed[index], pen=pen, symbol="o", symbolSize=3,
                               name=f"{label} 观测")
            self.fit_plot.plot(time, fitted[index],
                               pen=pg.mkPen(color=pen, style=Qt.PenStyle.DashLine),
                               name=f"{label} 拟合")
        if self.dataset is not None and self.dataset.family == "kinetics":
            return
        self.residual_map.setLabel("bottom", f"时间 ({unit})" if unit else "时间")
        self.residual_map.setLabel("left", "曲线")
        self._residual_image = self._mesh(self.residual_map, time,
                                          np.arange(len(labels), dtype=float), residual)
        self.residual_map.getAxis("left").setTicks(
            [[(index, label) for index, label in enumerate(labels)]])

    def _display_bounds(self) -> tuple[float, float]:
        low, high = self.display_start.value(), self.display_end.value()
        return (low, high) if low <= high else (high, low)

    def _visible(self, time) -> np.ndarray:
        low, high = self._display_bounds()
        return (time >= low) & (time <= high)

    def _update_display_note(self) -> None:
        record = self.record
        low, high = self._display_bounds()
        order = ("" if self.display_start.value() <= self.display_end.value()
                 else "起点大于终点：已按从小到大处理。")
        if record is None:
            self.display_note.setText("显示裁剪只影响绘图与导出，不改变拟合窗口。" + order)
            return
        unit = record.result.get("time_unit", "")
        self.display_note.setText(
            f"显示范围 {fmt(low)}–{fmt(high)} {unit} 只裁剪绘图与导出；"
            f"拟合窗口仍是记录窗口 {record.result.get('fit_span', '—')} {unit}，"
            f"不随显示范围改变。{order}")

    def _reset_display_range(self) -> None:
        record = self.record
        time = (np.asarray(record.arrays["time"], dtype=float) if record is not None
                else np.array([0.0]))
        finite = time[np.isfinite(time)]
        low = float(finite.min()) if finite.size else 0.0
        high = float(finite.max()) if finite.size else 0.0
        for spin, value in ((self.display_start, low), (self.display_end, high)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self._update_display_note()

    def _display_range_changed(self, *_args) -> None:
        self._update_display_note()
        record = self.record
        if record is None:
            return
        self._draw_record(record)
        self._update_components()
        self._apply_appearance(self.project.view.appearance)

    def _excluded_points(self, record) -> list[tuple[str, list, list]]:
        """记录里被排除的点：独立拟合取顶层，共享寿命按曲线逐条取。"""
        metadata = record.result.get("exclusion") or {}
        curves = metadata.get("curves")
        if curves:
            labels = list(record.result.get("curve_labels") or [])
            return [(f"{labels[index] if index < len(labels) else key} 排除点",
                     item.get("excluded_time_ps", []), item.get("excluded_values", []))
                    for index, (key, item) in enumerate(curves.items())]
        if "excluded_time_ps" in metadata:
            return [("排除点", metadata["excluded_time_ps"], metadata["excluded_values"])]
        return []

    def _plot_excluded(self, record) -> None:
        low, high = self._display_bounds()
        for name, times, values in self._excluded_points(record):
            times = np.asarray(times, dtype=float)
            values = np.asarray(values, dtype=float)
            keep = (times >= low) & (times <= high)
            if keep.any():
                self.fit_plot.plot(times[keep], values[keep], pen=None, symbol="x",
                                   symbolPen="grey", symbolBrush="grey", symbolSize=8, name=name)

    def _draw_record(self, record) -> None:
        """按当前显示范围重画记录的全部结果图；拟合数据始终取自选中记录。"""
        self.fit_plot.clear()
        self.residual_plot.clear()
        self._clear_matrix_view()
        if record.engine in MATRIX_ENGINES:
            self._show_matrix_record(record)
            return
        arrays = record.arrays
        time = np.asarray(arrays["time"], dtype=float)
        observed = np.asarray(arrays["observed"], dtype=float)
        fitted = np.asarray(arrays["fitted"], dtype=float)
        mask = self._visible(time)
        if not mask.any():
            return
        self.fit_plot.plot(time[mask], observed[mask], pen="k", symbol="o", symbolSize=3,
                           name="观测")
        records = self._batch_records(record)
        for index, candidate in enumerate(records):
            arrays = candidate.arrays
            x = np.asarray(arrays["time"], dtype=float)
            fitted = np.asarray(arrays["fitted"], dtype=float)
            visible = self._visible(x)
            name = self._model_label(candidate)
            color = data_color(self, candidate.record_id)
            line = self.fit_plot.plot(x[visible], fitted[visible], pen=pg.mkPen(color, width=number("chart-line-width")), name=name)
            line.setProperty("dataIdentity", candidate.record_id)
            residual = np.asarray(arrays["observed"], dtype=float) - fitted
            self.residual_plot.plot(x[visible], residual[visible], pen=color, name=name)
        self._plot_excluded(record)

    def _record_spec(self, widget, suffix: str) -> ExportSpec:
        """历史记录导出：来源与单位都取自记录，不看当前输入。"""
        record = self.record
        if record is None:
            return ExportSpec(widget, [])
        source = record.input_snapshot.get("source_filename", "")
        unit = record.result.get("time_unit", "")
        low, high = self._display_bounds()
        return ExportSpec(
            widget, plot_series(widget.getPlotItem()), [source], suffix,
            f"来源 {source}｜记录 {record.record_id[:8]}｜显示范围 {fmt(low)}–{fmt(high)} {unit}｜"
            f"拟合窗口 {record.result.get('fit_span', '—')} {unit}")

    @staticmethod
    def _model_label(record):
        return str(record.model.get("model") or record.model.get("family") or record.engine)

    def _batch_records(self, record):
        if record.engine in MATRIX_ENGINES:
            return [record]
        for ids in reversed(self.project.view.layout.get("fit_batches", [])):
            if record.record_id in ids:
                return [candidate for key in ids
                        if (candidate := self.project.records.get(key)) is not None
                        and candidate.curve_ids == record.curve_ids
                        and candidate.engine not in MATRIX_ENGINES]
        return [record]

    def _select_batch_result(self, index):
        key = self.fit_result_combo.itemData(index)
        if key in self.project.records and (self.record is None or key != self.record.record_id):
            self.select_record(self.project.records[key])

    def _show_batch_results(self, record):
        records = self._batch_records(record)
        self.fit_result_combo.blockSignals(True)
        self.fit_result_combo.clear()
        for candidate in records:
            self.fit_result_combo.addItem(self._model_label(candidate), candidate.record_id)
        self.fit_result_combo.setCurrentIndex(self.fit_result_combo.findData(record.record_id))
        self.fit_result_combo.blockSignals(False)
        batches = self.project.view.layout.get("fit_batches", [])
        failures = [failure for failure in self._last_failures
                    if batches and record.record_id in batches[-1]
                    and failure.curve_id in record.curve_ids]
        if len(records) > 1 or failures:
            rows = []
            for candidate in records:
                rows.append([self._model_label(candidate)] + [fmt(candidate.result.get(key))
                             if candidate.result.get(key) is not None else "—"
                             for key in ("aicc", "r_squared", "rmse")] + ["成功"])
            rows.extend([failure.model, "—", "—", "—", f"失败：{failure.error}"]
                        for failure in failures)
            self.ranking_table.setRowCount(len(rows))
            for row, values in enumerate(rows):
                for column, value in enumerate(values):
                    self.ranking_table.setItem(row, column, QTableWidgetItem(value))

    def select_record(self, record) -> None:
        self.record = record
        if hasattr(self, "inspector_object"):
            self.inspector_object.setText(f"{self._model_label(record)}\n{record.engine}")
        self.tabs.setCurrentWidget(self.module_pages[1])
        self._show_record_settings(record)
        self._reset_display_range()
        self._draw_record(record)
        rows = record_parameters(record)
        self.fit_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            values = [row["name"], fmt(row["value"]), row["unit"] or "",
                      "" if row["standard_error"] is None else fmt(row["standard_error"])]
            for column, value in enumerate(values):
                self.fit_table.setItem(index, column, QTableWidgetItem(str(value)))
        metrics = record.result
        rmse, r_squared = metrics.get("rmse"), metrics.get("r_squared")
        self.fit_metrics.setText(
            f"RMSE {'—' if rmse is None else fmt(rmse)}　"
            f"R² {'—' if r_squared is None else fmt(r_squared)}")
        source = record.input_snapshot.get("source_filename", "—")
        scope = ("、".join(record.curve_ids) if record.curve_ids
                 else f"波长 {record.model.get('wavelength_range')} nm")
        self.fit_source.setText(
            f"来源 {source}｜数据范围 {scope}｜引擎 {record.engine}｜"
            f"窗口 {metrics.get('fit_span', '—')} {metrics.get('time_unit', '')}｜"
            f"创建 {record.created_at}")
        self._update_lifetime(record)
        self._clear_stability()
        rows_available = mixed_row_count(record)
        self.component_row.blockSignals(True)
        self.component_row.setRange(0, max(rows_available - 1, 0))
        self.component_row.setValue(0)
        self.component_row.setEnabled(rows_available > 1)
        self.component_row.blockSignals(False)
        self._update_components()
        self._update_staleness()
        self._update_details()
        self._apply_appearance(self.project.view.appearance)
        self._show_batch_results(record)
        self._refresh_record_table()
        self._reset_curve_views()

    def _update_components(self, *_args) -> None:
        """分量贡献：基函数列乘系数按模块求和，各模块相加即该行的拟合值。"""
        self.component_plot.clear()
        record = self.record
        if record is None:
            self.component_label.setText("分量贡献：—")
            return
        try:
            components = mixed_components(record, self.component_row.value())
        except ServiceError as exc:
            self.component_label.setText(f"分量贡献不可用：{exc}")
            return
        time = np.asarray(record.arrays["time"], dtype=float)
        mask = self._visible(time)
        for index, item in enumerate(components):
            values = np.asarray(item["values"], dtype=float)
            self.component_plot.plot(time[mask], values[mask], pen=pg.intColor(index),
                                     name=item["label"])
        self.component_label.setText(
            f"分量贡献（第 {self.component_row.value()} 行）："
            + "、".join(item["label"] for item in components))

    def _show_record_settings(self, record) -> None:
        """把控件回到产生该记录的设置，重开工程后过期判定才与记录一致。"""
        model = record.model or {}
        mode = model.get("mode")
        index = self.mode_combo.findData(mode)
        if index >= 0:
            self.mode_combo.setCurrentIndex(index)
        engine = model.get("engine")
        if engine:
            index = self.engine_combo.findText(engine)
            if index >= 0:
                self.engine_combo.setCurrentIndex(index)
        mixed = model.get("mixed") or []
        if mixed:
            # 独立拟合可同时给两种组合方式，签名里存的是全部配置：两个复选框都要按记录还原
            first = mixed[0]
            modulation = next((config for config in mixed
                               if config.get("composition") == "modulation"), None)
            self.mixed_exp.setValue(int(first.get("exp", 0)))
            self.mixed_stretch.setValue(int(first.get("stretch", 0)))
            self.mixed_rise.setValue(int(first.get("rise", 0)))
            self.mixed_osc.setValue(int(first.get("osc", 0)))
            self.mixed_offset.setChecked(bool(first.get("offset", True)))
            self.family_additive.setChecked(any(config.get("composition") != "modulation"
                                               for config in mixed))
            self.family_modulation.setChecked(modulation is not None)
            modulated = set((modulation or {}).get("modulated_exp") or ())
            for number, box in enumerate(self.modulated_checks, 1):
                box.setChecked(number in modulated)
            self.independent_osc.setChecked(bool((modulation or {}).get("independent_osc", False)))
            self.period_min.setValue(float(first.get("period_min", self.period_min.value())))
            self.period_max.setValue(float(first.get("period_max", self.period_max.value())))
            self.starts_spin.setValue(int(first.get("starts", 4)))
            for spin, value in zip(self.period_spins, first.get("period_initial") or ()):
                spin.setValue(float(value))
        models = model.get("models") or []
        if models and models[0] in CURVE_MODELS:
            self.model_combo.setSelectedModels(models)
        if model.get("components"):
            self.components_spin.setValue(int(model["components"]))
        wavelength = model.get("wavelength_range")
        if wavelength and len(wavelength) == 2:
            self.wl_start.setValue(float(wavelength[0]))
            self.wl_end.setValue(float(wavelength[1]))
        self.global_search_check.setChecked(bool(model.get("global_search")))
        window = model.get("time_range")
        if window and len(window) == 2:
            self.window_start.setValue(float(window[0]))
            self.window_end.setValue(float(window[1]))
        if "time_zero" in model:
            self.time_zero_spin.setValue(float(model["time_zero"]))
        if "irf" in model:
            self.irf_spin.setValue(float(model["irf"]))

    def _record_matches(self) -> bool | None:
        """选中记录是否仍对应当前输入；没有记录或数据集时不给结论。"""
        if self.record is None or self.dataset is None:
            return None
        curves = [self.project.curves[curve_id] for curve_id in self.record.curve_ids
                  if curve_id in self.project.curves]
        try:
            return record_matches(self.dataset, curves, self.record, self._request())
        except (ServiceError, KeyError, TypeError, ValueError):
            return False

    def _update_staleness(self) -> None:
        current = self._record_matches()
        self.staleness.setText("—" if current is None else
                               ("输入一致" if current else "基于旧输入"))
        if self._stability_record is not None:
            self.stability_label.setText(self._stability_caption())
        if self.record is not None:
            self.detail_source.setText(self._detail_source_text())

    # ---------- 导出 ----------

    def _export_target(self) -> Path | None:
        if self.record is None:
            QMessageBox.information(self, "无法导出", "先选择一条拟合记录。")
            return None
        folder = QFileDialog.getExistingDirectory(self, "导出到文件夹")
        return Path(folder) if folder else None

    def export_dataset_files(self) -> None:
        """数据集级导出：处理后矩阵 CSV + 含单位、有序步骤、啁啾与来源的参数 JSON。"""
        if self.dataset is None:
            QMessageBox.information(self, "无法导出", "先选择一个数据集。")
            return
        folder = QFileDialog.getExistingDirectory(self, "导出到文件夹")
        if not folder:
            return
        written = export_dataset(self.dataset, folder)
        self.state_label.setText("已导出：" + "、".join(path.name for path in written))

    def export_json(self) -> None:
        folder = self._export_target()
        if folder is None:
            return
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"fit-{self.record.record_id}.json").write_text(
            summary_json(self.record, matches_current_input=self._record_matches()),
            encoding="utf-8")
        self.state_label.setText(f"已导出摘要：fit-{self.record.record_id}.json")

    def export_csv(self) -> None:
        folder = self._export_target()
        if folder is None:
            return
        folder.mkdir(parents=True, exist_ok=True)
        base = folder / f"fit-{self.record.record_id}"
        if record_parameters(self.record):
            (folder / f"{base.name}-parameters.csv").write_text(
                parameter_csv(self.record), encoding="utf-8")
        fitted = np.asarray(self.record.arrays["fitted"])
        if fitted.ndim == 1:
            (folder / f"{base.name}-curve.csv").write_text(curve_csv(self.record), encoding="utf-8")
        else:
            for name in ("fitted", "residual"):
                if name in self.record.arrays:
                    (folder / f"{base.name}-{name}.csv").write_text(
                        matrix_export(self.record, name), encoding="utf-8")
