"""Task-specific placement of existing analysis controls."""
import os
from pathlib import Path
from shiboken6 import isValid
from PySide6.QtCore import Qt, QSize, QObject, QEvent, QTimer, QLocale, Signal
from PySide6.QtGui import QFont, QFontDatabase, QIcon, QPixmap, QPainter
from PySide6.QtWidgets import (QCheckBox, QStyledItemDelegate, QApplication, QButtonGroup, QToolButton, QToolBar, QSizePolicy, QStyle, QAbstractSpinBox, QDoubleSpinBox, QTableWidget, QAbstractItemView, QLayout, QComboBox, QFormLayout, QGroupBox, QGridLayout, QHBoxLayout,
                               QLabel, QPushButton, QScrollArea, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget, QHeaderView, QStackedWidget)


from .theme import NumericDelegate

class ExtractionNumberDelegate(NumericDelegate):
    """Shorten display only; keep stored, edited and exported values unchanged."""

    def displayText(self, value, locale):
        try:
            return f"{float(value):.3f}"
        except (TypeError, ValueError):
            return super().displayText(value, locale)


class FitSummaryRow(QWidget):
    """Place populated summary tables side by side only when they fit."""

    def __init__(self, *tables):
        super().__init__()
        self.tables = tables
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        self._placement = None

    def reflow(self):
        active = tuple(table for table in self.tables if table.rowCount())
        placement = (self.width() >= 1200, active)
        if placement == self._placement:
            return
        self._placement = placement
        while self.grid.count():
            self.grid.takeAt(0)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1 if placement[0] and len(active) > 1 else 0)
        for index, table in enumerate(active):
            self.grid.addWidget(table, 0 if placement[0] else index,
                                index if placement[0] else 0, Qt.AlignmentFlag.AlignTop)
        self.setVisible(bool(active))
        self.updateGeometry()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()


class FitTitleLayout(QObject):
    """Commit the wrapped title height outside the layout's resize pass."""

    def __init__(self, label, parent):
        super().__init__(parent)
        self.label = label
        self.container = parent
        self.pending = False
        label.installEventFilter(self)
        parent.installEventFilter(self)
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def update(self):
        self.pending = False
        if not isValid(self.label):
            return
        height = self.label.heightForWidth(max(1, self.label.width()))
        if height > 0 and (self.label.minimumHeight() != height or self.label.maximumHeight() != height):
            self.label.setFixedHeight(height)
            self.label.updateGeometry()
            layout = self.container.layout()
            index = layout.indexOf(self.label)
            if index >= 0:
                stretch = layout.stretch(index)
                alignment = layout.itemAt(index).alignment()
                layout.removeWidget(self.label)
                layout.insertWidget(index, self.label, stretch, alignment)
            layout.invalidate()
            layout.activate()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest,
                            QEvent.Type.Show, QEvent.Type.FontChange) and not self.pending:
            self.pending = True
            QTimer.singleShot(0, self.update)
        return False


class ChoiceButtons(QWidget):
    """Expose an existing short choice without replacing its data or signals."""

    def __init__(self, combo):
        parent = combo.parentWidget()
        super().__init__(parent)
        parent.layout().replaceWidget(combo, self)
        self.combo = combo
        row = QGridLayout(self)
        self.row = row
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.buttons = QButtonGroup(self)
        for index in range(combo.count()):
            button = QPushButton(combo.itemText(index))
            button.setCheckable(True)
            button.setProperty("choice", True)
            self.buttons.addButton(button, index)
            row.addWidget(button, 0, index)
        row.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        combo.setParent(self)
        combo.hide()
        self.buttons.button(combo.currentIndex()).setChecked(True)
        self.buttons.idClicked.connect(combo.setCurrentIndex)
        combo.currentIndexChanged.connect(lambda index: self.buttons.button(index).setChecked(True)
                                          if self.buttons.button(index) else None)
        combo.installEventFilter(self)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        while self.row.count():
            self.row.takeAt(0)
        row = column = occupied = 0
        for button in self.buttons.buttons():
            width = button.sizeHint().width()
            button.setMinimumWidth(width)
            if column and occupied + width + self.row.spacing() > self.width():
                row += 1
                column = occupied = 0
            self.row.addWidget(button, row, column)
            occupied += width + self.row.spacing()
            column += 1
        self.updateGeometry()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.EnabledChange:
            self.setEnabled(not self.combo.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled))
        return False


class ModelChoices(QWidget):
    """Choose several standard models while retaining the single-model API."""
    changed = Signal()

    def __init__(self, models):
        super().__init__()
        self.boxes = []
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        for index, model in enumerate(models):
            box = QCheckBox(model)
            box.setChecked(index == 0)
            box.toggled.connect(self.changed)
            grid.addWidget(box, index // 2, index % 2)
            self.boxes.append(box)

    def selectedModels(self):
        return tuple(box.text() for box in self.boxes if box.isChecked())

    def setSelectedModels(self, models):
        for box in self.boxes:
            box.blockSignals(True)
            box.setChecked(box.text() in models)
            box.blockSignals(False)
        self.changed.emit()

    def currentText(self):
        return next(iter(self.selectedModels()), "")

    def setCurrentText(self, model):
        self.setSelectedModels((model,))


class CurrentPageStack(QStackedWidget):
    """Let the scroll area measure the active task, not the tallest hidden task."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout().setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.currentChanged.connect(self._page_changed)

    def sizeHint(self):
        widget = self.currentWidget()
        if widget is None:
            return super().sizeHint()
        hint = widget.sizeHint()
        if widget.hasHeightForWidth():
            hint.setHeight(widget.heightForWidth(self.width()))
        return hint

    def minimumSizeHint(self):
        widget = self.currentWidget()
        return widget.minimumSizeHint() if widget is not None else super().minimumSizeHint()

    def hasHeightForWidth(self):
        widget = self.currentWidget()
        return widget is not None and widget.hasHeightForWidth()

    def heightForWidth(self, width):
        widget = self.currentWidget()
        if widget is None:
            return -1
        return widget.heightForWidth(width) if widget.hasHeightForWidth() else widget.sizeHint().height()

    def _page_changed(self, _index):
        self.updateGeometry()
        if self.parentWidget() is not None:
            self.parentWidget().updateGeometry()


def bind_foldable_card(box):
    """Use a title-only surface when a checkable card is folded."""
    def update(checked):
        box.setProperty("folded", not checked)
        box.setMinimumHeight(0 if checked else 36)
        box.setMaximumHeight(16777215 if checked else 36)
        box.style().unpolish(box)
        box.style().polish(box)
        box.updateGeometry()
    box.toggled.connect(update)
    update(box.isChecked())


class AxisCombo(QComboBox):
    """Keep persisted axis names compatible while showing requested labels."""

    labels = {"linear": "linear", "log10": "logestic", "piecewise": "lin+log"}

    def addItems(self, items):
        for key in items:
            self.addItem(self.labels.get(key, key), key)

    def currentText(self):
        return self.currentData() or ""

    def setCurrentText(self, key):
        index = self.findData(key)
        if index >= 0:
            self.setCurrentIndex(index)


def bind_switch_card(box):
    """Keep QGroupBox's native toggled signal and hit testing, with a switch skin."""
    box.setProperty("toggleSwitch", True)
    def update(checked):
        box.setProperty("switchFolded", not checked)
        box.style().unpolish(box)
        box.style().polish(box)
        box.updateGeometry()
    box.toggled.connect(update)
    update(box.isChecked())


def scroll(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    widget.setMinimumWidth(0)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    area.setWidget(widget)
    area.setAlignment(Qt.AlignmentFlag.AlignTop)
    area.setProperty("taskSurface", True)
    widget.setProperty("taskPage", True)
    return area


def page(*widgets):
    widget = QWidget()
    layout = QVBoxLayout(widget)
    for child in widgets:
        layout.addWidget(child)
    return widget


def hbox(*widgets):
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    for child in widgets:
        layout.addWidget(child)
    return layout


def range_fields(start, end):
    grid = QGridLayout()
    grid.setHorizontalSpacing(12)
    grid.setVerticalSpacing(4)
    for column, (label, field) in enumerate((("起点", start), ("终点", end))):
        grid.addWidget(QLabel(label), 0, column)
        field.setProperty("rangePair", True)
        grid.addWidget(field, 1, column)
        grid.setColumnStretch(column, 1)
    return grid


def field_grid(pairs, columns: int = 1):
    """Stack labels above fields; retain grouped visibility for each parameter."""
    grid = QGridLayout()
    grid.setHorizontalSpacing(12)
    grid.setVerticalSpacing(4)
    entries = []
    for index, (label, field) in enumerate(pairs):
        row, column = divmod(index, columns)
        row *= 3
        label_widget = QLabel(label)
        grid.addWidget(label_widget, row, column)
        if isinstance(field, QLayout):
            grid.addLayout(field, row + 1, column)
            widgets = [field.itemAt(i).widget() for i in range(field.count())]
        else:
            grid.addWidget(field, row + 1, column)
            widgets = [field]
        grid.setRowMinimumHeight(row + 2, 4)
        grid.setColumnStretch(column, 1)
        entries.append((label_widget, widgets))
    grid.entries = entries
    return grid


def set_field_visible(grid, index: int, visible: bool) -> None:
    label, widgets = grid.entries[index]
    label.setVisible(visible)
    for widget in widgets:
        if widget is not None:
            widget.setVisible(visible)


def drain(layout):
    """Detach layout entries, retaining existing controls and signal connections."""
    while layout.count():
        item = layout.takeAt(0)
        if item.layout():
            drain(item.layout())


def arrange_workspace(self, map_page, fit_page, fit_box):
    arial = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts' / 'arial.ttf'
    if arial.is_file() and 'Arial' not in QFontDatabase.families():
        QFontDatabase.addApplicationFont(str(arial))
    for path in sorted((Path(__file__).resolve().parents[1] / "resources" / "fonts").glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(path))
    font = QFont(self.font())
    from .theme import font as token_font
    font = token_font()
    QApplication.instance().setFont(font)
    QApplication.instance().setStyle("Fusion")
    self.setStyleSheet(build_qss(1.0))
    for spin in (self.map_wl_start, self.map_wl_end, self.map_time_start, self.map_time_end):
        spin.setProperty("rangePair", True)
    self.fit_source.setProperty("textRole", "title")
    for label in (self.state_label, self.unit_label, self.cursor_label, self.save_label,
                  self.mode_hint, self.suggestion_label):
        label.setProperty("textRole", "helper")
    from .export_bar import ExportBar
    for bar in self.findChildren(ExportBar):
        bar.target_combo.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        bar.target_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        bar.target_combo.setMinimumContentsLength(8)
        bar.target_combo.setMaximumWidth(200)
        bar.target_combo.setMinimumWidth(100)
        for button in bar.buttons.values():
            button.setProperty("compact", True)
    # Metadata is available on demand instead of occupying the project browser.
    for child in self.data_card.findChildren(QWidget):
        if child.parentWidget() is self.data_card:
            child.setVisible(False)
    def metadata_expanded(checked):
        for child in self.data_card.findChildren(QWidget):
            if child.parentWidget() is self.data_card:
                child.setVisible(checked)
    self.data_card.toggled.connect(metadata_expanded)
    bind_foldable_card(self.data_card)
    # Move display controls into the heatmap task panel.
    drain(map_page.layout())
    heat_controls = QWidget()
    heat_layout = QVBoxLayout(heat_controls)
    heat_layout.setContentsMargins(0, 0, 0, 0)
    form = field_grid((
        ("显示波长 (nm)", range_fields(self.map_wl_start, self.map_wl_end)),
        ("显示时间", range_fields(self.map_time_start, self.map_time_end)),
        ("时间轴", self.map_axis_combo),
        ("分界时间", self.map_axis_split),
        ("显示质量", self.map_quality_combo),
        ("色阶归一化", self.map_norm_combo),
    ))
    heat_card = QGroupBox("热图参数")
    heat_card_layout = QVBoxLayout(heat_card)
    heat_card_layout.addLayout(form)
    heat_layout.addWidget(heat_card)
    map_page.layout().addWidget(self.heatmap, 1)
    map_page.layout().addWidget(self.heatmap_export_bar)
    self._heat_form = form
    self.analysis_parameters.addWidget(heat_controls)
    fit_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
    fit_controls = page(fit_box)
    fit_controls.layout().addStretch(1)
    self.analysis_parameters.addWidget(fit_controls)
    math_controls = QWidget()
    old_math = self.math_view.layout().takeAt(0).layout()
    math_layout = QVBoxLayout(math_controls)
    while old_math.count():
        item = old_math.takeAt(0)
        if item.widget():
            math_layout.addWidget(item.widget())
    from .theme import token
    self.math_view.plots.setBackground(token("color-chart-bg"))
    self.analysis_parameters.addWidget(math_controls)

    for view in (self.spectrum_view, self.kinetics_view):
        layout = view.layout()
        table_box = layout.itemAt(0).widget()
        old_norm = layout.itemAt(1).widget()
        old_norm.hide()
        controls = QWidget()
        control_layout = QVBoxLayout(controls)
        table_box.setTitle("提取波长 (nm)" if view is self.kinetics_view else "提取延迟时间")
        view.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        view.table.horizontalHeader().setMinimumSectionSize(30)
        if view is self.kinetics_view:
            view.table.setColumnHidden(3, True)
            view.table.setColumnHidden(4, True)
            view.table.setHorizontalHeaderLabels(["名称", "起点 (nm)", "终点", "方式", "单位"])
        table_box.setMaximumHeight(400)
        view.table.setMinimumHeight(120)
        view.table.setMaximumHeight(260)
        table_box.layout().itemAt(1).layout().setDirection(QHBoxLayout.Direction.TopToBottom)
        control_layout.addWidget(table_box)
        control_layout.setSpacing(16)
        position = getattr(view, "reference_spin", None)
        if position is None:
            position = view.position_spin
        range_pair = range_fields(view.range_start, view.range_end)
        pairs = [("显示范围", range_pair),
                 ("归一化", view.norm_combo), ("归一化参考位置", position),
                 ("显示列数（独立曲线）", view.columns_spin)]
        if view is self.kinetics_view:
            pairs += [("时间轴", view.axis_combo), ("分界时间", view.axis_split)]
        form = field_grid(pairs, columns=1)
        if view is self.kinetics_view:
            send = QPushButton("送去拟合")
            send.clicked.connect(lambda: self.tabs.setCurrentWidget(self.module_pages[1]))
            control_layout.addWidget(send)
        view.display_form = form
        control_layout.addLayout(form)
        # Optional previews retain their existing data and controls.
        preview = QGroupBox("预览")
        preview.setCheckable(True)
        preview.setChecked(False)
        bind_switch_card(preview)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(4)
        # 预览参数压成一行，把纵向空间留给曲线图。
        preview_row = QVBoxLayout()
        preview_row.setContentsMargins(0, 0, 0, 0)
        preview_row.setSpacing(8)
        if view is self.spectrum_view:
            preview_row.addWidget(QLabel("延迟时间预览"))
            preview_row.addWidget(view.preview_spin)
            view.preview_spin.setMaximumWidth(220)
            plot = view.preview_plot
        else:
            for child in view.preview_box.findChildren(QWidget):
                if child.parentWidget() is view.preview_box:
                    child.hide()
            preview_row.addWidget(QLabel("波长预览 (nm)"))
            preview_row.addWidget(view.preview_wavelength)
            view.preview_wavelength.show()
            view.preview_wavelength.setMaximumWidth(220)
            view.preview_time.hide()
            view.preview_time_plot.hide()
            plot = view.preview_wavelength_plot
        preview_row.addStretch(1)
        control_layout.addLayout(preview_row)
        control_layout.addStretch(1)
        view.preview_box.hide()
        view.preview_box.setFixedSize(0, 0)
        content_layout.addWidget(plot, 1)
        preview_layout = QVBoxLayout(preview)
        preview_layout.addWidget(content)
        content.hide()
        preview.toggled.connect(content.setVisible)
        # Preview belongs to the central work area, with its own vertical space.
        view.preview_section = preview
        drain(layout)
        layout.addWidget(view.message)
        plots = QSplitter(Qt.Orientation.Vertical)
        plots.addWidget(view.plot)
        plots.addWidget(preview)
        plots.setStretchFactor(0, 3)
        plots.setStretchFactor(1, 2)
        def preview_size(checked, splitter=plots, section=preview):
            section.setMinimumHeight(120 if checked else 36)
            splitter.setStretchFactor(0, 3)
            splitter.setStretchFactor(1, 2)
        preview.toggled.connect(preview_size)
        preview.setMinimumHeight(32)
        preview.setChecked(True)
        layout.addWidget(plots, 1)
        layout.addWidget(view.export_bar)
        view.note.hide()
        self.analysis_parameters.addWidget(controls)
    compare_controls = page()
    for _ in range(4):
        compare_controls.layout().addWidget(self.compare_view.layout().takeAt(0).widget())
    self.analysis_parameters.addWidget(compare_controls)
    export_hint = QLabel("选择导出对象及保存位置。")
    export_hint.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    self.analysis_parameters.addWidget(export_hint)

    fit_form = fit_box.layout()
    self.curve_list.setMaximumHeight(120)
    advanced = QGroupBox("高级设置")
    advanced.setCheckable(True)
    advanced.setChecked(False)
    advanced_body = QWidget()
    advanced_form = QFormLayout(advanced_body)
    for spin in (self.time_zero_spin, self.irf_spin):
        row = fit_form.takeRow(spin)
        advanced_form.addRow(row.labelItem.widget(), spin)
    advanced_layout = QVBoxLayout(advanced)
    advanced_layout.addWidget(advanced_body)
    advanced_body.hide()
    advanced.toggled.connect(advanced_body.setVisible)
    self.fit_advanced = advanced
    bind_foldable_card(advanced)
    fit_form.addRow(advanced)
    for widget in (self.progress, self.staleness, self.ranking_table):
        row = fit_form.takeRow(widget)
        if row.labelItem is not None and row.labelItem.widget() is not None:
            row.labelItem.widget().hide()
    for row in range(fit_form.rowCount()):
        item = fit_form.itemAt(row, QFormLayout.ItemRole.FieldRole)
        layout = item.layout() if item is not None else None
        if layout is not None and any(layout.itemAt(i).widget() is self.run_button
                                      for i in range(layout.count())):
            action_layout = fit_form.takeRow(row).fieldItem.layout()
            break
    self.fit_actions = page()
    action_layout.removeWidget(self.compare_button)
    action_layout.setDirection(QHBoxLayout.Direction.LeftToRight)
    self.fit_actions.layout().addLayout(action_layout)
    self.fit_actions.layout().addWidget(self.compare_button)
    self.fit_actions.layout().addWidget(self.progress)
    self.fit_actions.layout().addWidget(self.staleness)
    self.parameter_tabs.parentWidget().layout().addWidget(self.fit_actions)
    self._fit_form = fit_form
    for row in range(fit_form.rowCount()):
        item = fit_form.itemAt(row, QFormLayout.ItemRole.FieldRole)
        layout = item.layout() if item is not None else None
        if layout is not None and any(layout.itemAt(i).widget() is self.wl_start
                                      for i in range(layout.count())):
            self._wavelength_row = row
            break
    # Give fit graphs, formulas and selection separate, usable surfaces.
    drain(fit_page.layout())
    for label in fit_page.findChildren(QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly):
        if label not in (self.fit_source, self.display_note):
            label.hide()
    results = QTabWidget()
    self.fit_results_tabs = results
    self.fit_main_splitter = QSplitter(Qt.Orientation.Vertical)
    self.fit_plot.setMinimumHeight(100)
    self.point_filter.plot.setMinimumHeight(70)
    self.fit_main_splitter.addWidget(self.fit_plot)
    self.fit_main_splitter.addWidget(self.point_filter)
    self.fit_main_splitter.setChildrenCollapsible(False)
    self.fit_main_splitter.setMinimumHeight(460)
    self.fit_main_splitter.setStretchFactor(0, 1)
    self.fit_main_splitter.setStretchFactor(1, 1)
    results.addTab(scroll(self.fit_main_splitter), "拟合与排除点")

    def extra_results(title, *widgets):
        box = QGroupBox(title)
        box.setCheckable(True)
        box.setChecked(False)
        layout = QVBoxLayout(box)
        for widget in widgets:
            layout.addWidget(widget)
        def show_content(checked):
            for widget in widgets:
                widget.setVisible(checked and (not isinstance(widget, QTableWidget)
                                              or widget.rowCount() > 0))
        box.toggled.connect(show_content)
        bind_foldable_card(box)
        show_content(False)
        return box

    self.fit_amplitude_section = extra_results("振幅系数", self.amplitude_table)
    self.fit_stability_section = extra_results(
        "窗口稳定性", self.stability_button, self.stability_label, self.stability_table)
    self.stability_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    self.fit_summary_row = FitSummaryRow(self.fit_table, self.ranking_table)
    self.residual_plot.setMinimumHeight(180)
    self.residual_plot.setMaximumHeight(300)
    diagnostic_page = page(self.fit_metrics, self.lifetime_label, self.fit_summary_row,
                           self.detail_source, self.detail_table, self.detail_warnings,
                           self.residual_plot, self.fit_amplitude_section,
                           self.fit_stability_section)
    self.fit_diagnostics_page = diagnostic_page
    results.addTab(scroll(diagnostic_page), "参数与诊断")
    for table in (self.fit_table, self.detail_table, self.ranking_table,
                  self.amplitude_table, self.stability_table):
        table.horizontalHeader().setMinimumSectionSize(90)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        table.horizontalHeader().resizeSection(0, 200)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    refresh_pending = False
    def refresh_result_tables():
        nonlocal refresh_pending
        refresh_pending = False
        if not isValid(self.fit_table):
            return
        for table in (self.fit_table, self.detail_table, self.ranking_table,
                      self.amplitude_table, self.stability_table):
            table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            populated = table.rowCount() > 0 and table.columnCount() > 0
            if populated:
                table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
                table.resizeColumnToContents(0)
                minimum = 140 if table is self.ranking_table else 180
                table.setColumnWidth(0, max(minimum, table.columnWidth(0)))
                if table is self.ranking_table:
                    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            parent = table.parentWidget()
            table.setVisible(populated and (parent not in (self.fit_amplitude_section,
                             self.fit_stability_section) or parent.isChecked()))
            height = (table.horizontalHeader().height() + 2 * table.frameWidth()
                      + sum(table.rowHeight(row) for row in range(min(table.rowCount(), 12))))
            table.setFixedHeight(height if populated else 0)
        self.fit_amplitude_section.setVisible(self.amplitude_table.rowCount() > 0)
        self.fit_summary_row.reflow()
    def queue_table_refresh(*_args):
        nonlocal refresh_pending
        if not refresh_pending:
            refresh_pending = True
            QTimer.singleShot(0, refresh_result_tables)
    for table in (self.fit_table, self.detail_table, self.ranking_table,
                  self.amplitude_table, self.stability_table):
        for signal in (table.model().rowsInserted, table.model().rowsRemoved,
                       table.model().columnsInserted, table.model().columnsRemoved,
                       table.model().modelReset, table.model().dataChanged):
            signal.connect(queue_table_refresh)
    self.fit_amplitude_section.toggled.connect(queue_table_refresh)
    self.fit_stability_section.toggled.connect(queue_table_refresh)
    queue_table_refresh()
    results.addTab(page(self.das_plot, self.residual_map), "DAS与残差热图")
    results.addTab(page(self.component_label, self.component_row, self.component_plot),
                   "组分贡献")
    results.addTab(self.formula_scroll, "公式")
    results.addTab(self.record_table, "历史记录")
    header = QHBoxLayout()
    header.setSpacing(8)
    header.addWidget(QLabel("结果显示范围"))
    for widget in (self.display_start, self.display_end):
        widget.setFixedWidth(170)
        header.addWidget(widget)
    header.addWidget(self.display_all_button)
    header.addStretch(1)
    fit_page.layout().addWidget(self.fit_source)
    self._fit_title_layout = FitTitleLayout(self.fit_source, fit_page)
    fit_page.layout().addLayout(header)
    fit_page.layout().addWidget(self.display_note)
    self.fit_result_combo = QComboBox()
    self.fit_result_combo.setMaximumWidth(300)
    self.fit_result_combo.currentIndexChanged.connect(self._select_batch_result)
    result_choice = QHBoxLayout()
    result_choice.addWidget(QLabel("参数与诊断模型"))
    result_choice.addWidget(self.fit_result_combo)
    result_choice.addStretch(1)
    fit_page.layout().addLayout(result_choice)
    fit_page.layout().addWidget(results, 1)
    fit_page.layout().addWidget(self.fit_export_bar)

    def update_task_controls():
        for view in (self.spectrum_view, self.kinetics_view):
            set_field_visible(
                view.display_form, 2,
                view.norm_combo.currentText() in ("指定波长", "指定位置"))
            family = view.dataset.family if view.dataset is not None else None
            unit = view.dataset.time_unit if view.dataset is not None else ""
            range_title = ("显示波长范围 (nm)" if view is self.spectrum_view else
                           f"显示时间范围 ({unit})" if unit else "显示时间范围")
            view.display_form.entries[0][0].setText(range_title)
            set_field_visible(view.display_form, 3, family in ("spectrum", "kinetics"))
        set_field_visible(self.kinetics_view.display_form, 5,
                          self.kinetics_view.axis_combo.currentText() == "piecewise")
        set_field_visible(self._heat_form, 3,
                          self.map_axis_combo.currentText() == "piecewise")
    self._update_task_controls = update_task_controls
    for combo in (self.spectrum_view.norm_combo, self.kinetics_view.norm_combo,
                  self.map_axis_combo, self.kinetics_view.axis_combo):
        combo.currentIndexChanged.connect(update_task_controls)

    def switch_task(index):
        self.analysis_parameters.setCurrentIndex(self.module_pages.index(self.tabs.widget(index)))
        self.parameter_tabs.setCurrentIndex(0)
        self.fit_actions.setVisible(self.module_pages.index(self.tabs.widget(index)) == 1)
        if hasattr(self, "chart_settings"):
            # Keep the right-side tools sized to their current content.
            self._fit_chart_settings()
        if hasattr(self, "chart_settings"):
            appearance = self.project.view.appearance
            page = str(self.module_pages.index(self.tabs.widget(index)))
            self.appearance_panel.set_state({**appearance, **appearance.get("pages", {}).get(page, {})})
            self._apply_appearance(appearance)
        update_task_controls()

    self.module_pages = [self.tabs.widget(index) for index in range(self.tabs.count())]
    self.tabs.currentChanged.connect(switch_task)
    self.map_axis_combo.currentIndexChanged.connect(
        lambda: self.map_axis_split.setVisible(
            self.map_axis_combo.currentText() == "piecewise"))
    self.map_axis_split.setVisible(self.map_axis_combo.currentText() == "piecewise")
    self.kinetics_view.axis_combo.currentIndexChanged.connect(
        lambda: self.kinetics_view.axis_split.setVisible(
            self.kinetics_view.axis_combo.currentText() == "piecewise"))
    self.kinetics_view.axis_split.hide()
    self.engine_combo.currentIndexChanged.connect(
        lambda: self.mixed_box.setVisible(self.engine_combo.currentText() == "数学组合模型"))
    self.mixed_box.setVisible(self.engine_combo.currentText() == "数学组合模型")
    switch_task(self.tabs.currentIndex())
    # Processing categories share the existing recipe editor and commands.
    recipe = self.recipe_panel
    recipe_layout = recipe.layout()
    step_box = recipe_layout.itemAt(1).widget()
    chirp_box = recipe_layout.itemAt(2).widget()
    drain(recipe_layout)
    recipe.notice.hide()
    processing_pages = []
    self.parameter_tabs.removeTab(1)
    groups = (
        ("基础", ("time_shift", "background", "sign_flip")),
        ("啁啾", ()),
        ("校正", ("pump_scatter", "wavelength")),
        ("筛选", ("cnr", "median", "smooth")),
    )
    from .recipe_panel import EDITABLE
    for title, kinds in groups:
        container = page()
        processing_pages.append(container)
        self.parameter_tabs.addTab(scroll(container), title)
    processing_pages[0].layout().addWidget(step_box)
    processing_pages[1].layout().addWidget(chirp_box)
    def processing_changed(index):
        if index in (1, 3, 4):
            kinds = groups[index - 1][1]
            processing_pages[index - 1].layout().addWidget(step_box)
            model = recipe.kind_combo.model()
            for row, kind in enumerate(EDITABLE):
                model.item(row).setEnabled(kind in kinds)
                recipe.kind_combo.view().setRowHidden(row, kind not in kinds)
            if EDITABLE[recipe.kind_combo.currentIndex()] not in kinds:
                recipe.kind_combo.setCurrentIndex(EDITABLE.index(kinds[0]))
    self.parameter_tabs.currentChanged.connect(processing_changed)
    for widget in self.findChildren(QLabel):
        widget.setWordWrap(widget.text() != "导出" and not widget.property("singleLine"))
    for form in self.findChildren(QFormLayout):
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    for form in self.findChildren(QFormLayout):
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
    # Reflow multi-control action rows in the narrow task dock.
    for row in self.parameter_tabs.findChildren(QHBoxLayout):
        if row.count() > 2:
            row.setDirection(QHBoxLayout.Direction.TopToBottom)
            row.setSpacing(8)
    for card in self.parameter_tabs.findChildren(QGroupBox):
        card.setProperty("compactTaskCard", True)
        if card.layout() is not None:
            card.layout().setContentsMargins(4, 4, 4, 4)
            card.layout().setSpacing(4)
    for form in self.parameter_tabs.findChildren(QFormLayout):
        form.setVerticalSpacing(4)
    for container in (fit_controls, compare_controls):
        container.layout().setContentsMargins(4, 4, 4, 4)
        container.layout().setSpacing(8)
    for label in (self.compare_view.source_note, self.compare_view.caption):
        label.setProperty("textRole", "helper")
    def fit_list(view):
        if not isValid(view):
            return
        count = min(3, max(1, view.count()))
        view.setFixedHeight(count * 28 + 2 * view.frameWidth())
    for view in (self.curve_list, self.compare_view.files):
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        view.setProperty("compactChoices", True)
        view.model().rowsInserted.connect(lambda *_args, view=view: fit_list(view))
        view.model().rowsRemoved.connect(lambda *_args, view=view: fit_list(view))
        view.model().modelReset.connect(lambda view=view: fit_list(view))
        fit_list(view)
    comparison = self.compare_view
    options = comparison.kind_combo.parentWidget().layout()
    options.setSpacing(4)
    for index in reversed(range(options.count())):
        if options.itemAt(index).spacerItem() is not None:
            options.takeAt(index)
    comparison.table.setFixedHeight(168)
    table_layout = comparison.table.parentWidget().layout()
    actions = table_layout.itemAt(1).layout()
    actions.removeWidget(comparison.default_button)
    for index in reversed(range(actions.count())):
        if actions.itemAt(index).spacerItem() is not None:
            actions.takeAt(index)
    actions.setDirection(QHBoxLayout.Direction.LeftToRight)
    table_layout.insertWidget(2, comparison.default_button)
    times = table_layout.itemAt(3).layout()
    time_label = times.itemAt(0).widget()
    drain(times)
    times.addWidget(time_label)
    times.addLayout(hbox(comparison.time_start, comparison.time_end))
    times.addWidget(comparison.auto_time_button)
    times.setSpacing(4)
    for spin in (comparison.time_start, comparison.time_end):
        spin.setProperty("rangePair", True)
    file_layout = comparison.files.parentWidget().layout()
    file_actions = file_layout.itemAt(1).layout()
    for index in reversed(range(file_actions.count())):
        if file_actions.itemAt(index).spacerItem() is not None:
            file_actions.takeAt(index)
    file_actions.setDirection(QHBoxLayout.Direction.LeftToRight)
    comparison.caption_row.setSpacing(4)
    for index in reversed(range(comparison.caption_row.count())):
        if comparison.caption_row.itemAt(index).spacerItem() is not None:
            comparison.caption_row.takeAt(index)
    # Keep the kinetic legend in reserved space above the plotting layout.
    kinetic_item = self.kinetics_view.plot.getPlotItem()
    legend = kinetic_item.legend
    legend.setParentItem(kinetic_item)
    legend.anchor((1, 0), (1, 0), offset=(-8, 0))
    def fit_kinetic_legend():
        height = legend.boundingRect().height() + 4 if legend.items else 1
        if kinetic_item.layout.getContentsMargins()[1] != height:
            kinetic_item.layout.setContentsMargins(1, height, 1, 1)
    legend.geometryChanged.connect(fit_kinetic_legend)
    fit_kinetic_legend()
    # Shrink parameter controls to the viewport rather than hiding their ends.
    for widget in self.parameter_tabs.findChildren(QWidget):
        widget.setMinimumWidth(0)
        policy = widget.sizePolicy()
        policy.setHorizontalPolicy(
            QSizePolicy.Policy.Preferred if isinstance(widget, QPushButton)
            else QSizePolicy.Policy.Ignored)
        widget.setSizePolicy(policy)
    for table in self.parameter_tabs.findChildren(QTableWidget):
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setDefaultSectionSize(28)
    for spin in self.findChildren(QDoubleSpinBox):
        spin.setMinimumWidth(0)
        spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    for widget in self.findChildren(QLabel):
        widget.setWordWrap(widget.text() != "导出" and not widget.property("singleLine"))
    for label in self.parameter_tabs.findChildren(QLabel):
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
    for layout in self.parameter_tabs.findChildren(QVBoxLayout):
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
    for form in self.parameter_tabs.findChildren(QFormLayout):
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
    for spin in (self.spectrum_view.preview_spin,
                 self.kinetics_view.preview_wavelength, self.kinetics_view.preview_time):
        spin.setMinimumWidth(140)
        spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    icons = Path(__file__).resolve().parents[1] / "resources" / "icons"
    for action, filename in (
        (self.new_action, "new_project.svg"), (self.open_action, "open_project.svg"),
        (self.save_action, "save_project.svg"), (self.import_action, "import_data.svg"),
        (self.undo_action, "undo.svg"), (self.redo_action, "redo.svg"),
    ):
        action.setIcon(QIcon(str(icons / filename)))
    module_icons = ("heatmap.svg", "fit_residual.svg", "math_analysis.svg",
                    "spectrum_extract.svg", "kinetics_extract.svg",
                    "multi_file_compare.svg", "export.svg")
    self.parameter_tabs.setObjectName("taskParameters")
    self.tabs.setObjectName("mainNavigation")
    self.parameter_tabs.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
    self.parameter_tabs.tabBar().setUsesScrollButtons(True)
    self.tabs.setIconSize(QSize(20, 20))
    self.tabs.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
    self.tabs.tabBar().setUsesScrollButtons(True)
    from PySide6.QtSvg import QSvgRenderer
    for index, filename in enumerate(module_icons):
        icon = QIcon(str(icons / filename))
        white_svg = (icons / filename).read_text(encoding="utf-8").replace("#243247", "#ffffff")
        selected = QPixmap(20, 20)
        selected.fill(Qt.GlobalColor.transparent)
        painter = QPainter(selected)
        QSvgRenderer(white_svg.encode()).render(painter)
        painter.end()
        icon.addPixmap(selected, QIcon.Mode.Selected, QIcon.State.Off)
        icon.addPixmap(selected, QIcon.Mode.Normal, QIcon.State.On)
        self.tabs.setTabIcon(index, icon)
    for toolbar in self.findChildren(QToolBar):
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setIconSize(QSize(20, 20))
        for action in toolbar.actions():
            if action.text() in ("刷新", "Refresh"):
                action.setIcon(QIcon(str(icons / "refresh.svg")))
    self.command_action = self._act("命令…", self.show_commands, "Ctrl+K")
    self.addAction(self.command_action)
    self.addAction(self._act("放大界面", lambda: self.scale_interface(0.1), "Ctrl+="))
    self.addAction(self._act("缩小界面", lambda: self.scale_interface(-0.1), "Ctrl+-"))
    self.addAction(self._act("重置界面缩放", lambda: self.scale_interface(), "Ctrl+0"))
    self.menuBar().actions()[-2].menu().addAction(self.command_action)
    self.undo_action.setToolTip("撤销 (Ctrl+Z)")
    self.redo_action.setToolTip("重做 (Ctrl+Shift+Z)")
    self.run_button.setToolTip("运行拟合 (Ctrl+R)")
    self.addAction(self._act("取消拟合", self.cancel_fit, "Ctrl+Shift+R"))
    self.addAction(self._act("图表与数据", self.show_appearance, "Ctrl+Shift+G"))
    self.clear_button.setToolTip("取消所有曲线的勾选")
    self.add_curve_button.setToolTip("将当前提取定义加入工程")
    self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    self.tree.customContextMenuRequested.connect(self._project_context_menu)
    self.tree_delete_action = self._act("删除选中项", self.delete_selected)
    self.tree_delete_action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
    delete_button = QPushButton("删除选中项")
    delete_button.setProperty("compact", True)
    delete_button.setIcon(self.tree_delete_action.icon())
    delete_button.clicked.connect(self.delete_selected)
    tree_layout = self.tree.parentWidget().layout()
    object_header = QHBoxLayout()
    object_header.setSpacing(8)
    object_title = QLabel(self.tree.headerItem().text(0))
    object_title.setProperty("textRole", "section")
    object_header.addWidget(object_title)
    object_header.addStretch(1)
    object_header.addWidget(delete_button)
    self.tree.setHeaderHidden(True)
    tree_layout.insertLayout(tree_layout.indexOf(self.tree), object_header)
    self.tree_delete_button = delete_button
    self.tree_delete_action.setShortcut("Delete")
    self.tree_delete_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
    self.tree.addAction(self.tree_delete_action)
    # Telemetry stays under the central page, spanning its available width.
    central = self.takeCentralWidget()
    central.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
    central.setMinimumHeight(160)
    telemetry = QWidget()
    telemetry_layout = QHBoxLayout(telemetry)
    telemetry_layout.setContentsMargins(8, 4, 8, 4)
    for widget in (self.cursor_label, self.unit_label, self.state_label, self.save_label):
        self.statusBar().removeWidget(widget)
        widget.setWordWrap(False)
        widget.show()
        telemetry_layout.addWidget(widget, 1 if widget is self.cursor_label else 0)
    telemetry.setObjectName("centralTelemetry")
    telemetry.setFixedHeight(26)
    telemetry.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    for label in telemetry.findChildren(QLabel):
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    center = page(central, telemetry)
    center.layout().setContentsMargins(0, 0, 0, 0)
    center.layout().setStretch(0, 1)
    self.tabs.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
    self.tabs.setMinimumHeight(160)
    self.chart_settings = QGroupBox("图表与数据")
    self.chart_settings.setCheckable(True)
    self.chart_settings.setChecked(False)
    bind_switch_card(self.chart_settings)
    self.chart_settings.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
    # One outer scroll area owns the task controls and both expandable tools.
    self.chart_settings_area = self.appearance_panel
    chart_layout = QVBoxLayout(self.chart_settings)
    chart_layout.setContentsMargins(8, 8, 8, 8)
    chart_layout.addWidget(self.appearance_panel)
    self.chart_settings_area.hide()
    bars = (self.heatmap_export_bar, self.fit_export_bar, self.math_view.export_bar,
            self.spectrum_view.export_bar, self.kinetics_view.export_bar,
            self.compare_view.export_bar, self.fit_export_bar)
    self.appearance_panel.export_button.clicked.connect(
        lambda: bars[self.module_pages.index(self.tabs.currentWidget())].export(
            self.appearance_panel.image_format.currentText().lower()))
    self.fit_export_bar.targets.update(self.point_filter.export_bar.targets)
    self.fit_export_bar.target_combo.addItems(list(self.point_filter.export_bar.targets))
    self.point_filter.export_bar.hide()
    self.export_settings = QGroupBox("导出")
    self.export_settings.setCheckable(True)
    self.export_settings.setChecked(False)
    bind_switch_card(self.export_settings)
    export_layout = QVBoxLayout(self.export_settings)
    export_layout.setContentsMargins(8, 8, 8, 8)
    self.export_stack = CurrentPageStack()
    for bar in dict.fromkeys(bars):
        old = bar.layout()
        while old.count():
            item = old.takeAt(0)
            if isinstance(item.widget(), QLabel) and item.widget() is not bar.message:
                item.widget().hide()
        from shiboken6 import delete
        delete(old)
        layout = QVBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(bar.target_combo, 0, Qt.AlignmentFlag.AlignLeft)
        buttons = QGridLayout()
        buttons.setSpacing(8)
        for index, button in enumerate(bar.buttons.values()):
            buttons.addWidget(button, index // 2, index % 2, Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(buttons)
        layout.addWidget(bar.message)
        self.export_stack.addWidget(bar)
    export_layout.addWidget(self.export_stack)
    self.export_stack.hide()
    self.export_settings.toggled.connect(self.export_stack.setVisible)
    panel = self.parameter_tabs.parentWidget()
    dock = panel.parentWidget()
    # Inner parameter tabs no longer own scrollbars.
    self.parameter_tabs.blockSignals(True)
    for index in range(self.parameter_tabs.count()):
        area = self.parameter_tabs.widget(index)
        title = self.parameter_tabs.tabText(index)
        content = area.takeWidget()
        self.parameter_tabs.removeTab(index)
        self.parameter_tabs.insertTab(index, content, title)
        area.deleteLater()
    for obsolete in self.parameter_tabs.findChildren(QScrollArea):
        leftover = obsolete.takeWidget()
        if leftover is not None:
            leftover.setParent(panel)
            leftover.hide()
        obsolete.hide()
        obsolete.setParent(None)
        obsolete.deleteLater()
    self.parameter_tabs.blockSignals(False)
    panel.layout().setAlignment(Qt.AlignmentFlag.AlignTop)
    panel.layout().addWidget(self.chart_settings)
    panel.layout().addWidget(self.export_settings)
    self.task_scroll = scroll(panel)
    dock.setWidget(self.task_scroll)
    self.task_scroll.viewport().setMinimumWidth(0)
    self.parameter_tabs.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def fit_chart_settings(*_args):
        expanded = self.chart_settings.isChecked()
        self.chart_settings_area.setVisible(expanded)
        if expanded:
            height = self.appearance_panel.fit_to_content()
            margins = self.chart_settings.contentsMargins()
            height += margins.top() + margins.bottom() + 16
        else:
            height = 36
        if self.chart_settings.height() != height:
            self.chart_settings.setFixedHeight(height)
        content = self.parameter_tabs.currentWidget()
        content.layout().activate() if content.layout() is not None else None
        height = content.sizeHint().height() + self.parameter_tabs.tabBar().sizeHint().height() + 4
        if self.parameter_tabs.height() != height:
            self.parameter_tabs.setFixedHeight(height)
        panel.layout().activate()
        panel.setMinimumHeight(panel.layout().totalSizeHint().height())
        self.export_stack.setCurrentWidget(bars[self.module_pages.index(self.tabs.currentWidget())])

    for index in range(self.appearance_panel.settings_tabs.count()):
        content = self.appearance_panel.settings_tabs.widget(index)
        content.heightChanged.connect(lambda: QTimer.singleShot(0, fit_chart_settings))
    self.appearance_panel.settings_tabs.currentChanged.connect(fit_chart_settings)
    self.chart_settings.toggled.connect(fit_chart_settings)
    self.export_settings.toggled.connect(fit_chart_settings)
    self.parameter_tabs.currentChanged.connect(fit_chart_settings)
    self.analysis_parameters.currentChanged.connect(fit_chart_settings)
    self._fit_chart_settings = fit_chart_settings
    self._layout_resize_filter = WindowLayoutFilter(self, fit_chart_settings)
    self.installEventFilter(self._layout_resize_filter)
    panel.installEventFilter(self._layout_resize_filter)
    self.chart_settings.setChecked(False)
    QTimer.singleShot(0, fit_chart_settings)
    self.setCentralWidget(center)
    self.statusBar().hide()
    self.tabs.blockSignals(True)
    for target, (logical, title) in enumerate((
        (0, "热图"), (3, "光谱提取"), (4, "动力学提取"),
        (1, "拟合与残差"), (2, "数学分析"), (5, "多文件"), (6, "导出")
    )):
        current = self.tabs.indexOf(self.module_pages[logical])
        self.tabs.tabBar().moveTab(current, target)
        self.tabs.setTabText(target, title)
    self.tabs.blockSignals(False)
    switch_task(self.tabs.currentIndex())
    primary = (self.run_button, self.math_view.run_button,
               self.recipe_panel.apply_step_button,
               self.point_filter.confirm_button, self.appearance_panel.export_button)
    ghost = (self.select_all_button, self.clear_button, self.display_all_button,
             self.compare_view.select_all_button, self.compare_view.clear_button,
             self.compare_view.auto_time_button, self.point_filter.undo_pending_button,
             self.point_filter.undo_exclusion_button)
    for button in self.findChildren(QPushButton):
        variant = "secondary"
        if button in primary:
            variant = "primary"
        elif button in ghost:
            variant = "ghost"
        elif any(word in button.text() for word in ("删除", "移除", "清除啁啾")):
            variant = "danger"
        button.setProperty("variant", variant)
        button.setAccessibleName(button.text())
    delete_button.setToolTip("删除当前选中项。曲线删除后可用 Ctrl+Z 恢复。")
    for table in self.findChildren(QTableWidget):
        table.verticalHeader().setDefaultSectionSize(28)
        table.setAlternatingRowColors(False)
    # Keep the multi-file table unchanged; extraction tables fill their own width.
    table = self.compare_view.table
    table.setProperty("compactTable", True)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setMinimumSectionSize(28)
    for column in range(table.columnCount()):
        item = table.horizontalHeaderItem(column)
        if item is not None and "终点" in item.text():
            item.setToolTip(item.text().replace("\n", ""))
            item.setText("终点")
    table.resizeColumnsToContents()
    for view in (self.spectrum_view, self.kinetics_view):
        table = view.table
        table.setProperty("extractionTable", True)
        table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        table.setShowGrid(True)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setMinimumSectionSize(28)
        table.horizontalHeader().setFixedHeight(32)
        table.verticalHeader().setDefaultSectionSize(30)
        table.verticalHeader().hide()
        for column in (1, 2):
            table.setItemDelegateForColumn(column, ExtractionNumberDelegate(table))
        table_box = table.parentWidget()
        table_box.setProperty("flatSection", True)
        table_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        table_box.layout().setAlignment(table, Qt.AlignmentFlag(0))
        table_box.layout().setContentsMargins(12, 12, 12, 12)
        table_box.layout().setSpacing(8)
        if view is self.kinetics_view:
            table.horizontalHeaderItem(1).setToolTip("起点 (nm)")
            table.horizontalHeaderItem(1).setText("起点")
        table.horizontalHeaderItem(2).setToolTip("终点（可留空）")
        table.horizontalHeaderItem(2).setText("终点")
    for index in range(self.analysis_parameters.count()):
        widget = self.analysis_parameters.widget(index)
        if widget.layout() is not None:
            widget.layout().setContentsMargins(12, 12, 12, 12)
            widget.layout().setSpacing(12)
    for card in self.parameter_tabs.findChildren(QGroupBox):
        if card.layout() is not None and not card.property("flatSection"):
            card.layout().setContentsMargins(14, 14, 14, 14)
            card.layout().setSpacing(12)
    for card in self.parameter_tabs.findChildren(QGroupBox):
        if card.property("flatSection"):
            title = QLabel(card.title())
            title.setProperty("textRole", "section")
            title.setWordWrap(True)
            card.setTitle("")
            card.layout().insertWidget(0, title)
    def fit_recipe_fields(*_args):
        stack = self.recipe_panel.stack
        stack.setFixedHeight(max(0, stack.currentWidget().sizeHint().height()))
    self.recipe_panel.stack.currentChanged.connect(fit_recipe_fields)
    fit_recipe_fields()
    time_row = fit_form.getWidgetPosition(self.window_start)[0]
    fit_form.takeRow(self.window_end)
    fit_form.takeRow(self.window_start)
    fit_times = QGridLayout()
    fit_times.setHorizontalSpacing(12)
    fit_times.setVerticalSpacing(4)
    for column, (label, spin) in enumerate(((self.window_start_label, self.window_start),
                                           (self.window_end_label, self.window_end))):
        fit_times.addWidget(label, 0, column)
        spin.setProperty("rangePair", True)
        fit_times.addWidget(spin, 1, column)
        fit_times.setColumnStretch(column, 1)
    fit_form.insertRow(time_row, fit_times)
    for spin in self.findChildren(QAbstractSpinBox):
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        locale = spin.locale()
        locale.setNumberOptions(locale.numberOptions() | QLocale.NumberOption.OmitGroupSeparator)
        spin.setLocale(locale)
    for row in self.parameter_tabs.findChildren(QHBoxLayout):
        row.setSpacing(12 if any(isinstance(row.itemAt(i).widget(), QAbstractSpinBox) for i in range(row.count())) else 8)
    for button in self.parameter_tabs.findChildren(QPushButton):
        button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    for form in self.parameter_tabs.findChildren(QFormLayout):
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
    for combo, form in ((self.map_axis_combo, self._heat_form),
                        (self.map_quality_combo, self._heat_form),
                        (self.map_norm_combo, self._heat_form),
                        (self.kinetics_view.axis_combo, self.kinetics_view.display_form)):
        choice = ChoiceButtons(combo)
        for _label, widgets in form.entries:
            for index, widget in enumerate(widgets):
                if widget is combo:
                    widgets[index] = choice
    from PySide6.QtWidgets import QDockWidget
    project_dock = self.findChildren(QDockWidget)[0]
    project_dock.setObjectName("projectDock")
    project_dock.widget().setObjectName("projectBrowser")
    for spin in (self.display_start, self.display_end):
        spin.setFixedWidth(170)
        spin.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    from .token_widgets import install_token_widgets
    install_token_widgets(self)
    self.resize(1500, 950)

class WindowLayoutFilter(QObject):
    def __init__(self, window, update):
        super().__init__(window)
        self.update = update
        self.window = window

    def resize_docks(self):
        if hasattr(self.window, "_responsive_layout"):
            self.window._responsive_layout.update()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            if watched is self.window:
                self.resize_docks()
            QTimer.singleShot(0, self.update)
        elif event.type() == QEvent.Type.LayoutRequest:
            QTimer.singleShot(0, self.update)
        return False


def build_qss(scale: float) -> str:
    from .theme import build_qss as token_qss
    return token_qss(scale)
