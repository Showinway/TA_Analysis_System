"""Apply component token properties after legacy controls have been assembled."""
from PySide6.QtCore import Qt, QObject, QEvent, QSize, QTimer
from PySide6.QtGui import QColor, QPixmap, QPainter
from PySide6.QtWidgets import QAbstractSpinBox, QAbstractItemView, QComboBox, QDockWidget, QGraphicsOpacityEffect, QGroupBox, QVBoxLayout, QLabel, QFormLayout, QScrollArea, QLayout, QLineEdit, QPushButton, QToolButton, QCheckBox, QRadioButton, QSizePolicy, QSplitter, QTabWidget, QTableWidget, QToolBar, QWidget
from .theme import token, number, font, icon, NumericDelegate
from .project_tree import ProjectTree
from .responsive_layout import ResponsiveLayout

class DisabledOpacity(QObject):

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.EnabledChange:
            parent = widget.parentWidget()
            if widget.isEnabled():
                widget.setGraphicsEffect(None)
            else:
                effect = QGraphicsOpacityEffect(widget)
                effect.setOpacity(number('opacity-disabled'))
                widget.setGraphicsEffect(effect)
        return False

def install_token_widgets(window):
    window._disabled_opacity = DisabledOpacity(window)
    for widget in window.findChildren(QWidget):
        if isinstance(widget, (QAbstractSpinBox, QComboBox, QLineEdit, QPushButton, QToolButton, QCheckBox, QRadioButton)) and (not isinstance(widget.parentWidget(), QAbstractSpinBox)):
            widget.installEventFilter(window._disabled_opacity)
            window._disabled_opacity.eventFilter(widget, QEvent(QEvent.Type.EnabledChange))
        if isinstance(widget, QAbstractSpinBox):
            widget.setAlignment(Qt.AlignmentFlag.AlignRight)
            widget.setMinimumWidth(0)
            widget.setFont(font('control', mono=True, weight='medium'))
        if isinstance(widget, QPushButton):
            widget.setIconSize(QSize(round(number('size-icon-md')), round(number('size-icon-md'))))
        if isinstance(widget, QTableWidget):
            widget.verticalHeader().setDefaultSectionSize(round(number('table-row-height')))
            widget.horizontalHeader().setFixedHeight(round(number('table-header-height')))
            widget.setItemDelegate(NumericDelegate(widget))
        if isinstance(widget, QSplitter):
            widget.setHandleWidth(round(number('layout-splitter-size')))
        if isinstance(widget, QTabWidget):
            widget.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
            widget.tabBar().setUsesScrollButtons(True)
        if widget.layout() is not None:
            layout = widget.layout()
            if isinstance(layout, QLayout):
                spacing = layout.spacing()
                allowed = (0, 4, 8, 12, 16, 24, 32, 40, 48)
                if spacing >= 0:
                    layout.setSpacing(min(allowed, key=lambda value: abs(value - spacing)))
                margins = layout.contentsMargins()
                layout.setContentsMargins(*(min(allowed, key=lambda value: abs(value - v)) for v in (margins.left(), margins.top(), margins.right(), margins.bottom())))
    docks = window.findChildren(QDockWidget)
    for dock in docks:
        dock.widget().layout().setContentsMargins(12, 12, 12, 12) if dock.widget().layout() else None
    window.centralWidget().setMinimumWidth(round(number('layout-workspace-min-width')))
    window.task_scroll.setObjectName('taskScroll')
    panel = window.task_scroll.widget()
    panel.setObjectName('inspectorPanel')
    panel.layout().setContentsMargins(12, 12, 12, 12)
    panel.layout().setSpacing(12)
    for index in range(window.analysis_parameters.count()):
        page = window.analysis_parameters.widget(index)
        if page.layout() is not None:
            page.layout().setContentsMargins(0, 0, 0, 0)
    for group in window.parameter_tabs.findChildren(QGroupBox):
        if group.layout() is not None and (not group.findChildren(QTableWidget)):
            group.layout().setContentsMargins(0, 0, 0, 0)
    window.inspector_object = QLabel('')
    window.inspector_object.setWordWrap(True)
    window.inspector_object.setProperty('textRole', 'helper')
    inspector_root = QWidget()
    inspector_root.setObjectName('inspectorPanel')
    inspector_layout = QVBoxLayout(inspector_root)
    inspector_layout.setContentsMargins(0, 0, 0, 0)
    inspector_layout.setSpacing(0)
    window.inspector_object.setContentsMargins(12, 12, 12, 0)
    window.inspector_object.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    inspector_layout.addWidget(window.inspector_object)
    inspector_layout.addWidget(window.task_scroll, 1)
    docks[1].setWidget(inspector_root)
    browser = window.tree.parentWidget()
    window.tree_selection_label = QLabel('')
    window.tree_selection_label.setProperty('textRole', 'helper')
    browser.layout().insertWidget(browser.layout().indexOf(window.tree), window.tree_selection_label)
    window.data_card.setProperty('objectCard', True)
    for form in window.data_card.findChildren(QFormLayout):
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
    project_scroll = QScrollArea()
    project_scroll.setWidgetResizable(True)
    project_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    project_scroll.setObjectName('projectBrowser')
    browser.setMinimumWidth(0)
    browser.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    project_scroll.setWidget(browser)
    docks[0].setWidget(project_scroll)
    window.project_scroll = project_scroll
    window.project_tree = ProjectTree(window)
    window.tree.setMinimumWidth(0)
    telemetry = window.findChild(QWidget, 'centralTelemetry')
    if telemetry is not None:
        telemetry.hide()
    bar = window.statusBar()
    bar.show()
    bar.setSizeGripEnabled(False)
    bar.setFixedHeight(round(number('layout-statusbar-height')))
    window.file_status = QLabel('')
    window.file_status.setProperty('textRole', 'helper')
    window.file_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    bar.addWidget(window.file_status, 1)
    for label in (window.cursor_label, window.unit_label, window.state_label, window.save_label):
        label.setParent(bar)
        label.setProperty('textRole', 'helper')
        label.show()
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar.addPermanentWidget(label, 1)
    for toolbar in window.findChildren(QToolBar):
        toolbar.setFixedHeight(round(number('layout-topbar-height')))
        toolbar.setIconSize(QSize(round(number('size-icon-md')), round(number('size-icon-md'))))
    from pathlib import Path
    icons = Path(__file__).resolve().parents[1] / 'resources/icons'
    for index in range(window.tabs.count()):
        mapping = ('heatmap.svg', 'spectrum_extract.svg', 'kinetics_extract.svg', 'fit_residual.svg', 'math_analysis.svg', 'multi_file_compare.svg', 'export.svg')
        name = mapping[index]
        if (icons / name).exists():
            normal = icon(name, size='size-icon-lg')
            active = icon(name, 'color-text-accent', 'size-icon-lg')
            normal.addPixmap(active.pixmap(20, 20), normal.Mode.Selected, normal.State.Off)
            normal.addPixmap(active.pixmap(20, 20), normal.Mode.Normal, normal.State.On)
            window.tabs.setTabIcon(index, normal)
    for action, filename in ((window.new_action, 'new_project.svg'), (window.open_action, 'open_project.svg'), (window.save_action, 'save_project.svg'), (window.import_action, 'import_data.svg'), (window.undo_action, 'undo.svg'), (window.redo_action, 'redo.svg')):
        action.setIcon(icon(filename))
    for toolbar in window.findChildren(QToolBar):
        for action in toolbar.actions():
            if action.text() in ('刷新', 'Refresh'):
                action.setIcon(icon('refresh.svg'))
    from .import_queue import ImportQueue
    window.import_queue = ImportQueue(window)
    window._responsive_layout = ResponsiveLayout(window)
    window.math_view.finished.connect(lambda: window._apply_appearance(window.project.view.appearance))
    window._fit_chart_settings()
