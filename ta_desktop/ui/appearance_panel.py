"""图表外观与 ASE 色板库；只改显示，不进入拟合输入签名。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal, Qt, QSize
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDoubleSpinBox, QCheckBox, QColorDialog, QComboBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget, QTabWidget, QGridLayout, QSizePolicy, QStyle, QLayout)

from ..core.ase_palettes import load_library, parse_ase, save_palette
from .colormaps import DEFAULT_HEATMAP_PALETTE
from .theme import token, number

DEFAULT_APPEARANCE = {
    "purpose": "投稿图", "plot_style": "原始样式", "curve_palette": "分类配色",
    "heatmap_palette": DEFAULT_HEATMAP_PALETTE, "custom_color": token("data-color-1"), "line_width": number("chart-line-width"),
    "point_size": number("chart-marker-size"), "card_width": 900, "font_size": number("font-size-body"), "font_title": number("font-size-title"),
    "font_ticks": number("font-size-aux"), "font_axes": number("font-size-body"), "font_legend": number("font-size-aux"), "legend_columns": 0,
    "grid": False, "caption": True, "caption_text": "", "image_format": "PNG",
}
BUILTIN_PALETTES = (DEFAULT_HEATMAP_PALETTE, "viridis", "plasma", "inferno", "magma", "cividis", "gray", "自定义")


class ResponsiveFields(QWidget):
    heightChanged = Signal()
    """Reflow labelled controls using the actual width of the settings page."""

    def __init__(self, fields):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(4, 4, 4, 4)
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(4)
        self.cards = []
        self.full_rows = set()
        self.optional_cards = {}
        self.columns = 0
        for label, control in fields:
            card = QWidget()
            card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            row = QVBoxLayout(card)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            row.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            if label:
                caption = QLabel(label)
                caption.setWordWrap(False)
                caption.setProperty("settingLabel", True)
                caption.setFixedWidth(100)
                row.addWidget(caption)
            if isinstance(control, QPushButton):
                control.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            if isinstance(control, QComboBox):
                control.setMaximumWidth(180)
            elif isinstance(control, QSpinBox):
                control.setMaximumWidth(90)
                control.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(control)
            if isinstance(control, QPushButton):
                row.addStretch(1)
            self.cards.append(card)
            if not label and isinstance(control, QLabel):
                self.optional_cards[card] = control
            if isinstance(control, QPlainTextEdit) or label == "自定义颜色":
                self.full_rows.add(card)
        self.reflow(1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Minimum hints include the final font, stylesheet padding and button text.
        required = 280
        columns = max(1, min(4, (event.size().width() + 16) // (required + 16)))
        self.reflow(columns)

    def reflow(self, columns):
        self.columns = columns
        while self.grid.count():
            self.grid.takeAt(0)
        for column in range(4):
            self.grid.setColumnStretch(column, 0)
        row = column = 0
        available = max(1, (self.width() - 8 - 16 * (columns - 1)) // columns)
        for card in self.cards:
            for caption in card.findChildren(QLabel):
                if caption.property("settingLabel"):
                    caption.setFixedWidth(max(100, caption.fontMetrics().horizontalAdvance(caption.text()) + 4))
            visible = card not in self.optional_cards or bool(self.optional_cards[card].text())
            card.setVisible(visible)
            if not visible:
                continue
            span = columns if card in self.full_rows else min(columns, max(1, (card.minimumSizeHint().width() + available - 1) // available))
            if column + span > columns:
                row += 1
                column = 0
            self.grid.addWidget(card, row, column, 1, span)
            column += span
            if column == columns:
                row += 1
                column = 0
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.updateGeometry()
        self.heightChanged.emit()

    def content_height(self):
        heights = {}
        for index in range(self.grid.count()):
            item = self.grid.itemAt(index)
            row, column, row_span, column_span = self.grid.getItemPosition(index)
            card = item.widget()
            layout = card.layout()
            heights[row] = max(heights.get(row, 0), layout.totalSizeHint().height())
        margins = self.grid.contentsMargins()
        return (margins.top() + margins.bottom() + sum(heights.values())
                + max(0, len(heights) - 1) * self.grid.verticalSpacing())


class AppearancePanel(QWidget):
    changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loading = False
        self.purpose = QComboBox()
        self.purpose.addItems(("投稿图", "投影展示"))
        self.plot_style = QComboBox()
        self.plot_style.addItems(("原始样式", "折线", "散点", "点线"))
        self.curve_palette = QComboBox()
        self.heatmap_palette = QComboBox()
        self.custom_color = QLineEdit(DEFAULT_APPEARANCE["custom_color"])
        self.custom_color.setMinimumWidth(110)
        self.custom_color.setMaximumWidth(140)
        self.custom_button = QPushButton("自定义取色")
        self.line_width = QDoubleSpinBox()
        self.line_width.setDecimals(2)
        self.point_size = QDoubleSpinBox()
        self.point_size.setDecimals(2)
        self.card_width = QSpinBox()
        self.font_title = QSpinBox()
        self.font_ticks = QSpinBox()
        self.font_axes = QSpinBox()
        self.font_legend = QSpinBox()
        self.legend_columns = QSpinBox()
        for widget, low, high in ((self.line_width, 1, 10), (self.point_size, 1, 20),
                                  (self.card_width, 320, 3000), (self.font_title, 8, 48),
                                  (self.font_ticks, 8, 48), (self.font_axes, 8, 48),
                                  (self.font_legend, 8, 48), (self.legend_columns, 0, 12)):
            widget.setRange(low, high)
        self.grid = QCheckBox("显示网格")
        self.caption = QCheckBox("显示图下说明")
        self.caption_text = QPlainTextEdit()
        self.caption_text.setPlaceholderText("例如：Pump 400 nm；激发功率 0.5 mW；双指数拟合。")
        self.caption_text.setMaximumHeight(56)
        self.import_button = QPushButton("导入 ASE 色板…")
        self.library_note = QLabel("")
        self.image_format = QComboBox()
        self.image_format.addItems(("PNG", "SVG"))
        self.export_button = QPushButton("导出当前图")
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setObjectName("sidebarAppearance")
        custom = QWidget()
        custom_layout = QVBoxLayout(custom)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        custom_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.custom_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        custom_layout.addWidget(self.custom_color)
        custom_layout.addWidget(self.custom_button)
        groups = (
            ("配色与线条", (
                ("曲线配色", self.curve_palette), ("热图配色", self.heatmap_palette),
                ("本地色板", self.import_button), ("绘图样式", self.plot_style),
                ("线宽", self.line_width), ("点大小", self.point_size),
                ("自定义颜色", custom), ("", self.library_note))),
            ("字号与布局", (
                ("标题字号", self.font_title), ("刻度数字字号", self.font_ticks),
                ("坐标标签字号", self.font_axes), ("图例字号", self.font_legend),
                ("图例列数（0 为自动）", self.legend_columns),
                ("图像宽度", self.card_width), ("", self.grid))),
            ("图注与导出", (
                ("图像用途", self.purpose), ("图片格式", self.image_format),
                ("图注", self.caption_text), ("", self.caption),
                ("", self.export_button))),
        )
        for title, fields in groups:
            self.settings_tabs.addTab(ResponsiveFields(fields), title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.settings_tabs.setMaximumWidth(16777215)
        self.section_combo = QComboBox()
        self.section_combo.addItems([self.settings_tabs.tabText(i)
                                     for i in range(self.settings_tabs.count())])
        self.settings_tabs.tabBar().hide()
        self.section_combo.currentIndexChanged.connect(self.settings_tabs.setCurrentIndex)
        self.settings_tabs.currentChanged.connect(self.section_combo.setCurrentIndex)
        layout.addWidget(self.section_combo)
        layout.addWidget(self.settings_tabs)

        self.image_format.currentTextChanged.connect(self._emit)
        self._reload_library()
        self.set_state(DEFAULT_APPEARANCE)
        self.custom_button.clicked.connect(self._pick_color)
        self.import_button.clicked.connect(self._import_ase)
        self.purpose.currentTextChanged.connect(self._purpose_changed)
        for widget in (self.plot_style, self.curve_palette, self.heatmap_palette):
            widget.currentTextChanged.connect(self._emit)
        for widget in (self.grid, self.caption):
            widget.toggled.connect(self._emit)
        for widget in (self.line_width, self.point_size, self.card_width, self.font_title,
                       self.font_ticks, self.font_axes, self.font_legend, self.legend_columns):
            widget.valueChanged.connect(self._emit)
        self.custom_color.textChanged.connect(self._emit)
        self.caption_text.textChanged.connect(self._emit)

    def fit_to_content(self):
        page = self.settings_tabs.currentWidget()
        chrome = 0
        chrome += 2 * self.settings_tabs.style().pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth)
        height = page.content_height() + chrome
        if self.settings_tabs.height() != height:
            self.settings_tabs.setFixedHeight(height)
        self.updateGeometry()
        return height + self.section_combo.sizeHint().height() + self.layout().spacing()

    def sizeHint(self):
        return QSize(super().sizeHint().width(), self.settings_tabs.height())

    def minimumSizeHint(self):
        return QSize(0, self.settings_tabs.height())

    def hasHeightForWidth(self):
        return False

    def _reload_library(self):
        names = list(BUILTIN_PALETTES)
        for name, colors in load_library().items():
            if colors and name not in names:
                names.append(name)
        self.curve_palette.clear()
        self.curve_palette.addItems(["分类配色", *names])
        self.heatmap_palette.clear()
        self.heatmap_palette.addItems(names)

    def set_state(self, state):
        self._loading = True
        values = {**DEFAULT_APPEARANCE, **state}
        for widget, key in ((self.purpose, "purpose"), (self.plot_style, "plot_style"),
                            (self.curve_palette, "curve_palette"),
                            (self.heatmap_palette, "heatmap_palette")):
            widget.setCurrentText(values[key])
        self.custom_color.setText(values["custom_color"])
        for widget, key in ((self.line_width, "line_width"), (self.point_size, "point_size"),
                            (self.card_width, "card_width"), (self.font_title, "font_title"),
                            (self.font_ticks, "font_ticks"), (self.font_axes, "font_axes"),
                            (self.font_legend, "font_legend"),
                            (self.legend_columns, "legend_columns")):
            widget.setValue(float(values[key]) if isinstance(widget, QDoubleSpinBox) else int(values[key]))
        self.grid.setChecked(bool(values["grid"]))
        self.caption.setChecked(bool(values["caption"]))
        self.caption_text.setPlainText(values.get("caption_text", ""))
        self.image_format.setCurrentText(values.get("image_format", "PNG"))
        self._loading = False

    def state(self):
        return {
            "image_format": self.image_format.currentText(),
            "purpose": self.purpose.currentText(), "plot_style": self.plot_style.currentText(),
            "curve_palette": self.curve_palette.currentText(),
            "heatmap_palette": self.heatmap_palette.currentText(),
            "custom_color": self.custom_color.text().strip() or DEFAULT_APPEARANCE["custom_color"],
            "line_width": self.line_width.value(), "point_size": self.point_size.value(),
            "card_width": self.card_width.value(),
            "font_title": self.font_title.value(), "font_ticks": self.font_ticks.value(),
            "font_axes": self.font_axes.value(), "font_legend": self.font_legend.value(),
            "legend_columns": self.legend_columns.value(), "grid": self.grid.isChecked(),
            "caption": self.caption.isChecked(),
            "caption_text": self.caption_text.toPlainText().strip(),
        }

    def _emit(self, *_args):
        if not self._loading:
            self.changed.emit(self.state())

    def _purpose_changed(self, purpose):
        if self._loading:
            return
        values = self.state()
        if purpose == "投影展示":
            values.update(font_title=24, font_ticks=16, font_axes=20,
                          font_legend=18, line_width=3, point_size=8)
        else:
            for key in ("font_title", "font_ticks", "font_axes", "font_legend",
                        "line_width", "point_size"):
                values[key] = DEFAULT_APPEARANCE[key]
        self.set_state(values)
        self._emit()

    def _pick_color(self):
        color = QColorDialog.getColor(QColor(self.custom_color.text()), self, "选择曲线颜色")
        if color.isValid():
            self.custom_color.setText(color.name())

    @staticmethod
    def _available_name(name: str) -> str:
        used = set(BUILTIN_PALETTES) | set(load_library())
        candidate, index = name, 2
        while candidate in used:
            candidate = f"{name} ({index})"
            index += 1
        return candidate

    def _import_ase(self):
        name = QFileDialog.getOpenFileName(self, "导入 ASE 色板", "", "Adobe 色板 (*.ase)")[0]
        if not name:
            return
        try:
            colors = parse_ase(Path(name).read_bytes())
            palette_name = self._available_name(Path(name).stem)
            save_palette(palette_name, colors)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "色板导入失败", str(exc))
            return
        self._reload_library()
        self.curve_palette.setCurrentText(palette_name)
        self.heatmap_palette.setCurrentText(palette_name)
        self.library_note.setText(f"已导入 {palette_name}：{len(colors)} 色")
        page = self.settings_tabs.widget(0)
        page.reflow(page.columns)
        self._emit()
