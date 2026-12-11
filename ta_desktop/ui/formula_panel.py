"""公式显示与复制（范围表 46）：LaTeX 源码与透明高清公式图片写入剪贴板。

剪贴板写入失败时改为导出文件；公式无法渲染时给出原因，LaTeX 源码仍可复制与导出。
"""
from __future__ import annotations

import io
import re
from .theme import token, number
from pathlib import Path

from PySide6.QtGui import QGuiApplication, QImage, QPixmap, QPainter
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QSizePolicy, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                               QWidget)

RENDER_DPI = 400
RENDER_FONT_SIZE = 18
RENDER_COLOR = "#111"


def render_formula_png(latex: str, *, dpi: int = RENDER_DPI, color: str = RENDER_COLOR) -> bytes:
    """把 LaTeX 渲染成透明底、深色字的高清 PNG；解析不了时抛异常。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 2), dpi=dpi)
    FigureCanvasAgg(figure)
    figure.patch.set_alpha(0.0)
    figure.text(0.5, 0.5, f"${latex}$", fontsize=RENDER_FONT_SIZE, color=color,
                ha="center", va="center")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, transparent=True,
                   bbox_inches="tight", pad_inches=0.1)
    return buffer.getvalue()


def formula_terms(latex):
    """Break only between top-level terms, never inside an exponent or fraction."""
    terms = []
    for section in re.split(r",\\(?:q?quad)\s*", latex):
        start = depth = 0
        for index, character in enumerate(section):
            if character in "{([":
                depth += 1
            elif character in "})]":
                depth -= 1
            elif (character in "+-" and depth == 0 and index > start
                  and not (section[index - 1] in "eE" and section[index + 1:index + 2].isdigit())):
                terms.append(section[start:index])
                start = index
        terms.append(section[start:])
        terms.append(None)
    return terms[:-1]


class FormulaImage(QLabel):
    """Display readable formula lines independently of the original export image."""

    def __init__(self):
        super().__init__()
        self.source = QPixmap()
        self.latex = ""
        self._images = {}
        self._last_width = None
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_image()

    def _display_pixmap(self, latex):
        if latex not in self._images:
            source = QPixmap.fromImage(QImage.fromData(render_formula_png(latex, color=token("color-text")), "PNG"))
            self._images[latex] = source.scaledToWidth(
                max(1, round(source.width() * 72 / RENDER_DPI * number("font-size-title") / RENDER_FONT_SIZE)),
                Qt.TransformationMode.SmoothTransformation)
        return self._images[latex]

    def update_image(self):
        width = max(1, self.width())
        if self.source.isNull() or not self.latex or width == self._last_width:
            return
        self._last_width = width
        lines = []
        current = ""
        display_latex = re.sub(r"(?<![a-zA-Z])([0-9]+(?:\.[0-9]+)?)[eE]([+-]?[0-9]+)",
                               lambda match: match[1] + r"\times10^{" + match[2] + "}", self.latex)
        for term in formula_terms(display_latex):
            if term is None:
                if current:
                    lines.append(current)
                current = ""
                continue
            if current and self._display_pixmap(current + term).width() > width:
                lines.append(current)
                current = term
            else:
                current += term
        if current:
            lines.append(current)
        images = [self._display_pixmap(line) for line in lines]
        if not images:
            return
        gap = 8
        image = QPixmap(max(part.width() for part in images),
                        sum(part.height() for part in images) + gap * (len(images) - 1))
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        top = 0
        for part in images:
            painter.drawPixmap(0, top, part)
            top += part.height() + gap
        painter.end()
        self.setPixmap(image)
        self.setFixedHeight(image.height())
        self.display_lines = lines


class FormulaPanel(QWidget):
    """一组公式：每条给渲染图与「复制 LaTeX / 复制图片 / 导出文件」三个动作。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("fitFormulaPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"QWidget#fitFormulaPanel {{ background: {token('color-surface')}; }}")
        self.items: list[dict] = []
        self.last_export: Path | None = None
        self.layout_ = QVBoxLayout(self)
        self.layout_.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.layout_.setSpacing(12)
        self.status = QLabel("")
        self.status.setWordWrap(True)

    def _drop(self, item) -> None:
        widget = item.widget()
        if widget is not None:
            if widget is not self.status:
                widget.hide()
                widget.deleteLater()
            return
        layout = item.layout()
        if layout is not None:
            while layout.count():
                self._drop(layout.takeAt(0))

    def clear(self) -> None:
        self.items = []
        while self.layout_.count():
            self._drop(self.layout_.takeAt(0))

    def set_formulas(self, items: list[dict]) -> None:
        self.clear()
        self.items = [dict(item) for item in items]
        previous = None
        for index, item in enumerate(self.items):
            if item["title"] != previous:
                title = QLabel(item["title"])
                title.setProperty("textRole", "section")
                self.layout_.addWidget(title)
                previous = item["title"]
            row = QHBoxLayout()
            image = FormulaImage()
            image.setWordWrap(True)
            try:
                item["png"] = render_formula_png(item["latex"])
                image.source = QPixmap.fromImage(QImage.fromData(item["png"], "PNG"))
                image.latex = item["latex"]
                if image.source.isNull():
                    raise ValueError("公式 PNG 无法解码")
                image.update_image()
            except Exception as exc:  # noqa: BLE001 - 渲染失败只影响图片，源码仍可用
                item["png"] = None
                image.setText(f"公式图片生成失败：{exc}\n{item['latex']}")
            row.addWidget(image, 1)
            buttons = QVBoxLayout()
            buttons.setAlignment(Qt.AlignmentFlag.AlignTop)
            buttons.setSpacing(8)
            for text, slot in (("复制 LaTeX", self.copy_latex), ("复制图片", self.copy_image),
                               ("导出文件", self.export_files)):
                button = QPushButton(text)
                button.clicked.connect(lambda _checked=False, index=index, slot=slot: slot(index))
                button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
                buttons.addWidget(button)
            row.addLayout(buttons)
            self.layout_.addLayout(row)
        self.layout_.addWidget(self.status)

    # ---------- 动作 ----------

    def _fallback_folder(self) -> Path | None:
        folder = QFileDialog.getExistingDirectory(self, "剪贴板不可用，导出公式文件")
        return Path(folder) if folder else None

    def copy_latex(self, index: int) -> bool:
        latex = self.items[index]["latex"]
        clipboard = QGuiApplication.clipboard()
        clipboard.setText(latex)
        if clipboard.text() == latex:
            self.status.setText("已复制 LaTeX 源码")
            return True
        return self._fallback_export(index)

    def copy_image(self, index: int) -> bool:
        item = self.items[index]
        if item.get("png") is None:
            try:
                item["png"] = render_formula_png(item["latex"])
            except Exception as exc:  # noqa: BLE001
                self.status.setText(f"公式图片生成失败：{exc}")
                return False
        image = QImage.fromData(item["png"], "PNG")
        clipboard = QGuiApplication.clipboard()
        clipboard.setImage(image)
        copied = clipboard.image()
        if not copied.isNull() and copied.size() == image.size():
            self.status.setText("已复制高清公式图片")
            return True
        return self._fallback_export(index)

    def _fallback_export(self, index: int) -> bool:
        folder = self._fallback_folder()
        if folder is None:
            self.status.setText("剪贴板不可用，且未选择导出文件夹")
            return False
        written = self.export_files(index, folder)
        self.status.setText("剪贴板受限，已导出：" + "、".join(path.name for path in written))
        return True

    def export_files(self, index: int, folder: Path | None = None) -> list[Path]:
        """把一条公式的 LaTeX 源码与图片写进文件夹；图片渲染不了时只写源码。"""
        folder = Path(folder) if folder is not None else self._fallback_folder()
        if folder is None:
            return []
        folder.mkdir(parents=True, exist_ok=True)
        item = self.items[index]
        written = [folder / f"formula-{index + 1}.tex"]
        written[0].write_text(item["latex"], encoding="utf-8")
        png = item.get("png")
        if png is None:
            try:
                png = item["png"] = render_formula_png(item["latex"])
            except Exception:  # noqa: BLE001
                png = None
        if png is not None:
            image_path = folder / f"formula-{index + 1}.png"
            image_path.write_bytes(png)
            written.append(image_path)
        self.last_export = written[0]
        self.status.setText("已导出：" + "、".join(path.name for path in written))
        return written
