"""图表导出条（范围表 28、40）：PNG／SVG 出图，CSV／TXT 导出当前显示的数据。

数据取自导出那一刻画在图上的内容，所以显示范围、归一化与选中的历史记录怎么变，
导出就跟着变；出图把来源写进图下方的说明行，坐标、单位与图例由图本身带出。
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgGenerator, QSvgRenderer
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGraphicsView, QHBoxLayout, QLabel,
                               QPushButton, QWidget)
from pyqtgraph.graphicsItems.NonUniformImage import NonUniformImage

from ..services import image_scale, plot_data_text, plot_export_filename

CAPTION_HEIGHT = 22
FORMATS = (("png", "Export PNG"), ("svg", "Export SVG"), ("csv", "Export CSV"), ("txt", "Export TXT"))


@dataclass
class ExportSpec:
    """一次导出的全部内容：画布、数据序列、来源文件名、英文后缀与来源说明。"""

    widget: object
    series: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    suffix: str = "data"
    caption: str = ""


def plot_series(plot) -> list[dict]:
    """读出 PlotItem 当前画出的曲线与热图；空数据项与无限线跳过。"""
    series: list[dict] = []
    for index, item in enumerate(getattr(plot, "items", []), start=1):
        if isinstance(item, NonUniformImage):
            x, y, z = item.data
            series.append({"name": f"heatmap_{index}", "x": x, "y": y,
                           "z": np.asarray(z, dtype=float).T})
            continue
        if not hasattr(item, "getData"):
            continue
        x, y = item.getData()
        if x is None or y is None or not len(x):
            continue
        series.append({"name": item.name() if hasattr(item, "name") else None, "x": x, "y": y})
    return series


def _verify_image(path: Path, svg: bool) -> None:
    """文件必须真的写出来并且能被读回，否则按失败报，不能报成功。"""
    if not path.exists() or path.stat().st_size == 0:
        raise OSError(f"图片没有写出来：{path}")
    if svg and not QSvgRenderer(str(path)).isValid():
        raise OSError(f"SVG 无法打开：{path}")
    if not svg and QImage(str(path)).isNull():
        raise OSError(f"PNG 无法打开：{path}")


def export_image(widget, path: Path, image_format: str, caption: str = "") -> Path:
    """按旧平台缩放规则出图：PNG 3 倍、SVG 1 倍。

    先写目标目录内的临时文件，验证有效后原子替换；任何失败都保留原文件。
    """
    scale = image_scale(image_format)
    svg = image_format.lower() == "svg"
    size = widget.size()
    width = max(size.width(), 1)
    height = max(size.height(), 1)
    total = height + (CAPTION_HEIGHT if caption else 0)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                    suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    device = None
    painter = None
    try:
        if svg:
            device = QSvgGenerator()
            device.setFileName(str(temporary))
            device.setSize(QSize(width, total))
            device.setViewBox(QRect(0, 0, width, total))
        else:
            device = QImage(int(width * scale), int(total * scale),
                            QImage.Format.Format_ARGB32)
            device.fill(Qt.GlobalColor.white)
        painter = QPainter(device)
        if not painter.isActive():
            raise OSError(f"无法在目标设备上绘制：{path}")
        painter.scale(scale, scale)
        if isinstance(widget, QGraphicsView):
            # pyqtgraph 的 PlotWidget 走 QGraphicsView.render：视口整块映射到目标矩形
            widget.render(painter, QRectF(0, 0, width, height), QRect(),
                          Qt.AspectRatioMode.IgnoreAspectRatio)
        else:
            widget.render(painter, QPointF(0, 0))
        if caption:
            painter.drawText(QRectF(0, height, width, CAPTION_HEIGHT),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, caption)
        painter.end()
        painter = None
        if not svg and not device.save(str(temporary), "PNG"):
            raise OSError(f"无法写入图片：{path}")
        device = None  # QSvgGenerator 销毁后才释放文件句柄，才能校验与替换
        _verify_image(temporary, svg)
        os.replace(temporary, path)
        return path
    finally:
        if painter is not None:
            try:
                painter.end()
            except Exception:
                pass  # 清理错误不能盖掉原始失败原因
            painter = None
        device = None
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # 清理错误不能盖掉原始失败原因


class ExportBar(QWidget):
    """选图 + 四个导出按钮；失败原因写进说明标签并发出 `failed`。"""

    failed = Signal(str)

    def __init__(self, targets: dict, parent=None):
        super().__init__(parent)
        self.targets = targets  # 名称 → 返回 ExportSpec 的可调用对象
        self.extra_caption = ""
        self._exporting = False
        self.target_combo = QComboBox()
        self.target_combo.addItems(list(targets))
        self.message = QLabel("")
        self.message.setWordWrap(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("导出"))
        layout.addWidget(self.target_combo)
        self.buttons = {}
        for image_format, label in FORMATS:
            button = QPushButton(label)
            button.setProperty("variant", "secondary")
            button.clicked.connect(lambda _checked=False, fmt=image_format: self.export(fmt))
            self.buttons[image_format] = button
            layout.addWidget(button)
        layout.addStretch(1)
        layout.addWidget(self.message)

    def _fail(self, text: str) -> None:
        self.message.setText(text)
        self.failed.emit(text)

    def spec(self) -> ExportSpec | None:
        name = self.target_combo.currentText()
        provider = self.targets.get(name)
        if provider is None:
            self._fail(f"没有可导出的图：{name}")
            return None
        try:
            spec = provider()
        except Exception as exc:  # 读图上数据失败也要给原因，不能静默
            self._fail(f"{name} 导出失败：{exc}")
            return None
        if spec is None or not spec.series:
            self._fail(f"{name}：当前没有可导出的数据。")
            return None
        return spec

    def export(self, image_format: str, path: Path | None = None) -> Path | None:
        if self._exporting:
            return None
        self._exporting = True
        enabled = {button: button.isEnabled() for button in self.buttons.values()}
        for button in enabled:
            button.setEnabled(False)
        self.message.setText("Exporting…")
        self.message.repaint()
        try:
            return self._export(image_format, path)
        finally:
            self._exporting = False
            if self.message.text() == "Exporting…":
                self.message.setText("Export cancelled")
            for button, was_enabled in enabled.items():
                button.setEnabled(was_enabled)

    def _export(self, image_format: str, path: Path | None = None) -> Path | None:
        spec = self.spec()
        if spec is None:
            return None
        extension = image_format.lower()
        if path is None:
            suggested = plot_export_filename(spec.sources, spec.suffix, extension)
            chosen, _ = QFileDialog.getSaveFileName(self, "导出", suggested, f"*.{extension}")
            if not chosen:
                return None
            path = Path(chosen)
        try:
            if extension in ("png", "svg"):
                caption = "｜".join(text for text in (spec.caption, self.extra_caption) if text)
                export_image(spec.widget, path, extension, caption)
            else:
                delimiter = "," if extension == "csv" else "\t"
                path.write_text(plot_data_text(spec.series, delimiter), encoding="utf-8",
                                newline="")
        except Exception as exc:
            self._fail(f"{spec.suffix} 导出失败：{exc}")
            return None
        self.message.setText(f"已导出 {path.name}")
        return path
