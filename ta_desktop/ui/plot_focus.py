"""曲线点击聚焦：点中加粗，再点或双击取消；图例沿用 pyqtgraph 显隐。"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from .theme import number
from PySide6.QtCore import QPointF, QObject, QEvent, Qt
from PySide6.QtGui import QColor


def install_curve_focus(plot: pg.PlotWidget):
    plot = getattr(plot, "plotItem", plot)
    state = {"item": None, "pens": {}}

    def items():
        return [item for item in plot.listDataItems() if item.isVisible()]

    def distance(item, point):
        x, y = item.getData()
        if x is None or y is None or not len(x):
            return float("inf")
        points = [plot.vb.mapViewToScene(QPointF(float(px), float(py)))
                  for px, py in zip(x, y) if np.isfinite(px) and np.isfinite(py)]
        if not points:
            return float("inf")
        return min(float(np.hypot(point.x() - candidate.x(), point.y() - candidate.y()))
                   for candidate in points)

    def restore():
        for item, pen in state["pens"].items():
            item.setPen(pen)
        state["pens"].clear()
        state["item"] = None

    def apply(item):
        for candidate in items():
            if candidate not in state["pens"]:
                state["pens"][candidate] = candidate.opts.get("pen")
        for candidate in items():
            pen = state["pens"].get(candidate, candidate.opts.get("pen"))
            color = pen.color() if hasattr(pen, "color") else pg.mkPen(pen).color()
            width = pen.width() if hasattr(pen, "width") else 1
            if candidate is item:
                candidate.setPen(pg.mkPen(color, width=number("border-width-md")))
            else:
                faded_color = QColor(color)
                faded_color.setAlphaF(number("opacity-muted"))
                candidate.setPen(pg.mkPen(faded_color, width=width))

    def clicked(event):
        if event.button() != 1 or not plot.vb.sceneBoundingRect().contains(event.scenePos()):
            restore()
            return
        current = [item for item in items() if distance(item, event.scenePos()) <= 8]
        if not current or getattr(event, "doubleClick", False):
            restore()
            return
        item = min(current, key=lambda candidate: distance(candidate, event.scenePos()))
        if state["item"] is item:
            restore()
        else:
            restore()
            state["item"] = item
            apply(item)

    plot.scene().sigMouseClicked.connect(clicked)
    plot._curve_focus_restore = restore
    return restore


class CurveInteraction(QObject):
    """Wheel-safe curve navigation with a control-defined home range."""

    def __init__(self, plot, bounds=None):
        self.plot = getattr(plot, "plotItem", plot)
        self.view = self.plot.getViewBox()
        self.graphics = self.plot.scene().views()[0]
        super().__init__(self.graphics.viewport())
        self.bounds = bounds
        self.graphics.viewport().installEventFilter(self)
        self.view.setMouseMode(pg.ViewBox.RectMode)

    def eventFilter(self, watched, event):
        if event.type() not in (QEvent.Type.Wheel, QEvent.Type.MouseButtonDblClick):
            return False
        point = self.graphics.mapToScene(event.position().toPoint())
        if not self.plot.sceneBoundingRect().contains(point):
            return False
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        if event.button() == Qt.MouseButton.LeftButton and any(self.view.state["mouseEnabled"]):
            self.reset()
            restore = getattr(self.plot, "_curve_focus_restore", None)
            if restore is not None:
                restore()
            event.accept()
            return True
        return False

    def reset(self):
        self.view.enableAutoRange(x=True, y=True)
        bounds = self.bounds() if self.bounds is not None else None
        if bounds is not None:
            lower, upper = sorted(map(float, bounds))
            if np.isfinite([lower, upper]).all() and lower < upper:
                self.view.setXRange(lower, upper, padding=0)
        self.view.setAutoVisible(y=True)
        self.view.updateAutoRange()
