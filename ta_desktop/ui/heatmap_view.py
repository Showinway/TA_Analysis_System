"""热图与联动切片（阶段 3）。

显示走 `services.display_grid` 的分段线性／对数时间轴：负延迟、零点与正延迟同屏，
点击落在显示坐标上，经 `*_index` 映射回原始采样点后才更新十字线与两张切片。
横轴刻度用逆变换回到原始延迟并带数据集时间单位；图像边缘按半个网格间距外扩，
保证每个像素中心正好落在对应采样坐标上。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Signal
from PySide6.QtGui import QPainter

from ..core.analysis import TAData
from ..services import color_scale, display_grid, inverse_axis, nearest_sample
from .export_bar import ExportSpec
from .colormaps import DEFAULT_HEATMAP_PALETTE, color_map
from .theme import token


class DisplayImage(pg.ImageItem):
    def paint(self, painter, *args):
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                              bool(self.property("smoothDisplay")))
        super().paint(painter, *args)


class TimeAxisItem(pg.AxisItem):
    """刻度按逆变换还原成原始延迟。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._transform, self._split, self._scale = "linear", 0.0, 1.0

    def set_transform(self, transform: str, split: float = 0.0, scale: float = 1.0) -> None:
        self._transform, self._split, self._scale = transform, float(split), float(scale)

    def tickStrings(self, values, scale, spacing):
        original = inverse_axis(np.asarray(values, dtype=float),
                                self._transform, self._split, self._scale)
        return [f"{float(value):.4g}" for value in original]


def _edges(axis: np.ndarray) -> tuple[float, float]:
    """图像在显示坐标上的起点与宽度：像素中心落在采样坐标上。"""
    axis = np.asarray(axis, dtype=float)
    if len(axis) < 2:
        return float(axis[0]) - 0.5, 1.0
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    return float(axis[0]) - step / 2.0, float(step * len(axis))


class HeatmapView(pg.GraphicsLayoutWidget):
    """热图 + 光谱切片 + 动力学切片；`cursorChanged` 发出原始采样点的波长、延迟与信号值。"""

    cursorChanged = Signal(float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackground(token("color-chart-bg"))
        self.time_axis = TimeAxisItem(orientation="bottom")
        self.plot = self.addPlot(row=0, col=0, rowspan=2, title="热图",
                                 axisItems={"bottom": self.time_axis})
        self.plot.setLabel("bottom", "延迟")
        self.plot.setLabel("left", "波长")
        self.image = DisplayImage()
        self.image.setColorMap(color_map())
        self.plot.addItem(self.image)
        self.vline = pg.InfiniteLine(angle=90, movable=False, pen="k")
        self.hline = pg.InfiniteLine(angle=0, movable=False, pen="k")
        self.vline.show()
        self.hline.show()
        self.plot.addItem(self.vline)
        self.plot.addItem(self.hline)

        self.spectrum = self.addPlot(row=0, col=1, title="光谱")
        self.kinetics = self.addPlot(row=1, col=1, title="动力学")
        self.ci.layout.setColumnStretchFactor(0, 3)
        self.ci.layout.setColumnStretchFactor(1, 2)
        self.spectrum_curve = self.spectrum.plot([], [], pen="b")
        self.kinetics_curve = self.kinetics.plot([], [], pen="r")

        self.data: TAData | None = None
        self.grid = None
        self.color_norm = "原始值"
        self.time_unit = ""
        self.source_name = ""
        self.row = self.column = 0
        self.plot.scene().sigMouseClicked.connect(self._clicked)

    def export_targets(self) -> dict:
        """热图与两张切片各一个导出目标；数据取导出那一刻的显示网格与光标位置。"""
        return {"热图": self._heatmap_spec, "光谱切片": self._slice_spec,
                "动力学切片": self._slice_spec_kinetics}

    def _heatmap_spec(self) -> ExportSpec:
        grid = self.grid
        if grid is None:
            return ExportSpec(self, [])
        return ExportSpec(
            self,
            [{"name": "heatmap", "x": grid.time_source, "y": grid.wavelength_source,
              "z": grid.signal}],
            [self.source_name], "heatmap",
            f"来源 {self.source_name}｜颜色归一化 {self.color_norm}｜"
            f"时间单位 {self.time_unit or 'ps'}")

    def _slice_spec(self) -> ExportSpec:
        if self.data is None:
            return ExportSpec(self, [])
        x, y = self.spectrum_curve.getData()
        return ExportSpec(
            self, [{"name": f"光谱切片 @ {self.cursor_time():g} {self.time_unit}".strip(),
                    "x": x, "y": y}],
            [self.source_name], "heatmap_spectrum_slice",
            f"来源 {self.source_name}｜延迟 {self.cursor_time():g} {self.time_unit}")

    def _slice_spec_kinetics(self) -> ExportSpec:
        if self.data is None:
            return ExportSpec(self, [])
        x, y = self.kinetics_curve.getData()
        return ExportSpec(
            self, [{"name": f"动力学切片 @ {self.cursor_wavelength():g} nm", "x": x, "y": y}],
            [self.source_name], "heatmap_kinetics_slice",
            f"来源 {self.source_name}｜波长 {self.cursor_wavelength():g} nm")

    def set_data(self, data: TAData, *, rows=None, columns=None, time_unit: str = "",
                 color_norm: str = "原始值", wavelength_range=None, time_range=None,
                 axis_mode: str = "piecewise", axis_split: float = 0.0,
                 quality: str = "平滑", palette: str = DEFAULT_HEATMAP_PALETTE) -> None:
        self.data = data
        self.image.setOpts(autoDownsample=False)
        self.image.setProperty("smoothDisplay", quality == "平滑")
        if quality == "平滑":
            rows = min(len(data.wavelength), 600) if rows is None else rows
            columns = min(len(data.time), 600) if columns is None else columns
        else:
            rows = len(data.wavelength) if rows is None else rows
            columns = len(data.time) if columns is None else columns
        self.grid = display_grid(
            data, wavelength_range=wavelength_range, time_range=time_range,
            log_time=axis_mode == "log10", piecewise_time=axis_split if axis_mode == "piecewise" else None,
            rows=rows, columns=columns)
        self.color_norm = color_norm
        self.time_unit = time_unit
        self.vline.show()
        self.hline.show()
        self.set_palette(palette)
        self._draw()
        self.plot.setLabel("bottom", f"延迟 ({time_unit})" if time_unit else "延迟")
        self.move_to(len(self.grid.wavelength_index) // 2, len(self.grid.time_index) // 2)

    def set_display(self, *, wavelength_range=None, time_range=None, axis_mode="piecewise",
                    axis_split=0.0, quality="平滑", palette=DEFAULT_HEATMAP_PALETTE) -> None:
        if self.data is None:
            return
        self.set_data(self.data, time_unit=self.time_unit, color_norm=self.color_norm,
                      wavelength_range=wavelength_range, time_range=time_range,
                      axis_mode=axis_mode, axis_split=axis_split, quality=quality,
                      palette=palette)

    def set_palette(self, name: str) -> None:
        self.image.setColorMap(color_map(name))

    def clear_data(self) -> None:
        self.data = None
        self.grid = None
        self.spectrum_curve.setData([], [])
        self.kinetics_curve.setData([], [])
        self.vline.hide()
        self.hline.hide()

    def set_color_norm(self, mode: str) -> None:
        """颜色归一化只改图像数组，显示网格与原始处理矩阵都不动。"""
        self.color_norm = mode
        if self.grid is not None:
            self._draw()

    def _draw(self) -> None:
        grid = self.grid
        values = color_scale(np.ascontiguousarray(grid.signal.T), self.color_norm)
        if self.image.property("smoothDisplay") and min(values.shape) > 1:
            # Interpolate only the display raster, retaining the raw grid for reads/export.
            factors = tuple(max(1.0, 800 / size) for size in values.shape)
            values = zoom(values, factors, order=1, prefilter=False, grid_mode=False)
        self.image.setImage(values, autoLevels=True)
        x0, width = _edges(grid.time)
        y0, height = _edges(grid.wavelength)
        self.image.setRect(QRectF(x0, y0, width, height))
        self.plot.setRange(xRange=(x0, x0 + width), yRange=(y0, y0 + height), padding=0.02)
        self.time_axis.set_transform(grid.time_transform, grid.time_split or 0.0,
                                     grid.time_scale)


    def move_to(self, display_row: int, display_column: int) -> None:
        """按显示网格的行列移动光标；内部换算成原始采样下标。"""
        if self.grid is None:
            return
        grid = self.grid
        row = int(np.clip(display_row, 0, len(grid.wavelength_index) - 1))
        column = int(np.clip(display_column, 0, len(grid.time_index) - 1))
        self.row = int(grid.wavelength_index[row])
        self.column = int(grid.time_index[column])
        self.vline.setPos(float(grid.time[column]))
        self.hline.setPos(float(grid.wavelength[row]))
        data = self.data
        self.spectrum_curve.setData(data.wavelength, data.signal[:, self.column])
        self.kinetics_curve.setData(data.time, data.signal[self.row, :])
        self.cursorChanged.emit(float(data.wavelength[self.row]),
                                float(data.time[self.column]),
                                float(data.signal[self.row, self.column]))

    def cursor_time(self) -> float:
        return float(self.data.time[self.column])

    def cursor_wavelength(self) -> float:
        return float(self.data.wavelength[self.row])

    def _clicked(self, event) -> None:
        if self.grid is None:
            return
        if not self.plot.vb.sceneBoundingRect().contains(event.scenePos()):
            return
        point = self.plot.vb.mapSceneToView(event.scenePos())
        self.move_to(nearest_sample(self.grid.wavelength, point.y()),
                     nearest_sample(self.grid.time, point.x()))
