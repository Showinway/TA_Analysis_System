"""数学分析页签：SVD 与傅里叶（迁移范围表第 18、19 项）。

只做非参数数学分析，不自动判定物种或机制。计算同步执行：典型矩阵的 SVD 与 FFT
在毫秒级；矩阵很大时再改成后台任务。
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer, Signal
from .fit_worker import FitRunner
from pyqtgraph.graphicsItems.NonUniformImage import NonUniformImage
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from .formatting import fmt
from .colormaps import DEFAULT_HEATMAP_PALETTE, color_map
from .numeric_input import NumericInput as QDoubleSpinBox

from ..services import ServiceError, fourier_analysis, svd_analysis
from .export_bar import ExportBar, ExportSpec, plot_series

DETREND_ITEMS = (("去线性趋势", "linear"), ("原始信号", "none"))
WINDOW_ITEMS = (("Hann 窗", "hann"), ("不加窗", "none"))


def _spin() -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(-1e9, 1e9)
    spin.setDecimals(3)
    return spin


class MathView(QWidget):
    finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset = None

        self.wavelength_start, self.wavelength_end = _spin(), _spin()
        self.time_start, self.time_end = _spin(), _spin()
        self.rank = QSpinBox()
        self.rank.setRange(1, 999)
        self.fft_wavelength_start, self.fft_wavelength_end = _spin(), _spin()
        self.detrend = QComboBox()
        self.detrend.addItems([label for label, _ in DETREND_ITEMS])
        self.window = QComboBox()
        self.window.addItems([label for label, _ in WINDOW_ITEMS])
        self.frequency = QComboBox()
        self.frequency.addItems(["THz", "cm⁻¹"])
        self.run_button = QPushButton("运行数学分析")
        self.run_button.clicked.connect(self.run)
        self.status = QLabel("—")

        svd_box = QGroupBox("SVD")
        svd_form = QFormLayout(svd_box)
        svd_form.addRow("波长起点", self.wavelength_start)
        svd_form.addRow("波长终点", self.wavelength_end)
        svd_form.addRow("时间起点", self.time_start)
        svd_form.addRow("时间终点", self.time_end)
        svd_form.addRow("截断维数 r", self.rank)

        fourier_box = QGroupBox("傅里叶")
        fourier_form = QFormLayout(fourier_box)
        fourier_form.addRow("波长起点", self.fft_wavelength_start)
        fourier_form.addRow("波长终点", self.fft_wavelength_end)
        fourier_form.addRow("信号", self.detrend)
        fourier_form.addRow("窗", self.window)
        fourier_form.addRow("频率单位", self.frequency)

        controls = QHBoxLayout()
        controls.addWidget(svd_box)
        controls.addWidget(fourier_box)
        controls.addWidget(self.run_button)
        controls.addStretch(1)

        self.plots = pg.GraphicsLayoutWidget()
        self.singular_plot = self.plots.addPlot(row=0, col=0, title="奇异值谱")
        self.singular_plot.setLogMode(y=True)
        self.mode_wavelength = self.plots.addPlot(row=0, col=1, title="波长模式 U")
        self.mode_time = self.plots.addPlot(row=1, col=0, title="时间模式 V")
        self.reconstruction = self.plots.addPlot(row=1, col=1, title="截断重构")
        self.residual_plot = self.plots.addPlot(row=1, col=2, title="截断残差")
        self.fourier_plot = self.plots.addPlot(row=2, col=0, title="平均傅里叶振幅")
        self.phase_plot = self.plots.addPlot(row=2, col=1, title="平均相位")
        self.map_plot = self.plots.addPlot(row=3, col=0, colspan=3, title="波长–频率振幅图")
        self.reconstruction_image = None
        self.residual_image = None
        self.map_image = None

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        layout.addWidget(self.plots)
        self.export_bar = ExportBar({
            "奇异值谱": self._target(self.singular_plot, "svd_singular_values"),
            "波长模式 U": self._target(self.mode_wavelength, "svd_mode_u"),
            "时间模式 V": self._target(self.mode_time, "svd_mode_v"),
            "截断重构": self._target(self.reconstruction, "svd_reconstruction"),
            "截断残差": self._target(self.residual_plot, "svd_residual"),
            "平均傅里叶振幅": self._target(self.fourier_plot, "fourier_amplitude"),
            "平均相位": self._target(self.phase_plot, "fourier_phase"),
            "波长–频率振幅图": self._target(self.map_plot, "fourier_map"),
        })
        layout.addWidget(self.export_bar)

    def _target(self, plot, suffix: str):
        def provider() -> ExportSpec:
            source = self.dataset.source_filename if self.dataset is not None else ""
            unit = (self.dataset.time_unit if self.dataset is not None else "") or "ps"
            return ExportSpec(self.plots, plot_series(plot), [source], suffix,
                              f"来源 {source}｜时间单位 {unit}｜频率单位 "
                              f"{self.frequency.currentText()}")
        return provider

    def set_dataset(self, dataset, wavelength, time) -> None:
        """切换数据集：控件范围跟着处理后矩阵走，上一个数据集的分析结果全部清掉。"""
        self.dataset = dataset
        self._clear()
        self.wavelength_start.setValue(float(wavelength[0]))
        self.wavelength_end.setValue(float(wavelength[-1]))
        self.fft_wavelength_start.setValue(float(wavelength[0]))
        self.fft_wavelength_end.setValue(float(wavelength[-1]))
        self.time_start.setValue(float(time[0]))
        self.time_end.setValue(float(time[-1]))
        self.status.setText("—")

    def _clear(self) -> None:
        for plot in (self.singular_plot, self.mode_wavelength, self.mode_time,
                     self.reconstruction, self.residual_plot, self.fourier_plot,
                     self.phase_plot, self.map_plot):
            plot.clear()
        self.reconstruction_image = self.residual_image = self.map_image = None

    def _mesh(self, plot, x, y, values) -> NonUniformImage:
        """按真实采样坐标画热图：单元边界取相邻采样点中点，像素中心落在采样点上。

        时间轴与波长轴通常不等距，用等距矩形会把采样点画到错误的位置。
        """
        item = NonUniformImage(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                               np.ascontiguousarray(values, dtype=float))
        item.setColorMap(color_map(getattr(self, "palette", DEFAULT_HEATMAP_PALETTE)))
        plot.addItem(item)
        return item

    def set_palette(self, name):
        self.palette = name
        for item in (self.reconstruction_image, self.residual_image, self.map_image):
            if item is not None:
                item.setColorMap(color_map(name))

    def run(self) -> None:
        if self.dataset is None:
            self.status.setText("先选择数据集。")
            return
        if hasattr(self, "_math_runner") and self._math_runner.running():
            return
        dataset=self.dataset
        time_range=(self.time_start.value(),self.time_end.value())
        wavelength=(self.wavelength_start.value(),self.wavelength_end.value())
        fft_wavelength=(self.fft_wavelength_start.value(),self.fft_wavelength_end.value())
        rank=self.rank.value()
        detrend=dict(DETREND_ITEMS)[self.detrend.currentText()]
        window=dict(WINDOW_ITEMS)[self.window.currentText()]
        frequency=self.frequency.currentText()
        self._math_dataset=dataset
        if not hasattr(self, "_math_runner"):
            self._math_runner=FitRunner()
            self._math_poll=QTimer(self)
            self._math_poll.setInterval(50)
            self._math_poll.timeout.connect(self._finish_run)
        self._math_runner.start(lambda:(
            svd_analysis(dataset,wavelength,time_range,rank=rank),
            fourier_analysis(dataset,fft_wavelength,time_range,detrend=detrend,
                             window=window,frequency_unit=frequency)))
        self.run_button.setEnabled(False)
        self.status.setText(f"{dataset.source_filename}：分析中…")
        self._math_poll.start()

    def _finish_run(self):
        if self._math_runner.running():return
        self._math_poll.stop();self.run_button.setEnabled(True)
        outcome,error=self._math_runner.take()
        if self.dataset is not self._math_dataset:return
        if error:
            self.status.setText(f"无法分析：{error}")
            return
        svd,fourier=outcome
        self._clear()
        self.singular_plot.plot(np.arange(1, len(svd.singular_values) + 1),
                                svd.singular_values, pen="k", symbol="o", symbolSize=4)
        for index in range(svd.rank):
            self.mode_wavelength.plot(svd.wavelength, svd.left_modes[:, index],
                                      pen=pg.intColor(index), name=f"U{index + 1}")
            self.mode_time.plot(svd.time, svd.right_modes[index],
                                pen=pg.intColor(index), name=f"V{index + 1}")
        self.reconstruction_image = self._mesh(self.reconstruction, svd.time,
                                               svd.wavelength, svd.reconstructed.T)
        self.residual_image = self._mesh(self.residual_plot, svd.time,
                                         svd.wavelength, svd.residual.T)
        self.fourier_plot.plot(fourier.frequency, fourier.mean_amplitude, pen="b")
        self.phase_plot.plot(fourier.frequency, fourier.mean_phase, pen="r")
        self.map_image = self._mesh(self.map_plot, fourier.frequency,
                                    fourier.wavelength, fourier.amplitude.T)
        self.map_plot.setLabel("bottom", fourier.frequency_unit)
        self.status.setText(
            f"SVD 使用 {len(svd.time)} 个完整时间点，排除 {svd.dropped_time_points} 个含缺失值的时间列；"
            f"前 {svd.rank} 维累计平方奇异值占比 {svd.cumulative_fraction:.3%}（仅描述重构）。"
            f"傅里叶：均匀网格步长 {fmt(fourier.interpolation_step)} {fourier.time_unit}，"
            f"频率单位 {fourier.frequency_unit}。")
        self.finished.emit()
