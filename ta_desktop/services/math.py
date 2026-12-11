"""数学分析编排：SVD 与傅里叶（迁移范围表第 18、19 项）。

只做非参数数学分析，不判定物种或机制。时间单位单一来源是 `dataset.time_unit`，
不读全局显示单位；core 抛出的数值异常统一转成 `ServiceError`。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.math_analysis import decompose, fourier_analyze, svd_window
from ..project.model import Dataset
from .errors import ServiceError
from .fitting import NUMERIC_ERRORS, _processed

DETREND_MODES = ("linear", "none")
WINDOW_MODES = ("hann", "none")
FREQUENCY_UNITS = ("THz", "cm⁻¹")


@dataclass(frozen=True)
class SvdResult:
    wavelength: np.ndarray          # 窗口内波长
    time: np.ndarray                # 窗口内完整时间列
    singular_values: np.ndarray
    fractions: np.ndarray           # 平方奇异值占比
    left_modes: np.ndarray          # 波长模式，形状 (波长, 秩上限)
    right_modes: np.ndarray         # 时间模式，形状 (秩上限, 时间)
    reconstructed: np.ndarray       # 截断重构
    residual: np.ndarray            # 原矩阵 − 截断重构
    rank: int
    dropped_time_points: int        # 因含缺失值被排除的时间列数
    cumulative_fraction: float      # 前 rank 项累计占比


@dataclass(frozen=True)
class FourierResult:
    wavelength: np.ndarray
    frequency: np.ndarray           # 单位由 `frequency_unit` 决定
    frequency_unit: str
    amplitude: np.ndarray           # 形状 (波长, 频率)
    phase: np.ndarray
    mean_amplitude: np.ndarray
    mean_phase: np.ndarray
    uniform_time: np.ndarray        # 插值后的均匀时间网格
    interpolation_step: float       # 步长，单位为数据集时间单位
    time_unit: str


def svd_analysis(dataset: Dataset, wavelength_range, time_range, rank: int = 1) -> SvdResult:
    """窗口内 SVD：奇异值、模式、截断重构与残差；原始数据不改写。"""
    data = _processed(dataset)
    try:
        selected, dropped = svd_window(data, tuple(wavelength_range), tuple(time_range))
        limit = min(selected.signal.shape)
        rank = int(rank)
        if rank < 1 or rank > limit:
            raise ServiceError(f"SVD 截断维数需在 1 到 {limit} 之间。")
        svd = decompose(selected, rank)
    except ServiceError:
        raise
    except NUMERIC_ERRORS as exc:
        raise ServiceError(str(exc)) from exc
    fractions = np.asarray(svd["fractions"], dtype=float)
    reconstructed = np.asarray(svd["reconstructed"], dtype=float)
    return SvdResult(
        wavelength=np.asarray(selected.wavelength, dtype=float),
        time=np.asarray(selected.time, dtype=float),
        singular_values=np.asarray(svd["s"], dtype=float),
        fractions=fractions,
        left_modes=np.asarray(svd["u"], dtype=float),
        right_modes=np.asarray(svd["vh"], dtype=float),
        reconstructed=reconstructed,
        residual=np.asarray(selected.signal, dtype=float) - reconstructed,
        rank=rank,
        dropped_time_points=int(dropped),
        cumulative_fraction=float(np.sum(fractions[:rank])),
    )


def fourier_analysis(dataset: Dataset, wavelength_range, time_range, *,
                     detrend: str = "linear", window: str = "hann",
                     frequency_unit: str = "THz") -> FourierResult:
    """非均匀时间轴插值到均匀网格后做 FFT；频率按数据集声明的时间单位换算。"""
    if detrend not in DETREND_MODES:
        raise ServiceError(f"未知傅里叶去趋势方式：{detrend}")
    if window not in WINDOW_MODES:
        raise ServiceError(f"未知傅里叶窗函数：{window}")
    if frequency_unit not in FREQUENCY_UNITS:
        raise ServiceError(f"未知频率单位：{frequency_unit}")
    if not dataset.time_unit:
        raise ServiceError("数据集尚未确认时间单位，无法做傅里叶分析。")
    data = _processed(dataset)
    try:
        result = fourier_analyze(data, tuple(wavelength_range), tuple(time_range),
                                 detrend=detrend, window_name=window,
                                 time_unit=dataset.time_unit)
    except NUMERIC_ERRORS as exc:
        raise ServiceError(str(exc)) from exc
    frequency = result["frequency_thz"] if frequency_unit == "THz" else result["frequency_cm1"]
    return FourierResult(
        wavelength=np.asarray(result["wavelength"], dtype=float),
        frequency=np.asarray(frequency, dtype=float),
        frequency_unit=frequency_unit,
        amplitude=np.asarray(result["amplitude"], dtype=float),
        phase=np.asarray(result["phase"], dtype=float),
        mean_amplitude=np.asarray(result["mean_amplitude"], dtype=float),
        mean_phase=np.asarray(result["mean_phase"], dtype=float),
        uniform_time=np.asarray(result["uniform_time"], dtype=float),
        interpolation_step=float(result["interpolation_step"]),
        time_unit=dataset.time_unit,
    )
