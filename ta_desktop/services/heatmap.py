"""热图显示坐标（计划阶段 2 的坐标验证）。

显示网格只做最近邻重采样：不插值、不填补缺失值，也不改动原始矩阵。
重采样时显示坐标是等距的显示位置，每个显示行列对应的原始采样下标与原始坐标
单独保存在 `*_index` 与 `*_source` 里，供十字线读数与导出回溯；
不重采样时显示坐标就是原始采样坐标，非均匀轴原样保留。

坐标变换有三种：线性、对数（只保留严格大于 0 的采样点）、分段线性／对数
（`split` 及其之前保持线性，之后按 `scale·log10(1+(t-split)/scale)` 展开，
在 `split` 处连续且严格递增，因此负延迟、零点与正延迟可以留在同一个网格里）。
`forward_axis` 与 `inverse_axis` 互为逆变换。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.analysis import TAData
from ..core.analysis import matrix_csv as core_matrix_csv
from .errors import ServiceError

TRANSFORMS = ("linear", "log10", "piecewise")


@dataclass(frozen=True)
class DisplayGrid:
    wavelength: np.ndarray            # 显示坐标（重采样时为等距显示位置）
    time: np.ndarray
    signal: np.ndarray                # 显示用值，形状为 (行, 列)
    wavelength_index: np.ndarray      # 每个显示行对应的原始行号
    time_index: np.ndarray            # 每个显示列对应的原始列号
    wavelength_source: np.ndarray     # 每个显示行对应的原始采样坐标
    time_source: np.ndarray           # 每个显示列对应的原始采样坐标
    wavelength_transform: str = "linear"
    time_transform: str = "linear"
    time_split: float | None = None   # 分段时间轴的分割点
    time_scale: float = 1.0           # 分段时间轴的对数尺度
    source_shape: tuple[int, int] = (0, 0)


def _check_piecewise(split, scale) -> None:
    if not np.isfinite(float(split)) or float(scale) <= 0:
        raise ServiceError("分段坐标轴需要有限的分割点与正的尺度。")


def forward_axis(values, mode: str, split: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """原始坐标 → 显示坐标。"""
    values = np.asarray(values, dtype=float)
    if mode == "linear":
        return values.copy()
    if mode == "log10":
        return np.log10(values)
    if mode == "piecewise":
        _check_piecewise(split, scale)
        shifted = values - float(split)
        above = shifted > 0
        result = values.copy()
        result[above] = float(split) + float(scale) * np.log10(1.0 + shifted[above] / float(scale))
        return result
    raise ServiceError(f"未知坐标变换：{mode}")


def inverse_axis(positions, mode: str, split: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """显示坐标 → 原始坐标，与 `forward_axis` 互逆。"""
    positions = np.asarray(positions, dtype=float)
    if mode == "linear":
        return positions.copy()
    if mode == "log10":
        return 10.0 ** positions
    if mode == "piecewise":
        _check_piecewise(split, scale)
        shifted = positions - float(split)
        above = shifted > 0
        result = positions.copy()
        result[above] = float(split) + float(scale) * (10.0 ** (shifted[above] / float(scale)) - 1.0)
        return result
    raise ServiceError(f"未知坐标变换：{mode}")


def _select(axis, axis_range, transform, split=0.0, scale=1.0):
    """返回 (原始下标, 显示坐标)；对数轴只保留严格大于 0 的采样点，分段轴全部保留。"""
    axis = np.asarray(axis, dtype=float)
    if len(axis) and np.any(np.diff(axis) <= 0):
        raise ServiceError("坐标轴必须严格递增，无法建立显示映射。")
    index = np.arange(len(axis))
    if axis_range is not None:
        lower, upper = sorted(map(float, axis_range))
        keep = (axis >= lower) & (axis <= upper)
        index, axis = index[keep], axis[keep]
    if transform == "log10":
        positive = axis > 0
        index, axis = index[positive], axis[positive]
    if len(index) == 0:
        raise ServiceError("所选范围内没有可显示的采样点。")
    return index, forward_axis(axis, transform, split, scale)


def _nearest(axis: np.ndarray, index: np.ndarray, count: int):
    """返回 (原始下标, 等距显示位置)；数值仍取最近邻采样点，不插值。

    目标数量等于原始数量时同样做等距重采样：非均匀轴上会跳过或重复采样点，
    映射如实记录，等距显示位置与原始采样坐标的差由映射回溯。
    """
    count = int(count)
    if count < 1:
        raise ServiceError("显示网格至少需要一行一列。")
    positions = np.linspace(axis[0], axis[-1], count)
    right = np.clip(np.searchsorted(axis, positions), 1, len(axis) - 1)
    left = right - 1
    choose_right = np.abs(axis[right] - positions) <= np.abs(axis[left] - positions)
    picked = np.where(choose_right, right, left)
    return index[picked], positions


def display_grid(data: TAData, *, wavelength_range=None, time_range=None,
                 log_wavelength: bool = False, log_time: bool = False,
                 piecewise_time: float | None = None, piecewise_scale: float = 1.0,
                 rows: int | None = None, columns: int | None = None) -> DisplayGrid:
    """按范围与轴变换生成显示网格；`rows`/`columns` 给定时按最近邻重采样到等距显示网格。"""
    signal = np.asarray(data.signal, dtype=float)
    if signal.shape != (len(data.wavelength), len(data.time)):
        raise ServiceError("矩阵形状与坐标轴长度不一致。")
    if log_time and piecewise_time is not None:
        raise ServiceError("时间轴不能同时使用对数与分段变换。")
    wavelength_transform = "log10" if log_wavelength else "linear"
    if piecewise_time is not None:
        _check_piecewise(piecewise_time, piecewise_scale)
        time_transform, time_split = "piecewise", float(piecewise_time)
    else:
        time_transform, time_split = ("log10" if log_time else "linear"), None
    row_index, row_axis = _select(data.wavelength, wavelength_range, wavelength_transform)
    column_index, column_axis = _select(data.time, time_range, time_transform,
                                        0.0 if time_split is None else time_split,
                                        piecewise_scale)
    if rows is not None:
        row_index, row_axis = _nearest(row_axis, row_index, rows)
    if columns is not None:
        column_index, column_axis = _nearest(column_axis, column_index, columns)
    return DisplayGrid(
        wavelength=row_axis, time=column_axis,
        signal=signal[np.ix_(row_index, column_index)],
        wavelength_index=row_index, time_index=column_index,
        wavelength_source=np.asarray(data.wavelength, dtype=float)[row_index],
        time_source=np.asarray(data.time, dtype=float)[column_index],
        wavelength_transform=wavelength_transform, time_transform=time_transform,
        time_split=time_split, time_scale=float(piecewise_scale),
        source_shape=signal.shape,
    )


def nearest_sample(axis, value) -> int:
    """显示轴上离给定坐标最近的采样点下标。"""
    axis = np.asarray(axis, dtype=float)
    if not len(axis):
        raise ServiceError("坐标轴为空。")
    return int(np.abs(axis - float(value)).argmin())


def read_sample(data: TAData, wavelength: float, time: float) -> dict:
    """十字线读数：始终回到原始采样点，不读显示网格。"""
    row = nearest_sample(data.wavelength, wavelength)
    column = nearest_sample(data.time, time)
    return {
        "wavelength_index": row, "time_index": column,
        "wavelength": float(data.wavelength[row]), "time": float(data.time[column]),
        "signal": float(data.signal[row, column]),
    }


def grid_csv(grid: DisplayGrid) -> str:
    """等距显示网格的 CSV：首行显示位置、首列显示位置，数值取自原始采样点。

    这里不写原始下标与原始坐标，它们只出现在 `mapping_csv` 里。
    """
    return core_matrix_csv(TAData(grid.wavelength, grid.time, grid.signal, "display"))


def mapping_csv(grid: DisplayGrid) -> str:
    """显示网格到原始采样点的映射表：显示位置、原始下标与原始坐标。"""
    lines = ["axis,display_position,original_index,original_value"]
    for name, positions, indices, sources in (
            ("wavelength", grid.wavelength, grid.wavelength_index, grid.wavelength_source),
            ("time", grid.time, grid.time_index, grid.time_source)):
        for position, index, source in zip(positions, indices, sources):
            lines.append(f"{name},{float(position):.9g},{int(index)},{float(source):.9g}")
    return "\n".join(lines) + "\n"
