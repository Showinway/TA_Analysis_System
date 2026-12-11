"""多文件对比（范围表 24）：逐文件选择、提取范围、显示归一化与时间单位统一。

规则沿用旧平台 `app.py:1542`–`1778`：
- 光谱按时间范围取谱线、动力学按波长范围取曲线；动力学先按对比时间范围裁剪再归一化。
- 每个文件的时间轴先换算到对比单位（`TIME_TO_PS[源单位] / TIME_TO_PS[对比单位]`），再提取。
- 曲线标签是「F序号 · 范围名」，序号按已选文件的顺序从 1 开始；文件色相按序号、范围用深浅与线型区分。
- 单个文件某个范围失败只留一条与旧平台同文的提示，其余文件照常绘制。
"""
from __future__ import annotations

import colorsys

import numpy as np

from ..core.analysis import TAData, normalize, slice_kinetics, slice_spectrum
from ..core.display_units import TIME_TO_PS
from .extraction import preset_rows, range_label

COMPARE_KINDS = ("光谱", "动力学")
COMPARE_NORMS = ("原始值", "正峰", "负峰", "绝对峰", "积分")

_BASE_HUES = (0.0, 0.61, 0.35, 0.08, 0.77, 0.50, 0.93, 0.17)
_DASHES = (None, "dash", "dot", "dashdot")


def convert_time(data: TAData, source_unit: str, target_unit: str) -> TAData:
    """把时间轴从源单位换算到对比单位；信号与波长不动。"""
    if source_unit not in TIME_TO_PS or target_unit not in TIME_TO_PS:
        raise ValueError(f"未知时间单位：{source_unit} 或 {target_unit}")
    # 运算顺序与旧平台一致（先乘后除），否则末位舍入不同
    return TAData(data.wavelength,
                  data.time * TIME_TO_PS[source_unit] / TIME_TO_PS[target_unit],
                  data.signal, data.name)


def default_rows(kind: str, wavelength=None) -> list[dict]:
    """光谱用七个预置时间范围；动力学用当前数据集波长中点 ±5 nm 的单行。"""
    if kind == "光谱":
        return preset_rows()
    if kind != "动力学":
        raise ValueError(f"未知对比类型：{kind}")
    if wavelength is None or not len(wavelength):
        return []
    axis = np.asarray(wavelength, dtype=float)
    low, high = float(axis[0]), float(axis[-1])
    mid = float(axis[len(axis) // 2])
    return [{"use": True, "start": f"{max(low, mid - 5):.6g}",
             "end": f"{min(high, mid + 5):.6g}"}]


def time_bounds(candidates, target_unit: str) -> tuple[float, float]:
    """对比动力学时间范围的默认值：所有候选文件换算后的最小、最大时间。"""
    lows, highs = [], []
    for _, data, source_unit in candidates:
        lows.append(float(np.nanmin(data.time)) * TIME_TO_PS[source_unit] / TIME_TO_PS[target_unit])
        highs.append(float(np.nanmax(data.time)) * TIME_TO_PS[source_unit] / TIME_TO_PS[target_unit])
    return min(lows), max(highs)


def comparison_color(file_index: int, range_index: int, range_count: int) -> str:
    """旧平台 `comparison_curve_style` 的颜色：文件定色相，范围定深浅。"""
    hue = (_BASE_HUES[file_index] if file_index < len(_BASE_HUES)
           else (file_index * 0.61803398875) % 1.0)
    shade = 0.50 if range_count <= 1 else 0.34 + 0.36 * range_index / (range_count - 1)
    red, green, blue = colorsys.hls_to_rgb(hue, shade, 0.78)
    return "#{:02x}{:02x}{:02x}".format(round(red * 255), round(green * 255),
                                        round(blue * 255))


def comparison_dash(range_index: int):
    """旧平台的线型循环：每五个范围换一种线型。"""
    return _DASHES[(range_index // 5) % len(_DASHES)]


def compare_curves(candidates, *, kind: str, ranges, norm: str = "原始值",
                   target_unit: str = "ps", time_range=None):
    """返回 (曲线, 提示, 文件编号)。

    `candidates` 是 [(名称, TAData, 源时间单位)]，顺序即 F1、F2……的编号顺序。
    每条曲线是 (x, y, 标签, 文件序号, 范围序号)；失败的组合只留
    「名称 · 范围名: 原因」，与旧平台同文。文件编号是 [(名称, 编号)] 列表，
    按候选顺序给出——同名文件靠位置区分，用名称做键会把两份压成一份。
    """
    if kind not in COMPARE_KINDS:
        raise ValueError(f"未知对比类型：{kind}")
    if norm not in COMPARE_NORMS:
        raise ValueError(f"未知归一化方式：{norm}")
    curves, notices = [], []
    for file_index, (name, data, source_unit) in enumerate(candidates):
        converted = convert_time(data, source_unit, target_unit)
        label_number = f"F{file_index + 1}"
        for range_index, (start, end) in enumerate(ranges):
            selection = range_label(start, end, target_unit if kind == "光谱" else "nm")
            try:
                x, y = (slice_spectrum(converted, start, end) if kind == "光谱"
                        else slice_kinetics(converted, start, end))
                if kind == "动力学" and time_range is not None:
                    visible = (x >= time_range[0]) & (x <= time_range[1])
                    if not np.any(visible):
                        raise ValueError("所选时间范围与该文件没有交集")
                    x, y = x[visible], y[visible]
                curves.append((x, normalize(x, y, norm), f"{label_number} · {selection}",
                               file_index, range_index))
            except ValueError as exc:
                notices.append(f"{name} · {selection}: {exc}")
    return curves, notices, [(name, f"F{index + 1}")
                             for index, (name, _, _) in enumerate(candidates)]
