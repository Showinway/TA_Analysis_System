"""显示归一化与提取（范围表 8、9、10、11、12）。

规则沿用旧平台 `app.py` 的光谱页、动力学页与热图页：
光谱整条先归一化再按显示波长范围裁剪；动力学先按显示时间范围裁剪再归一化；
范围只留一个端点时按单点处理（取最近采样点），区间平均按有限值计数。
归一化只作用于显示数组，`TAData` 本身不变。
"""
from __future__ import annotations

import numpy as np

from ..core.analysis import (TAData, default_extraction_rows, normalize, parse_range_rows,
                             slice_kinetics, slice_spectrum)

SPECTRUM_NORMS = ("原始值", "正峰", "负峰", "绝对峰", "积分", "指定波长")
KINETIC_NORMS = ("原始值", "正峰", "负峰", "绝对峰", "指定位置")
TRACE_NORMS = ("原始值", "正峰", "负峰", "绝对峰", "积分")
MAP_NORMS = ("原始值", "绝对峰")


def range_label(start: float, end: float, unit: str) -> str:
    """与旧平台 `range_name` 相同：单点写成「起点 单位（单点）」。"""
    return f"{start:g} {unit}（单点）" if start == end else f"{start:g}–{end:g} {unit}"


def preset_rows() -> list[dict]:
    """七个预置时间范围，其中四个默认启用。"""
    return default_extraction_rows()


def rows_to_ranges(rows) -> list[tuple[float, float]]:
    """提取表行 → 范围列表；只读启用的行，端点留空表示单点。"""
    return parse_range_rows(rows)


def _window(bounds):
    if bounds is None:
        return -np.inf, np.inf
    return tuple(sorted(float(value) for value in bounds))


def spectrum_curves(data: TAData, ranges, *, unit: str = "", norm: str = "原始值",
                    reference: float | None = None, wavelength_range=None):
    """按旧平台光谱页规则返回 (曲线, 提示)：每条曲线是 (波长, 信号, 名称)。

    失败的区间不画曲线，只留一条与旧平台同文的提示。
    """
    lower, upper = _window(wavelength_range)
    curves, notices = [], []
    for start, end in ranges:
        try:
            x, y = slice_spectrum(data, start, end)
        except ValueError as exc:
            notices.append(f"{range_label(start, end, '')}：{exc}")
            continue
        visible = (x >= lower) & (x <= upper)
        normalized = normalize(x, y, norm, reference)
        curves.append((x[visible], normalized[visible], range_label(start, end, unit)))
    return curves, notices


def kinetic_curves(data: TAData, ranges, *, unit: str = "nm", norm: str = "原始值",
                   at: float | None = None, time_range=None):
    """按旧平台动力学页规则返回曲线：先按显示时间范围裁剪，再对裁剪后的部分归一化。

    取不到数据的范围按旧平台的做法整体报错（`app.py` 把整段循环放在同一个 try 里）。
    """
    lower, upper = _window(time_range)
    curves = []
    for start, end in ranges:
        x, y = slice_kinetics(data, start, end)
        visible = (x >= lower) & (x <= upper)
        curves.append((x[visible], normalize(x[visible], y[visible], norm, at),
                       range_label(start, end, unit)))
    return curves


def color_scale(values: np.ndarray, mode: str) -> np.ndarray:
    """热图颜色归一化：绝对峰时整幅除以最大绝对值；原始值原样返回，不改动入参。"""
    if mode == "原始值":
        return values
    if mode != "绝对峰":
        raise ValueError(f"未知颜色归一化方式：{mode}")
    scale = np.nanmax(np.abs(values))
    return values / scale if scale > 0 else values
