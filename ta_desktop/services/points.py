"""拟合前的数据点筛选与窗口提取（移植自旧平台 `fit_ui.py:166-880` 的纯函数）。

这些函数只做筛选，不改动输入数组；窗口内的有限点数量不足时抛 `ServiceError`。
"""
from __future__ import annotations

import numpy as np

from ..core.analysis import TAData, extract_kinetic_curve
from .errors import ServiceError

MINIMUM_POINTS = 8


def empty_filter() -> dict:
    """筛选状态：候选点与已排除点各带一条批次历史，撤销按批次回退。"""
    return {"pending": [], "excluded": [], "pending_history": [], "excluded_history": []}


def _copy(state: dict) -> dict:
    return {"pending": list(state.get("pending", [])),
            "excluded": list(state.get("excluded", [])),
            "pending_history": [list(batch) for batch in state.get("pending_history", [])],
            "excluded_history": [list(batch) for batch in state.get("excluded_history", [])]}


def _union(history) -> list[int]:
    return sorted({int(index) for batch in history for index in batch})


def add_pending(state: dict, indices) -> dict:
    """一次框选／套索／单点取点作为一批候选加入。"""
    updated = _copy(state)
    batch = sorted({int(index) for index in indices if int(index) >= 0})
    if batch:
        updated["pending_history"].append(batch)
        updated["pending"] = _union(updated["pending_history"])
    return updated


def undo_pending(state: dict) -> dict:
    updated = _copy(state)
    if updated["pending_history"]:
        updated["pending_history"].pop()
        updated["pending"] = _union(updated["pending_history"])
    return updated


def clear_pending(state: dict) -> dict:
    updated = _copy(state)
    updated["pending"] = []
    updated["pending_history"] = []
    return updated


def confirm_pending(state: dict) -> dict:
    """候选整体移入已排除；只有已排除点进入拟合、签名与工程文件。"""
    updated = _copy(state)
    batch = list(updated["pending"])
    if batch:
        updated["excluded_history"].append(batch)
        updated["excluded"] = _union(updated["excluded_history"])
        updated["pending"] = []
        updated["pending_history"] = []
    return updated


def undo_exclusion(state: dict) -> dict:
    updated = _copy(state)
    if updated["excluded_history"]:
        updated["excluded_history"].pop()
        updated["excluded"] = _union(updated["excluded_history"])
    return updated


def reset_filter(state: dict | None = None) -> dict:
    return empty_filter()


def point_mask(length, time, time_range, excluded_indices):
    """窗口内有限点，扣除落在合法下标范围内的排除点。"""
    time = np.asarray(time)
    if len(time) != int(length):
        raise ServiceError("时间轴长度与数据点数不一致。")
    lower, upper = sorted(map(float, time_range))
    mask = np.isfinite(time) & (time >= lower) & (time <= upper)
    excluded = np.asarray(sorted({int(index) for index in excluded_indices
                                  if 0 <= int(index) < len(time)}), dtype=int)
    if excluded.size:
        mask[excluded] = False
    return mask


def exclusion_metadata(time, values, excluded_indices):
    valid = sorted({int(index) for index in excluded_indices
                    if 0 <= int(index) < len(time)})
    return {
        "excluded_indices": valid,
        "excluded_time_ps": [float(time[index]) for index in valid],
        "excluded_values": [float(values[index]) for index in valid],
    }


def filtered_curve(data: TAData, spec, time_range, excluded_indices,
                   minimum: int = MINIMUM_POINTS):
    """单条动力学曲线在窗口内的数据点。"""
    time, values = extract_kinetic_curve(data, spec)
    mask = (point_mask(len(time), time, time_range, excluded_indices)
            & np.isfinite(values))
    count = int(np.count_nonzero(mask))
    if count < minimum:
        raise ServiceError(f"{spec.label} 在拟合窗口内排除噪声后不足 {minimum} 个有限时间点。")
    metadata = exclusion_metadata(time, values, excluded_indices)
    metadata["remaining_count"] = count
    return time[mask], values[mask], metadata


def filtered_curve_matrix(data: TAData, specs, time_range, exclusions,
                          minimum: int = MINIMUM_POINTS):
    """多条曲线共用一条时间轴的矩阵；排除点取各曲线排除点的并集。

    `exclusions` 以 `spec.identity` 为键，与旧平台一致。
    """
    if len(specs) < 2:
        raise ServiceError("共享参数拟合至少需要两条动力学曲线。")
    rows = []
    metadata = {"curves": {}}
    common_excluded = set()
    for spec in specs:
        time, values = extract_kinetic_curve(data, spec)
        rows.append(np.asarray(values))
        excluded = set(exclusions.get(spec.identity, set()))
        common_excluded.update(excluded)
        metadata["curves"][spec.identity] = exclusion_metadata(time, values, excluded)
    rows = np.asarray(rows)
    mask = point_mask(len(data.time), data.time, time_range, common_excluded)
    mask &= np.all(np.isfinite(rows), axis=0)
    count = int(np.count_nonzero(mask))
    if count < minimum:
        raise ServiceError(f"共享参数拟合在共同排除后不足 {minimum} 个有限时间点。")
    common_excluded_indices = sorted(
        int(index) for index in common_excluded if 0 <= int(index) < len(data.time)
    )
    metadata["common_excluded_indices"] = common_excluded_indices
    for spec, values in zip(specs, rows):
        curve_metadata = metadata["curves"][spec.identity]
        curve_metadata["manual_excluded_indices"] = curve_metadata["excluded_indices"]
        curve_metadata.update(exclusion_metadata(
            data.time, values, common_excluded_indices,
        ))
        curve_metadata["remaining_count"] = count
    metadata["remaining_count"] = count
    return TAData(
        np.arange(1, len(rows) + 1, dtype=float), data.time[mask], rows[:, mask], data.name,
    ), metadata


def single_curve_matrix(data: TAData, spec, time_range, excluded_indices=()):
    """单条曲线包成一行的矩阵，供组合模型拟合使用。"""
    time, values, metadata = filtered_curve(
        data, spec, time_range, excluded_indices, minimum=MINIMUM_POINTS,
    )
    return TAData(np.array([1.0]), time, values[None, :], data.name), metadata


def sampled_wavelengths(data: TAData, spec) -> list[float]:
    if spec.start == spec.end:
        return [float(data.wavelength[np.argmin(np.abs(data.wavelength - spec.start))])]
    selected = (data.wavelength >= spec.start) & (data.wavelength <= spec.end)
    return list(map(float, data.wavelength[selected]))


def information_criteria(result) -> tuple[float, float]:
    """由残差平方和与参数个数计算 AICc 与 BIC。"""
    residual = result["observed"] - result["fitted"]
    n = len(residual)
    k = len(result["parameters"])
    floor = max(np.finfo(float).eps * float(np.sum(result["observed"] ** 2)), 1e-300)
    sse = max(float(np.sum(residual ** 2)), floor)
    base = n * np.log(sse / n)
    aic = base + 2 * k
    aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.nan
    bic = base + k * np.log(n)
    return float(aicc), float(bic)
