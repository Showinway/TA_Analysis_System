"""详细结果与记录表（范围表 50）：字段、单位、误差与告警沿用旧平台 `fit_ui.py`。

`fit_detail_rows`、`mixed_detail_rows`、`_uncertainty_cells`、`_render_fit_warnings` 与全局拟合
的参数行逐字沿用旧平台；时间与信号单位取记录，不用全局显示单位。
"""
from __future__ import annotations

import re

import numpy as np

from .formulas import _field, _row, number, record_result, record_unit, time_text

SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
ERROR_CAPTION = "标准误差为基于局部雅可比矩阵和独立等方差残差假设的近似值。"


def uncertainty_cells(value, error) -> dict:
    """拟合值、标准误差与相对误差三格（`fit_ui._uncertainty_cells`）。"""
    if error is None or not np.isfinite(error):
        return {
            "拟合值": (number(value) + " ± 不可估计") if error is not None else number(value),
            "标准误差": "不可估计" if error is not None else "", "相对误差": "",
        }
    relative = abs(float(error) / float(value)) * 100 if abs(float(value)) > 1e-30 else np.inf
    return {
        "拟合值": f"{number(value)} ± {number(error)}",
        "标准误差": number(error),
        "相对误差": f"{relative:.3g}%" if np.isfinite(relative) else "不可估计",
    }


def fit_detail_rows(parameters: dict, metrics=None, standard_errors=None, *,
                    time_unit: str = "", signal_unit: str = "") -> list[dict]:
    """拟合质量与参数合成一张表（`fit_ui.fit_detail_rows`）。"""
    rows = []
    metric_labels = {
        "r_squared": ("R²", ""), "rmse": ("RMSE", signal_unit),
        "aicc": ("AICc", ""), "bic": ("BIC", ""),
    }
    for name, (label, unit) in metric_labels.items():
        value = (metrics or {}).get(name)
        if value is not None and np.isfinite(value):
            rows.append({"参数": label, "拟合值": number(value), "标准误差": "",
                         "相对误差": "", "单位": unit})

    labels = {
        "offset": ("常数背景 C", signal_unit), "amplitude": ("振幅 A", signal_unit),
        "tau": ("寿命 τ", time_unit), "beta": ("拉伸指数 β", ""),
        "tau_rise": ("上升时间 τᵣ", time_unit),
        "tau_decay": ("衰减时间 τd", time_unit),
        "amplitude_weighted_tau": ("绝对振幅加权寿命", time_unit),
    }
    for name, value in parameters.items():
        match = re.fullmatch(r"(amplitude|tau)_(\d+)", name)
        if match:
            base, index = match.groups()
            label = ("振幅 A" if base == "amplitude" else "寿命 τ") + index.translate(SUBSCRIPTS)
            unit = signal_unit if base == "amplitude" else time_unit
        else:
            label, unit = labels.get(name, (name.replace("_ps", ""),
                                            time_unit if name.endswith("_ps") else ""))
        error = (standard_errors or {}).get(name)
        rows.append({"参数": label, "拟合值": number(value),
                     **uncertainty_cells(value, error), "单位": unit})
    return rows


def mixed_detail_rows(result: dict, row_index: int = 0, metrics=None, *,
                      time_unit: str = "", signal_unit: str = "") -> list[dict]:
    """组合模型某一行的详细结果（`fit_ui.mixed_detail_rows`）。"""
    rows = fit_detail_rows({}, metrics, time_unit=time_unit, signal_unit=signal_unit)
    config = result["config"]
    rows.extend([
        {"参数": "时间零点 t₀", "拟合值": number(config["t0"]),
         "标准误差": "", "相对误差": "", "单位": time_unit},
        {"参数": "IRF FWHM", "拟合值": number(config["irf"]),
         "标准误差": "", "相对误差": "", "单位": time_unit},
    ])
    errors = np.asarray(result.get("standard_errors", np.full(len(result["names"]), np.nan)))
    for parameter_index, (name, value) in enumerate(zip(result["names"], result["parameters"])):
        component, field = str(name).split(".", 1)
        index = "".join(character for character in component if character.isdigit())
        subscript = index.translate(SUBSCRIPTS)
        if component.startswith("exp") and _field(field, "tau"):
            label, unit = f"指数 {index} 寿命 τ{subscript}", time_unit
        elif component.startswith("stretch") and _field(field, "tau"):
            label, unit = f"拉伸项 {index} 寿命 τ{subscript}", time_unit
        elif component.startswith("stretch") and field == "beta":
            label, unit = f"拉伸项 {index} 指数 β{subscript}", ""
        elif component.startswith("rise") and _field(field, "rise"):
            label, unit = f"上升项 {index} 上升时间", time_unit
        elif component.startswith("rise") and _field(field, "decay"):
            label, unit = f"上升项 {index} 衰减时间", time_unit
        elif component.startswith("osc") and _field(field, "damping"):
            label, unit = f"振荡 {index} 阻尼时间 T₂,{index}", time_unit
        elif component.startswith("osc") and _field(field, "period"):
            label, unit = f"振荡 {index} 周期 T{subscript}", time_unit
        else:
            label, unit = name, ""
        error = float(errors[parameter_index]) if parameter_index < len(errors) else np.nan
        rows.append({"参数": label, "拟合值": number(value),
                     **uncertainty_cells(value, error), "单位": unit})

    for label, value in zip(result["labels"], _row(result["coefficients"], row_index)):
        if label == "offset":
            display = "常数背景 C"
        elif re.fullmatch(r"exp\d+", label):
            index = re.search(r"\d+", label).group()
            display = f"指数 {index} 振幅"
        elif label.endswith(".cos"):
            display = f"{label[:-4]} 余弦系数"
        elif label.endswith(".sin"):
            display = f"{label[:-4]} 正弦系数"
        else:
            display = f"{label} 振幅"
        rows.append({"参数": display, "拟合值": number(value),
                     "标准误差": "", "相对误差": "", "单位": signal_unit})
    return rows


def global_detail_rows(result: dict, *, time_unit: str = "") -> list[dict]:
    """二维全局拟合的共享寿命与二维 RMSE（旧平台全局拟合块）。"""
    lifetimes = np.asarray(result["lifetimes"], dtype=float).reshape(-1)
    errors = result.get("lifetime_standard_errors")
    errors = [None] * len(lifetimes) if errors is None else list(np.asarray(errors).reshape(-1))
    rows = [
        {"参数": f"τ{index + 1}", "拟合值": number(lifetime),
         **uncertainty_cells(lifetime, errors[index] if index < len(errors) else None),
         "单位": time_unit}
        for index, lifetime in enumerate(lifetimes)
    ]
    rows.append({"参数": "二维 RMSE", "拟合值": number(result["rmse"]),
                 "标准误差": "", "相对误差": "", "单位": ""})
    return rows


def row_metrics(result: dict, row_index: int = 0) -> dict:
    """某一行的拟合质量：R² 按该行数据算，RMSE 单行取结果值、多行按该行算。"""
    observed = np.asarray(result["observed"], dtype=float)
    fitted = np.asarray(result["fitted"], dtype=float)
    if observed.ndim == 1:
        observed, fitted = observed.reshape(1, -1), fitted.reshape(1, -1)
    residual = observed[row_index] - fitted[row_index]
    total = float(np.sum((observed[row_index] - np.mean(observed[row_index])) ** 2))
    single = np.asarray(result["coefficients"]).ndim == 1
    return {
        "r_squared": 1 - float(np.sum(residual ** 2)) / total if total else np.nan,
        "rmse": (result.get("rmse") if single
                 else float(np.sqrt(np.mean(residual ** 2)))),
        "aicc": result.get("aicc"), "bic": result.get("bic"),
    }


def fit_warnings(result: dict) -> list[str]:
    """去重后的告警与标准误差说明（`fit_ui._render_fit_warnings`）。"""
    warnings = list(dict.fromkeys(result.get("warnings") or []))
    if (result.get("standard_errors") is not None
            or result.get("lifetime_standard_errors") is not None):
        warnings.append(ERROR_CAPTION)
    return warnings


def record_detail_rows(record, row_index: int = 0) -> list[dict]:
    """选中记录的详细结果：字段、单位与误差全部来自记录本身。"""
    result = record_result(record)
    time_unit = record_unit(record)
    signal_unit = record.model.get("signal_unit") or ""
    if record.engine == "kinetics":
        rows = fit_detail_rows(
            result["parameters"],
            {"r_squared": result.get("r_squared"), "rmse": result.get("rmse"),
             "aicc": result.get("aicc"), "bic": result.get("bic")},
            result.get("standard_errors"), time_unit=time_unit, signal_unit=signal_unit)
        rows.extend([
            {"参数": "时间零点 t₀", "拟合值": number(record.model.get("time_zero", 0)),
             "标准误差": "", "相对误差": "", "单位": time_unit},
            {"参数": "IRF FWHM", "拟合值": number(record.model.get("irf", 0)),
             "标准误差": "", "相对误差": "", "单位": time_unit},
        ])
        return rows
    if record.engine == "global":
        return global_detail_rows(result, time_unit=time_unit)
    if not record.curve_ids:
        return mixed_detail_rows(result, 0, None, time_unit=time_unit,
                                 signal_unit=signal_unit)[:2 + len(result["names"])]
    return mixed_detail_rows(result, row_index, row_metrics(result, row_index),
                             time_unit=time_unit, signal_unit=signal_unit)


def record_warnings(record) -> list[str]:
    return fit_warnings(record_result(record))


def record_row(record, curve_label: str) -> dict:
    """记录表的一行：曲线、模型、状态、指标与原因（`fit_ui._render_records` 与组合模型记录表）。"""
    result = record.result
    row = {
        "record_id": record.record_id,
        "曲线": curve_label,
        "模型": record.model.get("model") or record.model.get("family") or record.engine,
        "状态": "成功",
        "R²": result.get("r_squared"),
        "RMSE": result.get("rmse"),
        "AICc": result.get("aicc"),
        "BIC": result.get("bic"),
        "原因": None,
    }
    return row


def failure_row(failure, curve_label: str) -> dict:
    return {
        "record_id": None, "曲线": curve_label, "模型": failure.model, "状态": "失败",
        "R²": None, "RMSE": None, "AICc": None, "BIC": None, "原因": failure.error,
    }


def format_cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return f"{float(value):.6g}"
