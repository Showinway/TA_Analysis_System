"""拟合编排（移植自旧平台 `fit_ui.py` 的非渲染逻辑）。

入口只有两个：`blocking_reasons()` 给出当前输入不能拟合的原因，`run_fit()` 执行拟合并
返回记录与失败项。所有进入签名的输入（模式、模型体系、模型、窗口、零点、IRF、指数项数、
波长范围、全局搜索、排除点）都写进记录的 `model` 或 `excluded_points`，
因此记录是否过期仍由 `project.record_is_current()` 判定，编排层不引入新的签名输入。
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field

import numpy as np

from ..core.analysis import (TAData, extract_kinetic_curve, fit_global, fit_kinetics)
from ..core.analysis import suggest_initial as core_suggest_initial
from ..core.math_analysis import fit_matrix
from ..core.math_analysis import window as matrix_window
from ..project.errors import ProjectError
from ..project.model import Curve, Dataset, FitRecord, apply_recipe, build_record
from ..project.signature import input_signature
from .errors import ServiceError
from .points import (MINIMUM_POINTS, filtered_curve, filtered_curve_matrix,
                     information_criteria, point_mask, sampled_wavelengths,
                     single_curve_matrix)

FIT_MODES = ("独立动力学拟合", "多条共享参数动力学", "完整二维矩阵")
ENGINES = ("标准寿命模型", "数学组合模型")
CURVE_MODELS = ("1 指数", "2 指数", "3 指数", "4 指数", "拉伸指数", "上升-衰减")
IRF_UNSUPPORTED_MODELS = ("拉伸指数", "上升-衰减")  # core.fit_kinetics 只对指数模型做 IRF 卷积
LIFETIME_UNSTABLE = "指数项正负振幅相互抵消，加权寿命不稳定；请分别查看各组分寿命。"
TAU_A_DEFINITION = "τA = Σ(aᵢ·τᵢ) / Σaᵢ（带符号振幅加权）"
TAU_I_DEFINITION = "τI = Σ(aᵢ·τᵢ²) / Σ(aᵢ·τᵢ)（积分贡献加权）"
MIXED_TERMS = ("exp", "stretch", "rise", "osc")
MIXED_GROUPS = (("background", "常数背景"), ("exponential", "指数动力学整体"),
                ("stretched", "拉伸指数整体"), ("rise_decay", "上升–衰减整体"),
                ("oscillation", "独立振荡整体"), ("modulation", "振荡调制修正整体"))
NUMERIC_ERRORS = (ValueError, np.linalg.LinAlgError, ArithmeticError)
PREPROCESS_ERRORS = (ProjectError, KeyError, TypeError, *NUMERIC_ERRORS)


@dataclass
class FitRequest:
    mode: str
    engine: str
    time_range: tuple[float, float]
    models: tuple[str, ...] = ()
    mixed_configs: tuple[dict, ...] = ()
    time_zero: float = 0.0
    irf: float = 0.0
    components: int = 1
    wavelength_range: tuple[float, float] | None = None
    global_search: bool = False
    exclusions: dict[str, set[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class FitFailure:
    """本次拟合中失败的一项；失败项不写入工程文件。"""
    curve_id: str | None
    curve_label: str
    model: str
    error: str


@dataclass
class FitOutcome:
    records: list[FitRecord] = field(default_factory=list)
    failures: list[FitFailure] = field(default_factory=list)


def model_config(dataset: Dataset, request: FitRequest) -> dict:
    """写进记录与签名的模型设置；单位取自数据集，不读全局显示单位。"""
    return {
        "mode": request.mode,
        "engine": request.engine,
        "models": list(request.models),
        "mixed": [copy.deepcopy(config) for config in request.mixed_configs],
        "time_range": [float(value) for value in request.time_range],
        "time_zero": float(request.time_zero),
        "irf": float(request.irf),
        "components": int(request.components),
        "wavelength_range": (None if request.wavelength_range is None
                             else [float(value) for value in request.wavelength_range]),
        "global_search": bool(request.global_search),
        "time_unit": dataset.time_unit,
        "signal_unit": dataset.signal_unit,
    }


def _processed(dataset: Dataset) -> TAData:
    """配方预处理；配方本身或数值上的任何异常都转成 ServiceError。

    `blocking_reasons()` 把这里的 ServiceError 变成阻塞原因，`run_fit()`、
    `suggest_initial()` 与 `compare_models()` 直接向外抛出，原始异常类型不外泄。
    """
    try:
        if dataset.family == "kinetics":
            values = np.asarray(dataset.data.values, dtype=float)
            return TAData(np.arange(1, values.shape[1] + 1, dtype=float),
                          dataset.data.axis.copy(), values.T.copy(), dataset.source_filename,
                          dataset.time_unit)
        return apply_recipe(dataset)
    except ServiceError:
        raise
    except PREPROCESS_ERRORS as exc:
        raise ServiceError(f"预处理失败：{exc}") from exc


def _family(config: dict) -> str:
    return "振荡调制" if config.get("composition") == "modulation" else "线性叠加"


def _requested_exclusions(curve_ids, request: FitRequest) -> list[int]:
    """记录里保存的排除点：取请求给出的原始下标并集，不依赖数据。"""
    return sorted({int(index) for curve_id in curve_ids
                   for index in request.exclusions.get(curve_id, ())})


def record_matches(dataset: Dataset, curves: list[Curve], record: FitRecord,
                   request: FitRequest) -> bool:
    """记录是否仍对应当前输入：数据、曲线、模型设置与排除点全部按当前请求重算签名。"""
    extra = {key: record.model[key] for key in ("model", "family") if key in record.model}
    model = {**model_config(dataset, request), **extra}
    by_id = {curve.curve_id: curve for curve in curves}
    selected = [by_id[curve_id] for curve_id in record.curve_ids if curve_id in by_id]
    if len(selected) != len(record.curve_ids):
        return False
    excluded = _requested_exclusions(record.curve_ids, request)
    return input_signature(dataset, selected, excluded, model) == record.input_signature


def _record(dataset, curves, *, engine, model, excluded_points, result, arrays=None):
    try:
        return build_record(dataset, curves, engine=engine, model=model,
                            excluded_points=excluded_points, result=result, arrays=arrays)
    except ProjectError as exc:
        raise ServiceError(str(exc)) from exc


def blocking_reasons(dataset: Dataset, curves: list[Curve], request: FitRequest) -> list[str]:
    """返回阻止拟合的原因；空列表表示可以拟合。"""
    reasons = []
    if request.mode not in FIT_MODES:
        reasons.append(f"未知拟合对象：{request.mode}")
    if request.engine not in ENGINES:
        reasons.append(f"未知模型体系：{request.engine}")
    if dataset.family == "spectrum":
        reasons.append("光谱数据集没有时间轴，不能拟合。")
    elif dataset.family != "matrix" and request.mode == "完整二维矩阵":
        reasons.append("完整二维矩阵拟合只适用于矩阵数据集。")
    for curve in curves:
        if curve.dataset_id != dataset.dataset_id:
            reasons.append(f"曲线 {curve.curve_id} 不属于数据集 {dataset.source_filename}。")
    if request.mode == "独立动力学拟合" and not curves:
        reasons.append("独立动力学拟合至少需要一条动力学曲线。")
    if request.mode == "多条共享参数动力学" and len(curves) < 2:
        reasons.append("共享参数拟合至少需要两条动力学曲线。")
    if request.mode == "完整二维矩阵" and request.wavelength_range is None:
        reasons.append("完整二维矩阵拟合需要波长范围。")
    if not np.isfinite(np.asarray(request.time_range, dtype=float)).all():
        reasons.append("拟合时间范围必须是有限数值。")
    if not np.isfinite(request.irf) or request.irf < 0:
        reasons.append("高斯 IRF FWHM 必须是非负有限数值。")

    if request.engine == "标准寿命模型":
        if request.mode == "独立动力学拟合":
            if not request.models:
                reasons.append("至少选择一个拟合模型。")
            for model in request.models:
                if model not in CURVE_MODELS:
                    reasons.append(f"未知拟合模型：{model}")
                elif request.irf > 0 and model in IRF_UNSUPPORTED_MODELS:
                    reasons.append(f"{model} 不支持 IRF 卷积：IRF 卷积只适用于指数模型。")
    elif request.engine == "数学组合模型":
        if not request.mixed_configs:
            reasons.append("至少配置一个数学组合模型。")
        for config in request.mixed_configs:
            if not any(config.get(name) for name in MIXED_TERMS):
                reasons.append("数学组合模型至少需要一个时间函数项。")
            if config.get("irf", 0) > 0 and any(config.get(name)
                                                for name in ("stretch", "rise", "osc")):
                reasons.append("混合模型中的拉伸、上升–衰减或阻尼振荡暂不支持 IRF 卷积；"
                               "请将 IRF 设为 0。")
            if config.get("composition") == "modulation" and not (
                    config.get("exp") and config.get("osc") and config.get("modulated_exp")):
                reasons.append("振荡调制模型必须至少包含一个指数、一个振荡，"
                               "并选择至少一个被调制指数。")
            if config.get("osc") and (
                    config["period_min"] >= config["period_max"] or
                    any(not config["period_min"] < period < config["period_max"]
                        for period in config["period_initial"])):
                reasons.append("振荡周期初值必须严格处于上下界之间。")

    if reasons:
        return reasons
    try:
        data = _processed(dataset)
    except ServiceError as exc:
        return [str(exc)]
    for curve in curves:
        try:
            time, values = extract_kinetic_curve(data, curve.spec())
        except NUMERIC_ERRORS as exc:
            reasons.append(str(exc))
            continue
        mask = (point_mask(len(time), time, request.time_range,
                           request.exclusions.get(curve.curve_id, ()))
                & np.isfinite(values))
        if np.count_nonzero(mask) < MINIMUM_POINTS:
            reasons.append(f"至少一条动力学曲线在当前窗口排除噪声后不足 "
                           f"{MINIMUM_POINTS} 个有限点。")
            break
    return reasons


def run_fit(dataset: Dataset, curves: list[Curve], request: FitRequest) -> FitOutcome:
    """按模式与模型体系执行拟合，返回记录与失败项。"""
    reasons = blocking_reasons(dataset, curves, request)
    if reasons:
        raise ServiceError("；".join(reasons))
    data = _processed(dataset)
    config = model_config(dataset, request)
    if request.engine == "标准寿命模型":
        if request.mode == "独立动力学拟合":
            return _standard_independent(dataset, curves, request, data, config)
        if request.mode == "多条共享参数动力学":
            return _shared(dataset, curves, request, data, config)
        return _global(dataset, request, data, config)
    if request.mode == "独立动力学拟合":
        return _mixed_independent(dataset, curves, request, data, config)
    if request.mode == "多条共享参数动力学":
        return _shared(dataset, curves, request, data, config)
    return _mixed_matrix(dataset, request, data, config)


def _standard_independent(dataset, curves, request, data, config) -> FitOutcome:
    outcome = FitOutcome()
    for curve in curves:
        spec = curve.spec()
        try:
            time, values, metadata = filtered_curve(
                data, spec, request.time_range,
                request.exclusions.get(curve.curve_id, ()))
        except NUMERIC_ERRORS as exc:
            outcome.failures.append(FitFailure(curve.curve_id, spec.label,
                                               "，".join(request.models), str(exc)))
            continue
        for model in request.models:
            try:
                result = fit_kinetics(time, values, model, *request.time_range,
                                      request.time_zero, request.irf)
                aicc, bic = information_criteria(result)
            except NUMERIC_ERRORS as exc:
                outcome.failures.append(FitFailure(curve.curve_id, spec.label, model, str(exc)))
                continue
            result = {**result, "aicc": aicc, "bic": bic,
                      "sampled_wavelengths": sampled_wavelengths(data, spec),
                      "exclusion": metadata}
            outcome.records.append(_record(
                dataset, [curve], engine="kinetics", model={**config, "model": model},
                excluded_points=_requested_exclusions([curve.curve_id], request),
                result=result))
    return outcome


def _shared(dataset, curves, request, data, config) -> FitOutcome:
    """多条曲线共享参数：标准模型用固定组合配置，组合模型用调用方给的配置。"""
    specs = [curve.spec() for curve in curves]
    exclusions = {spec.identity: request.exclusions.get(curve.curve_id, ())
                  for spec, curve in zip(specs, curves)}
    try:
        matrix, metadata = filtered_curve_matrix(data, specs, request.time_range, exclusions)
        if request.engine == "标准寿命模型":
            matrix_config = {
                "exp": int(request.components), "stretch": 0, "rise": 0, "osc": 0,
                "offset": True, "t0": float(request.time_zero), "irf": float(request.irf),
                "period_min": 1e-9,
                "period_max": max(float(np.ptp(matrix.time)), 1e-8),
                "period_initial": [], "starts": 4,
            }
            model = config
        else:
            matrix_config = dict(request.mixed_configs[0])
            model = {**config, "family": _family(matrix_config)}
        result = fit_matrix(matrix, matrix_config)
    except NUMERIC_ERRORS as exc:
        raise ServiceError(str(exc)) from exc
    result.update(time=matrix.time, observed=matrix.signal,
                  curve_labels=[spec.label for spec in specs],
                  curve_identities=[curve.curve_id for curve in curves],
                  exclusion=metadata)
    record = _record(dataset, curves, engine="shared", model=model,
                     excluded_points=_requested_exclusions(
                         [curve.curve_id for curve in curves], request),
                     result=result, arrays={"wavelength": matrix.wavelength})
    return FitOutcome([record], [])


def _global(dataset, request, data, config) -> FitOutcome:
    try:
        result = fit_global(data, *request.wavelength_range, *request.time_range,
                            int(request.components), float(request.time_zero),
                            float(request.irf), bool(request.global_search))
    except NUMERIC_ERRORS as exc:
        raise ServiceError(str(exc)) from exc
    record = _record(dataset, [], engine="global", model=config,
                     excluded_points=[], result=result)
    return FitOutcome([record], [])


def _mixed_independent(dataset, curves, request, data, config) -> FitOutcome:
    outcome = FitOutcome()
    for curve in curves:
        spec = curve.spec()
        try:
            matrix, metadata = single_curve_matrix(
                data, spec, request.time_range,
                request.exclusions.get(curve.curve_id, ()))
        except NUMERIC_ERRORS as exc:
            outcome.failures.append(FitFailure(curve.curve_id, spec.label,
                                               "全部候选模型", str(exc)))
            continue
        for mixed in request.mixed_configs:
            family = _family(mixed)
            try:
                result = fit_matrix(matrix, dict(mixed))
            except NUMERIC_ERRORS as exc:
                outcome.failures.append(FitFailure(curve.curve_id, spec.label, family, str(exc)))
                continue
            result.update(time=matrix.time, observed=matrix.signal,
                          curve_labels=[spec.label],
                          sampled_wavelengths=sampled_wavelengths(data, spec),
                          exclusion=metadata)
            outcome.records.append(_record(
                dataset, [curve], engine="matrix", model={**config, "family": family},
                excluded_points=_requested_exclusions([curve.curve_id], request),
                result=result, arrays={"wavelength": matrix.wavelength}))
    return outcome


def _mixed_matrix(dataset, request, data, config) -> FitOutcome:
    mixed = dict(request.mixed_configs[0])
    try:
        matrix = matrix_window(data, request.wavelength_range, request.time_range)
        result = fit_matrix(matrix, mixed)
    except NUMERIC_ERRORS as exc:
        raise ServiceError(str(exc)) from exc
    result.update(time=matrix.time, wavelength=matrix.wavelength, observed=matrix.signal)
    record = _record(dataset, [], engine="matrix", model={**config, "family": _family(mixed)},
                     excluded_points=[], result=result)
    return FitOutcome([record], [])


def window_stability(record: FitRecord) -> list[dict]:
    """两端各裁去约 10% 时间点后重拟合，检查参数是否随窗口漂移。

    矩阵型记录（共享参数、组合模型）沿用旧平台 `fit_ui.py:2174`：以原参数为初值重跑
    `fit_matrix`。单条动力学记录没有源矩阵，按同一裁剪规则用记录里的模型设置重跑
    `fit_kinetics`。每行给出窗口、收敛情况、RMSE 与参数；重拟合失败时给原因。
    """
    time = record.arrays.get("time")
    observed = record.arrays.get("observed")
    if time is None or observed is None:
        raise ServiceError("该记录不包含窗口稳定性检查所需的矩阵、参数与配置。")
    time = np.asarray(time, dtype=float)
    trimmed = max(1, len(time) // 10)
    windows = (("去早端", slice(trimmed, None)), ("去晚端", slice(None, -trimmed)))
    config = record.result.get("config")
    parameters = record.arrays.get("parameters")
    if config is not None and parameters is not None:
        return _matrix_stability(record, time, observed, config, parameters, windows)
    if record.engine == "kinetics" and record.model.get("model") is not None:
        return _kinetics_stability(record, time, observed, windows)
    raise ServiceError("该记录不包含窗口稳定性检查所需的矩阵、参数与配置。")


def _matrix_stability(record, time, observed, config, parameters, windows) -> list[dict]:
    observed = np.atleast_2d(np.asarray(observed, dtype=float))
    wavelength = record.arrays.get("wavelength")
    if wavelength is None:
        wavelength = np.arange(1, len(observed) + 1, dtype=float)
    rows = []
    for label, selection in windows:
        try:
            subset = TAData(wavelength, time[selection], observed[:, selection], "")
            refit = fit_matrix(subset, dict(config), parameters)
        except NUMERIC_ERRORS as exc:
            rows.append({"窗口": label, "错误": str(exc)})
            continue
        rows.append({"窗口": label, "收敛": bool(refit["converged"]),
                     "rmse": float(refit["rmse"]),
                     "参数": {name: float(value)
                            for name, value in zip(refit["names"], refit["parameters"])}})
    return rows


def _kinetics_stability(record, time, observed, windows) -> list[dict]:
    """单条动力学记录：裁剪后按记录的模型、窗口、零点与 IRF 重拟合。"""
    model = record.model["model"]
    time_range = record.model.get("time_range") or [float(time.min()), float(time.max())]
    observed = np.asarray(observed, dtype=float)
    rows = []
    for label, selection in windows:
        try:
            refit = fit_kinetics(time[selection], observed[selection], model,
                                 float(time_range[0]), float(time_range[1]),
                                 float(record.model.get("time_zero", 0.0)),
                                 float(record.model.get("irf", 0.0)))
        except NUMERIC_ERRORS as exc:
            rows.append({"窗口": label, "错误": str(exc)})
            continue
        rows.append({"窗口": label, "收敛": True, "rmse": float(refit["rmse"]),
                     "r_squared": float(refit["r_squared"]),
                     "参数": {name: float(value)
                            for name, value in refit["parameters"].items()}})
    return rows


def lifetime_summary(record: FitRecord) -> dict:
    """按模型适用性给出寿命汇总；数值沿用旧平台 `fit_ui._lifetime_summary`。

    多指数给 τA 与 τI（带符号振幅加权、积分贡献加权），并保留各分量振幅与寿命；
    拉伸指数给特征时间与积分平均时间，上升–衰减给衰减时间，单指数给寿命。
    汇总不适用（如二维或共享参数记录）时 `kind` 为 `none`。
    """
    unit = record.result.get("time_unit") or ""
    parameters = record.result.get("parameters")
    model = record.model.get("model")
    if not isinstance(parameters, dict) or model is None:
        return {"kind": "none", "unit": unit}
    if model == "拉伸指数":
        tau, beta = parameters.get("tau"), parameters.get("beta")
        if tau and beta and beta > 0:
            return {"kind": "stretched", "unit": unit, "tau": float(tau),
                    "mean": float(tau * math.gamma(1 + 1 / beta))}
    elif model == "上升-衰减":
        tau = parameters.get("tau_decay")
        if tau:
            return {"kind": "rise_decay", "unit": unit, "tau_decay": float(tau)}
    elif model == "1 指数":
        tau = parameters.get("tau_1", parameters.get("tau"))
        if tau:
            return {"kind": "single", "unit": unit, "tau": float(tau)}
    else:
        weighted = _weighted_lifetimes(
            [(parameters.get(f"amplitude_{index}"), parameters.get(f"tau_{index}"))
             for index in range(1, 5)
             if parameters.get(f"amplitude_{index}") is not None], unit)
        if weighted["kind"] != "none":
            return weighted
    return {"kind": "none", "unit": unit}


def _weighted_lifetimes(pairs, unit: str) -> dict:
    components = [{"amplitude": float(amplitude), "tau": float(tau)}
                  for amplitude, tau in pairs
                  if amplitude is not None and tau is not None
                  and np.isfinite(amplitude) and np.isfinite(tau) and tau > 0]
    if not components:
        return {"kind": "none", "unit": unit}
    amplitudes = np.asarray([item["amplitude"] for item in components])
    lifetimes = np.asarray([item["tau"] for item in components])
    denominator = float(np.sum(amplitudes))
    area = float(np.sum(amplitudes * lifetimes))
    scale = float(np.sum(np.abs(amplitudes)))
    if (abs(denominator) <= 1e-8 * scale
            or abs(area) <= 1e-8 * float(np.sum(np.abs(amplitudes * lifetimes)))):
        return {"kind": "weighted", "unit": unit, "unstable": LIFETIME_UNSTABLE,
                "components": components}
    return {"kind": "weighted", "unit": unit,
            "tau_a": float(np.sum(amplitudes * lifetimes) / denominator),
            "tau_i": float(np.sum(amplitudes * lifetimes ** 2) / area),
            "components": components}


def mixed_row_count(record: FitRecord) -> int:
    """组合模型结果的行数：单条曲线为 1，共享参数为曲线数，二维矩阵为波长数。"""
    coefficients = record.arrays.get("coefficients")
    if coefficients is None:
        return 0
    coefficients = np.asarray(coefficients)
    return 1 if coefficients.ndim == 1 else int(coefficients.shape[1])


def _mixed_group(label: str) -> str:
    """基函数列归到哪个物理模块；分组规则同旧平台 `fit_ui.mixed_group_decomposition`。"""
    if label == "offset":
        return "background"
    if re.fullmatch(r"exp\d+", label):
        return "exponential"
    if re.fullmatch(r"stretch\d+", label):
        return "stretched"
    if re.fullmatch(r"rise\d+", label):
        return "rise_decay"
    if re.fullmatch(r"exp\d+×osc\d+\.(cos|sin)", label):
        return "modulation"
    if re.fullmatch(r"osc\d+\.(cos|sin)", label):
        return "oscillation"
    return "exponential"


def mixed_components(record: FitRecord, row_index: int = 0) -> list[dict]:
    """某一行的分量贡献：基函数列乘系数后按模块求和，各模块相加即该行的拟合值。"""
    labels = record.result.get("labels")
    basis = record.arrays.get("basis")
    coefficients = record.arrays.get("coefficients")
    if not labels or basis is None or coefficients is None:
        raise ServiceError("该记录不包含组合模型的分量信息。")
    basis = np.asarray(basis, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float)
    column = coefficients if coefficients.ndim == 1 else coefficients[:, row_index]
    totals: dict[str, np.ndarray] = {}
    for index, label in enumerate(labels):
        key = _mixed_group(str(label))
        totals[key] = totals.get(key, np.zeros(basis.shape[0])) + basis[:, index] * float(column[index])
    return [{"key": key, "label": text, "values": totals[key]}
            for key, text in MIXED_GROUPS if key in totals]


def suggest_initial(dataset: Dataset, curve: Curve, request: FitRequest) -> dict:
    """窗口内的背景、振幅与 1/e 寿命初值建议。"""
    data = _processed(dataset)
    try:
        time, values, _ = filtered_curve(
            data, curve.spec(), request.time_range,
            request.exclusions.get(curve.curve_id, ()))
        return core_suggest_initial(time, values, *request.time_range, request.time_zero)
    except NUMERIC_ERRORS as exc:
        raise ServiceError(str(exc)) from exc


def compare_models(dataset: Dataset, curve: Curve, request: FitRequest) -> list[dict]:
    """按 AICc 比较 1–3 指数；AICc 更低不等于物理上更合理。

    排序与数值沿用 `core.analysis.compare_exponential_models`（`analysis.py:587`）。旧平台把
    失败的模型直接丢掉，这里给每个失败模型留一行并写明原因，失败项排在成功项之后。
    """
    data = _processed(dataset)
    try:
        time, values, _ = filtered_curve(
            data, curve.spec(), request.time_range,
            request.exclusions.get(curve.curve_id, ()))
    except NUMERIC_ERRORS as exc:
        raise ServiceError(str(exc)) from exc
    rows, failures = [], []
    for count in (1, 2, 3):
        model = f"{count} 指数"
        try:
            result = fit_kinetics(time, values, model, *request.time_range,
                                  request.time_zero, request.irf)
        except NUMERIC_ERRORS as exc:
            failures.append({"model": model, "error": str(exc)})
            continue
        n, k = len(result["time"]), 1 + 2 * count
        if n <= k + 1:
            failures.append({"model": model, "error": "时间点不足以支持该指数阶数"})
            continue
        floor = max(np.finfo(float).eps * float(np.sum(result["observed"] ** 2)), 1e-300)
        sse = max(float(np.sum((result["observed"] - result["fitted"]) ** 2)), floor)
        aicc = n * np.log(sse / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
        rows.append({"model": model, "aicc": float(aicc),
                     "r_squared": result["r_squared"], "rmse": result["rmse"]})
    if not rows:
        raise ServiceError("当前范围无法比较指数模型")
    return sorted(rows, key=lambda item: item["aicc"]) + failures
