"""工程对象模型：数据集、配方、曲线、拟合记录、视图状态。

字段命名遵循计划 5.5：不再使用 `_ps` 后缀，时间单位作为显式字段保存。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid

import numpy as np

from ..core.analysis import KineticCurveSpec, TAData, TraceData, process
from ..core.display_units import TIME_TO_PS
from .errors import ProjectError
from .signature import input_signature

SCHEMA_VERSION = 1
SOFTWARE_VERSION = "0.1.0"

# core.process 的执行顺序固定；配方按此顺序记录实际执行顺序
CANONICAL_ORDER = ("time_shift", "pump_scatter", "background", "cnr", "median",
                   "chirp", "smooth", "sign_flip", "wavelength")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class RecipeStep:
    kind: str
    params: dict = field(default_factory=dict)
    enabled: bool = True

    def __post_init__(self):
        if self.kind not in CANONICAL_ORDER:
            raise ProjectError(f"未知配方步骤：{self.kind}")


@dataclass
class Recipe:
    steps: list[RecipeStep] = field(default_factory=list)
    chirp_sha256: str | None = None
    chirp_degree: int = 0
    chirp_text: str | None = None  # 啁啾点原文：重开工程后仍可改插值方式

    def add(self, step: RecipeStep) -> None:
        if any(existing.kind == step.kind for existing in self.steps):
            raise ProjectError(f"配方步骤重复：{step.kind}")
        self.steps.append(step)

    def ordered(self) -> list[RecipeStep]:
        return [step for kind in CANONICAL_ORDER
                for step in self.steps if step.kind == kind and step.enabled]


@dataclass
class Dataset:
    dataset_id: str
    source_filename: str
    content_sha256: str
    data: TAData | TraceData
    time_unit: str | None = None
    signal_unit: str = "信号"
    unit_source: str | None = None
    unit_evidence: dict = field(default_factory=dict)
    unit_confirmed: bool = False
    recipe: Recipe = field(default_factory=Recipe)
    chirp: np.ndarray | None = None
    provenance: dict = field(default_factory=dict)

    @property
    def family(self) -> str:
        return "matrix" if isinstance(self.data, TAData) else self.data.kind

    def confirm_time_unit(self, unit: str) -> None:
        if unit not in TIME_TO_PS:
            raise ProjectError(f"未知时间单位：{unit}")
        self.time_unit = unit
        self.unit_source = "user"
        self.unit_confirmed = True

    def require_ready(self) -> None:
        if self.family != "spectrum" and not self.unit_confirmed:
            raise ProjectError(f"数据集 {self.source_filename} 的时间单位尚未确认")


@dataclass
class Curve:
    """一条动力学提取定义：类型、方式与单位都显式保存，随曲线落盘并进入输入签名。"""

    curve_id: str
    dataset_id: str
    start: float
    end: float
    unit: str = "nm"
    label: str | None = None
    excluded_points: list[int] = field(default_factory=list)  # 时间轴下标，属曲线不属数据集
    kind: str = "kinetics"  # 提取类型：按波长范围取动力学
    mode: str | None = None  # 提取方式：point（最近采样点）/ range（区间平均）；留空按端点定

    def __post_init__(self):
        derived = "point" if self.start == self.end else "range"
        if self.mode is None:
            self.mode = derived
        elif self.mode != derived:
            raise ProjectError(f"曲线 {self.curve_id} 的提取方式与端点不一致：{self.mode}")

    @property
    def is_point(self) -> bool:
        return self.mode == "point"

    def spec(self) -> KineticCurveSpec:
        return KineticCurveSpec(self.start, self.end, True, self.label)


@dataclass
class Extraction:
    """一条提取定义：类型、方式与单位都显式保存，不靠端点相等或数据集单位反推。"""

    extraction_id: str
    dataset_id: str
    start: float
    end: float
    kind: str = "spectrum"  # 提取类型：spectrum（光谱，按时间范围）/ kinetics（动力学，按波长范围）
    mode: str = "range"     # 提取方式：point（单点，最近采样点）/ range（区间平均）
    unit: str = "ps"        # 范围所用单位：光谱用数据集时间单位，动力学用 nm
    enabled: bool = True
    label: str | None = None

    @property
    def is_point(self) -> bool:
        return self.mode == "point"


@dataclass
class FitRecord:
    record_id: str
    dataset_id: str
    curve_ids: list[str]
    engine: str
    model: dict
    excluded_points: list[int]
    input_signature: str
    input_snapshot: dict
    result: dict
    arrays: dict = field(default_factory=dict)
    created_at: str = ""
    software_version: str = SOFTWARE_VERSION


@dataclass
class ViewState:
    dataset_id: str | None = None
    curve_id: str | None = None
    cursor_time: float | None = None
    cursor_wavelength: float | None = None
    selection: dict = field(default_factory=dict)
    layout: dict = field(default_factory=dict)
    spectrum_norm: str = "原始值"          # 显示归一化：只影响显示，不进输入签名
    spectrum_reference: float | None = None
    map_norm: str = "原始值"
    kinetics_norm: str = "原始值"
    kinetics_at: float | None = None
    compare_kind: str = "光谱"             # 多文件对比：类型、归一化、提取表与已选文件
    compare_norm: str = "原始值"
    compare_ranges: list[dict] = field(default_factory=list)
    compare_files: list[str] = field(default_factory=list)
    compare_time_range: list[float] | None = None
    compare_unit: str = ""               # 上面时间范围所属单位；换单位后范围作废重算
    active_tab: int = 0
    trace_norm: str = "原始值"
    trace_range: list[float] | None = None
    trace_settings: dict = field(default_factory=dict)
    display_columns: int = 4
    display_ranges: dict = field(default_factory=dict)
    heatmap_axis_mode: str = "linear"
    heatmap_axis_split: float = 0.0
    heatmap_quality: str = "平滑"
    preview_options: dict = field(default_factory=dict)
    appearance: dict = field(default_factory=dict)
    compare_caption: bool = True
    window_geometry: dict = field(default_factory=dict)


def ensure_trace_curves(project: Project) -> None:
    """纯 Kin 的每一列自动成为一条曲线；已有工程不重复创建。"""
    for dataset in project.datasets.values():
        if dataset.family != "kinetics":
            continue
        if any(curve.dataset_id == dataset.dataset_id for curve in project.curves.values()):
            continue
        stem = dataset.source_filename.rsplit(".", 1)[0]
        for index in range(1, dataset.data.values.shape[1] + 1):
            curve_id = uuid.uuid4().hex[:8]
            project.curves[curve_id] = Curve(
                curve_id, dataset.dataset_id, float(index), float(index), unit="column",
                label=f"{stem} · 列{index}", mode="point")


@dataclass
class Project:
    project_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    schema_version: int = SCHEMA_VERSION
    datasets: dict[str, Dataset] = field(default_factory=dict)
    curves: dict[str, Curve] = field(default_factory=dict)
    records: dict[str, FitRecord] = field(default_factory=dict)
    extractions: dict[str, Extraction] = field(default_factory=dict)
    view: ViewState = field(default_factory=ViewState)
    created_at: str = ""
    saved_at: str = ""


def _step_arguments(step: RecipeStep, dataset: Dataset) -> dict:
    params = step.params
    if step.kind == "time_shift":
        return {"time_shift": params["value"]}
    if step.kind == "pump_scatter":
        return {"pump_scatter_range": (params["start"], params["end"])}
    if step.kind == "background":
        return {"background_before": params["before"]}
    if step.kind == "cnr":
        return {"cnr_window": params["window"]}
    if step.kind == "median":
        return {"median_window": params["window"]}
    if step.kind == "chirp":
        if dataset.chirp is None:
            raise ProjectError("配方启用了啁啾矫正，但数据集没有啁啾向量")
        return {"chirp": dataset.chirp}
    if step.kind == "smooth":
        return {"smooth_wavelength": params.get("wavelength", 0),
                "smooth_time": params.get("time", 0)}
    if step.kind == "sign_flip":
        return {"sign_flip_after": params["after"]}
    return {"wavelength_action": params["action"],
            "wavelength_range": (params["start"], params["end"])}


def apply_recipe(dataset: Dataset) -> TAData:
    """按 core.process 的固定顺序执行配方，返回处理后的矩阵。"""
    if not isinstance(dataset.data, TAData):
        raise ProjectError("只有矩阵数据集可以应用配方")
    dataset.require_ready()
    if not dataset.time_unit:
        raise ProjectError("应用配方前必须确认时间单位")
    arguments: dict = {}
    for step in dataset.recipe.ordered():
        arguments.update(_step_arguments(step, dataset))
    return process(dataset.data, time_unit=dataset.time_unit, **arguments)


def normalize_result(result: dict, time_unit: str) -> dict:
    """把 core 的 `_ps` 后缀字段改成显式单位字段（计划 5.5）。"""
    def clean(value):
        if isinstance(value, str):
            return value.replace("_ps", "")
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    normalized = {key[:-3] if key.endswith("_ps") else key: clean(value)
                  for key, value in result.items()}
    normalized["time_unit"] = time_unit
    return normalized


TIME_KEYS = ("tau", "rise", "decay", "damping", "period")


def _is_time(name: str) -> bool:
    return any(key in name for key in TIME_KEYS)


def _optional_float(values, index: int) -> float | None:
    if values is None:
        return None
    value = float(np.asarray(values, dtype=float).reshape(-1)[index])
    return value if np.isfinite(value) else None


def _optional_pair(values, index: int) -> list[float] | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        return None
    pair = [float(array[index, 0]), float(array[index, 1])]
    return pair if np.isfinite(pair).all() else None


def parameter_table(result: dict, time_unit: str) -> list[dict]:
    """把拟合参数整理成一行一项、可直接序列化的表。

    组合模型的参数是数组（与 names 对应），单条动力学模型的参数是字典，全局拟合只有共享寿命；
    三种都归一为同一结构。时间类参数带显式单位，其余不带单位。
    """
    values = result.get("parameters")
    names = result.get("names")
    errors = result.get("standard_errors")
    rows = []
    if names is not None and not isinstance(values, dict):
        for index, name in enumerate(names):
            rows.append({
                "name": str(name).replace("_ps", ""),
                "value": float(np.asarray(values, dtype=float).reshape(-1)[index]),
                "unit": time_unit if _is_time(str(name)) else None,
                "standard_error": _optional_float(errors, index),
                "interval": _optional_pair(result.get("intervals"), index),
                "bounds": _optional_pair(result.get("bounds"), index),
            })
        return rows
    lifetimes = result.get("lifetimes")
    if lifetimes is not None:
        errors = result.get("lifetime_standard_errors")
        for index, value in enumerate(np.asarray(lifetimes, dtype=float).reshape(-1), 1):
            rows.append({
                "name": f"tau_{index}",
                "value": float(value),
                "unit": time_unit,
                "standard_error": _optional_float(errors, index - 1),
                "interval": None,
                "bounds": None,
            })
        return rows
    if isinstance(values, dict):
        for name, value in values.items():
            error = errors.get(name) if isinstance(errors, dict) else None
            rows.append({
                "name": str(name).replace("_ps", ""),
                "value": float(value),
                "unit": time_unit if _is_time(str(name)) else None,
                "standard_error": (float(error) if error is not None
                                   and np.isfinite(float(error)) else None),
                "interval": None,
                "bounds": None,
            })
    return rows


def build_record(dataset: Dataset, curves: list[Curve], *, engine: str, model: dict,
                 excluded_points, result: dict, arrays: dict | None = None,
                 created_at: str | None = None) -> FitRecord:
    """结果里的数组归入 arrays，其余标量留在 result，参数另存为参数表。

    快照、模型与结果一律深拷贝：此后修改数据集、曲线或调用方手上的结果字典，都不会改动已建记录。
    """
    dataset.require_ready()
    excluded = sorted(int(index) for index in excluded_points)
    stored_arrays = {key: np.array(value, copy=True)
                     for key, value in (arrays or {}).items()}
    scalars = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            stored_arrays.setdefault(key, np.array(value, copy=True))
        else:
            scalars[key] = value
    model = copy.deepcopy(model)
    normalized = normalize_result(scalars, dataset.time_unit)
    table = parameter_table(result, dataset.time_unit)
    if table:
        normalized["parameter_table"] = table
    return FitRecord(
        record_id=uuid.uuid4().hex,
        dataset_id=dataset.dataset_id,
        curve_ids=[curve.curve_id for curve in curves],
        engine=engine,
        model=model,
        excluded_points=excluded,
        input_signature=input_signature(dataset, curves, excluded, model),
        input_snapshot={
            "source_filename": dataset.source_filename,
            "content_sha256": dataset.content_sha256,
            "time_unit": dataset.time_unit,
            "signal_unit": dataset.signal_unit,
            "recipe": [{"kind": step.kind, "params": copy.deepcopy(step.params)}
                       for step in dataset.recipe.ordered()],
            "chirp": {"sha256": dataset.recipe.chirp_sha256,
                      "degree": dataset.recipe.chirp_degree},
            "curves": [{"curve_id": curve.curve_id, "start": curve.start,
                        "end": curve.end, "unit": curve.unit, "label": curve.label,
                        "kind": curve.kind, "mode": curve.mode}
                       for curve in curves],
            "curve_ids": [curve.curve_id for curve in curves],
            "excluded_points": excluded,
            "model": copy.deepcopy(model),
        },
        result=copy.deepcopy(normalized),
        arrays=stored_arrays,
        created_at=created_at or utc_now(),
    )
