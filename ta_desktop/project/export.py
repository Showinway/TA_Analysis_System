"""拟合记录的导出格式（计划 5.3 的"导出 CSV"与"导出 JSON 摘要"）。

两者都不是完整实验记录：CSV 只给后续绘图计算用的数值，JSON 摘要给参数交换，
完整记录始终以 `.taproj` 工程文件为准。

二维（组合模型）结果需要调用方在 `build_record` 时把 `time` 与 `wavelength`
一并放进 `arrays`，否则矩阵导出无法写出坐标轴。
"""
from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path

import numpy as np

from ..core.analysis import TAData
from ..core.analysis import matrix_csv as core_matrix_csv
from .errors import ProjectError
from .model import SCHEMA_VERSION, SOFTWARE_VERSION, apply_recipe

SUMMARY_KIND = "ta-fit-summary"
DATASET_KIND = "ta-dataset-processing"
METRIC_KEYS = ("rmse", "rss", "aicc", "bic", "condition", "basis_condition",
               "r_squared", "converged", "n", "k", "fit_span", "time_unit")

# 配方步骤参数所用单位：time 在导出时替换成数据集的时间单位
STEP_UNITS = {"time_shift": "time", "background": "time", "sign_flip": "time",
              "chirp": "time", "pump_scatter": "nm", "wavelength": "nm",
              "cnr": "points", "median": "points", "smooth": "points"}


def record_parameters(record) -> list[dict]:
    """读取记录里的参数表；返回副本，调用方改动不会影响记录。"""
    return copy.deepcopy(record.result.get("parameter_table", []))


def _unit_tag(unit: str | None) -> str:
    return {"μs": "us"}.get(unit, unit or "")


def _fmt(value) -> str:
    return "" if value is None else f"{float(value):.9g}"


def summary_payload(record, *, matches_current_input: bool | None = None) -> dict:
    metrics = {key: record.result[key] for key in METRIC_KEYS if key in record.result}
    snapshot = record.input_snapshot
    return {
        "kind": SUMMARY_KIND,
        "schema_version": SCHEMA_VERSION,
        "software_version": SOFTWARE_VERSION,
        "note": "拟合摘要，不含数组与工程对象；完整记录见 .taproj 工程文件",
        "record_id": record.record_id,
        "created_at": record.created_at,
        "engine": record.engine,
        "curve_ids": list(record.curve_ids),
        "source": {"dataset_id": record.dataset_id,
                   "filename": snapshot.get("source_filename"),
                   "content_sha256": snapshot.get("content_sha256"),
                   "time_unit": snapshot.get("time_unit"),
                   "signal_unit": snapshot.get("signal_unit")},
        "model": record.model,
        "input_signature": record.input_signature,
        "input_snapshot": snapshot,
        "matches_current_input": matches_current_input,
        "parameters": record_parameters(record),
        "metrics": metrics,
        "warnings": list(record.result.get("warnings", [])),
        "point_exclusions": record.result.get("exclusion"),
    }


def summary_json(record, *, matches_current_input: bool | None = None) -> str:
    return json.dumps(summary_payload(record, matches_current_input=matches_current_input),
                      ensure_ascii=False, indent=2, default=str)


def parameter_csv(record) -> str:
    rows = record_parameters(record)
    if not rows:
        raise ProjectError("该记录没有可导出的参数表")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["name", "value", "unit", "standard_error", "interval_low",
                     "interval_high", "bound_low", "bound_high"])
    for row in rows:
        interval = row["interval"] or [None, None]
        bounds = row["bounds"] or [None, None]
        writer.writerow([row["name"], _fmt(row["value"]), row["unit"] or "",
                         _fmt(row["standard_error"]), _fmt(interval[0]), _fmt(interval[1]),
                         _fmt(bounds[0]), _fmt(bounds[1])])
    return buffer.getvalue()


def curve_csv(record) -> str:
    """一维结果：时间、观测、拟合、残差四列，时间列名带单位。"""
    arrays = record.arrays
    fitted = np.asarray(arrays.get("fitted"), dtype=float) if "fitted" in arrays else None
    if fitted is None or fitted.ndim != 1 or "time" not in arrays:
        raise ProjectError("该记录不是一维曲线结果，请改用矩阵导出")
    time = np.asarray(arrays["time"], dtype=float)
    observed = np.asarray(arrays.get("observed", np.full_like(fitted, np.nan)), dtype=float)
    tag = _unit_tag(record.result.get("time_unit"))
    header = [f"time_{tag}" if tag else "time", "observed", "fitted", "residual"]
    buffer = io.StringIO()
    np.savetxt(buffer, np.column_stack([time, observed, fitted, observed - fitted]),
               delimiter=",", fmt="%.9g", header=",".join(header), comments="")
    return buffer.getvalue()


def matrix_export(record, name: str) -> str:
    """二维结果：按 core.matrix_csv 的格式写出指定数组。"""
    arrays = record.arrays
    value = np.asarray(arrays[name], dtype=float) if name in arrays else None
    if value is None or value.ndim != 2:
        raise ProjectError(f"该记录没有二维数组：{name}")
    if "wavelength" not in arrays or "time" not in arrays:
        raise ProjectError("二维结果缺少波长或时间轴，请在 build_record 时一并传入")
    return core_matrix_csv(TAData(np.asarray(arrays["wavelength"], dtype=float),
                                  np.asarray(arrays["time"], dtype=float), value, name))


def dataset_matrix_csv(dataset) -> str:
    """处理后矩阵 CSV（范围表 25）：只取决于数据集与配方，与显示归一化无关。"""
    return core_matrix_csv(apply_recipe(dataset))


def dataset_processing_payload(dataset) -> dict:
    """数据集处理记录（范围表 26）：数据来源、有序处理步骤、啁啾信息与单位。"""
    unit = dataset.time_unit
    steps = []
    for order, step in enumerate(dataset.recipe.ordered(), start=1):
        step_unit = STEP_UNITS[step.kind]
        steps.append({"order": order, "kind": step.kind,
                      "params": copy.deepcopy(step.params),
                      "unit": unit if step_unit == "time" else step_unit})
    chirp = None
    if dataset.chirp is not None:
        chirp = {"sha256": dataset.recipe.chirp_sha256,
                 "degree": dataset.recipe.chirp_degree,
                 "unit": unit,
                 "by_wavelength": [[float(wavelength), float(shift)] for wavelength, shift
                                   in zip(dataset.data.wavelength, dataset.chirp)]}
    return {
        "kind": DATASET_KIND,
        "schema_version": SCHEMA_VERSION,
        "software_version": SOFTWARE_VERSION,
        "note": "数据集处理记录：处理后矩阵见同名 _processed.csv；完整工程见 .taproj 工程文件",
        "dataset_id": dataset.dataset_id,
        "source": {"filename": dataset.source_filename,
                   "content_sha256": dataset.content_sha256,
                   "family": dataset.family,
                   "time_unit": dataset.time_unit,
                   "signal_unit": dataset.signal_unit,
                   "unit_source": dataset.unit_source,
                   "unit_evidence": copy.deepcopy(dataset.unit_evidence),
                   "provenance": copy.deepcopy(dataset.provenance)},
        "output": {"time_unit": dataset.time_unit, "signal_unit": dataset.signal_unit,
                   "matrix_csv": f"{Path(dataset.source_filename).stem}_processed.csv"},
        "steps": steps,
        "chirp": chirp,
    }


def dataset_processing_json(dataset) -> str:
    return json.dumps(dataset_processing_payload(dataset), ensure_ascii=False, indent=2,
                      default=str)


def export_dataset(dataset, folder) -> list[Path]:
    """写出处理后矩阵 CSV 与处理参数 JSON，返回写出的文件路径。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(dataset.source_filename).stem
    matrix = folder / f"{stem}_processed.csv"
    matrix.write_text(dataset_matrix_csv(dataset), encoding="utf-8")
    parameters = folder / f"{stem}_processing.json"
    parameters.write_text(dataset_processing_json(dataset), encoding="utf-8")
    return [matrix, parameters]


def export_record(record, folder, *, matches_current_input: bool | None = None) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = f"fit-{record.record_id}"
    written = []

    def write(suffix: str, text: str) -> None:
        target = folder / f"{base}{suffix}"
        target.write_text(text, encoding="utf-8")
        written.append(target)

    write(".json", summary_json(record, matches_current_input=matches_current_input))
    if record_parameters(record):
        write("-parameters.csv", parameter_csv(record))
    fitted = np.asarray(record.arrays["fitted"]) if "fitted" in record.arrays else None
    if fitted is not None and fitted.ndim == 1 and "time" in record.arrays:
        write("-curve.csv", curve_csv(record))
    elif fitted is not None and fitted.ndim == 2 and "time" in record.arrays:
        write("-fitted.csv", matrix_export(record, "fitted"))
        if "residual" in record.arrays:
            write("-residual.csv", matrix_export(record, "residual"))
    return written
