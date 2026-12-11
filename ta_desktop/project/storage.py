"""工程文件读写（计划 5.2、5.3）。

`.taproj` 是 zip 容器：`manifest.json` 记录对象与数据摘要，`data/` 内存放数组。
写入走同目录临时文件 → 自检 → `os.replace` 原子替换；打开先完整校验再交给调用方，
失败时抛 ProjectError，由调用方保留正在工作的工程。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from ..core.analysis import TAData, TraceData
from .errors import ProjectError
from .model import (SCHEMA_VERSION, SOFTWARE_VERSION, Curve, Dataset, Extraction, FitRecord,
                    Project, Recipe, RecipeStep, ViewState, utc_now)

MANIFEST = "manifest.json"


def _blob_name(kind: str, object_id: str) -> str:
    return f"data/{kind}-{object_id}.npz"


def _blob_bytes(arrays: dict) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _read_blob(archive: zipfile.ZipFile, name: str, expected: str) -> dict:
    try:
        raw = archive.read(name)
    except KeyError as exc:
        raise ProjectError(f"工程文件缺少数据：{name}") from exc
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ProjectError(f"数据与清单摘要不符：{name}")
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as handle:
            return {key: handle[key] for key in handle.files}
    except ValueError as exc:
        raise ProjectError(f"数据块无法解析或含不允许的对象：{name}") from exc


def _dataset_arrays(dataset: Dataset) -> dict:
    arrays = ({"wavelength": dataset.data.wavelength, "time": dataset.data.time,
               "signal": dataset.data.signal}
              if isinstance(dataset.data, TAData)
              else {"axis": dataset.data.axis, "values": dataset.data.values})
    if dataset.chirp is not None:
        arrays["chirp"] = dataset.chirp
    return arrays


def _dump(project: Project) -> tuple[dict, dict]:
    blobs, datasets, curves, records, extractions = {}, {}, {}, {}, {}
    for dataset in project.datasets.values():
        arrays = _dataset_arrays(dataset)
        name = _blob_name("dataset", dataset.dataset_id)
        blobs[name] = _blob_bytes(arrays)
        datasets[dataset.dataset_id] = {
            "source_filename": dataset.source_filename,
            "content_sha256": dataset.content_sha256,
            "family": dataset.family,
            "time_unit": dataset.time_unit,
            "signal_unit": dataset.signal_unit,
            "unit_source": dataset.unit_source,
            "unit_evidence": dataset.unit_evidence,
            "unit_confirmed": dataset.unit_confirmed,
            "provenance": dataset.provenance,
            "recipe": {"steps": [{"kind": step.kind, "params": step.params,
                                  "enabled": step.enabled}
                                 for step in dataset.recipe.steps],
                       "chirp_sha256": dataset.recipe.chirp_sha256,
                       "chirp_degree": dataset.recipe.chirp_degree,
                       "chirp_text": dataset.recipe.chirp_text},
            "blob": name,
            "blob_sha256": hashlib.sha256(blobs[name]).hexdigest(),
        }
    for curve in project.curves.values():
        curves[curve.curve_id] = {"dataset_id": curve.dataset_id, "start": curve.start,
                                  "end": curve.end, "unit": curve.unit,
                                  "label": curve.label,
                                  "kind": curve.kind, "mode": curve.mode,
                                  "excluded_points": list(curve.excluded_points)}
    for extraction in project.extractions.values():
        extractions[extraction.extraction_id] = {
            "dataset_id": extraction.dataset_id, "start": extraction.start,
            "end": extraction.end, "kind": extraction.kind, "mode": extraction.mode,
            "unit": extraction.unit, "enabled": extraction.enabled,
            "label": extraction.label}
    for record in project.records.values():
        entry = {
            "dataset_id": record.dataset_id, "curve_ids": record.curve_ids,
            "engine": record.engine, "model": record.model,
            "excluded_points": record.excluded_points,
            "input_signature": record.input_signature,
            "input_snapshot": record.input_snapshot, "result": record.result,
            "created_at": record.created_at,
            "software_version": record.software_version,
        }
        if record.arrays:
            name = _blob_name("record", record.record_id)
            blobs[name] = _blob_bytes(record.arrays)
            entry["blob"] = name
            entry["blob_sha256"] = hashlib.sha256(blobs[name]).hexdigest()
        records[record.record_id] = entry
    manifest = {
        "schema_version": project.schema_version,
        "software_version": SOFTWARE_VERSION,
        "project_id": project.project_id,
        "created_at": project.created_at,
        "saved_at": project.saved_at,
        "datasets": datasets, "curves": curves, "records": records,
        "extractions": extractions,
        "view": {"dataset_id": project.view.dataset_id, "curve_id": project.view.curve_id,
                 "cursor_time": project.view.cursor_time,
                 "cursor_wavelength": project.view.cursor_wavelength,
                 "selection": project.view.selection, "layout": project.view.layout,
                 "spectrum_norm": project.view.spectrum_norm,
                 "spectrum_reference": project.view.spectrum_reference,
                 "map_norm": project.view.map_norm,
                 "kinetics_norm": project.view.kinetics_norm,
                 "kinetics_at": project.view.kinetics_at,
                 "compare_kind": project.view.compare_kind,
                 "compare_norm": project.view.compare_norm,
                 "compare_ranges": project.view.compare_ranges,
                 "compare_files": project.view.compare_files,
                 "compare_time_range": project.view.compare_time_range,
                 "compare_unit": project.view.compare_unit,
                 "active_tab": project.view.active_tab,
                 "trace_norm": project.view.trace_norm,
                 "trace_range": project.view.trace_range,
                 "trace_settings": project.view.trace_settings,
                 "display_columns": project.view.display_columns,
                 "display_ranges": project.view.display_ranges,
                 "heatmap_axis_mode": project.view.heatmap_axis_mode,
                 "heatmap_axis_split": project.view.heatmap_axis_split,
                 "heatmap_quality": project.view.heatmap_quality,
                 "preview_options": project.view.preview_options,
                 "appearance": project.view.appearance,
                 "compare_caption": project.view.compare_caption,
                 "window_geometry": project.view.window_geometry},
    }
    return manifest, blobs


def _build(manifest: dict, archive: zipfile.ZipFile) -> Project:
    version = manifest.get("schema_version")
    if not isinstance(version, int):
        raise ProjectError("工程清单缺少 schema_version")
    if version > SCHEMA_VERSION:
        raise ProjectError(f"工程由更高版本创建（schema {version}，本程序支持 {SCHEMA_VERSION}）")
    try:
        project = Project(
            project_id=manifest["project_id"], schema_version=version,
            created_at=manifest.get("created_at", ""),
            saved_at=manifest.get("saved_at", ""),
        )
        for dataset_id, entry in manifest["datasets"].items():
            arrays = _read_blob(archive, entry["blob"], entry["blob_sha256"])
            name = entry["source_filename"]
            data = (TAData(arrays["wavelength"], arrays["time"], arrays["signal"],
                           name, entry["time_unit"])
                    if entry["family"] == "matrix"
                    else TraceData(arrays["axis"], arrays["values"], entry["family"], name))
            recipe = Recipe(
                steps=[RecipeStep(step["kind"], step["params"], step["enabled"])
                       for step in entry["recipe"]["steps"]],
                chirp_sha256=entry["recipe"]["chirp_sha256"],
                chirp_degree=entry["recipe"]["chirp_degree"],
                chirp_text=entry["recipe"].get("chirp_text"),
            )
            project.datasets[dataset_id] = Dataset(
                dataset_id=dataset_id, source_filename=name,
                content_sha256=entry["content_sha256"], data=data,
                time_unit=entry["time_unit"], signal_unit=entry["signal_unit"],
                unit_source=entry["unit_source"], unit_evidence=entry["unit_evidence"],
                unit_confirmed=entry["unit_confirmed"], recipe=recipe,
                chirp=arrays.get("chirp"), provenance=entry["provenance"],
            )
        for curve_id, entry in manifest["curves"].items():
            project.curves[curve_id] = Curve(
                curve_id, entry["dataset_id"], entry["start"], entry["end"], entry["unit"],
                entry["label"], kind=entry.get("kind", "kinetics"),
                mode=entry.get("mode"),
                excluded_points=[int(index) for index in entry.get("excluded_points", [])])
        for record_id, entry in manifest["records"].items():
            arrays = (_read_blob(archive, entry["blob"], entry["blob_sha256"])
                      if "blob" in entry else {})
            project.records[record_id] = FitRecord(
                record_id=record_id, dataset_id=entry["dataset_id"],
                curve_ids=entry["curve_ids"], engine=entry["engine"],
                model=entry["model"], excluded_points=entry["excluded_points"],
                input_signature=entry["input_signature"],
                input_snapshot=entry["input_snapshot"], result=entry["result"],
                arrays=arrays, created_at=entry["created_at"],
                software_version=entry["software_version"],
            )
        for extraction_id, entry in manifest.get("extractions", {}).items():
            project.extractions[extraction_id] = Extraction(
                extraction_id, entry["dataset_id"], entry["start"], entry["end"],
                kind=entry["kind"], mode=entry["mode"], unit=entry["unit"],
                enabled=entry["enabled"], label=entry["label"])
        view = manifest["view"]
        project.view = ViewState(
            dataset_id=view["dataset_id"], curve_id=view["curve_id"],
            cursor_time=view["cursor_time"], cursor_wavelength=view["cursor_wavelength"],
            selection=view["selection"], layout=view["layout"],
            spectrum_norm=view.get("spectrum_norm", "原始值"),
            spectrum_reference=view.get("spectrum_reference"),
            map_norm=view.get("map_norm", "原始值"),
            kinetics_norm=view.get("kinetics_norm", "原始值"),
            kinetics_at=view.get("kinetics_at"),
            compare_kind=view.get("compare_kind", "光谱"),
            compare_norm=view.get("compare_norm", "原始值"),
            compare_ranges=view.get("compare_ranges", []),
            compare_files=view.get("compare_files", []),
            compare_time_range=view.get("compare_time_range"),
            compare_unit=view.get("compare_unit", ""),
            active_tab=view.get("active_tab", 0),
            trace_norm=view.get("trace_norm", "原始值"),
            trace_range=view.get("trace_range"),
            trace_settings=view.get("trace_settings", {}),
            display_columns=view.get("display_columns", 4),
            display_ranges=view.get("display_ranges", {}),
            heatmap_axis_mode=view.get("heatmap_axis_mode", "piecewise"),
            heatmap_axis_split=view.get("heatmap_axis_split", 0.0),
            heatmap_quality=view.get("heatmap_quality", "平滑"),
            preview_options=view.get("preview_options", {}),
            appearance=view.get("appearance", {}),
            compare_caption=view.get("compare_caption", True),
            window_geometry=view.get("window_geometry", {}))
    except (KeyError, TypeError, ValueError) as exc:
        raise ProjectError(f"工程清单字段缺失或类型错误：{exc}") from exc
    return project


def validate(project: Project) -> None:
    for curve in project.curves.values():
        if curve.dataset_id not in project.datasets:
            raise ProjectError(f"曲线 {curve.curve_id} 引用了不存在的数据集")
    for extraction in project.extractions.values():
        if extraction.dataset_id not in project.datasets:
            raise ProjectError(f"提取定义 {extraction.extraction_id} 引用了不存在的数据集")
    for record in project.records.values():
        if record.dataset_id not in project.datasets:
            raise ProjectError(f"拟合记录 {record.record_id} 引用了不存在的数据集")
        for curve_id in record.curve_ids:
            if curve_id not in project.curves:
                raise ProjectError(f"拟合记录 {record.record_id} 引用了不存在的曲线")
    if project.view.dataset_id and project.view.dataset_id not in project.datasets:
        raise ProjectError("视图状态引用了不存在的数据集")
    if project.view.curve_id and project.view.curve_id not in project.curves:
        raise ProjectError("视图状态引用了不存在的曲线")


def save(project: Project, path) -> None:
    path = Path(path)
    project.saved_at = utc_now()
    if not project.created_at:
        project.created_at = project.saved_at
    validate(project)
    temporary = path.with_name(path.name + ".tmp")
    try:
        manifest, blobs = _dump(project)
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1))
            for name, payload in blobs.items():
                archive.writestr(name, payload)
        load(temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load(path) -> Project:
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as archive:
            try:
                raw = archive.read(MANIFEST)
            except KeyError as exc:
                raise ProjectError("工程文件缺少清单") from exc
            try:
                manifest = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProjectError("工程清单无法解析") from exc
            if not isinstance(manifest, dict):
                raise ProjectError("工程清单格式错误")
            project = _build(manifest, archive)
    except zipfile.BadZipFile as exc:
        raise ProjectError(f"不是有效的工程文件：{path.name}") from exc
    validate(project)
    return project
