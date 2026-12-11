"""阶段 2：组合模型参数存取与导出格式（计划 5.1、5.2、5.3）。"""
import csv
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from ta_desktop.core.analysis import (TAData, extract_kinetic_curve, fit_kinetics,
                                      matrix_csv)
from ta_desktop.core.math_analysis import fit_matrix
from ta_desktop.project import (Curve, Project, ProjectError, apply_recipe, build_record,
                                curve_csv, export_record, import_dataset, load,
                                matrix_export, parameter_csv, record_is_current,
                                record_parameters, save, summary_json, summary_payload)
from ta_desktop.services import FitRequest, record_matches, run_fit

CONFIG = dict(exp=2, stretch=1, rise=0, osc=1, offset=True, t0=0.0, irf=0.0, starts=2,
              composition="additive", period_initial=[20.0], period_min=5.0, period_max=60.0)
KINETIC_MODEL = {"model": "2 指数", "start": 0.0, "end": 60.0, "time_zero": 0.0}


def synthetic(seed=11):
    rng = np.random.default_rng(seed)
    wavelength = np.linspace(450.0, 800.0, 12)
    time = np.concatenate([np.linspace(-2.0, 0.0, 10), np.linspace(0.5, 60.0, 140)])
    positive = np.maximum(time, 0.0)
    decay = (np.exp(-positive / 2.0) + 0.5 * np.exp(-positive / 15.0)) * (
        1 + 0.3 * np.cos(2 * np.pi * positive / 20.0))
    signal = np.outer(np.linspace(0.5, 1.5, 12), decay)
    return TAData(wavelength, time, signal + rng.normal(0, 1e-4, signal.shape))


def composite():
    """组合模型（指数 + 拉伸指数 + 阻尼振荡）拟合记录。"""
    data = synthetic()
    dataset = import_dataset(matrix_csv(data).encode(), "composite.csv")
    dataset.confirm_time_unit("ps")
    curve = Curve("c1", dataset.dataset_id, 500.0, 520.0)
    processed = apply_recipe(dataset)
    result = fit_matrix(processed, CONFIG)
    record = build_record(dataset, [curve], engine="matrix", model=CONFIG,
                          excluded_points=[], result=result,
                          arrays={"time": processed.time,
                                  "wavelength": processed.wavelength})
    return dataset, curve, record, result


def kinetic():
    """单条动力学拟合记录，用作一维导出的对照。"""
    data = synthetic(seed=5)
    dataset = import_dataset(matrix_csv(data).encode(), "second.csv")
    dataset.confirm_time_unit("ps")
    curve = Curve("c2", dataset.dataset_id, 500.0, 520.0)
    time, values = extract_kinetic_curve(apply_recipe(dataset), curve.spec())
    result = fit_kinetics(time, values, "2 指数", 0.0, 60.0)
    record = build_record(dataset, [curve], engine="kinetics", model=KINETIC_MODEL,
                          excluded_points=[], result=result)
    return dataset, curve, record


def check_parameter_access():
    dataset, curve, record, result = composite()
    table = record_parameters(record)
    assert [row["name"] for row in table] == [
        "exp1.tau", "exp2.tau", "stretch1.tau", "stretch1.beta",
        "osc1.damping", "osc1.period",
    ]
    assert [row["unit"] for row in table] == ["ps", "ps", "ps", None, "ps", "ps"]
    np.testing.assert_allclose([row["value"] for row in table], result["parameters"])
    for row, error, interval, bounds in zip(table, result["standard_errors"],
                                            result["intervals"], result["bounds"]):
        if np.isfinite(error):
            assert row["standard_error"] == float(error)
        else:
            assert row["standard_error"] is None
        assert row["interval"] is None or len(row["interval"]) == 2
        assert row["bounds"] == [float(bounds[0]), float(bounds[1])]
    # 参数数值仍以数组保存，参数表只是可序列化的视图
    assert "parameters" not in record.result
    assert np.array_equal(record.arrays["parameters"], result["parameters"])
    # 取出的表是副本
    table[0]["value"] = -1.0
    assert record_parameters(record)[0]["value"] != -1.0

    # 单条动力学的字典参数同样归一为同一结构
    _, _, kinetic_record = kinetic()
    rows = record_parameters(kinetic_record)
    assert {row["name"] for row in rows} == set(kinetic_record.result["parameters"])
    assert all(row["unit"] == "ps" for row in rows if "tau" in row["name"])
    assert all(row["unit"] is None for row in rows
               if "amplitude" in row["name"] and "tau" not in row["name"])

    # 参数表随工程文件保存与恢复
    project = Project()
    project.datasets[dataset.dataset_id] = dataset
    project.curves[curve.curve_id] = curve
    project.records[record.record_id] = record
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        path = Path(folder) / "composite.taproj"
        save(project, path)
        restored = next(iter(load(path).records.values()))
        assert record_parameters(restored) == record_parameters(record)
        assert np.array_equal(restored.arrays["parameters"], result["parameters"])
        assert record_is_current(next(iter(load(path).datasets.values())),
                                 [curve], restored)


def check_summary_json():
    _, _, record, _ = composite()
    payload = json.loads(summary_json(record, matches_current_input=True))
    assert payload["kind"] == "ta-fit-summary"
    assert payload["matches_current_input"] is True
    assert payload["input_signature"] == record.input_signature
    assert payload["input_snapshot"]["content_sha256"]
    assert len(payload["parameters"]) == 6
    assert {"rmse", "aicc", "bic", "time_unit"} <= set(payload["metrics"])
    assert payload["metrics"]["time_unit"] == "ps"
    assert isinstance(payload["warnings"], list)
    # 摘要不含数组，也不含带 _ps 的字段名
    assert "arrays" not in payload and "time" not in payload
    assert "_ps" not in summary_json(record)
    assert json.loads(summary_json(record))["matches_current_input"] is None
    assert summary_payload(record)["record_id"] == record.record_id


def check_csv():
    _, _, record, result = composite()
    rows = list(csv.reader(io.StringIO(parameter_csv(record))))
    assert rows[0] == ["name", "value", "unit", "standard_error", "interval_low",
                       "interval_high", "bound_low", "bound_high"]
    assert len(rows) == 7
    assert rows[1][0] == "exp1.tau" and rows[1][2] == "ps"
    assert np.isclose(float(rows[1][1]), float(result["parameters"][0]), rtol=1e-8)

    fitted = np.loadtxt(io.StringIO(matrix_export(record, "fitted")), delimiter=",")
    assert fitted.shape == (13, 151)
    np.testing.assert_allclose(fitted[0, 1:], record.arrays["time"])
    np.testing.assert_allclose(fitted[1:, 0], record.arrays["wavelength"])
    np.testing.assert_allclose(fitted[1:, 1:], record.arrays["fitted"])
    residual = np.loadtxt(io.StringIO(matrix_export(record, "residual")), delimiter=",")
    np.testing.assert_allclose(residual[1:, 1:], record.arrays["residual"])

    for bad in ("parameters", "missing"):
        try:
            matrix_export(record, bad)
        except ProjectError:
            pass
        else:
            raise AssertionError(f"{bad} 未被拒绝")
    try:
        curve_csv(record)
    except ProjectError:
        pass
    else:
        raise AssertionError("二维记录不应走一维曲线导出")

    _, _, kinetic_record = kinetic()
    lines = curve_csv(kinetic_record).strip().splitlines()
    assert lines[0] == "time_ps,observed,fitted,residual"
    values = np.loadtxt(io.StringIO("\n".join(lines[1:])), delimiter=",")
    assert values.shape == (len(kinetic_record.arrays["time"]), 4)
    np.testing.assert_allclose(values[:, 3],
                               values[:, 1] - values[:, 2], rtol=1e-6, atol=1e-12)

    empty = build_record(*_confirmed_pair(), engine="kinetics", model=KINETIC_MODEL,
                         excluded_points=[], result={})
    assert record_parameters(empty) == []
    try:
        parameter_csv(empty)
    except ProjectError:
        pass
    else:
        raise AssertionError("空参数表不应导出")


def _confirmed_pair():
    dataset = import_dataset(matrix_csv(synthetic()).encode(), "empty.csv")
    dataset.confirm_time_unit("ps")
    return dataset, [Curve("c3", dataset.dataset_id, 500.0, 520.0)]


def check_export_record():
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        folder = Path(folder)
        _, _, record, _ = composite()
        written = {path.name for path in export_record(record, folder,
                                                       matches_current_input=False)}
        assert written == {f"fit-{record.record_id}.json",
                           f"fit-{record.record_id}-parameters.csv",
                           f"fit-{record.record_id}-fitted.csv",
                           f"fit-{record.record_id}-residual.csv"}
        payload = json.loads((folder / f"fit-{record.record_id}.json").read_text("utf-8"))
        assert payload["matches_current_input"] is False
        assert (folder / f"fit-{record.record_id}-fitted.csv").read_text("utf-8").count("\n") > 10

        _, _, kinetic_record = kinetic()
        written = {path.name for path in export_record(kinetic_record, folder)}
        assert f"fit-{kinetic_record.record_id}-curve.csv" in written
        assert f"fit-{kinetic_record.record_id}-fitted.csv" not in written


def fitted_record():
    """走服务层的独立动力学拟合：模型设置含窗口、零点与 IRF，排除点进记录与摘要。"""
    dataset = import_dataset(matrix_csv(synthetic()).encode(), "fitted.csv")
    dataset.confirm_time_unit("ps")
    curve = Curve("c1", dataset.dataset_id, 500.0, 520.0)
    curve.excluded_points = [3, 5]
    request = FitRequest(mode="独立动力学拟合", engine="标准寿命模型",
                         time_range=(0.0, 60.0), models=("2 指数",), time_zero=0.5,
                         irf=0.3, exclusions={"c1": {3, 5}})
    return dataset, curve, run_fit(dataset, [curve], request).records[0], request


def check_summary_binding():
    """摘要绑定一条记录：来源、窗口、排除点、模型设置与当前输入匹配状态（范围表 27）。"""
    dataset, curve, record, request = fitted_record()
    payload = summary_payload(record, matches_current_input=True)
    assert payload["record_id"] == record.record_id
    assert payload["source"] == {"dataset_id": dataset.dataset_id,
                                 "filename": "fitted.csv",
                                 "content_sha256": dataset.content_sha256,
                                 "time_unit": "ps", "signal_unit": dataset.signal_unit}
    assert payload["model"]["time_range"] == [0.0, 60.0]
    assert payload["model"]["time_zero"] == 0.5 and payload["model"]["irf"] == 0.3
    assert payload["model"]["models"] == ["2 指数"]
    assert payload["point_exclusions"]["excluded_indices"] == [3, 5]
    assert payload["input_snapshot"]["excluded_points"] == [3, 5]
    assert payload["matches_current_input"] is True
    # 修改输入后导出历史记录：记录本身不变，匹配状态转为 False
    changed = FitRequest(**{**request.__dict__, "irf": 0.0})
    assert record_matches(dataset, [curve], record, changed) is False
    stale = summary_payload(record, matches_current_input=record_matches(
        dataset, [curve], record, changed))
    assert stale["matches_current_input"] is False
    assert stale["parameters"] == payload["parameters"]
    assert stale["point_exclusions"] == payload["point_exclusions"]
    assert stale["input_signature"] == payload["input_signature"]


def check_summary_roundtrip():
    """保存重开后记录、参数、残差与来源一致，摘要可原样再导出。"""
    dataset, curve, record, request = fitted_record()
    project = Project()
    project.datasets[dataset.dataset_id] = dataset
    project.curves[curve.curve_id] = curve
    project.records[record.record_id] = record
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        path = Path(folder) / "summary.taproj"
        save(project, path)
        reopened = load(path)
    restored = reopened.records[record.record_id]
    restored_curve = reopened.curves[curve.curve_id]
    restored_dataset = reopened.datasets[dataset.dataset_id]
    assert restored.record_id == record.record_id
    assert restored.input_signature == record.input_signature
    assert restored.model == record.model
    assert restored.excluded_points == record.excluded_points
    assert record_parameters(restored) == record_parameters(record)
    assert np.array_equal(restored.arrays["time"], record.arrays["time"])
    assert np.array_equal(restored.arrays["observed"], record.arrays["observed"])
    assert np.array_equal(restored.arrays["fitted"], record.arrays["fitted"])
    assert np.array_equal(restored.arrays["observed"] - restored.arrays["fitted"],
                          record.arrays["observed"] - record.arrays["fitted"])
    assert summary_payload(restored, matches_current_input=True) == summary_payload(
        record, matches_current_input=True)
    assert record_matches(restored_dataset, [restored_curve], restored, request) is True


def run():
    check_parameter_access()
    check_summary_json()
    check_summary_binding()
    check_summary_roundtrip()
    check_csv()
    check_export_record()
    print("composite parameter access and export checks passed")


if __name__ == '__main__':
    run()
