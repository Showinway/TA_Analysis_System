"""阶段 1 验收：对象模型与工程文件（计划 7 节阶段 1 完成条件）。"""
import copy
import dataclasses
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from ta_desktop.core.analysis import (TAData, extract_kinetic_curve, fit_kinetics,
                                      matrix_csv, read_data)
from ta_desktop.project import (SCHEMA_VERSION, Curve, Project, ProjectError, RecipeStep,
                                apply_recipe, build_record, dataset_matrix_csv,
                                dataset_processing_json, dataset_processing_payload,
                                export_dataset, import_dataset, input_signature, load,
                                record_is_current, reload_dataset, save, set_chirp, validate)
from ta_desktop.project import storage
from tests.test_ufs import make_ufs

MODEL = {"model": "2 指数", "start": 0.0, "end": 60.0, "time_zero": 0.0, "irf_fwhm": 0.0}


def synthetic_bytes(seed=3, amplitude=1.0):
    rng = np.random.default_rng(seed)
    wavelength = np.linspace(450.0, 800.0, 12)
    time = np.concatenate([np.linspace(-2.0, 0.0, 12), np.linspace(0.5, 60.0, 148)])
    positive = np.maximum(time, 0.0)
    decay = np.exp(-positive / 2.0) + 0.4 * np.exp(-positive / 15.0)
    signal = amplitude * np.outer(np.linspace(0.5, 1.5, 12), decay)
    signal += rng.normal(0, 1e-4, signal.shape)
    return matrix_csv(TAData(wavelength, time, signal)).encode()


def prepare():
    """导入 → 确认单位 → 配方 → 提取 → 拟合 → 记录。"""
    project = Project()
    dataset = import_dataset(synthetic_bytes(), "synthetic.csv")
    project.datasets[dataset.dataset_id] = dataset
    dataset.confirm_time_unit("ps")
    dataset.recipe.add(RecipeStep("background", {"before": -0.5}))
    dataset.recipe.add(RecipeStep("smooth", {"wavelength": 1.0}))
    curve = Curve("curve-1", dataset.dataset_id, 500.0, 520.0)
    project.curves[curve.curve_id] = curve
    time, values = extract_kinetic_curve(apply_recipe(dataset), curve.spec())
    result = fit_kinetics(time, values, "2 指数", 0.0, 60.0)
    record = build_record(dataset, [curve], engine="kinetics", model=MODEL,
                          excluded_points=[], result=result)
    project.records[record.record_id] = record
    project.view.dataset_id = dataset.dataset_id
    project.view.curve_id = curve.curve_id
    project.view.cursor_time = 3.5
    return project, dataset, curve, record


def rewrite(source, target, mutate):
    with zipfile.ZipFile(source) as archive:
        items = {name: archive.read(name) for name in archive.namelist()}
    mutate(items)
    with zipfile.ZipFile(target, "w") as archive:
        for name, payload in items.items():
            archive.writestr(name, payload)


def patch_manifest(items, **changes):
    manifest = json.loads(items["manifest.json"])
    manifest.update(changes)
    items["manifest.json"] = json.dumps(manifest).encode()


def pickle_blob(path, target):
    """清单摘要与数据块一致，但数据块里是 pickle 对象数组。"""
    manifest = json.loads(zipfile.ZipFile(path).read("manifest.json"))
    entry = next(iter(manifest["datasets"].values()))
    buffer = io.BytesIO()
    np.savez(buffer, wavelength=np.array([{"a": 1}], dtype=object))
    payload = buffer.getvalue()

    def mutate(items):
        patched = json.loads(items["manifest.json"])
        patched["datasets"][next(iter(patched["datasets"]))]["blob_sha256"] = (
            hashlib.sha256(payload).hexdigest())
        items["manifest.json"] = json.dumps(patched).encode()
        items[entry["blob"]] = payload

    rewrite(path, target, mutate)


def expect_error(function, *args, label="", **kwargs):
    try:
        function(*args, **kwargs)
    except ProjectError as exc:
        return str(exc)
    raise AssertionError(f"{label} 未被拒绝")


def check_units():
    dataset = import_dataset(synthetic_bytes(), "synthetic.csv")
    assert dataset.unit_source == "heuristic" and not dataset.unit_confirmed
    assert dataset.unit_evidence["matched"] == ["ps"]
    assert dataset.unit_evidence["points"] == len(dataset.data.time)
    expect_error(dataset.require_ready, label="未确认单位")
    dataset.confirm_time_unit("ps")
    dataset.require_ready()
    expect_error(dataset.confirm_time_unit, "秒", label="未知单位")

    declared = import_dataset(make_ufs("us"), "run.ufs")
    assert (declared.time_unit, declared.unit_source, declared.unit_confirmed) == (
        "μs", "file", True)
    grouped = import_dataset(b"-1,0.5\n0,1.0\n1,0.6\n2,0.4\n3,0.3\n",
                             "run-Kin.txt", group_unit="ns")
    assert (grouped.family, grouped.time_unit, grouped.unit_source) == (
        "kinetics", "ns", "group")
    spectrum = import_dataset(b"400,0.1\n500,0.2\n600,0.3\n", "run-Spe.txt")
    assert spectrum.unit_source == "not_applicable" and spectrum.unit_confirmed


def check_snapshot_independence():
    """历史拟合快照独立于当前对象：改数据集、曲线或调用方手上的结果都不动已建记录。"""
    dataset = import_dataset(synthetic_bytes(), "synthetic.csv")
    dataset.confirm_time_unit("ps")
    dataset.recipe.add(RecipeStep("background", {"before": -0.5}))
    curve = Curve("c1", dataset.dataset_id, 500.0, 520.0)
    time, values = extract_kinetic_curve(apply_recipe(dataset), curve.spec())
    result = fit_kinetics(time, values, "2 指数", 0.0, 60.0)
    model = dict(MODEL)
    record = build_record(dataset, [curve], engine="kinetics", model=model,
                          excluded_points=[], result=result)
    expected = (copy.deepcopy(record.result), copy.deepcopy(record.model),
                copy.deepcopy(record.input_snapshot),
                {key: value.copy() for key, value in record.arrays.items()})

    dataset.recipe.steps[0].params["before"] = 99.0
    dataset.confirm_time_unit("ns")
    dataset.content_sha256 = "0" * 64
    curve.start, curve.end = 600.0, 700.0
    result["parameters"]["tau_1"] = -1.0
    result["warnings"].append("外部追加")
    result["time"][0] = np.nan
    model["model"] = "1 指数"

    assert record.result == expected[0]
    assert record.model == expected[1]
    assert record.input_snapshot == expected[2]
    for key, value in expected[3].items():
        assert np.array_equal(record.arrays[key], value, equal_nan=True)
    # 不共享对象：记录与当前对象、调用方手上的结果完全脱钩
    assert record.input_snapshot["recipe"][0]["params"] is not dataset.recipe.steps[0].params
    assert record.model is not model
    assert record.result["parameters"] is not result["parameters"]
    assert record.arrays["time"] is not result["time"]
    # 快照自带创建时的曲线定义与配方参数
    assert record.input_snapshot["curves"][0]["start"] == 500.0
    assert record.input_snapshot["recipe"][0]["params"] == {"before": -0.5}
    assert record.input_snapshot["model"]["model"] == "2 指数"


def check_chirp_degree():
    """啁啾插值设置变化使旧结果过期：同一份啁啾文件，插值与多项式拟合给出不同输入。"""
    dataset = import_dataset(synthetic_bytes(), "synthetic.csv")
    dataset.confirm_time_unit("ps")
    curve = Curve("c1", dataset.dataset_id, 500.0, 520.0)
    time, values = extract_kinetic_curve(apply_recipe(dataset), curve.spec())
    result = fit_kinetics(time, values, "2 指数", 0.0, 60.0)
    content = b"450,0.1\n600,0.3\n800,0.6\n"
    set_chirp(dataset, content, degree=0)
    record = build_record(dataset, [curve], engine="kinetics", model=MODEL,
                          excluded_points=[], result=result)
    assert record_is_current(dataset, [curve], record)
    linear = dataset.chirp.copy()
    set_chirp(dataset, content, degree=1)
    assert not np.array_equal(dataset.chirp, linear)
    assert not record_is_current(dataset, [curve], record)
    set_chirp(dataset, content, degree=0)
    assert np.array_equal(dataset.chirp, linear)
    assert record_is_current(dataset, [curve], record)
    # 啁啾设置随工程保存
    set_chirp(dataset, content, degree=1)
    project = Project()
    project.datasets[dataset.dataset_id] = dataset
    project.curves[curve.curve_id] = curve
    project.records[record.record_id] = record
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        path = Path(folder) / "chirp.taproj"
        save(project, path)
        restored = next(iter(load(path).datasets.values()))
        assert restored.recipe.chirp_degree == 1
        assert not record_is_current(restored, [curve], record)


def check_unconfirmed_unit_blocks_processing():
    """未确认单位无法进入实际处理入口，重开工程后同样拦得住。"""
    dataset = import_dataset(synthetic_bytes(), "synthetic.csv")
    curve = Curve("c1", dataset.dataset_id, 500.0, 520.0)
    assert dataset.unit_source == "heuristic" and not dataset.unit_confirmed
    expect_error(apply_recipe, dataset, label="未确认单位进入处理")
    expect_error(build_record, dataset, [curve], engine="kinetics", model=MODEL,
                 excluded_points=[], result={}, label="未确认单位建记录")
    dataset.confirm_time_unit("ps")
    assert isinstance(apply_recipe(dataset), TAData)
    project = Project()
    project.datasets[dataset.dataset_id] = dataset
    unconfirmed = import_dataset(synthetic_bytes(seed=5), "second.csv")
    project.datasets[unconfirmed.dataset_id] = unconfirmed
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        path = Path(folder) / "units.taproj"
        save(project, path)
        restored = {d.source_filename: d for d in load(path).datasets.values()}
        assert not restored["second.csv"].unit_confirmed
        expect_error(apply_recipe, restored["second.csv"], label="重开后未确认单位进入处理")


def check_trace_roundtrip(folder):
    """非矩阵数据集同样能存取，且已确认的单位不因重开而丢失。"""
    project = Project()
    for content, name, unit in ((b"-1,0.5\n0,1.0\n1,0.6\n2,0.4\n3,0.3\n",
                                 "run-Kin.txt", "ns"),
                                (b"400,0.1\n500,0.2\n600,0.3\n", "run-Spe.txt", None)):
        dataset = import_dataset(content, name, group_unit=unit)
        project.datasets[dataset.dataset_id] = dataset
        dataset.require_ready()
    path = folder / "traces.taproj"
    save(project, path)
    restored = load(path)
    assert {dataset.family for dataset in restored.datasets.values()} == {
        "kinetics", "spectrum"}
    kinetics = next(d for d in restored.datasets.values() if d.family == "kinetics")
    assert kinetics.time_unit == "ns" and kinetics.unit_source == "group"
    assert np.array_equal(kinetics.data.axis, [-1.0, 0.0, 1.0, 2.0, 3.0])
    assert np.array_equal(kinetics.data.values, [[0.5], [1.0], [0.6], [0.4], [0.3]])


def check_dataset_export():
    """数据集导出（范围表 25、26）：处理后矩阵 CSV 与含单位、有序步骤、啁啾、来源的参数 JSON。"""
    dataset = import_dataset(synthetic_bytes(), "synthetic.csv")
    dataset.confirm_time_unit("ps")
    dataset.recipe.add(RecipeStep("smooth", {"wavelength": 1.0, "time": 0.0}))
    dataset.recipe.add(RecipeStep("time_shift", {"value": 0.5}))
    dataset.recipe.add(RecipeStep("sign_flip", {"after": 100.0}))
    dataset.recipe.add(RecipeStep("chirp", {}))  # 界面设置啁啾时会补这一步
    set_chirp(dataset, b"450,0.1\n600,0.3\n800,0.6\n", degree=0)

    payload = dataset_processing_payload(dataset)
    assert payload["kind"] == "ta-dataset-processing"
    # 步骤按 core.process 的固定顺序写出，并带各自单位
    assert [step["kind"] for step in payload["steps"]] == [
        "time_shift", "chirp", "smooth", "sign_flip"]
    assert [step["order"] for step in payload["steps"]] == [1, 2, 3, 4]
    assert {step["kind"]: step["unit"] for step in payload["steps"]} == {
        "time_shift": "ps", "chirp": "ps", "smooth": "points", "sign_flip": "ps"}
    assert payload["source"] == {
        "filename": "synthetic.csv", "content_sha256": dataset.content_sha256,
        "family": dataset.family, "time_unit": "ps", "signal_unit": dataset.signal_unit,
        "unit_source": "user", "unit_evidence": dataset.unit_evidence,
        "provenance": dataset.provenance}
    assert payload["output"] == {"time_unit": "ps", "signal_unit": dataset.signal_unit,
                                 "matrix_csv": "synthetic_processed.csv"}
    chirp = payload["chirp"]
    assert chirp["degree"] == 0 and chirp["unit"] == "ps"
    assert chirp["sha256"] == dataset.recipe.chirp_sha256
    assert chirp["by_wavelength"][0] == [float(dataset.data.wavelength[0]),
                                         float(dataset.chirp[0])]
    assert len(chirp["by_wavelength"]) == len(dataset.data.wavelength)

    # 导出的矩阵就是配方处理结果，重读后与处理矩阵一致
    csv_text = dataset_matrix_csv(dataset)
    processed = apply_recipe(dataset)
    reread = read_data(csv_text, "synthetic_processed.csv")
    assert isinstance(reread, TAData)
    assert np.allclose(reread.time, processed.time, rtol=1e-7, atol=0)
    assert np.allclose(reread.wavelength, processed.wavelength, rtol=1e-7, atol=0)
    assert np.allclose(reread.signal, processed.signal, rtol=1e-7, atol=0, equal_nan=True)

    # 显示归一化属于视图，不进导出
    project = Project()
    project.datasets[dataset.dataset_id] = dataset
    project.view.spectrum_norm = "绝对峰"
    project.view.kinetics_norm = "正峰"
    project.view.compare_norm = "积分"
    assert dataset_matrix_csv(project.datasets[dataset.dataset_id]) == csv_text

    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        written = export_dataset(dataset, folder)
        assert [path.name for path in written] == ["synthetic_processed.csv",
                                                   "synthetic_processing.json"]
        assert written[0].read_text(encoding="utf-8") == csv_text
        assert json.loads(written[1].read_text(encoding="utf-8")) == json.loads(
            dataset_processing_json(dataset))


def run():
    check_units()
    check_snapshot_independence()
    check_chirp_degree()
    check_unconfirmed_unit_blocks_processing()
    check_dataset_export()
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        folder = Path(folder)
        check_trace_roundtrip(folder)
        project, dataset, curve, record = prepare()

        # 配方按 core.process 的固定顺序执行
        assert [step.kind for step in dataset.recipe.ordered()] == ["background", "smooth"]
        # 结果字段不再带 _ps，单位是显式字段
        assert record.result["time_unit"] == "ps"
        assert "fit_span" in record.result
        assert not any(key.endswith("_ps") for key in record.result)
        assert not any(key.endswith("_ps") for key in record.result["parameters"])
        assert record.arrays["fitted"].shape == record.arrays["time"].shape

        expected_result = dict(record.result)
        expected_arrays = {key: value.copy() for key, value in record.arrays.items()}
        expected_signature = record.input_signature
        expected_signal = dataset.data.signal.copy()

        # 保存 → 丢弃内存对象 → 重新打开 → 恢复同一记录
        path = folder / "roundtrip.taproj"
        save(project, path)
        del project, dataset, curve, record
        restored = load(path)
        restored_dataset = next(iter(restored.datasets.values()))
        restored_curve = next(iter(restored.curves.values()))
        restored_record = next(iter(restored.records.values()))
        assert restored_record.result == expected_result
        assert restored_record.input_signature == expected_signature
        assert restored_record.input_snapshot["content_sha256"] == restored_dataset.content_sha256
        assert np.array_equal(restored_dataset.data.signal, expected_signal)
        for key, value in expected_arrays.items():
            assert np.array_equal(restored_record.arrays[key], value, equal_nan=True)
        assert restored_record.created_at and restored_record.software_version
        # 单位确认结果随工程保存，重开不再要求确认
        assert restored_dataset.unit_confirmed and restored_dataset.unit_source == "user"
        restored_dataset.require_ready()
        assert [step.kind for step in restored_dataset.recipe.ordered()] == [
            "background", "smooth"]
        assert restored_dataset.recipe.ordered()[0].params == {"before": -0.5}
        assert restored.view.cursor_time == 3.5
        assert record_is_current(restored_dataset, [restored_curve], restored_record)

        # 签名情形二：只动光标、选区与布局，签名不变
        restored.view.cursor_time = 42.0
        restored.view.selection = {"time": [1.0, 5.0]}
        restored.view.layout = {"heatmap": [0, 0, 6, 4]}
        assert input_signature(restored_dataset, [restored_curve],
                               restored_record.excluded_points,
                               restored_record.model) == expected_signature
        assert record_is_current(restored_dataset, [restored_curve], restored_record)

        # 签名情形一：同名文件内容变化 → 记录过期
        reload_dataset(restored_dataset, synthetic_bytes(seed=9, amplitude=1.2),
                       "synthetic.csv")
        assert not record_is_current(restored_dataset, [restored_curve], restored_record)
        save(restored, path)
        reopened = load(path)
        reopened_dataset = next(iter(reopened.datasets.values()))
        reopened_curve = next(iter(reopened.curves.values()))
        reopened_record = next(iter(reopened.records.values()))
        # 签名情形三：重开应用后签名与保存时一致
        assert reopened_record.input_signature == expected_signature
        assert not record_is_current(reopened_dataset, [reopened_curve], reopened_record)
        # 过期记录保留创建时的快照，不被新输入覆盖
        assert (reopened_record.input_snapshot["content_sha256"]
                != reopened_dataset.content_sha256)

        # 单位与排除点进入签名（先把内容换回原文件，记录重新有效）
        reload_dataset(reopened_dataset, synthetic_bytes(), "synthetic.csv")
        assert record_is_current(reopened_dataset, [reopened_curve], reopened_record)
        reopened_dataset.confirm_time_unit("ns")
        assert not record_is_current(reopened_dataset, [reopened_curve], reopened_record)
        reopened_dataset.confirm_time_unit("ps")
        assert record_is_current(reopened_dataset, [reopened_curve], reopened_record)
        excluded = dataclasses.replace(reopened_record, excluded_points=[1, 2])
        assert not record_is_current(reopened_dataset, [reopened_curve], excluded)

        # 啁啾作为校准输入进入签名
        set_chirp(reopened_dataset, b"450,0.1\n600,0.3\n800,0.6\n")
        assert reopened_dataset.recipe.chirp_sha256
        assert len(reopened_dataset.chirp) == len(reopened_dataset.data.wavelength)
        assert not record_is_current(reopened_dataset, [reopened_curve], reopened_record)

        # 损坏包、版本不匹配、引用缺失：报错且不破坏原工程
        original = path.read_bytes()
        blob = next(name for name in zipfile.ZipFile(path).namelist()
                    if name.startswith("data/"))
        damaged = {
            "not-a-zip": lambda target: target.write_bytes(b"not a project"),
            "truncated": lambda target: target.write_bytes(original[:len(original) // 2]),
            "no-manifest": lambda target: rewrite(
                path, target, lambda items: items.pop("manifest.json")),
            "bad-json": lambda target: rewrite(
                path, target, lambda items: items.__setitem__("manifest.json", b"{")),
            "missing-blob": lambda target: rewrite(
                path, target, lambda items: items.pop(blob)),
            "tampered-blob": lambda target: rewrite(
                path, target, lambda items: items.__setitem__(
                    blob, items[blob][:-1] + bytes([items[blob][-1] ^ 0xFF]))),
            "future-schema": lambda target: rewrite(
                path, target, lambda items: patch_manifest(
                    items, schema_version=SCHEMA_VERSION + 1)),
            "no-schema": lambda target: rewrite(
                path, target, lambda items: patch_manifest(items, schema_version=None)),
            "dangling-curve": lambda target: rewrite(
                path, target, lambda items: items.__setitem__(
                    "manifest.json",
                    json.dumps({**json.loads(items["manifest.json"]),
                                "curves": {"curve-1": {
                                    **json.loads(items["manifest.json"])["curves"]["curve-1"],
                                    "dataset_id": "ghost"}}}).encode())),
            "pickle-blob": lambda target: pickle_blob(path, target),
        }
        for label, build in damaged.items():
            target = folder / f"{label}.taproj"
            build(target)
            assert expect_error(load, target, label=label), label
        assert path.read_bytes() == original
        assert load(path).records

        # 保存中断：原工程完好，临时文件不残留
        replace = storage.os.replace

        def interrupted(source, destination):
            raise OSError("模拟写入中断")

        storage.os.replace = interrupted
        try:
            try:
                save(load(path), path)
            except OSError:
                pass
            else:
                raise AssertionError("保存中断未被传播")
        finally:
            storage.os.replace = replace
        assert path.read_bytes() == original
        assert not path.with_name(path.name + ".tmp").exists()

        # 保存前校验引用完整性，失败时不产生文件
        broken = load(path)
        broken.curves["curve-1"].dataset_id = "ghost"
        expect_error(validate, broken, label="悬空引用")
        expect_error(save, broken, folder / "broken.taproj", label="保存悬空引用")
        assert not (folder / "broken.taproj").exists()
    print("project model and file checks passed")


if __name__ == '__main__':
    run()
