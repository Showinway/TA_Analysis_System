"""阶段 2：逻辑层拟合编排（计划 3.2、3.3）。"""
import math
import tempfile
from pathlib import Path

import numpy as np

from ta_desktop.core.analysis import KineticCurveSpec, TAData, extract_kinetic_curve, matrix_csv
from ta_desktop.core.display_units import set_display_units
from ta_desktop.project import (Curve, Project, RecipeStep, apply_recipe, import_dataset,
                                load, record_is_current, record_parameters, reload_dataset,
                                save)
from ta_desktop.services import (COMPARE_KINDS, COMPARE_NORMS, ERROR_CAPTION, KINETIC_NORMS,
                                 LIFETIME_UNSTABLE, MATRIX_MODEL_FORMULA, FitRequest,
                                 ServiceError, add_pending, blocking_reasons,
                                 clear_pending, color_scale, compare_curves, compare_models,
                                 comparison_color, comparison_dash, confirm_pending, convert_time,
                                 default_rows, empty_filter, exclusion_metadata, export_cell,
                                 filtered_curve, filtered_curve_matrix, format_cell,
                                 global_model_formula, image_scale, information_criteria,
                                 kinetic_curves, lifetime_summary, mixed_components,
                                 mixed_group_formulas, mixed_row_count, model_formula,
                                 parameter_latex_rows, plot_data_text, plot_export_filename,
                                 point_mask, preset_rows, range_label, record_detail_rows,
                                 record_formulas, record_matches, record_result, record_row,
                                 record_unit, record_warnings, reset_filter, rows_to_ranges,
                                 run_fit,
                                 sampled_wavelengths, single_curve_matrix, spectrum_curves,
                                 standard_final_formula, suggest_initial, time_bounds,
                                 uncertainty_cells, undo_exclusion, undo_pending,
                                 window_stability, with_steps)

MIXED = dict(exp=2, stretch=0, rise=0, osc=1, offset=True, t0=0.0, irf=0.0, starts=2,
             composition="additive", period_initial=[20.0], period_min=5.0, period_max=60.0)


def synthetic(seed=11):
    rng = np.random.default_rng(seed)
    wavelength = np.linspace(450.0, 800.0, 12)
    time = np.concatenate([np.linspace(-2.0, 0.0, 10), np.linspace(0.5, 60.0, 140)])
    positive = np.maximum(time, 0.0)
    decay = (np.exp(-positive / 2.0) + 0.5 * np.exp(-positive / 15.0)) * (
        1 + 0.3 * np.cos(2 * np.pi * positive / 20.0))
    signal = np.outer(np.linspace(0.5, 1.5, 12), decay)
    return TAData(wavelength, time, signal + rng.normal(0, 1e-4, signal.shape))


def prepare(seed=11):
    data = synthetic(seed)
    dataset = import_dataset(matrix_csv(data).encode(), "composite.csv")
    dataset.confirm_time_unit("ps")
    curves = [Curve("c1", dataset.dataset_id, 500.0, 520.0),
              Curve("c2", dataset.dataset_id, 600.0, 700.0)]
    return dataset, curves, data


def request(**changes):
    base = dict(mode="独立动力学拟合", engine="标准寿命模型", time_range=(-2.0, 60.0),
                models=("1 指数",), time_zero=0.0, irf=0.0)
    base.update(changes)
    return FitRequest(**base)


def expect_error(function, *args, label="", **kwargs):
    try:
        function(*args, **kwargs)
    except ServiceError as exc:
        return str(exc)
    raise AssertionError(f"{label} 未被拒绝")


def expect_service_error(function, *args, label="", **kwargs):
    """只接受 ServiceError；原始异常类型外泄即判失败。"""
    try:
        function(*args, **kwargs)
    except ServiceError:
        return
    except Exception as exc:  # noqa: BLE001 - 回归要抓的就是泄漏的原始异常
        raise AssertionError(f"{label} 泄漏了 {type(exc).__name__}：{exc}") from exc
    raise AssertionError(f"{label} 未被拒绝")


def check_points():
    dataset, curves, data = prepare()
    processed = data
    spec = curves[0].spec()
    time = np.array([-2.0, 0.0, 1.0, np.nan, 5.0, 60.0])
    forward = point_mask(len(time), time, (-2.0, 60.0), [2, 99, -1])
    backward = point_mask(len(time), time, (60.0, -2.0), [2, 99, -1])
    assert np.array_equal(forward, backward)
    assert np.array_equal(forward, [True, True, False, False, True, True])
    expect_error(point_mask, 5, time, (-2.0, 60.0), [], label="长度不一致")

    metadata = exclusion_metadata(time, np.arange(6.0), [4, 1, 42])
    assert metadata["excluded_indices"] == [1, 4]
    assert metadata["excluded_time_ps"] == [0.0, 5.0]

    x, y, meta = filtered_curve(processed, spec, (-2.0, 60.0), {3, 5})
    assert meta["excluded_indices"] == [3, 5] and meta["remaining_count"] == len(x)
    assert len(x) == len(y) and np.all(np.isfinite(y))
    assert meta["excluded_time_ps"] == [float(processed.time[3]), float(processed.time[5])]
    expect_error(filtered_curve, processed, spec, (59.5, 60.0), [],
                 label="点数不足")
    assert "不足 8 个有限时间点" in expect_error(
        filtered_curve, processed, spec, (59.5, 60.0), [], label="点数不足")

    matrix, shared_meta = filtered_curve_matrix(
        processed, [curves[0].spec(), curves[1].spec()], (-2.0, 60.0),
        {curves[0].spec().identity: {3}, curves[1].spec().identity: {5, 400}})
    assert matrix.signal.shape == (2, len(matrix.time))
    assert shared_meta["common_excluded_indices"] == [3, 5]
    assert np.array_equal(matrix.wavelength, [1.0, 2.0])
    assert shared_meta["curves"][curves[0].spec().identity]["manual_excluded_indices"] == [3]
    assert shared_meta["curves"][curves[1].spec().identity]["remaining_count"] == len(matrix.time)
    expect_error(filtered_curve_matrix, processed, [curves[0].spec()], (-2.0, 60.0), {},
                 label="单条曲线共享拟合")

    single, single_meta = single_curve_matrix(processed, spec, (-2.0, 60.0), {3})
    assert single.signal.shape == (1, len(single.time)) and single.wavelength.tolist() == [1.0]
    assert single_meta["excluded_indices"] == [3]

    assert sampled_wavelengths(processed, curves[0].spec()) == [float(value) for value in
                                                               processed.wavelength
                                                               if 500.0 <= value <= 520.0]
    point_spec = Curve("p", dataset.dataset_id, 523.0, 523.0).spec()
    assert len(sampled_wavelengths(processed, point_spec)) == 1

    residual = np.array([1.0, -2.0, 0.5, 0.25])
    result = {"observed": np.array([2.0, 1.0, 3.0, 4.0]),
              "fitted": np.array([2.0, 1.0, 3.0, 4.0]) - residual,
              "parameters": {"a": 1.0, "b": 2.0}}
    aicc, bic = information_criteria(result)
    sse = float(np.sum(residual ** 2))
    assert np.isclose(bic, 4 * np.log(sse / 4) + 2 * np.log(4))
    assert np.isclose(aicc, 4 * np.log(sse / 4) + 4 + 2 * 2 * 3 / (4 - 2 - 1))


def check_blocking():
    dataset, curves, _ = prepare()
    assert blocking_reasons(dataset, curves, request()) == []

    unconfirmed = import_dataset(matrix_csv(synthetic()).encode(), "raw.csv")
    assert not unconfirmed.unit_confirmed
    own_curves = [Curve("u1", unconfirmed.dataset_id, 500.0, 520.0)]
    assert "时间单位尚未确认" in expect_error(run_fit, unconfirmed, own_curves, request(),
                                              label="未确认单位")
    assert "时间单位尚未确认" in "；".join(blocking_reasons(unconfirmed, own_curves, request()))

    assert "至少需要两条" in "；".join(blocking_reasons(
        dataset, curves[:1], request(mode="多条共享参数动力学", components=2)))
    assert "至少需要一条" in "；".join(blocking_reasons(dataset, [], request()))
    assert "未知拟合模型" in "；".join(blocking_reasons(dataset, curves, request(models=("5 指数",))))
    assert "至少选择一个拟合模型" in "；".join(blocking_reasons(dataset, curves, request(models=())))
    assert "未知拟合对象" in "；".join(blocking_reasons(dataset, curves, request(mode="单条动力学")))
    assert "未知模型体系" in "；".join(blocking_reasons(dataset, curves, request(engine="其他")))
    assert "波长范围" in "；".join(blocking_reasons(
        dataset, [], request(mode="完整二维矩阵", components=2)))
    assert "不足 8 个有限点" in "；".join(blocking_reasons(
        dataset, curves, request(time_range=(59.5, 60.0))))
    assert "不属于数据集" in "；".join(blocking_reasons(
        dataset, [Curve("x", "other", 500.0, 520.0)], request()))
    assert "有限数值" in "；".join(blocking_reasons(
        dataset, curves, request(time_range=(0.0, float("nan")))))
    assert "非负有限数值" in "；".join(blocking_reasons(
        dataset, curves, request(irf=-0.1)))
    assert "非负有限数值" in "；".join(blocking_reasons(
        dataset, curves, request(irf=float("nan"))))
    # IRF 只对指数模型成立：宽度与模型组合在拟合前就校验
    assert "不支持 IRF 卷积" in "；".join(blocking_reasons(
        dataset, curves, request(models=("拉伸指数",), irf=0.3)))
    assert "不支持 IRF 卷积" in "；".join(blocking_reasons(
        dataset, curves, request(models=("1 指数", "上升-衰减"), irf=0.3)))
    assert blocking_reasons(dataset, curves, request(models=("拉伸指数",))) == []
    assert blocking_reasons(dataset, curves, request(models=("1 指数",), irf=0.3)) == []

    mixed = request(engine="数学组合模型", models=(), mixed_configs=(dict(MIXED),))
    assert blocking_reasons(dataset, curves, mixed) == []
    assert "至少需要一个时间函数项" in "；".join(blocking_reasons(
        dataset, curves, request(engine="数学组合模型", models=(),
                                 mixed_configs=(dict(MIXED, exp=0, osc=0),))))
    assert "暂不支持 IRF 卷积" in "；".join(blocking_reasons(
        dataset, curves, request(engine="数学组合模型", models=(),
                                 mixed_configs=(dict(MIXED, irf=0.3),))))
    assert "振荡调制模型必须" in "；".join(blocking_reasons(
        dataset, curves, request(engine="数学组合模型", models=(),
                                 mixed_configs=(dict(MIXED, composition="modulation",
                                                     modulated_exp=[]),))))
    assert "振荡周期初值" in "；".join(blocking_reasons(
        dataset, curves, request(engine="数学组合模型", models=(),
                                 mixed_configs=(dict(MIXED, period_initial=[80.0]),))))
    assert "至少配置一个" in "；".join(blocking_reasons(
        dataset, curves, request(engine="数学组合模型", models=(), mixed_configs=())))

    assert expect_error(run_fit, dataset, curves, request(models=("5 指数",)), label="未知模型")


def check_independent():
    dataset, curves, _ = prepare()
    outcome = run_fit(dataset, curves, request(models=("1 指数", "2 指数"),
                                               exclusions={"c1": {3, 5}}))
    assert not outcome.failures and len(outcome.records) == 4
    first = outcome.records[0]
    assert first.engine == "kinetics" and first.curve_ids == ["c1"]
    assert first.model["model"] == "1 指数" and first.model["time_unit"] == "ps"
    assert first.excluded_points == [3, 5]
    assert first.result["exclusion"]["excluded_indices"] == [3, 5]
    assert first.result["exclusion"]["remaining_count"] >= len(first.arrays["time"])
    assert first.arrays["time"].min() >= 0.0 and first.arrays["time"].max() <= 60.0
    assert np.isfinite(first.result["aicc"]) and np.isfinite(first.result["bic"])
    assert "fit_span" in first.result and "fit_span_ps" not in first.result
    assert {"time", "observed", "fitted"} <= set(first.arrays)
    assert [row["name"] for row in first.result["parameter_table"]] == [
        "offset", "tau_1", "amplitude_1", "amplitude_weighted_tau"]
    assert record_is_current(dataset, [curves[0]], first)

    second = outcome.records[2]
    assert second.curve_ids == ["c2"] and second.excluded_points == []
    assert first.input_signature != second.input_signature

    # 排除点进入签名：同一曲线换一组排除点，记录不再对应当前请求
    other = run_fit(dataset, curves[:1], request(models=("1 指数",), exclusions={"c1": {4}}))
    assert record_is_current(dataset, curves[:1], other.records[0])
    assert record_matches(dataset, curves[:1], other.records[0],
                          request(models=("1 指数",), exclusions={"c1": {3, 5}})) is False
    assert record_matches(dataset, curves[:1], other.records[0],
                          request(models=("1 指数",), exclusions={"c1": {4}})) is True
    assert record_matches(dataset, curves, first,
                          request(models=("1 指数",), exclusions={"c1": {3, 5}})) is False
    assert record_matches(dataset, curves[:1], first,
                          request(models=("1 指数", "2 指数"),
                                  exclusions={"c1": {3, 5}})) is True
    assert record_matches(dataset, curves[:1], first,
                          request(models=("2 指数",), exclusions={"c1": {3, 5}})) is False
    assert other.records[0].input_signature != first.input_signature

    # 输入内容变化使旧记录过期
    stale = run_fit(dataset, curves[:1], request(models=("1 指数",)))
    reload_dataset(dataset, matrix_csv(synthetic(seed=12)).encode(), "composite.csv")
    assert not record_is_current(dataset, curves[:1], stale.records[0])

    # 单个模型失败不影响同一曲线的其他模型（4 指数在窄窗口里点数不够）
    mixed_models = run_fit(dataset, curves[:1],
                           request(models=("1 指数", "4 指数"),
                                   time_range=(0.0, 5.0)))
    assert len(mixed_models.records) == 1 and len(mixed_models.failures) == 1
    assert mixed_models.failures[0].model == "4 指数" and mixed_models.failures[0].curve_id == "c1"

    # 曲线本身取不到点时属于阻塞原因，不会进入拟合
    missing = [Curve("n", dataset.dataset_id, 900.0, 950.0)]
    assert "没有数据点" in "；".join(blocking_reasons(dataset, missing, request()))
    assert "没有数据点" in expect_error(run_fit, dataset, missing, request(models=("1 指数",)),
                                        label="曲线无数据")


def check_shared_and_global():
    dataset, curves, _ = prepare()
    shared = run_fit(dataset, curves, request(mode="多条共享参数动力学", components=2,
                                               exclusions={"c1": {3}, "c2": {5}}))
    assert not shared.failures and len(shared.records) == 1
    record = shared.records[0]
    assert record.engine == "shared" and record.curve_ids == ["c1", "c2"]
    assert record.excluded_points == [3, 5]
    assert record.arrays["observed"].shape == (2, len(record.arrays["time"]))
    assert record.result["curve_labels"] == [curve.spec().label for curve in curves]
    assert record.result["curve_identities"] == ["c1", "c2"]
    assert [row["name"] for row in record.result["parameter_table"]] == ["exp1.tau", "exp2.tau"]
    assert record.result["config"]["starts"] == 4
    assert record_is_current(dataset, curves, record)

    rows = window_stability(record)
    assert [row["窗口"] for row in rows] == ["去早端", "去晚端"]
    assert all("收敛" in row or "错误" in row for row in rows)

    global_outcome = run_fit(dataset, [], request(mode="完整二维矩阵", components=2,
                                                  wavelength_range=(450.0, 800.0)))
    record = global_outcome.records[0]
    assert record.engine == "global" and record.curve_ids == []
    assert {"das", "offset", "lifetimes", "wavelength"} <= set(record.arrays)
    assert [row["name"] for row in record.result["parameter_table"]] == ["tau_1", "tau_2"]
    assert all(row["unit"] == "ps" for row in record.result["parameter_table"])
    expect_error(window_stability, record, label="全局记录无源矩阵")

    mixed_shared = run_fit(dataset, curves, request(mode="多条共享参数动力学",
                                                    engine="数学组合模型", models=(),
                                                    mixed_configs=(dict(MIXED),)))
    assert mixed_shared.records[0].model["family"] == "线性叠加"
    assert mixed_shared.records[0].engine == "shared"

    mixed_matrix = run_fit(dataset, [], request(mode="完整二维矩阵", engine="数学组合模型",
                                                models=(), mixed_configs=(dict(MIXED),),
                                                wavelength_range=(450.0, 800.0)))
    record = mixed_matrix.records[0]
    assert record.engine == "matrix" and "wavelength" in record.arrays
    assert record.result["exclusion"] if "exclusion" in record.result else True

    single = run_fit(dataset, curves[:1], request(engine="数学组合模型", models=(),
                                                   mixed_configs=(dict(MIXED),),
                                                   exclusions={"c1": {3}}))
    assert single.records[0].engine == "matrix"
    assert single.records[0].excluded_points == [3]
    assert single.records[0].result["sampled_wavelengths"]


def check_preprocessing_errors():
    """预处理异常统一进入阻塞原因或 ServiceError，原始异常类型不外泄。"""
    def broken(step=None, mutate=None):
        dataset, curves, _ = prepare()
        if mutate is not None:
            mutate(dataset)
        if step is not None:
            dataset.recipe.add(step)
        return dataset, curves

    def add_nan(dataset):
        dataset.data.signal[0, 0] = np.nan

    cases = {
        "core 数值异常": broken(step=RecipeStep("cnr", {"window": 5}), mutate=add_nan),
        "配方参数缺失": broken(step=RecipeStep("time_shift", {})),
        "配方参数类型错误": broken(step=RecipeStep("time_shift", {"value": "abc"})),
        "啁啾向量缺失": broken(step=RecipeStep("chirp", {})),
    }
    for label, (dataset, curves) in cases.items():
        reasons = blocking_reasons(dataset, curves, request())
        assert reasons, f"{label} 未给出阻塞原因"
        assert all(isinstance(reason, str) and reason for reason in reasons)
        expect_service_error(run_fit, dataset, curves, request(), label=label)
        expect_service_error(suggest_initial, dataset, curves[0], request(), label=label)
        expect_service_error(compare_models, dataset, curves[0], request(), label=label)

    # 阻塞原因与 run_fit 抛出的消息同源
    dataset, curves = cases["配方参数缺失"]
    assert "；".join(blocking_reasons(dataset, curves, request())) in expect_error(
        run_fit, dataset, curves, request(), label="参数缺失")

    # 配方正常时不受影响
    dataset, curves, _ = prepare()
    dataset.recipe.add(RecipeStep("time_shift", {"value": 0.0}))
    assert blocking_reasons(dataset, curves, request()) == []
    assert run_fit(dataset, curves[:1], request()).records


def check_helpers():
    dataset, curves, _ = prepare()
    guess = suggest_initial(dataset, curves[0], request())
    assert set(guess) == {"offset", "amplitude", "tau"} and guess["tau"] > 0
    ranking = compare_models(dataset, curves[0], request())
    assert ranking and {item["model"] for item in ranking} <= {"1 指数", "2 指数", "3 指数"}
    assert [item["aicc"] for item in ranking] == sorted(item["aicc"] for item in ranking)
    assert all(np.isfinite(item["aicc"]) for item in ranking)
    # 成功项与 core 的排序逐位一致，失败项单列在后面
    from ta_desktop.core.analysis import compare_exponential_models
    from ta_desktop.services import filtered_curve as _filtered
    processed = apply_recipe(dataset)
    time, values, _ = _filtered(processed, curves[0].spec(), (-2.0, 60.0), set())
    core_ranking = compare_exponential_models(time, values, -2.0, 60.0, 0.0, 0.0)
    assert [item["model"] for item in ranking] == [item["model"] for item in core_ranking]
    for item, core_item in zip(ranking, core_ranking):
        assert item["aicc"] == core_item["aicc"] and item["rmse"] == core_item["rmse"]

    # 窄窗口里高阶模型点数不够：失败模型留下原因，不被悄悄丢掉
    narrow = compare_models(dataset, curves[0], request(time_range=(0.0, 4.0)))
    failed = [item for item in narrow if "error" in item]
    assert [item["model"] for item in failed] == ["3 指数"]
    assert all(isinstance(item["error"], str) and item["error"] for item in failed)
    assert all("error" not in item for item in narrow[:len(narrow) - len(failed)])
    # 全部模型都失败时整体报错，消息与旧平台同文
    assert expect_error(compare_models, dataset, curves[0],
                        request(time_zero=100.0), label="全部失败") == "当前范围无法比较指数模型"


def check_diagnostics():
    """拟合对象选择与结果诊断（范围表 13 剩余、22、23）：只拟合选中曲线、窗口稳定性、寿命汇总。"""
    from types import SimpleNamespace

    from ta_desktop.core.analysis import fit_kinetics

    dataset, curves, _ = prepare()

    # 只拟合选中的曲线：记录、快照与签名都只带实际参与的曲线
    second = run_fit(dataset, curves[1:], request(models=("2 指数",),
                                                  exclusions={"c2": {3}})).records[0]
    assert second.curve_ids == ["c2"]
    assert second.input_snapshot["curve_ids"] == ["c2"]
    assert [entry["curve_id"] for entry in second.input_snapshot["curves"]] == ["c2"]
    assert second.excluded_points == [3]
    assert record_matches(dataset, curves[1:], second,
                          request(models=("2 指数",), exclusions={"c2": {3}}))
    # 记录按自己的曲线判过期：多传曲线不会让只含 c2 的记录失效
    assert record_matches(dataset, curves, second,
                          request(models=("2 指数",), exclusions={"c2": {3}}))
    assert not record_matches(dataset, curves, second, request(models=("2 指数",)))
    assert "至少需要一条" in expect_error(run_fit, dataset, [], request(), label="未选曲线")

    # 窗口稳定性：单条动力学记录按同一裁剪规则重拟合，数值与直接重拟合逐位一致
    fit = request(models=("1 指数",), time_range=(0.0, 60.0))
    record = run_fit(dataset, curves[:1], fit).records[0]
    rows = window_stability(record)
    assert [row["窗口"] for row in rows] == ["去早端", "去晚端"]
    time, observed = record.arrays["time"], record.arrays["observed"]
    trimmed = max(1, len(time) // 10)
    for row, selection in zip(rows, (slice(trimmed, None), slice(None, -trimmed))):
        expected = fit_kinetics(time[selection], observed[selection], "1 指数", 0.0, 60.0,
                                0.0, 0.0)
        assert row["收敛"] is True and np.isfinite(row["rmse"])
        assert row["rmse"] == expected["rmse"] and row["r_squared"] == expected["r_squared"]
        assert row["参数"] == {name: float(value)
                               for name, value in expected["parameters"].items()}

    # 裁剪后点数不够：给失败原因，不静默丢掉窗口
    processed = apply_recipe(dataset)
    end = None
    for candidate in np.arange(1.0, 60.0, 0.01):
        try:
            x, _, _ = filtered_curve(processed, curves[0].spec(), (0.0, float(candidate)), set())
        except ServiceError:
            continue
        if len(x) == 14:
            end = float(candidate)
            break
        if len(x) > 14:
            break
    assert end is not None, "找不到 14 个点的窗口"
    narrow = run_fit(dataset, curves[:1],
                     request(models=("4 指数",), time_range=(0.0, end))).records[0]
    narrow_rows = window_stability(narrow)
    assert all(row["错误"] == "时间点不足以支持该指数阶数" for row in narrow_rows)
    assert all("参数" not in row for row in narrow_rows)

    # 寿命汇总：多指数给 τA 与 τI，并保留各分量
    two = run_fit(dataset, curves[:1], request(models=("2 指数",))).records[0]
    summary = lifetime_summary(two)
    parameters = two.result["parameters"]
    amplitudes = np.asarray([parameters["amplitude_1"], parameters["amplitude_2"]])
    lifetimes = np.asarray([parameters["tau_1"], parameters["tau_2"]])
    assert summary["kind"] == "weighted" and summary["unit"] == "ps"
    assert summary["tau_a"] == float(np.sum(amplitudes * lifetimes) / np.sum(amplitudes))
    assert summary["tau_i"] == float(np.sum(amplitudes * lifetimes ** 2)
                                     / np.sum(amplitudes * lifetimes))
    assert [item["tau"] for item in summary["components"]] == [float(value) for value in lifetimes]
    assert [item["amplitude"] for item in summary["components"]] == [
        float(value) for value in amplitudes]

    single = lifetime_summary(run_fit(dataset, curves[:1], request(models=("1 指数",))).records[0])
    assert single["kind"] == "single" and single["tau"] > 0
    stretched_record = run_fit(dataset, curves[:1], request(models=("拉伸指数",))).records[0]
    stretched = lifetime_summary(stretched_record)
    beta = stretched_record.result["parameters"]["beta"]
    assert stretched["kind"] == "stretched"
    assert stretched["mean"] == stretched["tau"] * math.gamma(1 + 1 / beta)
    rise = lifetime_summary(
        run_fit(dataset, curves[:1], request(models=("上升-衰减",))).records[0])
    assert rise["kind"] == "rise_decay" and rise["tau_decay"] > 0

    # 正负振幅抵消：不给加权寿命，只留原因与各分量
    unstable = lifetime_summary(SimpleNamespace(
        result={"time_unit": "ns",
                "parameters": {"amplitude_1": 1.0, "tau_1": 2.0,
                               "amplitude_2": -1.0, "tau_2": 5.0}},
        model={"model": "2 指数"}))
    assert unstable["kind"] == "weighted" and unstable["unstable"] == LIFETIME_UNSTABLE
    assert unstable["unit"] == "ns" and len(unstable["components"]) == 2

    # 带符号振幅：τA 分母是 Σa 而不是 Σ|a|
    signed = lifetime_summary(SimpleNamespace(
        result={"time_unit": "ps",
                "parameters": {"amplitude_1": 0.8, "tau_1": 2.0,
                               "amplitude_2": -0.3, "tau_2": 10.0}},
        model={"model": "2 指数"}))
    assert math.isclose(signed["tau_a"], -2.8, rel_tol=1e-12)
    assert math.isclose(signed["tau_i"], -26.8 / -1.4, rel_tol=1e-12)

    # 不适用：共享参数记录没有单曲线参数
    shared = run_fit(dataset, curves, request(mode="多条共享参数动力学", components=2)).records[0]
    assert lifetime_summary(shared) == {"kind": "none", "unit": "ps"}


def check_units_are_dataset_owned():
    dataset, curves, _ = prepare()
    first = run_fit(dataset, curves[:1], request(models=("2 指数",)))
    set_display_units("μs", "其他")
    try:
        second = run_fit(dataset, curves[:1], request(models=("2 指数",)))
    finally:
        set_display_units("ps", "信号")
    assert second.records[0].result["time_unit"] == "ps"
    assert second.records[0].model["signal_unit"] == dataset.signal_unit
    assert np.array_equal(first.records[0].arrays["fitted"], second.records[0].arrays["fitted"])
    assert first.records[0].input_signature == second.records[0].input_signature


def check_project_roundtrip():
    dataset, curves, _ = prepare()
    outcome = run_fit(dataset, curves, request(models=("1 指数",)))
    project = Project()
    project.datasets[dataset.dataset_id] = dataset
    for curve in curves:
        project.curves[curve.curve_id] = curve
    for record in outcome.records:
        project.records[record.record_id] = record
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
        path = Path(folder) / "services.taproj"
        save(project, path)
        restored = load(path)
    restored_dataset = next(iter(restored.datasets.values()))
    for record in restored.records.values():
        own_curves = [restored.curves[curve_id] for curve_id in record.curve_ids]
        assert record_is_current(restored_dataset, own_curves, record)
        assert record.result["parameter_table"]
        assert np.isfinite(record.arrays["fitted"]).all()


def check_point_filter():
    """点筛选状态机，以及排除点的归属与有效性（范围表 21）。"""
    state = empty_filter()
    state = add_pending(state, [3, 7, 11])
    state = add_pending(state, [11, 20])
    assert state["pending"] == [3, 7, 11, 20]
    state = undo_pending(state)
    assert state["pending"] == [3, 7, 11]
    state = add_pending(state, [-1, 4])  # 负下标不进候选
    assert state["pending"] == [3, 4, 7, 11]
    state = confirm_pending(state)
    assert state["excluded"] == [3, 4, 7, 11] and state["pending"] == []
    state = add_pending(state, [30])
    state = clear_pending(state)
    assert state["excluded"] == [3, 4, 7, 11] and state["pending"] == []
    state = undo_exclusion(state)
    assert state["excluded"] == []
    assert reset_filter(state) == empty_filter()

    dataset, curves, _ = prepare()
    first, second = curves
    first.excluded_points = [5, 6, 999]  # 999 越界：记录原样保存，拟合时忽略
    fit = request(time_range=(0.0, 60.0),
                  exclusions={first.curve_id: set(first.excluded_points)})
    record = run_fit(dataset, [first], fit).records[0]
    assert record.excluded_points == [5, 6, 999]
    assert record.result["exclusion"]["excluded_indices"] == [5, 6]
    assert record_is_current(dataset, [first], record)
    assert record_matches(dataset, [first], record, fit)

    # 排除点属于曲线：改配方不改归属，下标仍然有效，旧记录过期
    changed = with_steps(dataset, [RecipeStep("background", {"before": -0.5})])
    first.excluded_points = [5, 6, 999]
    assert not record_is_current(changed, [first], record)
    assert not record_matches(changed, [first], record, fit)
    again = run_fit(changed, [first], fit).records[0]
    assert again.result["exclusion"]["excluded_indices"] == [5, 6]
    assert record_is_current(changed, [first], again)

    # 另一条曲线不受影响
    other = run_fit(changed, [second], request(time_range=(0.0, 60.0))).records[0]
    assert other.result["exclusion"]["excluded_indices"] == []


def check_spectrum():
    """显示归一化与光谱提取（范围表 8、10、11、12）：预置行、范围解析、单点吸附与区间平均。"""
    rows = preset_rows()
    assert len(rows) == 7
    enabled = {(float(row["start"]), float(row["end"])) for row in rows if row["use"]}
    assert enabled == {(0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 100.0)}

    # 提取表：只读启用的行；端点留空表示单点；整行留空与未启用都跳过
    assert rows_to_ranges(rows) == [(0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 100.0)]
    assert rows_to_ranges([{"use": True, "start": "2.5", "end": ""},
                           {"use": True, "start": "", "end": "7"},
                           {"use": False, "start": "1", "end": "2"},
                           {"use": True, "start": "", "end": ""}]) == [(2.5, 2.5), (7.0, 7.0)]
    for bad in ([{"use": True, "start": "abc", "end": "1"}],
                [{"use": True, "start": "5", "end": "1"}],
                [{"use": False, "start": "1", "end": "2"}]):
        try:
            rows_to_ranges(bad)
        except ValueError:
            continue
        raise AssertionError(f"无效提取表未被拒绝：{bad}")

    data = synthetic()
    original = data.signal.copy()
    time, signal = data.time, data.signal

    # 单点吸附：取最近采样点，非均匀时间轴上与 argmin 一致
    index = int(np.argmin(np.abs(time - 3.0)))
    curves, notices = spectrum_curves(data, [(3.0, 3.0)], unit="ps")
    assert not notices
    x, y, name = curves[0]
    assert np.array_equal(y, signal[:, index])
    assert name == range_label(3.0, 3.0, "ps") == "3 ps（单点）"

    # 区间平均：有限值计数平均，含缺失点时不产生 NaN 传播
    mask = (time >= 1.0) & (time <= 5.0)
    holed = signal.copy()
    holed[0, np.flatnonzero(mask)[0]] = np.nan
    expected = np.nanmean(holed[:, mask], axis=1)
    curves, _ = spectrum_curves(TAData(data.wavelength, time, holed, "x"), [(1.0, 5.0)],
                                unit="ps")
    assert np.allclose(curves[0][1], expected)
    assert curves[0][2] == "1–5 ps"

    # 归一化先作用于整条谱线，再按显示波长范围裁剪
    curves, _ = spectrum_curves(data, [(1.0, 5.0)], unit="ps", norm="绝对峰",
                                wavelength_range=(500.0, 700.0))
    x, y, _ = curves[0]
    full = np.nanmean(signal[:, mask], axis=1)
    visible = (data.wavelength >= 500.0) & (data.wavelength <= 700.0)
    assert np.array_equal(x, data.wavelength[visible])
    assert np.allclose(y, (full / np.nanmax(np.abs(full)))[visible])

    # 失败区间不画曲线，只留与旧平台同文的提示
    curves, notices = spectrum_curves(data, [(1000.0, 2000.0)], unit="ps")
    assert not curves
    assert notices == ["1000–2000 ：所选时间范围内没有数据点"]

    # 显示归一化不改动处理数据
    assert np.array_equal(data.signal, original)

    # 热图颜色归一化：原始值原样返回，绝对峰整幅除以最大绝对值且不改入参
    values = np.array([[-2.0, 1.0], [0.5, np.nan]])
    assert color_scale(values, "原始值") is values
    scaled = color_scale(values, "绝对峰")
    assert np.allclose(scaled[~np.isnan(scaled)], values[~np.isnan(values)] / 2.0)
    assert np.array_equal(values[:1], np.array([[-2.0, 1.0]]))
    assert np.array_equal(color_scale(np.zeros((2, 2)), "绝对峰"), np.zeros((2, 2)))
    try:
        color_scale(values, "对数")
    except ValueError:
        pass
    else:
        raise AssertionError("未知颜色归一化方式未被拒绝")


def check_kinetics():
    """动力学提取与显示归一化（范围表 8、9、11）：单点吸附、区间平均、先裁剪后归一化。"""
    assert KINETIC_NORMS == ("原始值", "正峰", "负峰", "绝对峰", "指定位置")
    data = synthetic()
    original = data.signal.copy()
    time, signal, wavelength = data.time, data.signal, data.wavelength

    # 单点吸附：取最近采样点，与 argmin 一致；与拟合输入取同一条曲线
    index = int(np.argmin(np.abs(wavelength - 505.0)))
    curves = kinetic_curves(data, [(505.0, 505.0)], unit="nm")
    x, y, name = curves[0]
    assert np.array_equal(y, signal[index, :])
    assert name == range_label(505.0, 505.0, "nm") == "505 nm（单点）"
    fitted_time, fitted_values = extract_kinetic_curve(
        data, KineticCurveSpec(505.0, 505.0, True, "探针"))
    assert np.array_equal(fitted_time, x) and np.array_equal(fitted_values, y)

    # 区间平均：有限值计数平均，含缺失点时不传播 NaN
    mask = (wavelength >= 500.0) & (wavelength <= 600.0)
    holed = signal.copy()
    holed[np.flatnonzero(mask)[0], 3] = np.nan
    expected = np.nanmean(holed[mask, :], axis=0)
    curves = kinetic_curves(TAData(wavelength, time, holed, "x"), [(500.0, 600.0)], unit="nm")
    assert np.allclose(curves[0][1], expected)
    assert curves[0][2] == "500–600 nm"

    # 旧平台规则：先按显示时间范围裁剪，再对裁剪后的部分归一化（与光谱相反）
    window = (time >= 0.0) & (time <= 20.0)
    full = np.nanmean(signal[mask, :], axis=0)
    curves = kinetic_curves(data, [(500.0, 600.0)], unit="nm", norm="绝对峰",
                            time_range=(0.0, 20.0))
    x, y, _ = curves[0]
    assert np.array_equal(x, time[window])
    assert np.allclose(y, full[window] / np.nanmax(np.abs(full[window])))
    assert not np.allclose(y, (full / np.nanmax(np.abs(full)))[window])

    # 指定位置归一化：除以该时间点上的值
    curves = kinetic_curves(data, [(500.0, 600.0)], unit="nm", norm="指定位置", at=1.0)
    reference = full[int(np.argmin(np.abs(time - 1.0)))]
    assert np.allclose(curves[0][1], full / reference)

    # 取不到数据的范围按旧平台做法整体报错，不静默跳过
    try:
        kinetic_curves(data, [(1000.0, 2000.0)], unit="nm")
    except ValueError as exc:
        assert str(exc) == "所选波长范围内没有数据点"
    else:
        raise AssertionError("无效波长范围未被拒绝")

    # 显示归一化不改动处理数据
    assert np.array_equal(data.signal, original)


def check_compare():
    """多文件对比（范围表 24）：单位换算、默认范围、文件编号、裁剪后归一化与失败提示。"""
    assert COMPARE_KINDS == ("光谱", "动力学")
    assert COMPARE_NORMS == ("原始值", "正峰", "负峰", "绝对峰", "积分")
    data = synthetic()
    original = data.signal.copy()
    time, signal, wavelength = data.time, data.signal, data.wavelength
    micro = TAData(wavelength, time / 1e6, signal, "micro")
    candidates = [("a.csv", data, "ps"), ("b.csv", micro, "μs")]

    # 单位换算与旧平台同序（先乘后除），不改信号，也不改入参
    assert np.array_equal(convert_time(micro, "μs", "ps").time, micro.time * 1e6 / 1.0)
    assert np.array_equal(convert_time(micro, "μs", "ps").signal, signal)
    assert np.array_equal(convert_time(data, "ps", "ps").time, time * 1.0 / 1.0)
    assert np.array_equal(micro.time, time / 1e6)
    try:
        convert_time(data, "ps", "分钟")
    except ValueError as exc:
        assert "未知时间单位" in str(exc)
    else:
        raise AssertionError("未知时间单位未被拒绝")

    # 默认范围：光谱取预设时间窗，动力学取波长轴中点 ±5 nm 并夹在轴内
    assert default_rows("光谱") == preset_rows()
    mid = float(wavelength[len(wavelength) // 2])
    assert default_rows("动力学", wavelength) == [{
        "use": True, "start": f"{max(float(wavelength[0]), mid - 5):.6g}",
        "end": f"{min(float(wavelength[-1]), mid + 5):.6g}"}]
    assert default_rows("动力学") == []
    try:
        default_rows("热图")
    except ValueError:
        pass
    else:
        raise AssertionError("未知对比类型未被拒绝")

    # 时间范围默认取所有候选文件换算后的最小、最大时间
    low, high = time_bounds(candidates, "μs")
    assert low == min(float(np.nanmin(time)) * 1.0 / 1e6,
                      float(np.nanmin(micro.time)) * 1e6 / 1e6)
    assert high == max(float(np.nanmax(time)) * 1.0 / 1e6,
                       float(np.nanmax(micro.time)) * 1e6 / 1e6)

    ranges = rows_to_ranges([{"use": True, "start": "500", "end": "600"}])
    curves, notices, labels = compare_curves(candidates, kind="动力学", ranges=ranges,
                                             norm="原始值", target_unit="ps")
    assert not notices
    assert labels == [("a.csv", "F1"), ("b.csv", "F2")]
    assert [entry[2] for entry in curves] == ["F1 · 500–600 nm", "F2 · 500–600 nm"]
    assert [(entry[3], entry[4]) for entry in curves] == [(0, 0), (1, 0)]
    assert np.array_equal(curves[0][0], time)
    assert np.array_equal(curves[1][0], micro.time * 1e6 / 1.0)
    assert np.array_equal(curves[0][1], curves[1][1])

    # 动力学：先按对比时间范围裁剪，再对裁剪后的部分归一化
    window = (time >= 0.0) & (time <= 20.0)
    full = np.nanmean(signal[(wavelength >= 500.0) & (wavelength <= 600.0), :], axis=0)
    curves, _, _ = compare_curves(candidates, kind="动力学", ranges=ranges, norm="绝对峰",
                                  target_unit="ps", time_range=(0.0, 20.0))
    assert np.array_equal(curves[0][0], time[window])
    assert np.allclose(curves[0][1], full[window] / np.nanmax(np.abs(full[window])))

    # 时间范围与文件无交集：只留与旧平台同文的提示，不画曲线
    curves, notices, _ = compare_curves(candidates, kind="动力学", ranges=ranges,
                                        target_unit="ps", time_range=(1e6, 2e6))
    assert not curves
    assert notices == ["a.csv · 500–600 nm: 所选时间范围与该文件没有交集",
                       "b.csv · 500–600 nm: 所选时间范围与该文件没有交集"]

    # 光谱：范围用对比单位，标签带单位；单点吸附到最近采样点
    curves, notices, _ = compare_curves(
        candidates, kind="光谱", norm="原始值", target_unit="ps",
        ranges=rows_to_ranges([{"use": True, "start": "3", "end": "3"}]))
    assert [entry[2] for entry in curves] == ["F1 · 3 ps（单点）", "F2 · 3 ps（单点）"]
    assert np.array_equal(curves[0][1], signal[:, int(np.argmin(np.abs(time - 3.0)))])
    assert np.allclose(curves[1][1], curves[0][1])

    for bad in ({"kind": "热图"}, {"kind": "动力学", "norm": "对数"}):
        try:
            compare_curves(candidates, ranges=ranges, **bad)
        except ValueError:
            continue
        raise AssertionError(f"无效对比参数未被拒绝：{bad}")

    # 同名文件：编号按位置给出，两份都在，不被名称压成一份
    twins = [("same.ufs", data, "ps"), ("same.ufs", micro, "μs")]
    curves, notices, labels = compare_curves(twins, kind="动力学", ranges=ranges,
                                             target_unit="ps")
    assert not notices
    assert [entry[2] for entry in curves] == ["F1 · 500–600 nm", "F2 · 500–600 nm"]
    assert labels == [("same.ufs", "F1"), ("same.ufs", "F2")]

    # 配色与线型：同文件不同范围深浅不同，不同文件色相不同；每五个范围换一次线型
    assert comparison_color(0, 0, 1) == comparison_color(0, 0, 1)
    assert comparison_color(0, 0, 1) != comparison_color(1, 0, 1)
    assert comparison_color(0, 0, 3) != comparison_color(0, 2, 3)
    assert comparison_dash(0) is None and comparison_dash(5) == "dash"
    assert comparison_dash(20) is None

    # 显示归一化不改动任何入参数据
    assert np.array_equal(data.signal, original)


def check_global_modes():
    """共享寿命与二维全局（范围表 16、20）：两个入口的规则、设置进签名、排除点与 DE 归属。"""
    dataset, curves, data = prepare()
    shared_request = request(mode="多条共享参数动力学", components=2,
                             exclusions={"c1": {3}, "c2": {5}})
    shared = run_fit(dataset, curves, shared_request).records[0]
    assert shared.engine == "shared" and shared.curve_ids == ["c1", "c2"]
    assert shared.excluded_points == [3, 5]  # 各曲线排除点取并集
    assert shared.result["labels"] == ["offset", "exp1", "exp2"]
    assert shared.result["curve_labels"] == [curve.spec().label for curve in curves]
    assert shared.arrays["coefficients"].shape == (3, 2)  # 项 × 曲线
    assert [row["name"] for row in record_parameters(shared)] == ["exp1.tau", "exp2.tau"]
    assert all(row["unit"] == "ps" for row in record_parameters(shared))

    # 差分进化只走 fit_global：共享路径开不开全局搜索逐位相同
    plain = run_fit(dataset, curves, request(mode="多条共享参数动力学", components=2)).records[0]
    searched = run_fit(dataset, curves, request(mode="多条共享参数动力学", components=2,
                                                global_search=True)).records[0]
    assert np.array_equal(plain.arrays["parameters"], searched.arrays["parameters"])
    assert np.array_equal(plain.arrays["coefficients"], searched.arrays["coefficients"])

    global_request = request(mode="完整二维矩阵", models=(), components=2,
                             wavelength_range=(450.0, 800.0),
                             exclusions={"c1": {3}, "c2": {5}})
    record = run_fit(dataset, [], global_request).records[0]
    assert record.engine == "global" and record.curve_ids == [] and record.excluded_points == []
    assert record.arrays["das"].shape == (2, len(record.arrays["wavelength"]))
    assert record.arrays["observed"].shape == (len(record.arrays["wavelength"]),
                                               len(record.arrays["time"]))
    assert [row["name"] for row in record_parameters(record)] == ["tau_1", "tau_2"]
    assert all(row["unit"] == "ps" for row in record_parameters(record))
    assert record.result["fit_span"]

    # 模式、项数、波长范围、全局搜索与排除点都进签名：改任一项，记录即判过期
    assert record_matches(dataset, curves, shared, shared_request)
    assert not record_matches(dataset, curves, shared,
                              request(mode="多条共享参数动力学", components=3,
                                      exclusions={"c1": {3}, "c2": {5}}))
    assert not record_matches(dataset, curves, shared,
                              request(mode="多条共享参数动力学", components=2,
                                      exclusions={"c1": {3}}))
    assert not record_matches(dataset, curves, shared,
                              request(mode="多条共享参数动力学", components=2,
                                      exclusions={"c1": {3}, "c2": {5}},
                                      global_search=True))
    assert record_matches(dataset, [], record, global_request)
    assert not record_matches(dataset, [], record,
                              request(mode="完整二维矩阵", models=(), components=2,
                                      wavelength_range=(500.0, 700.0)))
    assert not record_matches(dataset, [], record,
                              request(mode="完整二维矩阵", models=(), components=3,
                                      wavelength_range=(450.0, 800.0)))

    # 第 23 项核实：多指数动力学记录的参数表确实有一行 amplitude_weighted_tau
    kinetics = run_fit(dataset, curves[:1], request(models=("2 指数",))).records[0]
    weighted = next(row for row in record_parameters(kinetics)
                    if row["name"] == "amplitude_weighted_tau")
    assert weighted["unit"] == "ps" and weighted["standard_error"] is None

    # ns 单位：单位写进参数表
    ns = import_dataset(matrix_csv(TAData(data.wavelength, data.time * 1e-3,
                                          data.signal, "ns")).encode(), "ns.csv")
    ns.confirm_time_unit("ns")
    ns_curves = [Curve("n1", ns.dataset_id, 500.0, 520.0),
                 Curve("n2", ns.dataset_id, 600.0, 700.0)]
    ns_record = run_fit(ns, ns_curves, request(mode="多条共享参数动力学", components=2,
                                               time_range=(-2e-3, 60e-3))).records[0]
    assert ns_record.model["time_unit"] == "ns"
    assert all(row["unit"] == "ns" for row in record_parameters(ns_record))


def check_mixed_modes():
    """数学组合模型（范围表 17）：三条服务路径、分量贡献、设置校验与签名。"""
    dataset, curves, _ = prepare()
    additive = dict(MIXED, composition="additive", modulated_exp=[], independent_osc=False)
    modulation = dict(MIXED, composition="modulation", modulated_exp=[1],
                      independent_osc=False)

    # 独立曲线：每条曲线每个组合方式一条记录
    outcome = run_fit(dataset, curves[:1], request(engine="数学组合模型", models=(),
                                                   mixed_configs=(additive, modulation)))
    assert not outcome.failures and len(outcome.records) == 2
    assert {record.model["family"] for record in outcome.records} == {"线性叠加", "振荡调制"}
    record = outcome.records[0]
    assert record.engine == "matrix" and record.curve_ids == [curves[0].curve_id]
    assert mixed_row_count(record) == 1
    assert record.arrays["coefficients"].shape[1] == 1
    components = mixed_components(record)
    assert [item["key"] for item in components] == ["background", "exponential", "oscillation"]
    assert np.allclose(sum(item["values"] for item in components),
                       record.arrays["fitted"][0])
    assert record.result["sampled_wavelengths"]

    both = run_fit(dataset, curves, request(engine="数学组合模型", models=(),
                                            mixed_configs=(additive, modulation)))
    assert len(both.records) == 4
    modulated = next(record for record in outcome.records
                     if record.model["family"] == "振荡调制")
    assert [item["key"] for item in mixed_components(modulated)] == [
        "background", "exponential", "modulation"]
    assert np.allclose(sum(item["values"] for item in mixed_components(modulated)),
                       modulated.arrays["fitted"][0])

    # 选中曲线共享参数：一组参数，系数按曲线分行
    shared = run_fit(dataset, curves, request(mode="多条共享参数动力学", engine="数学组合模型",
                                              models=(), mixed_configs=(additive,))).records[0]
    assert shared.engine == "shared" and shared.model["family"] == "线性叠加"
    assert mixed_row_count(shared) == 2
    assert np.allclose(sum(item["values"] for item in mixed_components(shared, 1)),
                       shared.arrays["fitted"][1])

    # 完整二维矩阵：行是波长
    matrix = run_fit(dataset, [], request(mode="完整二维矩阵", engine="数学组合模型", models=(),
                                          mixed_configs=(additive,),
                                          wavelength_range=(450.0, 800.0))).records[0]
    assert matrix.engine == "matrix" and matrix.curve_ids == []
    assert mixed_row_count(matrix) == len(matrix.arrays["wavelength"])

    # 设置校验：IRF 组合、调制完整性、周期初值、至少一个时间函数
    for label, config in (("IRF", dict(additive, stretch=1, irf=0.3)),
                          ("振荡调制", dict(modulation, osc=0)),
                          ("周期初值", dict(additive, period_initial=[80.0])),
                          ("时间函数项", dict(additive, exp=0, osc=0))):
        reasons = blocking_reasons(dataset, curves[:1],
                                   request(engine="数学组合模型", models=(),
                                           mixed_configs=(config,)))
        assert any(label in reason for reason in reasons), label

    # 组合方式与全部设置进签名
    current = request(engine="数学组合模型", models=(), mixed_configs=(additive, modulation))
    assert record_matches(dataset, curves[:1], record, current)
    assert not record_matches(dataset, curves[:1], record,
                              request(engine="数学组合模型", models=(),
                                      mixed_configs=(additive, dict(modulation, starts=3))))

    # 没有基函数与系数的记录不给分量
    kinetics = run_fit(dataset, curves[:1], request(models=("2 指数",))).records[0]
    assert mixed_row_count(kinetics) == 0
    expect_service_error(mixed_components, kinetics, label="动力学记录无分量")


def check_formulas():
    """公式与详细结果（范围表 46、48、49、50）：公式文本、字段、单位、误差与告警。"""
    dataset, curves, _ = prepare()
    additive = dict(MIXED, composition="additive", modulated_exp=[], independent_osc=False)
    modulation = dict(MIXED, composition="modulation", modulated_exp=[1], independent_osc=True)

    # 所用模型公式：标准模型与组合配置
    assert model_formula("2 指数") == r"y(t)=C+\sum_{i=1}^{2}A_i e^{-(t-t_0)/\tau_i}"
    assert model_formula("拉伸指数").startswith(r"y(t)=C+A\exp\left[")
    assert model_formula("上升-衰减").startswith(r"y(t)=C+A\left(1-e^{-(t-t_0)/\tau_r}\right)")
    assert model_formula("未知模型") == "未知模型"
    assert model_formula(dict(MIXED)) == (
        r"y(t)=C+\sum_{i=1}^{2}A_i e^{-(t-t_0)/\tau_i}"
        r"+\sum_{q=1}^{1}B_qe^{-(t-t_0)/T_{2,q}}\cos(2\pi(t-t_0)/T_q+\phi_q)")
    text = model_formula(modulation)
    assert r"\mathcal{M}=\{1\}" in text and "B_q" in text and "m_{iq}" in text

    # 代入参数后的公式：符号、IRF 分支与定义
    parameters = {"offset": 0.25, "amplitude_1": 1.5, "tau_1": 2.0,
                  "amplitude_2": -0.5, "tau_2": 15.0}
    plain = standard_final_formula("2 指数", parameters)
    assert plain == (r"y(t)=0.25+1.5e^{-\Delta t/2}-0.5e^{-\Delta t/15},\qquad "
                     r"\Delta t=\max(t-(0),0)")
    convolved = standard_final_formula("2 指数", parameters, time_zero=0.5, irf_fwhm=0.3)
    assert r"\mathcal{E}(t-0.5;2,0.3)" in convolved and "G_{\\mathrm{FWHM}=w}" in convolved
    stretched = standard_final_formula("拉伸指数", {"offset": 0.1, "amplitude": 1.0,
                                                   "tau": 4.0, "beta": 0.7})
    assert stretched.startswith(r"y(t)=0.1+(1)\exp[-(\Delta t/4)^{0.7}]")

    # 详细结果：字段、单位、误差与告警都取自记录
    kinetics = run_fit(dataset, curves[:1], request(models=("2 指数",))).records[0]
    rows = record_detail_rows(kinetics)
    labels = [row["参数"] for row in rows]
    assert labels[:4] == ["R²", "RMSE", "AICc", "BIC"]
    assert "时间零点 t₀" in labels and "IRF FWHM" in labels
    assert "绝对振幅加权寿命" in labels
    tau_row = next(row for row in rows if row["参数"] == "寿命 τ₁")
    assert tau_row["单位"] == "ps" and "±" in tau_row["拟合值"]
    amplitude_row = next(row for row in rows if row["参数"] == "振幅 A₁")
    assert amplitude_row["单位"] == dataset.signal_unit
    assert record_warnings(kinetics)[-1] == ERROR_CAPTION
    assert record_formulas(kinetics)[0]["latex"] == model_formula("2 指数")
    assert record_formulas(kinetics)[1]["title"] == "代入拟合参数后的完整公式"
    row = record_row(kinetics, "c1")
    assert row["状态"] == "成功" and row["模型"] == "2 指数" and row["原因"] is None
    assert np.isclose(row["RMSE"], kinetics.result["rmse"])

    # 单位取记录：ns 数据集的寿命行写 ns
    dataset_ns, curves_ns, _ = prepare()
    dataset_ns.confirm_time_unit("ns")
    ns_record = run_fit(dataset_ns, curves_ns[:1], request(models=("1 指数",))).records[0]
    assert ns_record.result["time_unit"] == "ns"
    assert any(row["单位"] == "ns" for row in record_detail_rows(ns_record))
    assert any(line.endswith(r"\,\mathrm{ns}") for line in parameter_latex_rows(
        {"exp1.tau": 2.0}, unit=record_unit(ns_record)))

    # 组合模型：代入公式、模块公式与分量贡献同源
    mixed = run_fit(dataset, curves[:1], request(engine="数学组合模型", models=(),
                                                 mixed_configs=(additive,))).records[0]
    formulas = record_formulas(mixed)
    titles = [item["title"] for item in formulas]
    assert titles[:2] == ["所用模型公式", "代入拟合参数后的完整公式"]
    assert titles[2:] == [f"模块公式 · {item['label']}" for item in mixed_components(mixed)]
    assert "H(t-t_0)" in formulas[1]["latex"]
    assert formulas[0]["latex"] == model_formula(mixed.result["config"])
    keys = [item["key"] for item in mixed_group_formulas(record_result(mixed), 0, unit="ps")]
    assert keys == [item["key"] for item in mixed_components(mixed)]
    detail = record_detail_rows(mixed)
    assert [row["参数"] for row in detail[:2]] == ["R²", "RMSE"]
    assert any(row["参数"] == "指数 1 寿命 τ₁" for row in detail)
    assert any(row["参数"] == "常数背景 C" for row in detail)
    assert any(row["参数"] == "振荡 1 周期 T₁" for row in detail)

    # 共享参数：详细结果与公式按行给
    shared = run_fit(dataset, curves, request(mode="多条共享参数动力学",
                                              engine="数学组合模型", models=(),
                                              mixed_configs=(additive,))).records[0]
    assert record_formulas(shared, 1)[1]["latex"] != record_formulas(shared, 0)[1]["latex"]
    assert record_detail_rows(shared, 1) != record_detail_rows(shared, 0)

    # 全局与二维组合模型
    glob = run_fit(dataset, [], request(mode="完整二维矩阵", models=(),
                                        components=2, irf=0.3,
                                        wavelength_range=(450.0, 800.0))).records[0]
    assert [row["参数"] for row in record_detail_rows(glob)] == ["τ1", "τ2", "二维 RMSE"]
    assert record_formulas(glob)[0]["latex"] == global_model_formula(0.3)
    assert r"\mathrm{DAS}_1" in record_formulas(glob)[1]["latex"]
    matrix = run_fit(dataset, [], request(mode="完整二维矩阵", engine="数学组合模型", models=(),
                                          mixed_configs=(additive,),
                                          wavelength_range=(450.0, 800.0))).records[0]
    matrix_titles = [item["title"] for item in record_formulas(matrix)]
    assert matrix_titles[-1] == "完整二维模型公式"
    assert set(matrix_titles[:-1]) == {"二维组合模型参数"}
    assert len(matrix_titles) == 1 + len(matrix.result["names"])
    assert record_formulas(matrix)[-1]["latex"] == MATRIX_MODEL_FORMULA
    assert len(record_detail_rows(matrix)) == 2 + len(matrix.result["names"])
    assert parameter_latex_rows({"exp1.tau": 2.0, "osc1.period": 20.0}, unit="ns") == [
        r"\tau_{1}=2\,\mathrm{ns}", r"T_{1}=20\,\mathrm{ns}"]

    # 误差格：不可估计与相对误差
    assert uncertainty_cells(1.0, None) == {"拟合值": "1", "标准误差": "", "相对误差": ""}
    assert uncertainty_cells(1.0, float("nan"))["标准误差"] == "不可估计"
    assert uncertainty_cells(2.0, 0.5)["相对误差"] == "25%"
    assert format_cell(None) == "—" and format_cell(1.5) == "1.5"


def check_plot_export():
    """图表导出规则（范围表 28、40）：单元格、数据文本与文件名逐条对齐旧平台。"""
    assert export_cell(None) == "" and export_cell(float("nan")) == ""
    assert export_cell(float("inf")) == "" and export_cell("观测") == "观测"
    assert export_cell(1 / 3) == "0.333333333333333" and export_cell(2) == "2"

    # 单个热图写成 y\x 宽表：BOM、CRLF、非有限值留空
    text = plot_data_text([{"name": "heatmap", "x": [0.0, 1.0], "y": [10.0, 20.0],
                            "z": np.array([[1.0, 2.0], [3.0, np.nan]])}])
    assert text.startswith("\ufeff") and "\r\n" in text
    rows = text.lstrip("\ufeff").split("\r\n")
    assert rows[0] == "y\\x,0,1"
    assert rows[1] == "10,1,2"
    assert rows[2] == "20,3,"

    # 其余情况写长表；没有名称的序列按序号命名，缺失值留空
    text = plot_data_text([{"name": "观测", "x": [0.0, 1.0], "y": [1.0, float("nan")]},
                           {"name": None, "x": [0.0], "y": [2.0]}])
    rows = text.lstrip("\ufeff").split("\r\n")
    assert rows[0] == "series,x,y"
    assert rows[1] == "观测,0,1" and rows[2] == "观测,1," and rows[3] == "series_2,0,2"

    # 混有热图时表头带 z，曲线行补一个空列
    text = plot_data_text([{"name": "h", "x": [0.0], "y": [1.0], "z": np.array([[5.0]])},
                           {"name": "l", "x": [0.0], "y": [2.0]}])
    rows = text.lstrip("\ufeff").split("\r\n")
    assert rows[0] == "series,x,y,z" and rows[1] == "h,0,1,5" and rows[2] == "l,0,2,"

    # TXT 用制表符
    assert plot_data_text([{"name": "l", "x": [0.0], "y": [2.0]}], "\t").split("\r\n")[1] == "l\t0\t2"

    # 文件名：来源词干在前、英文后缀在后，多来源去重后用 _vs_ 连接
    assert plot_export_filename("a b.csv", "shared_kinetic_fit", "CSV") == \
        "a_b_shared_kinetic_fit.csv"
    assert plot_export_filename(["x.ufs", "y.ufs", "x.ufs"], "heatmap", "png") == \
        "x_vs_y_heatmap.png"
    assert plot_export_filename("C:\\data\\x.ufs", "das", "SVG") == "x_das.svg"
    assert plot_export_filename(None, "", "txt") == "data.txt"

    assert image_scale("png") == 3 and image_scale("PNG") == 3 and image_scale("svg") == 1


def run():
    check_points()
    check_point_filter()
    check_spectrum()
    check_kinetics()
    check_compare()
    check_blocking()
    check_independent()
    check_shared_and_global()
    check_global_modes()
    check_mixed_modes()
    check_formulas()
    check_plot_export()
    check_preprocessing_errors()
    check_helpers()
    check_diagnostics()
    check_units_are_dataset_owned()
    check_project_roundtrip()
    print("service orchestration checks passed")


if __name__ == '__main__':
    run()
