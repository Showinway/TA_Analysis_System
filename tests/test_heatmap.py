"""阶段 2：热图显示坐标（计划阶段 2 的坐标验证）。

覆盖非方形矩阵、非均匀延迟轴、负延迟、对数轴有效区、线性与对数混合轴与缺失值。
渲染与十字线控件本身属于阶段 3；这里验证的是坐标映射、导出与"显示不改动拟合数据"。
"""
import io

import numpy as np

from ta_desktop.core.analysis import TAData, fit_kinetics, slice_kinetics
from ta_desktop.services import (ServiceError, display_grid, forward_axis, grid_csv,
                                 inverse_axis, mapping_csv, nearest_sample, read_sample)


def build():
    """非方形矩阵：7 个波长 × 23 个延迟，延迟轴前密后疏并含负延迟。"""
    wavelength = np.array([450.0, 480.0, 520.0, 600.0, 700.0, 760.0, 800.0])
    time = np.concatenate([np.linspace(-3.0, -0.5, 5), np.linspace(0.2, 2.0, 8),
                           np.linspace(3.0, 50.0, 10)])
    signal = np.outer(np.linspace(1.0, 2.0, len(wavelength)), np.exp(-np.maximum(time, 0) / 8.0))
    signal[2, 7] = np.nan
    return TAData(wavelength, time, signal, "grid")


def build_mixed():
    """含负延迟、零点与正延迟的延迟轴，用于分段线性／对数时间轴。"""
    wavelength = np.array([450.0, 520.0, 600.0, 800.0])
    time = np.array([-3.0, -1.5, -0.5, 0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 50.0])
    signal = np.outer(np.linspace(1.0, 2.0, len(wavelength)),
                      np.exp(-np.maximum(time, 0.0) / 8.0))
    return TAData(wavelength, time, signal, "mixed")


def check_identity_grid():
    data = build()
    grid = display_grid(data)
    assert grid.signal.shape == (7, 23)
    assert grid.source_shape == (7, 23)
    assert np.array_equal(grid.wavelength, data.wavelength)
    assert np.array_equal(grid.time, data.time)
    assert np.array_equal(grid.wavelength_index, np.arange(7))
    assert np.array_equal(grid.time_index, np.arange(23))
    # 非均匀延迟轴原样保留，不被拉成等距
    assert not np.allclose(np.diff(grid.time), np.diff(grid.time)[0])
    # 缺失值不填补
    assert np.isnan(grid.signal[2, 7])


def check_range_and_resample():
    data = build()
    grid = display_grid(data, wavelength_range=(480.0, 700.0), time_range=(-1.0, 10.0))
    assert grid.wavelength_index.tolist() == [1, 2, 3, 4]
    assert grid.time_index.tolist() == [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    assert np.array_equal(grid.signal[0], data.signal[1, grid.time_index])

    coarse = display_grid(data, columns=6)
    assert coarse.signal.shape == (7, 6)
    # 每个显示列都对应一个真实采样点，数值不插值
    for column, index in enumerate(coarse.time_index):
        assert np.array_equal(coarse.signal[:, column], data.signal[:, index],
                              equal_nan=True)
    assert np.all(np.diff(coarse.time_index) >= 0)
    assert coarse.time_index[0] == 0 and coarse.time_index[-1] == len(data.time) - 1

    fine = display_grid(data, columns=200)
    assert fine.signal.shape == (7, 200)
    assert set(np.unique(fine.time_index)) <= set(range(len(data.time)))


def check_log_and_mixed_axes():
    data = build()
    log_time = display_grid(data, log_time=True)
    # 对数轴只保留正延迟，负延迟不在有效区内
    assert log_time.time_index.min() == 5
    assert np.all(data.time[log_time.time_index] > 0)
    assert np.allclose(log_time.time, np.log10(data.time[5:]))
    assert log_time.time_transform == "log10" and log_time.wavelength_transform == "linear"

    mixed = display_grid(data, log_time=True, time_range=(0.2, 20.0), columns=8)
    assert mixed.time_transform == "log10"
    assert np.all(mixed.time_index >= 5)
    assert mixed.signal.shape == (7, 8)

    log_wavelength = display_grid(data, log_wavelength=True, wavelength_range=(450.0, 800.0))
    assert np.allclose(log_wavelength.wavelength, np.log10(data.wavelength))

    for bad in (dict(time_range=(60.0, 70.0)), dict(wavelength_range=(900.0, 950.0))):
        try:
            display_grid(data, **bad)
        except ServiceError:
            pass
        else:
            raise AssertionError(f"{bad} 未被拒绝")


def check_readout_and_export():
    data = build()
    sample = read_sample(data, 523.0, 1.05)
    assert sample["wavelength_index"] == 2 and sample["wavelength"] == 520.0
    assert sample["time_index"] == nearest_sample(data.time, 1.05)
    assert sample["time"] == float(data.time[sample["time_index"]])
    assert sample["signal"] == float(data.signal[2, sample["time_index"]])
    # 读数回到原始采样点，缺失值如实返回
    assert np.isnan(read_sample(data, 520.0, float(data.time[7]))["signal"])

    grid = display_grid(data, columns=5)
    values = np.loadtxt(io.StringIO(grid_csv(grid)), delimiter=",")
    assert values.shape == (8, 6)
    np.testing.assert_allclose(values[0, 1:], grid.time)
    np.testing.assert_allclose(values[1:, 0], grid.wavelength)
    mapping = [line.split(",") for line in mapping_csv(grid).strip().splitlines()]
    assert mapping[0] == ["axis", "display_position", "original_index", "original_value"]
    time_rows = [row for row in mapping[1:] if row[0] == "time"]
    assert [int(row[2]) for row in time_rows] == grid.time_index.tolist()
    np.testing.assert_allclose([float(row[3]) for row in time_rows],
                               data.time[grid.time_index])


def _transform(mode, values):
    return values if mode == "linear" else np.log10(values)


def check_same_axis_mixed_transforms():
    """同一时间轴上的四种变换组合：显示坐标可由映射精确还原，数值不被改动。"""
    data = build()
    before = data.signal.copy()
    combos = {
        ("linear", "linear"): display_grid(data),
        ("linear", "log10"): display_grid(data, log_time=True),
        ("log10", "linear"): display_grid(data, log_wavelength=True),
        ("log10", "log10"): display_grid(data, log_wavelength=True, log_time=True),
    }
    for (wavelength_mode, time_mode), grid in combos.items():
        assert grid.wavelength_transform == wavelength_mode
        assert grid.time_transform == time_mode
        assert np.array_equal(grid.wavelength_source, data.wavelength[grid.wavelength_index])
        assert np.array_equal(grid.time_source, data.time[grid.time_index])
        # 不重采样时，显示坐标就是原始采样坐标的精确变换
        assert np.allclose(grid.wavelength, _transform(wavelength_mode, grid.wavelength_source))
        assert np.allclose(grid.time, _transform(time_mode, grid.time_source))
        # 数值取自原始采样点，没有插值
        assert np.array_equal(grid.signal,
                              data.signal[np.ix_(grid.wavelength_index, grid.time_index)],
                              equal_nan=True)

    linear, log_time = combos[("linear", "linear")], combos[("linear", "log10")]
    # 同一时间轴：对数列集合就是线性网格中严格为正的采样点，负延迟落在有效区之外
    assert np.array_equal(log_time.time_index,
                          linear.time_index[data.time[linear.time_index] > 0])
    assert np.all(data.time[log_time.time_index] > 0)
    assert not np.isin(log_time.time_index, np.flatnonzero(data.time <= 0)).any()
    for column, index in enumerate(log_time.time_index):
        position = int(np.flatnonzero(linear.time_index == index)[0])
        assert np.array_equal(log_time.signal[:, column], linear.signal[:, position],
                              equal_nan=True)

    # 重采样到对数等距网格：显示位置等距，映射仍指向真实采样点
    coarse = display_grid(data, log_time=True, columns=6)
    assert np.allclose(np.diff(coarse.time), np.diff(coarse.time)[0])
    assert np.all(coarse.time_source > 0)
    assert np.isin(coarse.time_source, data.time).all()
    assert np.array_equal(coarse.signal,
                          data.signal[np.ix_(coarse.wavelength_index, coarse.time_index)],
                          equal_nan=True)
    assert not np.allclose(10 ** coarse.time, coarse.time_source)

    assert np.array_equal(before, data.signal, equal_nan=True)


def check_grid_and_mapping_saved_separately():
    """等距显示网格与原始采样映射分开保存，单份文件不足以回溯原始采样。"""
    data = build()
    grid = display_grid(data, time_range=(0.2, 50.0), rows=4, columns=8)
    assert grid.signal.shape == (4, 8)
    assert np.allclose(np.diff(grid.wavelength), np.diff(grid.wavelength)[0])
    assert np.allclose(np.diff(grid.time), np.diff(grid.time)[0])
    # 显示坐标是等距显示位置，不是原始采样坐标
    assert not np.allclose(grid.time, data.time[grid.time_index])
    assert not np.allclose(grid.wavelength, data.wavelength[grid.wavelength_index])

    grid_text, mapping_text = grid_csv(grid), mapping_csv(grid)
    assert "original_index" not in grid_text and "original_value" not in grid_text
    values = np.loadtxt(io.StringIO(grid_text), delimiter=",")
    assert values.shape == (5, 9)
    np.testing.assert_allclose(values[0, 1:], grid.time)
    np.testing.assert_allclose(values[1:, 0], grid.wavelength)
    np.testing.assert_allclose(values[1:, 1:], grid.signal, equal_nan=True)

    rows = [line.split(",") for line in mapping_text.strip().splitlines()]
    assert rows[0] == ["axis", "display_position", "original_index", "original_value"]
    assert len(rows) == 1 + 4 + 8
    assert all(len(row) == 4 and row[0] in ("wavelength", "time") for row in rows[1:])
    time_rows = [row for row in rows[1:] if row[0] == "time"]
    wavelength_rows = [row for row in rows[1:] if row[0] == "wavelength"]
    assert [int(row[2]) for row in time_rows] == grid.time_index.tolist()
    assert [int(row[2]) for row in wavelength_rows] == grid.wavelength_index.tolist()
    np.testing.assert_allclose([float(row[1]) for row in time_rows], grid.time)
    np.testing.assert_allclose([float(row[3]) for row in time_rows],
                               data.time[grid.time_index])
    np.testing.assert_allclose([float(row[3]) for row in wavelength_rows],
                               data.wavelength[grid.wavelength_index])

    # 两份文件合起来才能回到原始采样
    for column, index in enumerate(grid.time_index):
        np.testing.assert_allclose(values[1:, 1 + column],
                                   data.signal[grid.wavelength_index, index],
                                   rtol=1e-8, equal_nan=True)

    # 不重采样时显示坐标就是原始坐标，映射照常给出下标
    identity = display_grid(data)
    assert np.array_equal(identity.time, data.time)
    assert np.array_equal(identity.time_source, data.time)
    assert np.array_equal(identity.time_index, np.arange(len(data.time)))


def check_piecewise_time_axis():
    """分段线性／对数时间轴：负延迟、零点与正延迟留在同一个网格，逆变换回到原始采样。"""
    data = build_mixed()
    grid = display_grid(data, piecewise_time=0.0)
    assert grid.time_transform == "piecewise"
    assert grid.time_split == 0.0 and grid.time_scale == 1.0
    # 三种延迟都在同一个网格里，没有被对数有效区筛掉
    assert np.array_equal(grid.time_index, np.arange(len(data.time)))
    assert set(np.sign(data.time[grid.time_index]).tolist()) == {-1.0, 0.0, 1.0}
    assert np.array_equal(grid.time_source, data.time)
    assert np.array_equal(grid.signal, data.signal)
    # 线性段保持原值，对数段在分割点处连续且整轴严格递增
    linear = data.time <= 0.0
    assert np.array_equal(grid.time[linear], data.time[linear])
    assert np.all(np.diff(grid.time) > 0)
    # 正变换与逆变换互逆，逆变换回到原始采样坐标
    np.testing.assert_allclose(forward_axis(data.time, "piecewise", 0.0, 1.0), grid.time)
    recovered = inverse_axis(grid.time, grid.time_transform, grid.time_split, grid.time_scale)
    np.testing.assert_allclose(recovered, data.time[grid.time_index], rtol=1e-12, atol=1e-12)
    # 纯对数轴做不到这一点：零点与负延迟会被筛掉
    log_only = display_grid(data, log_time=True)
    assert not np.isin(0.0, data.time[log_only.time_index])
    assert np.all(data.time[log_only.time_index] > 0)

    # 重采样到分段等距网格：显示位置等距，映射仍指向真实采样点
    coarse = display_grid(data, piecewise_time=0.0, columns=6)
    assert np.allclose(np.diff(coarse.time), np.diff(coarse.time)[0])
    assert np.all(np.diff(coarse.time_index) >= 0)
    assert np.isin(coarse.time_source, data.time).all()
    assert np.array_equal(coarse.signal,
                          data.signal[np.ix_(coarse.wavelength_index, coarse.time_index)])
    back = inverse_axis(coarse.time, coarse.time_transform, coarse.time_split, coarse.time_scale)
    assert np.all(np.diff(back) > 0)
    assert back[0] >= data.time[0] - 1e-9 and back[-1] <= data.time[-1] + 1e-9

    # 分割点与尺度可调；非法组合一律拒绝
    shifted = display_grid(data, piecewise_time=-1.0, piecewise_scale=2.0)
    assert shifted.time_split == -1.0 and shifted.time_scale == 2.0
    assert np.array_equal(shifted.time_index, np.arange(len(data.time)))
    np.testing.assert_allclose(
        inverse_axis(shifted.time, shifted.time_transform, shifted.time_split, shifted.time_scale),
        data.time, rtol=1e-12, atol=1e-12)
    for bad in (dict(log_time=True, piecewise_time=0.0),
                dict(piecewise_time=0.0, piecewise_scale=0.0),
                dict(piecewise_time=float("nan"))):
        try:
            display_grid(data, **bad)
        except ServiceError:
            pass
        else:
            raise AssertionError(f"{bad} 未被拒绝")

    # 读数仍回到原始采样点
    sample = read_sample(data, 520.0, 0.0)
    assert sample["time"] == 0.0 and sample["time_index"] == 3


def check_equal_count_resample():
    """目标数量等于原始数量时同样做等距重采样，不再原样返回。"""
    data = build()
    grid = display_grid(data, rows=len(data.wavelength), columns=len(data.time))
    assert grid.signal.shape == data.signal.shape
    assert np.allclose(np.diff(grid.wavelength), np.diff(grid.wavelength)[0])
    assert np.allclose(np.diff(grid.time), np.diff(grid.time)[0])
    # 非均匀轴上等距重采样会跳过或重复采样点，映射如实记录
    assert not np.array_equal(grid.time_index, np.arange(len(data.time)))
    assert not np.array_equal(grid.wavelength_index, np.arange(len(data.wavelength)))
    assert np.all(np.diff(grid.time_index) >= 0)
    assert grid.time_index[0] == 0 and grid.time_index[-1] == len(data.time) - 1
    assert np.array_equal(grid.time_source, data.time[grid.time_index])
    assert np.array_equal(grid.wavelength_source, data.wavelength[grid.wavelength_index])
    assert np.array_equal(grid.signal,
                          data.signal[np.ix_(grid.wavelength_index, grid.time_index)],
                          equal_nan=True)

    # 均匀轴上等距重采样与恒等一致
    uniform = TAData(np.linspace(450.0, 800.0, 5), np.linspace(0.0, 4.0, 5),
                     np.zeros((5, 5)), "uniform")
    same = display_grid(uniform, rows=5, columns=5)
    assert np.array_equal(same.time_index, np.arange(5))
    assert np.array_equal(same.wavelength_index, np.arange(5))
    assert np.allclose(np.diff(same.time), np.diff(same.time)[0])

    # 不给数量时仍是原始坐标，非均匀轴原样保留
    identity = display_grid(data)
    assert np.array_equal(identity.time, data.time)
    assert not np.allclose(np.diff(identity.time), np.diff(identity.time)[0])


def check_display_does_not_touch_fit_data():
    data = build()
    before = data.signal.copy()
    time, values = slice_kinetics(data, 500.0, 700.0)
    first = fit_kinetics(time, values, "1 指数", 0.2, 50.0)
    display_grid(data, log_time=True, columns=40)
    display_grid(data, wavelength_range=(480.0, 760.0), rows=3)
    assert np.array_equal(before, data.signal, equal_nan=True)
    second = fit_kinetics(time, values, "1 指数", 0.2, 50.0)
    assert np.array_equal(first["fitted"], second["fitted"])
    assert first["parameters"] == second["parameters"]


def run():
    check_identity_grid()
    check_range_and_resample()
    check_log_and_mixed_axes()
    check_same_axis_mixed_transforms()
    check_piecewise_time_axis()
    check_equal_count_resample()
    check_grid_and_mapping_saved_separately()
    check_readout_and_export()
    check_display_does_not_touch_fit_data()
    print("heatmap coordinate checks passed")


if __name__ == '__main__':
    run()
