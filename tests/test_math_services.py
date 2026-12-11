"""数学分析编排回归（SVD 与傅里叶）；`python -m tests.test_math_services`。"""
import numpy as np

from ta_desktop.core.analysis import TAData, matrix_csv
from ta_desktop.core import display_units
from ta_desktop.project import import_dataset
from ta_desktop.services import ServiceError, fourier_analysis, svd_analysis


def synthetic(seed=7):
    rng = np.random.default_rng(seed)
    wavelength = np.linspace(450.0, 800.0, 14)
    time = np.concatenate([np.linspace(-2.0, 0.0, 6), np.linspace(0.5, 60.0, 120)])
    positive = np.maximum(time, 0.0)
    decay = np.exp(-positive / 3.0) + 0.4 * np.exp(-positive / 20.0)
    signal = np.outer(np.linspace(0.6, 1.4, 14), decay)
    return TAData(wavelength, time, signal + rng.normal(0, 1e-4, signal.shape))


def dataset(unit="ps"):
    item = import_dataset(matrix_csv(synthetic()).encode(), "sample.csv")
    item.confirm_time_unit(unit)
    return item


def expect_service_error(function, *args, label="", **kwargs):
    try:
        function(*args, **kwargs)
    except ServiceError:
        return
    except Exception as exc:  # noqa: BLE001 - 泄漏的原始异常类型要报出来
        raise AssertionError(f"{label} 泄漏了 {type(exc).__name__}：{exc}") from exc
    raise AssertionError(f"{label} 没有抛出 ServiceError")


def check_svd():
    item = dataset()
    result = svd_analysis(item, (450.0, 800.0), (-2.0, 60.0), rank=3)
    assert result.rank == 3 and result.dropped_time_points == 0
    assert result.singular_values.shape == (min(14, len(result.time)),)
    assert result.left_modes.shape[0] == len(result.wavelength)
    assert result.right_modes.shape[1] == len(result.time)
    assert result.reconstructed.shape == (len(result.wavelength), len(result.time))
    assert result.residual.shape == result.reconstructed.shape
    # 截断重构等于前 rank 项的乘积；残差等于原矩阵减重构
    expected = (result.left_modes[:, :3] * result.singular_values[:3]) @ result.right_modes[:3]
    np.testing.assert_array_equal(result.reconstructed, expected)
    assert result.cumulative_fraction == float(np.sum(result.fractions[:3]))
    assert 0.0 < result.cumulative_fraction <= 1.0
    # 全秩重构应还原原矩阵
    full = svd_analysis(item, (450.0, 800.0), (-2.0, 60.0),
                        rank=min(result.left_modes.shape[1], result.right_modes.shape[0]))
    assert np.allclose(full.residual, 0.0, atol=1e-9)

    # 秩越界、窗口过小、窗口无采样点都只抛 ServiceError
    expect_service_error(svd_analysis, item, (450.0, 800.0), (-2.0, 60.0), 0, label="秩为 0")
    expect_service_error(svd_analysis, item, (450.0, 800.0), (-2.0, 60.0), 999,
                         label="秩过大")
    expect_service_error(svd_analysis, item, (900.0, 950.0), (-2.0, 60.0), 1,
                         label="窗口无采样点")

    # 含缺失值的时间列被排除并计数
    item.data.signal[:, 10] = np.nan
    dropped = svd_analysis(item, (450.0, 800.0), (-2.0, 60.0), rank=1)
    assert dropped.dropped_time_points == 1
    assert len(dropped.time) == len(item.data.time) - 1


def check_fourier():
    item = dataset("ps")
    result = fourier_analysis(item, (500.0, 520.0), (0.0, 60.0))
    assert result.time_unit == "ps" and result.frequency_unit == "THz"
    assert result.amplitude.shape == (len(result.wavelength), len(result.frequency))
    assert len(result.mean_amplitude) == len(result.frequency)
    assert np.all(result.frequency > 0)
    assert np.allclose(result.uniform_time, np.linspace(0.0, 60.0, len(result.uniform_time)))
    assert result.interpolation_step > 0

    # 频率单位切换只换算坐标，不改振幅
    cm1 = fourier_analysis(item, (500.0, 520.0), (0.0, 60.0), frequency_unit="cm⁻¹")
    assert np.allclose(cm1.frequency, result.frequency * 33.35640952)
    np.testing.assert_array_equal(cm1.amplitude, result.amplitude)

    # 单位单一来源是数据集：换成 fs 后频率按比例变化，且与全局显示单位无关
    fs_item = dataset("fs")
    fs_result = fourier_analysis(fs_item, (500.0, 520.0), (0.0, 60.0))
    assert fs_result.time_unit == "fs"
    # 同一个数值时间轴声明为 fs 时，物理频率是 ps 情形的一千倍
    assert np.allclose(fs_result.frequency, result.frequency * 1000.0)
    display_units.set_display_units("ns", "信号")
    try:
        again = fourier_analysis(item, (500.0, 520.0), (0.0, 60.0))
    finally:
        display_units.set_display_units("ps", "信号")
    np.testing.assert_array_equal(again.frequency, result.frequency)
    np.testing.assert_array_equal(again.amplitude, result.amplitude)

    # 单点波长与各种去趋势／窗组合
    single = fourier_analysis(item, (500.0, 500.0), (0.0, 60.0), detrend="none", window="none")
    assert len(single.wavelength) == 1
    assert single.amplitude.shape[0] == 1

    # 参数与输入错误只抛 ServiceError
    expect_service_error(fourier_analysis, item, (500.0, 520.0), (0.0, 60.0),
                         detrend="quadratic", label="未知去趋势")
    expect_service_error(fourier_analysis, item, (500.0, 520.0), (0.0, 60.0),
                         window="blackman", label="未知窗")
    expect_service_error(fourier_analysis, item, (500.0, 520.0), (0.0, 60.0),
                         frequency_unit="Hz", label="未知频率单位")
    expect_service_error(fourier_analysis, item, (500.0, 520.0), (0.0, 1.0), label="时间点不足")
    expect_service_error(fourier_analysis, item, (900.0, 950.0), (0.0, 60.0),
                         label="波长范围无采样点")
    unconfirmed = import_dataset(matrix_csv(synthetic()).encode(), "raw.csv")
    unconfirmed.time_unit = None
    expect_service_error(fourier_analysis, unconfirmed, (500.0, 520.0), (0.0, 60.0),
                         label="单位未确认")


def run():
    check_svd()
    check_fourier()
    print("math service checks passed")


if __name__ == "__main__":
    run()
