"""数学分析数值断言。

自旧平台 test_math.py 移植，只保留数值部分：
- 去掉 math_ui.load_svd_guide 的指南内容断言（属界面层资源）
- 去掉 Streamlit AppTest 的网页断言（属网页行为，由后续 Qt 窗口测试覆盖）

运行：python -m tests.test_math_numeric
"""
import numpy as np

from ta_desktop.core.analysis import KineticCurveSpec, TAData
from ta_desktop.core.math_analysis import (basis, curves_as_matrix, decompose,
                                           fit_matrix, fourier_analyze,
                                           svd_window, window)


def run():
    rng = np.random.default_rng(8)
    t = np.linspace(-2, 60, 180)
    wl = np.linspace(450, 800, 12)
    config = dict(exp=1, stretch=0, rise=0, osc=1, offset=True, t0=0., irf=0.,
                  period_min=5., period_max=12., period_initial=[7.], starts=3)
    truth = np.array([19., 26., 7.3])
    b, _, _ = basis(t, config, truth)
    coefficients = rng.normal(size=(b.shape[1], len(wl)))
    signal = (b @ coefficients).T + rng.normal(0, .0005, (len(wl), len(t)))
    data = TAData(wl, t, signal)
    result = fit_matrix(data, config)
    assert np.allclose(result['parameters'], truth, rtol=.01), result['parameters']
    assert result['rmse'] < .0006
    assert np.isfinite(result['intervals']).all()
    assert result['standard_errors'].shape == result['parameters'].shape
    assert np.isfinite(result['standard_errors']).all()
    assert np.allclose(decompose(data, min(signal.shape))['reconstructed'], signal)
    original = signal.copy()
    window(data, (450, 800), (-2, 60))
    assert np.array_equal(signal, original)
    damaged = signal.copy(); damaged[0, 0] = np.nan
    try:
        window(TAData(wl, t, damaged), (450, 800), (-2, 60))
        raise AssertionError('missing values accepted')
    except ValueError:
        pass
    damaged[3, 5] = np.nan
    svd_data, dropped = svd_window(
        TAData(wl, t, damaged), (450, 800), (-2, 60)
    )
    assert dropped == 2
    assert len(svd_data.time) == len(t) - 2
    assert np.isfinite(svd_data.signal).all()
    assert np.isnan(damaged[0, 0]) and np.isnan(damaged[3, 5])
    for invalid_data, invalid_config in [(TAData(wl, t, signal*0), config),
            (data, dict(config, t0=100.)), (data, dict(config, irf=.4))]:
        try:
            fit_matrix(invalid_data, invalid_config)
            raise AssertionError('invalid fit accepted')
        except ValueError:
            pass
    for family, parameters in [('stretch', [15., .7]), ('rise', [3., 17.])]:
        settings = dict(config, exp=0, osc=0, starts=3, **{family: 1})
        bm, _, _ = basis(t, settings, parameters)
        sample = TAData(wl, t, (bm @ rng.normal(size=(bm.shape[1], len(wl)))).T)
        fitted = fit_matrix(sample, settings)
        assert np.allclose(fitted['parameters'], parameters, rtol=.001)
    settings = dict(config, osc=0, irf=.4)
    bm, _, _ = basis(t, settings, [12.])
    sample = TAData(wl, t, (bm @ rng.normal(size=(bm.shape[1], len(wl)))).T)
    assert np.allclose(fit_matrix(sample, settings)['parameters'], [12.], rtol=.001)

    modulation_config = dict(
        config, exp=2, osc=1, composition='modulation',
        modulated_exp=[1], period_initial=[6.0], period_min=4.0, period_max=8.0,
    )
    modulation_truth = np.array([10.0, 24.0, 16.0, 6.0])
    modulation_basis, modulation_labels, modulation_groups = basis(
        t, modulation_config, modulation_truth
    )
    assert modulation_labels == [
        'offset', 'exp1', 'exp1×osc1.cos', 'exp1×osc1.sin', 'exp2'
    ]
    assert modulation_groups[1] == [1, 2, 3]
    modulation_signal = modulation_basis @ np.array([.1, .8, .2, -.15, -.3])
    modulation_data = TAData(np.array([550.]), t, modulation_signal[None, :])
    modulation_result = fit_matrix(modulation_data, modulation_config)
    assert np.allclose(modulation_result['parameters'], modulation_truth, rtol=.03)
    assert modulation_result['model_family'] == 'modulation'

    nonuniform_t = np.linspace(0, 10, 501) ** 1.01
    frequency_thz = 2.0
    wave = np.sin(2 * np.pi * frequency_thz * nonuniform_t)
    fourier_data = TAData(
        np.array([500., 600., 700.]), nonuniform_t,
        np.vstack([wave, 2 * wave, 0.5 * wave]),
    )
    transformed = fourier_analyze(
        fourier_data, (500., 700.), (0., 10.), detrend='linear', window_name='hann'
    )
    peak = transformed['frequency_thz'][np.argmax(transformed['mean_amplitude'])]
    assert abs(peak - frequency_thz) < 0.12
    assert transformed['amplitude'].shape[0] == 3
    assert np.allclose(
        transformed['frequency_cm1'], transformed['frequency_thz'] * 33.35640952
    )
    point = fourier_analyze(
        fourier_data, (610., 610.), (0., 10.), detrend='none', window_name='none'
    )
    assert np.array_equal(point['wavelength'], [600.])
    assert point['interpolation_step_ps'] > 0
    curve_matrix = curves_as_matrix(
        fourier_data, [KineticCurveSpec(500., 500.), KineticCurveSpec(600., 700.)]
    )
    assert curve_matrix.signal.shape == (2, len(nonuniform_t))
    assert np.allclose(curve_matrix.signal[0], wave)
    assert np.allclose(curve_matrix.signal[1], 1.25 * wave)
    print('mathematical analysis checks passed')


if __name__ == '__main__':
    run()
