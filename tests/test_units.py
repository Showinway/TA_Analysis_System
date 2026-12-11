"""Cross-unit checks: one physical curve expressed in fs / ps / ns / μs.

Verifies that the numeric layer is unit-consistent (lifetimes, IRF, windows,
pump-scatter reference, FFT frequency) and records how exported field names
behave. No experimental sample is used.
"""
import numpy as np
from ta_desktop.core.analysis import TAData, fit_kinetics, irf_exponential, process
from ta_desktop.core.display_units import (TIME_TO_PS, export_time_units,
                                           set_display_units, time_text)
from ta_desktop.core.math_analysis import fit_matrix, fourier_analyze, window

TAU_PS = 200.0
IRF_PS = 0.5
UNITS = ("fs", "ps", "ns", "μs")


def _scale(unit):
    """Multiplicative factor converting a picosecond value into `unit`."""
    return 1.0 / TIME_TO_PS[unit]


def _delays(unit):
    """Negative delays finely sampled, positive delays coarse; scaled to `unit`."""
    scale = _scale(unit)
    return np.concatenate([np.linspace(-3.0, 0.0, 24),
                           np.linspace(0.5, 1000.0, 380)]) * scale


def _trace(unit):
    time = _delays(unit)
    scale = _scale(unit)
    signal = 0.1 + irf_exponential(time, 0.0, IRF_PS * scale, TAU_PS * scale)
    return time, signal, scale


def _matrix(unit):
    """Two-component matrix with a pump-scatter shape confined to one band."""
    time = _delays(unit)
    scale = _scale(unit)
    wavelength = np.linspace(400.0, 800.0, 9)
    decay = np.exp(-np.maximum(time, 0) / (TAU_PS * scale))
    scatter = np.exp(-np.maximum(time, 0) / (5.0 * scale))
    signal = np.outer(np.linspace(0.2, 1.0, 9), decay)
    signal[2:5] += np.outer(np.array([0.6, 1.0, 0.7]), scatter)
    return TAData(wavelength, time, signal)


def run():
    recovered = {}
    scatter_corrected = {}
    for unit in UNITS:
        scale = _scale(unit)
        time, signal, _ = _trace(unit)

        fitted = fit_kinetics(time, signal, "1 指数", -2.0 * scale, 1000.0 * scale,
                              0.0, IRF_PS * scale)
        tau_ps = fitted["parameters"]["tau_1"] * TIME_TO_PS[unit]
        assert abs(tau_ps - TAU_PS) / TAU_PS < 2e-3, (unit, tau_ps)
        assert fitted["r_squared"] > 0.999, (unit, fitted["r_squared"])
        recovered[unit] = tau_ps

        plain = 0.1 + np.exp(-np.maximum(time, 0) / (TAU_PS * scale))
        no_irf = fit_kinetics(time, plain, "1 指数", 0.0, 1000.0 * scale)
        assert abs(no_irf["parameters"]["tau_1"] * TIME_TO_PS[unit] - TAU_PS) / TAU_PS < 2e-3

        data = _matrix(unit)
        shifted = process(data, time_shift=1.0 * scale, time_unit=unit)
        assert np.allclose(shifted.time, data.time - scale)
        corrected = process(data, pump_scatter_range=(450.0, 550.0), time_unit=unit)
        assert corrected.signal.shape == data.signal.shape
        assert not np.allclose(corrected.signal, data.signal)
        scatter_corrected[unit] = corrected.signal

        subset = window(data, (450.0, 800.0), (-2.0 * scale, 500.0 * scale))
        assert subset.signal.shape == (8, len(time[(time >= -2.0 * scale) &
                                                   (time <= 500.0 * scale)]))

        uniform = np.linspace(0.0, 10.0, 512) * scale
        wave = np.sin(2 * np.pi * 2.0 * uniform * TIME_TO_PS[unit])
        spectrum = fourier_analyze(
            TAData(np.array([500.0, 600.0]), uniform, np.vstack([wave, wave])),
            (500.0, 600.0), (0.0, 10.0 * scale), time_unit=unit)
        peak = spectrum["frequency_thz"][np.argmax(spectrum["mean_amplitude"])]
        assert abs(peak - 2.0) < 0.05, (unit, peak)
        assert abs(spectrum["interpolation_step_ps"] - 10.0 / 511) < 1e-9

        config = dict(exp=1, stretch=0, rise=0, osc=0, offset=True, t0=0.0,
                      irf=0.0, starts=3)
        basis_time = np.linspace(0.0, 1000.0, 200) * scale
        from ta_desktop.core.math_analysis import basis
        b, _, _ = basis(basis_time, config, np.array([TAU_PS * scale]))
        sample = TAData(np.array([500.0, 600.0, 700.0]), basis_time,
                        (b @ np.array([[0.8, 0.5, -0.3], [0.1, 0.1, 0.1]])).T)
        matrix_fit = fit_matrix(sample, config)
        assert abs(matrix_fit["parameters"][0] * TIME_TO_PS[unit] - TAU_PS) / TAU_PS < 2e-3
        assert abs(matrix_fit["fit_span_ps"] - 1000.0 * scale) < 1e-6 * max(1.0, scale)

        set_display_units(unit)
        payload = {"fit_span_ps": 1000.0 * scale, "r_squared": 0.99,
                   "nested": [{"tau_ps": TAU_PS * scale}]}
        exported = export_time_units(payload)
        suffix = {"μs": "us"}.get(unit, unit)
        assert set(exported) == {"fit_span_" + suffix, "r_squared", "nested"}
        assert exported["nested"][0] == {"tau_" + suffix: TAU_PS * scale}
        assert exported["r_squared"] == 0.99
        assert time_text("时间 (ps)") == f"时间 ({unit})"

    assert max(recovered.values()) - min(recovered.values()) < 1e-6 * TAU_PS
    for unit in UNITS:
        assert np.allclose(scatter_corrected[unit], scatter_corrected["ps"], rtol=1e-9,
                           atol=1e-12), unit
    set_display_units("ps")
    print('cross-unit checks passed')


if __name__ == '__main__':
    run()
