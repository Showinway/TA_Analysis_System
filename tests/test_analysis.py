import numpy as np
from scipy.special import erfc

from ta_desktop.core.analysis import (KineticCurveSpec, TAData, compare_exponential_models, default_extraction_rows,
                      accept_project_file, data_family, default_time_unit,
                      extract_kinetic_curve,
                      file_role, fit_global, fit_kinetics,
                      import_group_key, irf_exponential, matrix_csv, process, read_chirp,
                      normalize, parse_range_rows, read_data, read_matrix, slice_kinetics, slice_spectrum,
                      suggest_initial)


def test_matrix_and_slices():
    data = read_matrix("0,0,1,2\n500,1,2,3\n600,3,4,5")
    assert data.signal.shape == (2, 3)
    assert np.allclose(slice_spectrum(data, 0, 1)[1], [1.5, 3.5])
    assert np.allclose(slice_kinetics(data, 500, 600)[1], [2, 3, 4])
    assert np.allclose(slice_spectrum(data, 0.4, 0.4)[1], [1, 3])
    assert np.allclose(slice_kinetics(data, 550, 550)[1], [1, 2, 3])
    assert np.allclose(read_matrix(matrix_csv(data)).signal, data.signal)
    assert isinstance(read_data(matrix_csv(data), "sample.csv"), TAData)


def test_kinetic_curve_spec_and_extraction():
    data = TAData(
        np.array([500., 600., 700.]), np.array([0., 1., 2.]),
        np.array([[1., 2., 3.], [3., np.nan, 5.], [5., 6., 7.]]),
    )
    point = KineticCurveSpec(560., 560.)
    interval = KineticCurveSpec(500., 600.)
    named = KineticCurveSpec(1., 1., display_label="第 1 列")
    assert point.identity == "point:560"
    assert point.label == "560 nm（单点）"
    assert interval.identity == "range:500:600"
    assert interval.label == "500–600 nm"
    assert named.label == "第 1 列"
    assert np.allclose(extract_kinetic_curve(data, point)[1], [3., np.nan, 5.], equal_nan=True)
    assert np.allclose(extract_kinetic_curve(data, interval)[1], [2., 2., 4.])
    try:
        extract_kinetic_curve(data, KineticCurveSpec(800., 900.))
    except ValueError as exc:
        assert "800–900 nm" in str(exc)
    else:
        raise AssertionError("an empty wavelength interval must identify its range")


def test_editable_range_rows():
    rows = [{"start": -0.03, "end": 1.0},
            {"start": 10.0, "end": 47.2},
            {"start": None, "end": None}]
    assert parse_range_rows(rows) == [(-0.03, 1.0), (10.0, 47.2)]
    assert parse_range_rows([{"start": 5.0, "end": None}]) == [(5.0, 5.0)]
    assert parse_range_rows([{"start": None, "end": 7.0}]) == [(7.0, 7.0)]
    assert parse_range_rows([
        {"use": False, "start": 1.0, "end": 2.0},
        {"use": True, "start": 3.0, "end": 4.0},
    ]) == [(3.0, 4.0)]


def test_default_time_ranges_select_common_windows():
    assert default_extraction_rows() == [
        {"use": False, "start": "0.01", "end": "0.05"},
        {"use": True, "start": "0.01", "end": "0.1"},
        {"use": False, "start": "0.01", "end": "1"},
        {"use": True, "start": "0.1", "end": "1"},
        {"use": True, "start": "1", "end": "10"},
        {"use": True, "start": "10", "end": "100"},
        {"use": False, "start": "100", "end": "1000"},
    ]


def test_spectrum_reference_alignment_shifts_each_curve_without_scaling():
    wavelength = np.array([500., 550., 600.])
    positive = np.array([2., 4., 7.])
    negative = np.array([-3., -1., 2.])
    aligned_positive = normalize(
        wavelength, positive, "指定波长", at=548.
    )
    aligned_negative = normalize(
        wavelength, negative, "指定波长", at=548.
    )
    assert aligned_positive[1] == 1
    assert aligned_negative[1] == -1
    assert np.allclose(np.diff(aligned_positive), np.diff(positive))
    assert np.allclose(np.diff(aligned_negative), np.diff(negative))


def test_exported_curve_detection():
    dynamic = read_data("-1 0.1 0.2\n0 0.2 0.3\n1 0.3 0.4", "sample-dynamic.txt")
    spectrum = read_data("500 0.1 0.2\n600 0.2 0.3", "sample-spectrum.txt")
    assert dynamic.kind == "kinetics" and dynamic.values.shape == (3, 2)
    assert spectrum.kind == "spectrum" and spectrum.values.shape == (2, 2)


def test_filename_prefix_selects_display_time_unit_without_conversion():
    assert default_time_unit("UV-SampleA.cor") == "ps"
    assert default_time_unit("uv_sample.csv") == "ps"
    assert default_time_unit("EOS-SampleB.cor") == "μs"
    assert default_time_unit("eos_sample.txt") == "μs"
    assert default_time_unit("sample.cor") == "ps"


def test_project_type_accepts_only_the_first_data_family():
    matrix = read_matrix("0,0,1\n500,1,2\n600,3,4")
    kinetics = read_data("-1 0.1 0.2\n0 0.2 0.3\n1 0.3 0.4", "multi.csv")
    spectrum = read_data("500 0.1\n600 0.2", "sample-spectrum.txt")
    assert data_family(matrix) == "matrix"
    assert data_family(kinetics) == "kinetics"
    assert data_family(spectrum) == "spectrum"
    assert accept_project_file(None, kinetics)
    assert accept_project_file("kinetics", kinetics)
    assert not accept_project_file("kinetics", spectrum)
    assert not accept_project_file("kinetics", matrix)


def test_cor_matrix_and_spe_kin_grouping():
    matrix = "0 -1 2\n500 0.1 0.2\n600 0.3 NaN"
    cor = read_data(matrix, "VIS-sample-01.cor")
    assert isinstance(cor, TAData) and cor.signal.shape == (2, 2)
    spe = read_data("10 0.1\n20 0.2", "VIS-sample-Spe.txt")
    kin = read_data("1 0.3\n2 0.4", "VIS-sample-Kin.txt")
    assert spe.kind == "spectrum" and kin.kind == "kinetics"
    assert file_role("VIS-sample-Spe.txt") == "spectrum"
    assert file_role("VIS-sample-Kin.txt") == "kinetics"
    assert file_role("VIS-sample-01.cor") == "matrix"
    assert import_group_key("VIS-sample-Spe.txt") == "vis-sample"
    assert import_group_key("VIS-sample-Kin.txt") == "vis-sample"
    assert import_group_key("VIS-sample-01.cor") == "vis-sample"


def test_background_and_chirp():
    data = TAData(np.array([500., 600.]), np.array([-1., 0., 1., 2.]),
                  np.array([[4., 5., 6., 7.], [8., 9., 10., 11.]]))
    shifted = read_chirp("500 0\n600 1", data.wavelength)
    actual = process(data, background_before=0, chirp=shifted)
    assert np.allclose(actual.signal[0], [0, 1, 2, 3])
    assert np.allclose(actual.signal[1, :3], [1, 2, 3])
    assert np.isnan(actual.signal[1, -1])
    imported = read_matrix(matrix_csv(actual))
    assert np.isnan(imported.signal[1, -1])
    try:
        process(imported, cnr_window=3)
    except ValueError as exc:
        assert "缺失点" in str(exc)
    else:
        raise AssertionError("CNR on missing values must explain the limitation")


def test_cnr_rejects_invalid_window():
    data = read_matrix("0,0,1,2\n500,1,2,3\n600,3,4,5")
    try:
        process(data, cnr_window=4)
    except ValueError as exc:
        assert "奇数" in str(exc)
    else:
        raise AssertionError("even CNR window must fail")


def test_additional_processing_keeps_raw():
    data = read_matrix("0,-1,0,1\n500,1,2,3\n600,4,5,6\n700,7,8,9")
    result = process(data, time_shift=0.5, sign_flip_after=0,
                     wavelength_action="删除", wavelength_range=(600, 600))
    assert np.allclose(result.time, [-1.5, -0.5, 0.5])
    assert np.allclose(result.wavelength, [500, 700])
    assert np.allclose(result.signal[0], [1, 2, -3])
    assert np.allclose(data.signal[1], [4, 5, 6])


def test_pump_scatter_removal():
    wl = np.array([500., 510., 520.])
    time = np.array([-2., -1.5, 1., 2.])
    scatter = np.array([1., 2., 1.])
    real = np.array([1., 2., 3.])
    signal = (scatter[:, None] * np.array([1., 2., 0., 0.]) +
              real[:, None] * np.array([0., 0., 1., 0.5]))
    corrected = process(TAData(wl, time, signal), pump_scatter_range=(500, 520))
    assert np.max(np.abs(corrected.signal[:, :2])) < 1e-10
    assert np.allclose(corrected.signal[:, 2:], signal[:, 2:])


def test_single_exponential_lifetime():
    time = np.linspace(0, 100, 101)
    y = 0.1 - 0.8 * np.exp(-time / 17)
    result = fit_kinetics(time, y, "1 指数", 0, 100)
    assert abs(suggest_initial(time, y, 0, 100)["tau"] - 17) < 2
    assert abs(result["parameters"]["tau_1"] - 17) < 0.01
    assert np.isfinite(result["standard_errors"]["tau_1"])
    assert result["standard_errors"]["tau_1"] >= 0
    assert result["fit_span_ps"] == 100
    assert isinstance(result["warnings"], list)
    assert result["r_squared"] > 0.999999
    assert compare_exponential_models(time, y, 0, 100)[0]["model"] == "1 指数"
    noisy = (0.2 - 0.6 * np.exp(-time / 3) - 0.4 * np.exp(-time / 35) +
             np.random.default_rng(0).normal(0, 0.002, len(time)))
    assert compare_exponential_models(time, noisy, 0, 100)[0]["model"] == "2 指数"


def test_global_shared_lifetime():
    time = np.linspace(0, 100, 101)
    wavelength = np.array([500., 600., 700.])
    amplitudes = np.array([-1., -0.4, 0.6])
    signal = 0.01 + amplitudes[:, None] * np.exp(-time[None, :] / 22)
    result = fit_global(TAData(wavelength, time, signal), 500, 700, 0, 100, 1)
    assert abs(result["lifetimes"][0] - 22) < 0.01
    assert np.isfinite(result["lifetime_standard_errors"][0])
    assert isinstance(result["warnings"], list)
    assert np.allclose(result["das"][0], amplitudes, atol=1e-5)
    assert result["rmse"] < 1e-6
    searched = fit_global(TAData(wavelength, time, signal), 500, 700, 0, 100, 1,
                          global_search=True)
    assert abs(searched["lifetimes"][0] - 22) < 0.02


def test_lifetime_beyond_window_is_flagged():
    time = np.linspace(0, 5, 101)
    y = 0.1 + 0.5 * np.exp(-time / 500)
    result = fit_kinetics(time, y, "1 指数", 0, 5)
    assert any("观测窗口" in warning or "时间窗口" in warning
               for warning in result["warnings"])


def test_irf_convolved_lifetime():
    time = np.linspace(-1, 50, 180)
    check_time = np.linspace(-1, 5, 60)
    sigma = 0.4 / (2 * np.sqrt(2 * np.log(2)))
    rate = 1 / 8
    matlab_formula = (0.5 * np.exp(rate / 2 * (rate * sigma**2 - 2 * check_time)) *
                      erfc((rate * sigma**2 - check_time) / (np.sqrt(2) * sigma)))
    matlab_formula /= matlab_formula.max()
    assert np.allclose(irf_exponential(check_time, 0, 0.4, 8), matlab_formula)
    y = 0.02 - 0.7 * irf_exponential(time, 0, 0.4, 8)
    result = fit_kinetics(time, y, "1 指数", -1, 50, 0, 0.4)
    assert abs(result["parameters"]["tau_1"] - 8) < 0.02
    wl = np.array([500., 600.])
    matrix = np.vstack([y, 0.02 + 0.3 * irf_exponential(time, 0, 0.4, 8)])
    global_result = fit_global(TAData(wl, time, matrix), 500, 600, -1, 50, 1, 0, 0.4)
    assert abs(global_result["lifetimes"][0] - 8) < 0.02


def test_flat_trace_has_clear_error():
    time = np.linspace(0, 10, 20)
    try:
        fit_kinetics(time, np.ones_like(time), "1 指数", 0, 10)
    except ValueError as exc:
        assert "平坦" in str(exc)
    else:
        raise AssertionError("flat trace must not produce a lifetime")


if __name__ == "__main__":
    test_matrix_and_slices()
    test_kinetic_curve_spec_and_extraction()
    test_editable_range_rows()
    test_default_time_ranges_select_common_windows()
    test_spectrum_reference_alignment_shifts_each_curve_without_scaling()
    test_exported_curve_detection()
    test_filename_prefix_selects_display_time_unit_without_conversion()
    test_project_type_accepts_only_the_first_data_family()
    test_cor_matrix_and_spe_kin_grouping()
    test_background_and_chirp()
    test_cnr_rejects_invalid_window()
    test_additional_processing_keeps_raw()
    test_pump_scatter_removal()
    test_single_exponential_lifetime()
    test_global_shared_lifetime()
    test_lifetime_beyond_window_is_flagged()
    test_irf_convolved_lifetime()
    test_flat_trace_has_clear_error()
    print("analysis checks passed")
