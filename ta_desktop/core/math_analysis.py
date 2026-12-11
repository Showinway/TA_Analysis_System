"""Mathematical, not species-resolved, variable-projection fits of TA matrices."""

from .display_units import TIME_TO_PS

import numpy as np
from .analysis import TAData, extract_kinetic_curve, irf_exponential


def window(data, wavelengths, times):
    wi = (data.wavelength >= wavelengths[0]) & (data.wavelength <= wavelengths[1])
    ti = (data.time >= times[0]) & (data.time <= times[1])
    result = TAData(data.wavelength[wi], data.time[ti], data.signal[np.ix_(wi, ti)], data.name)
    if len(result.wavelength) < 2 or len(result.time) < 8:
        raise ValueError("窗口至少需要 2 个波长和 8 个时间点。")
    if not np.isfinite(result.signal).all():
        raise ValueError("窗口包含缺失值或无穷值；请缩小窗口或在来源软件中处理，不自动补零。")
    if np.any(np.diff(result.time) <= 0):
        raise ValueError("时间轴必须严格递增。")
    return result


def svd_window(data, wavelengths, times):
    """Select an SVD window and retain only complete time columns."""
    wi = (data.wavelength >= wavelengths[0]) & (data.wavelength <= wavelengths[1])
    ti = (data.time >= times[0]) & (data.time <= times[1])
    wavelength = data.wavelength[wi]
    time = data.time[ti]
    signal = data.signal[np.ix_(wi, ti)]
    if len(wavelength) < 2 or len(time) < 2:
        raise ValueError('SVD 窗口至少需要 2 个波长和 2 个时间点。')
    valid_time = np.all(np.isfinite(signal), axis=0)
    if np.count_nonzero(valid_time) < 2:
        raise ValueError('排除含缺失值的时间列后，有效时间点不足，无法计算 SVD。')
    return (
        TAData(wavelength, time[valid_time], signal[:, valid_time], data.name),
        int(np.count_nonzero(~valid_time)),
    )


def decompose(data, rank):
    u, s, vh = np.linalg.svd(data.signal, full_matrices=False)
    energy = s * s
    fractions = energy / energy.sum() if energy.sum() else np.zeros_like(s)
    return dict(u=u, s=s, vh=vh, fractions=fractions,
                reconstructed=(u[:, :rank] * s[:rank]) @ vh[:rank])


def fourier_analyze(data, wavelength_range, time_range, *, detrend='linear',
                    window_name='hann', time_unit='ps'):
    """FFT in declared input time units; return physical frequencies in THz and cm⁻¹."""
    if time_unit not in TIME_TO_PS:
        raise ValueError(f"未知时间单位：{time_unit}")
    if wavelength_range[0] == wavelength_range[1]:
        wi = np.zeros(len(data.wavelength), dtype=bool)
        wi[int(np.argmin(np.abs(data.wavelength - wavelength_range[0])))] = True
    else:
        wi = ((data.wavelength >= wavelength_range[0]) &
              (data.wavelength <= wavelength_range[1]))
    ti = (data.time >= time_range[0]) & (data.time <= time_range[1])
    if not np.any(wi):
        raise ValueError('傅里叶波长范围内没有采样点。')
    if np.count_nonzero(ti) < 8:
        raise ValueError('傅里叶时间范围至少需要 8 个采样点。')
    time = data.time[ti]
    if np.any(np.diff(time) <= 0):
        raise ValueError('傅里叶分析要求时间轴严格递增。')
    uniform_time = np.linspace(float(time[0]), float(time[-1]), len(time))
    step = float(uniform_time[1] - uniform_time[0])
    rows = []
    for row in data.signal[wi][:, ti]:
        finite = np.isfinite(row)
        if np.count_nonzero(finite) < 2:
            raise ValueError('傅里叶所选波长包含不足两个有限数据点。')
        rows.append(np.interp(uniform_time, time[finite], row[finite]))
    sampled = np.asarray(rows)
    if detrend == 'linear':
        from scipy.signal import detrend as scipy_detrend

        sampled = scipy_detrend(sampled, axis=1, type='linear')
    elif detrend != 'none':
        raise ValueError('未知傅里叶去趋势方式。')
    if window_name == 'hann':
        weights = np.hanning(len(uniform_time))
    elif window_name == 'none':
        weights = np.ones(len(uniform_time))
    else:
        raise ValueError('未知傅里叶窗函数。')
    complex_spectrum = np.fft.rfft(sampled * weights, axis=1)
    frequency = np.fft.rfftfreq(len(uniform_time), d=step * TIME_TO_PS[time_unit])
    positive = frequency > 0
    scale = 2 / float(np.sum(weights))
    complex_spectrum = complex_spectrum[:, positive] * scale
    mean_complex = np.mean(complex_spectrum, axis=0)
    frequency = frequency[positive]
    return {
        'wavelength': data.wavelength[wi],
        'uniform_time': uniform_time,
        'interpolation_step': step,
        'time_unit': time_unit,
        'interpolation_step_ps': step * TIME_TO_PS[time_unit],
        'frequency_thz': frequency,
        'frequency_cm1': frequency * 33.35640952,
        'complex_spectrum': complex_spectrum,
        'amplitude': np.abs(complex_spectrum),
        'phase': np.angle(complex_spectrum),
        'mean_amplitude': np.abs(mean_complex),
        'mean_phase': np.angle(mean_complex),
    }


def curves_as_matrix(data, specs):
    """Represent selected Dynamics curves as rows for shared-parameter fitting."""
    if len(specs) < 2:
        raise ValueError('共享参数拟合至少需要两条动力学曲线。')
    rows = []
    for spec in specs:
        _, values = extract_kinetic_curve(data, spec)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{spec.label} 包含非有限数据，不能进行共享参数拟合。')
        rows.append(values)
    return TAData(
        np.arange(1, len(rows) + 1, dtype=float), data.time.copy(),
        np.asarray(rows), data.name,
    )


def specification(config, time):
    span = float(np.ptp(time))
    lower = max(float(np.min(np.diff(time))) / 10, span * 1e-6)
    names, initial, low, high = [], [], [], []

    def add(name, value, minimum=lower, maximum=span * 100):
        names.append(name)
        initial.append(value)
        low.append(minimum)
        high.append(maximum)

    for i, value in enumerate(np.geomspace(span / 20, span, max(config['exp'], 2))[:config['exp']]):
        add(f'exp{i+1}.tau_ps', value)
    for i in range(config['stretch']):
        add(f'stretch{i+1}.tau_ps', span / 3)
        add(f'stretch{i+1}.beta', 0.8, 0.1, 2.0)
    for i in range(config['rise']):
        add(f'rise{i+1}.rise_ps', span / 20)
        add(f'rise{i+1}.decay_ps', span / 2)
    for i in range(config['osc']):
        add(f'osc{i+1}.damping_ps', span / 2)
        add(f'osc{i+1}.period_ps', config['period_initial'][i],
            config['period_min'], config['period_max'])
    return names, np.log(initial), np.log(low), np.log(high)


def basis(time, config, parameters):
    t = np.maximum(time - config['t0'], 0)
    causal = (time >= config['t0']).astype(float)
    columns, labels, groups = [], [], []
    if config['offset']:
        columns.append(np.ones_like(t)); labels.append('offset'); groups.append([0])

    j = 0
    exp_tau = list(parameters[j:j + config['exp']]); j += config['exp']
    stretch_parameters = []
    for _ in range(config['stretch']):
        stretch_parameters.append((parameters[j], parameters[j + 1])); j += 2
    rise_parameters = []
    for _ in range(config['rise']):
        rise_parameters.append((parameters[j], parameters[j + 1])); j += 2
    oscillators = []
    for _ in range(config['osc']):
        oscillators.append((parameters[j], parameters[j + 1])); j += 2

    composition = config.get('composition', 'additive')
    modulated = set(config.get('modulated_exp', []))
    for i, tau in enumerate(exp_tau, 1):
        start = len(columns)
        exp_column = (irf_exponential(time, config['t0'], config['irf'], tau)
                      if config['irf'] > 0 else causal * np.exp(-t / tau))
        columns.append(exp_column); labels.append(f'exp{i}')
        if composition == 'modulation' and i in modulated:
            for q, (damping, period) in enumerate(oscillators, 1):
                envelope = causal * np.exp(-t / damping)
                columns.extend([
                    exp_column * envelope * np.cos(2 * np.pi * t / period),
                    exp_column * envelope * np.sin(2 * np.pi * t / period),
                ])
                labels.extend([f'exp{i}×osc{q}.cos', f'exp{i}×osc{q}.sin'])
        groups.append(list(range(start, len(columns))))

    for i, (tau, beta) in enumerate(stretch_parameters, 1):
        start = len(columns)
        columns.append(causal * np.exp(-(t / tau) ** beta)); labels.append(f'stretch{i}')
        groups.append([start])
    for i, (rise, decay) in enumerate(rise_parameters, 1):
        start = len(columns)
        columns.append(causal * (-np.expm1(-t / rise)) * np.exp(-t / decay))
        labels.append(f'rise{i}'); groups.append([start])
    if composition == 'additive' or config.get('independent_osc', False):
        for i, (damping, period) in enumerate(oscillators, 1):
            start = len(columns)
            envelope = causal * np.exp(-t / damping)
            columns.extend([
                envelope * np.cos(2 * np.pi * t / period),
                envelope * np.sin(2 * np.pi * t / period),
            ])
            labels.extend([f'osc{i}.cos', f'osc{i}.sin'])
            groups.append([start, start + 1])
    return np.asarray(columns).T, labels, groups


def fit_matrix(data, config, initial=None):
    """Unweighted least squares; local intervals assume independent equal-variance errors."""
    from scipy.optimize import least_squares

    if config['irf'] > 0 and any(config[k] for k in ('stretch', 'rise', 'osc')):
        raise ValueError('本版高斯 IRF 卷积仅支持纯指数模型；混合模型请用 IRF 可忽略的窗口。')
    if not any(config[k] for k in ('exp', 'stretch', 'rise', 'osc')):
        raise ValueError('至少选择一个时间函数。')
    if config.get('composition', 'additive') == 'modulation':
        selected = config.get('modulated_exp', [])
        if not config['exp'] or not config['osc'] or not selected:
            raise ValueError('调制模型至少需要一个指数、一个振荡和一个被调制指数。')
        if any(index < 1 or index > config['exp'] for index in selected):
            raise ValueError('被调制指数超出当前指数项范围。')
    names, x0, low, high = specification(config, data.time)
    test_basis, _, _ = basis(data.time, config, np.exp(x0))
    if np.sum(data.time >= config['t0']) < 4:
        raise ValueError('模型起点后至少需要 4 个时间点。')
    if data.signal.size <= test_basis.shape[1]*len(data.wavelength)+len(names)+1:
        raise ValueError('当前窗口相对于模型参数过小，请扩大窗口或减少模型项数。')
    if initial is not None:
        x0 = np.clip(np.log(initial), low + 1e-8, high - 1e-8)
    y = data.signal.T
    scale = float(np.sqrt(np.mean(y*y)))
    if scale == 0 or not np.isfinite(scale):
        raise ValueError('全零或非有限数据无法拟合。')
    yn = y / scale

    def solve(x):
        b, _, _ = basis(data.time, config, np.exp(x))
        c = np.linalg.lstsq(b, yn, rcond=None)[0]
        return b, c

    def residual(x):
        b, c = solve(x)
        return (b @ c - yn).ravel()

    rng = np.random.default_rng(42)
    starts = [x0]
    for _ in range(config.get('starts', 4) - 1):
        trial = np.clip(x0 + rng.normal(0, 0.7, len(x0)), low+1e-8, high-1e-8)
        for index, name in enumerate(names):
            if 'period' in name:
                trial[index] = rng.uniform(low[index], high[index])
        starts.append(trial)
    results = [least_squares(residual, x, bounds=(low, high), max_nfev=1200)
               for x in starts]
    best = min(results, key=lambda r: np.sum(r.fun**2))
    b, c = solve(best.x)
    c *= scale
    fitted = (b @ c).T
    error = data.signal - fitted
    n = y.size
    k = len(names) + c.size
    dof = n - k
    rss = float(np.sum(error**2))
    aic = n*np.log(max(rss/n, np.finfo(float).tiny)) + 2*k
    parameters = np.exp(best.x)
    warnings = []
    if not best.success:
        warnings.append('优化器未收敛；不能把当前参数当作可靠结果。')
    if dof <= 0:
        warnings.append('参数数目不少于数据点数，无法估计置信区间。')
    jac_rank = np.linalg.matrix_rank(best.jac)
    condition = float(np.linalg.cond(best.jac))
    basis_condition = float(np.linalg.cond(b))
    near_bound = np.minimum(best.x-low, high-best.x) < 0.01
    if near_bound.any():
        warnings.append('部分参数接近搜索边界，局部置信区间可能失效。')
    if jac_rank < len(names) or condition > 1e8 or basis_condition > 1e8:
        warnings.append('模型病态或参数不可辨识：请减少项数、调整窗口或提供约束。')
    intervals = np.full((len(names), 2), np.nan)
    standard_errors = np.full(len(names), np.nan)
    if dof > 0 and jac_rank == len(names) and condition <= 1e8 and basis_condition <= 1e8:
        covariance = np.linalg.pinv(best.jac.T @ best.jac) * np.sum(best.fun**2) / dof
        se = np.sqrt(np.maximum(np.diag(covariance), 0))
        standard_errors = parameters * se
        with np.errstate(over='ignore'):
            intervals = np.exp(best.x[:, None] + np.array([-1, 1])*1.96*se[:, None])
        intervals[near_bound] = np.nan
        standard_errors[near_bound] = np.nan
    span = float(np.ptp(data.time))
    for name, value, standard_error in zip(names, parameters, standard_errors):
        if 'ps' not in name:
            continue
        if value > span * 10:
            warnings.append(f'{name} 超过观测窗口的 10 倍，数值严重缺少约束。')
        elif value > span:
            warnings.append(f'{name} 大于观测窗口，尚未观察到完整变化。')
        if np.isfinite(standard_error) and value and abs(standard_error/value) > 0.5:
            warnings.append(f'{name} 的相对标准误差超过 50%，参数不可靠。')
    _, labels, groups = basis(data.time, config, parameters)
    return dict(parameters=parameters, names=names, intervals=intervals,
                standard_errors=standard_errors, fit_span_ps=span, basis=b,
                coefficients=c, labels=labels, groups=groups, fitted=fitted, residual=error,
                rmse=float(np.sqrt(rss/n)), rss=rss, k=k, n=n,
                aicc=float(aic + 2*k*(k+1)/(n-k-1)) if n > k+1 else None,
                bic=float(n*np.log(max(rss/n, np.finfo(float).tiny))+k*np.log(n)),
                condition=condition, basis_condition=basis_condition, warnings=warnings,
                converged=bool(best.success), config=config,
                model_family=config.get('composition', 'additive'),
                bounds=np.exp(np.column_stack([low, high])),
                start_rss=[float(np.sum(r.fun**2)*scale**2) for r in results])

