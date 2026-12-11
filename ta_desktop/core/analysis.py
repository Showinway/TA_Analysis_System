"""Numerical operations for transient absorption matrices (wavelength × time)."""

from dataclasses import dataclass
from io import StringIO
import csv
import re

from .display_units import TIME_TO_PS

import numpy as np


@dataclass(frozen=True)
class TAData:
    wavelength: np.ndarray
    time: np.ndarray
    signal: np.ndarray
    name: str = "data"
    time_unit: str | None = None


@dataclass(frozen=True)
class TraceData:
    axis: np.ndarray
    values: np.ndarray
    kind: str
    name: str = "data"


@dataclass(frozen=True)
class KineticCurveSpec:
    start: float
    end: float
    enabled: bool = True
    display_label: str | None = None

    @property
    def identity(self) -> str:
        if self.start == self.end:
            return f"point:{self.start:g}"
        return f"range:{self.start:g}:{self.end:g}"

    @property
    def label(self) -> str:
        if self.display_label:
            return self.display_label
        if self.start == self.end:
            return f"{self.start:g} nm（单点）"
        return f"{self.start:g}–{self.end:g} nm"


def default_time_unit(filename: str) -> str:
    """Choose the display-only time unit from the imported file prefix."""
    stem = re.split(r'[\\/]', str(filename))[-1].lstrip().lower()
    return "μs" if stem.startswith("eos") else "ps"


def data_family(data: TAData | TraceData) -> str:
    """Return the project family required by parsed data."""
    return "matrix" if isinstance(data, TAData) else data.kind


def accept_project_file(project_type: str | None, data: TAData | TraceData) -> bool:
    """Whether parsed data belongs in a project with the locked family."""
    return project_type is None or project_type == data_family(data)


def file_role(name: str) -> str | None:
    """Classify supported file names without guessing from numeric values."""
    stem = name.rsplit(".", 1)[0].lower()
    if re.search(r"(?:^|[-_ ])(?:kin|kinetic|dynamic)$", stem):
        return "kinetics"
    if re.search(r"(?:^|[-_ ])(?:spe|spec|spectrum|spectra)$", stem):
        return "spectrum"
    if name.lower().endswith(".cor"):
        return "matrix"
    return None


def import_group_key(name: str) -> str:
    """Return the shared acquisition prefix for matrix/Spe/Kin companions."""
    stem = name.rsplit(".", 1)[0]
    stem = re.sub(
        r"(?i)(?:[-_ ]+(?:spe|spec|spectrum|spectra|kin|kinetic|dynamic))$",
        "", stem,
    )
    stem = re.sub(r"(?i)(?:[-_ ]+01)$", "", stem)
    return stem.casefold()


def default_extraction_rows() -> list[dict[str, bool | str]]:
    """Suggested time-axis windows with the common averages enabled by default."""
    enabled = {(0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 100.0)}
    return [
        {"use": (start, end) in enabled,
         "start": f"{start:g}", "end": f"{end:g}"}
        for start, end in (
            (0.01, 0.05), (0.01, 0.1), (0.01, 1.0), (0.1, 1.0),
            (1.0, 10.0), (10.0, 100.0), (100.0, 1000.0),
        )
    ]


def parse_range_rows(rows) -> list[tuple[float, float]]:
    """Read enabled rows; a single filled endpoint means one nearest data point."""
    def empty(value) -> bool:
        if value is None or value == "":
            return True
        try:
            return bool(np.isnan(value))
        except TypeError:
            return False

    found = []
    for row in rows:
        if "use" in row and not bool(row.get("use")):
            continue
        start, end = row.get("start"), row.get("end")
        start_empty, end_empty = empty(start), empty(end)
        if start_empty and end_empty:
            continue
        if start_empty:
            start = end
        if end_empty:
            end = start
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError) as exc:
            raise ValueError("范围起点和终点必须是数字") from exc
        if not np.isfinite([start, end]).all() or start > end:
            raise ValueError("范围必须是有限数，且起点不大于终点")
        found.append((start, end))
    if not found:
        raise ValueError("至少添加一个范围")
    return found


def _numbers(text: str, allow_missing: bool = False) -> np.ndarray:
    rows = []
    for raw_line in text.lstrip("\ufeff").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith(("#", "%", ";")):
            continue
        line = raw_line.strip(" \r\n")
        delimiter = next((value for value in (",", ";", "\t") if value in line), None)
        parts = (next(csv.reader([line], delimiter=delimiter, skipinitialspace=True))
                 if delimiter else line.split())
        try:
            rows.append([float(part.strip()) if part.strip() else np.nan for part in parts])
        except ValueError as exc:
            raise ValueError(f"非数值行：{line[:80]}") from exc
    if not rows:
        raise ValueError("文件为空，没有可读取的数据")
    if len({len(row) for row in rows}) != 1:
        raise ValueError("各行列数不一致；缺失信号请保留空单元格或写 NaN")
    values = np.asarray(rows, dtype=float)
    if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
        raise ValueError("数据含 NaN 或无穷大")
    return values


def read_matrix(text: str, name: str = "data") -> TAData:
    """Read the MATLAB-style matrix: time in row 1, wavelength in column 1."""
    values = _numbers(text, allow_missing=True)
    if min(values.shape) < 3:
        raise ValueError("TA 矩阵至少需要两个时间点和两个波长点")
    wavelength, time = values[1:, 0], values[0, 1:]
    signal = values[1:, 1:]
    if not np.all(np.isfinite(wavelength)) or not np.all(np.isfinite(time)):
        raise ValueError("波长和时间轴必须是有限数")
    if len(np.unique(wavelength)) != len(wavelength) or len(np.unique(time)) != len(time):
        raise ValueError("波长或时间轴包含重复值")
    if np.all(np.diff(wavelength) < 0):
        wavelength, signal = wavelength[::-1], signal[::-1, :]
    if np.all(np.diff(time) < 0):
        time, signal = time[::-1], signal[:, ::-1]
    if not np.all(np.diff(wavelength) > 0) or not np.all(np.diff(time) > 0):
        raise ValueError("波长和时间轴必须单调")
    return TAData(wavelength, time, signal, name)


def read_ufs(content: bytes, name: str = "data.ufs") -> TAData:
    """Read Surface Xplorer Version2: big-endian axes and row-major doubles."""
    offset = 0

    def take(size):
        nonlocal offset
        if size < 0 or size > len(content) - offset:
            raise ValueError("UFS 文件不完整或声明的数据长度无效")
        block = memoryview(content)[offset:offset + size]
        offset += size
        return block

    def integer():
        return int.from_bytes(take(4), "big")

    def text():
        try:
            return bytes(take(integer())).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("UFS 文件头编码无效") from exc

    def axis():
        label, unit, count = text(), text(), integer()
        values = np.frombuffer(take(count * 8), dtype=">f8").astype(float)
        if count < 2 or not np.isfinite(values).all():
            raise ValueError("UFS 坐标轴至少需要两个有限数值")
        return label, unit, values

    if text() != "Version2":
        raise ValueError("暂不支持此 UFS 版本；请从 Surface Xplorer 导出 CSV")
    wl_label, wl_unit, wavelength = axis()
    t_label, t_unit, time = axis()
    if wl_label.lower() != "wavelength" or wl_unit.lower() != "nm" or t_label.lower() != "time":
        raise ValueError("UFS 需要波长轴（nm）和时间轴")
    t_unit = t_unit.replace("us", "μs").replace("µs", "μs")
    if t_unit not in TIME_TO_PS:
        raise ValueError(f"不支持的 UFS 时间单位：{t_unit}")
    if text().lower() != "da":
        raise ValueError("UFS 信号类型无法识别，预期为 DA/dA")
    padding, rows, columns = integer(), integer(), integer()
    if padding != 0 or rows != len(wavelength) or columns < len(time):
        raise ValueError("UFS 信号矩阵维度与坐标轴不一致")
    signal = np.frombuffer(take(rows * columns * 8), dtype=">f8").reshape(rows, columns)
    if columns > len(time) and not np.isnan(signal[:, len(time):]).all():
        raise ValueError("UFS 多出的信号列含有效数据但没有对应时间轴")
    signal = signal[:, :len(time)].astype(float)
    take(integer())  # Length-prefixed acquisition notes, possibly in a local encoding.
    # Instrument log-ratios can contain infinities at invalid detector pixels.
    signal[np.isinf(signal)] = np.nan
    if np.all(np.diff(wavelength) < 0):
        wavelength, signal = wavelength[::-1], signal[::-1, :]
    if np.all(np.diff(time) < 0):
        time, signal = time[::-1], signal[:, ::-1]
    if not np.all(np.diff(wavelength) > 0) or not np.all(np.diff(time) > 0):
        raise ValueError("UFS 波长和时间轴必须单调且不能重复")
    return TAData(wavelength, time, signal, name, t_unit)


def read_data(text: str, name: str = "data") -> TAData | TraceData:
    """Recognize TA matrices and exported spectrum/dynamic columns."""
    values = _numbers(text, allow_missing=True)
    label = name.lower()
    role = file_role(name)
    marked_kind = role if role in ("kinetics", "spectrum") else None
    looks_like_matrix = (
        role == "matrix" or
        (values.shape[0] >= 3 and values.shape[1] >= 3 and
         (np.isnan(values[0, 0]) or np.isclose(values[0, 0], 0)) and
         np.all(np.isfinite(values[1:, 0])) and
         np.nanmin(values[1:, 0]) >= 100)
    )
    if not marked_kind and looks_like_matrix:
        try:
            return read_matrix(text, name)
        except ValueError:
            pass
    if values.shape[1] < 2 or values.shape[0] < 2:
        raise ValueError("文件既不是 TA 矩阵，也不是多行曲线表")
    axis = values[:, 0]
    if not np.all(np.isfinite(axis)) or not np.all(np.diff(axis) > 0):
        raise ValueError("曲线文件首列必须是递增的波长或时间")
    if marked_kind:
        kind = marked_kind
    elif axis[0] < 0 or axis[-1] > 2500:
        kind = "kinetics"
    elif 200 <= axis[0] <= 2500:
        kind = "spectrum"
    else:
        raise ValueError("无法判断曲线首列是时间还是波长，请在文件名中加入 dynamic 或 spectrum")
    return TraceData(axis, values[:, 1:], kind, name)


def read_chirp(text: str, wavelength: np.ndarray, degree: int = 0) -> np.ndarray:
    """Read wavelength/time-zero pairs; interpolate or fit a polynomial."""
    points = _numbers(text)
    if points.shape[1] != 2 or points.shape[0] < 2:
        raise ValueError("啁啾文件须为两列：波长、时间零点")
    points = points[np.argsort(points[:, 0])]
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError("啁啾波长不能重复")
    if degree:
        if points.shape[0] <= degree:
            raise ValueError("拟合点数必须大于多项式阶数")
        return np.polyval(np.polyfit(points[:, 0], points[:, 1], degree), wavelength)
    return np.interp(wavelength, points[:, 0], points[:, 1])


def process(data: TAData, *, background_before: float | None = None,
            chirp: np.ndarray | None = None, smooth_wavelength: float = 0,
            smooth_time: float = 0, cnr_window: int = 0,
            median_window: int = 0, time_shift: float = 0,
            sign_flip_after: float | None = None,
            wavelength_action: str = "保留",
            wavelength_range: tuple[float, float] | None = None,
            pump_scatter_range: tuple[float, float] | None = None,
            time_unit: str = "ps") -> TAData:
    time = data.time - time_shift
    wavelength = data.wavelength.copy()
    signal = data.signal.copy()
    if np.isnan(signal).any() and (pump_scatter_range is not None or cnr_window or median_window):
        raise ValueError("含缺失点的矩阵不能直接用于泵散射、CNR 或中值滤波")
    if cnr_window or median_window:
        from scipy.ndimage import median_filter
    if pump_scatter_range is not None:
        selected = (wavelength >= pump_scatter_range[0]) & (wavelength <= pump_scatter_range[1])
        reference_time = 1.0 / TIME_TO_PS[time_unit]
        before = time < -reference_time
        if np.count_nonzero(selected) < 3 or np.count_nonzero(before) < 2:
            raise ValueError(f"泵散射校正需要至少 3 个目标波长和 2 个 t < {-reference_time:g} {time_unit} 的时间点")
        sub = signal[selected]
        scatter_shape = np.linalg.svd(sub[:, before], full_matrices=False)[0][:, 0]
        at_one = sub[:, np.argmin(np.abs(time - reference_time))]
        linear_shape = np.interp(wavelength[selected],
                                 wavelength[selected][[0, -1]], at_one[[0, -1]])
        reference = np.column_stack([linear_shape, scatter_shape])
        reference /= np.max(np.abs(reference), axis=0)
        if np.linalg.cond(reference) > 1e6:
            raise ValueError("泵散射参考谱无法与真实信号区分")
        amplitudes = np.linalg.lstsq(reference, sub, rcond=None)[0]
        signal[selected] -= np.outer(reference[:, 1], amplitudes[1])
    if background_before is not None:
        mask = time < background_before
        if not np.any(mask):
            raise ValueError("背景区间没有时间点")
        background = signal[:, mask]
        counts = np.sum(np.isfinite(background), axis=1, keepdims=True)
        if np.any(counts == 0):
            raise ValueError("部分波长在背景区间没有有效数据点")
        signal -= np.nansum(background, axis=1, keepdims=True) / counts
    if cnr_window:
        if cnr_window < 3 or cnr_window % 2 == 0:
            raise ValueError("相关噪声去除窗口须为不小于 3 的奇数")
        if min(signal.shape) < 2:
            raise ValueError("相关噪声去除需要二维矩阵")
        noise = signal - median_filter(signal, size=(cnr_window, cnr_window), mode="nearest")
        u, singular, vt = np.linalg.svd(noise, full_matrices=False)
        signal -= np.outer(u[:, 0] * singular[0], vt[0])
    if median_window:
        if median_window < 3 or median_window % 2 == 0:
            raise ValueError("中值滤波窗口须为不小于 3 的奇数")
        signal = median_filter(signal, size=(median_window, median_window), mode="nearest")
    if chirp is not None:
        if len(chirp) != len(data.wavelength):
            raise ValueError("啁啾点数与波长轴不匹配")
        # MATLAB interp1(t - chirp, signal, t): use signal(t + chirp).
        signal = np.array([np.interp(time + shift, time, row,
                                     left=np.nan, right=np.nan)
                           for row, shift in zip(signal, chirp)])
    if smooth_wavelength or smooth_time:
        from scipy.ndimage import gaussian_filter

        # Normalized convolution keeps missing chirp-edge samples missing.
        valid = np.isfinite(signal)
        sigma = (smooth_wavelength, smooth_time)
        numerator = gaussian_filter(np.where(valid, signal, 0), sigma)
        denominator = gaussian_filter(valid.astype(float), sigma)
        signal = np.divide(numerator, denominator, out=np.full_like(signal, np.nan),
                           where=denominator > 0.01)
        signal[~valid] = np.nan
    if sign_flip_after is not None:
        signal[:, time > sign_flip_after] *= -1
    if wavelength_action != "保留":
        if wavelength_range is None or wavelength_range[0] > wavelength_range[1]:
            raise ValueError("需要有效的波长处理范围")
        selected = (wavelength >= wavelength_range[0]) & (wavelength <= wavelength_range[1])
        if not np.any(selected):
            raise ValueError("波长处理范围没有采样点")
        if wavelength_action == "置零":
            signal[selected] = 0
        elif wavelength_action == "删除":
            if np.count_nonzero(~selected) < 2:
                raise ValueError("删除后至少需要两个波长点")
            wavelength, signal = wavelength[~selected], signal[~selected]
        else:
            raise ValueError("未知波长处理方式")
    return TAData(wavelength, time, signal, data.name)


def slice_spectrum(data: TAData, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    if start == end:
        return data.wavelength, data.signal[:, int(np.argmin(np.abs(data.time - start)))]
    mask = (data.time >= start) & (data.time <= end)
    if not np.any(mask):
        raise ValueError("所选时间范围内没有数据点")
    values = data.signal[:, mask]
    count = np.sum(np.isfinite(values), axis=1)
    mean = np.divide(np.nansum(values, axis=1), count,
                     out=np.full(len(data.wavelength), np.nan), where=count > 0)
    return data.wavelength, mean


def slice_kinetics(data: TAData, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    if start == end:
        return data.time, data.signal[int(np.argmin(np.abs(data.wavelength - start))), :]
    mask = (data.wavelength >= start) & (data.wavelength <= end)
    if not np.any(mask):
        raise ValueError("所选波长范围内没有数据点")
    values = data.signal[mask, :]
    count = np.sum(np.isfinite(values), axis=0)
    mean = np.divide(np.nansum(values, axis=0), count,
                     out=np.full(len(data.time), np.nan), where=count > 0)
    return data.time, mean


def extract_kinetic_curve(data: TAData, spec: KineticCurveSpec) -> tuple[np.ndarray, np.ndarray]:
    """Extract one named kinetic input while preserving range-specific errors."""
    try:
        return slice_kinetics(data, spec.start, spec.end)
    except ValueError as exc:
        raise ValueError(f"{spec.label}：{exc}") from exc


def normalize(x: np.ndarray, y: np.ndarray, mode: str, at: float | None = None) -> np.ndarray:
    if mode == "原始值":
        return y
    finite = np.isfinite(y)
    if not np.any(finite):
        raise ValueError("曲线没有有效值")
    if mode == "指定波长":
        if at is None:
            raise ValueError("需要指定参考波长")
        reference = y[np.argmin(np.abs(x - at))]
        if not np.isfinite(reference) or abs(reference) < 1e-15:
            raise ValueError("参考波长处信号为零或无效，无法判断正负方向")
        return y - reference + np.sign(reference)
    if mode == "正峰":
        divisor = np.nanmax(y)
    elif mode == "负峰":
        divisor = -np.nanmin(y)
    elif mode == "绝对峰":
        divisor = np.nanmax(np.abs(y))
    elif mode == "积分":
        divisor = np.trapezoid(np.abs(y[finite]), x[finite])
    elif mode == "指定位置":
        if at is None:
            raise ValueError("需要指定归一化位置")
        divisor = y[np.argmin(np.abs(x - at))]
    else:
        raise ValueError(f"未知归一化方式：{mode}")
    if not np.isfinite(divisor) or abs(divisor) < 1e-15:
        raise ValueError("归一化分母为零或无效")
    return y / divisor


def irf_exponential(time: np.ndarray, time_zero: float, fwhm: float, tau: float) -> np.ndarray:
    """Peak-normalized Gaussian-IRF convolution used by MATLAB expModNorm."""
    from scipy.special import log_ndtr

    if fwhm <= 0 or tau <= 0:
        raise ValueError("仪器响应宽度和寿命必须为正")
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    delta = time - time_zero
    log_shape = (0.5 * (sigma / tau) ** 2 - delta / tau +
                 log_ndtr(delta / sigma - sigma / tau))
    return np.exp(log_shape - np.max(log_shape))


def _model(time: np.ndarray, params: np.ndarray, model: str, time_zero: float,
           irf_fwhm: float = 0) -> np.ndarray:
    dt = np.maximum(time - time_zero, 0)
    offset = params[0]
    if model == "拉伸指数":
        return offset + params[1] * np.exp(-(dt / params[2]) ** params[3])
    if model == "上升-衰减":
        return offset + params[1] * (1 - np.exp(-dt / params[2])) * np.exp(-dt / params[3])
    count = int(model[0])
    result = np.full_like(time, offset, dtype=float)
    for i in range(count):
        basis = (irf_exponential(time, time_zero, irf_fwhm, params[2 + 2 * i])
                 if irf_fwhm else np.exp(-dt / params[2 + 2 * i]))
        result += params[1 + 2 * i] * basis
    return result


def suggest_initial(time: np.ndarray, signal: np.ndarray, start: float,
                    end: float, time_zero: float = 0) -> dict:
    """Estimate the offset, signed amplitude and 1/e decay time from a trace."""
    mask = (time >= max(start, time_zero)) & (time <= end) & np.isfinite(signal)
    x, y = time[mask], signal[mask]
    if len(x) < 8 or x[-1] <= x[0]:
        raise ValueError("拟合范围至少需要 8 个有效时间点")
    if np.ptp(y) < 1e-12:
        raise ValueError("所选动力学曲线近乎平坦，无法估计寿命")
    baseline = float(np.median(y[-max(3, len(y)//10):]))
    amplitude = float(y[0] - baseline)
    if abs(amplitude) < 1e-12:
        amplitude = float(y[np.argmax(np.abs(y - baseline))] - baseline)
    threshold = abs(amplitude) / np.e
    crossing = np.flatnonzero(np.abs(y - baseline) <= threshold)
    tau = float(x[crossing[0]] - x[0]) if len(crossing) else float((x[-1] - x[0]) / 3)
    tau = max(tau, float(np.min(np.diff(x))))
    return {"offset": baseline, "amplitude": amplitude, "tau": tau}


def fit_kinetics(time: np.ndarray, signal: np.ndarray, model: str,
                 start: float, end: float, time_zero: float = 0,
                 irf_fwhm: float = 0) -> dict:
    from scipy.optimize import least_squares

    if irf_fwhm < 0 or (irf_fwhm and model in {"拉伸指数", "上升-衰减"}):
        raise ValueError("IRF 卷积只适用于指数模型，且 FWHM 不能为负")
    mask = (time >= (start if irf_fwhm else max(start, time_zero))) & (time <= end) & np.isfinite(signal)
    x, y = time[mask], signal[mask]
    if len(x) < 8 or x[-1] <= x[0]:
        raise ValueError("拟合范围至少需要 8 个有效时间点")
    if np.ptp(y) < 1e-12:
        raise ValueError("所选动力学曲线近乎平坦，无法拟合寿命")
    span = x[-1] - x[0]
    guess = suggest_initial(time, signal, start, end, time_zero)
    baseline, amplitude, tau_guess = guess["offset"], guess["amplitude"], guess["tau"]
    if model in {"拉伸指数", "上升-衰减"}:
        if model == "拉伸指数":
            initial = [baseline, amplitude, tau_guess, 1]
            lower = [-np.inf, -np.inf, 1e-9, 0.1]
            upper = [np.inf, np.inf, span * 100, 2]
        else:
            initial = [baseline, amplitude * 2, max(tau_guess / 5, 1e-6), tau_guess]
            lower = [-np.inf, -np.inf, 1e-9, 1e-9]
            upper = [np.inf, np.inf, span * 100, span * 100]
    elif model in {"1 指数", "2 指数", "3 指数", "4 指数"}:
        count = int(model[0])
        taus = np.geomspace(max(tau_guess / 5, 1e-6), min(tau_guess * 5, span * 50), count)
        initial = [baseline]
        lower, upper = [-np.inf], [np.inf]
        for tau in taus:
            initial.extend([amplitude / count, tau])
            lower.extend([-np.inf, 1e-9])
            upper.extend([np.inf, span * 100])
        if len(x) < 3 * count + 2:
            raise ValueError("时间点不足以支持该指数阶数")
    else:
        raise ValueError("未知拟合模型")
    result = least_squares(lambda p: _model(x, p, model, time_zero, irf_fwhm) - y,
                           initial, bounds=(lower, upper), max_nfev=5000)
    if not result.success:
        raise ValueError(f"拟合未收敛：{result.message}")
    fitted = _model(x, result.x, model, time_zero, irf_fwhm)
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    dof = len(x) - len(result.x)
    rank = np.linalg.matrix_rank(result.jac)
    condition = float(np.linalg.cond(result.jac))
    raw_errors = np.full(len(result.x), np.nan)
    warnings = []
    if dof > 0 and rank == len(result.x) and condition <= 1e8:
        covariance = np.linalg.pinv(result.jac.T @ result.jac) * ss_res / dof
        raw_errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    else:
        warnings.append("模型病态或参数不可辨识，无法可靠估计标准误差。")
    params = {"offset": float(result.x[0])}
    standard_errors = {"offset": float(raw_errors[0])}
    if model == "拉伸指数":
        params.update(amplitude=float(result.x[1]), tau=float(result.x[2]), beta=float(result.x[3]))
        standard_errors.update(amplitude=float(raw_errors[1]), tau=float(raw_errors[2]),
                               beta=float(raw_errors[3]))
    elif model == "上升-衰减":
        params.update(amplitude=float(result.x[1]), tau_rise=float(result.x[2]), tau_decay=float(result.x[3]))
        standard_errors.update(amplitude=float(raw_errors[1]),
                               tau_rise=float(raw_errors[2]),
                               tau_decay=float(raw_errors[3]))
    else:
        pairs = sorted([(float(result.x[2+2*i]), float(result.x[1+2*i]),
                         float(raw_errors[2+2*i]), float(raw_errors[1+2*i]))
                        for i in range(int(model[0]))])
        for i, (tau, amp, tau_error, amplitude_error) in enumerate(pairs, 1):
            params[f"tau_{i}"] = tau
            params[f"amplitude_{i}"] = amp
            standard_errors[f"tau_{i}"] = tau_error
            standard_errors[f"amplitude_{i}"] = amplitude_error
        weights = np.abs([amp for _, amp, _, _ in pairs])
        if np.sum(weights) <= 1e-15:
            raise ValueError("拟合振幅接近零，无法计算平均寿命")
        params["amplitude_weighted_tau"] = float(np.average(
            [tau for tau, _, _, _ in pairs], weights=weights))
    time_names = [name for name in params if name == 'tau' or name.startswith('tau_')]
    for name in time_names:
        value = params[name]
        error = standard_errors.get(name, np.nan)
        if value > span * 10:
            warnings.append(f'{name} 超过观测窗口的 10 倍，数值严重缺少约束。')
        elif value > span:
            warnings.append(f'{name} 大于观测窗口，尚未观察到完整衰减。')
        if np.isfinite(error) and value and abs(error / value) > 0.5:
            warnings.append(f'{name} 的相对标准误差超过 50%，参数不可靠。')
    return {"time": x, "observed": y, "fitted": fitted, "parameters": params,
            "standard_errors": standard_errors, "warnings": warnings,
            "fit_span_ps": float(span), "condition": condition,
            "r_squared": 1 - ss_res / ss_tot if ss_tot else np.nan,
            "rmse": float(np.sqrt(ss_res / len(x)))}


def compare_exponential_models(time: np.ndarray, signal: np.ndarray,
                               start: float, end: float, time_zero: float = 0,
                               irf_fwhm: float = 0) -> list[dict]:
    """Rank 1–3 exponentials by AICc; lower is better, not a physical proof."""
    candidates = []
    for count in (1, 2, 3):
        try:
            result = fit_kinetics(time, signal, f"{count} 指数", start, end,
                                  time_zero, irf_fwhm)
        except ValueError:
            continue
        n = len(result["time"])
        k = 1 + 2 * count
        if n <= k + 1:
            continue
        floor = max(np.finfo(float).eps * float(np.sum(result["observed"] ** 2)), 1e-300)
        sse = max(float(np.sum((result["observed"] - result["fitted"]) ** 2)), floor)
        aicc = n * np.log(sse / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
        candidates.append({"model": f"{count} 指数", "aicc": float(aicc),
                           "r_squared": result["r_squared"], "rmse": result["rmse"]})
    if not candidates:
        raise ValueError("当前范围无法比较指数模型")
    return sorted(candidates, key=lambda item: item["aicc"])


def fit_global(data: TAData, wavelength_start: float, wavelength_end: float,
               time_start: float, time_end: float, count: int,
               time_zero: float = 0, irf_fwhm: float = 0,
               global_search: bool = False) -> dict:
    """Variable-projection global exponential fit with shared lifetimes.

    For fixed lifetimes, the offset and DAS amplitudes are solved exactly by
    linear least squares. Only the lifetimes are optimized nonlinearly.
    """
    from scipy.optimize import differential_evolution, least_squares

    if count not in (1, 2, 3, 4):
        raise ValueError("全局拟合支持 1–4 个指数分量")
    if irf_fwhm < 0:
        raise ValueError("IRF FWHM 不能为负")
    wm = (data.wavelength >= wavelength_start) & (data.wavelength <= wavelength_end)
    tm = (data.time >= (time_start if irf_fwhm else max(time_start, time_zero))) & (data.time <= time_end)
    wavelength = data.wavelength[wm]
    time = data.time[tm]
    signal = data.signal[np.ix_(wm, tm)]
    if len(wavelength) < 2 or len(time) < max(8, 3 * count + 2):
        raise ValueError("全局拟合需要至少两个波长及足够的时间点")
    valid = np.all(np.isfinite(signal), axis=0)
    time, signal = time[valid], signal[:, valid]
    if len(time) < max(8, 3 * count + 2):
        raise ValueError("啁啾矫正后有效时间列不足")
    dt = time - time_zero
    span = time[-1] - time[0]
    minimum = max(float(np.min(np.diff(time))) / 10, 1e-9)
    upper = max(span * 100, minimum * 100)

    def projection(log_taus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        basis = np.column_stack([np.ones_like(dt)] +
                                [(irf_exponential(time, time_zero, irf_fwhm, tau)
                                  if irf_fwhm else np.exp(-dt / tau))
                                 for tau in np.exp(log_taus)])
        coefficients = np.linalg.lstsq(basis, signal.T, rcond=None)[0]
        return basis, coefficients

    initial = np.geomspace(max(span / 100, minimum), max(span, minimum * 10), count)
    def residual(log_taus: np.ndarray) -> np.ndarray:
        basis, coefficients = projection(log_taus)
        return (basis @ coefficients - signal.T).ravel()

    if global_search:
        evolution = differential_evolution(
            lambda p: float(np.sum(residual(p) ** 2)),
            bounds=[(np.log(minimum), np.log(upper))] * count,
            seed=0, maxiter=60, popsize=8, tol=1e-4, polish=False)
        initial = np.exp(evolution.x)
    result = least_squares(residual,
                           np.log(initial), bounds=(np.log(minimum), np.log(upper)),
                           max_nfev=1000)
    if not result.success:
        raise ValueError(f"全局拟合未收敛：{result.message}")
    order = np.argsort(np.exp(result.x))
    lifetimes = np.exp(result.x)[order]
    basis, coefficients = projection(result.x)
    reconstructed = (basis @ coefficients).T
    residual_values = signal - reconstructed
    rss = float(np.sum(residual_values ** 2))
    rmse = float(np.sqrt(np.mean(residual_values ** 2)))
    parameter_count = len(result.x) + coefficients.size
    dof = signal.size - parameter_count
    rank = np.linalg.matrix_rank(result.jac)
    condition = float(np.linalg.cond(result.jac))
    log_errors = np.full(len(result.x), np.nan)
    warnings = []
    if dof > 0 and rank == len(result.x) and condition <= 1e8:
        covariance = np.linalg.pinv(result.jac.T @ result.jac) * rss / dof
        log_errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    else:
        warnings.append("模型病态或参数不可辨识，无法可靠估计共享寿命标准误差。")
    lifetime_errors = (np.exp(result.x) * log_errors)[order]
    for index, (lifetime, error) in enumerate(zip(lifetimes, lifetime_errors), 1):
        if lifetime > span * 10:
            warnings.append(f'τ{index} 超过观测窗口的 10 倍，数值严重缺少约束。')
        elif lifetime > span:
            warnings.append(f'τ{index} 大于观测窗口，尚未观察到完整衰减。')
        if np.isfinite(error) and lifetime and abs(error / lifetime) > 0.5:
            warnings.append(f'τ{index} 的相对标准误差超过 50%，参数不可靠。')
    return {"wavelength": wavelength, "time": time, "lifetimes": lifetimes,
            "lifetime_standard_errors": lifetime_errors, "warnings": warnings,
            "fit_span_ps": float(span), "condition": condition,
            "das": coefficients[1:, :][order], "offset": coefficients[0],
            "observed": signal, "fitted": reconstructed, "rmse": rmse}


def matrix_csv(data: TAData) -> str:
    matrix = np.empty((len(data.wavelength) + 1, len(data.time) + 1))
    matrix[0, 0] = 0
    matrix[0, 1:] = data.time
    matrix[1:, 0] = data.wavelength
    matrix[1:, 1:] = data.signal
    buffer = StringIO()
    np.savetxt(buffer, matrix, delimiter=",", fmt="%.9g")
    return buffer.getvalue()
