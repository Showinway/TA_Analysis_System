"""公式文本（范围表 48、49）：数学定义沿用旧平台 `fit_ui.py`。

`model_formula`、`standard_final_formula`、`mixed_final_formula`、`mixed_group_decomposition`
的公式部分与 `parameter_latex_rows` 逐字沿用旧平台。记录里的参数名已去掉 `_ps` 后缀
（计划 5.5），因此字段匹配同时接受 `tau` 与 `tau_ps`；时间单位取记录，不用全局显示单位。
"""
from __future__ import annotations

import re

import numpy as np

from .errors import ServiceError

GROUP_SPECS = (
    ("background", "常数背景", r"Y_{C}"),
    ("exponential", "指数动力学整体", r"Y_{\mathrm{exp}}"),
    ("stretched", "拉伸指数整体", r"Y_{\mathrm{stretch}}"),
    ("rise_decay", "上升–衰减整体", r"Y_{\mathrm{rise}}"),
    ("oscillation", "独立振荡整体", r"Y_{\mathrm{osc}}"),
    ("modulation", "振荡调制修正整体", r"Y_{\mathrm{mod}}"),
)
MATRIX_MODEL_FORMULA = r"X(\lambda,t)=\sum_j a_j(\lambda)b_j(t;\hat{\theta})"
MATRIX_CAPTION = ("二维矩阵的线性系数 aⱼ(λ) 随波长变化；上表给出共享时间参数，"
                  "各波长系数共同构成拟合结果，不能压缩成一组固定振幅。")
IRF_DEFINITION = r",\quad \mathcal{E}(t;\tau,w)=[H(t)e^{-t/\tau}]*G_{\mathrm{FWHM}=w}(t)"


def number(value) -> str:
    return f"{float(value):.6g}"


def time_text(text: str, unit: str) -> str:
    """同旧平台 `display_units.time_text`：把独立的 ps 记号换成记录的时间单位。"""
    return re.sub(r"(?<![\w])ps(?![\w])", lambda _: unit, text)


def _field(name: str, wanted: str) -> bool:
    return name in (wanted, f"{wanted}_ps")


def _row(values, row_index: int):
    array = np.asarray(values, dtype=float)
    return array if array.ndim == 1 else array[:, row_index]


def _time_parameter(values: dict, component: str, field: str) -> str:
    for key in (f"{component}.{field}", f"{component}.{field}_ps"):
        if key in values:
            return number(values[key])
    raise ServiceError(f"记录缺少参数 {component}.{field}。")


def record_result(record) -> dict:
    """把记录还原成公式与详细结果需要的 result 视图：数组从 `arrays` 取回。"""
    result = dict(record.result)
    for key in ("parameters", "standard_errors", "coefficients", "basis", "observed",
                "fitted", "lifetimes", "lifetime_standard_errors"):
        if key in record.arrays:
            result[key] = record.arrays[key]
    return result


def record_unit(record) -> str:
    return record.result.get("time_unit") or record.model.get("time_unit") or ""


def model_formula(model) -> str:
    """所选模型的数学公式（`fit_ui.model_formula`）。"""
    if isinstance(model, str):
        if "指数" in model and model[0].isdigit():
            count = int(model[0])
            return rf"y(t)=C+\sum_{{i=1}}^{{{count}}}A_i e^{{-(t-t_0)/\tau_i}}"
        if model == "拉伸指数":
            return r"y(t)=C+A\exp\left[-\left((t-t_0)/\tau\right)^\beta\right]"
        if model == "上升-衰减":
            return r"y(t)=C+A\left(1-e^{-(t-t_0)/\tau_r}\right)e^{-(t-t_0)/\tau_d}"
        return str(model)
    exp_count = int(model.get("exp", 0))
    osc_count = int(model.get("osc", 0))
    background = "C+" if model.get("offset") else ""
    extra = []
    if model.get("stretch"):
        extra.append(r"A_s\exp[-((t-t_0)/\tau_s)^\beta]")
    if model.get("rise"):
        extra.append(r"A_r(1-e^{-(t-t_0)/\tau_r})e^{-(t-t_0)/\tau_d}")
    if model.get("composition", "additive") == "modulation":
        selected = ",".join(map(str, model.get("modulated_exp", [])))
        core = rf"\sum_{{i=1}}^{{{exp_count}}}A_i e^{{-(t-t_0)/\tau_i}}"
        modulation = (rf"+\sum_{{i\in\mathcal{{M}}}}A_i e^{{-(t-t_0)/\tau_i}}"
                      rf"\sum_{{q=1}}^{{{osc_count}}}m_{{iq}}e^{{-(t-t_0)/T_{{2,q}}}}"
                      rf"\cos(2\pi(t-t_0)/T_q+\phi_{{iq}}),\quad "
                      rf"\mathcal{{M}}=\{{{selected}\}}")
        if model.get("independent_osc"):
            modulation += (rf"+\sum_{{q=1}}^{{{osc_count}}}B_qe^{{-(t-t_0)/T_{{2,q}}}}"
                           rf"\cos(2\pi(t-t_0)/T_q+\psi_q)")
        terms = [core + modulation] if exp_count else []
    else:
        terms = ([rf"\sum_{{i=1}}^{{{exp_count}}}A_i e^{{-(t-t_0)/\tau_i}}"]
                 if exp_count else [])
        if osc_count:
            terms.append(rf"\sum_{{q=1}}^{{{osc_count}}}B_qe^{{-(t-t_0)/T_{{2,q}}}}"
                         rf"\cos(2\pi(t-t_0)/T_q+\phi_q)")
    terms.extend(extra)
    return "y(t)=" + background + "+".join(terms)


def standard_final_formula(model, parameters: dict, *, time_zero=0, irf_fwhm=0) -> str:
    """标准单曲线拟合代入参数后的公式（`fit_ui.standard_final_formula`）。"""
    offset = number(parameters.get("offset", 0))
    if model in {"拉伸指数", "上升-衰减"}:
        amplitude = number(parameters["amplitude"])
        if model == "拉伸指数":
            body = (rf"{offset}+({amplitude})"
                    rf"\exp[-(\Delta t/{number(parameters['tau'])})^{{{number(parameters['beta'])}}}]")
        else:
            body = (rf"{offset}+({amplitude})"
                    rf"(1-e^{{-\Delta t/{number(parameters['tau_rise'])}}})"
                    rf"e^{{-\Delta t/{number(parameters['tau_decay'])}}}")
    else:
        terms = []
        for index in range(1, int(model[0]) + 1):
            amplitude_value = float(parameters[f"amplitude_{index}"])
            sign = "+" if amplitude_value >= 0 else "-"
            amplitude = number(abs(amplitude_value))
            tau = number(parameters[f"tau_{index}"])
            if irf_fwhm > 0:
                terms.append(rf"{sign}{amplitude}\mathcal{{E}}(t-{number(time_zero)};{tau},"
                             rf"{number(irf_fwhm)})")
            else:
                terms.append(rf"{sign}{amplitude}e^{{-\Delta t/{tau}}}")
        body = offset + "".join(terms)
    definition = rf"\Delta t=\max(t-({number(time_zero)}),0)"
    if irf_fwhm > 0 and model[0].isdigit():
        definition += IRF_DEFINITION
    return rf"y(t)={body},\qquad {definition}"


def mixed_final_formula(result: dict, row_index: int = 0, *, unit: str = "ps") -> str:
    """组合模型代入参数后的完整公式（`fit_ui.mixed_final_formula`）。"""
    config = result["config"]
    values = dict(zip(result["names"], map(float, result["parameters"])))
    coefficients = _row(result["coefficients"], row_index)
    dt = r"\Delta t"

    terms = []
    for label, coefficient in zip(result["labels"], coefficients):
        coefficient_value = float(coefficient)
        coefficient = number(abs(coefficient_value))
        if label == "offset":
            terms.append(number(coefficient_value))
            continue
        if re.fullmatch(r"exp\d+", label):
            if config["irf"] > 0:
                function = (rf"\mathcal{{E}}(t-t_0;{_time_parameter(values, label, 'tau')},"
                            rf"{number(config['irf'])})")
            else:
                function = rf"e^{{-{dt}/{_time_parameter(values, label, 'tau')}}}"
        elif re.fullmatch(r"stretch\d+", label):
            function = (rf"\exp[-({dt}/{_time_parameter(values, label, 'tau')})^"
                        rf"{{{_time_parameter(values, label, 'beta')}}}]")
        elif re.fullmatch(r"rise\d+", label):
            function = (rf"(1-e^{{-{dt}/{_time_parameter(values, label, 'rise')}}})"
                        rf"e^{{-{dt}/{_time_parameter(values, label, 'decay')}}}")
        else:
            modulation = re.fullmatch(r"exp(\d+)×osc(\d+)\.(cos|sin)", label)
            oscillation = re.fullmatch(r"osc(\d+)\.(cos|sin)", label)
            if modulation:
                exp_index, osc_index, trig = modulation.groups()
                function = (rf"e^{{-{dt}/{_time_parameter(values, 'exp' + exp_index, 'tau')}}}"
                            rf"e^{{-{dt}/{_time_parameter(values, 'osc' + osc_index, 'damping')}}}"
                            rf"\{trig}(2\pi {dt}/"
                            rf"{_time_parameter(values, 'osc' + osc_index, 'period')})")
            elif oscillation:
                osc_index, trig = oscillation.groups()
                function = (rf"e^{{-{dt}/{_time_parameter(values, 'osc' + osc_index, 'damping')}}}"
                            rf"\{trig}(2\pi {dt}/"
                            rf"{_time_parameter(values, 'osc' + osc_index, 'period')})")
            else:
                function = rf"\mathrm{{{label}}}({dt})"
        sign = "+" if coefficient_value >= 0 else "-"
        causal = "" if (re.fullmatch(r"exp\d+", label) and config["irf"] > 0) else "H(t-t_0)"
        terms.append(rf"{sign}{coefficient}{causal}{function}")
    definition = time_text(rf"t_0={number(config['t0'])}\,\mathrm{{ps}},"
                           rf"\quad {dt}=\max(t-t_0,0)", unit)
    if config["irf"] > 0:
        definition += IRF_DEFINITION
    return rf"y(t)={''.join(terms)},\qquad {definition}"


def mixed_group_formulas(result: dict, row_index: int = 0, *, unit: str = "ps") -> list[dict]:
    """各物理功能模块的公式（`fit_ui.mixed_group_decomposition` 的公式部分）。"""
    config = result["config"]
    parameter_values = dict(zip(result["names"], map(float, result["parameters"])))
    coefficients = _row(result["coefficients"], row_index)
    dt = r"\Delta t"

    def expression(label: str):
        if label == "offset":
            return "background", ""
        if re.fullmatch(r"exp\d+", label):
            if config["irf"] > 0:
                return "exponential", (rf"\mathcal{{E}}(t-t_0;"
                                       rf"{_time_parameter(parameter_values, label, 'tau')},"
                                       rf"{number(config['irf'])})")
            return "exponential", rf"H(t-t_0)e^{{-{dt}/{_time_parameter(parameter_values, label, 'tau')}}}"
        if re.fullmatch(r"stretch\d+", label):
            return "stretched", (rf"H(t-t_0)\exp[-({dt}/"
                                 rf"{_time_parameter(parameter_values, label, 'tau')})^"
                                 rf"{{{_time_parameter(parameter_values, label, 'beta')}}}]")
        if re.fullmatch(r"rise\d+", label):
            return "rise_decay", (rf"H(t-t_0)(1-e^{{-{dt}/"
                                  rf"{_time_parameter(parameter_values, label, 'rise')}}})"
                                  rf"e^{{-{dt}/{_time_parameter(parameter_values, label, 'decay')}}}")
        modulation = re.fullmatch(r"exp(\d+)×osc(\d+)\.(cos|sin)", label)
        oscillation = re.fullmatch(r"osc(\d+)\.(cos|sin)", label)
        if modulation:
            exp_index, osc_index, trig = modulation.groups()
            return "modulation", (
                rf"H(t-t_0)e^{{-{dt}/{_time_parameter(parameter_values, 'exp' + exp_index, 'tau')}}}"
                rf"e^{{-{dt}/{_time_parameter(parameter_values, 'osc' + osc_index, 'damping')}}}"
                rf"\{trig}(2\pi {dt}/"
                rf"{_time_parameter(parameter_values, 'osc' + osc_index, 'period')})")
        if oscillation:
            osc_index, trig = oscillation.groups()
            return "oscillation", (
                rf"H(t-t_0)e^{{-{dt}/{_time_parameter(parameter_values, 'osc' + osc_index, 'damping')}}}"
                rf"\{trig}(2\pi {dt}/"
                rf"{_time_parameter(parameter_values, 'osc' + osc_index, 'period')})")
        return "exponential", rf"\mathrm{{{label}}}({dt})"

    grouped: dict[str, list[str]] = {}
    for label, coefficient_value in zip(result["labels"], coefficients):
        group_key, term = expression(str(label))
        coefficient_value = float(coefficient_value)
        if label == "offset":
            grouped.setdefault(group_key, []).append(number(coefficient_value))
        else:
            sign = "+" if coefficient_value >= 0 else "-"
            grouped.setdefault(group_key, []).append(
                rf"{sign}{number(abs(coefficient_value))}{term}")

    components = []
    for group_key, label, symbol in GROUP_SPECS:
        if group_key not in grouped:
            continue
        terms = "".join(grouped[group_key])
        if terms.startswith("+"):
            terms = terms[1:]
        definitions = []
        if group_key in {"exponential", "modulation"}:
            definitions.extend(
                time_text(rf"\tau_{{{re.search(r'\d+', name).group()}}}={number(value)}"
                          rf"\,\mathrm{{ps}}", unit)
                for name, value in parameter_values.items()
                if re.fullmatch(r"exp\d+\.tau(_ps)?", name))
        if group_key in {"oscillation", "modulation"}:
            for name, value in parameter_values.items():
                match = re.fullmatch(r"osc(\d+)\.(damping|period)(_ps)?", name)
                if not match:
                    continue
                index, field = match.group(1), match.group(2)
                parameter = rf"T_{{2,{index}}}" if field == "damping" else rf"T_{{{index}}}"
                definitions.append(time_text(rf"{parameter}={number(value)}\,\mathrm{{ps}}", unit))
        formula = rf"{symbol}(t)={terms}"
        if definitions:
            formula += r",\qquad " + r",\ ".join(definitions)
        components.append({"key": group_key, "label": label, "formula": formula})
    return components


def parameter_latex_rows(parameters: dict, *, unit: str = "ps") -> list[str]:
    """内部参数名译成可读公式行（`fit_ui.parameter_latex_rows`）。"""
    rows = []
    for name, value in parameters.items():
        parts = str(name).split(".")
        component = parts[0]
        field = parts[-1]
        index = "".join(character for character in component if character.isdigit()) or "1"
        if component.startswith("exp") and _field(field, "tau"):
            symbol, suffix = rf"\tau_{{{index}}}", time_text(r"\,\mathrm{ps}", unit)
        elif component.startswith("osc") and _field(field, "damping"):
            symbol, suffix = rf"T_{{2,{index}}}", time_text(r"\,\mathrm{ps}", unit)
        elif component.startswith("osc") and _field(field, "period"):
            symbol, suffix = rf"T_{{{index}}}", time_text(r"\,\mathrm{ps}", unit)
        elif _field(field, "tau"):
            symbol, suffix = r"\tau", time_text(r"\,\mathrm{ps}", unit)
        elif _field(field, "tau_rise"):
            symbol, suffix = r"\tau_{\mathrm{rise}}", time_text(r"\,\mathrm{ps}", unit)
        elif _field(field, "tau_decay"):
            symbol, suffix = r"\tau_{\mathrm{decay}}", time_text(r"\,\mathrm{ps}", unit)
        elif field == "beta":
            symbol, suffix = r"\beta", ""
        else:
            symbol, suffix = rf"\mathrm{{{name.replace('_', r'\_')}}}", ""
        rows.append(rf"{symbol}={float(value):.5g}{suffix}")
    return rows


def global_model_formula(irf: float) -> str:
    """完整二维模型公式（旧平台全局拟合块）。"""
    if irf > 0:
        return (r"X(\lambda,t)=C(\lambda)+\sum_i "
                r"\mathrm{DAS}_i(\lambda)\mathcal{E}(t-t_0;\tau_i,w)")
    return (r"X(\lambda,t)=C(\lambda)+\sum_i "
            r"\mathrm{DAS}_i(\lambda)e^{-\Delta t/\tau_i}")


def global_final_formula(lifetimes, *, time_zero=0.0, irf=0.0) -> str:
    """代入共享寿命后的二维公式（旧平台全局拟合块）。"""
    terms = []
    for index, lifetime in enumerate(lifetimes, 1):
        if irf > 0:
            terms.append(rf"+\mathrm{{DAS}}_{index}(\lambda)\mathcal{{E}}"
                         rf"(t-t_0;{number(lifetime)},{number(irf)})")
        else:
            terms.append(rf"+\mathrm{{DAS}}_{index}(\lambda)e^{{-\Delta t/{number(lifetime)}}}")
    return (rf"X(\lambda,t)=C(\lambda){''.join(terms)},\qquad "
            rf"\Delta t=\max(t-({number(time_zero)}),0)")


def record_formulas(record, row_index: int = 0) -> list[dict]:
    """选中记录的公式清单：标题与 LaTeX 源码，全部取自记录本身。"""
    unit = record_unit(record)
    result = record_result(record)
    if record.engine == "kinetics":
        model = record.model["model"]
        return [
            {"title": "所用模型公式", "latex": model_formula(model)},
            {"title": "代入拟合参数后的完整公式",
             "latex": standard_final_formula(
                 model, result["parameters"],
                 time_zero=record.model.get("time_zero", 0),
                 irf_fwhm=record.model.get("irf", 0))},
        ]
    if record.engine == "global":
        return [
            {"title": "完整二维模型公式",
             "latex": global_model_formula(float(record.model.get("irf", 0)))},
            {"title": "代入共享寿命后的二维公式",
             "latex": global_final_formula(
                 np.asarray(result["lifetimes"], dtype=float).reshape(-1),
                 time_zero=record.model.get("time_zero", 0),
                 irf=record.model.get("irf", 0))},
        ]
    if not record.curve_ids:
        parameters = dict(zip(result["names"], map(float, result["parameters"])))
        items = [{"title": "二维组合模型参数", "latex": line}
                 for line in parameter_latex_rows(parameters, unit=unit)]
        items.append({"title": "完整二维模型公式", "latex": MATRIX_MODEL_FORMULA})
        return items
    items = [
        {"title": "所用模型公式", "latex": model_formula(result["config"])},
        {"title": "代入拟合参数后的完整公式",
         "latex": mixed_final_formula(result, row_index, unit=unit)},
    ]
    items.extend({"title": f"模块公式 · {item['label']}", "latex": item["formula"]}
                 for item in mixed_group_formulas(result, row_index, unit=unit))
    return items
