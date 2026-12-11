"""时间单位的推断与确认（计划 5.5）。

启发式只是提示：误判会让所有寿命差一个换算倍数，而曲线形状、残差与 R² 毫无异常。
因此推断必须连同依据交给用户确认，不得静默采用。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.analysis import TAData

# 初始参考范围，需用真实数据校准后才能作为判据
REFERENCE = {
    "fs": {"span": (100.0, 10000.0), "step": (5.0, 50.0)},
    "ps": {"span": (1.0, 5000.0), "step": (0.05, 1.0)},
    "ns": {"span": (0.5, 500.0), "step": (0.01, 0.1)},
}


@dataclass(frozen=True)
class UnitProposal:
    unit: str | None
    source: str
    confirmed: bool
    evidence: dict = field(default_factory=dict)
    note: str = ""


def _time_axis(data):
    if isinstance(data, TAData):
        return data.time
    return data.axis if data.kind == "kinetics" else None


def _describe(axis: np.ndarray) -> dict:
    span = float(axis[-1] - axis[0])
    step = float(np.median(np.diff(axis)))
    candidates = [{
        "unit": unit,
        "span_match": reference["span"][0] <= span <= reference["span"][1],
        "step_match": reference["step"][0] <= step <= reference["step"][1],
    } for unit, reference in REFERENCE.items()]
    return {
        "time_min": float(axis[0]),
        "time_max": float(axis[-1]),
        "span": span,
        "median_step": step,
        "points": int(len(axis)),
        "candidates": candidates,
        "reference_note": "参考范围为初始值，需用真实数据校准",
    }


def propose_time_unit(data, *, declared: str | None = None,
                      group: str | None = None) -> UnitProposal:
    axis = _time_axis(data)
    if axis is None:
        return UnitProposal(None, "not_applicable", True, {"family": "spectrum"},
                            "光谱曲线没有时间轴")
    evidence = _describe(axis)
    if declared:
        evidence["declared"] = declared
        return UnitProposal(declared, "file", True, evidence, "单位来自文件声明")
    if group:
        evidence["group_unit"] = group
        return UnitProposal(group, "group", True, evidence, "沿用同组文件已确认的单位")
    matched = [item["unit"] for item in evidence["candidates"]
               if item["span_match"] and item["step_match"]]
    evidence["matched"] = matched
    unit = matched[0] if len(matched) == 1 else None
    return UnitProposal(unit, "heuristic", False, evidence,
                        "启发式仅为提示，需用户确认；不得静默采用")
