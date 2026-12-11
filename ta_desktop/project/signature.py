"""输入签名（计划 5.4）。

签名只由内容与设置决定：原始内容摘要、单位、有效配方与校准输入、曲线定义、
排除点与模型设置。不含文件名、时间戳与任何进程相关哈希，因此重开应用后保持一致，
移动光标或切换显示也不会改变它。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def canonical(value) -> str:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def input_signature(dataset, curves, excluded_points, model) -> str:
    payload = {
        "content": dataset.content_sha256,
        "time_unit": dataset.time_unit,
        "signal_unit": dataset.signal_unit,
        "chirp": dataset.recipe.chirp_sha256,
        "chirp_degree": dataset.recipe.chirp_degree,
        "recipe": [{"kind": step.kind, "params": step.params}
                   for step in dataset.recipe.ordered()],
        "curves": [{"dataset": curve.dataset_id, "start": curve.start,
                    "end": curve.end, "unit": curve.unit} for curve in curves],
        "excluded": sorted(int(index) for index in excluded_points),
        "model": model,
    }
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def record_is_current(dataset, curves, record) -> bool:
    return input_signature(dataset, curves, record.excluded_points,
                           record.model) == record.input_signature
