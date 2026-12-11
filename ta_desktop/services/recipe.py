"""数据集级配方与啁啾编辑：构造候选数据集并验证，不改动原对象。

界面只拿得到"已验证能处理"的候选；真正替换与撤销由主窗口的撤销栈负责。
配方与啁啾都属于数据集：改它们会让引用该数据集的拟合记录过期，但记录自带的快照不变。
"""
from __future__ import annotations

import copy
from dataclasses import replace

from ..project import ProjectError, RecipeStep, apply_recipe, set_chirp
from .errors import ServiceError

STEP_LABELS = {
    "time_shift": "时间零点平移",
    "pump_scatter": "泵散射校正",
    "background": "扣除零点前背景",
    "cnr": "相关噪声去除（CNR）",
    "median": "二维中值滤波",
    "chirp": "啁啾矫正",
    "smooth": "高斯平滑",
    "sign_flip": "指定时间后翻转信号",
    "wavelength": "波长区间处理",
}
CHIRP_DEGREES = {"线性插值": 0, "二次多项式": 2, "三次多项式": 3}


def step_text(step) -> str:
    params = "，".join(f"{key}={value:g}" if isinstance(value, (int, float))
                       else f"{key}={value}" for key, value in step.params.items())
    return STEP_LABELS[step.kind] + (f"（{params}）" if params else "")


def _validated(dataset, recipe, chirp):
    candidate = replace(dataset, recipe=recipe, chirp=chirp)
    try:
        apply_recipe(candidate)
    except (ProjectError, ValueError, KeyError, TypeError) as exc:
        raise ServiceError(f"配方无法应用：{exc}") from exc
    return candidate


def with_steps(dataset, steps):
    """换成给定步骤（同类步骤只保留一个），返回验证过的候选数据集。"""
    recipe = copy.deepcopy(dataset.recipe)
    recipe.steps = []
    for step in steps:
        recipe.add(RecipeStep(step.kind, dict(step.params)))
    return _validated(dataset, recipe, dataset.chirp)


def step_added(dataset, kind: str, params: dict):
    if kind not in STEP_LABELS:
        raise ServiceError(f"未知配方步骤：{kind}")
    steps = [step for step in dataset.recipe.steps if step.kind != kind]
    steps.append(RecipeStep(kind, params))
    return with_steps(dataset, steps)


def step_removed(dataset, kind: str):
    return with_steps(dataset, [step for step in dataset.recipe.steps if step.kind != kind])


def with_chirp(dataset, text: str | None, degree: int = 0):
    """设置啁啾点与插值方式并同步啁啾步骤；text 为 None 表示清除啁啾。"""
    recipe = copy.deepcopy(dataset.recipe)
    recipe.steps = [step for step in recipe.steps if step.kind != "chirp"]
    if text is None:
        recipe.chirp_text = recipe.chirp_sha256 = None
        recipe.chirp_degree = 0
        return _validated(dataset, recipe, None)
    recipe.steps.append(RecipeStep("chirp", {}))
    candidate = replace(dataset, recipe=recipe)
    try:
        set_chirp(candidate, text.encode("utf-8"), degree)
    except ProjectError as exc:
        raise ServiceError(str(exc)) from exc
    return _validated(dataset, recipe, candidate.chirp)
