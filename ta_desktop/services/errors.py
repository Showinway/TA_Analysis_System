"""逻辑层统一错误类型（计划 3.3）。

旧平台只捕获 `ValueError`，`LinAlgError` 与 scipy 内部异常会直接冒到界面。
逻辑层的入口一律把数值异常收敛为 `ServiceError`；它继承 `ValueError`，
因此沿用 `except ValueError` 的调用方不会被破坏。
"""


class ServiceError(ValueError):
    """逻辑层对外的唯一错误类型。"""
