"""后台拟合：每次请求一个 `FitJob`，结果只属于这次请求。

线程只写自己任务里的结果，主线程用 `QTimer` 轮询取回，不走跨线程信号。
旧任务的晚到结果留在旧任务对象里，不会写进新任务；
主窗口再用令牌比对，取消或切换数据后的结果一律丢弃。
取消只在计算步骤之间生效（`run_fit` 是单次调用），开始前与结束后各检查一次。
"""
from __future__ import annotations

import threading


class FitJob:
    def __init__(self, function):
        self.cancel = threading.Event()
        self.result = None
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, args=(function,), daemon=True)
        self.thread.start()

    def _run(self, function) -> None:
        if self.cancel.is_set():
            return
        try:
            self.result = function()
        except Exception as exc:  # noqa: BLE001 - 逻辑层与数值层的异常都要回到界面
            self.error = str(exc)
            return
        if self.cancel.is_set():
            self.result = None

    def running(self) -> bool:
        return self.thread.is_alive()

    def take(self):
        """取回结果；仍在运行返回 None。"""
        if self.running():
            return None
        outcome, error = self.result, self.error
        self.result, self.error = None, None
        return outcome, error


class FitRunner:
    def __init__(self):
        self.job: FitJob | None = None

    def start(self, function) -> FitJob:
        self.job = FitJob(function)
        return self.job

    def running(self) -> bool:
        return self.job is not None and self.job.running()

    def take(self):
        return None if self.job is None else self.job.take()
