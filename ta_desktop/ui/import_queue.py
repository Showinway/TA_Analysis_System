"""Non-blocking file imports reusing the existing parser and task runner."""
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QProgressBar, QPushButton, QHBoxLayout, QInputDialog, QMessageBox, QWidget
from .fit_worker import FitRunner
from ..project import import_dataset, ensure_trace_curves
from ..core.analysis import import_group_key
from ..core.display_units import TIME_TO_PS

class ImportQueue:

    def __init__(self, window):
        self.window = window
        self.runner = FitRunner()
        self.timer = QTimer(window)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.poll)
        self.box = QWidget()
        layout = QHBoxLayout(self.box)
        layout.setContentsMargins(0, 0, 0, 0)
        self.progress = QProgressBar()
        self.cancel = QPushButton('取消')
        self.cancel.clicked.connect(self.stop)
        layout.addWidget(self.progress, 1)
        layout.addWidget(self.cancel)
        browser = window.tree.parentWidget()
        browser.layout().insertWidget(browser.layout().indexOf(window.tree), self.box)
        self.box.hide()
        self.active = False

    def start(self, names):
        if self.active:
            return
        self.paths = [Path(name) for name in names]
        self.total = len(self.paths)
        self.finished = 0
        self.imported = []
        self.failures = []
        self.units = {}
        self.cancelled = False
        self.project_id = self.window.project.project_id
        self.active = True
        self.progress.setRange(0, self.total)
        self.progress.setValue(0)
        self.box.show()
        self.cancel.setEnabled(True)
        for action in (self.window.import_action, self.window.new_action, self.window.open_action):
            action.setEnabled(False)
        self.window.state_label.setText(f'将处理 {self.total} 个文件')
        self.next()

    def next(self):
        if self.cancelled or not self.paths or self.project_id != self.window.project.project_id:
            self.finish()
            return
        self.current = self.paths.pop(0)
        path = self.current
        self.group = import_group_key(path.name)
        unit = self.units.get(self.group)
        self.window.state_label.setText(f'{self.finished}/{self.total} {path.name}')
        self.runner.start(lambda: import_dataset(path.read_bytes(), path.name, group_unit=unit))
        self.timer.start()

    def stop(self):
        self.cancelled = True
        self.cancel.setEnabled(False)
        if not self.runner.running():
            self.finish()

    def poll(self):
        if self.runner.running():
            return
        self.timer.stop()
        taken = self.runner.take()
        if self.cancelled or self.project_id != self.window.project.project_id:
            self.finish()
            return
        dataset, error = taken
        if error:
            self.failures.append(f'{self.current.name}：{error}')
        else:
            if dataset.family != 'spectrum' and (not dataset.unit_confirmed):
                units = list(TIME_TO_PS)
                default = units.index(dataset.time_unit) if dataset.time_unit in units else 0
                from .main_window import _UNIT_SOURCES
                source = _UNIT_SOURCES.get(dataset.unit_source, '未确认')
                unit, ok = QInputDialog.getItem(self.window, '确认时间单位', f'{self.current.name}\n时间单位（当前来源：{source}）：', units, default, False)
                if not ok:
                    dataset = None
                else:
                    dataset.confirm_time_unit(unit)
            if dataset is not None:
                if dataset.family != 'spectrum':
                    self.units[self.group] = dataset.time_unit
                dataset.provenance.update(group=self.group, source_path=str(self.current.resolve()))
                self.window.project.datasets[dataset.dataset_id] = dataset
                self.imported.append(dataset)
        self.finished += 1
        self.progress.setValue(self.finished)
        self.next()

    def finish(self):
        if not self.active:
            return
        self.active = False
        self.timer.stop()
        self.box.hide()
        for action in (self.window.import_action, self.window.new_action, self.window.open_action):
            action.setEnabled(True)
        if self.imported:
            ensure_trace_curves(self.window.project)
            self.window.select_dataset(self.imported[-1])
            self.window.mark_dirty()
        self.window.state_label.setProperty('statusRole', 'error' if self.failures else '')
        self.window.state_label.style().unpolish(self.window.state_label)
        self.window.state_label.style().polish(self.window.state_label)
        self.window.state_label.setText(f'已导入 {len(self.imported)} 个数据集。' + (f' {len(self.failures)} 项失败' if self.failures else '') + (' 已取消' if self.cancelled else ''))
        if self.failures:
            QMessageBox.warning(self.window, '导入失败', '\n'.join(self.failures))
