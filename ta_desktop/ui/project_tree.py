"""Experiment-semantic project tree using filenames and explicit provenance only."""
import re
from pathlib import Path
from PySide6.QtCore import Qt, QSize, QSignalBlocker
from PySide6.QtGui import QColor, QBrush, QPixmap, QPainter, QIcon, QPen
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QStyledItemDelegate, QTreeWidgetItem
from .theme import font, number, token, data_color
from ..core.analysis import import_group_key
KEY_ROLE = Qt.ItemDataRole.UserRole + 1
FILES_ROLE = Qt.ItemDataRole.UserRole + 2

def experiment_identity(dataset):
    metadata = dataset.provenance
    manual_group = metadata.get('group')
    sample = metadata.get('sample') or metadata.get('sample_name') or (manual_group if manual_group and manual_group != import_group_key(dataset.source_filename) else None)
    condition = metadata.get('condition') or metadata.get('experiment_condition')
    stem = Path(dataset.source_filename).stem
    match = re.match('(?i)^(?:UV|EOS|TA)[-_ ]+(.*?)[-_ ]+(ex\\d.*)$', stem)
    if match:
        sample = sample or match[1].strip('-_ ')
        raw = re.sub('(?i)(?:[-_ ]+(?:spe|kin|spectrum|kinetics)|_scan\\d+)$', '', match[2])
        condition = condition or raw
    return (str(sample or '未分类样品'), str(condition or '未分类条件'))

class TreeDelegate(QStyledItemDelegate):

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        size.setHeight(round(number('tree-row-height')))
        return size

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        from PySide6.QtWidgets import QStyle
        if option.state & QStyle.StateFlag.State_HasFocus and index.column() == 0:
            painter.save()
            painter.setPen(QPen(QColor(token('color-focus')), number('border-width-md')))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(option.rect.adjusted(1, 1, -1, -1))
            painter.restore()

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.font = font('aux', mono=True) if index.column() == 1 else font()

class ProjectTree:

    def __init__(self, window):
        self.window = window
        self.tree = window.tree
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(['对象', ''])
        self.tree.setIndentation(round(number('tree-indent')))
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.tree.setItemDelegate(TreeDelegate(self.tree))
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.tree.setColumnWidth(1, 48)
        self.tree.itemChanged.connect(self.check_changed)
        self.tree.itemExpanded.connect(lambda item: self.expansion(item, True))
        self.tree.itemCollapsed.connect(lambda item: self.expansion(item, False))
        self.tree.itemSelectionChanged.connect(self.update_count)
        self.items = []

    def expansion(self, item, expanded):
        key = item.data(0, KEY_ROLE)
        if key:
            self.window.project.view.layout.setdefault('tree_expansion', {})[key] = expanded

    def update_count(self):
        selected = self.window.project.view.selection.get('operation_files', [])
        highlighted = len(self.tree.selectedItems())
        count = len(selected) if selected else highlighted
        self.window.tree_selection_label.setText(f'已选 {count} 项' if count > 1 or selected else '')
        self.window.tree_selection_label.setVisible(bool(count > 1 or selected))

    def check_changed(self, item, column):
        if column or not item.data(0, FILES_ROLE):
            return
        selected = set(self.window.project.view.selection.get('operation_files', []))
        ids = set(item.data(0, FILES_ROLE))
        if item.checkState(0) == Qt.CheckState.Unchecked:
            selected -= ids
        else:
            selected |= ids
        self.window.project.view.selection['operation_files'] = sorted(selected)
        with QSignalBlocker(self.tree):
            for node in self.items:
                ids = set(node.data(0, FILES_ROLE) or [])
                if not ids:
                    continue
                checked = len(ids & selected)
                node.setCheckState(0, Qt.CheckState.Checked if checked == len(ids) else Qt.CheckState.Unchecked if not checked else Qt.CheckState.PartiallyChecked)
        view = self.window.project.view
        view.compare_files = [key for key in selected if self.window.project.datasets[key].family == 'matrix']
        self.window.compare_view.update(self.window._compare_candidates(), view, self.window._compare_unit())
        self.window.state_label.setText(f'将处理 {len(selected)} 个文件')
        self.window._display_dirty()
        self.update_count()

    def rebuild(self):
        w = self.window
        expansion = w.project.view.layout.setdefault('tree_expansion', {})
        selected = set(w.project.view.selection.get('operation_files', [])) & set(w.project.datasets)
        w.project.view.selection['operation_files'] = sorted(selected)
        active = {item.data(0, KEY_ROLE) for item in self.tree.selectedItems()}
        self.items = []
        with QSignalBlocker(self.tree):
            self.tree.clear()

            def node(parent, title, kind, key, ids=(), object_id=None):
                item = QTreeWidgetItem([title, str(len(set(ids))) if kind in ('project', 'sample', 'condition') else ''])
                if parent is None:
                    self.tree.addTopLevelItem(item)
                else:
                    parent.addChild(item)
                item.setData(0, Qt.ItemDataRole.UserRole, (kind, object_id or key))
                item.setData(0, KEY_ROLE, key)
                item.setData(0, FILES_ROLE, list(ids))
                item.setToolTip(0, title)
                item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                item.setForeground(1, QBrush(QColor(token('tree-count-color'))))
                if kind in ('project', 'sample', 'condition') and not ids:
                    item.setForeground(0, QBrush(QColor(token('color-text-muted'))))
                item.setFont(1, font('aux', mono=True))
                if ids:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    checked = len(selected & set(ids))
                    item.setCheckState(0, Qt.CheckState.Checked if checked == len(set(ids)) else Qt.CheckState.PartiallyChecked if checked else Qt.CheckState.Unchecked)
                if kind in ('dataset', 'curve', 'record'):
                    item.setForeground(0, QBrush(QColor(data_color(w, object_id or key))))
                item.setExpanded(expansion.get(key, kind in ('project', 'sample')))
                item.setSelected(key in active)
                self.items.append(item)
                return item
            all_ids = list(w.project.datasets)
            project = node(None, w.path.stem if w.path else '未命名', 'project', 'project', all_ids)
            groups = {}
            for dataset in w.project.datasets.values():
                sample, condition = experiment_identity(dataset)
                groups.setdefault(sample, {}).setdefault(condition, []).append(dataset)
            for sample, conditions in groups.items():
                ids = [d.dataset_id for group in conditions.values() for d in group]
                sample_node = node(project, sample, 'sample', 'sample:' + sample, ids)
                for condition, datasets in conditions.items():
                    key = 'condition:' + sample + '|' + condition
                    condition_node = node(sample_node, condition, 'condition', key, [d.dataset_id for d in datasets])
                    for dataset in datasets:
                        key = dataset.dataset_id
                        title = dataset.provenance.get('display_name') or dataset.source_filename
                        item = node(condition_node, title, 'dataset', 'dataset:' + key, [key], key)
                        path = dataset.provenance.get('source_path', dataset.source_filename)
                        state = '已处理' if dataset.recipe.steps else '未处理'
                        item.setToolTip(0, f'{path}\n{state}\n样品：{sample}\n实验条件：{condition}')
                        image = QPixmap(16, 16)
                        image.fill(Qt.GlobalColor.transparent)
                        painter = QPainter(image)
                        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QColor(token('data-color-3' if dataset.recipe.steps else 'color-text-muted')))
                        painter.drawEllipse(4, 4, 8, 8)
                        painter.end()
                        item.setIcon(0, QIcon(image))
                        curves = {}
                        for curve in w.project.curves.values():
                            if curve.dataset_id == key:
                                curves[curve.curve_id] = node(item, curve.label or curve.spec().label, 'curve', 'curve:' + curve.curve_id, object_id=curve.curve_id)
                        for record in w.project.records.values():
                            if record.dataset_id == key:
                                parent = curves.get(record.curve_ids[0], item) if len(record.curve_ids) == 1 else item
                                node(parent, '拟合 ' + str(record.model.get('model', record.engine)), 'record', 'record:' + record.record_id, object_id=record.record_id)
        self.update_count()
