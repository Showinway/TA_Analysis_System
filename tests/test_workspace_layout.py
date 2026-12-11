"""Focused checks for task controls, curve styling and linked heatmap layout."""
import tempfile
import numpy as np
from unittest.mock import patch
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollArea, QMessageBox
from pathlib import Path
from PySide6.QtWidgets import QApplication
from ta_desktop.ui.main_window import MainWindow
from tests.test_finishing import _dataset

def check_workspace():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    dataset = _dataset("matrix", "matrix")
    window.project.datasets[dataset.dataset_id] = dataset
    window.select_dataset(dataset)
    window.show()
    app.processEvents()
    assert window.parameter_tabs.count() == 5
    assert window.spectrum_view.preview_section.isChecked()
    assert window.kinetics_view.preview_section.isChecked()
    assert window.kinetics_view.preview_time_plot.isHidden()
    assert window.kinetics_view.preview_time.isHidden()
    assert window.chart_settings.isAncestorOf(window.appearance_panel)
    assert not window.new_action.icon().isNull()
    for index in range(7):
        assert not window.tabs.tabIcon(index).isNull()
    window.show_appearance()
    assert window.chart_settings.isChecked()
    window.appearance_panel.font_ticks.setValue(15)
    assert window.project.view.appearance["font_ticks"] == 15
    window.appearance_panel.image_format.setCurrentText("SVG")
    assert window.project.view.appearance["image_format"] == "SVG"
    window.chart_settings.setChecked(False)
    assert window.map_axis_combo.currentText() == "linear"
    assert window.map_axis_combo.itemText(1) == "logestic"
    assert window.analysis_parameters.count() == 7
    for index in range(7):
        window.tabs.setCurrentIndex(index)
        assert window.analysis_parameters.currentIndex() == index
    for index in (1, 2, 3, 4, 0):
        window.parameter_tabs.setCurrentIndex(index)
        app.processEvents()
    window.tabs.setCurrentIndex(4)
    view = window.kinetics_view
    for start, end in ((480., 490.), (500., 510.)):
        window.start_spin.setValue(start)
        window.end_spin.setValue(end)
        window.add_curve()
    assert len(window._dataset_curves()) == 2
    window._apply_appearance({})
    items = view.plot.listDataItems()
    assert len(items) == 2
    assert items[0].opts["pen"].color() != items[1].opts["pen"].color()
    assert view.plot.backgroundBrush().color().name() == "#ffffff"
    window.map_quality_combo.setCurrentText("平滑")
    assert window.heatmap.image.property("smoothDisplay")
    assert window.heatmap.grid is not None
    # Raster interpolation must change rendered pixels while preserving extraction data.
    window.tabs.setCurrentIndex(0)
    window.map_quality_combo.setCurrentText("原始像素")
    app.processEvents()
    raw = window.heatmap.grid.signal.copy()
    before = window.heatmap.grab().toImage()
    window.map_quality_combo.setCurrentText("平滑")
    app.processEvents()
    after = window.heatmap.grab().toImage()
    assert np.array_equal(raw, window.heatmap.grid.signal, equal_nan=True)
    assert window.heatmap.image.image.shape != raw.T.shape
    assert bytes(before.bits()) != bytes(after.bits())
    # Every task panel fits its viewport, without horizontal scrolling.
    for index in range(7):
        window.tabs.setCurrentIndex(index)
        app.processEvents()
        area = window.parameter_tabs.widget(0)
        assert area.horizontalScrollBar().maximum() == 0
        assert area.widget().width() <= area.viewport().width()
    window.tabs.setCurrentIndex(3)
    view = window.spectrum_view
    view.preview_section.setChecked(True)
    app.processEvents()
    assert not window.parameter_tabs.isAncestorOf(view.preview_plot)
    assert view.preview_section.height() >= 260
    assert window.centralWidget().isAncestorOf(window.cursor_label)
    assert window.cursor_label.isVisible()
    assert view.preview_spin.width() >= 140
    # Tree curve deletion uses the existing undo command.
    window.refresh()
    group = window.tree.topLevelItem(0)
    dataset_item = group.child(0)
    window.tree.setCurrentItem(dataset_item.child(0))
    window.delete_selected()
    assert len(window._dataset_curves()) == 1
    window.undo_stack.undo()
    assert len(window._dataset_curves()) == 2
    # Group deletion removes its associated data after confirmation.
    window.tree.setCurrentItem(window.tree.topLevelItem(0))
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        window.delete_selected()
    assert not window.project.datasets
    window.close()
    print("workspace layout checks passed")

if __name__ == "__main__":
    check_workspace()
