"""ASE 色板专项：解析、本地库读写、真实导入按钮与内置色板重名。"""
from __future__ import annotations

import struct
import tempfile
from pathlib import Path
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from ta_desktop.core.ase_palettes import load_library, parse_ase, save_palette
from ta_desktop.ui.appearance_panel import AppearancePanel


def _block(name: str, model: bytes, values) -> bytes:
    encoded = (name + "\x00").encode("utf-16-be")
    body = struct.pack(">H", len(name) + 1) + encoded + model
    body += struct.pack(">" + "f" * len(values), *values)
    return struct.pack(">HI", 0x0001, len(body)) + body


def _ase(*blocks: bytes, count: int | None = None) -> bytes:
    number = len(blocks) if count is None else count
    return b"ASEF" + struct.pack(">HHI", 1, 0, number) + b"".join(blocks)


def check_parser_and_library():
    content = _ase(
        _block("red", b"RGB ", (1.0, 0.5, 0.0)),
        _block("cyan", b"CMYK", (0.0, 0.5, 1.0, 0.0)),
        _block("gray", b"Gray", (0.5,)),
        _block("lab", b"LAB ", (50.0, 0.0, 0.0)),
    )
    colors = parse_ase(content)
    assert [item["hex"] for item in colors[:3]] == ["#FF8000", "#FF8000", "#808080"]
    assert colors[3]["hex"].startswith("#") and len(colors[3]["hex"]) == 7

    for invalid, message in ((b"bad", "不是有效"), (_ase(count=1), "不完整"),
                             (_ase(_block("x", b"XYZ ", (1.0,))), "没有可用颜色")):
        try:
            parse_ase(invalid)
        except ValueError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"无效 ASE 未被拒绝：{invalid!r}")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "library.json"
        saved = save_palette("测试色板", colors, path)
        assert load_library(path) == saved
        assert saved["测试色板"] == colors


def check_import_button():
    app = QApplication.instance() or QApplication([])
    panel = AppearancePanel()
    content = _ase(_block("red", b"RGB ", (1.0, 0.0, 0.0)))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        source = folder / "viridis.ase"
        source.write_bytes(content)
        library = folder / "library.json"
        saved = {}

        def save(name, colors):
            saved[name] = colors
            return save_palette(name, colors, library)

        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")), \
                patch("ta_desktop.ui.appearance_panel.load_library",
                      side_effect=lambda: load_library(library)), \
                patch("ta_desktop.ui.appearance_panel.save_palette", side_effect=save):
            panel._import_ase()

        assert list(saved) == ["viridis (2)"]
        assert load_library(library)["viridis (2)"][0]["hex"] == "#FF0000"
        assert panel.curve_palette.currentText() == "viridis (2)"
        assert panel.heatmap_palette.currentText() == "viridis (2)"
        assert panel.library_note.text() == "已导入 viridis (2)：1 色"
        names = [panel.curve_palette.itemText(index)
                 for index in range(panel.curve_palette.count())]
        assert names.count("viridis") == 1

        bad = folder / "bad.ase"
        bad.write_bytes(b"bad")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(bad), "")), \
                patch.object(QMessageBox, "warning") as warning:
            panel._import_ase()
            warning.assert_called_once()
        assert load_library(library) == {"viridis (2)": saved["viridis (2)"]}
    panel.close()


if __name__ == "__main__":
    check_parser_and_library()
    check_import_button()
    print("ASE palette checks passed")
