"""桌面版入口：`python -m ta_desktop.app [工程文件]`。"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .ui import MainWindow


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TAAS.Analysis.System")
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("TAAS")
    app.setApplicationDisplayName("")
    icon = QIcon(str(Path(__file__).parent / "resources" / "icons" / "taas-app-c.ico"))
    app.setWindowIcon(icon)
    window = MainWindow()
    window.setWindowIcon(icon)
    window.show()
    if argv:
        window.open_project(argv[0])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
