"""ClipForge Studio — Spot Lab launcher (unified ClipForge Studio opening directly on the Spot Lab tab).

Run with:  python -m studio.spotdiff_app   (or double-click "Start SpotDiff Studio.bat")
"""
from __future__ import annotations

import os
import sys
import traceback

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox

from . import config
from .ui import theme
from .ui.app import PAGES, MainWindow, app_icon
from .ui.state import hub

APP_TITLE = "ClipForge Studio — Spot Lab"
SPOT_PAGES = PAGES


def spotdiff_icon() -> QIcon:
    """Distinct Cyan/Gold puzzle badge icon retained for backwards compatibility."""
    pm = QPixmap(128, 128)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    g = QLinearGradient(0, 0, 128, 128)
    g.setColorAt(0, QColor("#22D3EE"))
    g.setColorAt(0.55, QColor("#2563EB"))
    g.setColorAt(1, QColor("#7C3AED"))
    path = QPainterPath()
    path.addRoundedRect(QRectF(22, 6, 84, 116), 22, 22)
    p.fillPath(path, g)
    # Split panels A / B inside icon
    p.setPen(QPen(QColor("#0B0E17"), 4))
    p.setBrush(QColor("#0F172A"))
    p.drawRoundedRect(QRectF(34, 20, 60, 36), 8, 8)
    p.drawRoundedRect(QRectF(34, 68, 60, 36), 8, 8)
    # Glowing target ring on Panel B
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor("#FFE600"), 6))
    p.drawEllipse(QPointF(72, 86), 11, 11)
    p.end()
    return QIcon(pm)


class SpotDiffWindow(MainWindow):
    """Unified ClipForge Studio window that opens directly on the Spot Lab workspace."""

    def __init__(self, initial_page: str = "spotdiff") -> None:
        super().__init__(initial_page=initial_page)
        self._app_title = APP_TITLE
        self._title()


def main() -> int:
    os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.*=false;*.debug=false")
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ClipForge.Studio")
        except Exception:  # noqa: BLE001
            pass
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setStyle("Fusion")
    base_font = QFont("Segoe UI", 10)
    base_font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    app.setFont(base_font)
    app.setStyleSheet(theme.QSS)

    from .media import fonts

    fonts.load_app_fonts()

    log_file = config.DATA / "error.log"

    def on_error(kind: type, value: BaseException, tb: object) -> None:
        text = "".join(traceback.format_exception(kind, value, tb))
        sys.stderr.write(text)
        try:
            with log_file.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
            hub.status.emit(f"Something went wrong: {value} (details in {log_file.name})")
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = on_error
    if not config.find_binary("ffmpeg"):
        QMessageBox.warning(
            None,
            APP_TITLE,
            "ffmpeg wasn't found.\n\nInstall it with:  winget install Gyan.FFmpeg\nthen start the app again.",
        )
    app.setWindowIcon(app_icon())
    win = SpotDiffWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
