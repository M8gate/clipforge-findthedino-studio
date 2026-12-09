"""Start ClipForge Studio:  python -m studio"""
from __future__ import annotations

import os
import sys
import traceback


def main() -> int:
    os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.*=false;*.debug=false")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import config

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ClipForge.Studio")
        except Exception:  # noqa: BLE001
            pass
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setStyle("Fusion")
    # Set default font via QApplication (not a global `*` QSS rule) so programmatic setFont() previews work!
    base_font = QFont("Segoe UI", 10)
    base_font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    app.setFont(base_font)

    from .media import fonts
    from .ui import theme

    app.setStyleSheet(theme.QSS)
    fonts.load_app_fonts()

    log_file = config.DATA / "error.log"

    def on_error(kind: type, value: BaseException, tb: object) -> None:
        text = "".join(traceback.format_exception(kind, value, tb))
        sys.stderr.write(text)
        try:
            with log_file.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
            from .ui.state import hub

            hub.status.emit(f"Something went wrong: {value} (details in {log_file.name})")
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = on_error
    if not config.find_binary("ffmpeg"):
        QMessageBox.warning(None, config.APP_NAME, "ffmpeg wasn't found.\n\nInstall it with:  winget install Gyan.FFmpeg\nthen start the app again.")
    from .ui.app import MainWindow, app_icon

    app.setWindowIcon(app_icon())
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
