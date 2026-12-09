"""The main window: slim vector-icon Studio Rail on the left, Ctrl+K Command Palette, graceful shutdown."""
from __future__ import annotations

import threading

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QColor, QIcon, QKeySequence, QLinearGradient, QPainter, QPainterPath, QPixmap, QShortcut
from PySide6.QtWidgets import QButtonGroup, QFrame, QLabel, QMainWindow, QStackedWidget, QToolButton, QWidget

from .. import config
from ..jobs import JOBS
from ..media import sfx as sfxlib
from . import icons, theme
from .command_palette import CommandPalette
from .state import hub
from .widgets import hbox, label, vbox

PAGES = [
    ("create", "Create", "create", "Paste links or add files: the AI crew makes Shorts"),
    ("generate", "Generate", "generate", "Make a video from scratch: design chat, narrator, generated shots"),
    ("spotdiff", "Spot Lab", "spotdiff", "Find the Dino & Spot-the-Difference Short factory (200+ worlds)"),
    ("edit", "Edit", "edit", "Multi-track timeline editor, Copilot & Retention Health"),
    ("styles", "Styles", "styles", "Editing styles, captions & font manager"),
    ("sounds", "Sounds", "sounds", "Your sound effects and background music"),
    ("train", "Train", "train", "Teach the agents from reference Shorts & your taste"),
    ("export", "Export", "export", "Render for Shorts, TikTok, Reels or publish to YouTube"),
    ("settings", "Settings", "settings", "Models, API keys, usage telemetry & defaults"),
]


def app_icon() -> QIcon:
    pm = QPixmap(128, 128)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    g = QLinearGradient(0, 0, 128, 128)
    g.setColorAt(0, QColor("#967DFF"))
    g.setColorAt(0.6, QColor("#6344F5"))
    g.setColorAt(1, QColor("#22D3EE"))
    path = QPainterPath()
    path.addRoundedRect(QRectF(26, 6, 76, 116), 20, 20)
    p.fillPath(path, g)
    p.setBrush(QColor("#FFE600"))
    p.setPen(Qt.PenStyle.NoPen)
    tri = QPainterPath()
    tri.moveTo(52, 43)
    tri.lineTo(86, 64)
    tri.lineTo(52, 85)
    tri.closeSubpath()
    p.drawPath(tri)
    p.end()
    return QIcon(pm)


class MainWindow(QMainWindow):
    def __init__(self, initial_page: str = "create") -> None:
        super().__init__()
        self._app_title: str = config.APP_NAME
        self.setWindowTitle(self._app_title)
        self.setWindowIcon(app_icon())
        self.resize(1560, 960)
        self.setMinimumSize(1140, 700)
        from .create_page import CreatePage
        from .editor_page import EditorPage
        from .export_page import ExportPage
        from .generate_page import GeneratePage
        from .settings_page import SettingsPage
        from .sounds_page import SoundsPage
        from .spotdiff_page import SpotDiffPage
        from .styles_page import StylesPage
        from .train_page import TrainPage

        self.pages: dict[str, QWidget] = {}
        self.stack = QStackedWidget()
        self.editor_page = EditorPage()
        for key, cls in (
            ("create", CreatePage),
            ("generate", GeneratePage),
            ("spotdiff", SpotDiffPage),
            ("edit", None),
            ("styles", StylesPage),
            ("sounds", SoundsPage),
            ("train", TrainPage),
            ("export", ExportPage),
            ("settings", SettingsPage),
        ):
            page = self.editor_page if cls is None else cls()
            self.pages[key] = page
            self.stack.addWidget(page)

        # Compact 76px Studio Rail — gives the Editor & Timeline maximum horizontal breathing room
        nav = QFrame()
        nav.setObjectName("nav")
        nav.setFixedWidth(76)

        brand = QLabel()
        brand.setPixmap(app_icon().pixmap(32, 32))
        brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand.setToolTip(f"{config.APP_NAME} — Press Ctrl+K for Command Palette")
        brand.setStyleSheet("padding: 8px 0 6px 0;")

        self.group = QButtonGroup(self)
        self.buttons: dict[str, QToolButton] = {}
        lay = vbox(brand, spacing=2, margins=(6, 4, 6, 8))
        for key, title, ic_name, tip in PAGES:
            b = QToolButton()
            b.setObjectName("nav_rail")
            b.setText(title)
            b.setIcon(icons.icon(ic_name, theme.MUTED, 20))
            b.setIconSize(QSize(20, 20))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setFixedSize(64, 49)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.goto(k))
            b.toggled.connect(lambda on, btn=b, ic=ic_name: btn.setIcon(
                icons.icon(ic, "#FFFFFF" if on else theme.MUTED, 20)))
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b, 0, Qt.AlignmentFlag.AlignHCenter)

        lay.addStretch(1)

        # Quick Command Palette button (Ctrl+K)
        cmd_btn = QToolButton()
        cmd_btn.setObjectName("nav_rail")
        cmd_btn.setText("Ctrl+K")
        cmd_btn.setIcon(icons.icon("command", theme.CYAN, 18))
        cmd_btn.setIconSize(QSize(18, 18))
        cmd_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        cmd_btn.setFixedSize(64, 46)
        cmd_btn.setToolTip("Open Command Palette (Ctrl+K)")
        cmd_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cmd_btn.clicked.connect(self.open_palette)
        lay.addWidget(cmd_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        self.jobs = label("", "muted", wrap=True)
        self.jobs.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.jobs.setStyleSheet(f"color: {theme.CYAN}; font-size: 10px; font-weight: 700; padding: 4px 2px;")
        lay.addWidget(self.jobs)
        nav.setLayout(lay)

        root = QWidget()
        root.setObjectName("root")
        root.setLayout(hbox(nav, self.stack, spacing=0))
        self.setCentralWidget(root)

        self.palette = CommandPalette(self)
        self._sc_k = QShortcut(QKeySequence("Ctrl+K"), self)
        self._sc_k.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._sc_k.activated.connect(self.open_palette)
        self._sc_s = QShortcut(QKeySequence("Ctrl+S"), self)
        self._sc_s.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._sc_s.activated.connect(lambda: (hub.save(), hub.status.emit("Project saved")))
        self._sc_v = QShortcut(QKeySequence("Ctrl+Shift+V"), self)
        self._sc_v.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._sc_v.activated.connect(self.open_voice)

        self.statusBar().showMessage("Ready  ·  Ctrl+K Command Palette  ·  Ctrl+Shift+V Change Voice")
        hub.status.connect(self._on_status)
        hub.goto.connect(self.goto)
        hub.project_changed.connect(self._title)
        self._tick = QTimer(self)
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self._jobs)
        self._tick.start()
        self.goto(initial_page if initial_page in self.pages else "create")

        def _init_sfx() -> None:
            try:
                sfxlib.ensure_sfx()
                sfxlib.invalidate_cache()
                hub.library_changed.emit()
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_init_sfx, daemon=True).start()

    def _on_status(self, msg: str) -> None:
        self.statusBar().showMessage(msg, 9000)

    def open_palette(self) -> None:
        self.palette.open_palette()

    def open_voice(self) -> None:
        from .voice_dialog import open_voice_dialog

        if hub.editor is None:
            hub.status.emit("Open a project first to change its voice (Ctrl+Shift+V)")
            return
        open_voice_dialog(self)

    def _stop_auxiliary_audio(self) -> None:
        # Ensure preview/library/sounds audio never keeps playing after switching tabs or closing
        try:
            self.editor_page.library.player.stop()
        except Exception:  # noqa: BLE001
            pass
        for page in ("sounds", "generate", "spotdiff"):
            try:
                self.pages[page].player.stop()
            except Exception:  # noqa: BLE001
                pass
        try:
            stop_play = getattr(self.pages.get("spotdiff"), "stop_preview_play", None)
            if callable(stop_play):
                stop_play()
        except Exception:  # noqa: BLE001
            pass

    def goto(self, key: str) -> None:
        if key not in self.pages:
            return
        if key != "edit":
            self.editor_page.monitor.player.pause()
        if key != "spotdiff":
            try:
                stop_play = getattr(self.pages.get("spotdiff"), "stop_preview_play", None)
                if callable(stop_play):
                    stop_play()
            except Exception:  # noqa: BLE001
                pass
        self._stop_auxiliary_audio()
        self.stack.setCurrentWidget(self.pages[key])
        self.buttons[key].setChecked(True)
        if key == "edit":
            self.editor_page.timeline.setFocus()
        refresh = getattr(self.pages[key], "refresh", None)
        if key in ("create", "generate", "spotdiff", "train", "settings", "export", "sounds", "styles") and callable(refresh):
            refresh()

    def _title(self) -> None:
        ed = hub.editor
        base = getattr(self, "_app_title", config.APP_NAME)
        self.setWindowTitle(f"{ed.project['name']} — {base}" if ed else base)

    def _jobs(self) -> None:
        running = [j for j in JOBS.list(limit=50) if j["status"] == "running"]
        if running:
            last = running[0]["log"][-1][9:] if running[0]["log"] else running[0]["kind"]
            self.jobs.setText(f"● {len(running)} active")
            self.jobs.setToolTip(f"{len(running)} task(s) running:\n{last[:100]}")
        else:
            self.jobs.setText("")
            self.jobs.setToolTip("")

    def closeEvent(self, e: QCloseEvent) -> None:  # noqa: N802
        self._tick.stop()
        for sig, slot in ((hub.status, self._on_status), (hub.goto, self.goto), (hub.project_changed, self._title)):
            try:
                sig.disconnect(slot)
            except Exception:  # noqa: BLE001
                pass
        hub._autosave.stop()
        hub._timer.stop()
        JOBS.cancel_all()
        self._stop_auxiliary_audio()
        self.editor_page.monitor.player.shutdown()
        hub.save()
        e.accept()
