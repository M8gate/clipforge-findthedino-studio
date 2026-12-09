"""Ctrl+K Quick Command Palette: instant fuzzy search across pages, editor tools, styles, and sequences."""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QDialog, QLineEdit, QListWidget, QListWidgetItem, QWidget

from ..core import diagnostics, spotdiff as SD, styles as ST
from . import theme
from .editor_page import apply_spotdiff_theme, is_spotdiff_sequence
from .state import hub
from .widgets import hbox, label, vbox


class CommandPalette(QDialog):
    """Floating command palette for fast keyboard-first creative control."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setFixedWidth(540)
        self.setStyleSheet(
            f"QDialog {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER_HI}; border-radius: 12px; }}"
        )
        self._all: list[tuple[str, str, Callable[[], Any]]] = []
        self.query = QLineEdit()
        self.query.setPlaceholderText("Type a command, style, page, or Short name...")
        self.query.setStyleSheet(
            f"QLineEdit {{ background: {theme.BG}; border: 1px solid {theme.ACCENT}; border-radius: 8px; "
            f"padding: 9px 12px; font-size: 14px; }}"
        )
        self.query.textChanged.connect(self._filter)
        self.list = QListWidget()
        self.list.setMinimumHeight(260)
        self.list.setMaximumHeight(360)
        self.list.itemActivated.connect(self._run_selected)
        hint = label("↑↓ navigate  ·  Enter run  ·  Esc close", "muted")
        hint.setStyleSheet(f"color: {theme.SUBTLE}; font-size: 11px;")
        self.setLayout(vbox(self.query, self.list, hbox(hint, None), spacing=8, margins=(12, 12, 12, 10)))

    def open_palette(self) -> None:
        self._build_items()
        self.query.clear()
        self._filter("")
        if self.parentWidget():
            g = self.parentWidget().geometry()
            self.move(g.center().x() - self.width() // 2, g.top() + 90)
        self.show()
        self.query.setFocus()

    def _open_voice(self) -> None:
        from .voice_dialog import open_voice_dialog

        open_voice_dialog(self.parentWidget() or self.window())

    def _build_items(self) -> None:
        items: list[tuple[str, str, Callable[[], Any]]] = []
        ed = hub.editor

        # Editor actions when a project is open
        if ed is not None:
            items += [
                ("Change / add narrator voice…", "Audio · Voice", self._open_voice),
                ("Edit: Split at Playhead", "Action · S", lambda: (ed.split(hub.time), hub.status.emit("Split at playhead"))),
                ("Edit: Remove Silences (Tighten Pauses)", "Action", lambda: hub.status.emit(ed.remove_silences(long=0))),
                ("Edit: Remove Filler Words (um, uh...)", "Action", lambda: hub.status.emit(ed.remove_fillers())),
                ("Edit: Tidy Edit (Snap FX/SFX & Refit Music)", "Action", lambda: hub.status.emit(ed.tidy_edit())),
                ("Edit: Toggle Captions On", "Action", lambda: hub.status.emit(ed.set_captions(True))),
                ("Edit: Enhance Voice Audio", "Action", lambda: hub.status.emit(ed.enhance_voice(True))),
                ("Edit: Auto-Reframe Faces", "Action", lambda: hub.run(
                    "reframe", lambda log: log(ed.auto_reframe("all")),
                    done=lambda j: hub.status.emit("Auto-reframed" if j["status"] == "done" else j["error"]),
                    project_id=ed.project["id"])),
                ("Edit: Add Text Overlay at Playhead", "Action · T", lambda: hub.status.emit(ed.add_text("Your text", hub.time, 3.0))),
                ("Edit: Add Marker at Playhead", "Action · M", lambda: hub.status.emit(ed.add_marker(hub.time, "marker"))),
                ("Edit: Fix Platform Safe Zones", "Health Fix", lambda: hub.status.emit(diagnostics.apply_fix(ed, "fix_safe_zones"))),
                ("Edit: Duplicate Current Short (A/B Variation)", "Sequence", lambda: (ed.add_sequence(clone=True), hub.status.emit("Duplicated Short"))),
                ("Edit: Undo", "Action · Ctrl+Z", lambda: ed.undo()),
                ("Edit: Redo", "Action · Ctrl+Y", lambda: ed.redo()),
                ("Edit: Save Project", "Project · Ctrl+S", lambda: (hub.save(), hub.status.emit("Project saved"))),
            ]
            # Spot-Diff / Find-the-Dino one-click visual themes
            if is_spotdiff_sequence(ed.seq):
                sd_meta = (ed.seq.get("meta") or {}).get("spotdiff")
                cur_tid = str(sd_meta.get("theme") or "") if isinstance(sd_meta, dict) else ""
                for tid, th in SD.THEMES.items():
                    cat = "Visual Theme · Active" if tid == cur_tid else "Visual Theme"
                    items.append((
                        f"Switch visual theme: {th['name']}",
                        cat,
                        lambda tid=tid: hub.status.emit(apply_spotdiff_theme(ed, tid)),
                    ))
            # Sequences
            for s in ed.project["sequences"]:
                sid = s["id"]
                items.append((f"Switch Short: {s['name']}", "Sequence",
                              lambda sid=sid: (hub.goto.emit("edit"), ed.set_sequence(sid))))
            # Styles
            for st in ST.list_styles():
                stid, stname = st["id"], st["name"]
                items.append((f"Apply Style: {stname}", f"Style · {st.get('desc', '')[:42]}",
                              lambda stid=stid: hub.status.emit(ed.apply_style(stid))))

        # Navigation pages
        parent = self.parentWidget()
        pages = getattr(parent, "pages", None)
        if isinstance(pages, dict) and "spotdiff" in pages:
            items.append(("Go to Spot Lab", "Workspace · Spot-Diff & Find-the-Dino", lambda: hub.goto.emit("spotdiff")))
        for key, title in (("create", "Create — AI Short Generator"), ("generate", "Generate — Video From Scratch"),
                           ("edit", "Edit — Timeline & Monitor"),
                           ("styles", "Styles — Caption & Look Presets"), ("sounds", "Sounds — SFX & Music Library"),
                           ("train", "Train — Playbooks & Taste"), ("export", "Export — Render & YouTube Publish"),
                           ("settings", "Settings — Models, Keys & Telemetry")):
            items.append((f"Go to {title}", "Workspace", lambda k=key: hub.goto.emit(k)))

        self._all = items

    def _filter(self, text: str) -> None:
        q = text.strip().lower()
        tokens = q.split()
        self.list.clear()
        for title, cat, fn in self._all:
            hay = f"{title} {cat}".lower()
            if all(tok in hay for tok in tokens):
                it = QListWidgetItem(f"{title}   —   {cat}")
                it.setData(Qt.ItemDataRole.UserRole, fn)
                self.list.addItem(it)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _run_selected(self, item: QListWidgetItem | None = None) -> None:
        item = item or self.list.currentItem()
        if not item:
            return
        fn = item.data(Qt.ItemDataRole.UserRole)
        self.hide()
        if callable(fn):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                hub.status.emit(str(e))

    def keyPressEvent(self, e: QKeyEvent) -> None:  # noqa: N802
        if e.key() == Qt.Key.Key_Escape:
            self.hide()
            return
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._run_selected()
            return
        if e.key() == Qt.Key.Key_Down:
            if self.list.count():
                self.list.setCurrentRow((self.list.currentRow() + 1) % self.list.count())
            return
        if e.key() == Qt.Key.Key_Up:
            if self.list.count():
                self.list.setCurrentRow((self.list.currentRow() - 1) % self.list.count())
            return
        super().keyPressEvent(e)
