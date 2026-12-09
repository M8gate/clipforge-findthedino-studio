"""The Edit page: Media/Transcript/Library on the left, Monitor in the center,
Inspector/Health/Copilot/Details on the right, and the pro Timeline underneath.

Key fixes & upgrades:
- Eliminates global shortcut hijacking inside text inputs via an app-level KeyPress eventFilter gated on is_text_input_focused()
- Actionable Empty State when no project is open (open recent project or jump to Create)
- Real-time Retention Health tab with live score indicator
- Timeline zoom slider + crisp vector icons on every tool button
- Accurate newly-created text selection by ID & preserved selection on sequence_list metadata updates"""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractButton, QApplication, QFileDialog, QFrame, QInputDialog, QMenu, QMessageBox,
                               QSlider, QSplitter, QStackedLayout, QTabWidget, QToolButton, QWidget)

from .. import store
from ..core import model as M
from ..core import spotdiff as SD
from . import icons, theme
from .inspector import Inspector
from .panels import CopilotPanel, DetailsPanel, HealthPanel, LibraryPanel, MediaPanel, TranscriptPanel
from .preview import Monitor
from .state import hub
from .timeline import Timeline
from .widgets import EmptyState, button, combo, hbox, is_text_input, is_text_input_focused, label, panel, vbox

SHORTCUTS_HELP = """Space  play / pause          J K L  back 1s / pause / 1x-2x shuttle
← →  one frame                Shift+← →  one second        Home / End  start / end
S or Ctrl+B  split at playhead        C  razor tool        V  select tool
Delete  delete        Shift+Delete  ripple delete (close the gap)
Ctrl+Z / Ctrl+Y  undo / redo        Ctrl+C / Ctrl+V / Ctrl+D  copy / paste / duplicate
, and .  nudge selected clips one frame        M  marker        T  add text
Ctrl+wheel  zoom the timeline        + / −  zoom        \\  fit        Ctrl+S  save
Ctrl+K  Quick Command Palette (anywhere in the studio)"""


def is_spotdiff_sequence(seq: dict[str, Any] | None) -> bool:
    """True when the sequence is a Spot-the-Difference or Find-the-Dino puzzle Short."""
    if not seq:
        return False
    meta = seq.get("meta") or {}
    return bool(meta.get("style") == "spot_diff" or meta.get("spotdiff"))


def _contrast_fg(hex_color: str) -> str:
    col = QColor(hex_color)
    if not col.isValid():
        return "#0B0E17"
    lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
    return "#0B0E17" if lum > 145 else "#FFFFFF"


def _theme_swatch(accent: str, accent2: str, ring: str) -> QIcon:
    """Crisp 14x14 tri-tone swatch icon for the Edit top bar Theme menu."""
    dpr = 2
    px = 14 * dpr
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(accent))
    p.drawRoundedRect(QRectF(1, 1, 12, 12), 3.5, 3.5)
    p.setBrush(QColor(accent2))
    p.drawRoundedRect(QRectF(7, 1, 6, 12), 2.5, 2.5)
    p.setBrush(QColor(ring))
    p.drawEllipse(QRectF(4.5, 4.5, 5, 5))
    p.end()
    return QIcon(pm)


def _is_backdrop_clip(ed: Any, clip: dict[str, Any]) -> bool:
    if clip.get("type") != "image":
        return False
    if "backdrop" in (clip.get("name") or "").lower():
        return True
    m = (ed.project.get("media") or {}).get(clip.get("media", ""))
    if m:
        if "backdrop" in (m.get("name") or "").lower() or "backdrop" in (m.get("path") or "").lower():
            return True
    return False


def apply_spotdiff_theme(ed: Any, theme_id: str) -> str:
    """Live one-click undoable visual theme switcher for Spot-Diff & Find-the-Dino sequences."""
    th = SD.THEMES.get(theme_id)
    if th is None:
        return f"Unknown visual theme: {theme_id}"

    w = int(ed.seq.get("width") or 1080)
    h = int(ed.seq.get("height") or 1920)
    has_backdrop = any(_is_backdrop_clip(ed, c) for _tr, c in M.iter_clips(ed.seq, ("video",)))
    bg_path = store.project_dir(ed.project["id"]) / "spotdiff" / f"backdrop_{theme_id}.png"
    if has_backdrop:
        SD.render_backdrop(bg_path, theme_id, w=w, h=h)

    accent = th.get("accent", "#22D3EE")
    accent2 = th.get("accent2", "#FFE600")
    ring = th.get("ring", "#FF3B5C")
    progress = th.get("progress", accent)
    bg_mid = th.get("bg_mid", "#080B14")
    hook_bg = th.get("hook_bg", accent2)
    hook_fg = th.get("hook_fg", _contrast_fg(hook_bg))
    reveal_fg = th.get("reveal_fg", _contrast_fg(ring))
    outro_fg = th.get("outro_fg", _contrast_fg(accent))

    with ed.action(f"Switch theme: {th['name']}"):
        meta = ed.seq.setdefault("meta", {})
        sd_meta = meta.get("spotdiff")
        if not isinstance(sd_meta, dict):
            sd_meta = {}
            meta["spotdiff"] = sd_meta
        sd_meta["theme"] = theme_id

        if has_backdrop:
            media_map = ed.project.setdefault("media", {})
            existing = next(
                (mid for mid, m in media_map.items()
                 if m.get("path") == str(bg_path) and m.get("kind") == "image"),
                None,
            )
            if existing is not None:
                mid_bg = existing
                media_map[mid_bg]["width"] = w
                media_map[mid_bg]["height"] = h
            else:
                mid_bg = store.new_id("m")
                media_map[mid_bg] = {
                    "id": mid_bg,
                    "name": f"Backdrop ({th['name']})",
                    "path": str(bg_path),
                    "kind": "image",
                    "duration": 60.0,
                    "width": w,
                    "height": h,
                    "fps": 30.0,
                    "has_audio": False,
                    "proxy": "",
                    "transcript": "",
                }
            for _tr, c in M.iter_clips(ed.seq, ("video",)):
                if _is_backdrop_clip(ed, c):
                    c["media"] = mid_bg

        for _tr, c in M.iter_clips(ed.seq, ("fx",)):
            if c.get("type") != "fx":
                continue
            eff = c.get("effect")
            pr = c.setdefault("params", {})
            if eff == "split_frame":
                pr["color"] = accent
                pr["color2"] = accent2
                pr["bg_color"] = bg_mid
            elif eff == "progress_bar":
                pr["color"] = progress
            elif eff == "countdown_badge":
                pr["color"] = accent
                pr["warn_color"] = ring
                pr["urgent_color"] = ring
            elif eff == "callout_ring":
                pr["color"] = ring
            elif eff == "wanted_card":
                pr["color"] = accent
            elif eff == "magnifying_glass":
                pr["color"] = accent
                if "color2" in pr:
                    pr["color2"] = accent2

        for _tr, c in M.iter_clips(ed.seq, ("text",)):
            if c.get("type") != "text":
                continue
            role = (c.get("role") or "").lower()
            cname = (c.get("name") or "").lower()
            st = c.setdefault("style", {})
            if role == "hook" or cname == "hook banner":
                st["color"] = hook_fg
                st["bg_color"] = hook_bg
            elif role == "reveal_header" or cname == "reveal header":
                st["color"] = reveal_fg
                st["bg_color"] = ring
            elif role == "outro" or cname == "outro cta":
                st["color"] = outro_fg
                st["bg_color"] = accent
            elif role == "score" or cname == "score prompt":
                st["color"] = accent2

    return f"Switched theme to {th['name']}"


class EditorPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.monitor = Monitor()
        self.timeline = Timeline()
        self.media, self.transcript, self.library = MediaPanel(), TranscriptPanel(), LibraryPanel()
        self.inspector, self.health, self.copilot, self.details = Inspector(), HealthPanel(), CopilotPanel(), DetailsPanel()

        left = QTabWidget()
        left.addTab(self.media, "Media")
        left.addTab(self.transcript, "Transcript")
        left.addTab(self.library, "Library")

        right = QTabWidget()
        right.addTab(self.inspector, "Inspector")
        self._health_idx = right.addTab(self.health, "Health")
        right.addTab(self.copilot, "Copilot")
        right.addTab(self.details, "Details")
        self.right = right
        self.health.score_updated.connect(self._update_health_tab)

        # Top studio bar
        self.project_name = label("", "h2")
        self.seq_box = combo([], self._pick_sequence)
        self.seq_box.setMinimumWidth(340)
        self.seq_box.setToolTip("Each sequence is one Short. The agents add one per clip they make.")
        self.undo_btn = button("Undo", self._undo, tip="Ctrl+Z", icon_name="undo")
        self.redo_btn = button("Redo", self._redo, tip="Ctrl+Y", icon_name="redo")
        seq_menu = QMenu(self)
        seq_menu.addAction("New empty sequence", lambda: hub.editor and hub.editor.add_sequence())
        seq_menu.addAction("Duplicate this sequence (A/B variation)", lambda: hub.editor and hub.editor.add_sequence(clone=True))
        seq_menu.addAction("Rename…", self._rename)
        seq_menu.addSeparator()
        seq_menu.addAction("Delete this sequence", self._delete_sequence)
        seq_btn = QToolButton()
        seq_btn.setText("Sequence ▾")
        seq_btn.setMenu(seq_menu)
        seq_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.voice_btn = button("Voice…", self._change_voice, tip="Add or change the narrator voice & character for this edit", icon_name="sounds")
        self.theme_menu = QMenu(self)
        self.theme_menu.aboutToShow.connect(self._rebuild_theme_menu)
        self.theme_btn = QToolButton()
        self.theme_btn.setText("Theme ▾")
        self.theme_btn.setIcon(icons.icon("styles", theme.TEXT, 14))
        self.theme_btn.setIconSize(QSize(14, 14))
        self.theme_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.theme_btn.setToolTip("Switch Spot-the-Difference visual theme (one-click, undoable)")
        self.theme_btn.setMenu(self.theme_menu)
        self.theme_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._rebuild_theme_menu()
        top_frame = QFrame()
        top_frame.setObjectName("topbar")
        top_frame.setLayout(hbox(
            self.project_name, 10, self.seq_box, seq_btn, None,
            self.undo_btn, self.redo_btn,
            self.voice_btn, self.theme_btn,
            button("Still…", self._save_frame, tip="Save the current frame as a cover image", icon_name="camera"),
            button("Export…", lambda: hub.goto.emit("export"), "primary", icon_name="export"),
            margins=(12, 7, 12, 7),
        ))

        # Timeline toolbar
        def tool(text: str, tip: str, fn: Any, checkable: bool = False, ic: str = "") -> QToolButton:
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            if ic:
                b.setIcon(icons.icon(ic, theme.TEXT, 14))
                b.setIconSize(QSize(14, 14))
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False: fn())
            return b

        self.sel_btn = tool("Select", "Select tool (V): move and trim clips", lambda: self._tool("select"), True, "pointer")
        self.razor_btn = tool("Razor", "Razor tool (C): click a clip to cut it", lambda: self._tool("razor"), True, "razor")
        self.sel_btn.setChecked(True)
        self.snap_btn = tool("Snap", "Snap to playhead, clip edges and markers", self._snap, True, "magnet")
        self.snap_btn.setChecked(True)
        add_menu = QMenu(self)
        for kind, name in (("video", "Video track"), ("audio", "Audio track"), ("text", "Text track"), ("fx", "Effects track")):
            add_menu.addAction(name, lambda k=kind: hub.editor and hub.editor.add_track(k))
        add_btn = QToolButton()
        add_btn.setText("Track")
        add_btn.setIcon(icons.icon("plus", theme.TEXT, 13))
        add_btn.setIconSize(QSize(13, 13))
        add_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        add_btn.setMenu(add_menu)
        add_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(0, 100)
        self.zoom_slider.setValue(45)
        self.zoom_slider.setFixedWidth(96)
        self.zoom_slider.setToolTip("Timeline zoom (Ctrl+Wheel)")
        self.zoom_slider.valueChanged.connect(self._zoom_slider_changed)
        self.timeline.zoom_changed.connect(self._sync_zoom_slider)

        help_btn = tool("Keys", "Keyboard shortcuts", lambda: QMessageBox.information(self, "Keyboard shortcuts", SHORTCUTS_HELP))
        bar = hbox(
            self.sel_btn, self.razor_btn, self.snap_btn, 6,
            tool("Split", "Cut at playhead (S)", self.timeline.split_at_playhead, ic="edit"),
            tool("Delete", "Delete selection (Del)", self.timeline.delete_selected, ic="trash"),
            tool("Ripple", "Ripple delete and close gap (Shift+Del)", lambda: self.timeline.delete_selected(True)), 6,
            tool("Text", "Add text at playhead (T)", self._add_text, ic="text"),
            tool("Captions", "Add word-by-word captions", lambda: self._do(lambda ed: ed.set_captions(True))),
            tool("Marker", "Add marker at playhead (M)", lambda: self._do(lambda ed: ed.add_marker(hub.time, "")), ic="marker"),
            add_btn, None,
            tool("−", "Zoom out", lambda: self.timeline.zoom(1 / 1.3)),
            self.zoom_slider,
            tool("+", "Zoom in", lambda: self.timeline.zoom(1.3)),
            tool("Fit", "Fit timeline (\\)", self.timeline.zoom_fit, ic="fit"),
            help_btn, spacing=3, margins=(8, 4, 8, 4),
        )

        mid = QSplitter(Qt.Orientation.Horizontal)
        for w in (panel(vbox(left)), panel(vbox(self.monitor)), panel(vbox(right))):
            mid.addWidget(w)
        mid.setSizes([320, 520, 390])
        mid.setStretchFactor(1, 1)
        bottom = panel(vbox(bar, self.timeline, spacing=0))
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(mid)
        split.addWidget(bottom)
        split.setSizes([540, 360])
        split.setStretchFactor(0, 1)

        self.workspace = QWidget()
        self.workspace.setLayout(vbox(top_frame, split, spacing=6, margins=(8, 0, 8, 8)))
        self.workspace.layout().setStretch(1, 1)

        # Actionable empty state when no project is open
        self.empty_wrap = QWidget()
        self._empty_lay = vbox(margins=(24, 24, 24, 24))
        self.empty_wrap.setLayout(self._empty_lay)

        self._stack = QStackedLayout(self)
        self._stack.addWidget(self.empty_wrap)
        self._stack.addWidget(self.workspace)

        hub.project_changed.connect(self._refresh)
        hub.edited.connect(self._edited)
        for b in self.findChildren(QAbstractButton):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self._refresh()

    def _update_health_tab(self, score: int, grade: str) -> None:
        self.right.setTabText(self._health_idx, f"Health ({score})" if score > 0 else "Health")

    def _zoom_slider_changed(self, v: int) -> None:
        # Logarithmic mapping: 0 -> 4 pps, 100 -> 600 pps
        pps = 4.0 * math.pow(150.0, v / 100.0)
        self.timeline.set_pps(pps)

    def _sync_zoom_slider(self, pps: float) -> None:
        val = int(round(max(0.0, min(100.0, math.log(max(4.0, pps) / 4.0) / math.log(150.0) * 100.0))))
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(val)
        self.zoom_slider.blockSignals(False)

    # ------------------------------------------------------------ bar actions
    def _do(self, fn: Any) -> None:
        if hub.editor:
            try:
                hub.status.emit(str(fn(hub.editor)))
            except Exception as e:  # noqa: BLE001
                hub.status.emit(str(e))

    def _tool(self, name: str) -> None:
        self.timeline.tool = name
        self.sel_btn.setChecked(name == "select")
        self.razor_btn.setChecked(name == "razor")

    def _snap(self) -> None:
        self.timeline.snapping = self.snap_btn.isChecked()

    def _add_text(self) -> None:
        ed = hub.editor
        if ed:
            before = {c["id"] for _t, c in M.iter_clips(ed.seq, ("text",))}
            ed.add_text("Your text", hub.time, 3.0, position="center")
            added = next((c["id"] for _t, c in M.iter_clips(ed.seq, ("text",)) if c["id"] not in before), None)
            if added:
                hub.select([added])
                self.right.setCurrentWidget(self.inspector)

    def _undo(self) -> None:
        if hub.editor:
            hub.status.emit(f"Undid: {hub.editor.undo() or 'nothing to undo'}")

    def _redo(self) -> None:
        if hub.editor:
            hub.status.emit(f"Redid: {hub.editor.redo() or 'nothing to redo'}")

    def _save_frame(self) -> None:
        if hub.editor:
            path, _ = QFileDialog.getSaveFileName(self, "Save frame", "frame.jpg", "Image (*.jpg *.png)")
            if path:
                self.monitor.save_frame(path)

    def _change_voice(self) -> None:
        from .voice_dialog import open_voice_dialog

        open_voice_dialog(self.window())

    def _rebuild_theme_menu(self) -> None:
        self.theme_menu.clear()
        ed = hub.editor
        cur_tid = ""
        if ed is not None:
            sd_meta = (ed.seq.get("meta") or {}).get("spotdiff")
            if isinstance(sd_meta, dict):
                cur_tid = str(sd_meta.get("theme") or "")
        for tid, th in SD.THEMES.items():
            ic = _theme_swatch(
                th.get("accent", "#22D3EE"),
                th.get("accent2", "#FFE600"),
                th.get("ring", "#FF3B5C"),
            )
            act = self.theme_menu.addAction(ic, th["name"], lambda tid=tid: self._switch_theme(tid))
            act.setCheckable(True)
            act.setChecked(tid == cur_tid)
            act.setData(tid)

    def _switch_theme(self, theme_id: str) -> None:
        ed = hub.editor
        if ed is None:
            return
        msg = apply_spotdiff_theme(ed, theme_id)
        self._rebuild_theme_menu()
        self._buttons()
        hub.status.emit(msg)

    # ------------------------------------------------------------ sequences & empty state
    def _rebuild_empty(self) -> None:
        from .widgets import clear_layout

        clear_layout(self._empty_lay)
        projs = store.list_projects()[:3]
        btns = [button("Create New Shorts", lambda: hub.goto.emit("create"), "primary", icon_name="create")]
        for p in projs:
            pid = p["id"]
            btns.append(button(f"Open: {p['name'][:26]}", lambda pid=pid: hub.open_project(pid)))
        self._empty_lay.addWidget(EmptyState(
            "edit", "No Project Open Yet",
            "Create a project from a YouTube link or local video, or jump right back into one of your recent projects.",
            btns,
        ))

    def _refresh(self) -> None:
        ed = hub.editor
        if ed is None:
            self._rebuild_empty()
            self._stack.setCurrentWidget(self.empty_wrap)
            self._buttons()
            return
        self._stack.setCurrentWidget(self.workspace)
        self.project_name.setText(ed.project["name"][:38])
        self.seq_box.blockSignals(True)
        self.seq_box.clear()
        for s in ed.project["sequences"]:
            j = s["meta"].get("judge") or {}
            mark = {"approved": "✓ ", "rejected": "✕ ", "set_aside": "⚠ "}.get(s["meta"].get("status"), "")
            score = f" · {j['score']:g}/10" if j.get("score") else ""
            self.seq_box.addItem(f"{mark}{s['name'][:42]} · {M.content_duration(s):.0f}s{score}", s["id"])
        self.seq_box.setCurrentIndex(max(0, self.seq_box.findData(ed.seq["id"])))
        self.seq_box.blockSignals(False)
        self._rebuild_theme_menu()
        self._buttons()

    def _buttons(self) -> None:
        ed = hub.editor
        self.undo_btn.setEnabled(bool(ed and ed.can_undo()))
        self.redo_btn.setEnabled(bool(ed and ed.can_redo()))
        is_spot = bool(ed and is_spotdiff_sequence(ed.seq))
        self.theme_btn.setVisible(is_spot)
        self.theme_btn.setEnabled(is_spot)
        if is_spot and ed is not None:
            sd_meta = (ed.seq.get("meta") or {}).get("spotdiff")
            cur_tid = str(sd_meta.get("theme") or "") if isinstance(sd_meta, dict) else ""
            cur_th = SD.THEMES.get(cur_tid)
            self.theme_btn.setToolTip(
                f"Visual theme: {cur_th['name']} — click to switch (undoable)" if cur_th
                else "Switch Spot-the-Difference visual theme (one-click, undoable)"
            )

    def _edited(self, what: str) -> None:
        if what == "sequence":
            hub.select([])
            self._refresh()
        elif what == "sequence_list":
            self._refresh()  # Preserve timeline clip selection when renaming/saving details!
        self._buttons()

    def _pick_sequence(self, seq_id: str) -> None:
        if hub.editor:
            hub.select([])
            hub.editor.set_sequence(seq_id)

    def _rename(self) -> None:
        ed = hub.editor
        if ed:
            name, ok = QInputDialog.getText(self, "Rename sequence", "Name:", text=ed.seq["name"])
            if ok and name.strip():
                ed.seq["name"] = name.strip()
                ed.dirty = True
                self._refresh()

    def _delete_sequence(self) -> None:
        ed = hub.editor
        if ed and QMessageBox.question(self, "Delete sequence", f"Delete \"{ed.seq['name']}\"? This can't be undone.") == QMessageBox.StandardButton.Yes:
            try:
                ed.remove_sequence(ed.seq["id"])
            except Exception as e:  # noqa: BLE001
                hub.status.emit(str(e))

    # ------------------------------------------------------------ focus-safe editor shortcuts (NEVER hijacks text inputs!)
    def eventFilter(self, obj: Any, e: QEvent) -> bool:  # noqa: N802
        if (e.type() != QEvent.Type.KeyPress or not self.isVisible() or hub.editor is None
                or QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None
                or is_text_input(obj) or is_text_input_focused()):
            return False
        assert isinstance(e, QKeyEvent)
        key = e.key()
        mods = e.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        if alt:
            return False

        p, tl = self.monitor.player, self.timeline
        if ctrl:
            if key == Qt.Key.Key_B:
                tl.split_at_playhead()
                return True
            if key == Qt.Key.Key_Z and shift:
                self._redo()
                return True
            if key == Qt.Key.Key_Z:
                self._undo()
                return True
            if key == Qt.Key.Key_Y:
                self._redo()
                return True
            if key == Qt.Key.Key_C:
                tl.copy_selected()
                return True
            if key == Qt.Key.Key_V:
                tl.paste()
                return True
            if key == Qt.Key.Key_D:
                hub.select(hub.editor.duplicate(list(hub.selection)))
                return True
            return False

        if key == Qt.Key.Key_Space:
            p.toggle()
        elif key == Qt.Key.Key_K:
            p.pause()
        elif key == Qt.Key.Key_L:
            p.shuttle_forward()
        elif key == Qt.Key.Key_J:
            p.seek(p.t - 1.0)
        elif key == Qt.Key.Key_Left:
            p.seek(p.t - 1.0) if shift else p.step(-1)
        elif key == Qt.Key.Key_Right:
            p.seek(p.t + 1.0) if shift else p.step(1)
        elif key == Qt.Key.Key_Home:
            p.seek(0)
        elif key == Qt.Key.Key_End:
            p.seek(p.duration)
        elif key == Qt.Key.Key_S:
            tl.split_at_playhead()
        elif key == Qt.Key.Key_C:
            self._tool("razor")
        elif key == Qt.Key.Key_V:
            self._tool("select")
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            tl.delete_selected(ripple=shift)
        elif key == Qt.Key.Key_Comma:
            tl.nudge(-1)
        elif key == Qt.Key.Key_Period:
            tl.nudge(1)
        elif key == Qt.Key.Key_M:
            self._do(lambda ed: ed.add_marker(hub.time, ""))
        elif key == Qt.Key.Key_T:
            self._add_text()
        elif key in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
            tl.zoom(1.3)
        elif key == Qt.Key.Key_Minus:
            tl.zoom(1 / 1.3)
        elif key == Qt.Key.Key_Backslash:
            tl.zoom_fit()
        elif key == Qt.Key.Key_Escape:
            hub.select([])
        else:
            return False
        return True
