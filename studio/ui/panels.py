"""Editor side panels: Media bin, Transcript (search + auto-scroll + text editing), Library (filter + stop preview),
HealthPanel (real-time 0-100 Retention Diagnostics + 1-click Auto-Fixes + AI Brief/Scout inspector),
Copilot chat (per-sequence history + newline preservation), and Details (A/B Style Variation + real Director brief)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QMimeData, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QPixmap, QTextCharFormat, QTextCursor
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFrame, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QSpinBox, QTextBrowser,
                               QTextEdit, QVBoxLayout, QWidget)

from .. import store
from ..agents import copilot, crew, flow
from ..core import diagnostics
from ..core import effects as FX
from ..core import export, ingest
from ..core import model as M
from ..core import styles as ST
from ..core import textrender as TR
from ..media import probe
from ..media import sfx as sfxlib
from . import icons, theme
from .state import hub
from .timeline import MIME, apply_item
from .widgets import (CollapsibleSection, FlowLayout, Form, button, check, clear_layout, combo, hbox, label, pill,
                      scroll, vbox)

MEDIA_FILTER = "Media (*.mp4 *.mov *.mkv *.webm *.m4v *.avi *.mp3 *.wav *.m4a *.aac *.ogg *.flac *.png *.jpg *.jpeg *.webp *.gif)"


class ItemList(QListWidget):
    """A list whose rows can be dragged onto the timeline or double-clicked to apply."""

    def __init__(self) -> None:
        super().__init__()
        self.setDragEnabled(True)
        self.setAlternatingRowColors(False)
        self.itemDoubleClicked.connect(lambda it: apply_item(dict(it.data(Qt.ItemDataRole.UserRole), at_time=False)))

    def add(self, text: str, payload: dict[str, Any], tip: str = "", icon_obj: Any = None) -> QListWidgetItem:
        it = QListWidgetItem(text)
        it.setData(Qt.ItemDataRole.UserRole, payload)
        if tip:
            it.setToolTip(tip)
        if icon_obj is not None:
            it.setIcon(icon_obj)
        self.addItem(it)
        return it

    def mimeData(self, items: list[QListWidgetItem]) -> QMimeData:  # noqa: N802
        md = QMimeData()
        if items:
            md.setData(MIME, json.dumps(items[0].data(Qt.ItemDataRole.UserRole)).encode("utf-8"))
        return md

    def payload(self) -> dict[str, Any] | None:
        it = self.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None


def import_paths(paths: list[str], at: float | None = None, add: bool = True) -> None:
    """Bring files into the open project (proxy + transcript in the background), then onto the timeline."""
    ed = hub.editor
    if ed is None or not paths:
        return
    for path in paths:
        result: dict[str, str] = {}

        def work(log: Any, path: str = path, result: dict = result) -> None:
            result["mid"] = ingest.import_file(ed, path, log)

        def done(job: dict[str, Any], result: dict = result, path: str = path) -> None:
            if job["status"] != "done":
                hub.status.emit(f"{Path(path).name}: {job.get('error')}")
                return
            if add and hub.editor is ed and "mid" in result:
                lib = probe.kind_of(path)
                empty = not M.main_track(ed.seq)["clips"]
                apply_item({"kind": "media", "id": result["mid"], "at_time": at is not None or (lib != "video" and not empty)}, at)
            hub.status.emit(f"Imported {Path(path).name}")

        hub.status.emit(f"Importing {Path(path).name} (building proxy & transcript)…")
        hub.run("import", work, done, project_id=ed.project["id"])


# ---------------------------------------------------------------- media bin
class MediaPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.list = ItemList()
        self.info = label("", "muted", wrap=True)
        self._my_jobs: set[str] = set()
        self.setLayout(vbox(
            hbox(button("Import…", self._import, "primary", icon_name="plus"),
                 button("Add link…", self._link, tip="Download a video from a link into this project"), None),
            self.list,
            hbox(button("Transcribe", self._transcribe, tip="Word-timed transcript for the selected video"),
                 button("Make Shorts…", self._agents, tip="Let the AI crew find and edit Shorts from this video", icon_name="create"), None),
            self.info, margins=(8, 8, 8, 8)))
        self.layout().setStretch(1, 1)
        hub.project_changed.connect(self.refresh)
        hub.edited.connect(lambda w: self.refresh() if w == "media" else None)
        hub.job_log.connect(self._on_log)
        hub.job_done.connect(lambda jid, _s, _e: self._my_jobs.discard(jid))

    def _on_log(self, jid: str, line: str) -> None:
        if jid in self._my_jobs:
            self.info.setText(line[-110:])

    def refresh(self) -> None:
        self.list.clear()
        ed = hub.editor
        if ed is None:
            return
        for mid, m in list(ed.project["media"].items()):
            if m.get("library"):
                continue
            ic = icons.icon({"video": "play", "audio": "sounds", "image": "camera"}.get(m["kind"], "folder"),
                            theme.CLIP_COLORS.get(m["kind"], theme.TEXT), 14)
            flags = (" · transcript" if m.get("transcript") else "") + (" · proxy" if m.get("proxy") else "")
            dur = f"  {M.fmt_time(m['duration'], frames=False)}" if m.get("duration") else ""
            self.list.add(f"{m.get('name', '')[:42]}{dur}{flags}", {"kind": "media", "id": mid},
                          f"{m['path']}\n{m.get('width')}x{m.get('height')} · drag onto timeline or double-click", icon_obj=ic)

    def _import(self) -> None:
        if hub.editor is None:
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Import media", "", MEDIA_FILTER)
        import_paths(files)

    def _link(self) -> None:
        ed = hub.editor
        if ed is None:
            return
        url, ok = QInputDialog.getText(self, "Add a video from a link", "Paste a video link (YouTube, Twitch, TikTok…):")
        if not ok or not ingest.is_url(url):
            return
        result: dict[str, str] = {}
        hub.status.emit("Downloading…")
        jid = hub.run("download", lambda log: result.update(mid=ingest.import_url(ed, url.strip(), log)),
                      lambda job: hub.status.emit("Downloaded" if job["status"] == "done" else f"Download failed: {job.get('error')}"),
                      project_id=ed.project["id"])
        if jid:
            self._my_jobs.add(jid)

    def _selected(self) -> str | None:
        p = self.list.payload()
        return p["id"] if p else None

    def _transcribe(self) -> None:
        ed, mid = hub.editor, self._selected()
        if ed is None or mid is None:
            hub.status.emit("Select a video in the media list first")
            return
        hub.status.emit("Transcribing…")
        jid = hub.run("transcribe", lambda log: ingest.transcribe(ed, mid, log, force_whisper=True),
                      lambda job: hub.status.emit("Transcript ready" if job["status"] == "done" else f"Transcribe failed: {job.get('error')}"),
                      project_id=ed.project["id"])
        if jid:
            self._my_jobs.add(jid)

    def _agents(self) -> None:
        ed, mid = hub.editor, self._selected()
        if ed is None or mid is None or ed.media(mid)["kind"] != "video":
            hub.status.emit("Select a video in the media list first")
            return
        resume, opts = False, None
        where = flow.resumable_media(ed.project, mid)
        if where:
            ans = QMessageBox.question(self, "Pick up where it stopped?",
                                       f"The last run for this video stopped during {where}.\n\nYes: carry on from there. "
                                       "No: start over with new settings.",
                                       QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel)
            if ans == QMessageBox.StandardButton.Cancel:
                return
            resume = ans == QMessageBox.StandardButton.Yes
        if not resume:
            dlg = AgentOptions(self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            opts = dlg.options()
        hub.save()
        pid = ed.project["id"]

        def work(log: Any) -> None:
            # Operate on a fresh project load from disk so live UI playback doesn't race agent mutations, then reload
            proj = store.load_project(pid)
            from ..core.ops import Editor

            e_bg = Editor(proj)
            if not e_bg.media(mid).get("transcript"):
                ingest.transcribe(e_bg, mid, log)
            crew.run_source(proj, mid, opts, log, resume=resume)

        def done(job: dict[str, Any]) -> None:
            hub.status.emit("The agents finished: new Shorts are in the sequence list" if job["status"] == "done"
                            else f"The agents stopped ({job.get('error')}). Click Make Shorts… again to resume.")
            if hub.editor and hub.editor.project["id"] == pid:
                hub.open_project(pid)

        hub.status.emit("The agent crew is working…")
        jid = hub.run("agents", work, done, project_id=pid, exclusive=True)
        if jid:
            self._my_jobs.add(jid)


class AgentOptions(QDialog):
    """How many Shorts, how long, which style, and any scenes you want."""

    def __init__(self, parent: QWidget | None = None, with_rights: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("Make Shorts with the agent crew")
        self.setMinimumWidth(460)
        s = store.load_settings()
        f = Form(130)
        self.clips = QSpinBox()
        self.clips.setRange(1, 20)
        self.clips.setValue(s["num_clips"])
        self.min_len, self.max_len = QSpinBox(), QSpinBox()
        for w, v in ((self.min_len, s["min_len"]), (self.max_len, s["max_len"])):
            w.setRange(5, 600)
            w.setValue(int(v))
            w.setSuffix(" s")
        self.style = combo([("Agents pick per clip", "auto")] + [(x["name"], x["id"]) for x in ST.list_styles()], current=s.get("default_style", "auto"))
        self.platform = combo([(v["name"], k) for k, v in export.PLATFORMS.items()], current=s.get("platform", "shorts"))
        self.output = combo([("Separate Shorts, one per moment", "shorts"), ("One story edit woven from the best moments", "story")],
                            current=s.get("output", "shorts"))
        self.requests = QPlainTextEdit()
        self.requests.setPlaceholderText("Optional: scenes you want, one per line.\nthe story about getting lost in Tokyo\naround 12:30, when he explains why he quit")
        self.requests.setFixedHeight(84)
        self.only = check("Only clip these scenes")
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("Optional notes for the Director: audience, tone, what to avoid")
        f.row("Shorts to make", self.clips)
        f.row("Length", self.min_len, QLabel("to"), self.max_len)
        f.row("Editing style", self.style)
        f.row("Made for", self.platform)
        f.row("Make", self.output)
        f.row("Notes", self.notes)
        f.add(self.requests)
        f.add(self.only)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Ok).setText("Start")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        self.setLayout(vbox(label("The Director briefs the team, the Scout (with audio-energy awareness) and Critic pick moments, "
                                  "the Editor builds each one as an editable timeline, and the Judge checks it.", "muted", wrap=True),
                            f, box, margins=(16, 16, 16, 16)))

    def options(self) -> dict[str, Any]:
        return {"num_clips": self.clips.value(), "min_len": self.min_len.value(),
                "max_len": max(self.max_len.value(), self.min_len.value() + 3), "style": self.style.currentData(),
                "platform": self.platform.currentData(), "notes": self.notes.text().strip(),
                "requests": [r for r in self.requests.toPlainText().splitlines() if r.strip()],
                "requests_only": self.only.isChecked(), "output": self.output.currentData()}


# ---------------------------------------------------------------- transcript: Descript-style text editing + search + auto-scroll
class TranscriptPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search transcript words…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._follow(hub.time))
        self.auto_scroll = check("Follow playhead", value=True)
        self.view = QTextEdit()
        self.view.setReadOnly(True)
        self.view.setStyleSheet(f"font-size: 13px; line-height: 155%; background: {theme.BG};")
        self.view.viewport().installEventFilter(self)
        self.words: list[dict[str, Any]] = []
        self.spans: list[tuple[int, int]] = []
        self._last_sig: tuple = ()
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(200)
        self._refresh_timer.timeout.connect(self.refresh)
        self.setLayout(vbox(
            hbox(self.search, self.auto_scroll, spacing=6),
            self.view,
            hbox(button("Cut selected", self.cut, "primary", icon_name="edit"),
                 button("Fix word…", self.fix, tip="Correct a mis-heard word (captions follow)"), None),
            hbox(button("Remove silences", lambda: self._op(lambda ed: ed.remove_silences(long=0))),
                 button("Remove um / uh", lambda: self._op(lambda ed: ed.remove_fillers())), None),
            margins=(8, 8, 8, 8)))
        self.layout().setStretch(1, 1)
        hub.project_changed.connect(self._force_refresh)
        hub.edited.connect(lambda _w: self._refresh_timer.start())
        hub.time_changed.connect(self._follow)

    def _force_refresh(self) -> None:
        self._last_sig = ()
        self.refresh()

    def refresh(self) -> None:
        if not self.isVisible():
            return
        ed = hub.editor
        words = ed.timeline_words() if ed else []
        sig = (len(words), words[0]["s"] if words else 0, words[-1]["e"] if words else 0,
               words[0]["w"] if words else "", words[-1]["w"] if words else "")
        if sig == self._last_sig and self.words:
            return  # Don't clobber user's text selection when only visual sliders/effects changed
        self._last_sig = sig
        self.words = words
        self.spans = []
        self.view.clear()
        if not self.words:
            self.view.setPlainText("No transcript on this timeline yet.\n\nSelect a video in Media and click Transcribe, "
                                   "then add it to the timeline.")
            return
        cur = self.view.textCursor()
        text, pos = [], 0
        for i, w in enumerate(self.words):
            gap = i > 0 and w["s"] - self.words[i - 1]["e"] > 0.7
            if i == 0 or gap:
                ts = f"[{M.fmt_time(w['s'], frames=False)}] "
                sep = ("\n\n" if i else "") + ts
            else:
                sep = " "
            pos += len(sep)
            self.spans.append((pos, pos + len(w["w"])))
            pos += len(w["w"])
            text.append(sep + w["w"])
        cur.insertText("".join(text))
        self._follow(hub.time)

    def showEvent(self, _e: Any) -> None:  # noqa: N802
        self.refresh()

    def _index_at(self, pos: int) -> int | None:
        for i, (a, b) in enumerate(self.spans):
            if a <= pos <= b or pos < a:
                return i
        return len(self.spans) - 1 if self.spans else None

    def _selection(self) -> tuple[int, int] | None:
        cur = self.view.textCursor()
        if not cur.hasSelection() or not self.spans:
            return None
        a, b = self._index_at(cur.selectionStart()), self._index_at(max(cur.selectionStart(), cur.selectionEnd() - 1))
        return (a, b) if a is not None and b is not None and b >= a else None

    def eventFilter(self, obj: Any, e: Any) -> bool:  # noqa: N802
        if (e.type() == e.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton
                and self.words and not self.view.textCursor().hasSelection()):
            i = self._index_at(self.view.cursorForPosition(e.position().toPoint()).position())
            if i is not None:
                hub.seek.emit(self.words[i]["s"])
        return False

    def _follow(self, t: float) -> None:
        if not self.isVisible() or not self.words:
            return
        sels = []
        q = self.search.text().strip().lower()
        if q:
            for i, w in enumerate(self.words):
                if q in w["w"].lower():
                    sel = QTextEdit.ExtraSelection()
                    c = self.view.textCursor()
                    c.setPosition(self.spans[i][0])
                    c.setPosition(self.spans[i][1], QTextCursor.MoveMode.KeepAnchor)
                    sel.cursor = c
                    fmt = QTextCharFormat()
                    fmt.setBackground(QColor(theme.WARN))
                    fmt.setForeground(QColor("#0A0B0F"))
                    sel.format = fmt
                    sels.append(sel)
        i = next((k for k, w in enumerate(self.words) if w["s"] <= t < w["e"] + 0.15), None)
        if i is not None:
            sel = QTextEdit.ExtraSelection()
            c = self.view.textCursor()
            c.setPosition(self.spans[i][0])
            c.setPosition(self.spans[i][1], QTextCursor.MoveMode.KeepAnchor)
            sel.cursor = c
            fmt = QTextCharFormat()
            fmt.setBackground(QColor(theme.ACCENT))
            fmt.setForeground(QColor("#FFFFFF"))
            sel.format = fmt
            sels.append(sel)
            if self.auto_scroll.isChecked() and not self.view.textCursor().hasSelection():
                self.view.setTextCursor(c)
                self.view.ensureCursorVisible()
        self.view.setExtraSelections(sels)

    def cut(self) -> None:
        ed, rng = hub.editor, self._selection()
        if ed is None or rng is None:
            hub.status.emit("Select the words to cut first")
            return
        a, b = rng
        start = self.words[a]["s"] - 0.03
        end = self.words[b + 1]["s"] - 0.03 if b + 1 < len(self.words) else self.words[b]["e"] + 0.12
        hub.status.emit(ed.delete_range(start, end))

    def fix(self) -> None:
        ed = hub.editor
        if ed is None or not self.words:
            return
        rng = self._selection()
        i = rng[0] if rng else self._index_at(self.view.textCursor().position())
        if i is None:
            return
        w = self.words[i]
        text, ok = QInputDialog.getText(self, "Fix word", "Correct spelling:", text=w["w"])
        if ok and text.strip():
            ed.fix_word(w["mid"], w["src"], text.strip())

    def _op(self, fn: Any) -> None:
        if hub.editor:
            hub.status.emit(str(fn(hub.editor)))


# ---------------------------------------------------------------- library (with filter, color swatches & stop button)
def _swatch_icon(hex_color: str) -> Any:
    pm = QPixmap(14, 14)
    pm.fill(QColor(hex_color))
    return pm


class LibraryPanel(QWidget):
    CATS = ["Styles", "Titles", "Captions", "Timeline effects", "Clip effects", "Transitions", "Colour looks",
            "Sound effects", "Music"]

    def __init__(self) -> None:
        super().__init__()
        self.cat = combo(self.CATS, lambda _v: self.refresh())
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter library…")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(lambda _t: self.refresh())
        self.list = ItemList()
        self.desc = label("", "muted", wrap=True)
        self.desc.setMinimumHeight(44)
        self.stop_btn = button("Stop", lambda: self.player.stop(), icon_name="stop")
        self.stop_btn.hide()
        self.extra = button("Manage sounds…", lambda: hub.goto.emit("sounds"))
        self.player = QMediaPlayer(self)
        self.out = QAudioOutput(self)
        self.player.setAudioOutput(self.out)
        self.list.currentItemChanged.connect(self._show)
        self.setLayout(vbox(hbox(self.cat, self.filter, spacing=6), self.list, self.desc,
                            hbox(button("Apply / Add", self._apply, "primary"), self.stop_btn, self.extra, None),
                            margins=(8, 8, 8, 8)))
        self.layout().setStretch(1, 1)
        hub.library_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        cat = self.cat.currentData()
        q = self.filter.text().strip().lower()
        self.list.clear()
        is_sound = cat in ("Music", "Sound effects")
        self.extra.setVisible(is_sound)
        self.stop_btn.setVisible(is_sound)

        def add_if(text: str, payload: dict[str, Any], tip: str = "", ic: Any = None) -> None:
            if not q or q in text.lower() or q in tip.lower():
                self.list.add(text, payload, tip, icon_obj=ic)

        if cat == "Styles":
            for s in ST.list_styles():
                col = (s.get("captions") or {}).get("active_color") or (s.get("hook") or {}).get("bg_color") or theme.ACCENT
                add_if(("★ " if s.get("learned") else "") + s["name"], {"kind": "style", "id": s["id"]}, s["desc"], _swatch_icon(col))
        elif cat == "Titles":
            add_if("Plain title", {"kind": "text", "text": "Your title", "position": "top"}, "A title in the sequence's style")
            add_if("Lower third", {"kind": "text", "text": "Name · Role", "position": 0.82, "anim_in": "slide_right",
                                   "style": {"size": 54, "bg": True, "bg_color": "#111827", "bg_opacity": 0.85, "stroke": 0, "shadow": 0, "upper": False}},
                   "A name tag near the bottom")
            add_if("Big callout", {"kind": "text", "text": "WAIT…", "position": "center", "anim_in": "pop",
                                   "style": {"size": 150}}, "One huge word in the middle")
            for s in ST.list_styles():
                st, geo = ST.split_geometry(s.get("hook"), ST.HOOK_GEOMETRY)
                add_if(f"{s['name']} title", {"kind": "text", "text": "Your title", "style": st, "position": geo.get("y", 0.16),
                                              "anim_in": geo.get("anim_in")}, f"The hook look from the {s['name']} style")
        elif cat == "Captions":
            for s in ST.list_styles():
                mode = (s.get("captions") or {}).get("mode", "pop")
                add_if(f"{s['name']} captions", {"kind": "captions", "style": s["id"]},
                       f"{TR.CAPTION_MODES.get(mode, mode)} · font {(s.get('captions') or {}).get('font')}")
        elif cat == "Timeline effects":
            for k, v in FX.FX_EFFECTS.items():
                add_if(k.replace("_", " ").title(), {"kind": "fx", "effect": k}, v["desc"], icons.icon("wand", theme.CLIP_COLORS["fx"], 14))
        elif cat == "Clip effects":
            for k, v in FX.CLIP_EFFECTS.items():
                add_if(k.replace("_", " ").title(), {"kind": "clip_fx", "effect": k}, v["desc"] + " (selected clip, or all)")
        elif cat == "Transitions":
            for k, v in FX.TRANSITIONS.items():
                add_if(k.replace("_", " ").title(), {"kind": "transition", "type": k}, v + " (into selected clip)")
        elif cat == "Colour looks":
            look_cols = {"punchy": "#FF6B35", "cinematic": "#0EA5E9", "warm_glow": "#F59E0B", "cool_steel": "#60A5FA",
                         "vintage": "#D97706", "bw_drama": "#9CA3AF", "neon_night": "#EC4899", "moody": "#6366F1",
                         "clean_bright": "#34D399", "none": "#334155"}
            for k, v in FX.LOOKS.items():
                add_if(k.replace("_", " ").title(), {"kind": "look", "look": k}, v["desc"], _swatch_icon(look_cols.get(k, theme.ACCENT)))
        elif cat == "Sound effects":
            for s in sfxlib.sfx_list():
                add_if(("★ " if not s.get("builtin") else "") + s["name"].replace("_", " "),
                       {"kind": "sfx", "name": s["name"], "path": s["path"]}, s.get("desc", ""),
                       icons.icon("sounds", theme.CLIP_COLORS["sfx"], 14))
        elif cat == "Music":
            for t in sfxlib.music_tracks():
                add_if(f"{t['name']}  ·  {t.get('mood') or 'music'}", {"kind": "music", "name": t["name"], "path": t["path"]},
                       t.get("desc", ""), icons.icon("sounds", theme.CLIP_COLORS["music"], 14))
            if not self.list.count():
                self.desc.setText("No music yet. Add tracks in the Sounds tab.")

    def _show(self, it: QListWidgetItem | None) -> None:
        if it is None:
            return
        self.desc.setText(it.toolTip())
        p = it.data(Qt.ItemDataRole.UserRole)
        if p.get("kind") in ("sfx", "music") and p.get("path"):
            self.player.setSource(QUrl.fromLocalFile(p["path"]))
            self.player.play()

    def _apply(self) -> None:
        p = self.list.payload()
        if p:
            apply_item(p)


# ---------------------------------------------------------------- NEW: Short Retention & Studio Health Panel
class HealthPanel(QWidget):
    """Real-time Short Retention Diagnostics (0-100 score + 1-click Auto-Fixes + AI Director Brief & Scout Picks)."""
    score_updated = Signal(int, str)

    def __init__(self) -> None:
        super().__init__()
        self.plat = combo([(v["name"], k) for k, v in export.PLATFORMS.items()],
                          lambda _v: self.refresh(), current=store.load_settings().get("platform", "shorts"))
        self.body = QWidget()
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(6, 6, 6, 6)
        self.lay.setSpacing(8)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.refresh)
        self.setLayout(vbox(
            hbox(label("Target:", "muted"), self.plat, None,
                 button("Refresh", self.refresh, "flat")),
            scroll(self.body),
            margins=(8, 8, 8, 8),
        ))
        hub.project_changed.connect(self.refresh)
        hub.edited.connect(lambda _w: self._timer.start())
        self.refresh()

    def refresh(self) -> None:
        clear_layout(self.lay)
        ed = hub.editor
        if ed is None:
            self.lay.addWidget(label("Open a project to analyze retention & pacing health.", "muted", wrap=True))
            self.lay.addStretch(1)
            self.score_updated.emit(0, "—")
            return
        plat_key = self.plat.currentData() or "shorts"
        rep = diagnostics.analyze(ed, plat_key)
        score, grade = rep["score"], rep["grade"]
        self.score_updated.emit(score, grade)

        tone = "good" if score >= 84 else "warn" if score >= 65 else "bad"
        col = {"good": theme.GOOD, "warn": theme.WARN, "bad": theme.BAD}[tone]
        card = QFrame()
        card.setObjectName("card")
        sc_lbl = QLabel(f"{score}")
        sc_lbl.setStyleSheet(f"font-size: 32px; font-weight: 800; color: {col};")
        gr_pill = pill(f"Grade {grade}", tone)
        m = rep.get("metrics") or {}
        meta_txt = (f"{m.get('duration', 0)}s · {m.get('wpm', 0)} WPM · {m.get('cuts', 0)} cuts · "
                    f"{m.get('fx', 0)} FX · {m.get('sfx', 0)} SFX") if m else "Empty timeline"
        card.setLayout(vbox(
            hbox(sc_lbl, vbox(label("Studio Retention Score", "h2"), label(meta_txt, "muted"), spacing=2), None, gr_pill, spacing=10),
            margins=(12, 10, 12, 10),
        ))
        self.lay.addWidget(card)

        for chk in rep["checks"]:
            row_card = QFrame()
            row_card.setObjectName("card")
            st_col = {"good": theme.GOOD, "warn": theme.WARN, "bad": theme.BAD}.get(chk["status"], theme.MUTED)
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {st_col}; font-size: 13px;")
            dot.setFixedWidth(14)
            title = label(chk["title"], wrap=True)
            title.setStyleSheet("font-weight: 600;")
            det = label(chk["detail"], "muted", wrap=True)
            det.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px;")
            items: list[Any] = [hbox(dot, title, spacing=6), det]
            if chk.get("fix_id"):
                fid = chk["fix_id"]
                fix_btn = button(chk["fix_label"], lambda fid=fid, pk=plat_key: self._run_fix(fid, pk), "primary")
                fix_btn.setStyleSheet("padding: 4px 10px; font-size: 11px;")
                items.append(hbox(fix_btn, None))
            row_card.setLayout(vbox(*items, spacing=4, margins=(10, 8, 10, 8)))
            self.lay.addWidget(row_card)

        # AI Pipeline Transparency: Director's Brief & Scout Candidates (when present)
        agent_map = ed.project.get("agent") or {}
        src_mid = (ed.seq["meta"].get("source") or {}).get("media")
        st_data = agent_map.get(src_mid) if src_mid else (next(iter(agent_map.values()), None) if agent_map else None)
        if st_data and st_data.get("brief"):
            sec = CollapsibleSection("AI Director Brief & Scout Picks", expanded=False)
            brief = st_data["brief"]
            sec.body_lay.addWidget(label(f"Summary: {brief.get('video_summary', '')}", "muted", wrap=True))
            sec.body_lay.addWidget(label(f"Editor guide: {brief.get('editor_style', '')}", "muted", wrap=True))
            rounds = st_data.get("rounds") or []
            if rounds:
                last_r = rounds[-1]
                decisions = {x["id"]: x for x in (last_r.get("review") or {}).get("clips") or [] if isinstance(x, dict)}
                for cand in last_r.get("candidates") or []:
                    dec = decisions.get(cand["id"], {})
                    kept = dec.get("decision") == "keep"
                    tag = pill("KEPT" if kept else "DROP", "good" if kept else "bad")
                    txt = f"{cand['start']:.0f}-{cand['end']:.0f}s ({cand.get('score', '?')}/10): {cand.get('hook', '')[:64]}"
                    sec.body_lay.addLayout(hbox(tag, label(txt, "muted", wrap=True), spacing=6))
            self.lay.addWidget(sec)

        self.lay.addStretch(1)

    def _run_fix(self, fix_id: str, plat_key: str) -> None:
        ed = hub.editor
        if ed is None:
            return
        if fix_id == "auto_reframe":
            hub.status.emit("Auto-reframing…")
            hub.run("reframe", lambda log: log(diagnostics.apply_fix(ed, fix_id, plat_key)),
                    done=lambda j: (hub.status.emit("Auto-reframed" if j["status"] == "done" else str(j.get("error"))), self.refresh()),
                    project_id=ed.project["id"])
            return
        try:
            msg = diagnostics.apply_fix(ed, fix_id, plat_key)
            hub.status.emit(msg)
            self.refresh()
        except Exception as e:  # noqa: BLE001
            hub.status.emit(str(e))


# ---------------------------------------------------------------- copilot (per-sequence history + fixed lockout + <br>)
class CopilotPanel(QWidget):
    event = Signal(str, str)
    SUGGEST = ["Tighten the pacing", "Add zoom punches on big beats", "Make captions pop more",
               "Give it a cinematic look", "Write a stronger hook", "Open with a 3s cold open teaser"]

    def __init__(self) -> None:
        super().__init__()
        self.chat = QTextBrowser()
        self.chat.setOpenLinks(False)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Tell Copilot what to change… e.g. cut the tangent about the weather")
        self.input.returnPressed.connect(self.send)
        self.send_btn = button("Send", self.send, "primary", icon_name="wand")
        self.stop_btn = button("Stop", self._stop, "danger", icon_name="stop")
        self.stop_btn.hide()
        chips = QWidget()
        flow_lay = FlowLayout(chips, 5)
        for s in self.SUGGEST:
            b = button(s, lambda s=s: self._quick(s), "chip")
            flow_lay.addWidget(b)
        self.model = label("", "muted")
        self.setLayout(vbox(self.model, self.chat, chips, hbox(self.input, self.send_btn, self.stop_btn), margins=(8, 8, 8, 8)))
        self.layout().setStretch(1, 1)
        self.event.connect(self._on_event)
        self._job: str | None = None
        self._histories: dict[str, list[tuple[str, str]]] = {}
        self._cur_key = ""
        hub.library_changed.connect(self._show_model)
        hub.project_changed.connect(self._switch_context)
        hub.edited.connect(lambda w: self._switch_context() if w == "sequence" else None)
        self._show_model()
        self._switch_context()

    def _ctx_key(self) -> str:
        ed = hub.editor
        return f"{ed.project['id']}:{ed.seq['id']}" if ed else ""

    def _switch_context(self) -> None:
        key = self._ctx_key()
        if key == self._cur_key and self.chat.toPlainText():
            return
        self._cur_key = key
        self.chat.clear()
        hist = self._histories.get(key)
        if not hist:
            self._append_html("assistant", "I can edit this Short using every tool in the studio: cuts, captions, text, "
                                           "FX, grading, sound, cold opens, styles. Every change is one Ctrl+Z away.")
        else:
            for who, text in hist:
                self._append_html(who, text)

    def _show_model(self) -> None:
        p = store.get_profile(store.model_for("copilot")) or {}
        self.model.setText(f"Model: {p.get('label', 'none')}  ·  change in Settings")

    def _append_html(self, who: str, text: str) -> None:
        esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
        style = {
            "user": f"color:{theme.TEXT}; background:{theme.ACCENT_SOFT}; border-radius:6px;",
            "assistant": f"color:{theme.TEXT}; background:{theme.PANEL2}; border-radius:6px;",
            "tool": f"color:{theme.CYAN}; font-family:Consolas; font-size:11px;",
            "error": f"color:{theme.BAD}; font-size:12px;",
        }[who]
        head = {"user": "You", "assistant": "Copilot", "tool": "", "error": ""}[who]
        self.chat.append(f'<div style="{style} padding:5px 8px; margin:3px 0;">{f"<b>{head}</b><br>" if head else ""}{esc}</div>')
        self.chat.verticalScrollBar().setValue(self.chat.verticalScrollBar().maximum())

    def _say(self, who: str, text: str) -> None:
        key = self._cur_key or self._ctx_key()
        self._histories.setdefault(key, []).append((who, text))
        self._append_html(who, text)

    def _on_event(self, kind: str, text: str) -> None:
        self._say({"say": "assistant", "tool": "tool", "error": "error"}[kind], ("⚙ " if kind == "tool" else "") + text)

    def _quick(self, text: str) -> None:
        self.input.setText(text)
        self.send()

    def send(self) -> None:
        ed, text = hub.editor, self.input.text().strip()
        if ed is None or not text or self._job:
            return
        self.input.clear()
        self._say("user", text)
        self.send_btn.hide()
        self.stop_btn.show()

        def work(log: Any) -> None:
            copilot.run(ed, text, log, on_event=self.event.emit)

        def done(job: dict[str, Any]) -> None:
            self._job = None
            self.send_btn.show()
            self.stop_btn.hide()
            if job["status"] == "error":
                self._say("error", job.get("error") or "failed")
            elif job["status"] == "cancelled":
                self._say("tool", "stopped")

        jid = hub.run("copilot", work, done, project_id=ed.project["id"])
        if jid is None:
            self.send_btn.show()
            self.stop_btn.hide()
        else:
            self._job = jid

    def _stop(self) -> None:
        if self._job:
            hub.cancel(self._job)


# ---------------------------------------------------------------- details: packaging, judge, review, A/B variation
class DetailsPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.title = QLineEdit()
        self.title.setPlaceholderText("Title")
        self.descr = QPlainTextEdit()
        self.descr.setPlaceholderText("Description")
        self.descr.setFixedHeight(88)
        self.tags = QLineEdit()
        self.tags.setPlaceholderText("tags, separated, by commas")
        self.hook = QLineEdit()
        self.hook.setPlaceholderText("Hook text over the first seconds (empty for none)")
        self.verdict = label("", "", wrap=True)
        self.notes = label("", "muted", wrap=True)
        self.feedback = QLineEdit()
        self.feedback.setPlaceholderText("Why? (the Coach learns from this)")
        self.status = pill("draft")
        f = Form(70)
        f.head("Packaging")
        f.row("Title", self.title)
        f.add(self.descr)
        f.row("Tags", self.tags)
        f.row("Hook", self.hook)
        f.add(hbox(button("Save details", self.save, "primary"), button("Rewrite with Packager", self._package), None))
        f.head("Variations")
        f.add(hbox(button("Make A/B Style Variation…", self._ab_variation,
                          tip="Duplicate this Short and apply a different editing style to compare side-by-side"), None))
        f.head("Judge")
        f.add(self.verdict)
        f.add(hbox(button("Ask the Judge", self._judge), None))
        f.head("Your review")
        f.add(hbox(self.status, None))
        f.add(self.feedback)
        f.add(hbox(button("Approve", lambda: self._review("approved"), "primary"),
                   button("Reject", lambda: self._review("rejected"), "danger"), None))
        f.head("How the agents made this")
        f.add(self.notes)
        f.end()
        self.setLayout(vbox(scroll(f), margins=(8, 8, 8, 8)))
        hub.project_changed.connect(self.refresh)
        hub.edited.connect(self._on_edited)

    def _on_edited(self, w: str) -> None:
        if w in ("sequence", "seq") and not any(x.hasFocus() for x in (self.title, self.descr, self.tags, self.hook, self.feedback)):
            self.refresh()

    def refresh(self) -> None:
        ed = hub.editor
        if ed is None:
            self.title.clear()
            self.descr.clear()
            self.tags.clear()
            self.hook.clear()
            self.feedback.clear()
            self.verdict.setText("No project open.")
            self.notes.setText("")
            self.status.setText("—")
            return
        meta = ed.seq["meta"]
        self.title.setText(meta.get("title", ""))
        self.descr.setPlainText(meta.get("description", ""))
        self.tags.setText(", ".join(meta.get("tags") or []))
        self.hook.setText(meta.get("hook", ""))
        j = meta.get("judge")
        if j:
            col = theme.GOOD if j["verdict"] == "pass" else theme.WARN if j["verdict"] == "fix" else theme.BAD
            probs = "".join(f"<br>• {p}" for p in j.get("problems") or [])
            self.verdict.setText(f'<span style="color:{col}; font-size:18px; font-weight:700;">{j["score"]:g}/10 · {j["verdict"]}</span>'
                                 f'<br>{j.get("strengths", "")}{probs}')
        else:
            self.verdict.setText("Not judged yet.")
        self.notes.setText("\n".join(meta.get("notes") or []) or "Edited by hand.")
        st = meta.get("status", "draft")
        self.status.setText({"draft": "draft", "approved": "approved ✓", "rejected": "rejected", "set_aside": "set aside"}.get(st, st))
        self.status.setObjectName({"approved": "pill_good", "rejected": "pill_bad", "set_aside": "pill_warn"}.get(st, "pill"))
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.feedback.setText(meta.get("feedback", ""))

    def _ab_variation(self) -> None:
        ed = hub.editor
        if ed is None:
            return
        styles = ST.list_styles()
        names = [s["name"] for s in styles]
        pick, ok = QInputDialog.getItem(self, "Make A/B Style Variation",
                                        "Duplicate this Short and apply style:", names, 0, False)
        if not ok or not pick:
            return
        st = next((s for s in styles if s["name"] == pick), None)
        if not st:
            return
        new_seq = ed.add_sequence(name=f"{ed.seq['name'][:36]} ({st['name']})", clone=True)
        ed.apply_style(st["id"])
        ed.notify("sequence_list")
        hub.status.emit(f"Created A/B variation '{new_seq['name']}'")

    def save(self) -> None:
        ed = hub.editor
        if ed is None:
            return
        ed.set_meta(self.title.text().strip(), self.descr.toPlainText().strip(),
                    [t.strip() for t in self.tags.text().split(",") if t.strip()])
        if self.hook.text().strip() != ed.seq["meta"].get("hook", ""):
            ed.set_hook(self.hook.text().strip())
        if self.title.text().strip():
            ed.seq["name"] = self.title.text().strip()[:60]
            ed.notify("sequence_list")
        hub.status.emit("Details saved")

    def _review(self, decision: str) -> None:
        ed = hub.editor
        if ed is None:
            return
        crew.record_review(ed.project, ed.seq, decision, self.feedback.text().strip())
        ed.dirty = True
        self.refresh()
        ed.notify("sequence_list")
        hub.status.emit(f"Marked {decision}. The Coach will learn from it (Train tab → Learn from my reviews).")

    def _judge(self) -> None:
        ed = hub.editor
        if ed is None:
            return
        seq_id = ed.seq["id"]
        src = (ed.seq["meta"].get("source") or {}).get("media")
        result: dict[str, Any] = {}

        def work(log: Any) -> None:
            # Share ed's lock by reusing ed directly with sequence pinned
            with ed.lock:
                seq = next((s for s in ed.project["sequences"] if s["id"] == seq_id), ed.seq)
            result["v"] = crew.judge(ed, seq, ed.transcript(src) if src else None, crew.options(), log)

        def done(job: dict[str, Any]) -> None:
            if job["status"] == "done" and "v" in result:
                with ed.lock:
                    seq = next((s for s in ed.project["sequences"] if s["id"] == seq_id), None)
                    if seq is not None:
                        seq["meta"]["judge"] = result["v"]
                        ed.dirty = True
                self.refresh()
                ed.notify("sequence_list")
                hub.status.emit(f"Judge: {result['v']['score']:g}/10")
            else:
                hub.status.emit(f"Judge failed: {job.get('error')}")

        hub.status.emit("The Judge is watching…")
        hub.run("judge", work, done, project_id=ed.project["id"])

    def _package(self) -> None:
        ed = hub.editor
        if ed is None:
            return
        seq_id = ed.seq["id"]
        src = (ed.seq["meta"].get("source") or {}).get("media")
        saved_brief = ((ed.project.get("agent") or {}).get(src) or {}).get("brief") if src else None
        brief = saved_brief or {"packager_style": "Accurate, curiosity-driven, punchy, no clickbait."}

        def work(log: Any) -> None:
            with ed.lock:
                seq = next((s for s in ed.project["sequences"] if s["id"] == seq_id), ed.seq)
            crew.package(ed, [seq], brief, crew.options(), log)

        hub.status.emit("The Packager is writing…")
        hub.run("package", work, lambda job: (
            self.refresh(), ed.notify("sequence_list"),
            hub.status.emit("Packaging rewritten" if job["status"] == "done" else f"Packager failed: {job.get('error')}")
        ), project_id=ed.project["id"])
