"""The Generate page: make a video from scratch.

Left: the design chat with the Producer agent, and your reference photos/screenshots.
Middle: the script and shot list the two of you are writing: every field is editable, every shot re-doable.
Right: the narrator, the video engine (free storyboard drafts or Higgsfield), checks, and the Make button.
The finished cut is an ordinary sequence, so it opens in the Edit tab like any other.
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QInputDialog, QLabel, QLineEdit, QListView, QListWidget,
                               QListWidgetItem, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
                               QSizePolicy, QStackedWidget, QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from .. import store
from ..core import styles as ST
from ..core.ops import Editor
from ..gen import build, higgsfield, localvoice, narrator, producer
from ..gen import production as P
from ..jobs import JOBS
from . import theme
from .state import hub
from .widgets import (FlowLayout, Form, LogView, Slider, button, check, clear_layout, combo, hbox, label, panel, pill,
                      scroll, set_combo, vbox)

ENGINES = [("Storyboard draft (free, instant)", "draft"), ("Higgsfield (real generated video)", "higgsfield")]
RESOLUTIONS = ["480p", "720p", "1080p"]


def _repolish(w: QWidget, name: str) -> None:
    w.setObjectName(name)
    w.style().unpolish(w)
    w.style().polish(w)


def _flex(w: QWidget, least: int = 70) -> QWidget:
    """Let a control shrink with its column instead of pushing the column wider than the panel."""
    w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    w.setMinimumWidth(least)
    return w


def _pill_name(tone: str) -> str:
    return {"good": "pill_good", "warn": "pill_warn", "bad": "pill_bad", "accent": "pill_accent"}.get(tone, "pill")


class ChatInput(QPlainTextEdit):
    """Enter sends, Shift+Enter makes a new line."""
    send = Signal()

    def keyPressEvent(self, e: Any) -> None:  # noqa: N802
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.send.emit()
            return
        super().keyPressEvent(e)


class Thumb(QLabel):
    clicked = Signal()

    def mousePressEvent(self, e: Any) -> None:  # noqa: N802
        self.clicked.emit()


class ShotCard(QFrame):
    """One shot of the plan: its narration line, its visual prompt, its status and its takes."""

    def __init__(self, page: "GeneratePage", shot: dict[str, Any]) -> None:
        super().__init__()
        self.page, self.shot = page, shot
        self.setObjectName("card")
        self.num = label("1", "h2")
        self.num.setFixedWidth(22)
        self.thumb = Thumb()
        self.thumb.setFixedSize(72, 128)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.thumb.setToolTip("Click to play this shot's current take")
        self.thumb.clicked.connect(self._play_take)
        self.narration = QPlainTextEdit(shot.get("narration", ""))
        self.narration.setPlaceholderText("What the narrator says over this shot (leave empty for a silent beat)")
        self.narration.setFixedHeight(52)
        self.visual = QPlainTextEdit(shot.get("visual", ""))
        self.visual.setPlaceholderText("What the video model should generate: subject, action, setting, light, framing")
        self.visual.setFixedHeight(62)
        self.motion = QLineEdit(shot.get("motion", ""))
        self.motion.setPlaceholderText("Camera move (slow push in, orbit, handheld…)")
        self.text = QLineEdit(shot.get("text", ""))
        self.text.setPlaceholderText("Words on screen (optional)")
        self.text.setMaximumWidth(210)
        self.refs_wrap = QWidget()
        self.refs_lay = FlowLayout(self.refs_wrap, spacing=4)
        self.state = pill("", "neutral")
        self.info = label("", "muted")
        self.info.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px;")
        self.hear = button("Hear", lambda: page.hear(self.shot), tip="Play this line in the narrator's voice", icon_name="play")
        self.redo = button("Re-shoot", lambda: page.reshoot(self.shot),
                           tip="Make a new take of this shot with the current prompt (earlier takes are kept)")
        self.takes = button("Takes", self._takes_menu, tip="Choose between the takes made for this shot")
        up = self._tool("▲", "Move this shot earlier", lambda: page.move_shot(self.shot, -1))
        down = self._tool("▼", "Move this shot later", lambda: page.move_shot(self.shot, 1))
        kill = self._tool("✕", "Delete this shot", lambda: page.delete_shot(self.shot))
        for w, key in ((self.narration, "narration"), (self.visual, "visual")):
            w.textChanged.connect(lambda w=w, key=key: page.edit_shot(self.shot, key, w.toPlainText()))
        for w, key in ((self.motion, "motion"), (self.text, "text")):
            w.textEdited.connect(lambda v, key=key: page.edit_shot(self.shot, key, v))
        left = vbox(self.num, None, up, down, kill, spacing=2)
        mid = vbox(self.narration, self.visual, hbox(self.motion, self.text, spacing=6), self.refs_wrap, spacing=5)
        right = vbox(self.state, self.info, None, self.hear, self.redo, self.takes, spacing=5)
        self.setLayout(hbox(left, self.thumb, mid, right, spacing=9, margins=(10, 9, 10, 9)))
        self.layout().setStretch(2, 1)
        self._thumb_path = None
        self.build_refs()
        self.sync()

    @staticmethod
    def _tool(text: str, tip: str, on: Any) -> QToolButton:
        b = QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.setFixedSize(22, 20)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda _=False: on())
        return b

    def build_refs(self) -> None:
        clear_layout(self.refs_lay)
        g = self.page.g
        refs = g["refs"] if g else []
        for r in refs:
            b = QPushButton(f'{r["id"]} {r["name"][:14]}')
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setChecked(r["id"] in (self.shot.get("refs") or []))
            b.setToolTip(f'Use reference "{r["name"]}" for this shot')
            b.setStyleSheet(f"QPushButton:checked {{ background: {theme.ACCENT_SOFT}; border-color: {theme.ACCENT}; color: white; }}")
            b.toggled.connect(lambda on, rid=r["id"]: self.page.toggle_ref(self.shot, rid, on))
            self.refs_lay.addWidget(b)
        self.refs_wrap.setVisible(bool(refs))

    def sync(self) -> None:
        """Status, timing and thumbnail (never touches the text being typed)."""
        g = self.page.g
        if not g:
            return
        shots = g["plan"]["shots"]
        self.num.setText(str(shots.index(self.shot) + 1) if self.shot in shots else "?")
        tone, words = P.shot_state(g, self.shot)
        if self.shot.get("error") and not P.take_ready(g, self.shot):
            tone, words = "bad", "failed"
            self.state.setToolTip(self.shot["error"])
        else:
            self.state.setToolTip("")
        self.state.setText(words)
        _repolish(self.state, _pill_name(tone))
        take = P.picked(self.shot)
        n_takes = len(self.shot.get("takes") or [])
        self.info.setText(f"about {P.shot_seconds(self.shot):.1f}s" + (f" · {n_takes} takes" if n_takes > 1 else ""))
        self.takes.setVisible(n_takes > 1)
        self.hear.setEnabled(bool((self.shot.get("narration") or "").strip()))
        path = (take or {}).get("thumb")
        if path != self._thumb_path:
            self._thumb_path = path
            pm = QPixmap(path) if path and Path(path).exists() else QPixmap()
            if pm.isNull():
                self.thumb.setPixmap(QPixmap())
                self.thumb.setText("no take\nyet")
                self.thumb.setStyleSheet(f"background: {theme.BG}; border: 1px dashed {theme.BORDER_HI}; border-radius: 6px; "
                                         f"color: {theme.SUBTLE}; font-size: 10px;")
            else:
                self.thumb.setText("")
                self.thumb.setStyleSheet("border-radius: 6px;")
                self.thumb.setPixmap(pm.scaled(72, 128, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                               Qt.TransformationMode.SmoothTransformation).copy(0, 0, 72, 128))

    def _play_take(self) -> None:
        take = P.picked(self.shot)
        if take:
            QDesktopServices.openUrl(QUrl.fromLocalFile(take["path"]))
        else:
            hub.status.emit("This shot has no take yet")

    def _takes_menu(self) -> None:
        menu = QMenu(self)
        for t in self.shot.get("takes") or []:
            if not Path(t["path"]).exists():
                continue
            what = "storyboard" if t.get("engine") == "draft" else t.get("model", "")
            act = menu.addAction(f'{t["id"]} · {what} · {t.get("dur", 0):.1f}s · {t.get("ts", "")[11:16]}')
            act.setCheckable(True)
            act.setChecked(t["id"] == self.shot.get("pick"))
            act.triggered.connect(lambda _=False, tid=t["id"]: self.page.pick_take(self.shot, tid))
        menu.exec(self.takes.mapToGlobal(self.takes.rect().bottomLeft()))


class GeneratePage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self._job: str | None = None
        self._job_kind = ""
        self._loading = False
        self._cards: list[ShotCard] = []
        self._after_voice: dict[str, Any] | None = None
        self._hf_asked = False
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self._soon = QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(600)
        self._soon.timeout.connect(self._sync)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._start_page())
        self.stack.addWidget(self._work_page())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(self.stack)

        paste = QShortcut(QKeySequence("Ctrl+Shift+V"), self)
        paste.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        paste.activated.connect(self._paste_ref)
        hub.project_changed.connect(self._load)
        hub.edited.connect(lambda w: self._soon.start() if w == "gen" else None)
        hub.job_log.connect(self._on_log)
        hub.library_changed.connect(self._fill_styles)
        self._load()

    # ------------------------------------------------------------ what is open
    @property
    def ed(self) -> Editor | None:
        ed = hub.editor
        return ed if ed is not None and P.is_production(ed.project) else None

    @property
    def g(self) -> dict[str, Any] | None:
        ed = self.ed
        return P.gen(ed) if ed else None

    # ------------------------------------------------------------ start page
    def _start_page(self) -> QWidget:
        self.brief = QPlainTextEdit()
        self.brief.setPlaceholderText(
            "Describe the video you want made from scratch.\n\n"
            "\"A 30 second explainer on why lighthouses use Fresnel lenses, moody coastal look, calm documentary voice\"\n\n"
            "The Producer drafts a script and shot list you can change by talking or by typing straight into it. "
            "A narrator reads it, each shot is generated, and the finished cut opens in the editor.")
        self.brief.setMinimumHeight(150)
        self.start_len = combo([(f"about {n} seconds", n) for n in P.LENGTHS], current=30)
        self.prods = QListWidget()
        self.prods.itemDoubleClicked.connect(lambda it: self._open(it.data(Qt.ItemDataRole.UserRole)))
        left = vbox(
            label("Make a video from scratch", "h1"),
            label("Design it with the Producer, add photos or screenshots as references, hear the narrator read the "
                  "script, then generate the shots. Draft the whole thing for free as a storyboard first, and switch "
                  "to Higgsfield when the script and pacing are right.", "muted", wrap=True),
            self.brief,
            hbox(label("Length", "muted"), self.start_len, None,
                 button("Start designing", self._start, "primary", icon_name="create")),
            None, spacing=10, margins=(18, 16, 18, 16))
        right = vbox(
            label("Your generated videos", "h2"), self.prods,
            hbox(button("Open", lambda: self._open_selected(), "primary", icon_name="edit"), None),
            spacing=8, margins=(18, 16, 18, 16))
        w = QWidget()
        w.setLayout(hbox(panel(left), panel(right), spacing=10))
        w.layout().setStretch(0, 5)
        w.layout().setStretch(1, 4)
        return w

    def _list_productions(self) -> None:
        self.prods.clear()
        for p in store.list_projects():
            full = store.read_json(store.project_dir(p["id"]) / "project.json") or {}
            if not P.is_production(full):
                continue
            plan = (full.get("gen") or {}).get("plan") or {}
            built = (full.get("gen") or {}).get("built")
            it = QListWidgetItem(f'{p["name"][:52]}   ·   {len(plan.get("shots") or [])} shots'
                                 + ("   ·   cut built" if built else "") + f'   ·   {p["updated"].replace("T", " ")[:16]}')
            it.setData(Qt.ItemDataRole.UserRole, p["id"])
            self.prods.addItem(it)

    def _start(self) -> None:
        brief = self.brief.toPlainText().strip()
        if not brief:
            hub.status.emit("Describe the video first")
            return
        p = P.new_project()
        p["gen"]["settings"]["length"] = self.start_len.currentData()
        store.save_project(p)
        self.brief.clear()
        hub.open_project(p["id"])
        self._send(brief)

    def _open(self, pid: str) -> None:
        if JOBS.running_for(pid) and not (hub.editor and hub.editor.project["id"] == pid):
            hub.status.emit("That video is still being worked on")
            return
        try:
            hub.open_project(pid)
        except KeyError as e:
            hub.status.emit(str(e))

    def _open_selected(self) -> None:
        it = self.prods.currentItem()
        if it:
            self._open(it.data(Qt.ItemDataRole.UserRole))

    # ------------------------------------------------------------ work page
    def _work_page(self) -> QWidget:
        # --- top bar
        self.name = QLineEdit()
        self.name.setPlaceholderText("Working title")
        self.name.setMinimumWidth(300)
        self.name.setMaximumWidth(460)
        self.name.textEdited.connect(self._rename)
        self.length = combo([(f"about {n}s", n) for n in P.LENGTHS], lambda v: self._set("length", v))
        self.summary = label("", "muted")
        top = hbox(button("All videos", self._close, tip="Back to the list (this one is saved)"), self.name,
                   label("Length", "muted"), self.length, self.summary, None,
                   button("Open in editor", self._to_editor, tip="Open the built cut on the timeline", icon_name="edit"),
                   spacing=8)

        # --- left: design chat + references
        self.chat = QTextBrowser()
        self.chat.setOpenLinks(False)
        self.input = ChatInput()
        self.input.setPlaceholderText("Tell the Producer what to change… (Enter sends, Shift+Enter for a new line)")
        self.input.setFixedHeight(64)
        self.input.send.connect(lambda: self._send())
        self.send_btn = button("Send", lambda: self._send(), "primary")
        chips = QWidget()
        chips_lay = FlowLayout(chips, spacing=5)
        for s in producer.SUGGESTIONS:
            b = QPushButton(s)
            b.setObjectName("chip")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, s=s: self._send(s))
            chips_lay.addWidget(b)
        self.model_note = label("", "muted", wrap=True)
        self.model_note.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px;")
        self.refs = QListWidget()
        self.refs.setViewMode(QListView.ViewMode.IconMode)
        self.refs.setIconSize(QSize(72, 72))
        self.refs.setResizeMode(QListView.ResizeMode.Adjust)
        self.refs.setMovement(QListView.Movement.Static)
        self.refs.setFixedHeight(112)
        self.refs.setSpacing(4)
        self.refs.currentItemChanged.connect(lambda _a, _b: self._show_ref())
        self.ref_note = QLineEdit()
        self.ref_note.setPlaceholderText("What should be taken from this image? (\"this jacket\", \"this colour palette\")")
        self.ref_note.textEdited.connect(lambda v: self._edit_ref("note", v))
        self.ref_use = combo(P.REF_USES, lambda v: self._edit_ref("use", v))
        self.ref_use.setToolTip("First frame: the shot starts on exactly this image. Otherwise it guides the look or the subject.")
        left = vbox(
            label("Design chat", "h2"), self.chat, chips, hbox(self.input, self.send_btn, spacing=6), self.model_note,
            hbox(label("References", "h2"), None,
                 button("Add…", self._add_refs, tip="Add photos or screenshots", icon_name="plus"),
                 button("Paste", self._paste_ref, tip="Paste a screenshot from the clipboard (Ctrl+Shift+V). You can also drop image files anywhere on this page."),
                 button("Remove", self._remove_ref)),
            self.refs, hbox(self.ref_use, self.ref_note, spacing=6),
            spacing=7, margins=(14, 12, 14, 12))
        left.setStretch(1, 1)

        # --- middle: the plan
        self.look = QPlainTextEdit()
        self.look.setPlaceholderText("The look every shot shares: medium, palette, light, lens, recurring characters. "
                                     "It is added to every shot's prompt so the shots match.")
        self.look.setFixedHeight(58)
        self.look.textChanged.connect(lambda: self._edit_plan("look", self.look.toPlainText()))
        self.hook = QLineEdit()
        self.hook.setPlaceholderText("Title card for the first seconds (optional)")
        self.hook.textEdited.connect(lambda v: self._edit_plan("hook_text", v))
        self.cards_host = QWidget()
        self.cards_lay = QVBoxLayout(self.cards_host)
        self.cards_lay.setContentsMargins(0, 0, 6, 0)
        self.cards_lay.setSpacing(7)
        self.empty = label("No shots yet. Tell the Producer about the video on the left, or add a shot by hand.", "muted", wrap=True)
        plan_form = Form(70)
        plan_form.row("Look", self.look)
        plan_form.row("Title card", self.hook)
        mid = vbox(hbox(label("Script and shots", "h2"), None, button("Add shot", self.add_shot, icon_name="plus")),
                   plan_form, self.empty, scroll(self.cards_host), spacing=7, margins=(14, 12, 8, 12))
        mid.setStretch(3, 1)

        # --- right: make it
        self.voice_engine = combo(narrator.ENGINES, lambda v: self._set_voice_engine(v))
        self.voice = combo([], lambda v: self._set("voice", v))
        self.tts = combo([(e, e) for e in higgsfield.SPEECH_ENGINES], lambda v: self._set("tts_variant", v))
        self.rate = Slider(-5, 6, 1, 0, "", default=1)
        self.rate.setToolTip("Speaking speed of the Windows voice")
        self.rate.finished.connect(lambda: self._set("rate", int(self.rate.value())))
        self.engine = combo(ENGINES, lambda v: self._set_engine(v))
        self.model = combo([], lambda v: self._set("video_model", v))
        self.res = combo([(r, r) for r in RESOLUTIONS], lambda v: self._set("resolution", v))
        self.keep_sound = check("Keep each shot's own sound, quietly, under the narrator", lambda on: self._set("keep_sound", on))
        self.extra = QLineEdit()
        self.extra.setPlaceholderText("Extra Higgsfield options (advanced, optional)")
        self.extra.setToolTip("Added to every generate command as typed, e.g.  --generate_audio false")
        self.extra.editingFinished.connect(lambda: self._set("extra_args", self.extra.text().strip()))
        self.style = combo([], lambda v: self._set("style", v))
        self.captions = check("Captions", lambda on: self._set("captions", on), True)
        self.music = check("Music", lambda on: self._set("music", on), True)
        self.hf = label("", "muted", wrap=True)
        self.hf.setStyleSheet("font-size: 11px;")
        self.hf_connect = button("Connect Higgsfield", self._connect_hf, "primary",
                                 tip="Sign this app in to your Higgsfield account (opens your browser)")
        self.hf_row = QWidget()
        self.hf_row.setLayout(hbox(self.hf_connect, button("Check connection", self._check_hf),
                                   button("How it works", self._how_hf), None, spacing=6))
        self.use_unlim = check("Use my plan's free unlimited generations when a model has them",
                               lambda on: self._set("use_unlim", on), True)
        self.checks = label("", "", wrap=True)
        self.checks.setTextFormat(Qt.TextFormat.RichText)
        self.make_btn = button("Make the video", self._make, "primary", icon_name="create")
        self.make_btn.setMinimumHeight(36)
        self.cut_btn = button("Rebuild cut", lambda: self._run(("cut",)),
                              tip="Lay the shots on the timeline again with the current takes, style, captions and music")
        self.stop_btn = button("Stop", self._stop, icon_name="stop")
        self.log = LogView("Progress shows up here.")
        f = Form(64)
        f.head("Narrator")
        for cb in (self.voice_engine, self.voice, self.tts, self.engine, self.model, self.style):
            _flex(cb)
        f.row("Voice", self.voice_engine)
        f.row("", self.voice, button("Sample", self._sample, tip="Hear this voice"))
        self.f5_row = f.row("", button("Add voice…", self._add_voice, icon_name="plus",
                                       tip="Make a voice from a recording: 5 to 12 seconds of one person speaking clearly. "
                                           "F5-TTS then reads your script in that voice. Use voices you have the right to use: "
                                           "your own, or someone's who agreed."),
                            button("Edit words", self._edit_voice, tip="Correct the words written down for this voice's sample"),
                            button("Remove", self._remove_voice))
        self.tts_row = f.row("Engine", self.tts)
        self.rate_row = f.row("Speed", self.rate)
        f.head("Shots")
        f.row("Made by", self.engine)
        self.model_row = f.row("Model", self.model, self.res)
        f.add(self.hf)
        f.add(self.hf_row)
        self.adv = QWidget()
        self.adv.setLayout(vbox(self.keep_sound, self.use_unlim, self.extra, spacing=5))
        f.add(self.adv)
        f.head("Finish")
        f.row("Style", self.style)
        f.row("Add", self.captions, self.music)
        f.head("Before you make it")
        f.add(self.checks)
        side = QWidget()
        side.setLayout(vbox(f, spacing=6, margins=(0, 0, 6, 0)))
        right = vbox(scroll(side), hbox(self.make_btn, spacing=6), hbox(self.cut_btn, self.stop_btn, None, spacing=6), self.log,
                     spacing=7, margins=(14, 12, 14, 12))
        right.setStretch(0, 5)
        right.setStretch(3, 2)

        split = QSplitter(Qt.Orientation.Horizontal)
        for lay_ in (left, mid, right):
            split.addWidget(panel(lay_))
        split.setSizes([410, 620, 430])
        split.setChildrenCollapsible(False)
        w = QWidget()
        w.setLayout(vbox(top, split, spacing=8))
        w.layout().setStretch(1, 1)
        return w

    # ------------------------------------------------------------ loading
    def refresh(self) -> None:
        if self.ed is None:
            self._list_productions()
        else:
            self._fill_styles()
            self._model_note()
            self._sync()

    def _load(self) -> None:
        ed = self.ed
        if self._job and JOBS.get(self._job) and JOBS.get(self._job)["status"] != "running":
            self._job = None
        self.player.stop()
        if ed is None:
            self.stack.setCurrentIndex(0)
            self._list_productions()
            return
        g = P.gen(ed)
        s = g["settings"]
        self._loading = True
        self.stack.setCurrentIndex(1)
        self.name.setText(ed.project.get("name", ""))
        set_combo(self.length, int(s["length"]))
        self.look.setPlainText(g["plan"].get("look", ""))
        self.hook.setText(g["plan"].get("hook_text", ""))
        set_combo(self.voice_engine, s["voice_engine"])
        set_combo(self.tts, s["tts_variant"])
        self.rate.set(s["rate"])
        set_combo(self.engine, s["engine"])
        set_combo(self.res, s["resolution"])
        self.keep_sound.setChecked(bool(s["keep_sound"]))
        self.use_unlim.setChecked(bool(s.get("use_unlim", True)))
        self.extra.setText(s.get("extra_args", ""))
        self.captions.setChecked(bool(s["captions"]))
        self.music.setChecked(bool(s["music"]))
        self._fill_styles()
        self._fill_models()
        self._fill_voices()
        self._loading = False
        self.log.clear()
        self._render_chat()
        self._fill_refs()
        self._rebuild_cards()
        self._model_note()
        self._busy(bool(self._job))

    def _fill_styles(self) -> None:
        g = self.g
        if not g:
            return
        self.style.clear()
        self.style.addItem("Producer picks", "auto")
        for st in ST.list_styles():
            self.style.addItem(("★ " if st.get("learned") else "") + st["name"], st["id"])
        set_combo(self.style, g["settings"]["style"])

    def _fill_models(self) -> None:
        g = self.g
        self.model.clear()
        for name, mid in higgsfield.video_models():
            self.model.addItem(name, mid)
        if g:
            set_combo(self.model, g["settings"]["video_model"])

    def _fill_voices(self) -> None:
        g = self.g
        if not g:
            return
        s = g["settings"]
        self.voice.clear()
        engine = s["voice_engine"]
        found = narrator.voices(engine)
        if not found:
            self.voice.addItem({"higgsfield": "Connect Higgsfield to list its voices", "piper": "No Piper voices found",
                                "f5": "Add a voice sample first"}.get(engine, "Default voice"), "")
        for name, vid in found:
            self.voice.addItem(name, vid)
        if s["voice"] and self.voice.findData(s["voice"]) >= 0:
            set_combo(self.voice, s["voice"])
        elif found:
            s["voice"] = found[0][1]
        hf = engine == "higgsfield"
        self.tts_row.setVisible(hf)
        self.rate_row.setVisible(not hf)
        self.f5_row.setVisible(engine == "f5")

    def _model_note(self) -> None:
        prof = store.get_profile(store.model_for("producer")) or {}
        note = f'Producer model: {prof.get("label", "?")}'
        if prof.get("provider") == "mock":
            note += f' — <span style="color:{theme.WARN}">the offline Mock model writes filler. Pick a real model for the Producer in Settings.</span>'
        elif self.g and self.g["refs"] and not prof.get("vision"):
            note += f' — <span style="color:{theme.WARN}">this model can\'t see images: it only reads your notes on the references.</span>'
        self.model_note.setText(note)

    # ------------------------------------------------------------ chat
    def _render_chat(self, pending: str = "", error: str = "") -> None:
        g = self.g
        if not g:
            return
        parts = []
        turns = list(g["chat"])
        if pending and not (turns and turns[-1]["role"] == "user" and turns[-1]["text"] == pending):
            turns.append({"role": "user", "text": pending})
        if not turns:
            parts.append(f'<p style="color:{theme.MUTED}">Say what the video is about, who it is for and how it should feel. '
                         "The Producer writes the script and shots; you can also edit them directly in the middle.</p>")
        for t in turns:
            mine = t["role"] == "user"
            body = html.escape(t["text"]).replace("\n", "<br>")
            extra = f'<br><span style="color:{theme.GOOD}; font-size:11px">✓ plan updated</span>' if t.get("changed") else ""
            parts.append(f'<p style="margin:8px 0"><b style="color:{theme.CYAN if mine else theme.ACCENT_HI}">'
                         f'{"You" if mine else "Producer"}</b><br>{body}{extra}</p>')
        if pending:
            parts.append(f'<p style="color:{theme.MUTED}"><i>The Producer is thinking…</i></p>')
        if error:
            parts.append(f'<p style="color:{theme.BAD}">{html.escape(error)}</p>')
        self.chat.setHtml("".join(parts))
        self.chat.verticalScrollBar().setValue(self.chat.verticalScrollBar().maximum())

    def _send(self, text: str | None = None) -> None:
        ed = self.ed
        text = (text if text is not None else self.input.toPlainText()).strip()
        if ed is None or not text:
            return
        if self._job:
            hub.status.emit("Wait for the current step to finish (or Stop it)")
            return
        self.input.clear()
        self._render_chat(pending=text)
        self._job_kind = "chat"
        self._job = hub.run("producer", lambda log: producer.chat(ed, text, log), done=self._chat_done,
                            project_id=ed.project["id"], exclusive=True)
        if not self._job:
            self._render_chat(error="Something else is running on this project. Try again in a moment.")
        self._busy(bool(self._job))

    def _chat_done(self, job: dict[str, Any]) -> None:
        self._job = None if self._job == job["id"] else self._job
        self._busy(bool(self._job))
        if self.ed is None:
            return
        err = "" if job["status"] == "done" else ("Stopped." if job["status"] == "cancelled" else job.get("error") or "It failed.")
        self._loading = True
        self.name.setText(self.ed.project.get("name", ""))
        self.look.setPlainText(self.g["plan"].get("look", ""))
        self.hook.setText(self.g["plan"].get("hook_text", ""))
        self._loading = False
        self._render_chat(error=err)
        self._rebuild_cards()

    # ------------------------------------------------------------ references
    def _fill_refs(self) -> None:
        g = self.g
        cur = self.refs.currentItem().data(Qt.ItemDataRole.UserRole) if self.refs.currentItem() else None
        self.refs.clear()
        for r in (g["refs"] if g else []):
            pm = QPixmap(r["path"])
            it = QListWidgetItem(QIcon(pm.scaled(144, 144, Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation)) if not pm.isNull() else QIcon(), r["id"])
            it.setData(Qt.ItemDataRole.UserRole, r["id"])
            it.setToolTip(f'{r["name"]}\n{r.get("note") or "(no note yet)"}')
            self.refs.addItem(it)
            if r["id"] == cur:
                self.refs.setCurrentItem(it)
        if self.refs.count() and not self.refs.currentItem():
            self.refs.setCurrentRow(self.refs.count() - 1)
        self._show_ref()
        for c in self._cards:
            c.build_refs()
        self._model_note()

    def _cur_ref(self) -> dict[str, Any] | None:
        it, g = self.refs.currentItem(), self.g
        return P.ref(g, it.data(Qt.ItemDataRole.UserRole)) if it and g else None

    def _show_ref(self) -> None:
        r = self._cur_ref()
        for w in (self.ref_note, self.ref_use):
            w.setEnabled(r is not None)
        self.ref_note.setText((r or {}).get("note", ""))
        if r:
            set_combo(self.ref_use, r.get("use", "style"))

    def _edit_ref(self, key: str, value: Any) -> None:
        r, ed = self._cur_ref(), self.ed
        if r and ed:
            with ed.lock:
                r[key] = value
                P.touch(ed)
            self._soon.start()

    def _add_ref_files(self, files: list[str]) -> None:
        ed = self.ed
        if ed is None:
            return
        added = 0
        for f in files:
            try:
                P.add_ref(ed, f)
                added += 1
            except (RuntimeError, OSError) as e:
                hub.status.emit(str(e))
        if added:
            self._fill_refs()
            self.refs.setCurrentRow(self.refs.count() - 1)
            hub.status.emit(f"Added {added} reference(s). Say what to take from each, then tell the Producer to use them.")

    def _add_refs(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add reference photos or screenshots", "",
                                                "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif)")
        self._add_ref_files(files)

    def _paste_ref(self) -> None:
        ed = self.ed
        if ed is None:
            return
        md = QApplication.clipboard().mimeData()
        if md.hasUrls():
            files = [u.toLocalFile() for u in md.urls() if u.toLocalFile().lower().endswith(P.IMAGE_TYPES)]
            if files:
                self._add_ref_files(files)
                return
        img = QApplication.clipboard().image()
        if img.isNull():
            hub.status.emit("There is no image on the clipboard (take a screenshot with Win+Shift+S first)")
            return
        P.add_ref(ed, image=img)
        self._fill_refs()
        self.refs.setCurrentRow(self.refs.count() - 1)
        hub.status.emit("Screenshot added as a reference")

    def _remove_ref(self) -> None:
        r, ed = self._cur_ref(), self.ed
        if r and ed:
            P.remove_ref(ed, r["id"])
            self._fill_refs()
            self._sync()

    def dragEnterEvent(self, e: Any) -> None:  # noqa: N802
        if self.ed and e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(P.IMAGE_TYPES) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e: Any) -> None:  # noqa: N802
        self._add_ref_files([u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith(P.IMAGE_TYPES)])

    # ------------------------------------------------------------ the plan
    def _rebuild_cards(self) -> None:
        g = self.g
        clear_layout(self.cards_lay)
        self._cards = []
        for shot in (g["plan"]["shots"] if g else []):
            card = ShotCard(self, shot)
            self._cards.append(card)
            self.cards_lay.addWidget(card)
        self.cards_lay.addStretch(1)
        self.empty.setVisible(not self._cards)
        self._sync()

    def _edit_plan(self, key: str, value: str) -> None:
        ed = self.ed
        if ed is None or self._loading:
            return
        with ed.lock:
            P.gen(ed)["plan"][key] = value
            P.touch(ed)
        self._soon.start()

    def edit_shot(self, shot: dict[str, Any], key: str, value: str) -> None:
        ed = self.ed
        if ed is None or shot.get(key, "") == value:
            return
        with ed.lock:
            shot[key] = value
            P.touch(ed)
        self._soon.start()

    def toggle_ref(self, shot: dict[str, Any], rid: str, on: bool) -> None:
        ed = self.ed
        if ed is None:
            return
        with ed.lock:
            refs = [r for r in shot.get("refs") or [] if r != rid]
            shot["refs"] = refs + [rid] if on else refs
            P.touch(ed)
        self._soon.start()

    def add_shot(self) -> None:
        ed = self.ed
        if ed is None:
            return
        with ed.lock:
            shots = P.gen(ed)["plan"]["shots"]
            shots.append(P.new_shot({s["id"] for s in shots}))
            P.touch(ed)
        self._rebuild_cards()

    def delete_shot(self, shot: dict[str, Any]) -> None:
        ed = self.ed
        if ed is None or self._job:
            return
        with ed.lock:
            shots = P.gen(ed)["plan"]["shots"]
            if shot in shots:
                shots.remove(shot)
            P.touch(ed)
        self._rebuild_cards()

    def move_shot(self, shot: dict[str, Any], step: int) -> None:
        ed = self.ed
        if ed is None or self._job:
            return
        with ed.lock:
            shots = P.gen(ed)["plan"]["shots"]
            i = shots.index(shot) if shot in shots else -1
            j = i + step
            if i < 0 or not 0 <= j < len(shots):
                return
            shots[i], shots[j] = shots[j], shots[i]
            P.touch(ed)
        self._rebuild_cards()

    def pick_take(self, shot: dict[str, Any], tid: str) -> None:
        ed = self.ed
        if ed is None:
            return
        with ed.lock:
            shot["pick"] = tid
            P.touch(ed)
        self._sync()
        hub.status.emit("Take chosen. Rebuild the cut to see it on the timeline.")

    # ------------------------------------------------------------ settings
    def _set(self, key: str, value: Any) -> None:
        ed = self.ed
        if ed is None or self._loading:
            return
        with ed.lock:
            P.gen(ed)["settings"][key] = value
            P.touch(ed)
        self._sync()

    def _set_voice_engine(self, value: str) -> None:
        self._set("voice_engine", value)
        if self.g:
            self.g["settings"]["voice"] = ""
        self._fill_voices()
        self._sync()

    def _set_engine(self, value: str) -> None:
        self._set("engine", value)

    def _rename(self, text: str) -> None:
        ed = self.ed
        if ed:
            with ed.lock:
                ed.project["name"] = text.strip() or "New video"
                P.gen(ed)["plan"]["title"] = text.strip()
                P.touch(ed)

    def _check_hf(self) -> None:
        self.hf.setText("Checking the Higgsfield connection…")

        def done(_job: dict[str, Any]) -> None:
            st = higgsfield.peek()
            if st.get("need") == "workspace" and st.get("workspaces"):
                self._choose_workspace(st["workspaces"])
                return
            self._fill_models()
            self._fill_voices()
            self._sync()

        hub.run("higgsfield", lambda log: higgsfield.connect(), done=done)

    def _connect_hf(self) -> None:
        """Sign the app in to Higgsfield (the browser opens; the user approves there)."""
        self.hf.setText("Your browser is opening: approve ClipForge Studio on Higgsfield's page…")

        def done(job: dict[str, Any]) -> None:
            if job["status"] != "done":
                hub.status.emit("Higgsfield sign-in didn't finish: " + (job.get("error") or "stopped"))
            self._fill_models()
            self._fill_voices()
            self._sync()

        hub.run("higgsfield", lambda log: higgsfield.sign_in(log), done=done)

    def _choose_workspace(self, found: list[tuple[str, str]]) -> None:
        """Higgsfield bills a workspace: the user says which one, once."""
        labels = [name for name, _wid in found]
        name, ok = (labels[0], True) if len(labels) == 1 else QInputDialog.getItem(
            self, "Higgsfield workspace", "Which workspace should generations use (and bill to)?", labels, 0, False)
        if not ok:
            self._sync()
            return
        wid = found[labels.index(name)][1]
        self.hf.setText(f"Using workspace {name}…")

        def work(log: Any) -> None:
            higgsfield.use_workspace(wid)
            higgsfield.connect()

        def done(job: dict[str, Any]) -> None:
            if job["status"] != "done":
                hub.status.emit("Couldn't select the workspace: " + (job.get("error") or "stopped"))
            self._fill_models()
            self._fill_voices()
            self._sync()

        hub.run("higgsfield", work, done=done)

    def _how_hf(self) -> None:
        QMessageBox.information(
            self, "Connect Higgsfield",
            "Click Connect Higgsfield: your browser opens on Higgsfield's own sign-in page, you approve ClipForge "
            "Studio there, and the app is connected. It uses Higgsfield's connector for AI apps (MCP), which works "
            "on every plan including trials, and bills the same account and credits as the Higgsfield skill.\n\n"
            "The app never sees your password. It keeps only the sign-in token Higgsfield hands back, in its data "
            "folder (data/higgsfield). Nothing is generated without asking you first: before each run the app "
            "shows Higgsfield's own credit estimate and your balance.")

    # ------------------------------------------------------------ status
    def _sync(self) -> None:
        ed, g = self.ed, self.g
        if ed is None or g is None:
            return
        s = g["settings"]
        for c in self._cards:
            c.sync()
        todo = P.todo(ed)
        total = P.total_seconds(g["plan"])
        self.summary.setText(f'{todo["shots"]} shots · about {total:.0f}s' if todo["shots"] else "")
        hf = s["engine"] == "higgsfield"
        uses_hf = hf or s["voice_engine"] == "higgsfield"
        self.model_row.setVisible(hf)
        self.adv.setVisible(hf)
        st = higgsfield.peek() if uses_hf else None
        if st and st.get("unchecked") and not self._hf_asked:
            self._hf_asked = True
            self._check_hf()
        self.hf.setVisible(uses_hf)
        self.hf_row.setVisible(uses_hf)
        if st:
            self.hf_connect.setVisible(not st["ready"] and st.get("via") != "mcp" or st.get("need") == "signin")
            self.extra.setVisible(st.get("via") != "mcp")
            self.hf.setText(st["detail"])
            self.hf.setStyleSheet(f"font-size: 11px; color: {theme.GOOD if st['ready'] else theme.WARN};")
        icons = {"bad": ("✕", theme.BAD), "warn": ("!", theme.WARN), "good": ("✓", theme.GOOD)}
        self.checks.setText("<br>".join(f'<span style="color:{icons[lv][1]}"><b>{icons[lv][0]}</b></span> {html.escape(msg)}'
                                        for lv, msg in P.preflight(ed)))
        if not todo["shots"]:
            text = "Make the video"
        elif not todo["record"] and not todo["shoot"]:
            text = "Build the cut" if not g.get("built") else "Everything is made: rebuild the cut"
        else:
            bits = ([f'{todo["record"]} line(s) to record'] if todo["record"] else []) + \
                   ([f'{todo["shoot"]} shot(s) to {"generate" if hf else "draft"}'] if todo["shoot"] else [])
            text = ("Generate with Higgsfield" if hf else "Make the storyboard draft") + ": " + ", ".join(bits)
        self.make_btn.setText(text)
        self._busy(bool(self._job))

    def _busy(self, on: bool) -> None:
        g = self.g
        has = bool(g and g["plan"]["shots"])
        self.send_btn.setEnabled(not on)
        self.make_btn.setEnabled(not on and has)
        self.cut_btn.setEnabled(not on and has)
        self.stop_btn.setEnabled(on)
        self.cards_host.setEnabled(not (on and self._job_kind == "chat"))   # the plan is about to be replaced

    def _on_log(self, jid: str, line: str) -> None:
        if jid == self._job:
            self.log.add(line)
            if self._job_kind != "chat":
                self._soon.start()

    # ------------------------------------------------------------ making
    def _run(self, steps: tuple[str, ...], only: list[str] | None = None, force: bool = False, kind: str = "make") -> bool:
        ed = self.ed
        if ed is None:
            return False
        if self._job:
            hub.status.emit("Wait for the current step to finish (or Stop it)")
            return False
        self._job_kind = kind
        self._job = hub.run("generate", lambda log: build.make(ed, log, steps, only, force), done=self._made,
                            project_id=ed.project["id"], exclusive=True)
        if not self._job:
            return False
        self._busy(True)
        return True

    def _make(self) -> None:
        ed, g = self.ed, self.g
        if ed is None or g is None:
            return
        todo = P.todo(ed)
        bad = [m for lv, m in P.preflight(ed) if lv == "bad"]
        if bad:
            QMessageBox.warning(self, "Not ready yet", "\n".join(bad))
            return
        s = g["settings"]
        if s["engine"] == "higgsfield" and todo["shoot"]:
            need = [sh for sh in g["plan"]["shots"] if sh.get("visual", "").strip() and not P.take_ready(g, sh)]
            self._confirm_spend(need, lambda: self._run(("voice", "video", "cut")))
            return
        self._run(("voice", "video", "cut"))

    def _confirm_spend(self, shots: list[dict[str, Any]], then: Any) -> None:
        """Ask Higgsfield what these shots cost (nothing is generated), then ask the user before spending."""
        ed, g = self.ed, self.g
        if ed is None or g is None or self._job:
            return
        s = dict(g["settings"])
        lengths = [P.shot_seconds(sh) for sh in shots]
        found: dict[str, Any] = {}

        def work(log: Any) -> None:
            log("asking Higgsfield what this will cost (nothing is generated yet)")
            prices: dict[Any, float | None] = {}
            info = higgsfield.model_info(s["video_model"])
            for secs in lengths:
                flags = higgsfield.video_flags(s["video_model"], secs, s["aspect"], s["resolution"],
                                               sound=bool(s.get("keep_sound")), info=info)
                key = flags.get("duration")
                if key not in prices:
                    prices[key] = higgsfield.cost(s["video_model"], "a short video clip", flags)
                found.setdefault("each", []).append(prices[key])
            found["status"] = higgsfield.status(refresh=False)
            try:                                               # a fresh balance for the dialog
                found["status"] = higgsfield.connect()
            except Exception:  # noqa: BLE001
                pass

        def done(job: dict[str, Any]) -> None:
            self._job = None if self._job == job["id"] else self._job   # a newer step may already be running
            self._busy(bool(self._job))
            if job["status"] != "done":
                hub.status.emit("Couldn't reach Higgsfield for a cost estimate: " + (job.get("error") or "stopped"))
                return
            each = found.get("each") or []
            known = [c for c in each if c is not None]
            st = found.get("status") or higgsfield.peek()
            have = st.get("credits")
            if each and len(known) == len(each):
                price = f"Higgsfield estimates {sum(known):g} credits for this."
                if have is not None and sum(known) > have:
                    price += (f"\n\nThat is MORE than the {have:g} credits on your account: some shots would fail. "
                              "Pick a cheaper model, a lower resolution, or fewer shots.")
            else:
                price = "Higgsfield didn't give a cost estimate, so the credit cost is unknown."
            acct = st["detail"]
            ok = QMessageBox.question(
                self, "Generate with Higgsfield",
                f'Generate {len(shots)} shot(s) with {s["video_model"]} on your Higgsfield account?\n\n'
                f"{price}\n{acct}\n\nShots already made from the same prompt are kept, not generated again.")
            if ok == QMessageBox.StandardButton.Yes:
                then()

        self._job_kind = "estimate"
        self._job = hub.run("higgsfield", work, done=done, project_id=ed.project["id"], exclusive=True)
        self._busy(bool(self._job))

    def _made(self, job: dict[str, Any]) -> None:
        if self._job != job["id"]:                             # a newer step is already running: leave it be
            self._sync()
            return
        kind, self._job = self._job_kind, None
        self._busy(False)
        if self.ed is None:
            return
        self._sync()
        if job["status"] == "error":
            self.log.add("ERROR: " + (job.get("error") or "it failed") + "\nEverything made so far is kept: fix it and press Make again.")
            hub.status.emit("Generation stopped on an error: see the log on the Generate tab")
        elif job["status"] == "cancelled":
            self.log.add("Stopped. Everything made so far is kept: Make carries on from here.")
        elif kind == "hear" and self._after_voice:
            shot, self._after_voice = self._after_voice, None
            self.hear(shot)
        elif kind == "make" and self.g.get("built"):
            hub.status.emit("The cut is built: Open in editor to watch and refine it")

    def _stop(self) -> None:
        if self._job:
            hub.cancel(self._job)
            hub.status.emit("Stopping…")

    def hear(self, shot: dict[str, Any]) -> None:
        g = self.g
        if g is None:
            return
        if P.voice_ready(shot, g["settings"]):
            self.player.stop()
            self.player.setSource(QUrl())
            self.player.setSource(QUrl.fromLocalFile(shot["voice"]["path"]))
            self.player.play()
        elif self._run(("voice",), only=[shot["id"]], kind="hear"):
            self._after_voice = shot

    def reshoot(self, shot: dict[str, Any]) -> None:
        g = self.g
        if g is None:
            return
        go = lambda: self._run(("voice", "video"), only=[shot["id"]], force=True)  # noqa: E731
        if g["settings"]["engine"] == "higgsfield":
            self._confirm_spend([shot], go)
        else:
            go()

    def _sample(self) -> None:
        g, ed = self.g, self.ed
        if g is None or ed is None or self._job:
            return
        s = dict(g["settings"])
        out = P.folder(ed, "voice") / "_sample.wav"

        def work(log: Any) -> None:
            try:
                narrator.speak(narrator.SAMPLE, out, log, s["voice_engine"], s["voice"], int(s["rate"]), s["tts_variant"])
            finally:
                narrator.release()

        def done(job: dict[str, Any]) -> None:
            self._job = None if self._job == job["id"] else self._job   # a newer step may already be running
            self._busy(bool(self._job))
            if job["status"] == "done":
                self.player.stop()
                self.player.setSource(QUrl())
                self.player.setSource(QUrl.fromLocalFile(str(out)))
                self.player.play()
            else:
                hub.status.emit("Couldn't play a sample: " + (job.get("error") or "stopped"))

        self._job_kind = "sample"
        self._job = hub.run("narrator", work, done=done, project_id=ed.project["id"], exclusive=True)
        self._busy(bool(self._job))

    # ------------------------------------------------------------ F5 voices
    def _add_voice(self) -> None:
        ed = self.ed
        if ed is None or self._job:
            return
        path, _ = QFileDialog.getOpenFileName(self, "A recording of the voice (5 to 12 seconds of clear speech)", "",
                                              "Audio or video (*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mov *.mkv *.webm)")
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Add voice", "Name this voice:", text=Path(path).stem[:30])
        if not ok or not name.strip():
            return
        made: dict[str, Any] = {}

        def work(log: Any) -> None:
            made["voice"] = localvoice.add_voice(path, name.strip(), log)

        def done(job: dict[str, Any]) -> None:
            self._job = None if self._job == job["id"] else self._job   # a newer step may already be running
            self._busy(bool(self._job))
            voice = made.get("voice")
            if job["status"] != "done" or not voice:
                hub.status.emit("Couldn't add that voice: " + (job.get("error") or "stopped"))
                return
            self._confirm_words(voice)
            self._set("voice", voice["id"])
            self._fill_voices()
            self._sync()
            hub.status.emit(f'Voice "{voice["name"]}" added: press Sample to hear it')

        self._job_kind = "voice"
        self._job = hub.run("narrator", work, done=done, project_id=ed.project["id"], exclusive=True)
        self._busy(bool(self._job))

    def _confirm_words(self, voice: dict[str, Any]) -> None:
        text, ok = QInputDialog.getMultiLineText(
            self, "Words in the sample",
            f'These are the words heard in the first {voice.get("seconds", 12):g} seconds of "{voice["name"]}".\n'
            "Fix anything that's wrong: the voice copies best when the words match the recording exactly.",
            voice.get("text", ""))
        if ok and text.strip():
            localvoice.set_voice_text(voice["id"], text)

    def _edit_voice(self) -> None:
        g = self.g
        voice = localvoice.f5_voice(g["settings"]["voice"]) if g else None
        if not voice or voice.get("builtin"):
            hub.status.emit("Pick one of your own voices first (the sample voice can't be changed)")
            return
        self._confirm_words(voice)

    def _remove_voice(self) -> None:
        g = self.g
        voice = localvoice.f5_voice(g["settings"]["voice"]) if g else None
        if not voice or voice.get("builtin"):
            hub.status.emit("Pick one of your own voices first (the sample voice stays)")
            return
        if QMessageBox.question(self, "Remove voice", f'Remove the voice "{voice["name"]}"? Lines already recorded with it are kept.') \
                == QMessageBox.StandardButton.Yes:
            localvoice.remove_voice(voice["id"])
            self._set("voice", "")
            self._fill_voices()
            self._sync()

    # ------------------------------------------------------------ leaving
    def _to_editor(self) -> None:
        ed, g = self.ed, self.g
        if ed is None or g is None:
            return
        if not g.get("built"):
            hub.status.emit("Nothing is built yet: press Make first")
            return
        ed.set_sequence(g["seq"])
        hub.goto.emit("edit")

    def _close(self) -> None:
        if self._job:
            hub.status.emit("Stop the running step first")
            return
        hub.close_project()
