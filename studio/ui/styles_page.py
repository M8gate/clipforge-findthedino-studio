"""The Styles page: browse, tweak and create editing styles with an async live preview; manage fonts."""
from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from typing import Any, Callable

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPlainTextEdit, QTabWidget, QWidget)

from ..core import effects as FX
from ..core import model as M
from ..core import styles as ST
from ..core import textrender as TR
from ..core.compositor import Compositor, FrameSource
from ..media import fonts, sfx as sfxlib
from . import theme
from .inspector import WEIGHTS
from .state import hub
from .widgets import ColorButton, Form, Slider, button, check, combo, hbox, label, panel, scroll, set_combo, vbox

SAMPLE = "This is how your captions will look when someone is talking really fast".split()


class StylePreview(QWidget):
    """Plays a few seconds of sample captions and a hook in the style, over your footage (decoded asynchronously)."""

    _bg_ready = Signal(int, object)

    def __init__(self) -> None:
        super().__init__()
        self.style: dict[str, Any] = {}
        self.t = 0.0
        self.bg: QImage | None = None
        self._bg_key: tuple[Any, ...] | None = None
        self._bg_gen = 0
        self.setMinimumSize(250, 444)
        self._bg_ready.connect(self._on_bg_ready)
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._tick)

    def showEvent(self, _e: Any) -> None:  # noqa: N802
        self.timer.start()

    def hideEvent(self, _e: Any) -> None:  # noqa: N802
        self.timer.stop()

    def _tick(self) -> None:
        self.t = (self.t + 0.05) % 5.0
        self.update()

    def set_style(self, style: dict[str, Any], force_bg: bool = False) -> None:
        self.style = style
        self._background(force=force_bg)
        self.update()

    def _on_bg_ready(self, gen: int, img: Any) -> None:
        if gen == self._bg_gen:
            self.bg = img
            self.update()

    def _background(self, force: bool = False) -> None:
        """Render a background frame of the open project with the style's look on a worker thread."""
        ed = hub.editor
        if ed is None:
            self._bg_key = None
            self.bg = None
            return
        with ed.lock:
            clip = next((c for c in M.main_track(ed.seq)["clips"] if c["type"] in ("video", "image")), None)
            if clip is None:
                self._bg_key = None
                self.bg = None
                return
            look = self.style.get("look", "none")
            framing = self.style.get("framing", "fill")
            effects = copy.deepcopy(self.style.get("clip_effects") or [])
            key = (
                ed.project.get("id"),
                ed.seq.get("id"),
                clip.get("id"),
                clip.get("media"),
                round(float(clip.get("in") or 0), 2),
                json.dumps(look, sort_keys=True) if isinstance(look, dict) else look,
                framing,
                json.dumps(effects, sort_keys=True),
            )
            if not force and key == self._bg_key:
                return
            self._bg_key = key
            self._bg_gen += 1
            gen = self._bg_gen
            shot = dict(
                clip,
                start=0.0,
                grade=FX.look_grade(look) if isinstance(look, str) else dict(look or {}),
                effects=effects,
                fit=framing,
                kf={},
                transition=None,
            )
            project_snap = {"id": ed.project.get("id"), "media": copy.deepcopy(ed.project.get("media", {}))}
            t_sample = min(1.0, float(clip.get("dur") or 1.0) / 2.0)

        def decode() -> None:
            img: QImage | None = None
            seq = {"width": 1080, "height": 1920, "tracks": [{"kind": "video", "clips": [shot]}], "markers": []}
            src = FrameSource(project_snap, use_proxy=True)
            try:
                img = Compositor(project_snap).render(seq, t_sample, 360, 640, src)
            except Exception:  # noqa: BLE001
                img = None
            finally:
                src.close()
            try:
                self._bg_ready.emit(gen, img)
            except RuntimeError:
                pass

        threading.Thread(target=decode, daemon=True).start()

    def paintEvent(self, _e: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        h = self.height() - 8
        w = h * 9 / 16
        if w > self.width() - 8:
            w = self.width() - 8
            h = w * 16 / 9
        r = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        if self.bg is not None:
            p.drawImage(r, self.bg)
        else:
            g = QLinearGradient(r.topLeft(), r.bottomRight())
            g.setColorAt(0, QColor("#312363"))
            g.setColorAt(0.5, QColor("#183254"))
            g.setColorAt(1, QColor("#0F6660"))
            p.fillRect(r, g)
        if not self.style:
            return
        p.save()
        p.setClipRect(r)
        p.translate(r.topLeft())
        st, geo = ST.split_geometry(self.style.get("hook"), ST.HOOK_GEOMETRY)
        hook = M.text_clip("Your hook goes here", 0.0, 3.2, st)
        hook.update(geo)
        if self.t < 3.2:
            TR.draw_text_clip(p, hook, self.t, r.width(), r.height())
        cst, cgeo = ST.split_geometry(self.style.get("captions"), ST.CAPTION_GEOMETRY)
        words = [{"w": w, "s": 0.2 + i * 0.34, "e": 0.2 + i * 0.34 + 0.3} for i, w in enumerate(SAMPLE)]
        cap = M.captions_clip(0.0, 5.0, words, cst, emphasis=["captions", "fast"])
        cap.update(cgeo)
        TR.draw_captions(p, cap, self.t, r.width(), r.height())
        bar = (self.style.get("extras") or {}).get("progress_bar")
        if bar:
            p.fillRect(QRectF(0, 0, r.width() * self.t / 5.0, 4), QColor(bar))
        p.restore()


class StylesPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.list = QListWidget()
        self.list.currentItemChanged.connect(lambda it, _p: self._load(it.data(Qt.ItemDataRole.UserRole)) if it else None)
        self.preview = StylePreview()
        self.style: dict[str, Any] = {}
        self._dirty = False
        self._syncs: list[Callable[[], None]] = []
        self._font_combos: list[tuple[QComboBox, tuple]] = []
        self._sfx_combos: list[tuple[QComboBox, tuple]] = []
        self.form = Form(104)
        self._build_form()
        self.kind = label("", "pill")
        left = vbox(
            label("Editing styles", "h1"),
            label("A style sets captions, titles, colour, pacing and sound in one click. The agents pick from these too.", "muted", wrap=True),
            self.list,
            hbox(
                button("Duplicate", self._duplicate, tip="Start a new style from the selected one", icon_name="plus"),
                button("Delete", self._delete, "danger", icon_name="trash"),
                None,
            ),
            hbox(button("Fonts…", self._fonts, tip="Browse installed fonts, import your own, get the free font pack", icon_name="text"), None),
            margins=(16, 16, 16, 16),
        )
        left.setStretch(2, 1)
        mid = vbox(
            hbox(label("Live preview", "h2"), self.kind, None),
            self.preview,
            hbox(button("Apply to open sequence", self._apply, "primary", icon_name="wand"), None),
            margins=(16, 16, 16, 16),
        )
        mid.setStretch(1, 1)
        right = vbox(scroll(self.form), hbox(None, button("Save style", self._save, "primary")), margins=(12, 12, 12, 12))
        self.setLayout(hbox(panel(left), panel(mid), panel(right), spacing=10, margins=(10, 10, 10, 10)))
        self.layout().setStretch(0, 3)
        self.layout().setStretch(1, 4)
        self.layout().setStretch(2, 5)
        hub.library_changed.connect(self.refresh)
        hub.project_changed.connect(lambda: self.preview.set_style(self.style, force_bg=True))
        self.refresh()

    # ------------------------------------------------------------ binding to self.style
    def _get(self, path: tuple) -> Any:
        obj: Any = self.style
        for k in path:
            obj = (obj or {}).get(k)
        return obj

    def _set(self, path: tuple, v: Any) -> None:
        obj = self.style
        for k in path[:-1]:
            obj = obj.setdefault(k, {})
        obj[path[-1]] = v
        self._dirty = True
        self.preview.update()
        if path[0] in ("look", "framing", "clip_effects"):
            self.preview.set_style(self.style)

    def _slider(self, text: str, path: tuple, lo: float, hi: float, step: float = 1, dec: int = 0, default: float = 0, tip: str = "") -> None:
        s = Slider(lo, hi, step, dec, default=default)
        s.changed.connect(lambda v: self._set(path, round(v, 3) if dec else int(v)))
        self._syncs.append(lambda: s.set(self._get(path) if self._get(path) is not None else default))
        self.form.row(text, s, tip=tip)

    def _color(self, text: str, path: tuple, allow_none: bool = False) -> ColorButton:
        b = ColorButton("#FFFFFF", allow_none)
        b.changed.connect(lambda v: self._set(path, v))
        self._syncs.append(lambda: b.set(self._get(path) or ""))
        return b

    def _choice(self, text: str, path: tuple, items: list, tip: str = "") -> QComboBox:
        cb = combo(items, lambda v: self._set(path, v))
        self._syncs.append(lambda: set_combo(cb, self._get(path)))
        self.form.row(text, cb, tip=tip)
        return cb

    def _flag(self, text: str, path: tuple, tip: str = "") -> None:
        ck = check(text, lambda v: self._set(path, bool(v)))
        ck.setToolTip(tip)

        def read() -> None:
            ck.blockSignals(True)
            ck.setChecked(bool(self._get(path)))
            ck.blockSignals(False)

        self._syncs.append(read)
        self.form.add(ck)

    def _font(self, path: tuple) -> None:
        cb = QComboBox()
        cb.setEditable(True)
        cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(10)
        cb.addItems(fonts.families())
        cb.activated.connect(lambda _i: self._set(path, cb.currentText()))
        self._font_combos.append((cb, path))

        def read() -> None:
            cb.blockSignals(True)
            cb.setCurrentText(fonts.resolve(self._get(path), self._get(path[:-1] + ("fallback",)) or ()))
            cb.blockSignals(False)

        self._syncs.append(read)
        self.form.row("Font", cb, tip="If a style's font isn't on this PC, its fallback is used. Get more in Fonts…")

    def _refresh_dynamic_combos(self) -> None:
        fams = fonts.families()
        for cb, path in self._font_combos:
            cur_text = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(fams)
            cb.setCurrentText(cur_text or fonts.resolve(self._get(path), self._get(path[:-1] + ("fallback",)) or ()))
            cb.blockSignals(False)
        sounds = [("None", None)] + [
            (("★ " if not e.get("builtin") else "") + e["name"].replace("_", " "), e["name"])
            for e in sfxlib.sfx_list()
        ]
        for cb, path in self._sfx_combos:
            val = self._get(path)
            cb.blockSignals(True)
            cb.clear()
            for txt, data in sounds:
                cb.addItem(txt, data)
            set_combo(cb, val)
            cb.blockSignals(False)

    def _build_form(self) -> None:
        f = self.form
        self.name = QLineEdit()
        self.name.textEdited.connect(lambda v: self._set(("name",), v))
        self.desc = QLineEdit()
        self.desc.textEdited.connect(lambda v: self._set(("desc",), v))
        self._syncs += [
            lambda: self.name.setText(self.style.get("name", "")),
            lambda: (self.desc.setText(self.style.get("desc", "")), self.desc.setCursorPosition(0)),
        ]
        f.row("Name", self.name)
        f.row("Description", self.desc)
        f.head("Captions")
        self._font(("captions", "font"))
        self._slider("Size", ("captions", "size"), 30, 260, 1, 0, 92)
        self._choice("Weight", ("captions", "weight"), WEIGHTS)
        self._choice("Animation", ("captions", "mode"), [(f"{k.title()}  ·  {v}", k) for k, v in TR.CAPTION_MODES.items()])
        self._slider("Words/screen", ("captions", "per_page"), 1, 8, 1, 0, 3)
        self._flag("ALL CAPS", ("captions", "upper"))
        f.row(
            "Colours",
            self._color("Text", ("captions", "color")),
            self._color("Spoken", ("captions", "active_color")),
            self._color("Emphasis", ("captions", "emphasis_color")),
            self._color("Box", ("captions", "box_color")),
            tip="Text · spoken word · emphasis words · word box",
        )
        f.row("Outline", self._color("Outline", ("captions", "stroke_color")))
        self._slider("Outline size", ("captions", "stroke"), 0, 30, 1, 0, 10)
        self._slider("Shadow", ("captions", "shadow"), 0, 30, 1, 0, 6)
        self._slider("Glow", ("captions", "glow"), 0, 50, 1, 0, 0)
        f.row("Glow colour", self._color("Glow", ("captions", "glow_color")))
        self._flag("Box behind the captions", ("captions", "bg"))
        self._slider("Height on screen", ("captions", "y"), 0.1, 0.92, 0.01, 2, 0.7, tip="0 is the top, 1 the bottom")
        f.head("Hook and titles")
        self._font(("hook", "font"))
        self._slider("Size", ("hook", "size"), 30, 240, 1, 0, 90)
        self._choice("Weight", ("hook", "weight"), WEIGHTS)
        self._flag("ALL CAPS", ("hook", "upper"))
        f.row(
            "Colours",
            self._color("Text", ("hook", "color")),
            self._color("Gradient", ("hook", "gradient"), True),
            self._color("Outline", ("hook", "stroke_color")),
            self._color("Box", ("hook", "bg_color")),
            tip="Text · gradient (optional) · outline · box",
        )
        self._slider("Outline size", ("hook", "stroke"), 0, 30, 1, 0, 0)
        self._flag("Box behind the hook", ("hook", "bg"))
        self._slider("Height on screen", ("hook", "y"), 0.05, 0.9, 0.01, 2, 0.16)
        self._choice("Entrance", ("hook", "anim_in"), [(a.replace("_", " ").title(), a) for a in TR.TEXT_ANIMS_IN])
        f.head("Picture")
        self._choice("Colour look", ("look",), [(f"{k.replace('_', ' ').title()}  ·  {v['desc']}", k) for k, v in FX.LOOKS.items()])
        self._choice("Framing", ("framing",), [("Fill the frame (crop)", "fill"), ("Whole picture over blur", "fit")])
        f.head("Pacing")
        self._flag("Jump-cut the pauses", ("pacing", "cut_silences"))
        self._slider("Shortest pause", ("pacing", "min_gap"), 0.2, 1.5, 0.05, 2, 0.45, tip="Pauses longer than this are cut")
        self._slider("Zoom punch every", ("pacing", "punch_every"), 0, 15, 0.5, 1, 0, tip="Seconds between automatic zoom punches; 0 for none")
        self._slider("Punch amount", ("pacing", "punch_amount"), 1.02, 1.6, 0.01, 2, 1.16)
        self._flag("Slow push-ins on long sentences", ("pacing", "slow_zoom"))
        self._choice("Between scenes", ("pacing", "transition"), [(k.replace("_", " ").title(), k) for k in FX.TRANSITIONS])
        f.head("Sound")
        sounds = [("None", None)] + [
            (("★ " if not e.get("builtin") else "") + e["name"].replace("_", " "), e["name"])
            for e in sfxlib.sfx_list()
        ]
        cb_punch = self._choice("On zoom punch", ("sfx", "punch"), sounds)
        cb_hook = self._choice("On the hook", ("sfx", "hook"), sounds)
        cb_emph = self._choice("On emphasis", ("sfx", "emphasis"), sounds)
        self._sfx_combos.extend([
            (cb_punch, ("sfx", "punch")),
            (cb_hook, ("sfx", "hook")),
            (cb_emph, ("sfx", "emphasis")),
        ])
        self._choice(
            "Music mood",
            ("music_mood",),
            [("None", None)] + [(m.title(), m) for m in sfxlib.MOODS],
            tip="Uses a track of this mood from your licensed music library, when there is one",
        )
        f.head("Extras")
        self.bar = check(
            "Progress bar",
            lambda v: self._set(("extras", "progress_bar"), (self._get(("captions", "active_color")) or "#FFE600") if v else None),
        )
        self._syncs.append(
            lambda: (self.bar.blockSignals(True), self.bar.setChecked(bool(self._get(("extras", "progress_bar")))), self.bar.blockSignals(False))
        )
        f.add(self.bar)
        self._slider("Vignette", ("extras", "vignette"), 0, 100, 1, 0, 0)
        self._slider("Cinema bars", ("extras", "letterbox"), 0, 25, 1, 0, 0)
        f.head("Notes for the agents")
        self.notes = QPlainTextEdit()
        self.notes.setFixedHeight(70)
        self.notes.setPlaceholderText("When to use this style and how to edit in it. The Editor agent reads this.")
        self.notes.textChanged.connect(self._on_notes_changed)
        self._syncs.append(
            lambda: (self.notes.blockSignals(True), self.notes.setPlainText(self.style.get("notes", "")), self.notes.blockSignals(False))
        )
        f.add(self.notes)
        f.end()

    def _on_notes_changed(self) -> None:
        if self.style:
            self.style["notes"] = self.notes.toPlainText()
            self._dirty = True

    # ------------------------------------------------------------ list
    def refresh(self) -> None:
        cur = self.style.get("id")
        self._refresh_dynamic_combos()
        self.list.blockSignals(True)
        self.list.clear()
        for s in ST.list_styles():
            tag = "★ " if s.get("learned") else "" if s.get("builtin") else "● "
            it = QListWidgetItem(f"{tag}{s['name']}")
            it.setToolTip(s.get("desc", ""))
            it.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.list.addItem(it)
        self.list.blockSignals(False)
        row = next((i for i in range(self.list.count()) if self.list.item(i).data(Qt.ItemDataRole.UserRole) == cur), 0)
        self.list.setCurrentRow(row)
        if self.list.currentItem():
            target_id = self.list.currentItem().data(Qt.ItemDataRole.UserRole)
            # Don't clobber unsaved edits to the currently selected style on tab switch
            if not (self._dirty and cur and target_id == cur):
                self._load(target_id)

    def _load(self, style_id: str) -> None:
        s = ST.get_style(style_id)
        if not s:
            return
        self.style = copy.deepcopy(s)
        for key in ("captions", "hook", "pacing", "sfx", "extras"):
            self.style.setdefault(key, {})
        self.style["pacing"] = ST.pacing(self.style)
        for fn in self._syncs:
            fn()
        self._dirty = False
        self.kind.setText(
            "learned from your Shorts" if s.get("learned")
            else "built-in (saving makes your own copy)" if s.get("builtin")
            else "your style"
        )
        self.preview.set_style(self.style)

    def _save(self) -> None:
        if not self.style:
            return
        was_builtin = bool(self.style.pop("builtin", False))
        orig = ST.get_style(self.style.get("id", ""))
        if was_builtin and orig and self.style.get("name") == orig.get("name"):
            self.style["name"] = f"My {self.style['name']}"
            self.style["id"] = ""
        saved = ST.save_style(self.style)
        self.style = saved
        self._dirty = False
        hub.library_changed.emit()
        hub.status.emit(f'Saved style "{saved["name"]}"')

    def _duplicate(self) -> None:
        if self.style:
            s = copy.deepcopy(self.style)
            s.pop("builtin", None)
            s.pop("learned", None)
            s["id"], s["name"] = "", f"{s['name']} copy"
            self.style = ST.save_style(s)
            self._dirty = False
            hub.library_changed.emit()

    def _delete(self) -> None:
        s = ST.get_style(self.style.get("id"))
        if not s or s.get("builtin"):
            hub.status.emit("Built-in styles can't be deleted (duplicate one to make your own)")
            return
        if QMessageBox.question(self, "Delete style", f'Delete "{s["name"]}"?') == QMessageBox.StandardButton.Yes:
            ST.delete_style(s["id"])
            self.style = {}
            self._dirty = False
            hub.library_changed.emit()

    def _apply(self) -> None:
        ed = hub.editor
        if ed is None:
            hub.status.emit("Open a project first")
            return
        if not self.style:
            return
        if self._dirty or ST.get_style(self.style.get("id")) is None:
            self._save()
        hub.status.emit(ed.apply_style(self.style["id"]))
        hub.goto.emit("edit")

    def _fonts(self) -> None:
        FontsDialog(self).exec()
        hub.library_changed.emit()


class FontsDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._closed = False
        self.setWindowTitle("Fonts")
        self.resize(760, 560)
        tabs = QTabWidget()
        # installed
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search the fonts on this PC…")
        self.search.textChanged.connect(self._filter)
        self.all = QListWidget()
        self.sample = QLabel("The quick brown fox HOOKS viewers in 2 seconds")
        self.sample.setWordWrap(True)
        self.sample.setMinimumHeight(110)
        self.sample.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.all.currentTextChanged.connect(self._show)
        w1 = QWidget()
        w1.setLayout(vbox(self.search, self.all, self.sample, margins=(10, 10, 10, 10)))
        tabs.addTab(w1, "On this PC")
        # imported
        self.mine = QListWidget()
        w2 = QWidget()
        w2.setLayout(
            vbox(
                label("Fonts you import are copied into the app's data folder and work straight away, no install needed.", "muted", wrap=True),
                self.mine,
                hbox(button("Import font files…", self._import, "primary"), button("Remove", self._remove, "danger"), None),
                margins=(10, 10, 10, 10),
            )
        )
        tabs.addTab(w2, "Imported")
        # pack
        self.pack = QListWidget()
        w3 = QWidget()
        w3.setLayout(
            vbox(
                label(
                    "Open-licence display fonts that suit short-form video, downloaded from the Google Fonts repository "
                    "when you click Get. Several built-in styles look their best with these.",
                    "muted",
                    wrap=True,
                ),
                self.pack,
                hbox(button("Get selected", self._get, "primary"), button("Get all", self._get_all), None),
                margins=(10, 10, 10, 10),
            )
        )
        tabs.addTab(w3, "Free font pack")
        self.status = label("", "muted")
        self.setLayout(vbox(tabs, self.status, margins=(12, 12, 12, 12)))
        self._fill()

    def done(self, r: int) -> None:
        self._closed = True
        super().done(r)

    def closeEvent(self, e: Any) -> None:  # noqa: N802
        self._closed = True
        super().closeEvent(e)

    def _fill(self) -> None:
        self.all.clear()
        self.all.addItems(fonts.families())
        self.mine.clear()
        self.mine.addItems(fonts.app_families())
        self.pack.clear()
        for e in fonts.pack_status():
            it = QListWidgetItem(f"{'✓' if e['installed'] else '↓'}  {e['family']}   ·   {e['vibe']}   ·   {e['license']}")
            it.setData(Qt.ItemDataRole.UserRole, e)
            self.pack.addItem(it)

    def _filter(self, text: str) -> None:
        for i in range(self.all.count()):
            self.all.item(i).setHidden(text.lower() not in self.all.item(i).text().lower())

    def _show(self, family: str) -> None:
        if not family:
            return
        f = QFont(family)
        f.setPixelSize(34)
        self.sample.setFont(f)

    def _import(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Import fonts", "", "Fonts (*.ttf *.otf *.ttc)")
        for path in files:
            try:
                self.status.setText("Imported: " + ", ".join(fonts.import_font(path)))
            except ValueError as e:
                self.status.setText(str(e))
        self._fill()

    def _remove(self) -> None:
        it = self.mine.currentItem()
        if it:
            fonts.remove_font(it.text())
            self._fill()

    def _download(self, entries: list[dict[str, str]]) -> None:
        todo = [e for e in entries if not e.get("installed")]
        if not todo:
            self.status.setText("Already installed")
            return
        self.status.setText(f"Downloading {len(todo)} font(s)…")
        results: list[str] = []

        def work(log: Any) -> None:
            import httpx

            fonts.FONT_DIR.mkdir(parents=True, exist_ok=True)
            for e in todo:
                tmp = None
                try:
                    dst = fonts.FONT_DIR / e["file"]
                    r = httpx.get(e["url"], timeout=60, follow_redirects=True)
                    if r.status_code != 200 or len(r.content) < 5000:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    tmp = dst.with_suffix(dst.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
                    tmp.write_bytes(r.content)
                    os.replace(tmp, dst)
                    tmp = None
                    results.append(e["family"])
                    log(f"got {e['family']}")
                except Exception as ex:  # noqa: BLE001
                    if tmp is not None:
                        tmp.unlink(missing_ok=True)
                    log(f"{e['family']}: {ex}")

        def on_done(_job: dict[str, Any]) -> None:
            fonts.load_app_fonts()  # registering fonts must happen on the GUI thread
            if self._closed:
                return
            self.status.setText(f"Installed: {', '.join(sorted(set(results))) or 'nothing (check your connection)'}")
            self._fill()

        if hub.run("fonts", work, on_done) is None:
            self.status.setText("Busy — wait for the current task to finish")

    def _get(self) -> None:
        it = self.pack.currentItem()
        if it:
            self._download([it.data(Qt.ItemDataRole.UserRole)])

    def _get_all(self) -> None:
        self._download([self.pack.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.pack.count())])
