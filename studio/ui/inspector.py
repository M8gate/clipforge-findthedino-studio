"""Categorized, Tabbed Studio Inspector:
- Video/Image clips split cleanly into Transform / Color / FX / Audio sub-tabs (no 30-slider wall!)
- Text/Captions clips split cleanly into Content / Style / Motion sub-tabs
- Proper Slider started/finished undo gestures (no 900ms cross-property merge)
- Double-click-to-reset on every slider + Keyframe navigator (◀ ◆ ▶)
- Full sync on Undo/Copilot/timeline edits; only keyframed sliders refresh during playback"""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractButton, QComboBox, QFileDialog, QLabel, QLineEdit, QPlainTextEdit,
                               QTabWidget, QToolButton, QVBoxLayout, QWidget)

from ..core import effects as FX
from ..core import model as M
from ..core import styles as ST
from ..core import textrender as TR
from ..media import fonts
from . import theme
from .state import hub
from .widgets import (ColorButton, Form, Slider, button, check, clear_layout, combo, hbox, label, scroll,
                      set_combo, vbox)

WEIGHTS = [("Regular", 400), ("Medium", 500), ("Semibold", 600), ("Bold", 700), ("Extra bold", 800), ("Black", 900)]


class Inspector(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.body = QWidget()
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(8, 8, 8, 8)
        self.lay.setSpacing(6)
        self.setLayout(vbox(self.body))
        self._syncs: list[Callable[[], None]] = []
        self._kf_syncs: list[Callable[[], None]] = []
        self._key: tuple = ()
        self._last_tab: dict[str, int] = {}
        self._busy = False
        self._gesture_open = False
        hub.selection_changed.connect(self.rebuild)
        hub.project_changed.connect(self.rebuild)
        hub.edited.connect(self._on_edit)
        hub.time_changed.connect(self._on_time)
        self.rebuild()

    # ------------------------------------------------------------ binding
    def clip(self) -> dict[str, Any] | None:
        return hub.selected_clip()

    @staticmethod
    def _get(obj: Any, path: tuple) -> Any:
        for k in path:
            if obj is None:
                return None
            obj = obj[k] if isinstance(k, int) else obj.get(k)
        return obj

    def _begin_gesture(self, label_: str) -> None:
        if hub.editor is not None and not self._gesture_open:
            hub.editor.snapshot(label_)
            self._gesture_open = True

    def _end_gesture(self) -> None:
        self._gesture_open = False

    def _write(self, path: tuple, value: Any, label_: str = "Change property", snap: bool = True) -> None:
        ed, c = hub.editor, self.clip()
        if ed is None or c is None:
            return
        if snap and not self._gesture_open:
            ed.snapshot(label_)
        self._busy = True
        with ed.lock:
            obj = c
            for k in path[:-1]:
                if isinstance(k, str) and obj.get(k) is None:
                    obj[k] = {}
                obj = obj[k]
            prop = path[-1]
            if len(path) == 1 and prop in M.KF_PROPS and (c.get("kf") or {}).get(prop):
                M.set_kf(c, prop, hub.time - c["start"], float(value))
            else:
                obj[prop] = value
        ed.touch()
        self._busy = False

    def _write_multi(self, updates: list[tuple[tuple, Any]], label_: str = "Change property", snap: bool = True) -> None:
        ed, c = hub.editor, self.clip()
        if ed is None or c is None:
            return
        if snap and not self._gesture_open:
            ed.snapshot(label_)
        self._busy = True
        with ed.lock:
            for path, value in updates:
                obj = c
                for k in path[:-1]:
                    if isinstance(k, str) and obj.get(k) is None:
                        obj[k] = {}
                    obj = obj[k]
                obj[path[-1]] = value
        ed.touch()
        self._busy = False

    def _on_edit(self, _what: str) -> None:
        if self._busy:
            return
        c = self.clip()
        key = self._make_key(c)
        if key != self._key:
            self.rebuild()
        else:
            self._sync()

    def _on_time(self, _t: float) -> None:
        c = self.clip()
        if c is not None and c.get("kf") and self._kf_syncs:
            for fn in self._kf_syncs:
                fn()

    def _make_key(self, c: dict[str, Any] | None) -> tuple:
        if c is None:
            return ("none", hub.editor.seq["id"] if hub.editor else "")
        return (c["id"], c["type"], c.get("effect"), tuple(e["type"] for e in c.get("effects", [])),
                tuple(sorted((c.get("kf") or {}).keys())))

    def _sync(self) -> None:
        if self.clip() is None and self._key and self._key[0] != "none":
            return
        for fn in self._syncs:
            fn()

    # ------------------------------------------------------------ control factories
    def slider(self, f: Form, text: str, path: tuple, lo: float, hi: float, step: float = 0.01, dec: int = 2,
               default: float = 0.0, kf: bool = False, tip: str = "", on_release: Callable[[float], None] | None = None) -> Slider:
        s = Slider(lo, hi, step, dec, default=default)
        prop = path[-1]

        def read() -> None:
            c = self.clip()
            if c is None:
                return
            v = M.kf_value(c, prop, hub.time - c["start"], default) if kf and len(path) == 1 else self._get(c, path)
            s.set(default if v is None else v)

        if on_release:
            s.finished.connect(lambda: on_release(s.value()))
        else:
            s.started.connect(lambda: self._begin_gesture(f"Change {text.lower()}"))
            s.changed.connect(lambda v: self._write(path, round(v, 4), f"Change {text.lower()}", snap=False))
            s.finished.connect(self._end_gesture)
        widgets: list[QWidget] = [s]
        if kf:
            c0 = self.clip()
            has_kf = bool(c0 and (c0.get("kf") or {}).get(prop))
            if has_kf:
                prev_b = QToolButton()
                prev_b.setText("◀")
                prev_b.setFixedWidth(18)
                prev_b.setToolTip(f"Previous {text.lower()} keyframe")
                prev_b.clicked.connect(lambda _=False, p=prop: self._jump_kf(p, -1))
                widgets.append(prev_b)
            b = QToolButton()
            b.setText("◆")
            b.setStyleSheet(f"color: {theme.HOT};" if has_kf else f"color: {theme.MUTED};")
            b.setToolTip(f"Add/update keyframe for {text.lower()} at the playhead")
            b.clicked.connect(lambda _=False, p=prop: self._keyframe(p, s.value()))
            widgets.append(b)
            if has_kf:
                next_b = QToolButton()
                next_b.setText("▶")
                next_b.setFixedWidth(18)
                next_b.setToolTip(f"Next {text.lower()} keyframe")
                next_b.clicked.connect(lambda _=False, p=prop: self._jump_kf(p, 1))
                widgets.append(next_b)
            self._kf_syncs.append(read)
        f.row(text, *widgets, tip=tip)
        self._syncs.append(read)
        read()
        return s

    def _keyframe(self, prop: str, value: float) -> None:
        ed, c = hub.editor, self.clip()
        if ed and c:
            ed.set_keyframe(c["id"], prop, hub.time - c["start"], value)
            hub.status.emit(f"Keyframe set for {prop}. Move the playhead and adjust to animate.")

    def _jump_kf(self, prop: str, direction: int) -> None:
        c = self.clip()
        if not c:
            return
        kfs = sorted((c.get("kf") or {}).get(prop) or [], key=lambda k: k["t"])
        if not kfs:
            return
        cur = hub.time - c["start"]
        if direction < 0:
            prevs = [k["t"] for k in kfs if k["t"] < cur - 0.02]
            if prevs:
                hub.seek.emit(c["start"] + prevs[-1])
        else:
            nexts = [k["t"] for k in kfs if k["t"] > cur + 0.02]
            if nexts:
                hub.seek.emit(c["start"] + nexts[0])

    def color(self, f_or_none: Form | None, text: str, path: tuple, allow_none: bool = False, default: str = "") -> ColorButton:
        b = ColorButton("#FFFFFF", allow_none)
        b.changed.connect(lambda v: self._write(path, v, f"Change {text.lower()}"))
        self._syncs.append(lambda: b.set(self._get(self.clip(), path) or default) if self.clip() else None)
        b.set(self._get(self.clip(), path) or default)
        if f_or_none is not None:
            f_or_none.row(text, b)
        return b

    def choice(self, f: Form, text: str, path: tuple, items: list, tip: str = "", on: Callable[[Any], None] | None = None) -> QComboBox:
        cb = combo(items, on or (lambda v: self._write(path, v, f"Change {text.lower()}")))
        self._syncs.append(lambda: set_combo(cb, self._get(self.clip(), path)) if self.clip() else None)
        set_combo(cb, self._get(self.clip(), path))
        f.row(text, cb, tip=tip)
        return cb

    def flag(self, f: Form, text: str, path: tuple, tip: str = "", default: bool = False) -> Any:
        ck = check(text)
        ck.setToolTip(tip)
        ck.toggled.connect(lambda v: self._write(path, bool(v), text))

        def read() -> None:
            c = self.clip()
            if c:
                val = self._get(c, path)
                ck.blockSignals(True)
                ck.setChecked(default if val is None else bool(val))
                ck.blockSignals(False)

        self._syncs.append(read)
        read()
        f.add(ck)
        return ck

    def text_line(self, f: Form, text: str, path: tuple, default: str = "", placeholder: str = "", tip: str = "") -> QLineEdit:
        ed_line = QLineEdit()
        if placeholder:
            ed_line.setPlaceholderText(placeholder)

        def read() -> None:
            c = self.clip()
            if c is None or ed_line.hasFocus():
                return
            val = self._get(c, path)
            txt = default if val is None else str(val)
            if ed_line.text() != txt:
                ed_line.blockSignals(True)
                ed_line.setText(txt)
                ed_line.blockSignals(False)

        def commit() -> None:
            c = self.clip()
            if c is None:
                return
            cur = self._get(c, path)
            txt = ed_line.text()
            if ("" if cur is None else str(cur)) != txt:
                self._write(path, txt, f"Change {text.lower()}")

        ed_line.editingFinished.connect(commit)
        self._syncs.append(read)
        read()
        f.row(text, ed_line, tip=tip)
        return ed_line

    def font_box(self, f: Form, path: tuple) -> None:
        cb = QComboBox()
        cb.setEditable(True)
        cb.addItems(fonts.families())
        cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(8)
        cb.setToolTip("Any font installed on this PC, or imported in Styles → Fonts")

        def read() -> None:
            c = self.clip()
            if c:
                fam = fonts.resolve(self._get(c, path), self._get(c, path[:-1] + ("fallback",)) or ())
                cb.blockSignals(True)
                cb.setCurrentText(fam)
                cb.blockSignals(False)

        cb.activated.connect(lambda _i: self._write(path, cb.currentText(), "Change font"))
        self._syncs.append(read)
        read()
        f.row("Font", cb)

    # ------------------------------------------------------------ build
    def _make_subtabs(self, kind: str, pages: list[tuple[str, Form]]) -> QTabWidget:
        tw = QTabWidget()
        for title, form in pages:
            form.end()
            wrap = QWidget()
            wrap.setLayout(vbox(form, margins=(4, 6, 4, 6)))
            tw.addTab(scroll(wrap), title)
        idx = self._last_tab.get(kind, 0)
        if 0 <= idx < tw.count():
            tw.setCurrentIndex(idx)
        tw.currentChanged.connect(lambda i, k=kind: self._last_tab.__setitem__(k, i))
        return tw

    def rebuild(self) -> None:
        clear_layout(self.lay)
        self._syncs = []
        self._kf_syncs = []
        self._gesture_open = False
        ed, c = hub.editor, self.clip()
        self._key = self._make_key(c)
        if ed is None:
            self.lay.addWidget(label("Open a project to inspect clips and sequence settings.", "muted", wrap=True))
            self.lay.addStretch(1)
            return
        if c is None:
            f = Form(84)
            self._sequence(f)
            f.end()
            self.lay.addWidget(scroll(f))
        else:
            title = {"video": "Video Clip", "image": "Image", "audio": "Audio Clip", "text": "Text",
                     "captions": "Captions", "fx": "Effect"}[c["type"]]
            hdr = label("", "h2")

            def _sync_hdr() -> None:
                cc = self.clip()
                if cc:
                    hdr.setText(f"{title}  ·  {cc['start']:.2f}s → {M.clip_end(cc):.2f}s")

            _sync_hdr()
            self._syncs.append(_sync_hdr)
            self.lay.addWidget(hdr)
            builder = getattr(self, "_" + c["type"])
            res = builder(c)
            self.lay.addWidget(res, 1)

            kf = c.get("kf") or {}
            if kf:
                kf_form = Form(74)
                kf_form.head("Active keyframes")
                for prop, ks in kf.items():
                    kf_form.row(prop, QLabel(f"{len(ks)} keyframe(s)"),
                                button("Clear", lambda p=prop: ed.remove_keyframe(c["id"], p), "flat"))
                self.lay.addWidget(kf_form)
        for b in self.body.findChildren(QAbstractButton):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _sequence(self, f: Form) -> None:
        ed = hub.editor
        seq = ed.seq
        f.add(label("Sequence Settings", "h2"))
        f.add(label("Nothing selected. Click a clip on the timeline or monitor to edit it.", "muted", wrap=True))
        f.head("One-click style")
        st = combo([(("★ " if s.get("learned") else "") + s["name"], s["id"]) for s in ST.list_styles()],
                   current=seq["meta"].get("style"))
        self._syncs.append(lambda: hub.editor and set_combo(st, hub.editor.seq["meta"].get("style")))
        f.row("Style", st)
        f.add(hbox(button("Apply style", lambda: hub.status.emit(ed.apply_style(st.currentData())), "primary"), None))
        f.head("Quick tools")
        f.add(hbox(button("Change / add voice…", self._open_voice, "primary", icon_name="sounds",
                          tip="Switch narrator model or character, edit spoken lines, or add a voiceover"), None))
        for text, fn, tip in (
            ("Add / restyle captions", lambda: ed.set_captions(True), "Word-by-word captions from the transcript"),
            ("Remove silences", lambda: ed.remove_silences(long=0), "Jump-cut every pause"),
            ("Remove um / uh", lambda: ed.remove_fillers(), "Cut filler words"),
            ("Enhance voice", lambda: ed.enhance_voice(True), "Rumble filter, compression and noise reduction on speech"),
            ("Add progress bar", lambda: ed.add_fx("progress_bar", 0.0, M.content_duration(seq)), "A bar that fills as the Short plays"),
            ("Tidy the edit", lambda: ed.tidy_edit(), "Snap effects/sounds to beats, thin pile-ups, clear text overlaps, refit music"),
        ):
            b = button(text, lambda fn=fn: hub.status.emit(str(fn())), tip=tip)
            f.add(hbox(b, None))
        f.add(hbox(button("Auto-reframe on the subject", lambda: hub.run(
            "reframe", lambda log: log(ed.auto_reframe("all")),
            lambda job: hub.status.emit(job["log"][-1][9:] if job["log"] else "")),
            tip="Follow the speaker so they stay in the vertical frame"), None))
        ending = combo([("Clean cut on the last word", "cut"), ("Freeze frame with a shutter", "freeze"), ("Fade out", "fade")],
                       lambda v: hub.status.emit(ed.set_ending(v)), current=seq["meta"].get("ending", "cut"))
        self._syncs.append(lambda: hub.editor and set_combo(ending, hub.editor.seq["meta"].get("ending", "cut")))
        f.row("Ending", ending, tip="How the edit lands")
        f.head("Canvas")
        sizes = [("9:16 vertical (1080×1920)", (1080, 1920)), ("4:5 feed (1080×1350)", (1080, 1350)),
                 ("1:1 square (1080×1080)", (1080, 1080)), ("16:9 wide (1920×1080)", (1920, 1080))]
        cb = combo(sizes, lambda v: self._canvas(v), current=(seq["width"], seq["height"]))
        self._syncs.append(lambda: hub.editor and set_combo(cb, (hub.editor.seq["width"], hub.editor.seq["height"])))
        f.row("Size", cb)
        fps = combo([("24 fps", 24.0), ("30 fps", 30.0), ("60 fps", 60.0)], lambda v: self._seq_set("fps", v),
                    current=float(seq.get("fps", 30)))
        self._syncs.append(lambda: hub.editor and set_combo(fps, float(hub.editor.seq.get("fps", 30))))
        f.row("Frame rate", fps)

    def _webcam(self, clip_id: str) -> None:
        from .stack_dialog import open_webcam_dialog

        open_webcam_dialog(clip_id, self.window())

    def _open_voice(self) -> None:
        from .voice_dialog import open_voice_dialog

        open_voice_dialog(self.window())

    def _canvas(self, size: tuple[int, int]) -> None:
        ed = hub.editor
        if ed:
            with ed.action("Canvas size"):
                ed.seq["width"], ed.seq["height"] = size

    def _seq_set(self, key: str, v: Any) -> None:
        ed = hub.editor
        if ed:
            with ed.action("Sequence setting"):
                ed.seq[key] = v

    # ---- picture (tabbed: Transform / Color / FX / Audio)
    def _video(self, c: dict[str, Any]) -> QWidget:
        ed = hub.editor
        f_tr = Form(80)
        f_tr.head("Framing")
        self.choice(f_tr, "Fit", ("fit",), [("Fill the frame (crop)", "fill"), ("Fit whole picture", "fit")])
        self.choice(f_tr, "Background", ("bg",), [("Blurred copy", "blur"), ("Black", "black"), ("White", "#FFFFFF"), ("Brand purple", "#7C3AED")])
        self.slider(f_tr, "Position X", ("x",), -0.5, 1.5, 0.002, 3, 0.5, kf=True)
        self.slider(f_tr, "Position Y", ("y",), -0.5, 1.5, 0.002, 3, 0.5, kf=True)
        self.slider(f_tr, "Scale", ("scale",), 0.1, 5.0, 0.01, 2, 1.0, kf=True)
        self.slider(f_tr, "Rotation", ("rotation",), -180, 180, 0.5, 1, 0.0, kf=True)
        self.slider(f_tr, "Opacity", ("opacity",), 0, 1, 0.01, 2, 1.0, kf=True)
        self.flag(f_tr, "Flip horizontally", ("flip",))
        self.choice(f_tr, "Blend", ("blend",), [(b.title(), b) for b in FX.BLEND_MODES])
        f_tr.add(hbox(button("Reset transform", lambda: ed.set_clip(c["id"], {"x": 0.5, "y": 0.5, "scale": 1.0, "rotation": 0.0,
                                                                              "opacity": 1.0, "crop": [0, 0, 0, 0], "flip": False}), "flat"),
                      button("Auto-reframe", lambda: hub.run("reframe", lambda log: log(ed.auto_reframe(c["id"])),
                                                             lambda job: hub.status.emit(job["log"][-1][9:] if job["log"] else "")), "flat"), None))
        f_tr.add(hbox(button("Webcam on top…", lambda: self._webcam(c["id"]), "flat",
                             tip="For streams: draw a box around the webcam and it fills the top of the frame, "
                                 "with the gameplay or content below"), None))
        f_tr.head("Source crop")
        for i, name in enumerate(("Left", "Top", "Right", "Bottom")):
            self.slider(f_tr, name, ("crop", i), 0, 0.9, 0.005, 3, 0.0)
        if c["type"] == "video":
            f_tr.head("Speed")
            self.slider(f_tr, "Speed", ("speed",), 0.25, 4.0, 0.05, 2, 1.0, on_release=lambda v: ed.set_speed(c["id"], v))

        f_col = Form(80)
        f_col.head("Colour look")
        look = combo([("Custom / preset…", "")] + [(k.replace("_", " ").title(), k) for k in FX.LOOKS],
                     lambda v: ed.set_grade(c["id"], look=v) if v else None)
        f_col.row("Look", look)
        for key in FX.GRADE_KEYS:
            self.slider(f_col, key.title(), ("grade", key), -100, 100, 1, 0, 0.0)
        luts = [("None", "")] + [(n, n) for n in FX.list_luts()]
        self.choice(f_col, "LUT", ("lut",), luts, tip="A .cube 3D LUT")
        f_col.add(hbox(button("Import .cube…", self._import_lut, "flat"),
                       button("Copy grade to all", lambda: self._grade_all(c), "flat"), None))

        f_fx = Form(80)
        f_fx.head("Clip effects")
        for i, fx in enumerate(c.get("effects", [])):
            if "amount" in fx:
                self.slider(f_fx, fx["type"].replace("_", " ").title(), ("effects", i, "amount"), 0, 100, 1, 0, 40.0)
            if fx["type"] == "chroma_key":
                self.color(f_fx, "Key colour", ("effects", i, "color"))
            f_fx.add(hbox(None, button(f"Remove {fx['type'].replace('_', ' ')}",
                                       lambda t=fx["type"]: ed.clear_clip_effects(c["id"], t), "flat")))
        add = combo([("Add an effect…", "")] + [(k.replace("_", " ").title() + "  ·  " + v["desc"], k)
                                                for k, v in FX.CLIP_EFFECTS.items()],
                    lambda v: ed.add_clip_effect(c["id"], v) if v else None)
        f_fx.add(add)
        f_fx.head("Fades & transition")
        self.slider(f_fx, "Fade in", ("fade_in",), 0, 3, 0.05, 2, 0.0)
        self.slider(f_fx, "Fade out", ("fade_out",), 0, 3, 0.05, 2, 0.0)
        tr_cb = combo([(k.replace("_", " ").title(), k) for k in FX.TRANSITIONS],
                      lambda v: ed.set_transition(c["id"], v),
                      current=(c.get("transition") or {}).get("type", "cut"))
        self._syncs.append(lambda: self.clip() and set_combo(tr_cb, (self.clip().get("transition") or {}).get("type", "cut")))
        f_fx.row("Transition in", tr_cb)

        tabs: list[tuple[str, Form]] = [("Transform", f_tr), ("Color", f_col), ("FX", f_fx)]
        if c["type"] == "video":
            f_au = Form(80)
            self._sound(f_au, c)
            tabs.append(("Audio", f_au))
        return self._make_subtabs("video", tabs)

    _image = _video

    def _sound(self, f: Form, c: dict[str, Any]) -> None:
        f.head("Sound")
        self.slider(f, "Volume", ("volume",), 0, 3, 0.01, 2, 1.0, kf=True)
        self.flag(f, "Mute", ("mute",))
        self.slider(f, "Fade in", ("afade_in",), 0, 5, 0.05, 2, 0.0)
        self.slider(f, "Fade out", ("afade_out",), 0, 5, 0.05, 2, 0.0)
        if c["type"] == "video":
            self.flag(f, "Enhance voice", ("enhance",), "Rumble filter, gentle compression and noise reduction")

    def _audio(self, c: dict[str, Any]) -> QWidget:
        ed = hub.editor
        f = Form(82)
        if c.get("role") == "voice":
            f.add(hbox(button("Change voice / re-record…", self._open_voice, "primary", icon_name="sounds",
                              tip="Switch voice model or character and re-record this sequence's voiceover"), None))
        self._sound(f, c)
        self.flag(f, "Duck under speech", ("duck",), "Lower this automatically whenever someone talks")
        self.choice(f, "Kind", ("role",), [("Sound effect", "sfx"), ("Music", "music"), ("Voice", "voice")])
        f.head("Speed")
        self.slider(f, "Speed", ("speed",), 0.25, 4.0, 0.05, 2, 1.0, on_release=lambda v: ed.set_speed(c["id"], v))
        f.end()
        return scroll(f)

    def _import_lut(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import a LUT", "", "LUT (*.cube)")
        if path:
            import shutil
            from pathlib import Path

            shutil.copy2(path, FX.LUT_DIR / Path(path).name)
            self._write(("lut",), Path(path).name, "Apply LUT")
            self.rebuild()

    def _grade_all(self, c: dict[str, Any]) -> None:
        ed = hub.editor
        if ed:
            with ed.action("Copy grade to all clips"):
                for o in M.main_track(ed.seq)["clips"]:
                    if o["type"] in ("video", "image"):
                        o["grade"], o["lut"] = dict(c.get("grade") or {}), c.get("lut", "")

    # ---- text / captions (tabbed: Content / Style / Motion)
    def _text_style(self, f: Form, base: tuple, captions: bool = False) -> None:
        self.font_box(f, base + ("font",))
        self.slider(f, "Size", base + ("size",), 16, 360, 1, 0, 80)
        self.choice(f, "Weight", base + ("weight",), WEIGHTS)
        self.flag(f, "ALL CAPS", base + ("upper",))
        self.flag(f, "Italic", base + ("italic",))
        f.head("Colour")
        f.row("Text", self.color(None, "Text colour", base + ("color",)),
              QLabel("to"), self.color(None, "Gradient", base + ("gradient",), True), tip="Second colour makes a gradient")
        if captions:
            f.row("Spoken word", self.color(None, "Spoken word colour", base + ("active_color",)),
                  QLabel("emphasis"), self.color(None, "Emphasis colour", base + ("emphasis_color",)))
            f.row("Word box", self.color(None, "Box colour", base + ("box_color",)), QLabel("(box mode)"))
        f.row("Outline", self.color(None, "Outline colour", base + ("stroke_color",)))
        self.slider(f, "Outline size", base + ("stroke",), 0, 40, 1, 0, 8)
        f.row("Shadow", self.color(None, "Shadow colour", base + ("shadow_color",)))
        self.slider(f, "Shadow size", base + ("shadow",), 0, 40, 1, 0, 6)
        f.row("Glow", self.color(None, "Glow colour", base + ("glow_color",)))
        self.slider(f, "Glow size", base + ("glow",), 0, 60, 1, 0, 0)
        f.head("Background box")
        self.flag(f, "Show box behind text", base + ("bg",))
        f.row("Box colour", self.color(None, "Box colour", base + ("bg_color",)))
        self.slider(f, "Box opacity", base + ("bg_opacity",), 0, 1, 0.01, 2, 0.75)
        self.slider(f, "Corners", base + ("bg_radius",), 0, 80, 1, 0, 20)
        self.slider(f, "Padding", base + ("bg_pad",), 0, 80, 1, 0, 20)
        f.head("Spacing")
        self.slider(f, "Letters", base + ("letter_spacing",), -6, 40, 0.5, 1, 0.0)
        self.slider(f, "Lines", base + ("line_height",), 0.7, 2.0, 0.01, 2, 1.08)

    def _text(self, c: dict[str, Any]) -> QWidget:
        f_txt = Form(78)
        box = QPlainTextEdit(c.get("text", ""))
        box.setFixedHeight(78)
        box.textChanged.connect(lambda: self._write(("text",), box.toPlainText(), "Edit text"))

        def _sync_box() -> None:
            cc = self.clip()
            if cc and not box.hasFocus() and box.toPlainText() != cc.get("text", ""):
                box.blockSignals(True)
                box.setPlainText(cc.get("text", ""))
                box.blockSignals(False)

        self._syncs.append(_sync_box)
        f_txt.add(box)
        self.choice(f_txt, "Align", ("style", "align"), [("Centre", "center"), ("Left", "left"), ("Right", "right")])
        f_txt.head("Animation")
        self.choice(f_txt, "In", ("anim_in",), [(a.replace("_", " ").title(), a) for a in TR.TEXT_ANIMS_IN])
        self.choice(f_txt, "Out", ("anim_out",), [(a.replace("_", " ").title(), a) for a in TR.TEXT_ANIMS_OUT])
        self.slider(f_txt, "Speed", ("anim_dur",), 0.05, 1.5, 0.01, 2, 0.25)

        f_sty = Form(78)
        self._text_style(f_sty, ("style",))

        f_mot = Form(78)
        f_mot.head("Placement")
        self.slider(f_mot, "Position X", ("x",), 0, 1, 0.002, 3, 0.5, kf=True)
        self.slider(f_mot, "Position Y", ("y",), 0, 1, 0.002, 3, 0.5, kf=True)
        self.slider(f_mot, "Scale", ("scale",), 0.1, 5, 0.01, 2, 1.0, kf=True)
        self.slider(f_mot, "Rotation", ("rotation",), -180, 180, 0.5, 1, 0.0, kf=True)
        self.slider(f_mot, "Opacity", ("opacity",), 0, 1, 0.01, 2, 1.0, kf=True)
        self.slider(f_mot, "Wrap width", ("width",), 0.2, 1.0, 0.01, 2, 0.86)
        return self._make_subtabs("text", [("Content", f_txt), ("Style", f_sty), ("Motion", f_mot)])

    def _captions(self, c: dict[str, Any]) -> QWidget:
        ed = hub.editor
        f_cap = Form(82)
        st = combo([("Restyle from a preset…", "")] + [(s["name"], s["id"]) for s in ST.list_styles()],
                   lambda v: ed.set_captions(True, style=v) if v else None)
        f_cap.add(st)
        self.choice(f_cap, "Animation", ("style", "mode"), [(f"{k.title()}  ·  {v}", k) for k, v in TR.CAPTION_MODES.items()])
        self.slider(f_cap, "Words/screen", ("style", "per_page"), 1, 8, 1, 0, 3)
        self.slider(f_cap, "Max letters", ("style", "max_chars"), 6, 44, 1, 0, 18)
        self.slider(f_cap, "Pop size", ("style", "pop_scale"), 1.0, 1.6, 0.01, 2, 1.14)
        self.choice(f_cap, "Page entrance", ("style", "page_anim"), [("Pop", "pop"), ("Fade", "fade"), ("Slide", "slide"), ("None", "none")])
        em = QLineEdit(", ".join(c.get("emphasis") or []))
        em.setPlaceholderText("words to colour, comma separated")
        em.editingFinished.connect(lambda: ed.set_captions(emphasis=[w for w in em.text().split(",") if w.strip()]))

        def _sync_em() -> None:
            cc = self.clip()
            if cc and not em.hasFocus():
                txt = ", ".join(cc.get("emphasis") or [])
                if em.text() != txt:
                    em.setText(txt)

        self._syncs.append(_sync_em)
        f_cap.row("Emphasis", em)
        self.flag(f_cap, "Follow the cut (auto-sync)", ("auto",))

        f_sty = Form(82)
        self._text_style(f_sty, ("style",), captions=True)

        f_pos = Form(82)
        f_pos.head("Placement")
        self.slider(f_pos, "Position Y", ("y",), 0.05, 0.95, 0.002, 3, 0.7, kf=True)
        self.slider(f_pos, "Position X", ("x",), 0, 1, 0.002, 3, 0.5, kf=True)
        self.slider(f_pos, "Width", ("width",), 0.3, 1.0, 0.01, 2, 0.88)
        self.slider(f_pos, "Scale", ("scale",), 0.3, 3, 0.01, 2, 1.0, kf=True)
        self.slider(f_pos, "Rotation", ("rotation",), -180, 180, 0.5, 1, 0.0, kf=True)
        self.slider(f_pos, "Opacity", ("opacity",), 0, 1, 0.01, 2, 1.0, kf=True)
        return self._make_subtabs("captions", [("Captions", f_cap), ("Style", f_sty), ("Placement", f_pos)])

    # ---- effect clips
    _WANTED_CORNERS: dict[str, tuple[float, float]] = {
        "bottom_left": (0.17, 0.785),
        "bottom_right": (0.83, 0.785),
        "top_left": (0.17, 0.24),
        "top_right": (0.83, 0.24),
    }

    def _fx(self, c: dict[str, Any]) -> QWidget:
        f = Form(86)
        eff = c["effect"]
        spec = FX.FX_EFFECTS.get(eff, {})
        fallback_desc = {
            "wanted_card": "Floating corner mascot card showing who to find in seek-and-find puzzles",
            "countdown_badge": "Animated radial countdown timer that pulses red on the final 3 seconds",
            "callout_ring": "Glowing target ring with numbered badge to reveal a hidden difference or character",
            "split_frame": "Studio split-screen borders, A/B badges and centre divider banner",
            "magnifying_glass": "Animated search magnifying glass lens sweeping across the scene",
        }.get(eff, "")
        desc = spec.get("desc") or fallback_desc
        if desc:
            f.add(label(desc, "muted", wrap=True))
        params = {**spec.get("params", {}), **(c.get("params") or {})}

        if eff == "wanted_card":
            f.head("Wanted card")
            self.text_line(f, "Label", ("params", "label"), default=str(params.get("label") or "FIND ME!"),
                           placeholder="FIND ME!", tip="Badge text shown on top of the mascot card")
            corners = [
                ("Bottom left", "bottom_left"),
                ("Bottom right", "bottom_right"),
                ("Top left", "top_left"),
                ("Top right", "top_right"),
            ]

            def _read_corner() -> str:
                cc = self.clip()
                pr = (cc.get("params") or {}) if cc else {}
                cor = pr.get("corner")
                if cor in self._WANTED_CORNERS:
                    return str(cor)
                x = float(pr.get("x", 0.17))
                y = float(pr.get("y", 0.785))
                return ("top" if y < 0.5 else "bottom") + "_" + ("left" if x < 0.5 else "right")

            def _set_corner(val: str) -> None:
                cx, cy = self._WANTED_CORNERS.get(val, (0.17, 0.785))
                self._write_multi([
                    (("params", "corner"), val),
                    (("params", "x"), cx),
                    (("params", "y"), cy),
                ], "Change wanted card corner")

            cb_cor = combo(corners, _set_corner, current=_read_corner())
            self._syncs.append(lambda: set_combo(cb_cor, _read_corner()) if self.clip() else None)
            f.row("Corner", cb_cor, tip="Which corner the floating mascot card sits in")

            s_sz = Slider(0.14, 0.36, 0.005, 3, default=float(params.get("size", params.get("w", 0.24))))

            def _read_sz() -> None:
                cc = self.clip()
                if cc is None:
                    return
                pr = cc.get("params") or {}
                v = pr.get("size", pr.get("w", 0.24))
                s_sz.set(0.24 if v is None else float(v))

            s_sz.started.connect(lambda: self._begin_gesture("Change wanted card size"))
            s_sz.changed.connect(lambda v: self._write_multi([
                (("params", "size"), round(v, 4)),
                (("params", "w"), round(v, 4)),
            ], "Change wanted card size", snap=False))
            s_sz.finished.connect(self._end_gesture)
            self._syncs.append(_read_sz)
            _read_sz()
            f.row("Size", s_sz, tip="Card width as a fraction of the frame (0.14–0.36)")
            self.color(f, "Border accent", ("params", "color"), default=str(params.get("color") or "#22D3EE"))

        elif eff == "countdown_badge":
            f.head("Countdown timer")
            s_sec = Slider(3, 20, 1, 0, default=int(round(float(params.get("seconds", 8)))))

            def _read_sec() -> None:
                cc = self.clip()
                if cc is None:
                    return
                v = (cc.get("params") or {}).get("seconds", 8)
                s_sec.set(8 if v is None else int(round(float(v))))

            s_sec.started.connect(lambda: self._begin_gesture("Change countdown seconds"))
            s_sec.changed.connect(lambda v: self._write(("params", "seconds"), int(round(v)),
                                                        "Change countdown seconds", snap=False))
            s_sec.finished.connect(self._end_gesture)
            self._syncs.append(_read_sec)
            _read_sec()
            f.row("Seconds", s_sec, tip="Countdown duration in seconds (3–20)")

            self.slider(f, "Position X", ("params", "x"), 0.0, 1.0, 0.005, 3, float(params.get("x", 0.865)),
                        tip="Left to right")
            self.slider(f, "Position Y", ("params", "y"), 0.0, 1.0, 0.005, 3, float(params.get("y", 0.518)),
                        tip="Top to bottom")
            self.slider(f, "Size", ("params", "size"), 0.05, 0.25, 0.005, 3, float(params.get("size", 0.11)),
                        tip="Badge diameter as a fraction of frame width")
            self.color(f, "Colour", ("params", "color"), default=str(params.get("color") or "#22D3EE"))

            def _read_urgent() -> str:
                cc = self.clip()
                pr = (cc.get("params") or {}) if cc else {}
                return str(pr.get("urgent_color") or pr.get("warn_color") or params.get("urgent_color")
                           or params.get("warn_color") or "#FF3B5C")

            b_urg = ColorButton(_read_urgent(), False)
            b_urg.changed.connect(lambda v: self._write_multi([
                (("params", "urgent_color"), v),
                (("params", "warn_color"), v),
            ], "Change urgent colour"))
            self._syncs.append(lambda: b_urg.set(_read_urgent()) if self.clip() else None)
            f.row("Urgent colour", b_urg, tip="Colour used on the final 3 seconds")

        elif eff == "callout_ring":
            f.head("Callout ring")

            def _read_idx() -> int:
                cc = self.clip()
                pr = (cc.get("params") or {}) if cc else {}
                if pr.get("index") is not None:
                    return max(0, min(9, int(round(float(pr["index"])))))
                lbl = str(pr.get("label") or "").strip()
                if lbl.isdigit():
                    return max(0, min(9, int(lbl)))
                return 0

            s_idx = Slider(0, 9, 1, 0, default=_read_idx())

            def _sync_idx() -> None:
                if self.clip() is not None:
                    s_idx.set(_read_idx())

            s_idx.started.connect(lambda: self._begin_gesture("Change callout number"))
            s_idx.changed.connect(lambda v: self._write_multi([
                (("params", "index"), int(round(v))),
                (("params", "label"), "" if int(round(v)) == 0 else str(int(round(v)))),
            ], "Change callout number", snap=False))
            s_idx.finished.connect(self._end_gesture)
            self._syncs.append(_sync_idx)
            _sync_idx()
            f.row("Number", s_idx, tip="Badge number (0 hides the number badge, 1–9 shows it)")

            self.slider(f, "Position X", ("params", "x"), 0.0, 1.0, 0.002, 3, float(params.get("x", 0.5)),
                        tip="Left to right")
            self.slider(f, "Position Y", ("params", "y"), 0.0, 1.0, 0.002, 3, float(params.get("y", 0.5)),
                        tip="Top to bottom")
            self.slider(f, "Radius", ("params", "radius"), 0.03, 0.22, 0.005, 3, float(params.get("radius", 0.08)),
                        tip="Ring radius (0.03–0.22)")
            self.color(f, "Colour", ("params", "color"), default=str(params.get("color") or "#FF3B5C"))
            if float(params.get("x2", -1.0)) >= 0.0 and float(params.get("y2", -1.0)) >= 0.0:
                f.head("Paired top-panel ring")
                self.slider(f, "Paired X", ("params", "x2"), 0.0, 1.0, 0.002, 3, float(params["x2"]))
                self.slider(f, "Paired Y", ("params", "y2"), 0.0, 1.0, 0.002, 3, float(params["y2"]))

        elif eff == "split_frame":
            f.head("Split frame")
            self.text_line(f, "Divider text", ("params", "divider_text"),
                           default=str(params.get("divider_text") or ""),
                           placeholder="SPOT 3 DIFFERENCES", tip="Banner text between Panel A and Panel B")
            self.text_line(f, "Label A", ("params", "label_a"), default=str(params.get("label_a") or "A"),
                           placeholder="A", tip="Corner badge on the top panel")
            self.text_line(f, "Label B", ("params", "label_b"), default=str(params.get("label_b") or "B"),
                           placeholder="B", tip="Corner badge on the bottom panel")
            self.color(f, "Colour", ("params", "color"), default=str(params.get("color") or "#22D3EE"))
            self.color(f, "Second colour", ("params", "color2"), default=str(params.get("color2") or "#FFE600"))

        elif eff == "magnifying_glass":
            f.head("Magnifying glass")
            self.flag(f, "Auto-sweep search animation", ("params", "sweep"),
                      tip="Smoothly glide the magnifying glass across the scene while searching",
                      default=bool(params.get("sweep", True)))
            self.slider(f, "Position X", ("params", "x"), 0.0, 1.0, 0.005, 3, float(params.get("x", 0.5)),
                        tip="Left to right")
            self.slider(f, "Position Y", ("params", "y"), 0.0, 1.0, 0.005, 3, float(params.get("y", 0.5)),
                        tip="Top to bottom")
            self.slider(f, "Size", ("params", "size"), 0.06, 0.28, 0.005, 3, float(params.get("size", 0.15)),
                        tip="Lens radius (0.06–0.28)")
            self.color(f, "Colour", ("params", "color"), default=str(params.get("color") or "#22D3EE"))

        else:
            if eff in ("punch", "slow_zoom", "pull_out"):
                self.slider(f, "Zoom", ("params", "amount"), 1.0, 2.0, 0.01, 2, 1.15)
                params.setdefault("x", 0.5)
                params.setdefault("y", 0.42)
            elif eff == "letterbox":
                self.slider(f, "Bar height", ("params", "amount"), 2, 30, 1, 0, 12)
            elif "amount" in params:
                self.slider(f, "Strength", ("params", "amount"), 0, 100, 1, 0, 50)
            for key, name in (("color", "Colour"), ("color2", "Second colour")):
                if key in params:
                    self.color(f, name, ("params", key), default=str(params[key] or ""))
            for key, name, tip in (("x", "Focus X", "Left to right"), ("y", "Focus Y", "Top to bottom"),
                                   ("size", "Size", "Radius of the lit area")):
                if key in params:
                    self.slider(f, name, ("params", key), 0, 1, 0.01, 2, float(params[key]), tip=tip)
            if eff == "look":
                self.choice(f, "Look", ("params", "look"), [(k.replace("_", " ").title(), k) for k in FX.LOOKS])
            if eff == "progress_bar":
                self.slider(f, "Height", ("params", "height"), 2, 40, 1, 0, 10)
                self.choice(f, "Position", ("params", "pos"), [("Top", "top"), ("Bottom", "bottom")])
        f.end()
        return scroll(f)
