"""Change / add narrator voice dialog for the Edit page.

Lets the creator switch voice model (Windows, Piper, F5-TTS, Higgsfield / ElevenLabs),
pick or audition a character, tweak the spoken lines & timing, and swap or add the
voiceover clips on the active timeline in a single undoable step.
"""
from __future__ import annotations

import random
import tempfile
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QFileDialog, QInputDialog, QLineEdit, QSpinBox, QWidget)

from .. import store
from ..core import model as M
from ..gen import higgsfield, localvoice, narrator
from ..media import probe
from .state import hub
from .widgets import Form, button, clear_layout, combo, hbox, label, scroll, set_combo, vbox


def _infer_voice_lines(seq: dict[str, Any], project: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Read existing voiceover clips / metadata from `seq`, or build sensible defaults."""
    meta = seq.get("meta") or {}
    saved_v = meta.get("voice") or {}
    saved_lines = list(saved_v.get("lines") or [])

    # 1. Existing voice clips on the timeline (preserve user's start times & tweaks)
    existing: list[dict[str, Any]] = []
    for _tr, c in M.iter_clips(seq, ("audio",)):
        if c.get("role") == "voice":
            existing.append(c)
    existing.sort(key=lambda c: float(c.get("start", 0.0)))

    if existing:
        out: list[dict[str, Any]] = []
        for i, c in enumerate(existing):
            text = (c.get("script") or "").strip()
            if not text and i < len(saved_lines):
                text = str(saved_lines[i].get("text") or "").strip()
            if not text:
                text = _guess_line_text(seq, i, len(existing))
            out.append({
                "name": c.get("name") or f"VO {i + 1}",
                "text": text,
                "start": round(float(c.get("start", 0.0)), 2),
                "volume": float(c.get("volume", 1.0)),
                "afade_in": float(c.get("afade_in", 0.0)),
                "afade_out": float(c.get("afade_out", 0.0)),
            })
        return out

    # 2. Saved voiceover script from Spot-Diff / Seek-and-Find / prior Voice edit
    if saved_lines:
        return [
            {
                "name": str(ln.get("name") or f"VO {i + 1}"),
                "text": str(ln.get("text") or ""),
                "start": round(float(ln.get("start", 0.15)), 2),
            }
            for i, ln in enumerate(saved_lines)
        ]

    # 3. Older Spot-Diff / Find-the-Dino project created before meta["voice"] existed
    sd = meta.get("spotdiff") or {}
    if sd or meta.get("style") == "spot_diff":
        markers = seq.get("markers") or []
        t_outro = max(3.0, M.content_duration(seq) - 2.6)
        for mk in markers:
            lbl = (mk.get("label") or "").lower()
            if "zoom reveal" in lbl:
                t_outro = round(float(mk.get("t", t_outro)) + 0.85, 2)
                break
            if "outro" in lbl:
                t_outro = round(float(mk.get("t", t_outro)) + 0.08, 2)
        return [
            {"name": "VO Hook", "text": _guess_line_text(seq, 0, 2), "start": 0.15},
            {"name": "VO Outro", "text": _guess_line_text(seq, 1, 2), "start": t_outro},
        ]

    # 4. Generic / generated sequence fallback
    hook = (meta.get("hook") or "").strip()
    if not hook and project:
        hook = str((project.get("agent") or {}).get("script") or "").strip()[:240]
    return [{"name": "VO 1", "text": hook or "Watch closely to see what happens next!", "start": 0.15}]


def _guess_line_text(seq: dict[str, Any], index: int, total: int) -> str:
    meta = seq.get("meta") or {}
    sd = meta.get("spotdiff") or {}
    countdown = int(sd.get("countdown") or 8)
    if sd.get("kind") == "seek_find":
        from ..core import seekfind as SF

        mascot_id = sd.get("mascot") or "pip_dino"
        raw_lbl = dict(SF.MASCOTS).get(mascot_id, "the Tiny Dino")
        mname = raw_lbl.split(" (")[0].strip() if mascot_id != "custom" else "the hidden character"
        if index == 0:
            return f"Can you spot {mname} hidden in this picture before the {countdown} second timer hits zero?"
        return f"There he is! Did you find {mname} in time? Comment how many seconds it took you!"
    if sd or meta.get("style") == "spot_diff":
        n = len(sd.get("differences") or []) or 3
        if index == 0:
            return f"Can you spot all {n} differences in {countdown} seconds? Look closely."
        return f"Time's up! How many out of {n} did you spot? Comment your score!"
    return (meta.get("hook") or "").strip() or (f"Voiceover line {index + 1}" if total > 1 else "Watch closely!")


def apply_voice_lines(
    ed: Any,
    lines: list[dict[str, Any]],
    *,
    engine: str = "windows",
    voice_id: str = "",
    variant: str = "elevenlabs",
    rate: int = 1,
    log: Callable[[str], None] = lambda _m: None,
) -> int:
    """Synthesize `lines` with the chosen voice and replace the sequence's voiceover clips (undoable)."""
    active_lines = [ln for ln in lines if (ln.get("text") or "").strip()]
    out_dir = store.project_dir(ed.project["id"]) / "voice"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = store.new_id("vo")

    rendered: list[dict[str, Any]] = []
    try:
        for i, ln in enumerate(active_lines, 1):
            text = ln["text"].strip()
            name = (ln.get("name") or f"VO {i}").strip()
            log(f"narrator [{i}/{len(active_lines)}]: recording {name}…")
            wav_path = out_dir / f"{stamp}_{i:02d}.wav"
            dur = narrator.speak(text, wav_path, log, engine=engine, voice=voice_id, rate=rate, variant=variant)
            info = probe.probe(wav_path)
            actual_dur = max(0.05, float(info.get("duration") or dur or 0.5))
            rendered.append({
                "name": name,
                "text": text,
                "start": max(0.0, float(ln.get("start", 0.0))),
                "path": str(wav_path),
                "dur": actual_dur,
                "volume": float(ln.get("volume", 1.0)),
                "afade_in": float(ln.get("afade_in", 0.0)),
                "afade_out": float(ln.get("afade_out", 0.0)),
            })
    finally:
        narrator.release()

    with ed.action("Change voice"):
        seq = ed.seq
        # Remove existing voice clips (on Voice track or any audio track with role == "voice")
        voice_tr = next((t for t in seq["tracks"] if t.get("kind") == "audio" and t.get("name", "").lower() == "voice"), None)
        for tr in seq["tracks"]:
            if tr.get("kind") == "audio":
                tr["clips"] = [c for c in tr["clips"] if c.get("role") != "voice"]

        if rendered:
            if voice_tr is None:
                voice_tr = M.new_track("audio", "Voice")
                seq["tracks"].append(voice_tr)
            for item in rendered:
                mid = store.new_id("m")
                ed.project["media"][mid] = {
                    "id": mid,
                    "name": item["name"],
                    "path": item["path"],
                    "kind": "audio",
                    "duration": item["dur"],
                    "width": 0,
                    "height": 0,
                    "fps": 30.0,
                    "has_audio": True,
                    "proxy": "",
                    "transcript": item["text"],
                }
                clip = M.audio_clip(
                    mid,
                    item["start"],
                    0.0,
                    item["dur"],
                    volume=item["volume"],
                    role="voice",
                    name=item["name"],
                    afade_in=item["afade_in"],
                    afade_out=item["afade_out"],
                )
                clip["script"] = item["text"]
                voice_tr["clips"].append(clip)
            voice_tr["clips"].sort(key=lambda c: c["start"])

        seq["meta"]["voice"] = {
            "engine": engine,
            "voice": voice_id,
            "variant": variant,
            "rate": int(rate),
            "lines": [
                {"name": ln.get("name") or f"VO {i + 1}", "text": ln.get("text", ""), "start": round(float(ln.get("start", 0.0)), 2)}
                for i, ln in enumerate(active_lines)
            ],
        }
    return len(rendered)


class VoiceDialog(QDialog):
    """Modal dialog opened from the Edit page to swap or add the narrator voice & character."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Change Narrator Voice")
        self.resize(620, 520)
        self._tmp = Path(tempfile.mkdtemp(prefix="cfs_voedit_"))
        self._line_rows: list[tuple[QWidget, str, QDoubleSpinBox, QLineEdit, dict[str, Any]]] = []
        self._busy = False
        self._closed = False

        self.player = QMediaPlayer(self)
        self._aout = QAudioOutput(self)
        self.player.setAudioOutput(self._aout)

        ed = hub.editor
        saved_v = ((ed.seq.get("meta") or {}).get("voice") or {}) if ed else {}
        init_engine = saved_v.get("engine") or "windows"
        init_voice = saved_v.get("voice") or ""
        init_variant = saved_v.get("variant") or "elevenlabs"
        init_rate = int(saved_v.get("rate", 1))

        # Voice model & character controls
        self.engine_box = combo(narrator.ENGINES, lambda _v: self._fill_voices(), current=init_engine)
        self.char_box = combo([])
        self.sample_btn = button("Sample", self._sample_voice, tip="Hear a short preview of this voice character", icon_name="play")
        self.variant_box = combo([(e, e) for e in higgsfield.SPEECH_ENGINES], current=init_variant)
        self.hf_refresh_btn = button("Refresh voices", self._refresh_hf_voices, tip="Fetch your Higgsfield / ElevenLabs voice list")
        self.add_f5_btn = button("Add voice sample…", self._add_f5_voice, icon_name="plus",
                                 tip="Clone a voice from a 5–12s clean audio/video clip (F5-TTS)")
        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(-4, 5)
        self.rate_spin.setValue(init_rate)
        self.rate_spin.setToolTip("0 = natural speed, +1 to +2 = punchier Shorts pacing")

        vform = Form(104)
        vform.row("Voice model", self.engine_box)
        vform.row("Character", self.char_box, self.sample_btn)
        self.hf_row = vform.row("TTS engine", self.variant_box, self.hf_refresh_btn)
        self.f5_row = vform.row("Custom voice", self.add_f5_btn)
        vform.row("Speaking pace", self.rate_spin, label("(-4 slower  ·  +5 faster)", "muted"))
        vform.end()

        self._fill_voices(prefer=init_voice)

        # Editable voiceover lines list
        self.lines_host = QWidget()
        self.lines_lay = vbox(spacing=6, margins=(2, 2, 2, 2))
        self.lines_lay.addStretch(1)
        self.lines_host.setLayout(self.lines_lay)
        lines_scroll = scroll(self.lines_host)
        lines_scroll.setMinimumHeight(175)

        if ed is not None:
            for ln in _infer_voice_lines(ed.seq, ed.project):
                self._add_line_row(ln)

        add_line_btn = button("Add line at playhead", self._add_line_at_playhead, "flat", icon_name="plus")
        self.status_lbl = label("Pick a voice model & character, preview with Sample, then click Apply.", "muted", wrap=True)

        has_existing = bool(ed and any(c.get("role") == "voice" for _t, c in M.iter_clips(ed.seq, ("audio",))))
        self.remove_btn = button("Remove voiceover", self._remove_voice, "danger", icon_name="trash")
        self.remove_btn.setEnabled(has_existing)
        self.cancel_btn = button("Cancel", self.reject)
        self.apply_btn = button("Apply Voice to Edit", self._apply, "primary", icon_name="sounds")

        self.setLayout(vbox(
            label("Narrator Voice & Character", "h2"),
            label("Switch or add voiceover right on this edit. Your existing timeline stays intact and every change can be undone (Ctrl+Z).", "muted", wrap=True),
            vform,
            hbox(label("Voiceover lines", "h2"), None, add_line_btn),
            lines_scroll,
            self.status_lbl,
            hbox(self.remove_btn, None, self.cancel_btn, self.apply_btn, spacing=8),
            spacing=10,
            margins=(16, 14, 16, 14),
        ))

    # ------------------------------------------------------------ voice list
    def _fill_voices(self, prefer: str = "") -> None:
        engine = self.engine_box.currentData() or "windows"
        cur = prefer or (self.char_box.currentData() or "")
        self.char_box.blockSignals(True)
        self.char_box.clear()
        found = narrator.voices(engine)
        if not found:
            placeholder = {
                "higgsfield": "Click Refresh voices (or connect Higgsfield)",
                "piper": "No Piper .onnx voices found",
                "f5": "Click Add voice sample… first",
            }.get(engine, "Default voice")
            self.char_box.addItem(placeholder, "")
        for name, vid in found:
            self.char_box.addItem(name, vid)
        if cur and self.char_box.findData(cur) >= 0:
            self.char_box.setCurrentIndex(self.char_box.findData(cur))
        self.char_box.blockSignals(False)
        self.hf_row.setVisible(engine == "higgsfield")
        self.f5_row.setVisible(engine == "f5")

    def _set_busy(self, busy: bool, msg: str = "") -> None:
        self._busy = busy
        for w in (self.engine_box, self.char_box, self.sample_btn, self.variant_box,
                  self.hf_refresh_btn, self.add_f5_btn, self.rate_spin, self.apply_btn, self.remove_btn):
            w.setEnabled(not busy)
        if not busy and hub.editor:
            has_vo = any(c.get("role") == "voice" for _t, c in M.iter_clips(hub.editor.seq, ("audio",)))
            self.remove_btn.setEnabled(has_vo)
        if msg:
            self.status_lbl.setText(msg)

    def _sample_voice(self) -> None:
        engine = self.engine_box.currentData() or "windows"
        voice_id = self.char_box.currentData() or ""
        variant = self.variant_box.currentData() or "elevenlabs"
        rate = int(self.rate_spin.value())
        sample_text = next((le.text().strip() for _w, _n, _sp, le, _m in self._line_rows if le.text().strip()), "")
        sample_text = sample_text[:140] or narrator.SAMPLE
        out = self._tmp / f"sample_{random.randint(1000, 9999)}.wav"
        self._set_busy(True, "Generating voice sample…")

        def work(log: Any) -> None:
            try:
                narrator.speak(sample_text, out, log, engine=engine, voice=voice_id, rate=rate, variant=variant)
            finally:
                narrator.release()

        def done(job: dict[str, Any]) -> None:
            if self._closed:
                return
            self._set_busy(False)
            if job["status"] == "done" and out.exists():
                self.player.stop()
                self.player.setSource(QUrl())
                self.player.setSource(QUrl.fromLocalFile(str(out)))
                self.player.play()
                self.status_lbl.setText("Playing voice sample…")
            else:
                self.status_lbl.setText("Couldn't preview voice: " + (job.get("error") or "stopped"))

        if hub.run("narrator", work, done) is None:
            self._set_busy(False, "Another narrator job is already running — wait a moment.")

    def _refresh_hf_voices(self) -> None:
        self._set_busy(True, "Refreshing Higgsfield / ElevenLabs voices…")

        def done(job: dict[str, Any]) -> None:
            if self._closed:
                return
            self._fill_voices()
            self._set_busy(False, "Voices updated" if job["status"] == "done" else f"Higgsfield: {job.get('error')}")

        if hub.run("higgsfield", lambda log: higgsfield.connect(), done) is None:
            self._set_busy(False)

    def _add_f5_voice(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Pick a 5–12 second voice sample", "",
            "Audio or video (*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mov *.mkv *.webm)",
        )
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Add F5 voice", "Name this voice character:", text=Path(path).stem[:30])
        if not ok or not name.strip():
            return
        made: dict[str, Any] = {}
        self._set_busy(True, f'Adding voice "{name.strip()}"…')

        def done(job: dict[str, Any]) -> None:
            if self._closed:
                return
            v = made.get("voice")
            if job["status"] != "done" or not v:
                self._set_busy(False, "Couldn't add voice: " + (job.get("error") or "stopped"))
                return
            self._fill_voices(prefer=v["id"])
            self._set_busy(False, f'Added voice "{v["name"]}" — click Sample to hear it')

        if hub.run("narrator", lambda log: made.__setitem__("voice", localvoice.add_voice(path, name.strip(), log)), done) is None:
            self._set_busy(False)

    # ------------------------------------------------------------ lines list
    def _add_line_row(self, ln: dict[str, Any]) -> None:
        row_w = QWidget()
        name = str(ln.get("name") or f"VO {len(self._line_rows) + 1}")
        sp = QDoubleSpinBox()
        sp.setRange(0.0, 600.0)
        sp.setSingleStep(0.1)
        sp.setDecimals(2)
        sp.setSuffix(" s")
        sp.setFixedWidth(78)
        sp.setValue(float(ln.get("start", 0.0)))
        sp.setToolTip("Start time on the timeline")

        le = QLineEdit(str(ln.get("text") or ""))
        le.setPlaceholderText("Spoken voiceover line…")

        rm = button("×", lambda: self._remove_line_row(row_w), "flat", tip="Remove this line")
        rm.setFixedWidth(28)

        row_w.setLayout(hbox(label(name, "muted"), sp, le, rm, spacing=6))
        self.lines_lay.insertWidget(max(0, self.lines_lay.count() - 1), row_w)
        self._line_rows.append((row_w, name, sp, le, dict(ln)))

    def _remove_line_row(self, row_w: QWidget) -> None:
        self._line_rows = [it for it in self._line_rows if it[0] is not row_w]
        self.lines_lay.removeWidget(row_w)
        row_w.deleteLater()

    def _add_line_at_playhead(self) -> None:
        n = len(self._line_rows) + 1
        self._add_line_row({"name": f"VO {n}", "text": "", "start": round(float(hub.time), 2)})

    def _collect_lines(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _w, name, sp, le, orig in self._line_rows:
            txt = le.text().strip()
            if not txt:
                continue
            out.append({
                "name": name,
                "text": txt,
                "start": round(float(sp.value()), 2),
                "volume": float(orig.get("volume", 1.0)),
                "afade_in": float(orig.get("afade_in", 0.0)),
                "afade_out": float(orig.get("afade_out", 0.0)),
            })
        return out

    # ------------------------------------------------------------ apply / remove
    def _remove_voice(self) -> None:
        ed = hub.editor
        if ed is None:
            return
        with ed.action("Remove voiceover"):
            for tr in ed.seq["tracks"]:
                if tr.get("kind") == "audio":
                    tr["clips"] = [c for c in tr["clips"] if c.get("role") != "voice"]
        hub.status.emit("Removed voiceover clips (Ctrl+Z to undo)")
        self.accept()

    def _apply(self) -> None:
        ed = hub.editor
        if ed is None:
            return
        lines = self._collect_lines()
        if not lines:
            self.status_lbl.setText("Enter at least one voiceover line, or click Remove voiceover.")
            return
        engine = self.engine_box.currentData() or "windows"
        voice_id = self.char_box.currentData() or ""
        variant = self.variant_box.currentData() or "elevenlabs"
        rate = int(self.rate_spin.value())
        char_label = self.char_box.currentText()
        self._set_busy(True, f"Recording {len(lines)} line(s) with {char_label}…")

        result: dict[str, Any] = {}

        def work(log: Any) -> None:
            result["n"] = apply_voice_lines(
                ed, lines, engine=engine, voice_id=voice_id, variant=variant, rate=rate, log=log,
            )

        def done(job: dict[str, Any]) -> None:
            if job["status"] == "done":
                hub.status.emit(f"Updated voice to {char_label} ({result.get('n', 0)} clip(s)) — press Space to listen")
                if not self._closed:
                    self.accept()
            elif not self._closed:
                self._set_busy(False, "Couldn't apply voice: " + (job.get("error") or "stopped"))

        if hub.run("narrator", work, done) is None:
            self._set_busy(False, "Another narrator job is already running — wait a moment.")

    def closeEvent(self, e: Any) -> None:  # noqa: N802
        self._closed = True
        self.player.stop()
        super().closeEvent(e)

    def reject(self) -> None:
        self._closed = True
        self.player.stop()
        super().reject()

    def accept(self) -> None:
        self._closed = True
        self.player.stop()
        super().accept()


def open_voice_dialog(parent: QWidget | None = None) -> None:
    if hub.editor is None:
        hub.status.emit("Open a project first to change its voice")
        return
    dlg = VoiceDialog(parent)
    dlg.exec()
