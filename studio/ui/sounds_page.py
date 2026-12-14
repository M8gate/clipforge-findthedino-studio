"""The Sounds page: your own sound effects and music with live waveform preview, described so agents can use them."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QPainter
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QFileDialog, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QWidget

from .. import store
from ..agents import librarian
from ..media import probe, sfx as sfxlib
from ..media.probe import AUDIO_EXTS
from . import theme
from .state import hub
from .widgets import Form, Slider, button, combo, hbox, label, panel, set_combo, vbox

AUDIO_FILTER = "Audio (" + " ".join("*" + e for e in sorted(AUDIO_EXTS)) + ")"


class SoundWaveWidget(QWidget):
    """Compact waveform visualiser with live playback progress cursor."""

    _peaks_ready = Signal(str, list)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(64)
        self._path = ""
        self._peaks: list[float] = []
        self._progress = 0.0
        self._peaks_ready.connect(self._on_peaks)

    def set_file(self, path: str) -> None:
        if path == self._path:
            return
        self._path = path
        self._peaks = []
        self._progress = 0.0
        self.update()
        if not path or not Path(path).exists():
            return

        def load() -> None:
            try:
                peaks = probe.waveform(path, bins=120)
            except Exception:  # noqa: BLE001
                peaks = []
            try:
                self._peaks_ready.emit(path, peaks)
            except RuntimeError:
                pass

        threading.Thread(target=load, daemon=True).start()

    def set_progress(self, frac: float) -> None:
        self._progress = max(0.0, min(1.0, float(frac)))
        self.update()

    def _on_peaks(self, path: str, peaks: list) -> None:
        if path == self._path:
            self._peaks = [float(x) for x in peaks]
            self.update()

    def paintEvent(self, _e: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0, 0, self.width(), self.height())
        p.fillRect(r, QColor(theme.BG))
        p.setPen(QColor(theme.BORDER))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        if not self._peaks:
            p.setPen(QColor(theme.MUTED))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "No audio selected" if not self._path else "Loading waveform…")
            return
        n = len(self._peaks)
        pad_x, pad_y = 10.0, 8.0
        usable_w = max(1.0, self.width() - pad_x * 2)
        usable_h = max(1.0, self.height() - pad_y * 2)
        bar_w = usable_w / n
        mid = self.height() / 2.0
        prog_x = pad_x + self._progress * usable_w
        c_played = QColor(theme.CYAN)
        c_rest = QColor(theme.ACCENT)
        c_rest.setAlpha(185)
        for i, v in enumerate(self._peaks):
            x = pad_x + i * bar_w
            bh = max(3.0, min(1.0, v) * usable_h)
            col = c_played if self._progress > 0 and x <= prog_x else c_rest
            p.fillRect(QRectF(x, mid - bh / 2.0, max(1.5, bar_w - 1.2), bh), col)
        if self._progress > 0:
            p.fillRect(QRectF(prog_x - 1, 4, 2, self.height() - 8), QColor(theme.TEXT))


class SoundsPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(lambda it, _p: self._show(it.data(Qt.ItemDataRole.UserRole)) if it else self._clear_detail())
        self.filter = combo(
            [("Everything", ""), ("My sound effects", "my_sfx"), ("My music", "my_music"), ("Built-in effects", "builtin")],
            lambda _v: self.refresh(),
        )
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search…")
        self.search.textChanged.connect(lambda _t: self.refresh())
        self.count = label("", "muted")
        left = vbox(
            label("Sounds", "h1"),
            label(
                "Add sound effects and music you've found. The agents pick from this library by name, and you can drag "
                "any sound onto the timeline from the editor's Library tab. Drop audio files anywhere on this page.",
                "muted",
                wrap=True,
            ),
            hbox(
                button("Add sounds…", self._import, "primary", icon_name="plus"),
                button("Add folder…", self._import_folder, icon_name="folder"),
                button("Open folders", self._open, tip="Files you put in these folders are picked up automatically"),
                None,
            ),
            hbox(self.filter, self.search),
            self.list,
            self.count,
            margins=(16, 16, 16, 16),
        )
        left.setStretch(4, 1)

        self._dirty = False
        self._loading = False
        self.wave = SoundWaveWidget()
        self.name = QLineEdit()
        self.name.textEdited.connect(self._mark_dirty)
        self.kind = combo([("Sound effect", "sfx"), ("Music", "music")], lambda _v: self._mark_dirty())
        self.desc = QPlainTextEdit()
        self.desc.setFixedHeight(92)
        self.desc.setPlaceholderText(
            "What this sound is for and where it goes. The agents can't hear: this line is how they choose.\n"
            'e.g. "comedic bass boom: ON a punchline or an awkward silence"'
        )
        self.desc.textChanged.connect(self._mark_dirty)
        self.mood = combo([("—", "")] + [(m.title(), m) for m in sfxlib.MOODS], lambda _v: self._mark_dirty())
        self.volume = Slider(0.0, 1.5, 0.01, 2, default=0.7)
        self.volume.changed.connect(lambda _v: self._mark_dirty())
        self.licence = QLineEdit()
        self.licence.setPlaceholderText("Where it's from / its licence (optional, for your own records)")
        self.licence.textEdited.connect(self._mark_dirty)
        self.facts = label("", "muted", wrap=True)
        self.title = label("Select a sound", "h2")
        f = Form(110)
        f.row("Name", self.name, tip="What the agents call it. Letters, numbers and underscores.")
        f.row("Kind", self.kind)
        f.add(label("What it's for", "muted"))
        f.add(self.desc)
        f.row("Mood", self.mood, tip="For music: the agents can ask for a mood instead of a track")
        f.row("Level", self.volume, tip="How loud it plays when an agent adds it (music is ducked under speech on top of this)")
        f.row("Source", self.licence)
        f.add(self.facts)
        f.end()

        self.play_btn = button("Play", self._play, icon_name="play")
        self.stop_btn = button("Stop", self._stop_play, icon_name="stop")
        self.save_btn = button("Save", self._save, "primary")
        self.rem_btn = button("Remove", self._remove, "danger", icon_name="trash")
        self.restore_btn = button(
            "Restore built-ins",
            self._restore_builtins,
            tip="Bring back the built-in sounds you removed",
        )
        self.restore_btn.hide()
        self.ai_btn = button(
            "Describe with AI",
            self._describe,
            tip="A model writes the 'what it's for' line for every sound that still has an automatic one, from its file name and measurements",
            icon_name="wand",
        )
        self.note = label("", "", wrap=True)
        right = vbox(
            hbox(self.title, None, self.play_btn, self.stop_btn),
            self.wave,
            f,
            hbox(self.save_btn, self.rem_btn, None, self.restore_btn, self.ai_btn),
            self.note,
            label(
                "Chart music gets copyright claims on every platform. For trending sounds, post without music and add "
                "the sound in the TikTok / Instagram / Shorts app, where it is licensed.",
                "muted",
                wrap=True,
            ),
            margins=(16, 16, 16, 16),
        )
        right.setStretch(2, 1)
        self.setLayout(hbox(panel(left), panel(right), spacing=10, margins=(10, 10, 10, 10)))
        self.layout().setStretch(0, 5)
        self.layout().setStretch(1, 4)
        self.player = QMediaPlayer(self)
        self.out = QAudioOutput(self)
        self.player.setAudioOutput(self.out)
        self.player.positionChanged.connect(self._on_pos)
        self.player.playbackStateChanged.connect(self._on_play_state)
        self.current = ""
        self._busy = False
        self.refresh()

    def _mark_dirty(self) -> None:
        if not self._loading:
            self._dirty = True

    def _on_pos(self, ms: int) -> None:
        dur = self.player.duration()
        if dur > 0:
            self.wave.set_progress(ms / dur)

    def _on_play_state(self, state: Any) -> None:
        if state == QMediaPlayer.PlaybackState.StoppedState:
            self.wave.set_progress(0.0)

    # ------------------------------------------------------------ list
    def refresh(self) -> None:
        want, q = self.filter.currentData(), self.search.text().strip().lower()
        sounds = sfxlib.all_sounds()
        self.list.blockSignals(True)
        self.list.clear()
        found_current = False
        for e in sorted(sounds, key=lambda e: (e.get("builtin", False), e["kind"], e["name"])):
            group = "builtin" if e.get("builtin") else f"my_{e['kind']}"
            if (want and group != want) or (q and q not in (e["name"] + " " + e.get("desc", "")).lower()):
                continue
            icon = "🎵" if e["kind"] == "music" else "🔊"
            tag = "" if e.get("builtin") else "  ·  needs a description" if e.get("auto_desc") and len(e.get("desc", "")) < 12 else ""
            extra = f"  ·  {e['mood']}" + (f" {e['bpm']} BPM" if e.get("bpm") else "") if e["kind"] == "music" else ""
            it = QListWidgetItem(f"{icon}  {e['name']}{extra}{tag}\n      {e.get('desc', '')[:96]}")
            it.setData(Qt.ItemDataRole.UserRole, e["name"])
            self.list.addItem(it)
            if e["name"] == self.current:
                self.list.setCurrentItem(it)
                found_current = True
        self.list.blockSignals(False)
        mine = [e for e in sounds if not e.get("builtin")]
        gone = sfxlib.removed_builtins()
        self.restore_btn.setVisible(bool(gone))
        self.restore_btn.setText(f"Restore built-ins ({len(gone)})")
        self.count.setText(
            f"{len(mine)} of your own ({sum(e['kind'] == 'music' for e in mine)} music) · "
            f"{len(sounds) - len(mine)} built in"
        )
        if self.list.count() == 0:
            self._clear_detail()
        elif self.list.currentItem() is None:
            self.list.setCurrentRow(0)
        elif found_current and not self._dirty:
            self._show(self.current)

    def _clear_detail(self) -> None:
        self._loading = True
        self.current = ""
        self.title.setText("No sound selected")
        self.name.clear()
        self.desc.clear()
        self.licence.clear()
        self.facts.setText("")
        self.wave.set_file("")
        for w in (self.name, self.kind, self.desc, self.mood, self.volume, self.licence, self.play_btn, self.save_btn, self.rem_btn):
            w.setEnabled(False)
        self._loading = False
        self._dirty = False

    def _show(self, name: str) -> None:
        e = sfxlib.sound(name)
        if not e:
            self._clear_detail()
            return
        self._loading = True
        self.current = e["name"]
        self.title.setText(e["name"])
        self.name.setText(e["name"])
        for w in (self.desc, self.mood, self.volume, self.licence, self.play_btn, self.save_btn):
            w.setEnabled(True)
        self.name.setEnabled(not e.get("builtin"))
        self.kind.setEnabled(not e.get("builtin"))
        self.rem_btn.setEnabled(True)
        set_combo(self.kind, e["kind"])
        self.desc.setPlainText(e.get("desc", ""))
        set_combo(self.mood, e.get("mood", ""))
        self.volume.set(float(e.get("volume") or 0.7))
        self.licence.setText(e.get("license", ""))
        dur = float(e.get("dur") or 0)
        self.facts.setText(
            (f"{dur:.1f} seconds" if dur else "")
            + (f" · about {e['bpm']} BPM" if e.get("bpm") else "")
            + (" · the description was written automatically from measuring the audio" if e.get("auto_desc") else "")
            + f"\n{e['path']}"
        )
        self.wave.set_file(e["path"])
        self._loading = False
        self._dirty = False

    # ------------------------------------------------------------ actions
    def _play(self) -> None:
        e = sfxlib.sound(self.current)
        if e:
            self.out.setVolume(min(1.0, float(e.get("volume") or 0.7) * (2.5 if e["kind"] == "music" else 1.2)))
            self.player.setSource(QUrl.fromLocalFile(e["path"]))
            self.player.play()

    def _stop_play(self) -> None:
        self.player.stop()

    def _save(self) -> None:
        if not self.current:
            return
        try:
            e = sfxlib.update_sound(
                self.current,
                new_name=self.name.text().strip(),
                kind=self.kind.currentData(),
                desc=self.desc.toPlainText().strip(),
                mood=self.mood.currentData(),
                volume=round(self.volume.value(), 2),
                license=self.licence.text().strip(),
            )
        except (KeyError, ValueError, OSError) as ex:
            hub.status.emit(str(ex))
            return
        self.current = e["name"]
        self._dirty = False
        self.refresh()
        hub.library_changed.emit()
        hub.status.emit(f'Saved "{e["name"]}"')

    def _restore_builtins(self) -> None:
        n = sfxlib.restore_builtins()
        self.refresh()
        hub.library_changed.emit()
        hub.status.emit(f"Restored {n} built-in sound(s)")

    def _remove(self) -> None:
        e = sfxlib.sound(self.current)
        if not e:
            return
        ask = (
            f'Remove the built-in sound "{e["name"]}"? It stays gone until you click Restore built-ins. '
            "Styles and agents that ask for it will use one of your own sounds, or none."
            if e.get("builtin")
            else f'Remove "{e["name"]}" from the library? Its file is deleted from the app\'s folder (your original file is untouched).'
        )
        if QMessageBox.question(self, "Remove sound", ask) == QMessageBox.StandardButton.Yes:
            self.player.stop()
            self.player.setSource(QUrl())
            sfxlib.remove_sound(e["name"])
            self.current = ""
            self._dirty = False
            self.refresh()
            hub.library_changed.emit()

    def add_files(self, files: list[str]) -> None:
        files = [f for f in files if Path(f).suffix.lower() in AUDIO_EXTS]
        if not files:
            hub.status.emit("No audio files in that selection")
            return
        if self._busy:
            hub.status.emit("Still adding the last batch")
            return
        self._busy = True
        added: list[str] = []
        hub.status.emit(f"Adding {len(files)} sound(s): measuring each one…")

        def work(log: Any) -> None:
            for f in files:
                try:
                    added.append(sfxlib.import_sound(f)["name"])
                    log(f"added {Path(f).name}")
                except Exception as ex:  # noqa: BLE001
                    log(f"skipped {Path(f).name}: {ex}")

        def done(_job: dict[str, Any]) -> None:
            self._busy = False
            if added:
                self.current = added[-1]
                self._dirty = False
            self.refresh()
            hub.library_changed.emit()
            self.note.setText(
                f'<span style="color:{theme.GOOD}">Added {len(added)} sound(s).</span> Each got a starting description from '
                'measuring the audio. Check them, or click “Describe with AI”.'
            )
            hub.status.emit(f"Added {len(added)} sound(s)")

        if hub.run("sounds", work, done) is None:
            self._busy = False

    def _import(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add sounds", "", AUDIO_FILTER)
        if files:
            self.add_files(files)

    def _import_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Add every sound in a folder")
        if d:
            self.add_files([str(p) for p in Path(d).rglob("*") if p.suffix.lower() in AUDIO_EXTS][:400])

    def _open(self) -> None:
        sfxlib.SFX_DIR.mkdir(parents=True, exist_ok=True)
        sfxlib.MUSIC_DIR.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(sfxlib.SFX_DIR)))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(sfxlib.MUSIC_DIR)))

    def _describe(self) -> None:
        if self._busy:
            return
        todo = [e for e in sfxlib.all_sounds() if not e.get("builtin") and e.get("auto_desc")]
        if not todo:
            hub.status.emit("Every sound of yours already has a description you wrote or approved")
            return
        self._busy = True
        n = [0]
        model = (store.get_profile(store.model_for("librarian")) or {}).get("label", "?")
        hub.status.emit(f"Describing {len(todo)} sound(s) with {model}…")

        def done(job: dict[str, Any]) -> None:
            self._busy = False
            self._dirty = False
            self.refresh()
            hub.library_changed.emit()
            hub.status.emit(f"Described {n[0]} sound(s)" if job["status"] == "done" else f"Couldn't describe them: {job.get('error')}")

        if hub.run("librarian", lambda log: n.__setitem__(0, librarian.describe(None, log)), done) is None:
            self._busy = False

    # ------------------------------------------------------------ drag and drop
    def dragEnterEvent(self, e: QDragEnterEvent) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent) -> None:  # noqa: N802
        files = []
        for u in e.mimeData().urls():
            p = Path(u.toLocalFile())
            files += [str(x) for x in p.rglob("*")] if p.is_dir() else [str(p)]
        self.add_files(files)
