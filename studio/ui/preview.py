"""The program monitor: plays the timeline through the same Compositor the exporter uses.

Upgrades:
- Paces playback to sequence FPS instead of hammering 62.5fps on 30fps video
- Fixes stale audio mix on sequence/project switches and async QtMultimedia seek snap-to-0
- Live Audio VU level meter driven by the mixed WAV peaks
- Canvas zoom (Fit / 50% / 100%), hover resize/move cursors, fixed clipped-corner resize handles, lock-safe dragging
- J/K/L shuttle support and background still-frame saving"""
from __future__ import annotations

import copy
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QElapsedTimer, QObject, QPointF, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QImage, QLinearGradient, QMouseEvent, QPainter, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QLabel, QSlider, QToolButton, QWidget

from ..config import DATA
from ..core import export
from ..core import model as M
from ..core import textrender as TR
from ..core.compositor import Compositor, FrameSource
from ..media import probe
from . import icons, theme
from .state import hub
from .widgets import combo, hbox, vbox


class AudioMeter(QWidget):
    """Compact live stereo/mono peak level meter beside the monitor transport."""

    def __init__(self) -> None:
        super().__init__()
        self._level = 0.0
        self._peak = 0.0
        self.setFixedSize(64, 14)
        self.setToolTip("Live audio output level")

    def set_level(self, v: float) -> None:
        v = max(0.0, min(1.0, float(v)))
        self._level = v
        self._peak = max(v, self._peak * 0.92)
        self.update()

    def paintEvent(self, _e: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0, 3, self.width(), 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.BG))
        p.drawRoundedRect(r, 4, 4)
        if self._level > 0.01:
            g = QLinearGradient(0, 0, self.width(), 0)
            g.setColorAt(0.0, QColor(theme.GOOD))
            g.setColorAt(0.75, QColor(theme.WARN))
            g.setColorAt(1.0, QColor(theme.BAD))
            p.setBrush(g)
            p.drawRoundedRect(QRectF(0, 3, max(4.0, self.width() * self._level), 8), 4, 4)
        if self._peak > 0.05:
            px = min(self.width() - 2, self.width() * self._peak)
            p.setBrush(QColor("#FFFFFF"))
            p.drawRect(QRectF(px, 2, 1.5, 10))


class Player(QObject):
    frame = Signal()
    playing_changed = Signal(bool)
    mix_ready = Signal(str, str)
    mix_state = Signal(str)
    level_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.ed = None
        self.comp: Compositor | None = None
        self.source: FrameSource | None = None
        self.image: QImage | None = None
        self.t = 0.0
        self.playing = False
        self.rate = 1.0
        self.render_h = 800
        self.quality = 1.0
        self._clock = QElapsedTimer()
        self._anchor = 0.0
        self._play_started_ms = 0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self.audio = QMediaPlayer(self)
        self.out = QAudioOutput(self)
        self.out.setVolume(0.9)
        self.audio.setAudioOutput(self.out)
        self.audio.mediaStatusChanged.connect(self._on_media_status)
        self._pending_audio_start = False
        self._mix_sig = ""
        self._mix_want = ""
        self._mix_path: Path | None = None
        self._mix_wave: np.ndarray | None = None
        self._mix_n = 0
        self._mix_timer = QTimer(self)
        self._mix_timer.setSingleShot(True)
        self._mix_timer.setInterval(450)
        self._mix_timer.timeout.connect(self._start_mix)
        self.mix_ready.connect(self._on_mix)
        hub.project_changed.connect(self._on_project)
        hub.edited.connect(self._on_edit)
        hub.seek.connect(self.seek)

    # ------------------------------------------------------------ state
    @property
    def duration(self) -> float:
        return M.seq_duration(self.ed.seq) if self.ed else 0.0

    def _sync_fps_interval(self) -> None:
        fps = float((self.ed.seq.get("fps") if self.ed else 30) or 30)
        interval = max(14, min(42, int(round(1000.0 / max(15.0, fps)))))
        self._timer.setInterval(interval)

    def _on_project(self) -> None:
        self.pause()
        if self.source:
            self.source.close()
        self.audio.setSource(QUrl())
        self._mix_path = None
        self._mix_wave = None
        self._pending_audio_start = False
        self.ed = hub.editor
        self._mix_sig = self._mix_want = ""
        if self.ed is None:
            self.comp = self.source = self.image = None
            self.frame.emit()
            return
        self._sync_fps_interval()
        self.comp = Compositor(self.ed.project)
        self.source = FrameSource(self.ed.project, use_proxy=True)
        self.t = 0.0
        hub.time = 0.0
        self.render()
        self._mix_timer.start()

    def _on_edit(self, what: str) -> None:
        if self.ed is None:
            return
        self._sync_fps_interval()
        if what == "sequence":
            self.pause()
            self.audio.setSource(QUrl())
            self._mix_path = None
            self._mix_wave = None
            self._mix_sig = self._mix_want = ""
            self._pending_audio_start = False
            self.t = 0.0
            hub.time = 0.0
            hub.time_changed.emit(0.0)
        self.t = min(self.t, max(0.0, self.duration))
        if not self.playing:
            self.render()
        self._mix_timer.start()

    def seek(self, t: float) -> None:
        if self.ed is None:
            return
        self.t = max(0.0, min(float(t), self.duration))
        hub.time = self.t
        if self.playing:
            self._anchor = self.t
            self._clock.restart()
            self._play_started_ms = 0
            if self._mix_path is not None:
                self.audio.setPosition(int(self.t * 1000))
        else:
            self.render()
        hub.time_changed.emit(self.t)

    def step(self, frames: int) -> None:
        if self.ed:
            self.pause()
            fps = float(self.ed.seq.get("fps") or 30)
            self.seek(M.snap_frame(self.t + frames / fps, fps))

    def shuttle_forward(self) -> None:
        """L key: start at 1x, tap again for 2x shuttle."""
        if not self.playing:
            self.rate = 1.0
            self.play()
        else:
            self.rate = 2.0 if self.rate < 1.5 else 1.0
            self._anchor = self.t
            self._clock.restart()
            try:
                self.audio.setPlaybackRate(self.rate)
            except Exception:  # noqa: BLE001
                pass
            hub.status.emit(f"Playback {self.rate:g}x")

    def play(self) -> None:
        if self.ed is None or self.duration <= 0:
            return
        if self.t >= self.duration - 0.05:
            self.t = 0.0
        self.playing = True
        self._sync_fps_interval()
        self._anchor = self.t
        self._clock.restart()
        self._play_started_ms = 0
        self._timer.start()
        if self._mix_path is not None:
            self._start_audio_at_current()
        self.playing_changed.emit(True)

    def _start_audio_at_current(self) -> None:
        status = self.audio.mediaStatus()
        if status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia,
                      QMediaPlayer.MediaStatus.BufferingMedia, QMediaPlayer.MediaStatus.EndOfMedia):
            self._pending_audio_start = False
            try:
                self.audio.setPlaybackRate(self.rate)
            except Exception:  # noqa: BLE001
                pass
            self.audio.setPosition(int(self.t * 1000))
            self.audio.play()
        else:
            self._pending_audio_start = True

    def _on_media_status(self, status: QMediaPlayer.MediaStatus) -> None:
        if self._pending_audio_start and self.playing and status in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        ):
            self._pending_audio_start = False
            try:
                self.audio.setPlaybackRate(self.rate)
            except Exception:  # noqa: BLE001
                pass
            self.audio.setPosition(int(self.t * 1000))
            self.audio.play()

    def pause(self) -> None:
        self.rate = 1.0
        self._pending_audio_start = False
        if not self.playing:
            return
        self.playing = False
        self._timer.stop()
        self.audio.pause()
        self.level_changed.emit(0.0)
        self.playing_changed.emit(False)

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def _tick(self) -> None:
        elapsed = self._clock.elapsed()
        t = self._anchor + (elapsed / 1000.0) * self.rate
        # Only lock onto Qt audio clock after initial 350ms settle window (prevents Windows setPosition race snap-to-0)
        if (elapsed > 350 and self.rate == 1.0 and not self._pending_audio_start
                and self.audio.playbackState() == QMediaPlayer.PlaybackState.PlayingState):
            apos = self.audio.position() / 1000.0
            drift = apos - t
            if 0.22 < abs(drift) < 1.5:
                self._anchor += drift
                t += drift
        if t >= self.duration:
            self.t = self.duration
            self.pause()
        else:
            self.t = t
        hub.time = self.t
        self.render()
        if self._mix_wave is not None and len(self._mix_wave) > 1:
            idx = min(len(self._mix_wave) - 1, max(0, int(self.t * probe.WAVE_RATE)))
            self.level_changed.emit(float(self._mix_wave[idx]))
        hub.time_changed.emit(self.t)

    def render(self) -> None:
        if self.ed is None or self.comp is None:
            return
        seq = self.ed.seq
        h = max(160, int(self.render_h * self.quality)) // 2 * 2
        w = max(90, int(round(h * seq["width"] / max(1, seq["height"])))) // 2 * 2
        try:
            with self.ed.lock:
                self.image = self.comp.render(seq, self.t, w, h, self.source)
        except Exception as e:  # noqa: BLE001 - never let one bad frame take the window down
            hub.status.emit(f"preview: {e}")
        self.frame.emit()

    # ------------------------------------------------------------ sound
    def _start_mix(self) -> None:
        if self.ed is None:
            return
        with self.ed.lock:
            sig = self.ed.seq["id"] + export.audio_signature(self.ed.project, self.ed.seq) + f"{self.duration:.2f}"
            if sig in (self._mix_sig, self._mix_want):
                return
            self._mix_want = sig
            self._mix_n += 1
            seq = copy.deepcopy(self.ed.seq)
            proj_snap = {"id": self.ed.project["id"], "media": copy.deepcopy(self.ed.project.get("media") or {})}
        out = DATA / "cache" / f"mix_{seq['id']}_{self._mix_n}.wav"
        self.mix_state.emit("mixing audio…")

        def work() -> None:
            try:
                export.build_audio(proj_snap, seq, out, loudnorm=False)
                self.mix_ready.emit(str(out), sig)
            except Exception as e:  # noqa: BLE001
                self.mix_ready.emit("", f"ERR {e}")

        threading.Thread(target=work, daemon=True).start()

    def _on_mix(self, path: str, sig: str) -> None:
        if not path:
            self.mix_state.emit("audio mix failed")
            hub.status.emit(sig)
            self._mix_want = ""
            return
        if sig != self._mix_want:               # an older mix finished after a newer one was asked for
            Path(path).unlink(missing_ok=True)
            return
        old = self._mix_path
        self._mix_sig, self._mix_path = sig, Path(path)
        self.audio.setSource(QUrl.fromLocalFile(path))
        gone: list[str] = []
        if self.ed is not None:
            try:
                with self.ed.lock:
                    gone = export.missing_media(self.ed.project, self.ed.seq)
            except Exception:  # noqa: BLE001 - a status hint must never break playback
                gone = []
        self.mix_state.emit(f"{len(gone)} sound file(s) missing" if gone else "")
        if gone:
            hub.status.emit("Left out of the mix (file deleted): " + ", ".join(gone[:5]))
        # Extract lightweight peak envelope for the live VU meter
        threading.Thread(target=self._load_mix_wave, args=(path, sig), daemon=True).start()
        if self.playing:
            self._start_audio_at_current()
        if old and old != self._mix_path:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass

    def _load_mix_wave(self, path: str, sig: str) -> None:
        try:
            import wave

            with wave.open(path, "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            if ch > 1:
                raw = raw.reshape(-1, ch).mean(axis=1)
            step = max(1, sr // probe.WAVE_RATE)
            n = len(raw) // step
            peaks = (np.abs(raw[:n * step].reshape(n, step)).max(axis=1) / 32768.0).astype(np.float32) if n else None
            if sig == self._mix_sig:
                self._mix_wave = peaks
        except Exception:  # noqa: BLE001
            pass

    def shutdown(self) -> None:
        self.pause()
        self._mix_timer.stop()
        self.audio.setSource(QUrl())
        if self.source:
            self.source.close()
        for f in (DATA / "cache").glob("mix_*.wav"):
            try:
                f.unlink()
            except OSError:
                pass


class Canvas(QWidget):
    """Shows the frame; lets you grab what's on it: drag to move, drag a corner to resize."""

    def __init__(self, player: Player) -> None:
        super().__init__()
        self.player = player
        self.safe = ""
        self.zoom = 1.0  # 1.0 = Fit; 0.65 / 1.35 allow zooming out/in
        self.setMinimumSize(200, 300)
        self.setMouseTracking(True)
        self._drag: dict[str, Any] | None = None
        player.frame.connect(self.update)
        hub.selection_changed.connect(self.update)

    def target(self) -> QRectF:
        ed = self.player.ed
        aspect = (ed.seq["width"] / max(1, ed.seq["height"])) if ed else 9 / 16
        w, h = max(20, self.width() - 16), max(20, self.height() - 16)
        if w / max(1, h) > aspect:
            tw, th = h * aspect, h
        else:
            tw, th = w, w / aspect
        tw *= self.zoom
        th *= self.zoom
        return QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th)

    def resizeEvent(self, _e: Any) -> None:  # noqa: N802
        h = int(self.target().height() * self.devicePixelRatioF())
        if abs(h - self.player.render_h) > 8:
            self.player.render_h = min(1280, max(240, h))
            if not self.player.playing:
                self.player.render()

    def clip_rect(self, clip: dict[str, Any]) -> QRectF | None:
        """Where a clip sits on the widget (for the selection box)."""
        r = self.target()
        t = self.player.t
        if not (clip["start"] <= t <= M.clip_end(clip)) or self.player.comp is None:
            return None
        if clip["type"] in ("text", "captions"):
            rect = TR.text_rect(clip, r.width(), r.height(), t - clip["start"])
        elif clip["type"] in ("video", "image"):
            _R, cx, cy, w, h = self.player.comp.geometry(clip, t, r.width(), r.height())
            rect = QRectF(cx - w / 2, cy - h / 2, w, h)
        else:
            return None
        return rect.translated(r.topLeft())

    def _visible_box(self, clip: dict[str, Any]) -> QRectF | None:
        box = self.clip_rect(clip)
        if box is None:
            return None
        return box.intersected(self.target().adjusted(-2, -2, 2, 2))

    def paintEvent(self, _e: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG))
        r = self.target()
        img = self.player.image
        if img is None:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a project to start editing")
            return
        # Subtle frame backdrop border
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.drawRect(r.adjusted(-1, -1, 1, 1))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(r, img)
        if self.safe and self.safe in export.PLATFORMS:
            z = export.PLATFORMS[self.safe]["safe"]
            shade = QColor(248, 113, 113, 44)
            p.fillRect(QRectF(r.left(), r.top(), r.width(), r.height() * z["top"]), shade)
            p.fillRect(QRectF(r.left(), r.bottom() - r.height() * z["bottom"], r.width(), r.height() * z["bottom"]), shade)
            p.fillRect(QRectF(r.right() - r.width() * z["right"], r.top() + r.height() * z["top"], r.width() * z["right"],
                              r.height() * (1 - z["top"] - z["bottom"])), shade)
            p.setPen(QPen(QColor(248, 113, 113, 180), 1, Qt.PenStyle.DashLine))
            p.drawRect(QRectF(r.left() + r.width() * z["left"], r.top() + r.height() * z["top"],
                              r.width() * (1 - z["left"] - z["right"]), r.height() * (1 - z["top"] - z["bottom"])))
        clip = hub.selected_clip()
        if clip is not None:
            box = self._visible_box(clip)
            if box is not None and not box.isEmpty():
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                p.setPen(QPen(QColor(theme.CYAN), 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(box)
                p.setBrush(QColor("#FFFFFF"))
                p.setPen(QPen(QColor(theme.ACCENT), 1.5))
                for c in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
                    p.drawEllipse(c, 5.0, 5.0)

    # ------------------------------------------------------------ direct manipulation
    def _pick(self, pos: QPointF) -> dict[str, Any] | None:
        ed = self.player.ed
        if ed is None:
            return None
        for kinds in (("text",), ("video",)):
            for tr in ed.seq["tracks"]:
                if tr["kind"] not in kinds or tr.get("hidden") or tr.get("locked"):
                    continue
                for c in reversed(tr["clips"]):
                    rect = self._visible_box(c)
                    if rect is not None and rect.contains(pos):
                        return c
        return None

    def _corner_hit(self, box: QRectF, pos: QPointF) -> int:
        for i, c in enumerate((box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight())):
            if (c - pos).manhattanLength() < 15:
                return i
        return -1

    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        ed = self.player.ed
        if ed is None or e.button() != Qt.MouseButton.LeftButton:
            return
        pos = e.position()
        clip = hub.selected_clip()
        box = self._visible_box(clip) if clip else None
        full_box = self.clip_rect(clip) if clip else None
        mode = ""
        if box is not None and not box.isEmpty():
            if self._corner_hit(box, pos) >= 0:
                mode = "scale"
            elif box.contains(pos):
                mode = "move"
        if not mode:
            clip = self._pick(pos)
            hub.select([clip["id"]] if clip else [])
            if clip is None:
                return
            mode, full_box = "move", self.clip_rect(clip)
        if full_box is None:
            return
        tr = self.player.t - clip["start"]
        self._drag = {"mode": mode, "clip": clip, "pos": pos, "center": full_box.center(), "moved": False,
                      "x": M.kf_value(clip, "x", tr, 0.5), "y": M.kf_value(clip, "y", tr, 0.5),
                      "scale": M.kf_value(clip, "scale", tr, 1.0)}
        self.setCursor(Qt.CursorShape.ClosedHandCursor if mode == "move" else Qt.CursorShape.SizeFDiagCursor)

    def _set(self, clip: dict[str, Any], prop: str, v: float) -> None:
        if (clip.get("kf") or {}).get(prop):
            M.set_kf(clip, prop, self.player.t - clip["start"], v)
        else:
            clip[prop] = round(v, 4)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        d = self._drag
        pos = e.position()
        if d is None:
            clip = hub.selected_clip()
            box = self._visible_box(clip) if clip else None
            if box is not None and not box.isEmpty():
                ci = self._corner_hit(box, pos)
                if ci in (0, 3):
                    self.setCursor(Qt.CursorShape.SizeFDiagCursor)
                    return
                if ci in (1, 2):
                    self.setCursor(Qt.CursorShape.SizeBDiagCursor)
                    return
                if box.contains(pos):
                    self.setCursor(Qt.CursorShape.OpenHandCursor)
                    return
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        ed, clip = self.player.ed, d["clip"]
        if ed is None:
            return
        if not d["moved"]:
            if (pos - d["pos"]).manhattanLength() < 3:
                return
            ed.snapshot("Move on canvas" if d["mode"] == "move" else "Resize on canvas")
            d["moved"] = True
        r = self.target()
        with ed.lock:
            if d["mode"] == "move":
                rw, rh = max(1.0, r.width()), max(1.0, r.height())
                if clip.get("region"):
                    rw = max(1.0, rw * float(clip["region"][2] or 1.0))
                    rh = max(1.0, rh * float(clip["region"][3] or 1.0))
                nx, ny = d["x"] + (pos.x() - d["pos"].x()) / rw, d["y"] + (pos.y() - d["pos"].y()) / rh
                if not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:      # snap to the centre lines
                    nx = 0.5 if abs(nx - 0.5) < 0.012 else nx
                    ny = 0.5 if abs(ny - 0.5) < 0.008 and clip["type"] != "captions" else ny
                self._set(clip, "x", nx)
                self._set(clip, "y", ny)
            else:
                a = math.hypot(d["pos"].x() - d["center"].x(), d["pos"].y() - d["center"].y())
                b = math.hypot(pos.x() - d["center"].x(), pos.y() - d["center"].y())
                self._set(clip, "scale", max(0.05, min(12.0, d["scale"] * b / max(a, 1.0))))
            ed.dirty = True
        self.player.render()

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:  # noqa: N802
        if self._drag and self._drag["moved"] and self.player.ed:
            self.player.ed.touch()
        self._drag = None
        self.setCursor(Qt.CursorShape.ArrowCursor)


class Monitor(QWidget):
    """Canvas plus clean 2-row studio transport & overlay footer."""

    def __init__(self) -> None:
        super().__init__()
        self.player = Player()
        self.canvas = Canvas(self.player)
        self.time = QLabel("00:00:00 / 00:00:00")
        self.time.setStyleSheet(f"font-family: Consolas, monospace; color: {theme.TEXT}; font-size: 12px; font-weight: 600;")
        self.mix = QLabel("")
        self.mix.setObjectName("muted")
        self.mix.setStyleSheet(f"color: {theme.CYAN}; font-size: 11px;")
        self.meter = AudioMeter()

        def tb(ic: str, tip: str, fn: Any, size: int = 16) -> QToolButton:
            b = QToolButton()
            b.setIcon(icons.icon(ic, theme.TEXT, size))
            b.setIconSize(QSize(size, size))
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False: fn())
            return b

        self.play_btn = QToolButton()
        self.play_btn.setIcon(icons.icon("play", "#FFFFFF", 16))
        self.play_btn.setIconSize(QSize(16, 16))
        self.play_btn.setToolTip("Play / pause (Space)")
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.setStyleSheet(f"QToolButton {{ background: {theme.ACCENT}; border-radius: 7px; padding: 5px 14px; }}"
                                    f"QToolButton:hover {{ background: {theme.ACCENT_HI}; }}")
        self.play_btn.clicked.connect(lambda _=False: self.player.toggle())

        vol = QSlider(Qt.Orientation.Horizontal)
        vol.setRange(0, 100)
        vol.setValue(90)
        vol.setFixedWidth(68)
        vol.setToolTip("Monitor volume (doesn't change the export)")
        vol.valueChanged.connect(lambda v: self.player.out.setVolume(v / 100.0))

        safe = combo([("Safe zones: off", ""), ("YouTube Shorts", "shorts"), ("TikTok", "tiktok"), ("Instagram Reels", "reels")],
                     self._set_safe)
        safe.setToolTip("Shade where each app's buttons and captions cover your video")
        qual = combo([("Full", 1.0), ("Half", 0.5), ("Draft", 0.25)], self._set_quality)
        qual.setToolTip("Preview resolution (exports are always full quality)")
        zm = combo([("Fit", 1.0), ("65%", 0.65), ("125%", 1.25)], self._set_zoom)
        zm.setToolTip("Canvas zoom")

        row1 = hbox(tb("prev", "Go to start (Home)", lambda: self.player.seek(0)),
                    self.play_btn,
                    tb("next", "Go to end (End)", lambda: self.player.seek(self.player.duration)),
                    8, self.time, self.mix, None, self.meter, spacing=4, margins=(8, 4, 8, 2))
        row2 = hbox(safe, qual, zm, None, QLabel("Vol"), vol, spacing=6, margins=(8, 2, 8, 6))
        self.setLayout(vbox(self.canvas, row1, row2, spacing=0))
        self.layout().setStretch(0, 1)

        self.player.playing_changed.connect(
            lambda on: self.play_btn.setIcon(icons.icon("pause" if on else "play", "#FFFFFF", 16)))
        self.player.mix_state.connect(self.mix.setText)
        self.player.level_changed.connect(self.meter.set_level)
        hub.time_changed.connect(self._show_time)
        hub.edited.connect(lambda _w: self._show_time(self.player.t))
        hub.project_changed.connect(lambda: self._show_time(0.0))

    def _set_safe(self, v: str) -> None:
        self.canvas.safe = v
        self.canvas.update()

    def _set_quality(self, v: float) -> None:
        self.player.quality = v
        self.player.render()

    def _set_zoom(self, v: float) -> None:
        self.canvas.zoom = float(v or 1.0)
        self.canvas.update()

    def _show_time(self, t: float) -> None:
        fps = self.player.ed.seq.get("fps", 30) if self.player.ed else 30
        self.time.setText(f"{M.fmt_time(t, fps)} / {M.fmt_time(self.player.duration, fps)}")

    def save_frame(self, path: str) -> None:
        ed = self.player.ed
        if not ed:
            return
        with ed.lock:
            seq = copy.deepcopy(ed.seq)
            proj_snap = {"id": ed.project["id"], "media": copy.deepcopy(ed.project.get("media") or {})}
        t = self.player.t
        hub.status.emit("Saving frame…")
        hub.run("frame", lambda log: export.still_frame(proj_snap, seq, t, Path(path), seq["width"], seq["height"]),
                done=lambda j: hub.status.emit(f"Saved {Path(path).name}" if j["status"] == "done" else f"Save failed: {j.get('error')}"))
