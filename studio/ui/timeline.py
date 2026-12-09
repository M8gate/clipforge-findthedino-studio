"""Pro-Grade Multi-Track Timeline:
- Vertical & horizontal scrollbars (unlimited tracks effortlessly accessible)
- Async video filmstrip thumbnails inside video clips (LRU-evicted)
- Track header toggles: Mute (M), Solo (S), Hide (H), Lock (L) with color indicators & tooltips
- Visible fade slopes, clickable keyframe diamonds, color-coded beat markers, rich hover tooltips, ghost drop preview
- Non-destructive left-edge trim (preserves keyframes & eliminates rounding drift)
- Full locked/hidden track protection & unclamped 'Paste here'"""
from __future__ import annotations

import copy
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QColor, QContextMenuEvent, QDragEnterEvent, QDragLeaveEvent, QDropEvent, QFont, QFontMetrics,
                           QImage, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF, QWheelEvent)
from PySide6.QtWidgets import QMenu, QScrollBar, QToolTip, QWidget

from ..core import effects as FX
from ..core import model as M
from ..media import probe
from . import theme
from .state import hub

HEADER_W = 154
RULER_H = 28
SCROLL_SZ = 10
TRACK_H = {"text": 28, "fx": 24, "video": 50, "audio": 36}
MIME = "application/x-clipforge-item"
EDGE = 7

_BEAT_COLORS = {
    "hook": "#FBBF24",
    "setup": "#60A5FA",
    "build": "#22D3EE",
    "payoff": "#34D399",
    "button": "#C084FC",
    "part": "#F472B6",
}
_TOGGLE_TIPS = {
    "muted": "Mute track audio",
    "solo": "Solo track audio (mutes other tracks)",
    "hidden": "Hide track from picture",
    "locked": "Lock track against edits",
}


class Timeline(QWidget):
    wave_ready = Signal(str)
    thumb_ready = Signal(str)
    zoom_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.pps = 60.0
        self.scroll_x = 0.0
        self.scroll_y = 0
        self.tool = "select"
        self.snapping = True
        self._drag: dict[str, Any] | None = None
        self._snap_x: float | None = None
        self._band: QRectF | None = None
        self._drop_preview: tuple[float, float, float] | None = None  # (x, y, h)
        self._toggles: list[tuple[QRectF, str, str]] = []
        self._kf_hits: list[tuple[QRectF, float, str]] = []
        self._waves: OrderedDict[str, np.ndarray | None] = OrderedDict()
        self._thumbs: OrderedDict[str, QImage | None] = OrderedDict()
        self._thumb_lock = threading.Lock()
        self._clipboard: list[tuple[str, dict[str, Any]]] = []
        self._auto_fit = True
        self.setMinimumHeight(190)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.bar = QScrollBar(Qt.Orientation.Horizontal, self)
        self.bar.valueChanged.connect(self._scrolled_x)
        self.vbar = QScrollBar(Qt.Orientation.Vertical, self)
        self.vbar.valueChanged.connect(self._scrolled_y)
        self.wave_ready.connect(lambda _p: self.update())
        self.thumb_ready.connect(lambda _k: self.update())
        hub.edited.connect(self._on_edit)
        hub.project_changed.connect(self._on_project)
        hub.time_changed.connect(self._on_time)
        hub.selection_changed.connect(self.update)

    # ------------------------------------------------------------ geometry
    @property
    def ed(self) -> Any:
        return hub.editor

    def _content_w(self) -> int:
        return max(1, self.width() - HEADER_W - SCROLL_SZ)

    def _content_h(self) -> int:
        return max(1, self.height() - RULER_H - SCROLL_SZ)

    def x_of(self, t: float) -> float:
        return HEADER_W + t * self.pps - self.scroll_x

    def t_of(self, x: float) -> float:
        return max(0.0, (x - HEADER_W + self.scroll_x) / self.pps)

    def rows(self) -> list[tuple[dict[str, Any], float, float]]:
        out, y = [], RULER_H - self.scroll_y
        for tr in self.ed.seq["tracks"] if self.ed else []:
            h = TRACK_H.get(tr["kind"], 34)
            out.append((tr, y, h))
            y += h + 2
        return out

    def clip_rect(self, c: dict[str, Any], y: float, h: float) -> QRectF:
        return QRectF(self.x_of(c["start"]), y + 2, max(2.0, c["dur"] * self.pps), h - 4)

    def hit(self, pos: QPointF) -> tuple[dict | None, dict | None, str]:
        """(track, clip, part) under the mouse; part is 'l', 'r' or 'body'."""
        for tr, y, h in self.rows():
            if y <= pos.y() < y + h:
                for c in reversed(tr["clips"]):
                    r = self.clip_rect(c, y, h)
                    if r.left() - 2 <= pos.x() <= r.right() + 2:
                        wide = r.width() > 18
                        part = "l" if wide and pos.x() - r.left() < EDGE else "r" if wide and r.right() - pos.x() < EDGE else "body"
                        return tr, c, part
                return tr, None, ""
        return None, None, ""

    def resizeEvent(self, _e: Any) -> None:  # noqa: N802
        self.bar.setGeometry(HEADER_W, self.height() - SCROLL_SZ, self._content_w(), SCROLL_SZ)
        self.vbar.setGeometry(self.width() - SCROLL_SZ, RULER_H, SCROLL_SZ, self._content_h())
        self._sync_bars()
        if self._auto_fit and self.ed:
            self.zoom_fit()

    def showEvent(self, _e: Any) -> None:  # noqa: N802
        if self._auto_fit and self.ed:
            self.zoom_fit()

    def _sync_bars(self) -> None:
        dur = M.seq_duration(self.ed.seq) if self.ed else 0
        view_w = self._content_w()
        total_w = int((dur + 4) * self.pps)
        self.bar.blockSignals(True)
        self.bar.setRange(0, max(0, total_w - view_w))
        self.bar.setPageStep(view_w)
        self.scroll_x = min(self.scroll_x, max(0, total_w - view_w))
        self.bar.setValue(int(self.scroll_x))
        self.bar.blockSignals(False)

        total_h = sum(TRACK_H.get(t["kind"], 34) + 2 for t in self.ed.seq["tracks"]) if self.ed else 0
        view_h = self._content_h()
        self.vbar.blockSignals(True)
        self.vbar.setRange(0, max(0, total_h - view_h))
        self.vbar.setPageStep(view_h)
        self.scroll_y = int(min(self.scroll_y, max(0, total_h - view_h)))
        self.vbar.setValue(self.scroll_y)
        self.vbar.setVisible(total_h > view_h)
        self.vbar.blockSignals(False)

    def _scrolled_x(self, v: int) -> None:
        self.scroll_x = float(v)
        self.update()

    def _scrolled_y(self, v: int) -> None:
        self.scroll_y = int(v)
        self.update()

    def zoom_fit(self) -> None:
        if not self.ed:
            return
        dur = max(4.0, M.seq_duration(self.ed.seq))
        self.pps = max(4.0, (self._content_w() - 40) / dur)
        self.scroll_x = 0.0
        self._fit_dur = M.seq_duration(self.ed.seq)
        self._auto_fit = True
        self._sync_bars()
        self.zoom_changed.emit(self.pps)
        self.update()

    def set_pps(self, pps: float) -> None:
        self._auto_fit = False
        x = self.x_of(hub.time)
        t = self.t_of(x)
        self.pps = max(2.0, min(1200.0, float(pps)))
        self.scroll_x = max(0.0, t * self.pps - (x - HEADER_W))
        self._sync_bars()
        self.update()

    def zoom(self, factor: float, around_x: float | None = None) -> None:
        x = around_x if around_x is not None else self.x_of(hub.time)
        t = self.t_of(x)
        self._auto_fit = False
        self.pps = max(2.0, min(1200.0, self.pps * factor))
        self.scroll_x = max(0.0, t * self.pps - (x - HEADER_W))
        self._sync_bars()
        self.zoom_changed.emit(self.pps)
        self.update()

    def _on_project(self) -> None:
        self.scroll_y = 0
        self.zoom_fit()

    def _on_edit(self, what: str) -> None:
        dur = M.seq_duration(self.ed.seq) if self.ed else 0.0
        grown = abs(dur - getattr(self, "_fit_dur", 0.0)) > 0.04 * max(1.0, dur)
        if what == "sequence" or (self._auto_fit and self._drag is None and grown):
            self.zoom_fit()
        self._sync_bars()
        self.update()

    def _on_time(self, t: float) -> None:
        x = self.x_of(t)
        right_edge = self.width() - SCROLL_SZ - 24
        if self._drag is None and (x > right_edge or x < HEADER_W):
            self.scroll_x = max(0.0, t * self.pps - self._content_w() * 0.15)
            self._sync_bars()
        self.update()

    # ------------------------------------------------------------ async media caches (LRU bounded)
    def _wave(self, path: str) -> np.ndarray | None:
        if path in self._waves:
            self._waves.move_to_end(path)
            return self._waves[path]
        self._waves[path] = None
        while len(self._waves) > 40:
            self._waves.popitem(last=False)

        def work() -> None:
            try:
                val = probe.waveform(path)
            except Exception:  # noqa: BLE001
                val = np.zeros(1, dtype=np.float32)
            self._waves[path] = val
            self.wave_ready.emit(path)

        threading.Thread(target=work, daemon=True).start()
        return None

    def _thumb(self, path: str, sec: float) -> QImage | None:
        bucket = round(sec * 2.0) / 2.0  # 0.5s quantization for high cache hit rate
        key = f"{path}|{bucket:.1f}"
        with self._thumb_lock:
            if key in self._thumbs:
                self._thumbs.move_to_end(key)
                return self._thumbs[key]
            if len(self._thumbs) > 160:
                self._thumbs.popitem(last=False)
            self._thumbs[key] = None

        def work() -> None:
            img: QImage | None = None
            cap = cv2.VideoCapture(path)
            try:
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(bucket * fps)))
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        h, w = fr.shape[:2]
                        th = 42
                        tw = max(16, min(96, int(round(w * th / max(1, h)))))
                        small = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
                        rgb = np.ascontiguousarray(small[..., ::-1])
                        img = QImage(rgb.data, tw, th, rgb.strides[0], QImage.Format.Format_RGB888).copy()
            except Exception:  # noqa: BLE001
                img = None
            finally:
                cap.release()
            with self._thumb_lock:
                self._thumbs[key] = img
            if img is not None:
                self.thumb_ready.emit(key)

        threading.Thread(target=work, daemon=True).start()
        return None

    # ------------------------------------------------------------ tooltips
    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.Type.ToolTip and self.ed:
            pos = QPointF(e.pos())
            tip = self._tooltip_at(pos)
            if tip:
                QToolTip.showText(e.globalPos(), tip, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(e)

    def _tooltip_at(self, pos: QPointF) -> str:
        for rect, _tid, key in self._toggles:
            if rect.contains(pos):
                return _TOGGLE_TIPS.get(key, key)
        if pos.y() < RULER_H and pos.x() >= HEADER_W:
            for mk in self.ed.seq.get("markers", []):
                if abs(self.x_of(mk["t"]) - pos.x()) < 10:
                    return f"{M.fmt_time(mk['t'], frames=False)}  ·  {mk.get('label') or 'Marker'}"
        for kr, kt, prop in self._kf_hits:
            if kr.contains(pos):
                return f"Keyframe: {prop} @ {kt:.2f}s (click to seek)"
        _tr, c, _part = self.hit(pos)
        if c is not None:
            name = c.get("name") or c.get("text") or c.get("effect") or c["type"]
            extra = f" · {c['speed']:g}x" if c.get("speed", 1) != 1 and "speed" in c else ""
            trn = f" · transition: {c['transition']['type']}" if c.get("transition") else ""
            return f"{str(name)[:60]}\n{c['start']:.2f}s → {M.clip_end(c):.2f}s ({c['dur']:.2f}s){extra}{trn}"
        return ""

    # ------------------------------------------------------------ painting
    def paintEvent(self, _e: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        W, H = self.width() - SCROLL_SZ, self.height() - SCROLL_SZ
        p.fillRect(self.rect(), QColor(theme.PANEL))
        if not self.ed:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No project open")
            return
        seq = self.ed.seq
        small = QFont(self.font())
        small.setPointSizeF(8.5)
        p.setFont(small)
        fm = QFontMetrics(small)
        sel = set(hub.selection)
        self._toggles = []
        self._kf_hits = []
        p.setClipRect(QRectF(0, RULER_H, W, H - RULER_H))
        for tr, y, h in self.rows():
            if y + h < RULER_H or y > H:
                continue
            lane_bg = "#0E1018" if tr["kind"] in ("video", "audio") else "#0C0E14"
            p.fillRect(QRectF(HEADER_W, y, W - HEADER_W, h), QColor(lane_bg))
            p.save()
            p.setClipRect(QRectF(HEADER_W, max(y, RULER_H), W - HEADER_W, h))
            for c in tr["clips"]:
                r = self.clip_rect(c, y, h)
                if r.right() < HEADER_W or r.left() > W:
                    continue
                self._paint_clip(p, tr, c, r, c["id"] in sel, fm)
            p.restore()
            # Track header with kind color bar
            p.fillRect(QRectF(0, y, HEADER_W - 1, h), QColor(theme.PANEL2))
            strip_col = QColor(theme.CLIP_COLORS.get(tr["kind"], theme.ACCENT))
            p.fillRect(QRectF(0, y + 2, 3, h - 4), strip_col)
            p.setPen(QColor(theme.TEXT if not tr.get("locked") else theme.MUTED))
            p.drawText(QRectF(9, y, HEADER_W - 86, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       fm.elidedText(tr["name"], Qt.TextElideMode.ElideRight, HEADER_W - 90))
            bx = HEADER_W - 78
            is_av = tr["kind"] in ("video", "audio")
            buttons = (
                ("muted", "M", is_av),
                ("solo", "S", is_av),
                ("hidden", "H", tr["kind"] != "audio"),
                ("locked", "L", True),
            )
            for key, glyph, enabled in buttons:
                if not enabled:
                    bx += 19
                    continue
                br = QRectF(bx, y + h / 2 - 8, 16, 16)
                on = bool(tr.get(key))
                if on:
                    bg = theme.BAD if key in ("muted", "hidden") else theme.CYAN if key == "solo" else theme.WARN
                else:
                    bg = theme.RAISED
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(bg))
                p.drawRoundedRect(br, 4, 4)
                p.setPen(QColor("#0A0B0F" if on else theme.MUTED))
                p.drawText(br, Qt.AlignmentFlag.AlignCenter, glyph)
                self._toggles.append((br, tr["id"], key))
                bx += 19
        p.setClipping(False)

        # Ruler
        p.fillRect(QRectF(0, 0, W, RULER_H), QColor(theme.PANEL2))
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.drawLine(QPointF(0, RULER_H - 0.5), QPointF(W, RULER_H - 0.5))
        step = next((s for s in (0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300) if s * self.pps >= 64), 600)
        t = int(self.t_of(HEADER_W) / step) * step
        p.setPen(QColor(theme.MUTED))
        while self.x_of(t) < W:
            x = self.x_of(t)
            if x >= HEADER_W:
                p.drawLine(QPointF(x, RULER_H - 7), QPointF(x, RULER_H))
                lab = f"{int(t // 60)}:{t % 60:04.1f}" if step < 1 else f"{int(t // 60)}:{int(t % 60):02d}"
                p.drawText(QPointF(x + 3, RULER_H - 9), lab)
            t = round(t + step, 4)

        # Color-coded Beat Markers
        label_end = -1e9
        for mk in seq.get("markers", []):
            x = self.x_of(mk["t"])
            if HEADER_W <= x <= W:
                raw_lbl = (mk.get("label") or "").strip()
                beat = raw_lbl == "beat"
                head = raw_lbl.split(":")[0].strip().lower()
                col = QColor(_BEAT_COLORS.get(head, theme.HOT) if not beat else "#4A5168")
                p.setPen(QPen(col, 1.2 if not beat else 1.0))
                p.drawLine(QPointF(x, RULER_H - (5 if beat else 14)), QPointF(x, RULER_H if beat else H))
                text = raw_lbl.split(":")[0][:12]
                if not beat and text and x > label_end + 8:
                    tw = fm.horizontalAdvance(text) + 8
                    pill_r = QRectF(x + 2, 2, tw, 13)
                    p.setPen(Qt.PenStyle.NoPen)
                    c_bg = QColor(col)
                    c_bg.setAlpha(45)
                    p.setBrush(c_bg)
                    p.drawRoundedRect(pill_r, 3, 3)
                    p.setPen(col)
                    p.drawText(pill_r, Qt.AlignmentFlag.AlignCenter, text)
                    label_end = x + tw

        dur_x = self.x_of(M.seq_duration(seq))
        if HEADER_W < dur_x < W:
            p.fillRect(QRectF(dur_x, RULER_H, W - dur_x, H - RULER_H), QColor(0, 0, 0, 75))
        if self._drop_preview is not None:
            dx, dy, dh = self._drop_preview
            p.setPen(QPen(QColor(theme.CYAN), 2, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(dx, RULER_H), QPointF(dx, H))
            p.fillRect(QRectF(dx, dy + 2, 70, dh - 4), QColor(34, 211, 238, 45))
        if self._snap_x is not None:
            p.setPen(QPen(QColor(theme.HOT), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(self._snap_x, RULER_H), QPointF(self._snap_x, H))

        # Playhead (crisp cyan)
        px = self.x_of(hub.time)
        if px >= HEADER_W - 1:
            p.setPen(QPen(QColor(theme.CYAN), 1.6))
            p.drawLine(QPointF(px, 4), QPointF(px, H))
            p.setBrush(QColor(theme.CYAN))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(QPolygonF([QPointF(px - 6, 2), QPointF(px + 6, 2), QPointF(px + 6, 10),
                                     QPointF(px, 18), QPointF(px - 6, 10)]))
        if self._band is not None:
            p.setPen(QPen(QColor(theme.ACCENT_HI), 1))
            p.setBrush(QColor(124, 92, 255, 42))
            p.drawRect(self._band)

        p.fillRect(QRectF(0, 0, HEADER_W - 1, RULER_H), QColor(theme.PANEL2))
        p.setPen(QColor(theme.CYAN))
        p.drawText(QRectF(10, 0, HEADER_W - 14, RULER_H), Qt.AlignmentFlag.AlignVCenter,
                   M.fmt_time(hub.time, seq.get("fps", 30)))

    def _paint_clip(self, p: QPainter, tr: dict, c: dict, r: QRectF, selected: bool, fm: QFontMetrics) -> None:
        kind = c["type"] if c["type"] != "audio" else c.get("role", "sfx")
        col = QColor(theme.CLIP_COLORS.get(kind, "#888"))
        dim = tr.get("muted") or tr.get("hidden") or (c.get("mute") and c["type"] == "audio")
        if dim:
            col.setAlpha(85)
        path = QPainterPath()
        path.addRoundedRect(r, 5, 5)
        p.fillPath(path, col.darker(185))

        vis_l, vis_r = max(r.left(), HEADER_W), min(r.right(), self.width() - SCROLL_SZ)

        # Async Video Filmstrip Thumbnails inside video clips
        if c["type"] == "video" and vis_r - vis_l > 24 and r.height() >= 34:
            m = self.ed.project["media"].get(c.get("media", ""), {})
            src_path = m.get("proxy") if m.get("proxy") and Path(m["proxy"]).exists() else m.get("path", "")
            if src_path:
                p.save()
                p.setClipPath(path)
                p.setOpacity(0.42 if not dim else 0.2)
                tile_w = 56.0
                x = r.left() + max(0, int((vis_l - r.left()) // tile_w)) * tile_w
                spd = float(c.get("speed") or 1.0)
                while x < vis_r:
                    src_t = c["in"] + ((x - r.left()) / max(1.0, self.pps)) * spd
                    th = self._thumb(src_path, src_t)
                    if th is not None:
                        p.drawImage(QRectF(x, r.top() + 3, tile_w, r.height() - 3), th)
                    x += tile_w
                p.restore()

        # Top color stripe
        p.fillRect(QRectF(r.left(), r.top(), r.width(), 3), col)

        # Waveform
        if c["type"] in ("video", "audio") and vis_r - vis_l > 6:
            m = self.ed.project["media"].get(c.get("media", ""), {})
            if m.get("has_audio") and not c.get("mute"):
                peaks = self._wave(m["path"])
                if peaks is not None and len(peaks) > 1:
                    xs = np.arange(vis_l, vis_r, 2.0)
                    src = c["in"] + (xs - r.left()) / self.pps * float(c.get("speed") or 1)
                    idx = np.clip((src * probe.WAVE_RATE).astype(int), 0, len(peaks) - 1)
                    amp = peaks[idx] * min(1.5, float(c.get("volume", 1) or 0)) * (r.height() * 0.36)
                    mid = r.bottom() - (r.height() * 0.3 if c["type"] == "video" else r.height() * 0.45)
                    p.setPen(QPen(col.lighter(145), 1))
                    for x, a in zip(xs, amp):
                        p.drawLine(QPointF(x, mid - a), QPointF(x, mid + a))

        # Fade-in / Fade-out visual slopes
        fi = float(c.get("fade_in") or c.get("afade_in") or 0)
        fo = float(c.get("fade_out") or c.get("afade_out") or 0)
        if fi > 0.02:
            fw = min(r.width() * 0.5, fi * self.pps)
            p.setBrush(QColor(0, 0, 0, 95))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(QPolygonF([r.topLeft(), QPointF(r.left() + fw, r.top()), r.bottomLeft()]))
        if fo > 0.02:
            fw = min(r.width() * 0.5, fo * self.pps)
            p.setBrush(QColor(0, 0, 0, 95))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(QPolygonF([r.topRight(), QPointF(r.right() - fw, r.top()), r.bottomRight()]))

        # Label / caption words
        p.setPen(QColor("#FFFFFF" if not dim else "#AAAAAA"))
        if c["type"] == "captions" and self.pps > 26:
            last = -1e9
            for w in c.get("words") or []:
                x = self.x_of(c["start"] + w["s"])
                if x > self.width():
                    break
                if x >= HEADER_W - 40 and x - last > 6:
                    p.drawText(QPointF(x, r.center().y() + 4), w["w"])
                    last = x + fm.horizontalAdvance(w["w"])
        else:
            name = c.get("name") or ""
            lab = {"video": name or "video", "image": name or "image", "audio": name or "audio",
                   "text": c.get("text", "").replace("\n", " "), "captions": "Captions",
                   "fx": FX_LABEL.get(c.get("effect", ""), c.get("effect", ""))}[c["type"]]
            if c.get("speed", 1) != 1 and "speed" in c:
                lab += f"  {c['speed']:g}x"
            tx = max(r.left(), HEADER_W) + 6
            if r.right() - tx > 14:
                p.drawText(QRectF(tx, r.top() + 3, r.right() - tx - 4, min(18.0, r.height() - 3)),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           fm.elidedText(lab, Qt.TextElideMode.ElideRight, int(r.right() - tx - 4)))

        if c.get("transition"):
            p.setBrush(QColor("#FFFFFF"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(QPolygonF([QPointF(r.left(), r.bottom()), QPointF(r.left(), r.bottom() - 11), QPointF(r.left() + 11, r.bottom())]))

        for prop, kfs in (c.get("kf") or {}).items():
            p.setBrush(QColor(theme.HOT))
            p.setPen(QPen(QColor("#111"), 0.8))
            for k in kfs:
                kx = r.left() + k["t"] * self.pps
                if HEADER_W <= kx <= self.width():
                    ky = r.bottom() - 5
                    p.drawPolygon(QPolygonF([QPointF(kx, ky - 4), QPointF(kx + 4, ky), QPointF(kx, ky + 4), QPointF(kx - 4, ky)]))
                    self._kf_hits.append((QRectF(kx - 5, ky - 5, 10, 10), c["start"] + k["t"], prop))

        if selected:
            p.setPen(QPen(QColor("#FFFFFF"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 5, 5)

    # ------------------------------------------------------------ snapping
    def _snap_points(self, skip: set[str]) -> list[float]:
        pts = [0.0, hub.time]
        for _tr, c in M.iter_clips(self.ed.seq):
            if c["id"] not in skip and c["type"] != "captions":
                pts += [c["start"], M.clip_end(c)]
        pts += [m["t"] for m in self.ed.seq.get("markers", [])]
        return pts

    def _snap(self, t: float, pts: list[float]) -> tuple[float, bool]:
        if not self.snapping or not pts:
            return t, False
        best = min(pts, key=lambda q: abs(q - t))
        return (best, True) if abs(best - t) * self.pps <= 8 else (t, False)

    # ------------------------------------------------------------ mouse
    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if not self.ed:
            return
        pos = e.position()
        self.setFocus()
        if e.button() != Qt.MouseButton.LeftButton:
            return
        for rect, tid, key in self._toggles:
            if rect.contains(pos):
                tr = M.find_track(self.ed.seq, tid)
                if tr:
                    self.ed.set_track(tid, **{key: not tr.get(key)})
                return
        # Click on a keyframe diamond to jump right to it
        for kr, kt, _prop in self._kf_hits:
            if kr.contains(pos):
                hub.seek.emit(kt)
                return
        if pos.y() < RULER_H:
            self._drag = {"mode": "scrub"}
            hub.seek.emit(self._snap(self.t_of(pos.x()), self._snap_points(set()) if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else [])[0])
            return
        if pos.x() < HEADER_W:
            return
        tr, c, part = self.hit(pos)
        mods = e.modifiers()
        if c is None:
            if not mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
                hub.select([])
            self._drag = {"mode": "band", "pos": pos, "moved": False}
            return
        if tr.get("locked") or tr.get("hidden"):
            return
        if self.tool == "razor":
            t, _ = self._snap(self.t_of(pos.x()), [hub.time])
            self.ed.split_clip(c["id"], t)
            return
        ids = list(hub.selection)
        if mods & Qt.KeyboardModifier.ControlModifier:
            ids = [i for i in ids if i != c["id"]] if c["id"] in ids else ids + [c["id"]]
        elif mods & Qt.KeyboardModifier.ShiftModifier:
            ids = ids + [c["id"]] if c["id"] not in ids else ids
        elif c["id"] not in ids:
            ids = [c["id"]]
        hub.select(ids)
        # Never include locked/hidden track clips in a multi-clip move
        moving = [x for t2, x in M.iter_clips(self.ed.seq)
                  if x["id"] in ids and not t2.get("locked") and not t2.get("hidden")] if part == "body" else [c]
        self._drag = {
            "mode": {"l": "trim_l", "r": "trim_r", "body": "move"}[part],
            "pos": pos, "clip": c, "track": tr, "moved": False,
            "orig": {x["id"]: (x["start"], x["dur"], x.get("in", 0.0)) for x in moving},
            "orig_kf": {x["id"]: copy.deepcopy(x.get("kf") or {}) for x in moving},
            "clips": moving, "pts": self._snap_points({x["id"] for x in moving}),
        }

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if not self.ed:
            return
        pos = e.position()
        d = self._drag
        if d is None:
            for rect, _tid, _key in self._toggles:
                if rect.contains(pos):
                    self.setCursor(Qt.CursorShape.PointingHandCursor)
                    return
            tr, c, part = self.hit(pos) if pos.y() > RULER_H and pos.x() > HEADER_W else (None, None, "")
            if tr and (tr.get("locked") or tr.get("hidden")):
                self.setCursor(Qt.CursorShape.ForbiddenCursor if c else Qt.CursorShape.ArrowCursor)
                return
            self.setCursor(Qt.CursorShape.SplitHCursor if self.tool == "razor" and c else
                           Qt.CursorShape.SizeHorCursor if part in ("l", "r") else Qt.CursorShape.ArrowCursor)
            return
        if d["mode"] == "scrub":
            hub.seek.emit(self.t_of(max(HEADER_W, pos.x())))
            return
        if d["mode"] == "band":
            d["moved"] = True
            self._band = QRectF(d["pos"], pos).normalized()
            ids = [c["id"] for tr, y, h in self.rows()
                   if not tr.get("locked") and not tr.get("hidden")
                   for c in tr["clips"]
                   if self.clip_rect(c, y, h).intersects(self._band) and c["type"] != "captions"]
            hub.select(ids)
            self.update()
            return
        if not d["moved"]:
            if abs(pos.x() - d["pos"].x()) < 3 and abs(pos.y() - d["pos"].y()) < 6:
                return
            self.ed.snapshot({"move": "Move clip", "trim_l": "Trim start", "trim_r": "Trim end"}[d["mode"]])
            d["moved"] = True
        dt = (pos.x() - d["pos"].x()) / self.pps
        c = d["clip"]
        s0, d0, in0 = d["orig"][c["id"]]
        self._snap_x = None
        speed = float(c.get("speed") or 1)
        with self.ed.lock:
            if d["mode"] == "move":
                for cand, edge in ((s0 + dt, 0.0), (s0 + dt + d0, d0)):
                    snapped, ok = self._snap(cand, d["pts"])
                    if ok:
                        dt = snapped - edge - s0
                        self._snap_x = self.x_of(snapped)
                        break
                dt = max(dt, -min(o[0] for o in d["orig"].values()))
                for x in d["clips"]:
                    x["start"] = round(d["orig"][x["id"]][0] + dt, 4)
                if len(d["clips"]) == 1:
                    over, _c, _p = self.hit(QPointF(HEADER_W + 1, pos.y()))
                    cur, _ = M.find_clip(self.ed.seq, c["id"])
                    if over is not None and over is not cur and over["kind"] == cur["kind"] and not over.get("locked"):
                        cur["clips"].remove(c)
                        over["clips"].append(c)
            elif d["mode"] == "trim_l":
                new, ok = self._snap(s0 + dt, d["pts"])
                if ok:
                    self._snap_x = self.x_of(new)
                lo = s0 - in0 / speed if "in" in c and c["type"] != "image" else 0.0
                new = max(max(0.0, lo), min(new, s0 + d0 - M.MIN_DUR))
                total_delta = new - s0
                if "in" in c and c["type"] != "image":
                    c["in"] = round(max(0.0, in0 + total_delta * speed), 4)
                c["start"], c["dur"] = round(new, 4), round(s0 + d0 - new, 4)
                # Recompute keyframes deterministically from press snapshot so dragging back never wipes them!
                c["kf"] = copy.deepcopy(d["orig_kf"][c["id"]])
                M.shift_kfs(c, -total_delta)
            else:
                new, ok = self._snap(s0 + d0 + dt, d["pts"])
                if ok:
                    self._snap_x = self.x_of(new)
                dur = max(M.MIN_DUR, new - s0)
                if c["type"] in ("video", "audio"):
                    m = self.ed.project["media"].get(c["media"], {})
                    max_d = (m.get("duration", 1e9) - c["in"]) / speed
                    if max_d > M.MIN_DUR:
                        dur = min(dur, max_d)
                c["dur"] = round(max(M.MIN_DUR, dur), 4)
                c["kf"] = copy.deepcopy(d["orig_kf"][c["id"]])
                M.shift_kfs(c, 0.0)
        self.ed.touch()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        d, self._drag = self._drag, None
        self._snap_x = None
        if not self.ed or d is None:
            return
        if d["mode"] == "band":
            self._band = None
            if not d["moved"]:
                hub.seek.emit(self._snap(self.t_of(e.position().x()), self._snap_points(set()))[0])
            self.update()
            return
        if d["mode"] == "move" and d["moved"]:
            with self.ed.lock:
                for c in d["clips"]:
                    tr, _ = M.find_clip(self.ed.seq, c["id"])
                    if tr is not None and not M.free_at(tr, c["start"], c["dur"], {c["id"]}):
                        tr["clips"].remove(c)
                        self.ed._place(tr["kind"], tr["name"], c["start"], c["dur"])["clips"].append(c)  # noqa: SLF001
            self.ed.touch()
        self.update()

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if self.ed and e.position().y() > RULER_H:
            _tr, c, _p = self.hit(e.position())
            if c is not None:
                hub.select([c["id"]])
                hub.seek.emit(max(c["start"], min(hub.time, M.clip_end(c) - 0.01))
                              if not (c["start"] <= hub.time < M.clip_end(c)) else hub.time)

    def wheelEvent(self, e: QWheelEvent) -> None:  # noqa: N802
        dy, dx = e.angleDelta().y(), e.angleDelta().x()
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(1.2 if dy > 0 else 1 / 1.2, e.position().x())
        elif (e.modifiers() & Qt.KeyboardModifier.ShiftModifier) or e.position().x() < HEADER_W:
            self.vbar.setValue(int(self.vbar.value() - dy / 2))
        else:
            self.bar.setValue(int(self.bar.value() - (dy or dx)))

    # ------------------------------------------------------------ commands
    def delete_selected(self, ripple: bool = False) -> None:
        if self.ed and hub.selection:
            # Exclude clips on locked tracks
            unlocked = [c["id"] for tr, c in M.iter_clips(self.ed.seq)
                        if c["id"] in hub.selection and not tr.get("locked")]
            if not unlocked:
                return
            hub.select([])
            self.ed.remove_clips(unlocked, ripple)

    def split_at_playhead(self) -> None:
        if not self.ed:
            return
        if hub.selection:
            with self.ed.action("Split"):
                for cid in list(hub.selection):
                    tr, _c = M.find_clip(self.ed.seq, cid)
                    if tr and not tr.get("locked"):
                        self.ed.split_clip(cid, hub.time)
        else:
            self.ed.split(hub.time)

    def copy_selected(self) -> None:
        if self.ed:
            self._clipboard = [(tr["kind"], copy.deepcopy(c)) for tr, c in M.iter_clips(self.ed.seq)
                               if c["id"] in hub.selection and c["type"] != "captions"]

    def paste(self, at: float | None = None) -> None:
        if not self.ed or not self._clipboard:
            return
        base_t = hub.time if at is None else max(0.0, float(at))
        first = min(c["start"] for _k, c in self._clipboard)
        new = []
        with self.ed.action("Paste"):
            for kind, c in self._clipboard:
                n = M.clone_clip(c)
                n["start"] = round(base_t + (c["start"] - first), 4)
                self.ed._place(kind, {"video": "Overlay", "audio": "SFX", "text": "Titles", "fx": "Effects"}[kind],  # noqa: SLF001
                               n["start"], n["dur"])["clips"].append(n)
                new.append(n["id"])
        hub.select(new)

    def nudge(self, frames: int) -> None:
        if self.ed and hub.selection:
            step = frames / float(self.ed.seq.get("fps") or 30)
            with self.ed.action("Nudge"):
                for tr, c in M.iter_clips(self.ed.seq):
                    if c["id"] in hub.selection and not tr.get("locked"):
                        c["start"] = round(max(0.0, c["start"] + step), 4)

    def contextMenuEvent(self, e: QContextMenuEvent) -> None:  # noqa: N802
        if not self.ed or e.pos().y() < RULER_H:
            return
        tr, c, _p = self.hit(QPointF(e.pos()))
        ed = self.ed
        menu = QMenu(self)
        t = self.t_of(e.pos().x())
        if c is not None:
            if c["id"] not in hub.selection:
                hub.select([c["id"]])
            menu.addAction("Split at playhead", self.split_at_playhead)
            menu.addAction("Duplicate", lambda: hub.select(ed.duplicate(list(hub.selection))))
            menu.addAction("Copy", self.copy_selected)
            menu.addSeparator()
            menu.addAction("Delete", self.delete_selected)
            menu.addAction("Ripple delete (close the gap)", lambda: self.delete_selected(True))
            if c["type"] in ("video", "image"):
                menu.addSeparator()
                sub = menu.addMenu("Transition into this clip")
                for name, desc in FX.TRANSITIONS.items():
                    sub.addAction(f"{name.replace('_', ' ').title()}  ·  {desc}", lambda n=name: ed.set_transition(c["id"], n))
            if c["type"] in ("video", "audio"):
                sub = menu.addMenu("Speed")
                for s in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
                    sub.addAction(f"{s:g}x", lambda s=s: ed.set_speed(c["id"], s))
            if c["type"] == "video":
                menu.addAction("Auto-reframe on the subject", lambda: self._slow("Reframing", lambda: ed.auto_reframe(c["id"])))
                follow = menu.addMenu("Auto-reframe on…")
                for text, who in (("The person on the left", "left"), ("The person in the middle", "center"),
                                  ("The person on the right", "right"), ("Everyone", "all")):
                    follow.addAction(text, lambda who=who: self._slow("Reframing", lambda: ed.auto_reframe(c["id"], who)))
                if c.get("reframe"):
                    menu.addAction("Undo auto-reframe", lambda: ed.clear_reframe(c["id"]))
                menu.addAction("Webcam on top…", lambda: self._webcam(c["id"]))
                menu.addAction("Split at scene changes", lambda: self._slow("Finding cuts", lambda: ed.split_scenes(c["id"])))
                before, after = ed.cut_around(c["id"])
                if before or after:
                    menu.addSeparator()
                for gap, where in ((before, "before"), (after, "after")):
                    if gap:
                        menu.addAction(f"Put back the {gap[1] - gap[0]:.1f}s cut {where} this clip",
                                       lambda g=gap: hub.status.emit(ed.restore_source(g[0], g[1], c["media"])))
        else:
            menu.addAction("Paste here", lambda: self.paste(at=t))
            menu.addAction("Add text here", lambda: ed.add_text("Your text", t, 3.0, position="center"))
            menu.addAction("Add marker here", lambda: ed.add_marker(t, ""))
            if tr is not None:
                menu.addSeparator()
                menu.addAction(f"Remove track \"{tr['name']}\"", lambda: ed.remove_track(tr["id"]))
        menu.exec(e.globalPos())

    def _webcam(self, clip_id: str) -> None:
        from .stack_dialog import open_webcam_dialog

        open_webcam_dialog(clip_id, self.window())

    def _slow(self, label: str, fn: Any) -> None:
        hub.status.emit(label + "…")
        hub.run(label, lambda log: log(str(fn())), lambda job: hub.status.emit(job["log"][-1] if job["log"] else label + " done"))

    # ------------------------------------------------------------ drag and drop from the panels
    def dragEnterEvent(self, e: QDragEnterEvent) -> None:  # noqa: N802
        if e.mimeData().hasFormat(MIME) or e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e: Any) -> None:  # noqa: N802
        if self.ed:
            pos = e.position()
            t, _ = self._snap(self.t_of(max(HEADER_W, pos.x())), self._snap_points(set()))
            row = next(((y, h) for _tr, y, h in self.rows() if y <= pos.y() < y + h), (RULER_H, 40))
            self._drop_preview = (self.x_of(t), row[0], row[1])
            self.update()
        e.acceptProposedAction()

    def dragLeaveEvent(self, _e: QDragLeaveEvent) -> None:  # noqa: N802
        self._drop_preview = None
        self.update()

    def dropEvent(self, e: QDropEvent) -> None:  # noqa: N802
        self._drop_preview = None
        self.update()
        if not self.ed:
            return
        pos = e.position()
        t, _ = self._snap(self.t_of(pos.x()), self._snap_points(set()))
        tr, _c, _p = self.hit(pos)
        if e.mimeData().hasFormat(MIME):
            item = json.loads(bytes(e.mimeData().data(MIME)).decode("utf-8"))
            apply_item(item, t, tr["id"] if tr else None)
        elif e.mimeData().hasUrls():
            from .panels import import_paths

            import_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()], at=t)
        e.acceptProposedAction()


FX_LABEL = {k: k.replace("_", " ").title() for k in FX.FX_EFFECTS}


def apply_item(item: dict[str, Any], t: float | None = None, track_id: str | None = None) -> None:
    """Put a library item (media, sound, effect, text, style...) on the timeline at t (or the playhead)."""
    ed = hub.editor
    if ed is None:
        return
    t = hub.time if t is None else t
    kind = item.get("kind")
    try:
        if kind == "media":
            m = ed.media(item["id"])
            tr = M.find_track(ed.seq, track_id) if track_id else None
            ok_track = tr is not None and tr["kind"] == ("audio" if m["kind"] == "audio" else "video")
            c = ed.add_media_clip(item["id"], at=t if item.get("at_time", True) else None, track_id=track_id if ok_track else None)
            hub.select([c["id"]])
        elif kind == "sfx":
            hub.status.emit(ed.add_sfx(item["name"], t))
        elif kind == "music":
            hub.status.emit(ed.set_music(item["name"]) if item.get("name") else ed.set_music("custom", path=item["path"]))
        elif kind == "fx":
            hub.status.emit(ed.add_fx(item["effect"], t))
        elif kind == "clip_fx":
            hub.status.emit(ed.add_clip_effect(hub.selection[0] if hub.selection else "all", item["effect"]))
        elif kind == "transition":
            clip = hub.selected_clip()
            if clip is None or clip["type"] not in ("video", "image"):
                clip = next((c for c in M.main_track(ed.seq)["clips"] if c["start"] > t - 0.05), None)
            if clip is None:
                hub.status.emit("Select the clip the transition should lead into")
            else:
                hub.status.emit(ed.set_transition(clip["id"], item["type"]))
        elif kind == "look":
            hub.status.emit(ed.set_grade(hub.selection[0] if hub.selection else "all", look=item["look"]))
        elif kind == "style":
            hub.status.emit(ed.apply_style(item["id"]))
        elif kind == "text":
            ed.add_text(item.get("text", "Your text"), t, 3.0, position=item.get("position"), style=item.get("style"),
                        anim_in=item.get("anim_in"))
        elif kind == "captions":
            hub.status.emit(ed.set_captions(True, style=item.get("style")))
    except Exception as ex:  # noqa: BLE001 - surface edit errors in the status bar instead of crashing
        hub.status.emit(str(ex))
