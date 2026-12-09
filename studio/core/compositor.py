"""Renders one frame of a sequence. The preview and the exporter both call Compositor.render(), so what you
see while editing is what gets exported.

Order: video tracks (bottom to top, inside the camera move from any punch/zoom/shake effects) -> picture
effects (glitch, black & white, looks) -> overlays (flash, vignette, bars, progress bar) -> text tracks."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient

from . import effects as FX
from . import model as M
from . import textrender as TR

_BLEND = {
    "screen": QPainter.CompositionMode.CompositionMode_Screen,
    "add": QPainter.CompositionMode.CompositionMode_Plus,
    "multiply": QPainter.CompositionMode.CompositionMode_Multiply,
    "overlay": QPainter.CompositionMode.CompositionMode_Overlay,
    "lighten": QPainter.CompositionMode.CompositionMode_Lighten,
    "darken": QPainter.CompositionMode.CompositionMode_Darken,
}


class FrameSource:
    """Decodes frames with OpenCV. Reading forward is cheap; jumping seeks."""

    def __init__(self, project: dict[str, Any], use_proxy: bool = True):
        self.project = project
        self.use_proxy = use_proxy
        self._caps: dict[str, list[dict[str, Any]]] = {}
        self._images: dict[str, np.ndarray | None] = {}
        self._proxy_ready: dict[str, str] = {}
        self._tick = 0

    def path_for(self, media: dict[str, Any]) -> str:
        proxy = media.get("proxy")
        if self.use_proxy and proxy:
            if self._proxy_ready.get(proxy) == "ok":
                return proxy
            if Path(proxy).exists():
                self._proxy_ready[proxy] = "ok"
                return proxy
        return media["path"]

    def _open(self, mid: str) -> dict[str, Any] | None:
        media = self.project["media"].get(mid)
        if not media:
            return None
        path = self.path_for(media)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or media.get("fps") or 30.0
        return {"cap": cap, "fps": fps if 1 < fps < 240 else 30.0, "next": 0, "idx": -1, "frame": None, "used": 0,
                "path": path, "count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)}

    @staticmethod
    def _normalize_image(img: np.ndarray | None) -> np.ndarray | None:
        if img is None:
            return None
        if img.dtype == np.uint16:
            img = (img >> 8).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 2:
            # Grayscale + alpha -> BGRA
            g, a = img[..., 0], img[..., 1]
            img = np.dstack([g, g, g, a])
        return img

    def frame(self, mid: str, src_t: float) -> np.ndarray | None:
        media = self.project["media"].get(mid)
        if not media:
            return None
        if media.get("kind") == "image":
            if mid not in self._images:
                try:
                    raw = cv2.imdecode(np.fromfile(media["path"], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    self._images[mid] = self._normalize_image(raw)
                except OSError:
                    self._images[mid] = None
            return self._images[mid]
        states = self._caps.setdefault(mid, [])
        if states and states[0]["path"] != self.path_for(media):  # the proxy became ready: reopen
            self.release(mid)
            states = self._caps.setdefault(mid, [])
        self._tick += 1
        fps = states[0]["fps"] if states else (media.get("fps") or 30.0)
        want = max(0, int(src_t * fps + 0.01))
        st = next((s for s in states if s["idx"] == want), None)
        if st is None:
            st = next((s for s in states if s["next"] <= want <= s["next"] + 10), None)
        if st is None:
            if len(states) < 2:
                st = self._open(mid)
                if st is None:
                    return None
                states.append(st)
                want = max(0, int(src_t * st["fps"] + 0.01))
            else:
                st = min(states, key=lambda s: s["used"])
        st["used"] = self._tick
        if st["idx"] == want and st["frame"] is not None:
            return st["frame"]
        cap = st["cap"]
        if st["count"] and want >= st["count"]:
            want = max(0, st["count"] - 1)
            if st["idx"] == want and st["frame"] is not None:
                return st["frame"]
        if not (st["next"] <= want <= st["next"] + 10):
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            st["next"] = want
        while st["next"] < want:
            if not cap.grab():
                break
            st["next"] += 1
        ok, frame = cap.read()
        if ok:
            st["next"] += 1
            st["idx"], st["frame"] = want, frame
            return frame
        # EOF fallback: if we were near the last known frame keep it; otherwise seek cleanly to last readable frame
        if st["frame"] is not None and abs(st["idx"] - want) <= int(st["fps"] * 1.5):
            return st["frame"]
        if st["count"] > 1:
            last_idx = max(0, st["count"] - 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, last_idx)
            ok2, f2 = cap.read()
            if ok2:
                st["idx"], st["next"], st["frame"] = last_idx, last_idx + 1, f2
                return f2
        return st["frame"]

    def release(self, mid: str | None = None) -> None:
        for key in [mid] if mid else list(self._caps):
            for s in self._caps.pop(key, []):
                s["cap"].release()

    def close(self) -> None:
        self.release()
        self._images.clear()


def _qimage(frame: np.ndarray, alpha: np.ndarray | None = None) -> QImage:
    """Wrap a BGR/BGRA array without copying. The caller keeps the array alive while the image is used."""
    if frame.shape[2] == 4 or alpha is not None:
        if frame.shape[2] == 3:
            frame = np.dstack([frame, alpha])
        elif alpha is not None:
            frame = frame.copy()
            frame[..., 3] = np.minimum(frame[..., 3], alpha)
        frame = np.ascontiguousarray(frame)
        img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format.Format_ARGB32)
    else:
        frame = np.ascontiguousarray(frame)
        img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format.Format_BGR888)
    img._keep = frame  # noqa: SLF001
    return img


def _ov_light_leak(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    k = float(pr.get("amount", 70)) / 100.0 * math.sin(math.pi * u)
    cx = W * (-0.2 + 1.4 * u)
    for dx, col, rad in ((0, pr.get("color", "#FF9A3C"), 0.95), (W * 0.18, "#FFE9B0", 0.55)):
        g = QRadialGradient(QPointF(cx + dx, H * 0.35), H * rad)
        c = QColor(col)
        c.setAlphaF(min(1.0, 0.85 * k))
        g.setColorAt(0.0, c)
        c2 = QColor(col)
        c2.setAlphaF(0.0)
        g.setColorAt(1.0, c2)
        p.save()
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        p.fillRect(QRectF(0, 0, W, H), g)
        p.restore()


def _ov_spotlight(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    edge = min(1.0, u * 8, (1 - u) * 8)
    g = QRadialGradient(QPointF(float(pr.get("x", 0.5)) * W, float(pr.get("y", 0.4)) * H), float(pr.get("size", 0.32)) * H)
    g.setColorAt(0.0, QColor(0, 0, 0, 0))
    g.setColorAt(0.75, QColor(0, 0, 0, 0))
    g.setColorAt(1.0, QColor(0, 0, 0, int(255 * min(1.0, float(pr.get("amount", 70)) / 100.0) * edge)))
    p.fillRect(QRectF(0, 0, W, H), g)


def _ov_tint(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    c = QColor(pr.get("color", "#FF0033"))
    c.setAlphaF(min(1.0, float(pr.get("amount", 40)) / 100.0 * min(1.0, u * 6, (1 - u) * 6)))
    p.save()
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Overlay)
    p.fillRect(QRectF(0, 0, W, H), c)
    p.restore()
    c.setAlphaF(c.alphaF() * 0.35)
    p.fillRect(QRectF(0, 0, W, H), c)


def _ov_speed_lines(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    rng = np.random.default_rng(int(t * 15))                     # a new set of lines every other frame
    k = float(pr.get("amount", 60)) / 100.0
    cx, cy = float(pr.get("x", 0.5)) * W, float(pr.get("y", 0.42)) * H
    far = math.hypot(W, H)
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255, int(235 * min(1.0, u * 8, (1 - u) * 5))))
    for _ in range(int(26 + 60 * k)):
        ang = rng.uniform(0, math.tau)
        inner = far * rng.uniform(0.24, 0.42) * (1.15 - 0.4 * k)
        half = rng.uniform(0.004, 0.018)
        path = QPainterPath()
        path.moveTo(cx + math.cos(ang) * inner, cy + math.sin(ang) * inner)
        path.lineTo(cx + math.cos(ang - half) * far, cy + math.sin(ang - half) * far)
        path.lineTo(cx + math.cos(ang + half) * far, cy + math.sin(ang + half) * far)
        path.closeSubpath()
        p.drawPath(path)
    p.restore()


_CONFETTI = ("#FF3B6B", "#FFD60A", "#34D399", "#60A5FA", "#C084FC", "#FB923C", "#FFFFFF")


def _ov_confetti(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    rng = np.random.default_rng(11)                              # the same burst every time it is drawn
    n = int(60 + 140 * float(pr.get("amount", 60)) / 100.0)
    fade = min(1.0, (1 - u) * 4)
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    for i in range(n):
        side = -1 if i % 2 else 1
        x0, y0 = (0.5 - side * 0.42) * W, H * 0.62
        vx = side * rng.uniform(0.15, 0.9) * W
        vy = -rng.uniform(0.6, 1.5) * H
        spin, size = rng.uniform(-9, 9), rng.uniform(0.008, 0.02) * W
        x = x0 + vx * age * 0.9
        y = y0 + vy * age + 1.25 * H * age * age
        if not (-20 < y < H + 20):
            continue
        p.save()
        p.translate(x, y)
        p.rotate(math.degrees(spin * age) + i * 40)
        c = QColor(_CONFETTI[i % len(_CONFETTI)])
        c.setAlphaF(fade)
        p.setBrush(c)
        p.drawRect(QRectF(-size / 2, -size * 0.3, size, size * 0.6 * abs(math.cos(spin * age * 2.2)) + 1))
        p.restore()
    p.restore()


def _ov_split_frame(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    """Crisp rounded frames around Image A & Image B, subtle A/B corner pills, and a centre status divider."""
    from PySide6.QtGui import QFont, QPen

    col = QColor(pr.get("color", "#22D3EE"))
    col2 = QColor(pr.get("color2", "#FFE600"))
    top = pr.get("top") or [0.04, 0.145, 0.92, 0.34]
    bot = pr.get("bottom") or [0.04, 0.545, 0.92, 0.34]
    scale = W / M.CANVAS_W
    rad = 22.0 * scale
    fade = min(1.0, age / 0.25)

    p.save()
    p.setOpacity(fade)
    bg_corner = QColor(pr.get("bg_color", "#080B14"))
    for rect_n, tag, accent in ((top, str(pr.get("label_a", "A")), col), (bot, str(pr.get("label_b", "B")), col2)):
        r = QRectF(rect_n[0] * W, rect_n[1] * H, rect_n[2] * W, rect_n[3] * H)
        # Cleanly mask sharp image corners outside the rounded border so every panel is a crisp rounded card
        outer_p = QPainterPath()
        outer_p.addRect(r.adjusted(-2.0, -2.0, 2.0, 2.0))
        inner_p = QPainterPath()
        inner_p.addRoundedRect(r, rad, rad)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg_corner)
        p.drawPath(outer_p.subtracted(inner_p))
        # Soft outer glow stroke
        glow = QColor(accent)
        glow.setAlpha(55)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(glow, max(2.0, 9.0 * scale)))
        p.drawRoundedRect(r, rad, rad)
        # Crisp inner frame line
        border = QColor(accent)
        border.setAlpha(220)
        p.setPen(QPen(border, max(1.2, 3.2 * scale)))
        p.drawRoundedRect(r, rad, rad)
        # Corner badge pill (A / B)
        if tag:
            bw = max(44.0, (24.0 + len(tag) * 16.0)) * scale
            bh = 42.0 * scale
            br = QRectF(r.left() + 14.0 * scale, r.top() + 14.0 * scale, bw, bh)
            bg = QColor("#0B0E17")
            bg.setAlpha(215)
            p.setPen(QPen(border, max(1.0, 2.0 * scale)))
            p.setBrush(bg)
            p.drawRoundedRect(br, 10.0 * scale, 10.0 * scale)
            f = QFont("Segoe UI")
            f.setPixelSize(max(10, int(24 * scale)))
            f.setBold(True)
            p.setFont(f)
            p.setPen(accent)
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, tag)

    # Centre divider strip between top & bottom panels (shifted slightly left if countdown badge occupies the right)
    mid_y = ((top[1] + top[3]) + bot[1]) * 0.5 * H
    div_text = str(pr.get("divider_text") or "")
    if div_text:
        pill_h = 48.0 * scale
        pill_w = min(W * 0.64, max(280.0 * scale, (len(div_text) * 16.0 + 56.0) * scale))
        cx_div = W * float(pr.get("divider_x", 0.42))
        # Subtle divider hairlines left and right
        line_c = QColor(col)
        line_c.setAlpha(85)
        p.setPen(QPen(line_c, max(1.0, 2.0 * scale)))
        if cx_div - pill_w * 0.5 - 12 * scale > W * 0.05:
            p.drawLine(QPointF(W * 0.05, mid_y), QPointF(cx_div - pill_w * 0.5 - 12 * scale, mid_y))
        if cx_div + pill_w * 0.5 + 12 * scale < W * 0.78:
            p.drawLine(QPointF(cx_div + pill_w * 0.5 + 12 * scale, mid_y), QPointF(W * 0.78, mid_y))
        pr_rect = QRectF(cx_div - pill_w * 0.5, mid_y - pill_h * 0.5, pill_w, pill_h)
        pill_bg = QColor("#0E1322")
        pill_bg.setAlpha(240)
        p.setBrush(pill_bg)
        p.setPen(QPen(col, max(1.2, 2.4 * scale)))
        p.drawRoundedRect(pr_rect, pill_h * 0.5, pill_h * 0.5)
        f = QFont("Segoe UI")
        f.setPixelSize(max(10, int(23 * scale)))
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#F8FAFC"))
        p.drawText(pr_rect, Qt.AlignmentFlag.AlignCenter, div_text)
    p.restore()


def _clip_rem_t(u: float, age: float) -> float:
    """Remaining seconds in an FX clip inferred from normalized progress u and local age."""
    if u <= 1e-6:
        return 999.0
    dur = age / u
    return max(0.0, dur - age)


def _draw_sparkle_star(p: QPainter, sx: float, sy: float, r: float, rot_deg: float, col: QColor, alpha: float) -> None:
    """Crisp twinkling 4-point broadcast sparkle star with soft colored glow + white core."""
    if r <= 0.5 or alpha <= 0.02:
        return
    p.save()
    p.translate(sx, sy)
    p.rotate(rot_deg)
    # Soft outer glow dot
    g = QRadialGradient(QPointF(0.0, 0.0), r * 1.45)
    gc = QColor(col)
    gc.setAlphaF(min(1.0, alpha * 0.55))
    g.setColorAt(0.0, gc)
    gc0 = QColor(col)
    gc0.setAlphaF(0.0)
    g.setColorAt(1.0, gc0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(g)
    p.drawEllipse(QPointF(0.0, 0.0), r * 1.45, r * 1.45)

    def _star_path(rad: float, pinch: float) -> QPainterPath:
        c = rad * pinch
        path = QPainterPath()
        path.moveTo(0.0, -rad)
        path.quadTo(c, -c, rad, 0.0)
        path.quadTo(c, c, 0.0, rad)
        path.quadTo(-c, c, -rad, 0.0)
        path.quadTo(-c, -c, 0.0, -rad)
        path.closeSubpath()
        return path

    # Colored accent halo star
    halo_c = QColor(col)
    halo_c.setAlphaF(min(1.0, alpha * 0.85))
    p.setBrush(halo_c)
    p.drawPath(_star_path(r * 1.15, 0.22))

    # Razor-sharp pure white inner sparkle core
    core_c = QColor(255, 255, 255, int(255 * min(1.0, alpha)))
    p.setBrush(core_c)
    p.drawPath(_star_path(r * 0.88, 0.16))
    p.restore()


def _ov_countdown_badge(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    """Radial countdown badge with per-second digit spring pop and fiery final-3s urgency halo + micro-shake."""
    local_t = max(0.0, float(age))
    secs = max(1, int(round(float(pr.get("seconds", 7)))))
    rem = max(0.0, float(secs) - local_t)
    shown = max(1, int(math.ceil(rem - 1e-4))) if rem > 0.02 else 0
    prog = max(0.0, min(1.0, rem / float(secs)))

    # Punchy per-second pop animation: digit springs 1.22 -> 1.0 in first 0.18s of each new integer second
    if shown > 0:
        sec_elapsed = max(0.0, float(shown) - rem)
        if sec_elapsed < 0.18:
            k = sec_elapsed / 0.18
            digit_scale = 1.0 + 0.22 * ((1.0 - k) ** 2) * math.cos(k * math.pi * 0.85)
            ring_beat = 1.0 + 0.065 * ((1.0 - k) ** 2)
        else:
            digit_scale = 1.0
            ring_beat = 1.0
    else:
        digit_scale = 1.0
        ring_beat = 1.0

    scale = W / M.CANVAS_W
    cx, cy = float(pr.get("x", 0.87)) * W, float(pr.get("y", 0.51)) * H
    rad = float(pr.get("size", 0.105)) * W * 0.5 * ring_beat

    urgent = rem <= 3.0
    if urgent:
        ring_col = QColor(pr.get("warn_color", "#FF3B5C"))
        urgency = 1.0 - max(0.0, min(1.0, rem / 3.0))
        # High-stakes deterministic micro-shake (up to +-2.5px at 1080p)
        shake_amp = 2.5 * scale * (0.55 + 0.45 * urgency)
        cx += (math.sin(t * 79.0) * 0.65 + math.sin(t * 131.0 + 1.1) * 0.35) * shake_amp
        cy += (math.cos(t * 91.0 + 0.7) * 0.65 + math.cos(t * 149.0) * 0.35) * shake_amp
    elif shown <= max(4, secs // 2):
        ring_col = QColor("#FFE600")
    else:
        ring_col = QColor(pr.get("color", "#22D3EE"))

    p.save()
    # Fiery pulsing red/gold outer halo ring during final 3 seconds
    if urgent:
        urg_pulse = 0.5 + 0.5 * math.sin(local_t * 16.0)
        halo_r = rad * (1.36 + 0.14 * urg_pulse)
        halo_g = QRadialGradient(QPointF(cx, cy), halo_r)
        gold_c = QColor("#FFD60A")
        gold_c.setAlpha(int(150 + 75 * urg_pulse))
        fire_c = QColor(ring_col)
        fire_c.setAlpha(int(145 + 70 * urg_pulse))
        fade_c = QColor(ring_col)
        fade_c.setAlpha(0)
        halo_g.setColorAt(0.58, gold_c)
        halo_g.setColorAt(0.76, fire_c)
        halo_g.setColorAt(1.0, fade_c)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(halo_g)
        p.drawEllipse(QPointF(cx, cy), halo_r, halo_r)

        # Crisp pulsing fiery outer ring rim
        rim_r = rad * (1.10 + 0.075 * urg_pulse)
        rim_c = QColor("#FFD60A" if urg_pulse > 0.45 else ring_col.name())
        rim_c.setAlpha(int(165 + 85 * urg_pulse))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(rim_c, max(1.8, 4.4 * scale)))
        p.drawEllipse(QPointF(cx, cy), rim_r, rim_r)
    else:
        # Subtle ambient glow behind badge
        amb = QColor(ring_col)
        amb.setAlpha(45)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(amb)
        p.drawEllipse(QPointF(cx, cy), rad * 1.12, rad * 1.12)

    # Soft dark drop shadow
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 125))
    p.drawEllipse(QPointF(cx, cy + 5.0 * scale), rad * 1.02, rad * 1.02)

    # Dark circular disc with subtle glassy vertical gradient
    disc_g = QLinearGradient(QPointF(cx, cy - rad), QPointF(cx, cy + rad))
    disc_g.setColorAt(0.0, QColor(24, 32, 52, 240))
    disc_g.setColorAt(1.0, QColor(9, 13, 24, 244))
    p.setBrush(disc_g)
    p.setPen(QPen(QColor(255, 255, 255, 58), max(1.5, 3.6 * scale)))
    p.drawEllipse(QPointF(cx, cy), rad, rad)

    # Subtle inner track groove
    arc_r = rad - 5.5 * scale
    arc_rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2.0, arc_r * 2.0)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 28), max(2.0, 8.0 * scale)))
    p.drawEllipse(arc_rect)

    # Sweeping progress arc with soft glow pass
    span = int(round(-360.0 * prog * 16.0))
    if span != 0:
        glow_arc = QColor(ring_col)
        glow_arc.setAlpha(95)
        glow_pen = QPen(glow_arc, max(3.5, 13.5 * scale))
        glow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(glow_pen)
        p.drawArc(arc_rect, 90 * 16, span)

        pen = QPen(ring_col, max(2.2, 8.5 * scale))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(arc_rect, 90 * 16, span)

        # Bright glowing leading-edge tip dot
        if 0.02 < prog < 0.99:
            tip_ang = -math.pi * 0.5 + prog * math.tau
            tx = cx + math.cos(tip_ang) * arc_r
            ty = cy + math.sin(tip_ang) * arc_r
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 225))
            p.drawEllipse(QPointF(tx, ty), max(1.5, 3.2 * scale), max(1.5, 3.2 * scale))

    # Crisp countdown digit with punchy per-second spring scale
    f = QFont("Arial Black")
    f.setPixelSize(max(12, int(rad * 1.12)))
    f.setBold(True)
    p.setFont(f)
    p.save()
    p.translate(cx, cy)
    p.scale(digit_scale, digit_scale)
    txt_rect = QRectF(-rad, -rad, rad * 2.0, rad * 2.0)
    # Subtle drop shadow for razor-sharp digit readability
    p.setPen(QColor(0, 0, 0, 165))
    p.drawText(txt_rect.translated(0.0, 2.5 * scale), Qt.AlignmentFlag.AlignCenter, str(shown))
    p.setPen(QColor("#FFE8A3") if (urgent and digit_scale > 1.08) else (ring_col if urgent else QColor("#FFFFFF")))
    p.drawText(txt_rect, Qt.AlignmentFlag.AlignCenter, str(shown))
    p.restore()
    p.restore()


def _ov_callout_ring(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    """Animated elastic pop-in glowing target circle + radar ripple + rotating dashed reticle + 4 sparkle stars."""
    col = QColor(pr.get("color", "#FF3B5C"))
    scale = W / M.CANVAS_W
    # Elastic pop-in over first 0.28s, gentle breathing pulse after
    if age < 0.28:
        k = max(0.0, age / 0.28)
        pop = 1.0 + 0.35 * math.sin(k * math.pi) * (1.0 - k * 0.5)
        alpha = min(1.0, k * 2.2)
    else:
        pop = 1.0 + 0.042 * math.sin((age - 0.28) * 7.2)
        alpha = min(1.0, (1.0 - u) * 6.0) if u > 0.85 else 1.0
    sweep = min(1.0, max(0.0, age / 0.24))
    raw_lbl = pr.get("label")
    if raw_lbl is None:
        raw_lbl = pr.get("index")
    lbl = "" if raw_lbl is None else str(raw_lbl)

    pts = [(float(pr.get("x", 0.5)), float(pr.get("y", 0.5)))]
    if float(pr.get("x2", -1.0)) >= 0.0 and float(pr.get("y2", -1.0)) >= 0.0:
        pts.append((float(pr["x2"]), float(pr["y2"])))

    base_r = max(24.0 * scale, float(pr.get("radius", 0.075)) * W) * pop
    reticle_rot = age * 36.0
    sparkle_angles = (22.0, 114.0, 204.0, 286.0)
    sparkle_radii = (1.22, 1.16, 1.24, 1.18)

    p.save()
    p.setOpacity(max(0.0, min(1.0, alpha)))
    for idx, (nx, ny) in enumerate(pts):
        cx, cy = nx * W, ny * H
        rc = QRectF(cx - base_r, cy - base_r, base_r * 2.0, base_r * 2.0)

        # 1. Expanding radar ripple wave rings (strong impact wave on entrance + continuous gentle pulse wave)
        if age < 0.65:
            ru = max(0.0, age / 0.65)
            re = 1.0 - (1.0 - ru) ** 2
            rip_r = base_r * (1.0 + 1.05 * re)
            rip_c = QColor(col)
            rip_c.setAlphaF((1.0 - ru) * 0.85)
            p.setPen(QPen(rip_c, max(2.0, (7.5 - 3.5 * ru) * scale)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), rip_r, rip_r)
        if age >= 0.35:
            wave_age = (age - 0.35) % 1.35
            if wave_age < 0.90:
                wu = wave_age / 0.90
                we = 1.0 - (1.0 - wu) ** 2
                wr = base_r * (1.04 + 0.72 * we)
                wc = QColor(col)
                wc.setAlphaF(((1.0 - wu) ** 1.35) * 0.68)
                p.setPen(QPen(wc, max(1.6, (5.4 - 2.4 * wu) * scale)))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), wr, wr)

        # 2. Slowly rotating dashed reticle halo outside the solid ring + cardinal ticks
        ret_r = base_r * 1.24
        ret_alpha = min(1.0, max(0.0, (age - 0.08) / 0.25))
        if ret_alpha > 0.02:
            p.save()
            p.translate(cx, cy)
            p.rotate(reticle_rot + idx * 18.0)
            # Subtle dark shadow under dashed reticle for readability over bright scenes
            dash_sh = QPen(QColor(0, 0, 0, int(130 * ret_alpha)), max(1.8, 4.6 * scale))
            dash_sh.setStyle(Qt.PenStyle.CustomDashLine)
            dash_sh.setDashPattern([4.0, 3.2])
            dash_sh.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(dash_sh)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(0.0, 0.0), ret_r, ret_r)

            ret_c = QColor(col)
            ret_c.setAlpha(int(205 * ret_alpha))
            dash_pen = QPen(ret_c, max(1.2, 2.6 * scale))
            dash_pen.setStyle(Qt.PenStyle.CustomDashLine)
            dash_pen.setDashPattern([4.0, 3.2])
            dash_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(dash_pen)
            p.drawEllipse(QPointF(0.0, 0.0), ret_r, ret_r)

            # 4 crisp cardinal tick marks outside reticle
            tick_pen = QPen(QColor(255, 255, 255, int(195 * ret_alpha)), max(1.2, 2.4 * scale))
            tick_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(tick_pen)
            t0, t1 = ret_r + 3.0 * scale, ret_r + 10.0 * scale
            p.drawLine(QPointF(0.0, -t0), QPointF(0.0, -t1))
            p.drawLine(QPointF(0.0, t0), QPointF(0.0, t1))
            p.drawLine(QPointF(-t0, 0.0), QPointF(-t1, 0.0))
            p.drawLine(QPointF(t0, 0.0), QPointF(t1, 0.0))
            p.restore()

        # 3. Main solid glowing ring (neon bloom + dark contrast outline + bright core + specular highlight)
        glow = QColor(col)
        glow.setAlpha(105)
        p.setPen(QPen(glow, max(3.5, 16.5 * scale)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(rc, 90 * 16, int(-360 * sweep * 16))

        p.setPen(QPen(QColor(0, 0, 0, 195), max(2.5, 10.5 * scale)))
        p.drawArc(rc, 90 * 16, int(-360 * sweep * 16))

        pen = QPen(col, max(2.0, 6.5 * scale))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(rc, 90 * 16, int(-360 * sweep * 16))

        # 4. Four crisp twinkling 4-point sparkle stars around the ring perimeter
        star_vis = min(1.0, max(0.0, (age - 0.10) / 0.22))
        if star_vis > 0.02:
            for s_idx, (ang_deg, r_mul) in enumerate(zip(sparkle_angles, sparkle_radii)):
                rad_ang = math.radians(ang_deg + idx * 15.0)
                sx = cx + math.cos(rad_ang) * base_r * r_mul
                sy = cy + math.sin(rad_ang) * base_r * r_mul
                tw = 0.5 + 0.5 * math.sin(age * 6.4 + s_idx * 1.65 + idx * 0.9)
                sr = (9.0 + 9.0 * tw) * scale * star_vis
                s_rot = math.sin(age * 2.4 + s_idx * 1.3) * 16.0
                _draw_sparkle_star(p, sx, sy, sr, s_rot, col, star_vis * (0.45 + 0.55 * tw))

        # 5. Numbered badge pill on top-right of primary ring
        if lbl and idx == 0:
            br = 21.5 * scale
            bx = min(W - br - 8 * scale, cx + base_r * 0.72)
            by = max(br + 8 * scale, cy - base_r * 0.72)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 135))
            p.drawEllipse(QPointF(bx, by + 3.5 * scale), br, br)
            p.setPen(QPen(QColor("#0B0E17"), max(1.5, 3.5 * scale)))
            p.setBrush(col)
            p.drawEllipse(QPointF(bx, by), br, br)
            f = QFont("Arial Black")
            f.setPixelSize(max(10, int(22 * scale)))
            f.setBold(True)
            p.setFont(f)
            lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
            p.setPen(QColor("#0B0E17") if lum > 160 else QColor("#FFFFFF"))
            p.drawText(QRectF(bx - br, by - br, br * 2.0, br * 2.0), Qt.AlignmentFlag.AlignCenter, lbl)
    p.restore()


_WANTED_CACHE: dict[str, QImage] = {}


def _ov_wanted_card(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    """Floating glass corner portrait card with spring entrance/exit, pulsing neon rim, glossy sheen & FIND ME! ribbon."""
    img_path = str(pr.get("image") or "")
    if not img_path:
        return
    qimg = _WANTED_CACHE.get(img_path)
    if qimg is None:
        loaded = QImage(img_path)
        if loaded.isNull():
            return
        if len(_WANTED_CACHE) > 24:
            _WANTED_CACHE.clear()
        _WANTED_CACHE[img_path] = loaded
        qimg = loaded

    local_t = max(0.0, float(age))
    rem_t = _clip_rem_t(u, local_t)
    col = QColor(pr.get("color", "#22D3EE"))
    scale = W / M.CANVAS_W
    cw = float(pr.get("w", 0.235)) * W
    ch = cw * 1.18
    cx = float(pr.get("x", 0.165)) * W
    cy = float(pr.get("y", 0.785)) * H

    # Crisp spring entrance (0 -> 0.35s) + smooth spring shrink-out in final 0.22s
    if local_t < 0.35:
        k = max(0.0, min(1.0, local_t / 0.35))
        c1, c3 = 1.9, 2.9
        s_in = max(0.0, 1.0 + c3 * ((k - 1.0) ** 3) + c1 * ((k - 1.0) ** 2))
    else:
        s_in = 1.0
    if rem_t < 0.22:
        ek = max(0.0, min(1.0, 1.0 - rem_t / 0.22))
        c1, c3 = 1.7, 2.7
        s_out = max(0.0, 1.0 - (c3 * (ek ** 3) - c1 * (ek ** 2)))
    else:
        s_out = 1.0
    pop_s = s_in * s_out
    if pop_s <= 0.01:
        return

    alpha = min(1.0, local_t / 0.14, rem_t / 0.16 if rem_t < 0.16 else 1.0)
    # Gentle organic floating bob (math.sin(local_t * 3.2) * 4.5 px)
    card_bob = math.sin(local_t * 3.2) * 4.5 * scale
    char_bob = math.sin(local_t * 3.2 - 0.55) * 2.0 * scale
    neon_pulse = 0.55 + 0.45 * math.sin(local_t * 4.6)

    p.save()
    p.setOpacity(max(0.0, min(1.0, alpha)))
    p.translate(cx, cy + card_bob)
    p.scale(pop_s, pop_s)
    r = QRectF(-cw / 2.0, -ch / 2.0, cw, ch)
    rad = 22.0 * scale

    # Drop shadow beneath card
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 145))
    p.drawRoundedRect(r.translated(0.0, 9.0 * scale), rad, rad)

    # Pulsing neon outer glow rim (dual-layer bloom)
    p.setBrush(Qt.BrushStyle.NoBrush)
    outer_glow = QColor(col)
    outer_glow.setAlpha(int(40 + 48 * neon_pulse))
    p.setPen(QPen(outer_glow, max(3.0, 15.0 * scale)))
    p.drawRoundedRect(r, rad, rad)

    mid_glow = QColor(col)
    mid_glow.setAlpha(int(85 + 75 * neon_pulse))
    p.setPen(QPen(mid_glow, max(2.2, 8.2 * scale)))
    p.drawRoundedRect(r, rad, rad)

    # Dark obsidian frosted-glass card body
    body_g = QLinearGradient(r.topLeft(), r.bottomRight())
    body_g.setColorAt(0.0, QColor(20, 27, 46, 238))
    body_g.setColorAt(0.55, QColor(11, 15, 26, 240))
    body_g.setColorAt(1.0, QColor(7, 10, 19, 244))
    p.setBrush(body_g)
    p.setPen(QPen(col, max(1.8, 4.2 * scale)))
    p.drawRoundedRect(r, rad, rad)

    # Subtle inner glass top-edge rim highlight
    inner_r = r.adjusted(2.5 * scale, 2.5 * scale, -2.5 * scale, -2.5 * scale)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 36), max(1.0, 1.8 * scale)))
    p.drawRoundedRect(inner_r, max(4.0, rad - 2.5 * scale), max(4.0, rad - 2.5 * scale))

    # Crisp mascot portrait centered inside the lower body
    hdr_h = 38.0 * scale
    hdr_top = r.top() - hdr_h * 0.30
    hdr_bottom = hdr_top + hdr_h
    area = QRectF(r.left() + 14.0 * scale, hdr_bottom + 8.0 * scale,
                  r.width() - 28.0 * scale, r.bottom() - hdr_bottom - 18.0 * scale)
    iw, ih = max(1, qimg.width()), max(1, qimg.height())
    fit = min(area.width() / iw, area.height() / ih)
    dw, dh = iw * fit, ih * fit
    dst = QRectF(area.center().x() - dw / 2.0, area.center().y() - dh / 2.0 + char_bob, dw, dh)
    p.drawImage(dst, qimg)

    # Subtle glossy diagonal sheen sweep across the card in first 1.1s and every 4.0s
    sheen_t = local_t % 4.0
    if sheen_t <= 1.1:
        su = sheen_t / 1.1
        se = su * su * (3.0 - 2.0 * su)
        s_env = math.sin(math.pi * su)
        card_clip = QPainterPath()
        card_clip.addRoundedRect(r, rad, rad)
        p.save()
        p.setClipPath(card_clip)
        sweep_x = r.left() - cw * 0.7 + (cw * 2.4) * se
        band_w = cw * 0.44
        p.translate(sweep_x, r.center().y())
        p.rotate(26.0)
        sg = QLinearGradient(QPointF(-band_w * 0.5, 0.0), QPointF(band_w * 0.5, 0.0))
        sg.setColorAt(0.0, QColor(255, 255, 255, 0))
        sg.setColorAt(0.42, QColor(255, 255, 255, int(78 * s_env)))
        sg.setColorAt(0.55, QColor(255, 255, 255, int(95 * s_env)))
        sg.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(sg)
        p.drawRect(QRectF(-band_w * 0.5, -ch * 1.1, band_w, ch * 2.2))
        p.restore()

    # Crisp overlapping top "FIND ME!" pill ribbon badge with drop shadow
    hdr_w = cw * 0.86
    hdr = QRectF(-hdr_w / 2.0, hdr_top, hdr_w, hdr_h)
    pill_rad = hdr_h * 0.5
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 155))
    p.drawRoundedRect(hdr.translated(0.0, 5.0 * scale), pill_rad, pill_rad)

    pill_g = QLinearGradient(hdr.topLeft(), hdr.bottomLeft())
    pill_g.setColorAt(0.0, col.lighter(118))
    pill_g.setColorAt(1.0, col.darker(108))
    p.setBrush(pill_g)
    p.setPen(QPen(QColor(255, 255, 255, 165), max(1.0, 2.0 * scale)))
    p.drawRoundedRect(hdr, pill_rad, pill_rad)

    f = QFont("Arial Black")
    f.setPixelSize(max(10, int(22 * scale)))
    f.setBold(True)
    p.setFont(f)
    lbl_text = str(pr.get("label") or "FIND ME!")
    lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
    if lum <= 150:
        p.setPen(QColor(0, 0, 0, 150))
        p.drawText(hdr.translated(0.0, 1.6 * scale), Qt.AlignmentFlag.AlignCenter, lbl_text)
        p.setPen(QColor("#FFFFFF"))
    else:
        p.setPen(QColor("#0B0E17"))
    p.drawText(hdr, Qt.AlignmentFlag.AlignCenter, lbl_text)
    p.restore()


def _ov_magnifying_glass(p: QPainter, pr: dict, u: float, age: float, t: float, W: float, H: float) -> None:
    """Translucent broadcast magnifying glass with live 1.45x canvas lens zoom, specular glass arc & metallic handle."""
    local_t = max(0.0, float(age))
    rem_t = _clip_rem_t(u, local_t)
    scale = W / M.CANVAS_W
    col = QColor(pr.get("color", "#22D3EE"))
    sweep = bool(pr.get("sweep", True))

    # Smooth fade-in/fade-out and spring scale entrance/exit
    alpha = min(1.0, local_t / 0.26, rem_t / 0.26 if rem_t < 0.26 else 1.0)
    if local_t < 0.32:
        k = max(0.0, min(1.0, local_t / 0.32))
        c1, c3 = 1.6, 2.6
        s_in = max(0.0, 1.0 + c3 * ((k - 1.0) ** 3) + c1 * ((k - 1.0) ** 2))
    else:
        s_in = 1.0
    if rem_t < 0.22:
        ek = max(0.0, min(1.0, 1.0 - rem_t / 0.22))
        s_out = max(0.0, 1.0 - ek * ek)
    else:
        s_out = 1.0
    pop_s = s_in * s_out
    if alpha <= 0.01 or pop_s <= 0.05:
        return

    rad = max(24.0 * scale, float(pr.get("size", 0.13)) * W * 0.78) * pop_s
    bezel_w = max(3.5, 11.5 * scale) * pop_s
    glass_r = max(8.0, rad - bezel_w * 0.42)

    if sweep:
        # Playful figure-8 search arc safely inside the middle of the frame (avoids top hook & bottom corners)
        phase = local_t * 1.28 + 0.25 * math.sin(local_t * 0.9) + 0.35
        cx = (0.50 + 0.26 * math.sin(phase)) * W
        cy = (0.44 + 0.125 * math.sin(2.0 * phase + 0.35)) * H
        handle_deg = 44.0 + math.sin(phase) * 9.0
    else:
        tx = float(pr.get("x", 0.5)) * W
        ty = float(pr.get("y", 0.5)) * H
        settle = 1.0 - (1.0 - min(1.0, local_t / 0.32)) ** 3
        cx = tx + (1.0 - settle) * 34.0 * scale
        cy = ty + (1.0 - settle) * 34.0 * scale + math.sin(local_t * 3.0) * 2.2 * scale
        handle_deg = 45.0 + math.sin(local_t * 2.2) * 2.5

    handle_rad = math.radians(handle_deg)
    hx0 = cx + math.cos(handle_rad) * (rad + bezel_w * 0.35)
    hy0 = cy + math.sin(handle_rad) * (rad + bezel_w * 0.35)
    handle_len = rad * 1.08
    hx1 = hx0 + math.cos(handle_rad) * handle_len
    hy1 = hy0 + math.sin(handle_rad) * handle_len
    handle_w = max(6.0, 21.0 * scale) * pop_s

    p.save()
    p.setOpacity(max(0.0, min(1.0, alpha)))

    # 1. Soft 3D ambient drop shadow under lens rim and handle
    sh_dx, sh_dy = 6.0 * scale, 11.0 * scale
    sh_pen = QPen(QColor(0, 0, 0, 105), handle_w * 1.06)
    sh_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(sh_pen)
    p.drawLine(QPointF(hx0 + sh_dx, hy0 + sh_dy), QPointF(hx1 + sh_dx, hy1 + sh_dy))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 100), bezel_w * 1.25))
    p.drawEllipse(QPointF(cx + sh_dx, cy + sh_dy), rad, rad)

    # 2. Live 1.45x magnification of underlying canvas inside the circular lens clip
    lens_clip = QPainterPath()
    lens_clip.addEllipse(QPointF(cx, cy), glass_r, glass_r)
    p.save()
    p.setClipPath(lens_clip)
    zoom = 1.45
    try:
        dev = p.device()
        if isinstance(dev, QImage) and not dev.isNull() and dev.width() > 0 and dev.height() > 0:
            half_src = glass_r / zoom
            ix0 = max(0, int(math.floor(cx - half_src)))
            iy0 = max(0, int(math.floor(cy - half_src)))
            ix1 = min(dev.width(), int(math.ceil(cx + half_src)))
            iy1 = min(dev.height(), int(math.ceil(cy + half_src)))
            if ix1 > ix0 and iy1 > iy0:
                patch = dev.copy(ix0, iy0, ix1 - ix0, iy1 - iy0)
                dst_patch = QRectF(
                    cx + (ix0 - cx) * zoom,
                    cy + (iy0 - cy) * zoom,
                    (ix1 - ix0) * zoom,
                    (iy1 - iy0) * zoom,
                )
                p.drawImage(dst_patch, patch)
    except Exception:
        pass

    # Subtle optical brightening & convex rim refraction inside the glass
    glass_g = QRadialGradient(QPointF(cx - glass_r * 0.18, cy - glass_r * 0.18), glass_r * 1.12)
    glass_g.setColorAt(0.0, QColor(255, 255, 255, 28))
    glass_g.setColorAt(0.68, QColor(col.red(), col.green(), col.blue(), 18))
    glass_g.setColorAt(0.92, QColor(col.red(), col.green(), col.blue(), 58))
    glass_g.setColorAt(1.0, QColor(255, 255, 255, 85))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(glass_g)
    p.drawEllipse(QPointF(cx, cy), glass_r, glass_r)

    # Specular curved glass highlight arc (upper-left optical reflection) + crisp glint dot
    hl_r = glass_r * 0.78
    hl_rect = QRectF(cx - hl_r, cy - hl_r, hl_r * 2.0, hl_r * 2.0)
    hl_pen = QPen(QColor(255, 255, 255, 160), max(2.0, 6.5 * scale) * pop_s)
    hl_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(hl_pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(hl_rect, 114 * 16, 48 * 16)

    glint_ang = math.radians(-168.0)
    gx = cx + math.cos(glint_ang) * hl_r
    gy = cy + math.sin(glint_ang) * hl_r
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255, 175))
    p.drawEllipse(QPointF(gx, gy), max(1.8, 3.8 * scale) * pop_s, max(1.8, 3.8 * scale) * pop_s)
    p.restore()

    # 3. Angled 3D metallic handle + connector ferrule
    p.save()
    p.translate(hx0, hy0)
    p.rotate(handle_deg)
    # Metallic connector collar joining bezel to handle
    ferrule_rect = QRectF(-4.0 * scale * pop_s, -handle_w * 0.42, 16.0 * scale * pop_s, handle_w * 0.84)
    ferrule_g = QLinearGradient(ferrule_rect.topLeft(), ferrule_rect.bottomLeft())
    ferrule_g.setColorAt(0.0, QColor("#E2E8F0"))
    ferrule_g.setColorAt(0.5, QColor("#94A3B8"))
    ferrule_g.setColorAt(1.0, QColor("#334155"))
    p.setPen(QPen(QColor("#0B0F1A"), max(1.0, 2.0 * scale)))
    p.setBrush(ferrule_g)
    p.drawRoundedRect(ferrule_rect, 3.5 * scale * pop_s, 3.5 * scale * pop_s)

    # Main cylindrical grip body
    grip_rect = QRectF(8.0 * scale * pop_s, -handle_w * 0.5, handle_len - 8.0 * scale * pop_s, handle_w)
    grip_g = QLinearGradient(grip_rect.topLeft(), grip_rect.bottomLeft())
    grip_g.setColorAt(0.0, QColor("#475569"))
    grip_g.setColorAt(0.28, QColor("#1E293B"))
    grip_g.setColorAt(0.68, QColor("#0B0F1A"))
    grip_g.setColorAt(1.0, QColor("#1E293B"))
    p.setBrush(grip_g)
    p.setPen(QPen(QColor(0, 0, 0, 210), max(1.2, 2.6 * scale)))
    p.drawRoundedRect(grip_rect, handle_w * 0.48, handle_w * 0.48)

    # Crisp specular highlight stripe along the handle + accent trim band
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255, 72))
    p.drawRoundedRect(
        QRectF(grip_rect.left() + 8.0 * scale * pop_s, grip_rect.top() + handle_w * 0.16,
               max(4.0, grip_rect.width() - 18.0 * scale * pop_s), handle_w * 0.16),
        handle_w * 0.08, handle_w * 0.08,
    )
    p.setBrush(col)
    p.drawRoundedRect(
        QRectF(grip_rect.left() + 8.0 * scale * pop_s, grip_rect.top() + 1.5 * scale,
               max(2.5, 6.0 * scale * pop_s), grip_rect.height() - 3.0 * scale),
        2.0 * scale, 2.0 * scale,
    )
    p.restore()

    # 4. Outer neon glow + 3D brushed metallic bezel ring + crisp accent trim
    glow_c = QColor(col)
    glow_c.setAlpha(82)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(glow_c, bezel_w * 1.95))
    p.drawEllipse(QPointF(cx, cy), rad, rad)

    # Dark outer edge contrast stroke
    p.setPen(QPen(QColor("#0B0F1A"), bezel_w * 1.24))
    p.drawEllipse(QPointF(cx, cy), rad, rad)

    # Brushed metallic bezel gradient
    bez_g = QLinearGradient(QPointF(cx - rad, cy - rad), QPointF(cx + rad, cy + rad))
    bez_g.setColorAt(0.0, QColor("#F8FAFC"))
    bez_g.setColorAt(0.32, col.lighter(125))
    bez_g.setColorAt(0.68, QColor("#334155"))
    bez_g.setColorAt(1.0, col)
    p.setPen(QPen(bez_g, bezel_w * 0.92))
    p.drawEllipse(QPointF(cx, cy), rad, rad)

    # Crisp inner bright accent rim
    inner_rim = QColor(col)
    inner_rim.setAlpha(235)
    p.setPen(QPen(inner_rim, max(1.2, 2.6 * scale) * pop_s))
    p.drawEllipse(QPointF(cx, cy), glass_r, glass_r)
    p.restore()


_OVERLAYS = {"light_leak": _ov_light_leak, "spotlight": _ov_spotlight, "tint": _ov_tint, "speed_lines": _ov_speed_lines,
             "confetti": _ov_confetti, "split_frame": _ov_split_frame, "countdown_badge": _ov_countdown_badge,
             "callout_ring": _ov_callout_ring, "wanted_card": _ov_wanted_card,
             "magnifying_glass": _ov_magnifying_glass}


class Compositor:
    def __init__(self, project: dict[str, Any]):
        self.project = project

    # ------------------------------------------------------------ geometry
    def media_size(self, clip: dict[str, Any]) -> tuple[float, float]:
        media = self.project["media"].get(clip.get("media", ""), {})
        fw, fh = float(media.get("width") or 1920), float(media.get("height") or 1080)
        l, t, r, b = (clip.get("crop") or [0, 0, 0, 0])[:4]
        return max(2.0, fw * (1 - l - r)), max(2.0, fh * (1 - t - b))

    def geometry(self, clip: dict[str, Any], t: float, W: float, H: float) -> tuple[QRectF, float, float, float, float]:
        """(region rect, centre x, centre y, width, height) of a video/image clip on a WxH canvas."""
        reg = clip.get("region")
        R = QRectF(reg[0] * W, reg[1] * H, reg[2] * W, reg[3] * H) if reg else QRectF(0, 0, W, H)
        fw, fh = self.media_size(clip)
        s0 = max(R.width() / fw, R.height() / fh) if clip.get("fit", "fill") == "fill" else min(R.width() / fw, R.height() / fh)
        tr = t - clip["start"]
        s = s0 * M.kf_value(clip, "scale", tr, 1.0)
        return (R, R.x() + M.kf_value(clip, "x", tr, 0.5) * R.width(), R.y() + M.kf_value(clip, "y", tr, 0.5) * R.height(),
                fw * s, fh * s)

    # ------------------------------------------------------------ camera fx
    @staticmethod
    def _camera(fx_clips: list[dict[str, Any]], t: float, W: float, H: float) -> tuple[float, float, float, float, float]:
        """(scale, dx, dy, focus x, focus y) from punch / slow_zoom / shake effects."""
        scale, dx, dy, fx_, fy = 1.0, 0.0, 0.0, 0.5, 0.42
        for c in fx_clips:
            u = (t - c["start"]) / max(c["dur"], 1e-6)
            pr = c.get("params") or {}
            if c["effect"] == "punch":
                attack, release = min(0.14, c["dur"] * 0.3), min(0.22, c["dur"] * 0.3)
                tt = t - c["start"]
                env = 1.0
                if tt < attack:
                    env = 1 - (1 - tt / attack) ** 3
                elif c["dur"] - tt < release:
                    env = max(0.0, (c["dur"] - tt) / release) ** 2
                scale *= 1 + (float(pr.get("amount", 1.18)) - 1) * env
                fx_, fy = float(pr.get("x", 0.5)), float(pr.get("y", 0.42))
            elif c["effect"] == "slow_zoom":
                scale *= 1 + (float(pr.get("amount", 1.12)) - 1) * (u * u * (3 - 2 * u))
                fx_, fy = float(pr.get("x", 0.5)), float(pr.get("y", 0.42))
            elif c["effect"] == "pull_out":
                scale *= 1 + (float(pr.get("amount", 1.3)) - 1) * (1 - u) ** 2
                fx_, fy = float(pr.get("x", 0.5)), float(pr.get("y", 0.42))
            elif c["effect"] == "shake":
                a = float(pr.get("amount", 50)) / 100.0 * 0.03 * W * (1 - u) ** 1.2
                dx += math.sin(t * 97.0 + 1.3) * a + math.sin(t * 53.0) * a * 0.5
                dy += math.cos(t * 83.0 + 0.4) * a
                scale *= 1.05
        return scale, dx, dy, fx_, fy

    # ------------------------------------------------------------ video layers
    def _draw_video(self, p: QPainter, clip: dict[str, Any], t: float, W: float, H: float, source: FrameSource,
                    cam: tuple[float, float, float, float, float] = (1.0, 0.0, 0.0, 0.5, 0.5), alpha_mul: float = 1.0,
                    offset: tuple[float, float] = (0.0, 0.0), scale_mul: float = 1.0,
                    extra: dict[str, Any] | None = None, rot_add: float = 0.0) -> None:
        """Place one picture clip. The whole placement (fit, position, scale, rotation, camera move, slide) is
        one affine warp in OpenCV, straight to the pixels that end up visible."""
        held = extra.get("freeze_at") if extra else None            # a freeze effect: keep showing that instant
        frame = source.frame(clip["media"], M.source_time(clip, max(clip["start"], held) if held is not None else t))
        if frame is None:
            return
        tr = t - clip["start"]
        opacity = M.kf_value(clip, "opacity", tr, 1.0) * alpha_mul
        fi, fo = float(clip.get("fade_in") or 0), float(clip.get("fade_out") or 0)
        if fi > 0 and tr < fi:
            opacity *= max(0.0, tr / fi)
        if fo > 0 and clip["dur"] - tr < fo:
            opacity *= max(0.0, (clip["dur"] - tr) / fo)
        if opacity <= 0.003:
            return
        fh0, fw0 = frame.shape[:2]
        l, tp, r, b = (clip.get("crop") or [0, 0, 0, 0])[:4]
        l = max(0.0, min(0.95, float(l or 0)))
        tp = max(0.0, min(0.95, float(tp or 0)))
        r = max(0.0, min(0.95 - l, float(r or 0)))
        b = max(0.0, min(0.95 - tp, float(b or 0)))
        if l or tp or r or b:
            x0 = min(fw0 - 2, max(0, int(fw0 * l)))
            x1 = min(fw0, max(x0 + 2, int(fw0 * (1 - r))))
            y0 = min(fh0 - 2, max(0, int(fh0 * tp)))
            y1 = min(fh0, max(y0 + 2, int(fh0 * (1 - b))))
            frame = frame[y0:y1, x0:x1]
        if clip.get("flip"):
            frame = frame[:, ::-1]
        R, cx, cy, w, h = self.geometry(clip, t, W, H)
        cs, cdx, cdy, cfx, cfy = cam
        if cs != 1.0 or cdx or cdy:
            px, py = cfx * W, cfy * H
            cx, cy = px + (cx - px) * cs + cdx, py + (cy - py) * cs + cdy
            R = QRectF(px + (R.left() - px) * cs + cdx, py + (R.top() - py) * cs + cdy, R.width() * cs, R.height() * cs)
            w, h = w * cs, h * cs
        if offset[0] or offset[1]:
            cx, cy = cx + offset[0] * cs, cy + offset[1] * cs
            R = R.translated(offset[0] * cs, offset[1] * cs)   # a sliding shot keeps its own window
        w, h = w * scale_mul, h * scale_mul
        rot = M.kf_value(clip, "rotation", tr, 0.0) + rot_add
        canvas = QRectF(0, 0, W, H)
        window = R.intersected(canvas) if (clip.get("region") or clip.get("fit") == "fit" or offset[0] or offset[1]) else canvas
        if window.isEmpty():
            return
        frame = np.ascontiguousarray(frame)
        fh, fw = frame.shape[:2]
        if fw < 1 or fh < 1:
            return
        sx, sy = w / fw, h / fh
        while min(sx, sy) < 0.5 and min(fw, fh) > 64:          # big shrink: halve first so it doesn't shimmer
            frame = cv2.resize(frame, (fw // 2, fh // 2), interpolation=cv2.INTER_AREA)
            fh, fw = frame.shape[:2]
            sx, sy = w / fw, h / fh
        grade, lut = clip.get("grade"), clip.get("lut") or ""
        if extra and extra.get("grade"):
            grade = FX.merge_grade(grade, extra["grade"])
        p.save()
        if clip.get("fit") == "fit" and frame.shape[2] == 3:
            bg = clip.get("bg", "blur")
            p.save()
            p.setOpacity(opacity)
            p.setClipRect(window)
            if bg == "blur":
                sw, sh = max(8, int(R.width() / 8)), max(8, int(R.height() / 8))
                k = max(sw / fw, sh / fh)
                small = cv2.resize(frame, (max(sw, int(fw * k) + 1), max(sh, int(fh * k) + 1)), interpolation=cv2.INTER_AREA)
                ox, oy = (small.shape[1] - sw) // 2, (small.shape[0] - sh) // 2
                small = cv2.GaussianBlur(small[oy:oy + sh, ox:ox + sw], (0, 0), 5)
                if grade or lut:
                    small = FX.apply_grade(small, grade, lut)
                small = cv2.resize((small * 0.55).astype(np.uint8), (max(2, int(R.width() + 1)), max(2, int(R.height() + 1))),
                                   interpolation=cv2.INTER_LINEAR)
                p.drawImage(QPointF(R.left(), R.top()), _qimage(small))
            elif bg and bg != "black":
                p.fillRect(R, QColor(bg))
            p.restore()
        # the part of the canvas this clip can touch
        if rot:
            rad = math.radians(rot)
            bw = abs(w * math.cos(rad)) + abs(h * math.sin(rad))
            bh = abs(w * math.sin(rad)) + abs(h * math.cos(rad))
            box = QRectF(cx - bw / 2, cy - bh / 2, bw, bh)
        else:
            box = QRectF(cx - w / 2, cy - h / 2, w, h)
        vis = box.intersected(window)
        vx0, vy0 = int(math.floor(vis.left())), int(math.floor(vis.top()))
        vw, vh = int(math.ceil(vis.right())) - vx0, int(math.ceil(vis.bottom())) - vy0
        if vw < 1 or vh < 1:
            p.restore()
            return
        cr, sr = (math.cos(math.radians(rot)), math.sin(math.radians(rot))) if rot else (1.0, 0.0)
        # source pixel (u, v) -> canvas: centre + Rot * (scale * (u - fw/2, v - fh/2)), then into the vis window
        mat = np.float64([[cr * sx, -sr * sy, cx - vx0 - (cr * sx * fw / 2 - sr * sy * fh / 2)],
                          [sr * sx, cr * sy, cy - vy0 - (sr * sx * fw / 2 + cr * sy * fh / 2)]])
        # Warp RGB with BORDER_REPLICATE so rotated/transparent edges never pick up dark black halos
        alpha = None
        if frame.shape[2] == 4:
            out = cv2.warpAffine(frame[..., :3], mat, (vw, vh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            alpha = cv2.warpAffine(frame[..., 3], mat, (vw, vh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            out = cv2.warpAffine(frame, mat, (vw, vh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if rot:
                alpha = cv2.warpAffine(np.full((fh, fw), 255, np.uint8), mat, (vw, vh), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if grade or lut:
            out = FX.apply_grade(out, grade, lut)
        if clip.get("effects"):
            out, a2 = FX.apply_effects(out, clip["effects"], seed=int(t * 1000))
            if a2 is not None:
                alpha = a2 if alpha is None else np.minimum(alpha, a2)
        if extra and extra.get("hblur"):
            kx = max(1, int(out.shape[1] * extra["hblur"])) | 1
            out = cv2.blur(out, (kx, 1))
        if extra and extra.get("glitch"):
            out = FX.glitch(out, extra["glitch"], int(t * 30))
        if extra and extra.get("blur"):
            out = cv2.GaussianBlur(out, (0, 0), max(0.5, out.shape[1] * extra["blur"]))
        p.setOpacity(opacity)
        mode = _BLEND.get(clip.get("blend", "normal"))
        if mode is not None:
            p.setCompositionMode(mode)
        p.drawImage(QPointF(vx0, vy0), _qimage(out, alpha))
        p.restore()

    def _draw_track(self, p: QPainter, track: dict[str, Any], t: float, W: float, H: float, source: FrameSource,
                    cam: tuple, extra: dict[str, Any] | None) -> None:
        for c in track["clips"]:
            if not (c["start"] <= t < M.clip_end(c)) or c["type"] not in ("video", "image"):
                continue
            trn = c.get("transition")
            td = float(trn.get("dur", 0.4)) if trn and trn.get("type") not in (None, "cut") else 0.0
            td = min(td, c["dur"])
            if td > 0 and t - c["start"] < td:
                prev = next((o for o in track["clips"] if o is not c and abs(M.clip_end(o) - c["start"]) < 0.05
                             and o["type"] in ("video", "image")), None)
                self._transition(p, prev, c, trn["type"], (t - c["start"]) / td, t, W, H, source, cam, extra)
            else:
                self._draw_video(p, c, t, W, H, source, cam, extra=extra)

    def _transition(self, p: QPainter, a: dict | None, b: dict, kind: str, u: float, t: float, W: float, H: float,
                    source: FrameSource, cam: tuple, extra: dict[str, Any] | None) -> None:
        e = u * u * (3 - 2 * u)
        ex = dict(extra or {})

        def A(**kw: Any) -> None:
            if a is not None:
                # the outgoing shot keeps playing past its out point for the length of the transition
                held = dict(a, dur=a["dur"] + (t - M.clip_end(a)) + 0.05, fade_out=0)
                self._draw_video(p, held, t, W, H, source, cam, **kw)

        def B(**kw: Any) -> None:
            self._draw_video(p, b, t, W, H, source, cam, **kw)

        if kind == "fade":
            A(extra=ex)
            B(alpha_mul=e, extra=ex)
        elif kind in ("dip_black", "dip_white"):
            col = QColor("#000000" if kind == "dip_black" else "#FFFFFF")
            if u < 0.5:
                A(extra=ex)
                col.setAlphaF(min(1.0, u * 2))
            else:
                B(extra=ex)
                col.setAlphaF(min(1.0, (1 - u) * 2))
            p.fillRect(QRectF(0, 0, W, H), col)
        elif kind in ("slide_left", "whip"):
            if kind == "whip":
                ex["hblur"] = 0.18 * (1 - abs(2 * u - 1))
            A(offset=(-e * W, 0), extra=ex)
            B(offset=((1 - e) * W, 0), extra=ex)
        elif kind == "slide_up":
            A(offset=(0, -e * H), extra=ex)
            B(offset=(0, (1 - e) * H), extra=ex)
        elif kind == "zoom_in":
            A(scale_mul=1 + 0.35 * e, extra=ex)
            B(alpha_mul=min(1.0, e * 1.5), scale_mul=0.55 + 0.45 * e, extra=ex)
        elif kind == "blur":
            ex["blur"] = 0.03 * (1 - abs(2 * u - 1)) + 0.001
            A(extra=ex)
            B(alpha_mul=e, extra=ex)
        elif kind == "spin":
            # Keep corners covered while rotating by lifting scale smoothly through the midpoint
            lift = 1.0 + 0.32 * math.sin(math.pi * e)
            A(rot_add=40 * e, scale_mul=lift + 0.25 * e, extra=ex)
            B(rot_add=-40 * (1 - e), scale_mul=lift + 0.25 * (1 - e), alpha_mul=min(1.0, e * 1.8), extra=ex)
        elif kind == "glitch":
            ex["glitch"] = 70 * (1 - abs(2 * u - 1)) + 20
            if u < 0.5:
                A(extra=ex)
            else:
                B(extra=ex)
        else:
            B(extra=ex)

    # ------------------------------------------------------------ the frame
    def render(self, seq: dict[str, Any], t: float, W: int, H: int, source: FrameSource,
               smooth: bool = True, hide: set[str] | None = None) -> QImage:
        img = QImage(W, H, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor(0, 0, 0))
        fx_clips = [c for tr in seq["tracks"] if tr["kind"] == "fx" and not tr.get("hidden")
                    for c in tr["clips"] if c["start"] <= t < M.clip_end(c) or (c["effect"] == "progress_bar")]
        active_fx = [c for c in fx_clips if c["start"] <= t < M.clip_end(c)]
        extra: dict[str, Any] = {}
        for c in active_fx:
            if c["effect"] == "look":
                extra["grade"] = FX.merge_grade(extra.get("grade"), FX.look_grade((c.get("params") or {}).get("look", "none")))
            elif c["effect"] == "bw":
                extra["grade"] = FX.merge_grade(extra.get("grade"), {"saturation": -100, "contrast": 12})
            elif c["effect"] == "whip":
                u = (t - c["start"]) / max(c["dur"], 1e-6)
                extra["hblur"] = float((c.get("params") or {}).get("amount", 60)) / 100.0 * 0.25 * (1 - abs(2 * u - 1))
            elif c["effect"] == "glitch":
                extra["glitch"] = float((c.get("params") or {}).get("amount", 50))
            elif c["effect"] == "freeze":
                extra["freeze_at"] = c["start"]
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
        cam = self._camera(active_fx, t, W, H)
        for track in reversed(seq["tracks"]):
            if track["kind"] == "video" and not track.get("hidden"):
                self._draw_track(p, track, t, W, H, source, cam, extra or None)
        # whole-picture effects work on the finished pixels
        posts = [c for c in active_fx if c["effect"] in FX.POST_FX]
        if posts:
            p.end()
            view = np.frombuffer(img.bits(), np.uint8).reshape(H, img.bytesPerLine())[:, :W * 4].reshape(H, W, 4)
            bgr = np.ascontiguousarray(view[..., :3])
            for c in posts:
                bgr = FX.post(bgr, c["effect"], c.get("params") or {}, (t - c["start"]) / max(c["dur"], 1e-6), t)
            view[..., :3] = bgr
            p = QPainter(img)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
        # overlays
        for c in active_fx:
            pr = c.get("params") or {}
            u = (t - c["start"]) / max(c["dur"], 1e-6)
            if c["effect"] in _OVERLAYS:
                _OVERLAYS[c["effect"]](p, pr, u, t - c["start"], t, W, H)
                continue
            if c["effect"] == "flash":
                col = QColor(pr.get("color", "#FFFFFF"))
                col.setAlphaF(0.92 * (1 - u) ** 2)
                p.fillRect(QRectF(0, 0, W, H), col)
            elif c["effect"] == "dim":
                edge = min(1.0, min(t - c["start"], M.clip_end(c) - t) / 0.2)
                p.fillRect(QRectF(0, 0, W, H), QColor(0, 0, 0, int(255 * float(pr.get("amount", 45)) / 100.0 * edge)))
            elif c["effect"] == "vignette":
                g = QRadialGradient(QPointF(W / 2, H / 2), math.hypot(W, H) / 2)
                g.setColorAt(0.45, QColor(0, 0, 0, 0))
                g.setColorAt(1.0, QColor(0, 0, 0, int(255 * min(1.0, float(pr.get("amount", 50)) / 100.0 * 1.3))))
                p.fillRect(QRectF(0, 0, W, H), g)
            elif c["effect"] == "letterbox":
                edge = min(1.0, min(t - c["start"], M.clip_end(c) - t) / 0.25)
                bar = H * float(pr.get("amount", 12)) / 100.0 * edge
                p.fillRect(QRectF(0, 0, W, bar), QColor(0, 0, 0))
                p.fillRect(QRectF(0, H - bar, W, bar), QColor(0, 0, 0))
        for c in fx_clips:
            if c["effect"] == "progress_bar":
                c_dur = float(c.get("dur") or 0.0)
                if c_dur > 0.05 and not (c["start"] <= t < M.clip_end(c)):
                    continue
                pr = c.get("params") or {}
                total = c_dur if c_dur > 0.05 else max(0.1, M.content_duration(seq))
                prog = (t - c["start"]) / max(0.1, total) if c_dur > 0.05 else t / total
                bh = float(pr.get("height", 10)) * H / M.CANVAS_H
                y = 0 if pr.get("pos", "top") == "top" else H - bh
                p.fillRect(QRectF(0, y, W, bh), QColor(0, 0, 0, 90))
                p.fillRect(QRectF(0, y, W * max(0.0, min(1.0, prog)), bh), QColor(pr.get("color", "#FFE600")))
        # text
        for track in reversed(seq["tracks"]):
            if track["kind"] != "text" or track.get("hidden"):
                continue
            for c in track["clips"]:
                if not (c["start"] <= t < M.clip_end(c)) or (hide and c["id"] in hide):
                    continue
                if c["type"] == "text":
                    TR.draw_text_clip(p, c, t - c["start"], W, H)
                elif c["type"] == "captions":
                    TR.draw_captions(p, c, t - c["start"], W, H)
        p.end()
        return img


def image_bytes(img: QImage) -> bytes:
    """Raw BGRA bytes of a frame (for piping to ffmpeg)."""
    return bytes(img.constBits())
