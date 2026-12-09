"""Spot-the-Difference image engine:
1. Procedural vector-illustrated puzzle scenes (QPainter at 1200x800, 5 rich themes)
2. Automatic realistic photo mutation (recolor, smart inpaint removal, asymmetric flip, seamless clone)
3. Perceptual difference detector for user-provided Image A / Image B pairs
4. Studio backdrop generator + exact normalized coordinate mapping for 1080x1920 vertical Shorts.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPolygonF, QRadialGradient)

PANEL_W, PANEL_H = 1200, 800  # Exact 3:2 ratio matching the 994x662 top/bottom panels on 1080x1920

# Exact normalized [x, y, w, h] layout boxes on a 1080x1920 vertical canvas
# Generous 155px centre divider band between Top & Bottom panels so the radial countdown badge never overlaps either border!
LAYOUT = {
    "top": [0.04, 0.148, 0.92, 0.330],
    "bottom": [0.04, 0.558, 0.92, 0.330],
    "hook_y": 0.072,
    "divider_y": 0.518,
    "countdown_x": 0.865,
    "countdown_y": 0.518,
    "caption_y": 0.930,
}

THEMES: dict[str, dict[str, Any]] = {
    "arcade_midnight": {
        "name": "Arcade Midnight",
        "bg_top": "#0D1224",
        "bg_mid": "#080B14",
        "bg_bot": "#110B22",
        "accent": "#22D3EE",
        "accent2": "#FFE600",
        "ring": "#FF3B5C",
        "reveal_fg": "#FFFFFF",
        "hook_bg": "#FFE600",
        "hook_fg": "#0B0E17",
        "progress": "#22D3EE",
    },
    "neon_cyber": {
        "name": "Neon Cyber",
        "bg_top": "#16072B",
        "bg_mid": "#090612",
        "bg_bot": "#071E26",
        "accent": "#39FF88",
        "accent2": "#FF3DF2",
        "ring": "#FFE600",
        "reveal_fg": "#090612",
        "hook_bg": "#39FF88",
        "hook_fg": "#090612",
        "progress": "#FF3DF2",
    },
    "clean_editorial": {
        "name": "Clean Editorial",
        "bg_top": "#161B26",
        "bg_mid": "#0F131C",
        "bg_bot": "#141822",
        "accent": "#38BDF8",
        "accent2": "#F59E0B",
        "ring": "#F43F5E",
        "reveal_fg": "#FFFFFF",
        "hook_bg": "#F8FAFC",
        "hook_fg": "#0F172A",
        "progress": "#38BDF8",
    },
    "candy_pop": {
        "name": "Candy Pop",
        "bg_top": "#2D1236",
        "bg_mid": "#1B0B24",
        "bg_bot": "#26102F",
        "accent": "#FF5DA2",
        "accent2": "#FFE066",
        "ring": "#34D399",
        "reveal_fg": "#0B0E17",
        "hook_bg": "#FFE066",
        "hook_fg": "#1B0B24",
        "progress": "#FF5DA2",
    },
    "gold_vault": {
        "name": "Gold Vault",
        "bg_top": "#1E1608",
        "bg_mid": "#0E0B05",
        "bg_bot": "#191206",
        "accent": "#FBBF24",
        "accent2": "#FEF08A",
        "ring": "#FB7185",
        "reveal_fg": "#FFFFFF",
        "hook_bg": "#FBBF24",
        "hook_fg": "#0E0B05",
        "progress": "#FDE047",
    },
}

SCENES: list[tuple[str, str]] = [
    ("neon_city", "Neon Twilight City"),
    ("cozy_desk", "Creator Studio Desk"),
    ("cosmic_space", "Deep Space Orbit"),
    ("cafe_front", "Corner Street Café"),
    ("icon_vault", "Arcade Icon Vault"),
]

DIFFICULTIES: dict[str, dict[str, Any]] = {
    "easy": {"label": "Easy", "countdown": 7, "radius_scale": 1.15, "min_delta": 26.0, "patch_range": (0.085, 0.135)},
    "medium": {"label": "Medium", "countdown": 8, "radius_scale": 1.0, "min_delta": 20.0, "patch_range": (0.062, 0.105)},
    "hard": {"label": "Hard", "countdown": 9, "radius_scale": 0.88, "min_delta": 15.0, "patch_range": (0.045, 0.080)},
    "impossible": {"label": "Impossible (1%)", "countdown": 10, "radius_scale": 0.78, "min_delta": 12.0, "patch_range": (0.036, 0.062)},
}


# ---------------------------------------------------------------- coordinates & studio backdrop
def panel_to_canvas(u: float, v: float, panel: str = "bottom") -> tuple[float, float]:
    """Map normalized (u, v) inside a 3:2 puzzle image to exact normalized canvas (x, y)."""
    rx, ry, rw, rh = LAYOUT[panel]
    return round(rx + u * rw, 4), round(ry + v * rh, 4)


def render_backdrop(out_path: Path, theme_id: str = "arcade_midnight", w: int = 1080, h: int = 1920) -> Path:
    """Render a crisp 1080x1920 dark studio backdrop with subtle glow orbs and micro-grid."""
    th = THEMES.get(theme_id, THEMES["arcade_midnight"])
    img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    g = QLinearGradient(0, 0, w * 0.4, h)
    g.setColorAt(0.0, QColor(th["bg_top"]))
    g.setColorAt(0.5, QColor(th["bg_mid"]))
    g.setColorAt(1.0, QColor(th["bg_bot"]))
    p.fillRect(0, 0, w, h, g)

    # Subtle ambient glow orbs behind the two panels
    for cx, cy, col_hex, rad in (
        (w * 0.18, h * 0.25, th["accent"], w * 0.55),
        (w * 0.84, h * 0.72, th["accent2"], w * 0.52),
    ):
        rg = QRadialGradient(QPointF(cx, cy), rad)
        c = QColor(col_hex)
        c.setAlpha(28)
        rg.setColorAt(0.0, c)
        rg.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, w, h, rg)

    # Subtle micro-dot studio pattern
    dot_c = QColor(255, 255, 255, 11)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(dot_c)
    step = 48
    for y in range(24, h, step):
        for x in range(24, w, step):
            p.drawEllipse(QPointF(x, y), 1.6, 1.6)

    p.end()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), "PNG")
    return out_path


# ---------------------------------------------------------------- image helpers
def _read_bgr(path: str | Path) -> np.ndarray:
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Couldn't read image: {path}")
    return raw


def _write_png(path: Path, bgr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError(f"Couldn't encode PNG: {path}")
    buf.tofile(str(path))
    return path


def crop_to_panel(bgr: np.ndarray, target_w: int = PANEL_W, target_h: int = PANEL_H) -> np.ndarray:
    """Center-crop and resize any BGR image cleanly to exact 3:2 panel dimensions."""
    h, w = bgr.shape[:2]
    want = target_w / float(target_h)
    cur = w / float(max(1, h))
    if cur > want:
        nw = max(2, int(round(h * want)))
        x0 = (w - nw) // 2
        bgr = bgr[:, x0:x0 + nw]
    elif cur < want:
        nh = max(2, int(round(w / want)))
        y0 = (h - nh) // 2
        bgr = bgr[y0:y0 + nh, :]
    interp = cv2.INTER_AREA if bgr.shape[1] > target_w else cv2.INTER_CUBIC
    return cv2.resize(bgr, (target_w, target_h), interpolation=interp)


def _save_qimage(img: QImage, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path), "PNG")
    return path


def _qimage_to_bgr(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = conv.width(), conv.height()
    arr = np.frombuffer(conv.constBits(), dtype=np.uint8).reshape(h, conv.bytesPerLine())[:, :w * 4].reshape(h, w, 4)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


def _lab_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.sqrt(np.sum((la - lb) ** 2, axis=2))


# ---------------------------------------------------------------- Mode 1: Procedural Vector Scenes
def _draw_neon_city(p: QPainter, W: int, H: int, seed: int, mods: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    slots: list[dict[str, Any]] = []

    # Twilight gradient sky
    sky = QLinearGradient(0, 0, 0, H * 0.78)
    sky.setColorAt(0.0, QColor("#0E1538"))
    sky.setColorAt(0.55, QColor("#291C59"))
    sky.setColorAt(1.0, QColor("#6E286B"))
    p.fillRect(0, 0, W, H, sky)

    # Stars
    p.setPen(Qt.PenStyle.NoPen)
    for i in range(42):
        sx, sy = rng.uniform(30, W - 30), rng.uniform(22, H * 0.36)
        sr = rng.uniform(1.4, 3.2)
        p.setBrush(QColor(255, 255, 255, rng.randint(120, 230)))
        p.drawEllipse(QPointF(sx, sy), sr, sr)

    # Moon (Slot 1: crescent vs full or color shift)
    mx, my, mr = W * 0.80, H * 0.17, 54.0
    slots.append({"id": "moon", "u": mx / W, "v": my / H, "radius": 0.08,
                  "desc": "The glowing moon shape changed", "kind": "shape"})
    glow = QRadialGradient(QPointF(mx, my), mr * 2.2)
    glow.setColorAt(0.0, QColor(255, 238, 160, 120))
    glow.setColorAt(1.0, QColor(255, 238, 160, 0))
    p.setBrush(glow)
    p.drawEllipse(QPointF(mx, my), mr * 2.2, mr * 2.2)
    p.setBrush(QColor("#FFF2B2"))
    p.drawEllipse(QPointF(mx, my), mr, mr)
    if mods.get("moon"):
        p.setBrush(QColor("#1B1746"))
        p.drawEllipse(QPointF(mx + mr * 0.42, my - mr * 0.12), mr * 0.88, mr * 0.88)

    # Clouds (Slot 2: extra flying drone/plane in sky)
    dx, dy = W * 0.28, H * 0.16
    slots.append({"id": "drone", "u": dx / W, "v": dy / H, "radius": 0.075,
                  "desc": "A glowing drone disappeared from the sky", "kind": "remove"})
    if not mods.get("drone"):
        p.setBrush(QColor("#38BDF8"))
        p.drawRoundedRect(QRectF(dx - 28, dy - 8, 56, 16), 8, 8)
        p.setBrush(QColor("#FF3B5C"))
        p.drawEllipse(QPointF(dx - 24, dy - 10), 6, 4)
        p.drawEllipse(QPointF(dx + 24, dy - 10), 6, 4)
        p.setBrush(QColor("#FFE600"))
        p.drawEllipse(QPointF(dx, dy + 2), 6, 6)

    # Far silhouette skyline
    p.setBrush(QColor("#171336"))
    far_b = [(20, 320, 140), (140, 270, 160), (280, 340, 130), (410, 240, 175),
             (580, 300, 165), (740, 250, 155), (890, 310, 145), (1020, 260, 160)]
    for bx, by, bw in far_b:
        p.drawRect(QRectF(bx, by, bw, H - by))

    # Foreground detailed buildings
    buildings = [
        (45, 360, 165, "#1E2249", "#22D3EE"),
        (225, 290, 195, "#241D4F", "#FF3DF2"),
        (438, 330, 185, "#1B284D", "#FFE600"),
        (640, 255, 210, "#231E54", "#39FF88"),
        (868, 340, 165, "#1E244A", "#FB923C"),
        (1045, 385, 130, "#1A1E40", "#38BDF8"),
    ]
    for bi, (bx, by, bw, body_hex, neon_hex) in enumerate(buildings):
        bh = H * 0.80 - by
        p.setPen(QPen(QColor("#0B0E1E"), 3))
        p.setBrush(QColor(body_hex))
        p.drawRect(QRectF(bx, by, bw, bh))
        # Rooftop details
        if bi == 1:
            # Tall spire antenna (Slot 3)
            ax, ay = bx + bw * 0.5, by - 58
            slots.append({"id": "antenna", "u": ax / W, "v": (by - 32) / H, "radius": 0.07,
                          "desc": "The rooftop spire antenna is missing", "kind": "remove"})
            if not mods.get("antenna"):
                p.setPen(QPen(QColor("#94A3B8"), 5))
                p.drawLine(QPointF(ax, by), QPointF(ax, ay))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#FF3B5C"))
                p.drawEllipse(QPointF(ax, ay), 8, 8)
        if bi == 3:
            # Rooftop billboard sign (Slot 4: color & word change)
            sx, sy = bx + 20, by - 52
            slots.append({"id": "billboard", "u": (sx + 85) / W, "v": (sy + 24) / H, "radius": 0.09,
                          "desc": "The rooftop neon billboard changed colour", "kind": "recolor"})
            bcol = "#FF3B5C" if mods.get("billboard") else "#39FF88"
            p.setPen(QPen(QColor(bcol), 4))
            p.setBrush(QColor("#0C1022"))
            p.drawRoundedRect(QRectF(sx, sy, 170, 48), 8, 8)
            f = QFont("Arial Black")
            f.setPixelSize(24)
            p.setFont(f)
            p.setPen(QColor(bcol))
            p.drawText(QRectF(sx, sy, 170, 48), Qt.AlignmentFlag.AlignCenter, "ARCADE")

        # Lit windows grid
        p.setPen(Qt.PenStyle.NoPen)
        cols, rows = max(3, bw // 42), max(3, int(bh // 52))
        pad_x, pad_y = 18, 22
        ww = (bw - pad_x * 2 - (cols - 1) * 12) / cols
        wh = 28
        for r in range(rows):
            for c in range(cols):
                wx = bx + pad_x + c * (ww + 12)
                wy = by + pad_y + r * 44
                if wy + wh > H * 0.78:
                    continue
                lit = rng.random() > 0.34
                # Slot 5: one hero window on building 2 switches off/cyan
                if bi == 2 and r == 2 and c == 1:
                    slots.append({"id": "hero_win", "u": (wx + ww / 2) / W, "v": (wy + wh / 2) / H, "radius": 0.068,
                                  "desc": "A lit building window went dark", "kind": "recolor"})
                    lit = not mods.get("hero_win")
                    p.setBrush(QColor("#FFE600") if lit else QColor("#0F1530"))
                elif bi == 0 and r == 1 and c == 1:
                    slots.append({"id": "win_color", "u": (wx + ww / 2) / W, "v": (wy + wh / 2) / H, "radius": 0.068,
                                  "desc": "A cyan window turned hot pink", "kind": "recolor"})
                    p.setBrush(QColor("#FF3DF2") if mods.get("win_color") else QColor("#22D3EE"))
                else:
                    p.setBrush(QColor(neon_hex if (lit and rng.random() > 0.65) else ("#FDE68A" if lit else "#121735")))
                p.drawRoundedRect(QRectF(wx, wy, ww, wh), 4, 4)

    # Neon shop sign on building 4 (Slot 6)
    nx, ny = 884, 520
    slots.append({"id": "cafe_sign", "u": (nx + 65) / W, "v": (ny + 22) / H, "radius": 0.08,
                  "desc": "The OPEN neon sign changed to 24H", "kind": "text"})
    p.setPen(QPen(QColor("#FF3DF2" if not mods.get("cafe_sign") else "#22D3EE"), 3))
    p.setBrush(QColor("#110924"))
    p.drawRoundedRect(QRectF(nx, ny, 130, 44), 8, 8)
    f = QFont("Arial Black")
    f.setPixelSize(22)
    p.setFont(f)
    p.setPen(QColor("#FF3DF2" if not mods.get("cafe_sign") else "#22D3EE"))
    p.drawText(QRectF(nx, ny, 130, 44), Qt.AlignmentFlag.AlignCenter, "24H" if mods.get("cafe_sign") else "OPEN")

    # Road & sidewalk
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#1E2438"))
    p.drawRect(QRectF(0, H * 0.79, W, H * 0.21))
    p.setBrush(QColor("#0F1320"))
    p.drawRect(QRectF(0, H * 0.83, W, H * 0.17))
    # Dashed road stripes
    p.setBrush(QColor("#FFE600"))
    for i in range(8):
        if i == 3:
            slots.append({"id": "road_dash", "u": (70 + i * 150 + 40) / W, "v": (H * 0.915) / H, "radius": 0.07,
                          "desc": "A yellow road stripe is missing", "kind": "remove"})
            if mods.get("road_dash"):
                continue
        p.drawRoundedRect(QRectF(70 + i * 150, H * 0.91, 80, 12), 5, 5)

    # Street lamp (Slot 7)
    lx = 390
    slots.append({"id": "lamp", "u": lx / W, "v": (H * 0.67) / H, "radius": 0.075,
                  "desc": "The street lamp light turned off", "kind": "remove"})
    p.setPen(QPen(QColor("#64748B"), 7))
    p.drawLine(QPointF(lx, H * 0.81), QPointF(lx, H * 0.66))
    p.drawLine(QPointF(lx, H * 0.66), QPointF(lx + 24, H * 0.66))
    p.setPen(Qt.PenStyle.NoPen)
    if not mods.get("lamp"):
        lg = QRadialGradient(QPointF(lx + 24, H * 0.675), 54)
        lg.setColorAt(0.0, QColor(255, 240, 150, 210))
        lg.setColorAt(1.0, QColor(255, 240, 150, 0))
        p.setBrush(lg)
        p.drawEllipse(QPointF(lx + 24, H * 0.675), 54, 54)
        p.setBrush(QColor("#FFF8C4"))
        p.drawEllipse(QPointF(lx + 24, H * 0.675), 11, 7)

    # Sleek futuristic car (Slot 8: car color change)
    cx, cy = 720, H * 0.82
    slots.append({"id": "car_color", "u": (cx + 75) / W, "v": (cy + 15) / H, "radius": 0.095,
                  "desc": "The street car changed colour", "kind": "recolor"})
    car_col = "#39FF88" if mods.get("car_color") else "#FF3B5C"
    p.setBrush(QColor(car_col))
    p.drawRoundedRect(QRectF(cx, cy, 156, 36), 12, 12)
    p.setBrush(QColor("#93C5FD"))
    p.drawRoundedRect(QRectF(cx + 28, cy - 22, 92, 26), 10, 10)
    p.setBrush(QColor("#0F172A"))
    p.drawEllipse(QPointF(cx + 34, cy + 36), 16, 16)
    p.drawEllipse(QPointF(cx + 122, cy + 36), 16, 16)
    p.setBrush(QColor("#E2E8F0"))
    p.drawEllipse(QPointF(cx + 34, cy + 36), 7, 7)
    p.drawEllipse(QPointF(cx + 122, cy + 36), 7, 7)
    p.setBrush(QColor("#FFE600"))
    p.drawEllipse(QPointF(cx + 152, cy + 16), 7, 7)

    return slots


def _draw_cozy_desk(p: QPainter, W: int, H: int, seed: int, mods: dict[str, Any]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    # Warm wood desk backdrop
    g = QLinearGradient(0, 0, W, H)
    g.setColorAt(0.0, QColor("#3A261B"))
    g.setColorAt(0.5, QColor("#4A3122"))
    g.setColorAt(1.0, QColor("#2D1D14"))
    p.fillRect(0, 0, W, H, g)
    # Subtle wood planks
    p.setPen(QPen(QColor(0, 0, 0, 45), 2))
    for y in range(100, H, 110):
        p.drawLine(0, y, W, y)

    # Desk mat
    p.setPen(QPen(QColor("#334155"), 3))
    p.setBrush(QColor("#141926"))
    p.drawRoundedRect(QRectF(170, 315, 760, 420), 22, 22)

    # Ultrawide monitor
    p.setPen(QPen(QColor("#475569"), 5))
    p.setBrush(QColor("#0B1020"))
    p.drawRoundedRect(QRectF(255, 55, 590, 235), 18, 18)
    # Monitor stand
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#334155"))
    p.drawRect(QRectF(525, 290, 50, 36))
    p.drawRoundedRect(QRectF(455, 316, 190, 16), 8, 8)
    # Chart bars on monitor (Slot 1: peak bar height/color)
    bars = [60, 95, 72, 130, 88, 155, 112, 140]
    for i, bh in enumerate(bars):
        bx = 305 + i * 62
        col = "#22D3EE"
        if i == 5:
            slots.append({"id": "chart_bar", "u": (bx + 20) / W, "v": (260 - bh * 0.5) / H, "radius": 0.08,
                          "desc": "The tallest chart bar changed colour & height", "kind": "recolor"})
            if mods.get("chart_bar"):
                bh = 62
                col = "#FF3B5C"
            else:
                col = "#39FF88"
        p.setBrush(QColor(col))
        p.drawRoundedRect(QRectF(bx, 260 - bh, 38, bh), 6, 6)

    # Notification badge on monitor top-right (Slot 2)
    slots.append({"id": "mon_dot", "u": 815 / W, "v": 86 / H, "radius": 0.06,
                  "desc": "The red alert dot on the screen disappeared", "kind": "remove"})
    if not mods.get("mon_dot"):
        p.setBrush(QColor("#FF3B5C"))
        p.drawEllipse(QPointF(815, 86), 14, 14)

    # Mechanical keyboard (Slot 3: ESC key color)
    p.setPen(QPen(QColor("#475569"), 3))
    p.setBrush(QColor("#1E293B"))
    p.drawRoundedRect(QRectF(275, 425, 470, 175), 14, 14)
    p.setPen(Qt.PenStyle.NoPen)
    for r in range(4):
        for c in range(11):
            kx = 294 + c * 40
            ky = 445 + r * 38
            kw = 32
            if r == 3 and c in (3, 4, 5, 6):
                if c == 3:
                    p.setBrush(QColor("#334155"))
                    p.drawRoundedRect(QRectF(kx, ky, 152, 30), 6, 6)
                continue
            if r == 0 and c == 0:
                slots.append({"id": "esc_key", "u": (kx + 16) / W, "v": (ky + 15) / H, "radius": 0.06,
                              "desc": "The keyboard ESC key changed colour", "kind": "recolor"})
                p.setBrush(QColor("#39FF88") if mods.get("esc_key") else QColor("#FF3B5C"))
            elif r == 2 and c == 10:
                slots.append({"id": "enter_key", "u": (kx + 16) / W, "v": (ky + 15) / H, "radius": 0.06,
                              "desc": "The Enter key changed colour", "kind": "recolor"})
                p.setBrush(QColor("#FFE600") if mods.get("enter_key") else QColor("#22D3EE"))
            else:
                p.setBrush(QColor("#334155"))
            p.drawRoundedRect(QRectF(kx, ky, kw, 30), 6, 6)

    # Mouse
    p.setPen(QPen(QColor("#475569"), 3))
    p.setBrush(QColor("#1E293B"))
    p.drawRoundedRect(QRectF(790, 455, 76, 120), 36, 36)
    p.setBrush(QColor("#22D3EE"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(824, 475, 8, 26), 4, 4)

    # Steaming Coffee Mug (Slot 4: mug color, Slot 5: handle flipped)
    cx, cy = 1045, 515
    slots.append({"id": "mug_handle", "u": cx / W, "v": cy / H, "radius": 0.09,
                  "desc": "The coffee mug handle flipped sides", "kind": "flip"})
    p.setBrush(QColor("#64748B"))
    p.drawEllipse(QPointF(cx, cy), 72, 72)
    h_side = -1 if mods.get("mug_handle") else 1
    p.setPen(QPen(QColor("#F8FAFC"), 14))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(cx + (42 if h_side > 0 else -90), cy - 24, 48, 48), (-90 if h_side > 0 else 90) * 16, 180 * 16)
    p.setPen(QPen(QColor("#E2E8F0"), 6))
    p.setBrush(QColor("#3F2316"))
    p.drawEllipse(QPointF(cx, cy), 54, 54)
    # Latte foam heart/dot
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#FDE68A"))
    p.drawEllipse(QPointF(cx - 10, cy - 6), 12, 12)
    p.drawEllipse(QPointF(cx + 10, cy - 6), 12, 12)

    # Analog Desk Clock mid-left (clear of the top-left A/B corner badge!) (Slot 6: clock hands moved)
    clx, cly, clr = 115, 255, 64
    slots.append({"id": "clock", "u": clx / W, "v": cly / H, "radius": 0.085,
                  "desc": "The desk clock shows a different time", "kind": "rotate"})
    p.setPen(QPen(QColor("#F59E0B"), 7))
    p.setBrush(QColor("#F8FAFC"))
    p.drawEllipse(QPointF(clx, cly), clr, clr)
    p.setPen(QPen(QColor("#0F172A"), 5))
    ang_h = math.radians(45 if mods.get("clock") else -60)
    ang_m = math.radians(170 if mods.get("clock") else 30)
    p.drawLine(QPointF(clx, cly), QPointF(clx + math.cos(ang_h) * 34, cly + math.sin(ang_h) * 34))
    p.setPen(QPen(QColor("#EF4444"), 3))
    p.drawLine(QPointF(clx, cly), QPointF(clx + math.cos(ang_m) * 48, cly + math.sin(ang_m) * 48))

    # Potted Succulent top-right (Slot 7: flower bloom)
    px, py = 1045, 195
    slots.append({"id": "plant_bloom", "u": px / W, "v": py / H, "radius": 0.09,
                  "desc": "A pink flower appeared on the cactus", "kind": "add"})
    p.setPen(QPen(QColor("#B45309"), 4))
    p.setBrush(QColor("#EA580C"))
    p.drawEllipse(QPointF(px, py), 66, 66)
    p.setPen(Qt.PenStyle.NoPen)
    for ang_deg in range(0, 360, 45):
        a = math.radians(ang_deg)
        p.setBrush(QColor("#16A34A" if ang_deg % 90 == 0 else "#22C55E"))
        p.save()
        p.translate(px, py)
        p.rotate(ang_deg)
        p.drawEllipse(QPointF(26, 0), 26, 13)
        p.restore()
    if mods.get("plant_bloom"):
        p.setBrush(QColor("#FF3DF2"))
        p.drawEllipse(QPointF(px, py), 16, 16)
        p.setBrush(QColor("#FFE600"))
        p.drawEllipse(QPointF(px, py), 7, 7)

    # Sticky Note bottom-left (Slot 8: color change)
    sx, sy = 45, 455
    slots.append({"id": "sticky", "u": (sx + 55) / W, "v": (sy + 55) / H, "radius": 0.085,
                  "desc": "The sticky note changed colour", "kind": "recolor"})
    p.setPen(QPen(QColor(0, 0, 0, 60), 2))
    p.setBrush(QColor("#38BDF8") if mods.get("sticky") else QColor("#FDE047"))
    p.drawRect(QRectF(sx, sy, 108, 108))
    p.setPen(QPen(QColor("#1E293B"), 4))
    p.drawLine(QPointF(sx + 18, sy + 32), QPointF(sx + 88, sy + 32))
    p.drawLine(QPointF(sx + 18, sy + 54), QPointF(sx + 76, sy + 54))
    p.drawLine(QPointF(sx + 18, sy + 76), QPointF(sx + 62, sy + 76))

    # Pen bottom-middle (Slot 9: missing pen)
    slots.append({"id": "pen", "u": 470 / W, "v": 665 / H, "radius": 0.085,
                  "desc": "The stylus pen below the keyboard vanished", "kind": "remove"})
    if not mods.get("pen"):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#E2E8F0"))
        p.drawRoundedRect(QRectF(365, 656, 210, 18), 8, 8)
        p.setBrush(QColor("#F43F5E"))
        p.drawRoundedRect(QRectF(365, 656, 46, 18), 8, 8)

    return slots


def _draw_cosmic_space(p: QPainter, W: int, H: int, seed: int, mods: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    slots: list[dict[str, Any]] = []
    g = QLinearGradient(0, 0, W, H)
    g.setColorAt(0.0, QColor("#060818"))
    g.setColorAt(0.5, QColor("#120A2E"))
    g.setColorAt(1.0, QColor("#071C2B"))
    p.fillRect(0, 0, W, H, g)

    # Nebula glow
    for cx, cy, col, rad in ((280, 260, "#7C3AED", 320), (880, 560, "#0EA5E9", 340)):
        rg = QRadialGradient(QPointF(cx, cy), rad)
        c = QColor(col)
        c.setAlpha(65)
        rg.setColorAt(0.0, c)
        rg.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, W, H, rg)

    p.setPen(Qt.PenStyle.NoPen)
    for _ in range(75):
        p.setBrush(QColor(255, 255, 255, rng.randint(100, 250)))
        r = rng.uniform(1.2, 3.2)
        p.drawEllipse(QPointF(rng.uniform(20, W - 20), rng.uniform(20, H - 20)), r, r)

    # Ringed Planet top-left (Slot 1: ring color)
    px, py = 235, 235
    slots.append({"id": "saturn", "u": px / W, "v": py / H, "radius": 0.11,
                  "desc": "The ringed planet's ring changed colour", "kind": "recolor"})
    p.setBrush(QColor("#F97316"))
    p.drawEllipse(QPointF(px, py), 82, 82)
    p.save()
    p.translate(px, py)
    p.rotate(-22)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor("#39FF88") if mods.get("saturn") else QColor("#FDE047"), 18))
    p.drawEllipse(QPointF(0, 0), 146, 34)
    p.restore()

    # Rocket ship center (Slot 2: porthole count, Slot 3: fin color)
    rx, ry = 590, 410
    slots.append({"id": "rocket_win", "u": rx / W, "v": (ry - 18) / H, "radius": 0.08,
                  "desc": "The rocket ship lost a glowing window", "kind": "remove"})
    slots.append({"id": "rocket_fin", "u": (rx + 54) / W, "v": (ry + 68) / H, "radius": 0.08,
                  "desc": "The rocket's side fins changed colour", "kind": "recolor"})
    p.setPen(Qt.PenStyle.NoPen)
    # Flame
    p.setBrush(QColor("#F97316"))
    p.drawPolygon(QPolygonF([QPointF(rx - 28, ry + 95), QPointF(rx + 28, ry + 95), QPointF(rx, ry + 172)]))
    p.setBrush(QColor("#FFE600"))
    p.drawPolygon(QPolygonF([QPointF(rx - 15, ry + 95), QPointF(rx + 15, ry + 95), QPointF(rx, ry + 140)]))
    # Fins
    fin_c = QColor("#22D3EE") if mods.get("rocket_fin") else QColor("#FF3B5C")
    p.setBrush(fin_c)
    p.drawPolygon(QPolygonF([QPointF(rx - 44, ry + 20), QPointF(rx - 86, ry + 102), QPointF(rx - 36, ry + 88)]))
    p.drawPolygon(QPolygonF([QPointF(rx + 44, ry + 20), QPointF(rx + 86, ry + 102), QPointF(rx + 36, ry + 88)]))
    # Body
    p.setBrush(QColor("#F8FAFC"))
    p.drawEllipse(QPointF(rx, ry), 48, 118)
    p.setBrush(QColor("#FF3B5C"))
    p.drawPolygon(QPolygonF([QPointF(rx - 36, ry - 72), QPointF(rx + 36, ry - 72), QPointF(rx, ry - 142)]))
    # Windows
    p.setPen(QPen(QColor("#334155"), 5))
    p.setBrush(QColor("#38BDF8"))
    p.drawEllipse(QPointF(rx, ry - 36), 20, 20)
    if not mods.get("rocket_win"):
        p.drawEllipse(QPointF(rx, ry + 16), 16, 16)

    # Cratered Moon bottom-right (Slot 4: missing crater)
    mx, my = 965, 580
    slots.append({"id": "crater", "u": (mx - 28) / W, "v": (my - 18) / H, "radius": 0.08,
                  "desc": "A moon crater disappeared", "kind": "remove"})
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#CBD5E1"))
    p.drawEllipse(QPointF(mx, my), 96, 96)
    p.setBrush(QColor("#94A3B8"))
    p.drawEllipse(QPointF(mx + 26, my + 24), 22, 22)
    p.drawEllipse(QPointF(mx + 14, my - 38), 14, 14)
    if not mods.get("crater"):
        p.drawEllipse(QPointF(mx - 32, my - 16), 26, 26)

    # Satellite top-right (Slot 5: solar wing missing)
    sx, sy = 935, 195
    slots.append({"id": "sat", "u": (sx + 68) / W, "v": sy / H, "radius": 0.085,
                  "desc": "The satellite is missing a solar panel", "kind": "remove"})
    p.setPen(QPen(QColor("#94A3B8"), 4))
    p.setBrush(QColor("#38BDF8"))
    p.drawRect(QRectF(sx - 110, sy - 26, 74, 52))
    if not mods.get("sat"):
        p.drawRect(QRectF(sx + 36, sy - 26, 74, 52))
    p.setBrush(QColor("#E2E8F0"))
    p.drawRoundedRect(QRectF(sx - 30, sy - 32, 60, 64), 10, 10)
    p.setBrush(QColor("#FFE600"))
    p.drawEllipse(QPointF(sx, sy), 12, 12)

    # Glowing Comet bottom-left (Slot 6: comet tail color)
    cx, cy = 225, 620
    slots.append({"id": "comet", "u": cx / W, "v": cy / H, "radius": 0.095,
                  "desc": "The comet tail changed colour", "kind": "recolor"})
    tail_c = QColor("#FF3DF2") if mods.get("comet") else QColor("#22D3EE")
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(tail_c)
    p.drawPolygon(QPolygonF([QPointF(cx, cy - 22), QPointF(cx, cy + 22), QPointF(cx - 145, cy - 58)]))
    p.setBrush(QColor("#FFFFFF"))
    p.drawEllipse(QPointF(cx, cy), 22, 22)

    # UFO middle-left (Slot 7: extra UFO beam)
    ux, uy = 240, 445
    slots.append({"id": "ufo", "u": ux / W, "v": (uy + 30) / H, "radius": 0.085,
                  "desc": "The UFO turned on its tractor beam", "kind": "add"})
    if mods.get("ufo"):
        p.setBrush(QColor(57, 255, 136, 95))
        p.drawPolygon(QPolygonF([QPointF(ux - 22, uy + 14), QPointF(ux + 22, uy + 14), QPointF(ux + 56, uy + 108), QPointF(ux - 56, uy + 108)]))
    p.setBrush(QColor("#A78BFA"))
    p.drawEllipse(QPointF(ux, uy), 56, 18)
    p.setBrush(QColor("#38BDF8"))
    p.drawEllipse(QPointF(ux, uy - 12), 26, 16)

    return slots


def _draw_cafe_front(p: QPainter, W: int, H: int, seed: int, mods: dict[str, Any]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    # Evening pastel sky + warm cafe brick facade
    p.fillRect(0, 0, W, H, QColor("#1E293B"))
    p.setBrush(QColor("#334155"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRect(QRectF(0, H * 0.80, W, H * 0.20))

    # Storefront wall
    p.setBrush(QColor("#7C2D12"))
    p.drawRect(QRectF(95, 70, 1010, 585))
    # Subtle brick lines
    p.setPen(QPen(QColor(0, 0, 0, 35), 2))
    for y in range(110, 640, 44):
        p.drawLine(95, y, 1105, y)

    # Signboard top center (Slot 1: coffee cup icon flipped/changed)
    p.setPen(QPen(QColor("#FDE68A"), 4))
    p.setBrush(QColor("#1C1917"))
    p.drawRoundedRect(QRectF(370, 92, 460, 88), 14, 14)
    f = QFont("Arial Black")
    f.setPixelSize(44)
    p.setFont(f)
    p.setPen(QColor("#FDE68A"))
    p.drawText(QRectF(370, 92, 460, 88), Qt.AlignmentFlag.AlignCenter, "LUNA CAFÉ")

    # Striped Awning (Slot 2: one stripe swapped color)
    stripes = 10
    sw = 960 / stripes
    for i in range(stripes):
        sx = 120 + i * sw
        is_red = i % 2 == 0
        if i == 4:
            slots.append({"id": "awning", "u": (sx + sw / 2) / W, "v": 255 / H, "radius": 0.08,
                          "desc": "One awning stripe changed colour", "kind": "recolor"})
            if mods.get("awning"):
                is_red = not is_red
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#EF4444" if is_red else "#F8FAFC"))
        p.drawRect(QRectF(sx, 205, sw + 1, 78))
        p.drawEllipse(QPointF(sx + sw / 2, 283), sw / 2, 22)

    # Big glowing Café Window left-center
    p.setPen(QPen(QColor("#1C1917"), 8))
    p.setBrush(QColor("#FEF3C7"))
    p.drawRoundedRect(QRectF(165, 335, 515, 250), 10, 10)
    # 3 hanging pendant lamps inside window (Slot 3: middle lamp missing)
    for li, lx in enumerate((255, 420, 585)):
        if li == 1:
            slots.append({"id": "pendant", "u": lx / W, "v": 388 / H, "radius": 0.075,
                          "desc": "The middle hanging lamp disappeared", "kind": "remove"})
            if mods.get("pendant"):
                continue
        p.setPen(QPen(QColor("#1C1917"), 4))
        p.drawLine(QPointF(lx, 338), QPointF(lx, 382))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#F59E0B"))
        p.drawChord(QRectF(lx - 26, 372, 52, 34), 0, 180 * 16)
        p.setBrush(QColor("#FFFBEB"))
        p.drawEllipse(QPointF(lx, 392), 10, 8)

    # Window display cake (Slot 4: cherry on top)
    slots.append({"id": "cake", "u": 310 / W, "v": 532 / H, "radius": 0.075,
                  "desc": "The cake topper disappeared", "kind": "remove"})
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#F472B6"))
    p.drawRoundedRect(QRectF(268, 528, 84, 46), 10, 10)
    p.setBrush(QColor("#FFFFFF"))
    p.drawRoundedRect(QRectF(268, 524, 84, 16), 8, 8)
    if not mods.get("cake"):
        p.setBrush(QColor("#EF4444"))
        p.drawEllipse(QPointF(310, 514), 12, 12)

    # Silhouette Cat on windowsill (Slot 5: cat color/missing)
    slots.append({"id": "cat", "u": 565 / W, "v": 535 / H, "radius": 0.08,
                  "desc": "The cat in the window changed colour", "kind": "recolor"})
    cat_c = QColor("#F97316") if mods.get("cat") else QColor("#0F172A")
    p.setBrush(cat_c)
    p.drawEllipse(QPointF(565, 550), 24, 28)
    p.drawEllipse(QPointF(565, 515), 18, 17)
    p.drawPolygon(QPolygonF([QPointF(550, 504), QPointF(552, 486), QPointF(562, 500)]))
    p.drawPolygon(QPolygonF([QPointF(580, 504), QPointF(578, 486), QPointF(568, 500)]))

    # Entrance Door right (Slot 6: door handle side swapped)
    p.setPen(QPen(QColor("#1C1917"), 8))
    p.setBrush(QColor("#0F766E"))
    p.drawRoundedRect(QRectF(735, 335, 195, 315), 10, 10)
    p.setBrush(QColor("#BAE6FD"))
    p.drawRoundedRect(QRectF(762, 365, 141, 135), 6, 6)
    slots.append({"id": "door_knob", "u": 890 / W, "v": 538 / H, "radius": 0.068,
                  "desc": "The door handle switched sides", "kind": "flip"})
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#FACC15"))
    hx = 762 if mods.get("door_knob") else 898
    p.drawEllipse(QPointF(hx, 538), 11, 11)

    # Chalkboard A-frame menu far-right (Slot 7: price/color)
    slots.append({"id": "menu", "u": 1020 / W, "v": 575 / H, "radius": 0.085,
                  "desc": "The chalkboard price changed", "kind": "text"})
    p.setPen(QPen(QColor("#B45309"), 6))
    p.setBrush(QColor("#111827"))
    p.drawRoundedRect(QRectF(960, 500, 120, 150), 8, 8)
    f2 = QFont("Arial Black")
    f2.setPixelSize(26)
    p.setFont(f2)
    p.setPen(QColor("#39FF88") if mods.get("menu") else QColor("#FFFFFF"))
    p.drawText(QRectF(960, 515, 120, 120), Qt.AlignmentFlag.AlignCenter, "$5\nLATTE" if mods.get("menu") else "$3\nLATTE")

    # Potted plant left (Slot 8: flower bloom color)
    slots.append({"id": "shrub", "u": 105 / W, "v": 575 / H, "radius": 0.085,
                  "desc": "The flowers outside changed colour", "kind": "recolor"})
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#B45309"))
    p.drawRect(QRectF(72, 595, 68, 60))
    p.setBrush(QColor("#15803D"))
    p.drawEllipse(QPointF(106, 565), 42, 42)
    fl_c = QColor("#38BDF8") if mods.get("shrub") else QColor("#FDE047")
    p.setBrush(fl_c)
    for fx, fy in ((90, 552), (118, 548), (105, 578)):
        p.drawEllipse(QPointF(fx, fy), 9, 9)

    return slots


def _draw_icon_vault(p: QPainter, W: int, H: int, seed: int, mods: dict[str, Any]) -> list[dict[str, Any]]:
    """5x3 crisp arcade icon grid where specific tiles get subtle color, orientation, or shape differences."""
    rng = random.Random(seed)
    slots: list[dict[str, Any]] = []
    g = QLinearGradient(0, 0, W, H)
    g.setColorAt(0.0, QColor("#0F172A"))
    g.setColorAt(1.0, QColor("#1E1B4B"))
    p.fillRect(0, 0, W, H, g)

    shapes = ["gem", "crown", "star", "bolt", "heart", "shield", "clock", "target", "key", "eye",
              "trophy", "moon", "leaf", "flask", "bell"]
    rng.shuffle(shapes)
    palette = ["#22D3EE", "#FFE600", "#FF3B5C", "#39FF88", "#A78BFA", "#FB923C", "#F472B6"]
    cols, rows = 5, 3
    pad_x, pad_y, gap = 68, 58, 26
    cw = (W - pad_x * 2 - gap * (cols - 1)) / cols
    ch = (H - pad_y * 2 - gap * (rows - 1)) / rows

    for idx in range(cols * rows):
        r, c = divmod(idx, cols)
        x = pad_x + c * (cw + gap)
        y = pad_y + r * (ch + gap)
        cx, cy = x + cw / 2, y + ch / 2
        shape = shapes[idx % len(shapes)]
        base_col = palette[(idx + seed) % len(palette)]
        alt_col = palette[(idx + seed + 3) % len(palette)]
        sid = f"tile_{idx}"
        mod_on = bool(mods.get(sid))
        slots.append({
            "id": sid,
            "u": cx / W,
            "v": cy / H,
            "radius": 0.088,
            "desc": f"The {shape} icon (row {r + 1}, col {c + 1}) changed",
            "kind": "icon",
        })
        # Card background
        p.setPen(QPen(QColor("#334155"), 3))
        p.setBrush(QColor("#161D31"))
        p.drawRoundedRect(QRectF(x, y, cw, ch), 20, 20)

        # Draw crisp vector icon
        col = QColor(alt_col if (mod_on and idx % 2 == 0) else base_col)
        p.save()
        p.translate(cx, cy)
        if mod_on and idx % 2 == 1:
            p.rotate(180 if shape in ("gem", "bolt", "crown", "leaf") else 45)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        s = min(cw, ch) * 0.32
        if shape == "gem":
            p.drawPolygon(QPolygonF([QPointF(0, -s), QPointF(s * 0.85, -s * 0.2), QPointF(0, s), QPointF(-s * 0.85, -s * 0.2)]))
            p.setBrush(QColor(255, 255, 255, 90))
            p.drawPolygon(QPolygonF([QPointF(0, -s), QPointF(s * 0.45, -s * 0.2), QPointF(-s * 0.45, -s * 0.2)]))
        elif shape == "star":
            pts = []
            for k in range(10):
                ang = math.radians(-90 + k * 36)
                rr = s if k % 2 == 0 else s * 0.46
                pts.append(QPointF(math.cos(ang) * rr, math.sin(ang) * rr))
            p.drawPolygon(QPolygonF(pts))
        elif shape == "bolt":
            p.drawPolygon(QPolygonF([QPointF(s * 0.15, -s), QPointF(-s * 0.55, s * 0.1), QPointF(0, s * 0.1),
                                     QPointF(-s * 0.2, s), QPointF(s * 0.58, -s * 0.12), QPointF(0.05 * s, -s * 0.12)]))
        elif shape == "crown":
            p.drawPolygon(QPolygonF([QPointF(-s * 0.9, s * 0.65), QPointF(-s * 0.9, -s * 0.45), QPointF(-s * 0.35, s * 0.05),
                                     QPointF(0, -s * 0.72), QPointF(s * 0.35, s * 0.05), QPointF(s * 0.9, -s * 0.45),
                                     QPointF(s * 0.9, s * 0.65)]))
        elif shape == "heart":
            p.drawEllipse(QPointF(-s * 0.38, -s * 0.25), s * 0.46, s * 0.46)
            p.drawEllipse(QPointF(s * 0.38, -s * 0.25), s * 0.46, s * 0.46)
            p.drawPolygon(QPolygonF([QPointF(-s * 0.80, -s * 0.05), QPointF(s * 0.80, -s * 0.05), QPointF(0, s * 0.88)]))
        elif shape == "target":
            p.drawEllipse(QPointF(0, 0), s, s)
            p.setBrush(QColor("#161D31"))
            p.drawEllipse(QPointF(0, 0), s * 0.62, s * 0.62)
            p.setBrush(col)
            p.drawEllipse(QPointF(0, 0), s * 0.30, s * 0.30)
        elif shape == "moon":
            p.drawEllipse(QPointF(0, 0), s * 0.85, s * 0.85)
            p.setBrush(QColor("#161D31"))
            p.drawEllipse(QPointF(s * 0.36, -s * 0.18), s * 0.72, s * 0.72)
        elif shape == "shield":
            p.drawPolygon(QPolygonF([QPointF(-s * 0.78, -s * 0.85), QPointF(s * 0.78, -s * 0.85),
                                     QPointF(s * 0.72, s * 0.12), QPointF(0, s * 0.95), QPointF(-s * 0.72, s * 0.12)]))
        elif shape == "eye":
            path = QPainterPath()
            path.moveTo(-s, 0)
            path.quadTo(0, -s * 0.95, s, 0)
            path.quadTo(0, s * 0.95, -s, 0)
            p.drawPath(path)
            p.setBrush(QColor("#0F172A"))
            p.drawEllipse(QPointF(0, 0), s * 0.36, s * 0.36)
        else:
            # Crisp badge glyph (clock / key / trophy / leaf / flask / bell)
            p.drawRoundedRect(QRectF(-s * 0.75, -s * 0.75, s * 1.5, s * 1.5), s * 0.35, s * 0.35)
            p.setBrush(QColor("#0F172A"))
            p.drawEllipse(QPointF(0, 0), s * 0.36, s * 0.36)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(QPointF(s * 0.22, -s * 0.22), s * 0.14, s * 0.14)
        p.restore()
    return slots


_SCENE_DRAWERS = {
    "neon_city": _draw_neon_city,
    "cozy_desk": _draw_cozy_desk,
    "cosmic_space": _draw_cosmic_space,
    "cafe_front": _draw_cafe_front,
    "icon_vault": _draw_icon_vault,
}


def generate_procedural_pair(
    out_dir: Path,
    scene: str = "neon_city",
    count: int = 3,
    difficulty: str = "medium",
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate a pixel-sharp vector-illustrated Spot-the-Difference pair (A & B) with verified diffs."""
    seed = seed if seed is not None else random.randint(1000, 999999)
    drawer = _SCENE_DRAWERS.get(scene, _draw_neon_city)
    diff_cfg = DIFFICULTIES.get(difficulty, DIFFICULTIES["medium"])

    # Dry-render A to collect all available slots cleanly
    img_a = QImage(PANEL_W, PANEL_H, QImage.Format.Format_ARGB32_Premultiplied)
    pa = QPainter(img_a)
    pa.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    all_slots = drawer(pa, PANEL_W, PANEL_H, seed, {})
    pa.end()

    # Pick `count` well-spaced slots
    rng = random.Random(seed + 77)
    pool = list(all_slots)
    rng.shuffle(pool)
    picked: list[dict[str, Any]] = []
    for s in pool:
        if len(picked) >= count:
            break
        if all(math.hypot(s["u"] - o["u"], s["v"] - o["v"]) >= 0.18 for o in picked):
            picked.append(s)
    if len(picked) < count:
        for s in pool:
            if s not in picked and len(picked) < count:
                picked.append(s)

    mods = {s["id"]: True for s in picked}
    img_b = QImage(PANEL_W, PANEL_H, QImage.Format.Format_ARGB32_Premultiplied)
    pb = QPainter(img_b)
    pb.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    drawer(pb, PANEL_W, PANEL_H, seed, mods)
    pb.end()

    path_a = _save_qimage(img_a, out_dir / "image_a.png")
    path_b = _save_qimage(img_b, out_dir / "image_b.png")

    # Sort left-to-right or top-to-bottom for satisfying reveal order
    picked.sort(key=lambda d: (round(d["v"], 1), d["u"]))
    diffs = []
    for idx, d in enumerate(picked, 1):
        diffs.append({
            "index": idx,
            "u": round(float(d["u"]), 4),
            "v": round(float(d["v"]), 4),
            "radius": round(float(d.get("radius", 0.08)) * diff_cfg["radius_scale"], 4),
            "desc": d["desc"],
            "kind": d.get("kind", "change"),
            "verified": True,
        })
    scene_name = dict(SCENES).get(scene, scene.replace("_", " ").title())
    return {
        "mode": "procedural",
        "scene": scene,
        "scene_name": scene_name,
        "seed": seed,
        "difficulty": difficulty,
        "image_a": str(path_a),
        "image_b": str(path_b),
        "differences": diffs,
    }


# ---------------------------------------------------------------- Mode 2: Auto-Mutate Any Photo (Add / Delete / Recolor)
MUTATION_MODES: list[tuple[str, str]] = [
    ("add_delete", "Add & Delete objects (Recommended)"),
    ("balanced", "Balanced (Add + Delete + Recolor)"),
    ("ai_edit", "AI Generative Edit (Gemini / OpenAI key)"),
]


def _collar_stats(bgr: np.ndarray, mask: np.ndarray, pad: int = 12) -> tuple[np.ndarray, float, float]:
    """Return (mean Lab of surround collar, grayscale std of collar, grayscale std of interior)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
    dil = cv2.dilate(mask, k)
    collar = cv2.subtract(dil, mask)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    c_px = collar > 127
    i_px = mask > 127
    if not np.any(c_px) or not np.any(i_px):
        return np.array([128.0, 128.0, 128.0], dtype=np.float32), 99.0, 0.0
    return lab[c_px].mean(axis=0), float(gray[c_px].std()), float(gray[i_px].std())


def _grabcut_box(bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
    """Segment the foreground object inside [x0, y0, x1, y1] using GrabCut on a padded local ROI."""
    h, w = bgr.shape[:2]
    bw, bh = x1 - x0, y1 - y0
    if bw < 18 or bh < 18:
        return None
    pad = max(18, int(max(bw, bh) * 0.35))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    roi = bgr[ry0:ry1, rx0:rx1]
    rh, rw = roi.shape[:2]
    rect = (max(1, x0 - rx0), max(1, y0 - ry0), min(rw - 2, bw), min(rh - 2, bh))
    if rect[2] < 10 or rect[3] < 10 or rect[0] + rect[2] >= rw or rect[1] + rect[3] >= rh:
        return None
    gc_mask = np.zeros((rh, rw), dtype=np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, gc_mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    area = int((fg > 0).sum())
    if area < max(160, int(bw * bh * 0.14)) or area > int(rw * rh * 0.78):
        return None
    full = np.zeros((h, w), dtype=np.uint8)
    full[ry0:ry1, rx0:rx1] = fg
    return full


def _extract_object_proposals(bgr: np.ndarray, rng: random.Random) -> list[dict[str, Any]]:
    """Find crisp, self-contained foreground objects using local Lab saliency + bounded color clusters."""
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Local contrast saliency: pixels that stand out cleanly from their ~45px neighbourhood
    blur = cv2.GaussianBlur(lab, (0, 0), 34.0)
    sal = np.sqrt(np.sum((lab - blur) ** 2, axis=2))
    thr = max(18.0, float(np.percentile(sal, 88)))
    sal_bw = (sal > thr).astype(np.uint8)
    sal_bw = cv2.morphologyEx(sal_bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    sal_bw = cv2.morphologyEx(sal_bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    raw_masks: list[tuple[np.ndarray, int, int, int, int, int, int, str]] = []
    min_a, max_a = max(320, int(w * h * 0.00045)), int(w * h * 0.045)
    mx, my = int(w * 0.07), int(h * 0.08)

    def collect(bw_img: np.ndarray, src_tag: str) -> None:
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw_img, connectivity=8)
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if not (min_a <= area <= max_a):
                continue
            bx, by, bw_, bh_ = (
                int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP]),
                int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT]),
            )
            cx, cy = int(centroids[lbl][0]), int(centroids[lbl][1])
            if not (mx <= cx <= w - mx and my <= cy <= h - my):
                continue
            if bw_ < 18 or bh_ < 18 or bw_ > w * 0.34 or bh_ > h * 0.38:
                continue
            aspect = bw_ / float(max(1, bh_))
            if aspect < 0.22 or aspect > 4.8:
                continue
            mask = (labels == lbl).astype(np.uint8) * 255
            raw_masks.append((mask, bx, by, bw_, bh_, cx, cy, src_tag))

    collect(sal_bw, "saliency")

    # Also collect crisp saturated hue-cluster objects
    sat_mask = (hsv[..., 1] > 75) & (hsv[..., 2] > 65)
    for bucket in range(12):
        lo, hi = bucket * 15, (bucket + 1) * 15
        m = (sat_mask & (hsv[..., 0] >= lo) & (hsv[..., 0] < hi)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        collect(m, "color")

    # Deduplicate overlapping proposals & score by clean object-vs-background separation
    proposals: list[dict[str, Any]] = []
    for mask, bx, by, bw_, bh_, cx, cy, src_tag in raw_masks:
        u, v = cx / float(w), cy / float(h)
        if any(math.hypot(u - p["u"], v - p["v"]) < 0.075 for p in proposals):
            continue
        collar_lab, collar_std, inner_std = _collar_stats(bgr, mask, pad=12)
        obj_lab = lab[mask > 127].mean(axis=0)
        contrast = float(np.linalg.norm(obj_lab - collar_lab))
        if contrast < 16.0:
            continue
        # High contrast against a clean/consistent background scores best for clean delete & clone!
        clean_score = (contrast / (collar_std + 14.0)) * (1.15 if src_tag == "saliency" else 1.0)
        proposals.append({
            "mask": mask, "bx": bx, "by": by, "bw": bw_, "bh": bh_,
            "cx": cx, "cy": cy, "u": u, "v": v,
            "collar_lab": collar_lab, "collar_std": collar_std, "inner_std": inner_std,
            "contrast": contrast, "score": clean_score, "label": "",
        })

    proposals.sort(key=lambda p: p["score"], reverse=True)
    # Slight shuffle among top tier so Re-roll produces genuinely different object picks every time!
    top_n = min(len(proposals), 18)
    head = proposals[:top_n]
    rng.shuffle(head)
    return head + proposals[top_n:]


def _clean_delete_object(bgr: np.ndarray, mask: np.ndarray, bx: int, by: int, bw: int, bh: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Erase a segmented object cleanly using best-matching nearby background patch + hybrid inpaint."""
    h, w = bgr.shape[:2]
    clean_mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ys, xs = np.where(clean_mask > 127)
    if ys.size < 120:
        return None
    x0, y0 = max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6)
    x1, y1 = min(w, int(xs.max()) + 7), min(h, int(ys.max()) + 7)
    pw, ph = x1 - x0, y1 - y0
    if pw < 14 or ph < 14 or pw > w * 0.45 or ph > h * 0.48:
        return None

    # Build a collar ring around the hole inside [x0..x1, y0..y1] to score candidate background donor patches
    sub_mask = clean_mask[y0:y1, x0:x1]
    collar = (sub_mask == 0)
    lab_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_lab = lab_full[y0:y1, x0:x1]

    best_patch = None
    best_rmse = 999.0
    if int(collar.sum()) >= 40:
        # Probe 16 nearby offsets (horizontal, vertical, diagonal) for a matching background donor patch
        step_x = max(pw + 4, int(pw * 1.15))
        step_y = max(ph + 4, int(ph * 1.15))
        offsets = [
            (-step_x, 0), (step_x, 0), (0, -step_y), (0, step_y),
            (-step_x, -step_y // 2), (step_x, -step_y // 2), (-step_x, step_y // 2), (step_x, step_y // 2),
            (-int(step_x * 1.6), 0), (int(step_x * 1.6), 0), (0, -int(step_y * 1.5)), (0, int(step_y * 1.5)),
        ]
        for dx, dy in offsets:
            sx0, sy0 = x0 + dx, y0 + dy
            sx1, sy1 = sx0 + pw, sy0 + ph
            if sx0 < 0 or sy0 < 0 or sx1 > w or sy1 > h:
                continue
            cand_lab = lab_full[sy0:sy1, sx0:sx1]
            # Ensure donor interior also matches collar (not another foreground object!)
            diff_collar = np.sqrt(np.sum((cand_lab[collar] - target_lab[collar]) ** 2, axis=1))
            rmse = float(diff_collar.mean())
            # Penalize donor patches whose interior has huge internal jump compared to collar
            int_std = float(cand_lab[~collar, 0].std()) if np.any(~collar) else 0.0
            col_std = float(target_lab[collar, 0].std())
            if int_std > col_std * 1.6 + 14.0:
                continue
            if rmse < best_rmse:
                best_rmse = rmse
                best_patch = bgr[sy0:sy1, sx0:sx1]

    soft = cv2.GaussianBlur(sub_mask.astype(np.float32) / 255.0, (7, 7), 0)[..., None]
    if best_patch is not None and best_rmse < 16.5:
        # Texture-preserving patch replacement (seamless for wood, road, brick, grass, sky!)
        out = bgr.copy()
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(roi * (1.0 - soft) + best_patch.astype(np.float32) * soft, 0, 255).astype(np.uint8)
        return out, clean_mask

    # Fallback: Telea inpainting with smooth collar check so we never smear busy window grids
    _, collar_std, _ = _collar_stats(bgr, clean_mask, pad=10)
    if collar_std > 34.0:
        return None
    inpainted = cv2.inpaint(bgr, clean_mask, 9, cv2.INPAINT_TELEA)
    out = bgr.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    inp = inpainted[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi * (1.0 - soft) + inp * soft, 0, 255).astype(np.uint8)
    return out, clean_mask


def _clean_add_cloned_object(
    bgr: np.ndarray,
    obj_mask: np.ndarray,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    collar_lab: np.ndarray,
    occupied_uv: list[tuple[float, float]],
    rng: random.Random,
    target_xy: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float] | None:
    """ADD a real object into the scene by seamlessly placing a GrabCut/segmented object onto a matching empty area."""
    h, w = bgr.shape[:2]
    if bw < 18 or bh < 18 or bw > w * 0.28 or bh > h * 0.30:
        return None
    pad = 4
    sx0, sy0 = max(0, bx - pad), max(0, by - pad)
    sx1, sy1 = min(w, bx + bw + pad), min(h, by + bh + pad)
    patch = bgr[sy0:sy1, sx0:sx1].copy()
    pmask = obj_mask[sy0:sy1, sx0:sx1].copy()
    if patch.shape[0] < 16 or patch.shape[1] < 16:
        return None

    # Optional subtle mirror or slight scale so the added object feels organic, not stamped
    if rng.random() < 0.45:
        patch = cv2.flip(patch, 1)
        pmask = cv2.flip(pmask, 1)
    scale = rng.uniform(0.88, 1.06)
    nw = max(16, int(round(patch.shape[1] * scale)))
    nh = max(16, int(round(patch.shape[0] * scale)))
    if nw >= w * 0.32 or nh >= h * 0.34:
        nw, nh = patch.shape[1], patch.shape[0]
    else:
        patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        pmask = cv2.resize(pmask, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # Slight 2px feathered mask for anti-aliased blending
    soft = cv2.GaussianBlur(pmask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    soft = np.clip(soft * 1.15, 0.0, 1.0)
    if float((soft > 0.35).sum()) < 160:
        return None

    src_u, src_v = (bx + bw * 0.5) / float(w), (by + bh * 0.5) / float(h)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 140).astype(np.float32) / 255.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    mx = max(int(w * 0.09), nw // 2 + 12)
    my = max(int(h * 0.10), nh // 2 + 12)
    candidates: list[tuple[int, int, float]] = []

    if target_xy is not None:
        tx = max(mx, min(w - mx, int(round(target_xy[0] * w))))
        ty = max(my, min(h - my, int(round(target_xy[1] * h))))
        candidates.append((tx, ty, 0.0))
    else:
        # Search grid of empty background spots matching the object's original surface color/luminance!
        step_x, step_y = max(36, nw // 2), max(32, nh // 2)
        for dy in range(my, h - my, step_y):
            for dx in range(mx, w - mx, step_x):
                u, v = dx / float(w), dy / float(h)
                if math.hypot(u - src_u, v - src_v) < 0.17:
                    continue
                if any(math.hypot(u - ou, v - ov) < 0.20 for ou, ov in occupied_uv):
                    continue
                dx0, dy0 = dx - nw // 2, dy - nh // 2
                dx1, dy1 = dx0 + nw, dy0 + nh
                if dx0 < 10 or dy0 < 10 or dx1 > w - 10 or dy1 > h - 10:
                    continue
                # Check a slightly padded destination box so the added object NEVER clips another subject's edge!
                px0, py0, px1, py1 = dx0 - 10, dy0 - 10, dx1 + 10, dy1 + 10
                edge_density = float(edges[py0:py1, px0:px1].mean())
                dst_std = float(gray[py0:py1, px0:px1].std())
                if edge_density > 0.032 or dst_std > 16.0:
                    continue
                dst_lab = lab[dy0:dy1, dx0:dx1].mean(axis=(0, 1))
                bg_dist = float(np.linalg.norm(dst_lab - collar_lab))
                # Prefer spots at similar vertical band (same perspective plane!) + matching surface color
                vert_pen = abs(v - src_v) * 28.0
                score = bg_dist + edge_density * 240.0 + dst_std * 1.4 + vert_pen
                if bg_dist < 32.0:
                    candidates.append((dx, dy, score))
        candidates.sort(key=lambda t: t[2])

    if not candidates:
        return None
    pick_pool = candidates[:min(4, len(candidates))]
    tx, ty, _sc = rng.choice(pick_pool)
    dx0, dy0 = tx - nw // 2, ty - nh // 2
    dx1, dy1 = dx0 + nw, dy0 + nh
    if dx0 < 0 or dy0 < 0 or dx1 > w or dy1 > h:
        return None

    out = bgr.copy()
    dst_roi = out[dy0:dy1, dx0:dx1].astype(np.float32)
    # Subtle ambient lighting adaptation (blend 20% of destination vs source collar luminance shift)
    dst_mean_l = float(lab[dy0:dy1, dx0:dx1, 0].mean())
    l_shift = max(-18.0, min(18.0, (dst_mean_l - float(collar_lab[0])) * 0.28))
    if abs(l_shift) > 1.5:
        plab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        plab[..., 0] = np.clip(plab[..., 0] + l_shift, 0, 255)
        patch = cv2.cvtColor(plab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    out[dy0:dy1, dx0:dx1] = np.clip(dst_roi * (1.0 - soft) + patch.astype(np.float32) * soft, 0, 255).astype(np.uint8)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[dy0:dy1, dx0:dx1] = (soft[..., 0] > 0.35).astype(np.uint8) * 255
    rad = max(0.055, min(0.115, math.hypot(nw, nh) * 0.56 / float(w)))
    return out, full_mask, round(tx / float(w), 4), round(ty / float(h), 4), round(rad, 4)


def _apply_recolor_mask(bgr: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    shift = rng.choice([55, 80, 105, 130])
    hsv2 = hsv.copy()
    hsv2[..., 0] = (hsv2[..., 0].astype(np.int16) + shift) % 180
    recol = cv2.cvtColor(hsv2, cv2.COLOR_HSV2BGR)
    out = np.clip(bgr.astype(np.float32) * (1.0 - soft) + recol.astype(np.float32) * soft, 0, 255).astype(np.uint8)
    return out, mask


def make_grid_reference(bgr_or_path: np.ndarray | str | Path) -> bytes:
    """Create a compact 720x480 JPEG with subtle 0.1-step coordinate border ticks so Vision LLMs give exact boxes."""
    bgr = _read_bgr(bgr_or_path) if not isinstance(bgr_or_path, np.ndarray) else bgr_or_path
    img = cv2.resize(bgr, (720, 480), interpolation=cv2.INTER_AREA)
    for step in range(1, 10):
        x = int(step * 72)
        y = int(step * 48)
        cv2.line(img, (x, 0), (x, 12), (0, 230, 255), 1)
        cv2.line(img, (0, y), (12, y), (0, 230, 255), 1)
        cv2.putText(img, f".{step}", (x - 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f".{step}", (4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 230, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return bytes(buf) if ok else b""


def ai_edit_photo_pair(
    source_path: str | Path,
    out_dir: Path,
    count: int = 3,
    difficulty: str = "medium",
    notes: str = "",
) -> dict[str, Any]:
    """Use Gemini or OpenAI native image-to-image editing to add/delete/alter real objects photographically."""
    import base64
    import httpx
    from .. import config

    bgr_a = crop_to_panel(_read_bgr(source_path), PANEL_W, PANEL_H)
    path_a = _write_png(out_dir / "image_a.png", bgr_a)
    png_bytes = path_a.read_bytes()

    prompt = (
        f"Create a 'Spot the Difference' puzzle version of this exact image with EXACTLY {count} clear, well-separated "
        f"visual differences (difficulty: {difficulty}). "
        "Include genuine object ADDITIONS and DELETIONS (for example: completely remove one distinct small object, "
        "add one believable new small object that matches the scene's lighting and style, and optionally flip or "
        "recolor one small detail). "
        "CRITICAL: Keep the rest of the image 100% pixel-identical — exact same camera angle, framing, lighting, "
        "colors, background, and composition. Do not add text, circles, arrows, or borders."
        + (f" Extra instruction: {notes}" if notes else "")
    )

    edited_bytes: bytes | None = None
    if config.env_is_set("GEMINI_API_KEY"):
        key = config.env("GEMINI_API_KEY")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-image:generateContent?key={key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(png_bytes).decode("ascii")}},
                ]
            }],
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }
        r = httpx.post(url, json=payload, timeout=90)
        r.raise_for_status()
        data = r.json()
        for cand in data.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    edited_bytes = base64.b64decode(inline["data"])
                    break
    elif config.env_is_set("OPENAI_API_KEY"):
        key = config.env("OPENAI_API_KEY")
        r = httpx.post(
            "https://api.openai.com/v1/images/edits",
            headers={"Authorization": f"Bearer {key}"},
            data={"model": "gpt-image-1", "prompt": prompt, "size": "1536x1024"},
            files={"image": ("image_a.png", png_bytes, "image/png")},
            timeout=120,
        )
        r.raise_for_status()
        item = (r.json().get("data") or [{}])[0]
        if item.get("b64_json"):
            edited_bytes = base64.b64decode(item["b64_json"])
    else:
        raise RuntimeError("AI Generative Edit requires GEMINI_API_KEY or OPENAI_API_KEY in Settings (or switch to 'Add & Delete objects' for free local editing).")

    if not edited_bytes:
        raise RuntimeError("The image edit model didn't return an image.")
    raw_b = out_dir / "ai_raw_b.png"
    raw_b.write_bytes(edited_bytes)
    res = detect_pair_differences(path_a, raw_b, out_dir, max_diffs=count, difficulty=difficulty)
    res["mode"] = "auto_photo"
    res["source"] = str(source_path)
    return res


def generate_photo_pair(
    source_path: str | Path,
    out_dir: Path,
    count: int = 3,
    difficulty: str = "medium",
    seed: int | None = None,
    mutation_mode: str = "add_delete",
    ai_plan: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Turn any single photo into a verified Spot-the-Difference pair by genuinely ADDING and DELETING objects!"""
    if mutation_mode == "ai_edit":
        return ai_edit_photo_pair(source_path, out_dir, count=count, difficulty=difficulty, notes=notes)

    seed = seed if seed is not None else random.randint(1000, 999999)
    rng = random.Random(seed)
    cfg = DIFFICULTIES.get(difficulty, DIFFICULTIES["medium"])
    min_delta = cfg["min_delta"]

    bgr_a = crop_to_panel(_read_bgr(source_path), PANEL_W, PANEL_H)
    bgr_b = bgr_a.copy()
    h, w = bgr_a.shape[:2]

    picked: list[dict[str, Any]] = []
    min_sep = 0.19
    occupied_uv: list[tuple[float, float]] = []

    def _far_enough(u: float, v: float) -> bool:
        return all(math.hypot(u - ou, v - ov) >= min_sep for ou, ov in occupied_uv)

    def _record(cand_b: np.ndarray, mask: np.ndarray, u: float, v: float, rad: float, kind: str, desc: str) -> bool:
        nonlocal bgr_b
        delta = _lab_delta(bgr_b, cand_b)
        inside = delta[mask > 127]
        if inside.size < 100:
            return False
        mean_d = float(inside.mean())
        if mean_d < min_delta * 0.65:
            return False
        bgr_b = cand_b
        occupied_uv.append((u, v))
        picked.append({
            "u": round(u, 4),
            "v": round(v, 4),
            "radius": round(max(0.055, min(0.115, rad * cfg["radius_scale"])), 4),
            "desc": desc,
            "kind": kind,
            "delta": round(mean_d, 1),
            "verified": True,
        })
        return True

    # ---- Stage 0: Execute Vision-LLM planned deletes & adds first (if Claude Vision planned them!)
    if isinstance(ai_plan, dict):
        # 0a. Planned object deletions
        for item in (ai_plan.get("delete") or []):
            if len(picked) >= count:
                break
            box = item.get("box") or []
            if len(box) != 4:
                continue
            x0, y0, x1, y1 = [max(0, min(lim, int(round(float(val) * lim)))) for val, lim in zip(box, (w, h, w, h))]
            u, v = ((x0 + x1) * 0.5) / w, ((y0 + y1) * 0.5) / h
            if not _far_enough(u, v):
                continue
            gmask = _grabcut_box(bgr_b, x0, y0, x1, y1)
            if gmask is None:
                continue
            res = _clean_delete_object(bgr_b, gmask, x0, y0, x1 - x0, y1 - y0)
            if res is not None:
                cand_b, cmask = res
                lbl = str(item.get("label") or "An object").strip()
                rad = math.hypot(x1 - x0, y1 - y0) * 0.56 / float(w)
                _record(cand_b, cmask, u, v, rad, "delete", f"{lbl} disappeared")

        # 0b. Planned object additions (cloning a real scene object to an empty natural spot)
        for item in (ai_plan.get("add") or []):
            if len(picked) >= count:
                break
            box = item.get("src_box") or []
            dst = item.get("dst_xy") or []
            if len(box) != 4:
                continue
            x0, y0, x1, y1 = [max(0, min(lim, int(round(float(val) * lim)))) for val, lim in zip(box, (w, h, w, h))]
            gmask = _grabcut_box(bgr_a, x0, y0, x1, y1)
            if gmask is None:
                continue
            collar_lab, _, _ = _collar_stats(bgr_a, gmask, pad=12)
            txy = (float(dst[0]), float(dst[1])) if len(dst) == 2 else None
            if txy and not _far_enough(txy[0], txy[1]):
                txy = None
            res = _clean_add_cloned_object(bgr_b, gmask, x0, y0, x1 - x0, y1 - y0, collar_lab, occupied_uv, rng, target_xy=txy)
            if res is not None:
                cand_b, dmask, du, dv, drad = res
                lbl = str(item.get("label") or "An extra object").strip()
                _record(cand_b, dmask, du, dv, drad, "add", f"{lbl} appeared")

    # ---- Stage 1: Automatic Local Object Proposals (Guarantees genuine DELETE + genuine ADD!)
    proposals = _extract_object_proposals(bgr_a, rng)
    want_deletes = max(1, (count + 1) // 2) if mutation_mode == "add_delete" else max(1, count // 2)
    want_adds = max(1, count - want_deletes) if mutation_mode == "add_delete" else max(1, count - want_deletes - (1 if count >= 3 else 0))

    # 1a. DELETE real foreground objects
    for prop in proposals:
        cur_del = sum(1 for d in picked if d["kind"] == "delete")
        if len(picked) >= count or cur_del >= want_deletes:
            break
        if not _far_enough(prop["u"], prop["v"]):
            continue
        res = _clean_delete_object(bgr_b, prop["mask"], prop["bx"], prop["by"], prop["bw"], prop["bh"])
        if res is not None:
            cand_b, cmask = res
            rad = math.hypot(prop["bw"], prop["bh"]) * 0.58 / float(w)
            _record(cand_b, cmask, prop["u"], prop["v"], rad, "delete", "An object disappeared")

    # 1b. ADD real objects into empty matching regions (prefer crisp, high-contrast recognizable objects!)
    for prop in sorted(proposals, key=lambda p: p["contrast"], reverse=True):
        cur_add = sum(1 for d in picked if d["kind"] == "add")
        if len(picked) >= count or cur_add >= want_adds:
            break
        if prop["contrast"] < 26.0:
            continue
        res = _clean_add_cloned_object(
            bgr_b, prop["mask"], prop["bx"], prop["by"], prop["bw"], prop["bh"],
            prop["collar_lab"], occupied_uv, rng,
        )
        if res is not None:
            cand_b, dmask, du, dv, drad = res
            _record(cand_b, dmask, du, dv, drad, "add", "An extra object appeared")

    # 1c. Fill any remaining slots: try more deletes/adds first, then at most 1 clean bounded recolor (if balanced or needed)
    if len(picked) < count:
        for prop in proposals:
            if len(picked) >= count:
                break
            if mutation_mode == "balanced" and sum(1 for d in picked if d["kind"] == "recolor") == 0:
                if _far_enough(prop["u"], prop["v"]):
                    cand_b, rmask = _apply_recolor_mask(bgr_b, prop["mask"], rng)
                    rad = math.hypot(prop["bw"], prop["bh"]) * 0.56 / float(w)
                    if _record(cand_b, rmask, prop["u"], prop["v"], rad, "recolor", "An object changed colour"):
                        continue
            # Try another delete
            if _far_enough(prop["u"], prop["v"]):
                res = _clean_delete_object(bgr_b, prop["mask"], prop["bx"], prop["by"], prop["bw"], prop["bh"])
                if res is not None:
                    cand_b, cmask = res
                    rad = math.hypot(prop["bw"], prop["bh"]) * 0.58 / float(w)
                    if _record(cand_b, cmask, prop["u"], prop["v"], rad, "delete", "An object disappeared"):
                        continue
            # Or try another add
            res = _clean_add_cloned_object(
                bgr_b, prop["mask"], prop["bx"], prop["by"], prop["bw"], prop["bh"],
                prop["collar_lab"], occupied_uv, rng,
            )
            if res is not None:
                cand_b, dmask, du, dv, drad = res
                _record(cand_b, dmask, du, dv, drad, "add", "An extra object appeared")

    # 1d. Last-resort fallback only if a photo is extremely uniform/monochrome
    if len(picked) < count:
        for prop in proposals:
            if len(picked) >= count:
                break
            if not _far_enough(prop["u"], prop["v"]):
                continue
            cand_b, rmask = _apply_recolor_mask(bgr_b, prop["mask"], rng)
            rad = math.hypot(prop["bw"], prop["bh"]) * 0.56 / float(w)
            _record(cand_b, rmask, prop["u"], prop["v"], rad, "recolor", "An object changed colour")

    picked.sort(key=lambda d: (round(d["v"], 1), d["u"]))
    for idx, d in enumerate(picked, 1):
        d["index"] = idx

    path_a = _write_png(out_dir / "image_a.png", bgr_a)
    path_b = _write_png(out_dir / "image_b.png", bgr_b)
    return {
        "mode": "auto_photo",
        "mutation_mode": mutation_mode,
        "source": str(source_path),
        "scene_name": Path(source_path).stem.replace("_", " ").replace("-", " ").title(),
        "seed": seed,
        "difficulty": difficulty,
        "image_a": str(path_a),
        "image_b": str(path_b),
        "differences": picked,
    }


# ---------------------------------------------------------------- Mode 3: Detect Differences From Pair
def detect_pair_differences(
    path_a_in: str | Path,
    path_b_in: str | Path,
    out_dir: Path,
    max_diffs: int = 5,
    difficulty: str = "medium",
) -> dict[str, Any]:
    """Normalize an existing Image A + Image B pair and detect every real visual difference cluster."""
    bgr_a = crop_to_panel(_read_bgr(path_a_in), PANEL_W, PANEL_H)
    bgr_b = crop_to_panel(_read_bgr(path_b_in), PANEL_W, PANEL_H)
    h, w = bgr_a.shape[:2]

    # Perceptual Lab delta + subtle blur to reject JPEG compression noise
    d_lab = _lab_delta(cv2.GaussianBlur(bgr_a, (5, 5), 0), cv2.GaussianBlur(bgr_b, (5, 5), 0))
    thresh = max(14.0, float(np.percentile(d_lab, 97.5)) * 0.45)
    thresh = min(thresh, 28.0)
    bw = (d_lab > thresh).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    raw_clusters: list[dict[str, Any]] = []
    min_area = max(90, int(w * h * 0.00018))
    max_area = int(w * h * 0.22)
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x, y, cw, ch = (int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP]),
                        int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT]))
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        strength = float(d_lab[labels == lbl].mean())
        rad = max(0.055, min(0.13, math.hypot(cw, ch) * 0.58 / float(w)))
        raw_clusters.append({
            "u": round(cx / float(w), 4),
            "v": round(cy / float(h), 4),
            "radius": round(rad, 4),
            "score": strength * math.sqrt(area),
            "desc": "Subtle difference spotted here",
            "kind": "detected",
            "verified": True,
        })

    # Merge overly close clusters and keep top `max_diffs`
    raw_clusters.sort(key=lambda c: c["score"], reverse=True)
    merged: list[dict[str, Any]] = []
    for cl in raw_clusters:
        if any(math.hypot(cl["u"] - m["u"], cl["v"] - m["v"]) < 0.11 for m in merged):
            continue
        merged.append(cl)
        if len(merged) >= max_diffs:
            break

    merged.sort(key=lambda d: (round(d["v"], 1), d["u"]))
    for idx, d in enumerate(merged, 1):
        d["index"] = idx
        d.pop("score", None)

    path_a = _write_png(out_dir / "image_a.png", bgr_a)
    path_b = _write_png(out_dir / "image_b.png", bgr_b)
    return {
        "mode": "image_pair",
        "scene_name": Path(path_a_in).stem.replace("_", " ").replace("-", " ").title(),
        "difficulty": difficulty,
        "image_a": str(path_a),
        "image_b": str(path_b),
        "differences": merged,
    }


def make_diff_collage(image_a: str | Path, image_b: str | Path, diffs: list[dict[str, Any]]) -> bytes:
    """Create a compact side-by-side JPEG showing Image A, Image B, and numbered crop markers for Vision LLMs."""
    a = cv2.resize(_read_bgr(image_a), (600, 400), interpolation=cv2.INTER_AREA)
    b = cv2.resize(_read_bgr(image_b), (600, 400), interpolation=cv2.INTER_AREA)
    for d in diffs:
        cx, cy = int(d["u"] * 600), int(d["v"] * 400)
        r = max(14, int(d.get("radius", 0.08) * 600))
        cv2.circle(b, (cx, cy), r, (92, 59, 255), 3)
        cv2.putText(b, str(d["index"]), (cx + r - 6, max(20, cy - r + 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 255), 2, cv2.LINE_AA)
    stacked = np.vstack([a, b])
    ok, buf = cv2.imencode(".jpg", stacked, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    return bytes(buf) if ok else b""
