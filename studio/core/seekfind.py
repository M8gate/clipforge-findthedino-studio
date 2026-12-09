"""Where's Tiny Dino (Seek-and-Find) engine:
1. 7 original cute Tiny Dino RGBA sprites (QPainter Bézier illustrations) + custom character auto-cutout
2. 7 ultra-dense vertical 'Where's Waldo' busy scenes (1620x2880 super-res for crisp 3.5x zoom reveals)
3. Smart hiding-spot engine for ANY user photo (surface/clutter scoring, manual placement, optional peeking occlusion,
   realistic contact shadow, ambient Lab color-temperature matching, subtle depth blur & film grain)
4. Exact clamped camera zoom-in math so the reveal zooms smoothly onto the hidden character with zero black bars.
"""
from __future__ import annotations

from functools import lru_cache
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF,
                           QRadialGradient)

from . import seekfind_worlds as SW

SEEK_W, SEEK_H = 1620, 2880  # 1.5x 9:16 vertical super-res so 3.5x reveal zooms stay razor sharp!

MASCOTS: list[tuple[str, str]] = [
    ("pip_dino", "Pip the Tiny Dino (classic green)"),
    ("shell_dino", "Sheldon the Turtle-Dino (acorn shell)"),
    ("plush_nessie", "Plushie Nessie (olive & cream)"),
    ("sparkle_dino", "Chibi Baby Dino (big glossy eyes)"),
    ("sleepy_rex", "Mochi the Sleepy T-Rex (blush & tiny arms)"),
    ("berry_stego", "Berry the Pastel Stego (pink plates & star tail)"),
    ("astro_dino", "Cosmo the Space Dino (glass helmet)"),
    ("custom", "Custom Character Image…"),
]

HERO_SCENES: list[tuple[str, str]] = [
    ("dino_jungle", "Lush Tropical Jungle"),
    ("toy_shelf", "Packed Toy & Plushie Shelf"),
    ("cozy_market", "Busy Night Lantern Market"),
    ("beach_crowd", "Sunny Beach & Umbrellas"),
    ("candy_bakery", "Bustling Pastel Bakery & Cupcakes"),
    ("space_arcade", "Retro Neon Space Arcade"),
    ("cozy_library", "Enchanted Wizard Library"),
]

SEEK_SCENES: list[tuple[str, str]] = HERO_SCENES + [(w["id"], w["name"]) for w in SW.WORLD_SPECS]
SEEK_SCENE_CATEGORIES: list[str] = list(SW.WORLD_CATEGORIES)
_HERO_SCENE_IDS: set[str] = {sid for sid, _ in HERO_SCENES}


def scene_category(scene_id: str) -> str:
    """Return the category name for any seek-and-find scene ID."""
    if scene_id in _HERO_SCENE_IDS:
        return "Featured"
    spec = SW.WORLD_BY_ID.get(scene_id)
    return str(spec["category"]) if spec is not None else "Featured"


def scenes_in_category(category: str) -> list[tuple[str, str]]:
    """Return all (scene_id, display_name) pairs in the requested category."""
    if category == "Featured":
        return list(HERO_SCENES)
    if not category or category == "All":
        return list(SEEK_SCENES)
    return [(w["id"], w["name"]) for w in SW.WORLD_SPECS if w["category"] == category]

SEEK_DIFFICULTIES: dict[str, dict[str, Any]] = {
    "easy": {"label": "Easy", "countdown": 7, "scale": 0.105, "zoom": 2.6, "peek_chance": 0.15, "blend": 0.12},
    "medium": {"label": "Medium", "countdown": 8, "scale": 0.072, "zoom": 3.2, "peek_chance": 0.35, "blend": 0.28},
    "hard": {"label": "Hard", "countdown": 9, "scale": 0.050, "zoom": 3.8, "peek_chance": 0.50, "blend": 0.42},
    "impossible": {"label": "Impossible (1%)", "countdown": 10, "scale": 0.036, "zoom": 4.4, "peek_chance": 0.65, "blend": 0.55},
}


# ---------------------------------------------------------------- cute vector Tiny Dino sprites (512x512 RGBA)
def _qimage_to_bgra(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = conv.width(), conv.height()
    arr = np.frombuffer(conv.constBits(), dtype=np.uint8).reshape(h, conv.bytesPerLine())[:, :w * 4].reshape(h, w, 4)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)


def render_mascot_bgra(mascot_id: str = "pip_dino", size: int = 512, custom_path: str = "") -> np.ndarray:
    """Return a clean, tight-cropped 512x512 BGRA sprite of the chosen mascot (or auto-cutout custom image)."""
    if mascot_id == "custom" and custom_path and Path(custom_path).exists():
        return load_custom_character_bgra(custom_path, size=size)

    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    s = size / 512.0
    p.scale(s, s)

    outline = QPen(QColor("#1A261E"), 14.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

    if mascot_id == "shell_dino":
        # Adorable pastel-mint long-neck dino with cozy brown criss-cross shell (Sheldon vibe)
        # Cute brown turtle/acorn shell on back
        shell = QPainterPath()
        shell.moveTo(118, 368)
        shell.cubicTo(105, 250, 215, 215, 286, 268)
        shell.cubicTo(298, 330, 240, 385, 118, 368)
        p.setPen(outline)
        p.setBrush(QColor("#9C6644"))
        p.drawPath(shell)
        # Shell cap knob
        p.drawEllipse(QPointF(148, 258), 28, 22)
        # Subtle criss-cross shell lines
        p.save()
        p.setClipPath(shell)
        p.setPen(QPen(QColor("#5C3A21"), 6.0))
        for k in range(-2, 6):
            p.drawLine(QPointF(90 + k * 34, 210), QPointF(210 + k * 34, 400))
            p.drawLine(QPointF(290 - k * 34, 210), QPointF(150 - k * 34, 400))
        p.restore()
        p.setPen(outline)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(shell)

        # Chubby mint-green dino body & curving neck facing right
        body = QPainterPath()
        body.moveTo(86, 396)
        body.cubicTo(126, 372, 160, 340, 232, 294)
        body.cubicTo(265, 272, 266, 224, 256, 174)
        body.cubicTo(248, 120, 286, 84, 334, 92)
        body.cubicTo(386, 100, 398, 152, 362, 180)
        body.cubicTo(346, 192, 326, 192, 316, 192)
        body.cubicTo(336, 246, 368, 296, 364, 366)
        body.cubicTo(362, 412, 334, 424, 316, 424)
        body.cubicTo(296, 424, 290, 404, 282, 404)
        body.cubicTo(234, 406, 204, 406, 190, 414)
        body.cubicTo(176, 424, 156, 422, 152, 404)
        body.cubicTo(124, 406, 98, 408, 86, 396)
        body.closeSubpath()
        g = QLinearGradient(220, 90, 280, 425)
        g.setColorAt(0.0, QColor("#C6F8B5"))
        g.setColorAt(1.0, QColor("#98E89A"))
        p.setPen(outline)
        p.setBrush(g)
        p.drawPath(body)
        # Cute dot eye & smile
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1A261E"))
        p.drawEllipse(QPointF(296, 140), 9.5, 11.0)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(299, 136), 3.0, 3.0)
        p.setBrush(QColor(255, 130, 150, 115))
        p.drawEllipse(QPointF(320, 158), 11, 6.5)

    elif mascot_id == "plush_nessie":
        # Soft olive-green & cream-belly plush Loch Ness dino with button eye
        # Back flipper
        p.setPen(QPen(QColor("#5C7331"), 8.0))
        p.setBrush(QColor("#8AA846"))
        bf = QPainterPath()
        bf.moveTo(150, 320)
        bf.cubicTo(100, 345, 92, 398, 128, 416)
        bf.cubicTo(165, 428, 185, 385, 190, 348)
        bf.closeSubpath()
        p.drawPath(bf)

        # Main plush body facing left
        body = QPainterPath()
        body.moveTo(126, 122)
        body.cubicTo(118, 72, 206, 62, 224, 120)
        body.cubicTo(238, 168, 240, 228, 248, 266)
        body.cubicTo(308, 258, 388, 294, 426, 376)
        body.cubicTo(436, 404, 402, 418, 342, 412)
        body.cubicTo(272, 434, 168, 428, 136, 384)
        body.cubicTo(122, 348, 146, 296, 156, 244)
        body.cubicTo(160, 198, 146, 174, 114, 154)
        body.cubicTo(100, 144, 112, 126, 126, 122)
        body.closeSubpath()
        g = QLinearGradient(120, 75, 410, 415)
        g.setColorAt(0.0, QColor("#B0CA5E"))
        g.setColorAt(1.0, QColor("#8AA53C"))
        p.setPen(QPen(QColor("#566A25"), 10.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(g)
        p.drawPath(body)

        # Cream plush belly & neck front
        p.save()
        p.setClipPath(body)
        belly = QPainterPath()
        belly.moveTo(100, 150)
        belly.cubicTo(155, 156, 188, 186, 198, 268)
        belly.cubicTo(214, 346, 272, 408, 296, 440)
        belly.lineTo(90, 440)
        belly.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#F7F3EA"))
        p.drawPath(belly)
        p.restore()

        # Front plush flipper
        fl = QPainterPath()
        fl.moveTo(234, 294)
        fl.cubicTo(295, 296, 336, 364, 348, 422)
        fl.cubicTo(324, 442, 272, 418, 232, 362)
        fl.closeSubpath()
        p.setPen(QPen(QColor("#566A25"), 9.0))
        p.setBrush(QColor("#99B848"))
        p.drawPath(fl)

        # Shiny black plush button eye
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#14171A"))
        p.drawEllipse(QPointF(192, 124), 14, 15)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(196, 118), 4.5, 4.5)

    elif mascot_id == "sparkle_dino":
        # Chibi baby emerald dino with giant glossy anime eyes & joyful smile
        body = QPainterPath()
        body.moveTo(64, 376)
        body.cubicTo(118, 354, 148, 296, 208, 268)
        body.cubicTo(268, 240, 286, 198, 294, 148)
        body.cubicTo(304, 78, 396, 60, 442, 118)
        body.cubicTo(476, 162, 456, 224, 394, 236)
        body.cubicTo(366, 242, 358, 268, 366, 314)
        body.cubicTo(372, 354, 384, 396, 356, 412)
        body.cubicTo(326, 426, 308, 404, 302, 382)
        body.cubicTo(286, 418, 244, 424, 228, 392)
        body.cubicTo(212, 426, 168, 434, 148, 400)
        body.cubicTo(112, 408, 72, 402, 64, 376)
        body.closeSubpath()
        g = QRadialGradient(QPointF(340, 175), 290)
        g.setColorAt(0.0, QColor("#74FF9D"))
        g.setColorAt(0.65, QColor("#2AE372"))
        g.setColorAt(1.0, QColor("#12A854"))
        p.setPen(outline)
        p.setBrush(g)
        p.drawPath(body)
        # Cute highlight sheen on head
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 90))
        p.drawEllipse(QPointF(388, 114), 32, 18)
        # Big glossy chibi eye
        p.setBrush(QColor("#151126"))
        p.drawEllipse(QPointF(362, 152), 29, 32)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(370, 141), 10, 11)
        p.drawEllipse(QPointF(352, 164), 4.5, 4.5)
        # Happy pink mouth + rosy cheek
        p.setBrush(QColor("#FF5D8F"))
        p.setPen(QPen(QColor("#1A261E"), 7.0))
        p.drawChord(QRectF(394, 176, 46, 34), 180 * 16, 180 * 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 120, 150, 110))
        p.drawEllipse(QPointF(330, 182), 14, 8)

    elif mascot_id == "sleepy_rex":
        # Mochi the Sleepy T-Rex: chubby sage-mint T-Rex with cream striped belly, tiny arms & happy sleepy eyes
        outline_med = QPen(QColor("#1A261E"), 12.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

        # Tiny rounded sage-olive back spikes along the curving spine
        p.setPen(outline_med)
        p.setBrush(QColor("#69B483"))
        for sx, sy, sang, rx, ry in (
            (156, 148, -32, 16, 21),
            (134, 206, -52, 18, 23),
            (120, 268, -64, 17, 21),
            (102, 322, -48, 14, 17),
        ):
            p.save()
            p.translate(sx, sy)
            p.rotate(sang)
            p.drawEllipse(QPointF(0, 0), rx, ry)
            p.restore()

        # Back chunky leg + far tiny stubby T-Rex arm peeking right
        p.setPen(outline)
        p.setBrush(QColor("#5DA678"))
        p.drawRoundedRect(QRectF(274, 342, 62, 84), 26, 26)
        p.save()
        p.translate(352, 246)
        p.rotate(12)
        p.setPen(outline_med)
        p.setBrush(QColor("#78C490"))
        p.drawRoundedRect(QRectF(-16, -15, 52, 30), 15, 15)
        p.restore()

        # Chubby pear-shaped mochi T-Rex body, big rounded snout & curled tail
        body = QPainterPath()
        body.moveTo(64, 336)
        body.cubicTo(88, 338, 114, 322, 128, 286)
        body.cubicTo(142, 246, 144, 188, 162, 142)
        body.cubicTo(180, 94, 236, 74, 298, 80)
        body.cubicTo(360, 86, 404, 120, 402, 164)
        body.cubicTo(400, 198, 364, 216, 324, 212)
        body.cubicTo(356, 248, 368, 304, 344, 358)
        body.cubicTo(318, 406, 224, 414, 162, 396)
        body.cubicTo(114, 382, 70, 364, 64, 336)
        body.closeSubpath()
        g = QLinearGradient(160, 80, 350, 410)
        g.setColorAt(0.0, QColor("#C2EECA"))
        g.setColorAt(0.55, QColor("#8FD6A4"))
        g.setColorAt(1.0, QColor("#64B682"))
        p.setPen(outline)
        p.setBrush(g)
        p.drawPath(body)

        # Cream striped belly clipped cleanly inside the body silhouette
        p.save()
        p.setClipPath(body)
        belly = QPainterPath()
        belly.moveTo(318, 208)
        belly.cubicTo(270, 246, 254, 316, 276, 416)
        belly.lineTo(395, 416)
        belly.lineTo(395, 208)
        belly.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFF6E3"))
        p.drawPath(belly)
        p.setClipPath(belly, Qt.ClipOperation.IntersectClip)
        p.setPen(QPen(QColor("#E3C99F"), 7.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for by in (252, 286, 320, 354):
            p.drawArc(QRectF(258, by - 14, 128, 34), 195 * 16, 150 * 16)
        p.restore()
        p.setPen(outline)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(body)

        # Front chunky leg + cute cream toes on both feet
        p.setPen(outline)
        p.setBrush(QColor("#86CE9B"))
        p.drawRoundedRect(QRectF(186, 344, 68, 86), 28, 28)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFF6E3"))
        for tx, ty in ((224, 418), (240, 418), (308, 416), (324, 416)):
            p.drawEllipse(QPointF(tx, ty), 7.5, 6.0)

        # Near tiny stubby T-Rex arm with adorable little rounded paw
        p.save()
        p.translate(298, 260)
        p.rotate(22)
        p.setPen(outline_med)
        p.setBrush(QColor("#9DE2B1"))
        p.drawRoundedRect(QRectF(-16, -15, 56, 30), 15, 15)
        p.restore()

        # Soft highlight sheen on forehead
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 92))
        p.save()
        p.translate(248, 108)
        p.rotate(-12)
        p.drawEllipse(QPointF(0, 0), 34, 15)
        p.restore()

        # Happy curved sleepy eyes (contented upward arcs), rosy cheeks & peaceful smile
        p.setPen(QPen(QColor("#1A261E"), 10.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(236, 134, 48, 36), 20 * 16, 140 * 16)
        p.drawArc(QRectF(314, 132, 42, 32), 20 * 16, 140 * 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1A261E"))
        p.drawEllipse(QPointF(374, 138), 5.5, 4.5)
        p.setBrush(QColor(255, 126, 156, 150))
        p.drawEllipse(QPointF(244, 174), 20, 12)
        p.drawEllipse(QPointF(346, 170), 18, 11)
        p.setPen(QPen(QColor("#1A261E"), 8.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(286, 162, 44, 24), 200 * 16, 140 * 16)

    elif mascot_id == "berry_stego":
        # Berry the Pastel Stego: soft turquoise/mint chubby stegosaurus with strawberry-pink plates & star tail
        outline_med = QPen(QColor("#1A261E"), 12.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

        # Strawberry-pink rounded diamond plates along arched back
        for px, py, pang, rx, ry in (
            (168, 176, -38, 28, 36),
            (224, 134, -14, 34, 46),
            (288, 126, 8, 36, 48),
            (350, 154, 34, 32, 42),
            (394, 208, 56, 25, 34),
        ):
            p.save()
            p.translate(px, py)
            p.rotate(pang)
            plate = QPainterPath()
            plate.moveTo(0, -ry)
            plate.cubicTo(rx * 0.72, -ry * 0.65, rx, -ry * 0.15, rx * 0.85, ry * 0.35)
            plate.cubicTo(rx * 0.55, ry * 0.85, -rx * 0.55, ry * 0.85, -rx * 0.85, ry * 0.35)
            plate.cubicTo(-rx, -ry * 0.15, -rx * 0.72, -ry * 0.65, 0, -ry)
            plate.closeSubpath()
            pg = QLinearGradient(0, -ry, 0, ry)
            pg.setColorAt(0.0, QColor("#FFB7D0"))
            pg.setColorAt(1.0, QColor("#FF689B"))
            p.setPen(outline_med)
            p.setBrush(pg)
            p.drawPath(plate)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 242, 248, 170))
            p.drawEllipse(QPointF(-rx * 0.22, -ry * 0.25), rx * 0.20, ry * 0.24)
            p.restore()

        # Cute strawberry-pink tail spikes + golden star charm at tail tip
        for sx, sy, sang in ((414, 272, 24), (432, 294, 48)):
            p.save()
            p.translate(sx, sy)
            p.rotate(sang)
            sp = QPainterPath()
            sp.moveTo(0, -34)
            sp.cubicTo(14, -16, 16, 12, 0, 16)
            sp.cubicTo(-16, 12, -14, -16, 0, -34)
            sp.closeSubpath()
            p.setPen(QPen(QColor("#1A261E"), 10.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(QColor("#FF82AD"))
            p.drawPath(sp)
            p.restore()

        # Back legs
        p.setPen(outline)
        p.setBrush(QColor("#3DB3A2"))
        p.drawRoundedRect(QRectF(176, 336, 52, 78), 22, 22)
        p.drawRoundedRect(QRectF(302, 336, 52, 78), 22, 22)

        # Chubby pastel turquoise-mint stego body facing left
        body = QPainterPath()
        body.moveTo(64, 268)
        body.cubicTo(58, 220, 96, 184, 152, 192)
        body.cubicTo(204, 144, 318, 144, 376, 212)
        body.cubicTo(404, 248, 424, 286, 444, 296)
        body.cubicTo(426, 338, 382, 358, 344, 366)
        body.cubicTo(286, 386, 206, 386, 156, 356)
        body.cubicTo(130, 338, 114, 316, 90, 312)
        body.cubicTo(68, 308, 66, 290, 64, 268)
        body.closeSubpath()
        g = QLinearGradient(120, 145, 340, 395)
        g.setColorAt(0.0, QColor("#B2FCF2"))
        g.setColorAt(0.55, QColor("#6FE2D0"))
        g.setColorAt(1.0, QColor("#45C2B1"))
        p.setPen(outline)
        p.setBrush(g)
        p.drawPath(body)

        # Soft cream-mint tummy highlight & tiny berry polka dots clipped to body
        p.save()
        p.setClipPath(body)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(235, 255, 250, 180))
        p.drawEllipse(QPointF(260, 366), 92, 42)
        p.setBrush(QColor(255, 146, 184, 215))
        p.drawEllipse(QPointF(302, 248), 11, 11)
        p.drawEllipse(QPointF(328, 268), 8.5, 8.5)
        p.drawEllipse(QPointF(282, 272), 7.0, 7.0)
        p.restore()
        p.setPen(outline)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(body)

        # Star charm on tail tip (plump 5-point star)
        star_pts: list[QPointF] = []
        scx, scy = 448.0, 298.0
        for k in range(10):
            ang = math.radians(k * 36 - 90)
            rad = 30.0 if k % 2 == 0 else 15.0
            star_pts.append(QPointF(scx + math.cos(ang) * rad, scy + math.sin(ang) * rad))
        p.setPen(QPen(QColor("#1A261E"), 9.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        sg = QRadialGradient(QPointF(scx - 6, scy - 6), 32)
        sg.setColorAt(0.0, QColor("#FFF59D"))
        sg.setColorAt(0.65, QColor("#FFD54F"))
        sg.setColorAt(1.0, QColor("#F59E0B"))
        p.setBrush(sg)
        p.drawPolygon(QPolygonF(star_pts))

        # Front stubby legs with cute cream toes
        p.setPen(outline)
        p.setBrush(QColor("#6AE0CE"))
        p.drawRoundedRect(QRectF(196, 342, 56, 82), 24, 24)
        p.drawRoundedRect(QRectF(320, 340, 56, 84), 24, 24)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#F2FFF9"))
        for lx in (206, 222, 330, 346):
            p.drawEllipse(QPointF(lx, 414), 7.0, 6.0)

        # Glossy eye, strawberry blush, forehead sheen & cute smile
        p.setBrush(QColor(255, 255, 255, 115))
        p.drawEllipse(QPointF(114, 217), 18, 9)
        p.setBrush(QColor("#171626"))
        p.drawEllipse(QPointF(114, 244), 17, 19)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(120, 237), 6.0, 6.5)
        p.drawEllipse(QPointF(108, 251), 3.0, 3.0)
        p.setBrush(QColor(255, 112, 152, 155))
        p.drawEllipse(QPointF(134, 272), 15, 9)
        p.setPen(QPen(QColor("#1A261E"), 7.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(72, 268, 36, 20), 210 * 16, 125 * 16)

    elif mascot_id == "astro_dino":
        # Cosmo the Space Dino: tiny green dino inside a glossy translucent glass bubble astronaut helmet
        outline_med = QPen(QColor("#1A261E"), 11.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

        # Mini white & cyan space backpack peeking behind left back
        p.setPen(outline_med)
        pack_g = QLinearGradient(126, 260, 200, 372)
        pack_g.setColorAt(0.0, QColor("#F8FAFC"))
        pack_g.setColorAt(1.0, QColor("#CBD5E1"))
        p.setBrush(pack_g)
        p.drawRoundedRect(QRectF(124, 262, 74, 108), 22, 22)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#38BDF8"))
        p.drawRoundedRect(QRectF(132, 294, 48, 16), 6, 6)
        p.setBrush(QColor("#F43F5E"))
        p.drawEllipse(QPointF(146, 280), 6.5, 6.5)

        # Back hemisphere of the translucent glass bubble helmet (behind head)
        helm_cx, helm_cy, helm_r = 256.0, 178.0, 126.0
        bg_glass = QRadialGradient(QPointF(helm_cx - 26, helm_cy - 32), helm_r * 1.15)
        bg_glass.setColorAt(0.0, QColor(230, 250, 255, 88))
        bg_glass.setColorAt(0.75, QColor(152, 226, 255, 62))
        bg_glass.setColorAt(1.0, QColor(102, 204, 255, 118))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg_glass)
        p.drawEllipse(QPointF(helm_cx, helm_cy), helm_r, helm_r)

        # Cute curved green dino tail swinging out lower-left
        tail = QPainterPath()
        tail.moveTo(192, 326)
        tail.cubicTo(148, 326, 112, 348, 92, 376)
        tail.cubicTo(122, 396, 164, 386, 198, 368)
        tail.closeSubpath()
        p.setPen(outline_med)
        p.setBrush(QColor("#48CA6E"))
        p.drawPath(tail)

        # Back leg + white space boot
        p.setBrush(QColor("#43BF67"))
        p.drawRoundedRect(QRectF(274, 356, 54, 72), 22, 22)
        p.setBrush(QColor("#F8FAFC"))
        p.drawRoundedRect(QRectF(272, 396, 64, 36), 16, 16)

        # Plump green space-dino torso + cute stubby arms
        p.save()
        p.translate(334, 312)
        p.rotate(-22)
        p.setBrush(QColor("#5ED87A"))
        p.drawRoundedRect(QRectF(-12, -16, 52, 32), 15, 15)
        p.restore()

        torso = QPainterPath()
        torso.moveTo(186, 276)
        torso.cubicTo(170, 322, 176, 392, 224, 404)
        torso.cubicTo(272, 414, 328, 398, 336, 350)
        torso.cubicTo(342, 312, 334, 286, 320, 272)
        torso.closeSubpath()
        tg = QLinearGradient(180, 272, 332, 408)
        tg.setColorAt(0.0, QColor("#7FF289"))
        tg.setColorAt(1.0, QColor("#36C462"))
        p.setPen(outline)
        p.setBrush(tg)
        p.drawPath(torso)

        # Soft cream tummy accent + tiny golden cosmic star badge
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(235, 255, 228, 175))
        p.drawEllipse(QPointF(264, 352), 44, 30)
        p.setBrush(QColor("#FACC15"))
        p.drawEllipse(QPointF(268, 332), 9, 9)

        # Front stubby leg + crisp white space boot with cyan accent band
        p.setPen(outline)
        p.setBrush(QColor("#6AE27D"))
        p.drawRoundedRect(QRectF(196, 360, 56, 72), 22, 22)
        p.setBrush(QColor("#F8FAFC"))
        p.drawRoundedRect(QRectF(194, 400, 66, 36), 16, 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#38BDF8"))
        p.drawRoundedRect(QRectF(204, 406, 46, 8), 4, 4)
        p.drawRoundedRect(QRectF(282, 402, 44, 8), 4, 4)

        # Near tiny arm reaching cheerfully
        p.save()
        p.translate(182, 316)
        p.rotate(24)
        p.setPen(outline_med)
        p.setBrush(QColor("#74E882"))
        p.drawRoundedRect(QRectF(-34, -16, 52, 32), 15, 15)
        p.restore()

        # Cute green dino head nestled inside the glass bubble helmet
        p.setPen(QPen(QColor("#1A261E"), 9.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(QColor("#5ED878"))
        for cx, cy, cr in ((214, 114, 14), (244, 102, 16), (276, 106, 14)):
            p.drawEllipse(QPointF(cx, cy), cr, cr)

        head = QPainterPath()
        head.moveTo(182, 190)
        head.cubicTo(176, 132, 218, 104, 268, 108)
        head.cubicTo(318, 112, 344, 146, 338, 192)
        head.cubicTo(334, 232, 300, 254, 258, 254)
        head.cubicTo(212, 254, 186, 230, 182, 190)
        head.closeSubpath()
        hg = QLinearGradient(190, 106, 330, 254)
        hg.setColorAt(0.0, QColor("#8AF792"))
        hg.setColorAt(1.0, QColor("#3FD16B"))
        p.setPen(outline_med)
        p.setBrush(hg)
        p.drawPath(head)

        # Expressive big glossy eyes, rosy cheeks & joyful smile inside helmet
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#151424"))
        p.drawEllipse(QPointF(238, 174), 14, 16)
        p.drawEllipse(QPointF(298, 174), 14, 16)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(242, 168), 5.2, 5.2)
        p.drawEllipse(QPointF(302, 168), 5.2, 5.2)
        p.drawEllipse(QPointF(233, 180), 2.5, 2.5)
        p.drawEllipse(QPointF(293, 180), 2.5, 2.5)
        p.setBrush(QColor(255, 118, 162, 200))
        p.drawEllipse(QPointF(216, 198), 14, 8.5)
        p.drawEllipse(QPointF(316, 198), 14, 8.5)
        p.setBrush(QColor("#FF6B96"))
        p.setPen(QPen(QColor("#1A261E"), 6.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawChord(QRectF(252, 194, 34, 22), 180 * 16, 180 * 16)

        # Front translucent glass bubble helmet overlay + crisp glossy reflection arc!
        fg_glass = QRadialGradient(QPointF(helm_cx, helm_cy), helm_r)
        fg_glass.setColorAt(0.0, QColor(255, 255, 255, 0))
        fg_glass.setColorAt(0.72, QColor(200, 242, 255, 22))
        fg_glass.setColorAt(0.90, QColor(172, 234, 255, 96))
        fg_glass.setColorAt(1.0, QColor(235, 252, 255, 168))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fg_glass)
        p.drawEllipse(QPointF(helm_cx, helm_cy), helm_r, helm_r)

        # Crisp white specular reflection arc + highlight pill on upper-left dome
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 232), 14.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(QRectF(helm_cx - 104, helm_cy - 104, 208, 208), 112 * 16, 46 * 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 220))
        p.drawEllipse(QPointF(helm_cx - 92, helm_cy - 16), 7.5, 7.5)
        # Subtle lower-right cyan rim bounce
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(186, 242, 255, 155), 7.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(QRectF(helm_cx - 104, helm_cy - 104, 208, 208), 296 * 16, 36 * 16)

        # Luminous inner glass rim + crisp outer helmet contour
        p.setPen(QPen(QColor(235, 252, 255, 195), 4.0))
        p.drawEllipse(QPointF(helm_cx, helm_cy), helm_r - 5, helm_r - 5)
        p.setPen(QPen(QColor("#1A261E"), 11.0))
        p.drawEllipse(QPointF(helm_cx, helm_cy), helm_r, helm_r)

        # Crisp white astronaut collar ring anchoring the bubble helmet to the neck
        collar_g = QLinearGradient(166, 258, 166, 300)
        collar_g.setColorAt(0.0, QColor("#FFFFFF"))
        collar_g.setColorAt(0.55, QColor("#E2E8F0"))
        collar_g.setColorAt(1.0, QColor("#CBD5E1"))
        p.setPen(outline_med)
        p.setBrush(collar_g)
        p.drawRoundedRect(QRectF(166, 258, 180, 38), 19, 19)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#38BDF8"))
        p.drawEllipse(QPointF(240, 277), 6.5, 6.5)
        p.setBrush(QColor("#FACC15"))
        p.drawEllipse(QPointF(272, 277), 6.5, 6.5)

    else:
        # "pip_dino": Classic adorable chubby green long-neck tiny dino (facing left, clear readable silhouette!)
        # Back legs
        p.setPen(outline)
        p.setBrush(QColor("#4FB864"))
        p.drawRoundedRect(QRectF(176, 328, 52, 82), 20, 20)
        p.drawRoundedRect(QRectF(294, 328, 52, 82), 20, 20)

        # Cute chubby body + tall neck + smiling head + curved tail
        body = QPainterPath()
        body.moveTo(432, 316)
        body.cubicTo(408, 376, 366, 392, 318, 386)
        body.cubicTo(254, 396, 182, 392, 162, 356)
        body.cubicTo(150, 316, 160, 236, 160, 184)
        body.cubicTo(120, 192, 82, 172, 84, 134)
        body.cubicTo(86, 94, 136, 76, 184, 86)
        body.cubicTo(222, 94, 232, 134, 224, 184)
        body.cubicTo(220, 224, 224, 256, 242, 260)
        body.cubicTo(286, 236, 350, 248, 376, 294)
        body.cubicTo(396, 328, 418, 326, 432, 316)
        body.closeSubpath()
        g = QLinearGradient(120, 80, 380, 400)
        g.setColorAt(0.0, QColor("#7CE882"))
        g.setColorAt(1.0, QColor("#4BC967"))
        p.setPen(outline)
        p.setBrush(g)
        p.drawPath(body)

        # Front stubby legs with cute little white toes
        p.setBrush(QColor("#6AE07A"))
        p.drawRoundedRect(QRectF(192, 338, 54, 84), 22, 22)
        p.drawRoundedRect(QRectF(312, 336, 54, 86), 22, 22)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#E9FFE8"))
        for lx in (202, 218, 322, 338):
            p.drawEllipse(QPointF(lx, 412), 7, 6)

        # Soft cream tummy accent
        p.setBrush(QColor(235, 255, 224, 160))
        p.drawEllipse(QPointF(264, 344), 48, 22)

        # Cute eyes, glossy catchlight, rosy cheek & smile
        p.setBrush(QColor("#1A261E"))
        p.drawEllipse(QPointF(132, 128), 11, 13)
        p.drawEllipse(QPointF(174, 128), 11, 13)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QPointF(135, 124), 4, 4)
        p.drawEllipse(QPointF(177, 124), 4, 4)
        p.setBrush(QColor(255, 128, 150, 125))
        p.drawEllipse(QPointF(186, 150), 12, 7)
        p.setPen(QPen(QColor("#1A261E"), 8.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(110, 142, 54, 28), 210 * 16, 125 * 16)

    p.end()
    bgra = _qimage_to_bgra(img)
    return _tight_crop_bgra(bgra, pad=8)


def _tight_crop_bgra(bgra: np.ndarray, pad: int = 8) -> np.ndarray:
    ys, xs = np.where(bgra[..., 3] > 18)
    if ys.size == 0:
        return bgra
    h, w = bgra.shape[:2]
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    return bgra[y0:y1, x0:x1].copy()


def load_custom_character_bgra(path: str | Path, size: int = 512) -> np.ndarray:
    """Load any PNG/JPG/WebP mascot image and cleanly remove white/solid background if it lacks transparency."""
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Couldn't read character image: {path}")
    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)

    if raw.shape[2] == 4 and int((raw[..., 3] < 240).sum()) > raw.shape[0] * raw.shape[1] * 0.05:
        bgra = raw
    else:
        bgr = raw[..., :3]
        h, w = bgr.shape[:2]
        # Corner-seeded flood-fill to strip solid/white/pastel sticker backgrounds cleanly
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        corners = np.array([lab[2, 2], lab[2, w - 3], lab[h - 3, 2], lab[h - 3, w - 3]])
        bg_ref = np.median(corners, axis=0)
        dist = np.sqrt(np.sum((lab - bg_ref) ** 2, axis=2))
        bg_cand = (dist < 22.0).astype(np.uint8)
        n_lbl, labels = cv2.connectedComponents(bg_cand, connectivity=4)
        border_lbls = set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) | set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())
        border_lbls.discard(0)
        is_bg = np.isin(labels, list(border_lbls))
        alpha = np.where(is_bg, 0, 255).astype(np.uint8)
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
        bgra = np.dstack([bgr, alpha])

    bgra = _tight_crop_bgra(bgra, pad=6)
    h, w = bgra.shape[:2]
    sc = min(size / float(max(1, w)), size / float(max(1, h)))
    if sc < 1.0:
        bgra = cv2.resize(bgra, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
    return bgra


def save_bgra_png(bgra: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError(f"Couldn't save PNG: {path}")
    buf.tofile(str(path))
    return path


def _bgra_to_centered_qimage(bgra: np.ndarray, size: int, pad_ratio: float = 0.06) -> QImage:
    """Convert a tight-cropped BGRA sprite into a centered, padded square `size x size` RGBA QImage."""
    size = max(16, int(size))
    pad = max(2, int(round(size * pad_ratio)))
    inner = max(8, size - 2 * pad)
    sh, sw = bgra.shape[:2]
    scale = min(inner / float(max(1, sw)), inner / float(max(1, sh)))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(bgra, (nw, nh), interpolation=interp)
    rgba = cv2.cvtColor(resized, cv2.COLOR_BGRA2RGBA)
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = rgba
    qimg = QImage(canvas.data, size, size, size * 4, QImage.Format.Format_RGBA8888)
    return qimg.copy()


@lru_cache(maxsize=64)
def _cached_mascot_qimage(mascot_id: str, size: int) -> QImage:
    bgra = render_mascot_bgra(mascot_id, size=max(256, int(size) * 2))
    return _bgra_to_centered_qimage(bgra, size=size)


def render_mascot_qimage(mascot_id: str, size: int = 96, custom_path: str = "") -> QImage:
    """Return a crisp, centered `size x size` QImage thumbnail for any mascot (LRU-cached for built-ins)."""
    size = max(16, int(size))
    if mascot_id == "custom" and custom_path and Path(custom_path).exists():
        bgra = load_custom_character_bgra(custom_path, size=max(256, size * 2))
        return _bgra_to_centered_qimage(bgra, size=size)
    key = mascot_id if mascot_id != "custom" else "pip_dino"
    return _cached_mascot_qimage(key, size)


# ---------------------------------------------------------------- Busy "Where's Waldo" Vertical Scenes (1620x2880)
def _render_busy_scene_bgr(scene_id: str, seed: int) -> np.ndarray:
    """Render an ultra-dense, colourful 1620x2880 vertical seek-and-find scene packed with decoys."""
    if scene_id in SW.WORLD_BY_ID:
        return SW.render_world_bgr(scene_id, seed, SEEK_W, SEEK_H)
    rng = random.Random(seed)
    W, H = SEEK_W, SEEK_H
    img = QImage(W, H, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if scene_id == "toy_shelf":
        # Cozy wooden toy shop shelves overflowing with 90+ cute colourful toys, plushies & blocks
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#3A251A"))
        g.setColorAt(1.0, QColor("#24150E"))
        p.fillRect(0, 0, W, H, g)
        # Warm wallpaper back panels
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2E1D14"))
        p.drawRect(QRectF(45, 0, W - 90, H))

        shelf_ys = [460, 860, 1260, 1660, 2060, 2460]
        toy_cols = ["#EF4444", "#F59E0B", "#10B981", "#22C55E", "#3B82F6", "#A855F7", "#EC4899", "#14B8A6", "#84CC16", "#FDE047"]
        for sy in shelf_ys:
            # Draw 12-16 packed toys resting on this shelf
            x = 75.0
            while x < W - 125:
                kind = rng.choice(["bear", "blocks", "books", "plant", "duck", "robot", "ball", "cactus", "rocket", "jar"])
                col = QColor(rng.choice(toy_cols))
                col2 = QColor(rng.choice(toy_cols))
                tw = rng.uniform(76, 135)
                th = rng.uniform(95, 195)
                y0 = sy - th
                p.setPen(QPen(QColor("#1A130F"), 4.5))
                if kind == "bear":
                    p.setBrush(col)
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - th * 0.34), tw * 0.40, th * 0.36)
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - th * 0.72), tw * 0.30, tw * 0.28)
                    p.drawEllipse(QPointF(x + tw * 0.28, sy - th * 0.90), tw * 0.12, tw * 0.12)
                    p.drawEllipse(QPointF(x + tw * 0.72, sy - th * 0.90), tw * 0.12, tw * 0.12)
                    p.setBrush(QColor("#FEF3C7"))
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - th * 0.34), tw * 0.20, th * 0.18)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#111827"))
                    p.drawEllipse(QPointF(x + tw * 0.42, sy - th * 0.74), 4.5, 4.5)
                    p.drawEllipse(QPointF(x + tw * 0.58, sy - th * 0.74), 4.5, 4.5)
                elif kind == "blocks":
                    b_s = min(68.0, tw * 0.75)
                    p.setBrush(col)
                    p.drawRoundedRect(QRectF(x, sy - b_s, b_s, b_s), 8, 8)
                    p.setBrush(col2)
                    p.drawRoundedRect(QRectF(x + 8, sy - b_s * 1.95, b_s * 0.85, b_s * 0.95), 8, 8)
                    p.setBrush(QColor(rng.choice(toy_cols)))
                    p.drawPolygon(QPolygonF([QPointF(x + 12, sy - b_s * 1.95), QPointF(x + b_s * 0.9, sy - b_s * 1.95),
                                             QPointF(x + b_s * 0.52, sy - b_s * 2.65)]))
                elif kind == "books":
                    bx = x
                    for _ in range(rng.randint(3, 5)):
                        bw = rng.uniform(22, 34)
                        bh = rng.uniform(115, 200)
                        p.setBrush(QColor(rng.choice(toy_cols)))
                        p.drawRoundedRect(QRectF(bx, sy - bh, bw, bh), 4, 4)
                        bx += bw + 2
                    tw = max(tw, bx - x)
                elif kind in ("plant", "cactus"):
                    p.setBrush(QColor("#C2410C"))
                    p.drawPolygon(QPolygonF([QPointF(x + 12, sy - 64), QPointF(x + tw - 12, sy - 64),
                                             QPointF(x + tw - 20, sy), QPointF(x + 20, sy)]))
                    p.setBrush(QColor("#22C55E" if kind == "cactus" else "#16A34A"))
                    if kind == "cactus":
                        p.drawRoundedRect(QRectF(x + tw * 0.34, sy - 160, tw * 0.32, 100), 18, 18)
                        p.drawRoundedRect(QRectF(x + tw * 0.14, sy - 130, tw * 0.24, 48), 12, 12)
                        p.drawRoundedRect(QRectF(x + tw * 0.62, sy - 140, tw * 0.24, 52), 12, 12)
                    else:
                        for ang in (-42, -18, 10, 38):
                            p.save()
                            p.translate(x + tw * 0.5, sy - 64)
                            p.rotate(ang)
                            p.drawEllipse(QPointF(0, -48), 16, 48)
                            p.restore()
                elif kind == "robot":
                    p.setBrush(QColor("#64748B"))
                    p.drawRoundedRect(QRectF(x + 12, sy - 120, tw - 24, 96), 10, 10)
                    p.setBrush(col)
                    p.drawRoundedRect(QRectF(x + 20, sy - 180, tw - 40, 58), 12, 12)
                    p.setBrush(QColor("#FFE600"))
                    p.drawEllipse(QPointF(x + tw * 0.40, sy - 152), 8, 8)
                    p.drawEllipse(QPointF(x + tw * 0.60, sy - 152), 8, 8)
                elif kind == "duck":
                    p.setBrush(QColor("#FACC15" if rng.random() < 0.7 else "#86EFAC"))
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - 38), tw * 0.42, 36)
                    p.drawEllipse(QPointF(x + tw * 0.36, sy - 80), tw * 0.26, 28)
                    p.setBrush(QColor("#F97316"))
                    p.drawEllipse(QPointF(x + tw * 0.14, sy - 76), 14, 8)
                elif kind == "rocket":
                    p.setBrush(QColor("#F8FAFC"))
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - 102), tw * 0.26, 86)
                    p.setBrush(col)
                    p.drawPolygon(QPolygonF([QPointF(x + tw * 0.24, sy - 50), QPointF(x + tw * 0.10, sy), QPointF(x + tw * 0.36, sy - 18)]))
                    p.drawPolygon(QPolygonF([QPointF(x + tw * 0.76, sy - 50), QPointF(x + tw * 0.90, sy), QPointF(x + tw * 0.64, sy - 18)]))
                    p.setBrush(QColor("#38BDF8"))
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - 115), 14, 14)
                else:
                    p.setBrush(col)
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - tw * 0.45), tw * 0.45, tw * 0.45)
                    p.setBrush(col2)
                    p.drawEllipse(QPointF(x + tw * 0.5, sy - tw * 0.45), tw * 0.18, tw * 0.18)
                x += tw + rng.uniform(6, 22)

            # Wooden shelf plank
            p.setPen(QPen(QColor("#1A0F0A"), 4))
            sg = QLinearGradient(0, sy, 0, sy + 42)
            sg.setColorAt(0.0, QColor("#8D5B3C"))
            sg.setColorAt(1.0, QColor("#5C3720"))
            p.setBrush(sg)
            p.drawRect(QRectF(25, sy, W - 50, 40))

    elif scene_id == "cozy_market":
        # Busy glowing night street market packed with hanging lanterns, stalls, crates & roofs
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#0E122B"))
        g.setColorAt(0.5, QColor("#1D193E"))
        g.setColorAt(1.0, QColor("#141526"))
        p.fillRect(0, 0, W, H, g)

        # Cobblestone market floor grid
        p.setPen(QPen(QColor(255, 255, 255, 16), 2))
        for y in range(280, H, 76):
            p.drawLine(0, y, W, y)
        for x in range(0, W, 110):
            p.drawLine(x, 280, x, H)

        stall_cols = ["#EF4444", "#F59E0B", "#10B981", "#3B82F6", "#EC4899", "#8B5CF6", "#14B8A6", "#84CC16"]
        for row_y in (420, 880, 1340, 1800, 2260):
            # Market stalls row
            for sx in (60, 440, 820, 1200):
                sw, sh = 340, 320
                p.setPen(QPen(QColor("#0B0D18"), 4))
                p.setBrush(QColor("#27233B"))
                p.drawRoundedRect(QRectF(sx, row_y, sw, sh), 12, 12)
                # Striped awning
                c1, c2 = QColor(rng.choice(stall_cols)), QColor("#F8FAFC")
                for i in range(6):
                    p.setBrush(c1 if i % 2 == 0 else c2)
                    p.drawRect(QRectF(sx + i * (sw / 6), row_y, sw / 6 + 1, 66))
                # Packed goods crates / bowls / plants on counter
                p.setBrush(QColor("#78350F"))
                p.drawRect(QRectF(sx + 16, row_y + 190, sw - 32, 112))
                for k in range(5):
                    gx = sx + 32 + k * 58
                    gy = row_y + 168
                    p.setBrush(QColor(rng.choice(stall_cols)))
                    if rng.random() < 0.5:
                        p.drawEllipse(QPointF(gx + 18, gy), 22, 18)
                    else:
                        p.drawRoundedRect(QRectF(gx, gy - 22, 38, 42), 8, 8)
            # Glowing string lanterns draped across market alley
            p.setPen(QPen(QColor("#475569"), 3))
            p.drawLine(0, row_y - 38, W, row_y - 38)
            for lx in range(70, W, 115):
                lc = QColor(rng.choice(["#FFE600", "#FF5D8F", "#38BDF8", "#4ADE80", "#FB923C"]))
                rg = QRadialGradient(QPointF(lx, row_y - 18), 54)
                c_g = QColor(lc)
                c_g.setAlpha(110)
                rg.setColorAt(0.0, c_g)
                rg.setColorAt(1.0, QColor(0, 0, 0, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(rg)
                p.drawEllipse(QPointF(lx, row_y - 18), 54, 54)
                p.setPen(QPen(QColor("#0F172A"), 3))
                p.setBrush(lc)
                p.drawEllipse(QPointF(lx, row_y - 18), 22, 26)

    elif scene_id == "beach_crowd":
        # Sunny golden beach & turquoise ocean packed with 70+ umbrellas, towels, surfboards, shells & balls
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#0284C7"))
        g.setColorAt(0.24, QColor("#38BDF8"))
        g.setColorAt(0.29, QColor("#E0F2FE"))
        g.setColorAt(0.34, QColor("#FDE68A"))
        g.setColorAt(1.0, QColor("#F59E0B"))
        p.fillRect(0, 0, W, H, g)

        # Boats & waves in water
        p.setPen(QPen(QColor(255, 255, 255, 160), 6))
        for wy in (160, 320, 520, 740):
            for wx in range(40, W, 240):
                p.drawArc(QRectF(wx, wy, 180, 40), 0, 180 * 16)

        pal = ["#EF4444", "#F97316", "#22C55E", "#3B82F6", "#EC4899", "#A855F7", "#14B8A6", "#84CC16", "#FACC15"]
        # Towels, sandcastles, coolers, surfboards, crabs, palm fronds & umbrellas across the sand
        for _ in range(38):
            tx, ty = rng.uniform(70, W - 180), rng.uniform(960, H - 220)
            p.save()
            p.translate(tx, ty)
            p.rotate(rng.uniform(-18, 18))
            p.setPen(QPen(QColor("#78350F"), 3))
            p.setBrush(QColor(rng.choice(pal)))
            p.drawRoundedRect(QRectF(0, 0, rng.uniform(86, 130), rng.uniform(140, 210)), 10, 10)
            p.setBrush(QColor("#FFFFFF"))
            p.drawRect(QRectF(0, 32, 86, 16))
            p.restore()
        # Beach balls, starfish, green palm bushes & surfboards
        for _ in range(42):
            bx, by = rng.uniform(60, W - 60), rng.uniform(920, H - 140)
            r = rng.uniform(22, 48)
            p.setPen(QPen(QColor("#1E293B"), 4))
            p.setBrush(QColor(rng.choice(pal)))
            p.drawEllipse(QPointF(bx, by), r, r)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(QPointF(bx, by), r * 0.38, r * 0.38)
        # Overhead colourful beach umbrellas (classic Where's Waldo look!)
        for _ in range(28):
            ux, uy = rng.uniform(100, W - 100), rng.uniform(960, H - 200)
            ur = rng.uniform(76, 128)
            c1, c2 = QColor(rng.choice(pal)), QColor("#FFFFFF")
            # Drop shadow
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(120, 53, 15, 75))
            p.drawEllipse(QPointF(ux + 18, uy + 22), ur, ur)
            p.setPen(QPen(QColor("#1E293B"), 4))
            for k in range(8):
                p.setBrush(c1 if k % 2 == 0 else c2)
                p.drawPie(QRectF(ux - ur, uy - ur, ur * 2, ur * 2), k * 45 * 16, 45 * 16)
            p.setBrush(QColor("#FDE047"))
            p.drawEllipse(QPointF(ux, uy), 10, 10)

    elif scene_id == "candy_bakery":
        # Bustling Pastel Bakery & Cupcakes: 7 packed tiers, 110+ pastries, mint/green icing decoys & bunting!
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#FFF7F0"))
        g.setColorAt(0.45, QColor("#FDE4E8"))
        g.setColorAt(1.0, QColor("#F9D2DC"))
        p.fillRect(0, 0, W, H, g)

        # Delicate pastel bakery wallpaper stripes
        p.setPen(Qt.PenStyle.NoPen)
        for sx in range(0, W, 88):
            p.setBrush(QColor(255, 255, 255, 68))
            p.drawRect(QRectF(sx, 0, 44, H))
            p.setBrush(QColor(244, 162, 184, 34))
            p.drawRect(QRectF(sx + 44, 0, 44, H))

        # Top scalloped pink-and-cream bakery awning
        scallop_w = 108.0
        for i in range(int(W / scallop_w) + 1):
            p.setPen(QPen(QColor("#7C3F4D"), 3.5))
            p.setBrush(QColor("#FDA4AF") if i % 2 == 0 else QColor("#FFFBEB"))
            p.drawRect(QRectF(i * scallop_w, 0, scallop_w, 72))
            p.drawPie(QRectF(i * scallop_w, 34, scallop_w, 76), 180 * 16, 180 * 16)

        # Scattered subtle sugar-confetti sparkles on wallpaper
        confetti_cols = ["#F9A8D4", "#6EE7B7", "#FDE047", "#93C5FD", "#C4B5FD", "#86EFAC"]
        p.setPen(Qt.PenStyle.NoPen)
        for _ in range(95):
            p.setBrush(QColor(rng.choice(confetti_cols)))
            p.drawEllipse(QPointF(rng.uniform(30, W - 30), rng.uniform(110, H - 40)), rng.uniform(3, 6), rng.uniform(3, 6))

        # 7 ultra-dense pastel bakery shelves overflowing with cupcakes, macarons, croissants, donuts & candy jars
        icing_cols = [
            "#F472B6", "#FB7185", "#4ADE80", "#6EE7B7", "#86EFAC",  # lots of mint/pistachio green decoys!
            "#FDE047", "#C084FC", "#7DD3FC", "#FDBA74", "#34D399", "#F9A8D4",
        ]
        liner_cols = ["#FDA4AF", "#A7F3D0", "#FDE68A", "#BFDBFE", "#DDD6FE", "#FED7AA", "#FFFFFF"]
        sprinkle_cols = ["#EF4444", "#22C55E", "#3B82F6", "#FACC15", "#EC4899", "#FFFFFF", "#A855F7"]
        bakery_pen = QPen(QColor("#4A2C2A"), 3.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

        shelf_ys = [420, 750, 1080, 1410, 1740, 2070, 2400, 2730]
        for sy in shelf_ys:
            # Soft warm shadow band directly above shelf for cozy depth
            sh_g = QLinearGradient(0, sy - 70, 0, sy)
            sh_g.setColorAt(0.0, QColor(124, 63, 77, 0))
            sh_g.setColorAt(1.0, QColor(124, 63, 77, 42))
            p.setPen(Qt.PenStyle.NoPen)
            p.fillRect(QRectF(24, sy - 70, W - 48, 70), sh_g)

            x = 46.0
            while x < W - 115:
                roll = rng.random()
                p.setPen(bakery_pen)
                if roll < 0.34:
                    # Frosted swirled cupcake with pleated liner, sprinkles & glossy cherry!
                    cw = rng.uniform(74, 96)
                    lh = rng.uniform(44, 58)
                    ic = QColor(rng.choice(icing_cols))
                    lc = QColor(rng.choice(liner_cols))
                    cx = x + cw * 0.5
                    # Pleated paper liner
                    p.setBrush(lc)
                    p.drawPolygon(QPolygonF([
                        QPointF(x + 8, sy - lh), QPointF(x + cw - 8, sy - lh),
                        QPointF(x + cw - 18, sy), QPointF(x + 18, sy),
                    ]))
                    p.setPen(QPen(QColor(74, 44, 42, 95), 2.2))
                    for k in (0.3, 0.5, 0.7):
                        p.drawLine(QPointF(x + 10 + (cw - 20) * k, sy - lh + 2), QPointF(x + 18 + (cw - 36) * k, sy - 2))
                    # 3-tier piped frosting swirl
                    p.setPen(bakery_pen)
                    p.setBrush(ic)
                    p.drawEllipse(QPointF(cx, sy - lh - 12), cw * 0.44, 22)
                    p.drawEllipse(QPointF(cx, sy - lh - 32), cw * 0.33, 18)
                    p.drawEllipse(QPointF(cx, sy - lh - 48), cw * 0.20, 14)
                    # Colorful sprinkles
                    p.setPen(Qt.PenStyle.NoPen)
                    for _ in range(7):
                        p.setBrush(QColor(rng.choice(sprinkle_cols)))
                        p.drawRoundedRect(QRectF(cx + rng.uniform(-cw * 0.28, cw * 0.24),
                                                 sy - lh - rng.uniform(10, 44), 7, 3.5), 1.5, 1.5)
                    # Glossy cherry on top
                    p.setPen(QPen(QColor("#4A2C2A"), 2.8))
                    p.setBrush(QColor("#EF4444"))
                    p.drawEllipse(QPointF(cx, sy - lh - 62), 9.5, 9.5)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawEllipse(QPointF(cx - 3, sy - lh - 65), 3.0, 3.0)
                    x += cw + rng.uniform(4, 14)

                elif roll < 0.52:
                    # Stacked pastel macaron tower (3 to 5 macarons)
                    mw = rng.uniform(68, 86)
                    cx = x + mw * 0.5
                    n_mac = rng.randint(3, 5)
                    cur_y = sy - 14.0
                    for _ in range(n_mac):
                        mc = QColor(rng.choice(icing_cols))
                        ox = rng.uniform(-5, 5)
                        p.setPen(bakery_pen)
                        p.setBrush(mc)
                        p.drawRoundedRect(QRectF(cx - mw * 0.45 + ox, cur_y - 10, mw * 0.9, 14), 7, 7)
                        p.setBrush(QColor("#FFFBEB"))
                        p.drawRect(QRectF(cx - mw * 0.42 + ox, cur_y + 2, mw * 0.84, 7))
                        p.setBrush(mc)
                        p.drawRoundedRect(QRectF(cx - mw * 0.45 + ox, cur_y + 7, mw * 0.9, 12), 6, 6)
                        cur_y -= 28.0
                    x += mw + rng.uniform(6, 16)

                elif roll < 0.68:
                    # Sprinkled frosted donut (single upright or stacked pair)
                    dr = rng.uniform(34, 44)
                    cx = x + dr + 4
                    for stack_i in range(rng.randint(1, 2)):
                        cy = sy - dr - stack_i * (dr * 1.45)
                        p.setPen(bakery_pen)
                        p.setBrush(QColor("#EAB36B"))
                        p.drawEllipse(QPointF(cx, cy), dr, dr)
                        glaze = QColor(rng.choice(icing_cols))
                        p.setBrush(glaze)
                        p.drawEllipse(QPointF(cx, cy - 2), dr * 0.86, dr * 0.82)
                        p.setBrush(QColor("#FDE4E8"))
                        p.drawEllipse(QPointF(cx, cy), dr * 0.30, dr * 0.30)
                        p.setPen(Qt.PenStyle.NoPen)
                        for k in range(9):
                            ang = math.radians(k * 40 + rng.uniform(-10, 10))
                            rr = dr * rng.uniform(0.48, 0.72)
                            p.setBrush(QColor(rng.choice(sprinkle_cols)))
                            p.drawEllipse(QPointF(cx + math.cos(ang) * rr, cy + math.sin(ang) * rr), 3.6, 2.4)
                    x += dr * 2 + rng.uniform(8, 18)

                elif roll < 0.80:
                    # Flaky golden baked croissant
                    cw = rng.uniform(92, 118)
                    cx = x + cw * 0.5
                    cy = sy - 30.0
                    p.setPen(bakery_pen)
                    cg = QLinearGradient(x, cy - 34, x + cw, cy + 28)
                    cg.setColorAt(0.0, QColor("#FCD34D"))
                    cg.setColorAt(0.55, QColor("#F59E0B"))
                    cg.setColorAt(1.0, QColor("#B45309"))
                    p.setBrush(cg)
                    p.drawEllipse(QPointF(cx - cw * 0.28, cy + 8), cw * 0.20, 17)
                    p.drawEllipse(QPointF(cx + cw * 0.28, cy + 8), cw * 0.20, 17)
                    p.drawEllipse(QPointF(cx - cw * 0.14, cy - 2), cw * 0.22, 23)
                    p.drawEllipse(QPointF(cx + cw * 0.14, cy - 2), cw * 0.22, 23)
                    p.drawEllipse(QPointF(cx, cy - 8), cw * 0.24, 27)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(255, 251, 235, 115))
                    p.drawEllipse(QPointF(cx - 4, cy - 18), cw * 0.12, 8)
                    x += cw + rng.uniform(6, 16)

                elif roll < 0.91:
                    # Glass apothecary candy jar overflowing with bright colorful candies (incl. green lime decoys!)
                    jw = rng.uniform(88, 112)
                    jh = rng.uniform(118, 152)
                    cx = x + jw * 0.5
                    # Translucent jar backdrop
                    p.setPen(bakery_pen)
                    p.setBrush(QColor(232, 249, 255, 155))
                    p.drawRoundedRect(QRectF(x + 4, sy - jh, jw - 8, jh), 24, 24)
                    # Packed candy spheres inside jar
                    p.setPen(QPen(QColor("#4A2C2A"), 2.2))
                    for _ in range(20):
                        cr = rng.uniform(8.5, 13.0)
                        p.setBrush(QColor(rng.choice(icing_cols)))
                        p.drawEllipse(QPointF(rng.uniform(x + 18, x + jw - 18), rng.uniform(sy - jh + 26, sy - 14)), cr, cr)
                    # Glossy glass reflection highlight
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(255, 255, 255, 155))
                    p.drawRoundedRect(QRectF(x + 14, sy - jh + 14, 11, jh * 0.55), 5, 5)
                    # Pastel knob lid
                    p.setPen(bakery_pen)
                    p.setBrush(QColor("#FDA4AF"))
                    p.drawRoundedRect(QRectF(x + 12, sy - jh - 14, jw - 24, 18), 8, 8)
                    p.drawEllipse(QPointF(cx, sy - jh - 22), 12, 10)
                    x += jw + rng.uniform(8, 18)

                else:
                    # Matcha/Mint Swiss roll or frosted pastel cake slice
                    sw = rng.uniform(82, 106)
                    sh = rng.uniform(76, 102)
                    cx = x + sw * 0.5
                    if rng.random() < 0.55:
                        # Cute green matcha / pistachio swiss roll slice
                        p.setPen(bakery_pen)
                        p.setBrush(QColor("#4ADE80"))
                        p.drawEllipse(QPointF(cx, sy - sw * 0.44), sw * 0.46, sw * 0.44)
                        p.setBrush(QColor("#FFFBEB"))
                        p.drawEllipse(QPointF(cx, sy - sw * 0.44), sw * 0.30, sw * 0.28)
                        p.setBrush(QColor("#86EFAC"))
                        p.drawEllipse(QPointF(cx, sy - sw * 0.44), sw * 0.16, sw * 0.15)
                        p.setBrush(QColor("#FFFFFF"))
                        p.drawEllipse(QPointF(cx, sy - sw * 0.88), 16, 12)
                        p.setBrush(QColor("#EF4444"))
                        p.drawEllipse(QPointF(cx, sy - sw * 0.98), 8, 8)
                    else:
                        # Tall frosted layer cake wedge
                        p.setPen(bakery_pen)
                        p.setBrush(QColor("#FEF3C7"))
                        p.drawRoundedRect(QRectF(x + 6, sy - sh, sw - 12, sh), 10, 10)
                        ic = QColor(rng.choice(icing_cols))
                        p.setBrush(ic)
                        p.drawRect(QRectF(x + 6, sy - sh * 0.66, sw - 12, 14))
                        p.drawRect(QRectF(x + 6, sy - sh * 0.34, sw - 12, 14))
                        p.drawRoundedRect(QRectF(x + 2, sy - sh - 10, sw - 4, 24), 10, 10)
                        p.setBrush(QColor("#EF4444"))
                        p.drawEllipse(QPointF(cx, sy - sh - 20), 11, 11)
                    x += sw + rng.uniform(6, 16)

            # Warm bakery marble/cream shelf plank + scalloped lace doily edge
            p.setPen(QPen(QColor("#7C3F4D"), 3.2))
            sg = QLinearGradient(0, sy, 0, sy + 34)
            sg.setColorAt(0.0, QColor("#FFFBF5"))
            sg.setColorAt(1.0, QColor("#EFC8B8"))
            p.setBrush(sg)
            p.drawRoundedRect(QRectF(20, sy, W - 40, 32), 8, 8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 210))
            for dx in range(36, W - 36, 36):
                p.drawEllipse(QPointF(dx, sy + 32), 14, 9)

        # Festive pastel bunting pennants draped across upper & mid bakery
        bunting_cols = ["#F472B6", "#6EE7B7", "#FDE047", "#93C5FD", "#C4B5FD", "#4ADE80", "#FDA4AF"]
        for by, sag in ((124, 52), (468, 34), (1128, 32), (1788, 32)):
            rope = QPainterPath()
            rope.moveTo(0, by)
            rope.quadTo(W * 0.5, by + sag * 2.0, W, by)
            p.setPen(QPen(QColor("#7C3F4D"), 4.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(rope)
            n_flags = 15
            for i in range(n_flags):
                t0 = (i + 0.12) / n_flags
                t1 = (i + 0.88) / n_flags
                tm = (t0 + t1) * 0.5
                p0 = rope.pointAtPercent(t0)
                p1 = rope.pointAtPercent(t1)
                pm = rope.pointAtPercent(tm)
                p.setPen(QPen(QColor("#4A2C2A"), 3.0))
                p.setBrush(QColor(bunting_cols[i % len(bunting_cols)]))
                p.drawPolygon(QPolygonF([p0, p1, QPointF(pm.x(), pm.y() + 56)]))

    elif scene_id == "space_arcade":
        # Retro Neon Space Arcade: cosmic indigo walls, glowing arcade cabinets, UFO claw machines & plush aliens!
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#060414"))
        g.setColorAt(0.35, QColor("#120A33"))
        g.setColorAt(0.75, QColor("#1A0D42"))
        g.setColorAt(1.0, QColor("#09061E"))
        p.fillRect(0, 0, W, H, g)

        # Ambient cosmic nebula bloom washes
        p.setPen(Qt.PenStyle.NoPen)
        for nx, ny, nr, nc in (
            (320, 420, 420, QColor(236, 72, 153, 40)),
            (1260, 960, 460, QColor(34, 211, 238, 38)),
            (420, 1780, 440, QColor(74, 222, 128, 32)),
            (1180, 2360, 460, QColor(168, 85, 247, 42)),
        ):
            ng = QRadialGradient(QPointF(nx, ny), nr)
            ng.setColorAt(0.0, nc)
            ng.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setBrush(ng)
            p.drawEllipse(QPointF(nx, ny), nr, nr)

        # Subtle retro synthwave neon wall grid
        p.setPen(QPen(QColor(56, 189, 248, 22), 2.0))
        for gx in range(0, W, 90):
            p.drawLine(gx, 0, gx, H)
        for gy in range(0, H, 90):
            p.drawLine(0, gy, W, gy)

        # 95 twinkling pixel stars across the cosmic arcade wall
        star_cols = ["#F8FAFC", "#38BDF8", "#FDE047", "#4ADE80", "#F472B6", "#C084FC"]
        p.setPen(Qt.PenStyle.NoPen)
        for _ in range(95):
            sx, sy = rng.uniform(20, W - 20), rng.uniform(20, H - 20)
            sc = QColor(rng.choice(star_cols))
            sz = rng.uniform(4.0, 9.5)
            p.setBrush(sc)
            p.drawRect(QRectF(sx - sz, sy - sz * 0.3, sz * 2, sz * 0.6))
            p.drawRect(QRectF(sx - sz * 0.3, sy - sz, sz * 0.6, sz * 2))

        # Glowing neon planet signs at top arcade marquee frieze
        for px, py, pr, pc1, pc2 in (
            (240, 130, 56, "#EC4899", "#38BDF8"),
            (810, 118, 68, "#4ADE80", "#FACC15"),
            (1370, 134, 54, "#A855F7", "#22D3EE"),
        ):
            glow = QRadialGradient(QPointF(px, py), pr * 2.1)
            gc = QColor(pc1)
            gc.setAlpha(95)
            glow.setColorAt(0.0, gc)
            glow.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QPointF(px, py), pr * 2.1, pr * 2.1)
            p.setPen(QPen(QColor(pc2), 7.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.save()
            p.translate(px, py)
            p.rotate(-16)
            p.drawEllipse(QPointF(0, 0), pr * 1.65, pr * 0.44)
            p.restore()
            p.setPen(QPen(QColor(pc1), 5.5))
            p.setBrush(QColor("#140C30"))
            p.drawEllipse(QPointF(px, py), pr, pr)
            p.setPen(QPen(QColor("#FFFFFF"), 2.5))
            p.drawArc(QRectF(px - pr + 10, py - pr + 10, (pr - 10) * 2, (pr - 10) * 2), 110 * 16, 55 * 16)

        neon_pal = ["#EC4899", "#22D3EE", "#4ADE80", "#FACC15", "#A855F7", "#FB7185", "#38BDF8", "#84CC16"]
        plush_pal = ["#4ADE80", "#22C55E", "#86EFAC", "#F472B6", "#38BDF8", "#FACC15", "#C084FC", "#FB923C", "#2DD4BF"]

        # 5 dense horizontal arcade aisles packed with cabinets, UFO claw machines, prize shelves & gashapon!
        row_ys = [620, 1140, 1660, 2180, 2700]
        for ry in row_ys:
            x = 34.0
            while x < W - 175:
                kind = rng.choices(["claw", "cabinet", "prizes", "gashapon"], weights=[30, 34, 22, 14], k=1)[0]
                neon = QColor(rng.choice(neon_pal))
                neon2 = QColor(rng.choice(neon_pal))

                if kind == "claw":
                    # UFO Claw Machine overflowing with colorful plushies (incl. bright green aliens!)
                    cw = rng.uniform(265, 315)
                    ch = rng.uniform(375, 405)
                    y0 = ry - ch
                    # Outer neon cabinet body
                    p.setPen(QPen(neon, 5.5))
                    p.setBrush(QColor("#1B1440"))
                    p.drawRoundedRect(QRectF(x, y0, cw, ch), 14, 14)
                    # Illuminated marquee header
                    p.setBrush(neon)
                    p.drawRoundedRect(QRectF(x + 8, y0 + 8, cw - 16, 44), 8, 8)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#0F0A24"))
                    for bx in range(int(x + 28), int(x + cw - 24), 34):
                        p.drawEllipse(QPointF(bx, y0 + 30), 8, 8)
                    # Glass prize chamber
                    gx0, gy0, gw, gh = x + 14, y0 + 60, cw - 28, ch * 0.56
                    p.setPen(QPen(QColor("#38BDF8"), 3.0))
                    p.setBrush(QColor(10, 16, 40, 215))
                    p.drawRect(QRectF(gx0, gy0, gw, gh))
                    # Crane gantry + silver claw
                    claw_x = gx0 + rng.uniform(gw * 0.25, gw * 0.75)
                    claw_y = gy0 + rng.uniform(44, 86)
                    p.setPen(QPen(QColor("#CBD5E1"), 4.0))
                    p.drawLine(QPointF(gx0 + 6, gy0 + 14), QPointF(gx0 + gw - 6, gy0 + 14))
                    p.drawLine(QPointF(claw_x, gy0 + 14), QPointF(claw_x, claw_y))
                    p.drawArc(QRectF(claw_x - 20, claw_y - 2, 40, 32), 20 * 16, 140 * 16)
                    # 15-18 piled-up adorable plushies & green alien decoys!
                    for _ in range(rng.randint(15, 18)):
                        px_c = rng.uniform(gx0 + 24, gx0 + gw - 24)
                        py_c = rng.uniform(gy0 + gh * 0.52, gy0 + gh - 18)
                        pr_c = rng.uniform(16, 24)
                        pc = QColor(rng.choice(plush_pal))
                        p.setPen(QPen(QColor("#0B0A1A"), 2.8))
                        p.setBrush(pc)
                        p.drawEllipse(QPointF(px_c, py_c), pr_c, pr_c * 0.92)
                        # Little alien antennas or bunny ears
                        p.drawEllipse(QPointF(px_c - pr_c * 0.55, py_c - pr_c * 0.88), 5.5, 5.5)
                        p.drawEllipse(QPointF(px_c + pr_c * 0.55, py_c - pr_c * 0.88), 5.5, 5.5)
                        # Glossy plush eyes
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(QColor("#0F172A"))
                        p.drawEllipse(QPointF(px_c - 6, py_c - 2), 3.2, 3.6)
                        p.drawEllipse(QPointF(px_c + 6, py_c - 2), 3.2, 3.6)
                        p.setBrush(QColor("#FFFFFF"))
                        p.drawEllipse(QPointF(px_c - 5, py_c - 3), 1.3, 1.3)
                        p.drawEllipse(QPointF(px_c + 7, py_c - 3), 1.3, 1.3)
                    # Crisp glass sheen lines
                    p.setPen(QPen(QColor(255, 255, 255, 75), 5.0))
                    p.drawLine(QPointF(gx0 + 18, gy0 + 20), QPointF(gx0 + 54, gy0 + 76))
                    p.drawLine(QPointF(gx0 + 36, gy0 + 20), QPointF(gx0 + 62, gy0 + 60))
                    # Lower control deck with joystick + prize chute
                    deck_y = gy0 + gh + 10
                    p.setPen(QPen(neon2, 3.0))
                    p.setBrush(QColor("#2E1A5E"))
                    p.drawRect(QRectF(x + 12, deck_y, cw - 24, ry - deck_y - 12))
                    # Joystick + glowing buttons
                    p.setPen(QPen(QColor("#E2E8F0"), 4.0))
                    p.drawLine(QPointF(x + 56, deck_y + 28), QPointF(x + 56, deck_y + 10))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#EF4444"))
                    p.drawEllipse(QPointF(x + 56, deck_y + 8), 10, 10)
                    for bi, bc in enumerate(("#22D3EE", "#4ADE80", "#FACC15")):
                        p.setBrush(QColor(bc))
                        p.drawEllipse(QPointF(x + 92 + bi * 22, deck_y + 22), 7.5, 7.5)
                    # Prize chute window
                    p.setPen(QPen(QColor("#94A3B8"), 2.5))
                    p.setBrush(QColor("#090D1A"))
                    p.drawRoundedRect(QRectF(x + cw - 92, deck_y + 22, 68, 54), 6, 6)
                    x += cw + rng.uniform(14, 24)

                elif kind == "cabinet":
                    # Glowing Retro Arcade Cabinet with pixel space screen & joystick
                    cw = rng.uniform(192, 232)
                    ch = rng.uniform(355, 395)
                    y0 = ry - ch
                    p.setPen(QPen(neon, 5.0))
                    p.setBrush(QColor("#1A1842"))
                    p.drawRoundedRect(QRectF(x, y0, cw, ch), 12, 12)
                    # Glowing neon marquee top
                    mg = QLinearGradient(x, y0 + 8, x + cw, y0 + 54)
                    mg.setColorAt(0.0, neon)
                    mg.setColorAt(1.0, neon2)
                    p.setBrush(mg)
                    p.drawRoundedRect(QRectF(x + 10, y0 + 10, cw - 20, 44), 6, 6)
                    # CRT Space Invader Screen
                    sx0, sy0, sw, sh = x + 18, y0 + 66, cw - 36, 146
                    p.setPen(QPen(QColor("#334155"), 4.0))
                    p.setBrush(QColor("#050A18"))
                    p.drawRoundedRect(QRectF(sx0, sy0, sw, sh), 10, 10)
                    # Miniature pixel aliens & lasers on screen
                    p.setPen(Qt.PenStyle.NoPen)
                    for row_i in range(3):
                        ac = QColor(["#4ADE80", "#38BDF8", "#F472B6"][row_i])
                        p.setBrush(ac)
                        for col_i in range(4):
                            ax = sx0 + 18 + col_i * ((sw - 36) / 3.5)
                            ay = sy0 + 18 + row_i * 28
                            p.drawRect(QRectF(ax, ay, 18, 12))
                            p.drawRect(QRectF(ax + 4, ay - 4, 10, 4))
                    # Laser beam & player ship
                    p.setBrush(QColor("#FACC15"))
                    p.drawRect(QRectF(sx0 + sw * 0.5 - 2, sy0 + 92, 4, 24))
                    p.setBrush(QColor("#22D3EE"))
                    p.drawPolygon(QPolygonF([
                        QPointF(sx0 + sw * 0.5, sy0 + sh - 26),
                        QPointF(sx0 + sw * 0.5 - 16, sy0 + sh - 10),
                        QPointF(sx0 + sw * 0.5 + 16, sy0 + sh - 10),
                    ]))
                    # Control deck with arcade joystick + 4 colorful buttons
                    dy = sy0 + sh + 12
                    p.setPen(QPen(neon2, 3.0))
                    p.setBrush(QColor("#272056"))
                    p.drawPolygon(QPolygonF([
                        QPointF(x + 10, dy), QPointF(x + cw - 10, dy),
                        QPointF(x + cw - 4, dy + 38), QPointF(x + 4, dy + 38),
                    ]))
                    p.setPen(QPen(QColor("#E2E8F0"), 4.0))
                    p.drawLine(QPointF(x + 48, dy + 22), QPointF(x + 48, dy + 4))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(neon)
                    p.drawEllipse(QPointF(x + 48, dy + 2), 9.5, 9.5)
                    for bi, bc in enumerate(("#FACC15", "#4ADE80", "#EC4899", "#38BDF8")):
                        p.setBrush(QColor(bc))
                        p.drawEllipse(QPointF(x + 88 + bi * 22, dy + 18 + (bi % 2) * 8), 6.5, 6.5)
                    # Lower coin door panel
                    p.setPen(QPen(QColor("#475569"), 2.5))
                    p.setBrush(QColor("#0F172A"))
                    p.drawRoundedRect(QRectF(x + cw * 0.28, dy + 56, cw * 0.44, 62), 6, 6)
                    p.setBrush(QColor("#F43F5E"))
                    p.drawRect(QRectF(x + cw * 0.36, dy + 72, 16, 22))
                    p.drawRect(QRectF(x + cw * 0.54, dy + 72, 16, 22))
                    x += cw + rng.uniform(14, 22)

                elif kind == "prizes":
                    # Illuminated Neon Prize Shelf packed with alien bobbleheads, lava lamps, trophies & rockets
                    pw = rng.uniform(225, 260)
                    ph = rng.uniform(360, 390)
                    y0 = ry - ph
                    p.setPen(QPen(neon, 4.5))
                    p.setBrush(QColor("#141030"))
                    p.drawRoundedRect(QRectF(x, y0, pw, ph), 12, 12)
                    for tier in range(3):
                        ty = y0 + 112 + tier * 116
                        # Mini arcade prizes sitting on this shelf
                        px_i = x + 22
                        while px_i < x + pw - 42:
                            pkind = rng.choice(["alien", "lava", "trophy", "rocket", "die"])
                            pcol = QColor(rng.choice(plush_pal))
                            p.setPen(QPen(QColor("#09061A"), 2.8))
                            if pkind == "alien":
                                p.setBrush(QColor("#4ADE80"))
                                p.drawEllipse(QPointF(px_i + 18, ty - 26), 18, 20)
                                p.drawEllipse(QPointF(px_i + 8, ty - 48), 5, 5)
                                p.drawEllipse(QPointF(px_i + 28, ty - 48), 5, 5)
                                p.setBrush(QColor("#0F172A"))
                                p.drawEllipse(QPointF(px_i + 12, ty - 28), 3.5, 4)
                                p.drawEllipse(QPointF(px_i + 24, ty - 28), 3.5, 4)
                            elif pkind == "lava":
                                p.setBrush(QColor("#94A3B8"))
                                p.drawPolygon(QPolygonF([QPointF(px_i + 6, ty), QPointF(px_i + 30, ty),
                                                         QPointF(px_i + 24, ty - 18), QPointF(px_i + 12, ty - 18)]))
                                p.setBrush(pcol)
                                p.drawEllipse(QPointF(px_i + 18, ty - 46), 13, 30)
                                p.setBrush(QColor("#FFFFFF"))
                                p.drawEllipse(QPointF(px_i + 16, ty - 52), 5, 6)
                            elif pkind == "trophy":
                                p.setBrush(QColor("#FACC15"))
                                p.drawRoundedRect(QRectF(px_i + 6, ty - 54, 24, 30), 6, 6)
                                p.drawRect(QRectF(px_i + 14, ty - 24, 8, 16))
                                p.drawRect(QRectF(px_i + 6, ty - 10, 24, 10))
                            elif pkind == "rocket":
                                p.setBrush(QColor("#F8FAFC"))
                                p.drawEllipse(QPointF(px_i + 18, ty - 38), 12, 32)
                                p.setBrush(pcol)
                                p.drawEllipse(QPointF(px_i + 18, ty - 44), 6, 6)
                            else:
                                p.setBrush(pcol)
                                p.drawRoundedRect(QRectF(px_i + 4, ty - 34, 32, 32), 7, 7)
                                p.setBrush(QColor("#FFFFFF"))
                                p.drawEllipse(QPointF(px_i + 14, ty - 24), 3, 3)
                                p.drawEllipse(QPointF(px_i + 26, ty - 12), 3, 3)
                            px_i += rng.uniform(44, 54)
                        # Glowing neon shelf strip
                        p.setPen(QPen(neon2, 5.0))
                        p.drawLine(QPointF(x + 8, ty), QPointF(x + pw - 8, ty))
                    x += pw + rng.uniform(14, 22)

                else:
                    # Stacked Cosmic Gashapon Capsule Dispenser
                    gw = rng.uniform(158, 186)
                    gh = rng.uniform(350, 385)
                    y0 = ry - gh
                    cx = x + gw * 0.5
                    p.setPen(QPen(neon, 4.5))
                    p.setBrush(QColor("#23194D"))
                    p.drawRoundedRect(QRectF(x + 10, y0 + gh * 0.52, gw - 20, gh * 0.48), 10, 10)
                    # Clear capsule globe stuffed with glowing neon spheres
                    gr = gw * 0.46
                    gy_c = y0 + gr + 16
                    p.setPen(QPen(QColor("#38BDF8"), 4.0))
                    p.setBrush(QColor(15, 23, 52, 200))
                    p.drawEllipse(QPointF(cx, gy_c), gr, gr)
                    for _ in range(18):
                        ang = rng.uniform(0, math.tau)
                        rad = rng.uniform(0, gr - 16)
                        p.setPen(QPen(QColor("#0F172A"), 2.0))
                        p.setBrush(QColor(rng.choice(plush_pal)))
                        p.drawEllipse(QPointF(cx + math.cos(ang) * rad, gy_c + math.sin(ang) * rad), 11, 11)
                    p.setPen(QPen(QColor(255, 255, 255, 165), 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawArc(QRectF(cx - gr + 12, gy_c - gr + 12, (gr - 12) * 2, (gr - 12) * 2), 115 * 16, 42 * 16)
                    # Chrome coin dial knob
                    p.setPen(QPen(QColor("#E2E8F0"), 3.5))
                    p.setBrush(QColor("#64748B"))
                    p.drawEllipse(QPointF(cx, y0 + gh * 0.68), 22, 22)
                    p.drawLine(QPointF(cx - 16, y0 + gh * 0.68), QPointF(cx + 16, y0 + gh * 0.68))
                    x += gw + rng.uniform(14, 22)

            # Glowing neon arcade aisle floor bar
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#110B2B"))
            p.drawRect(QRectF(0, ry, W, 34))
            p.setPen(QPen(QColor("#22D3EE") if (ry // 520) % 2 == 0 else QColor("#EC4899"), 5.5))
            p.drawLine(0, ry + 3, W, ry + 3)

    elif scene_id == "cozy_library":
        # Enchanted Wizard Library: floor-to-ceiling mahogany shelves, spellbooks, glowing potions, owls & floating candles!
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#241009"))
        g.setColorAt(0.45, QColor("#35180E"))
        g.setColorAt(1.0, QColor("#1B0B06"))
        p.fillRect(0, 0, W, H, g)

        # Subtle mahogany back-panel wood planking
        p.setPen(QPen(QColor("#190A05"), 3.5))
        for px_w in range(50, W - 40, 92):
            p.drawLine(px_w, 0, px_w, H)

        # Warm ambient candlelight radial glow across the library
        amb = QRadialGradient(QPointF(W * 0.5, H * 0.38), W * 0.85)
        amb.setColorAt(0.0, QColor(251, 191, 36, 48))
        amb.setColorAt(0.6, QColor(217, 119, 6, 18))
        amb.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.fillRect(0, 0, W, H, amb)

        book_cols = [
            "#991B1B", "#15803D", "#166534", "#1E3A8A", "#6B21A8",
            "#B45309", "#4D7C0F", "#0F766E", "#7C2D12", "#3F6212", "#831843",
        ]
        lib_pen = QPen(QColor("#150A05"), 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

        shelf_ys = [440, 840, 1240, 1640, 2040, 2440, 2820]
        for sy in shelf_ys:
            # Deep shelf recess shadow
            rec_g = QLinearGradient(0, sy - 105, 0, sy)
            rec_g.setColorAt(0.0, QColor(12, 5, 2, 0))
            rec_g.setColorAt(1.0, QColor(12, 5, 2, 95))
            p.setPen(Qt.PenStyle.NoPen)
            p.fillRect(QRectF(42, sy - 105, W - 84, 105), rec_g)

            x = 56.0
            while x < W - 110:
                roll = rng.random()
                if roll < 0.34:
                    # Cluster of 4-7 embossed leather spellbooks (some gently leaning!)
                    bx = x
                    for _ in range(rng.randint(4, 7)):
                        if bx > W - 92:
                            break
                        bw = rng.uniform(24, 38)
                        bh = rng.uniform(138, 224)
                        bc = QColor(rng.choice(book_cols))
                        tilt = rng.uniform(-7.0, 7.0) if rng.random() < 0.25 else 0.0
                        p.save()
                        p.translate(bx + bw * 0.5, sy)
                        p.rotate(tilt)
                        p.setPen(lib_pen)
                        p.setBrush(bc)
                        p.drawRoundedRect(QRectF(-bw * 0.5, -bh, bw, bh), 4, 4)
                        # Embossed gold spine bands & arcane rune
                        p.setPen(QPen(QColor("#FBBF24"), 3.0))
                        p.drawLine(QPointF(-bw * 0.42, -bh + 24), QPointF(bw * 0.42, -bh + 24))
                        p.drawLine(QPointF(-bw * 0.42, -bh + 34), QPointF(bw * 0.42, -bh + 34))
                        p.drawLine(QPointF(-bw * 0.42, -26), QPointF(bw * 0.42, -26))
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(QColor("#FDE047"))
                        p.drawEllipse(QPointF(0, -bh * 0.52), 4.5, 4.5)
                        p.restore()
                        bx += bw + 3.0
                    x = max(x + 88.0, bx + rng.uniform(6, 16))

                elif roll < 0.55:
                    # Glowing emerald & violet alchemist potion flasks with magical glow halos!
                    n_flasks = rng.randint(1, 2)
                    fx = x
                    for _ in range(n_flasks):
                        if fx > W - 115:
                            break
                        fr = rng.uniform(28, 42)
                        fc_hex = rng.choice(["#22C55E", "#4ADE80", "#10B981", "#A855F7", "#C084FC", "#38BDF8"])
                        fc = QColor(fc_hex)
                        cx, cy = fx + fr + 6, sy - fr
                        # Soft luminous magical halo
                        hg = QRadialGradient(QPointF(cx, cy), fr * 2.1)
                        hc = QColor(fc)
                        hc.setAlpha(115)
                        hg.setColorAt(0.0, hc)
                        hg.setColorAt(1.0, QColor(0, 0, 0, 0))
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(hg)
                        p.drawEllipse(QPointF(cx, cy), fr * 2.1, fr * 2.1)
                        # Flask glass neck & cork stopper
                        p.setPen(lib_pen)
                        p.setBrush(QColor("#92400E"))
                        p.drawRoundedRect(QRectF(cx - 10, cy - fr - 34, 20, 18), 4, 4)
                        p.setBrush(QColor(224, 242, 254, 130))
                        p.drawRect(QRectF(cx - 11, cy - fr - 20, 22, 28))
                        # Glowing elixir bulb
                        p.setBrush(fc)
                        p.drawEllipse(QPointF(cx, cy), fr, fr)
                        # Effervescent potion bubbles & glossy glass reflection
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(QColor(255, 255, 255, 165))
                        p.drawEllipse(QPointF(cx - fr * 0.35, cy - fr * 0.32), fr * 0.20, fr * 0.32)
                        p.drawEllipse(QPointF(cx + fr * 0.18, cy - fr * 0.12), 5.0, 5.0)
                        p.drawEllipse(QPointF(cx + fr * 0.06, cy + fr * 0.25), 3.8, 3.8)
                        fx += fr * 2 + rng.uniform(10, 18)
                    x = fx + rng.uniform(4, 12)

                elif roll < 0.68:
                    # Glowing Fortune Crystal Ball on ornate brass pedestal
                    cr = rng.uniform(36, 46)
                    cx, cy = x + cr + 10, sy - cr - 28
                    orb_col = QColor(rng.choice(["#2DD4BF", "#A855F7", "#4ADE80", "#38BDF8"]))
                    og = QRadialGradient(QPointF(cx, cy), cr * 1.9)
                    oc = QColor(orb_col)
                    oc.setAlpha(115)
                    og.setColorAt(0.0, oc)
                    og.setColorAt(1.0, QColor(0, 0, 0, 0))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(og)
                    p.drawEllipse(QPointF(cx, cy), cr * 1.9, cr * 1.9)
                    # Ornate brass pedestal base
                    p.setPen(lib_pen)
                    p.setBrush(QColor("#D97706"))
                    p.drawPolygon(QPolygonF([
                        QPointF(cx - cr * 0.72, sy), QPointF(cx + cr * 0.72, sy),
                        QPointF(cx + cr * 0.42, sy - 30), QPointF(cx - cr * 0.42, sy - 30),
                    ]))
                    # Swirling crystal sphere
                    cg = QRadialGradient(QPointF(cx - cr * 0.25, cy - cr * 0.25), cr * 1.2)
                    cg.setColorAt(0.0, QColor("#F0FDFA"))
                    cg.setColorAt(0.45, orb_col)
                    cg.setColorAt(1.0, QColor("#1E1B4B"))
                    p.setBrush(cg)
                    p.drawEllipse(QPointF(cx, cy), cr, cr)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(255, 255, 255, 195))
                    p.drawEllipse(QPointF(cx - cr * 0.34, cy - cr * 0.34), cr * 0.22, cr * 0.14)
                    x += cr * 2 + rng.uniform(18, 28)

                elif roll < 0.79:
                    # Perched Wizard Library Owl with big golden eyes & ear tufts!
                    ow = rng.uniform(76, 94)
                    oh = rng.uniform(106, 134)
                    cx = x + ow * 0.5
                    feather = QColor(rng.choice(["#92400E", "#A16207", "#E7E5E4", "#57534E", "#78350F"]))
                    p.setPen(lib_pen)
                    p.setBrush(feather)
                    # Ear tufts
                    p.drawPolygon(QPolygonF([QPointF(cx - ow * 0.34, sy - oh + 18), QPointF(cx - ow * 0.44, sy - oh - 12),
                                             QPointF(cx - ow * 0.14, sy - oh + 8)]))
                    p.drawPolygon(QPolygonF([QPointF(cx + ow * 0.34, sy - oh + 18), QPointF(cx + ow * 0.44, sy - oh - 12),
                                             QPointF(cx + ow * 0.14, sy - oh + 8)]))
                    # Chubby owl body & head
                    p.drawEllipse(QPointF(cx, sy - oh * 0.44), ow * 0.44, oh * 0.44)
                    p.drawEllipse(QPointF(cx, sy - oh * 0.78), ow * 0.36, ow * 0.30)
                    # Soft scalloped chest feathers
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#FEF3C7"))
                    p.drawEllipse(QPointF(cx, sy - oh * 0.38), ow * 0.25, oh * 0.26)
                    # Big glowing golden owl eyes + amber beak
                    p.setPen(QPen(QColor("#150A05"), 2.5))
                    p.setBrush(QColor("#FACC15"))
                    p.drawEllipse(QPointF(cx - 14, sy - oh * 0.78), 11, 11)
                    p.drawEllipse(QPointF(cx + 14, sy - oh * 0.78), 11, 11)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#111827"))
                    p.drawEllipse(QPointF(cx - 14, sy - oh * 0.78), 5.5, 5.5)
                    p.drawEllipse(QPointF(cx + 14, sy - oh * 0.78), 5.5, 5.5)
                    p.setBrush(QColor("#F59E0B"))
                    p.drawPolygon(QPolygonF([QPointF(cx - 7, sy - oh * 0.72), QPointF(cx + 7, sy - oh * 0.72),
                                             QPointF(cx, sy - oh * 0.60)]))
                    x += ow + rng.uniform(10, 20)

                elif roll < 0.90:
                    # Gleaming Brass Telescope on tripod
                    tw = rng.uniform(118, 146)
                    cx = x + tw * 0.5
                    # Wooden tripod legs
                    p.setPen(QPen(QColor("#92400E"), 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawLine(QPointF(cx, sy - 66), QPointF(cx - 34, sy - 2))
                    p.drawLine(QPointF(cx, sy - 66), QPointF(cx + 34, sy - 2))
                    p.drawLine(QPointF(cx, sy - 66), QPointF(cx, sy - 2))
                    # Angled gleaming brass spyglass tube
                    p.save()
                    p.translate(cx, sy - 76)
                    p.rotate(rng.uniform(-34, -18))
                    bg_brass = QLinearGradient(-56, -14, -56, 16)
                    bg_brass.setColorAt(0.0, QColor("#FEF08A"))
                    bg_brass.setColorAt(0.5, QColor("#F59E0B"))
                    bg_brass.setColorAt(1.0, QColor("#92400E"))
                    p.setPen(lib_pen)
                    p.setBrush(bg_brass)
                    p.drawRoundedRect(QRectF(-56, -10, 48, 20), 4, 4)
                    p.drawRoundedRect(QRectF(-12, -15, 64, 30), 6, 6)
                    p.setBrush(QColor("#38BDF8"))
                    p.drawEllipse(QPointF(52, 0), 6, 13)
                    p.restore()
                    x += tw + rng.uniform(8, 18)

                else:
                    # Rolled Parchment Scrolls tied with ribbon OR Potted Enchanted Green Herb Terrarium
                    sw = rng.uniform(88, 114)
                    if rng.random() < 0.55:
                        # Stacked parchment scrolls with crimson/emerald ribbons
                        p.setPen(lib_pen)
                        for idx, (ox, oy) in enumerate(((4, 24), (16, 48), (8, 72))):
                            p.setBrush(QColor("#FEF3C7"))
                            p.drawRoundedRect(QRectF(x + ox, sy - oy, sw - 22, 24), 10, 10)
                            p.setBrush(QColor("#FDE68A"))
                            p.drawEllipse(QPointF(x + ox + sw - 28, sy - oy + 12), 8, 11)
                            p.setBrush(QColor("#DC2626" if idx % 2 == 0 else "#16A34A"))
                            p.drawRect(QRectF(x + ox + (sw - 22) * 0.44, sy - oy, 11, 24))
                    else:
                        # Enchanted mossy green potted fern (natural green camouflage decoy!)
                        p.setPen(lib_pen)
                        p.setBrush(QColor("#9A3412"))
                        p.drawPolygon(QPolygonF([QPointF(x + 14, sy - 54), QPointF(x + sw - 14, sy - 54),
                                                 QPointF(x + sw - 22, sy), QPointF(x + 22, sy)]))
                        p.setBrush(QColor("#22C55E"))
                        for ang in (-48, -24, 0, 24, 48):
                            p.save()
                            p.translate(x + sw * 0.5, sy - 54)
                            p.rotate(ang)
                            p.drawEllipse(QPointF(0, -38), 14, 38)
                            p.restore()
                    x += sw + rng.uniform(8, 18)

            # Carved mahogany bookshelf plank with brass brackets
            p.setPen(QPen(QColor("#140804"), 4.0))
            sg = QLinearGradient(0, sy, 0, sy + 40)
            sg.setColorAt(0.0, QColor("#7C3F23"))
            sg.setColorAt(0.25, QColor("#5C2C16"))
            sg.setColorAt(1.0, QColor("#36170A"))
            p.setBrush(sg)
            p.drawRect(QRectF(32, sy, W - 64, 38))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#D97706"))
            p.drawRect(QRectF(42, sy + 8, 16, 22))
            p.drawRect(QRectF(W - 58, sy + 8, 16, 22))

        # Ornate tall mahogany side bookcase pillars framing left & right edges
        p.setPen(QPen(QColor("#140804"), 4.0))
        pg_wood = QLinearGradient(0, 0, 44, 0)
        pg_wood.setColorAt(0.0, QColor("#5C2C16"))
        pg_wood.setColorAt(0.5, QColor("#7C3F23"))
        pg_wood.setColorAt(1.0, QColor("#38180A"))
        p.setBrush(pg_wood)
        p.drawRect(QRectF(0, 0, 44, H))
        p.drawRect(QRectF(W - 44, 0, 44, H))

        # 28 Warm Floating Enchanted Candles hovering gracefully in the vaulted canopy & upper shelf bays!
        candle_spots: list[tuple[float, float]] = []
        for cx_top in range(160, W - 120, 215):
            candle_spots.append((cx_top + rng.uniform(-35, 35), rng.uniform(115, 205)))
        for sy in shelf_ys[1:]:
            for slot in range(3):
                bx = 160.0 + slot * ((W - 320.0) / 2.2) + rng.uniform(-65, 65)
                candle_spots.append((max(95.0, min(W - 95.0, bx)), sy - rng.uniform(232, 295)))

        for cx_c, cy_c in candle_spots:
            ch_c = rng.uniform(44, 68)
            cw_c = rng.uniform(13, 18)
            # Warm luminous amber candlelight halo
            cg_glow = QRadialGradient(QPointF(cx_c, cy_c - ch_c - 14), 78)
            cg_glow.setColorAt(0.0, QColor(254, 240, 138, 155))
            cg_glow.setColorAt(0.45, QColor(251, 146, 60, 62))
            cg_glow.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(cg_glow)
            p.drawEllipse(QPointF(cx_c, cy_c - ch_c - 14), 78, 78)
            # Cream wax taper body
            p.setPen(QPen(QColor("#451A03"), 2.4))
            p.setBrush(QColor("#FFFBEB"))
            p.drawRoundedRect(QRectF(cx_c - cw_c * 0.5, cy_c - ch_c, cw_c, ch_c), 4, 4)
            # Teardrop flickering flame
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#FB923C"))
            p.drawEllipse(QPointF(cx_c, cy_c - ch_c - 12), 7.5, 13.0)
            p.setBrush(QColor("#FEF08A"))
            p.drawEllipse(QPointF(cx_c, cy_c - ch_c - 9), 4.2, 7.5)

        p.setPen(Qt.PenStyle.NoPen)
        for _ in range(55):
            p.setBrush(QColor(254, 240, 138, rng.randint(110, 220)))
            r_m = rng.uniform(2.5, 5.5)
            p.drawEllipse(QPointF(rng.uniform(55, W - 55), rng.uniform(55, H - 55)), r_m, r_m)

    else:
        # "dino_jungle": Lush dense tropical rainforest packed with layered green foliage, flowers, vines & frogs!
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, QColor("#0B2E1E"))
        g.setColorAt(0.5, QColor("#12452B"))
        g.setColorAt(1.0, QColor("#0A2418"))
        p.fillRect(0, 0, W, H, g)

        # Tree trunks & hanging vines
        p.setPen(Qt.PenStyle.NoPen)
        for tx in (110, 480, 960, 1420):
            p.setBrush(QColor("#3E2723"))
            p.drawRect(QRectF(tx, 0, rng.uniform(75, 130), H))
        p.setPen(QPen(QColor("#1E6B3A"), 12))
        for _ in range(14):
            vx = rng.uniform(40, W - 40)
            p.drawLine(QPointF(vx, 0), QPointF(vx + rng.uniform(-160, 160), H))

        # 180 layered tropical palm & monstera leaves across different greens (ideal natural dino camouflage!)
        leaf_greens = ["#15803D", "#16A34A", "#22C55E", "#4ADE80", "#166534", "#14532D", "#65A30D", "#84CC16", "#0D9488"]
        for _ in range(190):
            lx, ly = rng.uniform(-40, W + 40), rng.uniform(-40, H + 40)
            lrx, lry = rng.uniform(55, 145), rng.uniform(28, 72)
            p.save()
            p.translate(lx, ly)
            p.rotate(rng.uniform(0, 360))
            col = QColor(rng.choice(leaf_greens))
            p.setPen(QPen(QColor("#072213"), 4.5))
            p.setBrush(col)
            p.drawEllipse(QPointF(0, 0), lrx, lry)
            p.setPen(QPen(QColor(255, 255, 255, 55), 3.0))
            p.drawLine(QPointF(-lrx * 0.8, 0), QPointF(lrx * 0.8, 0))
            p.restore()

        # Tropical flowers, mushrooms & glowing fireflies for colour pops & fun decoys
        flower_cols = ["#FF5D8F", "#FFE600", "#FB923C", "#A855F7", "#38BDF8", "#F43F5E"]
        for _ in range(52):
            fx, fy = rng.uniform(60, W - 60), rng.uniform(180, H - 180)
            fc = QColor(rng.choice(flower_cols))
            r = rng.uniform(16, 30)
            p.setPen(QPen(QColor("#1A130F"), 3))
            p.setBrush(fc)
            for k in range(5):
                ang = math.radians(k * 72)
                p.drawEllipse(QPointF(fx + math.cos(ang) * r * 0.72, fy + math.sin(ang) * r * 0.72), r * 0.56, r * 0.56)
            p.setBrush(QColor("#FEF08A"))
            p.drawEllipse(QPointF(fx, fy), r * 0.42, r * 0.42)
        # Cute little green decoy frogs / lily pads
        for _ in range(16):
            bx, by = rng.uniform(100, W - 100), rng.uniform(350, H - 350)
            p.setPen(QPen(QColor("#0A2418"), 4))
            p.setBrush(QColor("#84CC16"))
            p.drawEllipse(QPointF(bx, by), 28, 22)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(QPointF(bx - 10, by - 14), 8, 8)
            p.drawEllipse(QPointF(bx + 10, by - 14), 8, 8)
            p.setBrush(QColor("#111827"))
            p.drawEllipse(QPointF(bx - 10, by - 14), 4, 4)
            p.drawEllipse(QPointF(bx + 10, by - 14), 4, 4)

    p.end()
    bgra = _qimage_to_bgra(img)
    return bgra[..., :3].copy()


# ---------------------------------------------------------------- Smart Photo Cropping & Hiding Spot Placement
def crop_to_vertical(bgr: np.ndarray, w: int = SEEK_W, h: int = SEEK_H) -> np.ndarray:
    """Fill a crisp 9:16 vertical super-res frame from any photo."""
    sh, sw = bgr.shape[:2]
    want = w / float(h)
    cur = sw / float(max(1, sh))
    if cur > want:
        nw = max(2, int(round(sh * want)))
        x0 = (sw - nw) // 2
        bgr = bgr[:, x0:x0 + nw]
    elif cur < want:
        nh = max(2, int(round(sw / want)))
        y0 = (sh - nh) // 2
        bgr = bgr[y0:y0 + nh, :]
    interp = cv2.INTER_AREA if bgr.shape[1] > w else cv2.INTER_CUBIC
    return cv2.resize(bgr, (w, h), interpolation=interp)


def _pick_hiding_spot(
    bgr: np.ndarray,
    difficulty: str,
    rng: random.Random,
    ai_spot: dict[str, Any] | None = None,
) -> tuple[float, float, bool, str]:
    """Find a clever, natural hiding spot inside the safe vertical zone (away from top hook & bottom CTA)."""
    if isinstance(ai_spot, dict) and "x" in ai_spot and "y" in ai_spot:
        ux = max(0.11, min(0.89, float(ai_spot["x"])))
        uy = max(0.20, min(0.82, float(ai_spot["y"])))
        peek = bool(ai_spot.get("peek", False))
        hint = str(ai_spot.get("spot_desc") or "tucked cleverly into the scene")
        return ux, uy, peek, hint

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 55, 150).astype(np.float32) / 255.0
    # Horizontal edge strength detects shelves, ledges, counters, windowsills, branches!
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sobel_y = sobel_y / max(1.0, float(sobel_y.max()))
    clutter = cv2.GaussianBlur(edges, (0, 0), 28.0)
    green_ness = ((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 40)).astype(np.float32)
    green_map = cv2.GaussianBlur(green_ness, (0, 0), 28.0)

    cfg = SEEK_DIFFICULTIES.get(difficulty, SEEK_DIFFICULTIES["medium"])
    scored: list[tuple[float, float, float]] = []
    # Keep strictly inside the unobstructed play area: x in [0.12..0.88], y in [0.21..0.81]
    # Also avoid the bottom-left corner where the Wanted mascot badge sits (x < 0.30 and y > 0.70)
    for vy in np.linspace(0.22, 0.80, 13):
        for ux in np.linspace(0.12, 0.88, 9):
            if ux < 0.32 and vy > 0.68:
                continue
            px, py = int(ux * w), int(vy * h)
            c_val = float(clutter[py, px])
            ledge = float(sobel_y[min(h - 1, py + int(h * 0.025)), px])
            g_val = float(green_map[py, px])
            if difficulty == "easy":
                score = ledge * 1.4 + (0.14 - abs(c_val - 0.08)) * 3.0 - g_val * 0.5
            elif difficulty == "medium":
                score = ledge * 1.3 + c_val * 2.8 + g_val * 0.6
            else:
                # Hard & Impossible reward busy cluttered zones + natural green camouflage!
                score = c_val * 4.2 + g_val * 1.8 + ledge * 1.0
            scored.append((float(ux), float(vy), score))

    scored.sort(key=lambda t: t[2], reverse=True)
    pool = scored[:min(12, len(scored))]
    ux, uy, _ = rng.choice(pool)
    ux = max(0.11, min(0.89, ux + rng.uniform(-0.03, 0.03)))
    uy = max(0.21, min(0.81, uy + rng.uniform(-0.025, 0.025)))
    peek = rng.random() < cfg["peek_chance"]
    return round(ux, 4), round(uy, 4), peek, "hiding in plain sight"


def composite_hidden_character(
    scene_bgr: np.ndarray,
    char_bgra: np.ndarray,
    u: float,
    v: float,
    difficulty: str = "medium",
    peek: bool = False,
    rng: random.Random | None = None,
    is_photo: bool = True,
) -> tuple[np.ndarray, float]:
    """Composite the tiny character into `scene_bgr` with ambient lighting match, contact shadow & optional edge peeking!
    Returns (composited_bgr, normalized_radius_on_width)."""
    rng = rng or random.Random(42)
    cfg = SEEK_DIFFICULTIES.get(difficulty, SEEK_DIFFICULTIES["medium"])
    H, W = scene_bgr.shape[:2]

    sprite = char_bgra.copy()
    if rng.random() < 0.5:
        sprite = cv2.flip(sprite, 1)

    target_w = max(28, int(round(W * cfg["scale"])))
    sh, sw = sprite.shape[:2]
    target_h = max(28, int(round(target_w * (sh / float(max(1, sw))))))
    sprite = cv2.resize(sprite, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Optional subtle playful tilt (-14° to +14°)
    ang = rng.uniform(-12.0, 12.0)
    if abs(ang) > 2.0:
        M_rot = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), ang, 1.0)
        sprite = cv2.warpAffine(sprite, M_rot, (target_w, target_h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # Optional "peeking out" crop: tuck bottom 24% behind an imaginary ledge/leaf so only head & upper body peek!
    if peek and target_h > 40:
        cut_h = int(target_h * rng.uniform(0.70, 0.82))
        sprite[cut_h:, :, 3] = 0
        # Soft feather along the tucked bottom edge so it looks nestled behind a real surface
        fade_band = max(4, int(target_h * 0.08))
        for dy in range(fade_band):
            row = cut_h - fade_band + dy
            if 0 <= row < target_h:
                sprite[row, :, 3] = (sprite[row, :, 3].astype(np.float32) * (1.0 - dy / float(fade_band))).astype(np.uint8)

    cx, cy = int(round(u * W)), int(round(v * H))
    x0 = max(0, min(W - target_w, cx - target_w // 2))
    y0 = max(0, min(H - target_h, cy - target_h // 2))
    x1, y1 = x0 + target_w, y0 + target_h

    out = scene_bgr.copy()
    bg_roi = out[y0:y1, x0:x1]
    fg_bgr = sprite[..., :3].copy()
    alpha = sprite[..., 3].astype(np.float32) / 255.0

    # 1. Realistic ambient lighting & color-temperature adaptation (Lab shift toward local scene!)
    blend_k = float(cfg["blend"])
    fg_px = alpha > 0.35
    if np.any(fg_px) and blend_k > 0.02:
        bg_lab = cv2.cvtColor(bg_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        fg_lab = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_mean = bg_lab.mean(axis=(0, 1))
        fg_mean = fg_lab[fg_px].mean(axis=0)
        # Match ambient brightness & warm/cool cast gently so he never looks like a neon MS-Paint sticker
        fg_lab[..., 0] = np.clip(fg_lab[..., 0] + (bg_mean[0] - fg_mean[0]) * (blend_k * 0.72), 18, 245)
        fg_lab[..., 1] = np.clip(fg_lab[..., 1] + (bg_mean[1] - fg_mean[1]) * (blend_k * 0.42), 0, 255)
        fg_lab[..., 2] = np.clip(fg_lab[..., 2] + (bg_mean[2] - fg_mean[2]) * (blend_k * 0.42), 0, 255)
        fg_bgr = cv2.cvtColor(fg_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 2. Match subtle photo blur/softness & sensor noise on real photographs (keep vector scenes razor-sharp!)
    if is_photo:
        if difficulty in ("hard", "impossible"):
            fg_bgr = cv2.GaussianBlur(fg_bgr, (3, 3), 0.55)
        bg_noise = float(cv2.Laplacian(cv2.cvtColor(bg_roi, cv2.COLOR_BGR2GRAY), cv2.CV_32F).std())
        if bg_noise > 8.0:
            n_sigma = min(5.5, bg_noise * 0.08)
            noise = np.random.default_rng(int(u * 10000 + v * 100)).normal(0, n_sigma, fg_bgr.shape).astype(np.float32)
            fg_bgr = np.clip(fg_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 3. Soft realistic contact shadow beneath the character
    if not peek:
        sh_w = int(target_w * 0.38)
        sh_h = max(4, int(target_h * 0.09))
        sh_cx, sh_cy = x0 + target_w // 2, min(H - sh_h - 2, y1 - max(4, sh_h // 2))
        shadow_mask = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(shadow_mask, (sh_cx, sh_cy), (sh_w, sh_h), 0, 0, 360, 0.42, -1)
        shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), max(3.0, sh_h * 0.8))
        out = np.clip(out.astype(np.float32) * (1.0 - shadow_mask[..., None]), 0, 255).astype(np.uint8)
        bg_roi = out[y0:y1, x0:x1]

    # 4. Crisp anti-aliased alpha composite
    a3 = alpha[..., None]
    out[y0:y1, x0:x1] = np.clip(bg_roi.astype(np.float32) * (1.0 - a3) + fg_bgr.astype(np.float32) * a3, 0, 255).astype(np.uint8)

    # Actual normalized center & radius after clamping
    actual_u = (x0 + target_w * 0.5) / float(W)
    actual_v = (y0 + target_h * (0.42 if peek else 0.50)) / float(H)
    norm_r = max(0.048, min(0.11, math.hypot(target_w, target_h) * 0.52 / float(W)))
    return out, norm_r


def compute_reveal_zoom(u: float, v: float, zoom: float, target_y: float = 0.52) -> dict[str, float]:
    """Compute exact clamped clip (x, y) pan & final screen (sx, sy) of the dino at reveal zoom — ZERO black bars!"""
    S = max(1.5, float(zoom))
    # Want u,v to appear at (0.5, target_y) on screen:
    raw_x = 0.5 - (u - 0.5) * S
    raw_y = target_y - (v - 0.5) * S
    # Clamp clip center so image edges stay >= canvas edges (0..1)
    lo, hi = 1.0 - 0.5 * S, 0.5 * S
    cx = max(lo, min(hi, raw_x))
    cy = max(lo, min(hi, raw_y))
    # Exact resulting screen coordinates of the hidden dino at zoom S
    final_sx = cx + (u - 0.5) * S
    final_sy = cy + (v - 0.5) * S
    return {
        "zoom": round(S, 3),
        "clip_x": round(cx, 4),
        "clip_y": round(cy, 4),
        "screen_x": round(final_sx, 4),
        "screen_y": round(final_sy, 4),
    }


compute_zoom_target = compute_reveal_zoom


def generate_seekfind_puzzle(
    out_dir: Path,
    *,
    source_path: str | Path | None = None,
    scene: str = "dino_jungle",
    mascot_id: str = "pip_dino",
    custom_char_path: str = "",
    difficulty: str = "medium",
    seed: int | None = None,
    ai_spot: dict[str, Any] | None = None,
    manual_uv: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Generate a complete 'Where's Tiny Dino?' seek-and-find vertical image + mascot portrait + zoom coordinates."""
    seed = seed if seed is not None else random.randint(1000, 999999)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SEEK_DIFFICULTIES.get(difficulty, SEEK_DIFFICULTIES["medium"])

    # 1. Load or render the full-screen 1620x2880 vertical scene
    if source_path and Path(source_path).exists():
        raw = cv2.imdecode(np.fromfile(str(source_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f"Couldn't read photo: {source_path}")
        scene_bgr = crop_to_vertical(raw, SEEK_W, SEEK_H)
        scene_name = Path(source_path).stem.replace("_", " ").replace("-", " ").title()
        src_mode = "photo"
    else:
        scene_bgr = _render_busy_scene_bgr(scene, seed)
        scene_name = dict(SEEK_SCENES).get(scene, scene.replace("_", " ").title())
        src_mode = "procedural"

    # 2. Render or load the mascot RGBA sprite & save portrait PNG for the Wanted corner card!
    char_bgra = render_mascot_bgra(mascot_id, size=512, custom_path=custom_char_path)
    mascot_path = save_bgra_png(char_bgra, out_dir / "mascot.png")

    # 3. Pick hiding spot (or honor exact manual_uv) & composite tiny dino seamlessly into the scene
    if manual_uv is not None:
        mu, mv = manual_uv
        u = round(max(0.08, min(0.92, float(mu))), 4)
        v = round(max(0.14, min(0.86, float(mv))), 4)
        # Keep contact shadow + full character visible on easy/medium; optional mild peek on hard/impossible
        peek = (rng.random() < cfg["peek_chance"] * 0.25) if difficulty in ("hard", "impossible") else False
        spot_hint = "hand-placed in the scene"
    else:
        u, v, peek, spot_hint = _pick_hiding_spot(scene_bgr, difficulty, rng, ai_spot=ai_spot)

    final_bgr, norm_r = composite_hidden_character(
        scene_bgr, char_bgra, u, v, difficulty=difficulty, peek=peek, rng=rng, is_photo=(src_mode == "photo"),
    )
    scene_path = out_dir / "seek_scene.png"
    ok, buf = cv2.imencode(".png", final_bgr)
    if not ok:
        raise RuntimeError("Couldn't encode seek_scene.png")
    buf.tofile(str(scene_path))

    zoom_info = compute_reveal_zoom(u, v, cfg["zoom"])
    mascot_name = dict(MASCOTS).get(mascot_id, "Tiny Dino").split(" (")[0]
    if mascot_id == "custom" and custom_char_path:
        mascot_name = Path(custom_char_path).stem.replace("_", " ").replace("-", " ").title()[:24]

    return {
        "kind": "seek_find",
        "source_mode": src_mode,
        "scene": scene,
        "scene_id": scene,
        "scene_name": scene_name,
        "mascot_id": mascot_id,
        "mascot_name": mascot_name,
        "mascot_path": str(mascot_path),
        "scene_path": str(scene_path),
        "difficulty": difficulty,
        "seed": seed,
        "u": u,
        "v": v,
        "peek": peek,
        "spot_hint": spot_hint,
        "radius": round(norm_r, 4),
        "zoom": zoom_info,
    }
