"""Crisp vector iconography rendered via QPainter at high DPI (no blurry emojis or misaligned Unicode glyphs)."""
from __future__ import annotations

import functools
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def _pen(color: str, width: float = 1.8) -> QPen:
    p = QPen(QColor(color), width)
    p.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return p


@functools.lru_cache(maxsize=256)
def icon(name: str, color: str = "#E7E9EE", size: int = 20) -> QIcon:
    """Return a crisp 2x-supersampled vector QIcon for the given icon name."""
    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    # Draw on a 24x24 virtual canvas scaled to `size`
    s = size / 24.0
    p.scale(s, s)
    p.setPen(_pen(color, 1.9))
    p.setBrush(Qt.BrushStyle.NoBrush)

    if name == "create":
        # Four-point AI sparkle + small secondary star
        path = QPainterPath()
        path.moveTo(12, 2.5)
        path.quadTo(12, 11, 20.5, 11)
        path.quadTo(12, 11, 12, 19.5)
        path.quadTo(12, 11, 3.5, 11)
        path.quadTo(12, 11, 12, 2.5)
        p.setBrush(QColor(color))
        p.drawPath(path)
        p.drawLine(QPointF(18.5, 16.5), QPointF(18.5, 21.5))
        p.drawLine(QPointF(16, 19), QPointF(21, 19))
    elif name == "generate":
        # Clapperboard: a video made from nothing
        p.drawRoundedRect(QRectF(3.5, 9.5, 17, 11), 2, 2)
        p.drawLine(QPointF(3.5, 9.5), QPointF(19.5, 4.5))
        p.drawLine(QPointF(7.5, 8.2), QPointF(9.3, 5.4))
        p.drawLine(QPointF(12.3, 6.7), QPointF(14.1, 3.9))
        p.setBrush(QColor(color))
        tri = QPainterPath()
        tri.moveTo(10.3, 12.4)
        tri.lineTo(14.8, 15)
        tri.lineTo(10.3, 17.6)
        tri.closeSubpath()
        p.drawPath(tri)
    elif name == "edit":
        # Scissors / timeline cut
        p.drawEllipse(QPointF(6.5, 7), 2.8, 2.8)
        p.drawEllipse(QPointF(6.5, 17), 2.8, 2.8)
        p.drawLine(QPointF(8.8, 8.6), QPointF(20, 17.5))
        p.drawLine(QPointF(8.8, 15.4), QPointF(20, 6.5))
    elif name == "styles":
        # Layered colour swatches / palette
        p.drawRoundedRect(QRectF(3.5, 4, 17, 16), 3, 3)
        p.drawLine(QPointF(3.5, 10), QPointF(20.5, 10))
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(8, 15), 1.6, 1.6)
        p.drawEllipse(QPointF(12.5, 15), 1.6, 1.6)
        p.drawEllipse(QPointF(17, 15), 1.6, 1.6)
    elif name == "sounds":
        # Audio waveform bars
        for x, h in ((4, 6), (8, 13), (12, 18), (16, 11), (20, 7)):
            p.drawLine(QPointF(x, 12 - h / 2), QPointF(x, 12 + h / 2))
    elif name == "train":
        # Neural / playbook sparkles + nodes
        p.drawEllipse(QPointF(12, 6), 2.5, 2.5)
        p.drawEllipse(QPointF(6, 17), 2.5, 2.5)
        p.drawEllipse(QPointF(18, 17), 2.5, 2.5)
        p.drawLine(QPointF(10.8, 8.2), QPointF(7.2, 14.8))
        p.drawLine(QPointF(13.2, 8.2), QPointF(16.8, 14.8))
        p.drawLine(QPointF(8.5, 17), QPointF(15.5, 17))
    elif name == "export":
        # Upload arrow out of tray
        p.drawLine(QPointF(12, 15), QPointF(12, 4))
        p.drawLine(QPointF(7.5, 8.5), QPointF(12, 4))
        p.drawLine(QPointF(16.5, 8.5), QPointF(12, 4))
        path = QPainterPath()
        path.moveTo(4, 15)
        path.lineTo(4, 19)
        path.quadTo(4, 20.5, 5.5, 20.5)
        path.lineTo(18.5, 20.5)
        path.quadTo(20, 20.5, 20, 19)
        path.lineTo(20, 15)
        p.drawPath(path)
    elif name == "settings":
        # Three horizontal sliders
        for y, cx in ((6, 9), (12, 16), (18, 11)):
            p.drawLine(QPointF(3.5, y), QPointF(cx - 2.3, y))
            p.drawLine(QPointF(cx + 2.3, y), QPointF(20.5, y))
            p.drawEllipse(QPointF(cx, y), 2.1, 2.1)
    elif name == "play":
        tri = QPainterPath()
        tri.moveTo(7, 4.5)
        tri.lineTo(19.5, 12)
        tri.lineTo(7, 19.5)
        tri.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(tri)
    elif name == "pause":
        p.setBrush(QColor(color))
        p.drawRoundedRect(QRectF(6, 5, 4, 14), 1.2, 1.2)
        p.drawRoundedRect(QRectF(14, 5, 4, 14), 1.2, 1.2)
    elif name == "stop":
        p.setBrush(QColor(color))
        p.drawRoundedRect(QRectF(6, 6, 12, 12), 2, 2)
    elif name == "prev":
        p.drawLine(QPointF(6, 5.5), QPointF(6, 18.5))
        tri = QPainterPath()
        tri.moveTo(18, 5.5)
        tri.lineTo(9, 12)
        tri.lineTo(18, 18.5)
        tri.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(tri)
    elif name == "next":
        p.drawLine(QPointF(18, 5.5), QPointF(18, 18.5))
        tri = QPainterPath()
        tri.moveTo(6, 5.5)
        tri.lineTo(15, 12)
        tri.lineTo(6, 18.5)
        tri.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(tri)
    elif name == "pointer":
        path = QPainterPath()
        path.moveTo(5.5, 3.5)
        path.lineTo(18.5, 12.5)
        path.lineTo(12.2, 13.4)
        path.lineTo(14.8, 19.5)
        path.lineTo(12.2, 20.5)
        path.lineTo(9.6, 14.5)
        path.lineTo(5.5, 18.2)
        path.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(path)
    elif name == "razor":
        p.drawLine(QPointF(12, 3), QPointF(12, 21))
        p.drawLine(QPointF(6, 8), QPointF(18, 16))
        p.drawLine(QPointF(18, 8), QPointF(6, 16))
    elif name == "magnet":
        path = QPainterPath()
        path.moveTo(6, 5)
        path.lineTo(6, 13)
        path.arcTo(QRectF(6, 7, 12, 12), 180, 180)
        path.lineTo(18, 5)
        p.drawPath(path)
        p.drawLine(QPointF(4.5, 8.5), QPointF(7.5, 8.5))
        p.drawLine(QPointF(16.5, 8.5), QPointF(19.5, 8.5))
    elif name == "text":
        p.drawLine(QPointF(5, 6), QPointF(19, 6))
        p.drawLine(QPointF(12, 6), QPointF(12, 19.5))
        p.drawLine(QPointF(9, 19.5), QPointF(15, 19.5))
    elif name == "marker":
        path = QPainterPath()
        path.moveTo(6, 4)
        path.lineTo(18, 4)
        path.lineTo(18, 20)
        path.lineTo(12, 15.5)
        path.lineTo(6, 20)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "undo":
        p.drawArc(QRectF(6, 8, 13, 11), 0, 180 * 16)
        p.drawLine(QPointF(6, 13.5), QPointF(6, 9))
        p.drawLine(QPointF(6, 9), QPointF(10.5, 9))
    elif name == "redo":
        p.drawArc(QRectF(5, 8, 13, 11), 0, 180 * 16)
        p.drawLine(QPointF(18, 13.5), QPointF(18, 9))
        p.drawLine(QPointF(18, 9), QPointF(13.5, 9))
    elif name == "search":
        p.drawEllipse(QPointF(10.5, 10.5), 6.2, 6.2)
        p.drawLine(QPointF(15.2, 15.2), QPointF(20, 20))
    elif name == "pulse":
        path = QPainterPath()
        path.moveTo(2.5, 12.5)
        path.lineTo(7, 12.5)
        path.lineTo(9.8, 5.5)
        path.lineTo(13.8, 18.5)
        path.lineTo(16.8, 12.5)
        path.lineTo(21.5, 12.5)
        p.drawPath(path)
    elif name == "command":
        # Command / Ctrl+K icon
        p.drawRoundedRect(QRectF(4, 4, 16, 16), 4, 4)
        p.drawLine(QPointF(9, 9), QPointF(12, 12))
        p.drawLine(QPointF(9, 15), QPointF(12, 12))
        p.drawLine(QPointF(13.5, 15), QPointF(16.5, 15))
    elif name == "wand":
        p.drawLine(QPointF(4.5, 19.5), QPointF(16, 8))
        for ang in (0, 90, 180, 270):
            r = math.radians(ang)
            p.drawLine(QPointF(17.5 + math.cos(r) * 1.6, 6.5 + math.sin(r) * 1.6),
                       QPointF(17.5 + math.cos(r) * 3.8, 6.5 + math.sin(r) * 3.8))
    elif name == "trash":
        p.drawLine(QPointF(5, 7), QPointF(19, 7))
        p.drawLine(QPointF(9.5, 4.5), QPointF(14.5, 4.5))
        p.drawRoundedRect(QRectF(7, 7, 10, 13), 1.5, 1.5)
        p.drawLine(QPointF(10, 10.5), QPointF(10, 16.5))
        p.drawLine(QPointF(14, 10.5), QPointF(14, 16.5))
    elif name == "camera":
        p.drawRoundedRect(QRectF(3.5, 7, 17, 12), 2.5, 2.5)
        p.drawEllipse(QPointF(12, 13), 3.3, 3.3)
        p.drawLine(QPointF(9, 7), QPointF(10.5, 4.8))
        p.drawLine(QPointF(10.5, 4.8), QPointF(13.5, 4.8))
        p.drawLine(QPointF(13.5, 4.8), QPointF(15, 7))
    elif name == "fit":
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            cx, cy = 12 + sx * 7, 12 + sy * 6
            p.drawLine(QPointF(cx, cy), QPointF(cx - sx * 3.5, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy - sy * 3.5))
    elif name == "plus":
        p.drawLine(QPointF(12, 5), QPointF(12, 19))
        p.drawLine(QPointF(5, 12), QPointF(19, 12))
    elif name == "folder":
        path = QPainterPath()
        path.moveTo(3.5, 6.5)
        path.lineTo(9.5, 6.5)
        path.lineTo(11.5, 8.8)
        path.lineTo(20.5, 8.8)
        path.lineTo(20.5, 18.5)
        path.lineTo(3.5, 18.5)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "spotdiff":
        # Split puzzle frame + target magnifying ring
        p.drawRoundedRect(QRectF(3.5, 3.5, 17, 7.2), 2.0, 2.0)
        p.drawRoundedRect(QRectF(3.5, 13.3, 17, 7.2), 2.0, 2.0)
        p.drawEllipse(QPointF(15.2, 16.9), 2.2, 2.2)
        p.drawLine(QPointF(17.0, 18.7), QPointF(20.2, 21.4))
    else:
        p.drawEllipse(QPointF(12, 12), 6, 6)

    p.end()
    return QIcon(pm)
