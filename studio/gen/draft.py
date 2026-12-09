"""Storyboard drafts: a free, instant stand-in for a generated shot.

Each shot becomes a moving card (its reference image if it has one, else its prompt on a backdrop), so the whole
video can be heard and watched with narration, captions and timing before a single credit is spent.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QTextOption

from .. import config

Log = Callable[[str], None]
W, H = 720, 1280
_BACKDROPS = [("#1B1446", "#0A0B0F"), ("#06323B", "#0A0B0F"), ("#3B1230", "#0A0B0F"), ("#2A2A0C", "#0A0B0F"),
              ("#0F2A4A", "#0A0B0F"), ("#3A1A0A", "#0A0B0F")]


def card(out: Path, number: int, total: int, prompt: str, image: str = "") -> Path:
    """Paint one storyboard frame."""
    img = QImage(W, H, QImage.Format.Format_RGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    a, b = _BACKDROPS[(number - 1) % len(_BACKDROPS)]
    g = QLinearGradient(0, 0, W, H)
    g.setColorAt(0, QColor(a))
    g.setColorAt(1, QColor(b))
    p.fillRect(0, 0, W, H, g)
    ref = QImage(image) if image else QImage()
    if not ref.isNull():
        cover = ref.scaled(W, H, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
        p.setOpacity(0.35)
        p.drawImage((W - cover.width()) // 2, (H - cover.height()) // 2, cover)
        p.setOpacity(1.0)
        fit = ref.scaled(W - 60, H - 520, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawImage((W - fit.width()) // 2, 150 + (H - 520 - fit.height()) // 2, fit)
    p.setPen(QColor("#FFE600"))
    p.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
    p.drawText(QRectF(36, 44, W - 72, 40), Qt.AlignmentFlag.AlignLeft, f"STORYBOARD DRAFT   ·   SHOT {number} OF {total}")
    p.setPen(QColor("#FFFFFF"))
    opt = QTextOption(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
    opt.setWrapMode(QTextOption.WrapMode.WordWrap)
    text = (prompt or "").strip()
    if ref.isNull():
        p.setFont(QFont("Segoe UI", 23 if len(text) < 220 else 18, QFont.Weight.DemiBold))
        p.drawText(QRectF(54, 150, W - 108, H - 560), text[:520], opt)
    else:
        p.fillRect(QRectF(0, H - 360, W, 130), QColor(0, 0, 0, 150))
        p.setFont(QFont("Segoe UI", 14))
        p.drawText(QRectF(36, H - 356, W - 72, 122), text[:260], opt)
    p.end()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not img.save(str(out)):
        raise RuntimeError(f"couldn't write {out.name}")
    return out


def clip(still: Path, seconds: float, out: Path, zoom_in: bool = True) -> Path:
    """A slow push on a still, as a silent video."""
    seconds = max(1.0, float(seconds))
    frames = int(seconds * 30)
    z = f"1+0.09*on/{frames}" if zoom_in else f"1.09-0.09*on/{frames}"
    vf = (f"scale={W * 2}:{H * 2},zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps=30,"
          "format=yuv420p")
    proc = config.run([config.ffmpeg(), "-y", "-v", "error", "-loop", "1", "-framerate", "30", "-i", str(still),
                       "-t", f"{seconds:.3f}", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                       "-an", str(out)])
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError("couldn't make the storyboard clip: " + (proc.stderr or "").strip()[-200:])
    return out


def video(out: Path, number: int, total: int, prompt: str, seconds: float, image: str = "") -> Path:
    png = out.with_suffix(".png")
    card(png, number, total, prompt, image)
    return clip(png, seconds, out, zoom_in=number % 2 == 1)
