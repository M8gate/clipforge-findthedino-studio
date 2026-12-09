"""Titles and word-by-word captions, drawn with QPainter so the preview and the export are pixel-identical.

Sizes in styles are pixels on a 1920-tall canvas and scale with the render height."""
from __future__ import annotations

import re
import threading
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QTransform

from ..media import fonts
from . import model as M

TEXT_ANIMS_IN = ("none", "fade", "pop", "zoom", "slide_up", "slide_down", "slide_left", "slide_right", "drop",
                 "typewriter")
TEXT_ANIMS_OUT = ("none", "fade", "pop", "slide_up", "slide_down")
CAPTION_MODES = {
    "pop": "the spoken word lights up and pops",
    "karaoke": "words fill with colour as they're spoken",
    "box": "a coloured box jumps from word to word",
    "word": "one big word at a time",
    "typewriter": "words appear as they're spoken",
    "plain": "no highlight, just clean lines",
}
_PUNCT = re.compile(r"^[^\w']+|[^\w'?!]+$")


def qcolor(c: str, alpha: float = 1.0) -> QColor:
    q = QColor(c or "#FFFFFF")
    if not q.isValid():
        q = QColor("#FFFFFF")
    q.setAlphaF(max(0.0, min(1.0, q.alphaF() * alpha)))
    return q


def make_font(style: dict[str, Any], k: float, size_mul: float = 1.0) -> QFont:
    f = QFont(fonts.resolve(style.get("font"), style.get("fallback") or ()))
    f.setPixelSize(max(4, int(round(float(style.get("size", 80)) * k * size_mul))))
    w = int(style.get("weight", 700) or 700)
    f.setWeight(QFont.Weight(max(100, min(900, w))))
    f.setItalic(bool(style.get("italic")))
    ls = float(style.get("letter_spacing", 0) or 0)
    if ls:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, ls * k)
    f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return f


def _wrap(text: str, fm: QFontMetricsF, max_w: float) -> list[str]:
    lines: list[str] = []
    for raw in text.split("\n"):
        cur = ""
        for word in raw.split(" "):
            trial = f"{cur} {word}".strip()
            if cur and fm.horizontalAdvance(trial) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines or [""]


def _paint_path(p: QPainter, path: QPainterPath, style: dict[str, Any], k: float, fill: QBrush | QColor,
                alpha: float = 1.0) -> None:
    """Shadow, glow, outline, then fill."""
    sh = float(style.get("shadow", 0) or 0) * k
    if sh > 0:
        p.save()
        p.translate(sh, sh)
        col = qcolor(style.get("shadow_color", "#000000"), 0.7 * alpha)
        stroke = float(style.get("stroke", 0) or 0) * k
        if stroke > 0:
            p.strokePath(path, QPen(col, stroke * 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.fillPath(path, col)
        p.restore()
    glow = float(style.get("glow", 0) or 0) * k
    if glow > 0:
        for i in range(4, 0, -1):
            col = qcolor(style.get("glow_color", "#FFFFFF"), 0.10 * alpha)
            p.strokePath(path, QPen(col, glow * i * 0.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    stroke = float(style.get("stroke", 0) or 0) * k
    if stroke > 0:
        p.strokePath(path, QPen(qcolor(style.get("stroke_color", "#000000"), alpha), stroke * 2, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.fillPath(path, fill)


def _fill_for(style: dict[str, Any], rect: QRectF, color: str | None = None) -> QBrush:
    c1 = qcolor(color or style.get("color", "#FFFFFF"))
    if style.get("gradient") and not color:
        g = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        g.setColorAt(0.0, c1)
        g.setColorAt(1.0, qcolor(style["gradient"]))
        return QBrush(g)
    return QBrush(c1)


def _anim(kind: str, u: float, out: bool, H: float) -> tuple[float, float, float, float]:
    """(scale, dx, dy, alpha) for animation progress u in 0..1 (1 = settled)."""
    u = max(0.0, min(1.0, u))
    e = 1 - (1 - u) ** 3
    if kind == "fade":
        return 1.0, 0.0, 0.0, u
    if kind == "pop":
        if out:
            return 0.7 + 0.3 * e, 0.0, 0.0, u
        s = 0.55 + 0.6 * e if u < 0.7 else 1.15 - 0.15 * ((u - 0.7) / 0.3)
        return s, 0.0, 0.0, min(1.0, u * 3)
    if kind == "zoom":
        return 1.0 + 0.9 * (1 - e), 0.0, 0.0, min(1.0, u * 2)
    if kind == "slide_up":
        return 1.0, 0.0, (1 - e) * H * 0.06, min(1.0, u * 2)
    if kind == "slide_down":
        return 1.0, 0.0, -(1 - e) * H * 0.06, min(1.0, u * 2)
    if kind == "slide_left":
        return 1.0, (1 - e) * H * 0.12, 0.0, min(1.0, u * 2)
    if kind == "slide_right":
        return 1.0, -(1 - e) * H * 0.12, 0.0, min(1.0, u * 2)
    if kind == "drop":
        bounce = abs(1 - e) * (1 if u < 0.6 else 0.25)
        return 1.0, 0.0, -bounce * H * 0.25, min(1.0, u * 3)
    return 1.0, 0.0, 0.0, 1.0


# ---------------------------------------------------------------- titles
def layout_text(clip: dict[str, Any], W: float, H: float) -> tuple[QFont, list[str], QRectF, float]:
    """(font, lines, block rect centred on the origin, line height)."""
    k = H / M.CANVAS_H
    st = clip["style"]
    font = make_font(st, k)
    fm = QFontMetricsF(font)
    text = clip.get("text", "")
    if st.get("upper"):
        text = text.upper()
    lines = _wrap(text, fm, float(clip.get("width", 0.86)) * W)
    lh = fm.height() * float(st.get("line_height", 1.08) or 1.08)
    bw = max((fm.horizontalAdvance(ln) for ln in lines), default=0.0)
    bh = lh * len(lines)
    return font, lines, QRectF(-bw / 2, -bh / 2, bw, bh), lh


def draw_text_clip(p: QPainter, clip: dict[str, Any], t_rel: float, W: float, H: float) -> None:
    k = H / M.CANVAS_H
    st = clip["style"]
    font, lines, rect, lh = layout_text(clip, W, H)
    fm = QFontMetricsF(font)
    ad = max(0.01, float(clip.get("anim_dur", 0.25) or 0.25))
    s_in, dx, dy, a_in = _anim(clip.get("anim_in", "none"), t_rel / ad, False, H)
    left = clip["dur"] - t_rel
    s_out, dx2, dy2, a_out = _anim(clip.get("anim_out", "none"), left / ad, True, H) if left < ad else (1, 0, 0, 1)
    reveal = None
    if clip.get("anim_in") == "typewriter":
        total = sum(len(ln) for ln in lines)
        reveal = int(total * max(0.0, min(1.0, t_rel / max(ad * 3, 0.3)))) if total else 0
    alpha = M.kf_value(clip, "opacity", t_rel, 1.0) * a_in * a_out
    if alpha <= 0.003:
        return
    path = QPainterPath()
    shown = 0
    for i, ln in enumerate(lines):
        if reveal is not None:
            ln = ln[:max(0, reveal - shown)]
            shown += len(lines[i])
        w = fm.horizontalAdvance(lines[i])
        align = st.get("align", "center")
        x = rect.left() if align == "left" else rect.right() - w if align == "right" else -w / 2
        if ln:
            path.addText(QPointF(x, rect.top() + i * lh + (lh - fm.height()) / 2 + fm.ascent()), font, ln)
    tx = M.kf_value(clip, "x", t_rel, 0.5) * W + dx + dx2
    ty = M.kf_value(clip, "y", t_rel, 0.5) * H + dy + dy2
    rot = M.kf_value(clip, "rotation", t_rel, 0.0)
    s = M.kf_value(clip, "scale", t_rel, 1.0) * s_in * s_out
    needs_group = alpha < 0.99 and (float(st.get("stroke", 0) or 0) > 0 or float(st.get("shadow", 0) or 0) > 0)
    if needs_group:
        # Render full-opacity glyph stack onto an offscreen layer so stroke/shadow don't bleed through fading fill
        buf = QImage(max(1, int(W)), max(1, int(H)), QImage.Format.Format_ARGB32_Premultiplied)
        buf.fill(Qt.GlobalColor.transparent)
        bp = QPainter(buf)
        bp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bp.translate(tx, ty)
        bp.rotate(rot)
        bp.scale(s, s)
        if st.get("bg"):
            pad = float(st.get("bg_pad", 20)) * k
            box = rect.adjusted(-pad * 1.3, -pad, pad * 1.3, pad)
            bp.setPen(Qt.PenStyle.NoPen)
            bp.setBrush(qcolor(st.get("bg_color", "#000000"), float(st.get("bg_opacity", 0.75))))
            r = float(st.get("bg_radius", 20)) * k
            bp.drawRoundedRect(box, r, r)
        _paint_path(bp, path, st, k, _fill_for(st, rect))
        bp.end()
        p.save()
        p.setOpacity(alpha)
        p.drawImage(0, 0, buf)
        p.restore()
        return
    p.save()
    p.translate(tx, ty)
    p.rotate(rot)
    p.scale(s, s)
    p.setOpacity(alpha)
    if st.get("bg"):
        pad = float(st.get("bg_pad", 20)) * k
        box = rect.adjusted(-pad * 1.3, -pad, pad * 1.3, pad)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(st.get("bg_color", "#000000"), float(st.get("bg_opacity", 0.75))))
        r = float(st.get("bg_radius", 20)) * k
        p.drawRoundedRect(box, r, r)
    _paint_path(p, path, st, k, _fill_for(st, rect))
    p.restore()


def text_rect(clip: dict[str, Any], W: float, H: float, t_rel: float = 0.0) -> QRectF:
    """Bounding box on the canvas, for selection handles."""
    s = M.kf_value(clip, "scale", t_rel, 1.0)
    if clip["type"] == "captions":
        k = H / M.CANVAS_H
        w = float(clip.get("width", 0.88)) * W * s
        h = float(clip["style"].get("size", 90)) * k * 2.6 * s
        cx = M.kf_value(clip, "x", t_rel, 0.5) * W
        cy = M.kf_value(clip, "y", t_rel, 0.7) * H
        return QRectF(cx - w / 2, cy - h / 2, w, h)
    _f, _l, rect, _lh = layout_text(clip, W, H)
    return QRectF(M.kf_value(clip, "x", t_rel, 0.5) * W + rect.left() * s,
                  M.kf_value(clip, "y", t_rel, 0.5) * H + rect.top() * s, rect.width() * s, rect.height() * s)


# ---------------------------------------------------------------- captions
_pages_lock = threading.Lock()
_pages: dict[tuple, list[dict[str, Any]]] = {}


def clean_word(w: str) -> str:
    return _PUNCT.sub("", w)


def paginate(words: list[dict[str, Any]], per_page: int, max_chars: int) -> list[dict[str, Any]]:
    """Group words into caption pages: a few words each, broken at pauses and sentence ends."""
    if not words:
        return []
    key = (len(words), per_page, max_chars, words[0]["s"], words[0]["w"],
           words[len(words) // 2]["s"], words[-1]["e"], words[-1]["w"])
    with _pages_lock:
        hit = _pages.get(key)
    if hit is not None:
        return hit
    pages: list[dict[str, Any]] = []
    cur: list[int] = []
    chars = 0
    for i, w in enumerate(words):
        txt = clean_word(w["w"])
        if cur and (len(cur) >= per_page or chars + len(txt) + 1 > max_chars):
            pages.append({"idx": cur})
            cur, chars = [], 0
        cur.append(i)
        chars += len(txt) + 1
        nxt = words[i + 1]["s"] if i + 1 < len(words) else None
        if w["w"].rstrip('"\'').endswith((".", "?", "!")) or (nxt is not None and nxt - w["e"] > 0.55):
            pages.append({"idx": cur})
            cur, chars = [], 0
    if cur:
        pages.append({"idx": cur})
    for n, pg in enumerate(pages):
        pg["start"] = words[pg["idx"][0]]["s"]
        last = words[pg["idx"][-1]]["e"]
        nxt = words[pages[n + 1]["idx"][0]]["s"] if n + 1 < len(pages) else last + 0.6
        pg["end"] = min(nxt, last + 0.6)
    with _pages_lock:
        if len(_pages) > 64:
            _pages.clear()
        _pages[key] = pages
    return pages


def draw_captions(p: QPainter, clip: dict[str, Any], t_rel: float, W: float, H: float) -> None:
    words = clip.get("words") or []
    if not words:
        return
    st = clip["style"]
    mode = st.get("mode", "pop")
    per_page = 1 if mode == "word" else int(st.get("per_page", 3) or 3)
    pages = paginate(words, max(1, per_page), int(st.get("max_chars", 18) or 18))
    page = next((pg for pg in pages if pg["start"] - 0.02 <= t_rel < pg["end"]), None)
    if page is None:
        return
    k = H / M.CANVAS_H
    font = make_font(st, k)
    fm = QFontMetricsF(font)
    space = max(fm.horizontalAdvance(" ") * 1.15, fm.height() * 0.24)
    if mode in ("pop", "word"):
        space *= 1 + (float(st.get("pop_scale", 1.14) or 1.0) - 1) * 1.6      # room for the word that grows
    max_w = float(clip.get("width", 0.88)) * W
    emphasis = {e.lower() for e in clip.get("emphasis") or []}
    items = []
    for i in page["idx"]:
        w = words[i]
        txt = clean_word(w["w"]) or w["w"]
        if st.get("upper"):
            txt = txt.upper()
        items.append({"w": w, "txt": txt, "adv": fm.horizontalAdvance(txt),
                      "emph": clean_word(w["w"]).lower().strip("?!") in emphasis or w.get("emph")})
    lines: list[list[dict]] = [[]]
    width = 0.0
    for it in items:
        if lines[-1] and width + space + it["adv"] > max_w:
            lines.append([])
            width = 0.0
        width += (space if lines[-1] else 0) + it["adv"]
        lines[-1].append(it)
    lh = fm.height() * float(st.get("line_height", 1.08) or 1.08)
    total_h = lh * len(lines)
    age = t_rel - page["start"]
    scale, dy, alpha = 1.0, 0.0, 1.0
    anim = st.get("page_anim", "pop")
    if anim == "pop" and age < 0.10:
        u = max(0.0, age / 0.10)
        scale = 0.82 + 0.18 * (1 - (1 - u) ** 2)
    elif anim == "fade" and age < 0.12:
        alpha = max(0.0, age / 0.12)
    elif anim == "slide" and age < 0.12:
        u = max(0.0, age / 0.12)
        dy, alpha = (1 - u) * H * 0.02, u
    alpha *= M.kf_value(clip, "opacity", t_rel, 1.0)
    if alpha <= 0.003:
        return
    p.save()
    p.translate(M.kf_value(clip, "x", t_rel, 0.5) * W, M.kf_value(clip, "y", t_rel, 0.7) * H + dy)
    p.rotate(M.kf_value(clip, "rotation", t_rel, 0.0))
    s = scale * M.kf_value(clip, "scale", t_rel, 1.0)
    p.scale(s, s)
    p.setOpacity(alpha)
    if st.get("bg"):
        bw = max(sum(it["adv"] for it in ln) + space * (len(ln) - 1) for ln in lines)
        pad = float(st.get("bg_pad", 20)) * k
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(st.get("bg_color", "#000000"), float(st.get("bg_opacity", 0.75))))
        r = float(st.get("bg_radius", 20)) * k
        p.drawRoundedRect(QRectF(-bw / 2 - pad * 1.3, -total_h / 2 - pad, bw + pad * 2.6, total_h + pad * 2), r, r)
    pop = float(st.get("pop_scale", 1.14) or 1.0)
    for li, ln in enumerate(lines):
        lw = sum(it["adv"] for it in ln) + space * (len(ln) - 1)
        x = -lw / 2
        base = -total_h / 2 + li * lh + (lh - fm.height()) / 2 + fm.ascent()
        for it in ln:
            w = it["w"]
            spoken, active = t_rel >= w["e"], w["s"] - 0.02 <= t_rel < w["e"]
            if not active and not spoken and t_rel >= w["s"] - 0.02:
                active = True
            if active and any(o["w"]["s"] - 0.02 <= t_rel and o["w"]["s"] > w["s"] for o in items):
                active, spoken = False, True  # a later word has started: this one is done
            if mode == "typewriter" and not (active or spoken):
                x += it["adv"] + space
                continue
            color = None
            word_scale = 1.0
            emph_color = (st.get("emphasis_color") or st.get("active_color")) if it["emph"] else None
            if mode in ("pop", "word") and active:
                color = emph_color or st.get("active_color")
                u = min(1.0, max(0.0, (t_rel - w["s"]) / 0.09))
                word_scale = 1.0 + (pop - 1.0) * (1.25 - 0.25 * u if u > 0.6 else u / 0.6 * 1.25)
            elif mode == "karaoke" and (active or spoken):
                color = emph_color or st.get("active_color")
            elif mode == "box" and active:
                pad_x, pad_y = fm.height() * 0.16, fm.height() * 0.04
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(qcolor(st.get("box_color", "#7C3AED")))
                r = float(st.get("box_radius", 18)) * k
                p.drawRoundedRect(QRectF(x - pad_x, base - fm.ascent() - pad_y, it["adv"] + pad_x * 2,
                                         fm.height() + pad_y * 2), r, r)
                color = emph_color
            elif spoken and st.get("spoken_color"):
                color = emph_color or st["spoken_color"]
            elif emph_color:
                color = emph_color
            path = QPainterPath()
            path.addText(QPointF(0, 0), font, it["txt"])
            tr = QTransform()
            cx, cy = x + it["adv"] / 2, base - fm.ascent() / 2.6
            tr.translate(cx, cy)
            tr.scale(word_scale, word_scale)
            tr.translate(-it["adv"] / 2, fm.ascent() / 2.6)
            path = tr.map(path)
            rect = QRectF(x, base - fm.ascent(), it["adv"], fm.height())
            _paint_path(p, path, st, k, _fill_for(st, rect, color))
            x += it["adv"] + space
    p.restore()
