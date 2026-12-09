"""Webcam on top: draw a box around the streamer's webcam on a frame of the footage, and the Short shows the
webcam across the top with the gameplay or content below it and the captions on the divider."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import QButtonGroup, QDialog, QLabel, QRadioButton, QSizePolicy, QSlider, QWidget

from ..core import model as M
from ..core import ops
from ..core.compositor import Compositor, FrameSource, _qimage
from . import theme
from .state import hub
from .widgets import Slider, button, check, combo, hbox, label, vbox

GRIP = 9                                  # pixels around an edge of a box that grab it
COLORS = {"face": theme.HOT, "content": theme.CYAN}
NAMES = {"face": "Webcam", "content": "Content"}


class FramePicker(QWidget):
    """A frame of the footage to draw boxes on. A box is [x, y, w, h] as fractions of the picture. Drag on the
    picture to draw the box being edited; drag inside it to move it, or drag an edge or corner to resize it."""
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.image: QImage | None = None
        self.boxes: dict[str, list[float] | None] = {"face": None, "content": None}
        self.mode = "face"
        self._grab: tuple[str, QPointF, list[float]] | None = None   # (what is held, where it was picked up, the box then)
        self.setMinimumSize(520, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    def set_image(self, img: QImage | None) -> None:
        self.image = img
        self.update()

    # ---- where the picture sits in the widget
    def _area(self) -> QRectF:
        if self.image is None or self.image.isNull():
            return QRectF(0, 0, self.width(), self.height())
        s = min(self.width() / self.image.width(), self.height() / self.image.height())
        w, h = self.image.width() * s, self.image.height() * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _frac(self, pos: QPointF) -> QPointF:
        a = self._area()
        return QPointF(min(1.0, max(0.0, (pos.x() - a.x()) / max(1.0, a.width()))),
                       min(1.0, max(0.0, (pos.y() - a.y()) / max(1.0, a.height()))))

    def _rect(self, box: list[float]) -> QRectF:
        a = self._area()
        return QRectF(a.x() + box[0] * a.width(), a.y() + box[1] * a.height(), box[2] * a.width(), box[3] * a.height())

    def _hit(self, pos: QPointF) -> str:
        """Which part of the box being edited is under the pointer: 'l', 'tr', 'move'... or '' for none."""
        box = self.boxes[self.mode]
        if not box:
            return ""
        r = self._rect(box)
        if not r.adjusted(-GRIP, -GRIP, GRIP, GRIP).contains(pos):
            return ""
        edges = ("t" if abs(pos.y() - r.top()) <= GRIP else "b" if abs(pos.y() - r.bottom()) <= GRIP else "") + \
                ("l" if abs(pos.x() - r.left()) <= GRIP else "r" if abs(pos.x() - r.right()) <= GRIP else "")
        return edges or "move"

    # ---- mouse
    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if e.button() != Qt.MouseButton.LeftButton or self.image is None:
            return
        pos = e.position()
        held = self._hit(pos) or "new"
        self._grab = (held, self._frac(pos), list(self.boxes[self.mode] or [0, 0, 0, 0]))

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        pos = e.position()
        if self._grab is None:
            held = self._hit(pos)
            self.setCursor({"move": Qt.CursorShape.SizeAllCursor, "l": Qt.CursorShape.SizeHorCursor,
                            "r": Qt.CursorShape.SizeHorCursor, "t": Qt.CursorShape.SizeVerCursor,
                            "b": Qt.CursorShape.SizeVerCursor, "tl": Qt.CursorShape.SizeFDiagCursor,
                            "br": Qt.CursorShape.SizeFDiagCursor, "tr": Qt.CursorShape.SizeBDiagCursor,
                            "bl": Qt.CursorShape.SizeBDiagCursor}.get(held, Qt.CursorShape.CrossCursor))
            return
        held, start, was = self._grab
        p = self._frac(pos)
        if held == "new":
            x0, y0, x1, y1 = start.x(), start.y(), p.x(), p.y()
        elif held == "move":
            dx = min(1 - was[0] - was[2], max(-was[0], p.x() - start.x()))
            dy = min(1 - was[1] - was[3], max(-was[1], p.y() - start.y()))
            x0, y0, x1, y1 = was[0] + dx, was[1] + dy, was[0] + was[2] + dx, was[1] + was[3] + dy
        else:
            x0, y0, x1, y1 = was[0], was[1], was[0] + was[2], was[1] + was[3]
            x0 = p.x() if "l" in held else x0
            x1 = p.x() if "r" in held else x1
            y0 = p.y() if "t" in held else y0
            y1 = p.y() if "b" in held else y1
        self.boxes[self.mode] = [min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)]
        self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if self._grab is None:
            return
        held, _start, was = self._grab
        self._grab = None
        box = self.boxes[self.mode]
        if box and (box[2] < 0.03 or box[3] < 0.03):            # a click or a sliver is not a box: keep the one before
            self.boxes[self.mode] = was if was[2] >= 0.03 and was[3] >= 0.03 else None
        elif box:
            self.boxes[self.mode] = [round(v, 4) for v in box]
        self.update()
        self.changed.emit()

    # ---- drawing
    def paintEvent(self, _e: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG))
        a = self._area()
        if self.image is None or self.image.isNull():
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loading a frame…")
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(a, self.image)
        font = QFont(p.font())
        font.setBold(True)
        p.setFont(font)
        for key in ("content", "face"):
            box = self.boxes[key]
            if not box:
                continue
            r = self._rect(box)
            col = QColor(COLORS[key])
            fill = QColor(col)
            fill.setAlpha(46 if key == self.mode else 22)
            p.fillRect(r, fill)
            p.setPen(QPen(col, 2.5 if key == self.mode else 1.5, Qt.PenStyle.SolidLine if key == self.mode else Qt.PenStyle.DashLine))
            p.drawRect(r)
            tag = QRectF(r.left(), max(a.top(), r.top() - 20), p.fontMetrics().horizontalAdvance(NAMES[key]) + 12, 20)
            p.fillRect(tag, col)
            p.setPen(QColor("#101010"))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, NAMES[key])


class WebcamDialog(QDialog):
    """Pick the webcam (and optionally the content) on a frame, see the stacked result, apply it."""

    def __init__(self, ed: Any, clip: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ed, self.mid = ed, clip["media"]
        self.media = ed.media(self.mid)
        self.setWindowTitle("Webcam on top")
        self.setMinimumSize(1040, 640)
        self.comp = Compositor(ed.project)
        self.source = FrameSource(ed.project, use_proxy=True)
        self.frame = None
        stacked = ed.seq["meta"].get("stack")
        saved = stacked or ops.stream_layout(ed.project) or {}
        self.channel = (ed.project.get("source") or {}).get("channel") or ""

        self.picker = FramePicker()
        self.picker.boxes["face"] = list(saved["face"]) if saved.get("face") else None
        self.picker.boxes["content"] = list(saved["content"]) if saved.get("content") else None
        self.picker.changed.connect(self._boxes_changed)

        # the frame to draw on: anywhere in the footage this Short is cut from
        used = [c for c in M.main_track(ed.seq)["clips"] if c["type"] == "video" and c["media"] == self.mid] or [clip]
        self.t0 = min((c["in"] for c in used), default=0.0)
        self.t1 = max(max((M.source_out(c) for c in used), default=self.t0 + 1.0), self.t0 + 0.5)
        self.when = QSlider(Qt.Orientation.Horizontal)
        self.when.setRange(0, max(1, int((self.t1 - self.t0) * 10)))
        self.when.setValue(int((min(self.t1, max(self.t0, (clip["in"] + M.source_out(clip)) / 2)) - self.t0) * 10))
        self.when_label = label("", "muted")
        self._load = QTimer(self)
        self._load.setSingleShot(True)
        self._load.setInterval(90)
        self._load.timeout.connect(self._load_frame)
        self.when.valueChanged.connect(lambda _v: (self._show_time(), self._load.start()))

        self.draw_face = QRadioButton("Draw the webcam")
        self.draw_content = QRadioButton("Draw the content (optional)")
        self.draw_content.setToolTip("Leave out chat, alerts or browser tabs: only what is inside this box is shown under the webcam")
        self.draw_face.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.draw_face)
        group.addButton(self.draw_content)
        self.draw_face.toggled.connect(self._mode)

        self.split = Slider(20, 60, 1, 0, " %")
        self.split.setToolTip("How much of the height the webcam gets")
        self._auto_split = not (saved.get("split"))
        self.split.set(round(float(saved.get("split") or 0.38) * 100))
        self.split.changed.connect(self._split_changed)

        self.preview = QLabel("Draw a box around\nthe webcam")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        W, H = ed.seq["width"], ed.seq["height"]
        self.pw, self.ph = (288, int(round(288 * H / W))) if H >= W else (int(round(512 * W / H)), 512)
        self.preview.setFixedSize(self.pw, self.ph)
        self.preview.setStyleSheet(f"background: {theme.BG}; border: 1px solid {theme.BORDER}; color: {theme.MUTED};")

        n_shorts = sum(1 for s in ed.project["sequences"] if any(c["type"] == "video" for c in M.main_track(s)["clips"]))
        self.scope = combo([("This Short", "seq"), (f"Every Short in this project ({n_shorts})", "all")])
        self.remember = check("Use it for new Shorts the agents make from this project", value=True)
        self.for_channel = check(f"…and for every video from {self.channel[:40]}", value=False)
        self.for_channel.setVisible(bool(self.channel))
        self.remember.toggled.connect(lambda on: self.for_channel.setEnabled(on))
        self.apply_btn = button("Apply", self._apply, "primary")
        self.remove_btn = button("Remove webcam layout", self._remove, "danger",
                                 tip="Put the footage back to using the whole frame")
        self.remove_btn.setVisible(bool(stacked or ops.stream_layout(ed.project)))
        self.note = label("", "muted")

        left = vbox(label("Drag a box around the webcam on a frame where it is visible. Drag inside the box to move it, "
                          "or an edge to resize it.", "muted", wrap=True),
                    self.picker,
                    hbox(label("Frame"), self.when, self.when_label),
                    hbox(self.draw_face, self.draw_content, None, button("Clear this box", self._clear, "flat")))
        right = vbox(label("Result"), self.preview, hbox(label("Webcam height"), self.split),
                     button("Fit the height to the webcam", self._fit_split, "flat"), self.note, None)
        bottom = hbox(label("Apply to"), self.scope, self.remember, self.for_channel, None, self.remove_btn,
                      button("Cancel", self.reject), self.apply_btn)
        top = hbox(left, right, spacing=16)
        top.setStretch(0, 1)
        self.setLayout(vbox(top, bottom, margins=(16, 16, 16, 16), spacing=12))
        self._show_time()
        QTimer.singleShot(0, self._load_frame)

    # ---- the frame
    def _time(self) -> float:
        return self.t0 + self.when.value() / 10.0

    def _show_time(self) -> None:
        t = self._time()
        self.when_label.setText(f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}" if t >= 3600
                                else f"{int(t // 60)}:{int(t % 60):02d}")

    def _load_frame(self) -> None:
        frame = self.source.frame(self.mid, self._time())
        if frame is None:
            self.note.setText("Couldn't read a frame there")
            return
        self.frame = frame[..., :3].copy() if frame.shape[2] == 4 else frame.copy()
        self.picker.set_image(_qimage(self.frame))
        self._refresh()

    # ---- the boxes
    def _mode(self, face: bool) -> None:
        self.picker.mode = "face" if face else "content"
        self.picker.update()

    def _clear(self) -> None:
        self.picker.boxes[self.picker.mode] = None
        self.picker.update()
        self._boxes_changed()

    def _boxes_changed(self) -> None:
        if self._auto_split:
            self._fit_split(refresh=False)
        self._refresh()

    def _split_changed(self, _v: float) -> None:
        self._auto_split = False
        self._refresh()

    def _fit_split(self, refresh: bool = True) -> None:
        face = self.layout_now()["face"]
        if face:
            self.split.set(round(ops.stack_split(self.media["width"], self.media["height"], face,
                                                 self.ed.seq["width"], self.ed.seq["height"]) * 100))
            self._auto_split = True
        if refresh:
            self._refresh()

    def layout_now(self) -> dict[str, Any]:
        """The layout as drawn: {"face": box or None, "content": box or None, "split": share of the height}."""
        face = ops._box(self.picker.boxes["face"]) if self.picker.boxes["face"] else None  # noqa: SLF001
        content = ops._box(self.picker.boxes["content"]) if self.picker.boxes["content"] else None  # noqa: SLF001
        return {"face": face, "content": content, "split": round(self.split.value() / 100.0, 3)}

    # ---- the result
    def _refresh(self) -> None:
        lay = self.layout_now()
        self.apply_btn.setEnabled(bool(lay["face"]))
        if not lay["face"] or self.frame is None:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Draw a box around\nthe webcam")
            self.note.setText("")
            return
        self.preview.setPixmap(QPixmap.fromImage(self.render_preview(lay)))
        self.note.setText("Captions sit on the line between the two.")

    def render_preview(self, lay: dict[str, Any], w: int | None = None, h: int | None = None) -> QImage:
        """The stacked frame, drawn by the same compositor the preview and the export use."""
        ed, sp, t = self.ed, lay["split"], self._time()
        W, H = ed.seq["width"], ed.seq["height"]
        g = ops.stack_geometry(self.media["width"], self.media["height"], lay["face"], lay["content"], sp, W, H)
        seq = M.new_sequence("webcam preview", W, H, ed.seq["fps"])
        bottom = M.video_clip(self.mid, 0.0, t, 1.0, fit="fill", x=g["x"], y=g["y"], region=[0, sp, 1, 1 - sp],
                              crop=g["bottom_crop"], mute=True)
        top = M.video_clip(self.mid, 0.0, t, 1.0, fit="fill", region=[0, 0, 1, sp], crop=g["top_crop"], mute=True)
        M.main_track(seq)["clips"].append(bottom)
        M.track_named(seq, "video", "Webcam")["clips"].append(top)
        img = self.comp.render(seq, 0.0, w or self.pw, h or self.ph, self.source).copy()
        p = QPainter(img)
        y = img.height() * sp
        p.setPen(QPen(QColor(theme.HOT), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(0, y), QPointF(img.width(), y))
        p.end()
        return img

    # ---- applying
    def _each(self, fn: Any) -> int:
        """Run fn on this Short, or on every Short of the project that has footage. Returns how many."""
        ed = self.ed
        if self.scope.currentData() != "all":
            fn()
            return 1
        here, n = ed.seq["id"], 0
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            for s in list(ed.project["sequences"]):
                if any(c["type"] == "video" for c in M.main_track(s)["clips"]):
                    ed.set_sequence(s["id"])
                    fn()
                    n += 1
        finally:
            ed.set_sequence(here)
            self.unsetCursor()
        return n

    def _apply(self) -> None:
        lay = self.layout_now()
        if not lay["face"]:
            return
        n = self._each(lambda: self.ed.stack_layout(lay["face"], lay["content"], lay["split"]))
        if self.remember.isChecked():
            ops.save_stream_layout(self.ed.project, lay, self.for_channel.isChecked() and bool(self.channel))
            self.ed.dirty = True
        hub.status.emit(f"Webcam on top: applied to {n} Short{'s' if n != 1 else ''}"
                        + ("; the agents will use it for new ones" if self.remember.isChecked() else ""))
        self.accept()

    def _remove(self) -> None:
        n = self._each(self.ed.clear_stack_layout)
        if self.remember.isChecked():
            ops.save_stream_layout(self.ed.project, None, self.for_channel.isChecked() and bool(self.channel))
            self.ed.dirty = True
        hub.status.emit(f"Webcam layout removed from {n} Short{'s' if n != 1 else ''}"
                        + ("; the agents won't use it for new ones" if self.remember.isChecked() else ""))
        self.accept()

    def done(self, code: int) -> None:
        self.source.close()
        super().done(code)


def open_webcam_dialog(clip_id: str | None = None, parent: QWidget | None = None) -> None:
    """Open the picker for a clip (or the selected one, or the first piece of footage in the Short)."""
    ed = hub.editor
    if ed is None:
        return
    clip = M.find_clip(ed.seq, clip_id)[1] if clip_id else None
    if clip is None or clip["type"] != "video":
        clip = next((c for c in sorted(M.main_track(ed.seq)["clips"], key=lambda c: c["start"]) if c["type"] == "video"), None)
    if clip is None:
        hub.status.emit("Add some footage first: there is nothing to pick the webcam from")
        return
    WebcamDialog(ed, clip, parent).exec()
