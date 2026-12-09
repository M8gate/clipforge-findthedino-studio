"""Reusable studio controls: layout helpers, double-click-reset Slider, clearable ColorButton,
CollapsibleSection, Badges, EmptyState, and text-focus guard."""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox,
                               QFrame, QHBoxLayout, QLabel, QLayout, QLineEdit, QPlainTextEdit, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QTextEdit, QToolButton, QVBoxLayout, QWidget)

from . import icons, theme


def is_text_input(w: Any) -> bool:
    """True when `w` is an editable text input widget."""
    if w is None:
        return False
    if isinstance(w, (QLineEdit, QAbstractSpinBox)):
        return True
    if isinstance(w, (QPlainTextEdit, QTextEdit)):
        return not w.isReadOnly()
    if isinstance(w, QComboBox):
        return w.isEditable()
    return False


def is_text_input_focused() -> bool:
    """True when the user is typing in any editable input (used to stop global shortcuts hijacking text entry)."""
    return is_text_input(QApplication.focusWidget())


def label(text: str, kind: str = "", wrap: bool = False) -> QLabel:
    lb = QLabel(text)
    if kind:
        lb.setObjectName(kind)
    lb.setWordWrap(wrap)
    return lb


def pill(text: str, tone: str = "neutral") -> QLabel:
    name = {"good": "pill_good", "warn": "pill_warn", "bad": "pill_bad", "accent": "pill_accent"}.get(tone, "pill")
    lb = QLabel(text)
    lb.setObjectName(name)
    return lb


def button(text: str, on: Callable[[], Any] | None = None, kind: str = "", tip: str = "",
           icon_name: str = "") -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setObjectName(kind)
    if tip:
        b.setToolTip(tip)
    if icon_name:
        col = "#FFFFFF" if kind == "primary" else (theme.BAD if kind == "danger" else theme.TEXT)
        b.setIcon(icons.icon(icon_name, col, 15))
        b.setIconSize(QSize(15, 15))
    if on:
        b.clicked.connect(lambda _=False: on())
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def hbox(*items: Any, spacing: int = 8, margins: tuple[int, int, int, int] = (0, 0, 0, 0)) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for it in items:
        if it is None:
            lay.addStretch(1)
        elif isinstance(it, QLayout):
            lay.addLayout(it)
        elif isinstance(it, int):
            lay.addSpacing(it)
        else:
            lay.addWidget(it)
    return lay


def vbox(*items: Any, spacing: int = 8, margins: tuple[int, int, int, int] = (0, 0, 0, 0)) -> QVBoxLayout:
    lay = QVBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for it in items:
        if it is None:
            lay.addStretch(1)
        elif isinstance(it, QLayout):
            lay.addLayout(it)
        elif isinstance(it, int):
            lay.addSpacing(it)
        else:
            lay.addWidget(it)
    return lay


def panel(layout: QLayout | None = None, name: str = "panel") -> QFrame:
    f = QFrame()
    f.setObjectName(name)
    if layout is not None:
        f.setLayout(layout)
    return f


def scroll(widget: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(widget)
    sa.setFrameShape(QFrame.Shape.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return sa


def combo(items: list[tuple[str, Any]] | list[str], on: Callable[[Any], Any] | None = None, current: Any = None) -> QComboBox:
    cb = QComboBox()
    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(10)
    for it in items:
        if isinstance(it, tuple):
            cb.addItem(it[0], it[1])
        else:
            cb.addItem(str(it), it)
    if current is not None:
        i = cb.findData(current)
        if i >= 0:
            cb.setCurrentIndex(i)
    if on:
        cb.activated.connect(lambda i: on(cb.itemData(i)))
    return cb


def set_combo(cb: QComboBox, value: Any) -> None:
    i = cb.findData(value)
    cb.blockSignals(True)
    if i < 0 and value not in (None, ""):
        cb.addItem(str(value), value)
        i = cb.count() - 1
    cb.setCurrentIndex(max(0, i))
    cb.blockSignals(False)


class _ResetSlider(QSlider):
    reset_requested = Signal()

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        self.reset_requested.emit()
        e.accept()


class Slider(QWidget):
    """A slider with a number box. Double-click the slider to reset to default."""
    changed = Signal(float)
    started = Signal()
    finished = Signal()

    def __init__(self, lo: float, hi: float, step: float = 1.0, decimals: int = 0, suffix: str = "",
                 default: float | None = None) -> None:
        super().__init__()
        self.lo, self.hi, self.step = lo, hi, step
        self.default = default
        self.slider = _ResetSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(1, int(round((hi - lo) / step))))
        if default is not None:
            self.slider.setToolTip(f"Double-click to reset ({default:g}{suffix})")
        self.box = QDoubleSpinBox()
        self.box.setRange(lo, hi)
        self.box.setDecimals(decimals)
        self.box.setSingleStep(step)
        self.box.setSuffix(suffix)
        self.box.setFixedWidth(68)
        self.slider.setMinimumWidth(42)
        self.box.setKeyboardTracking(False)
        self.setLayout(hbox(self.slider, self.box, spacing=6))
        self.slider.sliderPressed.connect(self.started.emit)
        self.slider.sliderReleased.connect(self.finished.emit)
        self.slider.valueChanged.connect(self._from_slider)
        self.slider.reset_requested.connect(self._reset)
        self.box.valueChanged.connect(self._from_box)

    def _reset(self) -> None:
        if self.default is None:
            return
        self.set(self.default)
        self.started.emit()
        self.changed.emit(float(self.default))
        self.finished.emit()

    def _from_slider(self, i: int) -> None:
        v = self.lo + i * self.step
        self.box.blockSignals(True)
        self.box.setValue(v)
        self.box.blockSignals(False)
        self.changed.emit(float(v))

    def _from_box(self, v: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round((v - self.lo) / self.step)))
        self.slider.blockSignals(False)
        self.started.emit()
        self.changed.emit(float(v))
        self.finished.emit()

    def set(self, v: float) -> None:
        v = max(self.lo, min(self.hi, float(v or 0)))
        for w in (self.slider, self.box):
            w.blockSignals(True)
        self.slider.setValue(int(round((v - self.lo) / self.step)))
        self.box.setValue(v)
        for w in (self.slider, self.box):
            w.blockSignals(False)

    def value(self) -> float:
        return float(self.box.value())


class ColorButton(QWidget):
    """Colour swatch picker. When allow_none=True, shows a clear (×) button and also supports right-click clear."""
    changed = Signal(str)

    def __init__(self, color: str = "#FFFFFF", allow_none: bool = False) -> None:
        super().__init__()
        self._color = color or ""
        self._allow_none = allow_none
        self._btn = QPushButton()
        self._btn.setFixedSize(46, 24)
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn.clicked.connect(self._pick)
        self._btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._btn.customContextMenuRequested.connect(lambda _p: self._clear() if self._allow_none else None)
        items: list[Any] = [self._btn]
        self._clr_btn: QToolButton | None = None
        if allow_none:
            self._clr_btn = QToolButton()
            self._clr_btn.setText("×")
            self._clr_btn.setFixedSize(22, 24)
            self._clr_btn.setToolTip("Clear colour (set to none)")
            self._clr_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._clr_btn.clicked.connect(self._clear)
            items.append(self._clr_btn)
        self.setLayout(hbox(*items, spacing=3))
        self.setMaximumWidth(74 if allow_none else 50)
        self._paint()

    def _paint(self) -> None:
        c = self._color or "transparent"
        self._btn.setStyleSheet(f"QPushButton {{ background: {c}; border: 1px solid #555B6E; border-radius: 6px; padding: 0; }}")
        self._btn.setText("" if self._color else "—")
        tip = (f"{self._color} (right-click to clear)" if self._allow_none else self._color) if self._color else "none"
        self._btn.setToolTip(tip)
        if self._clr_btn is not None:
            self._clr_btn.setEnabled(bool(self._color))

    def _pick(self) -> None:
        col = QColorDialog.getColor(QColor(self._color or "#FFFFFF"), self, "Pick a colour")
        if col.isValid():
            self._color = col.name().upper()
            self._paint()
            self.changed.emit(self._color)

    def _clear(self) -> None:
        if self._color:
            self._color = ""
            self._paint()
            self.changed.emit("")

    def set(self, color: str) -> None:
        self._color = color or ""
        self._paint()

    def value(self) -> str:
        return self._color


class CollapsibleSection(QWidget):
    """Expandable inspector section with chevron header."""

    def __init__(self, title: str, expanded: bool = True) -> None:
        super().__init__()
        self._title = title
        self._btn = QPushButton()
        self._btn.setObjectName("flat")
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn.setStyleSheet(
            f"QPushButton {{ text-align: left; color: {theme.MUTED}; font-size: 10px; font-weight: 700; "
            f"letter-spacing: 1px; padding: 5px 4px; border-bottom: 1px solid {theme.BORDER}; border-radius: 0; }}"
            f"QPushButton:hover {{ color: {theme.TEXT}; background: transparent; }}"
        )
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(0, 6, 0, 4)
        self.body_lay.setSpacing(6)
        self._expanded = expanded
        self._btn.clicked.connect(self.toggle)
        self._sync()
        self.setLayout(vbox(self._btn, self.body, spacing=2))

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._sync()

    def _sync(self) -> None:
        self._btn.setText(("▾  " if self._expanded else "▸  ") + self._title.upper())
        self.body.setVisible(self._expanded)


class EmptyState(QFrame):
    """Actionable studio empty state card with icon, title, subtitle, and optional CTA buttons."""

    def __init__(self, icon_name: str, title: str, subtitle: str, buttons: list[QPushButton] | None = None) -> None:
        super().__init__()
        self.setObjectName("card")
        ic = QLabel()
        ic.setPixmap(icons.icon(icon_name, theme.ACCENT_HI, 36).pixmap(36, 36))
        ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t = label(title, "h2")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub = label(subtitle, "muted", wrap=True)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setMaximumWidth(360)
        items: list[Any] = [None, ic, t, sub]
        if buttons:
            items.append(hbox(None, *buttons, None, spacing=8))
        items.append(None)
        self.setLayout(vbox(*items, spacing=10, margins=(24, 28, 24, 28)))


class Form(QWidget):
    """Label/control rows."""

    def __init__(self, label_width: int = 92) -> None:
        super().__init__()
        self.lw = label_width
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(6)

    def row(self, text: str, *widgets: QWidget, tip: str = "") -> QWidget:
        lb = QLabel(text)
        lb.setObjectName("muted")
        lb.setFixedWidth(self.lw)
        if tip:
            lb.setToolTip(tip)
        w = QWidget()
        lay = hbox(lb, *widgets, spacing=6)
        if widgets and all(x.maximumWidth() < 400 for x in widgets):
            lay.addStretch(1)                      # only small controls: keep them next to the label
        w.setLayout(lay)
        self.lay.addWidget(w)
        return w

    def head(self, text: str) -> QLabel:
        lb = QLabel(text.upper())
        lb.setStyleSheet(f"color: {theme.MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 1px; margin-top: 8px;")
        self.lay.addWidget(lb)
        return lb

    def add(self, w: QWidget | QLayout) -> None:
        if isinstance(w, QLayout):
            self.lay.addLayout(w)
        else:
            self.lay.addWidget(w)

    def end(self) -> None:
        self.lay.addStretch(1)


class LogView(QPlainTextEdit):
    def __init__(self, placeholder: str = "") -> None:
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumBlockCount(800)
        self.setPlaceholderText(placeholder)
        self.setStyleSheet(f"font-family: Consolas, monospace; font-size: 12px; color: {theme.MUTED};")

    def add(self, line: str) -> None:
        self.appendPlainText(line)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


def check(text: str, on: Callable[[bool], Any] | None = None, value: bool = False) -> QCheckBox:
    c = QCheckBox(text)
    c.setChecked(value)
    if on:
        c.toggled.connect(on)
    return c


class FlowLayout(QLayout):
    """Left-to-right layout that wraps (for chips and cards)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 8) -> None:
        super().__init__(parent)
        self._items: list[Any] = []
        self._gap = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: Any) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int) -> Any:  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int) -> Any:  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        return self._layout(QRect(0, 0, w, 0), True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._layout(rect, False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _layout(self, rect: QRect, test: bool) -> int:
        x, y, line = rect.x(), rect.y(), 0
        for it in self._items:
            hint = it.sizeHint()
            if x + hint.width() > rect.right() + 1 and line > 0:
                x, y, line = rect.x(), y + line + self._gap, 0
            if not test:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._gap
            line = max(line, hint.height())
        return y + line - rect.y()


def clear_layout(lay: QLayout) -> None:
    while lay.count():
        it = lay.takeAt(0)
        if it.widget():
            it.widget().deleteLater()
        elif it.layout():
            clear_layout(it.layout())


def expanding(w: QWidget) -> QWidget:
    w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    return w
