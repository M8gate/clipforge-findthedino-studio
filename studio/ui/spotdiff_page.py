"""The Spot Lab page: generate, preview, iterate, and batch-produce Spot-the-Difference Shorts."""
from __future__ import annotations

import inspect
import os
import random
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QMouseEvent, QPainter, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QFrame, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QTabWidget, QWidget)

from .. import store
from ..agents import spotdiff_agent as agent
from ..core import export as EXP
from ..core import model as M
from ..core import seekfind as SF
from ..core import spotdiff as SD
from ..core.compositor import Compositor, FrameSource
from ..gen import higgsfield, localvoice, narrator
from ..jobs import JOBS, Cancelled, check_cancel, current_cancel
from ..media import sfx as sfxlib
from . import icons, theme
from .state import hub
from .widgets import FlowLayout, Form, LogView, button, check, clear_layout, combo, hbox, label, panel, pill, vbox

IMG_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
_PREVIEW_PHASES: tuple[str, ...] = ("hook", "timer", "urgent", "reveal", "outro")
_MASCOT_ICON_CACHE: dict[str, QIcon] = {}


def _qimage_to_icon(img: QImage, size: int = 28) -> QIcon:
    """Scale a QImage crisply into a centered `size x size` transparent QIcon."""
    if img.isNull():
        return QIcon()
    scaled = img.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    ox = (size - scaled.width()) // 2
    oy = (size - scaled.height()) // 2
    p.drawImage(ox, oy, scaled)
    p.end()
    return QIcon(pm)


def _mascot_icon(mascot_id: str, size: int = 28, custom_path: str = "") -> QIcon:
    """Render a crisp 28x28 QIcon thumbnail for a mascot (using render_mascot_qimage if available, else render_mascot_bgra)."""
    if mascot_id == "__random__":
        return icons.icon("wand", theme.CYAN, min(20, size))
    if mascot_id == "custom" and (not custom_path or not Path(custom_path).exists()):
        return icons.icon("folder", theme.CYAN, min(20, size))
    key = f"{mascot_id}:{size}:{custom_path}"
    cached = _MASCOT_ICON_CACHE.get(key)
    if cached is not None:
        return cached
    icon = QIcon()
    try:
        render_qimg = getattr(SF, "render_mascot_qimage", None)
        if callable(render_qimg) and mascot_id != "custom":
            sig = inspect.signature(render_qimg)
            q_kwargs: dict[str, Any] = {}
            if "size" in sig.parameters:
                q_kwargs["size"] = max(56, size * 2)
            qimg = render_qimg(mascot_id, **q_kwargs)
            if isinstance(qimg, QImage) and not qimg.isNull():
                icon = _qimage_to_icon(qimg, size)
        if icon.isNull():
            bgra = SF.render_mascot_bgra(mascot_id, size=max(64, size * 2), custom_path=custom_path)
            if bgra is not None and getattr(bgra, "size", 0) > 0:
                rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
                h, w = rgba.shape[:2]
                qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
                icon = _qimage_to_icon(qimg, size)
    except Exception:  # noqa: BLE001
        icon = QIcon()
    if not icon.isNull():
        _MASCOT_ICON_CACHE[key] = icon
    return icon


def _call_generate_seekfind(out_dir: Path, *, manual_uv: tuple[float, float] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Call SF.generate_seekfind_puzzle passing `manual_uv` safely across seekfind versions."""
    if manual_uv is not None:
        sig = inspect.signature(SF.generate_seekfind_puzzle)
        if "manual_uv" in sig.parameters:
            kwargs["manual_uv"] = manual_uv
        elif "ai_spot" in sig.parameters and "ai_spot" not in kwargs:
            kwargs["ai_spot"] = {
                "x": float(manual_uv[0]),
                "y": float(manual_uv[1]),
                "peek": False,
                "spot_desc": "pinned by creator",
            }
    return SF.generate_seekfind_puzzle(out_dir, **kwargs)


def _seek_categories() -> list[tuple[str, str]]:
    """Return [(label, cat_key), ...] safely across seekfind versions (with or without SEEK_SCENE_CATEGORIES)."""
    raw = getattr(SF, "SEEK_SCENE_CATEGORIES", None)
    if not raw:
        return []
    out: list[tuple[str, str]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, str):
                lbl = v
            elif isinstance(v, dict):
                lbl = str(v.get("label") or v.get("name") or k)
            else:
                lbl = str(k)
            out.append((lbl, str(k)))
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                out.append((str(item[1]), str(item[0])))
            elif isinstance(item, str):
                out.append((item, item))
    return out


def _scenes_for_category(cat: str) -> list[tuple[str, str]]:
    """Return [(scene_id, scene_label), ...] for the given category safely across seekfind versions."""
    all_scenes = list(SF.SEEK_SCENES)
    if not cat or cat == "__all__":
        return all_scenes
    label_map = dict(all_scenes)
    fn = getattr(SF, "scenes_in_category", None)
    raw_items: Any = None
    if callable(fn):
        try:
            raw_items = fn(cat)
        except Exception:  # noqa: BLE001
            raw_items = None
    if raw_items is None:
        cats = getattr(SF, "SEEK_SCENE_CATEGORIES", None)
        if isinstance(cats, dict) and isinstance(cats.get(cat), (list, tuple, set)):
            raw_items = cats[cat]
    if not raw_items:
        return all_scenes
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in raw_items:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            sid, slbl = str(item[0]), str(item[1])
        else:
            sid = str(item)
            slbl = label_map.get(sid, sid.replace("_", " ").title())
        if sid not in seen:
            seen.add(sid)
            out.append((sid, slbl))
    return out or all_scenes


class ClickablePreview(QLabel):
    """9:16 Live Preview QLabel that converts clicks into exact normalized (u, v) on the letterboxed pixmap."""

    clicked_uv = Signal(float, float)

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self._click_enabled = True
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_click_enabled(self, enabled: bool) -> None:
        self._click_enabled = bool(enabled)
        self.setCursor(Qt.CursorShape.CrossCursor if self._click_enabled else Qt.CursorShape.ArrowCursor)

    def pixmap_rect(self) -> QRectF:
        """Return the drawn pixmap rectangle inside contentsRect() accounting for aspect-ratio letterboxing."""
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return QRectF()
        dpr = pm.devicePixelRatio() or 1.0
        pw = pm.width() / dpr
        ph = pm.height() / dpr
        if pw <= 0 or ph <= 0:
            return QRectF()
        cr = self.contentsRect()
        ox = cr.x() + (cr.width() - pw) * 0.5
        oy = cr.y() + (cr.height() - ph) * 0.5
        return QRectF(ox, oy, pw, ph)

    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self._click_enabled:
            rect = self.pixmap_rect()
            if rect.width() > 0 and rect.height() > 0:
                pos = e.position()
                u = (pos.x() - rect.x()) / rect.width()
                v = (pos.y() - rect.y()) / rect.height()
                if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                    self.clicked_uv.emit(round(float(u), 4), round(float(v), 4))
                    e.accept()
                    return
        super().mousePressEvent(e)


class SpotDiffPage(QWidget):
    """Dedicated Spot-the-Difference creator lab integrated directly with ClipForge's Compositor, Timeline & Exporter."""

    _preview_ready = Signal(int, object, list, str)

    def __init__(self) -> None:
        super().__init__()
        self._preview_gen = 0
        self._seed = random.randint(1000, 999999)
        self._phase = "timer"
        self._manual_uv: tuple[float, float] | None = None
        self._photos: list[str] = []
        self._seek_photos: list[str] = []
        self._custom_char = ""
        self._pair_a = ""
        self._pair_b = ""
        self._job: str | None = None
        self._last_project_id = ""
        self._last_exports_dir = ""
        self._last_preview_img: QImage | None = None
        self._preview_cache_lock = threading.Lock()
        self._preview_cache: tuple[Any, dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, float]] | None = None
        self._preview_tmp = Path(tempfile.mkdtemp(prefix="cfs_spotprev_"))
        self._filtered_seek_scenes: list[tuple[str, str]] = list(SF.SEEK_SCENES)
        self._music_initialized = False
        self._preview_ready.connect(self._on_preview_ready)

        # ---- Left: Generator Controls
        self.mode_tabs = QTabWidget()
        self.mode_tabs.setMaximumHeight(245)

        # Tab 0: Where's Tiny Dino? (Seek-and-Find flagship mode!)
        default_mascot = "pip_dino" if any(k == "pip_dino" for k, _ in SF.MASCOTS) else (SF.MASCOTS[0][0] if SF.MASCOTS else "pip_dino")
        mascot_items = [("🎲 Random Dino (Each Short)", "__random__")] + [(lbl, k) for k, lbl in SF.MASCOTS]
        self.mascot_box = combo(mascot_items, self._on_mascot_changed, default_mascot)
        self.mascot_box.setIconSize(QSize(26, 26))
        self._populate_mascot_icons()
        self.custom_char_btn = button("Choose PNG/JPG…", self._pick_custom_char, icon_name="folder")
        self.custom_char_btn.setVisible(False)

        # 200+ World Browser: Category filter + Live search + Scene combo + Surprise dice
        cat_items: list[tuple[str, str]] = [(f"All Worlds ({len(SF.SEEK_SCENES)})", "__all__")]
        for clbl, ckey in _seek_categories():
            c_scenes = _scenes_for_category(ckey)
            display_lbl = f"{clbl} ({len(c_scenes)})" if c_scenes and "(" not in clbl else clbl
            cat_items.append((display_lbl, ckey))
        self.seek_cat_box = combo(cat_items, None, "__all__")
        self.seek_cat_box.currentIndexChanged.connect(lambda _i: self._filter_seek_scenes())
        self.seek_cat_box.setToolTip("Filter worlds by category")

        self.seek_search = QLineEdit()
        self.seek_search.setPlaceholderText("Filter 200+ worlds (e.g. tokyo, space, sushi)…")
        self.seek_search.setClearButtonEnabled(True)
        self.seek_search.textChanged.connect(lambda _t: self._filter_seek_scenes())

        default_seek_scene = "dino_jungle" if any(k == "dino_jungle" for k, _ in SF.SEEK_SCENES) else (SF.SEEK_SCENES[0][0] if SF.SEEK_SCENES else "dino_jungle")
        self.seek_scene_box = combo([], lambda _v: self._schedule_preview())
        self._filter_seek_scenes(initial_select=default_seek_scene, trigger_preview=False)

        self.seek_dice_btn = button("🎲", self._roll_surprise_world, tip="Pick a surprise random world immediately in the live preview")
        self.seek_dice_btn.setFixedWidth(34)

        self.seek_batch = QSpinBox()
        self.seek_batch.setRange(1, 50)
        self.seek_batch.setValue(1)
        self.seek_batch.setToolTip("Number of Shorts to batch-generate (1–50)")

        self.random_batch_btn = button(
            "🎲 Random Batch (5×)",
            self._apply_random_batch,
            tip="Set Random Dino + Random World + Random Difficulty + 5-Short batch (click again to re-roll preview)",
        )
        self.seek_chips_wrap = QWidget()
        self.seek_chips_lay = FlowLayout(self.seek_chips_wrap, spacing=5)
        self.seek_chips_wrap.setVisible(False)
        t_seek = QWidget()
        fs = Form(82)
        fs.row("Character", self.mascot_box, self.custom_char_btn)
        fs.row("Worlds", self.seek_cat_box, self.seek_search)
        fs.row("Busy scene", self.seek_scene_box, self.seek_dice_btn, label("×", "muted"), self.seek_batch)
        fs.add(hbox(self.random_batch_btn, button("Or hide in your photo(s)…", self._add_seek_photos, icon_name="folder"),
                    None, spacing=6))
        fs.add(self.seek_chips_wrap)
        fs.end()
        t_seek.setLayout(vbox(fs, margins=(8, 6, 8, 6)))
        self.mode_tabs.addTab(t_seek, "Find the Dino")

        # Tab 1: Procedural Spot-the-Difference scenes
        self.scene_box = combo(
            [(f"All {len(SD.SCENES)} Scenes (Variety Pack)", "__all__")] + [(lbl, k) for k, lbl in SD.SCENES],
            lambda _v: self._schedule_preview(),
            "neon_city",
        )
        self.batch_count = QSpinBox()
        self.batch_count.setRange(1, 10)
        self.batch_count.setValue(1)
        self.batch_count.setToolTip("Number of Shorts to batch-generate into one project")
        t_proc = QWidget()
        fp = Form(96)
        fp.row("Scene", self.scene_box)
        fp.row("Batch size", self.batch_count, label("Short(s)", "muted"))
        fp.add(label("Zero external assets needed: renders crisp 3:2 vector-illustrated scenes with guaranteed fair differences.", "muted", wrap=True))
        fp.end()
        t_proc.setLayout(vbox(fp, margins=(8, 8, 8, 8)))
        self.mode_tabs.addTab(t_proc, "Spot Diff Pack")

        # Tab 2: Auto-Mutate Photos
        self.mut_mode_box = combo([(lbl, k) for k, lbl in SD.MUTATION_MODES], lambda _v: self._schedule_preview(), "add_delete")
        self.mut_mode_box.setToolTip(
            "Add & Delete: removes real objects and clones objects into empty matching spots.\n"
            "Balanced: mixes Add + Delete + max 1 crisp object recolor.\n"
            "AI Generative Edit: uses Gemini/OpenAI image editing when an API key is set."
        )
        self.photo_chips_wrap = QWidget()
        self.photo_chips_lay = FlowLayout(self.photo_chips_wrap, spacing=5)
        self.photo_empty = label("Add 1 or more photos. Auto-Mutate deletes & adds real objects cleanly.", "muted", wrap=True)
        t_photo = QWidget()
        t_photo.setLayout(
            vbox(
                hbox(button("Add photos…", self._add_photos, "primary", icon_name="folder"), self.mut_mode_box, spacing=6),
                self.photo_empty,
                self.photo_chips_wrap,
                None,
                spacing=6,
                margins=(8, 8, 8, 8),
            )
        )
        self.mode_tabs.addTab(t_photo, "Auto-Mutate Photo")

        # Tab 3: Compare Existing A / B Pair
        self.pair_a_lbl = label("Not chosen", "muted")
        self.pair_b_lbl = label("Not chosen", "muted")
        t_pair = QWidget()
        t_pair.setLayout(
            vbox(
                hbox(button("Choose Image A…", self._pick_a), self.pair_a_lbl, None),
                hbox(button("Choose Image B…", self._pick_b), self.pair_b_lbl, None),
                label("Already edited an image pair in Photoshop/AI? We auto-detect every change and circle it.", "muted", wrap=True),
                None,
                spacing=6,
                margins=(8, 8, 8, 8),
            )
        )
        self.mode_tabs.addTab(t_pair, "Compare A / B Pair")

        # Puzzle & style controls
        self.theme_box = combo(
            [("🎲 Random Theme (Each Short)", "__random__")] + [(v["name"], k) for k, v in SD.THEMES.items()],
            lambda _v: self._schedule_preview(),
            "arcade_midnight",
        )
        self.diff_box = combo(
            [("🎲 Random Difficulty (Each Short)", "__random__")] + [(v["label"], k) for k, v in SD.DIFFICULTIES.items()],
            self._on_diff_changed,
            "medium",
        )
        self.diff_dice_btn = button("🎲", self._roll_surprise_difficulty, tip="Roll a random difficulty immediately in the live preview")
        self.diff_dice_btn.setFixedWidth(34)
        self.num_diffs = QSpinBox()
        self.num_diffs.setRange(1, 5)
        self.num_diffs.setValue(3)
        self.num_diffs.valueChanged.connect(lambda _v: self._schedule_preview())
        self.countdown = QSpinBox()
        self.countdown.setRange(4, 15)
        self.countdown.setValue(8)
        self.countdown.setSuffix(" s")
        self.countdown.valueChanged.connect(lambda _v: self._schedule_preview())
        self.reveal_step = QDoubleSpinBox()
        self.reveal_step.setRange(1.0, 3.0)
        self.reveal_step.setSingleStep(0.15)
        self.reveal_step.setValue(1.65)
        self.reveal_step.setSuffix(" s")
        self.music_mood = combo([])
        self.music_mood.setToolTip("Background music track, mood, or random selection from your ClipForge Music library")
        self.sfx_pack_box = combo([])
        self.sfx_pack_box.setToolTip("Sound effects style: built-in Game-Show SFX, your custom SFX mix from Sounds tab, or No SFX")
        self.use_ai = check("Use AI Director for hooks, vision diff descriptions & tags", value=True)
        self.with_voice = check("Add Narrator voiceover (hook + outro)", self._sync_voice_ui, value=False)
        self.voice_engine = combo(narrator.ENGINES, lambda _v: self._fill_voices(), current="windows")
        self.voice_char = combo([])
        self.sample_btn = button("Sample", self._sample_voice, tip="Hear a short preview of this voice character", icon_name="play")
        self.tts_variant = combo([(e, e) for e in higgsfield.SPEECH_ENGINES], current="elevenlabs")
        self.hf_refresh_btn = button("Refresh voices", self._refresh_hf_voices, tip="Fetch your Higgsfield / ElevenLabs voice list")
        self.add_f5_btn = button("Add voice sample…", self._add_f5_voice, icon_name="plus",
                                 tip="Clone a voice from a 5–12s clean audio/video clip (F5-TTS)")
        self.notes = QLineEdit()
        self.notes.setPlaceholderText('Optional Director notes (e.g. "1% IQ test vibe", "cozy late-night tone")')
        self.proj_name = QLineEdit()
        self.proj_name.setPlaceholderText("Optional project name (auto-named if left blank)")

        self.player = QMediaPlayer(self)
        self._aout = QAudioOutput(self)
        self.player.setAudioOutput(self._aout)

        cfg_form = Form(108)
        cfg_form.row("Visual theme", self.theme_box)
        cfg_form.row("Difficulty", self.diff_box, self.diff_dice_btn, label("Diffs", "muted"), self.num_diffs)
        cfg_form.row("Timer / Reveal", self.countdown, label("per diff", "muted"), self.reveal_step)
        cfg_form.row("Music / SFX", self.music_mood, self.sfx_pack_box)
        cfg_form.add(self.with_voice)
        cfg_form.row("Voice model", self.voice_engine)
        self.char_row = cfg_form.row("Character", self.voice_char, self.sample_btn)
        self.hf_row = cfg_form.row("TTS engine", self.tts_variant, self.hf_refresh_btn)
        self.f5_row = cfg_form.row("Custom voice", self.add_f5_btn)
        cfg_form.row("Project name", self.proj_name)
        cfg_form.end()
        self._fill_music_tracks()
        self._fill_voices()
        self._sync_voice_ui(False)

        self.build_btn = button("Generate & Open in Edit", self.start_build, "primary", icon_name="create")
        self.build_export_btn = button(
            "Build & Export MP4",
            self.start_build_and_export,
            icon_name="export",
            tip="Generate the puzzle Short(s) and immediately render 1080×1920 MP4s into the project's exports folder",
        )
        self.reroll_btn = button("Re-roll", self._reroll, tip="Pick a fresh randomized seed and re-render the live preview", icon_name="wand")
        self.model_note = label("", "muted", wrap=True)

        left = vbox(
            label("Spot-the-Difference Lab", "h1"),
            label("Automated puzzle Shorts: verified visual differences, radial countdown, game-show SFX, AI vision copy, and a real editable timeline.", "muted", wrap=True),
            self.mode_tabs,
            cfg_form,
            self.use_ai,
            self.notes,
            hbox(self.reroll_btn, None, self.build_export_btn, self.build_btn, spacing=6),
            self.model_note,
            spacing=8,
            margins=(16, 14, 16, 14),
        )

        # ---- Center: Live 9:16 Compositor Preview
        self.preview_lbl = ClickablePreview("Rendering preview…")
        self.preview_lbl.setMinimumSize(270, 480)
        self.preview_lbl.setStyleSheet(f"background: {theme.BG}; border: 1px solid {theme.BORDER}; border-radius: 10px; color: {theme.MUTED};")
        self.preview_lbl.clicked_uv.connect(self._on_preview_clicked)

        self.pin_status = label("Click preview to pin Tiny Dino's hiding spot", "muted")
        self.auto_spot_btn = button("Auto spot", self._clear_manual_uv, tip="Clear pinned spot and use automatic hiding-spot placement")
        self.auto_spot_btn.setVisible(False)
        self.pin_row = QWidget()
        self.pin_row.setLayout(hbox(self.pin_status, None, self.auto_spot_btn, spacing=6, margins=(0, 0, 0, 0)))

        self.phase_btns: dict[str, QPushButton] = {}
        phase_row_items: list[Any] = []
        for pkey, ptitle in (("hook", "Hook"), ("timer", "Timer"), ("urgent", "2s Left"), ("reveal", "Reveal"), ("outro", "Outro")):
            b = button(ptitle, lambda k=pkey: self._set_phase(k))
            b.setCheckable(True)
            b.setChecked(pkey == self._phase)
            self.phase_btns[pkey] = b
            phase_row_items.append(b)
        self.play_preview_btn = button(
            "▶ Play",
            tip="Cycle live through Hook → Timer → 2s Left → Reveal → Outro every 0.9s",
        )
        self.play_preview_btn.setCheckable(True)
        self.play_preview_btn.toggled.connect(self._toggle_preview_play)
        phase_row_items.append(self.play_preview_btn)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(900)
        self._play_timer.timeout.connect(self._advance_preview_phase)

        self.diff_badge = pill("3 verified diffs", "good")
        self.diff_list = QListWidget()
        self.diff_list.setMaximumHeight(125)
        mid = vbox(
            hbox(label("Live 9:16 Preview", "h2"), None, self.diff_badge),
            self.preview_lbl,
            self.pin_row,
            hbox(*phase_row_items, spacing=4),
            label("Detected / Verified Differences", "muted"),
            self.diff_list,
            spacing=7,
            margins=(14, 14, 14, 14),
        )
        mid.setStretch(1, 1)

        # ---- Right: Live Log & Spot-Diff Projects
        self.log = LogView("Spot-the-Difference pipeline logs show here.")
        self.projects = QListWidget()
        self.projects.itemDoubleClicked.connect(lambda it: self._open_project(it.data(Qt.ItemDataRole.UserRole)))
        self.open_folder_btn = button(
            "Open Folder",
            self._open_exports_folder,
            icon_name="folder",
            tip="Open the selected project's exports folder in Explorer",
        )
        right = vbox(
            label("Pipeline Log", "h2"),
            self.log,
            label("Spot-Diff Projects", "h2"),
            self.projects,
            hbox(
                button("Open in Edit", self._open_selected, "primary", icon_name="edit"),
                button("Export", self._export_selected, icon_name="export"),
                self.open_folder_btn,
                None,
                button("Delete", self._delete_selected, "danger", icon_name="trash"),
                spacing=6,
            ),
            spacing=8,
            margins=(16, 14, 16, 14),
        )
        right.setStretch(1, 2)
        right.setStretch(3, 3)

        self.setLayout(hbox(panel(left), panel(mid), panel(right), spacing=10, margins=(10, 10, 10, 10)))
        self.layout().setStretch(0, 5)
        self.layout().setStretch(1, 4)
        self.layout().setStretch(2, 4)

        self.mode_tabs.currentChanged.connect(self._on_mode_changed)
        hub.job_log.connect(lambda jid, line: self.log.add(line) if jid == self._job else None)
        hub.project_changed.connect(self.refresh_projects)
        hub.library_changed.connect(self.refresh)
        self._sync_pin_ui()
        self.refresh()
        self._schedule_preview()

    # ------------------------------------------------------------ UI helpers
    def _fill_music_tracks(self) -> None:
        """Populate Music & SFX combos dynamically from ClipForge's live Sounds library."""
        cur_music = self.music_mood.currentData() if self._music_initialized else None
        cur_sfx = self.sfx_pack_box.currentData() if self._music_initialized else None
        try:
            sounds = sfxlib.all_sounds()
        except Exception:  # noqa: BLE001
            sounds = []
        custom_music = [e for e in sounds if e.get("kind") == "music" and not e.get("builtin")]
        custom_sfx = [e for e in sounds if e.get("kind") == "sfx" and not e.get("builtin")]

        n_m = len(custom_music)
        song_lbl = "song" if n_m == 1 else "songs"
        music_items: list[tuple[str, str]] = [
            (f"🎲 Random from My Music ({n_m} {song_lbl})", "__my_random__"),
            ("🎲 Random (All Music)", "__all_random__"),
            ("Mood: Upbeat", "upbeat"),
            ("Mood: Tense", "tense"),
            ("Mood: Lofi", "lofi"),
            ("Mood: Funny", "funny"),
            ("No music", "none"),
        ]
        for e in custom_music:
            name = str(e.get("name") or "").strip()
            if name:
                music_items.append((f"🎵 {name[:42]}", f"track:{name}"))

        self.music_mood.blockSignals(True)
        self.music_mood.clear()
        for lbl, data in music_items:
            self.music_mood.addItem(lbl, data)
        default_music = "__my_random__" if custom_music else "upbeat"
        target_music = cur_music if (cur_music is not None and self.music_mood.findData(cur_music) >= 0) else default_music
        idx_m = self.music_mood.findData(target_music)
        if idx_m >= 0:
            self.music_mood.setCurrentIndex(idx_m)
        self.music_mood.blockSignals(False)

        n_s = len(custom_sfx)
        sfx_lbl = "sound" if n_s == 1 else "sounds"
        sfx_items: list[tuple[str, str]] = [
            ("Game-Show SFX", "gameshow"),
            (f"My Custom SFX Mix ({n_s} {sfx_lbl})", "my_sfx"),
            ("No SFX", "none"),
        ]
        self.sfx_pack_box.blockSignals(True)
        self.sfx_pack_box.clear()
        for lbl, data in sfx_items:
            self.sfx_pack_box.addItem(lbl, data)
        target_sfx = cur_sfx if (cur_sfx is not None and self.sfx_pack_box.findData(cur_sfx) >= 0) else "gameshow"
        idx_s = self.sfx_pack_box.findData(target_sfx)
        if idx_s >= 0:
            self.sfx_pack_box.setCurrentIndex(idx_s)
        self.sfx_pack_box.blockSignals(False)
        self._music_initialized = True

    def _filter_seek_scenes(self, *, initial_select: str | None = None, trigger_preview: bool = True) -> None:
        """Filter `seek_scene_box` by active category + search text while keeping Random World at index 0."""
        cat = self.seek_cat_box.currentData() or "__all__"
        query = self.seek_search.text().strip().lower()
        base = _scenes_for_category(str(cat))
        if query:
            tokens = query.split()
            filtered = [(k, lbl) for k, lbl in base if all(tok in f"{k} {lbl}".lower() for tok in tokens)]
        else:
            filtered = list(base)
        self._filtered_seek_scenes = filtered

        prev = self.seek_scene_box.currentData()
        filter_active = (cat != "__all__") or bool(query)

        self.seek_scene_box.blockSignals(True)
        self.seek_scene_box.clear()
        self.seek_scene_box.addItem("🎲 Random World (Unique per Short)", "__random__")
        if filtered:
            all_lbl = (
                f"All {len(filtered)} Matching Worlds (Variety Pack)"
                if filter_active
                else f"All {len(SF.SEEK_SCENES)} Busy Scenes (Variety Pack)"
            )
            self.seek_scene_box.addItem(all_lbl, "__all__")
            for k, lbl in filtered:
                self.seek_scene_box.addItem(lbl, k)

        if initial_select is not None and self.seek_scene_box.findData(initial_select) >= 0:
            self.seek_scene_box.setCurrentIndex(self.seek_scene_box.findData(initial_select))
        elif prev == "__random__":
            self.seek_scene_box.setCurrentIndex(0)
        elif prev and prev != "__all__" and self.seek_scene_box.findData(prev) >= 0:
            self.seek_scene_box.setCurrentIndex(self.seek_scene_box.findData(prev))
        elif filtered:
            idx_first = self.seek_scene_box.findData(filtered[0][0])
            self.seek_scene_box.setCurrentIndex(idx_first if idx_first >= 0 else 0)
        else:
            self.seek_scene_box.setCurrentIndex(0)
        self.seek_scene_box.blockSignals(False)

        if trigger_preview:
            self._schedule_preview()

    def _roll_surprise_world(self) -> None:
        """Pick a surprise concrete world from the active pool and render it immediately in the live preview."""
        pool = [k for k, _ in self._filtered_seek_scenes] or [k for k, _ in SF.SEEK_SCENES]
        if not pool:
            return
        cur = self.seek_scene_box.currentData()
        choices = [k for k in pool if k != cur] or pool
        picked = random.choice(choices)
        idx = self.seek_scene_box.findData(picked)
        self._manual_uv = None
        self._sync_pin_ui()
        self._seed = random.randint(1000, 999999)
        if idx >= 0:
            self.seek_scene_box.blockSignals(True)
            self.seek_scene_box.setCurrentIndex(idx)
            self.seek_scene_box.blockSignals(False)
        self._schedule_preview()
        world_lbl = dict(SF.SEEK_SCENES).get(picked, picked)
        hub.status.emit(f"Rolled world: {world_lbl}")

    def _apply_random_batch(self) -> None:
        """One-click setup for a multi-Short batch of random dinos in random worlds."""
        already_random = (
            self.mascot_box.currentData() == "__random__"
            and self.seek_scene_box.currentData() == "__random__"
            and self.seek_batch.value() >= 5
        )
        if not already_random:
            self.mascot_box.blockSignals(True)
            idx_m = self.mascot_box.findData("__random__")
            if idx_m >= 0:
                self.mascot_box.setCurrentIndex(idx_m)
            self.mascot_box.blockSignals(False)
            self.custom_char_btn.setVisible(False)

            self.seek_scene_box.blockSignals(True)
            idx_s = self.seek_scene_box.findData("__random__")
            if idx_s >= 0:
                self.seek_scene_box.setCurrentIndex(idx_s)
            self.seek_scene_box.blockSignals(False)

            self.diff_box.blockSignals(True)
            idx_d = self.diff_box.findData("__random__")
            if idx_d >= 0:
                self.diff_box.setCurrentIndex(idx_d)
            self.diff_box.blockSignals(False)

            if self.seek_batch.value() < 5:
                self.seek_batch.setValue(5)

        self._manual_uv = None
        self._sync_pin_ui()
        self._seed = random.randint(1000, 999999)
        self._schedule_preview()
        hub.status.emit(f"Random Batch ready: {self.seek_batch.value()}× unique Dinos, Worlds & Difficulties")

    def _fill_voices(self) -> None:
        engine = self.voice_engine.currentData() or "windows"
        cur = self.voice_char.currentData()
        self.voice_char.blockSignals(True)
        self.voice_char.clear()
        found = narrator.voices(engine)
        if not found:
            placeholder = {
                "higgsfield": "Click Refresh voices (or connect Higgsfield)",
                "piper": "No Piper .onnx voices found",
                "f5": "Click Add voice sample… first",
            }.get(engine, "Default voice")
            self.voice_char.addItem(placeholder, "")
        for name, vid in found:
            self.voice_char.addItem(name, vid)
        if cur and self.voice_char.findData(cur) >= 0:
            self.voice_char.setCurrentIndex(self.voice_char.findData(cur))
        self.voice_char.blockSignals(False)
        self.hf_row.setVisible(engine == "higgsfield")
        self.f5_row.setVisible(engine == "f5")

    def _sync_voice_ui(self, on: bool) -> None:
        on = bool(on)
        for w in (self.voice_engine, self.voice_char, self.sample_btn, self.tts_variant, self.hf_refresh_btn, self.add_f5_btn):
            w.setEnabled(on)

    def _sample_voice(self) -> None:
        engine = self.voice_engine.currentData() or "windows"
        voice_id = self.voice_char.currentData() or ""
        variant = self.tts_variant.currentData() or "elevenlabs"
        out = self._preview_tmp / f"voice_sample_{random.randint(1000, 9999)}.wav"
        self.sample_btn.setEnabled(False)
        hub.status.emit("Generating voice sample…")

        def work(log: Any) -> None:
            try:
                narrator.speak("Can you spot all 3 differences before the timer hits zero?", out, log, engine, voice_id, 1, variant)
            finally:
                narrator.release()

        def done(job: dict[str, Any]) -> None:
            self.sample_btn.setEnabled(self.with_voice.isChecked())
            if job["status"] == "done" and out.exists():
                self.player.stop()
                self.player.setSource(QUrl())
                self.player.setSource(QUrl.fromLocalFile(str(out)))
                self.player.play()
                hub.status.emit("Playing voice sample")
            else:
                hub.status.emit("Couldn't preview voice: " + (job.get("error") or "stopped"))

        if hub.run("narrator", work, done) is None:
            self.sample_btn.setEnabled(self.with_voice.isChecked())

    def _refresh_hf_voices(self) -> None:
        self.hf_refresh_btn.setEnabled(False)
        hub.status.emit("Refreshing Higgsfield voices…")

        def done(job: dict[str, Any]) -> None:
            self.hf_refresh_btn.setEnabled(self.with_voice.isChecked())
            self._fill_voices()
            hub.status.emit("Voices updated" if job["status"] == "done" else f"Higgsfield: {job.get('error')}")

        if hub.run("higgsfield", lambda log: higgsfield.connect(), done) is None:
            self.hf_refresh_btn.setEnabled(self.with_voice.isChecked())

    def _add_f5_voice(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Pick a 5–12 second voice sample", "",
            "Audio or video (*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mov *.mkv *.webm)",
        )
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Add F5 voice", "Name this voice character:", text=Path(path).stem[:30])
        if not ok or not name.strip():
            return
        made: dict[str, Any] = {}

        def done(job: dict[str, Any]) -> None:
            v = made.get("voice")
            if job["status"] != "done" or not v:
                hub.status.emit("Couldn't add voice: " + (job.get("error") or "stopped"))
                return
            self._fill_voices()
            idx = self.voice_char.findData(v["id"])
            if idx >= 0:
                self.voice_char.setCurrentIndex(idx)
            hub.status.emit(f'Added voice "{v["name"]}" — click Sample to hear it')

        hub.run("narrator", lambda log: made.__setitem__("voice", localvoice.add_voice(path, name.strip(), log)), done)

    def _roll_surprise_difficulty(self) -> None:
        """Roll a random concrete difficulty and update the timer & live preview immediately."""
        pool = list(SD.DIFFICULTIES.keys())
        if not pool:
            return
        cur = self.diff_box.currentData()
        choices = [k for k in pool if k != cur] or pool
        picked = random.choice(choices)
        idx = self.diff_box.findData(picked)
        if idx >= 0:
            self.diff_box.blockSignals(True)
            self.diff_box.setCurrentIndex(idx)
            self.diff_box.blockSignals(False)
        rec = SD.DIFFICULTIES.get(picked, {}).get("countdown", 8)
        self.countdown.blockSignals(True)
        self.countdown.setValue(int(rec))
        self.countdown.blockSignals(False)
        self._seed = random.randint(1000, 999999)
        self._schedule_preview()
        hub.status.emit(f"Rolled difficulty: {SD.DIFFICULTIES[picked]['label']} ({rec}s timer)")

    def _on_diff_changed(self, diff_key: str) -> None:
        if diff_key in SD.DIFFICULTIES:
            rec = SD.DIFFICULTIES[diff_key].get("countdown", 8)
            self.countdown.blockSignals(True)
            self.countdown.setValue(int(rec))
            self.countdown.blockSignals(False)
        self._schedule_preview()

    def _populate_mascot_icons(self) -> None:
        for i in range(self.mascot_box.count()):
            mid = self.mascot_box.itemData(i)
            if not mid:
                continue
            ic = _mascot_icon(str(mid), 28, self._custom_char if mid == "custom" else "")
            if not ic.isNull():
                self.mascot_box.setItemIcon(i, ic)

    def _on_mode_changed(self, _idx: int) -> None:
        self._sync_pin_ui()
        self._schedule_preview()

    def _sync_pin_ui(self) -> None:
        is_seek = self.mode_tabs.currentIndex() == 0
        self.preview_lbl.set_click_enabled(is_seek)
        self.preview_lbl.setToolTip(
            "Click anywhere on the preview to pin the Tiny Dino's exact hiding spot!" if is_seek else ""
        )
        self.pin_row.setVisible(is_seek)
        if self._manual_uv is not None:
            u, v = self._manual_uv
            self.pin_status.setText(f"Pinned spot ({int(round(u * 100))}%, {int(round(v * 100))}%)")
            self.pin_status.setStyleSheet(f"color: {theme.CYAN}; font-weight: 600;")
            self.auto_spot_btn.setVisible(True)
        else:
            self.pin_status.setText("Click preview to pin Tiny Dino's hiding spot")
            self.pin_status.setStyleSheet("")
            self.auto_spot_btn.setVisible(False)

    def _on_preview_clicked(self, u: float, v: float) -> None:
        if self.mode_tabs.currentIndex() != 0:
            return
        cu = round(max(0.04, min(0.96, float(u))), 4)
        cv = round(max(0.04, min(0.96, float(v))), 4)
        self._manual_uv = (cu, cv)
        self._sync_pin_ui()
        self._schedule_preview()

    def _clear_manual_uv(self) -> None:
        if self._manual_uv is None:
            return
        self._manual_uv = None
        self._sync_pin_ui()
        self._schedule_preview()

    def _toggle_preview_play(self, playing: bool) -> None:
        if playing:
            self.play_preview_btn.setText("■ Stop")
            if self._phase == _PREVIEW_PHASES[-1]:
                self._set_phase(_PREVIEW_PHASES[0], stop_play=False)
            self._play_timer.start()
        else:
            self._play_timer.stop()
            self.play_preview_btn.setText("▶ Play")

    def _advance_preview_phase(self) -> None:
        idx = (_PREVIEW_PHASES.index(self._phase) + 1) % len(_PREVIEW_PHASES) if self._phase in _PREVIEW_PHASES else 0
        self._set_phase(_PREVIEW_PHASES[idx], stop_play=False)

    def stop_preview_play(self) -> None:
        if self.play_preview_btn.isChecked():
            self.play_preview_btn.setChecked(False)
        else:
            self._play_timer.stop()
            self.play_preview_btn.setText("▶ Play")

    def _set_phase(self, key: str, *, stop_play: bool = True) -> None:
        if stop_play and self.play_preview_btn.isChecked():
            self.play_preview_btn.setChecked(False)
        self._phase = key
        for k, b in self.phase_btns.items():
            b.setChecked(k == key)
        self._schedule_preview()

    def _reroll(self) -> None:
        self._manual_uv = None
        self._sync_pin_ui()
        self._seed = random.randint(1000, 999999)
        self._schedule_preview()

    def _on_mascot_changed(self, val: str) -> None:
        is_custom = val == "custom"
        self.custom_char_btn.setVisible(is_custom)
        if is_custom and not self._custom_char:
            self._pick_custom_char()
        else:
            self._schedule_preview()

    def _pick_custom_char(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Choose character image (PNG/JPG — white backgrounds removed automatically)", "", IMG_FILTER)
        if f:
            self._custom_char = f
            self.custom_char_btn.setText(Path(f).name[:18])
            self._populate_mascot_icons()
            self._schedule_preview()

    def _add_seek_photos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Choose photo(s) to hide the character inside", "", IMG_FILTER)
        seen = set(self._seek_photos)
        for f in files:
            if f not in seen:
                self._seek_photos.append(f)
                seen.add(f)
        self._rebuild_seek_chips()
        self._schedule_preview()

    def _remove_seek_photo(self, path: str) -> None:
        self._seek_photos = [p for p in self._seek_photos if p != path]
        self._rebuild_seek_chips()
        self._schedule_preview()

    def _rebuild_seek_chips(self) -> None:
        clear_layout(self.seek_chips_lay)
        for path in self._seek_photos:
            chip = QPushButton(f"{Path(path).name[:22]}  ×")
            chip.setObjectName("chip")
            chip.setToolTip(f"{path}\nClick to remove")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _=False, p=path: self._remove_seek_photo(p))
            self.seek_chips_lay.addWidget(chip)
        self.seek_chips_wrap.setVisible(bool(self._seek_photos))

    def _add_photos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add photos to auto-mutate", "", IMG_FILTER)
        seen = set(self._photos)
        for f in files:
            if f not in seen:
                self._photos.append(f)
                seen.add(f)
        self._rebuild_photo_chips()
        self._schedule_preview()

    def _remove_photo(self, path: str) -> None:
        self._photos = [p for p in self._photos if p != path]
        self._rebuild_photo_chips()
        self._schedule_preview()

    def _rebuild_photo_chips(self) -> None:
        clear_layout(self.photo_chips_lay)
        for path in self._photos:
            chip = QPushButton(f"{Path(path).name[:24]}  ×")
            chip.setObjectName("chip")
            chip.setToolTip(f"{path}\nClick to remove")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _=False, p=path: self._remove_photo(p))
            self.photo_chips_lay.addWidget(chip)
        self.photo_empty.setVisible(not self._photos)
        self.photo_chips_wrap.setVisible(bool(self._photos))

    def _pick_a(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Choose Image A (Original)", "", IMG_FILTER)
        if f:
            self._pair_a = f
            self.pair_a_lbl.setText(Path(f).name[:36])
            self._schedule_preview()

    def _pick_b(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Choose Image B (Edited)", "", IMG_FILTER)
        if f:
            self._pair_b = f
            self.pair_b_lbl.setText(Path(f).name[:36])
            self._schedule_preview()

    # ------------------------------------------------------------ live async compositor preview
    def _schedule_preview(self) -> None:
        self._preview_gen += 1
        gen = self._preview_gen
        mode_idx = self.mode_tabs.currentIndex()
        seed = self._seed

        raw_seek_scene = self.seek_scene_box.currentData()
        seek_pool = [k for k, _ in self._filtered_seek_scenes] or [k for k, _ in SF.SEEK_SCENES] or ["dino_jungle"]
        if raw_seek_scene == "__random__":
            seek_scene = random.Random(seed ^ 0xC0DE).choice(seek_pool)
        elif raw_seek_scene == "__all__" or not raw_seek_scene:
            seek_scene = seek_pool[0]
        else:
            seek_scene = str(raw_seek_scene)

        raw_mascot_id = self.mascot_box.currentData() or "pip_dino"
        if raw_mascot_id == "__random__":
            mascot_pool = [k for k, _ in SF.MASCOTS if k not in ("custom", "__random__")] or ["pip_dino"]
            mascot_id = random.Random(seed ^ 0x5A17).choice(mascot_pool)
        else:
            mascot_id = str(raw_mascot_id)

        custom_char = self._custom_char
        seek_photo0 = self._seek_photos[0] if self._seek_photos else ""
        scene = self.scene_box.currentData()
        if scene == "__all__":
            scene = SD.SCENES[0][0]
        count = self.num_diffs.value()
        raw_diff = self.diff_box.currentData() or "medium"
        if raw_diff == "__random__":
            diff_pool = list(SD.DIFFICULTIES.keys()) or ["medium"]
            diff_lvl = random.Random(seed ^ 0xD1FF).choice(diff_pool)
        else:
            diff_lvl = str(raw_diff)
        raw_theme_id = self.theme_box.currentData() or "arcade_midnight"
        if raw_theme_id == "__random__":
            theme_pool = list(SD.THEMES.keys()) or ["arcade_midnight"]
            theme_id = random.Random(seed ^ 0xBEEF).choice(theme_pool)
        else:
            theme_id = str(raw_theme_id)
        countdown = self.countdown.value()
        phase = self._phase
        manual_uv = self._manual_uv if mode_idx == 0 else None
        photo0 = self._photos[0] if self._photos else ""
        mut_mode = self.mut_mode_box.currentData() or "add_delete"
        pa, pb = self._pair_a, self._pair_b
        is_random_roll = (raw_mascot_id == "__random__") or (raw_seek_scene == "__random__") or (raw_diff == "__random__")
        out_dir = self._preview_tmp / f"p_{gen}"
        cache_key = (
            mode_idx, seek_scene, mascot_id, is_random_roll, custom_char, seek_photo0, scene, count,
            diff_lvl, theme_id, countdown, seed, manual_uv, photo0, mut_mode, pa, pb,
        )

        def render_work() -> None:
            try:
                cached = None
                with self._preview_cache_lock:
                    if self._preview_cache is not None and self._preview_cache[0] == cache_key:
                        cached = self._preview_cache

                if cached is not None:
                    _ck, proj, seq, diffs_out, t_map = cached
                else:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    if mode_idx == 0:
                        if mascot_id == "custom" and (not custom_char or not Path(custom_char).exists()):
                            self._preview_ready.emit(gen, None, [], "Click Choose PNG/JPG… to pick your custom character.")
                            return
                        puzzle = _call_generate_seekfind(
                            out_dir,
                            manual_uv=manual_uv,
                            source_path=seek_photo0 or None,
                            scene=seek_scene,
                            mascot_id=mascot_id,
                            custom_char_path=custom_char,
                            difficulty=diff_lvl,
                            seed=seed,
                        )
                        copy_data = agent._fallback_seekfind_copy(puzzle, countdown)
                        proj = M.new_project("Preview")
                        seq = agent.build_seekfind_sequence(
                            proj, puzzle, copy_data, out_dir, lambda _m: None,
                            theme_id=theme_id, countdown=countdown,
                            with_voice=False, music_mood="none",
                        )
                        t_intro = 0.65
                        t_reveal = t_intro + countdown
                        t_outro = t_reveal + 3.2
                        t_map = {
                            "hook": 0.35,
                            "timer": t_intro + 2.2,
                            "urgent": max(t_intro + 0.2, t_reveal - 1.4),
                            "reveal": t_reveal + 1.4,
                            "outro": t_outro + 0.6,
                        }
                        pin_tag = " · pinned" if manual_uv is not None else ""
                        world_label = (
                            Path(seek_photo0).name
                            if seek_photo0
                            else dict(SF.SEEK_SCENES).get(seek_scene, puzzle.get("scene_name") or seek_scene)
                        )
                        roll_prefix = "🎲 " if is_random_roll else ""
                        diff_tag = f" · {SD.DIFFICULTIES.get(diff_lvl, {}).get('label', diff_lvl)}" if raw_diff == "__random__" else ""
                        diffs_out = [{
                            "index": 1,
                            "u": puzzle["u"],
                            "v": puzzle["v"],
                            "desc": (
                                f"{roll_prefix}{puzzle['mascot_name']} · {world_label}{diff_tag} · "
                                f"{'peeking out' if puzzle['peek'] else 'standing'} "
                                f"({puzzle['zoom']['zoom']}x zoom reveal{pin_tag})"
                            ),
                        }]
                    else:
                        if mode_idx == 1:
                            puzzle = SD.generate_procedural_pair(out_dir, scene=scene, count=count, difficulty=diff_lvl, seed=seed)
                        elif mode_idx == 2:
                            if not photo0 or not Path(photo0).exists():
                                self._preview_ready.emit(gen, None, [], "Add a photo on the left to preview object add/delete mutations.")
                                return
                            prev_mode = "add_delete" if mut_mode == "ai_edit" else mut_mode
                            puzzle = SD.generate_photo_pair(photo0, out_dir, count=count, difficulty=diff_lvl, seed=seed, mutation_mode=prev_mode)
                        else:
                            if not pa or not pb or not Path(pa).exists() or not Path(pb).exists():
                                self._preview_ready.emit(gen, None, [], "Choose both Image A and Image B to preview detection.")
                                return
                            puzzle = SD.detect_pair_differences(pa, pb, out_dir, max_diffs=count, difficulty=diff_lvl)

                        copy_data = agent._fallback_copy(puzzle, countdown)
                        proj = M.new_project("Preview")
                        seq = agent.build_spotdiff_sequence(
                            proj, puzzle, copy_data, out_dir, lambda _m: None,
                            theme_id=theme_id, countdown=countdown, reveal_per_diff=1.65,
                            with_voice=False, music_mood="none",
                        )
                        n = max(1, len(puzzle["differences"]))
                        t_intro = 0.65
                        t_reveal = t_intro + countdown
                        t_outro = t_reveal + n * 1.65 + 0.65
                        t_map = {
                            "hook": 0.35,
                            "timer": t_intro + 2.2,
                            "urgent": max(t_intro + 0.2, t_reveal - 1.4),
                            "reveal": t_reveal + 0.45 + (n - 1) * 1.65,
                            "outro": t_outro + 0.6,
                        }
                        diffs_out = puzzle["differences"]

                    with self._preview_cache_lock:
                        self._preview_cache = (cache_key, proj, seq, diffs_out, t_map)

                t_sample = t_map.get(phase, t_map.get("timer", 2.0))
                src = FrameSource(proj, use_proxy=False)
                try:
                    img = Compositor(proj).render(seq, t_sample, 360, 640, src)
                finally:
                    src.close()
                self._preview_ready.emit(gen, img, diffs_out, "")
            except Exception as ex:  # noqa: BLE001
                try:
                    self._preview_ready.emit(gen, None, [], str(ex))
                except RuntimeError:
                    pass

        threading.Thread(target=render_work, daemon=True).start()

    def _render_scaled_preview(self) -> None:
        img = self._last_preview_img
        if img is None or img.isNull():
            return
        pm = QPixmap.fromImage(img).scaled(
            self.preview_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_lbl.setPixmap(pm)

    def _on_preview_ready(self, gen: int, img: Any, diffs: list, err: str) -> None:
        if gen != self._preview_gen:
            return
        self.diff_list.clear()
        for d in diffs:
            self.diff_list.addItem(f"#{d['index']}  ·  {d.get('desc', 'change')}   ({int(d['u']*100)}%, {int(d['v']*100)}%)")
        self.diff_badge.setText(f"{len(diffs)} verified diff{'s' if len(diffs) != 1 else ''}" if diffs else "0 diffs")
        if isinstance(img, QImage) and not img.isNull():
            self._last_preview_img = img
            self._render_scaled_preview()
        else:
            self._last_preview_img = None
            self.preview_lbl.setPixmap(QPixmap())
            self.preview_lbl.setText(err or "Preview unavailable")

    def resizeEvent(self, e: Any) -> None:  # noqa: N802
        super().resizeEvent(e)
        # Keep preview scaled crisply when window resizes
        if self._last_preview_img is not None and not self._last_preview_img.isNull():
            self._render_scaled_preview()

    # ------------------------------------------------------------ build pipeline
    def _collect_specs(self) -> list[dict[str, Any]]:
        mode_idx = self.mode_tabs.currentIndex()
        count = self.num_diffs.value()
        diff_lvl = self.diff_box.currentData()
        if mode_idx == 0:
            mascot_id = self.mascot_box.currentData() or "pip_dino"
            if mascot_id == "custom" and (not self._custom_char or not Path(self._custom_char).exists()):
                return []
            extra: dict[str, Any] = {"manual_uv": self._manual_uv} if self._manual_uv is not None else {}
            if self._seek_photos:
                return [{"mode": "seek_find", "source": p, "mascot_id": mascot_id, "custom_char": self._custom_char,
                         "difficulty": diff_lvl, "seed": self._seed + i * 37, **extra} for i, p in enumerate(self._seek_photos)]
            scene = self.seek_scene_box.currentData() or "__random__"
            n_batch = self.seek_batch.value()
            cat = self.seek_cat_box.currentData() or "__all__"
            filter_active = (cat != "__all__") or bool(self.seek_search.text().strip())
            filtered_ids = [k for k, _ in self._filtered_seek_scenes]
            if scene == "__all__":
                pool = filtered_ids if (filter_active and filtered_ids) else [k for k, _ in SF.SEEK_SCENES]
                if not pool:
                    return []
                n_batch = max(n_batch, min(len(pool), 12))
                return [{"mode": "seek_find", "scene": pool[i % len(pool)], "mascot_id": mascot_id,
                         "custom_char": self._custom_char, "difficulty": diff_lvl, "seed": self._seed + i * 97, **extra}
                        for i in range(n_batch)]
            pool_extra: dict[str, Any] = (
                {"scene_pool": list(filtered_ids)}
                if (scene == "__random__" and filter_active and filtered_ids)
                else {}
            )
            return [{"mode": "seek_find", "scene": scene, "mascot_id": mascot_id, "custom_char": self._custom_char,
                     "difficulty": diff_lvl, "seed": self._seed + i * 97, **extra, **pool_extra} for i in range(n_batch)]
        if mode_idx == 1:
            scene = self.scene_box.currentData()
            n_batch = self.batch_count.value()
            if scene == "__all__":
                n_batch = max(n_batch, len(SD.SCENES))
                return [{"mode": "procedural", "scene": SD.SCENES[i % len(SD.SCENES)][0], "count": count,
                         "difficulty": diff_lvl, "seed": self._seed + i * 97} for i in range(n_batch)]
            return [{"mode": "procedural", "scene": scene, "count": count,
                     "difficulty": diff_lvl, "seed": self._seed + i * 97} for i in range(n_batch)]
        if mode_idx == 2:
            mut_mode = self.mut_mode_box.currentData() or "add_delete"
            return [{"mode": "auto_photo", "source": p, "count": count, "difficulty": diff_lvl,
                     "mutation_mode": mut_mode, "seed": self._seed + i * 31} for i, p in enumerate(self._photos)]
        if self._pair_a and self._pair_b:
            return [{"mode": "image_pair", "image_a": self._pair_a, "image_b": self._pair_b,
                     "count": count, "difficulty": diff_lvl}]
        return []

    def start_build(self) -> None:
        self._run_build(export_mp4=False)

    def start_build_and_export(self) -> None:
        self._run_build(export_mp4=True)

    def _run_build(self, *, export_mp4: bool = False) -> None:
        specs = self._collect_specs()
        if not specs:
            hub.status.emit("Choose a scene, photo(s), or Image A + B pair first")
            return
        self.stop_preview_play()
        self.build_btn.setEnabled(False)
        self.build_export_btn.setEnabled(False)
        self.log.clear()
        opts: dict[str, Any] = dict(
            project_name=self.proj_name.text().strip(),
            theme_id=self.theme_box.currentData(),
            difficulty=self.diff_box.currentData(),
            countdown=self.countdown.value(),
            reveal_per_diff=float(self.reveal_step.value()),
            use_ai=self.use_ai.isChecked(),
            with_voice=self.with_voice.isChecked(),
            voice_engine=self.voice_engine.currentData() or "windows",
            voice_name=self.voice_char.currentData() or "",
            tts_variant=self.tts_variant.currentData() or "elevenlabs",
            music_mood=self.music_mood.currentData(),
            notes=self.notes.text().strip(),
        )
        sfx_pack = self.sfx_pack_box.currentData() or "gameshow"
        if "sfx_pack" in inspect.signature(agent.create_spotdiff_project).parameters:
            opts["sfx_pack"] = sfx_pack
        created: dict[str, Any] = {}

        def work(log: Any) -> None:
            proj = agent.create_spotdiff_project(specs, log, **opts)
            created["id"] = proj["id"]
            created["name"] = proj["name"]
            created["n"] = len(proj["sequences"])
            if export_mp4:
                exp_dir = store.project_dir(proj["id"]) / "exports"
                exp_dir.mkdir(parents=True, exist_ok=True)
                seqs = proj.get("sequences") or []
                exported: list[str] = []
                cancel_ev = current_cancel()
                for idx, seq in enumerate(seqs, 1):
                    check_cancel()
                    raw_name = str(seq.get("name") or f"short_{idx}")
                    safe_name = "".join(ch if ch.isalnum() or ch in (" ", "-", "_") else "_" for ch in raw_name).strip()
                    safe_name = "_".join(safe_name.split())[:60] or f"short_{idx:02d}"
                    out_mp4 = exp_dir / f"{idx:02d}_{safe_name}.mp4"
                    log(f"export [{idx}/{len(seqs)}] rendering 1080×1920 MP4 -> {out_mp4.name}…")
                    last_pct = [-1]

                    def _prog(frac: float, msg: str, _i: int = idx, _n: int = len(seqs), _lp: list[int] = last_pct) -> None:
                        pct = int(round(frac * 100))
                        if pct >= 100 or _lp[0] < 0 or pct - _lp[0] >= 10:
                            _lp[0] = pct
                            log(f"export [{_i}/{_n}] {pct}% · {msg}")

                    try:
                        EXP.export_sequence(
                            proj,
                            seq,
                            out_mp4,
                            width=1080,
                            height=1920,
                            fps=float(seq.get("fps") or 30),
                            quality="high",
                            loudnorm=True,
                            progress=_prog,
                            cancel=cancel_ev,
                        )
                    except EXP.ExportCancelled as ex:
                        raise Cancelled(str(ex)) from ex
                    exported.append(str(out_mp4))
                created["exports_dir"] = str(exp_dir)
                created["exported"] = exported
                log(f"exported {len(exported)} MP4(s) to {exp_dir}")

        def done(job: dict[str, Any]) -> None:
            self.build_btn.setEnabled(True)
            self.build_export_btn.setEnabled(True)
            self.refresh_projects()
            if job["status"] == "done" and created.get("id"):
                self._last_project_id = created["id"]
                if export_mp4 and created.get("exports_dir"):
                    self._last_exports_dir = created["exports_dir"]
                    n_exp = len(created.get("exported") or [])
                    hub.status.emit(f"Built & exported {n_exp} MP4(s) -> {self._last_exports_dir} (click Open Folder to view)")
                else:
                    hub.status.emit(f"Built {created['n']} Spot-Diff Short(s) — opening in Edit!")
                hub.open_project(created["id"])
                hub.goto.emit("edit")
            else:
                hub.status.emit(f"Spot-Diff build failed: {job.get('error')}")

        jid = hub.run("spotdiff_export" if export_mp4 else "spotdiff", work, done)
        if jid is None:
            self.build_btn.setEnabled(True)
            self.build_export_btn.setEnabled(True)
        else:
            self._job = jid

    # ------------------------------------------------------------ projects list
    def refresh(self) -> None:
        self._fill_music_tracks()
        prof = store.get_profile(store.model_for("director")) or {}
        if prof.get("provider") == "mock":
            self.model_note.setText("Director model: Mock (fast built-in templates). Pick a vision model in Settings for AI-written scene callouts.")
        else:
            vis = "vision enabled ✓" if prof.get("vision") else "text mode"
            self.model_note.setText(f"Director model: {prof.get('label', '?')} ({vis}) · Style: Spot the Difference")
        self.refresh_projects()

    def refresh_projects(self) -> None:
        cur = self.projects.currentItem().data(Qt.ItemDataRole.UserRole) if self.projects.currentItem() else self._last_project_id
        self.projects.clear()
        for p in store.list_projects():
            full = store.read_json(store.project_dir(p["id"]) / "project.json") or {}
            is_sd = (full.get("agent") or {}).get("mode") == "spot_diff" or any(
                (s.get("meta") or {}).get("style") == "spot_diff" for s in full.get("sequences", [])
            )
            tag = "🎯  " if is_sd else "🎬  "
            it = QListWidgetItem(f"{tag}{p['name'][:44]}   ·   {p['sequences']} edit(s)   ·   {p['updated'].replace('T', ' ')[:16]}")
            it.setData(Qt.ItemDataRole.UserRole, p["id"])
            self.projects.addItem(it)
            if p["id"] == cur:
                self.projects.setCurrentItem(it)

    def _open_project(self, pid: str) -> None:
        try:
            hub.open_project(pid)
            hub.goto.emit("edit")
        except KeyError as e:
            hub.status.emit(str(e))

    def _open_selected(self) -> None:
        it = self.projects.currentItem()
        if it:
            self._open_project(it.data(Qt.ItemDataRole.UserRole))

    def _export_selected(self) -> None:
        it = self.projects.currentItem()
        if it:
            try:
                hub.open_project(it.data(Qt.ItemDataRole.UserRole))
                hub.goto.emit("export")
            except KeyError as e:
                hub.status.emit(str(e))

    def _open_exports_folder(self) -> None:
        target: Path | None = None
        it = self.projects.currentItem()
        if it:
            pid = it.data(Qt.ItemDataRole.UserRole)
            exp = store.project_dir(pid) / "exports"
            pdir = store.project_dir(pid)
            target = exp if exp.exists() else (pdir if pdir.exists() else None)
        if target is None and self._last_exports_dir and Path(self._last_exports_dir).exists():
            target = Path(self._last_exports_dir)
        if target is None and self._last_project_id:
            exp = store.project_dir(self._last_project_id) / "exports"
            pdir = store.project_dir(self._last_project_id)
            target = exp if exp.exists() else (pdir if pdir.exists() else None)
        if target is None:
            hub.status.emit("Select a project or run Build & Export MP4 first")
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(target))  # type: ignore[attr-defined]
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        except Exception as ex:  # noqa: BLE001
            hub.status.emit(f"Couldn't open folder: {ex}")

    def _delete_selected(self) -> None:
        it = self.projects.currentItem()
        if not it:
            return
        pid = it.data(Qt.ItemDataRole.UserRole)
        if JOBS.running_for(pid):
            hub.status.emit("Wait for the active job to finish before deleting")
            return
        if QMessageBox.question(self, "Delete project", "Delete this project and its generated assets?") == QMessageBox.StandardButton.Yes:
            if hub.editor and hub.editor.project["id"] == pid:
                hub.close_project()
            store.delete_project(pid)
            self.refresh_projects()
