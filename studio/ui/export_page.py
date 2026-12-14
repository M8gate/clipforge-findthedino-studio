"""The Export page: render one edit or all of them to a folder, or publish straight to YouTube Shorts & Facebook Reels."""
from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QProgressBar, QWidget)

from .. import store
from ..config import DATA
from ..core import export
from ..core import model as M
from ..core.compositor import Compositor, FrameSource
from ..media import facebook, youtube
from . import theme
from .state import hub
from .widgets import Form, LogView, button, check, combo, hbox, label, panel, scroll, set_combo, vbox

RIGHTS = [("my own content", "own"), ("used with the creator's permission", "permission"), ("not cleared yet", "unknown")]

# Approximate total bitrate (Mbps) used for live file-size estimates per quality tier at 1080p
_EST_MBPS = {"draft": 4.0, "high": 9.5, "max": 18.0}


class FacebookConnectDialog(QDialog):
    """Connect a Facebook Page for direct Reels publishing via Meta Graph API."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Connect Facebook Page (Reels)")
        self.resize(580, 380)
        self._closed = False

        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.token_edit.setPlaceholderText("Paste Facebook Page Access Token (or User Token with pages_manage_posts)…")
        self.show_tok = check("Show", lambda on: self.token_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password), value=False)

        self.page_id_edit = QLineEdit()
        self.page_id_edit.setPlaceholderText("Optional: numeric Facebook Page ID (only needed if auto-detect finds 0 Pages)")
        self.app_id = QLineEdit()
        self.app_id.setPlaceholderText("Optional: Meta App ID (upgrades to never-expiring Page token)")
        self.app_secret = QLineEdit()
        self.app_secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.app_secret.setPlaceholderText("Optional: Meta App Secret")

        f = Form(104)
        f.row("Access token", self.token_edit, self.show_tok)
        f.row("Page ID", self.page_id_edit)
        f.row("App ID", self.app_id)
        f.row("App Secret", self.app_secret)
        f.end()

        self.status_lbl = label("Stored locally in data/facebook/config.json — never shared anywhere else.", "muted", wrap=True)
        self.open_btn = button("Open Meta Graph Explorer ↗", lambda: QDesktopServices.openUrl(QUrl(facebook.EXPLORER_URL)))
        self.connect_btn = button("Connect Facebook Page", self._connect, "primary")
        self.cancel_btn = button("Cancel", self.reject)

        guide = label(
            "<b>Quick setup (Meta Graph API):</b><br>"
            "1. Open Meta Graph API Explorer, choose your Meta App &amp; your <b>Facebook Page</b>.<br>"
            "2. Add permissions <code>pages_manage_posts</code> &amp; <code>pages_read_engagement</code> (plus <code>pages_show_list</code> for a User token) and click <b>Generate Access Token</b>.<br>"
            "3. Paste the token below. Adding App ID + App Secret automatically exchanges a User token into a <b>never-expiring Page token</b>.",
            "muted",
            wrap=True,
        )

        self.setLayout(vbox(
            label("Connect Facebook Page for Reels", "h2"),
            guide,
            hbox(self.open_btn, None),
            f,
            self.status_lbl,
            hbox(None, self.cancel_btn, self.connect_btn, spacing=8),
            spacing=10,
            margins=(16, 14, 16, 14),
        ))

    def _connect(self) -> None:
        tok = self.token_edit.text().strip()
        pid = self.page_id_edit.text().strip()
        aid = self.app_id.text().strip()
        asec = self.app_secret.text().strip()
        if not tok:
            self.status_lbl.setText("Paste a Facebook Page or User Access Token first.")
            return
        self.connect_btn.setEnabled(False)
        self.status_lbl.setText("Verifying token & fetching your Facebook Page(s)…")
        res: dict[str, Any] = {}

        def work(_log: Any) -> None:
            res["st"] = facebook.connect_with_token(tok, aid, asec, page_id_hint=pid)

        def done(job: dict[str, Any]) -> None:
            if self._closed:
                return
            self.connect_btn.setEnabled(True)
            if job["status"] == "done" and res.get("st"):
                st = res["st"]
                n_pages = len(st.get("pages") or [])
                hub.status.emit(f'Connected Facebook Page "{st["page_name"]}" ({n_pages} page(s) available)')
                self.accept()
            else:
                self.status_lbl.setText(f'<span style="color:{theme.BAD}">{job.get("error") or "Connection failed"}</span>')

        if hub.run("facebook", work, done) is None:
            self.connect_btn.setEnabled(True)

    def closeEvent(self, e: Any) -> None:  # noqa: N802
        self._closed = True
        super().closeEvent(e)

    def reject(self) -> None:
        self._closed = True
        super().reject()

    def accept(self) -> None:
        self._closed = True
        super().accept()


class ExportPage(QWidget):
    progress = Signal(float, str)
    _thumb_ready = Signal(int, object)
    _seq_meta_ready = Signal(str, str, dict)

    def __init__(self) -> None:
        super().__init__()
        s = store.load_settings()
        self._thumb_gen = 0
        self.seqs = QListWidget()
        self.seqs.currentItemChanged.connect(lambda it, _p: self._update_preview_and_est())
        self.seqs.itemChanged.connect(lambda _it: self._update_estimate())

        self.thumb = QLabel("Select an edit to preview")
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setFixedSize(124, 220)
        self.thumb.setStyleSheet(f"background: {theme.BG}; border: 1px solid {theme.BORDER}; border-radius: 8px; color: {theme.MUTED}; font-size: 11px;")
        self.preview_info = label("Open a project with at least one clip to export.", "muted", wrap=True)
        self.estimate = label("", "pill")
        preview_card = QFrame()
        preview_card.setObjectName("card")
        preview_card.setLayout(hbox(self.thumb, vbox(label("Render preview & estimate", "h2"), self.preview_info, self.estimate, None, spacing=6), spacing=12, margins=(10, 10, 10, 10)))

        self.dest = combo(
            [
                ("Save to a folder on this PC", "folder"),
                ("Publish to Facebook Reels (nothing is kept on this PC)", "facebook"),
                ("Publish to Facebook Reels and keep a copy", "facebook_both"),
                ("Publish to YouTube (nothing is kept on this PC)", "youtube"),
                ("Publish to YouTube and keep a copy", "both"),
                ("Publish to YouTube + Facebook Reels", "yt_fb"),
                ("Publish to YouTube + Facebook Reels and keep a copy", "all"),
            ],
            lambda _v: self._layout(),
            s.get("export_dest", "folder"),
        )
        self.platform = combo(
            [(v["name"], k) for k, v in export.PLATFORMS.items()],
            lambda _v: (self._note(), self._update_estimate()),
            current=s.get("platform", "shorts"),
        )
        self.res = combo([(k, v) for k, v in export.RESOLUTIONS.items()], lambda _v: self._update_estimate())
        self.quality = combo(
            [("High (recommended)", "high"), ("Maximum", "max"), ("Draft (fast)", "draft")],
            lambda _v: self._update_estimate(),
        )
        self.fps = combo([("Same as the sequence", 0.0), ("30 fps", 30.0), ("60 fps", 60.0)], lambda _v: self._update_estimate())
        self.folder = QLineEdit(s.get("export_dir", ""))
        self.loud = check("Normalise loudness to −14 LUFS (what the platforms expect)", value=s.get("loudnorm", True))
        self.srt = check("Also save captions as .srt", value=True)
        self.details = check("Also save title, description and hashtags as .txt", value=True)
        self.cover = check("Also save a cover image", value=True)
        self.note = label("", "muted", wrap=True)
        # ---- folder
        self.folder_row = QWidget()
        self.folder_row.setLayout(
            vbox(
                hbox(label("Save to", "muted"), self.folder, button("Browse…", self._browse, icon_name="folder"), button("Open folder", self._open)),
                self.srt,
                self.details,
                self.cover,
            )
        )
        # ---- YouTube
        self.yt_state = label("", "", wrap=True)
        self.yt_connect = button("Connect YouTube", self._connect, "primary")
        self.yt_copy = button(
            "Use my ClipForge connection",
            self._copy_clipforge,
            tip="Copies the Google client file and YouTube sign-in ClipForge already has",
        )
        self.yt_file = button("Choose client file…", self._client_file, tip="A Google OAuth 'Desktop app' client JSON (see the README)")
        self.yt_off = button("Disconnect", self._disconnect)
        self.privacy = combo(
            [
                ("Private (only you; change it on YouTube when you're happy)", "private"),
                ("Unlisted (anyone with the link)", "unlisted"),
                ("Public", "public"),
            ],
            lambda v: store.save_settings({"youtube_privacy": v}),
            s.get("youtube_privacy", "private"),
        )
        self.rights = combo([(f"This footage is {t}", k) for t, k in RIGHTS], self._set_rights)
        self.rights_note = label("", "", wrap=True)
        self.shorts_tag = check("Add #Shorts to the description of vertical videos under 3 minutes", value=True)
        self.yt_row = QWidget()
        self.yt_row.setLayout(
            vbox(
                label("YouTube", "h2"),
                self.yt_state,
                hbox(self.yt_connect, self.yt_copy, self.yt_file, self.yt_off, None),
                hbox(label("Visibility", "muted"), self.privacy, None),
                self.shorts_tag,
            )
        )
        # ---- Facebook Reels
        self.fb_state = label("", "", wrap=True)
        self.fb_connect = button("Connect Facebook Page…", self._connect_fb, "primary")
        self.fb_off = button("Disconnect", self._disconnect_fb)
        self.fb_page_box = combo([], self._pick_fb_page)
        self.fb_page_row = QWidget()
        self.fb_page_row.setLayout(hbox(label("Page", "muted"), self.fb_page_box, None, margins=(0, 0, 0, 0)))
        self.fb_publish_state = combo(
            [
                ("Publish immediately (Public Facebook Reel)", "PUBLISHED"),
                ("Save as Draft (review in Meta Business Suite)", "DRAFT"),
            ],
            lambda v: store.save_settings({"facebook_state": v}),
            s.get("facebook_state", "PUBLISHED"),
        )
        self.fb_gap = combo(
            [
                ("Back to back (looks automated to Meta)", 0),
                ("2 minutes apart", 2),
                ("5 minutes apart", 5),
                ("10 minutes apart", 10),
                ("20 minutes apart", 20),
                ("30 minutes apart", 30),
                ("1 hour apart", 60),
            ],
            lambda v: store.save_settings({"facebook_gap_min": v}),
            s.get("facebook_gap_min", 10),
        )
        self.fb_gap.setToolTip(
            "Leaves this much time between Reels posted to your Page, counted from the last one this app posted. "
            "A burst of Reels seconds apart is what gets a new Meta app flagged as spam."
        )
        self.fb_reels_tag = check("Add #Reels and hashtags to the Facebook caption", value=True)
        self.fb_row = QWidget()
        self.fb_row.setLayout(
            vbox(
                label("Facebook Reels", "h2"),
                self.fb_state,
                hbox(self.fb_connect, self.fb_off, None),
                self.fb_page_row,
                hbox(label("Publish as", "muted"), self.fb_publish_state, None),
                hbox(label("Space Reels", "muted"), self.fb_gap, None),
                self.fb_reels_tag,
            )
        )
        # ---- Shared publishing rights bar
        self.rights_row = QWidget()
        self.rights_row.setLayout(vbox(hbox(self.rights, None), self.rights_note, spacing=4, margins=(0, 0, 0, 0)))

        for box, chars in ((self.privacy, 42), (self.fb_publish_state, 42), (self.rights, 38), (self.res, 22), (self.fps, 18), (self.quality, 18), (self.platform, 16)):
            box.setMinimumContentsLength(chars)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.state = label("", "muted")
        self.log = LogView("Exports and uploads show up here.")
        self.go = button("Export selected", self.start, "primary", icon_name="export")
        self.stop = button("Stop", self._stop, icon_name="stop")
        self.stop.setEnabled(False)
        self.view = button("Open on YouTube", self._view, tip="Open the selected edit's YouTube page")
        self.view_fb = button("Open on Facebook", self._view_fb, tip="Open the selected edit's Facebook Reel")
        self.empty_note = label("No sequences with clips yet. Open a project in Edit first.", "muted", wrap=True)
        left = vbox(
            label("Export", "h1"),
            label(
                "Tick the edits to render. Each is rendered at full quality from the original footage, exactly as the preview shows it.",
                "muted",
                wrap=True,
            ),
            self.empty_note,
            self.seqs,
            preview_card,
            hbox(
                button("Select all", lambda: self._tick(True)),
                button("None", lambda: self._tick(False)),
                button("Only approved", self._approved),
                None,
                self.view,
                self.view_fb,
            ),
            margins=(16, 16, 16, 16),
        )
        left.setStretch(3, 1)
        cfg_wrap = QWidget()
        cfg_wrap.setLayout(vbox(
            label("Where to", "h2"),
            self.dest,
            hbox(label("For", "muted"), self.platform, label("Size", "muted"), self.res, None),
            hbox(label("Quality", "muted"), self.quality, label("Frame rate", "muted"), self.fps, None),
            self.note,
            self.loud,
            self.folder_row,
            self.fb_row,
            self.yt_row,
            self.rights_row,
            None,
            spacing=8,
            margins=(0, 0, 4, 0),
        ))
        cfg_scroll = scroll(cfg_wrap)
        right = vbox(
            cfg_scroll,
            hbox(self.go, self.stop, None),
            self.bar,
            self.state,
            self.log,
            spacing=8,
            margins=(16, 14, 16, 14),
        )
        right.setStretch(0, 3)
        right.setStretch(4, 2)
        self.setLayout(hbox(panel(left), panel(right), spacing=10, margins=(10, 10, 10, 10)))
        self.layout().setStretch(0, 4)
        self.layout().setStretch(1, 5)
        self._cancel = threading.Event()
        self._job: str | None = None
        self.progress.connect(self._on_progress)
        self._thumb_ready.connect(self._on_thumb_ready)
        self._seq_meta_ready.connect(self._apply_seq_meta)
        hub.job_log.connect(self._log_line)
        hub.project_changed.connect(self.refresh)
        hub.edited.connect(lambda w: self.refresh() if w in ("sequence", "sequence_list") else None)
        self.refresh()
        self._note()

    def showEvent(self, _e: Any) -> None:  # noqa: N802
        self.refresh()

    # ------------------------------------------------------------ preview & size estimate
    def _on_thumb_ready(self, gen: int, img: Any) -> None:
        if gen != self._thumb_gen:
            return
        if isinstance(img, QImage) and not img.isNull():
            pm = QPixmap.fromImage(img).scaled(
                self.thumb.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.thumb.setPixmap(pm)
        else:
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("Preview unavailable")

    def _update_preview_and_est(self) -> None:
        self._update_estimate()
        ed = hub.editor
        it = self.seqs.currentItem()
        if ed is None or it is None:
            self._thumb_gen += 1
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("No edit selected")
            self.preview_info.setText("Open a project with at least one edit to see a render preview.")
            return
        sid = it.data(Qt.ItemDataRole.UserRole)
        with ed.lock:
            seq = next((s for s in ed.project["sequences"] if s["id"] == sid), None)
            if seq is None:
                return
            seq_copy = copy.deepcopy(seq)
            proj_snap = {"id": ed.project.get("id"), "media": copy.deepcopy(ed.project.get("media", {}))}
        dur = M.content_duration(seq_copy)
        title = seq_copy["meta"].get("title") or seq_copy["name"]
        self.preview_info.setText(f"{title[:52]}\n{dur:.1f}s · {seq_copy['width']}×{seq_copy['height']} @ {seq_copy.get('fps', 30):g} fps")
        self._thumb_gen += 1
        gen = self._thumb_gen

        def render_thumb() -> None:
            img: QImage | None = None
            src = FrameSource(proj_snap, use_proxy=True)
            try:
                t_sample = min(1.0, max(0.1, dur / 4.0))
                img = Compositor(proj_snap).render(seq_copy, t_sample, 240, 426, src)
            except Exception:  # noqa: BLE001
                img = None
            finally:
                src.close()
            try:
                self._thumb_ready.emit(gen, img)
            except RuntimeError:
                pass

        threading.Thread(target=render_thumb, daemon=True).start()

    def _update_estimate(self) -> None:
        ed = hub.editor
        if ed is None or self.seqs.count() == 0:
            self.estimate.setText("0 selected")
            return
        ids = {
            self.seqs.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.seqs.count())
            if self.seqs.item(i).checkState() == Qt.CheckState.Checked
        }
        seqs = [s for s in ed.project["sequences"] if s["id"] in ids]
        if not seqs:
            self.estimate.setText("Tick an edit to estimate size")
            return
        total_dur = sum(M.content_duration(s) for s in seqs)
        w, h = self.res.currentData()
        res_scale = (w * h) / float(1080 * 1920)
        q_mbps = _EST_MBPS.get(self.quality.currentData(), 9.5) * max(0.35, res_scale)
        fps_val = float(self.fps.currentData() or 30.0)
        if fps_val >= 55:
            q_mbps *= 1.35
        mb = (total_dur * q_mbps) / 8.0
        self.estimate.setText(f"{len(seqs)} edit(s) · {total_dur:.0f}s · est. ~{mb:.1f} MB ({q_mbps:.1f} Mbps)")

    # ------------------------------------------------------------ state
    def refresh(self) -> None:
        ed = hub.editor
        ticked = {
            self.seqs.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.seqs.count())
            if self.seqs.item(i).checkState() == Qt.CheckState.Checked
        }
        cur_id = self.seqs.currentItem().data(Qt.ItemDataRole.UserRole) if self.seqs.currentItem() else None
        had = self.seqs.count() > 0
        self.seqs.blockSignals(True)
        self.seqs.clear()
        if ed is not None:
            for s in ed.project["sequences"]:
                if not any(t["clips"] for t in s["tracks"]):
                    continue
                j = s["meta"].get("judge") or {}
                st = {"approved": "✓ approved", "rejected": "✕ rejected", "set_aside": "⚠ set aside"}.get(s["meta"].get("status"), "draft")
                yt = s["meta"].get("youtube")
                fb = s["meta"].get("facebook")
                it = QListWidgetItem(
                    f"{(s['meta'].get('title') or s['name'])[:54]}   ·   {M.content_duration(s):.0f}s   ·   {st}"
                    + (f"   ·   Judge {j['score']:g}/10" if j.get("score") else "")
                    + (f"   ·   ▶ YouTube ({yt.get('privacy')})" if yt else "")
                    + (f"   ·   ▶ FB Reel ({fb.get('state')})" if fb else "")
                )
                it.setData(Qt.ItemDataRole.UserRole, s["id"])
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                on = s["id"] in ticked if had else s["id"] == ed.seq["id"]
                it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                self.seqs.addItem(it)
                if s["id"] == (cur_id or ed.seq["id"]):
                    self.seqs.setCurrentItem(it)
            set_combo(self.rights, ed.project.get("source", {}).get("rights", "unknown"))
        if self.seqs.currentItem() is None and self.seqs.count() > 0:
            self.seqs.setCurrentRow(0)
        self.seqs.blockSignals(False)
        self.empty_note.setVisible(self.seqs.count() == 0)
        self._layout()
        self._update_preview_and_est()

    def _layout(self) -> None:
        dest = self.dest.currentData() or "folder"
        want_folder = dest in ("folder", "both", "facebook_both", "all")
        want_yt = dest in ("youtube", "both", "yt_fb", "all")
        want_fb = dest in ("facebook", "facebook_both", "yt_fb", "all")
        self.folder_row.setVisible(want_folder)
        self.yt_row.setVisible(want_yt)
        self.fb_row.setVisible(want_fb)
        self.rights_row.setVisible(want_yt or want_fb)
        self.go.setText({
            "folder": "Export selected",
            "youtube": "Publish selected to YouTube",
            "both": "Publish to YouTube & save",
            "facebook": "Publish selected to Facebook Reels",
            "facebook_both": "Publish to Facebook Reels & save",
            "yt_fb": "Publish to YouTube + Facebook Reels",
            "all": "Publish to Both & save",
        }.get(dest, "Export selected"))
        st = youtube.status()
        if st["connected"]:
            self.yt_state.setText(f'<span style="color:{theme.GOOD}">Connected.</span> Uploads go to the channel of the Google account you signed in with.')
        elif st["client_secret"]:
            self.yt_state.setText("Not signed in yet. Connect opens Google's sign-in in your browser; the app only asks for permission to upload videos.")
        elif st["clipforge"]:
            self.yt_state.setText(
                "ClipForge on this PC is already set up for YouTube"
                + (" and signed in" if st["clipforge_connected"] else "")
                + ". You can use the same connection here."
            )
        else:
            self.yt_state.setText(
                "YouTube needs a one-time setup: a Google OAuth client file of type 'Desktop app' with the YouTube Data API "
                "v3 enabled (steps in the README). Choose that file, then Connect."
            )
        self.yt_connect.setVisible(st["client_secret"] and not st["connected"])
        self.yt_copy.setVisible(bool(st["clipforge"]) and not st["connected"])
        self.yt_file.setVisible(not st["client_secret"])
        self.yt_off.setVisible(st["connected"])

        fst = facebook.status()
        if fst["connected"]:
            perm_tag = " · never-expiring token" if fst.get("never_expiring") else ""
            self.fb_state.setText(
                f'<span style="color:{theme.GOOD}">Connected to {fst["page_name"]}</span> '
                f'(Page ID {fst["page_id"]}{perm_tag}).'
            )
            pages = fst.get("pages") or []
            self.fb_page_box.blockSignals(True)
            self.fb_page_box.clear()
            for pg in pages:
                lbl = pg["name"] + (f" ({pg['category']})" if pg.get("category") else "")
                self.fb_page_box.addItem(lbl, pg["id"])
            idx_p = self.fb_page_box.findData(fst["page_id"])
            if idx_p >= 0:
                self.fb_page_box.setCurrentIndex(idx_p)
            self.fb_page_box.blockSignals(False)
            self.fb_page_row.setVisible(len(pages) > 1)
        else:
            self.fb_state.setText(
                "Connect your Facebook Page via Meta Graph API (requires a Page Access Token with "
                "<code>pages_manage_posts</code>). Click Connect Facebook Page for the 3-step guide."
            )
            self.fb_page_row.setVisible(False)
        self.fb_connect.setText("Reconnect / Switch…" if fst["connected"] else "Connect Facebook Page…")
        self.fb_off.setVisible(fst["connected"])

        ed = hub.editor
        cleared = bool(ed) and ed.project.get("source", {}).get("rights") in ("own", "permission")
        if not (want_yt or want_fb):
            self.rights_note.setText("")
        elif cleared:
            self.rights_note.setText(f'<span style="color:{theme.GOOD}">Cleared to publish.</span>')
        else:
            self.rights_note.setText(
                f'<span style="color:{theme.WARN}">Publishing is locked while this footage is marked as not cleared. '
                "It unlocks when the footage is yours or you have the creator's permission (ClipForge's rule: "
                "draft freely, publish with permission). You can still save drafts to a folder.</span>"
            )
        self.view.setVisible(any((s["meta"].get("youtube") for s in ed.project["sequences"])) if ed else False)
        self.view_fb.setVisible(any((s["meta"].get("facebook") for s in ed.project["sequences"])) if ed else False)

    def _set_rights(self, value: str) -> None:
        ed = hub.editor
        if ed:
            with ed.lock:
                ed.project.setdefault("source", {})["rights"] = value
                ed.dirty = True
            hub.save()
        self._layout()

    def _note(self) -> None:
        self.note.setText(export.PLATFORMS[self.platform.currentData()]["note"])

    def _tick(self, on: bool) -> None:
        for i in range(self.seqs.count()):
            self.seqs.item(i).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self._update_estimate()

    def _approved(self) -> None:
        ed = hub.editor
        if ed:
            ok = {s["id"] for s in ed.project["sequences"] if s["meta"].get("status") == "approved"}
            for i in range(self.seqs.count()):
                it = self.seqs.item(i)
                it.setCheckState(Qt.CheckState.Checked if it.data(Qt.ItemDataRole.UserRole) in ok else Qt.CheckState.Unchecked)
            self._update_estimate()

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export folder", self.folder.text())
        if d:
            self.folder.setText(d)

    def _open(self) -> None:
        p = Path(self.folder.text().strip() or store.load_settings()["export_dir"])
        p.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _view(self) -> None:
        ed = hub.editor
        it = self.seqs.currentItem()
        if not ed:
            return
        seqs = [s for s in ed.project["sequences"] if s["meta"].get("youtube")]
        pick = next((s for s in seqs if it and s["id"] == it.data(Qt.ItemDataRole.UserRole)), seqs[-1] if seqs else None)
        if pick:
            QDesktopServices.openUrl(QUrl(pick["meta"]["youtube"]["url"]))

    def _view_fb(self) -> None:
        ed = hub.editor
        it = self.seqs.currentItem()
        if not ed:
            return
        seqs = [s for s in ed.project["sequences"] if s["meta"].get("facebook")]
        pick = next((s for s in seqs if it and s["id"] == it.data(Qt.ItemDataRole.UserRole)), seqs[-1] if seqs else None)
        if pick:
            QDesktopServices.openUrl(QUrl(pick["meta"]["facebook"]["url"]))

    # ------------------------------------------------------------ Facebook Reels connection
    def _connect_fb(self) -> None:
        dlg = FacebookConnectDialog(self.window())
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._layout()

    def _pick_fb_page(self, page_id: str) -> None:
        if not page_id:
            return
        try:
            st = facebook.select_page(page_id)
            hub.status.emit(f'Switched Facebook Reels Page to "{st["page_name"]}"')
        except Exception as e:  # noqa: BLE001
            hub.status.emit(str(e))
        self._layout()

    def _disconnect_fb(self) -> None:
        facebook.disconnect()
        self._layout()
        hub.status.emit("Disconnected Facebook Reels (token removed from this app)")

    # ------------------------------------------------------------ YouTube connection
    def _connect(self) -> None:
        hub.status.emit("Opening Google's sign-in in your browser…")
        hub.run(
            "youtube",
            lambda log: youtube.credentials(interactive=True),
            lambda job: (self._layout(), hub.status.emit("YouTube connected" if job["status"] == "done" else f"Couldn't connect: {job.get('error')}")),
        )

    def _copy_clipforge(self) -> None:
        st = youtube.status()
        try:
            msg = youtube.import_from(st["clipforge"])
        except Exception as e:  # noqa: BLE001
            hub.status.emit(str(e))
            return
        self._layout()
        hub.status.emit(msg)
        if youtube.status()["connected"]:
            hub.run(
                "youtube",
                lambda log: youtube.check(),
                lambda job: (self._layout(), hub.status.emit(msg if job["status"] == "done" else str(job.get("error")))),
            )

    def _client_file(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Google OAuth client file", "", "JSON (*.json)")
        if f:
            youtube.use_client_file(f)
            self._layout()

    def _disconnect(self) -> None:
        youtube.disconnect()
        self._layout()
        hub.status.emit("Disconnected from YouTube (the sign-in was removed from this app)")

    # ------------------------------------------------------------ running
    def _on_progress(self, frac: float, msg: str) -> None:
        self.bar.setValue(int(frac * 1000))
        self.state.setText(msg)

    def _stop(self) -> None:
        self._cancel.set()

    def _log_line(self, jid: str, line: str) -> None:
        if jid == self._job:
            self.log.add(line)

    def _apply_seq_meta(self, project_id: str, seq_id: str, meta_updates: dict) -> None:
        """Merge exported/youtube metadata onto the live project safely on the GUI thread."""
        ed = hub.editor
        if ed is not None and ed.project.get("id") == project_id:
            with ed.lock:
                for s in ed.project["sequences"]:
                    if s["id"] == seq_id:
                        s.setdefault("meta", {}).update(meta_updates)
                        ed.dirty = True
                        break
            hub.save()
        else:
            try:
                p = store.load_project(project_id)
                for s in p["sequences"]:
                    if s["id"] == seq_id:
                        s.setdefault("meta", {}).update(meta_updates)
                        break
                store.save_project(p)
            except KeyError:
                pass

    def start(self, confirm: bool = True) -> None:
        ed = hub.editor
        if ed is None:
            hub.status.emit("Open a project first")
            return
        ids = [
            self.seqs.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.seqs.count())
            if self.seqs.item(i).checkState() == Qt.CheckState.Checked
        ]
        with ed.lock:
            seqs_live = [s for s in ed.project["sequences"] if s["id"] in ids]
            project_snap = copy.deepcopy(ed.project)
            seqs = copy.deepcopy(seqs_live)
        if not seqs:
            hub.status.emit("Tick at least one edit")
            return
        dest = self.dest.currentData() or "folder"
        pub_yt = dest in ("youtube", "both", "yt_fb", "all")
        pub_fb = dest in ("facebook", "facebook_both", "yt_fb", "all")
        keep = dest in ("folder", "both", "facebook_both", "all")
        privacy = self.privacy.currentData()
        fb_state = self.fb_publish_state.currentData() or "PUBLISHED"
        fb_reels_tag = self.fb_reels_tag.isChecked()
        fb_gap_min = int(self.fb_gap.currentData() or 0)
        fb_gap_s = fb_gap_min * 60.0
        if pub_yt or pub_fb:
            if project_snap.get("source", {}).get("rights") not in ("own", "permission"):
                hub.status.emit("Publishing is locked: this project's footage is marked as not cleared")
                self._layout()
                return
            if pub_yt and not youtube.status()["connected"]:
                hub.status.emit("Connect YouTube first")
                return
            if pub_fb and not facebook.status()["connected"]:
                hub.status.emit("Connect a Facebook Page first")
                return
            targets: list[str] = []
            if pub_yt:
                targets.append(f"YouTube ({privacy})")
            if pub_fb:
                fb_pg = facebook.status().get("page_name") or "Facebook Page"
                targets.append(f"Facebook Reels · {fb_pg} ({fb_state.lower()})")
            again_yt = [s for s in seqs if pub_yt and s["meta"].get("youtube")]
            again_fb = [s for s in seqs if pub_fb and s["meta"].get("facebook")]
            if confirm:
                notes: list[str] = []
                if again_yt:
                    notes.append(f"{len(again_yt)} already on YouTube (will upload again as new video(s)).")
                if again_fb:
                    notes.append(f"{len(again_fb)} already on Facebook Reels (will upload again as new Reel(s)).")
                if pub_fb:
                    wait_now = facebook.seconds_until_next(fb_gap_s)
                    total_min = int(round((wait_now + fb_gap_s * (len(seqs) - 1)) / 60))
                    if fb_gap_min and total_min >= 1:
                        notes.append(
                            f"Facebook Reels go out {fb_gap_min} min apart, so the last one posts in about {total_min} min. "
                            "Keep the app open until then."
                        )
                    elif not fb_gap_min and len(seqs) > 1:
                        notes.append("Facebook Reels will post back to back. Meta can flag that as automated posting.")
                text = (
                    f"Publish {len(seqs)} video(s) to {' + '.join(targets)}?\n\n"
                    + "\n".join("• " + (s["meta"].get("title") or s["name"])[:70] for s in seqs[:12])
                    + ("\n\n" + "\n".join(notes) if notes else "")
                )
                if QMessageBox.question(self, "Publish videos", text) != QMessageBox.StandardButton.Yes:
                    return
        out_dir = Path(self.folder.text().strip() or store.load_settings()["export_dir"])
        platform = self.platform.currentData()
        w, h = self.res.currentData()
        quality, fps, loud = self.quality.currentData(), self.fps.currentData() or None, self.loud.isChecked()
        extras = (self.srt.isChecked(), self.details.isChecked(), self.cover.isChecked())
        shorts_tag = self.shorts_tag.isChecked()
        category = str(store.load_settings().get("youtube_category", "24"))
        store.save_settings({"export_dir": str(out_dir), "platform": platform, "loudnorm": loud, "export_dest": dest})
        hub.save()

        project_id = project_snap["id"]
        credit = project_snap.get("source", {}).get("credit", "")
        self._cancel = threading.Event()
        cancel = self._cancel
        limit = export.PLATFORMS[platform]["max_len"]
        self.go.setEnabled(False)
        self.stop.setEnabled(True)
        published_yt: list[str] = []
        published_fb: list[str] = []

        def work(log: Any) -> None:
            if pub_yt:
                youtube.check()
            fb_info: dict[str, Any] = {}
            if pub_fb:
                fb_info = facebook.check()
            for old in (DATA / "cache").glob("publish_*.mp4"):       # left behind by an upload that failed
                try:
                    old.unlink()
                except OSError:
                    pass
            n_pub = int(pub_yt) + int(pub_fb)
            render_share = 1.0 if n_pub == 0 else (0.65 if n_pub == 1 else 0.50)
            up_share = (1.0 - render_share) / max(1, n_pub)

            for n, seq in enumerate(seqs, 1):
                if cancel.is_set():
                    break
                title = seq["meta"].get("title") or seq["name"]
                name = store.safe_filename(title, 70)
                if keep:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out = out_dir / f"{name}.mp4"
                    k = 2
                    while out.exists():
                        out = out_dir / f"{name} ({k}).mp4"
                        k += 1
                else:
                    (DATA / "cache").mkdir(parents=True, exist_ok=True)
                    out = DATA / "cache" / f"publish_{seq['id']}.mp4"
                dur = M.seq_duration(seq)
                if dur > limit:
                    log(f'note: "{name}" is {dur:.0f}s, longer than {export.PLATFORMS[platform]["name"]} allows ({limit}s)')
                if pub_fb and dur > 90:
                    log(f'note: "{name}" is {dur:.0f}s — Facebook Reels usually caps at 90s')
                sw, sh = seq["width"], seq["height"]
                k2 = h / 1920 if sh >= sw else w / 1080
                ow, oh = int(round(sw * k2 / 2)) * 2, int(round(sh * k2 / 2)) * 2
                gone = export.missing_media(project_snap, seq)
                if gone:
                    log(f'note: left out of "{name}" because the file was deleted: {", ".join(gone[:6])}')
                log(f"rendering {n}/{len(seqs)}: {name} ({ow}x{oh})")
                try:
                    try:
                        export.export_sequence(
                            project_snap,
                            seq,
                            out,
                            ow,
                            oh,
                            fps,
                            quality,
                            loud,
                            progress=lambda f, m, n=n: self.progress.emit((n - 1 + f * render_share) / len(seqs), f"{n}/{len(seqs)} · {m}"),
                            cancel=cancel,
                        )
                    except export.ExportCancelled:
                        log("stopped")
                        break
                    if keep:
                        if extras[0]:
                            export.write_srt(seq, out.with_suffix(".srt"))
                        if extras[1]:
                            export.write_details(project_snap, seq, out.with_suffix(".txt"), platform)
                        if extras[2]:
                            export.still_frame(project_snap, seq, min(1.0, dur / 3), out.with_suffix(".jpg"), ow, oh)
                        self._seq_meta_ready.emit(project_id, seq["id"], {"exported": str(out)})
                        log(f"saved {out}")

                    base_desc = (seq["meta"].get("description") or "").strip()
                    if credit and credit not in base_desc:
                        base_desc = (base_desc + "\n\n" + credit).strip()
                    slot_base = render_share

                    if pub_yt and not cancel.is_set():
                        yt_desc = base_desc
                        if shorts_tag and sh > sw and dur <= 180 and "#shorts" not in yt_desc.lower():
                            yt_desc = (yt_desc + "\n\n#Shorts").strip()
                        log(f"uploading {n}/{len(seqs)} to YouTube as {privacy}: {title[:60]}")
                        try:
                            vid = youtube.upload(
                                out,
                                title,
                                yt_desc,
                                list(seq["meta"].get("tags") or []),
                                privacy,
                                category,
                                progress=lambda f, n=n, sb=slot_base: self.progress.emit(
                                    (n - 1 + sb + f * up_share) / len(seqs),
                                    f"{n}/{len(seqs)} · YouTube {int(f * 100)}%",
                                ),
                                cancel=cancel,
                            )
                        except youtube.UploadCancelled:
                            log("YouTube upload stopped")
                            break
                        yt_meta = {"id": vid, "url": youtube.url(vid), "privacy": privacy, "at": store.now()}
                        self._seq_meta_ready.emit(project_id, seq["id"], {"youtube": yt_meta})
                        published_yt.append(youtube.url(vid))
                        log(f"published to YouTube: {youtube.url(vid)}")
                        slot_base += up_share

                    if pub_fb and not cancel.is_set():
                        wait = facebook.seconds_until_next(fb_gap_s)
                        if wait > 1:
                            log(f"waiting {int(wait // 60)}m {int(wait % 60):02d}s before the next Facebook Reel "
                                f"(Reels are spaced {fb_gap_min} min apart)")
                            while wait > 0 and not cancel.is_set():
                                self.progress.emit(
                                    (n - 1 + slot_base) / len(seqs),
                                    f"{n}/{len(seqs)} · next Facebook Reel in {int(wait // 60)}:{int(wait % 60):02d}",
                                )
                                cancel.wait(min(1.0, wait))
                                wait = facebook.seconds_until_next(fb_gap_s)
                            if cancel.is_set():
                                log("stopped while waiting to post")
                                break
                        log(f"uploading {n}/{len(seqs)} to Facebook Reels ({fb_state.lower()}): {title[:60]}")
                        try:
                            fid = facebook.upload(
                                out,
                                title,
                                base_desc,
                                list(seq["meta"].get("tags") or []),
                                state=fb_state,
                                add_reels_tag=fb_reels_tag,
                                progress=lambda f, n=n, sb=slot_base: self.progress.emit(
                                    (n - 1 + sb + f * up_share) / len(seqs),
                                    f"{n}/{len(seqs)} · Facebook Reels {int(f * 100)}%",
                                ),
                                cancel=cancel,
                            )
                        except facebook.UploadCancelled:
                            log("Facebook Reels upload stopped")
                            break
                        fb_meta = {
                            "id": fid,
                            "url": facebook.url(fid),
                            "state": fb_state,
                            "page": fb_info.get("page_name") or "",
                            "at": store.now(),
                        }
                        self._seq_meta_ready.emit(project_id, seq["id"], {"facebook": fb_meta})
                        published_fb.append(facebook.url(fid))
                        log(f"published to Facebook Reels: {facebook.url(fid)}")
                finally:
                    if not keep:
                        try:
                            out.unlink(missing_ok=True)
                        except OSError:
                            pass        # still in use: never let tidying up hide why the upload failed

        def done(job: dict[str, Any]) -> None:
            self.go.setEnabled(True)
            self.stop.setEnabled(False)
            ok = job["status"] == "done" and not cancel.is_set()
            self.bar.setValue(1000 if ok else 0)
            parts: list[str] = []
            if pub_yt:
                parts.append(f"{len(published_yt)} to YouTube")
            if pub_fb:
                parts.append(f"{len(published_fb)} to Facebook Reels")
            what = ("Published " + " & ".join(parts)) if parts else "Export finished"
            self.state.setText(what if job["status"] == "done" else f"Stopped: {job.get('error')}")
            hub.status.emit(what if job["status"] == "done" else f"Stopped: {job.get('error')}")
            self.refresh()

        jid = hub.run("export", work, done)
        if jid is None:
            self.go.setEnabled(True)
            self.stop.setEnabled(False)
        else:
            self._job = jid
