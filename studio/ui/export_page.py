"""The Export page: render one edit or all of them to a folder, or publish them straight to YouTube."""
from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (QFileDialog, QFrame, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QProgressBar, QWidget)

from .. import store
from ..config import DATA
from ..core import export
from ..core import model as M
from ..core.compositor import Compositor, FrameSource
from ..media import youtube
from . import theme
from .state import hub
from .widgets import LogView, button, check, combo, hbox, label, panel, set_combo, vbox

RIGHTS = [("my own content", "own"), ("used with the creator's permission", "permission"), ("not cleared yet", "unknown")]

# Approximate total bitrate (Mbps) used for live file-size estimates per quality tier at 1080p
_EST_MBPS = {"draft": 4.0, "high": 9.5, "max": 18.0}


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
                ("Publish to YouTube (nothing is kept on this PC)", "youtube"),
                ("Publish to YouTube and keep a copy", "both"),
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
                hbox(self.rights, None),
                self.rights_note,
                self.shorts_tag,
            )
        )
        for box, chars in ((self.privacy, 46), (self.rights, 40), (self.res, 22), (self.fps, 20), (self.quality, 18), (self.platform, 16)):
            box.setMinimumContentsLength(chars)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.state = label("", "muted")
        self.log = LogView("Exports and uploads show up here.")
        self.go = button("Export selected", self.start, "primary", icon_name="export")
        self.stop = button("Stop", self._stop, icon_name="stop")
        self.stop.setEnabled(False)
        self.view = button("Open on YouTube", self._view, tip="Open the selected edit's YouTube page")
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
            ),
            margins=(16, 16, 16, 16),
        )
        left.setStretch(3, 1)
        right = vbox(
            label("Where to", "h2"),
            self.dest,
            hbox(label("For", "muted"), self.platform, label("Size", "muted"), self.res, None),
            hbox(label("Quality", "muted"), self.quality, label("Frame rate", "muted"), self.fps, None),
            self.note,
            self.loud,
            self.folder_row,
            self.yt_row,
            hbox(self.go, self.stop, None),
            self.bar,
            self.state,
            self.log,
            margins=(16, 16, 16, 16),
        )
        right.setStretch(right.count() - 1, 1)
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
                it = QListWidgetItem(
                    f"{(s['meta'].get('title') or s['name'])[:54]}   ·   {M.content_duration(s):.0f}s   ·   {st}"
                    + (f"   ·   Judge {j['score']:g}/10" if j.get("score") else "")
                    + (f"   ·   ▶ on YouTube ({yt.get('privacy')})" if yt else "")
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
        dest = self.dest.currentData()
        self.folder_row.setVisible(dest in ("folder", "both"))
        self.yt_row.setVisible(dest in ("youtube", "both"))
        self.go.setText({"folder": "Export selected", "youtube": "Publish selected to YouTube", "both": "Publish and save selected"}[dest])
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
        ed = hub.editor
        cleared = bool(ed) and ed.project.get("source", {}).get("rights") in ("own", "permission")
        if dest == "folder":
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
        dest = self.dest.currentData()
        publish, keep = dest in ("youtube", "both"), dest in ("folder", "both")
        privacy = self.privacy.currentData()
        if publish:
            if project_snap.get("source", {}).get("rights") not in ("own", "permission"):
                hub.status.emit("Publishing is locked: this project's footage is marked as not cleared")
                self._layout()
                return
            if not youtube.status()["connected"]:
                hub.status.emit("Connect YouTube first")
                return
            again = [s for s in seqs if s["meta"].get("youtube")]
            if confirm:
                text = (
                    f"Publish {len(seqs)} video(s) to YouTube as {privacy}?\n\n"
                    + "\n".join("• " + (s["meta"].get("title") or s["name"])[:70] for s in seqs[:12])
                    + (f"\n\n{len(again)} of these are already on YouTube and will be uploaded again as new videos." if again else "")
                )
                if QMessageBox.question(self, "Publish to YouTube", text) != QMessageBox.StandardButton.Yes:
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
        published: list[str] = []

        def work(log: Any) -> None:
            if publish:
                youtube.check()
            for old in (DATA / "cache").glob("publish_*.mp4"):       # left behind by an upload that failed
                try:
                    old.unlink()
                except OSError:
                    pass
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
                sw, sh = seq["width"], seq["height"]
                k2 = h / 1920 if sh >= sw else w / 1080
                ow, oh = int(round(sw * k2 / 2)) * 2, int(round(sh * k2 / 2)) * 2
                share = 0.7 if publish else 1.0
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
                            progress=lambda f, m, n=n: self.progress.emit((n - 1 + f * share) / len(seqs), f"{n}/{len(seqs)} · {m}"),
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
                    if publish:
                        desc = (seq["meta"].get("description") or "").strip()
                        if credit and credit not in desc:
                            desc = (desc + "\n\n" + credit).strip()
                        if shorts_tag and sh > sw and dur <= 180 and "#shorts" not in desc.lower():
                            desc = (desc + "\n\n#Shorts").strip()
                        log(f"uploading {n}/{len(seqs)} to YouTube as {privacy}: {title[:60]}")
                        try:
                            vid = youtube.upload(
                                out,
                                title,
                                desc,
                                list(seq["meta"].get("tags") or []),
                                privacy,
                                category,
                                progress=lambda f, n=n: self.progress.emit(
                                    (n - 1 + share + f * (1 - share)) / len(seqs),
                                    f"{n}/{len(seqs)} · uploading {int(f * 100)}%",
                                ),
                                cancel=cancel,
                            )
                        except youtube.UploadCancelled:
                            log("upload stopped")
                            break
                        yt_meta = {"id": vid, "url": youtube.url(vid), "privacy": privacy, "at": store.now()}
                        self._seq_meta_ready.emit(project_id, seq["id"], {"youtube": yt_meta})
                        published.append(youtube.url(vid))
                        log(f"published: {youtube.url(vid)}")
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
            what = f"Published {len(published)} video(s) to YouTube" if publish else "Export finished"
            self.state.setText(what if job["status"] == "done" else f"Stopped: {job.get('error')}")
            hub.status.emit(what if job["status"] == "done" else f"Stopped: {job.get('error')}")
            self.refresh()

        jid = hub.run("export", work, done)
        if jid is None:
            self.go.setEnabled(True)
            self.stop.setEnabled(False)
        else:
            self._job = jid
