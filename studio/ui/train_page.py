"""The Train page: teach the agents how to edit by showing them Shorts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QInputDialog, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QWidget)

from .. import store
from ..agents import crew, trainer
from ..agents.base import TASTE_FILE
from .state import hub
from .widgets import LogView, button, check, hbox, label, panel, vbox

STATUS_ICON = {"queued": "•", "downloading": "⬇", "measuring": "📏", "analysing": "🔎", "studied": "✅", "error": "⚠️"}


def _views(n: Any) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "?"
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K" if n >= 1e3 else f"{n:.0f}"


def _fmt_num(val: Any, suffix: str = "") -> str:
    if val is None or val == "":
        return "—"
    try:
        f = float(val)
        return (f"{int(f)}" if f.is_integer() else f"{f:.1f}") + suffix
    except (TypeError, ValueError):
        return f"{val}{suffix}"


class TrainPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.set_id = ""
        self._running = False
        self._loading = False
        self._taste_dirty = False
        self._playbook_dirty = False

        self.sets = QListWidget()
        self.sets.currentItemChanged.connect(lambda it, _p: self._pick(it.data(Qt.ItemDataRole.UserRole), force=True) if it else None)
        self.taste = QPlainTextEdit()
        self.taste.setPlaceholderText(
            "Nothing learned yet. Approve or reject Shorts in the editor's Details tab (and say why), "
            "then click Learn. Your hand edits after the agents finish count too."
        )
        self.taste.textChanged.connect(self._on_taste_edited)
        self.taste_info = label("", "muted", wrap=True)
        left = vbox(
            label("Train the agents", "h1"),
            label(
                "Show the agents Shorts worth learning from. They measure and study each one, then write a playbook "
                "they read before every edit, plus an editing style you can apply. (This teaches the agents what to "
                "do; it doesn't retrain the model itself.)",
                "muted",
                wrap=True,
            ),
            label("Training sets", "h2"),
            self.sets,
            hbox(button("New set", self._new, "primary", icon_name="plus"), button("Delete", self._delete, "danger", icon_name="trash"), None),
            label("Your taste", "h2"),
            self.taste_info,
            self.taste,
            hbox(
                button("Learn from reviews", self._coach, tip="The Coach reads your approvals, rejections and hand edits", icon_name="wand"),
                button("Save note", self._save_taste),
                None,
            ),
            margins=(16, 16, 16, 16),
        )
        left.setStretch(3, 2)
        left.setStretch(7, 3)

        self.links = QPlainTextEdit()
        self.links.setPlaceholderText("Paste Shorts / TikTok / Reels links, one per line")
        self.links.setFixedHeight(74)
        self.examples = QListWidget()
        self.examples.currentItemChanged.connect(lambda it, _p: self._show_example(it.data(Qt.ItemDataRole.UserRole)) if it else self.detail.setText(""))
        self.detail = label("", "muted", wrap=True)
        self.log = LogView("Study progress shows here.")
        self.log.setFixedHeight(120)
        mid = vbox(
            hbox(label("Examples", "h2"), None),
            self.links,
            hbox(
                button("Add links", self._add_links, "primary", icon_name="plus"),
                button("Top from channel…", self._channel, tip="List a channel's Shorts and add its best performers"),
                button("Add files…", self._add_files, icon_name="folder"),
                None,
            ),
            self.examples,
            self.detail,
            hbox(
                button("Study all", self._study, "primary", "Download, measure and analyse every example that isn't studied yet", icon_name="play"),
                button("Remove", self._remove, icon_name="trash"),
                None,
                button("Stop", self._stop, icon_name="stop"),
            ),
            self.log,
            margins=(16, 16, 16, 16),
        )
        mid.setStretch(3, 1)

        self.targets = label("", "muted", wrap=True)
        self.playbook = QPlainTextEdit()
        self.playbook.setPlaceholderText("The playbook appears here once you build it. You can edit it: the agents read exactly this text.")
        self.playbook.textChanged.connect(self._on_playbook_edited)
        self.active = check("The agents use this playbook", self._set_active)
        right = vbox(
            hbox(label("Playbook", "h2"), None, self.active),
            self.targets,
            self.playbook,
            hbox(
                button("Build playbook", self._build, "primary", "Distil every studied Short into rules, targets and a style", icon_name="train"),
                button("Save my edits", self._save_playbook),
                None,
            ),
            margins=(16, 16, 16, 16),
        )
        right.setStretch(2, 1)
        self.setLayout(hbox(panel(left), panel(mid), panel(right), spacing=10, margins=(10, 10, 10, 10)))
        for i, s in enumerate((3, 4, 4)):
            self.layout().setStretch(i, s)
        self._job: str | None = None
        hub.job_log.connect(lambda jid, line: self.log.add(line) if jid == self._job else None)
        self.refresh()

    def _on_taste_edited(self) -> None:
        if not self._loading:
            self._taste_dirty = True

    def _on_playbook_edited(self) -> None:
        if not self._loading:
            self._playbook_dirty = True

    # ------------------------------------------------------------ sets
    def refresh(self) -> None:
        self.sets.blockSignals(True)
        self.sets.clear()
        active = store.load_settings().get("active_playbook")
        for s in trainer.list_sets():
            done = sum(1 for e in s["examples"] if e.get("status") == "studied")
            it = QListWidgetItem(f"{'★ ' if s['id'] == active else ''}{s['name']}   ·   {done}/{len(s['examples'])} studied")
            it.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.sets.addItem(it)
        self.sets.blockSignals(False)
        row = next((i for i in range(self.sets.count()) if self.sets.item(i).data(Qt.ItemDataRole.UserRole) == self.set_id), 0)
        if self.sets.count():
            self.sets.setCurrentRow(row)
            target_id = self.sets.item(row).data(Qt.ItemDataRole.UserRole)
            self._pick(target_id, force=(target_id != self.set_id))
        else:
            self._loading = True
            self.set_id = ""
            self.examples.clear()
            self.detail.setText("")
            self.playbook.clear()
            self.targets.setText("Create a training set to start studying reference Shorts.")
            self.active.blockSignals(True)
            self.active.setChecked(False)
            self.active.setEnabled(False)
            self.active.blockSignals(False)
            self._playbook_dirty = False
            self._loading = False

        data = store.read_json(TASTE_FILE, {}) or {}
        if not self._taste_dirty:
            self._loading = True
            self.taste.setPlainText(data.get("learned_guidance", ""))
            self._loading = False
        n, new = len(data.get("reviews", [])), int(data.get("unlearned", 0))
        self.taste_info.setText(
            f"{n} review(s) recorded"
            + (f", {new} not learned from yet" if new else "")
            + (f". Last change: {data['last_changes']}" if data.get("last_changes") else "")
        )

    def _pick(self, set_id: str, force: bool = False) -> None:
        switched = set_id != self.set_id
        self.set_id = set_id
        try:
            s = trainer.load_set(set_id)
        except KeyError:
            return
        cur = self.examples.currentItem().data(Qt.ItemDataRole.UserRole) if self.examples.currentItem() else None
        self.examples.clear()
        for e in s["examples"]:
            m = e.get("measured") or {}
            stats = (
                f"   ·   {_fmt_num(m.get('duration'), 's')}, cut/{_fmt_num(m.get('seconds_per_cut'), 's')}, "
                f"{_fmt_num(m.get('words_per_second'))} w/s"
                if m else ""
            )
            views = (
                f"   ·   {_views((e.get('info') or {}).get('view_count'))} views, weight {e.get('weight', 1)}"
                if (e.get("info") or {}).get("view_count") else ""
            )
            it = QListWidgetItem(f"{STATUS_ICON.get(e['status'], '•')}  {(e.get('title') or e['source'])[:54]}{views}{stats}")
            it.setData(Qt.ItemDataRole.UserRole, e["id"])
            if e.get("error"):
                it.setToolTip(e["error"])
            self.examples.addItem(it)
            if e["id"] == cur:
                self.examples.setCurrentItem(it)
        if not self.examples.currentItem():
            self.detail.setText("")

        pb = trainer.playbook(set_id)
        if force or switched or not self._playbook_dirty:
            self._loading = True
            self.playbook.setPlainText(trainer.playbook_text(pb) if pb else "")
            self._playbook_dirty = False
            self._loading = False
        t = (pb or {}).get("targets") or {}
        if pb:
            music_pct = int(float(t.get("music_bed_share") or 0) * 100)
            self.targets.setText(
                f"Measured across {pb.get('examples', 0)} Shorts: typical length {_fmt_num(t.get('duration'), 's')} · "
                f"a cut every {_fmt_num(t.get('seconds_per_cut'), 's')} · {_fmt_num(t.get('words_per_second'))} words/s · "
                f"first word at {_fmt_num(t.get('first_words_at'), 's')} · music bed in {music_pct}%. "
                f'Style added: "Learned: {pb.get("name", "")}".'
            )
        else:
            self.targets.setText("No playbook yet: add Shorts, click Study all, then Build playbook.")
        self.active.blockSignals(True)
        self.active.setChecked(store.load_settings().get("active_playbook") == set_id and pb is not None)
        self.active.setEnabled(pb is not None)
        self.active.blockSignals(False)

    def _new(self) -> None:
        name, ok = QInputDialog.getText(self, "New training set", 'Name (e.g. "Podcast clips I like"):')
        if ok and name.strip():
            self.set_id = trainer.new_set(name.strip())["id"]
            self._playbook_dirty = False
            self.refresh()

    def _delete(self) -> None:
        if self._job_running():
            return
        if self.set_id and QMessageBox.question(
            self, "Delete training set", "Delete this set, its downloads and its playbook?"
        ) == QMessageBox.StandardButton.Yes:
            trainer.delete_set(self.set_id)
            self.set_id = ""
            self._playbook_dirty = False
            hub.library_changed.emit()
            self.refresh()

    def _need_set(self) -> bool:
        if not self.set_id:
            self.set_id = trainer.new_set("My Shorts")["id"]
            self.refresh()
        return True

    # ------------------------------------------------------------ examples
    def _add_links(self) -> None:
        links = [ln.strip() for ln in self.links.toPlainText().splitlines() if ln.strip()]
        if links and self._need_set():
            n = trainer.add_examples(self.set_id, links)
            self.links.clear()
            hub.status.emit(f"Added {n} example(s)")
            self.refresh()

    def _add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add Shorts", "", "Video (*.mp4 *.mov *.mkv *.webm *.m4v)")
        if files and self._need_set():
            trainer.add_examples(self.set_id, files)
            self.refresh()

    def _channel(self) -> None:
        if self._job_running():
            return
        url, ok = QInputDialog.getText(self, "Top Shorts from a channel", "Channel link (e.g. https://www.youtube.com/@name):")
        if not ok or not url.strip():
            return
        n, ok = QInputDialog.getInt(self, "Top Shorts from a channel", "How many of its best-performing Shorts?", 8, 1, 30)
        if not ok or not self._need_set():
            return
        found: list[dict[str, Any]] = []
        set_id = self.set_id

        def done(job: dict[str, Any]) -> None:
            self._running = False
            if job["status"] != "done":
                hub.status.emit(f"Couldn't list that channel: {job.get('error')}")
                return
            trainer.add_examples(set_id, [e["url"] for e in found])
            hub.status.emit(f"Added the {len(found)} most-viewed Shorts")
            self.refresh()

        hub.status.emit("Listing the channel's Shorts…")
        self._running = True
        jid = hub.run("channel", lambda log: found.extend(trainer.channel_shorts(url.strip(), n)), done)
        if jid is None:
            self._running = False
        else:
            self._job = jid

    def _remove(self) -> None:
        it = self.examples.currentItem()
        if it and self.set_id:
            trainer.remove_example(self.set_id, it.data(Qt.ItemDataRole.UserRole))
            self.refresh()

    def _show_example(self, ex_id: str) -> None:
        try:
            e = next(x for x in trainer.load_set(self.set_id)["examples"] if x["id"] == ex_id)
        except (KeyError, StopIteration):
            self.detail.setText("")
            return
        b = e.get("breakdown")
        if not b:
            self.detail.setText(e.get("error") or "Not studied yet.")
            return
        hook = b.get("hook") or {}
        self.detail.setText(
            f"<b>{b.get('format', '')}</b> · hook: {hook.get('type', '')} — {b.get('summary', '')}<br>"
            + "<br>".join(f"• {r}" for r in (b.get("rules") or [])[:6])
            + ("" if e.get("saw_frames") else "<br><i>The Analyst's model couldn't see frames: pick a vision model in Settings for a fuller read.</i>")
        )

    def _study(self) -> None:
        if not self.set_id or self._job_running():
            return
        set_id = self.set_id
        todo = [e["id"] for e in trainer.load_set(set_id)["examples"] if e.get("status") != "studied"]
        if not todo:
            hub.status.emit("Every example is already studied")
            return

        def work(log: Any) -> None:
            for i, ex_id in enumerate(todo, 1):
                log(f"--- example {i}/{len(todo)}")
                try:
                    trainer.study(set_id, ex_id, log)
                except Exception as e:  # noqa: BLE001 - one bad link shouldn't stop the rest
                    from ..jobs import Cancelled

                    if isinstance(e, Cancelled):
                        raise
                    log(f"skipped: {e}")

        def done(job: dict[str, Any]) -> None:
            self._running = False
            self.refresh()
            hub.status.emit("Study finished" if job["status"] == "done" else f"Study stopped: {job.get('error')}")

        self._running = True
        jid = hub.run("study", work, done)
        if jid is None:
            self._running = False
            return
        self._job = jid
        hub.status.emit(f"Studying {len(todo)} Short(s)…")

    def _job_running(self) -> bool:
        if self._running:
            hub.status.emit("Already working: wait for it to finish or click Stop")
            return True
        return False

    def _stop(self) -> None:
        if self._job:
            hub.cancel(self._job)

    # ------------------------------------------------------------ playbook
    def _build(self) -> None:
        if not self.set_id or self._job_running():
            return
        set_id = self.set_id
        self._running = True

        def done(job: dict[str, Any]) -> None:
            self._running = False
            self._playbook_dirty = False
            hub.library_changed.emit()
            self.refresh()
            hub.status.emit(
                "Playbook built and switched on. Its style is in Styles."
                if job["status"] == "done"
                else f"Couldn't build the playbook: {job.get('error')}"
            )

        jid = hub.run("playbook", lambda log: trainer.build_playbook(set_id, log), done)
        if jid is None:
            self._running = False
            return
        self._job = jid
        hub.status.emit("The Trainer is writing the playbook…")

    def _save_playbook(self) -> None:
        pb = trainer.playbook(self.set_id) if self.set_id else None
        if pb:
            trainer.save_playbook(self.set_id, trainer.parse_playbook_text(pb, self.playbook.toPlainText()))
            self._playbook_dirty = False
            hub.status.emit("Playbook saved: the agents will read your version")

    def _set_active(self, on: bool) -> None:
        store.save_settings({"active_playbook": self.set_id if on else ""})
        hub.library_changed.emit()
        self.refresh()

    def _coach(self) -> None:
        if self._job_running():
            return
        self._running = True

        def done(job: dict[str, Any]) -> None:
            self._running = False
            self._taste_dirty = False
            self.refresh()
            hub.status.emit("Taste note updated" if job["status"] == "done" else str(job.get("error")))

        jid = hub.run("coach", lambda log: crew.coach(log), done)
        if jid is None:
            self._running = False
            return
        self._job = jid

    def _save_taste(self) -> None:
        data = store.read_json(TASTE_FILE, {}) or {}
        data["learned_guidance"] = self.taste.toPlainText().strip()
        store.write_json(TASTE_FILE, data)
        self._taste_dirty = False
        hub.status.emit("Taste note saved")
