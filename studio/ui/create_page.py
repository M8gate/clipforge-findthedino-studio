"""The Create page: paste links or drop local files, watch the 6-stage AI pipeline build finished edits, manage projects."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QFrame, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QPushButton, QSpinBox, QWidget)

from .. import store
from ..agents import flow
from ..core import export, ingest
from ..core import model as M
from ..core import styles as ST
from . import theme
from .state import hub
from .widgets import FlowLayout, LogView, button, check, clear_layout, combo, hbox, label, panel, pill, vbox

RIGHTS = [
    ("It's my own content", "own"),
    ("I have the creator's permission", "permission"),
    ("Not cleared yet (drafts only)", "unknown"),
]

PIPELINE_STAGES = [
    ("ingest", "Ingest"),
    ("transcribe", "Transcribe"),
    ("director", "Director"),
    ("scout", "Scout"),
    ("editor", "Editor"),
    ("judge", "Judge"),
]


class PipelineStepper(QFrame):
    """Live 6-stage visual progress bar for the active Create pipeline."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("card")
        self._pills: dict[str, Any] = {}
        items: list[Any] = []
        for idx, (key, title) in enumerate(PIPELINE_STAGES):
            p = pill(title, "neutral")
            p.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._pills[key] = (p, title)
            items.append(p)
            if idx < len(PIPELINE_STAGES) - 1:
                arr = label("›", "muted")
                arr.setAlignment(Qt.AlignmentFlag.AlignCenter)
                items.append(arr)
        self.setLayout(hbox(*items, spacing=4, margins=(10, 8, 10, 8)))
        self._active_idx = -1

    def reset(self) -> None:
        self._active_idx = -1
        self._render(done=False, failed=False)

    def set_stage(self, stage_key: str) -> None:
        keys = [k for k, _ in PIPELINE_STAGES]
        if stage_key in keys:
            idx = keys.index(stage_key)
            if idx >= self._active_idx:
                self._active_idx = idx
                self._render(done=False, failed=False)

    def finish(self, ok: bool) -> None:
        if ok:
            self._active_idx = len(PIPELINE_STAGES)
        self._render(done=ok, failed=not ok)

    def infer_from_log(self, line: str) -> None:
        low = line.lower()
        if any(k in low for k in ("judge", "packag", "score", "re-edit", "fix")):
            self.set_stage("judge")
        elif any(k in low for k in ("editor", "planning", "building", "polish", "cold open", "story edit")):
            self.set_stage("editor")
        elif any(k in low for k in ("scout", "critic", "moment", "candidate")):
            self.set_stage("scout")
        elif "director" in low or "brief" in low:
            self.set_stage("director")
        elif any(k in low for k in ("transcrib", "whisper", "caption", "subtitle")):
            self.set_stage("transcribe")
        elif any(k in low for k in ("download", "import", "proxy", "probe", "fetch")):
            self.set_stage("ingest")

    def _render(self, done: bool, failed: bool) -> None:
        for i, (key, _) in enumerate(PIPELINE_STAGES):
            p, title = self._pills[key]
            if done or i < self._active_idx:
                p.setObjectName("pill_good")
                p.setText(f"✓ {title}")
            elif i == self._active_idx:
                p.setObjectName("pill_bad" if failed else "pill_accent")
                p.setText(f"✕ {title}" if failed else f"● {title}")
            else:
                p.setObjectName("pill")
                p.setText(title)
            p.style().unpolish(p)
            p.style().polish(p)


class CreatePage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        s = store.load_settings()
        self.links = QPlainTextEdit()
        self.links.setPlaceholderText(
            "Paste video links here, one per line.\n\n"
            "https://www.youtube.com/watch?v=…\n"
            "https://www.twitch.tv/videos/…\n\n"
            "Each link becomes a project. The AI crew finds the strongest moments and builds each one "
            "as a full multi-track vertical timeline you can refine."
        )
        self.links.setMinimumHeight(130)
        self.files: list[str] = []
        self.chips_wrap = QWidget()
        self.chips_lay = FlowLayout(self.chips_wrap, spacing=6)
        self.chips_wrap.setVisible(False)
        self.clips = QSpinBox()
        self.clips.setRange(1, 20)
        self.clips.setValue(s["num_clips"])
        self.min_len, self.max_len = QSpinBox(), QSpinBox()
        for w, v in ((self.min_len, s["min_len"]), (self.max_len, s["max_len"])):
            w.setRange(5, 600)
            w.setValue(int(v))
            w.setSuffix(" s")
        self.style = combo([("Agents pick per clip", "auto")], current="auto")
        self.platform = combo([(v["name"], k) for k, v in export.PLATFORMS.items()], current=s.get("platform", "shorts"))
        self.output = combo(
            [("Separate Shorts, one per moment", "shorts"), ("One story edit woven from the best moments", "story")],
            current=s.get("output", "shorts"),
        )
        self.output.setToolTip(
            "A story edit orders the best moments into one piece with a title, chapter cards, transitions and one music bed"
        )
        self.rights = combo(RIGHTS, current="unknown")
        self.rights.setToolTip("Recorded with the project. Only publish footage that is yours or that you have permission to use.")
        self.requests = QPlainTextEdit()
        self.requests.setPlaceholderText(
            'Optional: specific scenes you want, one per line ("the story about the airport", "around 12:30")'
        )
        self.requests.setFixedHeight(54)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("Optional notes for the Director: audience, tone, pacing, or what to avoid")
        self.auto = check("Run the agents automatically", value=True)
        self.auto.setToolTip("Off: just download and transcribe, then edit by hand or run the agents later from the Media panel")
        self.playbook = label("", "muted", wrap=True)
        self.mock_note = label("", "", wrap=True)
        self.mock_btn = button("Choose a model", lambda: hub.goto.emit("settings"), icon_name="settings")

        left = vbox(
            label("Turn videos into finished edits", "h1"),
            label(
                "Paste links or attach local footage. The Director briefs the crew, the Scout and Critic pick moments "
                "(guided by audio energy peaks and frames), the Editor builds each beat on a real timeline, and the Judge "
                "scores and refines it.",
                "muted",
                wrap=True,
            ),
            self.links,
            hbox(button("Add local files…", self._add_files, icon_name="folder"), None),
            self.chips_wrap,
            hbox(label("Make", "muted"), self.output, label("for", "muted"), self.platform, None),
            hbox(
                label("Moments", "muted"), self.clips, 8,
                label("Length", "muted"), self.min_len, label("to", "muted"), self.max_len, 8,
                label("Style", "muted"), self.style, None,
            ),
            self.requests,
            self.notes,
            hbox(
                label("Footage", "muted"), self.rights, self.auto, None,
                button("Create", self.start, "primary", icon_name="create"),
            ),
            self.playbook,
            hbox(self.mock_note, self.mock_btn),
            spacing=9,
            margins=(18, 16, 18, 16),
        )

        self.stepper = PipelineStepper()
        self.queue = QListWidget()
        self.queue.itemDoubleClicked.connect(self._open_queue_item)
        self.log = LogView("Live pipeline activity shows up here.")
        self.projects = QListWidget()
        self.projects.itemDoubleClicked.connect(lambda it: self._open(it.data(Qt.ItemDataRole.UserRole)))
        self.projects.currentItemChanged.connect(lambda _a, _b: self._buttons())
        self.resume_btn = button("Resume", self._resume_selected, tip="Carry on a job that stopped, from the step it stopped at", icon_name="play")

        right = vbox(
            label("Pipeline & Queue", "h2"),
            self.stepper,
            self.queue,
            self.log,
            hbox(
                button("Stop selected", self._stop, tip="Stops after the current step. Nothing finished is lost: use Resume to carry on.", icon_name="stop"),
                None,
            ),
            label("Your projects", "h2"),
            self.projects,
            hbox(
                button("Open", lambda: self._open_selected(), "primary", icon_name="edit"),
                self.resume_btn,
                button("New empty", self._new_empty, icon_name="plus"),
                None,
                button("Delete", self._delete, "danger", icon_name="trash"),
            ),
            spacing=8,
            margins=(18, 16, 18, 16),
        )
        right.setStretch(2, 2)
        right.setStretch(3, 3)
        right.setStretch(6, 4)
        self.setLayout(hbox(panel(left), panel(right), spacing=10, margins=(10, 10, 10, 10)))
        self.layout().setStretch(0, 5)
        self.layout().setStretch(1, 4)

        self._jobs: dict[str, dict[str, Any]] = {}
        self._pending: list[dict[str, Any]] = []
        self._active: str | None = None
        self._status: dict[str, dict[str, Any]] = {}
        hub.job_log.connect(self._on_log)
        hub.job_done.connect(self._on_done)
        hub.library_changed.connect(self.refresh)
        hub.project_changed.connect(self.refresh_projects)
        self.refresh()

    # ------------------------------------------------------------ file chips
    def _rebuild_chips(self) -> None:
        clear_layout(self.chips_lay)
        for path in self.files:
            name = Path(path).name
            chip = QPushButton(f"{name[:34]}  ×")
            chip.setObjectName("chip")
            chip.setToolTip(f"{path}\nClick to remove")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _=False, p=path: self._remove_file(p))
            self.chips_lay.addWidget(chip)
        self.chips_wrap.setVisible(bool(self.files))
        self.chips_wrap.updateGeometry()

    def _remove_file(self, path: str) -> None:
        self.files = [f for f in self.files if f != path]
        self._rebuild_chips()

    # ------------------------------------------------------------ lists
    def refresh(self) -> None:
        cur = self.style.currentData()
        self.style.clear()
        self.style.addItem("Agents pick per clip", "auto")
        for st in ST.list_styles():
            self.style.addItem(("★ " if st.get("learned") else "") + st["name"], st["id"])
        self.style.setCurrentIndex(max(0, self.style.findData(cur)))
        from ..agents.base import active_playbook
        from ..media import sfx as sfxlib

        pb = active_playbook()
        prof = store.get_profile(store.model_for("editor")) or {}
        on_mock = prof.get("provider") == "mock"
        mine = [e for e in sfxlib.all_sounds() if not e.get("builtin")]
        self.playbook.setText(
            (f'Trained playbook: "{pb.get("name")}" ({pb.get("examples")} Shorts) · ' if pb else "No active playbook (Train tab) · ")
            + (f"{len(mine)} custom sound(s) · " if mine else "No custom sounds yet (Sounds tab) · ")
            + f"Editor model: {prof.get('label', '?')}"
        )
        self.mock_note.setText(
            f'<span style="color:{theme.WARN}">Agents are on the offline Mock model (demo picks only). '
            "Pick a real local or cloud model in Settings for production edits.</span>"
            if on_mock else ""
        )
        self.mock_note.setVisible(on_mock)
        self.mock_btn.setVisible(on_mock)
        self.refresh_projects()

    def refresh_projects(self) -> None:
        cur = self.projects.currentItem().data(Qt.ItemDataRole.UserRole) if self.projects.currentItem() else None
        self.projects.clear()
        self._status = {}
        for p in store.list_projects():
            full = store.read_json(store.project_dir(p["id"]) / "project.json") or {}
            st = flow.status(full) if full.get("job") else {"status": "", "label": "", "can_resume": False}
            self._status[p["id"]] = st
            mark = "⏸  " if st["can_resume"] else "⏳  " if st["status"] == "running" else ""
            it = QListWidgetItem(
                f"{mark}{p['name'][:54]}   ·   "
                + (st["label"] or f"{p['sequences']} edit(s)")
                + f"   ·   {p['updated'].replace('T', ' ')[:16]}"
            )
            it.setData(Qt.ItemDataRole.UserRole, p["id"])
            if st["can_resume"]:
                it.setToolTip("This job didn't finish. Select it and click Resume to carry on from where it stopped.")
            self.projects.addItem(it)
            if p["id"] == cur:
                self.projects.setCurrentItem(it)
        self._buttons()

    def _buttons(self) -> None:
        it = self.projects.currentItem()
        st = self._status.get(it.data(Qt.ItemDataRole.UserRole), {}) if it else {}
        self.resume_btn.setEnabled(bool(st.get("can_resume")))
        self.resume_btn.setObjectName("primary" if st.get("can_resume") else "")
        self.resume_btn.style().unpolish(self.resume_btn)
        self.resume_btn.style().polish(self.resume_btn)

    # ------------------------------------------------------------ starting
    def _add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add videos", "", "Video (*.mp4 *.mov *.mkv *.webm *.m4v *.avi)")
        seen = set(self.files)
        for f in files:
            if f not in seen:
                self.files.append(f)
                seen.add(f)
        self._rebuild_chips()

    def _options(self) -> dict[str, Any]:
        return {
            "num_clips": self.clips.value(),
            "min_len": self.min_len.value(),
            "max_len": max(self.max_len.value(), self.min_len.value() + 3),
            "style": self.style.currentData(),
            "platform": self.platform.currentData(),
            "notes": self.notes.text().strip(),
            "output": self.output.currentData(),
            "requests": [r for r in self.requests.toPlainText().splitlines() if r.strip()],
        }

    def start(self) -> None:
        sources = [ln.strip() for ln in self.links.toPlainText().splitlines() if ln.strip()] + self.files
        bad = [s for s in sources if not ingest.is_url(s) and not Path(s).exists()]
        if bad:
            QMessageBox.warning(self, "Create", "These aren't links or files I can find:\n" + "\n".join(bad[:5]))
            return
        if not sources:
            hub.status.emit("Paste at least one link or add a file first")
            return
        opts, run_agents, rights = self._options(), self.auto.isChecked(), self.rights.currentData()
        store.save_settings({
            "num_clips": opts["num_clips"],
            "min_len": opts["min_len"],
            "max_len": opts["max_len"],
            "platform": opts["platform"],
            "default_style": opts["style"],
            "output": opts["output"],
        })
        for src in sources:
            project = M.new_project(Path(src).stem[:50] if not ingest.is_url(src) else src[:60])
            project["source"]["rights"] = rights
            flow.new_job(project, src, opts, run_agents)
            self._enqueue(project)
        self.links.clear()
        self.files = []
        self._rebuild_chips()
        hub.status.emit(f"Queued {len(sources)} project(s): they run one at a time")

    def _enqueue(self, project: dict[str, Any]) -> None:
        it = QListWidgetItem(f"…  {project['name']}   ·   waiting its turn")
        self.queue.addItem(it)
        self._pending.append({"item": it, "project": project, "id": project["id"], "name": project["name"]})
        self._pump()

    def _pump(self) -> None:
        """Start the next waiting project. One at a time: they share the GPU and the model."""
        if self._active or not self._pending:
            return
        j = self._pending.pop(0)
        project = j["project"]
        jid = hub.run("create", lambda log: flow.run(project, log), project_id=project["id"])
        if jid:
            self._active = jid
            self.stepper.reset()
            self.stepper.set_stage("ingest")
            j["item"].setData(Qt.ItemDataRole.UserRole, jid)
            j["item"].setText(f"⏳  {project['name']}")
            self._jobs[jid] = j
        else:
            j["item"].setText(f"⏸  {project['name']}   ·   busy — double-click to resume")
            self._jobs[f"blocked_{project['id']}"] = {
                "item": j["item"], "id": project["id"], "name": project["name"], "done": True, "ok": False,
            }
            j["item"].setData(Qt.ItemDataRole.UserRole, f"blocked_{project['id']}")

    def _on_log(self, jid: str, line: str) -> None:
        j = self._jobs.get(jid)
        if j:
            name = j.get("name") or (j.get("project") or {}).get("name", "")
            self.log.add(f"[{name[:22]}] {line}")
            j["item"].setText(f"⏳  {name[:50]}   ·   {line[9:70]}")
            if jid == self._active:
                self.stepper.infer_from_log(line)

    def _on_done(self, jid: str, status: str, error: str) -> None:
        j = self._jobs.get(jid)
        if not j:
            return
        project = j.get("project") or {}
        pid = project.get("id") or j.get("id", "")
        pname = project.get("name") or j.get("name", "")
        n = len([s for s in project.get("sequences", []) if any(t["clips"] for t in s["tracks"])])
        st = flow.status(project) if project else {"label": ""}
        ok = status == "done" and not (n == 0 and (project.get("job") or {}).get("agents"))
        if status == "done" and n == 0 and (project.get("job") or {}).get("agents"):
            j["item"].setText(f"⚠️  {pname[:44]}   ·   {st['label']}")
            self.log.add(f"[{pname[:22]}] no clips were made. Select the project below and click Resume to search again.")
        elif status == "done":
            j["item"].setText(f"✅  {pname[:50]}   ·   {n} edit(s): double-click to open")
        else:
            j["item"].setText(f"⏸  {pname[:46]}   ·   {st['label'] or error[:80] or status}   ·   double-click to resume")
            self.log.add(
                f"[{pname[:22]}] "
                + (f"ERROR: {error}" if status == "error" else "stopped")
                + ". Everything finished so far is saved: Resume carries on from here."
            )
        if jid == self._active:
            self.stepper.finish(ok)
        # Drop the full project dict reference once done to prevent unbounded memory retention.
        self._jobs[jid] = {"item": j["item"], "id": pid, "name": pname, "done": True, "ok": ok}
        # If this project is currently open in the Editor, reload the updated state cleanly on the UI thread.
        if pid and hub.editor is not None and hub.editor.project["id"] == pid:
            try:
                hub.open_project(pid)
            except KeyError:
                pass
        self.refresh_projects()
        if self._active == jid:
            self._active = None
            self._pump()

    def _open_queue_item(self, it: QListWidgetItem) -> None:
        j = self._jobs.get(it.data(Qt.ItemDataRole.UserRole))
        if not j or not j.get("done"):
            hub.status.emit("Still working on that one")
        elif j.get("ok"):
            self._open(j["id"])
        else:
            self._resume(j["id"])

    def _stop(self) -> None:
        it = self.queue.currentItem()
        if it is None:
            return
        waiting = next((j for j in self._pending if j["item"] is it), None)
        if waiting:
            self._pending.remove(waiting)
            it.setText(f"⏹  {waiting['name']}   ·   removed from the queue")
        elif it.data(Qt.ItemDataRole.UserRole):
            hub.cancel(it.data(Qt.ItemDataRole.UserRole))
            hub.status.emit("Stopping after the current step…")

    # ------------------------------------------------------------ resuming
    def _resume(self, pid: str) -> None:
        if any(j["id"] == pid for j in self._pending) or any(
            j.get("id") == pid and not j.get("done") for j in self._jobs.values()
        ):
            hub.status.emit("That project is already in the queue")
            return
        # Save live editor first if open, then work on an isolated loaded copy (reloaded on finish).
        if hub.editor is not None and hub.editor.project["id"] == pid:
            hub.save()
        try:
            project = store.load_project(pid)
        except KeyError as e:
            hub.status.emit(str(e))
            return
        if not flow.status(project)["can_resume"]:
            hub.status.emit("That project has nothing to resume")
            return
        self._enqueue(project)
        hub.status.emit(f'Resuming "{project["name"][:40]}" from where it stopped')

    def _resume_selected(self) -> None:
        it = self.projects.currentItem()
        if it:
            self._resume(it.data(Qt.ItemDataRole.UserRole))

    # ------------------------------------------------------------ projects
    def _open(self, pid: str) -> None:
        from ..jobs import JOBS

        if JOBS.running_for(pid) and not (hub.editor and hub.editor.project["id"] == pid):
            hub.status.emit("The agents are still working on that project: open it when they finish (or Stop it first)")
            return
        try:
            hub.open_project(pid)
            hub.goto.emit("edit")
        except KeyError as e:
            hub.status.emit(str(e))

    def _open_selected(self) -> None:
        it = self.projects.currentItem()
        if it:
            self._open(it.data(Qt.ItemDataRole.UserRole))

    def _new_empty(self) -> None:
        p = M.new_project("Untitled project")
        p["sequences"].append(M.new_sequence("Short 1"))
        store.save_project(p)
        self._open(p["id"])

    def _delete(self) -> None:
        from ..jobs import JOBS

        it = self.projects.currentItem()
        if not it:
            return
        pid = it.data(Qt.ItemDataRole.UserRole)
        if JOBS.running_for(pid) or any(j["id"] == pid for j in self._pending):
            hub.status.emit("Stop the active or queued job for this project before deleting it")
            return
        if QMessageBox.question(
            self, "Delete project", "Delete this project and its downloaded footage? This can't be undone."
        ) == QMessageBox.StandardButton.Yes:
            if hub.editor and hub.editor.project["id"] == pid:
                hub.close_project()
            store.delete_project(pid)
            self.refresh_projects()
