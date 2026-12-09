"""What the whole window shares: the open project's Editor, the selection, and background jobs."""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal

from .. import store
from ..core.ops import Editor
from ..jobs import JOBS, BusyError


class Hub(QObject):
    project_changed = Signal()          # a different project (or none) is open
    edited = Signal(str)                # the Editor changed something: seq | sequence | media
    selection_changed = Signal()
    seek = Signal(float)                # move the playhead
    time_changed = Signal(float)        # the playhead moved
    status = Signal(str)
    job_log = Signal(str, str)          # job id, line
    job_done = Signal(str, str, str)    # job id, status, error
    library_changed = Signal()          # styles, fonts, sounds or models changed
    goto = Signal(str)                  # switch page

    def __init__(self) -> None:
        super().__init__()
        self.editor: Editor | None = None
        self.selection: list[str] = []
        self.time = 0.0
        self._seen_seq: dict[str, int] = {}
        self._callbacks: dict[str, Callable[[dict[str, Any]], None]] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        self._autosave = QTimer(self)
        self._autosave.setInterval(15000)
        self._autosave.timeout.connect(self.save)
        self._autosave.start()

    # ------------------------------------------------------------ project
    def open_project(self, project_id: str) -> None:
        self.save()
        ed = Editor(store.load_project(project_id))
        ed.listeners.append(self.edited.emit)   # may fire from a worker thread: Qt queues it to the window
        self.editor = ed
        self.selection = []
        self.time = 0.0
        self.project_changed.emit()

    def close_project(self) -> None:
        self.save()
        self.editor = None
        self.selection = []
        self.project_changed.emit()

    def save(self) -> None:
        if self.editor is not None and self.editor.dirty:
            try:
                self.editor.save()
            except OSError as e:
                self.status.emit(f"Couldn't save: {e}")

    def select(self, ids: list[str]) -> None:
        if ids != self.selection:
            self.selection = list(ids)
            self.selection_changed.emit()

    def selected_clip(self) -> dict[str, Any] | None:
        if self.editor is None or not self.selection:
            return None
        from ..core import model as M

        with self.editor.lock:
            return M.find_clip(self.editor.seq, self.selection[0])[1]

    # ------------------------------------------------------------ jobs
    def run(self, kind: str, fn: Callable[[Callable[[str], None]], Any], done: Callable[[dict[str, Any]], None] | None = None,
            project_id: str | None = None, exclusive: bool = False) -> str | None:
        """Run fn(log) on a background thread. done(job) is called in the window's thread when it ends."""
        try:
            job = JOBS.submit(kind, project_id, fn, exclusive=exclusive)
        except BusyError as e:
            self.status.emit(str(e))
            return None
        self._seen_seq[job["id"]] = 0
        if done:
            self._callbacks[job["id"]] = done
        if not self._timer.isActive():
            self._timer.start()
        return job["id"]

    def cancel(self, job_id: str) -> None:
        try:
            JOBS.cancel(job_id)
        except KeyError:
            pass

    def _poll(self) -> None:
        for jid in list(self._seen_seq):
            job = JOBS.get(jid)
            if job is None:
                self._seen_seq.pop(jid, None)
                self._callbacks.pop(jid, None)
                continue
            total_seq = int(job.get("log_seq", len(job["log"])))
            prev_seq = self._seen_seq[jid]
            if total_seq > prev_seq:
                delta = min(len(job["log"]), total_seq - prev_seq)
                for line in job["log"][-delta:]:
                    self.job_log.emit(jid, line)
                self._seen_seq[jid] = total_seq
            if job["status"] != "running":
                self._seen_seq.pop(jid, None)
                self.job_done.emit(jid, job["status"], job.get("error") or "")
                cb = self._callbacks.pop(jid, None)
                if cb:
                    cb(job)
        if not self._seen_seq:
            self._timer.stop()


hub = Hub()
