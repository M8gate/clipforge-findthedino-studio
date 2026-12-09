"""Background jobs (downloads, model calls, renders) with a log the UI polls, and a Stop button.

Stopping: each job has a cancel event bound to its thread. Model calls stream and check it between
chunks (closing the connection makes LM Studio/the API stop generating); long tasks that log progress
(yt-dlp, whisper, multi-step pipelines) stop at their next log line.
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Any, Callable


class BusyError(Exception):
    pass


class Cancelled(Exception):
    """Raised inside a job after you click Stop."""


_local = threading.local()


def current_cancel() -> threading.Event | None:
    return getattr(_local, "cancel", None)


def bind_cancel(ev: threading.Event | None) -> None:
    """Make a worker thread (e.g. one model in a comparison) stop with its parent job."""
    _local.cancel = ev


def check_cancel() -> None:
    ev = current_cancel()
    if ev is not None and ev.is_set():
        raise Cancelled("stopped by you")


class Jobs:
    MAX_HISTORY = 200

    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    def submit(self, kind: str, project_id: str | None, fn: Callable[[Callable[[str], None]], Any],
               exclusive: bool = True) -> dict[str, Any]:
        with self._lock:
            if exclusive and project_id:
                busy = [j for j in self._jobs.values()
                        if j["project_id"] == project_id and j["exclusive"] and j["status"] == "running"]
                if busy:
                    raise BusyError(f"'{busy[0]['kind']}' is still running on this project")
            job = {"id": uuid.uuid4().hex[:10], "kind": kind, "project_id": project_id, "exclusive": exclusive,
                   "status": "running", "log": [], "log_seq": 0, "error": "", "started": time.time(), "ended": None,
                   "_cancel": threading.Event()}
            self._jobs[job["id"]] = job
            self._prune_locked()
            pub = self._public_locked(job)
        threading.Thread(target=self._run, args=(job, fn), daemon=True).start()
        return pub

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self.MAX_HISTORY:
            return
        finished = sorted((j for j in self._jobs.values() if j["status"] != "running"), key=lambda j: j["started"])
        for j in finished[:max(0, len(self._jobs) - self.MAX_HISTORY)]:
            self._jobs.pop(j["id"], None)

    def _append_log(self, job: dict[str, Any], line: str) -> None:
        with self._lock:
            job["log"].append(line)
            job["log_seq"] += 1
            if len(job["log"]) > 300:
                del job["log"][:-300]

    def _run(self, job: dict[str, Any], fn: Callable) -> None:
        bind_cancel(job["_cancel"])

        def log(msg: str) -> None:
            self._append_log(job, f"{time.strftime('%H:%M:%S')} {msg}")
            check_cancel()  # progress callbacks double as stop points

        try:
            fn(log)
            with self._lock:
                job["status"] = "done"
        except Cancelled:
            with self._lock:
                job["status"] = "cancelled"
                job["error"] = "stopped by you"
                job["log"].append(f"{time.strftime('%H:%M:%S')} stopped by you")
                job["log_seq"] += 1
        except Exception as e:
            with self._lock:
                job["status"] = "error"
                job["error"] = str(e)
                job["log"].append(f"{time.strftime('%H:%M:%S')} ERROR: {e}")
                job["log_seq"] += 1
            traceback.print_exc()
        finally:
            with self._lock:
                job["ended"] = time.time()
            bind_cancel(None)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(job_id)
            if job["status"] == "running":
                job["_cancel"].set()
                job["log"].append(f"{time.strftime('%H:%M:%S')} stopping...")
                job["log_seq"] += 1
            return self._public_locked(job)

    def cancel_all(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                if job["status"] == "running":
                    job["_cancel"].set()

    def running_for(self, project_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [self._public_locked(j) for j in self._jobs.values()
                    if j["project_id"] == project_id and j["status"] == "running"]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return self._public_locked(j) if j else None

    def list(self, project_id: str | None = None, limit: int = 20, prefix: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = [j for j in self._jobs.values()
                     if (not project_id or j["project_id"] == project_id)
                     and (not prefix or str(j["project_id"] or "").startswith(prefix))]
            return [self._public_locked(j) for j in sorted(items, key=lambda j: -j["started"])[:limit]]

    @staticmethod
    def _public_locked(job: dict[str, Any]) -> dict[str, Any]:
        return {k: (list(v) if k == "log" else v) for k, v in job.items() if not k.startswith("_")}


JOBS = Jobs()
