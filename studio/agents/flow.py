"""A whole 'link to Shorts' job, from download to finished edits, that can be stopped and picked up again.

The job lives in the project file (project["job"]), and every finished step is saved as it happens: the
download, the transcript, the preview proxy, then each agent stage (see crew.run_source). Resuming re-runs only
what is missing."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import store
from ..core import ingest
from ..core import model as M
from ..core.ops import Editor
from ..jobs import JOBS, Cancelled
from . import crew
from .base import Log


def new_job(project: dict[str, Any], src: str, opts: dict[str, Any], agents: bool = True) -> None:
    project["job"] = {"src": src, "opts": opts, "agents": agents, "status": "queued", "step": "", "error": "",
                      "media": "", "created": store.now()}
    store.save_project(project)


def _set(project: dict[str, Any], **fields: Any) -> None:
    project["job"].update(fields, updated=store.now())
    store.save_project(project)


def run(project: dict[str, Any], log: Log) -> list[str]:
    """Run (or resume) the project's job. Returns the ids of the sequences the agents made."""
    job = project.get("job")
    if not job:
        raise RuntimeError("This project has no job to run")
    resumed = job.get("status") not in ("queued", "")
    if job.get("status") == "done":
        job["step"] = "agents"                           # a finished job run again: it made nothing, so look again
    _set(project, status="running", error="")
    ed = Editor(project)
    try:
        mid = job.get("media") if job.get("media") in project["media"] else ""
        if not mid:
            _set(project, step="download")
            src = job["src"]
            mid = ingest.import_url(ed, src, log, transcript=False, proxy=False) if ingest.is_url(src) \
                else ingest.import_file(ed, src, log, transcript=False, proxy=False)
            project["name"] = (ed.media(mid).get("name") or project["name"])[:70]
            _set(project, media=mid)
        elif resumed:
            log("the video is already downloaded")
        m = ed.media(mid)
        if not m.get("transcript") or ed.transcript(mid) is None:
            _set(project, step="transcript")
            ingest.transcribe(ed, mid, log)
            store.save_project(project)
        if m["kind"] == "video" and not (m.get("proxy") and Path(m["proxy"]).exists()) \
                and store.load_settings().get("make_proxies", True):
            _set(project, step="proxy")
            ingest.make_proxy(ed, mid, log)
            store.save_project(project)
        ids: list[str] = []
        if job["agents"]:
            _set(project, step="agents")
            ids = crew.run_source(project, mid, job["opts"], log, resume=bool((project.get("agent") or {}).get(mid)))
            log(f"finished: {len(ids)} edit(s) ready to review")
        else:
            if not M.main_track(ed.seq)["clips"]:
                ed.add_media_clip(mid)
            log("ready to edit")
        project["status"] = "ready"
        _set(project, status="done", step="done")
        return ids
    except Cancelled:
        _set(project, status="stopped")
        raise
    except Exception as e:
        _set(project, status="error", error=str(e)[:400])
        raise


def status(project: dict[str, Any]) -> dict[str, Any]:
    """{"status", "label", "can_resume"} for showing a project in a list."""
    job = project.get("job") or {}
    st = job.get("status", "")
    live = bool(JOBS.running_for(project["id"]))
    if st == "running" and not live:
        st = "interrupted"                               # the app was closed (or crashed) in the middle
    where = job.get("step", "")
    mid = job.get("media")
    if where == "agents" and mid:
        pr = crew.progress(project, mid) or {}
        where = crew.STAGE_NAMES.get(pr.get("stage", ""), "the agents")
    else:
        where = {"download": "the download", "transcript": "the transcript", "proxy": "the preview copy",
                 "agents": "the agents", "done": "finished"}.get(where, where)
    label = {"queued": "waiting", "running": f"working on {where}", "stopped": f"stopped during {where}",
             "interrupted": f"interrupted during {where}", "error": f"failed during {where}: {job.get('error', '')[:80]}",
             "done": ""}.get(st, "")
    made = any(tr["clips"] for s in project.get("sequences", []) for tr in s["tracks"])
    if st == "done" and job.get("agents") and not made:
        why = ((project.get("agent") or {}).get(mid or "", {}) or {}).get("no_clips", "")
        st, label = "empty", "made no clips" + (f": {why[:70]}" if why else "") + " (Resume searches again)"
    return {"status": st, "label": label, "can_resume": st in ("stopped", "interrupted", "error", "queued", "empty") and not live}


def resumable_media(project: dict[str, Any], mid: str) -> str:
    """For a run started from the editor's Media panel: a line saying where it stopped, or ''."""
    pr = crew.progress(project, mid)
    if pr and pr["status"] in ("stopped", "error", "running") and pr["stage"] != "done" and not JOBS.running_for(project["id"]):
        return crew.STAGE_NAMES.get(pr["stage"], pr["stage"])
    return ""
