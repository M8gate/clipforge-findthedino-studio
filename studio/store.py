"""JSON storage: settings, model profiles, projects, the model-call log."""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from .config import DATA

LLM_STAGES = ["director", "scout", "critic", "editor", "package", "judge", "coach", "copilot", "analyst", "trainer", "producer"]
STAGE_ALIAS = {"showrunner": "director", "librarian": "analyst"}     # helper roles borrow another agent's model
STAGE_LABELS = {
    "director": "Director (briefs the team)", "scout": "Scout (finds moments)", "critic": "Critic (keeps or drops)",
    "editor": "Editor (cuts, captions, effects)", "package": "Packager (title, tags)",
    "judge": "Judge (scores the result)", "coach": "Coach (learns your taste)",
    "copilot": "Copilot (edits on your command)", "analyst": "Shorts Analyst (studies one Short)",
    "trainer": "Trainer (writes the playbook)",
    "producer": "Producer (designs videos made from scratch)",
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "whisper_model": "small",
    "sub_lang": "en",
    "num_clips": 3,
    "min_len": 15,
    "max_len": 60,
    "max_rounds": 2,
    "stage_models": {s: "mock" for s in LLM_STAGES},
    "encoder": "auto",            # auto | nvenc | x264
    "make_proxies": True,
    "judge": {"enabled": True, "pass_score": 7, "max_fixes": 1, "frames": True},
    "polish_pass": True,          # let the Editor agent finish with the free-form tools
    "platform": "shorts",
    "export_dir": str(DATA / "exports"),
    "downloads": {"cookie_sites": [], "cookies_browser": "", "cookies_file": ""},
    "active_playbook": "",
    "default_style": "auto",
    "loudnorm": True,
    "local_thinking": "low",
    "local_autoload": True,       # load an unloaded LM Studio model ourselves, with local_window tokens of context
    "local_window": 32768,
    "cloud_effort": "",           # "" = each model's own default; or low | medium | high | xhigh | max      # none | low | full: how much local thinking models think
    "output": "shorts",           # shorts | story
    "gen": {},                    # last choices on the Generate tab (voice, engine, model...)
    "ui": {},
}
_NESTED = ("stage_models", "judge", "downloads", "ui", "gen")

_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def _lock(key: str) -> threading.RLock:
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:48] or "item"


def safe_filename(text: str, max_len: int = 80) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", text or "").strip(" .")[:max_len] or "untitled"


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return copy.deepcopy(default)


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        for attempt in range(5):  # Windows: a reader may hold the file for a moment
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------- settings
SETTINGS_FILE = DATA / "settings.json"
MODELS_FILE = DATA / "models.json"


def load_settings() -> dict[str, Any]:
    with _lock("settings"):
        s = copy.deepcopy(DEFAULT_SETTINGS)
        saved = read_json(SETTINGS_FILE, {}) or {}
        for k, v in saved.items():
            if k in _NESTED and isinstance(v, dict):
                s[k].update(v)
            else:
                s[k] = v
        if "producer" not in (saved.get("stage_models") or {}):      # new agent: starts on the Director's model
            s["stage_models"]["producer"] = s["stage_models"].get("director") or "mock"
        return s


def save_settings(patch: dict[str, Any]) -> dict[str, Any]:
    with _lock("settings"):
        s = load_settings()
        for k, v in patch.items():
            if k in _NESTED and isinstance(v, dict):
                s[k].update(v)
            else:
                s[k] = v
        write_json(SETTINGS_FILE, s)
        return s


# ---------------------------------------------------------------- model profiles
BUILTIN_PROFILES: list[dict[str, Any]] = [
    {"id": "mock", "label": "Mock (offline test, no key)", "provider": "mock", "model": "mock-1", "base_url": "",
     "api_key_env": "", "context_chars": 200000, "max_tokens": 4096, "vision": False, "builtin": True},
    {"id": "claude-fable", "label": "Claude Fable 5.2", "provider": "anthropic", "model": "claude-fable-5-2",
     "base_url": "", "api_key_env": "ANTHROPIC_API_KEY", "context_chars": 400000, "max_tokens": 32000,
     "vision": True, "builtin": True},
    {"id": "claude-opus", "label": "Claude Opus 5.5", "provider": "anthropic", "model": "claude-opus-5-5",
     "base_url": "", "api_key_env": "ANTHROPIC_API_KEY", "context_chars": 400000, "max_tokens": 32000,
     "vision": True, "builtin": True},
    {"id": "claude-sonnet", "label": "Claude Sonnet 5.5", "provider": "anthropic", "model": "claude-sonnet-5-5",
     "base_url": "", "api_key_env": "ANTHROPIC_API_KEY", "context_chars": 400000, "max_tokens": 32000,
     "vision": True, "builtin": True},
    {"id": "claude-haiku", "label": "Claude Haiku 5.5", "provider": "anthropic", "model": "claude-haiku-5-5",
     "base_url": "", "api_key_env": "ANTHROPIC_API_KEY", "context_chars": 300000, "max_tokens": 32000,
     "vision": True, "builtin": True},
]


def load_profiles() -> list[dict[str, Any]]:
    with _lock("models"):
        saved = (read_json(MODELS_FILE, {}) or {}).get("profiles", [])
        ids = {p["id"] for p in saved}
        return [copy.deepcopy(p) for p in BUILTIN_PROFILES if p["id"] not in ids] + saved


def save_profile(profile: dict[str, Any]) -> dict[str, Any]:
    with _lock("models"):
        data = read_json(MODELS_FILE, {}) or {}
        profiles = data.get("profiles", [])
        if not profile.get("id"):
            profile["id"] = slugify(profile.get("label") or profile.get("model") or "model")
            while any(p["id"] == profile["id"] for p in load_profiles()):
                profile["id"] += "-" + uuid.uuid4().hex[:3]
        profile.pop("builtin", None)
        profiles = [p for p in profiles if p["id"] != profile["id"]] + [profile]
        write_json(MODELS_FILE, {"profiles": profiles})
        return profile


def delete_profile(profile_id: str) -> None:
    with _lock("models"):
        data = read_json(MODELS_FILE, {}) or {}
        data["profiles"] = [p for p in data.get("profiles", []) if p["id"] != profile_id]
        write_json(MODELS_FILE, data)


def get_profile(profile_id: str | None) -> dict[str, Any] | None:
    return next((p for p in load_profiles() if p["id"] == profile_id), None)


def model_for(stage: str) -> str:
    s = load_settings()["stage_models"]
    stage = STAGE_ALIAS.get(stage, stage)
    mid = s.get(stage) or s.get("director") or "mock"
    return mid if get_profile(mid) else "mock"


# ---------------------------------------------------------------- projects
PROJECTS = DATA / "projects"


def project_dir(project_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", project_id or ""):
        raise ValueError("bad project id")
    return PROJECTS / project_id


def load_project(project_id: str) -> dict[str, Any]:
    with _lock("proj:" + project_id):
        p = read_json(project_dir(project_id) / "project.json")
        if not p:
            raise KeyError(f"Project {project_id} not found")
        return p


def save_project(project: dict[str, Any]) -> None:
    with _lock("proj:" + project["id"]):
        project["updated"] = now()
        write_json(project_dir(project["id"]) / "project.json", project)


def list_projects() -> list[dict[str, Any]]:
    out = []
    for d in PROJECTS.iterdir() if PROJECTS.exists() else []:
        if not d.is_dir():
            continue
        p = read_json(d / "project.json")
        if p:
            seqs = p.get("sequences", [])
            non_empty = [s for s in seqs if any(tr.get("clips") for tr in s.get("tracks", []))]
            job = p.get("job") or {}
            out.append({"id": p["id"], "name": p.get("name", p["id"]), "updated": p.get("updated", ""),
                        "created": p.get("created", ""), "sequences": len(non_empty) or len(seqs),
                        "status": p.get("status", ""), "thumb": str(d / "thumb.jpg"),
                        "job_step": job.get("step", ""), "job_error": job.get("error", ""),
                        "source": p.get("source") or {}})
    return sorted(out, key=lambda p: p["updated"], reverse=True)


def delete_project(project_id: str) -> None:
    import shutil

    with _lock("proj:" + project_id):
        shutil.rmtree(project_dir(project_id), ignore_errors=True)


# ---------------------------------------------------------------- run log (every model call)
RUNS_FILE = DATA / "runs.jsonl"
_MAX_LOG_FIELD = 16000


def log_run(record: dict[str, Any]) -> None:
    trimmed = dict(record)
    for fld in ("system", "user", "raw"):
        val = trimmed.get(fld)
        if isinstance(val, str) and len(val) > _MAX_LOG_FIELD:
            trimmed[fld] = val[:_MAX_LOG_FIELD] + f"\n... [truncated {len(val) - _MAX_LOG_FIELD} chars]"
    with _lock("runs"):
        with RUNS_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trimmed, ensure_ascii=False) + "\n")


def iter_runs() -> Iterator[dict[str, Any]]:
    if not RUNS_FILE.exists():
        return
    with RUNS_FILE.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def recent_runs(limit: int = 100) -> list[dict[str, Any]]:
    if not RUNS_FILE.exists():
        return []
    from collections import deque

    buf: deque[dict[str, Any]] = deque(maxlen=limit)
    for r in iter_runs():
        buf.append(r)
    return list(reversed(buf))


def usage_summary(limit: int = 500) -> dict[str, Any]:
    """Summarize recent AI calls: total calls, tokens, errors, average latency, and per-stage breakdown."""
    runs = recent_runs(limit=limit)
    total_in = total_out = total_ms = errors = 0
    by_stage: dict[str, dict[str, Any]] = {}
    for r in runs:
        stage = r.get("stage") or "unknown"
        tin = int(r.get("input_tokens") or 0)
        tout = int(r.get("output_tokens") or 0)
        ms = int(r.get("latency_ms") or 0)
        err = bool(r.get("error"))
        total_in += tin
        total_out += tout
        total_ms += ms
        errors += int(err)
        st = by_stage.setdefault(stage, {"calls": 0, "in": 0, "out": 0, "errors": 0, "ms": 0})
        st["calls"] += 1
        st["in"] += tin
        st["out"] += tout
        st["ms"] += ms
        st["errors"] += int(err)
    return {"calls": len(runs), "input_tokens": total_in, "output_tokens": total_out,
            "errors": errors, "avg_ms": int(total_ms / len(runs)) if runs else 0, "by_stage": by_stage}
