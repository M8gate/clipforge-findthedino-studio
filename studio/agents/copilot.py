"""The Copilot: an agent that edits the open timeline by calling the editor's own tools.

It works with any model that can return JSON (cloud, local or the offline Mock): each turn the model gets the
current timeline and transcript and replies with tool calls; results go back until it says it is done."""
from __future__ import annotations

import json
from typing import Any, Callable

from .. import prompts
from ..core import styles as ST
from ..core.ops import TOOLS, Editor, tool_catalog
from .. import budget
from ..media import sfx as sfxlib
from .base import Log, call_json, playbook_block, profile_for

Event = Callable[[str, str], None]   # (kind: "say" | "tool" | "error", text)


def _parse_bool(v: Any, default: bool = True) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "no", "0", "off", "")
    return default if v is None else bool(v)


def _validate(d: dict) -> dict:
    actions = []
    for a in d.get("actions") or []:
        if isinstance(a, dict) and a.get("tool"):
            args = a.get("args") if isinstance(a.get("args"), dict) else {}
            actions.append({"tool": str(a["tool"]), "args": args})
    if "say" not in d and not actions:
        raise ValueError('reply needs "say" and "actions"')
    return {"say": str(d.get("say") or ""), "actions": actions[:24], "done": _parse_bool(d.get("done", True))}


def state_text(ed: Editor) -> str:
    with ed.lock:
        return f"TIMELINE\n{ed.get_timeline()}\n\nTRANSCRIPT\n{ed.get_transcript()}"


def run(ed: Editor, request: str, log: Log, on_event: Event = lambda k, t: None, max_steps: int = 4,
        stage: str = "copilot", label: str | None = None,
        read_only: tuple[str, ...] = ("get_timeline", "get_transcript", "find_subjects", "get_source"),
        model_id: str | None = None) -> dict[str, Any]:
    """Carry out a free-form request. Returns {"say": [...], "calls": [(tool, args, result)]}."""
    profile = profile_for(stage, model_id)
    small = budget.is_local(profile) and budget.context_tokens(profile) < 12000
    system = prompts.COPILOT_SYSTEM.format(
        tools=tool_catalog(compact=small), styles=ST.catalog_for_agents(short=small),
        sounds=sfxlib.sfx_catalog(500 if small else 2200),
        music=sfxlib.music_catalog(300 if small else 1400) or "(no music in the library)",
        playbook="" if small else playbook_block("copilot"))
    target_seq = ed.seq["id"]
    messages: list[dict[str, Any]] = [{"role": "user", "content": f"REQUEST\n{request}\n\n{state_text(ed)}"}]
    said: list[str] = []
    calls: list[tuple[str, dict, str]] = []
    for step in range(max_steps):
        data = call_json(stage, system, "", _validate, log, messages=messages, project_id=ed.project["id"],
                         model_id=model_id)
        if data["say"]:
            said.append(data["say"])
            on_event("say", data["say"])
        results = []
        failed = False
        if data["actions"]:
            only_reads = all(a["tool"] in read_only for a in data["actions"])

            def _exec_actions() -> None:
                nonlocal failed
                ed.set_sequence(target_seq)
                for a in data["actions"]:
                    res = ed.call(a["tool"], a["args"])
                    if res.startswith("ERROR"):
                        failed = True
                    calls.append((a["tool"], a["args"], res))
                    results.append(f"{a['tool']}({json.dumps(a['args'], ensure_ascii=False)}) -> {res}")
                    on_event("error" if res.startswith("ERROR") else "tool",
                             f"{a['tool']} {json.dumps(a['args'], ensure_ascii=False)[:120]} → {res[:160]}")
                    log(f"{stage}: {a['tool']} -> {res[:100]}")

            if only_reads and any(a["tool"] == "find_subjects" for a in data["actions"]):
                _exec_actions()               # watching footage takes a while: don't hold the editor for it
            elif only_reads:
                with ed.lock:
                    _exec_actions()
            else:
                with ed.action(label or f"Copilot: {request[:48]}"):
                    _exec_actions()
        if (data["done"] and not failed) or not data["actions"] or step == max_steps - 1:
            break
        messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                     {"role": "user", "content": "RESULTS\n" + "\n".join(results) + "\n\n" + state_text(ed)
                      + '\n\nContinue with more actions, or reply {"say": "...", "actions": [], "done": true} when finished.'}]
    return {"say": said, "calls": calls}


def tools_help() -> list[dict[str, Any]]:
    return [{"name": n, "desc": t["desc"], "params": t["params"]} for n, t in TOOLS.items()]
