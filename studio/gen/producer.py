"""The Producer agent: the model the user designs a from-scratch video with.

One turn = the user's message in, a short reply and (when anything changed) the whole updated plan out. The
model always reads the current plan, including the user's hand edits, so both of them write the same script.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .. import prompts, store
from ..agents import base
from ..core import styles as ST
from ..core.ops import Editor
from ..media import sfx as sfxlib
from . import higgsfield
from . import production as P

Log = Callable[[str], None]
MAX_IMAGES = 8
SUGGESTIONS = ["Punchier hook", "Tighten the script", "More cinematic visuals", "Make the shots match better",
               "Review it for problems"]


def _jpeg(path: str, side: int = 768) -> bytes | None:
    import cv2
    import numpy as np

    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        k = side / max(h, w)
        if k < 1:
            img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None
    except Exception:  # noqa: BLE001 - an unreadable reference is simply not shown to the model
        return None


def system_prompt(g: dict[str, Any]) -> str:
    s = g["settings"]
    length = int(s.get("length") or 30)
    max_shot = higgsfield.seconds_range(s["video_model"])[1] if s["engine"] == "higgsfield" else 10
    max_shot = min(max_shot, 12)
    moods = ", ".join(sfxlib.available_moods()) or "none"
    styles = ST.catalog_for_agents()
    fmt = prompts.PRODUCER_FORMAT.replace("<moods>", moods + ", none").replace(
        "<styles>", ", ".join(st["id"] for st in ST.list_styles()))
    return (prompts.PRODUCER_SYSTEM.format(wps=P.WORDS_PER_SECOND, max_shot=max_shot,
                                           max_words=int((max_shot - 0.5) * P.WORDS_PER_SECOND), length=length,
                                           total_words=int(length * P.WORDS_PER_SECOND * 0.93))
            + base.playbook_block("director") + "\nEDITING STYLES:\n" + styles + "\n\n" + fmt)


def _history(chat: list[dict[str, Any]], budget_chars: int) -> str:
    lines: list[str] = []
    used = 0
    for turn in reversed(chat):
        who = "User" if turn["role"] == "user" else "Producer"
        text = turn["text"] if len(turn["text"]) <= 1200 else turn["text"][:1100] + " ..."
        line = f"{who}: {text}"
        if lines and used + len(line) > budget_chars:
            lines.append("(earlier conversation left out)")
            break
        lines.append(line)
        used += len(line)
    return "\n".join(reversed(lines))


def chat(ed: Editor, message: str, log: Log) -> str:
    """One turn with the Producer. Updates the production in place; returns the reply."""
    message = (message or "").strip()
    if not message:
        raise base.StageError("Type what you want first")
    g = P.gen(ed)
    with ed.lock:
        if not g["brief"]:
            g["brief"] = message
        earlier = list(g["chat"])
        g["chat"].append({"role": "user", "text": message, "ts": store.now()})
        P.touch(ed)
    system = system_prompt(g)
    refs = [r for r in g["refs"] if Path(r["path"]).exists()]
    shown = refs[:MAX_IMAGES]
    frames = [f for f in (_jpeg(r["path"]) for r in shown) if f]
    has_plan = bool(g["plan"].get("shots"))
    plan_text = base.json_block(P.for_model(g["plan"])) if has_plan else "(none yet: this is the first pass)"

    def user(sees: bool) -> str:
        if not refs:
            ref_text = "(none)"
        else:
            head = (f"({len(frames)} attached as images, in this order)" if sees and len(frames) == len(shown)
                    else "(you cannot see these: rely on the user's notes)")
            ref_text = head + "\n" + "\n".join(
                f'- {r["id"]} "{r["name"]}" (for: {r.get("use", "style")})' + (f': {r["note"]}' if r.get("note") else "")
                for r in refs)
        fixed = (f'BRIEF: {g["brief"]}\n\nTARGET: about {g["settings"]["length"]} seconds, vertical 9:16\n\n'
                 f"REFERENCES {ref_text}\n\nCURRENT PLAN:\n{plan_text}\n\n")
        tail = f"USER'S NEW MESSAGE:\n{message}"
        room = base.room("producer", system, fixed + tail, frames=len(frames) if sees else 0)
        past = _history(earlier, max(0, room))
        return fixed + (f"CONVERSATION SO FAR:\n{past}\n\n" if past else "") + tail

    def validate(d: dict) -> tuple[str, dict[str, Any] | None]:
        reply = str(d.get("reply") or "").strip()
        plan = P.clean_plan(d["plan"], g["plan"], g["refs"]) if isinstance(d.get("plan"), dict) else None
        if not reply and plan is None:
            raise ValueError('the reply needs "reply" text, a "plan", or both')
        return reply or "Updated the plan.", plan

    (reply, plan), _saw = base.call_seeing("producer", system, user, validate, log, frames,
                                           project_id=ed.project["id"])
    with ed.lock:
        if plan is not None:
            g["plan"] = plan
            if plan.get("title") and ed.project.get("name") in ("New video", "", None):
                ed.project["name"] = plan["title"][:60]
        g["chat"].append({"role": "assistant", "text": reply, "ts": store.now(), "changed": plan is not None})
        P.touch(ed)
    ed.save()
    if plan is not None:
        log(f"plan updated: {len(plan['shots'])} shots, about {P.total_seconds(plan):.0f}s")
    return reply
