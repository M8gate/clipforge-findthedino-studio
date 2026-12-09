"""Shared agent plumbing: call a model for JSON (with one repair turn and a run log), show it frames,
and hand every agent the active playbook and the user's taste notes."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from .. import budget, llm, prompts, store
from ..config import DATA
from ..jobs import Cancelled
from ..jsonutil import extract_json
from ..media import probe

Log = Callable[[str], None]
TASTE_FILE = DATA / "training" / "taste.json"


class StageError(Exception):
    pass


def json_block(obj: Any) -> str:
    return "```json\n" + json.dumps(obj, ensure_ascii=False, indent=1) + "\n```"


def num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def profile_for(stage: str, model_id: str | None = None) -> dict[str, Any]:
    p = store.get_profile(model_id or store.model_for(stage))
    if not p:
        raise StageError(f"No model is set up for the {stage} stage")
    return p


TRANSIENT_WAITS = [5, 15, 45, 90]      # seconds between tries when the model's server has a passing problem


def _pause(seconds: float) -> None:
    """Wait, but stop waiting at once if the job is stopped."""
    from ..jobs import check_cancel, current_cancel

    ev = current_cancel()
    if ev is not None:
        ev.wait(seconds)
    else:
        time.sleep(seconds)
    check_cancel()


def room(stage: str, system: str = "", fixed: str = "", frames: int = 0, share: float = 1.0, out: int | None = None) -> int:
    """How many characters of material this stage's model can take in one request (see budget.py)."""
    return budget.room_chars(profile_for(stage), stage, system, fixed, frames, share, out)


def item_cost(stage: str, out_tokens_each: int) -> int:
    """Prompt room one item's part of the answer uses up (for batching: see budget.item_cost)."""
    return budget.item_cost(profile_for(stage), out_tokens_each)


def _with_note(msgs: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    """Add a correction to the last user message (no echo of the bad reply: on a small window that would
    push out the material the model needs)."""
    out = [dict(m) for m in msgs]
    for m in reversed(out):
        if m["role"] == "user" and isinstance(m.get("content"), str):
            m["content"] = m["content"] + "\n\nNOTE: " + note
            break
    return out


def batches(items: list[Any], size_of: Callable[[Any], int], limit: int) -> list[list[Any]]:
    """Split items into groups whose total size fits the limit (always at least one item per group)."""
    out: list[list[Any]] = [[]]
    used = 0
    for it in items:
        n = size_of(it)
        if out[-1] and used + n > limit:
            out.append([])
            used = 0
        out[-1].append(it)
        used += n
    return [g for g in out if g]


def call_json(stage: str, system: str, user: str, validate: Callable[[dict], Any], log: Log,
              images: list[bytes] | None = None, model_id: str | None = None, project_id: str = "",
              messages: list[dict[str, Any]] | None = None, max_tokens: int | None = None) -> Any:
    """Call a model for JSON. The request is sized to the model's context window first, so it cannot overflow;
    if the server still objects, or a thinking model uses up its allowance, it is shrunk or re-asked without
    thinking. A bad reply gets a repair turn. Every call is logged."""
    profile = profile_for(stage, model_id)
    base_msgs = list(messages) if messages else [{"role": "user", "content": user}]
    msgs = base_msgs
    imgs = list(images or [])
    level = budget.thinking(profile, stage)
    local = budget.is_local(profile)
    if local:
        budget.ensure_loaded(profile, log)
    squeeze, boost, repairs, error = 1.0, 1.0, 0, ""
    hiccups = 0
    for attempt in range(1, 14):
        fitted, limit, trimmed = budget.fit(profile, stage, system, msgs, len(imgs), level, squeeze, boost)
        if trimmed:
            log(f"{stage}: WARNING: this request was too big for {profile.get('label')}'s {budget.context_tokens(profile):,}-token "
                "window, so the middle of its material was left out")
        cap = max(250, int(limit - budget.OUT.get(stage, 1200) * 0.7)) if local and level in ("low", "full") else None
        chars = len(system) + sum(len(m["content"]) for m in fitted if isinstance(m.get("content"), str))
        rec: dict[str, Any] = {"run_id": store.new_id("run"), "ts": store.now(), "project_id": project_id,
                               "stage": stage, "attempt": attempt, "model_id": profile["id"],
                               "model_label": profile.get("label"), "system": system, "messages": list(fitted),
                               "images": len(imgs), "max_tokens": limit, "thinking": level,
                               "context": budget.context_tokens(profile) if local else None}
        log(f"{stage}: asking {profile.get('label')}" + (" (again)" if attempt > 1 else ""))
        try:
            res = llm.complete(profile, system, fitted, role=stage, images=imgs or None, max_tokens=limit,
                               thinking=level, reason_cap=cap)
        except Cancelled:
            raise
        except llm.ContextOverflow as e:
            rec.update(ok=False, error=f"context overflow: {e}"[:400], output="")
            store.log_run(rec)
            prev_ctx = budget.context_tokens(profile)
            if e.n_ctx:
                budget.learn_ctx(profile, e.n_ctx)          # now we know the real window
            if e.n_prompt:
                budget.learn_ratio(profile, chars, e.n_prompt)
            # Always shrink squeeze if learning n_ctx did not actually reduce the window (avoids 13x identical retries)
            if not e.n_ctx or int(e.n_ctx) >= prev_ctx:
                squeeze *= 0.65
            if imgs:
                keep = len(imgs) // 2
                if keep > 0:
                    step = len(imgs) / keep
                    imgs = [imgs[int(i * step)] for i in range(keep)]
                else:
                    imgs = []
            log(f"{stage}: that was too big for the model's window; made it smaller and trying again")
            continue
        except llm.TransientError as e:
            rec.update(ok=False, error=f"server problem: {e}"[:400], output="")
            store.log_run(rec)
            if hiccups >= len(TRANSIENT_WAITS):
                raise StageError(f"{profile.get('label')} kept failing on its side ({str(e)[:160]}). Nothing is lost: "
                                 "resume in a few minutes.") from e
            wait = TRANSIENT_WAITS[hiccups]
            hiccups += 1
            log(f"{stage}: {profile.get('label')}'s server had a problem ({str(e)[:70]}); trying again in {wait:g}s "
                f"(try {hiccups + 1} of {len(TRANSIENT_WAITS) + 1})")
            _pause(wait)
            continue
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=f"{type(e).__name__}: {e}", output="")
            store.log_run(rec)
            raise StageError(f"{profile.get('label')}: {e}") from e
        budget.learn_ratio(profile, chars, res["input_tokens"] if not imgs else None)
        rec.update(output=res["text"], latency_ms=res["latency_ms"], input_tokens=res["input_tokens"],
                   output_tokens=res["output_tokens"], stop_reason=res["stop_reason"],
                   reasoning_chars=len(res.get("reasoning") or ""))
        stop = res["stop_reason"]
        cut = stop in ("max_tokens", "length", "reasoning_overrun")
        if cut:
            # 1. whatever arrived complete is used: a cut-off list of 8 good items is 8 good items
            part = None
            if res["text"].strip():
                try:
                    part = validate(extract_json(res["text"]))
                except (ValueError, KeyError, TypeError, AttributeError):
                    part = None
            if part is not None:
                rec.update(ok=True, error="cut short: kept the complete part")
                store.log_run(rec)
                log(f"{stage}: the answer was cut short; kept the part that was complete")
                return part
            rec.update(ok=False, error="ran out of output room" + (" while thinking" if not res["text"].strip() else ""))
            store.log_run(rec)
            # 2. otherwise give the ANSWER more room. The prompt is only ever made smaller for a model whose
            #    window is genuinely too small: cutting material out is the last resort, never the first.
            if not local:
                boost *= 2.5
                log(f"{stage}: the answer ran out of room (the model's thinking counts against it); asking again with a bigger allowance")
            elif level in ("low", "full"):
                level = "none"
                log(f"{stage}: the model spent its allowance thinking; asking again without thinking")
            else:
                squeeze *= 0.75
                log(f"{stage}: the answer didn't fit this model's window; sending less so it has more room")
            continue
        try:
            data = validate(extract_json(res["text"]))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            error = str(e)
            rec.update(ok=False, error=error)
            store.log_run(rec)
            repairs += 1
            if repairs > 3:
                break
            if local and budget.context_tokens(profile) < 16000:
                msgs = _with_note(base_msgs, f"your last reply could not be used ({error}). Reply with only the JSON object, "
                                             "complete and in exactly the format asked for.")
            else:
                bad = res["text"] or "(empty)"
                msgs = base_msgs + [{"role": "assistant", "content": bad if len(bad) < 3000 else bad[:1500] + " ... " + bad[-1000:]},
                                    {"role": "user", "content": prompts.FIX_JSON.format(error=error)}]
            continue
        rec.update(ok=True, error="")
        store.log_run(rec)
        return data
    raise StageError(f"{profile.get('label')} did not return usable JSON for {stage}: {error or 'ran out of attempts'}")


def call_seeing(stage: str, system: str, user: Callable[[bool], str], validate: Callable[[dict], Any], log: Log,
                frames: list[bytes], **kw: Any) -> tuple[Any, bool]:
    """call_json with frames; if the model rejects images, retry once without. Never retries auth/404/connection errors."""
    profile = profile_for(stage, kw.get("model_id"))
    if frames and llm.can_see(profile):
        keep = budget.max_frames(profile, stage, system, len(frames))
        if keep and keep < len(frames):                     # fewer frames, evenly spread, on small windows
            step = len(frames) / keep
            frames = [frames[int(i * step)] for i in range(keep)]
        if keep:
            try:
                return call_json(stage, system, user(True), validate, log, images=frames, **kw), True
            except StageError as e:
                msg = str(e).lower()
                # Only fall back to text-only on vision/image/context rejections, not auth or missing model errors
                if any(w in msg for w in ("api key", "not set", "authentication", "unauthorized", "401", "403", "404",
                                          "cannot reach", "not found", "insufficient", "quota")):
                    raise
                log(f"the {stage} model couldn't take the frames ({str(e)[:120]}); going on without them")
    return call_json(stage, system, user(False), validate, log, **kw), False


def can_see(stage: str) -> bool:
    try:
        return llm.can_see(profile_for(stage))
    except StageError:
        return False


def frames_between(path: str, a: float, b: float, duration: float, log: Log, most: int = 24) -> tuple[list[bytes], list[float]]:
    """Frames across a stretch of a source video for a model that can see: one every few seconds."""
    from ..jobs import check_cancel

    if not path or not Path(path).exists() or b <= a:
        return [], []
    a = 0.0 if a < 5 else a
    b = min(duration - 0.3, duration if b >= duration - 5 else b)
    n = int(min(most, max(6, (b - a) / 3)))
    frames, times = [], []
    for k in range(n):
        check_cancel()
        at = a + (b - a) * (k + 0.5) / n
        try:
            frames.append(probe.still(path, at, width=320))
            times.append(round(at, 1))
        except Exception as e:  # noqa: BLE001
            log(f"couldn't take a frame at {at:.0f}s: {str(e)[:80]}")
    return frames, times


# ---------------------------------------------------------------- what the agents have learned
def active_playbook() -> dict[str, Any] | None:
    pid = store.load_settings().get("active_playbook")
    if not pid:
        return None
    return store.read_json(DATA / "training" / pid / "playbook.json")


def playbook_block(role: str) -> str:
    """The trained playbook (and your taste notes) as text for a role's prompt; '' when there is none."""
    parts = []
    pb = active_playbook()
    if pb and pb.get("rules"):
        rules = pb["rules"]
        wanted = {"director": ("hook", "structure", "avoid"), "editor": ("hook", "pacing", "captions", "framing_and_look", "sound", "avoid"),
                  "package": ("packaging",), "judge": ("hook", "structure", "pacing", "avoid"),
                  "copilot": ("pacing", "captions", "sound", "avoid")}.get(role, tuple(rules))
        lines = [f"PLAYBOOK \"{pb.get('name', 'trained')}\" (learned from {pb.get('examples', '?')} Shorts you trained on; "
                 "follow it unless it clearly doesn't fit this clip):"]
        for key in wanted:
            for r in rules.get(key) or []:
                lines.append(f"- [{key.replace('_', ' ')}] {r}")
        note = pb.get({"director": "director_notes", "editor": "editor_notes", "package": "packager_notes",
                       "judge": "judge_notes", "copilot": "editor_notes"}.get(role, ""), "")
        if note:
            lines.append(f"Notes: {note}")
        t = pb.get("targets") or {}
        if t and role in ("editor", "judge", "director", "copilot"):
            t_parts = []
            if t.get("duration") is not None:
                t_parts.append(f"typical length {t['duration']}s")
            if t.get("seconds_per_cut") is not None:
                t_parts.append(f"a cut about every {t['seconds_per_cut']}s")
            if t.get("words_per_second") is not None:
                t_parts.append(f"{t['words_per_second']} words/s")
            if t.get("first_words_at") is not None:
                t_parts.append(f"first word by {t['first_words_at']}s")
            if t_parts:
                lines.append("Measured targets from those Shorts: " + ", ".join(t_parts) + ".")
        parts.append("\n".join(lines))
    taste = (store.read_json(TASTE_FILE, {}) or {}).get("learned_guidance", "")
    if taste and role in ("director", "editor", "judge", "copilot"):
        parts.append("WHAT THIS USER LIKES (learned from their reviews and hand edits):\n" + taste)
    return ("\n" + "\n\n".join(parts) + "\n") if parts else ""
