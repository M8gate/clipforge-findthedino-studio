"""Token budgeting: every request is sized to the model's real context window before it is sent.

Local models fail in two ways: the prompt is bigger than the loaded context (the server refuses it), or the
model spends its whole output allowance thinking and never answers. So, for each call:
  1. find the real context window (LM Studio and Ollama report it; an overflow error teaches the exact number),
  2. estimate the prompt's tokens with a ratio learned from the server's own counts,
  3. give the callers a size to build to (room_chars) and, as a last line of defence, trim what still doesn't fit,
  4. set max_tokens to exactly what is left, so prompt + answer can never exceed the window.
Thinking is handled in llm.py (reasoning effort + a watchdog) and agents/base.py (retry without thinking)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .config import NO_WINDOW

# what each agent's answer needs, in tokens (thinking allowance is added on top when thinking is on)
OUT = {"director": 1300, "scout": 1800, "critic": 1600, "editor": 1100, "package": 800, "judge": 800, "coach": 600,
       "copilot": 1300, "analyst": 1500, "trainer": 2200, "showrunner": 1200, "librarian": 1500, "producer": 2600}
THINK_STAGES = {"director", "scout", "critic", "editor", "judge", "analyst", "trainer", "showrunner", "copilot", "producer"}
IMAGE_TOKENS = 800
TRIM_NOTE = "\n[... part of this was left out to fit the model's context window ...]\n"

_state_lock = threading.RLock()
_ctx: dict[str, tuple[float, int]] = {}     # detected context windows (short cache)
_learned_ctx: dict[str, int] = {}           # exact windows learned from overflow errors
_ratio: dict[str, float] = {}               # chars per token, learned from the server's own counts


def key(profile: dict[str, Any]) -> str:
    return f"{profile.get('base_url', '')}|{profile.get('model', '')}"


def is_local(profile: dict[str, Any]) -> bool:
    url = (profile.get("base_url") or "").lower()
    return profile.get("provider") == "openai" and bool(url) and any(
        h in url for h in ("localhost", "127.0.0.1", "0.0.0.0", "//192.168.", "//10.", "host.docker.internal"))


_unloaded: set[str] = set()                 # local models seen not loaded: re-check them soon
_load_lock = threading.Lock()


def _lmstudio_info(base: str, model: str) -> dict[str, Any] | None:
    import httpx

    root = re.sub(r"/v1/?$", "", base.rstrip("/"))
    try:
        r = httpx.get(f"{root}/api/v0/models", timeout=3)
        return next((m for m in r.json().get("data", []) if m.get("id") == model), None)
    except Exception:  # noqa: BLE001 - not LM Studio, or not running
        return None


def _lmstudio_ctx(base: str, model: str) -> int | None:
    m = _lmstudio_info(base, model)
    if m is None:
        return None
    k = f"{base}|{model}"
    if m.get("state") == "loaded" and m.get("loaded_context_length"):
        with _state_lock:
            _unloaded.discard(k)
        return int(m["loaded_context_length"])
    # not loaded: LM Studio loads it on first use with its own (small) default window. Assume little until we see it.
    with _state_lock:
        _unloaded.add(k)
    return min(int(m.get("max_context_length") or 4096), 4096)


def ensure_loaded(profile: dict[str, Any], log: Any = None) -> None:
    """If a local LM Studio model isn't loaded, load it ourselves with a roomy window and one request at a
    time, instead of letting the first request trigger LM Studio's small just-in-time default.
    A model that is already loaded is left exactly as it is."""
    if not is_local(profile):
        return
    from . import store

    s = store.load_settings()
    if not s.get("local_autoload", True) or not lms_path():
        return
    with _load_lock:
        m = _lmstudio_info(profile.get("base_url") or "", profile.get("model", ""))
        if m is None or m.get("state") == "loaded":
            return
        others = [str(x.get("modelKey") or x.get("identifier") or "another model")
                  for x in lmstudio_loaded() if x.get("modelKey") != profile.get("model")]
        if others:
            if log:
                log(f"{', '.join(others)} is loaded in LM Studio too, so {profile.get('model')} gets LM Studio's default window "
                    "(unload the other model to give this one 32k)")
            return
        want = min(int(s.get("local_window", 32768)), int(m.get("max_context_length") or 32768))
        if log:
            log(f"loading {profile.get('model')} in LM Studio with a {want:,}-token window (it wasn't loaded)")
        try:
            lmstudio_reload(profile["model"], want)
        except Exception as e:  # noqa: BLE001 - fall back to whatever LM Studio does on first use
            if log:
                log(f"couldn't pre-load it ({str(e)[:120]}); carrying on with LM Studio's default window")
        forget(profile)


def _ollama_ctx(base: str, model: str) -> int | None:
    import httpx

    root = re.sub(r"/v1/?$", "", base.rstrip("/"))
    try:
        r = httpx.post(f"{root}/api/show", json={"model": model}, timeout=4)
        if r.status_code != 200:
            return None
        d = r.json()
        m = re.search(r"num_ctx\s+(\d+)", d.get("parameters") or "")
        if m:
            return int(m.group(1))
        return int(os.environ.get("OLLAMA_CONTEXT_LENGTH") or 4096)
    except Exception:  # noqa: BLE001
        return None


def context_tokens(profile: dict[str, Any]) -> int:
    """The context window this model really has right now, in tokens."""
    if profile.get("provider") == "mock":
        return 1_000_000
    manual = int(profile.get("context_tokens") or 0)
    if manual > 0:
        return manual
    k = key(profile)
    with _state_lock:
        if k in _learned_ctx:
            return _learned_ctx[k]
        hit = _ctx.get(k)
        ttl = 4 if k in _unloaded else 45
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    if profile.get("provider") == "anthropic":
        n = 180_000
    elif not is_local(profile):
        n = max(16_000, int(int(profile.get("context_chars") or 300_000) / 3.5))
    else:
        base = profile.get("base_url") or ""
        n = _lmstudio_ctx(base, profile.get("model", "")) or _ollama_ctx(base, profile.get("model", "")) or 4096
    with _state_lock:
        _ctx[k] = (time.time(), n)
    return n


def source(profile: dict[str, Any]) -> str:
    """Where the context number came from, for showing in Settings."""
    if int(profile.get("context_tokens") or 0) > 0:
        return "set by you"
    with _state_lock:
        if key(profile) in _learned_ctx:
            return "reported by the server"
    return "detected" if is_local(profile) else "assumed"


def learn_ctx(profile: dict[str, Any], n_ctx: int | None) -> None:
    if n_ctx and n_ctx > 256:
        with _state_lock:
            _learned_ctx[key(profile)] = int(n_ctx)


def halve_ctx(profile: dict[str, Any]) -> int:
    """The server said 'too big' without saying how big it can be: assume half and try again."""
    n = max(1024, context_tokens(profile) // 2)
    with _state_lock:
        _learned_ctx[key(profile)] = n
    return n


def forget(profile: dict[str, Any] | None = None) -> None:
    with _state_lock:
        if profile is None:
            _ctx.clear()
            _learned_ctx.clear()
        else:
            _ctx.pop(key(profile), None)
            _learned_ctx.pop(key(profile), None)


def ratio(profile: dict[str, Any]) -> float:
    """Characters per token for this model. Starts cautious; corrected by the server's own counts."""
    with _state_lock:
        return _ratio.get(key(profile), 2.7)


def learn_ratio(profile: dict[str, Any], chars: int, tokens: int | None) -> None:
    if tokens and tokens > 200 and chars > 600:
        seen = max(1.5, min(6.0, chars / tokens))
        with _state_lock:
            old = _ratio.get(key(profile))
            # lean towards the denser reading: under-counting tokens is the mistake that hurts
            _ratio[key(profile)] = seen if old is None else min(old * 0.5 + seen * 0.5, seen * 1.15)


def tokens(profile: dict[str, Any], text: str) -> int:
    return int(len(text) / ratio(profile)) + 6


def thinking(profile: dict[str, Any], stage: str, level: str | None = None) -> str:
    """none | low | full for this call. Only local models are steered; cloud ones manage their own."""
    if not is_local(profile):
        return "default"
    from . import store

    want = level or profile.get("thinking") or store.load_settings().get("local_thinking", "low")
    if want != "none" and stage not in THINK_STAGES:
        return "none"                                   # mechanical jobs (packaging, tool calls) don't need it
    return want


def out_tokens(profile: dict[str, Any], stage: str, level: str = "none") -> int:
    out = OUT.get(stage, 1200)
    if level in ("low", "full", "default") and profile.get("provider") != "mock":
        ctx = context_tokens(profile)
        out += int(min(ctx * (0.12 if level == "low" else 0.25), 1500 if level == "low" else 6000))
    return out


def margin(profile: dict[str, Any]) -> int:
    return 160 + int(context_tokens(profile) * 0.03)


def room_chars(profile: dict[str, Any], stage: str, system: str = "", fixed: str = "", frames: int = 0,
               share: float = 1.0, out: int | None = None) -> int:
    """How many characters of material (transcript, clips, examples) a prompt for this stage can carry.
    out: the answer's base size in tokens when the caller counts the rest per item (see item_cost)."""
    ctx = context_tokens(profile)
    level = thinking(profile, stage)
    answer = out_tokens(profile, stage, level) - (OUT.get(stage, 1200) - out if out is not None else 0)
    free = ctx - tokens(profile, system) - tokens(profile, fixed) - answer \
        - frames * IMAGE_TOKENS - margin(profile)
    return max(500, int(free * ratio(profile) * share))


def item_cost(profile: dict[str, Any], out_tokens_each: int) -> int:
    """What one item's share of the ANSWER costs, in characters of prompt room. An answer that grows with the
    number of items (one edit plan per clip) has to be paid for per item, or a full batch leaves it no room."""
    return int(out_tokens_each * ratio(profile))


def max_frames(profile: dict[str, Any], stage: str, system: str = "", want: int = 24) -> int:
    """How many frames a vision call can afford (a third of the window at most)."""
    if not is_local(profile):
        return want
    return max(0, min(want, int(context_tokens(profile) * 0.33 / IMAGE_TOKENS)))


def _trim_middle(text: str, keep: int) -> str:
    if len(text) <= keep:
        return text
    keep = max(200, keep - len(TRIM_NOTE))
    tail = int(keep * 0.45)                      # the reply format sits at the end of every prompt: keep it
    return text[:keep - tail] + TRIM_NOTE + text[-tail:]


CLOUD_OUT = 32000       # thinking counts against max_tokens on current cloud models: give the answer real room
CLOUD_OUT_MAX = 120000


def fit(profile: dict[str, Any], stage: str, system: str, messages: list[dict[str, Any]], images: int = 0,
        level: str = "none", squeeze: float = 1.0, boost: float = 1.0) -> tuple[list[dict[str, Any]], int, bool]:
    """(messages that fit, max_tokens that fit, whether anything was trimmed).
    squeeze < 1 asks for a smaller prompt than strictly needed (after the server refused one).
    boost > 1 asks for a bigger answer allowance (after an answer ran out of room on a model that has the window)."""
    ctx = int(context_tokens(profile) * squeeze)
    want_out = out_tokens(profile, stage, level)
    used = tokens(profile, system) + sum(tokens(profile, m["content"]) for m in messages if isinstance(m.get("content"), str)) \
        + images * IMAGE_TOKENS
    budget = ctx - margin(profile)
    trimmed = False
    if used + want_out * 0.6 > budget:
        msgs = [dict(m) for m in messages]
        over = used + want_out * 0.6 - budget
        # shrink the biggest user message (the transcript or clip data), never the system prompt
        idx = max((i for i, m in enumerate(msgs) if m["role"] == "user" and isinstance(m.get("content"), str)),
                  key=lambda i: len(msgs[i]["content"]), default=None)
        if idx is not None:
            text = msgs[idx]["content"]
            keep = max(400, len(text) - int(over * ratio(profile)) - 80)
            msgs[idx]["content"] = _trim_middle(text, keep)
            used -= tokens(profile, text) - tokens(profile, msgs[idx]["content"])
            messages, trimmed = msgs, True
    cap = int(profile.get("max_tokens") or 0)
    room = max(256, budget - used)
    if is_local(profile) or profile.get("provider") == "mock":
        limit = min(room, max(cap, want_out) if cap else room)
    elif profile.get("provider") == "anthropic":
        # Current Claude models count adaptive thinking against max_tokens: give the answer real room
        base_out = max(cap, want_out, CLOUD_OUT) if cap >= CLOUD_OUT or not cap else max(cap, want_out)
        limit = min(room, CLOUD_OUT_MAX, int(base_out * boost))
    else:
        # Respect explicit profile max_tokens on OpenAI/OpenRouter/Gemini so 4k-16k capped models don't HTTP 400
        base_out = cap if cap > 0 else max(want_out, 8192)
        limit = min(room, CLOUD_OUT_MAX, int(base_out * boost) if cap == 0 else min(cap, int(max(want_out, cap) * boost)))
    return messages, int(limit), trimmed


# ---------------------------------------------------------------- LM Studio housekeeping
def lms_path() -> str | None:
    p = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")
    return str(p) if p.exists() else None


def lmstudio_loaded() -> list[dict[str, Any]]:
    lms = lms_path()
    if not lms:
        return []
    try:
        out = subprocess.run([lms, "ps", "--json"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, creationflags=NO_WINDOW).stdout
        return [m for m in json.loads(out or "[]") if m.get("type") == "llm"]
    except Exception:  # noqa: BLE001
        return []


def lmstudio_reload(model: str, context: int = 32768) -> str:
    """Reload a model in LM Studio with a bigger context window and one request at a time."""
    lms = lms_path()
    if not lms:
        raise RuntimeError("LM Studio's command-line tool (lms) wasn't found. In LM Studio, load the model with a "
                           f"context length of {context} yourself (Developer tab).")
    cur = next((m for m in lmstudio_loaded() if m.get("modelKey") == model or m.get("identifier") == model), None)
    if cur and int(cur.get("contextLength") or 0) >= context and int(cur.get("parallel") or 1) == 1:
        return f"{model} already has a {cur['contextLength']:,}-token window"
    if cur:
        subprocess.run([lms, "unload", cur.get("identifier") or model], capture_output=True, timeout=120, creationflags=NO_WINDOW)
    limit = int((cur or {}).get("maxContextLength") or context)
    context = min(context, limit)
    r = subprocess.run([lms, "load", model, "--context-length", str(context), "--parallel", "1", "-y"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600, creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"LM Studio couldn't load {model} with a {context:,}-token window: {(r.stderr or r.stdout)[-300:]}")
    forget()
    return f"{model} reloaded with a {context:,}-token window"
