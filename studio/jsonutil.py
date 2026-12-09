"""Pull a JSON object out of a model reply, whatever the model wrapped it in."""
from __future__ import annotations

import json
import re
from typing import Any

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>", re.I)
_THINK_CLOSE = re.compile(r"</think>", re.I)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def extract_json(text: str) -> dict[str, Any]:
    if not text or not text.strip():
        raise ValueError("the reply was empty")
    cleaned = _THINK.sub("", text)
    if _THINK_OPEN.search(cleaned):
        # Unterminated reasoning block: keep anything after a stray </think>, else drop from <think> onward
        parts = _THINK_CLOSE.split(cleaned)
        cleaned = parts[-1] if len(parts) > 1 else _THINK_OPEN.split(cleaned, maxsplit=1)[0]
    candidates = [m.group(1) for m in _FENCE.finditer(cleaned)] + [cleaned]
    for chunk in candidates:
        obj = _outer_object(chunk)
        if obj is not None:
            return obj
    raise ValueError("no JSON object was found in the reply")


def _loads(chunk: str) -> dict[str, Any] | None:
    for attempt in (chunk, _TRAILING_COMMA.sub(r"\1", chunk)):
        try:
            obj = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        return obj if isinstance(obj, dict) else None
    return None


def _outer_object(s: str) -> dict[str, Any] | None:
    """Find the outermost valid {...} iteratively (no RecursionError, bounded scan)."""
    pos = 0
    attempts = 0
    while attempts < 200:
        start = s.find("{", pos)
        if start == -1:
            return None
        attempts += 1
        end = _matching_brace(s, start)
        chunk = s[start:end + 1] if end is not None else s[start:]
        obj = _loads(chunk) or _loads(_escape_stray_quotes(chunk))
        if obj is None and end is None:
            closed = _close_open(chunk)
            obj = _loads(closed) or _loads(_escape_stray_quotes(closed)) if closed else None
        if obj is not None:
            return obj
        pos = start + 1
        # Fast-forward past long runs of bogus leading '{' (e.g. "{{{{{\"ok\": true}")
        while pos + 1 < len(s) and s[pos] == "{" and s[pos + 1] == "{":
            pos += 1
    return None


def _close_open(s: str) -> str | None:
    """Cut an unterminated JSON object back to its last complete value and add the missing closers."""
    stack: list[str] = []
    in_str = esc = False
    safe: tuple[int, list[str]] | None = None       # (cut position, brackets still open there)
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"' and _closes_string(s, i + 1):
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                return None
            stack.pop()
            if stack:
                safe = (i + 1, list(stack))             # a whole item just ended: a safe place to stop
    if not stack:
        return s
    if safe is None:
        return None
    cut, open_ = safe
    return s[:cut] + "".join(reversed(open_))


def _matching_brace(s: str, start: int) -> int | None:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"' and _closes_string(s, i + 1):
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _escape_stray_quotes(s: str) -> str:
    """Escape quote marks a model left inside a text value (the game "Steal a Brainrot" won), which break JSON.
    A quote ends a string only when JSON structure follows it; any other quote inside a string is escaped."""
    out, in_str, esc = [], False, False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                if _closes_string(s, i + 1):
                    in_str = False
                else:
                    out.append('\\"')
                    continue
            elif ch in "\n\r":  # raw line breaks inside a string are invalid JSON too
                out.append("\\n" if ch == "\n" else "")
                continue
        elif ch == '"':
            in_str = True
        out.append(ch)
    return "".join(out)


def _closes_string(s: str, j: int) -> bool:
    """Is the quote just before s[j] the end of a JSON string? Yes if what follows is JSON structure."""
    while j < len(s) and s[j] in " \t\r\n":
        j += 1
    if j >= len(s) or s[j] in ":}]":
        return True
    if s[j] == ",":
        j += 1
        while j < len(s) and s[j] in " \t\r\n":
            j += 1
        if j >= len(s) or s[j] in '"{[-0123456789':
            return True
        # Only match genuine JSON literals (true, false, null), not natural dialogue like ", then" or ", not"
        for lit in ("true", "false", "null"):
            if s.startswith(lit, j) and (j + len(lit) >= len(s) or s[j + len(lit)] in " \t\r\n,}]"):
                return True
    return False
