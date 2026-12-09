"""Higgsfield, through its official command-line tool (@higgsfield/cli 1.2.x).

The CLI signs in with your Higgsfield account in a browser (`higgsfield auth login`), so the app never sees a
password or key and generations use the same plan and credits as the Higgsfield skill. Every call here asks the
CLI for JSON and reads it defensively: the CLI is young and its output shape may shift between versions.

Written against the tool's own help:
  generate create <job_type> --prompt ... --name value   media: --start-image, --image-references (paths are
                                                         uploaded by the tool), --wait --wait-timeout 20m
  generate cost <job_type> ...same params                estimates credits, creates nothing
  model list --video | voices list | account status | workspace list / set <id>
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .. import config
from ..jobs import check_cancel
from . import hfmcp
from . import hfmcp_api as M

Log = Callable[[str], None]

LOGIN = '& "$env:APPDATA\\npm\\higgsfield.cmd" auth login'
INSTALL_STEPS = (
    "1. Install Node.js (nodejs.org, or: winget install OpenJS.NodeJS.LTS)\n"
    "2. In a terminal:  npm install -g @higgsfield/cli\n"
    "3. Then:  higgsfield auth login   (opens your browser to sign in)\n"
    "4. Back here, click Check connection and choose your workspace."
)

# Shown first in the picker, and used until the CLI answers with its own list. (id, name, shortest, longest seconds)
KNOWN_VIDEO = [
    ("magi_2", "MAGI-2", 4, 30),
    ("kling3_0", "Kling 3.0", 3, 15),
    ("seedance_2_5", "Seedance 2.5", 4, 30),
    ("seedance_2_0_mini", "Seedance 2.0 Mini", 4, 15),
    ("minimax_h3", "MiniMax H3", 4, 15),
    ("wan3_0", "Wan 3.0", 4, 15),
    ("veo3_1", "Veo 3.1", 4, 8),
    ("grok_video_v15", "Grok Video 1.5", 2, 15),
    ("flux_3_video", "FLUX 3 Video", 5, 20),
    ("kling4_0", "Kling 4.0", 3, 15),
    ("minimax_hailuo", "Minimax Hailuo", 6, 10),
]
# "video" models that edit or process a video instead of making one: not offered as shot generators
_UTILITY = ("upscale", "depth", "fps_boost", "sam_", "background", "deflicker", "topaz", "replace_object",
            "motion_control", "intone", "ad_multiplier", "realtor", "video_edit", "_flf", "image_reference")
SPEECH_MODEL = "text2speech_v2"
SPEECH_ENGINES = ["elevenlabs", "minimax", "seed_speech", "vibe_voice", "cozy_voice", "seed_audio"]
MEDIA_FLAGS = ("start-image", "end-image", "image-references", "video-references", "audio-references")
_URL = re.compile(r"https?://[^\s\"'<>]+")
_cache: dict[str, Any] = {}
TRIAL = ("Higgsfield refused to generate: your plan is on a trial, and on a trial Higgsfield only allows generating "
         "through its MCP connector (the Higgsfield skill inside Claude), not through the command-line tool this app "
         "uses. Nothing was charged. It works here once the plan is a paid one; until then, use Storyboard draft.")
_refused = {"trial": False}          # set when a generation is refused for the plan; cleared by Check connection


class HiggsfieldError(RuntimeError):
    pass


def via() -> str:
    """Which way the app reaches Higgsfield: its MCP connector once the app is signed in there (the route every
    plan allows, trials included), else the command-line tool."""
    return "mcp" if hfmcp.signed_in() else "cli"


def sign_in(log: Log) -> dict[str, Any]:
    """Sign the app in to Higgsfield's MCP connector (opens the browser), then check the connection."""
    try:
        hfmcp.login(log)
    except hfmcp.McpError as e:
        raise HiggsfieldError(str(e)) from e
    return connect()


def sign_out() -> None:
    hfmcp.logout()
    forget()


def exe() -> str | None:
    found = config.find_binary("higgsfield")
    if found:
        return found
    for base in (os.environ.get("APPDATA", ""), os.environ.get("LOCALAPPDATA", "")):
        for name in ("higgsfield.cmd", "higgsfield.exe"):
            p = Path(base) / "npm" / name
            if base and p.exists():
                return str(p)
    return None


def forget() -> None:
    _cache.clear()
    M.forget()
    config._BIN_CACHE.pop("higgsfield", None)


def _node() -> str | None:
    found = config.find_binary("node")
    if found:
        return found
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("LOCALAPPDATA", "")):
        p = Path(base) / "nodejs" / "node.exe"
        if base and p.exists():
            return str(p)
    return None


def _command(binary: str) -> list[str]:
    """How to start the CLI. npm installs a .cmd shim around a small Node script that starts the real program
    (vendor/hf.exe): run that program directly, so a prompt full of quotes and symbols never passes through
    cmd.exe's quoting rules and Stop really stops it."""
    if not binary.lower().endswith((".cmd", ".bat")):
        return [binary]
    here = Path(binary).parent
    real = here / "node_modules" / "@higgsfield" / "cli" / "vendor" / "hf.exe"
    if real.exists():
        return [str(real)]
    try:
        shim = Path(binary).read_text(encoding="utf-8", errors="replace")
        m = re.search(r'(node_modules[\\/][^"\r\n]*?\.(?:c?js|mjs))', shim)
        script = here / m.group(1) if m else None
        node = here / "node.exe"
        node_exe = str(node) if node.exists() else _node()
        if script and script.exists() and node_exe:
            return [node_exe, str(script)]
    except OSError:
        pass
    return ["cmd", "/c", binary]


def _safe(arg: str) -> str:
    """Arguments survive any shell: double quotes become single ones, line breaks become spaces."""
    arg = str(arg)
    if not any(c in arg for c in '"%\n\r'):
        return arg
    return " ".join(arg.replace('"', "'").replace("%", " percent ").split())


def _run(args: list[str], timeout: float = 120.0, log: Log | None = None) -> tuple[int, str, str]:
    """Run the CLI; stops it at once if the job is stopped."""
    binary = exe()
    if not binary:
        raise HiggsfieldError("The Higgsfield command-line tool isn't installed yet.\n" + INSTALL_STEPS)
    cmd = _command(binary) + [_safe(a) for a in args]
    env = {**os.environ, "HIGGSFIELD_INSTALL_METHOD": "npm", "NO_COLOR": "1"}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace", creationflags=config.NO_WINDOW, env=env)
    start, said = time.time(), 0.0
    try:
        while True:
            try:
                out, err = proc.communicate(timeout=1.0)
                return proc.returncode, out or "", err or ""
            except subprocess.TimeoutExpired:
                check_cancel()
                waited = time.time() - start
                if waited > timeout:
                    raise HiggsfieldError(f"Higgsfield didn't answer within {timeout / 60:.0f} minutes") from None
                if log and waited - said >= 20:
                    said = waited
                    log(f"still waiting on Higgsfield ({waited:.0f}s)")
    finally:
        if proc.poll() is None:
            proc.kill()


def _json(text: str) -> Any:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):       # JSON after some log lines
        a, b = text.find(opener), text.rfind(closer)
        if 0 <= a < b:
            try:
                return json.loads(text[a:b + 1])
            except json.JSONDecodeError:
                continue
    return None


def _items(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        for key in ("items", "models", "voices", "workspaces", "data", "results", "jobs"):
            if isinstance(data.get(key), list):
                return [d for d in data[key] if isinstance(d, dict)]
        return [data]
    return []


def _problem(err: str, out: str) -> str:
    """signin | workspace | credits | '' : which of the known setup problems an error is."""
    low = (err + "\n" + out).lower()
    if "only_mcp_usage" in low:
        return "trial"
    if "no workspace selected" in low or "workspace set" in low:
        return "workspace"
    if any(w in low for w in ("auth login", "unauthor", "not authenticated", "not logged in", "sign in", "401")):
        return "signin"
    if any(w in low for w in ("insufficient", "not enough credit", "out of credit", "402")):
        return "credits"
    return ""


def _fail(err: str, out: str) -> str:
    text = (err or out or "").strip()
    kind = _problem(err, out)
    if kind == "trial":
        _refused["trial"] = True
        return TRIAL
    if kind == "signin":
        return "Higgsfield needs you to sign in: run  higgsfield auth login  in a terminal, then Check connection."
    if kind == "workspace":
        return "Higgsfield needs a workspace chosen (or a sign-in): click Check connection."
    if kind == "credits":
        return "Higgsfield says there aren't enough credits for that: " + text[-200:]
    return text[-400:] or "the Higgsfield tool gave no reason"


# ---------------------------------------------------------------- connection
def peek() -> dict[str, Any]:
    """The last known status without running anything (safe to call from the window's thread)."""
    if "status" in _cache:
        st = _cache["status"]
        return {**st, "blocked": TRIAL} if _refused["trial"] and st.get("ready") and st.get("via") != "mcp" else st
    if via() == "mcp":
        return {"installed": True, "ready": False, "via": "mcp", "unchecked": True,
                "detail": "Signed in to Higgsfield: click Check connection."}
    if not exe():
        return {"installed": False, "ready": False, "detail": "Not connected to Higgsfield yet: click Connect Higgsfield."}
    return {"installed": True, "ready": False, "detail": "Higgsfield tool found: click Check connection.", "unchecked": True}


def workspaces() -> list[tuple[str, str]]:
    """(label, id) of the workspaces this account can bill to. Raises when not signed in."""
    code, out, err = _run(["workspace", "list", "--json"], timeout=40)
    if code != 0:
        raise HiggsfieldError(_fail(err, out))
    found = []
    for w in _items(_json(out)):
        wid = str(w.get("id") or w.get("workspace_id") or w.get("uuid") or "")
        if not wid:
            continue
        bits = ([f"{w['plan_type']} plan"] if w.get("plan_type") else []) + \
               ([f"{w['credits']:g} credits"] if isinstance(w.get("credits"), (int, float)) else [])
        found.append((str(w.get("name") or w.get("title") or "Your workspace") + (f" ({', '.join(bits)})" if bits else ""), wid))
    return found


def use_workspace(workspace_id: str) -> None:
    code, out, err = _run(["workspace", "set", workspace_id], timeout=40)
    if code != 0:
        raise HiggsfieldError(_fail(err, out))
    forget()


def _account() -> tuple[str, float | None]:
    """('ultra plan, 160 credits', 160.0) when the tool will say (never the email)."""
    try:
        code, out, _err = _run(["account", "status", "--json"], timeout=30)
    except HiggsfieldError:
        return "", None
    data = _json(out) if code == 0 else None
    if not isinstance(data, dict):
        return "", None
    plan = next((str(data[k]) for k in ("subscription_plan_type", "plan_type", "plan") if data.get(k)), "")
    credits = next((data[k] for k in ("credits", "available_credits", "balance") if isinstance(data.get(k), (int, float))), None)
    bits = ([f"{plan} plan"] if plan else []) + ([f"{float(credits):g} credits"] if credits is not None else [])
    return ", ".join(bits), (float(credits) if credits is not None else None)


def status(refresh: bool = False) -> dict[str, Any]:
    """{installed, ready, detail, need}: `ready` means the CLI answered a harmless listing call.
    need is 'signin' or 'workspace' when that is what stands in the way (with 'workspaces' to choose from)."""
    if not refresh and "status" in _cache:
        return _cache["status"]
    if refresh:
        forget()
    if via() == "mcp":
        try:
            st = M.status()
        except HiggsfieldError as e:
            st = {"installed": True, "ready": False, "via": "mcp", "detail": str(e),
                  "need": "signin" if "Connect Higgsfield" in str(e) else ""}
    elif not exe():
        st = {"installed": False, "ready": False, "detail": "Not connected to Higgsfield yet: click Connect Higgsfield."}
    else:
        try:
            code, out, err = _run(["model", "list", "--video", "--json"], timeout=40)
        except HiggsfieldError as e:
            code, out, err = 1, "", str(e)
        if code == 0:
            _cache["models_raw"] = _items(_json(out))
            acct, credits = _account()
            st = {"installed": True, "ready": True, "credits": credits,
                  "detail": "Connected to Higgsfield" + (f": {acct}." if acct else ".")}
        else:
            st = {"installed": True, "ready": False, "detail": _fail(err, out), "need": _problem(err, out)}
            if st["need"] == "workspace":                      # the tool says this both when signed out and when
                try:                                           # signed in with no workspace picked: find out which
                    st["workspaces"] = workspaces()
                    st["detail"] = "Signed in to Higgsfield. Choose which workspace to use: click Check connection."
                except HiggsfieldError:
                    st["need"] = "signin"
                    st["detail"] = "Sign in to Higgsfield: run  higgsfield auth login  in a terminal, then Check connection."
    _cache["status"] = st
    return st


def connect() -> dict[str, Any]:
    """Check the connection and fetch what the pickers need (run this off the window's thread)."""
    _refused["trial"] = False                                  # the plan may have changed: let the next run try
    st = status(refresh=True)
    if st["ready"]:
        try:
            voices()
        except HiggsfieldError:
            pass
    return st


# ---------------------------------------------------------------- catalogues
def _kind(m: dict[str, Any]) -> str:
    for key in ("output_type", "media_type", "type", "kind", "category"):
        v = str(m.get(key) or "").lower()
        if v in ("video", "image", "audio", "text"):
            return v
    return ""


def video_models() -> list[tuple[str, str]]:
    """(label, id) for the model picker: the well-known generators first, then whatever else the account has."""
    if via() == "mcp" and M.models():
        return M.video_models(KNOWN_VIDEO, _UTILITY)
    have: dict[str, str] = {}
    for m in _cache.get("models_raw") or []:
        mid = str(m.get("job_type") or m.get("job_set_type") or m.get("id") or "")
        if mid and _kind(m) in ("video", "") and not any(u in mid for u in _UTILITY):
            have[mid] = str(m.get("display_name") or m.get("name") or mid)
    if not have:
        return [(name, mid) for mid, name, _a, _b in KNOWN_VIDEO]
    first = [(have[mid], mid) for mid, _n, _a, _b in KNOWN_VIDEO if mid in have]
    rest = sorted((name, mid) for mid, name in have.items() if mid not in {m for _l, m in first})
    return first + rest


def model_info(model: str) -> dict[str, dict[str, Any]]:
    """{param name: {type, default, enum}} for a model, from the tool (cached). {} when it can't be read.
    Runs the tool: call it off the window's thread."""
    if via() == "mcp":
        return M.model_info(model)
    known = _cache.setdefault("info", {})
    if model not in known:
        try:
            code, out, _err = _run(["model", "get", model, "--json"], timeout=40)
        except HiggsfieldError:
            return {}
        data = _json(out) if code == 0 else None
        if not isinstance(data, dict) or not isinstance(data.get("params"), list):
            return {}
        known[model] = {str(prm.get("name")): prm for prm in data["params"] if isinstance(prm, dict)}
    return known[model]


def seconds_range(model: str) -> tuple[int, int]:
    """Shortest and longest clip a model makes: from Higgsfield's own description when it is known, else the table."""
    d = (M.cached_info(model) if via() == "mcp" else {}).get("duration") or {}
    opts = _whole(d.get("enum"))
    if opts:
        return opts[0], opts[-1]
    if d.get("min") is not None and d.get("max") is not None:
        return int(d["min"]), int(d["max"])
    for mid, _name, lo, hi in KNOWN_VIDEO:
        if mid == model:
            return lo, hi
    return 4, 10


def _whole(values: Any) -> list[int]:
    out = []
    for v in values or []:
        try:
            out.append(int(float(v)))
        except (TypeError, ValueError):
            pass
    return sorted(set(out))


def voices() -> list[tuple[str, str]]:
    if via() == "mcp":
        return M.voices()
    if "voices" not in _cache:
        code, out, err = _run(["voices", "list", "--json"], timeout=60)
        if code != 0:
            raise HiggsfieldError(_fail(err, out))
        got = []
        for v in _items(_json(out)):
            vid = str(v.get("id") or v.get("voice_id") or "")
            kind = str(v.get("voice_type") or v.get("type") or "preset").lower()
            if vid:
                extra = ", ".join(str(v[k]) for k in ("gender", "accent", "language") if v.get(k))
                label = str(v.get("name") or vid) + (f" ({extra})" if extra else "") + (" · your voice" if kind == "element" else "")
                got.append((label, f"{kind}:{vid}" if kind == "element" else vid))
        _cache["voices"] = got
    return _cache["voices"]


def cached_voices() -> list[tuple[str, str]]:
    if via() == "mcp":
        return M.cached_voices()
    return list(_cache.get("voices") or [])


# ---------------------------------------------------------------- generating
def _find_url(data: Any, want: tuple[str, ...]) -> str:
    """The finished file's address, wherever this CLI version puts it."""
    hits: list[tuple[int, str]] = []

    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, str(k).lower())
        elif isinstance(node, list):
            for v in node:
                walk(v, key)
        elif isinstance(node, str) and node.startswith(("http://", "https://")):
            path = node.split("?", 1)[0].lower()
            score = (4 if key in ("result_url", "url", "video_url", "audio_url", "output_url") else 0) \
                + (3 if path.endswith(want) else 0) + (1 if "result" in key or "output" in key else 0) \
                - (5 if any(w in key for w in ("thumb", "preview", "poster", "cover", "input", "source")) else 0)
            hits.append((score, node))

    walk(data)
    hits.sort(key=lambda h: -h[0])
    return hits[0][1] if hits and hits[0][0] > 0 else ""


def _find_id(data: Any, keys: tuple[str, ...]) -> str:
    if isinstance(data, dict):
        for k in keys:
            if data.get(k):
                return str(data[k])
        for v in data.values():
            got = _find_id(v, keys)
            if got:
                return got
    elif isinstance(data, list):
        for v in data:
            got = _find_id(v, keys)
            if got:
                return got
    return ""


def _args(verb: str, model: str, prompt: str, flags: dict[str, Any]) -> list[str]:
    """generate <verb> <model> --prompt ... --name value (the tool accepts aspect_ratio and aspect-ratio alike)."""
    args = ["generate", verb, model, "--prompt", prompt]
    for key, val in flags.items():
        if val is None or val == "" or val == []:
            continue
        for one in (val if isinstance(val, list) else [val]):
            args += [f"--{key}", str(one).lower() if isinstance(one, bool) else str(one)]
    return args


_UNKNOWN = re.compile(r"Unknown params?:\s*([\w\-, ]+)", re.I)
_INVALID = re.compile(r"([\w\-]+)=\S*\s*\(allowed:\s*([^)]+)\)", re.I)
_AT_LEAST = re.compile(r"([\w\-]+): Input should be greater than or equal to (\d+)", re.I)
_AT_MOST = re.compile(r"([\w\-]+): Input should be less than or equal to (\d+)", re.I)


def _repair(flags: dict[str, Any], text: str) -> dict[str, Any] | None:
    """The tool checks a request before it creates (or charges) anything and says exactly what is wrong. Fix the
    request the way it asks: drop options this model doesn't have, move values into the allowed set or range.
    Returns the repaired flags, or None when the complaint isn't one of those."""
    fixed, changed = dict(flags), False
    m = _UNKNOWN.search(text)
    if m:
        for name in re.split(r"[,\s]+", m.group(1).strip()):
            for key in (name, name.replace("_", "-"), name.replace("-", "_")):
                if key in fixed:
                    del fixed[key]
                    changed = True
    for m in _INVALID.finditer(text):
        key = next((k for k in (m.group(1), m.group(1).replace("-", "_")) if k in fixed), None)
        allowed = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if key and allowed:
            fixed[key] = allowed[0] if key != "resolution" else _nearest_resolution(str(fixed[key]), allowed)
            changed = True
    for rx, pick in ((_AT_LEAST, max), (_AT_MOST, min)):
        for m in rx.finditer(text):
            key = m.group(1).replace("-", "_")
            if key in fixed:
                try:
                    fixed[key] = pick(int(float(fixed[key])), int(m.group(2)))
                    changed = True
                except (TypeError, ValueError):
                    pass
    return fixed if changed and fixed != flags else None


def _nearest_resolution(want: str, allowed: list[str]) -> str:
    def lines(r: str) -> int:
        r = r.lower()
        return {"4k": 2160, "2k": 1440}.get(r) or int(re.sub(r"\D", "", r) or 720)

    return min(allowed, key=lambda r: abs(lines(r) - lines(want)))


def _ask(verb: str, model: str, prompt: str, flags: dict[str, Any], tail: list[str], timeout: float,
         log: Log | None) -> tuple[int, str, str, dict[str, Any]]:
    """Run generate <verb>, repairing the request from the tool's own validation errors (up to 4 times)."""
    code, out, err = 1, "", ""
    for _try in range(5):
        args = _args(verb, model, prompt, flags) + tail
        if log:
            log("higgsfield " + " ".join(a if len(a) < 60 else a[:57] + "..." for a in args))
        code, out, err = _run(args, timeout=timeout, log=log)
        if code == 0:
            break
        fixed = _repair(flags, err + "\n" + out)
        if fixed is None:
            break
        if log:
            dropped = sorted(set(flags) - set(fixed))
            log("adjusted the request to what this model accepts"
                + (f" (left out: {', '.join(dropped)})" if dropped else "") + " and asked again")
        flags = fixed
    return code, out, err, flags


def create(model: str, prompt: str, flags: dict[str, Any], log: Log, want: tuple[str, ...] = (".mp4", ".mov", ".webm"),
           extra: str = "", timeout: float = 1500.0) -> dict[str, Any]:
    """Start one generation and wait for it. flags: {"aspect_ratio": "9:16", "image-references": [path, ...]}."""
    tail = (shlex.split(extra, posix=False) if extra.strip() else []) + \
        ["--wait", "--wait-timeout", f"{int(timeout // 60)}m", "--json"]
    code, out, err, flags = _ask("create", model, prompt, flags, tail, timeout + 60, log)
    data = _json(out)
    if code != 0:
        raise HiggsfieldError(_fail(err, out))
    url = _find_url(data, want) or next(iter(_URL.findall(out)), "")
    state = str(data.get("status") or "").lower() if isinstance(data, dict) else ""
    if not url:
        raise HiggsfieldError("Higgsfield finished without giving a file"
                              + (f" (status: {state})" if state else "") + ": " + (err or out).strip()[-300:])
    return {"url": url, "job": _find_id(data, ("job_id", "id")), "status": state, "flags": flags}


def cost(model: str, prompt: str, flags: dict[str, Any]) -> float | None:
    """Credits one generation would use (asks the tool; creates nothing). None when it won't say."""
    if via() == "mcp":
        return M.cost(model, prompt, flags, audio=model in (SPEECH_MODEL, "seed_audio"))
    plain = {k: v for k, v in flags.items() if k not in MEDIA_FLAGS and k != "mode"}   # media would be uploaded just to price it
    try:
        code, out, _err, _f = _ask("cost", model, prompt, plain, ["--json"], 60, None)
    except HiggsfieldError:
        return None
    data = _json(out) if code == 0 else None
    if isinstance(data, dict) and isinstance(data.get("credits"), (int, float)):
        return float(data["credits"])
    m = re.search(r"(\d+(?:\.\d+)?)\s*credit", out, re.I) if code == 0 else None
    return float(m.group(1)) if m else None


def download(url: str, out: Path, log: Log) -> Path:
    import httpx

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                check_cancel()
                f.write(chunk)
    os.replace(tmp, out)
    log(f"saved {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def video_flags(model: str, seconds: float, aspect: str = "9:16", resolution: str = "720p", start_image: str = "",
                references: list[str] | None = None, sound: bool = False,
                info: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """The options for one shot, limited to what this model has (info = model_info(model); None = unknown, send the
    usual ones and let the tool's validation trim them)."""
    lo, hi = seconds_range(model)
    has = (lambda name: name in info) if info else (lambda name: name in ("aspect_ratio", "duration", "resolution",
                                                                           "start_image", "image_references"))
    allowed = (lambda name: [str(v) for v in (info or {}).get(name, {}).get("enum") or []])
    flags: dict[str, Any] = {}
    if has("aspect_ratio") and (not allowed("aspect_ratio") or aspect in allowed("aspect_ratio")):
        flags["aspect_ratio"] = aspect
    if has("duration"):
        need = int(round(seconds + 0.49))
        fixed = _whole(((info or {}).get("duration") or {}).get("enum"))     # some models make only 5s or 10s clips
        flags["duration"] = next((o for o in fixed if o >= need), fixed[-1]) if fixed else int(max(lo, min(hi, need)))
    if has("resolution"):
        flags["resolution"] = _nearest_resolution(resolution, allowed("resolution")) if allowed("resolution") else resolution
    if not sound:                                              # the narrator is the soundtrack: no generated speech
        if has("generate_audio") and info:
            flags["generate_audio"] = False
        elif has("sound") and "off" in allowed("sound"):
            flags["sound"] = "off"
    refs = [r for r in references or [] if r]
    omni = "omni_reference" in allowed("mode")
    if start_image and has("start_image"):
        flags["start-image"] = start_image
        if not omni:
            refs = []                                          # most models take a first frame OR references, not both
    elif start_image:
        refs = [start_image] + refs
    if refs and has("image_references"):
        flags["image-references"] = refs                       # local paths: the tool uploads them itself
    if omni and (flags.get("start-image") or flags.get("image-references")):
        flags["mode"] = "omni_reference"                       # Seedance takes media only in this mode
    return flags


def video(model: str, prompt: str, seconds: float, out: Path, log: Log, aspect: str = "9:16", resolution: str = "720p",
          start_image: str = "", references: list[str] | None = None, extra: str = "", sound: bool = False,
          use_unlim: bool = True) -> dict[str, Any]:
    info = model_info(model)
    flags = video_flags(model, seconds, aspect, resolution, start_image, references, sound, info)
    given = [r for r in ([start_image] if start_image else []) + list(references or []) if r]
    used = ([flags["start-image"]] if flags.get("start-image") else []) + list(flags.get("image-references") or [])
    if len(used) < len(given):
        log(f"{model} can't take {'any' if not used else 'all'} of this shot's reference images: "
            f"{len(given) - len(used)} left out")
    if via() == "mcp":
        res = M.video(model, prompt, flags, out, log, use_unlim)
        return {**res, "seconds": flags.get("duration")}
    if "--mode" in extra:
        flags.pop("mode", None)
    res = create(model, prompt, flags, log, extra=extra)
    download(res["url"], out, log)
    return {**res, "model": model, "seconds": res["flags"].get("duration", flags.get("duration"))}


def speech(text: str, out: Path, log: Log, voice: str, engine: str = "elevenlabs", use_unlim: bool = True) -> dict[str, Any]:
    if not voice:
        raise HiggsfieldError("Pick a Higgsfield voice first (Narrator section)")
    if via() == "mcp":
        return M.speech(text, out, log, voice, engine, use_unlim)
    kind, _, vid = voice.rpartition(":")
    flags = {"voice_type": kind or "preset", "voice_id": vid}
    model = "seed_audio" if engine == "seed_audio" else SPEECH_MODEL
    if model == SPEECH_MODEL:
        flags["variant"] = engine or "elevenlabs"
    res = create(model, text, flags, log, want=(".wav", ".mp3", ".ogg", ".m4a"), timeout=600.0)
    ext = Path(res["url"].split("?", 1)[0]).suffix.lower()
    raw = out.with_suffix(ext if ext in (".wav", ".mp3", ".ogg", ".m4a") else ".mp3")
    download(res["url"], raw, log)
    return {**res, "path": str(raw)}
