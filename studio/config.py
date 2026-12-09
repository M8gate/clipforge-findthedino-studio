"""Paths, .env handling and binary lookup (carried over from ClipForge)."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

from dotenv import load_dotenv

APP_NAME = "ClipForge Studio"
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CLIPFORGE_STUDIO_DATA") or (ROOT / "data"))
ENV_FILE = ROOT / ".env"
ASSETS = Path(__file__).resolve().parent / "assets"

load_dotenv(ENV_FILE)
for _d in ("projects", "cache", "fonts", "sfx", "music", "styles", "training", "exports", "luts"):
    (DATA / _d).mkdir(parents=True, exist_ok=True)

_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # keep ffmpeg from flashing console windows


def _format_env_value(value: str) -> str:
    if any(ch in value for ch in (' ', '\t', '#', '"', "'", '=')):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def set_env_value(name: str, value: str) -> None:
    """Write (or clear, with an empty value) one variable in the app's .env file atomically."""
    if not _ENV_NAME.match(name or ""):
        raise ValueError("Variable names use A-Z, 0-9 and _ only")
    value = (value or "").strip().replace("\r", "").replace("\n", "")
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    out, found = [], False
    formatted = _format_env_value(value) if value else ""
    for line in lines:
        stripped = line.strip()
        lhs = stripped[7:].strip() if stripped.startswith("export ") else stripped
        key = lhs.split("=", 1)[0].strip() if "=" in lhs else ""
        if key == name:
            if not found and value:
                out.append(f"{name}={formatted}")
            found = True
        else:
            out.append(line)
    if not found and value:
        out.append(f"{name}={formatted}")
    tmp = ENV_FILE.with_suffix(".env.tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    os.replace(tmp, ENV_FILE)
    if value:
        os.environ[name] = value
    else:
        os.environ.pop(name, None)


def env_is_set(name: str | None) -> bool:
    return bool(name) and bool(os.environ.get(name))


_BIN_CACHE: dict[str, str | None] = {}


def find_binary(name: str) -> str | None:
    """Find ffmpeg/ffprobe/deno on PATH, or where winget puts them before the shell is restarted."""
    if name in _BIN_CACHE:
        return _BIN_CACHE[name]
    override = os.environ.get(f"{name.upper()}_PATH")
    found: str | None = override if override and Path(override).exists() else shutil.which(name)
    if not found:
        local = os.environ.get("LOCALAPPDATA", "")
        for pattern in (
            os.path.join(local, "Microsoft", "WinGet", "Links", f"{name}.exe"),
            os.path.join(local, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin", f"{name}.exe"),
            os.path.join(local, "Microsoft", "WinGet", "Packages", "DenoLand.Deno*", f"{name}.exe"),
        ):
            hits = sorted(glob.glob(pattern))
            if hits:
                found = hits[-1]
                break
    _BIN_CACHE[name] = found
    return found


def ffmpeg() -> str:
    f = find_binary("ffmpeg")
    if not f:
        raise RuntimeError("ffmpeg was not found. Install it (winget install Gyan.FFmpeg) and restart.")
    return f


def ffprobe() -> str:
    f = find_binary("ffprobe")
    if not f:
        raise RuntimeError("ffprobe was not found. Install ffmpeg (winget install Gyan.FFmpeg) and restart.")
    return f


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """subprocess.run with text capture and no console window."""
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    kw.setdefault("encoding", "utf-8")
    kw.setdefault("errors", "replace")
    return subprocess.run(cmd, creationflags=NO_WINDOW, **kw)
