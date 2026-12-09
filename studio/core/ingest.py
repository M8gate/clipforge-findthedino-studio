"""Getting footage into a project: download a link or take a local file, then proxy and transcribe it."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

from .. import store
from ..media import fetch, probe
from ..media import transcript as T
from .ops import Editor

Log = Callable[[str], None]


def _media_dir(ed: Editor, key: str) -> Path:
    d = ed.dir / "media" / key
    d.mkdir(parents=True, exist_ok=True)
    return d


def transcribe(ed: Editor, mid: str, log: Log, force_whisper: bool = False) -> dict[str, Any] | None:
    """Word-timed transcript for a media file: YouTube captions if they came with it, else Whisper."""
    m = ed.media(mid)
    if not m.get("has_audio"):
        log("no audio track: saving empty transcript for visual-only analysis")
        t = {"source": "none", "language": None, "duration": m.get("duration") or 0.0, "segments": []}
        ed.set_transcript(mid, t)
        return t
    s = store.load_settings()
    work = Path(m.get("dir") or _media_dir(ed, mid))
    if force_whisper:
        for f in work.glob("source*.json3"):
            f.unlink()
    try:
        t = T.build(work, Path(m["path"]), s["whisper_model"], None, log)   # Whisper detects the language itself
    except RuntimeError as e:
        if "empty" in str(e):
            log("no speech found in this video")
            t = {"source": "none", "language": None, "duration": m["duration"], "segments": []}
        else:
            raise
    ed.set_transcript(mid, t)
    return t


def make_proxy(ed: Editor, mid: str, log: Log) -> None:
    m = ed.media(mid)
    if m["kind"] != "video":
        return
    try:
        p = str(probe.make_proxy(m["path"], log))
        with ed.lock:
            m["proxy"] = p
            ed.dirty = True
        ed.notify("media")
    except Exception as e:  # noqa: BLE001 - the editor still works on the original file
        log(f"proxy skipped: {e}")


def import_file(ed: Editor, path: str, log: Log, transcript: bool = True, proxy: bool = True, **extra: Any) -> str:
    if not Path(path).exists():
        raise RuntimeError(f"{path} doesn't exist")
    kind = probe.kind_of(path)
    if not kind:
        raise RuntimeError(f"{Path(path).name}: not a video, audio or image file this app can open")
    mid = ed.add_media(path, **extra)
    if kind == "video":
        if proxy and store.load_settings().get("make_proxies", True):
            make_proxy(ed, mid, log)
        if transcript:
            transcribe(ed, mid, log)
    return mid


def import_url(ed: Editor, url: str, log: Log, transcript: bool = True, max_height: int = 1080, proxy: bool = True) -> str:
    """Download a video link (YouTube, Twitch, TikTok, anything yt-dlp reads) into the project."""
    log(f"reading {url}")
    info = fetch.video_info(url)
    key = store.new_id("dl")
    work = _media_dir(ed, key)
    log(f'downloading "{info.get("title")}"')
    try:
        src = fetch.download(url, work, store.load_settings().get("sub_lang") or "en", log, max_height=max_height)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    mid = ed.add_media(str(src), name=info.get("title") or src.stem, url=info.get("url") or url, dir=str(work),
                       info={k: info.get(k) for k in ("title", "channel", "channel_id", "duration", "upload_date",
                                                      "description", "view_count", "like_count", "extractor")})
    source = ed.project.setdefault("source", {})
    if not source.get("url"):
        source.update(url=info.get("url") or url, title=info.get("title") or "", channel=info.get("channel") or "",
                      credit=f'Clip from "{info.get("title") or ""}" by {info.get("channel") or "the creator"}: '
                             f'{info.get("url") or url}')
    ed.save()
    if proxy and store.load_settings().get("make_proxies", True):
        make_proxy(ed, mid, log)
    if transcript:
        transcribe(ed, mid, log)
    return mid


def is_url(text: str) -> bool:
    return text.strip().lower().startswith(("http://", "https://"))
