"""Video access through yt-dlp: list a creator's videos, read metadata, download a video.

Sites in Settings > Downloads > "Sign in for" (Reddit by default) are fetched with your own sign-in,
read by yt-dlp from your browser or a cookies.txt file at download time. Every other site is fetched signed out."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable

from ..config import find_binary

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}


BROWSERS = ("firefox", "chrome", "edge", "brave", "opera", "vivaldi", "chromium", "safari")


def _site(url: str | None) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return (m.group(1).lower().removeprefix("www.").removeprefix("old.") if m else "")


def _signed_in_for(url: str | None) -> dict[str, Any]:
    """yt-dlp options that use your sign-in, only for the sites you listed."""
    from .. import store

    d = store.load_settings()["downloads"]
    host = _site(url)
    sites = [s.strip().lower().removeprefix("www.") for s in d.get("cookie_sites") or [] if s.strip()]
    if not host or not any(host == s or host.endswith("." + s) or (s == "reddit.com" and host == "redd.it")
                           or host.endswith(".redd.it") and s == "reddit.com" for s in sites):
        return {}
    if d.get("cookies_file") and Path(d["cookies_file"]).is_file():
        return {"cookiefile": d["cookies_file"]}
    if d.get("cookies_browser") in BROWSERS:
        return {"cookiesfrombrowser": (d["cookies_browser"],)}
    return {}


def friendly_error(e: Exception, url: str | None) -> RuntimeError | None:
    """Plain steps for the download problems people hit, or None to show the original error."""
    msg, host = str(e), _site(url) or "This site"
    using = _signed_in_for(url)
    if "unable to access the reddit api" in msg.lower():
        return RuntimeError("Reddit is blocking its API for your internet connection, even when you're signed in "
                            "(it does this for many home, VPN and data-center connections). If you're on a VPN, turn it "
                            "off and try again, or save the video in your browser and add it as a local file.")
    if "authentication is required" in msg.lower() or "--cookies" in msg or "login required" in msg.lower():
        if using:
            return RuntimeError(f"{host} still says you need to be signed in. Sign in to {host} in the browser chosen "
                                "on Settings > Downloads (or export a fresh cookies.txt), then try again.")
        return RuntimeError(f"{host} only lets signed-in accounts download its videos. On Settings > "
                            f"Downloads, choose the browser you're signed in to {host} with (Firefox works best on "
                            "Windows) or a cookies.txt file, then try again.")
    if "cookie" in msg.lower() and ("dpapi" in msg.lower() or "could not copy" in msg.lower()
                                    or "decrypt" in msg.lower() or "could not find" in msg.lower()):
        return RuntimeError("Couldn't read your sign-in from that browser. Chrome and Edge lock and encrypt their "
                            "cookies on Windows: close the browser completely and try again, or use Firefox, or "
                            "export a cookies.txt file (Settings > Downloads explains how). Details: "
                            + msg[-300:])
    return None


def _ydl(opts: dict[str, Any], url: str | None = None):
    import yt_dlp

    base: dict[str, Any] = {"quiet": True, "no_warnings": True, "noprogress": True, **_signed_in_for(url)}
    ffmpeg = find_binary("ffmpeg")
    if ffmpeg:
        base["ffmpeg_location"] = str(Path(ffmpeg).parent)
    deno = find_binary("deno")  # yt-dlp needs a JS runtime for full YouTube support
    if deno:
        base["js_runtimes"] = {"deno": {"path": deno}}
    base.update(opts)
    return yt_dlp.YoutubeDL(base)


def channel_videos_url(url: str) -> str:
    url = url.strip().rstrip("/")
    is_channel = re.search(r"youtube\.com/(@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)$", url)
    return f"{url}/videos" if is_channel else url


def _thumb(entry: dict[str, Any]) -> str:
    thumbs = entry.get("thumbnails") or []
    if thumbs:
        return thumbs[-1].get("url", "")
    return f"https://i.ytimg.com/vi/{entry.get('id')}/hqdefault.jpg" if entry.get("id") else ""


def list_videos(url: str, limit: int = 30) -> list[dict[str, Any]]:
    target = channel_videos_url(url)
    tabs = [target] + ([target[:-len("/videos")] + t for t in ("/shorts", "/streams")] if target.endswith("/videos") else [])
    info: dict[str, Any] = {}
    for n, tab in enumerate(tabs):  # a Shorts-only or live-only channel has no Videos tab
        try:
            with _ydl({"extract_flat": "in_playlist", "playlistend": limit, "skip_download": True}, tab) as ydl:
                info = ydl.extract_info(tab, download=False)
            break
        except Exception as e:
            if "does not have a" not in str(e) or n == len(tabs) - 1:
                raise
    entries = info.get("entries") if info.get("_type") == "playlist" else [info]
    out = []
    for e in list(entries or [])[:limit]:
        if not e or not e.get("id"):
            continue
        out.append({
            "id": e["id"],
            "title": e.get("title") or e["id"],
            "url": e.get("webpage_url") or f"https://www.youtube.com/watch?v={e['id']}",
            "duration": e.get("duration"),
            "view_count": e.get("view_count"),
            "thumbnail": _thumb(e),
        })
    return out


def video_info(url: str) -> dict[str, Any]:
    try:
        with _ydl({"skip_download": True}, url) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:
        raise (friendly_error(e, url) or e) from e
    return {
        "id": info.get("id"),
        "url": info.get("webpage_url") or url,
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "channel_id": info.get("channel_id"),
        "duration": info.get("duration"),
        "upload_date": info.get("upload_date"),
        "description": (info.get("description") or "")[:5000],
        "thumbnail": info.get("thumbnail"),
        "language": info.get("language"),
        "view_count": info.get("view_count"), "like_count": info.get("like_count"),
        "comment_count": info.get("comment_count"), "followers": info.get("channel_follower_count"),
        "width": info.get("width"), "height": info.get("height"), "tags": (info.get("tags") or [])[:20],
        "extractor": info.get("extractor_key"),
    }


def download(url: str, out_dir: Path, sub_lang: str, log: Callable[[str], None],
             section: tuple[float, float] | None = None, max_height: int = 1080) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    last = {"pct": -10}

    def hook(d: dict[str, Any]) -> None:
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            pct = int(100 * d.get("downloaded_bytes", 0) / total) if total else 0
            if pct >= last["pct"] + 10:
                last["pct"] = pct
                log(f"downloading {pct}%")
        elif d.get("status") == "finished":
            last["pct"] = -10
            log("download finished, merging")

    opts = {
        "format": (f"bv*[height<={max_height}][vcodec^=avc][ext=mp4]+ba[ext=m4a]/bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
                   f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b"),
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / "source.%(ext)s"),
        "progress_hooks": [hook],
        "overwrites": True,
        # back off instead of hammering YouTube when it answers 429
        "retries": 10, "fragment_retries": 10, "extractor_retries": 3,
        "retry_sleep_functions": {k: _backoff for k in ("http", "fragment", "extractor")},
    }
    if section:  # only fetch the part we need (compilation entries from long videos)
        from yt_dlp.utils import download_range_func

        opts["download_ranges"] = download_range_func(None, [(max(0.0, section[0]), section[1])])
        opts["force_keyframes_at_cuts"] = True
    from yt_dlp.utils import DownloadError

    try:
        with _ydl(opts, url) as ydl:
            info = ydl.extract_info(url, download=True)
            if not section:
                fetch_captions(ydl, info, out_dir, sub_lang, log)
    except DownloadError as e:
        nice = friendly_error(e, url)
        if nice:
            raise nice from e
        if "429" in str(e):
            raise RuntimeError(
                "YouTube is rate-limiting this connection (HTTP 429 Too Many Requests). "
                "Wait 15-60 minutes, then try again. Fetching several videos back to back "
                "makes this more likely.") from e
        raise
    return find_source(out_dir)


def _backoff(n: int) -> float:
    return min(60.0, 5.0 * 2 ** n)


def _wait(seconds: float) -> None:
    from ..jobs import check_cancel, current_cancel

    ev = current_cancel()
    if ev is not None:
        ev.wait(seconds)
    else:
        time.sleep(seconds)
    check_cancel()


def _pick_tracks(info: dict[str, Any], lang: str) -> list[tuple[str, str]]:
    """Pick candidate json3 tracks (automatic word-timed captions first, then manual subtitles as fallback)."""
    tracks: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for tag, pool in (("auto", info.get("automatic_captions") or {}), ("sub", info.get("subtitles") or {})):
        keys = [lang] + sorted(k for k in pool if k.startswith(lang + "-") and k != f"{lang}-orig") + [f"{lang}-orig"]
        for k in keys:
            fmt = next((f for f in pool.get(k) or [] if f.get("ext") == "json3" and f.get("url")), None)
            if fmt and fmt["url"] not in seen_urls:
                seen_urls.add(fmt["url"])
                tracks.append((f"{k}.{tag}", fmt["url"]))
                break
    return tracks


def fetch_captions(ydl: Any, info: dict[str, Any], out_dir: Path, lang: str,
                   log: Callable[[str], None]) -> bool:
    """Best effort: download word-timed json3 captions; falls back to Whisper if unavailable."""
    tracks = _pick_tracks(info, lang)
    if not tracks:
        log(f"no '{lang}' captions on YouTube; Whisper will transcribe")
        return False
    saved = False
    for key, url in tracks:
        reason = ""
        for attempt in range(3):
            try:
                with ydl.urlopen(url) as resp:
                    data = resp.read()
                (out_dir / f"source.{key}.json3").write_bytes(data)
                log(f"captions downloaded ({key})")
                saved = True
                break
            except Exception as e:  # noqa: BLE001
                status = getattr(e, "status", None)
                reason = f"HTTP {status}" if status else type(e).__name__
                if status == 429 and attempt < 2:
                    wait = 20 * (attempt + 1)
                    log(f"YouTube rate-limited the captions (429); retrying in {wait}s")
                    _wait(wait)
                    continue
                break
        if saved:
            return True
    log(f"couldn't get YouTube captions ({reason}); Whisper will transcribe instead")
    return False


def find_source(out_dir: Path) -> Path:
    vids = [p for p in out_dir.glob("source.*") if p.suffix.lower() in VIDEO_EXTS]
    if not vids:
        raise RuntimeError("yt-dlp finished but no video file was written")
    return max(vids, key=lambda p: p.stat().st_size)


def list_shorts(url: str, limit: int = 30) -> list[dict[str, Any]]:
    """A channel's Shorts (most recent first), or the entries of a playlist/search URL."""
    target = url.strip().rstrip("/")
    if re.search(r"youtube\.com/(@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)$", target):
        target += "/shorts"
    with _ydl({"extract_flat": "in_playlist", "playlistend": limit, "skip_download": True}, target) as ydl:
        info = ydl.extract_info(target, download=False)
    entries = info.get("entries") if info.get("_type") == "playlist" else [info]
    out = []
    for e in list(entries or [])[:limit]:
        if e and e.get("id"):
            out.append({"id": e["id"], "title": e.get("title") or e["id"], "view_count": e.get("view_count"),
                        "url": e.get("url") if str(e.get("url", "")).startswith("http")
                        else f"https://www.youtube.com/shorts/{e['id']}", "duration": e.get("duration")})
    return out
