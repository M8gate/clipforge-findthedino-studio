"""Publishing straight to Facebook Page Reels via Meta's official Graph API (3-phase resumable upload).

Official Meta Graph API flow:
  1. POST https://graph.facebook.com/{ver}/{page_id}/video_reels  (upload_phase=start)
  2. POST https://rupload.facebook.com/video-upload/{ver}/{video_id}
       Headers: Authorization: OAuth {page_token}, offset: 0, file_size: {bytes}, Content-Type: application/octet-stream
  3. POST https://graph.facebook.com/{ver}/{page_id}/video_reels  (upload_phase=finish, video_state=PUBLISHED|DRAFT)

Connection supports BOTH:
  - Pasting a Facebook Page Access Token directly (with `pages_manage_posts`), OR
  - Pasting a User Access Token (with `pages_show_list` + `pages_manage_posts`), which auto-discovers
    your Facebook Pages and extracts each Page's Access Token (and upgrades to a never-expiring Page
    token automatically if optional Meta App ID + App Secret are supplied).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import requests

from .. import store
from ..config import DATA

API_VERSION = os.environ.get("META_GRAPH_VERSION", "v22.0").strip() or "v22.0"
GRAPH_BASE = f"https://graph.facebook.com/{API_VERSION}"
FB_DIR = DATA / "facebook"
CONFIG_FILE = FB_DIR / "config.json"
STATES = ("PUBLISHED", "DRAFT")
EXPLORER_URL = "https://developers.facebook.com/tools/explorer/"
CHUNK_BYTES = 256 * 1024  # 256 KB streaming chunks for smooth progress & fast cancel


class FacebookError(Exception):
    pass


class UploadCancelled(Exception):
    pass


def _load() -> dict[str, Any]:
    if not CONFIG_FILE.exists():
        return {}
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data: dict[str, Any]) -> None:
    FB_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def status() -> dict[str, Any]:
    cfg = _load()
    connected = bool(cfg.get("page_id") and cfg.get("page_token"))
    pages = [
        {"id": str(p.get("id", "")), "name": str(p.get("name", "")), "category": str(p.get("category", ""))}
        for p in (cfg.get("pages") or [])
        if p.get("id") and p.get("access_token")
    ]
    return {
        "connected": connected,
        "page_id": str(cfg.get("page_id") or ""),
        "page_name": str(cfg.get("page_name") or ""),
        "pages": pages,
        "never_expiring": bool(cfg.get("never_expiring")),
        "config_path": str(CONFIG_FILE),
    }


def disconnect() -> None:
    CONFIG_FILE.unlink(missing_ok=True)


def select_page(page_id: str) -> dict[str, Any]:
    cfg = _load()
    for p in cfg.get("pages") or []:
        if str(p.get("id")) == str(page_id) and p.get("access_token"):
            cfg["page_id"] = str(p["id"])
            cfg["page_name"] = str(p.get("name") or p["id"])
            cfg["page_token"] = str(p["access_token"])
            _save(cfg)
            return status()
    raise FacebookError("That Facebook Page isn't in your saved connection. Reconnect to refresh your Page list.")


def _parse_graph_error(resp: requests.Response) -> tuple[int, str]:
    try:
        body = resp.json()
    except ValueError:
        return resp.status_code, (resp.text or f"HTTP {resp.status_code}")[:360]
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        code = int(err.get("code") or resp.status_code)
        msg = str(err.get("error_user_msg") or err.get("message") or f"HTTP {resp.status_code}")
        return code, msg
    if isinstance(body, dict) and body.get("debug_info"):
        dbg = body["debug_info"]
        return resp.status_code, str(dbg.get("message") or dbg)[:360]
    return resp.status_code, str(body)[:360]


_RESTRICT_WORDS = ("restricted", "blocked", "deactivated", "disabled", "enforcement", "suspended", "spam", "violat")


def _friendly(code: int, msg: str) -> str:
    low = msg.lower()
    # A restriction on the app, the account or the Page is not a token or permission problem: show Meta's own words.
    if code == 368 or any(w in low for w in _RESTRICT_WORDS):
        return (
            f"Facebook has restricted this app, account or Page. Facebook said: {msg[:300]}\n"
            "A new token won't fix this: check the alerts in your Meta developer dashboard and facebook.com/accountquality."
        )
    if code == 190 or "expired" in low or "invalid oauth" in low or "notauthorized" in low:
        return (
            "Your Facebook access token has expired or is invalid. "
            "Click Connect Facebook Page and paste a fresh token (tip: add your Meta App ID & Secret for a never-expiring Page token)."
        )
    if code in (10, 200) or "pages_manage_posts" in low or "permission" in low:
        return (
            "Facebook refused posting permission. Make sure your token includes the "
            "'pages_manage_posts' and 'pages_read_engagement' permissions for your Facebook Page.\n"
            f"Facebook said: {msg[:260]}"
        )
    if code in (4, 17, 32, 613) or "rate limit" in low:
        return "Facebook API rate limit reached for this Page right now. Wait a few minutes and try again."
    if "aspect" in low or "duration" in low or ("video" in low and "format" in low):
        return f"Facebook Reels rejected the video specs (must be 9:16 vertical MP4, 3–90s): {msg[:260]}"
    return msg[:400]


def connect_with_token(token: str, app_id: str = "", app_secret: str = "", page_id_hint: str = "", timeout: float = 25.0) -> dict[str, Any]:
    """Validate a User or Page Access Token, discover managed Facebook Pages, and save locally."""
    tok = (token or "").strip()
    if not tok:
        raise FacebookError("Paste a Facebook Page Access Token (or User Access Token) first.")
    app_id = (app_id or "").strip()
    app_secret = (app_secret or "").strip()
    page_id_hint = (page_id_hint or "").strip()

    never_expiring = False
    work_tok = tok

    # Optional: exchange short-lived User Token for a 60-day long-lived User Token
    # (which makes the Page Access Tokens returned by /me/accounts never-expiring!)
    if app_id and app_secret:
        try:
            r_ex = requests.get(
                f"{GRAPH_BASE}/oauth/access_token",
                params={
                    "grant_type": "fb_exchange_token",
                    "client_id": app_id,
                    "client_secret": app_secret,
                    "fb_exchange_token": tok,
                },
                timeout=timeout,
            )
            if r_ex.ok:
                ex_tok = (r_ex.json() or {}).get("access_token")
                if ex_tok:
                    work_tok = str(ex_tok)
                    never_expiring = True
        except requests.RequestException:
            pass  # Fall through cleanly with the supplied token

    pages: list[dict[str, Any]] = []
    acc_err = ""
    # 1. Try /me/accounts (succeeds when the user pasted a User Access Token with pages_show_list)
    try:
        r_acc = requests.get(
            f"{GRAPH_BASE}/me/accounts",
            params={"fields": "id,name,access_token", "limit": 50, "access_token": work_tok},
            timeout=timeout,
        )
        if r_acc.ok:
            for item in (r_acc.json() or {}).get("data") or []:
                if item.get("id") and item.get("access_token"):
                    pages.append({
                        "id": str(item["id"]),
                        "name": str(item.get("name") or item["id"]),
                        "category": str(item.get("category") or ""),
                        "access_token": str(item["access_token"]),
                    })
        else:
            _, acc_err = _parse_graph_error(r_acc)
    except requests.RequestException as e:
        raise FacebookError(f"Couldn't reach Facebook Graph API: {e}") from e

    # 1b. Also check Business Portfolio owned/client Pages (for Business-managed Pages when business_management is granted)
    if not pages:
        try:
            r_biz = requests.get(
                f"{GRAPH_BASE}/me/businesses",
                params={"fields": "id,name,owned_pages{id,name,access_token},client_pages{id,name,access_token}", "access_token": work_tok},
                timeout=timeout,
            )
            if r_biz.ok:
                seen_ids: set[str] = set()
                for biz in (r_biz.json() or {}).get("data") or []:
                    for edge in ("owned_pages", "client_pages"):
                        for item in ((biz.get(edge) or {}).get("data") or []):
                            pid = str(item.get("id") or "")
                            ptok = str(item.get("access_token") or "")
                            if pid and ptok and pid not in seen_ids:
                                seen_ids.add(pid)
                                pages.append({"id": pid, "name": str(item.get("name") or pid), "category": "", "access_token": ptok})
        except requests.RequestException:
            pass

    # 2. If user provided an explicit Page ID, resolve its Page token or verify direct access
    if not pages and page_id_hint:
        try:
            r_pg = requests.get(
                f"{GRAPH_BASE}/{page_id_hint}",
                params={"fields": "id,name,access_token", "access_token": work_tok},
                timeout=timeout,
            )
            if not r_pg.ok:
                r_pg = requests.get(
                    f"{GRAPH_BASE}/{page_id_hint}",
                    params={"fields": "id,name", "access_token": work_tok},
                    timeout=timeout,
                )
            if r_pg.ok:
                pg = r_pg.json() or {}
                if pg.get("id"):
                    pages.append({
                        "id": str(pg["id"]),
                        "name": str(pg.get("name") or pg["id"]),
                        "category": "",
                        "access_token": str(pg.get("access_token") or work_tok),
                    })
        except requests.RequestException as e:
            raise FacebookError(f"Couldn't reach Facebook Graph API: {e}") from e

    # 3. Check if this is a direct Page Access Token by probing Page-only edges (`video_reels` or `fan_count`)
    page_probe_err = ""
    if not pages:
        try:
            r_reels = requests.get(
                f"{GRAPH_BASE}/me/video_reels",
                params={"limit": "1", "access_token": work_tok},
                timeout=timeout,
            )
            if r_reels.ok:
                r_me_pg = requests.get(
                    f"{GRAPH_BASE}/me",
                    params={"fields": "id,name", "access_token": work_tok},
                    timeout=timeout,
                )
                pg = (r_me_pg.json() or {}) if r_me_pg.ok else {}
                if pg.get("id"):
                    pages.append({
                        "id": str(pg["id"]),
                        "name": str(pg.get("name") or pg["id"]),
                        "category": "",
                        "access_token": work_tok,
                    })
            else:
                _, page_probe_err = _parse_graph_error(r_reels)
        except requests.RequestException as e:
            raise FacebookError(f"Couldn't reach Facebook Graph API: {e}") from e

    if not pages:
        try:
            r_page = requests.get(
                f"{GRAPH_BASE}/me",
                params={"fields": "id,name,fan_count", "access_token": work_tok},
                timeout=timeout,
            )
            if r_page.ok:
                pg = r_page.json() or {}
                if pg.get("id"):
                    pages.append({
                        "id": str(pg["id"]),
                        "name": str(pg.get("name") or pg["id"]),
                        "category": "",
                        "access_token": work_tok,
                    })
        except requests.RequestException:
            pass

    # 4. Still no Pages -> inspect /me?fields=id,name + /me/permissions to give an exact diagnostic
    if not pages:
        try:
            r_me = requests.get(
                f"{GRAPH_BASE}/me",
                params={"fields": "id,name", "access_token": work_tok},
                timeout=timeout,
            )
        except requests.RequestException as e:
            raise FacebookError(f"Couldn't reach Facebook Graph API: {e}") from e
        if not r_me.ok:
            code, msg = _parse_graph_error(r_me)
            raise FacebookError(_friendly(code, msg))
        me = r_me.json() or {}
        if not me.get("id"):
            raise FacebookError("Facebook didn't return a valid Page or account for that token.")

        granted: set[str] = set()
        try:
            r_perm = requests.get(
                f"{GRAPH_BASE}/me/permissions",
                params={"access_token": work_tok},
                timeout=timeout,
            )
            if r_perm.ok:
                for item in (r_perm.json() or {}).get("data") or []:
                    if item.get("status") == "granted" and item.get("permission"):
                        granted.add(str(item["permission"]))
        except requests.RequestException:
            pass
        missing = [p for p in ("pages_show_list", "pages_manage_posts", "pages_read_engagement") if p not in granted]
        who = me.get("name") or "your account"
        uid = me.get("id") or "?"
        if missing:
            raise FacebookError(
                f'Token is for User "{who}" (id {uid}), missing: {", ".join(missing)}. '
                "In Graph API Explorer add those permissions, click Generate Access Token, and check your Page in the popup."
            )
        perms_txt = ", ".join(sorted(granted)) if granted else "none"
        detail = f" [accounts: {acc_err or 'empty'} | perms: {perms_txt}]"
        raise FacebookError(
            f'Token is for personal User "{who}" (id {uid}) and returned 0 Pages.{detail}\n'
            "Fix: (1) Make sure you have created a Facebook Page (facebook.com/pages/create), "
            "(2) In Graph API Explorer click 'Generate Access Token' -> 'Edit previous settings' and check your Page, "
            "or paste your Page ID in the optional Page ID field."
        )

    first = pages[0]
    _save({
        "page_id": first["id"],
        "page_name": first["name"],
        "page_token": first["access_token"],
        "pages": pages,
        "app_id": app_id,
        "never_expiring": never_expiring,
        "connected_at": store.now(),
    })
    return status()


def seconds_until_next(gap_s: float) -> float:
    """How long to wait so Reels on this Page go out at least `gap_s` apart (0 = post now).

    Counted from the last Reel this app posted, across batches and restarts. A burst of Reels seconds apart from a
    new app is what Meta's checks read as automated spam."""
    if gap_s <= 0:
        return 0.0
    try:
        last = float(_load().get("last_upload_at") or 0)
    except (TypeError, ValueError):
        last = 0.0
    return max(0.0, min(float(gap_s), last + float(gap_s) - time.time()))


def check(timeout: float = 15.0) -> dict[str, Any]:
    """Verify the saved Facebook Page connection without opening a browser."""
    cfg = _load()
    page_id = str(cfg.get("page_id") or "")
    page_token = str(cfg.get("page_token") or "")
    if not page_id or not page_token:
        raise FacebookError("Facebook Reels isn't connected yet: click Connect Facebook Page first.")
    try:
        r = requests.get(
            f"{GRAPH_BASE}/{page_id}",
            params={"fields": "id,name", "access_token": page_token},
            timeout=timeout,
        )
    except requests.RequestException as e:
        raise FacebookError(f"Couldn't reach Facebook: {e}") from e
    if not r.ok:
        code, msg = _parse_graph_error(r)
        raise FacebookError(_friendly(code, msg))
    data = r.json() or {}
    if data.get("name") and data["name"] != cfg.get("page_name"):
        cfg["page_name"] = str(data["name"])
        _save(cfg)
    return status()


def format_caption(title: str, description: str, tags: list[str] | None = None, add_reels_tag: bool = True) -> str:
    """Build a crisp Facebook Reels caption combining title, description, and clean #hashtags (<= 2200 chars)."""
    parts: list[str] = []
    t = (title or "").strip()
    d = (description or "").strip()
    if t and (not d or t.lower() not in d.lower()):
        parts.append(t)
    if d:
        parts.append(d)
    body = "\n\n".join(parts).strip()

    existing_low = body.lower()
    hash_list: list[str] = []
    for raw in tags or []:
        clean = "".join(ch for ch in str(raw).strip().lstrip("#") if ch.isalnum() or ch == "_")
        if clean and f"#{clean.lower()}" not in existing_low and f"#{clean.lower()}" not in {h.lower() for h in hash_list}:
            hash_list.append(f"#{clean}")
        if len(hash_list) >= 10:
            break
    if add_reels_tag and "#reels" not in existing_low and "#reels" not in {h.lower() for h in hash_list}:
        hash_list.append("#Reels")
    if hash_list:
        body = (body + "\n\n" + " ".join(hash_list)).strip()
    return body[:2200]


class _ProgressFile:
    """File-like binary reader with `__len__` so `requests` sends `Content-Length` (NOT chunked Transfer-Encoding)
    while still streaming in chunks with live progress callbacks and instant cancellation."""

    def __init__(self, path: Path, total: int, progress: Callable[[float], None], cancel: threading.Event | None) -> None:
        self._fp = path.open("rb")
        self._total = int(total)
        self._sent = 0
        self._progress = progress
        self._cancel = cancel

    def __len__(self) -> int:
        return self._total

    def read(self, size: int = -1) -> bytes:
        if self._cancel is not None and self._cancel.is_set():
            raise UploadCancelled("Facebook Reels upload stopped")
        chunk = self._fp.read(CHUNK_BYTES if size is None or size < 0 else min(size, CHUNK_BYTES))
        if chunk:
            self._sent += len(chunk)
            # Reserve 0.08 for start phase and 0.12 for finish phase -> stream covers 0.08 .. 0.88
            self._progress(0.08 + 0.80 * (self._sent / max(1, self._total)))
        return chunk

    def close(self) -> None:
        try:
            self._fp.close()
        except OSError:
            pass

    def __enter__(self) -> "_ProgressFile":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def upload(
    path: Path,
    title: str,
    description: str,
    tags: list[str] | None = None,
    state: str = "PUBLISHED",
    add_reels_tag: bool = True,
    progress: Callable[[float], None] = lambda f: None,
    cancel: threading.Event | None = None,
    timeout: float = 300.0,
) -> str:
    """Upload one vertical MP4 as a Facebook Page Reel. Returns the Facebook Reel `video_id`."""
    p = Path(path)
    if not p.exists():
        raise FacebookError(f"Video file not found: {p}")
    cfg = _load()
    page_id = str(cfg.get("page_id") or "")
    page_token = str(cfg.get("page_token") or "")
    if not page_id or not page_token:
        raise FacebookError("Facebook Reels isn't connected yet: click Connect Facebook Page first.")

    video_state = state if state in STATES else "PUBLISHED"
    file_size = p.stat().st_size
    if file_size <= 0:
        raise FacebookError("Rendered MP4 file is empty.")

    caption = format_caption(title, description, tags, add_reels_tag=add_reels_tag)

    try:
        if cancel is not None and cancel.is_set():
            raise UploadCancelled("Facebook Reels upload stopped")

        # Phase 1: Initialize Reels upload session
        progress(0.03)
        r_start = requests.post(
            f"{GRAPH_BASE}/{page_id}/video_reels",
            data={"upload_phase": "start", "access_token": page_token},
            timeout=30.0,
        )
        if not r_start.ok:
            code, msg = _parse_graph_error(r_start)
            raise FacebookError(_friendly(code, msg))
        start_json = r_start.json() or {}
        video_id = str(start_json.get("video_id") or "")
        upload_url = str(start_json.get("upload_url") or f"https://rupload.facebook.com/video-upload/{API_VERSION}/{video_id}")
        if not video_id:
            raise FacebookError("Facebook didn't return a video_id when starting the Reels upload.")
        progress(0.08)

        # Phase 2: Stream local MP4 binary to rupload.facebook.com with exact Content-Length + file_size (no chunked encoding!)
        with _ProgressFile(p, file_size, progress, cancel) as body_stream:
            r_up = requests.post(
                upload_url,
                headers={
                    "Authorization": f"OAuth {page_token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Length": str(file_size),
                    "Content-Type": "application/octet-stream",
                },
                data=body_stream,
                timeout=timeout,
            )
        if not r_up.ok:
            code, msg = _parse_graph_error(r_up)
            raise FacebookError(_friendly(code, msg))
        up_json = r_up.json() if r_up.content else {}
        if isinstance(up_json, dict) and up_json.get("success") is False:
            raise FacebookError(f"Facebook binary upload did not succeed: {up_json}")

        if cancel is not None and cancel.is_set():
            raise UploadCancelled("Facebook Reels upload stopped")

        # Phase 3: Finish & publish (or save as Draft)
        progress(0.92)
        finish_data: dict[str, Any] = {
            "upload_phase": "finish",
            "video_id": video_id,
            "video_state": video_state,
            "description": caption,
            "access_token": page_token,
        }
        if (title or "").strip():
            finish_data["title"] = title.strip()[:120]
        r_fin = requests.post(
            f"{GRAPH_BASE}/{page_id}/video_reels",
            data=finish_data,
            timeout=60.0,
        )
        if not r_fin.ok:
            code, msg = _parse_graph_error(r_fin)
            raise FacebookError(_friendly(code, msg))
        fin_json = r_fin.json() if r_fin.content else {}
        if isinstance(fin_json, dict) and fin_json.get("success") is False:
            raise FacebookError(f"Facebook could not finish publishing the Reel: {fin_json}")
        done_cfg = _load()
        if done_cfg:
            done_cfg["last_upload_at"] = time.time()
            _save(done_cfg)
        progress(1.0)
        return video_id
    except (FacebookError, UploadCancelled):
        raise
    except requests.RequestException as e:
        raise FacebookError(f"Network error during Facebook Reels upload: {e}") from e


def url(video_id: str) -> str:
    return f"https://www.facebook.com/reel/{video_id}"
