"""Publishing to YouTube (carried over from ClipForge): Google sign-in in your own browser, then a resumable upload.

Setup, once: an OAuth client of type "Desktop app" in Google Cloud Console with the YouTube Data API v3 enabled,
saved as data/youtube/client_secret.json. If ClipForge is already connected, its two files can be copied over
instead. The app only ever asks for permission to upload videos (scope youtube.upload); it never sees your
Google password.

Good to know: Google expires sign-ins for projects in "Testing" mode after 7 days (just connect again), and
YouTube keeps uploads from unverified API projects private until Google has audited the project."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any, Callable

from ..config import DATA, ROOT

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
YT_DIR = DATA / "youtube"
CLIENT_SECRET = YT_DIR / "client_secret.json"
TOKEN = YT_DIR / "token.json"
PRIVACY = ("private", "unlisted", "public")


class YouTubeError(Exception):
    pass


class UploadCancelled(Exception):
    pass


def clipforge_setup() -> Path | None:
    """ClipForge's YouTube folder, if it sits next to this app and has a client file."""
    for cand in (ROOT.parent / "Self Prompt" / "data" / "youtube", ROOT.parent / "ClipForge" / "data" / "youtube"):
        if (cand / "client_secret.json").exists():
            return cand
    return None


def status() -> dict[str, Any]:
    cf = clipforge_setup()
    return {"client_secret": CLIENT_SECRET.exists(), "connected": TOKEN.exists(), "client_secret_path": str(CLIENT_SECRET),
            "clipforge": str(cf) if cf else "", "clipforge_connected": bool(cf and (cf / "token.json").exists())}


def import_from(folder: str | Path) -> str:
    """Copy the Google client file (and the sign-in, if there is one) from another ClipForge data/youtube folder."""
    src = Path(folder)
    if src.name != "youtube" and (src / "data" / "youtube").exists():
        src = src / "data" / "youtube"
    if not (src / "client_secret.json").exists():
        raise YouTubeError(f"There is no client_secret.json in {src}")
    YT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "client_secret.json", CLIENT_SECRET)
    if (src / "token.json").exists():
        shutil.copy2(src / "token.json", TOKEN)
        return "Copied your Google client file and your YouTube sign-in"
    return "Copied your Google client file. Click Connect to sign in."


def use_client_file(path: str) -> None:
    YT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, CLIENT_SECRET)


def disconnect() -> None:
    TOKEN.unlink(missing_ok=True)


def credentials(interactive: bool = True) -> Any:
    """A valid sign-in. interactive=True may open your browser; False never does (used in the middle of a batch)."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES) if TOKEN.exists() else None
    if creds and creds.valid and set(SCOPES) <= set(creds.scopes or []):
        return creds
    refreshed = False
    if creds and creds.expired and creds.refresh_token and set(SCOPES) <= set(creds.scopes or []):
        from google.auth.exceptions import RefreshError

        try:
            creds.refresh(Request())
            refreshed = True
        except RefreshError:
            TOKEN.unlink(missing_ok=True)       # Google expires sign-ins for apps in "Testing" mode after 7 days
            if not interactive:
                raise YouTubeError("Your Google sign-in has expired (it does every 7 days while the Google project is in "
                                   "Testing mode). Click Connect YouTube and sign in again.") from None
    if not refreshed:
        if not interactive:
            raise YouTubeError("YouTube isn't connected yet: click Connect YouTube first")
        if not CLIENT_SECRET.exists():
            raise YouTubeError(f"Save your Google OAuth client file as {CLIENT_SECRET} first (or copy your ClipForge setup)")
        flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET), SCOPES)
        creds = flow.run_local_server(port=0, open_browser=True)
    TOKEN.parent.mkdir(parents=True, exist_ok=True)
    TOKEN.write_text(creds.to_json(), encoding="utf-8")
    return creds


def check() -> None:
    """Make sure the sign-in still works, without opening a browser."""
    credentials(interactive=False)


def _friendly(e: Exception) -> str:
    msg = str(e)
    low = msg.lower()
    if "quotaexceeded" in low or "quota" in low and "exceed" in low:
        return ("YouTube's daily upload quota for your Google project is used up (it resets at midnight Pacific time). "
                "Each upload costs 1,600 of the 10,000 free units, so about 6 a day.")
    if "uploadlimitexceeded" in low:
        return "YouTube says this channel has reached its upload limit for now. Try again in a day."
    if "youtubesignuprequired" in low:
        return "That Google account has no YouTube channel yet. Create one on youtube.com, then connect again."
    if "invalid_grant" in low or "unauthorized" in low or "401" in low:
        return "Your Google sign-in is no longer valid. Click Connect YouTube and sign in again."
    if "access_denied" in low or "forbidden" in low and "scope" in low:
        return "Google refused the upload permission. Connect again and allow the app to upload videos."
    return msg[:400]


def upload(path: Path, title: str, description: str, tags: list[str], privacy: str = "private", category_id: str = "24",
           progress: Callable[[float], None] = lambda f: None, cancel: threading.Event | None = None) -> str:
    """Upload one video file. Returns its YouTube video id."""
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    if privacy not in PRIVACY:
        privacy = "private"
    clean_tags: list[str] = []
    total_chars = 0
    for raw in tags or []:
        t = str(raw).replace("<", "").replace(">", "").strip()
        if not t:
            continue
        add_len = len(t) + (2 if " " in t else 0) + (1 if clean_tags else 0)
        if total_chars + add_len > 490 or len(clean_tags) >= 30:
            break
        clean_tags.append(t)
        total_chars += add_len
    media = None
    try:
        youtube = build("youtube", "v3", credentials=credentials(interactive=False), cache_discovery=False)
        body = {"snippet": {"title": (title or "Untitled")[:100].replace("<", "").replace(">", ""),
                            "description": (description or "")[:5000].replace("<", "").replace(">", ""),
                            "tags": clean_tags, "categoryId": str(category_id)},
                "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}}
        media = MediaFileUpload(str(path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
        request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
        response = None
        while response is None:
            if cancel is not None and cancel.is_set():
                raise UploadCancelled("upload stopped")
            state, response = request.next_chunk(num_retries=3)
            if state:
                progress(float(state.progress()))
        progress(1.0)
        return response["id"]
    except (YouTubeError, UploadCancelled):
        raise
    except HttpError as e:
        raise YouTubeError(_friendly(e)) from e
    except Exception as e:  # noqa: BLE001 - network, auth refresh, malformed client file
        raise YouTubeError(_friendly(e)) from e
    finally:
        # Let go of the video file now. Left to itself the uploader keeps it open for as long as a failed
        # upload's error is around, and on Windows an open file can't be deleted or replaced.
        if media is not None:
            try:
                media.stream().close()
            except Exception:  # noqa: BLE001
                pass


def url(video_id: str) -> str:
    return f"https://youtu.be/{video_id}"
