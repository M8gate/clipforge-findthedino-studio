"""What the Generate tab needs from Higgsfield, done through the MCP connector (see hfmcp.py for the transport).

Tool calls used: balance, models_explore, list_voices, estimate_video_cost / estimate_audio_cost,
media_upload + media_confirm (reference images), generate_video / generate_audio, job_status.
"""
from __future__ import annotations

import hashlib
import mimetypes
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from ..jobs import check_cancel
from . import hfmcp

Log = Callable[[str], None]
DONE = {"completed"}
DEAD = {"failed", "canceled", "nsfw", "ip_detected"}
_cache: dict[str, Any] = {}


def _err(e: Exception) -> Exception:
    from .higgsfield import HiggsfieldError

    return HiggsfieldError(str(e))


def _call(name: str, args: dict[str, Any] | None = None) -> Any:
    try:
        res = hfmcp.call(name, args or {})
    except hfmcp.McpError as e:
        raise _err(e) from e
    if isinstance(res, dict) and res.get("error") and not res.get("results"):
        extra = f' ({res["upgrade_url"]})' if res.get("upgrade_url") else ""
        raise _err(RuntimeError(str(res["error"])[:400] + extra))
    return res


def forget() -> None:
    _cache.clear()


# ---------------------------------------------------------------- account and catalogues
def status() -> dict[str, Any]:
    bal = _call("balance")
    credits = bal.get("credits") if isinstance(bal, dict) else None
    plan = (bal or {}).get("subscription_plan_type") or ""
    bits = ([f"{plan} plan"] if plan else []) + ([f"{float(credits):g} credits"] if isinstance(credits, (int, float)) else [])
    _cache["models"] = _all_models()
    return {"installed": True, "ready": True, "via": "mcp", "credits": float(credits) if isinstance(credits, (int, float)) else None,
            "detail": "Connected to Higgsfield" + (f": {', '.join(bits)}." if bits else ".")}


def _all_models() -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    after = None
    for _page in range(12):
        res = _call("models_explore", {"action": "list", "type": "video", "limit": 50, **({"after": after} if after else {})})
        for m in (res or {}).get("items") or []:
            if m.get("id"):
                found[m["id"]] = m
        after = (res or {}).get("next_page_token")
        if not (res or {}).get("has_more") or not after:
            break
    return found


def models() -> dict[str, dict[str, Any]]:
    return _cache.get("models") or {}


def video_models(known: list[tuple[str, str, int, int]], utility: tuple[str, ...]) -> list[tuple[str, str]]:
    have = {}
    for mid, m in models().items():
        tags = m.get("tags") or []
        makes = not tags or any(t in tags for t in ("text-to-video", "image-to-video")) or mid in {k[0] for k in known}
        if makes and not any(u in mid for u in utility):
            have[mid] = str(m.get("name") or mid)
    first = [(have[mid], mid) for mid, _n, _a, _b in known if mid in have]
    rest = sorted((name, mid) for mid, name in have.items() if mid not in {m for _l, m in first})
    return first + rest


def model_info(model: str) -> dict[str, dict[str, Any]]:
    """{option name: {enum, min, max, default}} in the same shape the CLI route gives, plus the media roles."""
    m = models().get(model)
    if not m:
        try:
            m = _call("models_explore", {"action": "get", "model_id": model})
        except Exception:  # noqa: BLE001
            return {}
        if not isinstance(m, dict) or not m.get("id"):
            return {}
        _cache.setdefault("models", {})[model] = m
    info: dict[str, dict[str, Any]] = {"prompt": {}}
    for p in m.get("parameters") or []:
        if p.get("name"):
            info[p["name"]] = {"enum": p.get("options"), "min": p.get("min"), "max": p.get("max"), "default": p.get("default")}
    if m.get("aspect_ratios"):
        info["aspect_ratio"] = {"enum": list(m["aspect_ratios"])}
    if "duration" not in info:
        if m.get("durations"):
            info["duration"] = {"enum": list(m["durations"])}
        elif m.get("duration_range"):
            info["duration"] = {"min": m["duration_range"].get("min"), "max": m["duration_range"].get("max")}
    roles = {r for md in m.get("medias") or [] for r in md.get("roles") or []}
    for role in roles:
        info[role] = {"role": True}
    if "image" in roles and "start_image" not in roles:
        info["start_image"] = {"role": True, "as": "image"}     # older models call the first frame "image"
    return info


def cached_info(model: str) -> dict[str, dict[str, Any]]:
    """model_info, but only from what is already known (never goes to the network)."""
    return model_info(model) if model in models() else {}


def voices() -> list[tuple[str, str]]:
    if "voices" not in _cache:
        got, cursor = [], None
        for _page in range(20):
            res = _call("list_voices", {"size": 100, **({"cursor": cursor} if cursor else {})})
            for v in (res or {}).get("voices") or []:
                vid, kind = str(v.get("voice_id") or ""), str(v.get("voice_type") or "preset")
                if vid:
                    label = str(v.get("name") or vid) + (f" ({v['gender']})" if v.get("gender") else "") \
                        + (" · your voice" if kind == "element" else "")
                    got.append((label, f"{kind}:{vid}" if kind == "element" else vid))
            cursor = (res or {}).get("next_cursor")
            if not (res or {}).get("has_more") or not cursor:
                break
        _cache["voices"] = got
    return _cache["voices"]


def cached_voices() -> list[tuple[str, str]]:
    return list(_cache.get("voices") or [])


# ---------------------------------------------------------------- generating
def _params(model: str, prompt: str, flags: dict[str, Any], medias: list[dict[str, str]] | None = None) -> dict[str, Any]:
    params = {"model": model, "prompt": prompt, **{k: v for k, v in flags.items() if "-" not in k}}
    if medias:
        params["medias"] = medias
    return params


def cost(model: str, prompt: str, flags: dict[str, Any], audio: bool = False) -> float | None:
    plain = {k: v for k, v in flags.items() if "-" not in k and k != "mode"}       # no media: nothing is uploaded to price it
    try:
        res = _call("estimate_audio_cost" if audio else "estimate_video_cost", {"params": _params(model, prompt, plain)})
    except Exception:  # noqa: BLE001
        return None
    c = (res or {}).get("cost") or {}
    val = c.get("credits_exact", c.get("credits"))
    return float(val) if isinstance(val, (int, float)) else None


def _upload(path: str, log: Log) -> str:
    """Send a reference image to Higgsfield; returns its media id (once per file per run of the app)."""
    data = Path(path).read_bytes()
    key = hashlib.sha1(data).hexdigest()
    sent = _cache.setdefault("uploads", {})
    if key in sent:
        return sent[key]
    kind = mimetypes.guess_type(path)[0] or "image/png"
    res = _call("media_upload", {"filename": Path(path).name, "content_type": kind})
    up = ((res or {}).get("uploads") or [{}])[0]
    if not up.get("upload_url") or not up.get("media_id"):
        raise _err(RuntimeError("Higgsfield didn't give an upload address for " + Path(path).name))
    r = httpx.put(up["upload_url"], content=data, headers={"Content-Type": up.get("content_type") or kind}, timeout=300.0)
    if r.status_code not in (200, 201, 204):
        raise _err(RuntimeError(f"uploading {Path(path).name} failed ({r.status_code})"))
    _call("media_confirm", {"type": "image", "media_id": up["media_id"]})
    log(f"reference {Path(path).name} sent to Higgsfield")
    sent[key] = up["media_id"]
    return up["media_id"]


def _start(tool: str, params: dict[str, Any], use_unlim: bool, log: Log) -> dict[str, Any]:
    """Submit one generation. If the account holds free unlimited generations for this model, Higgsfield asks which
    balance pays before submitting anything: answer with the user's setting."""
    res = _call(tool, {"params": params})
    if isinstance(res, dict) and res.get("unlim_choice") and not res.get("results"):
        log("this model has free unlimited generations on your plan: " + ("using them" if use_unlim else "paying with credits, as set"))
        res = _call(tool, {"params": {**params, "use_unlim": bool(use_unlim)}})
    items = (res or {}).get("results") if isinstance(res, dict) else None
    if not items or not items[0].get("id"):
        raise _err(RuntimeError("Higgsfield didn't start the job: " + str(res)[:300]))
    job = items[0]
    paid = job.get("payment") or {}
    if paid.get("credits") is not None:
        log(f"job started ({paid.get('credits'):g} credits from {paid.get('source') or 'your balance'})")
    return job


def _wait(job_id: str, log: Log, timeout: float) -> dict[str, Any]:
    """Poll until the job is finished. Returns its results ({rawUrl, durationSec, ...})."""
    start, said = time.time(), 0.0
    while True:
        check_cancel()
        res = _call("job_status", {"jobId": job_id, "sync": True})
        gen = (res or {}).get("generation") or {}
        state = str(gen.get("status") or "").lower()
        if state in DONE:
            return gen.get("results") or {}
        if state in DEAD:
            why = {"nsfw": "Higgsfield's content filter refused it", "ip_detected": "Higgsfield detected protected content in it",
                   "canceled": "the job was cancelled"}.get(state, "the job failed on Higgsfield's side")
            raise _err(RuntimeError(f"{why} (status: {state})"))
        waited = time.time() - start
        if waited > timeout:
            raise _err(RuntimeError(f"Higgsfield didn't finish within {timeout / 60:.0f} minutes (job {job_id})"))
        if waited - said >= 30:
            said = waited
            log(f"still generating ({waited:.0f}s, {state or 'working'})")
        wait = float((res or {}).get("poll_after_seconds") or 3)
        end = time.time() + max(1.0, min(wait, 10.0))
        while time.time() < end:
            check_cancel()
            time.sleep(0.25)


def video(model: str, prompt: str, flags: dict[str, Any], out: Path, log: Log, use_unlim: bool = True) -> dict[str, Any]:
    from .higgsfield import download

    info = model_info(model)
    medias = []
    if flags.get("start-image"):
        role = (info.get("start_image") or {}).get("as") or "start_image"
        medias.append({"value": _upload(flags["start-image"], log), "role": role})
    for path in flags.get("image-references") or []:
        medias.append({"value": _upload(path, log), "role": "image_references"})
    job = _start("generate_video", _params(model, prompt, flags, medias), use_unlim, log)
    results = _wait(job["id"], log, 1500.0)
    url = results.get("rawUrl") or results.get("minUrl")
    if not url:
        raise _err(RuntimeError("Higgsfield finished the job without a video file"))
    download(url, out, log)
    return {"url": url, "job": job["id"], "status": "completed", "flags": flags, "model": job.get("model") or model}


def speech(text: str, out: Path, log: Log, voice: str, engine: str = "elevenlabs", use_unlim: bool = True) -> dict[str, Any]:
    from .higgsfield import download

    kind, _, vid = voice.rpartition(":")
    params: dict[str, Any] = {"prompt": text, "voice_type": kind or "preset", "voice_id": vid}
    if engine == "seed_audio":
        params["model"] = "seed_audio"
    else:
        params.update(model="text2speech_v2", variant=engine or "elevenlabs")
    job = _start("generate_audio", params, use_unlim, log)
    results = _wait(job["id"], log, 600.0)
    url = results.get("rawUrl")
    if not url:
        raise _err(RuntimeError("Higgsfield finished the job without an audio file"))
    ext = Path(url.split("?", 1)[0]).suffix.lower()
    raw = out.with_suffix(ext if ext in (".wav", ".mp3", ".ogg", ".m4a", ".flac") else ".mp3")
    download(url, raw, log)
    return {"url": url, "job": job["id"], "path": str(raw)}
