"""The timeline data model. Everything is plain JSON so projects save as-is and undo is a snapshot.

Project  -> media{} + sequences[]            (a sequence is one Short)
Sequence -> tracks[] (top to bottom as shown) + markers[] + meta{}
Track    -> kind: text | fx | video | audio, clips[]
Clip     -> type: video | image | audio | text | captions | fx
            start/dur are timeline seconds; video/audio clips also have `in` (source seconds) and `speed`.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Iterator

from .. import store

CANVAS_W, CANVAS_H = 1080, 1920
TRACK_KINDS = ("text", "fx", "video", "audio")
KF_PROPS = ("x", "y", "scale", "rotation", "opacity", "volume")
EASES = ("linear", "ease", "ease_in", "ease_out", "hold")
MIN_DUR = 0.04

DEFAULT_TEXT_STYLE: dict[str, Any] = {
    "font": "Arial Black", "fallback": ["Impact", "Segoe UI"], "size": 86, "weight": 800, "italic": False,
    "color": "#FFFFFF", "gradient": "", "stroke_color": "#000000", "stroke": 10, "shadow": 6,
    "shadow_color": "#000000", "glow": 0, "glow_color": "#FFFFFF", "bg": False, "bg_color": "#000000",
    "bg_opacity": 0.75, "bg_radius": 22, "bg_pad": 22, "upper": True, "letter_spacing": 0, "line_height": 1.08,
    "align": "center",
}
DEFAULT_CAPTION_STYLE: dict[str, Any] = {
    **DEFAULT_TEXT_STYLE, "size": 92, "mode": "pop", "per_page": 3, "max_chars": 18, "active_color": "#FFE600",
    "spoken_color": "", "emphasis_color": "#3DFF7A", "pop_scale": 1.14, "page_anim": "pop", "box_color": "#7C3AED",
    "box_radius": 18,
}
DEFAULT_GRADE: dict[str, float] = {"exposure": 0.0, "contrast": 0.0, "saturation": 0.0, "temperature": 0.0,
                                   "tint": 0.0, "gamma": 0.0, "shadows": 0.0, "highlights": 0.0, "fade": 0.0,
                                   "vibrance": 0.0}


# ---------------------------------------------------------------- factories
def new_project(name: str) -> dict[str, Any]:
    return {"id": store.new_id("p"), "name": name, "created": store.now(), "updated": store.now(), "version": 1,
            "media": {}, "sequences": [], "active_sequence": "",
            "source": {"url": "", "title": "", "channel": "", "rights": "unknown", "credit": ""},
            "agent": {}, "status": "new"}


def new_track(kind: str, name: str = "") -> dict[str, Any]:
    return {"id": store.new_id("t"), "kind": kind, "name": name or kind.title(), "muted": False, "hidden": False,
            "locked": False, "clips": []}


def new_sequence(name: str, width: int = CANVAS_W, height: int = CANVAS_H, fps: float = 30.0) -> dict[str, Any]:
    return {"id": store.new_id("s"), "name": name, "width": width, "height": height, "fps": fps,
            "tracks": [new_track("text", "Titles"), new_track("text", "Captions"), new_track("fx", "Effects"),
                       new_track("video", "Overlay"), new_track("video", "Main"),
                       new_track("audio", "Music"), new_track("audio", "SFX")],
            "markers": [],
            "meta": {"title": "", "description": "", "tags": [], "hook": "", "style": "", "status": "draft",
                     "feedback": "", "judge": None, "notes": []}}


def _base(type_: str, start: float, dur: float) -> dict[str, Any]:
    return {"id": store.new_id("c"), "type": type_, "start": round(max(0.0, start), 4),
            "dur": round(max(MIN_DUR, dur), 4), "name": ""}


def video_clip(media: str, start: float, in_: float, dur: float, kind: str = "video", **kw: Any) -> dict[str, Any]:
    c = _base("image" if kind == "image" else "video", start, dur)
    c.update({"media": media, "in": round(max(0.0, in_), 4), "speed": 1.0, "fit": "fill", "bg": "blur",
              "region": None, "x": 0.5, "y": 0.5, "scale": 1.0, "rotation": 0.0, "opacity": 1.0,
              "crop": [0.0, 0.0, 0.0, 0.0], "flip": False, "volume": 1.0, "mute": kind == "image",
              "fade_in": 0.0, "fade_out": 0.0, "afade_in": 0.0, "afade_out": 0.0, "grade": {}, "lut": "",
              "effects": [], "kf": {}, "blend": "normal", "transition": None, "enhance": False})
    c.update(kw)
    return c


def audio_clip(media: str, start: float, in_: float, dur: float, **kw: Any) -> dict[str, Any]:
    c = _base("audio", start, dur)
    c.update({"media": media, "in": round(max(0.0, in_), 4), "speed": 1.0, "volume": 1.0, "mute": False,
              "afade_in": 0.0, "afade_out": 0.0, "role": "sfx", "duck": False, "kf": {}})
    c.update(kw)
    return c


def text_clip(text: str, start: float, dur: float, style: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    c = _base("text", start, dur)
    c.update({"text": text, "style": {**DEFAULT_TEXT_STYLE, **(style or {})}, "x": 0.5, "y": 0.2, "scale": 1.0,
              "rotation": 0.0, "opacity": 1.0, "width": 0.86, "anim_in": "pop", "anim_out": "fade",
              "anim_dur": 0.25, "kf": {}})
    c.update(kw)
    return c


def captions_clip(start: float, dur: float, words: list[dict[str, Any]], style: dict[str, Any] | None = None,
                  **kw: Any) -> dict[str, Any]:
    c = _base("captions", start, dur)
    c.update({"words": words, "style": {**DEFAULT_CAPTION_STYLE, **(style or {})}, "x": 0.5, "y": 0.7, "scale": 1.0,
              "opacity": 1.0, "width": 0.88, "auto": True, "emphasis": [], "kf": {}})
    c.update(kw)
    return c


def fx_clip(effect: str, start: float, dur: float, params: dict[str, Any] | None = None) -> dict[str, Any]:
    c = _base("fx", start, dur)
    c.update({"effect": effect, "params": params or {}})
    return c


# ---------------------------------------------------------------- queries
def clip_end(c: dict[str, Any]) -> float:
    return c["start"] + c["dur"]


def source_time(c: dict[str, Any], t: float) -> float:
    """Timeline time -> the clip's source time."""
    return c.get("in", 0.0) + (t - c["start"]) * float(c.get("speed") or 1.0)


def timeline_time(c: dict[str, Any], src_t: float) -> float:
    return c["start"] + (src_t - c.get("in", 0.0)) / float(c.get("speed") or 1.0)


def source_out(c: dict[str, Any]) -> float:
    return c.get("in", 0.0) + c["dur"] * float(c.get("speed") or 1.0)


def seq_duration(seq: dict[str, Any]) -> float:
    return max((clip_end(c) for tr in seq["tracks"] for c in tr["clips"]), default=0.0)


def content_duration(seq: dict[str, Any]) -> float:
    """The end of the picture (video/image clips); falls back to everything."""
    ends = [clip_end(c) for tr in seq["tracks"] if tr["kind"] == "video" for c in tr["clips"]]
    return max(ends) if ends else seq_duration(seq)


def iter_clips(seq: dict[str, Any], kinds: tuple[str, ...] | None = None) -> Iterator[tuple[dict, dict]]:
    for tr in seq["tracks"]:
        if kinds is None or tr["kind"] in kinds:
            for c in tr["clips"]:
                yield tr, c


def find_clip(seq: dict[str, Any], clip_id: str) -> tuple[dict | None, dict | None]:
    for tr, c in iter_clips(seq):
        if c["id"] == clip_id:
            return tr, c
    return None, None


def find_track(seq: dict[str, Any], track_id: str) -> dict | None:
    return next((t for t in seq["tracks"] if t["id"] == track_id), None)


def tracks_of(seq: dict[str, Any], kind: str) -> list[dict]:
    return [t for t in seq["tracks"] if t["kind"] == kind]


def main_track(seq: dict[str, Any]) -> dict:
    """The bottom video track: the picture the Short is cut from."""
    vids = tracks_of(seq, "video")
    if not vids:
        tr = new_track("video", "Main")
        seq["tracks"].append(tr)
        return tr
    return vids[-1]


def track_named(seq: dict[str, Any], kind: str, name: str, create: bool = True) -> dict | None:
    for t in tracks_of(seq, kind):
        if t["name"].lower() == name.lower():
            return t
    same = tracks_of(seq, kind)
    if same and not create:
        return same[0]
    if not create:
        return None
    tr = new_track(kind, name)
    order = {k: i for i, k in enumerate(TRACK_KINDS)}
    idx = next((i for i, t in enumerate(seq["tracks"]) if order[t["kind"]] >= order[kind]), len(seq["tracks"]))
    seq["tracks"].insert(idx, tr)
    return tr


def clips_at(track: dict[str, Any], t: float) -> list[dict]:
    return [c for c in track["clips"] if c["start"] <= t < clip_end(c)]


def sort_track(track: dict[str, Any]) -> None:
    track["clips"].sort(key=lambda c: (c["start"], c["id"]))


def free_at(track: dict[str, Any], start: float, dur: float, ignore: set[str] | None = None) -> bool:
    end = start + dur
    return not any(c["id"] not in (ignore or ()) and c["start"] < end - 1e-4 and clip_end(c) > start + 1e-4
                   for c in track["clips"])


# ---------------------------------------------------------------- keyframes
def _ease(kind: str, u: float) -> float:
    if kind == "hold":
        return 0.0
    if kind == "ease":
        return u * u * (3 - 2 * u)
    if kind == "ease_in":
        return u * u
    if kind == "ease_out":
        return 1 - (1 - u) * (1 - u)
    return u


def kf_value(c: dict[str, Any], prop: str, t_rel: float, default: float | None = None) -> float:
    """A property at clip-relative time: keyframed if it has keyframes, else its static value."""
    kfs = (c.get("kf") or {}).get(prop)
    if not kfs:
        v = c.get(prop, default)
        return float(v if v is not None else 0.0)
    if t_rel <= kfs[0]["t"]:
        return float(kfs[0]["v"])
    if t_rel >= kfs[-1]["t"]:
        return float(kfs[-1]["v"])
    for a, b in zip(kfs, kfs[1:]):
        if a["t"] <= t_rel <= b["t"]:
            span = b["t"] - a["t"]
            u = (t_rel - a["t"]) / span if span > 1e-9 else 1.0
            return float(a["v"] + (b["v"] - a["v"]) * _ease(a.get("ease", "linear"), u))
    return float(kfs[-1]["v"])


def set_kf(c: dict[str, Any], prop: str, t_rel: float, v: float, ease: str = "ease") -> None:
    kfs = c.setdefault("kf", {}).setdefault(prop, [])
    t_rel = round(max(0.0, min(c["dur"], t_rel)), 3)
    for k in kfs:
        if abs(k["t"] - t_rel) < 0.02:
            k["v"], k["ease"] = float(v), ease
            return
    kfs.append({"t": t_rel, "v": float(v), "ease": ease if ease in EASES else "ease"})
    kfs.sort(key=lambda k: k["t"])


def clear_kf(c: dict[str, Any], prop: str | None = None) -> None:
    if prop is None:
        c["kf"] = {}
    else:
        (c.get("kf") or {}).pop(prop, None)


def shift_kfs(c: dict[str, Any], delta: float) -> None:
    """Move every keyframe by delta seconds (after trimming a clip's head) and drop those now outside it."""
    for prop, kfs in list((c.get("kf") or {}).items()):
        moved = [{**k, "t": round(k["t"] + delta, 3)} for k in kfs]
        c["kf"][prop] = [k for k in moved if -0.001 <= k["t"] <= c["dur"] + 0.001]
        if not c["kf"][prop]:
            c["kf"].pop(prop)


# ---------------------------------------------------------------- misc
def clone_clip(c: dict[str, Any]) -> dict[str, Any]:
    n = copy.deepcopy(c)
    n["id"] = store.new_id("c")
    return n


def clone_sequence(seq: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    n = copy.deepcopy(seq)
    n["id"] = store.new_id("s")
    n["name"] = name or (seq["name"] + " copy")
    for tr in n["tracks"]:
        tr["id"] = store.new_id("t")
        for c in tr["clips"]:
            c["id"] = store.new_id("c")
    return n


def fmt_time(t: float, fps: float = 30.0, frames: bool = True) -> str:
    t = max(0.0, float(t))
    if frames:
        fps_i = max(1, int(round(fps)))
        total_f = int(round(t * fps_i))
        sec, f = divmod(total_f, fps_i)
        m, s = divmod(sec, 60)
        return f"{m:02d}:{s:02d}:{f:02d}"
    m, s = int(t // 60), t % 60
    return f"{m}:{s:04.1f}"


def snap_frame(t: float, fps: float = 30.0) -> float:
    return round(round(t * fps) / fps, 4)
