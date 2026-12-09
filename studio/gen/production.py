"""A production: everything about one video made from scratch, kept inside its project as project["gen"].

    brief     what the user asked for
    chat      the design conversation with the Producer agent
    refs      reference photos and screenshots (copied into the project)
    plan      title, look bible, narrator direction, and the shots: narration + visual prompt each
    settings  which voice, which video engine/model, captions, music

Each shot keeps its narration recording and every take generated for it, each stamped with what it was made
from, so changing one line re-does only what that line touches.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from .. import store
from ..core import model as M
from ..core import styles as ST
from ..core.ops import Editor
from . import higgsfield, localvoice

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
REF_USES = [("Style / look", "style"), ("Subject or character", "subject"), ("First frame of a shot", "start")]
LENGTHS = [15, 20, 30, 45, 60, 90]
WORDS_PER_SECOND = 2.6
MAX_SHOTS = 24
LEAD, TAIL = 0.15, 0.35           # breathing room around each narration line, seconds

DEFAULT_SETTINGS: dict[str, Any] = {
    "engine": "draft", "video_model": "magi_2", "resolution": "720p", "aspect": "9:16", "keep_sound": False,
    "use_unlim": True, "extra_args": "", "voice_engine": "windows", "voice": "", "rate": 1, "tts_variant": "elevenlabs",
    "captions": True, "music": True, "style": "auto", "length": 30,
}


def blank(brief: str = "") -> dict[str, Any]:
    saved = store.load_settings().get("gen") or {}
    return {"brief": brief, "chat": [], "refs": [], "plan": empty_plan(), "seq": "",
            "settings": {**DEFAULT_SETTINGS, **{k: v for k, v in saved.items() if k in DEFAULT_SETTINGS}}}


def empty_plan() -> dict[str, Any]:
    return {"title": "", "logline": "", "look": "", "voice": "", "music": "", "style": "", "hook_text": "",
            "tags": [], "shots": []}


def new_project(name: str = "New video") -> dict[str, Any]:
    p = M.new_project(name)
    seq = M.new_sequence("Generated video")
    p["sequences"].append(seq)
    p["active_sequence"] = seq["id"]
    p["source"]["rights"] = "own"
    p["status"] = "generating"
    p["gen"] = blank()
    p["gen"]["seq"] = seq["id"]
    store.save_project(p)
    return p


def is_production(project: dict[str, Any] | None) -> bool:
    return bool(project) and isinstance(project.get("gen"), dict)


def gen(ed: Editor) -> dict[str, Any]:
    g = ed.project.get("gen")
    if not isinstance(g, dict):
        g = ed.project["gen"] = blank()
    g.setdefault("plan", empty_plan())
    s = g.get("settings")
    if not isinstance(s, dict):
        s = g["settings"] = {}
    for key, value in DEFAULT_SETTINGS.items():                # filled in place: the window and a running job
        s.setdefault(key, value)                               # always share one settings object
    for key in ("chat", "refs"):
        g.setdefault(key, [])
    return g


def folder(ed: Editor, sub: str = "") -> Path:
    d = ed.dir / "gen" / sub if sub else ed.dir / "gen"
    d.mkdir(parents=True, exist_ok=True)
    return d


def touch(ed: Editor) -> None:
    ed.dirty = True


def remember_settings(settings: dict[str, Any]) -> None:
    """Next new video starts with the choices made on this one."""
    store.save_settings({"gen": {k: settings[k] for k in DEFAULT_SETTINGS if k in settings}})


def sig(*parts: Any) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- references
def _next_id(prefix: str, taken: set[str]) -> str:
    n = 1
    while f"{prefix}{n}" in taken:
        n += 1
    return f"{prefix}{n}"


def add_ref(ed: Editor, path: str = "", image: Any = None, name: str = "") -> dict[str, Any]:
    """Copy a photo/screenshot into the project (or save a pasted image) and list it as a reference."""
    g = gen(ed)
    rid = _next_id("r", {r["id"] for r in g["refs"]})
    if image is not None:
        dest = folder(ed, "refs") / f"{rid}_pasted.png"
        if not image.save(str(dest)):
            raise RuntimeError("couldn't save the pasted image")
        name = name or "Pasted screenshot"
    else:
        src = Path(path)
        if src.suffix.lower() not in IMAGE_TYPES:
            raise RuntimeError(f"{src.name}: references are images (png, jpg, webp)")
        if not src.exists():
            raise RuntimeError(f"{src} doesn't exist")
        dest = folder(ed, "refs") / f"{rid}_{store.safe_filename(src.name, 60)}"
        shutil.copy2(src, dest)
        name = name or src.stem
    ref = {"id": rid, "path": str(dest), "name": name[:60], "note": "", "use": "style"}
    with ed.lock:
        g["refs"].append(ref)
        touch(ed)
    return ref


def remove_ref(ed: Editor, rid: str) -> None:
    g = gen(ed)
    with ed.lock:
        g["refs"] = [r for r in g["refs"] if r["id"] != rid]
        for s in g["plan"]["shots"]:
            s["refs"] = [r for r in s.get("refs") or [] if r != rid]
        touch(ed)


def ref(g: dict[str, Any], rid: str) -> dict[str, Any] | None:
    return next((r for r in g["refs"] if r["id"] == rid), None)


# ---------------------------------------------------------------- the plan
def new_shot(taken: set[str], **fields: Any) -> dict[str, Any]:
    shot = {"id": _next_id("s", taken), "narration": "", "visual": "", "motion": "", "text": "", "refs": [],
            "seconds": 0.0, "voice": None, "takes": [], "pick": ""}
    shot.update(fields)
    return shot


def speak_seconds(text: str) -> float:
    words = len((text or "").split())
    return round(words / WORDS_PER_SECOND + (LEAD + TAIL if words else 0.0), 1)


def shot_seconds(shot: dict[str, Any]) -> float:
    """How long this shot runs: its narration decides, a silent shot uses its own number."""
    voice = shot.get("voice") or {}
    if (shot.get("narration") or "").strip():
        said = float(voice.get("dur") or 0.0) + LEAD + TAIL if voice.get("dur") else speak_seconds(shot["narration"])
        return round(max(2.0, said), 2)
    return round(min(30.0, max(2.0, float(shot.get("seconds") or 4.0))), 2)


def total_seconds(plan: dict[str, Any]) -> float:
    return round(sum(shot_seconds(s) for s in plan.get("shots") or []), 1)


def _text(v: Any, limit: int) -> str:
    return str(v or "").strip()[:limit] if not isinstance(v, (dict, list)) else ""


def clean_plan(raw: Any, old: dict[str, Any] | None, refs: list[dict[str, Any]]) -> dict[str, Any]:
    """Whatever a model (or a file) calls a plan, as a plan this app can rely on. Recordings and takes of shots
    that keep their id carry over."""
    if not isinstance(raw, dict):
        raise ValueError("the plan must be a JSON object")
    old = old or empty_plan()
    kept = {s["id"]: s for s in old.get("shots") or []}
    ref_ids = {r["id"] for r in refs}
    styles = {s["id"] for s in ST.list_styles()}
    plan = empty_plan()
    plan.update(title=_text(raw.get("title"), 100) or old.get("title", ""),
                logline=_text(raw.get("logline"), 400), look=_text(raw.get("look"), 900),
                voice=_text(raw.get("voice"), 300), music=_text(raw.get("music"), 40).lower(),
                style=raw.get("style") if raw.get("style") in styles else (old.get("style") or ""),
                hook_text=_text(raw.get("hook_text"), 80),
                tags=[_text(t, 30).lstrip("#") for t in (raw.get("tags") or []) if _text(t, 30)][:12])
    shots_in = raw.get("shots")
    if not isinstance(shots_in, list):
        raise ValueError('the plan needs a "shots" list')
    taken: set[str] = set()
    for item in shots_in[:MAX_SHOTS]:
        if not isinstance(item, dict):
            continue
        narration, visual = _text(item.get("narration"), 700), _text(item.get("visual"), 1400)
        if not narration and not visual:
            continue
        sid = str(item.get("id") or "")
        prev = kept.get(sid) if sid and sid not in taken else None
        if not prev:
            sid = _next_id("s", taken | set(kept))
        try:
            seconds = float(item.get("seconds") or 0)
        except (TypeError, ValueError):
            seconds = 0.0
        shot = new_shot(set(), narration=narration, visual=visual, motion=_text(item.get("motion"), 300),
                        text=_text(item.get("text"), 80), seconds=max(0.0, min(30.0, seconds)),
                        refs=[r for r in (item.get("refs") or []) if r in ref_ids][:6])
        shot["id"] = sid
        if prev:
            shot.update(voice=prev.get("voice"), takes=prev.get("takes") or [], pick=prev.get("pick") or "")
            for key in ("media", "mux"):
                if prev.get(key):
                    shot[key] = prev[key]
        taken.add(sid)
        plan["shots"].append(shot)
    if not plan["shots"]:
        raise ValueError("the plan has no shots with narration or a visual")
    return plan


def for_model(plan: dict[str, Any]) -> dict[str, Any]:
    """The plan as the Producer reads it: no file paths or bookkeeping."""
    return {**{k: plan.get(k) for k in ("title", "logline", "look", "voice", "music", "style", "hook_text", "tags")},
            "shots": [{"id": s["id"], "narration": s["narration"], "visual": s["visual"], "motion": s.get("motion", ""),
                       "text": s.get("text", ""), "refs": s.get("refs") or [],
                       "seconds": shot_seconds(s)} for s in plan.get("shots") or []]}


def shot_prompt(plan: dict[str, Any], shot: dict[str, Any]) -> str:
    """What the video model is told for one shot: the shot, then the look every shot shares."""
    parts = [shot.get("visual", "").strip().rstrip(".") + "."]
    if shot.get("motion"):
        parts.append("Camera: " + shot["motion"].strip().rstrip(".") + ".")
    if plan.get("look"):
        parts.append("Look: " + plan["look"].strip().rstrip(".") + ".")
    parts.append("Vertical 9:16 frame. No captions, subtitles, watermarks or on-screen text.")
    return " ".join(p for p in parts if p.strip("."))


def voice_sig(shot: dict[str, Any], s: dict[str, Any]) -> str:
    return sig(shot.get("narration", "").strip(), s["voice_engine"], s["voice"], s["rate"],
               s["tts_variant"] if s["voice_engine"] == "higgsfield" else "")


def take_sig(g: dict[str, Any], shot: dict[str, Any]) -> str:
    s = g["settings"]
    model = s["video_model"] if s["engine"] == "higgsfield" else "draft"
    refs = [(r["path"], r["use"]) for r in (ref(g, rid) for rid in shot.get("refs") or []) if r]
    return sig(shot_prompt(g["plan"], shot), s["engine"], model, s["resolution"] if model != "draft" else "", refs)


def voice_ready(shot: dict[str, Any], s: dict[str, Any]) -> bool:
    v = shot.get("voice") or {}
    return bool(v.get("path")) and v.get("sig") == voice_sig(shot, s) and Path(v["path"]).exists()


def picked(shot: dict[str, Any]) -> dict[str, Any] | None:
    take = next((t for t in shot.get("takes") or [] if t["id"] == shot.get("pick")), None)
    return take if take and Path(take["path"]).exists() else None


def take_ready(g: dict[str, Any], shot: dict[str, Any]) -> bool:
    take = picked(shot)
    return bool(take) and take.get("sig") == take_sig(g, shot)


def shot_state(g: dict[str, Any], shot: dict[str, Any]) -> tuple[str, str]:
    """(tone, words) for the shot's status pill."""
    take = picked(shot)
    has_line = bool((shot.get("narration") or "").strip())
    voiced = voice_ready(shot, g["settings"]) or not has_line
    if take and take.get("sig") == take_sig(g, shot) and voiced:
        return ("warn", "storyboard draft") if take.get("engine") == "draft" else ("good", "ready")
    if take and take.get("sig") != take_sig(g, shot):
        return "warn", "prompt changed: re-shoot"
    if take and not voiced:
        return "warn", "line changed: re-record"
    if not shot.get("visual", "").strip():
        return "bad", "needs a visual"
    return "neutral", "not made yet"


# ---------------------------------------------------------------- checks before spending
def preflight(ed: Editor) -> list[tuple[str, str]]:
    """(level, message) checks, worst first: what would make this video come out wrong or waste credits."""
    g = gen(ed)
    plan, s = g["plan"], g["settings"]
    shots = plan.get("shots") or []
    out: list[tuple[str, str]] = []
    if not shots:
        return [("bad", "No shots yet: describe the video in the design chat, or add shots by hand.")]
    hf = s["engine"] == "higgsfield"
    if hf or s["voice_engine"] == "higgsfield":
        st = higgsfield.peek()
        if not st["ready"]:
            out.append(("bad", "Higgsfield isn't connected: " + st["detail"]))
        elif st.get("blocked"):
            out.append(("bad", st["blocked"] + " (Click Check connection to try again after upgrading.)"))
    if s["voice_engine"] == "higgsfield" and not s["voice"]:
        out.append(("bad", "Pick a Higgsfield narrator voice."))
    if s["voice_engine"] in ("piper", "f5"):
        usable, why = localvoice.available(s["voice_engine"])
        if not usable:
            out.append(("bad", why))
        elif s["voice_engine"] == "f5" and not localvoice.f5_voice(s["voice"]):
            out.append(("bad", "Add a voice sample for F5-TTS (Narrator, Add voice)."))
    lo, hi = higgsfield.seconds_range(s["video_model"]) if hf else (1, 600)
    for n, shot in enumerate(shots, 1):
        if not shot.get("visual", "").strip():
            out.append(("bad", f"Shot {n} has no visual description."))
        elif len(shot["visual"].split()) < 6:
            out.append(("warn", f"Shot {n}'s visual is only {len(shot['visual'].split())} words: say subject, action, setting, light."))
        need = shot_seconds(shot)
        if hf and need > hi + 0.5:
            out.append(("warn", f"Shot {n} runs about {need:.0f}s but one {s['video_model']} clip is {hi}s at most: "
                                "split it into two shots (it will be slowed to fit otherwise)."))
        for rid in shot.get("refs") or []:
            r = ref(g, rid)
            if r and not Path(r["path"]).exists():
                out.append(("warn", f"Shot {n}'s reference \"{r['name']}\" is missing from disk."))
    first = (shots[0].get("narration") or "").split()
    if len(first) > 14:
        out.append(("warn", f"The opening line is {len(first)} words. Under 12 lands the hook inside three seconds."))
    if not any((sh.get("narration") or "").strip() for sh in shots):
        out.append(("warn", "No shot has narration: the narrator has nothing to read."))
    total, target = total_seconds(plan), float(s.get("length") or 30)
    if total > target * 1.3 or total < target * 0.6:
        out.append(("warn", f"The script runs about {total:.0f}s; you asked for about {target:.0f}s."))
    if len(shots) > 1 and not plan.get("look", "").strip():
        out.append(("warn", "No shared look is written: shots may not match each other. Ask the Producer for one."))
    if not out:
        out.append(("good", f"{len(shots)} shots, about {total:.0f}s. Ready to make."))
    order = {"bad": 0, "warn": 1, "good": 2}
    return sorted(out, key=lambda c: order[c[0]])


def todo(ed: Editor) -> dict[str, int]:
    """What 'Make the video' would do right now."""
    g = gen(ed)
    shots = g["plan"].get("shots") or []
    lines = [s for s in shots if (s.get("narration") or "").strip()]
    return {"shots": len(shots), "record": sum(not voice_ready(s, g["settings"]) for s in lines),
            "shoot": sum(not take_ready(g, s) for s in shots if s.get("visual", "").strip())}
