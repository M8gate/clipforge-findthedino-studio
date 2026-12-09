"""Turning the plan into a video: record the narration, make each shot, lay it all on the timeline.

Every step skips what is already made from the same inputs, so a stopped run carries on where it stopped and a
changed line re-does only its own shot. The result is an ordinary sequence: each shot is one clip carrying its
picture and its narration with a word-timed transcript, so captions, the Copilot and every edit tool just work.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from .. import config, store
from ..core import model as M
from ..core import styles as ST
from ..core.ops import Editor
from ..jobs import Cancelled, check_cancel
from ..media import probe
from ..media import sfx as sfxlib
from ..media import transcript as T
from . import draft, higgsfield, narrator
from . import production as P

Log = Callable[[str], None]
MAX_SLOW = 1.6                    # a take is never stretched slower than this to cover its narration
FATAL = ("isn't installed", "sign in", "enough credits", "Pick a Higgsfield voice", "workspace chosen", "on a trial", "Connect Higgsfield")


def _shots(g: dict[str, Any], only: list[str] | None) -> list[tuple[int, dict[str, Any]]]:
    shots = g["plan"].get("shots") or []
    return [(n, s) for n, s in enumerate(shots, 1) if not only or s["id"] in only]


# ---------------------------------------------------------------- 1. narration
def narrate(ed: Editor, log: Log, only: list[str] | None = None, force: bool = False) -> int:
    try:
        return _narrate(ed, log, only, force)
    finally:
        narrator.release()                                     # F5's model leaves the graphics card after the batch


def _narrate(ed: Editor, log: Log, only: list[str] | None = None, force: bool = False) -> int:
    g = P.gen(ed)
    s = g["settings"]
    made = 0
    todo = _shots(g, only)
    for n, shot in todo:
        check_cancel()
        if not (shot.get("narration") or "").strip():
            continue
        if not force and P.voice_ready(shot, s):
            continue
        sg = P.voice_sig(shot, s)
        out = P.folder(ed, "voice") / f"{shot['id']}_{sg}.wav"
        log(f"narrator: reading shot {n} of {len(g['plan']['shots'])}")
        dur = narrator.speak(shot["narration"], out, log, s["voice_engine"], s["voice"], int(s["rate"]), s["tts_variant"],
                             bool(s.get("use_unlim", True)))
        words = narrator.word_times(out, shot["narration"], dur, log)
        with ed.lock:
            shot["voice"] = {"path": str(out), "dur": round(dur, 3), "sig": sg, "words": words}
            P.touch(ed)
        ed.save()
        ed.notify("gen")
        made += 1
    if made:
        log(f"narration ready: {made} line(s) recorded")
    return made


# ---------------------------------------------------------------- 2. shots
def _take_id(shot: dict[str, Any]) -> str:
    taken = {t["id"] for t in shot.get("takes") or []}
    n = len(taken) + 1
    while f"t{n}" in taken:
        n += 1
    return f"t{n}"


def shoot(ed: Editor, log: Log, only: list[str] | None = None, force: bool = False) -> tuple[int, list[str]]:
    """Make a take for every shot that needs one. Returns (made, problems): one bad shot doesn't stop the rest."""
    g = P.gen(ed)
    s = g["settings"]
    total = len(g["plan"].get("shots") or [])
    made, problems = 0, []
    for n, shot in _shots(g, only):
        check_cancel()
        if not shot.get("visual", "").strip():
            continue
        if not force and P.take_ready(g, shot):
            continue
        sg, tid = P.take_sig(g, shot), _take_id(shot)
        out = P.folder(ed, "takes") / f"{shot['id']}_{tid}_{sg}.mp4"
        seconds = P.shot_seconds(shot)
        prompt = P.shot_prompt(g["plan"], shot)
        refs = [r for r in (P.ref(g, rid) for rid in shot.get("refs") or []) if r and Path(r["path"]).exists()]
        start = next((r["path"] for r in refs if r.get("use") == "start"), "")
        job, model = "", "draft"
        try:
            if s["engine"] == "higgsfield":
                model = s["video_model"]
                log(f"shot {n} of {total}: generating {seconds:.0f}s with {model} (this takes a few minutes)")
                res = higgsfield.video(model, prompt, seconds, out, log, s["aspect"], s["resolution"], start,
                                       [r["path"] for r in refs if r["path"] != start], s.get("extra_args", ""),
                                       sound=bool(s.get("keep_sound")), use_unlim=bool(s.get("use_unlim", True)))
                job = res.get("job", "")
            else:
                log(f"shot {n} of {total}: drawing the storyboard card")
                draft.video(out, n, total, shot["visual"], seconds, start or (refs[0]["path"] if refs else ""))
            info = probe.probe(out)
            thumb = out.with_suffix(".jpg")
            thumb.write_bytes(probe.still(out, min(0.6, info["duration"] / 2), width=216))
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001 - reported per shot
            msg = str(e).strip() or type(e).__name__
            with ed.lock:
                shot["error"] = msg[:300]
                P.touch(ed)
            ed.notify("gen")
            if any(f in msg for f in FATAL):
                raise RuntimeError(msg) from e
            problems.append(f"shot {n}: {msg[:160]}")
            log(f"shot {n} failed: {msg[:200]}")
            continue
        take = {"id": tid, "path": str(out), "thumb": str(thumb), "engine": s["engine"], "model": model, "sig": sg,
                "prompt": prompt, "dur": info["duration"], "has_audio": info["has_audio"], "job": job, "ts": store.now()}
        with ed.lock:
            shot.setdefault("takes", []).append(take)
            shot["pick"] = tid
            shot.pop("error", None)
            P.touch(ed)
        ed.save()
        ed.notify("gen")
        made += 1
    return made, problems


# ---------------------------------------------------------------- 3. the cut
def _mux(ed: Editor, g: dict[str, Any], n: int, shot: dict[str, Any], take: dict[str, Any], log: Log) -> tuple[Path, str]:
    """One shot as one file: the take fitted to the narration's length, with the narration on it."""
    s = g["settings"]
    voice = shot.get("voice") if P.voice_ready(shot, s) else None
    length = P.shot_seconds(shot) if (voice or not (shot.get("narration") or "").strip()) else \
        max(2.0, min(float(take["dur"]), P.shot_seconds(shot)))
    native = bool(s.get("keep_sound")) and bool(take.get("has_audio"))
    key = P.sig(take["path"], voice["path"] if voice else "", round(length, 2), native)
    out = P.folder(ed, "shots") / f"{shot['id']}_{key}.mp4"
    if out.exists() and out.stat().st_size > 0:
        return out, key
    td = max(0.1, float(take["dur"]))
    if td >= length - 0.05:
        vf = ""
    else:
        slow = min(length / td, MAX_SLOW)
        vf = f"setpts={slow:.4f}*PTS,"
        if length - td * slow > 0.03:                          # still short: hold the last frame
            vf += f"tpad=stop_mode=clone:stop_duration={length - td * slow + 0.3:.3f},"
    graph = f"[0:v]{vf}fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[v]"
    cmd = [config.ffmpeg(), "-y", "-v", "error", "-i", take["path"]]
    lead = int(P.LEAD * 1000)
    if voice:
        cmd += ["-i", voice["path"]]
        if native:
            graph += (f";[1:a]adelay={lead}:all=1,apad[n];[0:a]volume=0.2,apad[s];"
                      "[n][s]amix=inputs=2:duration=first:normalize=0[a]")
        else:
            graph += f";[1:a]adelay={lead}:all=1,apad[a]"
    elif native:
        graph += ";[0:a]apad[a]"
    cmd += ["-filter_complex", graph, "-map", "[v]"]
    if voice or native:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-t", f"{length:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-movflags", "+faststart", str(out)]
    proc = config.run(cmd)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"couldn't prepare shot {n}: " + (proc.stderr or "").strip()[-300:])
    return out, key


def _stand_in(ed: Editor, g: dict[str, Any], n: int, shot: dict[str, Any]) -> dict[str, Any]:
    """A storyboard card for a shot that has no usable take, so the cut is whole and the gap is plain to see."""
    out = P.folder(ed, "takes") / f"{shot['id']}_standin.mp4"
    refs = [r for r in (P.ref(g, rid) for rid in shot.get("refs") or []) if r and Path(r["path"]).exists()]
    draft.video(out, n, len(g["plan"]["shots"]), shot.get("visual") or shot.get("narration") or f"Shot {n}",
                P.shot_seconds(shot), refs[0]["path"] if refs else "")
    return {"id": "standin", "path": str(out), "engine": "draft", "model": "draft", "sig": "",
            "dur": probe.probe(out)["duration"], "has_audio": False}


def pick_style(g: dict[str, Any]) -> str:
    ids = [st["id"] for st in ST.list_styles()]
    for want in (g["settings"].get("style"), g["plan"].get("style"), store.load_settings().get("default_style"), "hype"):
        if want and want != "auto" and want in ids:
            return want
    return ids[0]


def assemble(ed: Editor, log: Log) -> dict[str, Any]:
    """(Re)build the generated sequence from the shots: one undo step in the editor."""
    g = P.gen(ed)
    plan, s = g["plan"], g["settings"]
    shots = plan.get("shots") or []
    if not shots:
        raise RuntimeError("There are no shots to build yet")
    log("building the cut")
    placed: list[tuple[int, dict[str, Any], str]] = []
    stand_ins = 0
    for n, shot in enumerate(shots, 1):
        check_cancel()
        take = P.picked(shot)
        if not take:
            take = _stand_in(ed, g, n, shot)
            stand_ins += 1
        path, key = _mux(ed, g, n, shot, take, log)
        mid = ed.add_media(str(path), name=f"Shot {n}", generated=True)
        voice = shot.get("voice") if P.voice_ready(shot, s) else None
        words = [{"w": w["w"], "s": round(w["s"] + P.LEAD, 3), "e": round(w["e"] + P.LEAD, 3)}
                 for w in (voice or {}).get("words") or []]
        ed.set_transcript(mid, {"source": "narration script", "language": None,
                                "duration": ed.media(mid)["duration"], "segments": T.segment(words)})
        with ed.lock:
            shot["media"], shot["mux"] = mid, key
        placed.append((n, shot, mid))
    current = {mid for _n, _s, mid in placed}
    with ed.lock:                                              # earlier versions of a shot stay (undo needs them), labelled
        for mid, m in ed.project["media"].items():
            if m.get("generated") and mid not in current and not m["name"].endswith("(earlier version)"):
                m["name"] += " (earlier version)"
            elif m.get("generated") and mid in current:
                m["name"] = m["name"].replace(" (earlier version)", "")
    with ed.lock:
        seq = next((q for q in ed.project["sequences"] if q["id"] == g.get("seq")), None)
    if seq is None:
        seq = ed.add_sequence("Generated video")
        with ed.lock:
            g["seq"] = seq["id"]
    ed.set_sequence(seq["id"])
    style = pick_style(g)
    with ed.action("Build generated video"):
        seq = ed.seq
        for tr in seq["tracks"]:
            tr["clips"] = []
        seq["markers"] = []
        seq["meta"].pop("silences_cut", None)
        main = M.main_track(seq)
        spans = []
        for n, shot, mid in placed:
            c = ed.add_media_clip(mid, track_id=main["id"])
            c["name"], c["shot"] = f"Shot {n}", shot["id"]
            spans.append((shot, c["start"], c["dur"]))
            ed.add_marker(c["start"], f"Shot {n}")
        ed.apply_style(style, cut=False, auto_fx=True, keep_music=True)
        if s.get("captions", True):
            ed.set_captions(True, style=style)
        else:
            ed.set_captions(False)
        if plan.get("hook_text"):
            ed.set_hook(plan["hook_text"], min(3.0, spans[0][2]))
        for shot, start, dur in spans:
            if shot.get("text") and not (shot is shots[0] and plan.get("hook_text")):
                ed.add_text(shot["text"], at=start + 0.25, dur=max(1.0, min(3.2, dur - 0.5)), role="gen_text")
        if s.get("music", True):
            mood = plan.get("music") or (ST.get_style(style) or {}).get("music_mood") or ""
            if mood and mood != "none" and sfxlib.pick_track(mood, seq["id"]):
                ed.set_music(mood)
        ed.set_meta(title=plan.get("title") or ed.project.get("name", ""), description=plan.get("logline") or "",
                    tags=plan.get("tags") or [])
        seq["meta"]["generated"] = True
    with ed.lock:
        ed.project["source"]["rights"] = "own"
        ed.project["status"] = "generated"
        g["built"] = {"ts": store.now(), "seconds": round(M.content_duration(ed.seq), 2), "stand_ins": stand_ins,
                      "style": style}
        P.touch(ed)
    ed.save()
    ed.notify("gen")
    log(f"cut built: {len(placed)} shots, {M.content_duration(ed.seq):.1f}s"
        + (f" ({stand_ins} storyboard stand-in(s) where a shot is missing)" if stand_ins else ""))
    return g["built"]


def make(ed: Editor, log: Log, steps: tuple[str, ...] = ("voice", "video", "cut"), only: list[str] | None = None,
         force: bool = False) -> dict[str, Any]:
    """The whole run, or any part of it."""
    started = time.time()
    out: dict[str, Any] = {"recorded": 0, "shot": 0, "problems": []}
    P.remember_settings(P.gen(ed)["settings"])
    if "voice" in steps:
        out["recorded"] = narrate(ed, log, only, force and "video" not in steps)
    if "video" in steps:
        out["shot"], out["problems"] = shoot(ed, log, only, force)
    if "cut" in steps:
        out["built"] = assemble(ed, log)
    for p in out["problems"]:
        log("PROBLEM: " + p)
    log(f"done in {time.time() - started:.0f}s")
    return out
