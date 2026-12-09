"""Training on Shorts: feed the agents short-form videos worth learning from and they write themselves a playbook.

For each example the app downloads it, MEASURES it (length, cut rate, speech pace, time to the first word,
silence, music bed, colour) and a model ANALYSES it (hook, structure, captions, pacing, sound; with frames when
the model can see). The Trainer then distils every breakdown, weighted by how well each Short performed, into:
  - a PLAYBOOK: rules the Director, Editor, Packager, Judge and Copilot read before every edit,
  - measured TARGETS (typical length, cut rate, pace),
  - an editing STYLE preset you can apply with one click.

This is in-context learning: it changes what the agents are told, not the weights of the model."""
from __future__ import annotations

import math
import shutil
import statistics
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import prompts, store
from ..config import DATA
from ..core import effects as FX
from ..core import styles as ST
from ..jobs import Cancelled, check_cancel
from ..media import fetch, probe
from ..media import transcript as T
from .base import Log, StageError, call_json, call_seeing, json_block, num, room

_SET_LOCK = threading.RLock()

ROOT = DATA / "training"
FONT_FEEL = {
    "heavy sans": ("Anton", ["Impact", "Arial Black"], 400), "condensed": ("Oswald", ["Bahnschrift", "Impact"], 700),
    "rounded": ("Poppins", ["Arial Rounded MT Bold", "Arial Black"], 900),
    "serif": ("Playfair Display", ["Georgia", "Times New Roman"], 700),
    "handwritten": ("Permanent Marker", ["Segoe Print", "Comic Sans MS"], 400),
    "pixel": ("Press Start 2P", ["Consolas", "Courier New"], 400),
}
POSITION_Y = {"top": 0.16, "upper": 0.3, "center": 0.5, "lower": 0.68, "bottom": 0.8}


# ---------------------------------------------------------------- sets
def _dir(set_id: str) -> Path:
    if not set_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("bad training set id")
    return ROOT / set_id


def list_sets() -> list[dict[str, Any]]:
    out = []
    for d in sorted(ROOT.iterdir()) if ROOT.exists() else []:
        s = store.read_json(d / "set.json")
        if s:
            out.append(s)
    return sorted(out, key=lambda s: s.get("created", ""), reverse=True)


def load_set(set_id: str) -> dict[str, Any]:
    s = store.read_json(_dir(set_id) / "set.json")
    if not s:
        raise KeyError(f"No training set {set_id}")
    return s


def save_set(s: dict[str, Any]) -> None:
    store.write_json(_dir(s["id"]) / "set.json", s)


def new_set(name: str) -> dict[str, Any]:
    s = {"id": store.new_id("ts"), "name": name or "My Shorts", "created": store.now(), "examples": [], "playbook_at": ""}
    save_set(s)
    return s


def delete_set(set_id: str) -> None:
    shutil.rmtree(_dir(set_id), ignore_errors=True)
    ST.delete_style(f"learned-{set_id}")
    if store.load_settings().get("active_playbook") == set_id:
        store.save_settings({"active_playbook": ""})


def add_examples(set_id: str, sources: list[str]) -> int:
    """Queue links or local files. Returns how many were new."""
    s = load_set(set_id)
    have = {e["source"] for e in s["examples"]}
    n = 0
    for src in sources:
        src = src.strip().strip('"')
        if src and src not in have:
            s["examples"].append({"id": store.new_id("ex"), "source": src, "status": "queued", "error": "", "title": "",
                                  "channel": "", "info": {}, "measured": {}, "breakdown": None, "weight": 1.0})
            have.add(src)
            n += 1
    save_set(s)
    return n


def remove_example(set_id: str, ex_id: str) -> None:
    with _SET_LOCK:
        s = load_set(set_id)
        s["examples"] = [e for e in s["examples"] if e["id"] != ex_id]
        save_set(s)
    shutil.rmtree(_dir(set_id) / "examples" / ex_id, ignore_errors=True)


def channel_shorts(url: str, limit: int = 15) -> list[dict[str, Any]]:
    """A channel's Shorts, best-performing first (to pick training examples from)."""
    items = fetch.list_shorts(url, max(limit * 3, 30))
    return sorted(items, key=lambda e: -(e.get("view_count") or 0))[:limit]


def _update(set_id: str, ex_id: str, **fields: Any) -> dict[str, Any] | None:
    with _SET_LOCK:
        s = load_set(set_id)
        ex = next((e for e in s["examples"] if e["id"] == ex_id), None)
        if ex is None:
            return None
        ex.update(fields)
        save_set(s)
        return ex


# ---------------------------------------------------------------- measure
def performance_weight(info: dict[str, Any]) -> float:
    """How much to trust an example: views relative to the channel's size when known, else raw views."""
    views, subs = num(info.get("view_count")), num(info.get("followers"))
    if views and subs and subs > 100:
        return round(max(0.5, min(3.0, 1.0 + math.log10(max(views / subs, 0.01)) * 0.8)), 2)
    if views:
        return round(max(0.5, min(3.0, math.log10(max(views, 10)) / 2.5)), 2)
    return 1.0


def measure(src: Path, work: Path, log: Log) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """(measurements, frames [{file, at}], words)"""
    info = probe.probe(src)
    dur = info["duration"]
    if dur < 2:
        raise StageError("That video is too short to learn from")
    log(f"measuring: {dur:.1f}s, {info['width']}x{info['height']}")
    cuts = probe.scene_cuts(src)
    silences = probe.silence_spans(src, -38, 0.4)
    silence = round(sum(e - s for s, e in silences), 1)
    words: list[dict[str, Any]] = []
    if info["has_audio"]:
        try:
            t = T.build(work, src, store.load_settings()["whisper_model"], None, log)
            words = [w for w in T.all_words(t) if not T.is_tag(w["w"])]
        except Exception as e:  # noqa: BLE001 - music-only or silent Shorts are still worth studying
            log(f"no transcript: {e}")
    speech = round(min(1.0, sum(w["e"] - w["s"] for w in words) / dur), 2) if words else 0.0
    # colour: sample a dozen frames
    cap = cv2.VideoCapture(str(src))
    vals = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        est_total = total if total > 0 else max(1, int(dur * fps))
        for k in range(12):
            check_cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(est_total * (k + 0.5) / 12))
            ok, fr = cap.read()
            if ok:
                small = cv2.resize(fr, (160, max(2, int(160 * fr.shape[0] / max(1, fr.shape[1])))))
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                vals.append((float(hsv[..., 2].mean()), float(gray.std()), float(hsv[..., 1].mean())))
    finally:
        cap.release()
    bright, contrast, sat = (np.mean(vals, axis=0) if vals else (0, 0, 0))
    fdir = work / "frames"
    fdir.mkdir(exist_ok=True)
    frames = []
    times = sorted({round(x, 2) for x in [0.2, 1.0, min(2.0, dur * 0.2)] + [dur * (0.1 + 0.85 * k / 7) for k in range(8)]})
    for k, at in enumerate(times):
        check_cancel()
        try:
            (fdir / f"f{k:02d}.jpg").write_bytes(probe.still(src, min(at, dur - 0.1), width=360))
            frames.append({"file": str(fdir / f"f{k:02d}.jpg"), "at": round(at, 1)})
        except Exception as e:  # noqa: BLE001
            log(f"frame at {at:.1f}s: {e}")
    loud = probe.loudness(src) if info["has_audio"] else {"mean_db": -99.0, "peak_db": -99.0}
    m = {"duration": round(dur, 1), "width": info["width"], "height": info["height"],
         "aspect": "vertical" if info["height"] > info["width"] * 1.2 else "horizontal" if info["width"] > info["height"] * 1.2 else "square",
         "cuts": len(cuts), "seconds_per_cut": round(dur / (len(cuts) + 1), 1), "first_cut_at": cuts[0] if cuts else None,
         "words": len(words), "words_per_second": round(len(words) / dur, 2),
         "first_words_at": round(words[0]["s"], 2) if words else None, "silence_seconds": silence,
         "silence_share": round(silence / dur, 2), "speech_share": speech,
         # sound that is neither speech nor silence for a good part of the clip: a music or sound bed
         "music_bed": bool(info["has_audio"] and (1 - speech - silence / dur) > 0.3),
         "loudness_db": loud["mean_db"], "brightness": round(bright / 255, 2), "contrast": round(contrast / 128, 2),
         "saturation": round(sat / 255, 2)}
    log(f"{m['cuts']} cuts (one every {m['seconds_per_cut']}s), {m['words_per_second']} words/s, "
        f"first word at {m['first_words_at']}s")
    return m, frames, words


# ---------------------------------------------------------------- study one example
def study(set_id: str, ex_id: str, log: Log, reanalyse: bool = False) -> dict[str, Any]:
    ex = next(e for e in load_set(set_id)["examples"] if e["id"] == ex_id)
    work = _dir(set_id) / "examples" / ex_id
    work.mkdir(parents=True, exist_ok=True)
    try:
        src_path = next((p for p in work.glob("source.*") if p.suffix.lower() in probe.VIDEO_EXTS), None)
        if src_path is None:
            _update(set_id, ex_id, status="downloading", error="")
            if ex["source"].lower().startswith(("http://", "https://")):
                info = fetch.video_info(ex["source"])
                log(f'downloading "{info.get("title")}"')
                src_path = fetch.download(ex["source"], work, store.load_settings().get("sub_lang") or "en", log, max_height=720)
                ex = _update(set_id, ex_id, title=info.get("title") or "", channel=info.get("channel") or "",
                             info={k: info.get(k) for k in ("view_count", "like_count", "comment_count", "followers",
                                                            "upload_date", "duration", "description", "tags")})
            else:
                if not Path(ex["source"]).exists():
                    raise StageError(f"{ex['source']} doesn't exist")
                src_path = work / ("source" + Path(ex["source"]).suffix.lower())
                shutil.copy2(ex["source"], src_path)
                ex = _update(set_id, ex_id, title=Path(ex["source"]).stem)
        if not ex.get("measured") or reanalyse is False and not ex.get("frames"):
            _update(set_id, ex_id, status="measuring")
            m, frames, words = measure(src_path, work, log)
            ex = _update(set_id, ex_id, measured=m, frames=frames, weight=performance_weight(ex.get("info") or {}),
                         transcript=" ".join(f'({w["s"]:.1f}) {w["w"]}' for w in words)[:5000],
                         first_words=" ".join(w["w"] for w in words[:14]))
        _update(set_id, ex_id, status="analysing")
        breakdown, saw = analyse(ex, log)
        return _update(set_id, ex_id, status="studied", breakdown=breakdown, saw_frames=saw, studied_at=store.now()) or ex
    except Cancelled:
        _update(set_id, ex_id, status="pending", error="")
        raise
    except Exception as e:
        _update(set_id, ex_id, status="error", error=str(e)[:300])
        raise


def analyse(ex: dict[str, Any], log: Log) -> tuple[dict[str, Any], bool]:
    frames, times = [], []
    for f in ex.get("frames") or []:
        try:
            frames.append(Path(f["file"]).read_bytes())
            times.append(f["at"])
        except OSError:
            pass
    info = ex.get("info") or {}
    facts = {"title": ex.get("title"), "channel": ex.get("channel"), "measured": ex.get("measured"),
             "performance": {k: info.get(k) for k in ("view_count", "like_count", "comment_count", "followers") if info.get(k)},
             "first_words": ex.get("first_words", ""), "transcript": ex.get("transcript", "") or "(no speech)"}

    def user(seeing: bool) -> str:
        return ((f"{len(frames)} frames are attached, in order, taken at these seconds: {times}. The first three show "
                 "the opening.\n\n" if seeing else "You cannot see this video: work from the measurements and transcript.\n\n")
                + f"THE SHORT\n{json_block(facts)}\n\nEDITING STYLES THE TEAM HAS\n{ST.catalog_for_agents()}\n\n"
                + prompts.ANALYST_FORMAT)

    def validate(d: dict) -> dict:
        if not isinstance(d.get("rules"), list) or not d["rules"]:
            raise ValueError("'rules' must be a list of editing rules")
        d["rules"] = [str(r) for r in d["rules"]][:10]
        return d

    return call_seeing("analyst", prompts.ANALYST_SYSTEM, user, validate, log, frames)


# ---------------------------------------------------------------- the playbook
def _median(vals: list[Any], nd: int = 1) -> float | None:
    vals = [float(v) for v in vals if v is not None]
    return round(statistics.median(vals), nd) if vals else None


def targets(examples: list[dict[str, Any]]) -> dict[str, Any]:
    ms = [e["measured"] for e in examples if e.get("measured")]
    return {"duration": _median([m.get("duration") for m in ms]),
            "seconds_per_cut": _median([m.get("seconds_per_cut") for m in ms]),
            "words_per_second": _median([m.get("words_per_second") for m in ms], 2),
            "first_words_at": _median([m.get("first_words_at") for m in ms], 2),
            "silence_share": _median([m.get("silence_share") for m in ms], 2),
            "music_bed_share": round(sum(1 for m in ms if m.get("music_bed")) / len(ms), 2) if ms else None,
            "saturation": _median([m.get("saturation") for m in ms], 2),
            "contrast": _median([m.get("contrast") for m in ms], 2)}


def build_playbook(set_id: str, log: Log) -> dict[str, Any]:
    s = load_set(set_id)
    studied = [e for e in s["examples"] if e.get("status") == "studied" and e.get("breakdown")]
    if not studied:
        raise StageError("Study at least one Short first")
    tg = targets(studied)
    tail = (f"EDITING STYLES THE TEAM HAS\n{ST.catalog_for_agents(short=True)}\n\nCOLOUR LOOKS\n"
            + ", ".join(FX.LOOKS) + f"\n\n{prompts.TRAINER_FORMAT}")
    space = room("trainer", prompts.TRAINER_SYSTEM, tail) - 600
    ranked = sorted(studied, key=lambda e: -e.get("weight", 1.0))

    def item(e: dict[str, Any], full: bool) -> dict[str, Any]:
        b = e["breakdown"]
        if not full:                                       # the short form: just what the playbook is built from
            b = {k: b.get(k) for k in ("format", "hook", "pacing", "captions", "rules", "closest_style") if b.get(k)}
        return {"title": (e.get("title") or "")[:60], "weight": e.get("weight", 1.0), "measured": {k: e["measured"].get(k) for k in
                ("duration", "seconds_per_cut", "words_per_second", "first_words_at", "silence_share", "music_bed")},
                "breakdown": b}

    items = [item(e, True) for e in ranked]
    if sum(len(str(x)) for x in items) > space:            # too much for this model's window: shorter breakdowns,
        items = [item(e, False) for e in ranked]           # then the best-performing examples that fit
        fits, used = [], 0
        for x in items:
            used += len(str(x)) + 40
            if fits and used > space:
                break
            fits.append(x)
        if len(fits) < len(items):
            log(f"trainer: using the {len(fits)} best-performing of {len(items)} breakdowns (what fits this model's context window)")
        items = fits
    user = f"TRAINING EXAMPLES ({len(items)})\n{json_block({'examples': items, 'averages': tg})}\n\n{tail}"

    def validate(d: dict) -> dict:
        if not isinstance(d.get("rules"), dict) or not any(d["rules"].values()):
            raise ValueError("'rules' must be an object of rule lists")
        d["rules"] = {k: [str(r) for r in v][:6] for k, v in d["rules"].items() if isinstance(v, list)}
        if not isinstance(d.get("style"), dict):
            d["style"] = {}
        return d

    log(f"trainer: distilling {len(items)} breakdown(s) into a playbook")
    pb = call_json("trainer", prompts.TRAINER_SYSTEM, user, validate, log)
    pb.update(id=set_id, examples=len(studied), targets=tg, built_at=store.now(), set_name=s["name"])
    style = style_from_playbook(set_id, pb, tg)
    pb["style_id"] = style["id"]
    store.write_json(_dir(set_id) / "playbook.json", pb)
    s["playbook_at"] = pb["built_at"]
    save_set(s)
    store.save_settings({"active_playbook": set_id})
    log(f"playbook \"{pb.get('name')}\" is now active, and the style \"{style['name']}\" was added to Styles")
    return pb


def style_from_playbook(set_id: str, pb: dict[str, Any], tg: dict[str, Any]) -> dict[str, Any]:
    """Turn the playbook's style block into a real editing-style preset."""
    sd = pb.get("style") or {}
    base = ST.get_style(sd.get("base")) or ST.get_style("hype")
    style = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items() if k != "builtin"}
    cap, hook = dict(style.get("captions") or {}), dict(style.get("hook") or {})
    font, fallback, weight = FONT_FEEL.get(str(sd.get("font_feel", "")).lower(), (cap.get("font"), cap.get("fallback") or [], cap.get("weight", 700)))
    for block in (cap, hook):
        block.update(font=font, fallback=list(fallback), weight=weight)
    if sd.get("caption_mode") in ("pop", "karaoke", "box", "word", "typewriter", "plain"):
        cap["mode"] = sd["caption_mode"]
    cap["upper"] = hook["upper"] = str(sd.get("caption_case", "upper")).lower().startswith("upper")
    cap["per_page"] = int(max(1, min(7, num(sd.get("words_per_screen")) or cap.get("per_page", 3))))
    cap["y"] = POSITION_Y.get(str(sd.get("caption_position", "")).lower(), cap.get("y", 0.68))
    if str(sd.get("text_color", "")).startswith("#"):
        cap["color"] = sd["text_color"]
    if str(sd.get("highlight_color", "")).startswith("#"):
        cap["active_color"] = cap["emphasis_color"] = cap["box_color"] = sd["highlight_color"]
    pace = dict(style.get("pacing") or {})
    pace["cut_silences"] = bool(sd.get("cut_silences", pace.get("cut_silences", True)))
    pe = num(sd.get("punch_every_seconds"))
    pace["punch_every"] = float(pe) if pe is not None else pace.get("punch_every", 0.0)
    pace["slow_zoom"] = bool(sd.get("slow_zoom", pace.get("slow_zoom", False)))
    if sd.get("transition") in FX.TRANSITIONS:
        pace["transition"] = sd["transition"]
    if tg.get("silence_share") is not None:            # tighter Shorts in the set -> cut shorter pauses
        pace["min_gap"] = 0.3 if tg["silence_share"] < 0.05 else 0.45 if tg["silence_share"] < 0.12 else 0.6
    extras = dict(style.get("extras") or {})
    if sd.get("progress_bar"):
        extras["progress_bar"] = cap.get("active_color", "#FFE600")
    else:
        extras.pop("progress_bar", None)
    mood = str(sd.get("music_mood") or "none")
    style.update(id=f"learned-{set_id}", name=f"Learned: {pb.get('name') or 'my Shorts'}"[:40],
                 desc=(pb.get("summary") or "Learned from your training Shorts.")[:200], captions=cap, hook=hook,
                 look=sd["look"] if sd.get("look") in FX.LOOKS else style.get("look", "none"),
                 framing=sd["framing"] if sd.get("framing") in ("fill", "fit") else style.get("framing", "fill"),
                 pacing=pace, extras=extras, music_mood=None if mood == "none" else mood,
                 notes=pb.get("editor_notes", ""), learned=True)
    store.write_json(ST.STYLE_DIR / f"{style['id']}.json", style)
    return style


def playbook(set_id: str) -> dict[str, Any] | None:
    return store.read_json(_dir(set_id) / "playbook.json")


def playbook_text(pb: dict[str, Any]) -> str:
    """The playbook as readable text (shown in the Train tab; editable there)."""
    lines = [f"# {pb.get('name', 'Playbook')}", "", pb.get("summary", ""), ""]
    for key, rules in (pb.get("rules") or {}).items():
        lines.append(f"## {key.replace('_', ' ').title()}")
        lines += [f"- {r}" for r in rules]
        lines.append("")
    for key, title in (("director_notes", "Director"), ("editor_notes", "Editor"), ("packager_notes", "Packager"),
                       ("judge_notes", "Judge")):
        if pb.get(key):
            lines += [f"## Notes for the {title}", pb[key], ""]
    return "\n".join(lines).strip()


def parse_playbook_text(pb: dict[str, Any], text: str) -> dict[str, Any]:
    """Read edits made to the readable playbook back into its fields."""
    rules: dict[str, list[str]] = {}
    notes: dict[str, str] = {}
    section, kind, summary = "", "", []
    names = {"director": "director_notes", "editor": "editor_notes", "packager": "packager_notes", "judge": "judge_notes"}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("# "):
            pb["name"] = line[2:].strip()
        elif line.startswith("## "):
            head = line[3:].strip().lower()
            if head.startswith("notes for the "):
                kind, section = "note", names.get(head.replace("notes for the ", ""), "")
            else:
                kind, section = "rules", head.replace(" ", "_")
                rules.setdefault(section, [])
        elif line.startswith("- ") and kind == "rules":
            rules[section].append(line[2:].strip())
        elif line and kind == "note" and section:
            notes[section] = (notes.get(section, "") + " " + line).strip()
        elif line and not kind:
            summary.append(line)
    if rules:
        pb["rules"] = rules
    pb.update(notes)
    if summary:
        pb["summary"] = " ".join(summary)
    return pb


def save_playbook(set_id: str, pb: dict[str, Any]) -> None:
    store.write_json(_dir(set_id) / "playbook.json", pb)
