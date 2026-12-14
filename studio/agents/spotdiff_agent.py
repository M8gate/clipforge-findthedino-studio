"""AI Puzzle Director agent & native ClipForge Studio multi-track timeline builder for Spot-the-Difference Shorts."""
from __future__ import annotations

import copy
import inspect
import random
from pathlib import Path
from typing import Any, Callable

from .. import llm, store
from ..core import model as M
from ..core import seekfind as SF
from ..core import spotdiff as SD
from ..core import styles as ST
from ..jobs import check_cancel
from ..media import probe, sfx as sfxlib
from .base import Log, call_json, call_seeing, profile_for

DIRECTOR_SYSTEM = """You are a viral short-form Spot-the-Difference Creative Director for YouTube Shorts, TikTok, and Reels.
Given a puzzle scene, difficulty level, number of differences, and (when attached) a stacked collage of Image A (top) and
Image B (bottom, with numbered red circles showing the exact differences), write razor-sharp, scroll-stopping copy.

Rules:
- Hook banner: 4 to 7 punchy words ALL CAPS (e.g. "ONLY 2% SPOT ALL 3", "98% MISS DIFFERENCE #3").
- Center divider badge: 2 to 4 short words (e.g. "FIND 3 DIFFERENCES").
- Each difference description: 3 to 7 clear, concrete words describing what actually changed (no fluff).
- Outro CTA: short comment-bait question (e.g. "HOW MANY DID YOU FIND? 👇").
- Keep everything concise so it fits cleanly on a phone screen without clutter.

Return ONLY valid JSON:
{
  "hook": "ONLY 2% SPOT ALL 3",
  "divider_text": "FIND 3 DIFFERENCES",
  "reveal_header": "ANSWERS REVEALED!",
  "outro_cta": "COMMENT YOUR SCORE 👇",
  "teaser": "LOOK CLOSELY BEFORE TIME RUNS OUT",
  "differences": ["short desc for #1", "short desc for #2", "..."],
  "narration_hook": "Can you spot all 3 differences before the timer hits zero?",
  "narration_outro": "Did you get all three? Drop your score in the comments!",
  "title": "Only 2% Spot All 3 Differences! Can You?",
  "description": "Test your eyes on this spot the difference challenge. Comment how many you found before the reveal!",
  "tags": ["spotthedifference", "puzzle", "brainteaser", "shorts", "challenge"]
}"""


def _fallback_copy(puzzle: dict[str, Any], countdown: int) -> dict[str, Any]:
    """Crisp, varied, zero-dependency copy when on Mock or if the model is unavailable."""
    diffs = puzzle.get("differences") or []
    n = max(1, len(diffs))
    diff_lvl = puzzle.get("difficulty", "medium")
    scene_name = puzzle.get("scene_name") or "Visual Puzzle"
    rng = random.Random(puzzle.get("seed", 42))

    hooks_by_diff = {
        "easy": [f"SPOT ALL {n} IN {countdown} SECONDS!", f"WARM-UP: FIND ALL {n} CHANGES"],
        "medium": [f"ONLY 5% SPOT ALL {n} IN {countdown}s", f"CAN YOU FIND ALL {n} DIFFERENCES?"],
        "hard": [f"98% MISS DIFFERENCE #{n}!", f"ONLY 1% SPOT ALL {n} BEFORE 0"],
        "impossible": [f"IMPOSSIBLE MODE: FIND ALL {n}!", f"99% FAIL THIS {countdown}s TEST"],
    }
    outros = [
        f"DID YOU GET {n}/{n}? COMMENT!",
        f"DROP YOUR SCORE (0–{n}) BELOW!",
        f"WHICH ONE STUMPED YOU? COMMENT!",
    ]
    teasers = [
        f"LOOK CLOSELY · {n} HIDDEN CHANGES",
        "EYES ON BOTH PANELS…",
        f"MOST PEOPLE MISS #{n}…",
    ]
    hook = rng.choice(hooks_by_diff.get(diff_lvl, hooks_by_diff["medium"]))
    outro = rng.choice(outros)
    teaser = rng.choice(teasers)
    descs = [d.get("desc") or f"Hidden difference #{d['index']}" for d in diffs]
    return {
        "hook": hook,
        "divider_text": f"FIND {n} DIFFERENCE" + ("S" if n != 1 else ""),
        "reveal_header": "ANSWERS REVEALED!",
        "outro_cta": outro,
        "teaser": teaser,
        "differences": descs,
        "narration_hook": f"Can you spot all {n} differences in {countdown} seconds? Look closely.",
        "narration_outro": f"Time's up! How many out of {n} did you spot? Comment your score!",
        "title": f"{hook.title()} — {scene_name}",
        "description": f"Spot all {n} differences in this {diff_lvl} {scene_name} challenge before the {countdown}-second timer runs out!\n\nComment your score below.\n\n#spotthedifference #brainteaser #shorts",
        "tags": ["spotthedifference", "brainteaser", "visualpuzzle", "challenge", "shorts", diff_lvl],
    }


def _validate_director(d: dict[str, Any], n: int) -> dict[str, Any]:
    if not isinstance(d, dict) or not d.get("hook"):
        raise ValueError("director reply needs a hook")
    out = dict(d)
    out["hook"] = str(d.get("hook", "")).strip()[:64]
    out["divider_text"] = str(d.get("divider_text") or f"FIND {n} DIFFERENCES").strip()[:36]
    out["reveal_header"] = str(d.get("reveal_header") or "ANSWERS REVEALED!").strip()[:36]
    out["outro_cta"] = str(d.get("outro_cta") or f"COMMENT YOUR SCORE (0–{n})!").strip()[:56]
    out["teaser"] = str(d.get("teaser") or f"LOOK CLOSELY · {n} CHANGES").strip()[:56]
    raw_diffs = d.get("differences") if isinstance(d.get("differences"), list) else []
    out["differences"] = [str(x).strip()[:64] for x in raw_diffs if str(x).strip()]
    out["tags"] = [str(t).strip().lstrip("#") for t in (d.get("tags") or []) if str(t).strip()][:12]
    return out


MUTATION_PLANNER_SYSTEM = """You are a Spot-the-Difference visual editor planning realistic object ADDITIONS and DELETIONS on a photo.
You are shown the photo with subtle normalized 0.0-1.0 coordinate ticks along the top (x) and left (y) edges.

Pick discrete, self-contained foreground objects that sit cleanly against a smooth or repeating surface (like a sky, desk,
road, wall, grass, water, shelf, or table):
1. `delete`: 2 to 4 small-to-medium objects that can be cleanly erased (NOT huge central subjects, faces, or busy overlapping clutter).
   Give tight normalized bounding boxes `[x0, y0, x1, y1]` and a short concrete label (e.g. "The coffee cup", "The street lamp").
2. `add`: 2 to 3 small objects already in the image (`src_box: [x0, y0, x1, y1]`) plus a believable empty spot nearby (`dst_xy: [x, y]`)
   on the same kind of surface where a second copy looks completely natural (e.g. an extra bird in the sky, extra mug on the desk,
   extra road stripe, extra lamp, extra flower). Keep `dst_xy` at least 0.22 away from `src_box` and from all `delete` boxes.

Return ONLY valid JSON:
{
  "delete": [{"label": "The flying drone", "box": [0.24, 0.13, 0.32, 0.20]}],
  "add": [{"label": "A second yellow taxi", "src_box": [0.58, 0.78, 0.72, 0.88], "dst_xy": [0.22, 0.83]}]
}"""


def _validate_mutation_plan(d: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise ValueError("mutation plan must be an object")
    out: dict[str, list[dict[str, Any]]] = {"delete": [], "add": []}
    for it in (d.get("delete") or []):
        if isinstance(it, dict) and isinstance(it.get("box"), list) and len(it["box"]) == 4:
            out["delete"].append({"label": str(it.get("label") or "An object")[:42], "box": [float(x) for x in it["box"]]})
    for it in (d.get("add") or []):
        if isinstance(it, dict) and isinstance(it.get("src_box"), list) and len(it["src_box"]) == 4:
            dst = it.get("dst_xy") if isinstance(it.get("dst_xy"), list) and len(it["dst_xy"]) == 2 else []
            out["add"].append({
                "label": str(it.get("label") or "An extra object")[:42],
                "src_box": [float(x) for x in it["src_box"]],
                "dst_xy": [float(x) for x in dst],
            })
    return out


def plan_photo_mutations(source_path: str | Path, count: int, log: Log, project_id: str = "") -> dict[str, Any] | None:
    """Ask the Vision Director model to locate the best real objects to DELETE and ADD on a user photo."""
    prof = profile_for("director")
    if prof.get("provider") == "mock" or not llm.can_see(prof):
        return None
    try:
        bgr = SD.crop_to_panel(SD._read_bgr(source_path), SD.PANEL_W, SD.PANEL_H)
        ref_jpg = SD.make_grid_reference(bgr)
        if not ref_jpg:
            return None
        log(f"vision planner ({prof.get('label')}): spotting best objects to add & delete…")
        return call_seeing(
            "director",
            MUTATION_PLANNER_SYSTEM,
            f"We need {count} crisp, well-separated differences combining real object DELETIONS and ADDITIONS. Return ONLY JSON.",
            [(0.0, ref_jpg)],
            _validate_mutation_plan,
            log,
            project_id=project_id,
        )
    except Exception as ex:  # noqa: BLE001
        log(f"vision planner skipped ({ex})")
        return None


def direct_puzzle(
    puzzle: dict[str, Any],
    countdown: int,
    log: Log,
    use_ai: bool = True,
    notes: str = "",
    project_id: str = "",
) -> dict[str, Any]:
    """Use the configured Director model (vision-enabled when available) to write viral copy & diff descriptions."""
    fallback = _fallback_copy(puzzle, countdown)
    if not use_ai:
        return fallback
    prof = profile_for("director")
    if prof.get("provider") == "mock":
        log("puzzle director: using built-in copy templates (pick a real model in Settings for AI vision copy)")
        return fallback

    diffs = puzzle.get("differences") or []
    n = max(1, len(diffs))
    diff_lines = "\n".join(
        f"#{d['index']} at (x={d['u']:.2f}, y={d['v']:.2f}) hint: {d.get('desc', 'visual change')}"
        for d in diffs
    )
    user_prompt = (
        f"SCENE: {puzzle.get('scene_name', 'Puzzle')}\n"
        f"MODE: {puzzle.get('mode')}\n"
        f"DIFFICULTY: {puzzle.get('difficulty', 'medium')}\n"
        f"COUNTDOWN: {countdown} seconds\n"
        f"DIFFERENCES ({n}):\n{diff_lines}\n"
        + (f"\nCREATOR NOTES: {notes}\n" if notes else "")
        + "\nReturn ONLY the JSON object."
    )
    try:
        if llm.can_see(prof):
            log(f"puzzle director ({prof.get('label')}): inspecting Image A & B with vision…")
            collage = SD.make_diff_collage(puzzle["image_a"], puzzle["image_b"], diffs)
            frames = [(0.0, collage)] if collage else []
            data = call_seeing(
                "director", DIRECTOR_SYSTEM, user_prompt, frames,
                lambda obj: _validate_director(obj, n), log, project_id=project_id,
            )
        else:
            log(f"puzzle director ({prof.get('label')}): writing hook, reveal lines & metadata…")
            data = call_json(
                "director", DIRECTOR_SYSTEM, user_prompt,
                lambda obj: _validate_director(obj, n), log, project_id=project_id,
            )
    except Exception as ex:  # noqa: BLE001
        log(f"puzzle director fallback ({ex})")
        return fallback

    merged = {**fallback, **{k: v for k, v in data.items() if v}}
    # Ensure we always have exact count of difference descriptions
    descs = list(merged.get("differences") or [])
    while len(descs) < n:
        descs.append(fallback["differences"][len(descs)])
    merged["differences"] = descs[:n]
    return merged


# ---------------------------------------------------------------- Media & Audio helpers
def _add_image_media(project: dict[str, Any], path: str | Path, name: str = "") -> str:
    p = Path(path)
    mid = store.new_id("m")
    import cv2
    import numpy as np

    raw = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = raw.shape[:2] if raw is not None else (SD.PANEL_H, SD.PANEL_W)
    project["media"][mid] = {
        "id": mid,
        "name": name or p.name,
        "path": str(p),
        "kind": "image",
        "duration": 60.0,
        "width": int(w),
        "height": int(h),
        "fps": 30.0,
        "has_audio": False,
        "proxy": "",
        "transcript": "",
    }
    return mid


def _add_audio_media(project: dict[str, Any], path: str | Path, name: str = "") -> tuple[str, float]:
    p = Path(path)
    info = probe.probe(p)
    dur = max(0.05, float(info.get("duration") or 0.5))
    mid = store.new_id("m")
    project["media"][mid] = {
        "id": mid,
        "name": name or p.name,
        "path": str(p),
        "kind": "audio",
        "duration": dur,
        "width": 0,
        "height": 0,
        "fps": 30.0,
        "has_audio": True,
        "proxy": "",
        "transcript": "",
    }
    return mid, dur


_MY_SFX_KEYWORDS: dict[str, tuple[str, ...]] = {
    "pop": ("click", "pop", "tap", "snap", "blop", "bubble", "button"),
    "zoom_swoosh": ("woosh", "whoosh", "swoosh", "swish", "zoom", "swipe", "sweep"),
    "time_up": ("boom", "bong", "bruh", "flash", "thud", "slam", "impact", "gong", "bell", "buzzer", "horn", "alarm", "vine"),
    "reveal_chime": ("ding", "chime", "sparkle", "magic", "correct", "win", "ping", "coin", "shine"),
    "dino_squeak": ("squeak", "chirp", "cute", "boing", "ding", "bruh", "flash", "wow"),
    "fanfare": ("fanfare", "victory", "cheer", "applause", "tada", "ta_da", "ding", "bong", "boom", "win"),
    "tick": ("tick", "clock"),
    "countdown_beep": ("countdown", "beep"),
    "riser": ("riser", "swell", "build"),
}
_REPEAT_CUES = {"tick", "countdown_beep"}


class _ShuffledCycle:
    """Cycles through items in shuffled order without replacement until exhausted, avoiding consecutive repeats."""

    def __init__(self, items: list[str], rng: random.Random) -> None:
        self._items = list(dict.fromkeys(items))
        if not self._items:
            raise ValueError("Shuffled cycle requires at least one item")
        self._rng = rng
        self._bag: list[str] = []
        self._last: str | None = None

    def next(self) -> str:
        if not self._bag:
            self._bag = list(self._items)
            self._rng.shuffle(self._bag)
            if self._last is not None and len(self._bag) > 1 and self._bag[-1] == self._last:
                swap_i = self._rng.randrange(0, len(self._bag) - 1)
                self._bag[-1], self._bag[swap_i] = self._bag[swap_i], self._bag[-1]
        item = self._bag.pop()
        self._last = item
        return item


def _normalize_scene_pool(raw_pool: Any, default_scenes: list[tuple[str, str]]) -> list[str]:
    if isinstance(raw_pool, (list, tuple)) and raw_pool:
        out: list[str] = []
        for item in raw_pool:
            sid = item[0] if isinstance(item, (list, tuple)) and item else item
            if isinstance(sid, str) and sid and sid != "__random__" and sid not in out:
                out.append(sid)
        if out:
            return out
    return [k for k, _ in default_scenes]


def _user_sfx_entries() -> list[dict[str, Any]]:
    return [
        e for e in sfxlib.all_sounds()
        if e.get("kind") == "sfx"
        and not e.get("builtin")
        and e.get("name") not in sfxlib.GENERATED
        and Path(e["path"]).exists()
    ]


def _resolve_sfx_name(
    cue: str,
    sfx_pack: str,
    user_sfx: list[dict[str, Any]],
    rng: random.Random,
    used_names: set[str],
    sticky_map: dict[str, str],
) -> str:
    # The user's own sounds are used for the "my_sfx" pack, and to stand in for a built-in they removed.
    if not user_sfx or (sfx_pack != "my_sfx" and sfxlib.sound(cue) is not None):
        return cue
    if cue in _REPEAT_CUES and cue in sticky_map:
        return sticky_map[cue]
    keywords = _MY_SFX_KEYWORDS.get(cue, ())
    if not keywords:
        return cue
    matches: list[dict[str, Any]] = []
    for e in user_sfx:
        dur = float(e.get("dur") or 0.0)
        if cue in _REPEAT_CUES and dur > 0.65:
            continue
        if cue == "pop" and dur > 1.2:
            continue
        text = f"{e.get('name', '')} {Path(e['path']).stem}".lower()
        if not e.get("auto_desc", True):
            text = f"{text} {e.get('desc', '')}".lower()
        if any(kw in text for kw in keywords):
            matches.append(e)
    if not matches:
        if cue in _REPEAT_CUES:
            sticky_map[cue] = cue
        return cue
    fresh = [e for e in matches if e["name"] not in used_names]
    pick = rng.choice(fresh or matches)
    chosen = str(pick["name"])
    if cue in _REPEAT_CUES:
        sticky_map[cue] = chosen
    else:
        used_names.add(chosen)
    return chosen


def _add_sfx_by_name(project: dict[str, Any], sfx_track: dict[str, Any], name: str, at: float, volume: float = 0.75) -> None:
    entry = sfxlib.sound(name)
    if not entry or not Path(entry["path"]).exists():
        return
    # Reuse media item if already registered for same path
    existing = next((m for m in project["media"].values() if m.get("path") == entry["path"]), None)
    if existing:
        mid, dur = existing["id"], float(existing["duration"])
    else:
        mid, dur = _add_audio_media(project, entry["path"], name=entry["name"])
    clip_dur = min(dur, 3.5) if dur > 4.0 else dur
    fade_out = 0.25 if dur > 4.0 else 0.0
    sfx_track["clips"].append(
        M.audio_clip(mid, max(0.0, at), 0.0, clip_dur, volume=volume, role="sfx", name=entry["name"], afade_out=fade_out)
    )


def _is_user_music(entry: dict[str, Any]) -> bool:
    return (
        entry.get("kind") == "music"
        and not entry.get("builtin")
        and not str(entry.get("name") or "").startswith("bg_")
    )


def _maybe_add_music(
    project: dict[str, Any],
    music_track: dict[str, Any],
    total_dur: float,
    mood: str,
    rng: random.Random | None = None,
    exclude_paths: set[str] | None = None,
) -> str | None:
    if not mood or mood == "none":
        return None
    all_sounds = sfxlib.all_sounds()
    tracks = [e for e in all_sounds if e.get("kind") == "music" and Path(e["path"]).exists()]
    if not tracks and not mood.startswith("track:"):
        return None

    picker = rng if rng is not None else random
    pick: dict[str, Any] | None = None

    if mood.startswith("track:"):
        target = mood[len("track:"):].strip()
        if not target:
            return None
        t_low = target.lower()
        existing_all = [e for e in all_sounds if Path(e["path"]).exists()]
        pick = (
            next(
                (e for e in existing_all if e.get("name") == target or (e.get("id") is not None and str(e.get("id")) == target)),
                None,
            )
            or next(
                (
                    e for e in existing_all
                    if str(e.get("name") or "").lower() == t_low
                    or (e.get("id") is not None and str(e.get("id")).lower() == t_low)
                ),
                None,
            )
            or next((e for e in existing_all if Path(e["path"]).stem.lower() == t_low), None)
        )
        if not pick:
            return None
    else:
        if mood == "__my_random__":
            my_tracks = [e for e in tracks if _is_user_music(e)]
            pool = my_tracks or tracks
        elif mood == "__all_random__":
            pool = tracks
        else:
            exact = [e for e in tracks if (e.get("mood") or "").lower() == mood.lower()]
            pool = exact or tracks

        if exclude_paths:
            excl = {str(Path(p)).lower() for p in exclude_paths}
            unseen = [e for e in pool if str(Path(e["path"])).lower() not in excl]
            if unseen:
                pool = unseen
        pick = picker.choice(pool)

    existing_media = next((m for m in project["media"].values() if m.get("path") == pick["path"]), None)
    if existing_media:
        mid, dur = existing_media["id"], float(existing_media["duration"])
    else:
        mid, dur = _add_audio_media(project, pick["path"], name=pick["name"])
    if dur <= 0.2:
        return None

    if _is_user_music(pick):
        vol = min(0.28, float(pick.get("volume") or 0.24))
    else:
        vol = min(0.32, float(pick.get("volume") or 0.22))

    # Smart energetic start offset for long songs so Shorts immediately hit the groove/drop
    if dur > total_dur + 12.0:
        headroom = dur - total_dur
        lo = max(12.0, headroom * 0.15)
        hi = max(lo, min(headroom - 2.0, max(45.0, headroom * 0.45)))
        hi = min(hi, max(0.0, headroom - 0.5))
        lo = min(lo, hi)
        offset_rng = rng if rng is not None else random.Random(f"{pick['name']}:{round(total_dur, 2)}")
        src_in = round(offset_rng.uniform(lo, hi), 2)
        clip = M.audio_clip(
            mid, 0.0, src_in, total_dur, volume=vol, role="music", duck=True, name=pick["name"],
            afade_in=0.45,
            afade_out=0.95,
        )
        music_track["clips"].append(clip)
        return str(pick["path"])

    pos = 0.0
    loops = 0
    while pos < total_dur and loops < 20:
        chunk = min(dur, total_dur - pos)
        clip = M.audio_clip(
            mid, pos, 0.0, chunk, volume=vol, role="music", duck=True, name=pick["name"],
            afade_in=0.45 if pos == 0.0 else 0.0,
            afade_out=0.95 if pos + chunk >= total_dur - 0.05 else 0.0,
        )
        music_track["clips"].append(clip)
        pos += chunk
        loops += 1
    return str(pick["path"])


# ---------------------------------------------------------------- Native Sequence Assembler
def build_spotdiff_sequence(
    project: dict[str, Any],
    puzzle: dict[str, Any],
    copy_data: dict[str, Any],
    out_dir: Path,
    log: Log,
    *,
    theme_id: str = "arcade_midnight",
    countdown: int = 8,
    reveal_per_diff: float = 1.65,
    outro_dur: float = 2.4,
    with_voice: bool = False,
    voice_engine: str = "windows",
    voice_name: str = "",
    tts_variant: str = "elevenlabs",
    music_mood: str = "upbeat",
    sfx_pack: str = "gameshow",
    seq_name: str = "",
    rng: random.Random | None = None,
    used_music_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Assemble a full multi-track ClipForge Studio Sequence for one Spot-the-Difference Short."""
    check_cancel()
    sfxlib.ensure_sfx()
    sfxlib.invalidate_cache()

    seq_rng = rng if rng is not None else random.Random(puzzle.get("seed"))
    if theme_id == "__random__":
        theme_id = seq_rng.choice(list(SD.THEMES.keys()))
    th = SD.THEMES.get(theme_id, SD.THEMES["arcade_midnight"])
    diffs = puzzle.get("differences") or []
    n = len(diffs)
    countdown = max(3, min(20, int(countdown)))

    # Timeline timing map (designed for 100%+ short-form retention)
    t_intro = 0.65                                         # snappy hook pop before timer starts
    t_reveal = round(t_intro + countdown, 3)               # timer hits 0 -> flash + answers
    t_outro = round(t_reveal + max(1, n) * reveal_per_diff + 0.65, 3)
    total_dur = round(t_outro + outro_dur, 3)

    # Render theme backdrop PNG
    bg_path = SD.render_backdrop(out_dir / f"backdrop_{theme_id}.png", theme_id)
    mid_bg = _add_image_media(project, bg_path, "Backdrop")
    mid_a = _add_image_media(project, puzzle["image_a"], "Image A (Original)")
    mid_b = _add_image_media(project, puzzle["image_b"], "Image B (Spot Diff)")

    seq = M.new_sequence(seq_name or f"Spot Diff · {puzzle.get('scene_name', 'Puzzle')}")
    # Ensure dedicated video layers: Panel B (above), Panel A (middle), Main (Backdrop)
    titles_tr = M.track_named(seq, "text", "Titles")
    captions_tr = M.track_named(seq, "text", "Captions")
    fx_tr = M.track_named(seq, "fx", "Effects")
    panel_b_tr = M.track_named(seq, "video", "Overlay")
    panel_b_tr["name"] = "Panel B"
    panel_a_tr = M.new_track("video", "Panel A")
    main_tr = M.main_track(seq)
    idx_main = seq["tracks"].index(main_tr)
    seq["tracks"].insert(idx_main, panel_a_tr)
    music_tr = M.track_named(seq, "audio", "Music")
    sfx_tr = M.track_named(seq, "audio", "SFX")

    # 1. Backdrop + Image A (top) + Image B (bottom)
    main_tr["clips"].append(M.video_clip(mid_bg, 0.0, 0.0, total_dur, kind="image", fit="fill", name="Studio Backdrop"))
    panel_a_tr["clips"].append(
        M.video_clip(mid_a, 0.0, 0.0, total_dur, kind="image", fit="fill", region=list(SD.LAYOUT["top"]),
                     fade_in=0.22, name="Image A")
    )
    panel_b_tr["clips"].append(
        M.video_clip(mid_b, 0.0, 0.0, total_dur, kind="image", fit="fill", region=list(SD.LAYOUT["bottom"]),
                     fade_in=0.28, name="Image B")
    )

    # 2. Native Studio Overlays (split_frame, progress_bar, countdown_badge, flash, callout_rings, confetti)
    fx_tr["clips"].append(M.fx_clip(
        "split_frame", 0.0, t_reveal, {
            "color": th["accent"], "color2": th["accent2"], "bg_color": th["bg_mid"],
            "label_a": "A", "label_b": "B",
            "divider_text": copy_data["divider_text"],
            "divider_x": 0.42,
            "top": list(SD.LAYOUT["top"]), "bottom": list(SD.LAYOUT["bottom"]),
        },
    ))
    fx_tr["clips"].append(M.fx_clip(
        "split_frame", t_reveal, max(0.5, total_dur - t_reveal), {
            "color": th["accent"], "color2": th["accent2"], "bg_color": th["bg_mid"],
            "label_a": "A", "label_b": "B",
            "divider_text": f"ALL {n} DIFFERENCES",
            "divider_x": 0.50,
            "top": list(SD.LAYOUT["top"]), "bottom": list(SD.LAYOUT["bottom"]),
        },
    ))
    fx_tr["clips"].append(M.fx_clip(
        "progress_bar", t_intro, float(countdown),
        {"color": th["progress"], "height": 12, "pos": "top"},
    ))
    fx_tr["clips"].append(M.fx_clip(
        "countdown_badge", t_intro, float(countdown), {
            "seconds": countdown, "x": SD.LAYOUT["countdown_x"], "y": SD.LAYOUT["countdown_y"],
            "size": 0.095, "color": th["accent"], "warn_color": th["ring"],
        },
    ))
    # Crisp white reveal flash when countdown ends
    fx_tr["clips"].append(M.fx_clip("flash", t_reveal, 0.24, {"color": "#FFFFFF"}))

    # Sequential difference reveal callout rings (stay lit until the end! Zero camera punch drift!)
    descs = copy_data.get("differences") or []
    for i, d in enumerate(diffs):
        t_pop = round(t_reveal + 0.18 + i * reveal_per_diff, 3)
        ring_dur = max(0.8, total_dur - t_pop)
        bx, by = SD.panel_to_canvas(d["u"], d["v"], "bottom")
        ax, ay = SD.panel_to_canvas(d["u"], d["v"], "top")
        ring_r = round(float(d.get("radius", 0.075)) * SD.LAYOUT["bottom"][2], 4)
        fx_tr["clips"].append(M.fx_clip(
            "callout_ring", t_pop, ring_dur,
            {"x": bx, "y": by, "x2": ax, "y2": ay, "radius": ring_r, "color": th["ring"], "label": str(d["index"])},
        ))
        # Bottom callout caption for this difference
        desc_txt = descs[i] if i < len(descs) else d.get("desc", f"Difference #{d['index']}")
        cap_style = {
            "font": "Segoe UI", "fallback": ["Arial", "Helvetica"],
            "size": 38, "weight": 800, "upper": True,
            "color": "#F8FAFC", "stroke": 0, "stroke_color": "#0B0E17", "shadow": 2,
            "bg": True, "bg_color": "#0F172A", "bg_opacity": 0.92, "bg_radius": 18, "bg_pad": 16,
        }
        c_desc = M.text_clip(
            f"#{d['index']} · {desc_txt}", t_pop, max(0.6, reveal_per_diff - 0.08),
            cap_style, y=SD.LAYOUT["caption_y"], width=0.92, anim_in="pop", anim_out="fade",
            role="reveal_caption", name=f"Reveal #{d['index']}",
        )
        captions_tr["clips"].append(c_desc)
        seq["markers"].append({"t": t_pop, "label": f"Reveal #{d['index']}", "kind": "punch"})

    # Confetti celebration on outro
    fx_tr["clips"].append(M.fx_clip("confetti", t_outro, min(1.8, outro_dur), {"amount": 55}))

    # 3. Top Hook Banner -> Answers Revealed Header -> Outro CTA Banner
    hook_style = {
        "font": "Anton", "fallback": ["Impact", "Arial Black"],
        "size": 58, "weight": 400, "upper": True,
        "color": th["hook_fg"], "stroke": 0, "shadow": 0,
        "bg": True, "bg_color": th["hook_bg"], "bg_opacity": 1.0, "bg_radius": 16, "bg_pad": 16,
    }
    reveal_style = {
        **hook_style,
        "color": th.get("reveal_fg", "#FFFFFF"), "bg_color": th["ring"],
    }
    outro_style = {
        **hook_style,
        "color": "#0B0E17", "bg_color": th["accent"],
    }
    titles_tr["clips"].append(M.text_clip(
        copy_data["hook"], 0.0, t_reveal, hook_style,
        y=SD.LAYOUT["hook_y"], width=0.90, anim_in="pop", anim_out="none", role="hook", name="Hook Banner",
    ))
    titles_tr["clips"].append(M.text_clip(
        copy_data["reveal_header"], t_reveal, max(0.5, t_outro - t_reveal), reveal_style,
        y=SD.LAYOUT["hook_y"], width=0.88, anim_in="pop", anim_out="none", role="reveal_header", name="Reveal Header",
    ))
    titles_tr["clips"].append(M.text_clip(
        copy_data["outro_cta"], t_outro, outro_dur, outro_style,
        y=SD.LAYOUT["hook_y"], width=0.92, anim_in="pop", anim_out="fade", role="outro", name="Outro CTA",
    ))

    # Teaser caption during countdown + final score prompt on outro
    teaser_style = {
        "font": "Montserrat", "fallback": ["Segoe UI Semibold", "Arial Black"],
        "size": 42, "weight": 800, "upper": True,
        "color": "#E2E8F0", "stroke": 5, "stroke_color": "#0B0E17", "shadow": 3,
        "bg": False,
    }
    captions_tr["clips"].append(M.text_clip(
        copy_data["teaser"], 0.25, max(0.8, t_reveal - 0.35), teaser_style,
        y=SD.LAYOUT["caption_y"], width=0.90, anim_in="fade", anim_out="fade", role="teaser", name="Countdown Teaser",
    ))
    captions_tr["clips"].append(M.text_clip(
        f"SCORE:  0/{n}   ·   {max(1, n - 1)}/{n}   ·   {n}/{n} 🏆",
        t_outro, outro_dur,
        {**teaser_style, "color": th["accent2"], "size": 48},
        y=SD.LAYOUT["caption_y"], width=0.90, anim_in="pop", anim_out="fade", role="score", name="Score Prompt",
    ))

    # 4. Sound Design (gameshow built-ins, user's custom SFX pack, or none)
    if sfx_pack != "none":
        user_sfx = _user_sfx_entries()
        used_sfx_names: set[str] = set()
        sticky_sfx: dict[str, str] = {}

        def _cue(cue_name: str, at: float, volume: float) -> None:
            resolved = _resolve_sfx_name(cue_name, sfx_pack, user_sfx, seq_rng, used_sfx_names, sticky_sfx)
            _add_sfx_by_name(project, sfx_tr, resolved, at, volume=volume)

        _cue("pop", 0.04, volume=0.72)
        for sec in range(countdown):
            t_tick = round(t_intro + sec, 3)
            urgent = (countdown - sec) <= 3
            _cue(
                "countdown_beep" if urgent else "tick",
                t_tick,
                volume=0.82 if urgent else 0.56,
            )
        _cue("riser", max(0.0, t_reveal - 1.55), volume=0.58)
        _cue("time_up", t_reveal, volume=0.78)
        for i in range(n):
            t_pop = round(t_reveal + 0.18 + i * reveal_per_diff, 3)
            _cue("reveal_chime", t_pop, volume=0.82)
        _cue("fanfare", t_outro, volume=0.78)

    # 5. Optional Narrator Voiceover (Hook + Outro via built-in ClipForge narrator!)
    hook_line = (copy_data.get("narration_hook") or "").strip()
    outro_line = (copy_data.get("narration_outro") or "").strip()
    voice_lines_meta: list[dict[str, Any]] = []
    if hook_line:
        voice_lines_meta.append({"name": "VO Hook", "text": hook_line, "start": 0.15, "max_dur": round(max(1.2, t_reveal - 0.3), 3)})
    if outro_line:
        voice_lines_meta.append({"name": "VO Outro", "text": outro_line, "start": round(t_outro + 0.08, 3), "max_dur": round(outro_dur + 0.8, 3)})
    if with_voice:
        try:
            from ..gen import narrator

            voice_tr = M.new_track("audio", "Voice")
            seq["tracks"].append(voice_tr)
            if hook_line:
                log("narrator: recording hook voiceover…")
                vp1 = out_dir / "vo_hook.wav"
                dur1 = narrator.speak(hook_line, vp1, log, engine=voice_engine, voice=voice_name, rate=1, variant=tts_variant)
                mid_v1, _ = _add_audio_media(project, vp1, "VO Hook")
                vc1 = M.audio_clip(mid_v1, 0.15, 0.0, min(dur1, t_reveal - 0.3), volume=1.0, role="voice", name="VO Hook")
                vc1["script"] = hook_line
                voice_tr["clips"].append(vc1)
            if outro_line:
                log("narrator: recording outro voiceover…")
                vp2 = out_dir / "vo_outro.wav"
                dur2 = narrator.speak(outro_line, vp2, log, engine=voice_engine, voice=voice_name, rate=1, variant=tts_variant)
                mid_v2, _ = _add_audio_media(project, vp2, "VO Outro")
                vc2 = M.audio_clip(mid_v2, t_outro + 0.08, 0.0, min(dur2, outro_dur + 0.8), volume=1.0, role="voice", name="VO Outro")
                vc2["script"] = outro_line
                voice_tr["clips"].append(vc2)
                # Extend total duration slightly if outro narration runs past outro_dur
                if t_outro + dur2 + 0.25 > total_dur:
                    new_total = round(t_outro + dur2 + 0.25, 3)
                    for tr_v in (main_tr, panel_a_tr, panel_b_tr):
                        for c in tr_v["clips"]:
                            c["dur"] = new_total
                    for c in fx_tr["clips"]:
                        if c["effect"] in ("split_frame", "callout_ring"):
                            c["dur"] = max(0.5, new_total - c["start"])
                    for c in titles_tr["clips"] + captions_tr["clips"]:
                        if c.get("role") in ("outro", "score"):
                            c["dur"] = max(0.5, new_total - c["start"])
                    total_dur = new_total
        except Exception as ex:  # noqa: BLE001
            log(f"narrator skipped ({ex})")

    picked_music = _maybe_add_music(
        project, music_tr, total_dur, music_mood,
        rng=seq_rng, exclude_paths=used_music_paths,
    )
    if picked_music and used_music_paths is not None:
        norm_p = str(Path(picked_music)).lower()
        if norm_p in {str(Path(p)).lower() for p in used_music_paths}:
            used_music_paths.clear()
        used_music_paths.add(picked_music)

    # Timeline markers + YouTube/Shorts metadata
    seq["markers"].insert(0, {"t": 0.0, "label": "Hook", "kind": "hook"})
    seq["markers"].insert(1, {"t": t_intro, "label": f"{countdown}s Timer", "kind": "beat"})
    seq["markers"].append({"t": t_outro, "label": "Outro CTA", "kind": "outro"})
    seq["meta"].update({
        "title": copy_data.get("title") or seq["name"],
        "description": copy_data.get("description") or "",
        "tags": copy_data.get("tags") or ["spotthedifference", "shorts"],
        "hook": copy_data.get("hook") or "",
        "style": "spot_diff",
        "status": "draft",
        "voice": {
            "engine": voice_engine,
            "voice": voice_name,
            "variant": tts_variant,
            "rate": 1,
            "lines": voice_lines_meta,
        },
        "spotdiff": {
            "theme": theme_id,
            "difficulty": puzzle.get("difficulty", "medium"),
            "mode": puzzle.get("mode", "procedural"),
            "countdown": countdown,
            "differences": copy.deepcopy(diffs),
            "scene": puzzle.get("scene_id") or puzzle.get("scene") or puzzle.get("scene_name"),
            "seed": puzzle.get("seed"),
            "music_mood": music_mood,
            "sfx_pack": sfx_pack,
        },
    })
    return seq


# ---------------------------------------------------------------- Seek-and-Find ("Where's Tiny Dino?") Agent & Zoom-Reveal Builder
SEEK_SPOT_SYSTEM = """You are designing a viral 'Where's Waldo' / 'Find the Tiny Dino' vertical Short.
You are shown a vertical 9:16 photo with subtle 0.0-1.0 coordinate ticks along the top (x) and left (y) edges.

Pick ONE clever, believable hiding spot `(x, y)` for a tiny cute green dinosaur:
- Keep `x` between 0.13 and 0.87, and `y` between 0.22 and 0.78.
- NEVER place in the bottom-left corner (`x < 0.34 and y > 0.66`) where the Wanted card sits, nor bottom-right (`x > 0.72 and y > 0.68`) where the timer sits.
- Prefer a natural perch, shelf, ledge, windowsill, foliage, pocket, desk item, or edge where he can sit or peek out!
- Set `peek: true` if he should peek out from behind a ledge/object, or `false` if standing on a surface.

Return ONLY valid JSON:
{
  "x": 0.64,
  "y": 0.48,
  "peek": true,
  "spot_desc": "peeking out behind the potted plant"
}"""

SEEK_DIRECTOR_SYSTEM = """You are a viral short-form Creative Director making 'Find the Tiny Dino' seek-and-find Shorts (like Where's Waldo, but with an adorable tiny green dinosaur!).
Write ultra-punchy, playful, high-retention copy that makes viewers squint, pause, and comment how fast they found him.

Return ONLY valid JSON:
{
  "hook": "ONLY 2% FIND THE TINY DINO!",
  "wanted_label": "FIND HIM!",
  "teaser": "LOOK CLOSELY BEFORE 0…",
  "reveal_header": "THERE HE IS!",
  "reveal_caption": "SPOTTED HIM PEEKING OUT!",
  "outro_cta": "HOW FAST DID YOU FIND HIM?",
  "narration_hook": "Can you find the tiny dinosaur before the timer hits zero? Look closely.",
  "narration_outro": "There he is! How fast did you spot him? Drop your time in the comments!",
  "title": "Only 2% Find the Tiny Dino in 8 Seconds! Can You?",
  "description": "Where's the tiny dino hiding? Pause if you need to, and comment how many seconds it took you! #findthedino #whereswaldo #shorts",
  "tags": ["findthedino", "tinydino", "whereswaldo", "seekandfind", "brainteaser", "shorts"]
}"""


def _fallback_seekfind_copy(puzzle: dict[str, Any], countdown: int) -> dict[str, Any]:
    diff_lvl = puzzle.get("difficulty", "medium")
    mascot = puzzle.get("mascot_name") or "Tiny Dino"
    short_name = mascot.split()[0].upper() if len(mascot) > 14 else mascot.upper()
    scene_name = puzzle.get("scene_name") or "Scene"
    spot_hint = (puzzle.get("spot_hint") or "hiding in plain sight").upper()
    rng = random.Random(puzzle.get("seed", 42))

    hooks = {
        "easy": [f"FIND THE TINY DINO IN {countdown}s!", f"WHERE IS {short_name}? ({countdown}s)"],
        "medium": [f"ONLY 5% FIND THE TINY DINO!", f"CAN YOU SPOT {short_name} IN {countdown}s?"],
        "hard": [f"98% MISS THE TINY DINO!", f"ONLY 1% FIND {short_name} BEFORE 0!"],
        "impossible": [f"IMPOSSIBLE MODE: FIND {short_name}!", f"99% CAN'T SPOT THE TINY DINO!"],
    }
    hook = rng.choice(hooks.get(diff_lvl, hooks["medium"]))
    return {
        "hook": hook,
        "wanted_label": "FIND ME!",
        "teaser": f"SCAN THE SCENE · {countdown}s ON THE CLOCK",
        "reveal_header": "THERE HE IS!",
        "reveal_caption": f"FOUND HIM · {spot_hint[:38]}",
        "outro_cta": "HOW FAST DID YOU SPOT HIM? COMMENT!",
        "narration_hook": f"Can you find {mascot} before the timer hits zero? Look closely.",
        "narration_outro": f"There he is! How fast did you spot {mascot}? Drop your time in the comments!",
        "title": f"{hook.title()} — {scene_name}",
        "description": f"Can you spot {mascot} hiding in this {diff_lvl} {scene_name} scene before the {countdown}-second timer runs out?\n\nComment how many seconds it took you!\n\n#findthedino #whereswaldo #seekandfind #shorts",
        "tags": ["findthedino", "tinydino", "whereswaldo", "seekandfind", "visualpuzzle", "shorts", diff_lvl],
    }


def plan_seekfind_spot(source_path: str | Path, mascot_name: str, difficulty: str, log: Log, project_id: str = "") -> dict[str, Any] | None:
    """Use Claude Vision (when available) to choose a clever, natural hiding spot on a user's photo."""
    prof = profile_for("director")
    if prof.get("provider") == "mock" or not llm.can_see(prof):
        return None
    try:
        import cv2

        bgr = SF.crop_to_vertical(SD._read_bgr(source_path), 540, 960)
        for step in range(1, 10):
            x, y = int(step * 54), int(step * 96)
            cv2.line(bgr, (x, 0), (x, 12), (0, 230, 255), 1)
            cv2.line(bgr, (0, y), (12, y), (0, 230, 255), 1)
            cv2.putText(bgr, f".{step}", (x - 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(bgr, f".{step}", (4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 230, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if not ok:
            return None
        log(f"vision scout ({prof.get('label')}): choosing the best hiding spot for {mascot_name}…")

        def _val(d: dict[str, Any]) -> dict[str, Any]:
            if not isinstance(d, dict) or "x" not in d or "y" not in d:
                raise ValueError("need x and y")
            return {
                "x": max(0.12, min(0.88, float(d["x"]))),
                "y": max(0.21, min(0.79, float(d["y"]))),
                "peek": bool(d.get("peek", False)),
                "spot_desc": str(d.get("spot_desc") or "hiding in plain sight")[:54],
            }

        return call_seeing(
            "director", SEEK_SPOT_SYSTEM,
            f"Character: {mascot_name}. Difficulty: {difficulty}. Return ONLY JSON.",
            [(0.0, bytes(buf))], _val, log, project_id=project_id,
        )
    except Exception as ex:  # noqa: BLE001
        log(f"vision scout skipped ({ex})")
        return None


def direct_seekfind(
    puzzle: dict[str, Any],
    countdown: int,
    log: Log,
    use_ai: bool = True,
    notes: str = "",
    project_id: str = "",
) -> dict[str, Any]:
    fallback = _fallback_seekfind_copy(puzzle, countdown)
    if not use_ai:
        return fallback
    prof = profile_for("director")
    if prof.get("provider") == "mock":
        return fallback
    user_prompt = (
        f"CHARACTER: {puzzle.get('mascot_name', 'Tiny Dino')}\n"
        f"SCENE: {puzzle.get('scene_name')}\n"
        f"DIFFICULTY: {puzzle.get('difficulty')}\n"
        f"COUNTDOWN: {countdown} seconds\n"
        f"HIDING SPOT: {puzzle.get('spot_hint')} (peeking={puzzle.get('peek')})\n"
        + (f"CREATOR NOTES: {notes}\n" if notes else "")
        + "Return ONLY JSON."
    )
    try:
        def _val(d: dict[str, Any]) -> dict[str, Any]:
            if not isinstance(d, dict) or not d.get("hook"):
                raise ValueError("need hook")
            return d

        log(f"dino director ({prof.get('label')}): writing seek-and-find hook & reveal copy…")
        data = call_json("director", SEEK_DIRECTOR_SYSTEM, user_prompt, _val, log, project_id=project_id)
        return {**fallback, **{k: v for k, v in data.items() if v}}
    except Exception as ex:  # noqa: BLE001
        log(f"dino director fallback ({ex})")
        return fallback


def build_seekfind_sequence(
    project: dict[str, Any],
    puzzle: dict[str, Any],
    copy_data: dict[str, Any],
    out_dir: Path,
    log: Log,
    *,
    theme_id: str = "arcade_midnight",
    countdown: int = 8,
    reveal_dur: float = 3.2,
    outro_dur: float = 2.4,
    with_voice: bool = False,
    voice_engine: str = "windows",
    voice_name: str = "",
    tts_variant: str = "elevenlabs",
    music_mood: str = "upbeat",
    sfx_pack: str = "gameshow",
    seq_name: str = "",
    rng: random.Random | None = None,
    used_music_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Assemble a full-screen 9:16 'Where's Tiny Dino?' Short with Wanted Card, ticking timer & smooth 3.5x zoom reveal!"""
    check_cancel()
    sfxlib.ensure_sfx()
    sfxlib.invalidate_cache()

    seq_rng = rng if rng is not None else random.Random(puzzle.get("seed"))
    if theme_id == "__random__":
        theme_id = seq_rng.choice(list(SD.THEMES.keys()))
    th = SD.THEMES.get(theme_id, SD.THEMES["arcade_midnight"])
    countdown = max(3, min(20, int(countdown)))
    t_intro = 0.65
    t_reveal = round(t_intro + countdown, 3)
    t_zoom_done = round(t_reveal + 0.85, 3)
    t_outro = round(t_reveal + reveal_dur, 3)
    total_dur = round(t_outro + outro_dur, 3)

    mid_scene = _add_image_media(project, puzzle["scene_path"], f"Scene ({puzzle.get('scene_name', 'Seek')})")
    seq = M.new_sequence(seq_name or f"Find {puzzle.get('mascot_name', 'Tiny Dino')} · {puzzle.get('scene_name', '')}")
    titles_tr = M.track_named(seq, "text", "Titles")
    captions_tr = M.track_named(seq, "text", "Captions")
    fx_tr = M.track_named(seq, "fx", "Effects")
    main_tr = M.main_track(seq)
    music_tr = M.track_named(seq, "audio", "Music")
    sfx_tr = M.track_named(seq, "audio", "SFX")

    # 1. Full-screen 1620x2880 scene clip with butter-smooth keyframed 3.5x ZOOM-IN onto the hidden dino!
    z = puzzle["zoom"]
    scene_clip = M.video_clip(mid_scene, 0.0, 0.0, total_dur, kind="image", fit="fill", fade_in=0.22, name="Seek Scene")
    scene_clip["kf"] = {
        "scale": [
            {"t": 0.0, "v": 1.0, "ease": "linear"},
            {"t": t_reveal, "v": 1.0, "ease": "ease"},
            {"t": t_zoom_done, "v": z["zoom"], "ease": "ease"},
            {"t": total_dur, "v": round(z["zoom"] * 1.06, 3), "ease": "linear"},
        ],
        "x": [
            {"t": 0.0, "v": 0.5, "ease": "linear"},
            {"t": t_reveal, "v": 0.5, "ease": "ease"},
            {"t": t_zoom_done, "v": z["clip_x"], "ease": "ease"},
        ],
        "y": [
            {"t": 0.0, "v": 0.5, "ease": "linear"},
            {"t": t_reveal, "v": 0.5, "ease": "ease"},
            {"t": t_zoom_done, "v": z["clip_y"], "ease": "ease"},
        ],
    }
    main_tr["clips"].append(scene_clip)

    # 2. Overlays: progress bar, Wanted mascot card (bottom-left), radial countdown (bottom-right), zoom flash, callout ring & confetti
    fx_tr["clips"].append(M.fx_clip(
        "progress_bar", t_intro, float(countdown),
        {"color": th["progress"], "height": 12, "pos": "top"},
    ))
    fx_tr["clips"].append(M.fx_clip(
        "wanted_card", 0.0, t_reveal,
        {"image": puzzle["mascot_path"], "label": copy_data.get("wanted_label", "FIND ME!"),
         "x": 0.17, "y": 0.785, "w": 0.25, "color": th["accent"]},
    ))
    fx_tr["clips"].append(M.fx_clip(
        "countdown_badge", t_intro, float(countdown),
        {"seconds": countdown, "x": 0.85, "y": 0.79, "size": 0.135, "color": th["accent"], "warn_color": th["ring"]},
    ))
    t_mag_start = round(t_intro + 1.4, 3)
    t_mag_end = round(max(t_intro + 2.0, t_reveal - 1.2), 3)
    if t_mag_end > t_mag_start:
        fx_tr["clips"].append(M.fx_clip(
            "magnifying_glass", t_mag_start, round(t_mag_end - t_mag_start, 3),
            {"sweep": True, "color": th["accent"], "size": 0.125},
        ))
    fx_tr["clips"].append(M.fx_clip("flash", t_reveal, 0.22, {"color": "#FFFFFF"}))

    # Glowing callout ring pops right onto the magnified dino as the zoom lands!
    ring_r = round(max(0.11, min(0.24, float(puzzle.get("radius", 0.06)) * z["zoom"] * 1.05)), 4)
    fx_tr["clips"].append(M.fx_clip(
        "callout_ring", round(t_zoom_done - 0.12, 3), max(1.0, total_dur - (t_zoom_done - 0.12)),
        {"x": z["screen_x"], "y": z["screen_y"], "x2": -1.0, "y2": -1.0,
         "radius": ring_r, "color": th["ring"], "label": "!"},
    ))
    fx_tr["clips"].append(M.fx_clip("confetti", t_zoom_done, min(2.0, total_dur - t_zoom_done), {"amount": 65}))

    # 3. Top Hook Banner -> "THERE HE IS!" -> Outro CTA + Bottom pill
    hook_style = {
        "font": "Anton", "fallback": ["Impact", "Arial Black"],
        "size": 58, "weight": 400, "upper": True,
        "color": th["hook_fg"], "stroke": 0, "shadow": 0,
        "bg": True, "bg_color": th["hook_bg"], "bg_opacity": 1.0, "bg_radius": 16, "bg_pad": 16,
    }
    reveal_style = {**hook_style, "color": th.get("reveal_fg", "#FFFFFF"), "bg_color": th["ring"]}
    outro_style = {**hook_style, "color": "#0B0E17", "bg_color": th["accent"]}
    titles_tr["clips"].append(M.text_clip(
        copy_data["hook"], 0.0, t_reveal, hook_style,
        y=0.075, width=0.90, anim_in="pop", anim_out="none", role="hook", name="Hook Banner",
    ))
    titles_tr["clips"].append(M.text_clip(
        copy_data["reveal_header"], t_reveal, max(0.5, t_outro - t_reveal), reveal_style,
        y=0.075, width=0.86, anim_in="pop", anim_out="none", role="reveal_header", name="Reveal Header",
    ))
    titles_tr["clips"].append(M.text_clip(
        copy_data["outro_cta"], t_outro, outro_dur, outro_style,
        y=0.075, width=0.92, anim_in="pop", anim_out="fade", role="outro", name="Outro CTA",
    ))

    pill_style = {
        "font": "Segoe UI", "fallback": ["Arial", "Helvetica"],
        "size": 36, "weight": 800, "upper": True,
        "color": "#F8FAFC", "stroke": 0, "shadow": 2,
        "bg": True, "bg_color": "#0B0F1A", "bg_opacity": 0.90, "bg_radius": 18, "bg_pad": 15,
    }
    captions_tr["clips"].append(M.text_clip(
        copy_data["teaser"], 0.25, max(0.8, t_reveal - 0.35), pill_style,
        y=0.915, width=0.90, anim_in="fade", anim_out="fade", role="teaser", name="Teaser",
    ))
    captions_tr["clips"].append(M.text_clip(
        copy_data["reveal_caption"], t_zoom_done - 0.1, max(0.8, t_outro - (t_zoom_done - 0.1)), pill_style,
        y=0.915, width=0.92, anim_in="pop", anim_out="fade", role="reveal_caption", name="Reveal Caption",
    ))
    captions_tr["clips"].append(M.text_clip(
        "COMMENT YOUR TIME: 2s · 5s · MISSED IT!", t_outro, outro_dur,
        {**pill_style, "color": th["accent2"], "size": 38},
        y=0.915, width=0.92, anim_in="pop", anim_out="fade", role="score", name="Score Prompt",
    ))

    # 4. Sound Design (gameshow built-ins, user's custom SFX pack, or none)
    if sfx_pack != "none":
        user_sfx = _user_sfx_entries()
        used_sfx_names: set[str] = set()
        sticky_sfx: dict[str, str] = {}

        def _cue(cue_name: str, at: float, volume: float) -> None:
            resolved = _resolve_sfx_name(cue_name, sfx_pack, user_sfx, seq_rng, used_sfx_names, sticky_sfx)
            _add_sfx_by_name(project, sfx_tr, resolved, at, volume=volume)

        _cue("pop", 0.04, volume=0.72)
        for sec in range(countdown):
            urgent = (countdown - sec) <= 3
            _cue(
                "countdown_beep" if urgent else "tick",
                round(t_intro + sec, 3),
                volume=0.82 if urgent else 0.56,
            )
        _cue("riser", max(0.0, t_reveal - 1.55), volume=0.58)
        _cue("time_up", t_reveal, volume=0.75)
        _cue("zoom_swoosh", round(t_reveal + 0.04, 3), volume=0.76)
        _cue("dino_squeak", round(t_zoom_done - 0.10, 3), volume=0.84)
        _cue("fanfare", t_outro, volume=0.78)

    # 5. Optional Narrator Voiceover
    hook_line = (copy_data.get("narration_hook") or "").strip()
    outro_line = (copy_data.get("narration_outro") or "").strip()
    voice_lines_meta: list[dict[str, Any]] = []
    if hook_line:
        voice_lines_meta.append({"name": "VO Hook", "text": hook_line, "start": 0.15, "max_dur": round(max(1.2, t_reveal - 0.3), 3)})
    if outro_line:
        voice_lines_meta.append({"name": "VO Outro", "text": outro_line, "start": round(t_zoom_done, 3), "max_dur": round(max(1.5, total_dur - t_zoom_done + 0.8), 3)})
    if with_voice:
        try:
            from ..gen import narrator

            voice_tr = M.new_track("audio", "Voice")
            seq["tracks"].append(voice_tr)
            if hook_line:
                log("narrator: recording seek-and-find hook voiceover…")
                vp1 = out_dir / "vo_hook.wav"
                dur1 = narrator.speak(hook_line, vp1, log, engine=voice_engine, voice=voice_name, rate=1, variant=tts_variant)
                mid_v1, _ = _add_audio_media(project, vp1, "VO Hook")
                vc1 = M.audio_clip(mid_v1, 0.15, 0.0, min(dur1, t_reveal - 0.3), volume=1.0, role="voice", name="VO Hook")
                vc1["script"] = hook_line
                voice_tr["clips"].append(vc1)
            if outro_line:
                log("narrator: recording reveal & outro voiceover…")
                vp2 = out_dir / "vo_outro.wav"
                dur2 = narrator.speak(outro_line, vp2, log, engine=voice_engine, voice=voice_name, rate=1, variant=tts_variant)
                mid_v2, _ = _add_audio_media(project, vp2, "VO Outro")
                vc2 = M.audio_clip(mid_v2, t_zoom_done, 0.0, min(dur2, total_dur - t_zoom_done + 0.8), volume=1.0, role="voice", name="VO Outro")
                vc2["script"] = outro_line
                voice_tr["clips"].append(vc2)
                if t_zoom_done + dur2 + 0.25 > total_dur:
                    new_total = round(t_zoom_done + dur2 + 0.25, 3)
                    scene_clip["dur"] = new_total
                    scene_clip["kf"]["scale"][-1]["t"] = new_total
                    for c in fx_tr["clips"]:
                        if c["effect"] == "callout_ring":
                            c["dur"] = max(0.5, new_total - c["start"])
                    for c in titles_tr["clips"] + captions_tr["clips"]:
                        if c.get("role") in ("outro", "score"):
                            c["dur"] = max(0.5, new_total - c["start"])
                    total_dur = new_total
        except Exception as ex:  # noqa: BLE001
            log(f"narrator skipped ({ex})")

    picked_music = _maybe_add_music(
        project, music_tr, total_dur, music_mood,
        rng=seq_rng, exclude_paths=used_music_paths,
    )
    if picked_music and used_music_paths is not None:
        norm_p = str(Path(picked_music)).lower()
        if norm_p in {str(Path(p)).lower() for p in used_music_paths}:
            used_music_paths.clear()
        used_music_paths.add(picked_music)

    seq["markers"] = [
        {"t": 0.0, "label": "Hook + Wanted", "kind": "hook"},
        {"t": t_intro, "label": f"{countdown}s Timer", "kind": "beat"},
        {"t": t_reveal, "label": "Zoom Reveal", "kind": "punch"},
        {"t": t_outro, "label": "Outro CTA", "kind": "outro"},
    ]
    seq["meta"].update({
        "title": copy_data.get("title") or seq["name"],
        "description": copy_data.get("description") or "",
        "tags": copy_data.get("tags") or ["findthedino", "shorts"],
        "hook": copy_data.get("hook") or "",
        "style": "spot_diff",
        "status": "draft",
        "voice": {
            "engine": voice_engine,
            "voice": voice_name,
            "variant": tts_variant,
            "rate": 1,
            "lines": voice_lines_meta,
        },
        "spotdiff": {
            "kind": "seek_find",
            "theme": theme_id,
            "mascot": puzzle.get("mascot_id"),
            "difficulty": puzzle.get("difficulty"),
            "countdown": countdown,
            "u": puzzle["u"],
            "v": puzzle["v"],
            "scene": puzzle.get("scene_id") or puzzle.get("scene") or puzzle.get("scene_name"),
            "manual_uv": puzzle.get("manual_uv"),
            "seed": puzzle.get("seed"),
            "music_mood": music_mood,
            "sfx_pack": sfx_pack,
        },
    })
    return seq


def create_spotdiff_project(
    specs: list[dict[str, Any]],
    log: Log,
    *,
    project_name: str = "",
    theme_id: str = "arcade_midnight",
    difficulty: str = "medium",
    countdown: int = 8,
    reveal_per_diff: float = 1.65,
    use_ai: bool = True,
    with_voice: bool = False,
    voice_engine: str = "windows",
    voice_name: str = "",
    tts_variant: str = "elevenlabs",
    music_mood: str = "upbeat",
    sfx_pack: str = "gameshow",
    notes: str = "",
) -> dict[str, Any]:
    """End-to-end automated pipeline for BOTH 'Where's Tiny Dino?' seek-and-find AND Spot-the-Difference batches."""
    if not specs:
        raise ValueError("Add at least one puzzle spec to build")
    is_seek = all(sp.get("mode") == "seek_find" for sp in specs)
    default_name = (f"Find Tiny Dino ({len(specs)} Short{'s' if len(specs) != 1 else ''})" if is_seek
                    else f"Spot Diff Batch ({len(specs)} Short{'s' if len(specs) != 1 else ''})")
    title = project_name.strip() or default_name
    project = M.new_project(title)
    project["source"]["rights"] = "own"
    project["agent"]["mode"] = "spot_diff"
    pdir = store.project_dir(project["id"])
    pdir.mkdir(parents=True, exist_ok=True)

    batch_rng = random.Random()
    mascot_cycle = _ShuffledCycle([k for k, _ in SF.MASCOTS if k != "custom"], batch_rng)
    theme_cycle = _ShuffledCycle(list(SD.THEMES.keys()), batch_rng)
    diff_cycle = _ShuffledCycle(list(SD.DIFFICULTIES.keys()), batch_rng)
    scene_cycles: dict[tuple[str, ...], _ShuffledCycle] = {}
    used_music_paths: set[str] = set()

    for idx, sp in enumerate(specs, 1):
        check_cancel()
        mode = sp.get("mode", "procedural")
        count = max(1, min(6, int(sp.get("count", 3))))
        diff_lvl = sp.get("difficulty", difficulty)
        if diff_lvl == "__random__":
            diff_lvl = diff_cycle.next()
        cur_theme = sp.get("theme_id") or theme_id
        if cur_theme == "__random__":
            cur_theme = theme_cycle.next()
        cur_music_mood = sp.get("music_mood") if sp.get("music_mood") is not None else music_mood
        cur_sfx_pack = sp.get("sfx_pack") if sp.get("sfx_pack") is not None else sfx_pack
        item_dir = pdir / "spotdiff" / f"s{idx:02d}"
        item_dir.mkdir(parents=True, exist_ok=True)

        if mode == "seek_find":
            src = sp.get("source") or None
            raw_scene = sp.get("scene")
            if raw_scene == "__random__":
                pool = _normalize_scene_pool(sp.get("scene_pool"), SF.SEEK_SCENES)
                key = ("sf", *pool)
                if key not in scene_cycles:
                    scene_cycles[key] = _ShuffledCycle(pool, batch_rng)
                scene = scene_cycles[key].next()
            else:
                scene = raw_scene or SF.SEEK_SCENES[(idx - 1) % len(SF.SEEK_SCENES)][0]

            raw_mascot = sp.get("mascot_id", "pip_dino")
            if raw_mascot == "__random__":
                mascot_id = mascot_cycle.next()
            else:
                mascot_id = raw_mascot or "pip_dino"

            custom_char = sp.get("custom_char", "")
            mascot_label = dict(SF.MASCOTS).get(mascot_id, "Tiny Dino").split(" (")[0]
            manual_uv = sp.get("manual_uv")
            ai_spot = None
            if src and use_ai and not manual_uv:
                ai_spot = plan_seekfind_spot(src, mascot_label, diff_lvl, log, project_id=project["id"])
            log(f"[{idx}/{len(specs)}] hiding {mascot_label} in {Path(src).name if src else scene} ({diff_lvl})…")
            sf_kwargs: dict[str, Any] = {
                "source_path": src,
                "scene": scene,
                "mascot_id": mascot_id,
                "custom_char_path": custom_char,
                "difficulty": diff_lvl,
                "seed": sp.get("seed"),
                "ai_spot": ai_spot,
            }
            if "manual_uv" in inspect.signature(SF.generate_seekfind_puzzle).parameters:
                sf_kwargs["manual_uv"] = manual_uv
            elif manual_uv is not None and isinstance(manual_uv, (list, tuple)) and len(manual_uv) >= 2:
                sf_kwargs["ai_spot"] = {
                    "x": float(manual_uv[0]),
                    "y": float(manual_uv[1]),
                    "peek": False,
                    "spot_desc": "custom hiding spot",
                }
            puzzle = SF.generate_seekfind_puzzle(item_dir, **sf_kwargs)
            if manual_uv is not None and puzzle.get("manual_uv") is None:
                puzzle["manual_uv"] = [float(manual_uv[0]), float(manual_uv[1])]
            copy_data = direct_seekfind(
                puzzle, countdown=countdown, log=log, use_ai=use_ai, notes=notes, project_id=project["id"],
            )
            log(f"[{idx}/{len(specs)}] assembling 3.5x zoom-reveal vertical timeline…")
            scene_short = (puzzle.get("scene_name") or "").strip()[:28]
            mascot_title = (puzzle.get("mascot_name") or "Tiny Dino").strip()
            seq_label = (
                f"Short {idx} · {mascot_title} in {scene_short}"
                if scene_short
                else f"Short {idx} · Find {mascot_title}"
            )
            seq = build_seekfind_sequence(
                project, puzzle, copy_data, item_dir, log,
                theme_id=cur_theme, countdown=countdown,
                with_voice=with_voice, voice_engine=voice_engine, voice_name=voice_name,
                tts_variant=tts_variant, music_mood=cur_music_mood, sfx_pack=cur_sfx_pack,
                seq_name=seq_label,
                rng=batch_rng, used_music_paths=used_music_paths,
            )
            project["sequences"].append(seq)
            continue

        if mode == "procedural":
            raw_scene = sp.get("scene")
            if raw_scene == "__random__":
                pool = _normalize_scene_pool(sp.get("scene_pool"), SD.SCENES)
                key = ("sd", *pool)
                if key not in scene_cycles:
                    scene_cycles[key] = _ShuffledCycle(pool, batch_rng)
                scene = scene_cycles[key].next()
            else:
                scene = raw_scene or SD.SCENES[(idx - 1) % len(SD.SCENES)][0]
            log(f"[{idx}/{len(specs)}] generating procedural scene: {scene} ({count} differences, {diff_lvl})…")
            puzzle = SD.generate_procedural_pair(item_dir, scene=scene, count=count, difficulty=diff_lvl, seed=sp.get("seed"))
        elif mode == "auto_photo":
            src = sp.get("source")
            if not src or not Path(src).exists():
                raise ValueError(f"Missing photo: {src}")
            mut_mode = sp.get("mutation_mode", "add_delete")
            ai_plan = None
            if use_ai and mut_mode != "ai_edit":
                ai_plan = plan_photo_mutations(src, count=count, log=log, project_id=project["id"])
            log(f"[{idx}/{len(specs)}] auto-mutating photo {Path(src).name} ({mut_mode}, {count} diffs, {diff_lvl})…")
            puzzle = SD.generate_photo_pair(
                src, item_dir, count=count, difficulty=diff_lvl, seed=sp.get("seed"),
                mutation_mode=mut_mode, ai_plan=ai_plan, notes=notes,
            )
            if not puzzle["differences"]:
                raise ValueError(f"Couldn't find clean salient differences in {Path(src).name}")
        elif mode == "image_pair":
            pa, pb = sp.get("image_a"), sp.get("image_b")
            if not pa or not pb or not Path(pa).exists() or not Path(pb).exists():
                raise ValueError("Pair mode needs both Image A and Image B files")
            log(f"[{idx}/{len(specs)}] detecting differences between {Path(pa).name} and {Path(pb).name}…")
            puzzle = SD.detect_pair_differences(pa, pb, item_dir, max_diffs=count, difficulty=diff_lvl)
            if not puzzle["differences"]:
                raise ValueError("Image A and Image B look identical — no visual differences detected")
        else:
            raise ValueError(f"Unknown puzzle mode: {mode}")

        log(f"[{idx}/{len(specs)}] verified {len(puzzle['differences'])} difference(s) — directing copy…")
        copy_data = direct_puzzle(
            puzzle, countdown=countdown, log=log, use_ai=use_ai, notes=notes, project_id=project["id"],
        )
        log(f"[{idx}/{len(specs)}] assembling multi-track vertical timeline…")
        seq = build_spotdiff_sequence(
            project, puzzle, copy_data, item_dir, log,
            theme_id=cur_theme, countdown=countdown, reveal_per_diff=reveal_per_diff,
            with_voice=with_voice, voice_engine=voice_engine, voice_name=voice_name,
            tts_variant=tts_variant, music_mood=cur_music_mood, sfx_pack=cur_sfx_pack,
            seq_name=f"Short {idx} · {puzzle.get('scene_name', 'Puzzle')}",
            rng=batch_rng, used_music_paths=used_music_paths,
        )
        project["sequences"].append(seq)

    project["active_sequence"] = project["sequences"][0]["id"]
    project["status"] = "ready"
    store.save_project(project)
    log(f"done: built {len(project['sequences'])} puzzle Short(s) in \"{project['name']}\"")
    return project
