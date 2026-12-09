"""Real-time Short Retention & Studio Health Diagnostics (zero LLM cost, instant feedback + 1-click fixes).

Analyses the active sequence like an experienced short-form editor:
  - Hook speed & opening punch (0-3s)
  - Pacing, cut cadence & static-shot warnings
  - Word-by-word captions & emphasis
  - Platform UI safe-zone collisions (YouTube Shorts / TikTok / Instagram Reels)
  - Audio mix balance (music bed, ducking, voice enhance)
  - Framing & face tracking on widescreen footage
"""
from __future__ import annotations

from typing import Any

from . import model as M
from .export import PLATFORMS
from .ops import Editor


def analyze(ed: Editor, platform: str = "shorts") -> dict[str, Any]:
    """Inspect ed.seq and return a 0-100 Studio Score, grade, metrics, and actionable checks."""
    with ed.lock:
        seq = ed.seq
        plat = PLATFORMS.get(platform, PLATFORMS["shorts"])
        safe = plat["safe"]
        dur = M.content_duration(seq)
        mains = [c for c in M.main_track(seq)["clips"] if c["type"] in ("video", "image")]
        if not mains or dur < 0.1:
            return {"score": 0, "grade": "—", "metrics": {},
                    "checks": [{"id": "empty", "status": "warn", "title": "Empty timeline",
                                "detail": "Add a clip from Media or run the Create agents to start editing.",
                                "fix_id": "", "fix_label": ""}]}

        tw = ed.timeline_words()
        fx_clips = [c for _t, c in M.iter_clips(seq, ("fx",)) if c["effect"] != "progress_bar"]
        sfx_clips = [c for _t, c in M.iter_clips(seq, ("audio",)) if c.get("role") == "sfx"]
        music_clips = [c for _t, c in M.iter_clips(seq, ("audio",)) if c.get("role") == "music"]
        text_clips = [c for _t, c in M.iter_clips(seq, ("text",)) if c["type"] == "text"]
        cap = ed.captions()

        checks: list[dict[str, Any]] = []
        score = 100

        # 1. Opening dead air / hook speed
        first_word = tw[0]["s"] if tw else None
        if first_word is not None:
            if first_word > 0.75:
                score -= 14
                checks.append({
                    "id": "hook_dead_air", "status": "bad",
                    "title": f"Slow start ({first_word:.1f}s before first word)",
                    "detail": "Viewers scroll within 1.5s if nothing happens. Trim opening silence so speech hits immediately.",
                    "fix_id": "remove_silences", "fix_label": "Trim Silences",
                })
            elif first_word > 0.4:
                score -= 5
                checks.append({
                    "id": "hook_trim", "status": "warn",
                    "title": f"Small lead-in pause ({first_word:.2f}s)",
                    "detail": "Tightening the first pause makes the hook land harder.",
                    "fix_id": "remove_silences", "fix_label": "Tighten Pauses",
                })
            else:
                checks.append({
                    "id": "hook_fast", "status": "good",
                    "title": f"Fast opening (speech at {first_word:.2f}s)",
                    "detail": "Starts immediately without dead air.", "fix_id": "", "fix_label": "",
                })

        # 2. Opening hook visual / title
        has_hook_text = any(c["start"] < 1.5 for c in text_clips)
        has_cold_open = float(seq["meta"].get("cold_open") or 0) > 0
        if not has_hook_text and not has_cold_open:
            score -= 8
            checks.append({
                "id": "no_hook", "status": "warn",
                "title": "No opening hook title",
                "detail": "A 3-6 word headline over the first 3 seconds anchors silent scrollers.",
                "fix_id": "add_hook", "fix_label": "Add Hook Title",
            })
        else:
            checks.append({
                "id": "hook_present", "status": "good",
                "title": "Opening hook in place" + (" (with cold open)" if has_cold_open else ""),
                "detail": "Strong visual anchor in the first 3 seconds.", "fix_id": "", "fix_label": "",
            })

        # 3. Pacing & visual rhythm
        visual_events = sorted({0.0, dur}
                               | {c["start"] for c in mains}
                               | {c["start"] for c in fx_clips if c["effect"] in ("punch", "slow_zoom", "pull_out", "flash", "whip", "glitch", "shake")})
        max_static = max((b - a for a, b in zip(visual_events, visual_events[1:])), default=dur)
        avg_beat = dur / max(1, len(visual_events) - 1)
        if dur > 8 and max_static > 6.5:
            score -= 12
            checks.append({
                "id": "static_stretch", "status": "warn",
                "title": f"Long static stretch ({max_static:.1f}s without cut/zoom)",
                "detail": "Adding a subtle zoom punch or cutting pauses keeps retention curves flat.",
                "fix_id": "add_pacing_punches", "fix_label": "Add Pacing Zooms",
            })
        else:
            checks.append({
                "id": "pacing_good", "status": "good",
                "title": f"Strong visual rhythm (beat every {avg_beat:.1f}s)",
                "detail": f"{len(mains)} cut(s), {len(fx_clips)} effect(s), {len(sfx_clips)} SFX.",
                "fix_id": "", "fix_label": "",
            })

        # 4. Captions
        if tw and cap is None:
            score -= 18
            checks.append({
                "id": "no_captions", "status": "bad",
                "title": "Captions are off",
                "detail": "Over half of short-form viewers watch muted or skim captions. Turn on word-by-word captions.",
                "fix_id": "enable_captions", "fix_label": "Enable Captions",
            })
        elif cap is not None:
            cy = float(cap.get("y", 0.7))
            if cy > 1.0 - safe["bottom"] + 0.02 or cy < safe["top"] - 0.02:
                score -= 10
                checks.append({
                    "id": "cap_safe_zone", "status": "bad",
                    "title": f"Captions sit inside {plat['name']} UI overlay",
                    "detail": f"Captions at y={cy:.2f} risk being covered by the platform description/buttons.",
                    "fix_id": "fix_safe_zones", "fix_label": "Move to Safe Zone",
                })
            else:
                checks.append({
                    "id": "captions_ok", "status": "good",
                    "title": f"Captions active ({cap['style'].get('mode', 'pop')} mode)",
                    "detail": f"{len(cap.get('words') or [])} words timed cleanly inside the safe zone.",
                    "fix_id": "", "fix_label": "",
                })

        # 5. Text safe-zone collisions
        bad_texts = [c for c in text_clips if float(c.get("y", 0.5)) < safe["top"] or float(c.get("y", 0.5)) > 1.0 - safe["bottom"]]
        if bad_texts:
            score -= 7
            checks.append({
                "id": "text_safe_zone", "status": "warn",
                "title": f"{len(bad_texts)} title(s) overlap {plat['name']} safe zone",
                "detail": "Titles near the very top or bottom can be obscured by platform chrome.",
                "fix_id": "fix_safe_zones", "fix_label": "Nudge Into Safe Zone",
            })

        # 6. Framing check on wide 16:9 footage
        wide_static = []
        for c in mains:
            if c["type"] == "video" and c.get("fit", "fill") == "fill" and not c.get("region"):
                m = ed.project["media"].get(c["media"], {})
                if m.get("width", 0) > m.get("height", 0) * 1.25 and not (c.get("kf") or {}).get("x"):
                    wide_static.append(c)
        if wide_static and len(wide_static) == len(mains):
            score -= 6
            checks.append({
                "id": "static_crop", "status": "warn",
                "title": "Widescreen source uses a static center crop",
                "detail": "Auto-reframe smoothly tracks the speaker's face so they never drift off-frame.",
                "fix_id": "auto_reframe", "fix_label": "Auto-Reframe",
            })

        # 7. Audio polish (voice enhance + ducking + tidy)
        has_voice = any(c["type"] == "video" and not c.get("mute") for c in mains)
        if has_voice and not any(c.get("enhance") for c in mains):
            score -= 4
            checks.append({
                "id": "voice_enhance", "status": "warn",
                "title": "Voice enhance is off",
                "detail": "One-click rumble filter + gentle compression makes speech cut through phone speakers.",
                "fix_id": "enhance_voice", "fix_label": "Enhance Voice",
            })
        if music_clips and has_voice and not all(c.get("duck") for c in music_clips):
            score -= 5
            checks.append({
                "id": "music_duck", "status": "warn",
                "title": "Music bed isn't ducked under speech",
                "detail": "Sidechain ducking lowers music while speaking so voice stays intelligible.",
                "fix_id": "duck_music", "fix_label": "Enable Ducking",
            })

        # 8. Duration check
        if dur < 7.0:
            score -= 10
            checks.append({
                "id": "too_short", "status": "warn",
                "title": f"Very short ({dur:.1f}s)",
                "detail": "Most Shorts perform best between 15s and 55s with a complete setup and payoff.",
                "fix_id": "", "fix_label": "",
            })
        elif dur > plat["max_len"]:
            score -= 15
            checks.append({
                "id": "too_long", "status": "bad",
                "title": f"Exceeds {plat['name']} limit ({dur:.0f}s > {plat['max_len']}s)",
                "detail": "Trim or tighten pauses so it qualifies as a Short.",
                "fix_id": "remove_silences", "fix_label": "Tighten Pauses",
            })

        score = max(0, min(100, int(round(score))))
        grade = "S" if score >= 94 else "A" if score >= 84 else "B" if score >= 72 else "C" if score >= 58 else "D"
        metrics = {
            "duration": round(dur, 1),
            "words": len(tw),
            "wpm": round(len(tw) / max(dur, 1.0) * 60) if tw else 0,
            "cuts": len(mains),
            "fx": len(fx_clips),
            "sfx": len(sfx_clips),
            "max_static": round(max_static, 1),
            "first_word": round(first_word, 2) if first_word is not None else None,
        }
        return {"score": score, "grade": grade, "metrics": metrics, "checks": checks}


def apply_fix(ed: Editor, fix_id: str, platform: str = "shorts") -> str:
    """Execute one of the 1-click diagnostic auto-fixes through Editor (fully undoable!)."""
    plat = PLATFORMS.get(platform, PLATFORMS["shorts"])
    safe = plat["safe"]
    if fix_id == "remove_silences":
        return ed.remove_silences(0.42, long=0)
    if fix_id == "enable_captions":
        return ed.set_captions(True)
    if fix_id == "enhance_voice":
        return ed.enhance_voice(True)
    if fix_id == "auto_reframe":
        return ed.auto_reframe("all")
    if fix_id == "add_hook":
        tw = ed.timeline_words()
        text = " ".join(w["w"] for w in tw[:6]).strip() if tw else (ed.seq["meta"].get("hook") or "WAIT FOR IT...")
        return ed.set_hook(text[:48], dur=3.0)
    if fix_id == "fix_safe_zones":
        lo_y = safe["top"] + 0.05
        hi_y = 1.0 - safe["bottom"] - 0.06
        moved = 0
        with ed.action("Move text into safe zone"):
            for _tr, c in M.iter_clips(ed.seq, ("text",)):
                y = float(c.get("y", 0.5))
                ny = max(lo_y, min(hi_y, y))
                if abs(ny - y) > 0.005:
                    c["y"] = round(ny, 3)
                    moved += 1
        return f"moved {moved} text/caption clip(s) into {plat['name']} safe zone"
    if fix_id == "duck_music":
        with ed.action("Enable music ducking"):
            for _tr, c in M.iter_clips(ed.seq, ("audio",)):
                if c.get("role") == "music":
                    c["duck"] = True
        return "enabled sidechain ducking on music"
    if fix_id == "add_pacing_punches":
        dur = M.content_duration(ed.seq)
        sents = ed.sentences()
        added = 0
        with ed.action("Add pacing zooms"):
            nxt = 2.5
            for sn in sents:
                if sn["s"] >= nxt and dur - sn["s"] > 1.2:
                    ed.add_fx("punch", sn["s"], min(1.2, max(0.6, sn["e"] - sn["s"])), 1.15)
                    nxt = sn["s"] + 4.5
                    added += 1
            if not added and dur > 6.0:
                t = 3.0
                while t < dur - 1.5:
                    ed.add_fx("punch", t, 1.1, 1.15)
                    t += 5.0
                    added += 1
        return f"added {added} pacing zoom(s)"
    return "nothing changed"
