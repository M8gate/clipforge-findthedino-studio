"""Editing style presets: one click (or one agent decision) sets captions, titles, colour, pacing and sound.

Built-ins live here; your own and the ones the Trainer learns from Shorts are JSON files in data/styles."""
from __future__ import annotations

import copy
from typing import Any

from .. import store
from ..config import DATA

STYLE_DIR = DATA / "styles"

_PACE_DEFAULT = {"cut_silences": True, "min_gap": 0.45, "punch_every": 0.0, "punch_amount": 1.16,
                 "slow_zoom": False, "transition": "cut"}

BUILTIN: list[dict[str, Any]] = [
    {"id": "hype", "name": "Hype", "desc": "Loud, fast, yellow pop captions, zoom punches with whooshes. Gaming, reactions, comedy.",
     "captions": {"font": "Anton", "fallback": ["Impact", "Arial Black"], "size": 104, "weight": 400, "upper": True,
                  "mode": "pop", "per_page": 3, "color": "#FFFFFF", "active_color": "#FFE600", "emphasis_color": "#FF3B3B",
                  "stroke": 11, "shadow": 7, "pop_scale": 1.16, "y": 0.68},
     "hook": {"font": "Anton", "fallback": ["Impact"], "size": 96, "weight": 400, "upper": True, "color": "#111111",
              "stroke": 0, "shadow": 0, "bg": True, "bg_color": "#FFE600", "bg_opacity": 1.0, "bg_radius": 14, "y": 0.16,
              "anim_in": "pop"},
     "look": "punchy", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.35, "punch_every": 4.0, "punch_amount": 1.2, "transition": "cut"},
     "sfx": {"punch": "whoosh", "hook": "pop", "emphasis": "boom"}, "extras": {"progress_bar": "#FFE600"},
     "music_mood": "hype", "notes": "Start on the loudest line. Punch in on every reaction. Never let a pause breathe."},
    {"id": "clean_podcast", "name": "Clean Podcast", "desc": "Calm karaoke captions, the whole frame over a soft blur, slow pushes. Interviews, advice, explainers.",
     "captions": {"font": "Montserrat", "fallback": ["Segoe UI Semibold", "Segoe UI"], "size": 78, "weight": 800,
                  "upper": False, "mode": "karaoke", "per_page": 4, "max_chars": 24, "color": "#FFFFFF",
                  "active_color": "#7DD3FC", "emphasis_color": "#FDE68A", "stroke": 7, "shadow": 4, "page_anim": "fade",
                  "y": 0.74},
     "hook": {"font": "Montserrat", "fallback": ["Segoe UI Semibold"], "size": 70, "weight": 800, "upper": False,
              "color": "#FFFFFF", "stroke": 0, "shadow": 0, "bg": True, "bg_color": "#0F172A", "bg_opacity": 0.88,
              "bg_radius": 26, "y": 0.15, "anim_in": "slide_down"},
     "look": "clean_bright", "framing": "fit",
     "pacing": {"cut_silences": True, "min_gap": 0.6, "punch_every": 0.0, "slow_zoom": True, "transition": "cut"},
     "sfx": {}, "extras": {}, "music_mood": "chill",
     "notes": "Let complete thoughts land. One slow push per idea; no shakes or flashes."},
    {"id": "storytime", "name": "Storytime", "desc": "A purple box hops word to word, warm colour, gentle pushes. Stories and confessions.",
     "captions": {"font": "Poppins", "fallback": ["Arial Black", "Segoe UI Black"], "size": 84, "weight": 900,
                  "upper": False, "mode": "box", "per_page": 3, "color": "#FFFFFF", "box_color": "#7C3AED",
                  "emphasis_color": "#FDE047", "stroke": 8, "shadow": 5, "y": 0.7},
     "hook": {"font": "Poppins", "fallback": ["Arial Black"], "size": 74, "weight": 900, "upper": False,
              "color": "#FFFFFF", "stroke": 9, "shadow": 6, "y": 0.17, "anim_in": "pop"},
     "look": "warm_glow", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.5, "punch_every": 7.0, "punch_amount": 1.12, "slow_zoom": True},
     "sfx": {"hook": "pop"}, "extras": {"progress_bar": "#A78BFA"}, "music_mood": "emotional",
     "notes": "Open on the line that raises a question. Punch in when the story turns."},
    {"id": "gamer_neon", "name": "Gamer Neon", "desc": "Glowing neon captions, glitches and shakes on big plays. Clips from streams.",
     "captions": {"font": "Russo One", "fallback": ["Bahnschrift", "Impact"], "size": 92, "weight": 700, "upper": True,
                  "mode": "pop", "per_page": 2, "color": "#FFFFFF", "active_color": "#39FF88", "emphasis_color": "#FF3DF2",
                  "stroke": 8, "stroke_color": "#12002B", "glow": 14, "glow_color": "#39FF88", "shadow": 0, "y": 0.6},
     "hook": {"font": "Russo One", "fallback": ["Bahnschrift"], "size": 84, "weight": 700, "upper": True,
              "color": "#39FF88", "stroke": 8, "stroke_color": "#12002B", "glow": 16, "glow_color": "#FF3DF2", "y": 0.14,
              "anim_in": "zoom"},
     "look": "neon_night", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.35, "punch_every": 5.0, "punch_amount": 1.22, "transition": "glitch"},
     "sfx": {"punch": "glitch", "hook": "bass_drop", "emphasis": "impact"}, "extras": {"progress_bar": "#39FF88"},
     "music_mood": "hype", "notes": "Shake + impact on the play itself, glitch into it. Keep the reaction on screen."},
    {"id": "documentary", "name": "Documentary", "desc": "Serif subtitles in a soft box, cinematic grade and bars, dissolves. Serious and beautiful.",
     "captions": {"font": "Playfair Display", "fallback": ["Georgia", "Times New Roman"], "size": 62, "weight": 600,
                  "upper": False, "mode": "plain", "per_page": 6, "max_chars": 34, "color": "#F8FAFC", "stroke": 0,
                  "shadow": 3, "bg": True, "bg_color": "#000000", "bg_opacity": 0.55, "bg_radius": 10, "bg_pad": 16,
                  "page_anim": "fade", "y": 0.8},
     "hook": {"font": "Playfair Display", "fallback": ["Georgia"], "size": 82, "weight": 700, "upper": False,
              "italic": True, "color": "#FFFFFF", "stroke": 0, "shadow": 6, "y": 0.2, "anim_in": "fade"},
     "look": "cinematic", "framing": "fill",
     "pacing": {"cut_silences": False, "min_gap": 0.9, "punch_every": 0.0, "slow_zoom": True, "transition": "fade"},
     "sfx": {}, "extras": {"letterbox": 9, "vignette": 40}, "music_mood": "dramatic",
     "notes": "Slow down. Let pauses stay. One slow push per shot and a dissolve between scenes."},
    {"id": "one_word", "name": "One Word", "desc": "A single huge word at a time, dead centre. Maximum retention for punchy talk.",
     "captions": {"font": "Archivo Black", "fallback": ["Impact", "Arial Black"], "size": 150, "weight": 400,
                  "upper": True, "mode": "word", "per_page": 1, "color": "#FFFFFF", "active_color": "#FFFFFF",
                  "emphasis_color": "#FF2D55", "stroke": 14, "shadow": 9, "pop_scale": 1.08, "y": 0.52},
     "hook": {"font": "Archivo Black", "fallback": ["Impact"], "size": 80, "weight": 400, "upper": True,
              "color": "#FFFFFF", "stroke": 10, "shadow": 6, "y": 0.14, "anim_in": "drop"},
     "look": "punchy", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.3, "punch_every": 6.0, "punch_amount": 1.14},
     "sfx": {"emphasis": "pop"}, "extras": {"dim": 18}, "music_mood": "upbeat",
     "notes": "Works when every sentence is short. Colour only the words that carry the point."},
    {"id": "minimal", "name": "Minimal", "desc": "Small lowercase captions, no outline, natural colour. Lets the footage breathe.",
     "captions": {"font": "Segoe UI", "fallback": ["Arial"], "size": 60, "weight": 600, "upper": False, "mode": "plain",
                  "per_page": 5, "max_chars": 30, "color": "#FFFFFF", "stroke": 0, "shadow": 4, "page_anim": "fade",
                  "y": 0.78},
     "hook": {"font": "Segoe UI", "fallback": ["Arial"], "size": 64, "weight": 700, "upper": False, "color": "#FFFFFF",
              "stroke": 0, "shadow": 5, "y": 0.18, "anim_in": "fade"},
     "look": "none", "framing": "fill", "pacing": {"cut_silences": True, "min_gap": 0.7, "punch_every": 0.0},
     "sfx": {}, "extras": {}, "music_mood": "lofi", "notes": "No effects at all unless the moment demands one."},
    {"id": "comic_pop", "name": "Comic Pop", "desc": "Comic lettering, tilted hook, bright pops and dings. Skits and jokes.",
     "captions": {"font": "Bangers", "fallback": ["Comic Sans MS", "Impact"], "size": 106, "weight": 400, "upper": True,
                  "mode": "pop", "per_page": 3, "color": "#FFFFFF", "active_color": "#22D3EE", "emphasis_color": "#FACC15",
                  "stroke": 12, "shadow": 9, "letter_spacing": 2, "pop_scale": 1.2, "y": 0.69},
     "hook": {"font": "Bangers", "fallback": ["Comic Sans MS"], "size": 110, "weight": 400, "upper": True,
              "color": "#FACC15", "stroke": 12, "shadow": 9, "rotation": -5, "y": 0.17, "anim_in": "drop"},
     "look": "punchy", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.35, "punch_every": 4.5, "punch_amount": 1.2},
     "sfx": {"punch": "pop", "hook": "ding", "emphasis": "vine_thud"}, "extras": {}, "music_mood": "funny",
     "notes": "Punch in on the punchline, thud on the deadpan."},
    {"id": "luxe", "name": "Luxe", "desc": "Gold serif italics, moody grade, slow glides. Fashion, cars, money, aspiration.",
     "captions": {"font": "Playfair Display", "fallback": ["Georgia"], "size": 76, "weight": 700, "italic": True,
                  "upper": False, "mode": "karaoke", "per_page": 4, "max_chars": 26, "color": "#F5F5F4",
                  "active_color": "#EAB308", "emphasis_color": "#EAB308", "stroke": 0, "shadow": 6, "page_anim": "fade",
                  "y": 0.76},
     "hook": {"font": "Playfair Display", "fallback": ["Georgia"], "size": 92, "weight": 700, "italic": True,
              "upper": False, "color": "#FDE68A", "gradient": "#B45309", "stroke": 0, "shadow": 7, "y": 0.18,
              "anim_in": "fade"},
     "look": "moody", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.7, "punch_every": 0.0, "slow_zoom": True, "transition": "fade"},
     "sfx": {"hook": "sparkle"}, "extras": {"vignette": 45}, "music_mood": "chill",
     "notes": "Restraint. Slow pushes and dissolves only."},
    {"id": "breaking", "name": "Breaking", "desc": "News-ticker energy: condensed type, red banners, typewriter captions. Hot takes and facts.",
     "captions": {"font": "Oswald", "fallback": ["Bahnschrift", "Impact"], "size": 86, "weight": 700, "upper": True,
                  "mode": "typewriter", "per_page": 4, "max_chars": 22, "color": "#FFFFFF", "emphasis_color": "#F87171",
                  "stroke": 8, "shadow": 5, "page_anim": "none", "y": 0.72},
     "hook": {"font": "Oswald", "fallback": ["Bahnschrift"], "size": 84, "weight": 700, "upper": True,
              "color": "#FFFFFF", "stroke": 0, "shadow": 0, "bg": True, "bg_color": "#DC2626", "bg_opacity": 1.0,
              "bg_radius": 4, "y": 0.13, "anim_in": "slide_right"},
     "look": "cool_steel", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.4, "punch_every": 6.0, "punch_amount": 1.12, "transition": "whip"},
     "sfx": {"hook": "notify", "punch": "swish"}, "extras": {"progress_bar": "#DC2626"}, "music_mood": "tense",
     "notes": "Lead with the claim as a banner. Whip between points."},
    {"id": "retro_vhs", "name": "Retro VHS", "desc": "Pixel type, faded colour, grain and colour fringing. Nostalgia and throwbacks.",
     "captions": {"font": "Press Start 2P", "fallback": ["Consolas", "Courier New"], "size": 50, "weight": 400,
                  "upper": True, "mode": "typewriter", "per_page": 3, "max_chars": 16, "color": "#F0ABFC",
                  "emphasis_color": "#67E8F9", "stroke": 6, "shadow": 5, "page_anim": "none", "y": 0.72},
     "hook": {"font": "Press Start 2P", "fallback": ["Consolas"], "size": 52, "weight": 400, "upper": True,
              "color": "#67E8F9", "stroke": 6, "shadow": 5, "y": 0.15, "anim_in": "typewriter"},
     "look": "vintage", "framing": "fill", "clip_effects": [{"type": "grain", "amount": 30}, {"type": "rgb_split", "amount": 12}],
     "pacing": {"cut_silences": True, "min_gap": 0.5, "punch_every": 0.0, "transition": "glitch"},
     "sfx": {"hook": "click"}, "extras": {"vignette": 35}, "music_mood": "lofi",
     "notes": "Keep it lo-fi: no clean zooms, glitch between shots."},
    {"id": "dark_mystery", "name": "Dark Mystery", "desc": "Low light, heavy vignette, slow creep-ins and risers. True crime and suspense.",
     "captions": {"font": "Oswald", "fallback": ["Bahnschrift", "Arial Black"], "size": 84, "weight": 600, "upper": True,
                  "mode": "karaoke", "per_page": 3, "color": "#D4D4D8", "active_color": "#EF4444",
                  "emphasis_color": "#EF4444", "stroke": 8, "shadow": 6, "page_anim": "fade", "y": 0.7},
     "hook": {"font": "Oswald", "fallback": ["Bahnschrift"], "size": 88, "weight": 700, "upper": True,
              "color": "#FFFFFF", "stroke": 9, "shadow": 8, "y": 0.17, "anim_in": "fade"},
     "look": "moody", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.6, "punch_every": 0.0, "slow_zoom": True, "transition": "dip_black"},
     "sfx": {"hook": "riser", "emphasis": "boom"}, "extras": {"vignette": 60}, "music_mood": "tense",
     "notes": "Riser into the reveal, boom on it. Let silence work before the payoff."},
    {"id": "spot_diff", "name": "Spot the Difference",
     "desc": "High-contrast puzzle game-show style: top hook banner, glowing split frame, countdown ticks, and neon reveal callouts.",
     "captions": {"font": "Montserrat", "fallback": ["Segoe UI Black", "Arial Black"], "size": 64, "weight": 900,
                  "upper": True, "mode": "pop", "per_page": 3, "max_chars": 22, "color": "#FFFFFF",
                  "active_color": "#22D3EE", "emphasis_color": "#FFE600", "stroke": 8, "shadow": 5,
                  "pop_scale": 1.12, "y": 0.915},
     "hook": {"font": "Anton", "fallback": ["Impact", "Arial Black"], "size": 76, "weight": 400, "upper": True,
              "color": "#0B0E17", "stroke": 0, "shadow": 0, "bg": True, "bg_color": "#FFE600", "bg_opacity": 1.0,
              "bg_radius": 16, "bg_pad": 18, "y": 0.072, "anim_in": "pop"},
     "look": "clean_bright", "framing": "fill",
     "pacing": {"cut_silences": True, "min_gap": 0.35, "punch_every": 0.0, "slow_zoom": False, "transition": "cut"},
     "sfx": {"hook": "pop", "punch": "ding", "emphasis": "sparkle"},
     "extras": {"progress_bar": "#22D3EE"},
     "music_mood": "upbeat",
     "notes": "Keep hook in the top safe zone and captions at the very bottom so the two comparison images stay 100% unobstructed. Tick every second of the countdown, riser into the reveal, ding on each circled difference."},
]

CAPTION_GEOMETRY = ("y", "x", "width")
HOOK_GEOMETRY = ("y", "x", "anim_in", "anim_out", "rotation")


def list_styles() -> list[dict[str, Any]]:
    out = [dict(copy.deepcopy(s), builtin=True) for s in BUILTIN]
    for f in sorted(STYLE_DIR.glob("*.json")):
        s = store.read_json(f)
        if s and s.get("id"):
            out = [x for x in out if x["id"] != s["id"]] + [s]
    return out


def get_style(style_id: str | None) -> dict[str, Any] | None:
    return next((s for s in list_styles() if s["id"] == style_id), None)


def save_style(style: dict[str, Any]) -> dict[str, Any]:
    style = copy.deepcopy(style)
    style.pop("builtin", None)
    sid = store.slugify(style.get("id") or "")
    if not sid or any(b["id"] == sid for b in BUILTIN):
        sid = store.slugify(style.get("name") or "style") + "-" + store.new_id("x")[-4:]
    style["id"] = sid
    style.setdefault("pacing", {})
    store.write_json(STYLE_DIR / f"{sid}.json", style)
    return style


def delete_style(style_id: str) -> None:
    sid = store.slugify(style_id or "")
    if sid:
        (STYLE_DIR / f"{sid}.json").unlink(missing_ok=True)


def pacing(style: dict[str, Any] | None) -> dict[str, Any]:
    return {**_PACE_DEFAULT, **((style or {}).get("pacing") or {})}


def split_geometry(d: dict[str, Any] | None, keys: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate a preset's text block into (style fields, clip placement fields)."""
    d = d or {}
    return {k: v for k, v in d.items() if k not in keys}, {k: v for k, v in d.items() if k in keys}


def catalog_for_agents(short: bool = False) -> str:
    if short:
        return ", ".join(f'"{s["id"]}"' for s in list_styles())
    return "\n".join(f'- "{s["id"]}": {s["desc"]}' for s in list_styles())
