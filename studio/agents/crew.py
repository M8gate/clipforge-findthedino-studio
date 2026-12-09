"""The crew: Director -> Scout <-> Critic -> Editor -> (timeline) -> Packager -> Judge -> re-edit, and the Coach.

This is ClipForge's self-prompting pipeline with one big change: the Editor's plan is not baked into a render.
It is compiled into a real timeline through the same edit tools the user has (ops.Editor), so every Short the
agents make opens in the editor, fully editable."""
from __future__ import annotations

import re
import threading
from typing import Any

from .. import budget, prompts, store
from ..core import effects as FX
from ..core import export, styles as ST
from ..core import model as M
from ..core.export import PLATFORMS
from ..core.ops import Editor, stream_layout
from ..media import probe
from ..media import sfx as sfxlib
from ..media import transcript as T
from . import copilot
from .base import (TASTE_FILE, Log, StageError, batches, call_json, item_cost, call_seeing, can_see, frames_between, json_block, num,
                   playbook_block, profile_for, room)

_TASTE_LOCK = threading.RLock()


def options(o: dict[str, Any] | None = None) -> dict[str, Any]:
    s = store.load_settings()
    out = {"num_clips": s["num_clips"], "min_len": s["min_len"], "max_len": s["max_len"], "max_rounds": s["max_rounds"],
           "style": s.get("default_style", "auto"), "requests": [], "requests_only": False, "platform": s.get("platform", "shorts"),
           "notes": "", "judge": s["judge"]["enabled"], "polish": s.get("polish_pass", True)}
    out["output"] = s.get("output", "shorts")
    out.update({k: v for k, v in (o or {}).items() if v is not None})
    out["requests"] = [r.strip() for r in out["requests"] if str(r).strip()]
    longest = min(float(out["max_len"]), PLATFORMS.get(out["platform"], PLATFORMS["shorts"])["max_len"])
    out["max_len"] = int(longest) if longest == int(longest) else longest
    out["min_len"] = int(out["min_len"]) if float(out["min_len"]) == int(float(out["min_len"])) else out["min_len"]
    return out


def _mmss(sec: float | None) -> str:
    sec = int(sec or 0)
    return f"{sec // 60}:{sec % 60:02d}"


# ---------------------------------------------------------------- director
def director(m: dict[str, Any], t: dict[str, Any], o: dict[str, Any], log: Log, pid: str) -> dict[str, Any]:
    info = m.get("info") or {}
    thin = T.speech(t)["thin"] if t["segments"] else True
    frames, times = (frames_between(m["path"], 0, m["duration"], m["duration"], log, 16)
                     if thin and can_see("director") else ([], []))
    # as much transcript as this model's context window can take, sampled evenly when the video is longer
    space = room("director", prompts.DIRECTOR_SYSTEM, prompts.DIRECTOR_FORMAT + playbook_block("director") + o["notes"], len(frames))
    segs, sampled = T.sample(t["segments"], max(800, space - 1400))

    plat = PLATFORMS.get(o["platform"], PLATFORMS["shorts"])

    def user(seeing: bool) -> str:
        parts = [f"VIDEO\nTitle: {info.get('title') or m.get('name')}\nChannel: {info.get('channel') or 'unknown'}\n"
                 f"Length: {_mmss(m['duration'])}\nDescription: {(info.get('description') or '')[:600]}",
                 f"TARGET\n{o['num_clips']} clips of {o['min_len']}-{o['max_len']} seconds for "
                 f"{plat['name']}."]
        if o["notes"]:
            parts.append(f"NOTES FROM THE USER\n{o['notes']}")
        if o["requests"]:
            parts.append("The user asked for these specific scenes; tell the Scout to find them:\n"
                         + "\n".join(f"{i}. {r}" for i, r in enumerate(o["requests"], 1)))
        if thin:
            parts.append(prompts.DIRECTOR_VISUAL.format(n=len(frames), times=", ".join(f"{x:.0f}" for x in times))
                         if seeing else prompts.DIRECTOR_BLIND)
        pb = playbook_block("director")
        if pb:
            parts.append(pb.strip())
        parts.append("TRANSCRIPT" + (" (sampled)" if sampled else "") + "\n" + (T.lines(segs) or "(no speech)"))
        parts.append(prompts.DIRECTOR_FORMAT)
        return "\n\n".join(parts)

    def validate(d: dict) -> dict:
        need = ("scout_instructions", "critic_rubric", "editor_style", "packager_style")
        missing = [k for k in need if not str(d.get(k) or "").strip()]
        if missing:
            raise ValueError(f"missing {missing}")
        return {k: (d.get(k) if k == "clip_criteria" else str(d.get(k) or "")) for k in
                ("video_summary", "audience", "clip_criteria", *need)}

    out, _saw = call_seeing("director", prompts.DIRECTOR_SYSTEM, user, validate, log, frames, project_id=pid)
    return out


# ---------------------------------------------------------------- scout
def _quoted_inside(t: dict[str, Any], quote: str, start: float, end: float) -> bool:
    want = [w for w in re.findall(r"[\w']+", quote.lower()) if len(w) > 2]
    if not want:
        return False
    said = set(re.findall(r"[\w']+", T.text_between(t, start - 0.5, end + 0.5).lower()))
    return sum(w in said for w in want) >= max(1, round(len(want) * 0.7))


def _quote_span(t: dict[str, Any], quote: str, lo: float, hi: float) -> tuple[float, float] | None:
    norm = lambda x: re.sub(r"[^\w']", "", x.lower())  # noqa: E731
    want = [w for w in (norm(x) for x in quote.split()) if len(w) > 2]
    if len(want) < 2:
        return None
    words = [w for w in T.all_words(t) if lo <= w["s"] <= hi]
    best, best_k = 0, None
    for k in range(len(words)):
        seg = {norm(w["w"]) for w in words[k:k + len(want) + 4]}
        hit = sum(w in seg for w in want)
        if hit > best and norm(words[k]["w"]) in want[:3]:
            best, best_k = hit, k
    if best_k is None or best < max(2, round(len(want) * 0.7)):
        return None
    tail = words[best_k:best_k + len(want) + 4]
    last = max((w for w in tail if norm(w["w"]) in want), key=lambda w: w["e"])
    return words[best_k]["s"], last["e"]


def scout(m: dict[str, Any], t: dict[str, Any], brief: dict[str, Any], o: dict[str, Any], rounds: list[dict],
          log: Log, pid: str) -> dict[str, Any]:
    reqs = [{"n": i, "text": r} for i, r in enumerate(o["requests"], 1)]
    req_ids = {r["n"] for r in reqs}
    only = bool(reqs) and bool(o["requests_only"])
    want = len(reqs) if only else max(o["num_clips"], len(reqs)) + 3
    system = prompts.SCOUT_SYSTEM.format(min_len=o["min_len"], max_len=o["max_len"],
                                         scout_instructions=brief["scout_instructions"])
    last = rounds[-1] if rounds else None
    revision = bool(last and last.get("review") and last["review"].get("verdict") == "REVISE")
    thin = T.speech(t)["thin"] if t["segments"] else True
    sees = thin and can_see("scout")
    fixed = prompts.SCOUT_FORMAT + ((prompts.SCOUT_REQUESTS + " ".join(o["requests"])) if reqs else "")
    section = min(SCOUT_SECTION, max(1200, room("scout", system, fixed, 10 if sees else 0) - 900))
    wins = T.windows(t["segments"], section) or [[]]
    per_window = max(2, round(want * 1.5 / len(wins))) if len(wins) > 1 else want
    # Multimodal upgrade: annotate audio-energy peaks ([PEAK AUDIO] / [HIGH ENERGY]) so Scout hears excitement & reactions
    energy = probe.energy_profile(m["path"]) if m.get("has_audio") and m.get("path") else None
    all_cands: list[dict] = []
    notes: list[str] = []
    for i, win in enumerate(wins, 1):
        a, b = (win[0]["start"], win[-1]["end"]) if win else (0.0, m["duration"])
        parts = [f"Find up to {per_window} clip candidates in this transcript section "
                 f"({a:.0f}-{b:.0f}s of a {_mmss(m['duration'])} video). Length limits: {o['min_len']}-{o['max_len']} "
                 "seconds. Choose each clip's length from where its hook starts to where its payoff resolves on a "
                 "complete sentence."
                 + (" Lines tagged [PEAK AUDIO] or [HIGH ENERGY] mark vocal intensity, laughter, or loud reactions."
                    if energy is not None and len(energy) else "")]
        if revision:
            prev = [{"start": c["start"], "end": c["end"], "hook": c.get("hook"),
                     "critic": next((r for r in last["review"]["clips"] if r["id"] == c["id"]), {})}
                    for c in last["candidates"] if a - 1 <= c["start"] <= b + 1]
            parts.append("REVISION. The Critic reviewed your last pass and wrote these instructions for you:\n"
                         f"{last['review'].get('revision_prompt') or '(no extra instructions)'}\n\n"
                         f"Your previous candidates in this section and the Critic's decisions:\n{json_block(prev)}\n"
                         "Return a complete new set: keep what the Critic kept (adjusted if asked) and replace what it dropped.")
        if reqs:
            parts.append(prompts.SCOUT_REQUESTS.format(
                requests="\n".join(f"{r['n']}. {r['text']}" for r in reqs),
                only=prompts.SCOUT_REQUESTS_ONLY if only else prompts.SCOUT_REQUESTS_MORE))
        parts.append(f"TRANSCRIPT\n{T.lines(win, energy) or '(no speech in this section)'}")
        parts.append(prompts.SCOUT_FORMAT + ('\nAdd "request": <number> to every candidate that matches a requested scene.'
                                             if reqs else ""))
        if len(wins) > 1:
            log(f"scout: section {i}/{len(wins)}")
        frames, times = frames_between(m["path"], a, b, m["duration"], log) if sees else ([], [])
        if frames:
            parts.insert(1, prompts.SCOUT_VISUAL.format(n=len(frames), times=", ".join(f"{x:.0f}" for x in times)))
            log(f"scout: little speech here, so it also gets {len(frames)} frames to look at")

        def validate(d: dict, frames: list = frames) -> list:
            if not isinstance(d.get("candidates"), list):
                raise ValueError("'candidates' must be a list (empty if nothing here deserves a clip)")
            out = []
            for c in d["candidates"]:
                if not isinstance(c, dict):
                    continue
                s, e = num(c.get("start")), num(c.get("end"))
                if s is None or e is None or e <= s:
                    continue
                rq = num(c.get("request"))
                rq = int(rq) if rq is not None and int(rq) in req_ids else None
                if only and rq is None:
                    continue
                setup, payoff = str(c.get("setup") or "").strip(), str(c.get("payoff") or "").strip()
                visual = bool(frames) and (setup.lower().startswith("seen") or payoff.lower().startswith("seen"))
                found = visual or _quoted_inside(t, payoff, s, e)
                score = num(c.get("score"))
                score = 5 if score is None else score
                if not payoff or not found:
                    score -= 2
                out.append({"start": round(max(0.0, s), 2), "end": round(min(e, m["duration"]), 2),
                            "hook": str(c.get("hook", "")), "setup": setup[:300], "payoff": payoff[:300],
                            "payoff_in_clip": bool(payoff) and found, "summary": str(c.get("summary", "")),
                            "why": str(c.get("why", "")), "score": score, "request": rq,
                            **({"visual": True} if visual else {})})
            if not out and d.get("note"):
                notes.append(str(d["note"])[:400])
            return out

        def user(seeing: bool, parts: list = parts, had: bool = bool(frames)) -> str:
            return "\n\n".join(x for k, x in enumerate(parts) if seeing or not (had and k == 1))

        cands, _saw = call_seeing("scout", system, user, validate, log, frames, project_id=pid)
        all_cands += cands
    merged: list[dict] = []
    seen_req: set[int] = set()

    def overlaps(c: dict) -> bool:
        clen = max(0.1, c["end"] - c["start"])
        return any(min(c["end"], x["end"]) - max(c["start"], x["start"]) >= 0.5 * min(clen, max(0.1, x["end"] - x["start"]))
                   for x in merged)

    for c in sorted((c for c in all_cands if c["request"]), key=lambda c: -c["score"]):
        if c["request"] not in seen_req and not overlaps(c):
            merged.append(c)
            seen_req.add(c["request"])
    for c in sorted((c for c in all_cands if not c["request"]), key=lambda c: -c["score"]):
        if not overlaps(c):
            merged.append(c)
    missing = [r["n"] for r in reqs if r["n"] not in seen_req]
    dur = float(m["duration"])
    if not merged and not only and 5 <= dur <= o["max_len"] * 1.05:
        merged = [{"start": 0.0, "end": round(dur, 2), "hook": (m.get("info") or {}).get("title") or m.get("name", ""),
                   "setup": "", "payoff": "", "payoff_in_clip": True, "score": 5, "request": None, "visual": True,
                   "whole_video": True, "summary": "The whole video: it is already short-form length.",
                   "why": notes[0] if notes else "No separate moment to cut; the video works as one piece."}]
        log(f"scout: no separate moment to cut; using the whole {dur:.0f}s video as one clip")
    elif not merged and notes:
        log(f"scout: found nothing worth clipping: {notes[0]}")
    n = len(rounds) + 1
    cands = [dict(c, id=f"c{n}_{i}") for i, c in enumerate(merged[:want], 1)]
    return {"round": n, "candidates": cands, "review": None, "missing_requests": missing,
            "note": notes[0] if notes and not merged else ""}


# ---------------------------------------------------------------- critic
def critic(m: dict[str, Any], t: dict[str, Any], brief: dict[str, Any], o: dict[str, Any], rounds: list[dict],
           log: Log, pid: str) -> dict[str, Any]:
    rnd = rounds[-1]
    if not rnd["candidates"]:
        return {"verdict": "PASS", "clips": [], "revision_prompt": ""}
    if all(c.get("whole_video") for c in rnd["candidates"]):
        return {"verdict": "PASS", "revision_prompt": "",
                "clips": [{"id": c["id"], "decision": "keep", "notes": "Whole video kept as one clip."} for c in rnd["candidates"]]}
    final = len(rounds) >= o["max_rounds"]
    clips = [{"id": c["id"], "start": c["start"], "end": c["end"], "duration": round(c["end"] - c["start"], 1),
              "said_before": T.text_between(t, max(0.0, c["start"] - 25), c["start"])[-700:],
              "text": T.text_between(t, c["start"], c["end"]),
              "said_after": T.text_between(t, c["end"], c["end"] + 6)[:250],
              "hook": c["hook"], "setup": c.get("setup", ""), "payoff": c.get("payoff", ""),
              "payoff_in_clip": c.get("payoff_in_clip", True), "summary": c["summary"], "why": c["why"],
              "score": c["score"], **({"visual": True} if c.get("visual") else {})} for c in rnd["candidates"]]
    reqs = {i: r for i, r in enumerate(o["requests"], 1)}
    for c, src in zip(clips, rnd["candidates"]):
        if src.get("request") in reqs:
            c["request"], c["requested_scene"] = src["request"], reqs[src["request"]]
    system = prompts.CRITIC_SYSTEM.format(critic_rubric=brief["critic_rubric"], min_len=o["min_len"], max_len=o["max_len"])
    if reqs:
        system += "\n\n" + prompts.CRITIC_REQUESTS
    seen = [c for c in rnd["candidates"] if c.get("visual")]
    frames, times = (frames_between(m["path"], min(c["start"] for c in seen), max(c["end"] for c in seen), m["duration"], log)
                     if seen and can_see("critic") else ([], []))
    missing = [n for n in rnd.get("missing_requests") or [] if n in reqs]

    verdicts, decisions, revisions = [], [], []
    limit = max(1500, room("critic", system, prompts.CRITIC_FORMAT, len(frames)) - 500)
    for group in batches(clips, lambda c: len(c["text"]) + len(c["said_before"]) + len(c["said_after"]) + 600, limit):
        ids = {c["id"] for c in group}

        def user(seeing: bool, group: list = group) -> str:
            return (f"Review round {len(rounds)} of {o['max_rounds']}. The team needs {o['num_clips']} strong clips "
                    f"of {o['min_len']}-{o['max_len']} seconds.\n"
                    + ("This is the final round: return PASS and keep the best clips available.\n" if final else "")
                    + ("The Scout did not find these requested scenes: " + "; ".join(f"#{n} {reqs[n]}" for n in missing) + "\n"
                       if missing else "")
                    + (prompts.CRITIC_FRAMES.format(n=len(frames), times=", ".join(f"{x:.0f}" for x in times)) + "\n" if seeing else "")
                    + f"\nCANDIDATES\n{json_block({'clips': group})}\n\n"
                    + prompts.CRITIC_FORMAT.replace("{num_clips}", str(o["num_clips"])))

        def validate(d: dict, ids: set = ids, group: list = group) -> dict:
            verdict = str(d.get("verdict", "")).upper().strip()
            if verdict not in ("PASS", "REVISE"):
                raise ValueError("'verdict' must be PASS or REVISE")
            got = [c for c in d.get("clips") or [] if isinstance(c, dict) and c.get("id") in ids]
            if not got:
                raise ValueError(f"'clips' must give a decision for the candidate ids {sorted(ids)}")
            requested = {c["id"] for c in group if c.get("request")}
            for c in got:
                c["decision"] = "keep" if str(c.get("decision", "")).lower().startswith("keep") else "drop"
                if c["id"] in requested and c["decision"] == "drop" and c.get("wrong_scene") is not True:
                    c["decision"] = "keep"
                    c["notes"] = f"{c.get('notes') or ''} (Kept because you requested this scene.)".strip()
            return {"verdict": verdict, "clips": got, "revision_prompt": str(d.get("revision_prompt") or "")}

        out, _saw = call_seeing("critic", system, user, validate, log, frames, project_id=pid)
        verdicts.append(out["verdict"])
        decisions += out["clips"]
        if out["revision_prompt"]:
            revisions.append(out["revision_prompt"])
    return {"verdict": "PASS" if final or "REVISE" not in verdicts else "REVISE", "clips": decisions,
            "revision_prompt": " ".join(revisions)}


SCOUT_SECTION = 22000        # characters of transcript per Scout request (about 20 minutes of speech)


def kept_clips(rounds: list[dict[str, Any]], o: dict[str, Any]) -> list[dict[str, Any]]:
    """The clips the Critic has kept, across every round: a later round's keep OR drop overrides earlier rounds."""
    picked: list[dict[str, Any]] = []
    dropped: list[tuple[float, float]] = []
    for rnd in reversed([r for r in rounds if r.get("review")]):          # newest first: its decision on a moment wins
        decisions = {c["id"]: c for c in rnd["review"].get("clips") or [] if isinstance(c, dict)}
        for c in _kept(rnd, dict(o, num_clips=99, requests_only=False)):
            length = max(0.1, c["end"] - c["start"])
            if any(min(c["end"], q["end"]) - max(c["start"], q["start"]) > 0.5 * min(length, q["end"] - q["start"]) for q in picked):
                continue
            if any(min(c["end"], de) - max(c["start"], ds) > 0.5 * min(length, max(0.1, de - ds)) for ds, de in dropped):
                continue
            picked.append(c)
        for c in rnd.get("candidates") or []:
            d = decisions.get(c["id"])
            if d and d.get("decision") == "drop":
                dropped.append((c["start"], c["end"]))
    requested = sorted((c for c in picked if c.get("request")), key=lambda c: c["request"])
    if o["requests_only"] and o["requests"]:
        return requested
    others = sorted((c for c in picked if not c.get("request")), key=lambda c: -(c.get("score") or 0))
    return requested + others[:max(0, int(o["num_clips"]) - len(requested))]


def _kept(rnd: dict[str, Any], o: dict[str, Any]) -> list[dict[str, Any]]:
    decisions = {c["id"]: c for c in rnd["review"]["clips"] if isinstance(c, dict)}
    clips = []
    for c in rnd["candidates"]:
        d = decisions.get(c["id"])
        if not d or d["decision"] != "keep":
            continue
        ds, de = num(d.get("start")), num(d.get("end"))
        start = c["start"] if ds is None else ds
        end = c["end"] if de is None else de
        if end <= start:
            start, end = c["start"], c["end"]
        clips.append({**c, "start": start, "end": end, "critic_notes": d.get("notes", "")})
    requested = sorted((c for c in clips if c.get("request")), key=lambda c: c["request"])
    if o["requests_only"] and o["requests"]:
        return requested
    others = [c for c in clips if not c.get("request")]
    return requested + others[:max(0, o["num_clips"] - len(requested))]


# ---------------------------------------------------------------- editor
def editor_system(o: dict[str, Any], brief: dict[str, Any]) -> str:
    """The Editor's instructions, with catalogs sized to the model: a small local model gets short ones."""
    profile = profile_for("editor")
    small = budget.is_local(profile) and budget.context_tokens(profile) < 12000
    fixed = ST.get_style(o["style"]) if o["style"] not in (None, "", "auto") else None
    style_rule = (f'Always "{fixed["id"]}" (chosen by the user).' if fixed else
                  "One of: " + ST.catalog_for_agents(short=True) + "." if small else
                  "One of:\n" + ST.catalog_for_agents() + "\nMatch the clip's energy and subject.")
    fx = ", ".join(f'"{k}"' + ("" if small else f' ({FX.FX_EFFECTS[k]["desc"]})') for k in FX.VISUAL_FX_FOR_AGENTS)
    tracks = sfxlib.music_catalog(260 if small else 1500)
    moods = sfxlib.available_moods()
    music = (f"a track name from this list: {tracks}" + (f"; or a mood ({', '.join(moods)}) to let the app pick." if moods else "."))\
        if tracks else "(the music library is empty: use \"none\")."
    return prompts.EDITOR_SYSTEM.format(
        min_len=o["min_len"], max_len=o["max_len"], style_rule=style_rule, framing_rules=prompts.FRAMING_AUTO,
        effect_names=fx, sfx_names=sfxlib.sfx_catalog(520 if small else 2600), music_names=music,
        editor_style=brief["editor_style"], playbook="" if small else playbook_block("editor"))


def _clean_plan(c: dict[str, Any], o: dict[str, Any]) -> dict[str, Any]:
    styles = {s["id"] for s in ST.list_styles()}
    fixed = o["style"] if o["style"] in styles else None

    def items(key: str, most: int) -> list[dict]:
        return [x for x in (c.get(key) or []) if isinstance(x, dict)][:most]

    music = str(c.get("music") or c.get("music_mood") or "none")
    if music != "none" and sfxlib.pick_track(music) is None:
        music = "none"
    co = c.get("cold_open") if isinstance(c.get("cold_open"), dict) else None
    co = {"from": num(co.get("from")), "to": num(co.get("to"))} if co else None
    if co and (co["from"] is None or co["to"] is None or not 0.8 <= co["to"] - co["from"] <= 6):
        co = None
    cx = num(c.get("crop_x"))
    return {
        "hook_text": str(c.get("hook_text") or "")[:90],
        "emphasis_words": [str(w) for w in (c.get("emphasis_words") or [])][:6],
        "style": fixed or (c.get("style") if c.get("style") in styles else "hype"),
        "framing": c.get("framing") if c.get("framing") in ("fill", "fit") else "fill",
        "crop_x": min(max(0.5 if cx is None else cx, 0.0), 1.0),
        "auto_reframe": bool(c.get("auto_reframe", False)),
        "cut_silences": bool(c.get("cut_silences", True)),
        "beats": [{"at": num(x.get("at")), "label": str(x.get("label") or "beat")[:12], "note": str(x.get("note") or "")[:60]}
                  for x in items("beats", 7) if num(x.get("at")) is not None],
        "cold_open": co,
        "remove": [{"from": num(x.get("from")), "to": num(x.get("to")), "why": str(x.get("why") or "")[:120]}
                   for x in items("remove", 4) if num(x.get("from")) is not None and num(x.get("to")) is not None
                   and 0.2 < num(x.get("to")) - num(x.get("from")) < 20],
        "punch_ins": [{"at": num(x.get("at")), "dur": min(max(num(x.get("dur")) or 1.0, 0.4), 2.5)}
                      for x in items("punch_ins", 5) if num(x.get("at")) is not None],
        "effects": [{"at": num(x.get("at")), "type": x["type"],
                     "dur": min(max(num(x.get("dur")) or FX.FX_EFFECTS[x["type"]]["dur"] or 0.5, 0.1), 6.0)}
                    for x in items("effects", 5) if x.get("type") in FX.VISUAL_FX_FOR_AGENTS and num(x.get("at")) is not None],
        "sfx": [{"at": num(x.get("at")), "sound": sfxlib.sound(str(x.get("sound")))["name"]} for x in items("sfx", 6)
                if num(x.get("at")) is not None and sfxlib.sound(str(x.get("sound") or ""))],
        "text_overlays": [{"at": num(x.get("at")), "dur": min(max(num(x.get("dur")) or 2.0, 0.6), 6.0),
                           "text": str(x.get("text") or "")[:40], "position": x.get("position") or "upper"}
                          for x in items("text_overlays", 3) if num(x.get("at")) is not None and str(x.get("text") or "").strip()],
        "music": music,
        "ending": c.get("ending") if c.get("ending") in ("cut", "freeze", "fade") else "cut",
    }


def edit_plans(t: dict[str, Any], brief: dict[str, Any], o: dict[str, Any], kept: list[dict], log: Log, pid: str,
               notes: dict[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Ask the Editor for a plan per clip (as many clips per request as the model's context allows), then apply
    the safety net: sentence boundaries, and keep the lines the Scout quoted."""
    system = editor_system(o, brief)
    clips = []
    for c in kept:
        item = {"id": c["id"], "scout_start": c["start"], "scout_end": c["end"], "hook": c["hook"], "summary": c["summary"],
                "words": T.timed_words(t, c["start"] - 6, max(c["end"] + 20, c["start"] + o["max_len"] + 2))}
        if notes and notes.get(c["id"]):
            item["judge_feedback"] = notes[c["id"]]
        clips.append(item)
    plans: dict[str, dict[str, Any]] = {}
    # a plan is about 750 tokens of answer per clip: each clip pays for its plan as well as its own words
    limit = room("editor", system, prompts.EDITOR_FORMAT, out=250) - 300
    each = item_cost("editor", 750)
    groups = batches(clips, lambda c: len(c["words"]) + len(c["summary"]) + 260 + each, min(limit, 16000))
    n = 0
    while groups:
        group = groups.pop(0)
        n += 1
        ids = {c["id"] for c in group}
        if n > 1 or groups:
            log(f"editor: planning {len(group)} clip(s), {sum(len(g) for g in groups)} to go")

        def validate(d: dict, ids: set = ids) -> dict:
            out = {}
            for c in d.get("clips") or []:
                if not isinstance(c, dict) or c.get("id") not in ids:
                    continue
                s, e = num(c.get("start")), num(c.get("end"))
                if s is None or e is None or e <= s:
                    raise ValueError(f"clip {c.get('id')}: start and end must be numbers with start < end")
                out[c["id"]] = {"start": s, "end": e, **_clean_plan(c, o)}
            if not out:
                raise ValueError(f"'clips' must contain edits for the ids {sorted(ids)}")
            return out

        got = call_json("editor", system, f"CLIPS\n{json_block({'clips': group})}\n\n{prompts.EDITOR_FORMAT}",
                        validate, log, project_id=pid)
        plans.update(got)
        missing = [c for c in group if c["id"] not in got]
        if missing and len(group) > 1:                          # the answer covered only some: ask for the rest one by one
            groups += [[c] for c in missing]
    for c in kept:
        e = plans.get(c["id"])
        if not e:
            plans[c["id"]] = e = {"start": c["start"], "end": c["end"], **_clean_plan({}, o)}
        if c.get("visual"):
            start, end = c["start"], c["end"]
            note = "visual clip: cut where the Scout saw the moment"
        else:
            start, end, note = T.fit_sentences(t, e["start"], e["end"], o["min_len"], o["max_len"])
            quote_moved = False
            for key, lo, hi in (("setup", start - 45, end), ("payoff", start, end + 30)):
                span = _quote_span(t, c.get(key) or "", lo, hi) if c.get(key) else None
                if span and key == "setup" and span[0] < start - 0.3 and end - span[0] <= o["max_len"]:
                    start, note, quote_moved = span[0], note + "; start moved back to include the setup line", True
                if span and key == "payoff" and span[1] > end + 0.3 and span[1] - start <= o["max_len"]:
                    end, note, quote_moved = span[1], note + "; end moved later to include the payoff line", True
            if quote_moved:
                start, end, _again = T.fit_sentences(t, start, end, o["min_len"], o["max_len"])
        e.update(start=round(start, 2), end=round(end, 2), snap_note=note.strip("; "))
    return plans


# ---------------------------------------------------------------- plan -> timeline
def _lay_moment(ed: Editor, mid: str, plan: dict[str, Any], o: dict[str, Any],
                at: float | None = None) -> tuple[dict, list[tuple[float, float]]]:
    """Put one planned moment on the timeline: its footage, then every effect, sound, label and beat the plan
    asks for. Returns (the footage clip, timeline ranges still to cut out)."""
    m = ed.media(mid)
    start, end = max(0.0, plan["start"]), min(m["duration"], plan["end"])
    base = ed.add_media_clip(mid, at=at, in_=start, dur=end - start, fit=plan["framing"])
    if plan["framing"] == "fill" and abs(plan["crop_x"] - 0.5) > 0.02:
        ed._focus_x(base, plan["crop_x"])  # noqa: SLF001
    t0 = base["start"]
    tl = lambda src: t0 + src - start  # noqa: E731 - source seconds -> timeline seconds, before any ripple cut
    inside = lambda src: start <= src < end  # noqa: E731
    for pch in plan["punch_ins"]:
        if inside(pch["at"]):
            ed.add_fx("punch", tl(pch["at"]), pch["dur"])
    for fx in plan["effects"]:
        if inside(fx["at"]):
            ed.add_fx(fx["type"], tl(fx["at"]), fx["dur"])
    for s in plan["sfx"]:
        if inside(s["at"]):
            e = sfxlib.sound(s["sound"]) or {}
            builds = any(k in (e.get("desc") or "").lower() for k in ("before", "build")) or "riser" in s["sound"]
            ed.add_sfx(s["sound"], max(t0, tl(s["at"]) - (float(e.get("dur") or 0) if builds else 0.0)))
    for tx in plan["text_overlays"]:
        if inside(tx["at"]):
            ed.add_text(tx["text"], tl(tx["at"]), tx["dur"], position=tx["position"], style={"size": 72})
    for b in plan["beats"]:
        if inside(b["at"]):
            ed.add_marker(tl(b["at"]), f"{b['label']}: {b['note']}".strip(": "))
    cuts = [(tl(r["from"]), tl(r["to"])) for r in plan["remove"]
            if inside(r["from"]) and r["to"] <= end and (end - start) - (r["to"] - r["from"]) >= o["min_len"] * 0.7]
    return base, cuts


QUIET = 1.5                      # seconds with nobody talking before a stretch is judged instead of jump-cut


def review_silences(ed: Editor, mid: str, about: dict[str, Any], o: dict[str, Any], log: Log) -> list[str]:
    """Go through the stretches of the open sequence where nobody talks. Once a stretch has ended, the Editor
    decides whether what happened in it belongs to what was being talked about: those are kept (and marked, so
    nothing tightens them away later), the rest are cut. Returns notes on what it did; [] if there was nothing to
    decide or the model could not be asked (then pauses are handled the old way)."""
    import cv2
    import numpy as np
    from pathlib import Path

    seq = ed.seq
    found = ed.silent_stretches(QUIET)
    if not found:
        return []
    if len(found) > 10:                                         # the ten longest are judged; the rest stay ordinary pauses
        found = sorted(found, key=lambda q: q["s"] - q["e"])[:10]
    found.sort(key=lambda q: q["s"])
    total = M.content_duration(seq)
    m = ed.media(mid)
    tw = [w for w in ed.timeline_words() if not T.is_tag(w["w"]) and w["w"].strip(" >-")]
    peaks = probe.cached_waveform(m["path"]) if m.get("has_audio") else None

    def level(spans: list) -> float | None:
        if peaks is None:
            return None
        seg = [peaks[int(a * probe.WAVE_RATE):max(int(a * probe.WAVE_RATE) + 1, int(b * probe.WAVE_RATE))] for _m, a, b in spans]
        seg = [x for x in seg if len(x)]
        return float(np.concatenate(seg).mean()) if seg else None

    mains = [c for c in M.main_track(seq)["clips"] if c["type"] == "video" and c["media"] == mid and not c.get("teaser")]
    usual = level([(mid, c["in"], M.source_out(c)) for c in mains])

    def src_at(q: dict, frac: float) -> float:
        """The source second a fraction of the way through a stretch."""
        left = frac * sum(b - a for _m, a, b in q["spans"])
        for _m, a, b in q["spans"]:
            if left <= b - a:
                return a + left
            left -= b - a
        return q["spans"][-1][2]

    path = m["proxy"] if m.get("proxy") and Path(m["proxy"]).exists() else m["path"]
    system = prompts.QUIET_SYSTEM.format(playbook=playbook_block("editor"))
    seeing = can_see("editor")
    stills: dict[str, list[bytes]] = {}
    items = []
    for i, q in enumerate(found, 1):
        q["id"] = f"q{i}"
        length = q["e"] - q["s"]
        shots = []
        for j in range(int(min(4, max(2, round(length / 2.5))))):
            try:
                shots.append(probe.still(path, src_at(q, (j + 0.5) / max(2, min(4, round(length / 2.5)))), width=320))
            except Exception:  # noqa: BLE001 - a frame that can't be read just isn't shown
                pass
        stills[q["id"]] = shots
        small = [cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE), (64, 36)).astype(np.float32)
                 for b in shots]
        moves = [float(np.abs(x - y).mean()) for x, y in zip(small, small[1:])]
        lv = level(q["spans"])
        before = [w["w"] for w in tw if w["s"] < q["s"]][-28:]
        after = [w["w"] for w in tw if w["s"] >= q["e"] - 0.02][:22]
        item = {"id": q["id"], "seconds": round(length, 1), "at": f"{q['s']:.1f}-{q['e']:.1f}s into the clip",
                "said_before": " ".join(before) or "(the clip starts here)",
                "said_after": " ".join(after) or "(the clip ends here)"}
        if lv is not None and usual:
            item["sound"] = "quiet" if lv < usual * 0.3 else "louder than the talking" if lv > usual * 1.25 else "about as loud as the talking"
        if moves:
            mv = sum(moves) / len(moves)
            item["picture"] = "nearly still" if mv < 4 else "some movement" if mv < 12 else "a lot of movement"
        items.append(item)
    cap = budget.max_frames(profile_for("editor"), "editor", system, 16) if seeing else 0
    while seeing and sum(len(v) for v in stills.values()) > cap and any(len(v) > 1 for v in stills.values()):
        big = max(stills.values(), key=len)                     # thin out the stretch with the most frames first
        del big[len(big) // 2]
    sent: list[bytes] = []
    if seeing and sum(len(v) for v in stills.values()) <= cap:
        for it in items:
            n = len(stills[it["id"]])
            if n:
                it["frames"] = f"frame {len(sent) + 1}" if n == 1 else f"frames {len(sent) + 1}-{len(sent) + n}"
            sent += stills[it["id"]]
    clip = {"hook": str(about.get("hook") or "")[:120], "about": str(about.get("about") or "")[:300],
            "seconds_with_every_stretch_kept": round(total, 1), "length_limits": [o["min_len"], o["max_len"]]}
    limit = room("editor", system, prompts.QUIET_FORMAT, frames=len(sent), out=120 * len(items))
    while len(items) > 1 and len(json_block({"clip": clip, "stretches": items})) > limit:
        items.remove(min(items, key=lambda it: it["seconds"]))    # a small model's window: judge the longest ones
    ids = {it["id"] for it in items}

    def user(see: bool) -> str:
        shown = items if see else [{k: v for k, v in it.items() if k != "frames"} for it in items]
        return ((f"{len(sent)} frames are attached, in order; each stretch says which ones are from it.\n\n" if see else "")
                + f"STRETCHES WITH NO TALKING\n{json_block({'clip': clip, 'stretches': shown})}\n\n{prompts.QUIET_FORMAT}")

    def validate(d: dict) -> dict:
        out = {}
        for x in d.get("stretches") or []:
            if isinstance(x, dict) and x.get("id") in ids:
                keep = x.get("keep")
                keep = keep.strip().lower() in ("true", "yes", "keep") if isinstance(keep, str) else bool(keep)
                out[x["id"]] = (keep, str(x.get("why") or "")[:110])
        if not out:
            raise ValueError(f"'stretches' must have an entry for each of {sorted(ids)}")
        return out

    try:
        decided, _saw = call_seeing("editor", system, user, validate, log, sent, project_id=ed.project["id"])
    except StageError as e:
        log(f"editor: couldn't judge the stretches with no talking ({str(e)[:110]}); pauses are cut the usual way")
        return []
    judged = [q for q in found if q["id"] in decided]
    keep = [q for q in judged if decided[q["id"]][0]]
    cut = [q for q in judged if not decided[q["id"]][0]]
    if cut and total - sum(q["e"] - q["s"] for q in cut) < o["min_len"] * 0.7:
        log("editor: cutting every stretch with no talking would leave too little, so they stay in")
        keep, cut = judged, []
    for q in keep:
        ed.keep_stretch(q["s"], q["e"], decided[q["id"]][1] or "the talk around it is about what happens in it")
    for q in sorted(cut, key=lambda q: -q["s"]):                # from the end, so the times of the others still hold
        ed.delete_range(q["s"] + 0.25, q["e"] - 0.1)
    notes = []
    if keep:
        notes.append(f"Kept {len(keep)} stretch(es) with no talking ({sum(q['e'] - q['s'] for q in keep):.0f}s): "
                     + "; ".join(decided[q["id"]][1] for q in keep[:3] if decided[q["id"]][1]))
    if cut:
        notes.append(f"Cut {len(cut)} stretch(es) with no talking ({sum(q['e'] - q['s'] for q in cut):.0f}s) that weren't part of the topic")
    for n in notes:
        log("editor: " + n[0].lower() + n[1:])
    return [n.rstrip(": ") for n in notes]


def _map_source_span(seq: dict[str, Any], mid: str, src_a: float, src_b: float) -> tuple[float, float] | None:
    """Map a source [src_a, src_b] span back to timeline seconds even after silence/ripple cuts."""
    hits: list[tuple[float, float]] = []
    for c in M.main_track(seq)["clips"]:
        if c["type"] != "video" or c.get("media") != mid:
            continue
        ov_a = max(src_a, c["in"])
        ov_b = min(src_b, M.source_out(c))
        if ov_b - ov_a > 0.05:
            hits.append((M.timeline_time(c, ov_a), M.timeline_time(c, ov_b)))
    if not hits:
        return None
    return min(a for a, _ in hits), max(b for _, b in hits)


def assemble(ed: Editor, mid: str, clip: dict[str, Any], plan: dict[str, Any], o: dict[str, Any], n: int,
             log: Log | None = None) -> dict[str, Any]:
    """Compile an Editor plan into a new sequence, using the same tools a person would."""
    seq = ed.add_sequence((plan["hook_text"] or clip.get("hook") or f"Short {n}")[:48])
    with ed.action("Agent edit"):
        seq["meta"]["style"] = plan["style"]
        base, cuts = _lay_moment(ed, mid, plan, o, at=0.0)
        start, end = base["in"], M.source_out(base)
        teaser = plan.get("cold_open")
        for a, b in sorted(cuts, reverse=True):                 # everything was placed first: the cuts ripple it all
            ed.delete_range(a, b)
        quiet = [] if log is None or clip.get("visual") else review_silences(
            ed, mid, {"hook": plan["hook_text"] or clip.get("hook"), "about": clip.get("summary")}, o, log)
        if not plan["cut_silences"]:
            seq["meta"]["silences_cut"] = True                  # tells the style to leave the rhythm alone
            seq["meta"]["keep_rhythm"] = True                   # also tells Judge's apply_fix not to cut silences later
        # Preserve the Editor's deliberate framing/crop_x and explicit music='none' decisions
        ed.apply_style(plan["style"], cut=plan["cut_silences"], auto_fx=not plan["punch_ins"],
                       keep_framing=True, keep_music=(plan["music"] == "none"))
        if plan["emphasis_words"] and ed.captions():
            ed.set_captions(emphasis=plan["emphasis_words"])
        if plan["hook_text"]:
            ed.set_hook(plan["hook_text"])
        if teaser and start <= teaser["from"] < teaser["to"] <= end and teaser["from"] - start > 3:
            mapped = _map_source_span(seq, mid, teaser["from"], teaser["to"])
            if mapped and mapped[1] - mapped[0] > 0.8:
                ed.add_cold_open(mapped[0], mapped[1])
        if plan["music"] != "none":
            ed.set_music(plan["music"])
        if plan["ending"] != "cut":
            ed.set_ending(plan["ending"])
        webcam = stream_layout(ed.project)                      # the streamer's webcam position, drawn once by the user
        if webcam:
            ed.stack_layout(webcam["face"], webcam.get("content"), webcam.get("split"))
        tidy = ed.tidy_edit()
        seq["meta"].update(hook=plan["hook_text"], status="draft",
                           source={"media": mid, "start": start, "end": end, "clip_id": clip["id"]},
                           notes=[x for x in (f"Scout: {clip.get('why', '')}".strip(), f"Critic: {clip.get('critic_notes', '')}".strip(),
                                              f"Cut: {plan.get('snap_note', '')}".strip(), *quiet,
                                              "Framing: webcam on top, as saved for this project" if webcam else "",
                                              "Beats: " + " → ".join(b["label"] for b in plan["beats"]) if plan["beats"] else "",
                                              f"Finish: {tidy}") if len(x) > 9])
        seq["meta"]["baseline"] = fingerprint(seq)
    if plan.get("auto_reframe") and plan["framing"] == "fill" and not webcam:
        try:
            ed.auto_reframe("all")
        except Exception:  # noqa: BLE001
            pass
    ed._undo.pop(seq["id"], None)  # noqa: SLF001 - the agent's draft is the starting point, not something to undo into nothing
    return seq


# ---------------------------------------------------------------- several moments, one edit
def showrunner(kept: list[dict], plans: dict[str, dict], brief: dict[str, Any], o: dict[str, Any], log: Log, pid: str) -> dict[str, Any]:
    profile = profile_for("showrunner")
    small = budget.is_local(profile) and budget.context_tokens(profile) < 12000
    tracks = sfxlib.music_catalog(260 if small else 1200)
    system = prompts.SHOWRUNNER_SYSTEM.format(
        transitions=", ".join(FX.TRANSITIONS), styles=ST.catalog_for_agents(short=True) if small else "\n" + ST.catalog_for_agents(),
        music_names=f"a track name from: {tracks}." if tracks else "(the music library is empty: use \"none\").",
        editor_style=brief["editor_style"], playbook="" if small else playbook_block("editor"))
    moments = [{"id": c["id"], "hook": c["hook"][:120], "summary": c["summary"][:220], "payoff": c.get("payoff", "")[:140],
                "seconds": round(plans[c["id"]]["end"] - plans[c["id"]]["start"], 1), "score": c.get("score")} for c in kept]
    ids = [c["id"] for c in kept]
    fixed = o["style"] if ST.get_style(o["style"]) else None

    def validate(d: dict) -> dict:
        order = list(dict.fromkeys(x for x in d.get("order") or [] if x in ids))
        if len(order) < min(2, len(ids)):
            raise ValueError(f"'order' must list at least 2 of the ids {ids}")
        cards = d.get("cards") if isinstance(d.get("cards"), dict) else {}
        trans = d.get("transitions") if isinstance(d.get("transitions"), dict) else {}
        music = str(d.get("music") or "none")
        return {"order": order, "title": str(d.get("title") or "")[:80],
                "cards": {k: str(v)[:44] for k, v in cards.items() if k in order},
                "transitions": {k: v for k, v in trans.items() if k in order and v in FX.TRANSITIONS},
                "style": fixed or (d.get("style") if ST.get_style(d.get("style")) else "storytime"),
                "music": music if music == "none" or sfxlib.pick_track(music) else "none",
                "closing_text": str(d.get("closing_text") or "")[:80],
                "ending": d.get("ending") if d.get("ending") in ("cut", "freeze", "fade") else "fade", "why": str(d.get("why") or "")}

    return call_json("showrunner", system, f"THE MOMENTS\n{json_block({'moments': moments})}\n\n{prompts.SHOWRUNNER_FORMAT}",
                     validate, log, project_id=pid)


def assemble_story(ed: Editor, mid: str, kept: list[dict], plans: dict[str, dict], show: dict[str, Any], o: dict[str, Any],
                   log: Log | None = None) -> dict[str, Any]:
    """One sequence built from several moments: a title, chapter cards, transitions, one style, one music bed."""
    by_id = {c["id"]: c for c in kept}
    limit = PLATFORMS.get(o["platform"], PLATFORMS["shorts"])["max_len"]
    seq = ed.add_sequence((show["title"] or "Story edit")[:48])
    firsts: dict[str, str] = {}
    with ed.action("Agent story edit"):
        seq["meta"]["style"] = show["style"]
        parts: list[dict[str, Any]] = []
        for cid in show["order"]:
            plan = plans[cid]
            length = plan["end"] - plan["start"]
            if parts and M.content_duration(seq) + length > limit:
                break
            if any(min(plan["end"], q["end"]) - max(plan["start"], q["start"]) > 0.4 * length for q in parts):
                continue                                        # mostly the same footage as a moment already in
            base, cuts = _lay_moment(ed, mid, plan, o, at=None)
            firsts[cid] = base["id"]
            t0 = base["start"]
            for a, b in sorted(cuts, reverse=True):             # nothing sits after this moment yet, so this is safe
                ed.delete_range(a, b)
            if parts and show["cards"].get(cid):
                ed.add_text(show["cards"][cid], t0, min(2.4, max(1.2, length / 3)), position="top", role="card")
            ed.add_marker(t0, f"part {len(parts) + 1}: {by_id[cid]['hook'][:40]}")
            parts.append({"clip_id": cid, "start": plan["start"], "end": plan["end"]})
        quiet = review_silences(ed, mid, {"hook": show["title"], "about": show.get("why")}, o, log) if log is not None else []
        if any(not plans[p["clip_id"]]["cut_silences"] for p in parts):
            seq["meta"]["silences_cut"] = True
            seq["meta"]["keep_rhythm"] = True
        ed.apply_style(show["style"], auto_fx=not any(plans[p["clip_id"]]["punch_ins"] for p in parts),
                       keep_framing=True, keep_music=(show["music"] == "none"))
        for p in parts[1:]:                                     # after the style, so it doesn't reset them
            first = M.find_clip(seq, firsts[p["clip_id"]])[1]
            if first is not None:
                kind = show["transitions"].get(p["clip_id"]) or "whip"
                ed.set_transition(first["id"], kind)
                if kind != "cut":
                    ed.add_sfx("whoosh", max(0.0, first["start"] - 0.2), 0.5)
        words = [w for p in parts for w in plans[p["clip_id"]]["emphasis_words"]]
        if words and ed.captions():
            ed.set_captions(emphasis=words)
        if show["title"]:
            ed.set_hook(show["title"])
        total = M.content_duration(seq)
        if show["closing_text"] and total > 6:
            ed.add_text(show["closing_text"], total - 2.6, 2.6, position="upper", role="closing")
        if show["music"] != "none":
            ed.set_music(show["music"])
        if show["ending"] != "cut":
            ed.set_ending(show["ending"])
        webcam = stream_layout(ed.project)
        if webcam:
            ed.stack_layout(webcam["face"], webcam.get("content"), webcam.get("split"))
        tidy = ed.tidy_edit()
        seq["meta"].update(hook=show["title"], status="draft", story=True,
                           source={"media": mid, "start": parts[0]["start"], "end": parts[0]["end"], "parts": parts},
                           notes=[f"Showrunner: {show['why']}", f"{len(parts)} moments in one edit", *quiet, f"Finish: {tidy}"])
        seq["meta"]["baseline"] = fingerprint(seq)
    ed._undo.pop(seq["id"], None)  # noqa: SLF001
    return seq


def fingerprint(seq: dict[str, Any]) -> dict[str, Any]:
    """A few numbers about an edit, to tell later what a person changed by hand."""
    cap = next((c for _t, c in M.iter_clips(seq, ("text",)) if c["type"] == "captions"), None)
    fx = [c["effect"] for _t, c in M.iter_clips(seq, ("fx",))]
    return {"duration": round(M.content_duration(seq), 2), "cuts": len(M.main_track(seq)["clips"]),
            "fx": len(fx), "punches": fx.count("punch"),
            "sfx": sum(1 for _t, c in M.iter_clips(seq, ("audio",)) if c.get("role") == "sfx"),
            "texts": sum(1 for _t, c in M.iter_clips(seq, ("text",)) if c["type"] == "text"),
            "style": seq["meta"].get("style"), "hook": seq["meta"].get("hook", ""),
            "captions": bool(cap), "caption_mode": cap["style"].get("mode") if cap else None,
            "caption_font": cap["style"].get("font") if cap else None,
            "music": next((c.get("name") for _t, c in M.iter_clips(seq, ("audio",)) if c.get("role") == "music"), None),
            "ending": seq["meta"].get("ending", "cut")}


def hand_edits(seq: dict[str, Any]) -> list[str]:
    """What changed since the agents finished, in plain words (for the Coach)."""
    a, b = seq["meta"].get("baseline"), fingerprint(seq)
    if not a:
        return []
    out = []
    if abs(b["duration"] - a["duration"]) > 0.7:
        out.append(f"length {a['duration']}s -> {b['duration']}s")
    for key, name in (("punches", "zoom punches"), ("fx", "effects"), ("sfx", "sound effects"), ("texts", "text overlays"),
                      ("cuts", "cuts")):
        if b[key] != a[key]:
            out.append(f"{name} {a[key]} -> {b[key]}")
    for key, name in (("style", "style"), ("hook", "hook"), ("caption_mode", "caption mode"), ("caption_font", "caption font"),
                      ("music", "music"), ("ending", "ending")):
        if b.get(key) != a.get(key):
            out.append(f"{name} changed from {a.get(key)!r} to {b.get(key)!r}")
    if a["captions"] and not b["captions"]:
        out.append("captions removed")
    return out


# ---------------------------------------------------------------- packager
def package(ed: Editor, seqs: list[dict[str, Any]], brief: dict[str, Any], o: dict[str, Any], log: Log) -> None:
    plat = PLATFORMS.get(o["platform"], PLATFORMS["shorts"])
    credit = ed.project.get("source", {}).get("credit", "")
    clips = []
    for seq in seqs:
        ed.set_sequence(seq["id"])
        clips.append({"id": seq["id"], "hook": seq["meta"].get("hook", ""),
                      "text": " ".join(w["w"] for w in ed.timeline_words())[:1200], **({"credit": credit} if credit else {})})
    profile = profile_for("package")
    system = prompts.PACKAGER_SYSTEM.format(
        platform=f"{plat['name']} ({plat['note']})", title_max=min(70, plat["title_max"]), tags_max=plat["tags_max"],
        credit_rule=", then the credit line exactly as given" if credit else "",
        packager_style=brief["packager_style"],
        playbook="" if budget.is_local(profile) and budget.context_tokens(profile) < 12000 else playbook_block("package"))
    out: dict[str, Any] = {}
    for group in batches(clips, lambda c: len(c["text"]) + 300, max(1500, room("package", system, prompts.PACKAGER_FORMAT) - 200)):
        ids = {c["id"] for c in group}

        def validate(d: dict, ids: set = ids) -> dict:
            got = {c["id"]: c for c in d.get("clips") or []
                   if isinstance(c, dict) and c.get("id") in ids and str(c.get("title") or "").strip()}
            if not got:
                raise ValueError(f"'clips' must contain entries for the ids {sorted(ids)}")
            return got

        out.update(call_json("package", system, f"CLIPS\n{json_block({'clips': group})}\n\n{prompts.PACKAGER_FORMAT}", validate, log,
                             project_id=ed.project["id"]))
    for seq in seqs:
        pk = out.get(seq["id"])
        if not pk:
            continue
        desc = str(pk.get("description") or "").strip()
        if credit and credit not in desc:
            desc = (desc + "\n" + credit).strip()
        ed.set_sequence(seq["id"])
        ed.set_meta(str(pk["title"])[:plat["title_max"]], desc, [str(x) for x in pk.get("tags") or []][:plat["tags_max"]])
        seq["name"] = str(pk["title"])[:60]


# ---------------------------------------------------------------- judge
def judge(ed: Editor, seq: dict[str, Any], t: dict[str, Any] | None, o: dict[str, Any], log: Log) -> dict[str, Any]:
    ed.set_sequence(seq["id"])
    cfg = store.load_settings()["judge"]
    src = seq["meta"].get("source") or {}
    tw = ed.timeline_words()
    dur = M.content_duration(seq)
    cap = ed.captions()
    facts = {"length_seconds": round(dur, 1), "length_limits": [o["min_len"], o["max_len"]],
             "text": " ".join(f'({w["s"]:.1f}) {w["w"]}' for w in tw)[:6000],
             "said_before": T.text_between(t, max(0.0, src.get("start", 0) - 25), src.get("start", 0))[-600:] if t and src else "",
             "said_after": T.text_between(t, src.get("end", 0), src.get("end", 0) + 8)[:300] if t and src else "",
             "hook_text": seq["meta"].get("hook", ""), "style": seq["meta"].get("style"),
             "captions": {"mode": cap["style"].get("mode"), "emphasis": cap.get("emphasis")} if cap else "none",
             "effects": [f'{c["effect"]} @ {c["start"]:.1f}s' for _t, c in M.iter_clips(seq, ("fx",)) if c["effect"] != "progress_bar"],
             "sounds": [f'{c.get("name")} @ {c["start"]:.1f}s' for _t, c in M.iter_clips(seq, ("audio",)) if c.get("role") == "sfx"],
             "on_screen_text": [f'"{c["text"]}" {c["start"]:.1f}-{M.clip_end(c):.1f}s' for _t, c in M.iter_clips(seq, ("text",)) if c["type"] == "text"],
             "little_speech": len(tw) < dur * 0.8}
    kept_quiet = [{"at": f"{a:.1f}-{b:.1f}s", "why": why} for a, b, why in ed.kept_stretches()]
    if kept_quiet:
        facts["kept_without_talking"] = kept_quiet[:8]
    examples = [r for r in (store.read_json(TASTE_FILE, {}) or {}).get("reviews", [])][-6:]
    frames: list[bytes] = []
    times = [round(dur * f, 1) for f in (0.02, 0.12, 0.3, 0.5, 0.7, 0.9)] if dur > 1 else []
    if cfg.get("frames") and can_see("judge") and times:
        try:
            frames = export.frames_jpeg(ed.project, seq, times)
        except Exception as e:  # noqa: BLE001
            log(f"judge: couldn't render frames ({e})")

    def user(seeing: bool) -> str:
        return ((f"{len(frames)} frames from the finished edit are attached, taken at {times} seconds.\n\n" if seeing else "")
                + f"THE EDIT\n{json_block(facts)}\n\n"
                + (f"EARLIER DECISIONS BY THE REVIEWER\n{json_block(examples)}\n\n" if examples else "")
                + prompts.JUDGE_FORMAT)

    def validate(d: dict) -> dict:
        score = num(d.get("score"))
        if score is None:
            raise ValueError("'score' must be a number from 1 to 10")
        verdict = str(d.get("verdict") or "").lower().strip()
        if verdict not in ("pass", "fix", "drop"):
            verdict = "pass" if score >= cfg["pass_score"] else "fix"
        if score >= cfg["pass_score"] and verdict == "fix":
            verdict = "pass"
        elif score < cfg["pass_score"] and verdict == "pass":
            verdict = "fix"
        fix = d.get("fix") if isinstance(d.get("fix"), dict) and verdict == "fix" else None
        return {"score": max(1.0, min(10.0, score)), "verdict": verdict, "strengths": str(d.get("strengths") or ""),
                "problems": [str(x) for x in (d.get("problems") or [])][:6],
                "fix": {"start_earlier": num(fix.get("start_earlier")) or 0.0, "end_later": num(fix.get("end_later")) or 0.0,
                        "hook_text": fix.get("hook_text") or None, "style": fix.get("style") or None,
                        "notes": str(fix.get("notes") or "")} if fix else None}

    system = prompts.JUDGE_SYSTEM.format(pass_score=cfg["pass_score"], playbook=playbook_block("judge"))
    out, saw = call_seeing("judge", system, user, validate, log, frames, project_id=ed.project["id"])
    out["saw_frames"] = saw
    return out


def apply_fix(ed: Editor, seq: dict[str, Any], fix: dict[str, Any], o: dict[str, Any], brief: dict[str, Any], log: Log) -> list[str]:
    ed.set_sequence(seq["id"])
    did = []
    with ed.action("Judge's fix"):
        if abs(fix["start_earlier"]) > 0.2:
            did.append(ed.extend_edge("start", max(-10.0, min(15.0, fix["start_earlier"]))))
        if abs(fix["end_later"]) > 0.2:
            did.append(ed.extend_edge("end", max(-10.0, min(15.0, fix["end_later"]))))
        if (fix["start_earlier"] > 0.2 or fix["end_later"] > 0.2) and seq["meta"].get("style"):
            pace = ST.pacing(ST.get_style(seq["meta"]["style"]))
            if pace["cut_silences"] and seq["meta"].get("silences_cut") is True and not seq["meta"].get("keep_rhythm"):
                ed.remove_silences(pace["min_gap"])
        fixed_style = o.get("style") not in (None, "", "auto") and ST.get_style(o.get("style"))
        if fix.get("style") and ST.get_style(fix["style"]) and not fixed_style:
            did.append(ed.apply_style(fix["style"]))
        if fix.get("hook_text"):
            did.append(ed.set_hook(str(fix["hook_text"])[:90]))
    if fix.get("notes"):
        res = copilot.run(ed, "The Judge reviewed this short and asked for these changes. Make them:\n" + fix["notes"],
                          log, max_steps=2, stage="editor", label="Judge's notes")
        did += [f"{tool}: {r}" for tool, _a, r in res["calls"]]
    ed.tidy_edit()
    # Keep source bounds in sync so the follow-up Judge sees accurate said_before / said_after
    mains = [c for c in M.main_track(seq)["clips"] if c["type"] == "video" and not c.get("teaser")]
    if mains and isinstance(seq["meta"].get("source"), dict):
        seq["meta"]["source"]["start"] = round(mains[0]["in"], 2)
        seq["meta"]["source"]["end"] = round(M.source_out(mains[-1]), 2)
    return did


# ---------------------------------------------------------------- the whole run
STAGES = ["director", "scout", "editor", "build", "polish", "package", "judge", "done"]
STAGE_NAMES = {"director": "the Director's brief", "scout": "finding moments", "editor": "planning the edits",
               "build": "building the timelines", "polish": "the polish pass", "package": "titles and tags",
               "judge": "the Judge's review", "done": "finished"}


def progress(project: dict[str, Any], mid: str) -> dict[str, Any] | None:
    """Where a run for this video stands: {"stage", "status", "error"} or None if it never started."""
    st = (project.get("agent") or {}).get(mid)
    return {"stage": st.get("stage", ""), "status": st.get("status", ""), "error": st.get("error", "")} if st else None


def run_source(project: dict[str, Any], mid: str, opts: dict[str, Any] | None, log: Log, resume: bool = False) -> list[str]:
    """Make Shorts (or one story edit) from a source video. Returns the ids of the new sequences.

    Everything finished is saved as it goes, so a run that stops (you clicked Stop, the model failed, the app
    closed) picks up at the stage it was on with resume=True instead of starting over."""
    ed = Editor(project)
    pid = project["id"]
    m = ed.media(mid)
    t = ed.transcript(mid)
    if t is None:
        raise StageError("This video has no transcript yet: transcribe it first")
    agent = project.setdefault("agent", {})
    state: dict[str, Any] = agent.get(mid) if resume and (agent.get(mid) or {}).get("options") else {}
    if not state:
        state = agent[mid] = {"options": options(opts), "at": store.now(), "rounds": [], "built": {}, "polished": [],
                              "judged": [], "packaged": False}
    else:
        for key, empty in (("rounds", []), ("built", {}), ("polished", []), ("judged", [])):
            state.setdefault(key, empty)
        state.setdefault("packaged", False)
        if state.get("status") == "done" and not any(s["id"] in state["built"].values() for s in project["sequences"]):
            state.update(rounds=[], built={}, polished=[], judged=[], packaged=False)
            for key in ("plans", "show", "no_clips"):
                state.pop(key, None)
            log("the last run made no clips: searching the video again")
        else:
            log(f"picking up where it stopped ({STAGE_NAMES.get(state.get('stage', ''), 'the start')})")
    o = state["options"]
    story = o.get("output") == "story"

    def mark(stage: str, status: str = "running", error: str = "") -> None:
        state.update(stage=stage, status=status, error=error, updated=store.now())
        store.save_project(project)

    def live(seq_id: str) -> dict[str, Any] | None:
        return next((s for s in project["sequences"] if s["id"] == seq_id), None)

    try:
        if "brief" not in state:
            mark("director")
            log(f"director: briefing the team on \"{m.get('name')}\"")
            state["brief"] = director(m, t, o, log, pid)
        brief = state["brief"]
        rounds: list[dict] = state["rounds"]
        mark("scout")
        while True:
            if rounds and rounds[-1].get("review") is None:
                rounds[-1]["review"] = critic(m, t, brief, o, rounds, log, pid)
                log(f"critic: {rounds[-1]['review']['verdict']}, {len(kept_clips(rounds, o))} clip(s) kept so far")
            elif not rounds or (rounds[-1]["review"]["verdict"] == "REVISE" and len(rounds) < max(1, int(o["max_rounds"]))):
                rnd = scout(m, t, brief, o, rounds, log, pid)
                rounds.append(rnd)
                log(f"scout: {len(rnd['candidates'])} candidate(s)")
            else:
                break
            mark("scout")
        kept = kept_clips(rounds, o)
        if not kept:
            why = next((r.get("note") for r in reversed(rounds) if r.get("note")), "")
            state["no_clips"] = why or "the Scout and Critic kept nothing"
            mark("done", "done")
            log("no clips: the team found nothing worth clipping in this video" + (f" ({why[:160]})" if why else ""))
            return []
        state.pop("no_clips", None)
        if "plans" not in state:
            mark("editor")
            state["plans"] = edit_plans(t, brief, o, kept, log, pid)
        plans = state["plans"]
        mark("build")
        built: dict[str, str] = state["built"]
        if story and len(kept) >= 2:
            if "show" not in state:
                log("showrunner: shaping the moments into one edit")
                state["show"] = showrunner(kept, plans, brief, o, log, pid)
                mark("build")
            if not live(built.get("_story", "")):
                log(f"editor: building the story edit \"{state['show']['title'][:50]}\" from {len(state['show']['order'])} moments")
                built["_story"] = assemble_story(ed, mid, kept, plans, state["show"], o, log)["id"]
                mark("build")
        else:
            base_n = len(project["sequences"])
            for i, clip in enumerate(kept, 1):
                if live(built.get(clip["id"], "")):
                    continue
                plan = plans[clip["id"]]
                log(f"editor: building \"{(plan['hook_text'] or clip['hook'])[:50]}\" "
                    f"({plan['end'] - plan['start']:.0f}s, style {plan['style']})")
                built[clip["id"]] = assemble(ed, mid, clip, plan, o, base_n + i, log)["id"]
                mark("build")
        seqs = [s for s in (live(x) for x in built.values()) if s]
        ed_model = profile_for("editor")
        small = budget.is_local(ed_model) and budget.context_tokens(ed_model) < 16000
        if o["polish"] and small:
            log("polish pass skipped: with a small local model it adds more clutter than craft (give the model a 32k "
                "window in Settings to turn it on)")
        if o["polish"] and ed_model["provider"] != "mock" and not small:
            mark("polish")
            for seq in seqs:
                if seq["id"] in state["polished"]:
                    continue
                ed.set_sequence(seq["id"])
                try:
                    copilot.run(ed, prompts.COPILOT_POLISH.format(max_edits=5, editor_style=brief["editor_style"], extra=""),
                                log, max_steps=2, stage="editor", label="Agent polish")
                    ed.tidy_edit()
                    state["polished"].append(seq["id"])
                except StageError as e:
                    log(f"polish skipped: {e}")
                mark("polish")
        if not state["packaged"]:
            mark("package")
            try:
                package(ed, seqs, brief, o, log)
                state["packaged"] = True
            except StageError as e:
                log(f"packager failed ({e}); titles left as the hooks")
        if o["judge"]:
            mark("judge")
            cfg = store.load_settings()["judge"]
            for seq in seqs:
                if seq["id"] in state["judged"]:
                    continue
                verdict: dict[str, Any] = {}
                re_edited = False
                for attempt in range(int(cfg.get("max_fixes", 1)) + 1):
                    try:
                        verdict = judge(ed, seq, t, o, log)
                        re_edited = False
                    except StageError as e:
                        log(f"judge skipped: {e}")
                        if re_edited:
                            verdict = {}
                        break
                    log(f"judge: \"{seq['name'][:40]}\" {verdict['score']:g}/10 ({verdict['verdict']})")
                    if verdict["verdict"] != "fix" or not verdict.get("fix") or attempt >= int(cfg.get("max_fixes", 1)):
                        break
                    try:
                        did = apply_fix(ed, seq, verdict["fix"], o, brief, log)
                    except StageError as e:                 # the edit stands as it is; the verdict is kept for you
                        log(f"editor: couldn't finish the Judge's re-edit ({str(e)[:110]}); keeping the edit as it is")
                        seq["meta"].setdefault("notes", []).append("Judge asked: " + "; ".join(verdict["problems"]) + " (not re-edited)")
                        break
                    re_edited = True
                    seq["meta"].setdefault("notes", []).append("Judge asked: " + "; ".join(verdict["problems"]) + " -> re-edited")
                    log("editor: re-edited after the Judge's notes" + (f" ({len(did)} change(s))" if did else ""))
                if verdict:
                    seq["meta"]["judge"] = verdict
                    seq["meta"]["status"] = "draft" if verdict["verdict"] != "drop" else "set_aside"
                    state["judged"].append(seq["id"])
                seq["meta"]["baseline"] = fingerprint(seq)
                mark("judge")
        # Drop only the initial placeholder empty sequence ("Short 1") now that real sequences exist
        if seqs:
            project["sequences"] = [s for s in project["sequences"]
                                    if any(tr["clips"] for tr in s["tracks"]) or s.get("name") != "Short 1"] or project["sequences"][:1]
            project["active_sequence"] = seqs[0]["id"]
        project["status"] = "ready"
        mark("done", "done")
        return [s["id"] for s in seqs]
    except BaseException as e:
        from ..jobs import Cancelled

        state.update(status="stopped" if isinstance(e, Cancelled) else "error",
                     error="" if isinstance(e, Cancelled) else str(e)[:300], updated=store.now())
        try:
            store.save_project(project)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------- coach
def record_review(project: dict[str, Any], seq: dict[str, Any], decision: str, feedback: str) -> None:
    """Remember an approve/reject (with what was changed by hand) as taste evidence."""
    seq["meta"]["status"], seq["meta"]["feedback"] = decision, feedback
    with _TASTE_LOCK:
        data = store.read_json(TASTE_FILE, {}) or {}
        reviews = [r for r in data.get("reviews", []) if r.get("seq") != seq["id"]]
        reviews.append({"seq": seq["id"], "at": store.now(), "decision": decision, "feedback": feedback,
                        "title": seq["meta"].get("title") or seq["name"], "hook": seq["meta"].get("hook", ""),
                        "style": seq["meta"].get("style"), "length": round(M.content_duration(seq), 1),
                        "judge_score": (seq["meta"].get("judge") or {}).get("score"), "hand_edits": hand_edits(seq)})
        data["reviews"] = reviews[-200:]
        data["unlearned"] = int(data.get("unlearned", 0)) + 1
        store.write_json(TASTE_FILE, data)


def coach(log: Log) -> dict[str, Any]:
    """Turn the latest reviews and hand edits into the taste note every agent reads."""
    with _TASTE_LOCK:
        data = store.read_json(TASTE_FILE, {}) or {}
        reviews = data.get("reviews", [])[-30:]
        current_note = data.get("learned_guidance") or "(empty)"
    if not reviews:
        raise StageError("No reviews yet: approve or reject a few Shorts first")
    user = (f"CURRENT NOTE\n{current_note}\n\nLATEST DECISIONS\n{json_block(reviews)}\n\n"
            + prompts.COACH_FORMAT)

    def validate(d: dict) -> dict:
        if not str(d.get("learned_guidance") or "").strip():
            raise ValueError("'learned_guidance' is empty")
        return {"learned_guidance": str(d["learned_guidance"]).strip(), "changes": str(d.get("changes") or "")}

    out = call_json("coach", prompts.COACH_SYSTEM, user, validate, log)
    # Re-read under lock so reviews logged while Coach was thinking are never clobbered
    with _TASTE_LOCK:
        latest = store.read_json(TASTE_FILE, {}) or {}
        latest.update(learned_guidance=out["learned_guidance"], last_changes=out["changes"], learned_at=store.now(), unlearned=0)
        store.write_json(TASTE_FILE, latest)
    log(f"coach: {out['changes']}")
    return out
