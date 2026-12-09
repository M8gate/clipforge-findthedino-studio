"""Deterministic offline 'model' that answers every role in the right JSON format.

It reads the same prompts a real model gets, so the whole app (pipeline, Copilot, training) can be tried
without keys or a GPU. Its picks are crude: it is a wiring test, not an editor."""
from __future__ import annotations

import json
import re

_LINE = re.compile(r"^\[(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\]\s?(.*)$", re.M)
_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)
_WORD = re.compile(r"\((\d+\.\d+)\) (\S+)")


def _block(text: str) -> dict:
    m = _BLOCK.search(text)
    return json.loads(m.group(1)) if m else {}


def _num(pattern: str, text: str, default: float) -> float:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


def respond(role: str, system: str, messages: list[dict[str, str]]) -> str:
    user = messages[-1]["content"]
    if not isinstance(user, str):  # a message with frames attached
        user = next((p.get("text", "") for p in user if isinstance(p, dict) and p.get("type") == "text"), "")
    fn = {"director": _director, "scout": _scout, "critic": _critic, "editor": _editor, "package": _package,
          "judge": _judge, "coach": _coach, "copilot": _copilot, "analyst": _analyst, "trainer": _trainer,
          "showrunner": _showrunner, "librarian": _librarian, "producer": _producer}.get(role)
    if role == "editor" and "STRETCHES WITH NO TALKING" in user:
        return json.dumps(_quiet(user))
    if fn is _copilot and len(messages) > 1:
        return json.dumps(_copilot_more(str(messages[0]["content"]), user) if len(messages) == 3
                          else {"say": "Done.", "actions": [], "done": True})
    return json.dumps(fn(system, user), indent=1) if fn else "OK"


def _director(system, user):
    return {"video_summary": "Mock summary of the video.", "audience": "Viewers of this creator.",
            "clip_criteria": ["clear hook", "complete thought", "strong ending"],
            "scout_instructions": "Prefer moments with questions, strong opinions or surprising facts.",
            "critic_rubric": "Keep clips that stand alone and end on a payoff.",
            "editor_style": "Fast pacing, punchy hook text.", "packager_style": "Plain, accurate titles."}


def _scout(system, user):
    lo = _num(r"(\d+)-\d+ seconds", system, 15)
    hi = _num(r"\d+-(\d+) seconds", system, 60)
    want = int(_num(r"up to (\d+) clip", user, 5))
    target = (lo + hi) / 2
    lines = [(float(a), float(b), t) for a, b, t in _LINE.findall(user.split("TRANSCRIPT", 1)[-1])]
    windows, cur = [], []
    for line in lines:
        cur.append(line)
        if cur[-1][1] - cur[0][0] >= target:
            windows.append(cur)
            cur = []
    if cur and (cur[-1][1] - cur[0][0] >= lo or not windows):
        windows.append(cur)
    cands = []
    for w in windows:
        text = " ".join(t for _, _, t in w)
        score = min(10, 4 + text.count("?") + text.count("!") + len(text) // 400)
        cands.append({"start": w[0][0], "end": w[-1][1], "hook": text[:80], "setup": w[0][2][:120],
                      "payoff": w[-1][2][:120], "summary": text[:160], "why": "mock pick", "score": score})
    cands.sort(key=lambda c: -c["score"])
    return {"candidates": cands[:want]}


def _critic(system, user):
    rnd = int(_num(r"Review round (\d+) of", user, 1))
    last = int(_num(r"Review round \d+ of (\d+)", user, 1))
    clips = _block(user).get("clips", [])
    out = [{"id": c["id"], "decision": "keep", "notes": "fine", "start": None, "end": None} for c in clips]
    if rnd < last and len(out) > 2:
        out[-1].update(decision="drop", notes="weakest candidate")
        return {"verdict": "REVISE", "clips": out,
                "revision_prompt": "Replace the dropped clip with a moment that has a clearer payoff."}
    return {"verdict": "PASS", "clips": out, "revision_prompt": ""}


def _editor(system, user):
    style = (re.search(r'always "([\w\-]+)"', system, re.I) or re.search(r'- "([\w\-]+)":', system) or [None, "hype"])[1]
    out = []
    for c in _block(user).get("clips", []):
        words = (c.get("hook") or c.get("summary") or "Watch this").split()
        s, e = c.get("scout_start"), c.get("scout_end")
        mid = s + (e - s) * 0.6
        out.append({"id": c["id"], "start": s, "end": e, "hook_text": " ".join(words[:6]),
                    "emphasis_words": [w.strip(".,!?") for w in words if len(w) > 6][:3], "style": style,
                    "framing": "fill", "crop_x": 0.5, "cut_silences": True, "remove": [],
                    "punch_ins": [{"at": round(mid, 2), "dur": 1.2}],
                    "effects": [{"at": round(s + (e - s) * 0.85, 2), "type": "flash", "dur": 0.3}],
                    "sfx": [{"at": round(mid, 2), "sound": "whoosh"}], "text_overlays": [],
                    "beats": [{"at": s, "label": "hook", "note": "opening line"}, {"at": round(mid, 2), "label": "payoff", "note": "the point"}],
                    "cold_open": {"from": round(mid, 2), "to": round(mid + 2.5, 2)} if e - s > 25 else None,
                    "music": (re.findall(r'track name from this list: "([\w\-]+)"', system) or ["none"])[0],
                    "ending": "freeze"})
    return {"clips": out}


def _showrunner(system, user):
    ids = [m["id"] for m in _block(user).get("moments", [])]
    return {"order": ids, "title": "Mock story edit", "cards": {i: f"Part {n}" for n, i in enumerate(ids[1:], 2)},
            "transitions": {i: "whip" for i in ids[1:]}, "style": "storytime", "music": "none",
            "closing_text": "That's the whole story", "ending": "fade", "why": "mock: kept the order given"}


def _librarian(system, user):
    return {"sounds": {s["name"]: {"desc": f"(mock) {s['file']}: a {s.get('seconds')}s {s['kind']}", "mood": "upbeat" if s["kind"] == "music" else ""}
                       for s in _block(user).get("sounds", [])}}


def _package(system, user):
    out = []
    for c in _block(user).get("clips", []):
        text = (c.get("hook") or c.get("text") or "A moment worth watching").strip()
        title = " ".join(text.split()[:9]).rstrip(".,") or "Watch this"
        out.append({"id": c["id"], "title": title[:68], "description": f"{title}.\n{c.get('credit', '')}".strip(),
                    "tags": ["shorts", "clip", "viral", "fyp", "moments"]})
    return {"clips": out}


def _quiet(user):
    """Stretches with no talking: the Mock keeps one when something is said right after it and the picture moves."""
    return {"stretches": [{"id": q["id"], "keep": not q.get("said_after", "").startswith("(") and q.get("picture") != "nearly still",
                           "why": "mock: the talk right after it reacts to it"} for q in _block(user).get("stretches", [])]}


def _judge(system, user):
    d = _block(user)
    words = len(str(d.get("text", "")).split())
    score = 8 if words >= 25 else 6
    return {"score": score, "verdict": "pass" if score >= _num(r"when the score is (\d+)", system, 7) else "fix",
            "strengths": "Complete thought with a clear start.", "problems": [] if score >= 7 else ["short on context"],
            "fix": None if score >= 7 else {"start_earlier": 2.0, "end_later": 0.0, "hook_text": None, "style": None,
                                            "notes": ""}}


def _coach(system, user):
    liked = len(re.findall(r'"decision": "approved"', user))
    return {"learned_guidance": f"- (mock) {liked} approved clip(s) so far: keep hooks short and cuts tight.",
            "changes": "Mock coach: counted approvals."}


_PUT_BACK = re.compile(r"put (it |that |them |everything )?back|add (it |that )?back|restore|was cut|got cut|cut out")


def _copilot_more(first, last):
    """The Mock's second turn: when it asked to see the source, put back the longest cut (or all of them)."""
    req = first.split("REQUEST", 1)[-1].split("TIMELINE", 1)[0].strip().lower()
    whole = re.search(r"restore_source\((\d+(?:\.\d+)?), (\d+(?:\.\d+)?)\) puts them all back", last)
    if not (_PUT_BACK.search(req) and whole):
        return {"say": "Done.", "actions": [], "done": True}
    gaps = [(float(a), float(b)) for a, b in re.findall(r"CUT\s+(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)", last)]
    a, b = (float(whole.group(1)), float(whole.group(2))) if "everything" in req or " all" in req or not gaps         else max(gaps, key=lambda g: g[1] - g[0])
    return {"say": "Putting it back.", "actions": [{"tool": "restore_source", "args": {"start": a, "end": b}}], "done": True}


def _copilot(system, user):
    req = user.split("REQUEST", 1)[-1].split("TIMELINE", 1)[0].strip().lower()
    if "finishing this short" in req:
        return {"say": "Looks good as is.", "actions": [], "done": True}
    words = [(float(t), w) for t, w in _WORD.findall(user.split("TRANSCRIPT", 1)[-1])]
    mid = words[len(words) // 2][0] if words else 1.0
    at = _num(r"at (\d+(?:\.\d+)?)\s*s", req, mid)
    acts = []
    styles = re.findall(r'- "([\w\-]+)":', system)
    named = next((s for s in styles if s.replace("_", " ") in req or s in req), None)
    if "silence" in req or "pause" in req or "tighten" in req:
        acts.append({"tool": "remove_silences", "args": {}})
    if "filler" in req or re.search(r"\bums?\b", req):
        acts.append({"tool": "remove_fillers", "args": {}})
    if named and "caption" in req:
        acts.append({"tool": "set_captions", "args": {"style": named}})
    elif named:
        acts.append({"tool": "apply_style", "args": {"style": named}})
    elif "caption" in req:
        mode = next((m for m in ("karaoke", "box", "word", "typewriter", "plain", "pop") if m in req), None)
        acts.append({"tool": "set_captions", "args": {"enabled": "remove" not in req and "off" not in req,
                                                      **({"mode": mode} if mode else {})}})
    for fx in ("shake", "flash", "glitch", "whip", "letterbox", "vignette"):
        if fx in req:
            acts.append({"tool": "add_fx", "args": {"effect": fx, "at": at}})
    if "zoom" in req or "punch" in req:
        acts.append({"tool": "add_fx", "args": {"effect": "slow_zoom" if "slow" in req else "punch", "at": at}})
    m = re.search(r'hook[^"\']*["\'](.+?)["\']', user.split("REQUEST", 1)[-1].split("TIMELINE", 1)[0])
    if m:
        acts.append({"tool": "set_hook", "args": {"text": m.group(1)}})
    if "black and white" in req or "b&w" in req:
        acts.append({"tool": "set_grade", "args": {"target": "all", "look": "bw_drama"}})
    for look in ("cinematic", "punchy", "vintage", "moody", "warm"):
        if look in req and not named:
            acts.append({"tool": "set_grade", "args": {"target": "all", "look": "warm_glow" if look == "warm" else look}})
    for snd in ("whoosh", "boom", "ding", "pop", "riser", "impact"):
        if snd in req:
            acts.append({"tool": "add_sfx", "args": {"sound": snd, "at": at}})
    if "reframe" in req and ("undo" in req or "clear" in req or "remove" in req):
        acts.append({"tool": "clear_reframe", "args": {}})
    elif "reframe" in req or "follow" in req or "track" in req or ("keep" in req and "frame" in req):
        who = re.search(r"p\d+", req)
        who = who.group(0) if who else next((v for k, v in (("left", "left"), ("right", "right"), ("middle", "center"),
                                                             ("center", "center"), ("everyone", "all"), ("both", "all"))
                                             if k in req), "largest")
        acts.append({"tool": "auto_reframe", "args": {"person": who}})
    elif "who is" in req or "who's" in req or "people" in req or "subjects" in req:
        acts.append({"tool": "find_subjects", "args": {}})
    if not acts and _PUT_BACK.search(req):
        return {"say": "Looking at what was cut.", "actions": [{"tool": "get_source", "args": {}}], "done": False}
    if not acts:
        return {"say": "The offline Mock model only understands simple commands (remove silences, captions, a style "
                       "name, zoom, shake, a look, a sound, follow a person, put back what was cut). Pick a real model in Settings for free-form requests.",
                "actions": [], "done": True}
    return {"say": f"On it: {len(acts)} change(s).", "actions": acts, "done": True}


def _analyst(system, user):
    d = _block(user)
    m = d.get("measured", {})
    fast = float(m.get("seconds_per_cut") or 9) < 3.5
    style = (re.findall(r'- "([\w\-]+)":', user) or ["hype"])[0]
    return {"summary": "Mock analysis from measurements only (the Mock model can't watch).",
            "format": "talking head", "hook": {"type": "bold claim", "first_line": str(d.get("first_words", ""))[:80],
                                               "seconds_to_point": m.get("first_words_at") or 0.5, "why": "starts fast"},
            "structure": ["0-2s: hook", "middle: build", "end: payoff"],
            "pacing": {"feel": "fast" if fast else "steady", "cuts": "jump cuts" if fast else "long takes",
                       "zooms": "occasional punch-ins", "transitions": "hard cuts"},
            "captions": {"present": True, "words_per_screen": 3, "case": "upper", "position": "lower",
                         "highlight": "active word colour", "font_feel": "heavy sans", "text_color": "#FFFFFF",
                         "highlight_color": "#FFE600"},
            "on_screen_text": "unknown", "framing": "fill", "color_look": "unknown",
            "audio": {"music": "quiet bed" if m.get("music_bed") else "none", "sfx": "a few", "voice": "clear"},
            "retention_devices": ["fast first line", "captions on every word"], "ending": "ends on the payoff",
            "rules": [f"Say the first word within {m.get('first_words_at') or 0.5}s",
                      f"Cut about every {m.get('seconds_per_cut') or 3}s", "Caption every word in 3-word pages",
                      "End on the payoff sentence", "Keep it under 40 seconds"],
            "closest_style": style}


def _trainer(system, user):
    d = _block(user)
    agg = d.get("averages", {})
    return {"name": "Mock playbook", "summary": "Built by the offline Mock model from measurements only. "
            "Pick a real model for the Trainer to get a real playbook.",
            "rules": {"hook": [f"First word within {agg.get('first_words_at', 0.5)}s", "Open on the boldest line"],
                      "structure": ["Setup, build, payoff", "End right after the payoff"],
                      "pacing": [f"A cut about every {agg.get('seconds_per_cut', 3)}s", "Remove pauses over 0.4s"],
                      "captions": ["3 words per screen", "Highlight the spoken word"],
                      "framing_and_look": ["Fill the frame", "Punchy colour"],
                      "sound": ["A whoosh into each zoom", "No music under fast talk"],
                      "packaging": ["Curiosity title under 60 characters", "5-8 tags"],
                      "avoid": ["Slow intros", "Text covering the face"]},
            "director_notes": "Pick moments that open on a bold line.", "editor_notes": "Cut tight, zoom on beats.",
            "packager_notes": "Short curiosity titles.", "judge_notes": "Be strict about the first two seconds.",
            "style": {"base": "hype", "caption_mode": "pop", "caption_case": "upper", "words_per_screen": 3,
                      "caption_position": "lower", "font_feel": "heavy sans", "text_color": "#FFFFFF",
                      "highlight_color": "#FFE600", "look": "punchy", "framing": "fill", "cut_silences": True,
                      "punch_every_seconds": 4, "slow_zoom": False, "transition": "cut", "progress_bar": True,
                      "music_mood": "none"}}


def _producer(system, user):
    """A plan from the brief; on later turns, the same plan with the asked-for line changed."""
    msg = user.split("USER'S NEW MESSAGE:", 1)[-1].strip()
    brief = user.split("BRIEF:", 1)[-1].splitlines()[0].strip() or msg
    length = int(_num(r"TARGET: about (\d+) seconds", user, 30))
    plan = _block(user.split("CURRENT PLAN:", 1)[-1]) if "CURRENT PLAN:" in user else {}
    refs = re.findall(r"^- (r\d+) ", user, re.M)
    if plan.get("shots"):
        low = msg.lower()
        if "hook" in low or "opening" in low:
            plan["shots"][0]["narration"] = "Nobody tells you this part."
            return {"reply": "(mock) Rewrote the opening line and left the other shots alone.", "plan": plan}
        if "review" in low or "?" in low:
            return {"reply": "(mock) The plan reads fine. The offline Mock model can't really judge it: pick a real "
                             "model for the Producer in Settings.", "plan": None}
        plan["shots"][-1]["narration"] = "And that is the whole story."
        return {"reply": "(mock) Changed the closing line.", "plan": plan}
    topic = " ".join(brief.split()[:8]).rstrip(".,") or "this idea"
    beats = [("Stop scrolling. Here is something about " + topic + ".", "wide establishing shot"),
             ("It starts smaller than you would think.", "close detail shot"),
             ("Then one thing changes everything.", "the turning point, dramatic light"),
             ("Here is what that looks like up close.", "slow reveal of the result"),
             ("Most people never notice it.", "people passing by, shallow focus"),
             ("Now you will see it everywhere.", "final hero shot, pulling back")]
    count = max(3, min(len(beats), round(length / 6)))
    shots = [{"id": f"s{i + 1}", "narration": line, "seconds": 0, "text": "", "motion": "slow push in",
              "visual": f"{topic}: {what}, natural light, shot on a 35mm lens, shallow depth of field",
              "refs": refs[:1] if i == 0 else []} for i, (line, what) in enumerate(beats[:count])]
    styles = re.findall(r'- "([\w\-]+)":', system)
    return {"reply": f"(mock) Drafted {count} shots for a {length}s video. The offline Mock model writes filler: "
                     "pick a real model for the Producer in Settings for a real script.",
            "plan": {"title": topic.title()[:68], "logline": f"A short look at {topic}.",
                     "look": "Cinematic realism, warm natural light, soft film grain, teal and amber palette.",
                     "voice": "Calm, curious, medium pace.", "music": "none", "style": styles[0] if styles else "",
                     "hook_text": "WAIT FOR IT", "tags": ["shorts", "story", "ai"], "shots": shots}}
