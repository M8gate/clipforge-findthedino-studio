"""The edit operations. One Editor holds a project and its active sequence; the UI and the AI agents make
every change through it, so they have exactly the same capabilities, and every change is undoable.

Methods decorated with @tool are also listed in TOOLS: that is the catalog the agents are given."""
from __future__ import annotations

import copy
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from .. import store
from ..media import probe, sfx as sfxlib
from ..media import transcript as T
from . import effects as FX
from . import model as M
from . import styles as ST

TOOLS: dict[str, dict[str, Any]] = {}
FILLERS = {"um", "uh", "uhh", "umm", "erm", "er", "hmm", "mm", "uhm", "ah"}
POSITIONS = {"top": 0.15, "upper": 0.3, "center": 0.5, "lower": 0.66, "bottom": 0.8}
CLIP_PROPS = {"x", "y", "scale", "rotation", "opacity", "fit", "bg", "crop", "flip", "volume", "mute", "fade_in",
              "fade_out", "afade_in", "afade_out", "blend", "text", "width", "anim_in", "anim_out", "anim_dur", "lut",
              "region", "name", "duck", "enhance", "emphasis", "auto", "role"}


class EditError(Exception):
    pass


def tool(desc: str, **params: str) -> Callable:
    def deco(fn: Callable) -> Callable:
        TOOLS[fn.__name__] = {"name": fn.__name__, "desc": desc, "params": params}
        return fn
    return deco


def tool_catalog(names: list[str] | None = None, compact: bool = False) -> str:
    """The tools as an agent reads them. compact: one short line each, for models with a small context window."""
    lines = []
    for name, t in TOOLS.items():
        if names and name not in names:
            continue
        if compact:
            args = ", ".join(k + ("?" if "?" in v.split(":")[0] else "") for k, v in t["params"].items())
            lines.append(f"- {name}({args}): {t['desc'].split('. ')[0].split(': ')[0][:90]}")
        else:
            args = ", ".join(f"{k} ({v})" for k, v in t["params"].items()) or "no arguments"
            lines.append(f"- {name}: {t['desc']} Args: {args}")
    return "\n".join(lines)


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- the webcam-on-top stream layout
def stream_layout(project: dict[str, Any]) -> dict[str, Any] | None:
    """The saved webcam position that applies to a project: its own, else the one saved for its channel.
    {"face": [x, y, w, h], "content": [x, y, w, h] or None, "split": share of the height or None}; None when
    there is none, or it was turned off for this project."""
    if "stream_layout" in project:
        lay = project["stream_layout"]
    else:
        channel = (project.get("source") or {}).get("channel") or ""
        lay = (store.load_settings().get("stream_layouts") or {}).get(channel) if channel else None
    return lay if isinstance(lay, dict) and lay.get("face") else None


def save_stream_layout(project: dict[str, Any], layout: dict[str, Any] | None, channel_too: bool = False) -> None:
    """Remember (or, with None, turn off) the webcam position for a project, and for its whole channel if asked."""
    project["stream_layout"] = dict(layout) if layout else {}
    channel = (project.get("source") or {}).get("channel") or ""
    if channel_too and channel:
        saved = dict(store.load_settings().get("stream_layouts") or {})
        if layout:
            saved[channel] = dict(layout)
        else:
            saved.pop(channel, None)
        store.save_settings({"stream_layouts": saved})


def _box(r: Any, whole: bool = False) -> list[float] | None:
    """[x, y, w, h] as fractions of the frame, kept inside it; None if it is not a usable rectangle."""
    try:
        x, y, w, h = [float(v) for v in r][:4]
    except (TypeError, ValueError):
        return [0.0, 0.0, 1.0, 1.0] if whole else None
    x, y = min(0.97, max(0.0, x)), min(0.97, max(0.0, y))
    w, h = min(w, 1 - x), min(h, 1 - y)
    if w < 0.03 or h < 0.03:
        return [0.0, 0.0, 1.0, 1.0] if whole else None
    return [round(v, 4) for v in (x, y, w, h)]


def stack_split(mw: float, mh: float, face: list[float], W: float, H: float) -> float:
    """The share of the frame's height the webcam box fills when it is shown whole across the full width."""
    return round(min(0.52, max(0.28, (W * face[3] * mh / max(1e-6, face[2] * mw)) / H)), 3)


def stack_geometry(mw: float, mh: float, face: list[float], content: list[float] | None, split: float,
                   W: float, H: float) -> dict[str, Any]:
    """How the two panels sit: the webcam box fills the top `split` of the frame, the content box fills the
    rest, and where the content has to be cropped to fill its panel the crop slides away from the webcam so the
    webcam isn't shown twice. Returns the source crops [left, top, right, bottom] and the content's x, y."""
    fx, fy, fw, fh = face
    cx, cy, cw, ch = content or [0.0, 0.0, 1.0, 1.0]
    rw, rh = float(W), H * (1 - split)
    scale = max(rw / (mw * cw), rh / (mh * ch))
    pos = []
    for shown, f0, f1 in ((rw / (mw * cw * scale), (fx - cx) / cw, (fx + fw - cx) / cw),
                          (rh / (mh * ch * scale), (fy - cy) / ch, (fy + fh - cy) / ch)):
        start = (1 - shown) / 2                                  # the part that shows: centred...
        if shown < 0.999:                                        # ...then moved off the webcam as far as the box allows
            start = max(start, min(f1, 1 - shown)) if (f0 + f1) / 2 < 0.5 else min(start, max(f0 - shown, 0.0))
        pos.append(round((0.5 - start) / shown, 4))
    return {"top_crop": [fx, fy, round(max(0.0, 1 - fx - fw), 4), round(max(0.0, 1 - fy - fh), 4)],
            "bottom_crop": [cx, cy, round(max(0.0, 1 - cx - cw), 4), round(max(0.0, 1 - cy - ch), 4)],
            "x": pos[0], "y": pos[1]}


class Editor:
    def __init__(self, project: dict[str, Any]):
        self.project = project
        self.lock = threading.RLock()
        self.listeners: list[Callable[[str], None]] = []
        self._undo: dict[str, list[tuple[str, dict]]] = {}
        self._redo: dict[str, list[tuple[str, dict]]] = {}
        self._depth = 0
        self._words: dict[str, list[dict[str, Any]]] = {}
        self.dirty = False
        self.last_label = ""
        if not project["sequences"]:
            project["sequences"].append(M.new_sequence("Short 1"))
        self.seq = next((s for s in project["sequences"] if s["id"] == project.get("active_sequence")),
                        project["sequences"][0])
        project["active_sequence"] = self.seq["id"]

    # ------------------------------------------------------------ plumbing
    @property
    def dir(self) -> Path:
        return store.project_dir(self.project["id"])

    def notify(self, what: str = "seq") -> None:
        for fn in list(self.listeners):
            try:
                fn(what)
            except Exception:  # noqa: BLE001 - a broken listener must not break an edit
                pass

    def snapshot(self, label: str) -> None:
        stack = self._undo.setdefault(self.seq["id"], [])
        stack.append((label, copy.deepcopy(self.seq)))
        del stack[:-120]
        self._redo[self.seq["id"]] = []
        self.last_label = label

    @contextmanager
    def action(self, label: str) -> Iterator[None]:
        """Group changes into one undo step; nested actions join the outer one. Rolls back on exception."""
        with self.lock:
            outer = self._depth == 0
            if outer:
                self.snapshot(label)
            self._depth += 1
            failed = False
            try:
                yield
            except BaseException:
                failed = True
                if outer:
                    stack = self._undo.get(self.seq["id"]) or []
                    if stack:
                        _lbl, prev = stack.pop()
                        self.seq.clear()
                        self.seq.update(prev)
                raise
            finally:
                self._depth -= 1
                if outer and not failed:
                    self.tidy()
        if outer and not failed:
            self.notify("seq")

    def tidy(self) -> None:
        self._sync_stack()
        for tr in self.seq["tracks"]:
            M.sort_track(tr)
        self._sync_captions()
        self.dirty = True

    def touch(self) -> None:
        """After a direct change (an interactive drag): tidy and tell the UI."""
        with self.lock:
            self.tidy()
        self.notify("seq")

    def _swap(self, src: dict[str, list], dst: dict[str, list]) -> str | None:
        with self.lock:
            stack = src.get(self.seq["id"]) or []
            if not stack:
                return None
            label, state = stack.pop()
            dst.setdefault(self.seq["id"], []).append((label, copy.deepcopy(self.seq)))
            self.seq.clear()
            self.seq.update(state)
            self.dirty = True
        self.notify("seq")
        return label

    def undo(self) -> str | None:
        return self._swap(self._undo, self._redo)

    def redo(self) -> str | None:
        return self._swap(self._redo, self._undo)

    def can_undo(self) -> bool:
        with self.lock:
            return bool(self._undo.get(self.seq["id"]))

    def can_redo(self) -> bool:
        with self.lock:
            return bool(self._redo.get(self.seq["id"]))

    def save(self) -> None:
        with self.lock:
            self.project["active_sequence"] = self.seq["id"]
            store.save_project(self.project)
            self.dirty = False

    def set_sequence(self, seq_id: str) -> None:
        changed = False
        with self.lock:
            seq = next((s for s in self.project["sequences"] if s["id"] == seq_id), None)
            if seq is not None and seq is not self.seq:
                self.seq = seq
                self.project["active_sequence"] = seq_id
                changed = True
        if changed:
            self.notify("sequence")

    def add_sequence(self, name: str | None = None, clone: bool = False) -> dict[str, Any]:
        with self.lock:
            seq = M.clone_sequence(self.seq, name) if clone else M.new_sequence(name or f"Short {len(self.project['sequences']) + 1}")
            self.project["sequences"].append(seq)
            self.dirty = True
        self.set_sequence(seq["id"])
        return seq

    def remove_sequence(self, seq_id: str) -> None:
        with self.lock:
            if len(self.project["sequences"]) <= 1:
                raise EditError("A project needs at least one sequence")
            self.project["sequences"] = [s for s in self.project["sequences"] if s["id"] != seq_id]
            self._undo.pop(seq_id, None)
            self._redo.pop(seq_id, None)
            self.dirty = True
            if self.seq["id"] == seq_id:
                self.seq = self.project["sequences"][0]
                self.project["active_sequence"] = self.seq["id"]
        self.notify("sequence")

    @property
    def duration(self) -> float:
        return M.seq_duration(self.seq)

    def clip(self, clip_id: str) -> dict[str, Any]:
        _tr, c = M.find_clip(self.seq, clip_id)
        if c is None:
            raise EditError(f"No clip with id {clip_id!r}. Use get_timeline to see the ids.")
        return c

    def _targets(self, target: str | None, types: tuple[str, ...] = ("video", "image")) -> list[dict[str, Any]]:
        """'all'/None = every clip of those types on the main picture track; else one clip id."""
        if not target or target == "all":
            return [c for c in M.main_track(self.seq)["clips"] if c["type"] in types]
        return [self.clip(target)]

    # ------------------------------------------------------------ media and transcripts
    def add_media(self, path: str, name: str | None = None, **extra: Any) -> str:
        path = str(Path(path))
        with self.lock:
            for mid, m in self.project["media"].items():
                if m["path"] == path:
                    return mid
        info = probe.probe(path)
        mid = store.new_id("m")
        with self.lock:
            for existing_id, m in self.project["media"].items():
                if m["path"] == path:
                    return existing_id
            self.project["media"][mid] = {"id": mid, "path": path, "name": name or Path(path).stem, "proxy": "",
                                          "transcript": "", **info, **extra}
            self.dirty = True
        self.notify("media")
        return mid

    def media(self, mid: str) -> dict[str, Any]:
        m = self.project["media"].get(mid)
        if not m:
            raise EditError(f"No media {mid!r}")
        return m

    def words(self, mid: str) -> list[dict[str, Any]]:
        """A media file's word-timed transcript ([] when it has none yet)."""
        if mid not in self._words:
            m = self.project["media"].get(mid) or {}
            data = store.read_json(self.dir / m["transcript"]) if m.get("transcript") else None
            self._words[mid] = T.all_words(data) if data else []
        return self._words[mid]

    def set_transcript(self, mid: str, transcript: dict[str, Any]) -> None:
        name = f"transcript_{mid}.json"
        store.write_json(self.dir / name, transcript)
        self.media(mid)["transcript"] = name
        self._words.pop(mid, None)
        with self.lock:
            self._sync_captions()
        self.dirty = True
        self.notify("media")

    def transcript(self, mid: str) -> dict[str, Any] | None:
        m = self.project["media"].get(mid) or {}
        return store.read_json(self.dir / m["transcript"]) if m.get("transcript") else None

    def fix_word(self, mid: str, src_s: float, text: str) -> None:
        """Correct a transcript word (captions everywhere follow)."""
        data = self.transcript(mid)
        if not data:
            return
        for seg in data["segments"]:
            for w in seg["words"]:
                if abs(w["s"] - src_s) < 0.005:
                    w["w"] = text
            seg["text"] = " ".join(w["w"] for w in seg["words"])
        with self.action("Fix caption word"):
            store.write_json(self.dir / self.media(mid)["transcript"], data)
            self._words.pop(mid, None)

    def timeline_words(self) -> list[dict[str, Any]]:
        """Every spoken word on the main track, in timeline seconds."""
        out: list[dict[str, Any]] = []
        for c in M.main_track(self.seq)["clips"]:
            if c["type"] != "video" or c.get("mute"):
                continue
            a, b = c["in"], M.source_out(c)
            for w in self.words(c["media"]):
                if w["s"] < a - 0.02:
                    continue
                if w["s"] >= b - 0.03:
                    break
                s = M.timeline_time(c, max(w["s"], a))
                e = min(M.timeline_time(c, w["e"]), M.clip_end(c))
                out.append({"w": w["w"], "s": round(s, 3), "e": round(max(e, s + 0.04), 3), "mid": c["media"],
                            "src": w["s"], "clip": c["id"]})
        out.sort(key=lambda w: w["s"])
        return out

    def _sync_captions(self) -> None:
        tw = None
        for _tr, c in M.iter_clips(self.seq, ("text",)):
            if c["type"] == "captions" and c.get("auto"):
                if tw is None:
                    tw = [w for w in self.timeline_words() if not T.is_tag(w["w"])]
                c["start"] = 0.0
                c["dur"] = max(M.MIN_DUR, M.content_duration(self.seq))
                c["words"] = [{"w": w["w"], "s": w["s"], "e": w["e"]} for w in tw]

    def sentences(self) -> list[dict[str, Any]]:
        """Sentence spans on the timeline: [{s, e, text}]."""
        out, cur = [], []
        tw = self.timeline_words()
        for i, w in enumerate(tw):
            cur.append(w)
            nxt = tw[i + 1] if i + 1 < len(tw) else None
            if w["w"].rstrip('"\'').endswith((".", "?", "!")) or nxt is None or nxt["s"] - w["e"] > 0.7:
                out.append({"s": cur[0]["s"], "e": cur[-1]["e"], "text": " ".join(x["w"] for x in cur)})
                cur = []
        return out

    # ------------------------------------------------------------ reading (for agents)
    @tool("Read the current timeline: every track and clip with ids, times and key settings.")
    def get_timeline(self) -> str:
        seq = self.seq
        lines = [f'SEQUENCE "{seq["name"]}" {seq["width"]}x{seq["height"]} {seq["fps"]:g}fps, '
                 f'duration {self.duration:.2f}s, style: {seq["meta"].get("style") or "none"}',
                 "TRACKS (top to bottom):"]
        for tr in seq["tracks"]:
            items = []
            for c in tr["clips"]:
                span = f'{c["start"]:.2f}-{M.clip_end(c):.2f}'
                if c["type"] in ("video", "image"):
                    extra = f'src {c["in"]:.2f}-{M.source_out(c):.2f} fit={c.get("fit")}'
                    if c.get("speed", 1) != 1:
                        extra += f' speed={c["speed"]:g}'
                    if c.get("transition"):
                        extra += f' transition={c["transition"]["type"]}'
                    if c.get("scale", 1) != 1:
                        extra += f' zoom={c["scale"]:g}'
                    if c.get("kf"):
                        extra += ' keyframes=' + ",".join(f'{p}({len(v)})' for p, v in c["kf"].items() if v)
                    if c.get("reframe"):
                        extra += f' follows={c["reframe"].get("who", "subject")}'
                    items.append(f'{c["id"]} {c["type"]} {span} {extra}')
                elif c["type"] == "text":
                    items.append(f'{c["id"]} text {span} "{c["text"][:50]}" y={c.get("y", 0.5):.2f}')
                elif c["type"] == "captions":
                    st = c["style"]
                    items.append(f'{c["id"]} captions {span} ({len(c.get("words") or [])} words, mode={st.get("mode")}, '
                                 f'font={st.get("font")}, emphasis={c.get("emphasis") or []})')
                elif c["type"] == "fx":
                    items.append(f'{c["id"]} {c["effect"]} {span}')
                elif c["type"] == "audio":
                    m = self.project["media"].get(c["media"], {})
                    items.append(f'{c["id"]} {c.get("role", "audio")} "{m.get("name", "")}" {span} vol={c.get("volume", 1):g}')
            lines.append(f' {tr["name"]} [{tr["kind"]}]: ' + ("; ".join(items) if items else "(empty)"))
        kept = self.kept_stretches()
        if kept:
            lines.append("KEPT ON PURPOSE (leave these in unless the user asks; tightening the edit skips them): "
                         + "; ".join(f"{a:.2f}-{b:.2f}s" + (f" ({why})" if why else "") for a, b, why in kept[:8]))
        return "\n".join(lines)

    @tool("Read what is said on the timeline, word by word with timeline seconds.")
    def get_transcript(self) -> str:
        tw = self.timeline_words()
        return " ".join(f'({w["s"]:.2f}) {w["w"]}' for w in tw) if tw else "(no speech transcript on this timeline)"

    # ------------------------------------------------------------ building blocks
    def _place(self, kind: str, name: str, start: float, dur: float) -> dict[str, Any]:
        """A track of this kind with room at start; a new one if they are all busy there."""
        cands = M.tracks_of(self.seq, kind)
        named = [t for t in cands if t["name"].lower().startswith(name.lower())]
        reserved = ("music", "captions", "main", "webcam")               # tracks with a job: nothing else spills onto them
        others = [t for t in cands if t not in named and not t["name"].lower().startswith(reserved)]
        for tr in named + others:
            if not tr.get("locked") and M.free_at(tr, start, dur):
                return tr
        tr = M.new_track(kind, f"{name} {len(cands) + 1}")
        idx = next((i for i, t in enumerate(self.seq["tracks"]) if t["kind"] == kind), len(self.seq["tracks"]))
        self.seq["tracks"].insert(idx, tr)
        return tr

    def add_media_clip(self, mid: str, at: float | None = None, in_: float = 0.0, dur: float | None = None,
                       track_id: str | None = None, **props: Any) -> dict[str, Any]:
        m = self.media(mid)
        with self.action("Add clip"):
            if m["kind"] == "audio":
                dur = dur or max(M.MIN_DUR, m["duration"] - in_)
                at = self.duration if at is None else at
                tr = M.find_track(self.seq, track_id) if track_id else self._place("audio", "Music", at, dur)
                if tr is None:
                    raise EditError(f"No track {track_id!r}")
                c = M.audio_clip(mid, at, in_, dur, **props)
            else:
                dur = dur or (4.0 if m["kind"] == "image" else max(M.MIN_DUR, m["duration"] - in_))
                main = M.main_track(self.seq)
                if track_id:
                    tr = M.find_track(self.seq, track_id)
                    if tr is None:
                        raise EditError(f"No track {track_id!r}")
                    at = at if at is not None else max((M.clip_end(c) for c in tr["clips"]), default=0.0)
                elif at is None:
                    tr, at = main, max((M.clip_end(c) for c in main["clips"]), default=0.0)
                else:
                    tr = main if M.free_at(main, at, dur) else self._place("video", "Overlay", at, dur)
                c = M.video_clip(mid, at, in_, dur, kind=m["kind"], **props)
                if not m.get("has_audio"):
                    c["mute"] = True
            c["name"] = m.get("name", "")
            tr["clips"].append(c)
        return c

    def remove_clips(self, clip_ids: list[str], ripple: bool = False) -> None:
        with self.action("Delete"):
            spans = []
            for tr in self.seq["tracks"]:
                if tr.get("locked"):
                    continue
                for c in tr["clips"]:
                    if c["id"] in clip_ids and tr is M.main_track(self.seq):
                        spans.append((c["start"], M.clip_end(c)))
                tr["clips"] = [c for c in tr["clips"] if c["id"] not in clip_ids]
            if ripple:
                for s, e in sorted(spans, reverse=True):
                    self._close_gap(s, e)

    def _close_gap(self, s: float, e: float) -> None:
        gap = e - s
        if gap <= 0:
            return
        for tr in self.seq["tracks"]:
            if tr.get("locked"):
                continue
            for c in tr["clips"]:
                if c.get("role") == "music":
                    continue
                if c["start"] >= e - 1e-3:
                    c["start"] = round(max(0.0, c["start"] - gap), 4)
        self.seq["markers"] = [dict(m, t=round(max(0.0, m["t"] - gap), 3) if m["t"] >= e - 1e-3 else m["t"])
                               for m in self.seq["markers"] if not (s <= m["t"] < e)]

    def split_clip(self, clip_id: str, t: float) -> dict[str, Any] | None:
        tr, c = M.find_clip(self.seq, clip_id)
        if c is None or not (c["start"] + M.MIN_DUR < t < M.clip_end(c) - M.MIN_DUR):
            return None
        with self.action("Split"):
            right = M.clone_clip(c)
            cut = t - c["start"]
            right["start"], right["dur"] = round(t, 4), round(c["dur"] - cut, 4)
            if "in" in c:
                right["in"] = round(c["in"] + cut * float(c.get("speed") or 1), 4)
            if "transition" in right:
                right["transition"] = None
            if c.get("kf"):
                # Preserve exact interpolated value at the cut on both halves
                cut_vals = {p: M.kf_value(c, p, cut, float(c.get(p, 0.0) or 0.0)) for p in c["kf"] if c["kf"][p]}
                right["kf"] = copy.deepcopy(c["kf"])
                M.shift_kfs(right, -cut)
                new_left_kf: dict[str, list] = {}
                for p, ks in c["kf"].items():
                    kept = [k for k in ks if k["t"] <= cut + 0.001]
                    if kept and p in cut_vals and not any(abs(k["t"] - cut) < 0.01 for k in kept):
                        kept.append({"t": round(cut, 3), "v": round(cut_vals[p], 4), "ease": "linear"})
                    if kept:
                        new_left_kf[p] = kept
                    if p in right["kf"] and p in cut_vals and not any(abs(k["t"]) < 0.01 for k in right["kf"][p]):
                        right["kf"][p].insert(0, {"t": 0.0, "v": round(cut_vals[p], 4), "ease": "linear"})
                c["kf"] = new_left_kf
            c["dur"] = round(cut, 4)
            for key in ("fade_out", "afade_out"):
                if key in c:
                    c[key], right[key] = 0.0, right.get(key, 0.0)
            for key in ("fade_in", "afade_in"):
                if key in right:
                    right[key] = 0.0
            tr["clips"].append(right)
        return right

    # ------------------------------------------------------------ cutting
    @tool("Cut at a time: splits every picture and audio clip under it into two.", t="number: timeline seconds")
    def split(self, t: float) -> str:
        n = 0
        with self.action("Split at playhead"):
            for tr in self.seq["tracks"]:
                if tr.get("locked") or tr["kind"] in ("text", "fx"):
                    continue
                for c in list(tr["clips"]):
                    if c.get("role") == "music":
                        continue
                    if self.split_clip(c["id"], float(t)) is not None:
                        n += 1
        return f"split {n} clip(s) at {float(t):.2f}s"

    @tool("Remove a stretch of the timeline and close the gap (a ripple cut across all tracks).",
          start="number: timeline seconds", end="number: timeline seconds")
    def delete_range(self, start: float, end: float) -> str:
        t0, t1 = max(0.0, float(start)), min(self.duration, float(end))
        if t1 - t0 < 0.02:
            return "nothing to cut"
        gap = t1 - t0
        with self.action("Ripple cut"):
            for tr in self.seq["tracks"]:
                if tr.get("locked"):
                    continue
                keep = []
                for c in tr["clips"]:
                    s, e = c["start"], M.clip_end(c)
                    splits = c["type"] in ("video", "image") or (c["type"] == "audio" and c.get("role") == "voice")
                    if e <= t0 + 1e-4:
                        keep.append(c)
                    elif s >= t1 - 1e-4:
                        c["start"] = round(s - gap, 4)
                        keep.append(c)
                    elif s >= t0 and e <= t1:
                        continue                                   # wholly inside the cut
                    elif not splits:
                        if c["type"] == "audio" and c.get("role") != "music" and s >= t0:
                            continue                               # a sound effect that sat inside the cut
                        if s < t0:
                            c["dur"] = round(max(M.MIN_DUR, c["dur"] - (min(e, t1) - t0)), 4)
                            M.shift_kfs(c, 0.0)
                        else:
                            if "in" in c:
                                c["in"] = round(c["in"] + (t1 - s) * float(c.get("speed") or 1), 4)
                            c["dur"] = round(max(M.MIN_DUR, e - t1), 4)
                            c["start"] = round(t0, 4)
                            M.shift_kfs(c, -(t1 - s))
                        keep.append(c)
                    elif s < t0 and e > t1:                        # spans the cut: becomes two clips
                        left_dur, right_dur = round(t0 - s, 4), round(e - t1, 4)
                        if left_dur >= M.MIN_DUR and right_dur >= M.MIN_DUR:
                            right = M.clone_clip(c)
                            right["start"], right["dur"] = round(t0, 4), right_dur
                            right["in"] = round(c["in"] + (t1 - s) * float(c.get("speed") or 1), 4)
                            if "transition" in right:
                                right["transition"] = None
                            if "fade_in" in right:
                                right["fade_in"] = 0.0
                            if "afade_in" in right:
                                right["afade_in"] = 0.0
                            M.shift_kfs(right, -(t1 - s))
                            c["dur"] = left_dur
                            if "fade_out" in c:
                                c["fade_out"] = 0.0
                            if "afade_out" in c:
                                c["afade_out"] = 0.0
                            M.shift_kfs(c, 0.0)
                            keep += [c, right]
                        elif left_dur >= M.MIN_DUR:
                            c["dur"] = left_dur
                            M.shift_kfs(c, 0.0)
                            keep.append(c)
                        elif right_dur >= M.MIN_DUR:
                            c["in"] = round(c["in"] + (t1 - s) * float(c.get("speed") or 1), 4)
                            c["dur"], c["start"] = right_dur, round(t0, 4)
                            M.shift_kfs(c, -(t1 - s))
                            keep.append(c)
                    elif s < t0:                                   # tail cut off
                        if t0 - s >= M.MIN_DUR:
                            c["dur"] = round(t0 - s, 4)
                            M.shift_kfs(c, 0.0)
                            keep.append(c)
                    else:                                          # head cut off
                        if e - t1 >= M.MIN_DUR:
                            c["in"] = round(c["in"] + (t1 - s) * float(c.get("speed") or 1), 4)
                            c["dur"], c["start"] = round(e - t1, 4), round(t0, 4)
                            M.shift_kfs(c, -(t1 - s))
                            keep.append(c)
                tr["clips"] = keep
            self.seq["markers"] = [dict(m, t=round(m["t"] - gap, 3) if m["t"] >= t1 else m["t"])
                                   for m in self.seq["markers"] if not (t0 <= m["t"] < t1)]
        return f"cut {gap:.2f}s ({t0:.2f}-{t1:.2f})"

    @tool("Cut out words or a whole phrase by quoting it (finds it in the transcript and ripple-cuts it).",
          phrase="string: the exact words to remove, as spoken")
    def delete_words(self, phrase: str) -> str:
        norm = lambda x: re.sub(r"[^\w']", "", x.lower())  # noqa: E731
        want = [norm(w) for w in phrase.split() if norm(w)]
        tw = self.timeline_words()
        said = [norm(w["w"]) for w in tw]
        best, best_i = 0.0, -1
        for i in range(len(said) - len(want) + 1):             # the closest run of words (transcripts aren't exact)
            score = sum(x == y for x, y in zip(said[i:i + len(want)], want)) / max(1, len(want))
            if score > best:
                best, best_i = score, i
        if best_i >= 0 and best >= (1.0 if len(want) < 3 else 0.7):
            i = best_i
            a = tw[i]["s"] - 0.03
            b = tw[i + len(want)]["s"] - 0.03 if i + len(want) < len(tw) else tw[i + len(want) - 1]["e"] + 0.1
            return self.delete_range(a, b)
        raise EditError(f"Couldn't find {phrase!r} in what's said on the timeline")

    @tool("Tighten the edit: cut every pause between words longer than min_gap seconds (jump cuts). A stretch with "
          "no talking that runs for `long` seconds or more is NOT cut, because it may be the action the talk is "
          "about (a game, a stunt, a reveal, a reaction): those are left in and listed, for you to judge each one "
          "by what is said just before it and just after it ends.",
          min_gap="number?: shortest pause to cut, default 0.45", keep="number?: breathing room left per cut, default 0.14",
          long="number?: stretches with no talking at least this long are left in and listed, default 1.5 (0 cuts "
               "them like any other pause)")
    def remove_silences(self, min_gap: float = 0.45, keep: float = 0.14, long: float = 1.5) -> str:
        tw = self.timeline_words()
        min_gap, keep, long = float(min_gap), float(keep), max(0.0, float(long))
        ranges: list[tuple[float, float]] = []
        if tw:
            if tw[0]["s"] > 0.35:
                ranges.append((0.0, tw[0]["s"] - 0.12))
            for a, b in zip(tw, tw[1:]):
                if b["s"] - a["e"] >= min_gap:
                    ranges.append((a["e"] + keep * 0.6, b["s"] - keep * 0.4))
            end = M.content_duration(self.seq)
            if end - tw[-1]["e"] > 0.6:
                ranges.append((tw[-1]["e"] + 0.35, end))
        else:  # no transcript: listen for quiet instead
            for c in M.main_track(self.seq)["clips"]:
                if c["type"] != "video" or c.get("mute"):
                    continue
                m = self.media(c["media"])
                for s, e in probe.silence_spans(m["path"], -34, max(0.3, min_gap), c["in"], M.source_out(c)):
                    a, b = M.timeline_time(c, s) + keep * 0.6, M.timeline_time(c, e) - keep * 0.4
                    ranges.append((max(a, c["start"]), min(b, M.clip_end(c))))
        for ka, kb in self._kept_spans():                      # footage put back on purpose stays, speech or not
            ranges = [r for a, b in ranges for r in ((a, min(b, ka)), (max(a, kb), b))]
        ranges = sorted((a, b) for a, b in ranges if b - a > 0.1)
        left = [(a, b) for a, b in ranges if tw and long and b - a + keep >= long]
        ranges = [r for r in ranges if r not in left]
        for i in range(len(ranges) - 1):                       # never leave a sliver between two cuts
            island = ranges[i + 1][0] - ranges[i][1]
            if island < 0.3:
                need = (0.3 - island) / 2
                ranges[i] = (ranges[i][0], ranges[i][1] - need)
                ranges[i + 1] = (ranges[i + 1][0] + need, ranges[i + 1][1])
        ranges = [(a, b) for a, b in ranges if b - a > 0.1]
        with self.action("Remove silences"):
            for a, b in sorted(ranges, reverse=True):
                self.delete_range(a, b)
            self.seq["meta"]["silences_cut"] = True
        saved = sum(b - a for a, b in ranges)
        text = f"cut {len(ranges)} pause(s), {saved:.1f}s shorter"
        if left:
            now = lambda t: t - sum(min(b, t) - a for a, b in ranges if a < t)  # noqa: E731 - where it sits after the cuts
            text += (f"; left {len(left)} stretch(es) with no talking in: "
                     + ", ".join(f"{now(a):.1f}-{now(b):.1f}s" for a, b in left[:8]) + (" …" if len(left) > 8 else "")
                     + ". Each may be the action the talk is about: keep it if what is said just before it or right "
                       "after it refers to what happens in it, otherwise cut it with delete_range")
        return text

    @tool("Cut filler words (um, uh, er...) out of the edit.")
    def remove_fillers(self) -> str:
        tw = self.timeline_words()
        hits = [(i, w) for i, w in enumerate(tw) if re.sub(r"[^\w]", "", w["w"].lower()) in FILLERS]
        with self.action("Remove filler words"):
            for i, w in reversed(hits):
                nxt = tw[i + 1]["s"] if i + 1 < len(tw) else w["e"] + 0.1
                end_cut = min(max(w["e"], nxt - 0.03), nxt - 0.01) if i + 1 < len(tw) else w["e"] + 0.06
                if end_cut > w["s"]:
                    self.delete_range(max(0.0, w["s"] - 0.02), end_cut)
        return f"removed {len(hits)} filler word(s)"

    @tool("Show more or less of the source at the start or end of the edit. Positive seconds reveals earlier/later "
          "footage, negative trims.", edge="string: 'start' or 'end'", seconds="number: how much to add (+) or trim (-)")
    def extend_edge(self, edge: str, seconds: float) -> str:
        seconds = float(seconds)
        clips = [c for c in M.main_track(self.seq)["clips"] if c["type"] == "video"]
        if not clips:
            raise EditError("No picture on the main track")
        if seconds < 0:
            end = M.content_duration(self.seq)
            return self.delete_range(0, -seconds) if edge == "start" else self.delete_range(end + seconds, end)
        with self.action("Extend " + edge):
            if edge == "start":
                c = clips[0]
                add = min(seconds, c["in"] / float(c.get("speed") or 1))
                c["in"] = round(c["in"] - add * float(c.get("speed") or 1), 4)
                for tr in self.seq["tracks"]:
                    for o in tr["clips"]:
                        if o is not c and o.get("role") != "music":
                            o["start"] = round(o["start"] + add, 4)
                for m in self.seq["markers"]:
                    m["t"] = round(m["t"] + add, 3)
                c["dur"] = round(c["dur"] + add, 4)
                M.shift_kfs(c, add)
                self._refit_music()
            else:
                c = clips[-1]
                room = (self.media(c["media"])["duration"] - M.source_out(c)) / float(c.get("speed") or 1)
                add = max(0.0, min(seconds, room))
                c["dur"] = round(c["dur"] + add, 4)
                self._refit_music()
        return f"{edge} extended by {add:.2f}s"

    # ------------------------------------------------------------ the source around the edit
    def _used(self, mid: str | None = None) -> tuple[str, list[dict[str, Any]]]:
        """The file this edit is cut from, and the main clips that show it, in the order of the footage."""
        clips = [c for c in M.main_track(self.seq)["clips"] if c["type"] == "video" and not c.get("teaser")]
        if mid:
            self.media(mid)
        else:
            share: dict[str, float] = {}
            for c in clips:
                share[c["media"]] = share.get(c["media"], 0.0) + c["dur"]
            src = self.seq["meta"].get("source")
            src = src.get("media") if isinstance(src, dict) else None
            mid = src if src in share else max(share, key=lambda k: share[k], default=None)
        if not mid:
            raise EditError("There is no footage on the main track")
        return mid, sorted((c for c in clips if c["media"] == mid), key=lambda c: (c["in"], c["start"]))

    @staticmethod
    def _left_out(clips: list[dict[str, Any]], lo: float, hi: float) -> list[tuple[float, float]]:
        """The parts of lo..hi (source seconds) that none of these clips shows. Clips in source order."""
        out, cur = [], lo
        for c in clips:
            if cur >= hi:
                break
            if c["in"] > cur + 1e-3:
                out.append((cur, min(c["in"], hi)))
            cur = max(cur, M.source_out(c))
        if cur < hi - 1e-3:
            out.append((cur, hi))
        return [(a, b) for a, b in out if b - a > 1e-3]

    def cut_around(self, clip_id: str) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        """The footage that was cut out just before and just after a main clip, as source (start, end) or None."""
        c = self.clip(clip_id)
        mains = sorted((x for x in M.main_track(self.seq)["clips"] if x["type"] == "video" and not x.get("teaser")),
                       key=lambda x: x["start"])
        if c not in mains or c.get("teaser"):
            return None, None
        i = mains.index(c)
        prev = mains[i - 1] if i else None
        nxt = mains[i + 1] if i + 1 < len(mains) else None
        before = after = None
        if prev is not None and prev["media"] == c["media"] and 0.05 < c["in"] - M.source_out(prev) <= 300:
            before = (M.source_out(prev), c["in"])
        if nxt is not None and nxt["media"] == c["media"] and 0.05 < nxt["in"] - M.source_out(c) <= 300:
            after = (M.source_out(c), nxt["in"])
        return before, after

    def _kept_spans(self) -> list[tuple[float, float]]:
        """Timeline spans of footage that was put back on purpose: tightening the edit leaves them alone."""
        return sorted((s, e) for s, e, _why in self.kept_stretches())

    def kept_stretches(self) -> list[tuple[float, float, str]]:
        """(timeline start, end, why) of every stretch kept or put back on purpose."""
        out: list[tuple[float, float, str]] = []
        for k in self.seq["meta"].get("kept") or []:
            mid, a, b, why = k[0], float(k[1]), float(k[2]), (str(k[3]) if len(k) > 3 else "")
            for c in sorted(M.main_track(self.seq)["clips"], key=lambda c: c["start"]):
                if c["type"] == "video" and c["media"] == mid and not c.get("teaser"):
                    s, e = max(a, c["in"]), min(b, M.source_out(c))
                    if e - s > 0.02:
                        ts, te = M.timeline_time(c, s), M.timeline_time(c, e)
                        if out and out[-1][2] == why and abs(out[-1][1] - ts) < 0.05:
                            out[-1] = (out[-1][0], te, why)
                        else:
                            out.append((ts, te, why))
        return out

    def silent_stretches(self, min_len: float = 1.5) -> list[dict[str, Any]]:
        """Stretches of the edit where nobody talks for min_len seconds or more and that were not already kept on
        purpose: [{s, e (timeline seconds), spans: [(media, source start, source end)]}]. Caption files often
        stretch the last word of a line over the pause after it, so a word is taken to last about as long as it
        takes to say."""
        tw = [w for w in self.timeline_words() if not T.is_tag(w["w"]) and w["w"].strip(" >-")]
        if not tw:
            return []
        said = lambda w: min(w["e"], w["s"] + 0.35 + 0.09 * len(w["w"]))  # noqa: E731
        end = M.content_duration(self.seq)
        gaps = [(0.0, tw[0]["s"])] + [(said(a), b["s"]) for a, b in zip(tw, tw[1:])] + [(said(tw[-1]), end)]
        kept = self._kept_spans()
        mains = [c for c in M.main_track(self.seq)["clips"] if c["type"] == "video" and not c.get("teaser")]
        out = []
        for s, e in gaps:
            if e - s < min_len or any(min(e, kb) - max(s, ka) > 0.5 * (e - s) for ka, kb in kept):
                continue
            spans = [(c["media"], round(M.source_time(c, max(s, c["start"])), 3), round(M.source_time(c, min(e, M.clip_end(c))), 3))
                     for c in mains if min(e, M.clip_end(c)) - max(s, c["start"]) > 0.02]
            if spans:
                out.append({"s": round(s, 3), "e": round(e, 3), "spans": spans})
        return out

    def keep_stretch(self, s: float, e: float, why: str = "") -> None:
        """Mark what plays at timeline s..e as kept on purpose, so tightening the edit leaves it alone."""
        with self.action("Keep stretch"):
            for c in M.main_track(self.seq)["clips"]:
                if c["type"] == "video" and not c.get("teaser") and min(e, M.clip_end(c)) - max(s, c["start"]) > 0.02:
                    self.seq["meta"].setdefault("kept", []).append(
                        [c["media"], round(M.source_time(c, max(s, c["start"])), 3),
                         round(M.source_time(c, min(e, M.clip_end(c))), 3), str(why)[:120]])

    @tool("See what was cut out of this edit and what the source holds just before and after it. Lists, in the order "
          "of the footage, the stretches that are in the edit, the ones that were cut out, and what comes before "
          "and after, each with what is said in it and whether there is sound. A cut-out stretch with no speech is "
          "often the action itself (a game, a stunt, a reaction). Times are SOURCE seconds; put a stretch back with "
          "restore_source. Reading only: it changes nothing.",
          around="number?: seconds of the source to show before and after the edit, default 15")
    def get_source(self, around: float = 15.0) -> str:
        around = max(0.0, min(120.0, float(around)))
        mid, clips = self._used()
        if not clips:
            raise EditError("There is no footage on the main track")
        m = self.media(mid)
        words = [w for w in self.words(mid) if not T.is_tag(w["w"])]
        first, last = clips[0]["in"], max(M.source_out(c) for c in clips)
        lo, hi = max(0.0, first - around), min(float(m.get("duration") or last), last + around)
        peaks = probe.cached_waveform(m["path"]) if m.get("has_audio") else None

        def level(a: float, b: float) -> float | None:
            if peaks is None:
                return None
            seg = peaks[int(a * probe.WAVE_RATE):max(int(a * probe.WAVE_RATE) + 1, int(b * probe.WAVE_RATE))]
            return float(seg.mean()) if len(seg) else None

        talk = sorted(x for x in (level(c["in"], M.source_out(c)) for c in clips) if x is not None)
        usual = talk[len(talk) // 2] if talk else None

        def sound(a: float, b: float) -> str:
            lv = level(a, b)
            if lv is None or not usual:
                return ""
            return ", quiet" if lv < usual * 0.3 else ", loud" if lv > usual * 1.25 else ", with sound"

        def said(a: float, b: float, room: int) -> str:
            ws = [w["w"] for w in words if a - 0.02 <= w["s"] < b - 0.03]
            if not ws:
                return "no speech" + sound(a, b) if words else ("not transcribed" + sound(a, b))
            text = " ".join(ws)
            if room <= 0:
                return f"{len(ws)} word(s)"
            if len(text) > room:
                text = text[:room * 2 // 3].rstrip() + " … " + text[-(room // 3):].lstrip()
            return f'"{text}"'

        groups: list[list[dict[str, Any]]] = []             # clips that run on from each other read as one stretch
        for c in clips:
            g = groups[-1] if groups else None
            if g and c["in"] - M.source_out(g[-1]) < 0.5 and abs(c["start"] - M.clip_end(g[-1])) < 0.05:
                g.append(c)
            else:
                groups.append([c])
        cuts = self._left_out(clips, first, last)
        shown = [(a, b) for a, b in cuts if b - a >= 0.5]
        small = [(a, b) for a, b in cuts if b - a < 0.5]

        def render(room: int) -> str:
            rows: list[tuple[float, str]] = []
            if first - lo > 0.2:
                rows.append((lo, f" before {lo:.2f}-{first:.2f} ({first - lo:.1f}s, not in the edit): {said(lo, first, room * 2)}"))
            for g in groups:
                a, b = g[0]["in"], M.source_out(g[-1])
                rows.append((a, f" in     {a:.2f}-{b:.2f} = timeline {g[0]['start']:.2f}-{M.clip_end(g[-1]):.2f}: {said(a, b, room)}"))
            for a, b in shown:
                rows.append((a, f" CUT    {a:.2f}-{b:.2f} ({b - a:.1f}s): {said(a, b, room * 2)}"))
            if hi - last > 0.2:
                rows.append((last, f" after  {last:.2f}-{hi:.2f} ({hi - last:.1f}s, not in the edit): {said(last, hi, room * 2)}"))
            return "\n".join(r for _a, r in sorted(rows, key=lambda r: r[0]))

        body = ""
        for room in (90, 50, 24, 0):
            body = render(room)
            if len(body) <= 2400:
                break
        head = (f'SOURCE "{m.get("name", "")[:40]}" ({float(m.get("duration") or 0):.0f}s long). This edit is cut from '
                f"{first:.2f}-{last:.2f} of it. All times here are source seconds.")
        if cuts:
            tail = (f"{len(shown)} stretch(es) were cut out, {sum(b - a for a, b in shown):.1f}s in all"
                    + (f" (plus {len(small)} trim(s) under half a second)" if small else "")
                    + f". restore_source(start, end) puts one back; restore_source({first:.2f}, {last:.2f}) puts them all back.")
        else:
            tail = "Nothing was cut out between the start and the end of this edit."
        return f"{head}\n{body[:2400]}\n{tail}"

    @tool("Put a cut-out stretch of the source back into the edit, where it belongs in the footage. It works for "
          "something that was cut from the middle and for what came just before or after. Parts of the stretch "
          "that are already in the edit are left alone, and everything later moves along. Times are SOURCE "
          "seconds, from get_source (or the src times in the timeline), not timeline seconds.",
          start="number: source seconds where the stretch begins", end="number: source seconds where it ends")
    def restore_source(self, start: float, end: float, media: str | None = None) -> str:
        mid, clips = self._used(media)
        m = self.media(mid)
        a0, b0 = max(0.0, float(start)), min(float(m.get("duration") or end), float(end))
        if b0 - a0 < 0.05:
            raise EditError("end has to be later than start (both in source seconds)")
        if clips:
            first, last = clips[0]["in"], max(M.source_out(c) for c in clips)
            if b0 < first - 180 or a0 > last + 180:
                raise EditError(f"{a0:.2f}-{b0:.2f} is far from the footage this edit uses ({first:.2f}-{last:.2f}). "
                                "restore_source takes source seconds, not timeline seconds: call get_source to see them.")
        pieces = [(a, b) for a, b in self._left_out(clips, a0, b0) if b - a >= 0.05]
        if not pieces:
            return f"nothing to put back: source {a0:.2f}-{b0:.2f} is already in the edit"
        if sum(b - a for a, b in pieces) > 300:
            raise EditError(f"That would add {sum(b - a for a, b in pieces):.0f}s. Put back a shorter stretch (300s at most).")
        main = M.main_track(self.seq)
        old_total = M.content_duration(self.seq)
        placed: list[tuple[float, float, float, float]] = []    # source a, b -> timeline s, e (as it stood when placed)
        redo: list[str] = []
        with self.action("Put footage back"):
            for a, b in pieces:
                cl = [c for c in main["clips"] if c["type"] == "video" and c["media"] == mid and not c.get("teaser")]
                left = max((c for c in cl if abs(M.source_out(c) - a) < 0.03), key=lambda c: c["start"], default=None)
                right = min((c for c in cl if abs(c["in"] - b) < 0.03), key=lambda c: c["start"], default=None)
                if left is not None:                            # the clip before it simply runs on
                    add = (b - a) / float(left.get("speed") or 1)
                    at = M.clip_end(left)
                    self._open_gap(at, add)
                    left["dur"] = round(left["dur"] + add, 4)
                    if right is not None and abs(right["start"] - M.clip_end(left)) < 0.01:
                        right["transition"] = None              # the footage no longer jumps here
                    grown = left
                elif right is not None:                         # the clip after it starts earlier
                    add = (b - a) / float(right.get("speed") or 1)
                    at = right["start"]
                    self._open_gap(at, add)
                    right["start"] = round(at, 4)
                    right["in"] = round(a, 4)
                    right["dur"] = round(right["dur"] + add, 4)
                    M.shift_kfs(right, add)
                    grown = right
                else:                                           # on its own: a new clip, framed like its neighbour
                    prev = max((c for c in cl if M.source_out(c) <= a + 0.03), key=M.source_out, default=None)
                    nxt = min((c for c in cl if c["in"] >= b - 0.03), key=lambda c: c["in"], default=None)
                    like = prev or nxt
                    add = (b - a) / float((like or {}).get("speed") or 1)
                    at = M.clip_end(prev) if prev is not None else nxt["start"] if nxt is not None else old_total
                    if like is not None:
                        grown = M.clone_clip(like)
                        grown.update(start=round(at, 4), dur=round(add, 4), transition=None, fade_in=0.0, fade_out=0.0,
                                     afade_in=0.0, afade_out=0.0, kf={})
                        grown["in"] = round(a, 4)
                        grown.pop("teaser", None)
                    else:
                        grown = M.video_clip(mid, at, a, add, name=m.get("name", ""))
                        if not m.get("has_audio"):
                            grown["mute"] = True
                    self._open_gap(at, add)
                    grown["start"] = round(at, 4)
                    main["clips"].append(grown)
                if (grown.get("reframe") or any((grown.get("kf") or {}).get(p) for p in ("x", "y"))) \
                        and grown["id"] not in redo:
                    redo.append(grown["id"])
                placed.append((a, b, at, at + add))
                self.seq["meta"].setdefault("kept", []).append([mid, round(a, 3), round(b, 3), "put back on request"])
            total = M.content_duration(self.seq)
            for _t, c in M.iter_clips(self.seq, ("fx",)):       # what ran the whole length still does
                if c["start"] < 0.05 and abs(M.clip_end(c) - old_total) < 0.3:
                    c["dur"] = round(max(M.MIN_DUR, total - c["start"]), 4)
            src = self.seq["meta"].get("source")
            cl = [c for c in main["clips"] if c["type"] == "video" and c["media"] == mid and not c.get("teaser")]
            if isinstance(src, dict) and src.get("media") == mid and cl:
                src["start"] = round(min(c["in"] for c in cl), 2)
                src["end"] = round(max(M.source_out(c) for c in cl), 2)
            self._refit_music()
            if self.seq["meta"].get("ending") in ("freeze", "fade"):
                self.set_ending(self.seq["meta"]["ending"])
        words = [w for w in self.words(mid) if not T.is_tag(w["w"])]
        quiet = not any(a - 0.02 <= w["s"] < b - 0.03 for a, b in pieces for w in words)
        added = sum(b - a for a, b in pieces)
        if len(placed) == 1:
            a, b, s, e = placed[0]
            text = f"put back {added:.2f}s of the source ({a:.2f}-{b:.2f}): it now plays at {s:.2f}-{e:.2f} on the timeline"
        else:
            text = (f"put back {len(placed)} stretches, {added:.2f}s in all: "
                    + ", ".join(f"{a:.2f}-{b:.2f}" for a, b, _s, _e in placed[:6]) + (" …" if len(placed) > 6 else ""))
        text += f". The edit is now {total:.1f}s long (it was {old_total:.1f}s)"
        if quiet and words:
            text += "; nobody speaks in what was put back, so it has no captions"
        if redo:
            text += ("; " + ", ".join(redo[:4]) + " followed a person with auto_reframe: run auto_reframe on "
                     + ("it" if len(redo) == 1 else "them") + " again so the camera covers the new part")
        return text

    @tool("Change playback speed of a clip (or 'all' main clips). 1 is normal, 2 is double speed, 0.5 is slow motion.",
          target="string: a clip id or 'all'", speed="number: 0.25-4")
    def set_speed(self, target: str, speed: float) -> str:
        speed = max(0.1, min(8.0, float(speed)))
        with self.action("Change speed"):
            for c in sorted(self._targets(target, ("video", "audio")), key=lambda c: -c["start"]):
                old_end = M.clip_end(c)
                old_speed = float(c.get("speed") or 1)
                ratio = old_speed / speed
                c["dur"] = round(max(M.MIN_DUR, c["dur"] * ratio), 4)
                c["speed"] = speed
                if c.get("kf"):
                    for prop, kfs in c["kf"].items():
                        for k in kfs:
                            k["t"] = round(k["t"] * ratio, 3)
                delta = M.clip_end(c) - old_end
                tr, _ = M.find_clip(self.seq, c["id"])
                if tr is M.main_track(self.seq):
                    for t2 in self.seq["tracks"]:
                        for o in t2["clips"]:
                            if o is not c and o.get("role") != "music" and o["start"] >= old_end - 1e-3:
                                o["start"] = round(max(0.0, o["start"] + delta), 4)
        return f"speed set to {speed:g}x"

    @tool("Move a clip to a new start time (and optionally another track by name).",
          clip_id="string", start="number: timeline seconds", track="string?: track name")
    def move_clip(self, clip_id: str, start: float, track: str | None = None) -> str:
        with self.action("Move clip"):
            tr, c = M.find_clip(self.seq, clip_id)
            if c is None:
                raise EditError(f"No clip {clip_id!r}")
            c["start"] = round(max(0.0, float(start)), 4)
            if track:
                dest = next((t for t in self.seq["tracks"] if t["name"].lower() == track.lower() or t["id"] == track), None)
                if dest is not None and dest is not tr and dest["kind"] == tr["kind"]:
                    tr["clips"].remove(c)
                    dest["clips"].append(c)
        return f"moved to {c['start']:.2f}s"

    @tool("Trim a clip's start and/or end to new timeline times.", clip_id="string",
          start="number?: new start (seconds)", end="number?: new end (seconds)")
    def trim_clip(self, clip_id: str, start: float | None = None, end: float | None = None) -> str:
        with self.action("Trim clip"):
            c = self.clip(clip_id)
            if start is not None:
                start = max(0.0, min(float(start), M.clip_end(c) - M.MIN_DUR))
                delta = start - c["start"]
                if "in" in c:
                    delta = max(delta, -c["in"] / float(c.get("speed") or 1))
                    c["in"] = round(c["in"] + delta * float(c.get("speed") or 1), 4)
                c["start"], c["dur"] = round(c["start"] + delta, 4), round(c["dur"] - delta, 4)
                M.shift_kfs(c, -delta)
            if end is not None:
                dur = max(M.MIN_DUR, float(end) - c["start"])
                if "in" in c and c["type"] != "image":
                    m = self.media(c["media"])
                    max_d = (m["duration"] - c["in"]) / float(c.get("speed") or 1)
                    if max_d > M.MIN_DUR:
                        dur = min(dur, max_d)
                c["dur"] = round(max(M.MIN_DUR, dur), 4)
                M.shift_kfs(c, 0.0)
        return f"clip now {c['start']:.2f}-{M.clip_end(c):.2f}"

    @tool("Delete a clip. With ripple, later clips close the gap.", clip_id="string", ripple="bool?: default false")
    def delete_clip(self, clip_id: str, ripple: bool = False) -> str:
        self.clip(clip_id)
        self.remove_clips([clip_id], bool(ripple))
        return "deleted"

    def duplicate(self, clip_ids: list[str]) -> list[str]:
        new = []
        with self.action("Duplicate"):
            for cid in clip_ids:
                tr, c = M.find_clip(self.seq, cid)
                if c is None:
                    continue
                n = M.clone_clip(c)
                n["start"] = M.clip_end(c)
                dest = tr if M.free_at(tr, n["start"], n["dur"]) else self._place(tr["kind"], tr["name"], n["start"], n["dur"])
                dest["clips"].append(n)
                new.append(n["id"])
        return new

    # ------------------------------------------------------------ picture
    @tool("Set properties on a clip. Picture clips: x, y (0-1 centre), scale, rotation, opacity, fit ('fill' crops "
          "to fill, 'fit' shows the whole frame), bg ('blur', 'black' or a hex colour), flip, volume, mute, fade_in, "
          "fade_out, blend. Text clips: text, x, y, scale, rotation, opacity, anim_in, anim_out.",
          clip_id="string", props="object: property names and values")
    def set_clip(self, clip_id: str, props: dict[str, Any]) -> str:
        bad = [k for k in props if k not in CLIP_PROPS]
        if bad:
            raise EditError(f"Unknown properties {bad}. Allowed: {sorted(CLIP_PROPS)}")
        num_props = {"x", "y", "scale", "rotation", "opacity", "volume", "fade_in", "fade_out", "afade_in",
                     "afade_out", "width", "anim_dur", "speed"}
        bool_props = {"flip", "mute", "duck", "enhance"}
        cleaned: dict[str, Any] = {}
        for k, v in props.items():
            if k in num_props:
                fv = float(v)
                if k == "opacity":
                    fv = max(0.0, min(1.0, fv))
                elif k == "scale":
                    fv = max(0.05, min(10.0, fv))
                elif k == "volume":
                    fv = max(0.0, min(4.0, fv))
                elif k == "width":
                    fv = max(0.1, min(1.0, fv))
                elif k in ("fade_in", "fade_out", "afade_in", "afade_out", "anim_dur"):
                    fv = max(0.0, min(10.0, fv))
                cleaned[k] = fv
            elif k in bool_props:
                cleaned[k] = v.strip().lower() in ("true", "yes", "1", "on") if isinstance(v, str) else bool(v)
            elif k == "crop":
                if not isinstance(v, (list, tuple)) or len(v) != 4:
                    raise EditError("crop must be a 4-number list [left, top, right, bottom]")
                l, tp, r, b = [max(0.0, min(0.95, float(x))) for x in v]
                r = min(r, max(0.0, 0.95 - l))
                b = min(b, max(0.0, 0.95 - tp))
                cleaned[k] = [round(l, 4), round(tp, 4), round(r, 4), round(b, 4)]
            else:
                cleaned[k] = v
        with self.action("Change clip"):
            c = self.clip(clip_id)
            for k, v in cleaned.items():
                c[k] = v
        return "updated"

    def set_style_props(self, clip_id: str, props: dict[str, Any], label: str = "Change text style") -> None:
        with self.action(label):
            self.clip(clip_id)["style"].update(props)

    @tool("Animate a property with a keyframe: x, y, scale, rotation, opacity or volume. t is seconds from the "
          "start of the clip.", clip_id="string", prop="string", t="number", value="number",
          ease="string?: linear | ease | ease_in | ease_out | hold")
    def set_keyframe(self, clip_id: str, prop: str, t: float, value: float, ease: str = "ease") -> str:
        if prop not in M.KF_PROPS:
            raise EditError(f"Keyframes work on {M.KF_PROPS}")
        with self.action("Keyframe"):
            M.set_kf(self.clip(clip_id), prop, float(t), float(value), ease)
        return f"keyframe {prop}={float(value):g} at {float(t):.2f}s"

    def remove_keyframe(self, clip_id: str, prop: str, t: float | None = None) -> None:
        with self.action("Remove keyframe"):
            c = self.clip(clip_id)
            if t is None:
                M.clear_kf(c, prop)
            else:
                kf = c.get("kf")
                if not kf or prop not in kf:
                    return
                kf[prop] = [k for k in kf[prop] if abs(k["t"] - t) > 0.02]
                if not kf[prop]:
                    kf.pop(prop, None)

    @tool("Colour-grade a clip or 'all'. Pick a look (" + ", ".join(FX.LOOKS) + ") and/or set sliders from -100 "
          "to 100: exposure, contrast, saturation, vibrance, temperature, tint, gamma, shadows, highlights, fade, split.",
          target="string: a clip id or 'all'", look="string?: a look name", adjust="object?: slider values")
    def set_grade(self, target: str = "all", look: str | None = None, adjust: dict[str, float] | None = None) -> str:
        with self.action("Colour grade"):
            for c in self._targets(target):
                g = FX.look_grade(look) if look else dict(c.get("grade") or {})
                for k, v in (adjust or {}).items():
                    if k in FX.GRADE_KEYS:
                        g[k] = max(-100.0, min(100.0, float(v)))
                c["grade"] = g
        return f"graded ({look or 'custom'})"

    @tool("Add an effect to a clip or 'all': " + "; ".join(f"{k} ({v['desc']})" for k, v in FX.CLIP_EFFECTS.items()),
          target="string: a clip id or 'all'", type="string", amount="number?: 0-100",
          color="string?: hex colour (e.g. for chroma_key)")
    def add_clip_effect(self, target: str, type: str, amount: float | None = None, **params: Any) -> str:
        if type not in FX.CLIP_EFFECTS:
            raise EditError(f"Unknown effect {type!r}. Choose from {list(FX.CLIP_EFFECTS)}")
        with self.action("Add effect"):
            for c in self._targets(target):
                fx = {"type": type, **FX.CLIP_EFFECTS[type]["params"], **{k: v for k, v in params.items() if v is not None}}
                if amount is not None:
                    fx["amount"] = max(0.0, min(100.0, float(amount)))
                c["effects"] = [e for e in c.get("effects", []) if e["type"] != type] + [fx]
        return f"added {type}"

    @tool("Remove one effect type (or every effect) from a clip or 'all'.", target="string", type="string?")
    def clear_clip_effects(self, target: str = "all", type: str | None = None) -> str:
        with self.action("Remove effect"):
            for c in self._targets(target):
                c["effects"] = [e for e in c.get("effects", []) if type and e["type"] != type]
        return "removed"

    @tool("Put a timed effect on the Effects track, over everything beneath the text: "
          + "; ".join(f"{k} ({v['desc']})" for k, v in FX.FX_EFFECTS.items()),
          effect="string", at="number: timeline seconds", dur="number?: seconds", amount="number?: strength "
          "(punch/slow_zoom/pull_out: 1.05-1.5 zoom factor; others 0-100)",
          color="string?: hex colour (flash/tint/light_leak/duotone/progress_bar)",
          color2="string?: second hex colour (duotone)",
          look="string?: look name (when effect is 'look')",
          x="number?: focus x 0-1 (punch/slow_zoom/pull_out/spotlight/speed_lines)",
          y="number?: focus y 0-1", size="number?: radius 0.1-0.9 (spotlight)",
          pos="string?: 'top' or 'bottom' (progress_bar)", height="number?: bar pixels (progress_bar)")
    def add_fx(self, effect: str, at: float, dur: float | None = None, amount: float | None = None,
               auto: str = "", **params: Any) -> str:
        if effect not in FX.FX_EFFECTS:
            raise EditError(f"Unknown effect {effect!r}. Choose from {list(FX.FX_EFFECTS)}")
        spec = FX.FX_EFFECTS[effect]
        at = max(0.0, float(at))
        d = float(dur) if dur else (spec["dur"] or max(0.5, M.content_duration(self.seq) - at))
        pr = {**spec["params"], **{k: v for k, v in params.items() if v is not None}}
        if amount is not None:
            pr["amount"] = float(amount)
        if effect in ("punch", "slow_zoom", "pull_out"):
            pr["amount"] = max(1.02, min(2.0, float(pr.get("amount", 1.15))))
        with self.action(f"Add {effect}"):
            c = M.fx_clip(effect, at, d, pr)
            if auto:
                c["auto"] = auto
            self._place("fx", "Effects", at, d)["clips"].append(c)
        return f"{effect} at {at:.2f}s for {d:.2f}s ({c['id']})"

    @tool("Set the transition into a clip: " + ", ".join(FX.TRANSITIONS), clip_id="string", type="string",
          dur="number?: seconds, default 0.4")
    def set_transition(self, clip_id: str, type: str, dur: float = 0.4) -> str:
        if type not in FX.TRANSITIONS:
            raise EditError(f"Unknown transition {type!r}. Choose from {list(FX.TRANSITIONS)}")
        with self.action("Transition"):
            self.clip(clip_id)["transition"] = None if type == "cut" else {"type": type, "dur": max(0.1, min(2.0, float(dur)))}
        return f"transition {type}"

    @tool("Choose how the footage fills the vertical frame for every main clip: 'fill' (crop to fill; x 0-1 picks "
          "which part of a wide shot stays in frame) or 'fit' (whole frame over a blurred copy).",
          mode="string: fill | fit", x="number?: 0-1 horizontal focus for 'fill', default 0.5")
    def set_framing(self, mode: str, x: float | None = None) -> str:
        if mode not in ("fill", "fit"):
            raise EditError("mode is 'fill' or 'fit'")
        with self.action("Framing"):
            self._unstack()
            for c in self._targets("all"):
                c["fit"], c["region"] = mode, None
                c["x"] = 0.5
                if mode == "fill" and x is not None:
                    self._focus_x(c, float(x))
        return f"framing {mode}"

    def _focus_x(self, c: dict[str, Any], fx: float) -> None:
        """Pan a fill-cropped clip so the source column fx (0-1) sits as close to centre as the crop allows."""
        m = self.media(c["media"])
        W, H = self.seq["width"], self.seq["height"]
        s = max(W / max(1, m["width"]), H / max(1, m["height"])) * float(c.get("scale") or 1)
        w = m["width"] * s
        if w <= W:
            c["x"] = 0.5
            return
        cx = W / 2 + (0.5 - fx) * w
        c["x"] = round(max(W - w / 2, min(w / 2, cx)) / W, 4)

    @tool("Put the streamer's webcam across the top of the frame with the gameplay or content below it (the stream "
          "layout), captions on the divider. Rectangles are [x, y, w, h] as fractions of the source frame. With no "
          "rectangle it uses the webcam position the user saved for this project (they draw it with right-click on "
          "a clip, Webcam on top). Take it off again with clear_stack_layout.",
          face="list?: the webcam rectangle (default: the one saved for this project)",
          content="list?: the content rectangle, to leave out chat or browser tabs (default: the whole frame)",
          split="number?: share of the height the webcam gets, 0.2-0.6 (default: fitted to the webcam's shape)")
    def stack_layout(self, face: list[float] | None = None, content: list[float] | None = None,
                     split: float | None = None) -> str:
        if not face:
            lay = stream_layout(self.project)
            if not lay:
                raise EditError("No webcam position is saved for this project, and it can't be guessed without seeing the "
                                "picture. Ask the user to draw it: right-click a clip and choose Webcam on top.")
            face, content = lay["face"], content or lay.get("content")
            split = split if split is not None else lay.get("split")
        face = _box(face)
        if face is None:
            raise EditError("face is [x, y, w, h] as fractions of the frame, at least 0.03 wide and high")
        content = _box(content) if content else None
        mains = [c for c in M.main_track(self.seq)["clips"] if c["type"] == "video"]
        if not mains:
            raise EditError("No footage on the main track")
        W, H = self.seq["width"], self.seq["height"]
        first = self.media(mains[0]["media"])
        sp = float(split) if split else stack_split(first["width"], first["height"], face, W, H)
        sp = round(max(0.2, min(0.6, sp)), 3)
        with self.action("Webcam on top"):
            was = self.seq["meta"].get("stack") or {}
            cap = self.captions()
            self._drop_stack_clips()
            self.seq["meta"]["stack"] = {"face": face, "content": content, "split": sp,
                                         "fit_was": was.get("fit_was") or mains[0].get("fit", "fill"),
                                         "captions_y": was["captions_y"] if "captions_y" in was else (cap.get("y") if cap else None)}
            for c in mains:
                m = self.media(c["media"])
                g = stack_geometry(m["width"], m["height"], face, content, sp, W, H)
                c.update(fit="fill", x=g["x"], y=g["y"], scale=1.0, region=[0, sp, 1, 1 - sp], crop=g["bottom_crop"])
                for prop in ("x", "y", "scale"):
                    M.clear_kf(c, prop)
                c.pop("reframe", None)
            if cap is not None:
                cap["y"] = sp
            self._sync_stack()
        return f"webcam stacked on top of {len(mains)} clip(s); it gets {sp:.0%} of the height"

    @tool("Take the webcam-on-top stream layout off again: the footage goes back to using the whole frame.")
    def clear_stack_layout(self) -> str:
        if not self.seq["meta"].get("stack") and not any(c.get("stack") for _t, c in M.iter_clips(self.seq, ("video",))):
            return "this edit has no webcam layout"
        with self.action("Remove webcam layout"):
            self._unstack()
        return "webcam layout removed"

    def _drop_stack_clips(self) -> list[dict[str, Any]]:
        old = [c for _t, c in M.iter_clips(self.seq, ("video",)) if c.get("stack")]
        for tr in M.tracks_of(self.seq, "video"):
            tr["clips"] = [c for c in tr["clips"] if not c.get("stack")]
        return old

    def _unstack(self) -> None:
        """Undo the webcam layout: panels gone, the footage whole again, captions back where they were."""
        lay = self.seq["meta"].pop("stack", None)
        had = self._drop_stack_clips()
        if not lay and not had:
            return
        for c in M.main_track(self.seq)["clips"]:
            if c["type"] == "video" and c.get("region"):
                c.update(region=None, crop=[0.0, 0.0, 0.0, 0.0], x=0.5, y=0.5, fit=(lay or {}).get("fit_was") or "fill")
        cap = self.captions()
        if cap is not None and lay and lay.get("captions_y") is not None:
            cap["y"] = lay["captions_y"]
        for tr in list(self.seq["tracks"]):
            if tr["kind"] == "video" and tr["name"] == "Webcam" and not tr["clips"]:
                self.seq["tracks"].remove(tr)

    def _sync_stack(self) -> None:
        """Keep the webcam panel in step with the footage: exactly one panel clip above every stacked main clip,
        with the same timing, speed, colour and transition. Runs after every change, so cutting, trimming, putting
        footage back or restyling can't leave the panel behind. A panel keeps any crop or position set on it by hand."""
        lay = self.seq["meta"].get("stack")
        if not lay:
            return
        home = next((tr for tr in M.tracks_of(self.seq, "video") if any(c.get("stack") for c in tr["clips"])), None)
        old = self._drop_stack_clips()
        mains = [c for c in M.main_track(self.seq)["clips"] if c["type"] == "video" and c.get("region")]
        if not mains:
            return
        if home is None or home is M.main_track(self.seq):
            home = M.track_named(self.seq, "video", "Webcam")
        W, H, sp = self.seq["width"], self.seq["height"], float(lay["split"])
        used: set[str] = set()
        for c in mains:
            m = self.media(c["media"])
            shared = lambda o: min(M.source_out(o), M.source_out(c)) - max(o["in"], c["in"])  # noqa: E731
            prev = max((o for o in old if o["media"] == c["media"] and shared(o) > 0), key=shared, default=None)
            top = copy.deepcopy(c)
            top["id"] = prev["id"] if prev is not None and prev["id"] not in used else store.new_id("c")
            used.add(top["id"])
            g = stack_geometry(m["width"], m["height"], lay["face"], lay.get("content"), sp, W, H)
            top.update(region=[0, 0, 1, sp], crop=g["top_crop"], x=0.5, y=0.5, scale=1.0, mute=True, stack=True)
            if prev is not None:
                for k in ("x", "y", "scale", "crop", "flip"):
                    if k in prev:
                        top[k] = copy.deepcopy(prev[k])
            top["kf"] = {k: v for k, v in (c.get("kf") or {}).items() if k == "opacity"}
            top.pop("reframe", None)
            home["clips"].append(top)

    # ------------------------------------------------------------ text
    def _text_style(self, preset: dict[str, Any] | None, which: str) -> tuple[dict[str, Any], dict[str, Any]]:
        block = (preset or {}).get(which) or {}
        return ST.split_geometry(block, ST.HOOK_GEOMETRY if which == "hook" else ST.CAPTION_GEOMETRY)

    @tool("Add on-screen text (a title, label or callout). position: top | upper | center | lower | bottom, or give y "
          "0-1. Styled by the sequence's style unless you pass style fields (font, size, color, stroke, bg, "
          "bg_color, upper...).", text="string", at="number: timeline seconds", dur="number?: seconds, default 3",
          position="string?", y="number?: 0-1 vertical placement", style="object?: style overrides",
          anim_in="string?: none | fade | pop | zoom | slide_up | slide_down | slide_left | slide_right | drop | typewriter")
    def add_text(self, text: str, at: float = 0.0, dur: float = 3.0, position: str | float | None = None,
                 style: dict[str, Any] | None = None, anim_in: str | None = None, role: str = "",
                 y: float | None = None, **props: Any) -> str:
        if isinstance(style, str):                              # a model named a style instead of giving fields
            preset, style = ST.get_style(style) or ST.get_style(self.seq["meta"].get("style")), None
        else:
            preset = ST.get_style(self.seq["meta"].get("style"))
        base, geo = self._text_style(preset, "hook")
        at = max(0.0, float(at))
        with self.action("Add text"):
            c = M.text_clip(str(text), at, max(0.2, float(dur or 3.0)), {**base, **(style or {})})
            c.update(geo)
            if y is not None:
                c["y"] = max(0.02, min(0.98, float(y)))
            elif position is not None:
                c["y"] = POSITIONS.get(str(position), _f(position, c["y"]))
            if anim_in:
                c["anim_in"] = anim_in
            if role:
                c["role"] = role
            c.update({k: v for k, v in props.items() if k in CLIP_PROPS})
            self._place("text", "Titles", at, c["dur"])["clips"].append(c)
        return f"text added ({c['id']})"

    @tool("Set the hook: a short line over the first seconds that makes people stay (replaces the current hook).",
          text="string: at most 8 words", dur="number?: seconds, default 3")
    def set_hook(self, text: str, dur: float = 3.0) -> str:
        with self.action("Set hook"):
            for tr in M.tracks_of(self.seq, "text"):
                tr["clips"] = [c for c in tr["clips"] if c.get("role") != "hook"]
            self.seq["meta"]["hook"] = str(text)
            if str(text).strip():
                self.add_text(text, 0.0, min(float(dur or 3.0), max(1.0, M.content_duration(self.seq))), role="hook")
        return "hook set" if str(text).strip() else "hook removed"

    def captions(self) -> dict[str, Any] | None:
        return next((c for _t, c in M.iter_clips(self.seq, ("text",)) if c["type"] == "captions"), None)

    @tool("Word-by-word captions from what's said. style: a caption look from the style list; mode: "
          "pop | karaoke | box | word | typewriter | plain; emphasis: words to colour; position top..bottom or y 0-1; "
          "enabled false removes them. Other style fields (font, size, color, active_color...) go in overrides.",
          enabled="bool?", style="string?: a style preset id", mode="string?", emphasis="list?: words",
          position="string?", y="number?: 0-1 vertical placement", overrides="object?: caption style fields")
    def set_captions(self, enabled: bool = True, style: str | None = None, mode: str | None = None,
                     emphasis: list[str] | None = None, position: str | float | None = None,
                     overrides: dict[str, Any] | None = None, y: float | None = None) -> str:
        with self.action("Captions"):
            cap = self.captions()
            if enabled is False:
                for tr in M.tracks_of(self.seq, "text"):
                    tr["clips"] = [c for c in tr["clips"] if c["type"] != "captions"]
                return "captions removed"
            if cap is None:
                preset = ST.get_style(style or self.seq["meta"].get("style"))
                base, geo = self._text_style(preset, "captions")
                cap = M.captions_clip(0.0, max(M.MIN_DUR, M.content_duration(self.seq)), [], base)
                cap.update(geo)
                M.track_named(self.seq, "text", "Captions")["clips"].append(cap)
            elif style:
                preset = ST.get_style(style)
                if not preset:
                    raise EditError(f"No style {style!r}")
                base, geo = self._text_style(preset, "captions")
                cap["style"] = {**M.DEFAULT_CAPTION_STYLE, **base}
                cap.update(geo)
            if mode:
                cap["style"]["mode"] = mode
            if overrides:
                cap["style"].update(overrides)
            if emphasis is not None:
                parts = [x.lower().strip(".,!?\"'") for w in emphasis for x in str(w).split()]   # phrases count word by word
                cap["emphasis"] = [x for x in dict.fromkeys(parts) if len(x) > 2][:16]
            if y is not None:
                cap["y"] = max(0.02, min(0.98, float(y)))
            elif position is not None:
                cap["y"] = POSITIONS.get(str(position), _f(position, cap["y"]))
        n = len(cap.get("words") or [])
        return f"captions on ({n} words)" if n else "captions on, but there is no transcript yet: run Transcribe"

    # ------------------------------------------------------------ sound
    def _sfx_media(self, name: str) -> tuple[str, dict[str, Any]]:
        e = sfxlib.sound(name)
        if e is None:
            raise EditError(f"No sound called {name!r}. Sounds: {[x['name'] for x in sfxlib.sfx_list()][:40]}")
        return self.add_media(e["path"], name=e["name"], library=e["kind"]), e

    @tool("Add a sound effect at a time, by its name in the SOUNDS list (the user's own sounds and the built-in ones). "
          "A sound that builds should END on the moment it leads to; a hit should START on it.", sound="string",
          at="number: timeline seconds", volume="number?: 0-1.5, default the sound's own level")
    def add_sfx(self, sound: str, at: float, volume: float | None = None, auto: str = "") -> str:
        if sfxlib.sound(sound) is None and sfxlib.is_removed(sound):
            # The user deleted this built-in and has nothing like it: leave the moment silent, don't fail the edit.
            return f"skipped {sound}: that built-in sound was removed and none of your own sounds stands in for it"
        mid, e = self._sfx_media(sound)
        m = self.media(mid)
        at = max(0.0, float(at))
        vol = float(volume) if volume is not None else float(e.get("volume") or 0.7) if e["kind"] == "sfx" else 0.7
        with self.action("Add sound effect"):
            c = M.audio_clip(mid, at, 0.0, max(0.05, m["duration"]), volume=max(0.0, min(2.0, vol)),
                             role="sfx", name=e["name"])
            if auto:
                c["auto"] = auto
            self._place("audio", "SFX", at, c["dur"])["clips"].append(c)
        return f"{e['name']} at {at:.2f}s ({c['id']})"

    @tool("Background music, ducked under speech: a track by its name in the MUSIC list, or any track of a mood ("
          + ", ".join(sfxlib.MOODS) + "). 'none' removes the music.", music="string: a track name, a mood, or 'none'",
          volume="number?: 0-1, default the track's own level", start="number?: where in the track to begin, in seconds")
    def set_music(self, music: str = "none", volume: float | None = None, start: float = 0.0, path: str | None = None,
                  auto: str = "", mood: str | None = None) -> str:
        music = mood or music
        with self.action("Music"):
            for tr in M.tracks_of(self.seq, "audio"):
                tr["clips"] = [c for c in tr["clips"] if c.get("role") != "music"]
            if music in ("none", "", None) and not path:
                return "music removed"
            track = None if path else sfxlib.pick_track(music, self.seq["id"])
            if not path and not track:
                have = [t["name"] for t in sfxlib.music_tracks()]
                return (f"no track or mood called {music!r} in the music library" +
                        (f" (tracks: {have[:20]})" if have else " (it is empty: add music in the Sounds tab)") + "; nothing added")
            src = path or track["path"]
            mid = self.add_media(src, name=(track or {}).get("name") or Path(src).stem, library="music")
            m = self.media(mid)
            mdur = float(m.get("duration") or 0.0)
            if mdur < 0.1:
                raise EditError(f"Music track {m['name']!r} has zero duration")
            total = max(1.0, M.content_duration(self.seq))
            start = max(0.0, min(float(start or 0), max(0.0, mdur - 2)))
            vol = float(volume) if volume is not None else float((track or {}).get("volume", 0.18))
            pos, n = 0.0, 0
            c = None
            while pos < total - 0.05 and n < 30:                # a track shorter than the edit loops cleanly
                dur = min(mdur - start, total - pos)
                if dur < 0.05:
                    break
                c = M.audio_clip(mid, pos, start, dur, volume=vol, role="music", duck=True,
                                 afade_in=0.4 if n == 0 else 0.05, afade_out=0.05, name=m["name"])
                if auto:
                    c["auto"] = auto
                self._place("audio", "Music", pos, dur)["clips"].append(c)
                pos, start, n = pos + dur, 0.0, n + 1
            if c is not None:
                c["afade_out"] = min(1.5, c["dur"] / 3)
        return f"music: {m['name']}"

    @tool("Set the volume of a clip or of 'all' main clips (1 = original, 0 = silent).", target="string", volume="number")
    def set_volume(self, target: str, volume: float) -> str:
        with self.action("Volume"):
            for c in self._targets(target, ("video", "audio")):
                c["volume"] = max(0.0, min(4.0, float(volume)))
        return "volume set"

    @tool("Clean up speech on the main clips: rumble filter, gentle compression, noise reduction.", on="bool?")
    def enhance_voice(self, on: bool = True) -> str:
        with self.action("Enhance voice"):
            for c in self._targets("all", ("video",)):
                c["enhance"] = bool(on)
        return "voice enhance " + ("on" if on else "off")

    # ------------------------------------------------------------ coherence
    def _refit_music(self) -> bool:
        """Make the music bed run from the start to the end of the picture again. True if it had to change."""
        music = [c for _t, c in M.iter_clips(self.seq, ("audio",)) if c.get("role") == "music"]
        if not music:
            return False
        total = M.content_duration(self.seq)
        first = min(music, key=lambda c: c["start"])
        if first["start"] < 0.05 and abs(max(M.clip_end(c) for c in music) - total) <= 0.3:
            return False
        name = first.get("name") or ""
        known = sfxlib.sound(name)
        self.set_music(name or "custom", first.get("volume"), first.get("in", 0.0),
                       path=None if known else self.media(first["media"])["path"], auto=first.get("auto", ""))
        return True

    def _open_gap(self, at: float, dur: float) -> None:
        for tr in self.seq["tracks"]:
            for c in tr["clips"]:
                if c.get("role") == "music":
                    continue
                if c["start"] >= at - 1e-3 and not (c["type"] == "captions" and c.get("auto")):
                    c["start"] = round(c["start"] + dur, 4)
        for m in self.seq["markers"]:
            if m["t"] >= at:
                m["t"] = round(m["t"] + dur, 3)

    @tool("Cold open: play a short, punchy stretch from later in the edit FIRST as a teaser (with a flash back to "
          "the start), so the viewer sees where it is going. Give the stretch in timeline seconds; 1.5-4 seconds works best.",
          start="number: where the teaser stretch begins", end="number: where it ends")
    def add_cold_open(self, start: float, end: float) -> str:
        main = M.main_track(self.seq)
        with self.action("Cold open"):
            old_len = float(self.seq["meta"].get("cold_open") or 0)
            if old_len > 0:
                self.remove_cold_open()
                start = max(0.0, float(start) - old_len)
                end = max(0.0, float(end) - old_len)
            start, end = max(0.0, float(start)), min(M.content_duration(self.seq), float(end))
            if end - start < 0.6:
                raise EditError("A cold open needs at least 0.6 seconds")
            end = min(end, start + 6.0)
            pieces = []
            for c in main["clips"]:
                a, b = max(start, c["start"]), min(end, M.clip_end(c))
                if c["type"] == "video" and b - a > 0.05:
                    n = M.clone_clip(c)
                    n.update(start=round(a - start, 4), dur=round(b - a, 4), transition=None, teaser=True,
                             **{"in": round(c["in"] + (a - c["start"]) * float(c.get("speed") or 1), 4)})
                    n["kf"] = {}
                    pieces.append(n)
            if not pieces:
                raise EditError("There is no picture in that stretch")
            length = max(M.clip_end(n) for n in pieces)
            self._open_gap(0.0, length)
            main["clips"] += pieces
            for _t, c in M.iter_clips(self.seq, ("text",)):
                if c.get("role") == "hook":                     # the hook line sits over the teaser
                    c["start"] = 0.0
            flash = M.fx_clip("flash", max(0.0, length - 0.06), 0.3, {"color": "#FFFFFF"})
            flash["auto"] = "cold_open"
            self._place("fx", "Effects", flash["start"], 0.3)["clips"].append(flash)
            self.add_sfx("whoosh", max(0.0, length - 0.3), 0.55, auto="cold_open")
            self.seq["meta"]["cold_open"] = round(length, 2)
            self._refit_music()
        return f"cold open added ({length:.1f}s teaser)"

    def remove_cold_open(self) -> None:
        length = float(self.seq["meta"].get("cold_open") or 0)
        if length <= 0:
            return
        with self.action("Remove cold open"):
            for tr in self.seq["tracks"]:
                tr["clips"] = [c for c in tr["clips"] if not c.get("teaser") and c.get("auto") != "cold_open"]
            self.seq["meta"]["cold_open"] = 0
            self._close_gap(0.0, length)
            self._refit_music()

    @tool("How the edit ends: 'cut' (stops clean on the last word), 'freeze' (the last frame freezes with a camera "
          "shutter: a punchline button) or 'fade' (picture and sound fade out: a soft landing).", kind="string: cut | freeze | fade")
    def set_ending(self, kind: str) -> str:
        if kind not in ("cut", "freeze", "fade"):
            raise EditError("kind is cut, freeze or fade")
        total = M.content_duration(self.seq)
        last = max((c for c in M.main_track(self.seq)["clips"] if c["type"] in ("video", "image")), key=M.clip_end, default=None)
        if last is None:
            raise EditError("No picture on the main track")
        with self.action("Ending"):
            for tr in self.seq["tracks"]:
                tr["clips"] = [c for c in tr["clips"] if c.get("auto") != "ending"]
            last["fade_out"] = last["afade_out"] = 0.0
            if kind == "freeze" and total > 1.5:
                hold = min(0.8, total / 4)
                for eff, pr in (("freeze", {}), ("punch", {"amount": 1.12})):
                    c = M.fx_clip(eff, total - hold, hold, pr)
                    c["auto"] = "ending"
                    self._place("fx", "Effects", c["start"], hold)["clips"].append(c)
                self.add_sfx("shutter", total - hold, 0.6, auto="ending")
            elif kind == "fade":
                last["fade_out"] = last["afade_out"] = min(0.7, last["dur"] / 2)
            self.seq["meta"]["ending"] = kind
        return f"ending: {kind}"

    @tool("Clean up the edit so it reads as one piece: land effects and sounds on the word or cut they belong to "
          "(sounds that build end ON the moment), thin out pile-ups, keep text from overlapping other text or the "
          "captions, and fit the music to the length.")
    def tidy_edit(self) -> str:
        total = M.content_duration(self.seq)
        words = [w["s"] for w in self.timeline_words()]
        cuts = sorted({c["start"] for c in M.main_track(self.seq)["clips"]} | {0.0})
        anchors = sorted(set(words) | set(cuts))
        notes: list[str] = []

        def near(t: float, reach: float = 0.2) -> float:
            best = min(anchors, key=lambda a: abs(a - t), default=t)
            return best if abs(best - t) <= reach else t

        with self.action("Tidy the edit"):
            moved = dropped = 0
            camera = ("punch", "slow_zoom", "pull_out")
            for tr in M.tracks_of(self.seq, "fx"):
                keep: list[dict] = []
                for c in sorted(tr["clips"], key=lambda c: c["start"]):
                    if c["effect"] == "progress_bar":
                        c["start"], c["dur"] = 0.0, max(M.MIN_DUR, total)
                        keep.append(c)
                        continue
                    if c["start"] >= total - 0.05:
                        dropped += 1
                        continue
                    if not c.get("auto"):
                        t = near(c["start"])
                        moved += abs(t - c["start"]) > 0.02
                        c["start"] = round(min(t, max(0.0, total - M.MIN_DUR)), 3)
                    rem = total - c["start"]
                    if rem < M.MIN_DUR:
                        dropped += 1
                        continue
                    c["dur"] = round(max(M.MIN_DUR, min(c["dur"], rem)), 3)
                    keep.append(c)
                tr["clips"] = keep
            seen: list[dict] = []                               # across all effect tracks: no stacking of the same idea
            for _t, c in sorted(M.iter_clips(self.seq, ("fx",)), key=lambda x: x[1]["start"]):
                if c["effect"] == "progress_bar":
                    continue
                clash = any((o["effect"] == c["effect"] or (o["effect"] in camera and c["effect"] in camera))
                            and c["start"] < M.clip_end(o) + (0.6 if c["effect"] in camera else 0.15) for o in seen)
                if clash and not c.get("auto") == "ending":
                    c["_drop"] = True
                    dropped += 1
                else:
                    seen.append(c)
            for tr in M.tracks_of(self.seq, "fx"):
                tr["clips"] = [c for c in tr["clips"] if not c.pop("_drop", False)]
            sfx = sorted((c for _t, c in M.iter_clips(self.seq, ("audio",)) if c.get("role") == "sfx"), key=lambda c: c["start"])
            last_start = -9.0
            heard: dict[str, float] = {}
            for c in sfx:
                e = sfxlib.sound(c.get("name", "")) or {}
                builds = ("before" in (e.get("desc") or "").lower() or "build" in (e.get("desc") or "").lower()
                          or "riser" in c.get("name", "").lower())
                if not c.get("auto"):
                    if builds:                                   # a riser ends where the moment starts
                        end = near(M.clip_end(c), 0.6)
                        new = max(0.0, end - c["dur"])
                    else:
                        new = near(c["start"])
                    moved += abs(new - c["start"]) > 0.02
                    c["start"] = round(new, 3)
                name = c.get("name", "")
                crowded = c["start"] - last_start < (0.18 if c.get("auto") else 0.7) and not builds
                repeat = not c.get("auto") and c["start"] - heard.get(name, -99.0) < 3.0
                if c["start"] >= total - 0.03 or crowded or repeat:
                    c["_drop"] = True
                    dropped += 1
                else:
                    last_start = c["start"]
                    heard[name] = c["start"]
            for tr in M.tracks_of(self.seq, "audio"):
                tr["clips"] = [c for c in tr["clips"] if not c.pop("_drop", False)]
            cap = self.captions()
            texts = sorted((c for _t, c in M.iter_clips(self.seq, ("text",)) if c["type"] == "text"), key=lambda c: c["start"])
            shifted = 0
            said: dict[str, float] = {}
            for c in list(texts):
                key = re.sub(r"[^\w]+", "", c.get("text", "").lower())
                on_screen = [o for o in texts if o is not c and o["start"] <= c["start"] < M.clip_end(o)]
                if c.get("role") not in ("hook", "card", "closing") and ((key in said and c["start"] - said[key] < 20) or len(on_screen) >= 2):
                    c["_drop"] = True
                    texts.remove(c)
                    dropped += 1
                else:
                    said[key] = c["start"]
            for tr in M.tracks_of(self.seq, "text"):
                tr["clips"] = [c for c in tr["clips"] if not c.pop("_drop", False)]
            for i, c in enumerate(texts):
                for o in texts[:i]:
                    if c["start"] < M.clip_end(o) and abs(c.get("y", 0.5) - o.get("y", 0.5)) < 0.09:
                        c["y"] = round(min(0.9, o.get("y", 0.5) + 0.13), 3) if o.get("y", 0.5) < 0.45 else round(max(0.08, o.get("y", 0.5) - 0.13), 3)
                        shifted += 1
                if cap is not None and abs(c.get("y", 0.5) - cap.get("y", 0.7)) < 0.09:
                    c["y"] = 0.16 if cap.get("y", 0.7) > 0.4 else 0.82
                    shifted += 1
                c["dur"] = round(max(0.3, min(c["dur"], max(0.3, total - c["start"]))), 3)
            if self._refit_music():
                notes.append("music refitted")
            if moved:
                notes.append(f"{int(moved)} effect(s)/sound(s) moved onto a word or cut")
            if dropped:
                notes.append(f"{dropped} pile-up(s) removed")
            if shifted:
                notes.append(f"{shifted} text(s) moved clear")
        return "tidied: " + (", ".join(notes) if notes else "nothing needed changing")

    # ------------------------------------------------------------ style
    @tool("Apply an editing style to the whole sequence: captions, hook look, colour, framing, pacing (jump cuts, "
          "zoom punches), transitions, sound effects and music in one go. Replaces what a previous style added and "
          "keeps anything placed by hand.", style="string: a style preset id")
    def apply_style(self, style: str, cut: bool = True, auto_fx: bool = True,
                    keep_framing: bool = False, keep_music: bool = False) -> str:
        preset = ST.get_style(style)
        if not preset:
            raise EditError(f"No style {style!r}. Styles: {[s['id'] for s in ST.list_styles()]}")
        pace = ST.pacing(preset)
        with self.action(f"Apply style: {preset['name']}"):
            for tr in self.seq["tracks"]:                      # drop what an earlier style generated (keep cold_open & ending)
                tr["clips"] = [c for c in tr["clips"]
                               if not c.get("auto") or c["type"] == "captions" or c.get("auto") in ("cold_open", "ending")]
            self.seq["meta"]["style"] = preset["id"]
            if cut and pace["cut_silences"] and not self.seq["meta"].get("silences_cut"):
                self.remove_silences(pace["min_gap"], long=0)
            mains = self._targets("all")
            for c in mains:
                c["grade"] = FX.look_grade(preset.get("look", "none")) if isinstance(preset.get("look"), str) \
                    else dict(preset.get("look") or {})
                c["lut"] = preset.get("lut", "")
                c["effects"] = copy.deepcopy(preset.get("clip_effects") or [])
                if not keep_framing and not c.get("region"):
                    c["fit"] = preset.get("framing", c.get("fit", "fill"))
            for i, c in enumerate(mains):                      # transitions only where the footage really jumps
                prev = mains[i - 1] if i else None
                jump = prev is not None and (prev["media"] != c["media"] or abs(c["in"] - M.source_out(prev)) > 2.0)
                c["transition"] = {"type": pace["transition"], "dur": 0.35} if jump and pace["transition"] != "cut" else None
            if self.captions() is not None or self.timeline_words():
                self.set_captions(True, style=preset["id"])
            for _t, c in M.iter_clips(self.seq, ("text",)):
                if c.get("role") == "hook":
                    base, geo = self._text_style(preset, "hook")
                    c["style"] = {**M.DEFAULT_TEXT_STYLE, **base}
                    c.update(geo)
            total = M.content_duration(self.seq)
            sounds = preset.get("sfx") or {}
            sents = self.sentences()
            if auto_fx and pace["punch_every"] and total > 3:
                nxt = min(2.0, pace["punch_every"])
                for sn in sents:
                    if sn["s"] >= nxt and total - sn["s"] > 1.0:
                        self.add_fx("punch", sn["s"], min(1.3, max(0.6, sn["e"] - sn["s"])), pace["punch_amount"], auto=style)
                        if sounds.get("punch") and sfxlib.sound(sounds["punch"]):
                            self.add_sfx(sounds["punch"], max(0.0, sn["s"] - 0.12), 0.5, auto=style)
                        nxt = sn["s"] + pace["punch_every"]
            if auto_fx and sounds.get("emphasis"):
                cap = self.captions()
                emph_set = {e.lower() for e in (cap or {}).get("emphasis") or []}
                if emph_set and sfxlib.sound(sounds["emphasis"]):
                    last_e = -5.0
                    for w in self.timeline_words():
                        clean = re.sub(r"[^\w']", "", w["w"].lower())
                        if clean in emph_set and w["s"] - last_e >= 4.0 and w["s"] > 0.6:
                            self.add_sfx(sounds["emphasis"], w["s"], 0.48, auto=style)
                            last_e = w["s"]
            if pace["slow_zoom"]:
                spans = [s for s in sents if s["e"] - s["s"] >= 2.2] or ([{"s": 0.0, "e": total}] if total > 2 else [])
                for sn in spans[::2]:
                    self.add_fx("slow_zoom", sn["s"], sn["e"] - sn["s"], 1.1, auto=style)
            if sounds.get("hook") and sfxlib.sound(sounds["hook"]) and total > 1:
                self.add_sfx(sounds["hook"], 0.0, 0.6, auto=style)
            ex = preset.get("extras") or {}
            if ex.get("progress_bar"):
                self.add_fx("progress_bar", 0.0, total, color=ex["progress_bar"], auto=style)
            for name in ("vignette", "letterbox", "dim"):
                if ex.get(name):
                    self.add_fx(name, 0.0, total, ex[name], auto=style)
            if (not keep_music and preset.get("music_mood")
                    and not any(c.get("role") == "music" for _t, c in M.iter_clips(self.seq, ("audio",)))):
                self.set_music(preset["music_mood"], auto=style)
        return f"style '{preset['name']}' applied"

    # ------------------------------------------------------------ meta
    @tool("Set the Short's packaging: title, description and tags.", title="string?", description="string?", tags="list?")
    def set_meta(self, title: str | None = None, description: str | None = None, tags: list[str] | None = None,
                 **more: Any) -> str:
        with self.action("Edit details"):
            meta = self.seq["meta"]
            if title is not None:
                meta["title"] = str(title)[:100]
            if description is not None:
                meta["description"] = str(description)
            if tags is not None:
                meta["tags"] = [str(t).lstrip("#") for t in tags][:20]
            meta.update(more)
        return "details updated"

    @tool("Drop a marker on the timeline (a note to yourself or the user).", t="number", label="string?")
    def add_marker(self, t: float, label: str = "") -> str:
        with self.action("Marker"):
            self.seq["markers"].append({"t": round(max(0.0, float(t)), 3), "label": str(label)[:60]})
            self.seq["markers"].sort(key=lambda m: m["t"])
        return "marker added"

    # ------------------------------------------------------------ tracks
    def add_track(self, kind: str, name: str = "") -> dict[str, Any]:
        with self.action("Add track"):
            n = len(M.tracks_of(self.seq, kind)) + 1
            tr = M.new_track(kind, name or f"{ {'video': 'Video', 'audio': 'Audio', 'text': 'Text', 'fx': 'Effects'}[kind] } {n}")
            idx = next((i for i, t in enumerate(self.seq["tracks"]) if t["kind"] == kind), len(self.seq["tracks"]))
            self.seq["tracks"].insert(idx, tr)
        return tr

    def remove_track(self, track_id: str) -> None:
        with self.action("Remove track"):
            self.seq["tracks"] = [t for t in self.seq["tracks"] if t["id"] != track_id]

    def set_track(self, track_id: str, **props: Any) -> None:
        with self.action("Track"):
            tr = M.find_track(self.seq, track_id)
            if tr:
                tr.update(props)

    # ------------------------------------------------------------ agent entry point
    def call(self, name: str, args: dict[str, Any] | None = None) -> str:
        """Run a tool by name with JSON arguments. Errors come back as text the agent can act on."""
        if name not in TOOLS:
            return f"ERROR: no tool named {name!r}. Tools: {', '.join(TOOLS)}"
        args = dict(args or {})
        spec = TOOLS[name]["params"]
        unknown = [k for k in args if k not in spec]
        if unknown:
            return f"ERROR: {name} doesn't take {unknown}. Arguments: {list(spec) or 'none'}"
        missing = [k for k, v in spec.items() if "?" not in v.split(":")[0] and k not in args]
        if missing:
            return f"ERROR: {name} needs {missing}"
        try:
            for k, v in list(args.items()):
                kind = spec[k].split(":")[0].rstrip("?").strip()
                if kind == "number" and v is not None:
                    args[k] = float(v)
                elif kind == "bool" and isinstance(v, str):
                    args[k] = v.strip().lower() in ("true", "yes", "1", "on")
            return str(getattr(self, name)(**args))
        except EditError as e:
            return f"ERROR: {e}"
        except (TypeError, ValueError, KeyError, IndexError) as e:
            return f"ERROR: bad arguments for {name}: {e}"


from . import autotools  # noqa: E402,F401 - registers the footage-aware tools on Editor
