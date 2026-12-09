"""Automatic tools that look at the footage itself: find the people in it, reframe on one of them, split at
scene changes, mark the beats of a music track. They are added to the Editor (and so to the agents' tool list)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..media import probe
from . import model as M
from . import subjects as S
from .ops import EditError, Editor, tool

FACE_MODEL = S.model_path("face")
AT_Y = 0.40                      # how far down the frame a followed head sits, when there is room to choose
WHO = ("largest", "left", "right", "center", "all")


def face_model_ready() -> bool:
    return S.ready("face")


def download_face_model() -> Path:
    """Fetch OpenCV's small YuNet face detector (about 230 KB) for face-tracking reframes."""
    return S.download("face")


def body_model_ready() -> bool:
    return S.ready("body")


def download_body_model() -> Path:
    """Fetch the NanoDet people detector (about 3.8 MB), for people whose face isn't in view."""
    return S.download("body")


# ---------------------------------------------------------------- looking at the footage
def _footage(self: Editor, clips: list[dict[str, Any]]) -> list[tuple[str, str, str, float, float]]:
    """(clip id, media id, file to read, source in, source out) for each clip. Call with the editor locked."""
    jobs = []
    for c in clips:
        m = self.media(c["media"])
        path = m["proxy"] if m.get("proxy") and Path(m["proxy"]).exists() else m["path"]
        jobs.append((c["id"], c["media"], path, float(c["in"]), float(M.source_out(c))))
    return jobs


def _look(self: Editor, jobs: list[tuple[str, str, str, float, float]]) -> dict[str, S.Track]:
    """Analyse the footage behind each clip (slow the first time; run it outside the editor lock)."""
    from ..jobs import check_cancel

    return {cid: S.analyse(path, self.dir / "subjects" / f"{mid}.json", a, b, check_cancel) for cid, mid, path, a, b in jobs}


def _fill_frame(self: Editor, c: dict[str, Any], scale: float) -> dict[str, Any]:
    """How a clip's picture sits in its window when it fills it: kx, ky = picture size in window widths/heights."""
    m = self.media(c["media"])
    l, t, r, b = (list(c.get("crop") or []) + [0, 0, 0, 0])[:4]
    fw, fh = max(2.0, m["width"] * (1 - l - r)), max(2.0, m["height"] * (1 - t - b))
    reg = c.get("region")
    rw = (reg[2] if reg else 1.0) * self.seq["width"]
    rh = (reg[3] if reg else 1.0) * self.seq["height"]
    s = max(rw / fw, rh / fh) * scale
    return {"kx": fw * s / rw, "ky": fh * s / rh, "crop": (l, t, r, b), "flip": bool(c.get("flip"))}


def _pan(fr: dict[str, Any], x: float, y: float) -> tuple[float, float]:
    """Where the picture has to sit (offset from centred, in frame widths / heights) to put the source point
    x, y in the middle of the frame and AT_Y down it."""
    l, t, r, b = fr["crop"]
    x = min(1.0, max(0.0, (x - l) / max(1e-6, 1 - l - r)))
    y = min(1.0, max(0.0, (y - t) / max(1e-6, 1 - t - b)))
    if fr["flip"]:
        x = 1 - x
    return (0.5 - x) * fr["kx"], (AT_Y - 0.5) + (0.5 - y) * fr["ky"]


def _gauss(v: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.3 or len(v) < 3:
        return v
    r = min(len(v) - 1, int(math.ceil(sigma * 3)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    # the ends continue the way the path was heading, so a move isn't flattened where a shot starts or stops
    return np.convolve(np.pad(v, r, mode="reflect", reflect_type="odd"), k / k.sum(), mode="valid")


def _camera(t: np.ndarray, target: np.ndarray, lim: float, smooth: float, max_speed: float, deadzone: float) -> np.ndarray | None:
    """The camera's path through one shot, from where the subject was seen (NaN = not seen). Everything is in
    frame widths (or heights) and timeline seconds. It glides: outliers dropped, smoothed, held still while the
    subject stays inside the dead zone, and never faster than max_speed."""
    v = np.asarray(target, dtype=np.float64)
    ok = ~np.isnan(v)
    if not ok.any():
        return None
    v = np.clip(np.interp(t, t[ok], v[ok]), -lim, lim)
    n = len(v)
    if n == 1 or lim <= 1e-4:
        return v
    dt = max(1e-3, float(np.median(np.diff(t))))
    if n >= 3:                                              # one wild detection shouldn't move the camera
        mid = np.median(np.stack([v[:-2], v[1:-1], v[2:]]), axis=0)
        v = np.concatenate([v[:1], mid, v[-1:]])
    v = _gauss(v, smooth / 2.5 / dt)
    if float(np.ptp(v)) < max(0.012, deadzone * 0.5):       # they hardly move: a locked-off shot
        return np.full(n, float(np.clip(np.median(v), -lim, lim)))
    cam = np.empty(n)
    cam[0] = float(np.median(v[:max(1, int(round(1.0 / dt)))]))
    for i in range(1, n):
        d = v[i] - cam[i - 1]
        cam[i] = v[i] - math.copysign(deadzone, d) if abs(d) > deadzone else cam[i - 1]
    if max_speed > 0:
        for i in range(1, n):                               # no faster than this...
            step = max_speed * (t[i] - t[i - 1])
            cam[i] = min(max(cam[i], cam[i - 1] - step), cam[i - 1] + step)
        for i in range(n - 2, -1, -1):                      # ...so start moving early instead of catching up late
            step = max_speed * (t[i + 1] - t[i])
            cam[i] = min(max(cam[i], cam[i + 1] - step), cam[i + 1] + step)
    cam = np.clip(_gauss(cam, 0.3 / dt), -lim, lim)
    if float(np.ptp(cam)) < 0.02:                           # a drift too small to see: don't move at all
        return np.full(n, float(np.median(cam)))
    return cam


def _simplify(t: np.ndarray, v: np.ndarray, tol: float = 0.004) -> list[int]:
    """The few points of a path that, joined by straight lines, stay within tol of it."""
    keep = {0, len(v) - 1}
    stack = [(0, len(v) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        line = v[i] + (v[j] - v[i]) * (t[i + 1:j] - t[i]) / max(1e-9, t[j] - t[i])
        err = np.abs(v[i + 1:j] - line)
        k = int(np.argmax(err))
        if err[k] > tol:
            keep.add(i + 1 + k)
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return sorted(keep)


def _choose(people: list[dict[str, Any]], who: str) -> tuple[list[dict[str, Any]], bool]:
    """The people to follow in one shot, and whether the one asked for was there."""
    if not people:
        return [], who in WHO
    if who == "all":
        return people, True
    mid = {p["id"]: float(np.median([s[S.X] for _t, s in p["samples"]])) for p in people}
    if who == "left":
        return [min(people, key=lambda p: mid[p["id"]])], True
    if who == "right":
        return [max(people, key=lambda p: mid[p["id"]])], True
    if who == "center":
        return [min(people, key=lambda p: abs(mid[p["id"]] - 0.5))], True
    named = [p for p in people if p["id"] == who]
    return (named, True) if named else (people[:1], who == "largest")


def _targets_for(track: S.Track, s: float, e: float, keys: list[int], who: str) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Where the followed subject is at each look of one shot: (x, y, found the one asked for, found anybody)."""
    xs, ys = np.full(len(keys), np.nan), np.full(len(keys), np.nan)
    chosen, asked = _choose(track.people(s, e), who)
    at = {k: i for i, k in enumerate(keys)}
    if chosen:
        seen: dict[int, list[list[float]]] = {}
        for p in chosen:
            for t, sub in p["samples"]:
                seen.setdefault(int(round(t / S.STEP)), []).append(sub)
        for k, subs in seen.items():
            if k in at:
                if len(subs) == 1:
                    xs[at[k]], ys[at[k]] = subs[0][S.X], subs[0][S.Y]
                else:                                        # everyone: the middle of the group
                    xs[at[k]] = (min(x[S.X0] for x in subs) + max(x[S.X1] for x in subs)) / 2
                    ys[at[k]] = float(np.mean([x[S.Y] for x in subs]))
        return xs, ys, asked, True
    for t, m in track.motion(s, e):                          # nobody to find: go where the motion is
        k = int(round(t / S.STEP))
        if k in at:
            xs[at[k]] = m
    return xs, ys, asked, False


def _keys_for(c: dict[str, Any], track: S.Track, fr: dict[str, Any], who: str, smooth: float, max_speed: float,
              deadzone: float) -> tuple[list[dict], list[dict], float, bool]:
    """Keyframes for a clip's x and y that follow the subject shot by shot, the seconds the person asked for
    wasn't in view, and whether anyone was found."""
    a, b = float(c["in"]), float(M.source_out(c))
    speed = float(c.get("speed") or 1)
    lim_x, lim_y = max(0.0, (fr["kx"] - 1) / 2), max(0.0, (fr["ky"] - 1) / 2)
    bounds = [a] + track.cuts(a, b) + [b]
    all_keys = track.keys(a, b)
    out_x: list[dict] = []
    out_y: list[dict] = []
    missing, anyone = 0.0, False
    shots = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        last = i == len(bounds) - 2
        keys = [k for k in all_keys if s - 1e-6 <= k * S.STEP and (k * S.STEP < e - 1e-6 or last)]
        if len(bounds) == 2:
            keys = all_keys
        path = None
        if keys:
            xs, ys, asked, found = _targets_for(track, s, e, keys, who)
            anyone = anyone or found
            if not asked:
                missing += (e - s) / speed
            t = np.array([(k * S.STEP - a) / speed for k in keys])
            px = np.array([_pan(fr, x, 0.5)[0] if not math.isnan(x) else np.nan for x in xs])
            py = np.array([_pan(fr, 0.5, y)[1] if not math.isnan(y) else np.nan for y in ys])
            calm = 1.0 if found else 2.0                     # motion is a rough guide: move less on it
            cx = _camera(t, px, lim_x, max(smooth, 2.0 * (calm - 1)), max_speed / calm, deadzone * calm)
            cy = _camera(t, py, lim_y, max(smooth, 1.5), max_speed * 0.6, deadzone * 1.5) if lim_y > 1e-4 else None
            path = (t, cx, cy)
        shots.append(((s - a) / speed, (e - a) / speed, path))
    for axis, out in ((1, out_x), (2, out_y)):
        vals = [sh[2][axis] if sh[2] is not None else None for sh in shots]
        if all(v is None for v in vals):
            continue
        for i, (start, end, path) in enumerate(shots):
            v = vals[i]
            if v is None:                                    # a shot too short to look at: borrow its neighbour's framing
                near = next((vals[j] for j in sorted(range(len(vals)), key=lambda j: abs(j - i)) if vals[j] is not None))
                keys_ = [(start, float(near[0] if i < len(vals) - 1 else near[-1]))]
            else:
                t = path[0]
                stop = end if i == len(shots) - 1 else max(start, end - 0.04)
                if len(t) >= 2:                              # carry the move on to the edges of the shot
                    lim = lim_x if axis == 1 else lim_y
                    if t[0] - start > 0.02:
                        v0 = v[0] - (v[1] - v[0]) / (t[1] - t[0]) * (t[0] - start)
                        t, v = np.concatenate([[start], t]), np.concatenate([[min(lim, max(-lim, v0))], v])
                    if stop - t[-1] > 0.02:
                        v1 = v[-1] + (v[-1] - v[-2]) / (t[-1] - t[-2]) * (stop - t[-1])
                        t, v = np.concatenate([t, [stop]]), np.concatenate([v, [min(lim, max(-lim, v1))]])
                idx = _simplify(t, v)
                keys_ = [(min(stop, max(start, float(t[j]))), float(v[j])) for j in idx]
                keys_[0] = (start, keys_[0][1])              # the new framing starts on the cut itself
            if i:
                keys_[0] = (keys_[0][0] - 0.002 if keys_[0][0] > 0.01 else 0.0, keys_[0][1])
            rows = [{"t": round(tt, 3), "v": round(0.5 + vv, 4), "ease": "linear"} for tt, vv in keys_]
            if i < len(shots) - 1:                           # then hold right up to the cut
                rows[-1]["ease"] = "hold"
            out += rows
        clean: list[dict] = []
        for k in sorted(out, key=lambda k: k["t"]):
            k["t"] = min(max(0.0, k["t"]), round(float(c["dur"]), 3))
            if clean and k["t"] - clean[-1]["t"] < 0.021:
                continue
            clean.append(k)
        out[:] = clean
    return out_x, out_y, missing, anyone


def _apply_keys(c: dict[str, Any], prop: str, keys: list[dict]) -> None:
    M.clear_kf(c, prop)
    if not keys:
        return
    if len({k["v"] for k in keys}) == 1:                     # it never moves: a plain position
        c[prop] = keys[0]["v"]
        return
    c.setdefault("kf", {})[prop] = keys


def _widest_group(track: S.Track, a: float, b: float) -> float:
    """The most of the picture width the people in view take up together at any one moment (heads, edge to edge)."""
    at: dict[float, list[list[float]]] = {}
    for p in track.people(a, b):
        for t, sub in p["samples"]:
            at.setdefault(t, []).append(sub)
    spans = [max(x[S.X] + x[S.W_] for x in subs) - min(x[S.X] - x[S.W_] for x in subs) for subs in at.values() if len(subs) > 1]
    return float(np.percentile(spans, 90)) if spans else 0.0


# ---------------------------------------------------------------- tools
def _describe(self: Editor, c: dict[str, Any], track: S.Track, brief: bool) -> str:
    a, b = float(c["in"]), float(M.source_out(c))
    people = track.people(a, b)[:4]
    cuts = [M.timeline_time(c, t) for t in track.cuts(a, b)]
    fr = _fill_frame(self, c, float(c.get("scale") or 1))
    head = f'{c["id"]} {c["start"]:.2f}-{M.clip_end(c):.2f}s'
    if brief:
        who = ", ".join(f'{p["id"]} x{np.median([s[S.X] for _t, s in p["samples"]]):.2f} ({p["share"]:.0%})' for p in people)
        return f'{head}: {who or "nobody found"}' + (", camera cuts at " + ", ".join(f"{t:.1f}s" for t in cuts[:6]) if cuts else "")
    head += f', framed {c.get("fit", "fill")}'
    if fr["kx"] > 1.02:
        head += f' (filling the frame shows {1 / fr["kx"]:.0%} of the picture width)'
    head += f': {len(people)} {"person" if len(people) == 1 else "people"}'
    if cuts:
        head += ", camera cuts at " + ", ".join(f"{t:.2f}s" for t in cuts[:6]) + ("…" if len(cuts) > 6 else "")
    lines = [head]
    for p in people:
        sm = p["samples"]
        xs = np.array([s[S.X] for _t, s in sm])
        ts = [M.timeline_time(c, t) for t, _s in sm]
        line = f' {p["id"]} ({p["kind"]}) in view {p["share"]:.0%}'
        if p["share"] < 0.9:
            line += f' ({ts[0]:.1f}-{ts[-1]:.1f}s)'
        line += (f', head x {np.median(xs):.2f} y {np.median([s[S.Y] for _t, s in sm]):.2f}, '
                 f'body x {np.median([s[S.X0] for _t, s in sm]):.2f}-{np.median([s[S.X1] for _t, s in sm]):.2f}, '
                 f'head is {p["w"]:.0%} of the width')
        lo, hi = np.percentile(xs, [5, 95])
        if hi - lo > 0.05 and len(xs) >= 4:
            pick = sorted({int(round(i)) for i in np.linspace(0, len(xs) - 1, min(5, len(xs)))})
            sm_x = _gauss(xs, 1.0)
            line += ", moves: " + ", ".join(f"{ts[i]:.1f}s x {sm_x[i]:.2f}" for i in pick)
        else:
            line += ", stays put"
        lines.append(line)
    if not people:
        mo = track.motion(a, b)
        lines.append(" nobody found" + (f"; the action is around x {np.median([m for _t, m in mo]):.2f}" if mo else ""))
    return "\n".join(lines)


@tool("List the people in a clip or every main clip (faces and bodies) with ids like p1 and p2. For each one it "
      "says where they are (x, y are 0-1 across and down the source picture), how they move, and it gives the "
      "camera cuts. Give an id to auto_reframe to follow that person. Reading only: it changes nothing.",
      target="string?: a clip id or 'all'")
def find_subjects(self: Editor, target: str = "all") -> str:
    with self.lock:
        clips = self._targets(target, ("video",))               # noqa: SLF001
        if not clips:
            raise EditError("There are no video clips to look at")
        jobs = _footage(self, clips)
    tracks = _look(self, jobs)
    with self.lock:
        live = [(c, tracks[c["id"]]) for c in (M.find_clip(self.seq, cid)[1] for cid, *_ in jobs) if c is not None]
        text = "\n".join(_describe(self, c, tr, False) for c, tr in live)
        if len(text) > 2200:
            text = "\n".join(_describe(self, c, tr, True) for c, tr in live)[:2200]
    note = ("People are told apart by where they are in the picture, not by their face. Follow one with "
            "auto_reframe(target, person): an id, or largest, left, right, center, all.")
    if not S.ready("face"):
        note = "The face tracker isn't installed (Settings → Face tracker → Get it), so " + \
               ("only bodies were looked for. " if S.ready("body") else "nobody can be found yet. ") + note
    return f"Using {S.how()}.\n{text}\n{note}"


@tool("Follow a person so they stay in the vertical frame as they move, with a smooth camera that cuts when the "
      "footage cuts. Follows the largest person unless told who. Clips framed 'fit' are switched to 'fill' first. "
      "Undo it with clear_reframe.",
      target="string?: a clip id or 'all'",
      person="string?: p1, p2... (from find_subjects) | largest (default) | left | right | center | all (keep everyone in)",
      smooth="number?: seconds of smoothing, 0-5, default 1.2 (higher is a calmer camera)",
      max_speed="number?: fastest pan in frame widths per second, default 0.5 (0 = no limit)",
      deadzone="number?: how far the person may drift from the middle before the camera moves, 0-0.4 of the frame "
               "width, default 0.06",
      zoom="number?: punch in while following, 1-3 (default: keep the clip's zoom)",
      fill="bool?: switch 'fit' clips to 'fill' so they can be followed, default true")
def auto_reframe(self: Editor, target: str = "all", person: str = "largest", smooth: float = 1.2,
                 max_speed: float = 0.5, deadzone: float = 0.06, zoom: float | None = None, fill: bool = True) -> str:
    who = str(person or "largest").strip().lower()
    who = {"centre": "center", "middle": "center", "everyone": "all", "both": "all", "biggest": "largest",
           "main": "largest", "speaker": "largest"}.get(who, who)
    if who not in WHO and not (who[:1] == "p" and who[1:].isdigit()):
        raise EditError(f"person is an id from find_subjects (p1, p2...) or one of {', '.join(WHO)}")
    smooth = min(5.0, max(0.0, float(smooth)))
    max_speed = min(10.0, max(0.0, float(max_speed)))
    deadzone = min(0.4, max(0.0, float(deadzone)))
    with self.lock:
        clips = self._targets(target, ("video",))               # noqa: SLF001
        left_fit = [c for c in clips if c.get("fit", "fill") != "fill" and not fill]
        clips = [c for c in clips if c.get("fit", "fill") == "fill" or fill]
        if not clips:
            raise EditError("These clips are framed 'fit' (the whole picture is shown, so there is nothing to pan). "
                            "Call auto_reframe with fill=true to crop them to fill the frame and follow the subject.")
        jobs = _footage(self, clips)
    tracks = _look(self, jobs)          # the slow part, outside the editor lock so the preview stays responsive
    done = moving = switched = 0
    notes = []
    with self.action("Auto-reframe"):
        for cid, *_ in jobs:
            _tr, c = M.find_clip(self.seq, cid)
            track = tracks.get(cid)
            if c is None or track is None:
                continue
            if "reframe" not in c:                              # what to go back to
                c["reframe"] = {"was": {"fit": c.get("fit", "fill"), "x": c.get("x", 0.5), "y": c.get("y", 0.5),
                                        "scale": c.get("scale", 1.0),
                                        "kf": {p: [dict(k) for k in v] for p, v in (c.get("kf") or {}).items()
                                               if p in ("x", "y", "scale")}}}
            c["reframe"]["who"] = who
            if c.get("fit", "fill") != "fill":
                c["fit"] = "fill"
                switched += 1
            if zoom is not None:
                M.clear_kf(c, "scale")
                c["scale"] = round(min(3.0, max(1.0, float(zoom))), 3)
            sk = (c.get("kf") or {}).get("scale")
            scale = min(k["v"] for k in sk) if sk else float(c.get("scale") or 1)
            fr = _fill_frame(self, c, scale)
            kx, ky, missing, anyone = _keys_for(c, track, fr, who, smooth, max_speed, deadzone)
            if kx:
                _apply_keys(c, "x", kx)
            if ky:
                _apply_keys(c, "y", ky)
            done += 1
            moving += 1 if any(a["ease"] != "hold" and abs(a["v"] - b["v"]) > 1e-4 for p in ("x", "y")
                               for a, b in zip((c.get("kf") or {}).get(p) or [], ((c.get("kf") or {}).get(p) or [])[1:])) else 0
            if who == "all" and fr["kx"] > 1.02:
                wide = _widest_group(track, float(c["in"]), float(M.source_out(c)))
                if wide > 1 / fr["kx"] + 0.02:
                    notes.append(f"everyone doesn't fit in {cid}: they span {wide:.0%} of the picture and the frame shows "
                                 f"{1 / fr['kx']:.0%} (follow one person, or use set_clip fit='fit' to show the whole picture)")
            if missing > 0.3 and anyone:
                notes.append(f'{who} isn\'t in view for {missing:.1f}s of {cid} (followed the main subject there)')
            elif not anyone and S.ready("face"):
                notes.append(f"nobody found in {cid} (followed the motion)")
    text = f"reframed {done} clip(s) using {S.how()}"
    if who != "largest":
        text += f", following {'everyone' if who == 'all' else who}"
    text += f"; the camera pans in {moving} and holds still (apart from cutting with the footage) in {done - moving}"
    if switched:
        text += f"; switched {switched} from fit to fill"
    if left_fit:
        text += f"; left {len(left_fit)} 'fit' clip(s) alone"
    if notes:
        text += "; " + "; ".join(notes[:4])
    return text


@tool("Undo auto_reframe on a clip or every main clip: the framing (fit or fill, position, zoom) goes back to what "
      "it was before. On a clip that was never auto-reframed it removes the position keyframes and centres it.",
      target="string?: a clip id or 'all'")
def clear_reframe(self: Editor, target: str = "all") -> str:
    back = centred = 0
    with self.action("Clear reframe"):
        for c in self._targets(target, ("video", "image")):     # noqa: SLF001
            rec = c.pop("reframe", None)
            if rec and rec.get("was"):
                was = rec["was"]
                c["fit"], c["x"], c["y"], c["scale"] = was["fit"], was["x"], was["y"], was["scale"]
                for p in ("x", "y", "scale"):
                    M.clear_kf(c, p)
                    if (was.get("kf") or {}).get(p):
                        c.setdefault("kf", {})[p] = [dict(k) for k in was["kf"][p]]
                back += 1
            elif (c.get("kf") or {}).get("x") or (c.get("kf") or {}).get("y") or c.get("x", 0.5) != 0.5:
                M.clear_kf(c, "x")
                M.clear_kf(c, "y")
                c["x"], c["y"] = 0.5, 0.5
                centred += 1
    if not back and not centred:
        return "nothing to clear: no clip here was reframed"
    return " and ".join(x for x in (f"put {back} clip(s) back as they were before auto-reframe" if back else "",
                                    f"centred {centred} clip(s)" if centred else "") if x)


@tool("Remove keyframes from a clip or every main clip. Give one property (x, y, scale, rotation, opacity, volume) "
      "or leave it out for all of them. Each property stays at the value it had at the start of the clip.",
      target="string?: a clip id or 'all'", prop="string?: x | y | scale | rotation | opacity | volume")
def clear_keyframes(self: Editor, target: str = "all", prop: str | None = None) -> str:
    if prop and prop not in M.KF_PROPS:
        raise EditError(f"Keyframes work on {M.KF_PROPS}")
    n = 0
    with self.action("Clear keyframes"):
        for c in self._targets(target, ("video", "image", "text", "audio")):   # noqa: SLF001
            for p in ([prop] if prop else list((c.get("kf") or {}))):
                kfs = (c.get("kf") or {}).get(p)
                if kfs:
                    c[p] = kfs[0]["v"]
                    M.clear_kf(c, p)
                    n += len(kfs)
    return f"removed {n} keyframe(s)" if n else "there were no keyframes to remove"


@tool("Split a clip wherever the picture cuts to a different shot (for footage that was already edited).",
      clip_id="string")
def split_scenes(self: Editor, clip_id: str) -> str:
    c = self.clip(clip_id)
    if c["type"] != "video":
        raise EditError("split_scenes works on video clips")
    m = self.media(c["media"])
    cuts = [t for t in probe.scene_cuts(m["path"], halves=False) if c["in"] + 0.2 < t < M.source_out(c) - 0.2]
    with self.action("Split at scene changes"):
        cur = c
        for t in cuts:
            right = self.split_clip(cur["id"], M.timeline_time(cur, t))
            if right is not None:
                cur = right
    return f"split at {len(cuts)} scene change(s)"


@tool("Put markers on the beats of the music track, so cuts and effects can land on them.")
def mark_beats(self: Editor) -> str:
    music = next((c for _t, c in M.iter_clips(self.seq, ("audio",)) if c.get("role") == "music"), None)
    if music is None:
        raise EditError("There's no music on the timeline")
    m = self.media(music["media"])
    onsets = probe.onset_times(m["path"], music["in"], music["dur"] * float(music.get("speed") or 1))
    with self.action("Mark beats"):
        self.seq["markers"] = [k for k in self.seq["markers"] if k.get("label") != "beat"]
        for t in onsets:
            self.seq["markers"].append({"t": round(M.timeline_time(music, t), 3), "label": "beat"})
        self.seq["markers"].sort(key=lambda k: k["t"])
    return f"{len(onsets)} beat marker(s)"


Editor.find_subjects = find_subjects
Editor.auto_reframe = auto_reframe
Editor.clear_reframe = clear_reframe
Editor.clear_keyframes = clear_keyframes
Editor.split_scenes = split_scenes
Editor.mark_beats = mark_beats
