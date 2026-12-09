"""Who is in the picture, and where, through a video.

Faces (OpenCV's YuNet) and bodies (NanoDet) are found every quarter second, joined into people who keep one id
(p1, p2...) for the whole file, and the camera cuts between them are timed to the frame. Both detectors are small
optional downloads (Settings); with neither, only the rough "where the motion is" column is known.

The analysis of each media file is kept in the project folder, so a second look at the same footage is instant.
Positions are fractions of the source frame (0-1 from the left / top). People are told apart by where they are,
not by recognising their face: after a camera cut, whoever sits in the same spot gets the same id."""
from __future__ import annotations

import json
import math
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..config import DATA

STEP = 0.25                 # seconds between looks
VERSION = 2
_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "face": {"file": "face_detection_yunet_2023mar.onnx", "min": 100_000, "name": "face tracker",
             "url": _ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx"},
    "body": {"file": "object_detection_nanodet_2022nov.onnx", "min": 1_000_000, "name": "body tracker",
             "url": _ZOO + "object_detection_nanodet/object_detection_nanodet_2022nov.onnx"},
}
FACE, BODY, BOTH = 0, 1, 2
KINDS = {FACE: "face", BODY: "body", BOTH: "face and body"}
# one subject in one look: [x, y, w, x0, y0, x1, y1, kind, score, person]
X, Y, W_, X0, Y0, X1, Y1, KIND, SCORE, PID = range(10)


def model_path(kind: str) -> Path:
    return DATA / "models" / MODELS[kind]["file"]


def ready(kind: str) -> bool:
    p = model_path(kind)
    return p.exists() and p.stat().st_size > MODELS[kind]["min"]


def download(kind: str) -> Path:
    """Fetch one of the detectors from OpenCV's model zoo."""
    import httpx

    spec = MODELS[kind]
    r = httpx.get(spec["url"], timeout=120, follow_redirects=True)
    if r.status_code != 200 or len(r.content) < spec["min"]:
        raise RuntimeError(f"Couldn't download the {spec['name']} (HTTP {r.status_code})")
    p = model_path(kind)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(r.content)
    return p


def how() -> str:
    """What the tracking is working with, in words."""
    f, b = ready("face"), ready("body")
    if f and b:
        return "face and body tracking"
    if f:
        return "face tracking"
    if b:
        return "body tracking (install the face tracker in Settings for faces)"
    return "motion and detail (install the face tracker in Settings to follow people)"


# ---------------------------------------------------------------- detectors
class _Detectors:
    def __init__(self) -> None:
        self.has_face, self.has_body = ready("face"), ready("body")
        self._face = None
        self._face_size = (0, 0)
        self._body = None
        self._body_in = ""
        self._body_size = 416

    def faces(self, frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """[(centre x, centre y, w, h, score)] as fractions of the frame."""
        if not self.has_face:
            return []
        h, w = frame.shape[:2]
        sw = min(640, w)
        sh = max(2, int(round(sw * h / max(1, w))))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if sw != w else frame
        if self._face is None or self._face_size != (sw, sh):
            self._face = cv2.FaceDetectorYN.create(str(model_path("face")), "", (sw, sh), 0.7, 0.3, 50)
            self._face_size = (sw, sh)
        _n, found = self._face.detect(small)
        out = []
        for f in (found if found is not None else []):
            fw, fh = float(f[2]) / sw, float(f[3]) / sh
            if fw < 0.012 or fw > 0.9:
                continue
            out.append(((float(f[0]) + float(f[2]) / 2) / sw, (float(f[1]) + float(f[3]) / 2) / sh, fw, fh, float(f[-1])))
        return out

    def bodies(self, frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """[(x0, y0, x1, y1, score)] of the people in the frame, as fractions of it."""
        if not self.has_body:
            return []
        if self._body is None:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
            so.log_severity_level = 3
            self._body = ort.InferenceSession(str(model_path("body")), so, providers=["CPUExecutionProvider"])
            inp = self._body.get_inputs()[0]
            self._body_in = inp.name
            if isinstance(inp.shape[-1], int) and inp.shape[-1] > 0:
                self._body_size = int(inp.shape[-1])
        size = self._body_size
        h, w = frame.shape[:2]
        k = min(size / w, size / h)
        nw, nh = max(1, int(round(w * k))), max(1, int(round(h * k)))
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        canvas[:nh, :nw] = (img - (103.53, 116.28, 123.675)) / (57.375, 57.12, 58.395)
        outs = self._body.run(None, {self._body_in: canvas.transpose(2, 0, 1)[None]})
        boxes, scores = _nanodet_people(outs, size)
        if not len(boxes):
            return []
        rects = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
        keep = cv2.dnn.NMSBoxes(rects, [float(s) for s in scores], 0.4, 0.5)
        out = []
        for i in np.array(keep).reshape(-1):
            x0, y0, x1, y1 = (float(v) for v in boxes[int(i)])
            x0, x1 = max(0.0, x0 / nw), min(1.0, x1 / nw)
            y0, y1 = max(0.0, y0 / nh), min(1.0, y1 / nh)
            if x1 - x0 > 0.02 and y1 - y0 > 0.05:
                out.append((x0, y0, x1, y1, float(scores[int(i)])))
        return out


def _nanodet_people(outs: list[np.ndarray], size: int, reg_max: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Boxes (pixels of the model's input) and scores of the 'person' class from NanoDet's raw output."""
    arrs = [np.asarray(o, dtype=np.float32) for o in outs]
    arrs = [a.reshape(-1, a.shape[-1]) for a in arrs]
    reg_dim = 4 * (reg_max + 1)
    if len(arrs) == 1:                                   # one tensor: class scores then box distributions
        a = arrs[0]
        levels = [(a[:, :a.shape[1] - reg_dim], a[:, a.shape[1] - reg_dim:])]
    else:
        cls = sorted((a for a in arrs if a.shape[1] != reg_dim), key=lambda a: -a.shape[0])
        reg = sorted((a for a in arrs if a.shape[1] == reg_dim), key=lambda a: -a.shape[0])
        levels = list(zip(cls, reg))
    strides = (8, 16, 32, 64)

    def grid(side: int, stride: int) -> np.ndarray:
        ys, xs = np.mgrid[0:side, 0:side]
        return np.stack([xs.ravel() * stride + 0.5 * (stride - 1), ys.ravel() * stride + 0.5 * (stride - 1),
                         np.full(side * side, stride)], axis=1).astype(np.float32)

    pts: list[np.ndarray] = []
    if len(levels) == 1:                                  # every stride's grid in one list, finest first
        for rounding in (math.ceil, math.floor):
            sides = [int(rounding(size / st)) for st in strides]
            if sum(sd * sd for sd in sides) == levels[0][0].shape[0]:
                pts = [grid(sd, st) for sd, st in zip(sides, strides)]
                break
    else:
        for cls, _reg in levels:
            side = int(round(math.sqrt(cls.shape[0])))
            if side * side == cls.shape[0]:
                pts.append(grid(side, min(strides, key=lambda st: abs(size / st - side))))
    if not pts:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    cls_all, reg_all = [c for c, _r in levels], [r for _c, r in levels]
    P = np.concatenate(pts)
    cls, reg = np.concatenate(cls_all), np.concatenate(reg_all)
    if len(P) != len(cls):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    score = cls[:, 0]
    if score.min() < 0 or score.max() > 1:
        score = 1 / (1 + np.exp(-score))
    keep = score > 0.4
    if not keep.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    P, reg, score = P[keep], reg[keep], score[keep]
    e = np.exp(reg.reshape(-1, 4, reg_max + 1) - reg.reshape(-1, 4, reg_max + 1).max(axis=2, keepdims=True))
    d = (e / e.sum(axis=2, keepdims=True) * np.arange(reg_max + 1, dtype=np.float32)).sum(axis=2) * P[:, 2:3]
    boxes = np.stack([P[:, 0] - d[:, 0], P[:, 1] - d[:, 1], P[:, 0] + d[:, 2], P[:, 1] + d[:, 3]], axis=1)
    return boxes, score


def _subjects(faces: list, bodies: list, w: int, h: int) -> list[list[float]]:
    """Pair each face with the body it sits on. A face alone gets an estimated body; a body alone an estimated head."""
    subs: list[list[float]] = []
    used: set[int] = set()
    for cx, cy, fw, fh, sc in sorted(faces, key=lambda f: -f[2]):
        best = None
        for j, (x0, y0, x1, y1, _bs) in enumerate(bodies):
            if j in used or not (x0 <= cx <= x1 and y0 - 0.05 <= cy <= y0 + 0.5 * (y1 - y0) and fw <= (x1 - x0) * 1.15):
                continue
            if best is None or (x1 - x0) * (y1 - y0) < (bodies[best][2] - bodies[best][0]) * (bodies[best][3] - bodies[best][1]):
                best = j
        if best is not None:
            used.add(best)
            x0, y0, x1, y1, _bs = bodies[best]
            kind = BOTH
        else:
            x0, x1 = max(0.0, cx - 1.7 * fw), min(1.0, cx + 1.7 * fw)
            y0, y1 = max(0.0, cy - 0.8 * fh), min(1.0, cy + 6.5 * fh)
            kind = FACE
        subs.append([cx, cy, fw, x0, y0, x1, y1, kind, sc, 0])
    for j, (x0, y0, x1, y1, sc) in sorted(enumerate(bodies), key=lambda b: -b[1][4]):
        if j in used or sc < 0.5:
            continue
        # the detector often boxes one person twice (all of them, and just the top or the legs): keep one
        mine = False
        for cx, cy, fw, fh, _sc in faces:
            inside = x0 <= cx <= x1 and y0 - 0.05 <= cy <= y0 + 0.6 * (y1 - y0)
            below = abs((x0 + x1) / 2 - cx) < 2.2 * fw and cy - fh <= y0 <= cy + 5 * fh
            mine = mine or inside or below
        for o in subs:
            iw = min(x1, o[X1]) - max(x0, o[X0])
            ih = min(y1, o[Y1]) - max(y0, o[Y0])
            small = min((x1 - x0) * (y1 - y0), (o[X1] - o[X0]) * (o[Y1] - o[Y0]))
            mine = mine or (iw > 0 and ih > 0 and iw * ih > 0.55 * small)
        if mine:
            continue
        head = min(0.16 * (y1 - y0) * h, 0.5 * (x1 - x0) * w)          # head width in pixels
        subs.append([(x0 + x1) / 2, min(1.0, y0 + 0.65 * head / h), head / w, x0, y0, x1, y1, BODY, sc, 0])
    return [[round(v, 4) for v in s[:9]] + [0] for s in subs]


def _motion_x(gray: np.ndarray, prev: np.ndarray | None) -> float:
    """The column where the motion and detail are (for footage with nobody to find)."""
    energy = np.abs(cv2.Laplacian(gray, cv2.CV_32F)).sum(axis=0)
    if prev is not None and prev.shape == gray.shape:
        energy = energy + cv2.absdiff(gray, prev).astype(np.float32).sum(axis=0) * 3
    cols = np.arange(len(energy), dtype=np.float32)
    energy = energy * np.exp(-((cols / len(energy) - 0.5) ** 2) / 0.18)        # prefer the middle a little
    return float(min(1.0, max(0.0, (energy * cols).sum() / max(1e-6, energy.sum()) / len(energy))))


def _is_cut(diffs: list[float]) -> int:
    """Index of the frame-to-frame change that is a hard cut, or -1. A cut is one spike; movement is many."""
    if not diffs:
        return -1
    i = int(np.argmax(diffs))
    rest = sorted(diffs[:i] + diffs[i + 1:])
    second = rest[-1] if rest else 0.0
    return i if diffs[i] > 20 and diffs[i] > 3 * max(second, 2.0) else -1


# ---------------------------------------------------------------- the analysis of one file
class Track:
    """Everything found in one media file so far. looks[k] is the look at k * STEP seconds:
    {"p": [subject, ...], "m": motion column or None, "c": time of a camera cut since the look before
    (0 = none, None = that stretch wasn't watched)}."""

    def __init__(self, file: Path):
        self.file = Path(file)
        self.lock = threading.RLock()
        self.looks: dict[int, dict[str, Any]] = {}
        self.models = ""
        self.size = (0, 0)
        self.next_id = 1
        self.dirty = False
        self._load()

    def _load(self) -> None:
        try:
            d = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if d.get("v") != VERSION or d.get("step") != STEP:
            return
        self.models, self.size, self.next_id = d.get("models", ""), tuple(d.get("size") or (0, 0)), int(d.get("next", 1))
        self.looks = {int(k): {"m": v[0], "c": v[1], "p": v[2]} for k, v in (d.get("looks") or {}).items()}

    def save(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            d = {"v": VERSION, "step": STEP, "models": self.models, "size": list(self.size), "next": self.next_id,
                 "looks": {str(k): [v["m"], v["c"], v["p"]] for k, v in sorted(self.looks.items())}}
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
            try:
                tmp.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
                os.replace(tmp, self.file)
                self.dirty = False
            except OSError:
                tmp.unlink(missing_ok=True)

    # ---- reading it back
    def keys(self, a: float, b: float) -> list[int]:
        """The looks that fall inside source seconds a-b (the nearest one for a clip shorter than a step)."""
        lo, hi = math.ceil(a / STEP - 1e-6), math.floor(b / STEP + 1e-6)
        if hi < lo:
            lo = hi = int(round((a + b) / 2 / STEP))
        return list(range(max(0, lo), max(0, hi) + 1))

    def cuts(self, a: float, b: float) -> list[float]:
        """Camera cuts strictly inside a-b: the source time of the first frame of each new shot."""
        with self.lock:
            lo, hi = math.floor(a / STEP), math.ceil(b / STEP)
            out = [self.looks[k]["c"] for k in range(lo, hi + 1) if k in self.looks and self.looks[k].get("c")]
        return sorted(t for t in out if a + 0.03 < t < b - 0.03)

    def people(self, a: float, b: float) -> list[dict[str, Any]]:
        """The people seen between a and b, most prominent first (big, in view for long, face showing):
        {id, kind, share, w, samples: [(t, subject)]}."""
        with self.lock:
            keys = [k for k in self.keys(a, b) if k in self.looks]
            by: dict[int, list[tuple[float, list[float]]]] = {}
            for k in keys:
                for s in self.looks[k]["p"]:
                    if s[PID]:
                        by.setdefault(int(s[PID]), []).append((k * STEP, s))
        out = []
        for pid, samples in by.items():
            n, share = len(samples), len(samples) / max(1, len(keys))
            if len(keys) > 3 and (n < 2 or (share < 0.08 and n < 4)):
                continue                                              # a blip: a face on a poster, a false alarm
            kinds = {int(s[KIND]) for _t, s in samples}
            kind = BOTH if BOTH in kinds or kinds == {FACE, BODY} else kinds.pop()
            out.append({"id": f"p{pid}", "kind": KINDS[kind], "share": share, "samples": samples,
                        "w": float(np.median([s[W_] for _t, s in samples])),
                        "weight": float(sum(s[W_] * (0.35 if s[KIND] == BODY else 1.0) for _t, s in samples))})
        return sorted(out, key=lambda p: -p["weight"])

    def motion(self, a: float, b: float) -> list[tuple[float, float]]:
        with self.lock:
            return [(k * STEP, self.looks[k]["m"]) for k in self.keys(a, b)
                    if k in self.looks and self.looks[k].get("m") is not None]


_TRACKS: dict[str, Track] = {}
_TRACKS_LOCK = threading.Lock()


def track_for(file: Path) -> Track:
    with _TRACKS_LOCK:
        key = str(Path(file))
        if key not in _TRACKS:
            if len(_TRACKS) > 24:
                _TRACKS.pop(next(iter(_TRACKS)))
            _TRACKS[key] = Track(Path(file))
        return _TRACKS[key]


def analyse(path: str, file: Path, a: float, b: float, check: Callable[[], None] = lambda: None) -> Track:
    """Make sure source seconds a-b of the video have been looked at, and return its track."""
    tr = track_for(file)
    models = ("f" if ready("face") else "") + ("b" if ready("body") else "")
    with tr.lock:
        if tr.models != models:                              # a detector was installed since: look again
            tr.looks, tr.models, tr.next_id, tr.dirty = {}, models, 1, True
        todo = [k for k in tr.keys(a, b) if k not in tr.looks]
    if not todo:
        return tr
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return tr
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        det = _Detectors()
        pos = -10 ** 9            # the frame cap.read() gives next
        since = 0                 # reading has been unbroken since this frame
        prev_thumb = None
        diffs: list[tuple[float, int]] = []
        prev_gray, prev_key = None, None
        new: dict[int, dict[str, Any]] = {}
        for k in todo:
            check()
            target = int(round(k * STEP * fps))
            before = int(round((k - 1) * STEP * fps))
            if not (pos <= target <= pos + fps * 1.5):
                known = k - 1 in tr.looks or k - 1 in new
                start = max(0, before if known and k > 0 else target)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                pos = since = start
                prev_thumb, diffs = None, []
            frame = None
            while pos <= target:
                ok, fr = cap.read()
                if not ok:
                    break
                thumb = cv2.cvtColor(cv2.resize(fr, (32, 18), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev_thumb is not None:
                    diffs.append((float(np.abs(thumb - prev_thumb).mean()), pos))
                prev_thumb = thumb
                if pos == target:
                    frame = fr
                pos += 1
            if frame is None:                                  # past the end of the file
                new[k] = {"p": [], "m": None, "c": None}
                continue
            cut: float | None = None
            if since <= before and k > 0:
                span = [d for d in diffs if before < d[1] <= target]
                i = _is_cut([d for d, _n in span])
                cut = round(span[i][1] / fps, 4) if i >= 0 else 0
            diffs = [d for d in diffs if d[1] > target]
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(cv2.resize(frame, (160, max(2, int(160 * h / max(1, w))))), cv2.COLOR_BGR2GRAY)
            m = _motion_x(gray, prev_gray if prev_key == k - 1 and not cut else None)
            prev_gray, prev_key = gray, k
            new[k] = {"p": _subjects(det.faces(frame), det.bodies(frame), w, h), "m": round(m, 4), "c": cut}
            tr.size = (w, h)
    finally:
        cap.release()
    with tr.lock:
        tr.looks.update(new)
        tr.dirty = True
        _name_people(tr)
    tr.save()
    return tr


# ---------------------------------------------------------------- telling people apart
def _dist(a: list[float], b: list[float], ar: float) -> float:
    """Distance between two subjects' heads, in frame widths."""
    return math.hypot(a[X] - b[X], (a[Y] - b[Y]) / ar)


def _name_people(tr: Track) -> None:
    """Join the subjects of every look into people. Ids already given are kept, so p2 stays p2 as more of the
    file gets looked at."""
    ar = (tr.size[0] / tr.size[1]) if tr.size[1] else 16 / 9
    ks = sorted(tr.looks)
    # 1. short runs: the same subject from one look to the next, within one camera shot
    runs: list[list[tuple[int, list[float]]]] = []
    active: list[list[tuple[int, list[float]]]] = []
    last_k = None
    for k in ks:
        look = tr.looks[k]
        if look.get("c") or (last_k is not None and k - last_k > 4):
            runs += active
            active = []
        last_k = k
        active, old = [r for r in active if k - r[-1][0] <= 4], [r for r in active if k - r[-1][0] > 4]
        runs += old
        pairs = []
        for ri, r in enumerate(active):
            lk, ls = r[-1]
            for si, s in enumerate(look["p"]):
                mixed = s[KIND] == BODY or ls[KIND] == BODY
                ratio = s[W_] / max(1e-6, ls[W_])
                lim = max(0.05, 1.5 * max(s[W_], ls[W_])) * (1 + 0.5 * (k - lk - 1)) * (1.5 if mixed else 1.0)
                d = _dist(s, ls, ar)
                if d < lim and (0.33 if mixed else 0.5) < ratio < (3.0 if mixed else 2.0):
                    pairs.append((d, ri, si))
        taken_r, taken_s = set(), set()
        for d, ri, si in sorted(pairs):
            if ri not in taken_r and si not in taken_s:
                taken_r.add(ri)
                taken_s.add(si)
                active[ri].append((k, look["p"][si]))
        for si, s in enumerate(look["p"]):
            if si not in taken_s:
                active.append([(k, s)])
    runs += active
    runs.sort(key=lambda r: r[0][0])
    # 2. runs that already carry an id keep it
    people: dict[int, list[list[tuple[int, list[float]]]]] = {}
    spans: dict[int, set[int]] = {}
    loose = []
    for r in runs:
        votes: dict[int, int] = {}
        for _k, s in r:
            if s[PID]:
                votes[int(s[PID])] = votes.get(int(s[PID]), 0) + 1
        pid = max(votes, key=lambda p: votes[p]) if votes else 0
        mine = {k for k, _s in r}
        if pid and not (spans.get(pid, set()) & mine):
            people.setdefault(pid, []).append(r)
            spans.setdefault(pid, set()).update(mine)
        else:
            loose.append(r)
    # 3. the rest join whoever was last seen in the same place, or become someone new
    cut_keys = sorted(k for k in ks if tr.looks[k].get("c"))

    def cut_between(k0: int, k1: int) -> bool:
        return any(k0 < c <= k1 for c in cut_keys)

    fresh: dict[int, float] = {}
    temp = -1
    for r in loose:
        mine = {k for k, _s in r}
        k_first, k_last = r[0][0], r[-1][0]
        best, best_d = None, 1e9
        for pid, rs in people.items():
            if spans[pid] & mine:
                continue
            near = None                                     # their look closest in time to this run
            for other in rs:
                for k, s in (other[-1], other[0]):
                    gap = k_first - k if k < k_first else k - k_last
                    if near is None or gap < near[0]:
                        near = (gap, k, s)
            if near is None:
                continue
            gap, k, s = near
            mine_s = r[0][1] if k < k_first else r[-1][1]
            same_shot = gap <= 8 and not cut_between(min(k, k_first), max(k, k_first))
            lim = max(0.12, 2.5 * max(s[W_], mine_s[W_])) if same_shot else 0.09
            ratio = mine_s[W_] / max(1e-6, s[W_])
            mixed = s[KIND] == BODY or mine_s[KIND] == BODY
            d = _dist(mine_s, s, ar)
            if d < lim and (0.4 if mixed else 0.6) < ratio < (2.5 if mixed else 1.7) and d < best_d:
                best, best_d = pid, d
        if best is None:
            best = temp
            temp -= 1
        people.setdefault(best, []).append(r)
        spans.setdefault(best, set()).update(mine)
        if best < 0:
            fresh[best] = fresh.get(best, 0.0) + sum(s[W_] for _k, s in r)
    # 4. new people are numbered most prominent first
    rename = {}
    for old in sorted(fresh, key=lambda p: -fresh[p]):
        rename[old] = tr.next_id
        tr.next_id += 1
    for pid, rs in people.items():
        for r in rs:
            for _k, s in r:
                s[PID] = rename.get(pid, pid)
