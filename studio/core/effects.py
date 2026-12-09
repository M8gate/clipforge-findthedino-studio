"""Pixel work: colour grading, looks, 3D LUTs and per-clip effects (numpy + OpenCV), plus the effect catalogs
the UI and the agents both read."""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import DATA

LUT_DIR = DATA / "luts"

# Grade sliders run -100..100.
GRADE_KEYS = ("exposure", "contrast", "saturation", "vibrance", "temperature", "tint", "gamma", "shadows",
              "highlights", "fade", "split")

LOOKS: dict[str, dict[str, Any]] = {
    "none": {"desc": "no grade", "grade": {}},
    "punchy": {"desc": "vivid and contrasty: gaming, comedy, hype", "grade": {"contrast": 18, "saturation": 22, "vibrance": 15}},
    "cinematic": {"desc": "teal shadows, warm highlights, soft blacks: storytelling", "grade": {"contrast": 14, "saturation": -6, "split": 45, "fade": 10, "highlights": -10}},
    "warm_glow": {"desc": "golden and inviting: lifestyle, vlogs", "grade": {"temperature": 26, "exposure": 5, "saturation": 8, "fade": 6}},
    "cool_steel": {"desc": "cold and crisp: tech, finance, serious talk", "grade": {"temperature": -24, "contrast": 12, "saturation": -12}},
    "vintage": {"desc": "faded film: nostalgia, throwbacks", "grade": {"fade": 30, "saturation": -20, "temperature": 15, "contrast": -8}},
    "bw_drama": {"desc": "high-contrast black and white: dramatic beats", "grade": {"saturation": -100, "contrast": 30}},
    "neon_night": {"desc": "saturated with a magenta lean: nightlife, music", "grade": {"saturation": 35, "contrast": 20, "tint": 12, "temperature": -10}},
    "moody": {"desc": "dark, desaturated, heavy contrast: true crime, tension", "grade": {"exposure": -10, "contrast": 22, "saturation": -15, "shadows": -15, "split": 25}},
    "clean_bright": {"desc": "bright and open: podcasts, explainers", "grade": {"exposure": 10, "contrast": 8, "saturation": 10, "shadows": 15}},
}

CLIP_EFFECTS: dict[str, dict[str, Any]] = {
    "blur": {"desc": "soften the picture", "params": {"amount": 30}},
    "sharpen": {"desc": "crisper detail (good on soft sources)", "params": {"amount": 40}},
    "vignette": {"desc": "darker corners, pulls the eye to the centre", "params": {"amount": 45}},
    "grain": {"desc": "film grain", "params": {"amount": 25}},
    "glow": {"desc": "soft bloom on bright areas", "params": {"amount": 35}},
    "pixelate": {"desc": "mosaic (censor a face or a name)", "params": {"amount": 30}},
    "rgb_split": {"desc": "red/blue channel offset", "params": {"amount": 20}},
    "mirror": {"desc": "mirror the left half onto the right", "params": {}},
    "invert": {"desc": "negative colours", "params": {}},
    "posterize": {"desc": "flat comic-book colour bands", "params": {"amount": 50}},
    "chroma_key": {"desc": "remove a green (or any colour) screen", "params": {"color": "#00FF00", "amount": 40}},
}

# Timeline effects: clips on an Effects track that act on the whole picture beneath the text.
FX_EFFECTS: dict[str, dict[str, Any]] = {
    "punch": {"desc": "quick zoom punch-in on a big beat (a punchline, a reveal, a reaction)", "params": {"amount": 1.18}, "dur": 1.2},
    "slow_zoom": {"desc": "slow push-in across the clip, builds tension while someone talks", "params": {"amount": 1.12}, "dur": 4.0},
    "shake": {"desc": "camera shake: an impact, a scream, chaos", "params": {"amount": 50}, "dur": 0.5},
    "flash": {"desc": "white flash: a cut, a camera moment, a hard hit", "params": {"color": "#FFFFFF"}, "dur": 0.3},
    "glitch": {"desc": "digital glitch burst: tech, gaming, something breaking", "params": {"amount": 50}, "dur": 0.4},
    "whip": {"desc": "sideways motion blur, like a whip pan between two thoughts", "params": {"amount": 60}, "dur": 0.3},
    "bw": {"desc": "drain to black and white: a flashback, a serious beat", "params": {}, "dur": 2.0},
    "dim": {"desc": "darken the picture so on-screen text stands out", "params": {"amount": 45}, "dur": 2.0},
    "vignette": {"desc": "dark corners over a stretch", "params": {"amount": 50}, "dur": 3.0},
    "letterbox": {"desc": "cinematic black bars", "params": {"amount": 12}, "dur": 3.0},
    "look": {"desc": "apply a colour look to everything beneath for a stretch", "params": {"look": "cinematic"}, "dur": 3.0},
    "progress_bar": {"desc": "a thin bar that fills as the Short plays (keeps people watching)", "params": {"color": "#FFE600", "height": 10, "pos": "top"}, "dur": 0.0},
    "zoom_blur": {"desc": "radial blur rushing at the centre: a hyper moment, a hard cut into something big", "params": {"amount": 60}, "dur": 0.35},
    "shockwave": {"desc": "a ring of distortion bursting outward: an explosion, a bass drop, a huge reveal", "params": {"amount": 60}, "dur": 0.6},
    "chromatic": {"desc": "red/blue colour fringing that pulses: a hit, a glitchy beat, heavy bass", "params": {"amount": 55}, "dur": 0.4},
    "negative": {"desc": "inverted colours for an instant: an impact frame on the hardest hit", "params": {}, "dur": 0.1},
    "freeze": {"desc": "freeze the picture while the sound carries on: a 'caught' moment, a record scratch", "params": {}, "dur": 1.2},
    "pull_out": {"desc": "starts pushed in and pulls back to normal: reveal the wider scene", "params": {"amount": 1.3}, "dur": 1.0},
    "speed_lines": {"desc": "anime-style lines rushing to the centre: shock, speed, sudden focus", "params": {"amount": 60}, "dur": 0.8},
    "spotlight": {"desc": "darkens everything except one spot: point the viewer at a face or a detail", "params": {"amount": 70, "x": 0.5, "y": 0.4, "size": 0.32}, "dur": 2.0},
    "bloom": {"desc": "bright areas glow and bleed: dreamy, heavenly, a win", "params": {"amount": 55}, "dur": 2.0},
    "light_leak": {"desc": "warm light sweeping across the frame: a soft scene change, nostalgia", "params": {"color": "#FF9A3C", "amount": 70}, "dur": 1.2},
    "vhs": {"desc": "tape look with scanlines, colour bleed and noise: a flashback, a retro bit", "params": {"amount": 60}, "dur": 2.5},
    "duotone": {"desc": "two-colour poster wash: a stylised, graphic moment", "params": {"color": "#3B0A6B", "color2": "#FDE047", "amount": 100}, "dur": 2.0},
    "tint": {"desc": "wash the picture in one colour: red alarm, cold blue, sickly green", "params": {"color": "#FF0033", "amount": 40}, "dur": 1.0},
    "confetti": {"desc": "a confetti burst: a win, a celebration, a milestone", "params": {"amount": 60}, "dur": 2.2},
    "split_frame": {"desc": "studio split-screen frame borders, A/B badges and divider bar for comparison puzzles",
                    "params": {"color": "#22D3EE", "color2": "#FFE600", "label_a": "A", "label_b": "B",
                               "divider_text": "SPOT 3 DIFFERENCES", "top": [0.04, 0.14, 0.92, 0.34],
                               "bottom": [0.04, 0.54, 0.92, 0.34]}, "dur": 10.0},
    "countdown_badge": {"desc": "animated radial countdown clock that pulses red on the final 3 seconds",
                        "params": {"seconds": 7, "x": 0.87, "y": 0.51, "size": 0.11, "color": "#22D3EE",
                                   "warn_color": "#FF3B5C"}, "dur": 7.0},
    "callout_ring": {"desc": "animated glowing target circle with numbered badge to reveal a difference or detail",
                     "params": {"x": 0.5, "y": 0.5, "radius": 0.08, "color": "#FF3B5C", "label": "1",
                                "x2": -1.0, "y2": -1.0}, "dur": 2.0},
    "wanted_card": {"desc": "floating corner mascot card showing who to find in seek-and-find puzzles",
                    "params": {"image": "", "label": "FIND ME!", "x": 0.16, "y": 0.785, "w": 0.24,
                               "color": "#22D3EE"}, "dur": 8.0},
    "magnifying_glass": {"desc": "animated translucent magnifying glass with live 1.45x lens zoom that sweeps or locks onto a detail",
                         "params": {"x": 0.5, "y": 0.5, "size": 0.13, "color": "#22D3EE", "sweep": True},
                         "dur": 5.0},
}
POST_FX = ("zoom_blur", "shockwave", "chromatic", "negative", "bloom", "vhs", "duotone")
VISUAL_FX_FOR_AGENTS = ("punch", "slow_zoom", "pull_out", "shake", "flash", "zoom_blur", "shockwave", "chromatic", "negative",
                        "glitch", "whip", "freeze", "speed_lines", "spotlight", "bloom", "light_leak", "vhs", "duotone",
                        "tint", "bw", "dim", "letterbox", "confetti")

TRANSITIONS: dict[str, str] = {
    "cut": "hard cut (no transition)",
    "fade": "cross-dissolve",
    "dip_black": "fade through black: a change of scene or time",
    "dip_white": "flash through white: energetic scene change",
    "slide_left": "the new shot pushes in from the right",
    "slide_up": "the new shot pushes up from below",
    "zoom_in": "the new shot zooms out of the centre",
    "whip": "blurred whip-pan",
    "glitch": "glitchy swap",
    "blur": "defocus out of one shot and into the next: a soft, thoughtful change",
    "spin": "both shots rotate through the cut: playful, energetic",
}
BLEND_MODES = ("normal", "screen", "add", "multiply", "overlay", "lighten", "darken")


def hex_bgr(color: str, default: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    c = (color or "").lstrip("#")
    try:
        if len(c) >= 6:
            return int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)
    except ValueError:
        pass
    return default


# ---------------------------------------------------------------- grade
def grade_key(g: dict[str, Any] | None) -> tuple:
    return tuple(round(float((g or {}).get(k, 0) or 0), 1) for k in GRADE_KEYS)


@functools.lru_cache(maxsize=256)
def _curve(key: tuple) -> np.ndarray | None:
    """A 256x1x3 BGR lookup table for everything that works per channel."""
    v = dict(zip(GRADE_KEYS, key))
    if not any(abs(v[k]) > 0.05 for k in GRADE_KEYS if k not in ("saturation", "vibrance")):
        return None
    x = np.arange(256, dtype=np.float32) / 255.0
    y = x * (2.0 ** (v["exposure"] / 100.0 * 1.5))
    y = (y - 0.5) * (1.0 + v["contrast"] / 100.0) + 0.5
    y = np.clip(y, 0, 1)
    if abs(v["gamma"]) > 0.05:
        y = y ** (2.0 ** (-v["gamma"] / 100.0))
    y = y + v["shadows"] / 100.0 * 0.28 * (1 - y) ** 3
    y = y + v["highlights"] / 100.0 * 0.28 * y ** 3
    if abs(v["fade"]) > 0.05:
        f = v["fade"] / 100.0
        y = y * (1 - 0.18 * f) + 0.12 * f
    t, tint, sp = v["temperature"] / 100.0, v["tint"] / 100.0, v["split"] / 100.0
    lum = np.clip(y, 0, 1)
    r = y * (1 + 0.22 * t) + sp * 0.10 * (lum - 0.5) * 2 * lum
    g = y * (1 - 0.16 * tint) + sp * 0.03 * (0.5 - np.abs(lum - 0.5))
    b = y * (1 - 0.22 * t) + sp * 0.10 * (0.5 - lum) * 2 * (1 - lum)
    lut = np.stack([b, g, r], axis=-1)
    return (np.clip(lut, 0, 1) * 255.0 + 0.5).astype(np.uint8).reshape(256, 1, 3)


@functools.lru_cache(maxsize=64)
def _vibrance_curve(vib: int) -> np.ndarray:
    x = np.arange(256, dtype=np.float32)
    return np.clip(x * (1 + vib / 100.0 * (1 - x / 255.0) * 1.2), 0, 255).astype(np.uint8)


def apply_grade(frame: np.ndarray, g: dict[str, Any] | None, lut3d: str = "") -> np.ndarray:
    """frame: BGR uint8. Returns a graded frame (may be the same array if nothing to do)."""
    if g:
        key = grade_key(g)
        curve = _curve(key)
        if curve is not None:
            frame = cv2.LUT(frame, curve)
        sat = float(g.get("saturation", 0) or 0)
        if abs(sat) > 0.05:
            gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            frame = cv2.addWeighted(frame, 1 + sat / 100.0, gray, -sat / 100.0, 0)
        vib = float(g.get("vibrance", 0) or 0)
        if abs(vib) > 0.05:
            # boost the dull colours more than the already-vivid ones: a curve on HSV saturation
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hsv[..., 1] = cv2.LUT(hsv[..., 1], _vibrance_curve(round(vib)))
            frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if lut3d:
        table = load_cube(lut3d)
        if table is not None:
            idx = frame >> 2
            frame = table[idx[..., 0], idx[..., 1], idx[..., 2]]
    return frame


def look_grade(name: str) -> dict[str, Any]:
    return dict(LOOKS.get(name, LOOKS["none"])["grade"])


def merge_grade(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = max(-100.0, min(100.0, float(out.get(k, 0) or 0) + float(v or 0)))
    return out


def _resize_axis(a: np.ndarray, axis: int, n: int) -> np.ndarray:
    src = a.shape[axis]
    pos = np.linspace(0, src - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, src - 1)
    w = (pos - lo).reshape([-1 if i == axis else 1 for i in range(a.ndim)])
    return np.take(a, lo, axis=axis) * (1 - w) + np.take(a, hi, axis=axis) * w


@functools.lru_cache(maxsize=8)
def load_cube(name: str) -> np.ndarray | None:
    """A .cube 3D LUT as a 64x64x64x3 uint8 table indexed [b][g][r] -> BGR."""
    path = Path(name) if Path(name).is_absolute() else LUT_DIR / name
    try:
        size, rows = 0, []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.upper().startswith("LUT_3D_SIZE"):
                size = int(line.split()[-1])
            elif line[0].isdigit() or line[0] in "-.":
                parts = line.split()
                if len(parts) >= 3:
                    rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
        if not size or len(rows) < size ** 3:
            return None
        lut = np.array(rows[:size ** 3], dtype=np.float32).reshape(size, size, size, 3)  # [b][g][r] -> rgb
        for axis in range(3):
            lut = _resize_axis(lut, axis, 64)
        return (np.clip(lut[..., ::-1], 0, 1) * 255.0 + 0.5).astype(np.uint8)
    except (OSError, ValueError):
        return None


def list_luts() -> list[str]:
    return sorted(p.name for p in LUT_DIR.glob("*.cube"))


# ---------------------------------------------------------------- per-clip effects
@functools.lru_cache(maxsize=24)
def _vignette_mask_norm(amount: int) -> np.ndarray:
    """Canonical 128x128 smooth radial vignette mask (resized cleanly without per-dimension cache thrash)."""
    ys, xs = np.mgrid[0:128, 0:128].astype(np.float32)
    d = np.sqrt(((xs - 63.5) / 63.5) ** 2 + ((ys - 63.5) / 63.5) ** 2) / 1.4142
    m = 1.0 - np.clip((d - 0.35) / 0.65, 0, 1) ** 1.6 * (amount / 100.0)
    return (np.clip(m, 0.0, 1.0) * 256.0).astype(np.uint16)


def vignette(frame: np.ndarray, amount: float) -> np.ndarray:
    h, w = frame.shape[:2]
    if h < 1 or w < 1:
        return frame
    base = _vignette_mask_norm(max(0, min(100, int(round(amount)))))
    m = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return ((frame.astype(np.uint16) * m) >> 8).astype(np.uint8)


def rgb_split(frame: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or frame.shape[1] <= px:
        return frame
    out = frame.copy()
    out[:, px:, 2] = frame[:, :-px, 2]
    out[:, :-px, 0] = frame[:, px:, 0]
    return out


def glitch(frame: np.ndarray, amount: float, seed: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if h < 2 or w < 2:
        return frame
    rng = np.random.default_rng(seed)
    out = rgb_split(frame, max(1, int(w * 0.012 * amount / 50.0)))
    if h <= 4 or w < 4:
        return out
    max_shift = max(2, w // 10)
    for _ in range(int(3 + amount / 12)):
        y0 = int(rng.integers(0, max(1, h - 4)))
        hh = int(rng.integers(4, max(5, h // 12)))
        dx = int(rng.integers(-max_shift, max_shift + 1) * amount / 50.0)
        out[y0:y0 + hh] = np.roll(out[y0:y0 + hh], dx, axis=1)
    return out


_GRAIN_BASE = np.random.default_rng(7).integers(0, 256, (512, 512), dtype=np.uint8)


def _grain_frame(h: int, w: int, seed: int) -> np.ndarray:
    """Fast tiled grain buffer with zero cache thrashing across changing clip sizes."""
    oy = (seed * 97) % 512
    ox = (seed * 193) % 512
    tile = np.roll(_GRAIN_BASE, (oy, ox), axis=(0, 1))
    if h <= 512 and w <= 512:
        return tile[:h, :w]
    reps_y = (h + 511) // 512
    reps_x = (w + 511) // 512
    return np.tile(tile, (reps_y, reps_x))[:h, :w]


def apply_effects(frame: np.ndarray, effects: list[dict[str, Any]], seed: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    """Run a clip's effect stack. Returns (BGR frame, alpha mask or None)."""
    alpha = None
    for fx in effects or []:
        if fx.get("off"):
            continue
        kind, amt = fx.get("type"), float(fx.get("amount", 50) or 0)
        h, w = frame.shape[:2]
        if h < 1 or w < 1:
            break
        if kind == "blur" and amt > 0:
            k = max(1, int(min(w, h) * amt / 100.0 * 0.06)) | 1
            frame = cv2.GaussianBlur(frame, (k, k), 0)
        elif kind == "sharpen" and amt > 0:
            soft = cv2.GaussianBlur(frame, (0, 0), 2.0)
            frame = cv2.addWeighted(frame, 1 + amt / 60.0, soft, -amt / 60.0, 0)
        elif kind == "vignette":
            frame = vignette(frame, amt)
        elif kind == "grain" and amt > 0:
            noise = _grain_frame(h, w, seed)
            frame = cv2.addWeighted(frame, 1.0, cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR), amt / 100.0 * 0.45, -57 * amt / 100.0)
        elif kind == "glow" and amt > 0:
            soft = cv2.GaussianBlur(frame, (0, 0), max(2.0, min(w, h) * 0.02))
            frame = cv2.addWeighted(frame, 1.0, soft, amt / 100.0 * 0.7, 0)
        elif kind == "pixelate" and amt > 0:
            f = max(2, int(amt / 100.0 * 40))
            small = cv2.resize(frame, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_LINEAR)
            frame = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        elif kind == "rgb_split":
            frame = rgb_split(frame, int(w * amt / 100.0 * 0.04))
        elif kind == "mirror":
            frame = frame.copy()
            frame[:, w // 2:] = frame[:, :w - w // 2][:, ::-1]
        elif kind == "invert":
            frame = 255 - frame
        elif kind == "posterize":
            levels = max(2, int(10 - amt / 100.0 * 8))
            step = max(1, 256 // levels)
            q = (frame.astype(np.int32) // step) * step + step // 2
            frame = np.clip(q, 0, 255).astype(np.uint8)
        elif kind == "chroma_key":
            b, g, r = hex_bgr(fx.get("color", "#00FF00"), (0, 255, 0))
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            key = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
            tol = int(8 + amt / 100.0 * 40)
            kh = int(key[0])
            lo_h, hi_h = kh - tol, kh + tol
            if lo_h >= 0 and hi_h <= 179:
                raw_mask = cv2.inRange(hsv, np.array([lo_h, 50, 40], dtype=np.uint8),
                                       np.array([hi_h, 255, 255], dtype=np.uint8))
            else:
                # Circular hue wrap-around for reds / magentas
                m1 = cv2.inRange(hsv, np.array([max(0, lo_h), 50, 40], dtype=np.uint8),
                                 np.array([min(179, hi_h), 255, 255], dtype=np.uint8))
                if lo_h < 0:
                    m2 = cv2.inRange(hsv, np.array([180 + lo_h, 50, 40], dtype=np.uint8),
                                     np.array([179, 255, 255], dtype=np.uint8))
                else:
                    m2 = cv2.inRange(hsv, np.array([0, 50, 40], dtype=np.uint8),
                                     np.array([hi_h - 180, 255, 255], dtype=np.uint8))
                raw_mask = cv2.bitwise_or(m1, m2)
            mask = cv2.GaussianBlur(raw_mask, (5, 5), 0)
            a = 255 - mask
            alpha = a if alpha is None else np.minimum(alpha, a)
    return frame, alpha


# ---------------------------------------------------------------- whole-picture effects (run on the finished frame)
@functools.lru_cache(maxsize=2)
def _grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return xs, ys


def zoom_blur(frame: np.ndarray, strength: float) -> np.ndarray:
    """Radial motion blur: the frame averaged with pushed-in copies of itself."""
    if strength <= 0.01:
        return frame
    h, w = frame.shape[:2]
    out = frame
    for i in range(1, 6):
        m = cv2.getRotationMatrix2D((w / 2, h * 0.45), 0, 1 + strength * 0.045 * i)
        warped = cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = cv2.addWeighted(out, i / (i + 1), warped, 1 / (i + 1), 0)
    return out


def shockwave(frame: np.ndarray, u: float, amount: float) -> np.ndarray:
    """A ring that bends the picture as it expands from the centre."""
    h, w = frame.shape[:2]
    sw, sh = max(8, w // 4), max(8, h // 4)                     # the bend is smooth: work it out small
    xs, ys = _grid(sw, sh)
    cx, cy = sw / 2, sh * 0.45
    dx, dy = xs - cx, ys - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    reach = float(np.hypot(sw, sh)) * 0.75
    band = np.exp(-(((r - u * reach) / (0.09 * reach)) ** 2)) * (amount / 100.0) * 0.07 * reach * (1 - u)
    fx_, fy_ = _grid(w, h)
    mx = fx_ - cv2.resize(dx / r * band, (w, h)) * 4
    my = fy_ - cv2.resize(dy / r * band, (w, h)) * 4
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def bloom(frame: np.ndarray, amount: float) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(8, w // 6), max(8, h // 6)), interpolation=cv2.INTER_AREA)
    bright = cv2.GaussianBlur(cv2.subtract(small, (135, 135, 135, 0)), (0, 0), 4)
    return cv2.add(frame, cv2.resize(cv2.convertScaleAbs(bright, alpha=amount / 100.0 * 2.2), (w, h)))


def vhs(frame: np.ndarray, amount: float, t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    k = amount / 100.0
    out = rgb_split(frame, max(1, int(w * 0.006 * k)))
    out = cv2.addWeighted(out, 1 - 0.25 * k, cv2.GaussianBlur(out, (0, 0), 1.2), 0.25 * k, 0)
    out[::3] = (out[::3].astype(np.uint16) * int(256 * (1 - 0.3 * k)) >> 8).astype(np.uint8)        # scanlines
    band = int((t * 0.37 % 1.0) * h)                                                                 # a tracking glitch that rolls
    bh = max(2, int(h * 0.025))
    out[band:band + bh] = np.roll(out[band:band + bh], int(w * 0.03 * k), axis=1)
    noise = _grain_frame(h, w, int(t * 30))
    return cv2.addWeighted(out, 1.0, cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR), 0.16 * k, -20 * k)


@functools.lru_cache(maxsize=16)
def _duotone_lut(dark: str, light: str) -> np.ndarray:
    a, b = np.array(hex_bgr(dark, (60, 10, 60)), np.float32), np.array(hex_bgr(light, (70, 220, 250)), np.float32)
    x = (np.arange(256, dtype=np.float32) / 255.0)[:, None]
    return (a * (1 - x) + b * x + 0.5).astype(np.uint8).reshape(256, 1, 3)


def duotone(frame: np.ndarray, dark: str, light: str, mix: float) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    toned = cv2.LUT(cv2.merge([gray, gray, gray]), _duotone_lut(dark, light))
    return toned if mix >= 0.99 else cv2.addWeighted(frame, 1 - mix, toned, mix, 0)


def post(frame: np.ndarray, effect: str, params: dict[str, Any], u: float, t: float) -> np.ndarray:
    """Apply one whole-picture effect. u is progress through the effect (0-1), t the timeline time."""
    amt = float(params.get("amount", 60) or 0)
    pulse = 1 - abs(2 * u - 1)                                   # rises then falls
    edge = min(1.0, u * 6, (1 - u) * 6)                          # quick fade at both ends
    if effect == "zoom_blur":
        return zoom_blur(frame, amt / 100.0 * pulse * 1.5)
    if effect == "shockwave":
        return shockwave(frame, u, amt)
    if effect == "chromatic":
        return rgb_split(frame, int(frame.shape[1] * 0.028 * amt / 100.0 * (0.35 + 0.65 * pulse)))
    if effect == "negative":
        return 255 - frame
    if effect == "bloom":
        return bloom(frame, amt * edge)
    if effect == "vhs":
        return vhs(frame, amt * edge, t)
    if effect == "duotone":
        return duotone(frame, params.get("color", "#3B0A6B"), params.get("color2", "#FDE047"), amt / 100.0 * edge)
    return frame
