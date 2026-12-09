"""ffprobe/ffmpeg helpers: media info, stills, proxies, waveforms, cuts, silence, loudness."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import DATA, NO_WINDOW, ffmpeg, ffprobe, run

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
CACHE = DATA / "cache"
Log = Callable[[str], None]


def kind_of(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    return "video" if ext in VIDEO_EXTS else "audio" if ext in AUDIO_EXTS else "image" if ext in IMAGE_EXTS else ""


def file_key(path: str | Path) -> str:
    p = Path(path)
    try:
        st = p.stat()
        raw = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        raw = str(p)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def _rate(v: str | None) -> float:
    try:
        a, b = (v or "0/1").split("/")
        return float(a) / float(b) if float(b) else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: str | Path) -> dict[str, Any]:
    """{kind, duration, width, height, fps, has_audio, has_video}"""
    path = str(path)
    kind = kind_of(path)
    if kind == "image":
        import cv2

        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Can't read image {path}")
        return {"kind": "image", "duration": 0.0, "width": img.shape[1], "height": img.shape[0], "fps": 0.0,
                "has_audio": False, "has_video": True}
    proc = run([ffprobe(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    if proc.returncode != 0:
        raise RuntimeError(f"Can't read {Path(path).name}: {proc.stderr.strip()[-200:]}")
    data = json.loads(proc.stdout or "{}")
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    dur = float((data.get("format") or {}).get("duration") or (v or a or {}).get("duration") or 0)
    w, h = (int(v.get("width") or 0), int(v.get("height") or 0)) if v else (0, 0)
    rot = 0
    for sd in (v or {}).get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if not rot and (v or {}).get("tags", {}).get("rotate"):
        try:
            rot = int(v["tags"]["rotate"])
        except (TypeError, ValueError):
            rot = 0
    if abs(rot) in (90, 270):
        w, h = h, w
    return {"kind": "video" if v else "audio", "duration": round(dur, 3), "width": w, "height": h,
            "fps": round(_rate((v or {}).get("avg_frame_rate")) or _rate((v or {}).get("r_frame_rate")) or 30.0, 3),
            "has_audio": bool(a), "has_video": bool(v)}


def still(path: str | Path, at: float, width: int = 360) -> bytes:
    """One JPEG frame."""
    proc = subprocess.run([ffmpeg(), "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(path), "-frames:v", "1",
                           "-vf", f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "5", "-"],
                          capture_output=True, creationflags=NO_WINDOW)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-200:] or "no frame")
    return proc.stdout


_ENCODER: str | None = None


def encoder(prefer: str = "auto") -> str:
    """h264_nvenc when an NVIDIA GPU can encode, else libx264."""
    global _ENCODER
    if prefer == "x264":
        return "libx264"
    if _ENCODER is None:
        proc = run([ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2", "-c:v", "h264_nvenc",
                    "-f", "null", "-"])
        _ENCODER = "h264_nvenc" if proc.returncode == 0 else "libx264"
    return _ENCODER


def encoder_args(quality: str = "high", prefer: str = "auto") -> list[str]:
    enc = encoder(prefer)
    if enc == "h264_nvenc":
        cq = {"draft": "30", "proxy": "28", "high": "19", "max": "16"}.get(quality, "19")
        return ["-c:v", "h264_nvenc", "-preset", "p5" if quality in ("high", "max") else "p2", "-rc", "vbr",
                "-cq", cq, "-b:v", "0", "-pix_fmt", "yuv420p"]
    crf = {"draft": "28", "proxy": "26", "high": "18", "max": "15"}.get(quality, "18")
    return ["-c:v", "libx264", "-preset", "medium" if quality in ("high", "max") else "veryfast", "-crf", crf,
            "-pix_fmt", "yuv420p"]


def proxy_path(path: str | Path) -> Path:
    return CACHE / f"proxy_{file_key(path)}.mp4"


def make_proxy(path: str | Path, log: Log = lambda m: None, height: int = 720) -> Path:
    """A small, short-GOP copy that scrubs fast in the preview. The export always uses the original."""
    out = proxy_path(path)
    if out.exists() and out.stat().st_size > 1000:
        return out
    tmp = out.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp.mp4")
    info = probe(path)
    log(f"building preview proxy ({info['width']}x{info['height']} -> {height}p)")
    try:
        cmd = [ffmpeg(), "-y", "-v", "error", "-i", str(path), "-vf", f"scale=-2:'min({height},ih)'", "-g", "12",
               *encoder_args("proxy"), "-an", str(tmp)]
        proc = run(cmd)
        if proc.returncode != 0:  # a GPU hiccup: fall back to the CPU encoder once
            proc = run(cmd[:cmd.index("-g") + 2] + encoder_args("proxy", "x264") + ["-an", str(tmp)])
        if proc.returncode != 0 or not tmp.exists():
            raise RuntimeError(f"proxy failed: {proc.stderr.strip()[-200:]}")
        os.replace(tmp, out)
        return out
    finally:
        tmp.unlink(missing_ok=True)


WAVE_RATE = 50  # peaks per second


def waveform(path: str | Path) -> np.ndarray:
    """Peak amplitude (0-1) per 1/50 s, cached atomically."""
    out = CACHE / f"wave_{file_key(path)}.npy"
    if out.exists():
        try:
            return np.load(out)
        except (OSError, ValueError):
            pass
    proc = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                          capture_output=True, creationflags=NO_WINDOW)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(1, dtype=np.float32)
    pcm = np.frombuffer(proc.stdout, dtype=np.int16)
    step = 8000 // WAVE_RATE
    n = len(pcm) // step
    peaks = (np.abs(pcm[:n * step].reshape(n, step).astype(np.int32)).max(axis=1) / 32768.0).astype(np.float32) \
        if n else np.zeros(1, dtype=np.float32)
    tmp = out.with_suffix(f".{uuid.uuid4().hex[:6]}.npy")
    try:
        with tmp.open("wb") as f:
            np.save(f, peaks)
        os.replace(tmp, out)
    except OSError:
        tmp.unlink(missing_ok=True)
    return peaks


def cached_waveform(path: str | Path) -> np.ndarray | None:
    """The waveform if it has been worked out already; never decodes the file (that takes a while on a long one)."""
    out = CACHE / f"wave_{file_key(path)}.npy"
    try:
        return np.load(out) if out.exists() else None
    except (OSError, ValueError):
        return None


def energy_profile(path: str | Path) -> np.ndarray:
    """Per-second normalized loudness energy (0..1) from the cached waveform, for multimodal Scout awareness."""
    try:
        peaks = waveform(path)
    except Exception:  # noqa: BLE001
        return np.zeros(0, dtype=np.float32)
    if len(peaks) < WAVE_RATE:
        return np.zeros(0, dtype=np.float32)
    secs = len(peaks) // WAVE_RATE
    sec_rms = np.sqrt((peaks[:secs * WAVE_RATE].reshape(secs, WAVE_RATE) ** 2).mean(axis=1))
    p95 = float(np.percentile(sec_rms, 95)) if len(sec_rms) else 1.0
    if p95 < 1e-4:
        return np.zeros(secs, dtype=np.float32)
    return np.clip(sec_rms / p95, 0.0, 1.5).astype(np.float32)


def scene_cuts(path: str | Path, threshold: float = 0.32, halves: bool = True) -> list[float]:
    """Hard cuts. With halves, each half of the frame is checked too (stacked facecam/gameplay layouts)."""
    times: list[float] = []
    for crop in ("", "crop=iw:ih/2:0:0,", "crop=iw:ih/2:0:ih/2,") if halves else ("",):
        proc = run([ffmpeg(), "-hide_banner", "-i", str(path), "-an", "-vf",
                    f"{crop}scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"])
        times += [float(t) for t in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
    out: list[float] = []
    for t in sorted(times):
        if not out or t - out[-1] > 0.4:
            out.append(round(t, 2))
    return out


def silence_spans(path: str | Path, noise_db: float = -35.0, min_dur: float = 0.4,
                  start: float | None = None, end: float | None = None) -> list[tuple[float, float]]:
    """(start, end) of near-silent stretches, in source seconds (handles trailing silence & strict pairing)."""
    pre = []
    if start is not None:
        pre += ["-ss", f"{start:.3f}"]
    if end is not None:
        pre += ["-t", f"{max(0.01, end - (start or 0)):.3f}"]
    proc = run([ffmpeg(), "-hide_banner", *pre, "-i", str(path), "-vn", "-af",
                f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"])
    off = start or 0.0
    spans: list[tuple[float, float]] = []
    cur_start: float | None = None
    for m in re.finditer(r"silence_(start|end):\s*(-?[\d.]+)", proc.stderr):
        kind, val = m.group(1), float(m.group(2)) + off
        if kind == "start":
            cur_start = max(0.0, val)
        elif kind == "end" and cur_start is not None:
            if val > cur_start:
                spans.append((cur_start, val))
            cur_start = None
    if cur_start is not None and end is not None and end > cur_start:
        spans.append((cur_start, end))
    return spans


def loudness(path: str | Path) -> dict[str, float]:
    proc = run([ffmpeg(), "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"])
    mean = re.search(r"mean_volume: (-?[\d.]+) dB", proc.stderr)
    peak = re.search(r"max_volume: (-?[\d.]+) dB", proc.stderr)
    return {"mean_db": float(mean.group(1)) if mean else -99.0, "peak_db": float(peak.group(1)) if peak else -99.0}


def onset_times(path: str | Path, start: float = 0.0, dur: float | None = None) -> list[float]:
    """Beat-like onsets in an audio file (for snapping cuts to music): energy-flux peaks."""
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{start:.3f}"]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", "11025", "-f", "s16le", "-"]
    proc = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    hop = 256
    n = len(pcm) // hop
    if n < 8:
        return []
    energy = np.sqrt((pcm[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    flux = np.maximum(0.0, np.diff(energy, prepend=energy[0]))
    win = 43  # ~1 s
    local = np.convolve(flux, np.ones(win) / win, mode="same")
    thresh = local * 1.6 + flux.mean() * 0.5
    out: list[float] = []
    for i in range(1, n - 1):
        if flux[i] > thresh[i] and flux[i] >= flux[i - 1] and flux[i] > flux[i + 1]:
            t = start + i * hop / 11025.0
            if not out or t - out[-1] > 0.22:
                out.append(round(t, 3))
    return out
