"""Export: the audio mix (one ffmpeg filter graph, also used for the preview's sound) and the picture
(frames from the Compositor piped into the encoder)."""
from __future__ import annotations

import copy
import math
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .. import store
from ..config import DATA, NO_WINDOW, ffmpeg, run
from ..media import probe
from . import model as M
from .compositor import Compositor, FrameSource

Progress = Callable[[float, str], None]

PLATFORMS: dict[str, dict[str, Any]] = {
    "shorts": {"name": "YouTube Shorts", "max_len": 180, "fps": 30, "safe": {"top": 0.10, "bottom": 0.20, "right": 0.14, "left": 0.03},
               "tags_max": 12, "title_max": 100, "note": "Up to 3 minutes. #Shorts in the title or description helps."},
    "tiktok": {"name": "TikTok", "max_len": 600, "fps": 30, "safe": {"top": 0.08, "bottom": 0.25, "right": 0.15, "left": 0.03},
               "tags_max": 6, "title_max": 150, "note": "Caption and buttons cover the bottom quarter and right edge."},
    "reels": {"name": "Instagram Reels", "max_len": 180, "fps": 30, "safe": {"top": 0.11, "bottom": 0.24, "right": 0.13, "left": 0.03},
              "tags_max": 8, "title_max": 125, "note": "Up to 3 minutes. The feed crops to 4:5: keep faces and text central."},
    "facebook_reels": {"name": "Facebook Reels", "max_len": 90, "fps": 30, "safe": {"top": 0.11, "bottom": 0.25, "right": 0.14, "left": 0.03},
                       "tags_max": 10, "title_max": 120, "note": "9:16 vertical MP4 up to 90s. Publishes directly to your Facebook Page Reels."},
}
RESOLUTIONS = {"1080p (1080x1920)": (1080, 1920), "720p draft (720x1280)": (720, 1280), "4K (2160x3840)": (2160, 3840)}


class ExportCancelled(Exception):
    pass


# ---------------------------------------------------------------- audio
def _atempo(speed: float) -> list[str]:
    out = []
    while speed > 2.0:
        out.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        out.append("atempo=0.5")
        speed /= 0.5
    if abs(speed - 1.0) > 1e-3:
        out.append(f"atempo={speed:.5f}")
    return out


def _vol_expr(kfs: list[dict[str, Any]]) -> str:
    """Piecewise-linear volume over clip time, as an ffmpeg expression."""
    kfs = kfs[:24]
    expr = f"{kfs[-1]['v']:.4f}"
    for a, b in reversed(list(zip(kfs, kfs[1:]))):
        span = max(1e-3, b["t"] - a["t"])
        seg = f"({a['v']:.4f}+({b['v'] - a['v']:.4f})*(t-{a['t']:.3f})/{span:.3f})"
        expr = f"if(lt(t,{b['t']:.3f}),{seg},{expr})"
    return f"if(lt(t,{kfs[0]['t']:.3f}),{kfs[0]['v']:.4f},{expr})"


def _on_disk(path: str, seen: dict[str, bool]) -> bool:
    if path not in seen:
        try:
            seen[path] = bool(path) and Path(path).is_file()
        except OSError:
            seen[path] = False
    return seen[path]


def missing_media(project: dict[str, Any], seq: dict[str, Any]) -> list[str]:
    """Names of the sounds on this sequence whose file no longer exists (the mix leaves them out)."""
    out: list[str] = []
    seen: dict[str, bool] = {}
    for tr in seq["tracks"]:
        if tr["kind"] not in ("video", "audio"):
            continue
        for c in tr["clips"]:
            m = project["media"].get(c.get("media", ""))
            if m and m.get("has_audio") and not _on_disk(str(m.get("path") or ""), seen):
                name = str(c.get("name") or m.get("name") or Path(str(m.get("path") or "?")).name)
                if name not in out:
                    out.append(name)
    return out


def audible_clips(project: dict[str, Any], seq: dict[str, Any]) -> list[dict[str, Any]]:
    has_solo = any(tr.get("solo") for tr in seq["tracks"] if tr["kind"] in ("video", "audio"))
    out = []
    seen: dict[str, bool] = {}
    for tr in seq["tracks"]:
        if tr["kind"] not in ("video", "audio") or tr.get("muted"):
            continue
        if has_solo and not tr.get("solo"):
            continue
        for c in tr["clips"]:
            m = project["media"].get(c.get("media", ""))
            if not m or c.get("mute") or not m.get("has_audio") or c["type"] not in ("video", "audio"):
                continue
            if float(c.get("volume", 1) or 0) <= 0 and not (c.get("kf") or {}).get("volume"):
                continue
            if not _on_disk(str(m.get("path") or ""), seen):
                continue                # a deleted sound loses that sound, not the whole mix
            out.append({"clip": c, "media": m, "group": "voice" if c["type"] == "video" or c.get("role") == "voice"
                        else "duck" if c.get("duck") else "other"})
    return out


_FILTER_FLAG: str | None = None


def _cluster_clips(items: list[dict[str, Any]], max_gap: float = 45.0) -> list[list[dict[str, Any]]]:
    """Group clips from the same file into nearby clusters so distant clips don't decode hours of unused audio."""
    ordered = sorted(items, key=lambda a: a["clip"]["in"])
    clusters: list[list[dict[str, Any]]] = []
    for a in ordered:
        c = a["clip"]
        if clusters:
            prev_hi = max(M.source_out(x["clip"]) for x in clusters[-1])
            if c["in"] - prev_hi <= max_gap:
                clusters[-1].append(a)
                continue
        clusters.append([a])
    return clusters


def audio_signature(project: dict[str, Any], seq: dict[str, Any]) -> str:
    """Changes whenever the mix would sound different (so the preview knows to rebuild it)."""
    parts = []
    for a in audible_clips(project, seq):
        c = a["clip"]
        parts.append((a["media"]["path"], c["start"], c["dur"], c.get("in"), c.get("speed"), c.get("volume"),
                      c.get("afade_in"), c.get("afade_out"), c.get("enhance"), a["group"],
                      str((c.get("kf") or {}).get("volume"))))
    return str(hash(tuple(parts)))


def build_audio(project: dict[str, Any], seq: dict[str, Any], out: Path, loudnorm: bool = False,
                total: float | None = None) -> Path:
    """Mix the sequence's sound to a 48 kHz stereo WAV."""
    global _FILTER_FLAG
    total = max(0.1, total or M.seq_duration(seq))
    clips = audible_clips(project, seq)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not clips:
        run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{total:.3f}",
             "-c:a", "pcm_s16le", str(out)])
        return out
    by_path: dict[str, list[dict[str, Any]]] = {}
    for a in clips:
        by_path.setdefault(a["media"]["path"], []).append(a)
    inputs: list[str] = []
    graph: list[str] = []
    groups: dict[str, list[str]] = {"voice": [], "duck": [], "other": []}
    k = 0
    n = 0
    for path, all_items in by_path.items():
        for items in _cluster_clips(all_items):
            lo = max(0.0, min(a["clip"]["in"] for a in items) - 0.5)
            hi = max(M.source_out(a["clip"]) for a in items) + 0.5
            inputs += ["-ss", f"{lo:.3f}", "-t", f"{max(0.05, hi - lo):.3f}", "-i", path]
            if len(items) > 1:
                graph.append(f"[{k}:a]asplit={len(items)}" + "".join(f"[s{k}_{j}]" for j in range(len(items))))
            for j, a in enumerate(items):
                c = a["clip"]
                speed = float(c.get("speed") or 1.0)
                src = f"[s{k}_{j}]" if len(items) > 1 else f"[{k}:a]"
                a_start = max(0.0, c["in"] - lo)
                a_end = max(a_start + 0.02, M.source_out(c) - lo)
                chain = [f"atrim=start={a_start:.4f}:end={a_end:.4f}", "asetpts=PTS-STARTPTS",
                         "aresample=48000", "aformat=sample_fmts=fltp:channel_layouts=stereo", *_atempo(speed)]
                if c.get("enhance"):
                    chain += ["highpass=f=80", "afftdn=nr=10:nf=-40",
                              "acompressor=threshold=0.09:ratio=3:attack=8:release=140:makeup=2"]
                kfs = (c.get("kf") or {}).get("volume")
                if kfs:
                    chain.append(f"volume='{_vol_expr(kfs)}':eval=frame")
                elif abs(float(c.get("volume", 1.0)) - 1.0) > 1e-3:
                    chain.append(f"volume={float(c.get('volume', 1.0)):.4f}")
                fi, fo = float(c.get("afade_in") or 0), float(c.get("afade_out") or 0)
                # Subtle 8ms anti-click micro-fades on voice cuts when no explicit fade is set
                if a["group"] == "voice" and c["dur"] >= 0.08:
                    if fi <= 0 and c["start"] > 0.02:
                        fi = 0.008
                    if fo <= 0:
                        fo = 0.008
                if fi > 0:
                    chain.append(f"afade=t=in:st=0:d={min(fi, c['dur']):.3f}")
                if fo > 0:
                    chain.append(f"afade=t=out:st={max(0.0, c['dur'] - fo):.3f}:d={min(fo, c['dur']):.3f}")
                chain.append(f"adelay={int(round(c['start'] * 1000))}:all=1")
                graph.append(f"{src}{','.join(chain)}[a{n}]")
                groups[a["group"]].append(f"[a{n}]")
                n += 1
            k += 1

    def mix(labels: list[str], name: str) -> str:
        if len(labels) == 1:
            graph.append(f"{labels[0]}anull[{name}]")
        else:
            graph.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:dropout_transition=0:duration=longest[{name}]")
        return f"[{name}]"

    finals = []
    if groups["voice"]:
        voice = mix(groups["voice"], "voice")
        if groups["duck"]:
            graph.append(f"{voice}asplit=2[voice_a][voice_b]")
            # Pad sidechain key to total duration so music never truncates if voice ends early
            graph.append(f"[voice_b]apad=whole_dur={total:.3f}[voice_sc]")
            music = mix(groups["duck"], "music")
            graph.append(f"{music}[voice_sc]sidechaincompress=threshold=0.02:ratio=9:attack=15:release=450[ducked]")
            finals += ["[voice_a]", "[ducked]"]
        else:
            finals.append(voice)
    elif groups["duck"]:
        finals.append(mix(groups["duck"], "music"))
    if groups["other"]:
        finals.append(mix(groups["other"], "other"))
    tail = "alimiter=limit=0.95"
    if loudnorm:
        tail = "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000," + tail
    if len(finals) == 1:
        graph.append(f"{finals[0]}{tail}[out]")
    else:
        graph.append(f"{''.join(finals)}amix=inputs={len(finals)}:normalize=0:dropout_transition=0:duration=longest,{tail}[out]")
    script = out.with_suffix(".filter.txt")
    try:
        script.write_text(";\n".join(graph), encoding="utf-8")
        flags = [_FILTER_FLAG] if _FILTER_FLAG else ["-/filter_complex", "-filter_complex_script"]
        proc = None
        for flag in flags:
            proc = run([ffmpeg(), "-y", "-v", "error", *inputs, flag, str(script), "-map", "[out]",
                        "-t", f"{total:.3f}", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(out)])
            if proc.returncode == 0:
                _FILTER_FLAG = flag
                break
            err = (proc.stderr or "").lower()
            if "unrecognized option" not in err and "option not found" not in err:
                break                   # a real failure: trying the other flag would only bury its message
        if proc is None or proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"audio mix failed: {(proc.stderr if proc else '').strip()[-400:]}")
    finally:
        script.unlink(missing_ok=True)
    return out


# ---------------------------------------------------------------- picture
def _encode_pass(project_snap: dict[str, Any], seq: dict[str, Any], wav: Path, out: Path,
                 width: int, height: int, fps: float, quality: str, enc_prefer: str,
                 start: float, total: float, work: Path, progress: Progress,
                 cancel: threading.Event | None) -> None:
    n = int(math.ceil((total - start) * fps))
    cmd = [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{width}x{height}",
           "-r", f"{fps:g}", "-i", "-", "-ss", f"{start:.3f}", "-i", str(wav),
           *probe.encoder_args(quality, enc_prefer), "-r", f"{fps:g}",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-t", f"{total - start:.3f}", str(out)]
    errlog = open(work / "ffmpeg.log", "w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errlog, creationflags=NO_WINDOW)
    comp, source = Compositor(project_snap), FrameSource(project_snap, use_proxy=False)
    # Pipelined writer thread overlaps Qt/OpenCV frame rendering with FFmpeg H.264 encoding
    q: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
    pipe_broken = threading.Event()

    def writer() -> None:
        try:
            while True:
                buf = q.get()
                if buf is None:
                    break
                try:
                    proc.stdin.write(buf)
                except (BrokenPipeError, OSError):
                    pipe_broken.set()
                    break
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    t0 = time.perf_counter()
    try:
        for i in range(n):
            if cancel is not None and cancel.is_set():
                raise ExportCancelled("export stopped")
            if pipe_broken.is_set():
                break
            img = comp.render(seq, start + i / fps, width, height, source)
            raw = bytes(img.constBits())
            while not pipe_broken.is_set():
                if cancel is not None and cancel.is_set():
                    raise ExportCancelled("export stopped")
                try:
                    q.put(raw, timeout=0.2)
                    break
                except queue.Full:
                    continue
            if i % 15 == 0:
                el = time.perf_counter() - t0
                rate = (i + 1) / el if el > 0 else 0
                left = (n - i) / rate if rate else 0
                progress(0.02 + 0.97 * i / n, f"frame {i}/{n} · {rate:.0f} fps · {left:.0f}s left")
        q.put(None)
        wt.join(timeout=30)
        code = proc.wait(timeout=600)
        if code != 0:
            errlog.seek(0)
            raise RuntimeError(f"the encoder failed: {errlog.read()[-400:]}")
    except BaseException:
        pipe_broken.set()
        try:
            while not q.empty():
                q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(None)
        except queue.Full:
            pass
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.kill()
        proc.wait()
        wt.join(timeout=5)
        out.unlink(missing_ok=True)
        raise
    finally:
        source.close()
        errlog.close()


def export_sequence(project: dict[str, Any], seq: dict[str, Any], out: Path, width: int = 1080, height: int = 1920,
                    fps: float | None = None, quality: str = "high", loudnorm: bool = True,
                    progress: Progress = lambda f, m: None, cancel: threading.Event | None = None,
                    start: float = 0.0, end: float | None = None) -> Path:
    seq = copy.deepcopy(seq)          # export what it looked like when you clicked, whatever is edited meanwhile
    project_snap = {"id": project["id"], "media": copy.deepcopy(project.get("media") or {}),
                    "source": copy.deepcopy(project.get("source") or {})}
    fps = float(fps or seq.get("fps") or 30)
    total = M.seq_duration(seq) if end is None else min(end, M.seq_duration(seq))
    if total - start < 0.1:
        raise RuntimeError("The timeline is empty")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = DATA / "cache" / f"export_{store.new_id('x')}"
    work.mkdir(parents=True, exist_ok=True)
    wav = work / "mix.wav"
    t0 = time.perf_counter()
    try:
        progress(0.0, "mixing audio")
        build_audio(project_snap, seq, wav, loudnorm=loudnorm, total=total)
        settings = store.load_settings()
        enc_pref = settings.get("encoder", "auto")
        try:
            _encode_pass(project_snap, seq, wav, out, width, height, fps, quality, enc_pref,
                         start, total, work, progress, cancel)
        except RuntimeError:
            if enc_pref != "x264" and probe.encoder(enc_pref) != "libx264":
                progress(0.02, "GPU encoder failed, retrying on CPU (x264)")
                _encode_pass(project_snap, seq, wav, out, width, height, fps, quality, "x264",
                             start, total, work, progress, cancel)
            else:
                raise
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)
    progress(1.0, f"done in {time.perf_counter() - t0:.0f}s")
    return out


def still_frame(project: dict[str, Any], seq: dict[str, Any], t: float, out: Path, width: int = 1080,
                height: int = 1920) -> Path:
    source = FrameSource(project, use_proxy=False)
    try:
        img = Compositor(project).render(seq, t, width, height, source)
        img.save(str(out), quality=92)
    finally:
        source.close()
    return out


def frames_jpeg(project: dict[str, Any], seq: dict[str, Any], times: list[float], width: int = 270) -> list[bytes]:
    """Small rendered frames (JPEG bytes) for showing a model what the edit looks like."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice

    source = FrameSource(project, use_proxy=True)
    comp = Compositor(project)
    h = int(width * seq["height"] / seq["width"])
    out = []
    try:
        for t in times:
            img = comp.render(seq, t, width, h, source)
            ba = QByteArray()
            buf = QBuffer(ba)
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            img.save(buf, "JPG", 80)
            out.append(bytes(ba))
    finally:
        source.close()
    return out


# ---------------------------------------------------------------- sidecars
def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(seq: dict[str, Any], out: Path) -> Path | None:
    from .textrender import paginate

    caps = sorted((c for _t, c in M.iter_clips(seq, ("text",)) if c["type"] == "captions" and c.get("words")),
                  key=lambda c: c["start"])
    if not caps:
        return None
    lines = []
    idx = 1
    for cap in caps:
        pages = paginate(cap["words"], 7, 38)
        for pg in pages:
            text = " ".join(cap["words"][k]["w"] for k in pg["idx"]).strip()
            if not text:
                continue
            lines.append(f"{idx}\n{_srt_time(cap['start'] + pg['start'])} --> {_srt_time(cap['start'] + pg['end'])}\n{text}\n")
            idx += 1
    if not lines:
        return None
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def write_details(project: dict[str, Any], seq: dict[str, Any], out: Path, platform: str = "shorts") -> Path:
    meta = seq["meta"]
    plat = PLATFORMS.get(platform, PLATFORMS["shorts"])
    tags = [t for t in meta.get("tags") or []][:plat["tags_max"]]
    credit = project.get("source", {}).get("credit", "")
    body = [f"TITLE\n{meta.get('title') or seq['name']}", f"DESCRIPTION\n{meta.get('description') or ''}".rstrip()]
    if credit and credit not in (meta.get("description") or ""):
        body.append(credit)
    body.append("HASHTAGS\n" + " ".join("#" + t.replace(" ", "") for t in tags))
    body.append(f"PLATFORM\n{plat['name']}: {plat['note']}")
    out.write_text("\n\n".join(body) + "\n", encoding="utf-8")
    return out
