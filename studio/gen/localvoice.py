"""Voices that run on this PC, free and offline, found where they are already installed.

  Piper   ready-made neural voices (one .onnx file each). Instant, runs on the processor.
  F5-TTS  the most natural: it speaks in the voice of a short sample you give it (a few seconds of someone
          talking, plus the words they say). Needs the graphics card; the model loads once per run (~15 s).

Neither is installed into the app's own environment: they are heavy (F5 brings PyTorch), so the app runs them
with the Python environment they already live in and only exchanges text and wav files with them.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable

from .. import config, store
from ..jobs import check_cancel
from ..media import probe

Log = Callable[[str], None]
VOICES = config.DATA / "voices"
WORKER = Path(__file__).with_name("f5_worker.py")
SAMPLE_MAX = 12.0                 # F5 uses at most about this much of a voice sample
_found: dict[str, Any] = {}


class LocalVoiceError(RuntimeError):
    pass


# ---------------------------------------------------------------- finding what is installed
def _roots() -> list[str]:
    home = Path.home()
    return [str(home / "Documents" / "*" / "*"), str(home / "Documents" / "*"), str(home / "*"), str(config.ROOT)]


def _settings() -> dict[str, Any]:
    return store.load_settings().get("local_voice") or {}


def find_f5(refresh: bool = False) -> str | None:
    """The python.exe of an environment that has F5-TTS."""
    if "f5" in _found and not refresh:
        return _found["f5"]
    hits = [_settings().get("f5_python") or ""]
    for root in _roots():
        hits += [str(Path(p).parents[2] / "Scripts" / "python.exe")
                 for p in glob.glob(os.path.join(root, ".venv*", "Lib", "site-packages", "f5_tts"))]
    _found["f5"] = next((h for h in hits if h and Path(h).exists()), None)
    return _found["f5"]


def find_piper(refresh: bool = False) -> tuple[str | None, list[Path]]:
    """(python.exe of an environment that has Piper, the voice model files found)."""
    if "piper" in _found and not refresh:
        return _found["piper"]
    pythons = [_settings().get("piper_python") or ""]
    models: list[Path] = []
    for root in _roots():
        pythons += [str(Path(p).parents[3] / "Scripts" / "python.exe")
                    for p in glob.glob(os.path.join(root, ".venv*", "Lib", "site-packages", "piper", "__main__.py"))]
        models += [Path(p) for p in glob.glob(os.path.join(root, "models", "piper", "*.onnx"))]
    models += [Path(p) for p in glob.glob(str(config.DATA / "voices" / "piper" / "*.onnx"))]
    seen, unique = set(), []
    for m in models:
        if m.name not in seen and m.with_suffix(".onnx.json").exists():
            seen.add(m.name)
            unique.append(m)
    _found["piper"] = (next((p for p in pythons if p and Path(p).exists()), None), sorted(unique, key=lambda m: m.name))
    return _found["piper"]


def available(engine: str) -> tuple[bool, str]:
    """(usable, what to say if not)."""
    if engine == "f5":
        return (True, "") if find_f5() else (False, "F5-TTS wasn't found on this PC (looked for a .venv with f5_tts in your Documents folders).")
    py, models = find_piper()
    if not py:
        return False, "Piper wasn't found on this PC (looked for a .venv with piper in your Documents folders)."
    return (True, "") if models else (False, "Piper is installed but no voice files (.onnx) were found.")


# ---------------------------------------------------------------- Piper
def piper_voices() -> list[tuple[str, str]]:
    out = []
    for m in find_piper()[1]:
        parts = m.stem.split("-")                               # en_US-ryan-medium
        who = parts[1].title() if len(parts) > 1 else m.stem
        where = {"en_US": "American", "en_GB": "British"}.get(parts[0], parts[0])
        out.append((f"{who} ({where})", str(m)))
    return out


def piper_speak(text: str, out: Path, model: str, speed: float = 1.0) -> None:
    py, models = find_piper()
    if not py:
        raise LocalVoiceError(available("piper")[1])
    model = model if model and Path(model).exists() else (str(models[0]) if models else "")
    if not model:
        raise LocalVoiceError("Pick a Piper voice first")
    with tempfile.TemporaryDirectory(prefix="cfs_piper_") as tmp:
        words = Path(tmp) / "say.txt"
        words.write_text(" ".join(text.split()), encoding="utf-8")
        proc = config.run([py, "-m", "piper", "-m", model, "-i", str(words), "-f", str(out),
                           "--length-scale", f"{1.0 / max(0.5, min(2.0, speed)):.3f}", "--sentence-silence", "0.25"],
                          timeout=300, env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    if proc.returncode != 0 or not out.exists() or out.stat().st_size < 1000:
        raise LocalVoiceError("Piper couldn't read that line: " + (proc.stderr or proc.stdout or "").strip()[-300:])


# ---------------------------------------------------------------- F5-TTS: voice samples
def _bundled() -> list[dict[str, Any]]:
    """The sample voice that ships with F5-TTS itself."""
    py = find_f5()
    if not py:
        return []
    wav = Path(py).parents[1] / "Lib" / "site-packages" / "f5_tts" / "infer" / "examples" / "basic" / "basic_ref_en.wav"
    return [{"id": "f5_sample", "name": "F5 sample voice", "wav": str(wav), "builtin": True,
             "text": "Some call me nature, others call me mother nature."}] if wav.exists() else []


def f5_voices() -> list[dict[str, Any]]:
    """Every voice F5 can speak in: the bundled sample, then the samples you added."""
    mine = []
    for f in sorted(VOICES.glob("*.json")):
        v = store.read_json(f)
        if v and Path(v.get("wav", "")).exists() and (v.get("text") or "").strip():
            mine.append(v)
    return _bundled() + mine


def f5_voice(voice_id: str) -> dict[str, Any] | None:
    found = f5_voices()
    return next((v for v in found if v["id"] == voice_id), found[0] if found and not voice_id else None)


def add_voice(path: str, name: str, log: Log) -> dict[str, Any]:
    """Make a voice from a recording: keep its first seconds as a clean wav and write down the words in it
    (heard with Whisper; correct them afterwards with set_voice_text: F5 copies a voice best when the words match)."""
    src = Path(path)
    if not src.exists():
        raise LocalVoiceError(f"{src} doesn't exist")
    VOICES.mkdir(parents=True, exist_ok=True)
    vid = store.slugify(name) or "voice"
    while (VOICES / f"{vid}.json").exists():
        vid += "-2"
    wav = VOICES / f"{vid}.wav"
    proc = config.run([config.ffmpeg(), "-y", "-v", "error", "-i", str(src), "-t", f"{SAMPLE_MAX}", "-vn", "-ac", "1",
                       "-ar", "24000", "-af", "loudnorm=I=-18:TP=-2", str(wav)])
    if proc.returncode != 0 or not wav.exists():
        raise LocalVoiceError("couldn't read that recording: " + (proc.stderr or "").strip()[-200:])
    seconds = probe.probe(wav)["duration"]
    if seconds < 2.5:
        wav.unlink(missing_ok=True)
        raise LocalVoiceError("That recording is under 3 seconds: a voice sample needs about 5 to 12 seconds of clear speech.")
    text = ""
    try:
        from ..media import transcript as T

        log("listening to the sample to write down its words")
        words, _lang = T.from_whisper(wav, store.load_settings().get("whisper_model") or "small", None, lambda m: None)
        text = " ".join(w["w"] for w in words).strip()
    except Exception as e:  # noqa: BLE001 - the user can type the words
        log(f"couldn't hear the words ({str(e)[:80]}): type them in")
    voice = {"id": vid, "name": name.strip()[:40] or vid, "wav": str(wav), "text": text, "seconds": round(seconds, 1),
             "source": src.name}
    store.write_json(VOICES / f"{vid}.json", voice)
    return voice


def set_voice_text(voice_id: str, text: str) -> None:
    f = VOICES / f"{voice_id}.json"
    v = store.read_json(f)
    if v:
        v["text"] = " ".join(text.split())
        store.write_json(f, v)


def remove_voice(voice_id: str) -> None:
    for ext in (".json", ".wav"):
        (VOICES / f"{voice_id}{ext}").unlink(missing_ok=True)


# ---------------------------------------------------------------- F5-TTS: the worker process
class _F5:
    """The F5 process: started on first use, kept while lines are being read, stopped by release()."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.lock = threading.RLock()
        self.noise: deque[str] = deque(maxlen=40)

    def _drain(self, stream: Any) -> None:
        for line in stream:
            self.noise.append(line.rstrip())

    def _read(self, timeout: float) -> dict[str, Any]:
        """One answer line, giving up (and stopping at once on Stop) instead of hanging."""
        box: dict[str, Any] = {}
        proc = self.proc

        def get() -> None:
            box["line"] = proc.stdout.readline() if proc and proc.stdout else ""

        t = threading.Thread(target=get, daemon=True)
        t.start()
        waited = 0.0
        while t.is_alive():
            t.join(0.3)
            waited += 0.3
            try:
                check_cancel()
            except BaseException:
                self.stop()
                raise
            if waited > timeout:
                self.stop()
                raise LocalVoiceError("F5-TTS stopped answering")
        line = (box.get("line") or "").strip()
        if not line:
            tail = " | ".join(list(self.noise)[-3:])
            self.stop()
            raise LocalVoiceError("F5-TTS stopped unexpectedly" + (f": {tail[-300:]}" if tail else ""))
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return {"ok": False, "error": line[:200]}

    def start(self, log: Log) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        py = find_f5()
        if not py:
            raise LocalVoiceError(available("f5")[1])
        log("loading the F5-TTS voice model (up to a minute, once per run)")
        self.noise.clear()
        self.proc = subprocess.Popen([py, "-u", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                     creationflags=config.NO_WINDOW,
                                     env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        threading.Thread(target=self._drain, args=(self.proc.stderr,), daemon=True).start()
        hello = self._read(240.0)
        if not hello.get("ready"):
            self.stop()
            raise LocalVoiceError("F5-TTS couldn't start: " + str(hello.get("error") or "no reason given")[:300])
        log("F5-TTS ready" + (f" on {hello['gpu']}" if hello.get("gpu") else " (no graphics card found: this will be slow)"))

    def say(self, req: dict[str, Any], log: Log) -> float:
        with self.lock:
            self.start(log)
            assert self.proc and self.proc.stdin
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            res = self._read(600.0)
        if not res.get("ok"):
            raise LocalVoiceError("F5-TTS couldn't read that line: " + str(res.get("error"))[:300])
        return float(res.get("seconds") or 0.0)

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin:
                proc.stdin.write('{"quit": true}\n')
                proc.stdin.flush()
                proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        if proc.poll() is None:
            proc.kill()


_f5 = _F5()


def f5_speak(text: str, out: Path, voice_id: str, log: Log, speed: float = 1.0) -> None:
    voice = f5_voice(voice_id)
    if not voice:
        raise LocalVoiceError("Add a voice sample first (Narrator section, Add voice)")
    if not (voice.get("text") or "").strip():
        raise LocalVoiceError(f'The voice "{voice["name"]}" has no words written down for its sample')
    _f5.say({"ref": voice["wav"], "ref_text": voice["text"], "text": " ".join(text.split()), "out": str(out),
             "speed": speed, "seed": 7}, log)
    if not out.exists():
        raise LocalVoiceError("F5-TTS finished without a sound file")


def release() -> None:
    """Stop the F5 process and give its graphics memory back (the editing agents' local models need it)."""
    _f5.stop()


def copy_sample(voice: dict[str, Any], dest: Path) -> Path:
    shutil.copy2(voice["wav"], dest)
    return dest
