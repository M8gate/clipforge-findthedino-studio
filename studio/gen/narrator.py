"""The narrator: reads a script out loud to a file, and says exactly when each word is spoken.

Two voices to choose from: the ones built into Windows (free, offline, instant, a bit robotic) and Higgsfield's
(ElevenLabs and friends: studio quality, uses your Higgsfield plan). Whatever the voice, the result is cleaned the
same way (silence trimmed, loudness evened) and word-timed, so captions land on the words.
"""
from __future__ import annotations

import difflib
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from .. import config, store
from ..jobs import check_cancel
from ..media import probe
from . import higgsfield, localvoice

Log = Callable[[str], None]
ENGINES = [("Windows voice (free, robotic)", "windows"), ("Piper voice (this PC, free, clear)", "piper"),
           ("F5-TTS voice (this PC, free, most natural)", "f5"), ("Higgsfield voice (studio quality, credits)", "higgsfield")]
SAMPLE = "This is how your narrator sounds. Every word lands right on the caption."

_PS = r"""
param([string]$TextFile, [string]$Out, [string]$Voice, [int]$Rate)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($Voice) { try { $s.SelectVoice($Voice) } catch { } }
$s.Rate = [Math]::Max(-10, [Math]::Min(10, $Rate))
$s.SetOutputToWaveFile($Out)
$s.Speak([System.IO.File]::ReadAllText($TextFile, [System.Text.Encoding]::UTF8))
$s.Dispose()
"""
_PS_LIST = ("Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer)"
            ".GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name + '|' + "
            "$_.VoiceInfo.Gender + '|' + $_.VoiceInfo.Culture }")
_win_voices: list[tuple[str, str]] | None = None


class NarratorError(RuntimeError):
    pass


def _powershell(args: list[str], timeout: float = 180.0) -> subprocess.CompletedProcess:
    return config.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", *args], timeout=timeout)


def windows_voices() -> list[tuple[str, str]]:
    global _win_voices
    if _win_voices is None:
        found = []
        try:
            proc = _powershell(["-Command", _PS_LIST], timeout=30)
            for line in (proc.stdout or "").splitlines():
                name, _, rest = line.strip().partition("|")
                if name:
                    gender, _, culture = rest.partition("|")
                    short = name.replace("Microsoft ", "").replace(" Desktop", "")
                    found.append((f"{short} ({gender.lower()}, {culture})", name))
        except (OSError, subprocess.SubprocessError):
            pass
        _win_voices = found
    return _win_voices


def voices(engine: str) -> list[tuple[str, str]]:
    """(label, id) for the voice picker, without going to the network (Higgsfield's come from the last check)."""
    if engine == "higgsfield":
        return higgsfield.cached_voices()
    if engine == "piper":
        return localvoice.piper_voices()
    if engine == "f5":
        return [(v["name"], v["id"]) for v in localvoice.f5_voices()]
    return windows_voices()


def speed_of(rate: int) -> float:
    """The speed slider (-5..6) as a multiplier for the local voices: 0 is the voice's own pace."""
    return round(1.0 + 0.04 * int(rate), 2)


def release() -> None:
    """Free what a batch of lines was holding (F5's model in graphics memory)."""
    localvoice.release()


def clean_text(text: str) -> str:
    """What should actually be said: no markdown, stage directions or emoji."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text or "")
    text = re.sub(r"[*_#`~>|]", "", text)
    text = re.sub(r"[^\w\s.,!?;:'\"%$&@/+\-–—…]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _finish(raw: Path, out: Path) -> float:
    """Trim the silence at both ends, even out the loudness, write a 48 kHz wav. Returns its length."""
    trim = "silenceremove=start_periods=1:start_threshold=-48dB:start_silence=0.02"
    proc = config.run([config.ffmpeg(), "-y", "-v", "error", "-i", str(raw), "-af",
                       f"{trim},areverse,{trim},areverse,loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-ac", "1",
                       str(out)])
    if proc.returncode != 0 or not out.exists():
        raise NarratorError("couldn't prepare the narration: " + (proc.stderr or "").strip()[-200:])
    return float(probe.probe(out)["duration"])


def speak(text: str, out: Path, log: Log, engine: str = "windows", voice: str = "", rate: int = 0,
          variant: str = "elevenlabs", use_unlim: bool = True) -> float:
    """Read `text` into the wav file `out`. Returns the length in seconds."""
    text = clean_text(text)
    if not text:
        raise NarratorError("there is nothing to read")
    out.parent.mkdir(parents=True, exist_ok=True)
    check_cancel()
    with tempfile.TemporaryDirectory(prefix="cfs_tts_") as tmp:
        raw = Path(tmp) / "raw.wav"
        if engine == "higgsfield":
            try:
                raw = Path(higgsfield.speech(text, raw, log, voice, variant, use_unlim)["path"])
            except higgsfield.HiggsfieldError as e:
                raise NarratorError(str(e)) from e
        elif engine in ("piper", "f5"):
            try:
                if engine == "piper":
                    localvoice.piper_speak(text, raw, voice, speed_of(rate))
                else:
                    localvoice.f5_speak(text, raw, voice, log, speed_of(rate))
            except localvoice.LocalVoiceError as e:
                raise NarratorError(str(e)) from e
        else:
            script, words = Path(tmp) / "say.ps1", Path(tmp) / "say.txt"
            script.write_text(_PS, encoding="utf-8")
            words.write_text(text, encoding="utf-8")
            proc = _powershell(["-File", str(script), "-TextFile", str(words), "-Out", str(raw), "-Voice", voice or "",
                                "-Rate", str(int(rate))])
            if proc.returncode != 0 or not raw.exists():
                raise NarratorError("the Windows voice failed: " + (proc.stderr or proc.stdout or "").strip()[-200:])
        return _finish(raw, out)


# ---------------------------------------------------------------- word timing
def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


def _spread(tokens: list[str], start: float, end: float) -> list[dict[str, Any]]:
    """Share a stretch of time between words by their length."""
    if not tokens:
        return []
    end = max(end, start + 0.06 * len(tokens))
    weights = [len(t) + 2 for t in tokens]
    total, at, out = float(sum(weights)), start, []
    for tok, w in zip(tokens, weights):
        dur = (end - start) * w / total
        out.append({"w": tok, "s": round(at, 3), "e": round(at + dur, 3)})
        at += dur
    return out


def align(script: str, heard: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """The script's own words (spelling and punctuation intact) on the timings a listener measured."""
    tokens = clean_text(script).split()
    if not tokens:
        return []
    if not heard:
        return _spread(tokens, 0.0, duration)
    a, b = [_norm(t) for t in tokens], [_norm(w["w"]) for w in heard]
    out: list[dict[str, Any]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out += [{"w": tokens[i1 + k], "s": float(heard[j1 + k]["s"]), "e": float(heard[j1 + k]["e"])} for k in range(i2 - i1)]
        elif op == "replace":
            out += _spread(tokens[i1:i2], heard[j1]["s"], heard[j2 - 1]["e"])
        elif op == "delete":                                   # written but not heard: fit it in the gap
            lo = out[-1]["e"] if out else 0.0
            hi = heard[j1]["s"] if j1 < len(heard) else duration
            out += _spread(tokens[i1:i2], lo, max(hi, lo))
    last = 0.0
    for w in out:                                              # keep it strictly in order
        w["s"] = round(float(max(w["s"], last)), 3)
        w["e"] = round(float(max(w["e"], w["s"] + 0.05)), 3)
        last = w["s"] + 0.01
    return out


def word_times(wav: Path, script: str, duration: float, log: Log) -> list[dict[str, Any]]:
    """When each word of the script is said in the wav: measured with Whisper, estimated if that fails."""
    heard: list[dict[str, Any]] = []
    try:
        from ..media import transcript as T

        heard, _lang = T.from_whisper(wav, store.load_settings().get("whisper_model") or "small", None, lambda m: None)
    except Exception as e:  # noqa: BLE001 - captions still work from an estimate
        from ..jobs import Cancelled

        if isinstance(e, Cancelled):
            raise
        log(f"couldn't measure word timing ({str(e)[:80]}); estimating it from the text")
    return align(script, heard, duration)
