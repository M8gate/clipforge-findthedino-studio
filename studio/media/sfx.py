"""Your sound library: effects and music the agents can use by name.

Three sources, one catalog:
  - built-in effects, synthesised locally with ffmpeg (no licence questions),
  - sounds you import in the Sounds tab (copied into data/sfx or data/music),
  - audio files you simply drop into those folders (picked up automatically).
Every sound has a short description of what it's for. The agents can't hear, so that description (written by
you, by the app from measuring the audio, or by a model) is how they choose."""
from __future__ import annotations

import random
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .. import store
from ..config import DATA, NO_WINDOW, ffmpeg, run
from .probe import AUDIO_EXTS

MUSIC_DIR = DATA / "music"
SFX_DIR = DATA / "sfx"
INDEX = DATA / "sounds.json"
MOODS = ["upbeat", "hype", "chill", "dramatic", "funny", "emotional", "tense", "lofi"]
_lock = threading.RLock()

# name -> (ffmpeg lavfi source, what it's for)
GENERATED: dict[str, tuple[str, str]] = {
    "whoosh": ("anoisesrc=d=0.7:c=pink:a=0.6,highpass=f=300,lowpass=f=5000,afade=t=in:d=0.3,afade=t=out:st=0.35:d=0.35",
               "airy swoosh: into a reveal or a cut"),
    "boom": ("sine=f=55:d=0.9,volume=2.2,afade=t=out:st=0.05:d=0.85", "deep hit under a big line or shock"),
    "pop": ("sine=f=880:d=0.09,afade=t=out:st=0.02:d=0.07", "tiny pop: text or an idea appearing"),
    "ding": ("sine=f=1320:d=0.8,volume=0.6,afade=t=out:st=0.05:d=0.75", "bright ding: a correct answer, a good point"),
    "riser": ("aevalsrc='0.35*sin(2*PI*(150*t+260*t*t))+0.12*(random(0)*2-1)*t/1.6':d=1.6:s=48000,"
              "highpass=f=200,afade=t=in:d=1.2", "1.6s tension build up to a payoff (place 1.6s BEFORE the moment)"),
    "impact": ("aevalsrc='0.9*sin(2*PI*48*t)*exp(-5*t)+0.35*(random(0)*2-1)*exp(-30*t)':d=1.0:s=48000",
               "punchy hit with crunch: a slam, a fall, a hard statement"),
    "swish": ("anoisesrc=d=0.35:c=white:a=0.5,bandpass=f=2600:width_type=h:w=2200,afade=t=in:d=0.12,"
              "afade=t=out:st=0.15:d=0.2", "quick light swish: a fast move, a text slide"),
    "click": ("aevalsrc='0.8*sin(2*PI*2000*t)*exp(-80*t)':d=0.08:s=48000", "mouse or button click"),
    "tick": ("aevalsrc='0.6*sin(2*PI*3500*t)*exp(-120*t)':d=0.05:s=48000", "clock tick: countdowns, waiting"),
    "glitch": ("anoisesrc=d=0.45:c=white:a=0.6,acrusher=bits=4:samples=24,tremolo=f=28:d=1,afade=t=out:st=0.3:d=0.15",
               "digital glitch: tech, gaming, something breaking"),
    "bass_drop": ("aevalsrc='0.9*sin(2*PI*(110*t-30*t*t))*exp(-1.6*t)':d=1.6:s=48000",
                  "falling bass drop: the moment everything changes"),
    "shutter": ("aevalsrc='0.6*(random(0)*2-1)*(exp(-60*t)+gte(t,0.08)*exp(-60*(t-0.08)))':d=0.2:s=48000",
                "camera shutter: a freeze frame, 'caught' moments"),
    "notify": ("aevalsrc='0.45*sin(2*PI*880*t)*lt(t,0.12)+0.45*sin(2*PI*1320*t)*gte(t,0.12)*exp(-6*(t-0.12))':"
               "d=0.6:s=48000", "phone notification: a message, breaking news"),
    "record_scratch": ("aevalsrc='0.5*sin(2*PI*(900-1400*t)*t)*(random(0)*0.6+0.4)*exp(-3*t)':d=0.55:s=48000",
                       "record scratch: wait, what? an abrupt stop"),
    "vine_thud": ("aevalsrc='1.0*sin(2*PI*(90-60*t)*t)*exp(-7*t)':d=0.7:s=48000,volume=1.8",
                  "comedic low thud: a deadpan or awkward beat"),
    "sparkle": ("aevalsrc='0.3*sin(2*PI*(2200+1800*t)*t)*exp(-4*t)+0.2*sin(2*PI*3900*t)*exp(-9*t)':d=0.7:s=48000",
                "bright sparkle: a win, something shiny or satisfying"),
    "reveal_chime": ("aevalsrc='0.45*sin(2*PI*880*t)*exp(-7*t)+0.45*sin(2*PI*1318.5*(t-0.09))*gte(t,0.09)*exp(-5*(t-0.09))':d=0.65:s=48000",
                     "bright two-note ascending chime: revealing a puzzle answer or score"),
    "time_up": ("aevalsrc='0.5*sin(2*PI*520*t)*lt(t,0.16)*exp(-4*t)+0.5*sin(2*PI*390*(t-0.18))*gte(t,0.18)*exp(-5*(t-0.18))':d=0.55:s=48000",
                "crisp two-tone game-show bell: timer finished, time for the reveal"),
    "dino_squeak": (
        "aevalsrc='(0.45*sin(2*PI*(920*t+2100*t*t))+0.14*sin(4*PI*(920*t+2100*t*t)))*(1-exp(-90*t))*exp(-24*t)"
        "+(0.48*sin(2*PI*(1180*(t-0.17)+2400*(t-0.17)*(t-0.17)))+0.15*sin(4*PI*(1180*(t-0.17)+2400*(t-0.17)*(t-0.17))))*gte(t,0.17)*(1-exp(-90*(t-0.17)))*exp(-10*(t-0.17))':d=0.45:s=48000,"
        "lowpass=f=5000,afade=t=out:st=0.38:d=0.07",
        "cute playful rising two-chirp mascot squeak: Find-the-Dino reveal",
    ),
    "countdown_beep": (
        "aevalsrc='(0.55*sin(2*PI*880*t)+0.20*sin(2*PI*1320*t)+0.12*sin(2*PI*1760*t))*(1-exp(-260*t))*exp(-16*t)':d=0.14:s=48000,"
        "afade=t=out:st=0.10:d=0.04",
        "urgent high-stakes TV game-show beep: final 3 seconds of a countdown",
    ),
    "fanfare": (
        "aevalsrc='(0.28*sin(2*PI*523.25*t)+0.08*sin(2*PI*1046.5*t))*(1-exp(-140*t))*exp(-5.5*t)"
        "+(0.28*sin(2*PI*659.25*(t-0.13))+0.08*sin(2*PI*1318.5*(t-0.13)))*gte(t,0.13)*(1-exp(-140*(t-0.13)))*exp(-5.0*(t-0.13))"
        "+(0.26*sin(2*PI*783.99*(t-0.26))+0.24*sin(2*PI*1046.5*(t-0.26))+0.08*sin(2*PI*1567.98*(t-0.26)))*gte(t,0.26)*(1-exp(-140*(t-0.26)))*exp(-2.8*(t-0.26))':d=0.95:s=48000,"
        "lowpass=f=6000,afade=t=out:st=0.82:d=0.13",
        "bright triumphant 3-note major-chord victory chime: outro or win celebration",
    ),
    "zoom_swoosh": (
        "aevalsrc='(0.32*sin(2*PI*(220*t+680*t*t))+0.14*sin(2*PI*(330*t+1020*t*t)))*sin(PI*t/0.65)"
        "+0.36*(random(0)*2-1)*sin(PI*t/0.65)*sin(PI*t/0.65)':d=0.65:s=48000,"
        "highpass=f=180,lowpass=f=3600,afade=t=in:d=0.14,afade=t=out:st=0.47:d=0.18",
        "dynamic pitch-rising cinematic lens zoom whoosh: fast reveal zoom",
    ),
}

# name -> (ffmpeg lavfi source, mood, what it's for) — warm 8s seamlessly loopable background music beds
GENERATED_MUSIC: dict[str, tuple[str, str, str]] = {
    "bg_upbeat": (
        "aevalsrc='"
        "st(0,mod(t,0.25));"
        "st(1,(1-exp(-90*ld(0)))*exp(-11*ld(0)));"
        "st(2,mod(floor(t*4),4));"
        "st(3,mod(t,0.5));"
        "st(4,(1-exp(-60*ld(3)))*exp(-5*ld(3)));"
        "st(5,sin(PI*mod(t,2)/2));"
        "st(6,lt(t,2)*130.81+gte(t,2)*lt(t,4)*98.00+gte(t,4)*lt(t,6)*110.00+gte(t,6)*87.31);"
        "st(7,lt(t,2)*(eq(ld(2),0)*261.63+eq(ld(2),1)*329.63+eq(ld(2),2)*392.00+eq(ld(2),3)*523.25)"
        "+gte(t,2)*lt(t,4)*(eq(ld(2),0)*246.94+eq(ld(2),1)*293.66+eq(ld(2),2)*392.00+eq(ld(2),3)*493.88)"
        "+gte(t,4)*lt(t,6)*(eq(ld(2),0)*261.63+eq(ld(2),1)*329.63+eq(ld(2),2)*440.00+eq(ld(2),3)*523.25)"
        "+gte(t,6)*(eq(ld(2),0)*261.63+eq(ld(2),1)*349.23+eq(ld(2),2)*440.00+eq(ld(2),3)*523.25));"
        "0.24*ld(1)*(sin(2*PI*ld(7)*t)+0.18*sin(4*PI*ld(7)*t))"
        "+0.22*ld(4)*sin(2*PI*ld(6)*t)"
        "+0.065*ld(5)*(sin(2*PI*(lt(t,2)*261.63+gte(t,2)*lt(t,4)*246.94+gte(t,4)*lt(t,6)*261.63+gte(t,6)*261.63)*t)"
        "+sin(2*PI*(lt(t,2)*329.63+gte(t,2)*lt(t,4)*293.66+gte(t,4)*lt(t,6)*329.63+gte(t,6)*349.23)*t)"
        "+sin(2*PI*(lt(t,2)*392.00+gte(t,2)*lt(t,4)*392.00+gte(t,4)*lt(t,6)*440.00+gte(t,6)*440.00)*t))"
        "':d=8.0:s=48000,highpass=f=55,lowpass=f=1800,volume=0.8",
        "upbeat",
        "bright warm marimba & Rhodes groove (8s loop, 120 BPM): energetic puzzle & shorts bed",
    ),
    "bg_tense": (
        "aevalsrc='"
        "st(0,mod(t,0.25));"
        "st(1,(1-exp(-100*ld(0)))*exp(-15*ld(0)));"
        "st(2,mod(floor(t*4),4));"
        "st(3,mod(t,1.0));"
        "st(4,(1-exp(-80*ld(3)))*exp(-7*ld(3))+0.6*gte(ld(3),0.25)*(1-exp(-80*(ld(3)-0.25)))*exp(-9*(ld(3)-0.25)));"
        "st(5,sin(PI*mod(t,2)/2));"
        "st(6,lt(t,2)*73.42+gte(t,2)*lt(t,4)*116.54+gte(t,4)*lt(t,6)*98.00+gte(t,6)*110.00);"
        "st(7,lt(t,2)*(eq(ld(2),0)*293.66+eq(ld(2),1)*349.23+eq(ld(2),2)*440.00+eq(ld(2),3)*349.23)"
        "+gte(t,2)*lt(t,4)*(eq(ld(2),0)*233.08+eq(ld(2),1)*293.66+eq(ld(2),2)*349.23+eq(ld(2),3)*293.66)"
        "+gte(t,4)*lt(t,6)*(eq(ld(2),0)*293.66+eq(ld(2),1)*349.23+eq(ld(2),2)*392.00+eq(ld(2),3)*349.23)"
        "+gte(t,6)*(eq(ld(2),0)*277.18+eq(ld(2),1)*329.63+eq(ld(2),2)*392.00+eq(ld(2),3)*329.63));"
        "0.22*ld(1)*(sin(2*PI*ld(7)*t)+0.14*sin(4*PI*ld(7)*t))"
        "+0.26*ld(4)*sin(2*PI*ld(6)*t)"
        "+0.065*ld(5)*(sin(2*PI*(lt(t,2)*146.83+gte(t,2)*lt(t,4)*174.61+gte(t,4)*lt(t,6)*146.83+gte(t,6)*164.81)*t)"
        "+sin(2*PI*(lt(t,2)*220.00+gte(t,2)*lt(t,4)*233.08+gte(t,4)*lt(t,6)*233.08+gte(t,6)*220.00)*t))"
        "':d=8.0:s=48000,highpass=f=45,lowpass=f=1450,volume=0.8",
        "tense",
        "sleek game-show suspense pulse in D minor (8s loop, 120 BPM): countdowns & hard puzzles",
    ),
    "bg_lofi": (
        "aevalsrc='"
        "st(0,mod(t,2.0));"
        "st(1,(1-exp(-18*ld(0)))*exp(-0.55*ld(0))*min(1,(2.0-ld(0))/0.12));"
        "st(2,mod(t,1.0));"
        "st(3,(1-exp(-120*ld(2)))*exp(-9*ld(2))*sin(2*PI*(78*ld(2)-22*ld(2)*ld(2))));"
        "st(4,1+0.07*sin(2*PI*3.0*t));"
        "st(5,lt(t,2)*87.31+gte(t,2)*lt(t,4)*82.41+gte(t,4)*lt(t,6)*73.42+gte(t,6)*65.41);"
        "st(6,lt(t,2)*220.00+gte(t,2)*lt(t,4)*196.00+gte(t,4)*lt(t,6)*174.61+gte(t,6)*196.00);"
        "st(7,lt(t,2)*261.63+gte(t,2)*lt(t,4)*246.94+gte(t,4)*lt(t,6)*220.00+gte(t,6)*246.94);"
        "st(8,lt(t,2)*329.63+gte(t,2)*lt(t,4)*293.66+gte(t,4)*lt(t,6)*261.63+gte(t,6)*329.63);"
        "0.16*ld(1)*ld(4)*(sin(2*PI*ld(6)*t)+sin(2*PI*ld(7)*t)+sin(2*PI*ld(8)*t)+0.16*sin(4*PI*ld(8)*t))"
        "+0.18*ld(1)*sin(2*PI*ld(5)*t)"
        "+0.20*ld(3)"
        "':d=8.0:s=48000,highpass=f=45,lowpass=f=1350,volume=0.85",
        "lofi",
        "warm mellow Rhodes maj7 chords with soft sub pulse (8s loop): chill & cozy puzzle bed",
    ),
    "bg_funny": (
        "aevalsrc='"
        "st(0,mod(t,0.25));"
        "st(1,(1-exp(-140*ld(0)))*exp(-16*ld(0)));"
        "st(2,mod(floor(t*4),4));"
        "st(3,mod(t,0.5));"
        "st(4,(1-exp(-90*ld(3)))*exp(-10*ld(3)));"
        "st(5,mod(floor(t*2),2));"
        "st(6,lt(t,2)*(eq(ld(5),0)*98.00+eq(ld(5),1)*146.83)"
        "+gte(t,2)*lt(t,4)*(eq(ld(5),0)*130.81+eq(ld(5),1)*196.00)"
        "+gte(t,4)*lt(t,6)*(eq(ld(5),0)*146.83+eq(ld(5),1)*220.00)"
        "+gte(t,6)*(eq(ld(5),0)*98.00+eq(ld(5),1)*146.83));"
        "st(7,lt(t,2)*(eq(ld(2),0)*392.00+eq(ld(2),1)*493.88+eq(ld(2),2)*587.33+eq(ld(2),3)*493.88)"
        "+gte(t,2)*lt(t,4)*(eq(ld(2),0)*523.25+eq(ld(2),1)*659.25+eq(ld(2),2)*392.00+eq(ld(2),3)*329.63)"
        "+gte(t,4)*lt(t,6)*(eq(ld(2),0)*440.00+eq(ld(2),1)*369.99+eq(ld(2),2)*293.66+eq(ld(2),3)*523.25)"
        "+gte(t,6)*(eq(ld(2),0)*493.88+eq(ld(2),1)*392.00+eq(ld(2),2)*587.33+eq(ld(2),3)*392.00));"
        "0.26*ld(1)*(sin(2*PI*ld(7)*t)+0.22*sin(4*PI*ld(7)*t))"
        "+0.24*ld(4)*(sin(2*PI*ld(6)*t)+0.15*sin(4*PI*ld(6)*t))"
        "':d=8.0:s=48000,highpass=f=60,lowpass=f=1800,volume=0.8",
        "funny",
        "playful sneaky pizzicato & bouncy xylophone groove (8s loop, 120 BPM): quirky & lighthearted bed",
    ),
}
_MOOD_WORDS = {
    "hype": ("hype", "trap", "drill", "phonk", "bass", "edm", "drop", "hard", "aggressive", "rage", "workout", "sport"),
    "upbeat": ("upbeat", "happy", "pop", "fun", "bright", "summer", "dance", "funk", "groove", "energetic"),
    "chill": ("chill", "calm", "relax", "ambient", "soft", "smooth", "acoustic", "mellow", "jazz"),
    "lofi": ("lofi", "lo-fi", "lo_fi", "study", "beats"),
    "dramatic": ("epic", "dramatic", "cinematic", "orchestral", "trailer", "heroic", "intense"),
    "tense": ("tense", "suspense", "dark", "horror", "creepy", "thriller", "mystery", "ominous"),
    "emotional": ("sad", "emotional", "piano", "melancholy", "heart", "touching", "nostalgic", "inspiring"),
    "funny": ("funny", "comedy", "goofy", "quirky", "silly", "cartoon", "meme", "sneaky", "clown"),
}


# ---------------------------------------------------------------- listening to a sound
def analyse(path: str | Path) -> dict[str, Any]:
    """Measure a sound: length, loudness, brightness, how fast it hits, whether it builds, and (music) tempo."""
    proc = subprocess.run([ffmpeg(), "-v", "error", "-t", "150", "-i", str(path), "-vn", "-ac", "1", "-ar", "11025",
                           "-f", "s16le", "-"], capture_output=True, creationflags=NO_WINDOW)
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if len(pcm) < 200:
        return {"dur": 0.0}
    sr = 11025
    from .probe import probe

    try:
        dur = float(probe(path)["duration"]) or len(pcm) / sr
    except Exception:  # noqa: BLE001
        dur = len(pcm) / sr
    hop = 256
    n = len(pcm) // hop
    env = np.sqrt((pcm[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) if n else np.array([0.0])
    peak_i = int(env.argmax())
    rms = float(np.sqrt((pcm ** 2).mean()))
    spec = np.abs(np.fft.rfft(pcm[:sr * 20] * np.hanning(min(len(pcm), sr * 20))))
    freqs = np.fft.rfftfreq(min(len(pcm), sr * 20), 1 / sr)
    centroid = float((spec * freqs).sum() / max(1e-9, spec.sum()))
    half = max(1, n // 2)
    build = float(env[half:].mean() / max(1e-6, env[:half].mean())) if n > 3 else 1.0
    out = {"dur": round(dur, 2), "loud_db": round(20 * np.log10(max(rms, 1e-6)), 1), "bright_hz": int(centroid),
           "attack": round(peak_i * hop / sr, 2), "build": round(build, 2)}
    if dur > 12 and n > 200:                                    # tempo from the rhythm of the energy
        flux = np.maximum(0, np.diff(env, prepend=env[0]))
        flux = flux - flux.mean()
        ac = np.correlate(flux[:4000], flux[:4000], mode="full")[len(flux[:4000]) - 1:]
        fps = sr / hop
        lo, hi = int(fps * 60 / 180), int(fps * 60 / 60)
        if hi < len(ac) and ac[lo:hi].max() > 0:
            lag = lo + int(ac[lo:hi].argmax())
            out["bpm"] = int(round(60 * fps / lag))
        out["energy"] = "high" if rms > 0.16 else "medium" if rms > 0.07 else "low"
    return out


def auto_describe(name: str, kind: str, f: dict[str, Any]) -> tuple[str, str]:
    """(what it's for, mood) from the file name and the measurements. A starting point: edit it or let a model."""
    words = re.sub(r"[_\-.]+", " ", name).strip()
    low = words.lower()
    mood = next((m for m, keys in _MOOD_WORDS.items() if any(k in low for k in keys)), "")
    if kind == "music":
        bpm, energy = f.get("bpm"), f.get("energy", "medium")
        if not mood:
            mood = "hype" if (bpm or 0) >= 125 and energy == "high" else "upbeat" if (bpm or 0) >= 105 else \
                "chill" if energy == "low" else "dramatic" if energy == "high" else "upbeat"
        return (f"{words}: {energy}-energy {mood} track" + (f", about {bpm} BPM" if bpm else "") +
                f", {int(f.get('dur', 0) // 60)}:{int(f.get('dur', 0) % 60):02d} long"), mood
    dur, attack, build, bright = f.get("dur", 0), f.get("attack", 0), f.get("build", 1), f.get("bright_hz", 1500)
    tone = "bright" if bright > 2600 else "deep" if bright < 700 else "mid"
    if dur <= 0.35:
        shape = f"very short {tone} hit: punctuate a word, a cut or text popping in"
    elif build > 1.8 and attack > dur * 0.55:
        shape = f"{dur:.1f}s {tone} build that swells to its end: place it just BEFORE a reveal or a cut"
    elif attack < 0.12:
        shape = f"{dur:.1f}s {tone} hit that lands at once: put it ON an impact, a punchline or a hard cut"
    else:
        shape = f"{dur:.1f}s {tone} sound: a transition or a background accent"
    return f"{words}: {shape}", mood


# ---------------------------------------------------------------- the index
def _load() -> dict[str, dict[str, Any]]:
    return (store.read_json(INDEX, {}) or {}).get("sounds", {})


def _removed() -> set[str]:
    """Built-in sounds the user removed (in the Sounds tab, or by deleting the file): never made again."""
    return {str(n) for n in ((store.read_json(INDEX, {}) or {}).get("removed") or [])}


def _save(sounds: dict[str, dict[str, Any]], removed: set[str] | None = None) -> None:
    store.write_json(INDEX, {"sounds": sounds, "removed": sorted(_removed() if removed is None else removed)})


def _builtin_file(name: str) -> Path | None:
    if name in GENERATED:
        return SFX_DIR / f"{name}.wav"
    if name in GENERATED_MUSIC:
        return MUSIC_DIR / f"{name}.wav"
    return None


def _note_deleted() -> set[str]:
    """A built-in that was made before and whose file is gone was deleted by the user: it joins the removed
    list instead of being re-made on every start. Returns the removed list."""
    sounds, removed = _load(), _removed()
    gone = set()
    for name, e in sounds.items():
        own = _builtin_file(name)
        if e.get("builtin") and own is not None and not own.exists() and not Path(e["path"]).exists():
            gone.add(name)
    if gone:
        for name in gone:
            sounds.pop(name, None)
        removed |= gone
        _save(sounds, removed)
    return removed


def _slug(text: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:36] or "sound"
    name, k = base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    return name


def ensure_music(skip: set[str] | None = None) -> None:
    with _lock:
        skip = _note_deleted() if skip is None else skip
        MUSIC_DIR.mkdir(parents=True, exist_ok=True)
        for name, (src, _mood, _desc) in GENERATED_MUSIC.items():
            f = MUSIC_DIR / f"{name}.wav"
            if name not in skip and not f.exists():
                run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", src, "-ar", "48000", "-ac", "2", str(f)])


def ensure_sfx(skip: set[str] | None = None) -> None:
    """Make the built-in sounds that don't exist yet, except the ones the user removed."""
    with _lock:
        skip = _note_deleted() if skip is None else skip
        SFX_DIR.mkdir(parents=True, exist_ok=True)
        for name, (src, _desc) in GENERATED.items():
            f = SFX_DIR / f"{name}.wav"
            if name not in skip and not f.exists():
                run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", src, "-ar", "48000", "-ac", "2", str(f)])
        ensure_music(skip)


def _entry(path: Path, kind: str, name: str, **more: Any) -> dict[str, Any]:
    feats = analyse(path)
    desc, mood = auto_describe(path.stem, kind, feats)
    return {"name": name, "path": str(path), "kind": kind, "desc": desc, "mood": mood if kind == "music" else "",
            "dur": feats.get("dur", 0.0), "bpm": feats.get("bpm"), "energy": feats.get("energy", ""),
            "volume": 0.18 if kind == "music" else 0.7, "license": "", "builtin": False, "auto_desc": True,
            "added": store.now(), **more}


_sync_cache: dict[str, dict[str, Any]] | None = None
_sync_sig: tuple[float, float, float] | None = None


def _dir_sig() -> tuple[float, float, float]:
    def mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    return (mtime(SFX_DIR), mtime(MUSIC_DIR), mtime(INDEX))


def invalidate_cache() -> None:
    global _sync_cache, _sync_sig
    with _lock:
        _sync_cache = None
        _sync_sig = None


def sync(force: bool = False) -> dict[str, dict[str, Any]]:
    """Bring the index in line with the folders: cached by folder/index mtime so lookups are instant."""
    global _sync_cache, _sync_sig
    with _lock:
        if not force and _sync_cache is not None and _dir_sig() == _sync_sig:
            return _sync_cache
        removed = _note_deleted()
        ensure_sfx(removed)
        sounds = _load()
        changed = False
        builtin_names = set(GENERATED) | set(GENERATED_MUSIC)
        for name, e in list(sounds.items()):
            if not Path(e["path"]).exists():
                sounds.pop(name)
                changed = True
                continue
            own = _builtin_file(name)
            if e.get("builtin") and (own is None or Path(e["path"]).name.lower() != own.name.lower()):
                # A file of the user's that shares a built-in's name (click.mp3) is theirs, not the built-in.
                sounds.pop(name)
                slug = _slug(Path(e["path"]).stem, set(sounds) | builtin_names)
                sounds[slug] = _entry(Path(e["path"]), e["kind"], slug)
                changed = True
        known = {str(Path(e["path"])).lower() for e in sounds.values()}
        for folder, kind in ((SFX_DIR, "sfx"), (MUSIC_DIR, "music")):
            folder.mkdir(parents=True, exist_ok=True)
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() not in AUDIO_EXTS or str(f).lower() in known:
                    continue
                own = _builtin_file(f.stem)
                if own is not None and f.name.lower() != own.name.lower():
                    own = None                  # same name as a built-in, but the user's own file
                if own is not None and f.stem in removed:
                    removed.discard(f.stem)     # the user put the built-in's file back by hand
                if kind == "sfx" and own is not None and f.stem in GENERATED:
                    sounds[f.stem] = {"name": f.stem, "path": str(f), "kind": "sfx", "desc": GENERATED[f.stem][1],
                                      "mood": "", "dur": 0.0, "bpm": None, "energy": "", "volume": 0.7,
                                      "license": "made by this app", "builtin": True, "auto_desc": False, "added": store.now()}
                elif kind == "music" and own is not None and f.stem in GENERATED_MUSIC:
                    _src, mood, desc = GENERATED_MUSIC[f.stem]
                    sounds[f.stem] = {"name": f.stem, "path": str(f), "kind": "music", "desc": desc,
                                      "mood": mood, "dur": 8.0, "bpm": 90 if mood == "lofi" else 120,
                                      "energy": "low" if mood == "lofi" else "medium", "volume": 0.18,
                                      "license": "made by this app", "builtin": True, "auto_desc": False, "added": store.now()}
                else:
                    slug = _slug(f.stem, set(sounds) | builtin_names)
                    sounds[slug] = _entry(f, kind, slug)
                changed = True
        if changed:
            _save(sounds, removed)
        _sync_cache = sounds
        _sync_sig = _dir_sig()
        return sounds


def all_sounds() -> list[dict[str, Any]]:
    return sorted(sync().values(), key=lambda e: (e["kind"], e.get("builtin", False), e["name"]))


def import_sound(path: str, kind: str | None = None) -> dict[str, Any]:
    """Copy an audio file into the library. kind: 'sfx' or 'music' (guessed from its length if not given)."""
    src = Path(path)
    if src.suffix.lower() not in AUDIO_EXTS:
        raise ValueError(f"{src.name} isn't an audio file this app reads ({', '.join(sorted(AUDIO_EXTS))})")
    with _lock:
        sounds = sync()
        from .probe import probe

        dur = float(probe(src).get("duration") or 0)
        kind = kind if kind in ("sfx", "music") else ("music" if dur > 15 else "sfx")
        folder = MUSIC_DIR if kind == "music" else SFX_DIR
        dst = folder / src.name
        k = 2
        while dst.exists() and dst.resolve() != src.resolve():
            dst = folder / f"{src.stem}_{k}{src.suffix}"
            k += 1
        if dst.resolve() != src.resolve():
            shutil.copy2(src, dst)
        name = _slug(src.stem, set(sounds))
        sounds[name] = _entry(dst, kind, name)
        _save(sounds)
        return sounds[name]


def update_sound(name: str, **fields: Any) -> dict[str, Any]:
    with _lock:
        sounds = sync()
        if name not in sounds:
            raise KeyError(name)
        e = sounds[name]
        new_name = fields.pop("new_name", None)
        kind = fields.get("kind")
        if kind in ("sfx", "music") and kind != e["kind"] and not e.get("builtin"):
            folder = MUSIC_DIR if kind == "music" else SFX_DIR
            src_p = Path(e["path"])
            dst = folder / src_p.name
            k = 2
            while dst.exists() and dst.resolve() != src_p.resolve():
                dst = folder / f"{src_p.stem}_{k}{src_p.suffix}"
                k += 1
            shutil.move(str(src_p), str(dst))
            e["path"] = str(dst)
        if "desc" in fields and fields["desc"] != e.get("desc"):
            e["auto_desc"] = False
        e.update({k: v for k, v in fields.items() if k in ("desc", "mood", "volume", "license", "kind", "bpm", "auto_desc")})
        if new_name and new_name != name and not e.get("builtin"):
            new_name = _slug(new_name, set(sounds) - {name})
            sounds[new_name] = sounds.pop(name)
            e["name"] = new_name
        _save(sounds)
        invalidate_cache()
        return e


def remove_sound(name: str) -> None:
    with _lock:
        sounds = sync()
        e = sounds.get(name)
        if not e:
            return
        removed = _removed()
        if e.get("builtin"):
            removed.add(name)           # stays gone until "Restore built-ins"
        Path(e["path"]).unlink(missing_ok=True)
        sounds.pop(name)
        _save(sounds, removed)
        invalidate_cache()


def removed_builtins() -> list[str]:
    return sorted(_removed() & (set(GENERATED) | set(GENERATED_MUSIC)))


def restore_builtins() -> int:
    """Bring back every built-in sound that was removed. Returns how many came back."""
    with _lock:
        n = len(removed_builtins())
        _save(_load(), set())
        invalidate_cache()
        sync(force=True)
        return n


# ---------------------------------------------------------------- what the rest of the app asks for
def sfx_list() -> list[dict[str, Any]]:
    return [e for e in all_sounds() if e["kind"] == "sfx"]


def music_tracks() -> list[dict[str, Any]]:
    return [dict(e, title=e["name"]) for e in all_sounds() if e["kind"] == "music"]


# A built-in the user removed -> words to look for in the names of their own sounds, best match first.
_SWOOSH = ("woosh", "whoosh", "swoosh", "swish", "swipe", "sweep")
_HIT = ("boom", "thud", "impact", "slam", "bass")
_STAND_INS: dict[str, tuple[str, ...]] = {
    "whoosh": _SWOOSH, "swish": _SWOOSH, "zoom_swoosh": (*_SWOOSH, "zoom"),
    "boom": _HIT, "impact": ("impact", *_HIT), "vine_thud": ("vine", "thud", *_HIT), "bass_drop": ("bass", "drop", "boom"),
    "pop": ("pop", "click", "tap", "blop", "bubble"), "click": ("click", "tap", "pop"), "tick": ("tick", "clock"),
    "ding": ("ding", "bell", "chime", "ping"), "notify": ("notif", "bell", "ding", "ping", "message"),
    "reveal_chime": ("chime", "ding", "bell", "sparkle", "magic"), "sparkle": ("sparkle", "magic", "shine", "chime"),
    "shutter": ("shutter", "camera", "flash", "snap"), "record_scratch": ("scratch", "record"),
    "glitch": ("glitch", "static", "error"), "riser": ("riser", "swell", "build"),
    "time_up": ("buzzer", "alarm", "horn", "gong"), "countdown_beep": ("beep", "countdown"),
    "dino_squeak": ("squeak", "chirp"), "fanfare": ("fanfare", "victory", "tada", "cheer"),
}


def is_removed(name: str) -> bool:
    """True for a built-in sound the user removed."""
    return name in _removed()


def _stand_in(name: str, sounds: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """One of the user's own effects to play where a missing sound was asked for (whoosh -> their "Woosh.mp3")."""
    mine = [e for e in sounds.values() if e["kind"] == "sfx" and not e.get("builtin")]
    if not mine:
        return None
    for word in _STAND_INS.get(name, ()):
        for e in sorted(mine, key=lambda e: e["name"]):
            if word in f'{e["name"]} {Path(e["path"]).stem}'.lower():
                return e
    import difflib

    close = difflib.get_close_matches(name, [e["name"] for e in mine], n=1, cutoff=0.8)
    return next((e for e in mine if e["name"] == close[0]), None) if close else None


def sound(name: str) -> dict[str, Any] | None:
    sounds = sync()
    if name in sounds:
        return sounds[name]
    low = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    hit = next((e for k, e in sounds.items() if k == low or Path(e["path"]).stem.lower() == (name or "").lower()), None)
    return hit or (_stand_in(low, sounds) if low else None)


def sfx_path(name: str) -> Path | None:
    e = sound(name)
    return Path(e["path"]) if e else None


def _catalog(items: list[dict[str, Any]], limit_chars: int, music: bool) -> str:
    """The user's own sounds first, then built-ins, cut to fit the model's context."""
    out, used = [], 0
    for e in sorted(items, key=lambda e: e.get("builtin", False)):
        extra = f", {e['mood']}" + (f", {e['bpm']} BPM" if e.get("bpm") else "") if music else ""
        line = f'"{e["name"]}" ({(e.get("desc") or "sound")[:110]}{extra})'
        if used + len(line) > limit_chars and out:
            out.append(f"... and {len(items) - len(out)} more")
            break
        out.append(line)
        used += len(line) + 2
    return ", ".join(out)


def sfx_catalog(limit_chars: int = 2600) -> str:
    return _catalog(sfx_list(), limit_chars, False) or '"none"'


def music_catalog(limit_chars: int = 1600) -> str:
    return _catalog(music_tracks(), limit_chars, True)


def available_moods() -> list[str]:
    return sorted({t["mood"] for t in music_tracks() if t.get("mood")})


def pick_track(mood_or_name: str | None, seed: str = "") -> dict[str, Any] | None:
    """A track by its name, or any track of a mood."""
    if not mood_or_name or mood_or_name == "none":
        return None
    e = sound(mood_or_name)
    if e and e["kind"] == "music":
        return dict(e, title=e["name"])
    pool = [t for t in music_tracks() if t.get("mood") == mood_or_name]
    return random.Random(seed).choice(pool) if pool else None
