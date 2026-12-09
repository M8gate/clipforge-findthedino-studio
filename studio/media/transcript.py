"""Word-timed transcripts: from YouTube captions (json3) when present, else faster-whisper.

Shape: {"source": ..., "language": ..., "duration": ...,
        "segments": [{"start", "end", "text", "words": [{"w", "s", "e"}]}]}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------- building
def from_json3(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    words: list[dict[str, Any]] = []
    for ev in data.get("events", []):
        segs = ev.get("segs") or []
        t0 = ev.get("tStartMs", 0) / 1000
        t_end = t0 + ev.get("dDurationMs", 0) / 1000
        timed = [(t0 + s.get("tOffsetMs", 0) / 1000, s.get("utf8", "")) for s in segs]
        timed = [(t, txt) for t, txt in timed if txt.strip()]
        for i, (t, txt) in enumerate(timed):
            nxt = timed[i + 1][0] if i + 1 < len(timed) else t_end
            tokens = txt.split()
            span = max(nxt - t, 0.05 * len(tokens))
            for k, tok in enumerate(tokens):  # manual captions put a whole line in one seg
                s = t + span * k / len(tokens)
                words.append({"w": tok, "s": round(s, 3), "e": round(s + span / len(tokens), 3)})
    return _clean(words)


def word_timed(path: Path) -> bool:
    """Does this caption file time every word (YouTube's automatic captions), or only whole lines (captions
    someone typed)? Line-timed captions can't drive word-by-word captions or pause removal."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    segs = tokens = 0
    for ev in data.get("events", []):
        for sg in ev.get("segs") or []:
            n = len((sg.get("utf8") or "").split())
            if n:
                segs += 1
                tokens += n
    return segs >= 5 and tokens / segs <= 1.6


_GPU_FAILED = False
_CUDA_PATHS_ADDED = False
_WHISPER_CACHE: dict[tuple[str, str, str], Any] = {}


def _add_cuda_dlls() -> None:
    """Make the pip-installed CUDA libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12) findable on Windows."""
    global _CUDA_PATHS_ADDED
    if _CUDA_PATHS_ADDED:
        return
    _CUDA_PATHS_ADDED = True
    import os
    import sys

    for sp in sys.path:
        root = Path(sp) / "nvidia"
        if not root.is_dir():
            continue
        for bin_dir in root.glob("*/bin"):
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def from_whisper(media: Path, model_name: str, language: str | None,
                 log: Callable[[str], None]) -> tuple[list[dict[str, Any]], str]:
    from ..jobs import Cancelled

    _add_cuda_dlls()
    from faster_whisper import WhisperModel

    def run(device: str, compute_type: str):
        key = (model_name, device, compute_type)
        model = _WHISPER_CACHE.get(key)
        if model is None:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            if len(_WHISPER_CACHE) >= 2:
                _WHISPER_CACHE.clear()
            _WHISPER_CACHE[key] = model

        def once(sensitive: bool):
            extra = {"vad_parameters": {"threshold": 0.15, "min_silence_duration_ms": 300}, "temperature": 0.0,
                     "beam_size": 5, "condition_on_previous_text": False} if sensitive else {}
            segments, info = model.transcribe(str(media), word_timestamps=True, vad_filter=True,
                                              language=language or None, **extra)
            words, last = [], -10
            for seg in segments:  # decoding is lazy: GPU errors surface here, so keep it inside run()
                if sensitive and seg.no_speech_prob > 0.6:  # what Whisper itself thinks is noise, not speech
                    continue
                for w in seg.words or []:
                    text = re.sub(r"(\w)\1{5,}", lambda m: m.group(1) * 5, w.word.strip())  # "AHHHHHHHHH..." -> "AHHHHH"
                    words.append({"w": text, "s": round(w.start, 3), "e": round(w.end, 3)})
                pct = int(100 * seg.end / max(info.duration, 1))
                if pct >= last + 10:
                    last = pct
                    log(f"transcribing {pct}%")
            return _clean(words), info.language

        words, lang = once(False)
        if not words:  # the voice filter drops speech shouted over loud game audio or music
            log("the voice filter heard no speech (talking over loud game audio or music?); listening again more closely")
            words, lang = once(True)
        return words, lang

    global _GPU_FAILED
    log(f"loading whisper model '{model_name}' (first use downloads it)")
    if not _GPU_FAILED:
        try:
            return run("auto", "default")
        except Cancelled:
            raise
        except Exception as e:  # GPU present but CUDA libs missing, etc.
            # remember it: a second CUDA attempt in the same process can hang instead of failing
            _GPU_FAILED = True
            _WHISPER_CACHE.pop((model_name, "auto", "default"), None)
            log(f"GPU transcription unavailable ({e}); using CPU from now on")
    return run("cpu", "int8")


def _clean(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    words = sorted((w for w in words if w["w"]), key=lambda w: w["s"])
    out: list[dict[str, Any]] = []
    for w in words:
        if out and abs(out[-1]["s"] - w["s"]) < 0.01 and out[-1]["w"] == w["w"]:
            continue
        out.append(dict(w))
    for a, b in zip(out, out[1:]):
        a["e"] = min(a["e"], b["s"]) if b["s"] > a["s"] else a["e"]
        a["e"] = max(a["e"], a["s"] + 0.05)
    return out


def segment(words: list[dict[str, Any]], max_dur: float = 12.0, gap: float = 0.9) -> list[dict[str, Any]]:
    segs, cur = [], []

    def flush():
        if cur:
            segs.append({"start": cur[0]["s"], "end": cur[-1]["e"],
                         "text": " ".join(w["w"] for w in cur), "words": list(cur)})
            cur.clear()

    for w in words:
        if cur and (w["s"] - cur[-1]["e"] > gap or w["s"] - cur[0]["s"] > max_dur):
            flush()
        cur.append(w)
        if w["w"][-1:] in ".?!" and w["e"] - cur[0]["s"] > 2.0:
            flush()
    flush()
    return segs


def build(project_dir: Path, media: Path, whisper_model: str, language: str | None,
          log: Callable[[str], None]) -> dict[str, Any]:
    subs = sorted(project_dir.glob("source*.json3"), key=lambda p: ("orig" in p.name, p.name))
    words, source, lang = [], "", language
    for sub in subs:
        if not word_timed(sub):
            log(f"{sub.name} times whole lines, not words: using Whisper for accurate word timing")
            continue
        try:
            words = from_json3(sub)
        except (json.JSONDecodeError, OSError) as e:
            log(f"could not read {sub.name}: {e}")
            continue
        if words:
            source = f"youtube captions ({sub.name})"
            break
    if not words:
        log("transcribing with Whisper")
        words, lang = from_whisper(media, whisper_model, language, log)
        source = f"whisper {whisper_model}"
    if not words:
        raise RuntimeError("the transcript is empty (no speech found)")
    t = {"source": source, "language": lang, "duration": words[-1]["e"], "segments": segment(words)}
    (project_dir / "transcript.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    log(f"transcript ready: {len(words)} words from {source}")
    return t


_TAG = re.compile(r"^[\[(♪].*[\])♪]$|^♪+$")


def is_tag(word: str) -> bool:
    """A caption marker like [music], [singing], (laughs) or ♪: a sound, not something said."""
    return bool(_TAG.match(word.strip()))


def speech(t: dict[str, Any]) -> dict[str, Any]:
    """How much real speech a transcript holds. "thin" = too little for a transcript-only read of the video
    (a song, music with a few words, a mostly silent clip)."""
    words = all_words(t)
    tags = sum(is_tag(w["w"]) for w in words)
    said = len(words) - tags
    dur = float(t.get("duration") or (words[-1]["e"] if words else 0) or 1)
    music = tags >= 3 and tags >= 0.04 * max(1, len(words))
    return {"words": said, "tags": tags, "per_second": round(said / dur, 2), "music": music,
            "thin": music or said / dur < 1.0}


# ---------------------------------------------------------------- reading
def load(project_dir: Path) -> dict[str, Any]:
    path = project_dir / "transcript.json"
    if not path.exists():
        raise RuntimeError("no transcript yet: run ingest first")
    return json.loads(path.read_text(encoding="utf-8"))


def all_words(t: dict[str, Any]) -> list[dict[str, Any]]:
    return [w for s in t["segments"] for w in s["words"]]


def lines(segments: list[dict[str, Any]], energy: Any = None) -> str:
    """Format transcript lines, optionally tagging high-energy audio peaks so Scout hears excitement/reactions."""
    out = []
    n_e = len(energy) if energy is not None else 0
    for s in segments:
        tag = ""
        if n_e:
            a = max(0, min(n_e - 1, int(s["start"])))
            b = max(a + 1, min(n_e, int(s["end"]) + 1))
            peak = float(energy[a:b].max()) if b > a else 0.0
            if peak >= 0.92:
                tag = " [PEAK AUDIO]"
            elif peak >= 0.72:
                tag = " [HIGH ENERGY]"
        out.append(f"[{s['start']:.1f}-{s['end']:.1f}]{tag} {s['text']}")
    return "\n".join(out)


def text_between(t: dict[str, Any], start: float, end: float) -> str:
    # same rule as the captions and the audio cut: a word is in the clip if it starts before the end
    return " ".join(w["w"] for w in all_words(t) if start - 0.05 <= w["s"] < end)


def timed_words(t: dict[str, Any], start: float, end: float) -> str:
    return " ".join(f"({w['s']:.2f}) {w['w']}" for w in all_words(t) if start <= w["s"] <= end)


def windows(segments: list[dict[str, Any]], max_chars: int, overlap_segs: int = 3) -> list[list[dict[str, Any]]]:
    """Split the transcript into chunks that fit a model's context budget."""
    out, cur, size = [], [], 0
    for s in segments:
        n = len(s["text"]) + 16
        if cur and size + n > max_chars:
            out.append(cur)
            cur = cur[-overlap_segs:]
            size = sum(len(x["text"]) + 16 for x in cur)
        cur.append(s)
        size += n
    if cur:
        out.append(cur)
    return out


def sample(segments: list[dict[str, Any]], max_chars: int) -> tuple[list[dict[str, Any]], bool]:
    """Evenly sample segments to fit max_chars; returns (segments, was_sampled)."""
    total = sum(len(s["text"]) + 16 for s in segments)
    if total <= max_chars:
        return segments, False
    step = total / max_chars
    picked, acc = [], 0.0
    for i, s in enumerate(segments):
        if i >= acc:
            picked.append(s)
            acc += step
    return picked, True


_SENTENCE_END = (".", "?", "!", '."', '?"', '!"')


def _ends_sentence(words: list[dict[str, Any]], i: int, pause: float = 0.7) -> bool:
    """A word ends a sentence if it carries end punctuation, or (for unpunctuated captions) a clear pause follows."""
    if i >= len(words) - 1:
        return True
    w = words[i]["w"]
    if w.endswith(_SENTENCE_END):
        return True
    has_punct = any(x["w"].endswith(_SENTENCE_END) for x in words[max(0, i - 60): i + 60])
    return not has_punct and words[i + 1]["s"] - words[i]["e"] >= pause


_JOINERS = {"but", "and", "so", "or", "because", "cause", "then", "though", "although", "which", "that", "nor",
            "yet", "plus", "also"}


def fit_sentences(t: dict[str, Any], start: float, end: float, min_len: float, max_len: float,
                  max_back: float = 4.0) -> tuple[float, float, str]:
    """Snap a clip so it starts at a sentence start and ends on a complete sentence.

    The end moves forward to the next sentence end if that stays within max_len; otherwise back
    to the previous one if that keeps min_len; otherwise it stays on the nearest word.
    Returns (start, end, note) where note says what moved, for the log.
    """
    words = all_words(t)
    if not words:
        return start, end, ""
    notes = []
    i = next((k for k, w in enumerate(words) if w["s"] >= start - 0.3), None)
    if i is None:
        return start, end, ""
    # Starts may open on any clause break (sentence end, comma, pause): trimming "That guy," before a name is a
    # legitimate hook choice. Only a start in the middle of a clause is backed up (bounded, so the hook stays first).
    def clause_break(k: int) -> bool:
        return _ends_sentence(words, k) or words[k]["w"].endswith((",", ";", ":", "—", "-")) or \
            (k + 1 < len(words) and words[k + 1]["s"] - words[k]["e"] >= 0.5)

    def start_ok(k: int) -> bool:
        """A clip may open here: after a sentence end, or after a comma/pause unless the word is a joiner
        ("but", "and", "so"...), which would open the clip on half a thought."""
        if k == 0 or _ends_sentence(words, k - 1):
            return True
        return clause_break(k - 1) and words[k]["w"].lower().strip(",.!?\"'") not in _JOINERS

    k = i
    while k > 0 and not start_ok(k) and words[i]["s"] - words[k - 1]["s"] <= max_back:
        k -= 1
    if not start_ok(k):
        # the thought began too far back: rather than open on the tail of someone else's sentence ("began. I mean")
        # or on a joiner, move forward to the next good opening (bounded, so the hook stays near the front)
        fwd = next((f for f in range(i + 1, len(words)) if start_ok(f) or words[f]["s"] - words[i]["s"] > max_back),
                   None)
        if fwd is not None and start_ok(fwd) and words[fwd]["s"] - words[i]["s"] <= max_back:
            notes.append(f"start moved forward {words[fwd]['s'] - words[i]['s']:.1f}s to a sentence start")
            i = fwd
        k = i
    if k != i:
        notes.append(f"start moved back {words[i]['s'] - words[k]['s']:.1f}s to the start of the clause")
        i = k
    s0 = words[i]["s"]
    cands = [k for k, w in enumerate(words) if w["e"] <= end + 0.3 and k >= i]
    j = cands[-1] if cands else i
    if not _ends_sentence(words, j):
        fwd = next((k for k in range(j + 1, len(words)) if words[k]["e"] - s0 > max_len or _ends_sentence(words, k)), None)
        if fwd is not None and words[fwd]["e"] - s0 <= max_len and _ends_sentence(words, fwd):
            notes.append(f"end extended {words[fwd]['e'] - words[j]['e']:.1f}s to finish the sentence")
            j = fwd
        else:
            back = next((k for k in range(j - 1, i - 1, -1) if _ends_sentence(words, k)), None)
            if back is not None and words[back]["e"] - s0 >= min_len:
                notes.append(f"end pulled back {words[j]['e'] - words[back]['e']:.1f}s to the last complete sentence")
                j = back
            else:
                notes.append("could not reach a sentence end within the length limits")
    # stay inside max_len even if the model overshot: drop whole sentences from the end
    while words[j]["e"] - s0 > max_len:
        back = next((k for k in range(j - 1, i - 1, -1) if _ends_sentence(words, k)), None)
        if back is None:
            break
        notes.append("end pulled back to fit the maximum length")
        j = back
    nxt = words[j + 1]["s"] if j + 1 < len(words) else words[j]["e"] + 1
    # a little breathing room after the last word, but never into the next word: when words run together, a cut
    # past the next word's start leaves its first syllable ("It", "But") on the end of the clip
    out_end = min(words[j]["e"] + 0.35, max(words[j]["e"], nxt - 0.03))
    return max(0.0, round(s0 - 0.12, 2)), round(out_end, 2), "; ".join(notes)


def snap(t: dict[str, Any], start: float, end: float) -> tuple[float, float]:
    """Move cut points onto word boundaries, with a little breathing room."""
    words = all_words(t)
    if not words:
        return start, end
    first = next((w for w in words if w["s"] >= start - 0.3), None)
    if first is None:
        return start, end
    lasts = [w for w in words if w["e"] <= end + 0.3 and w["s"] >= first["s"]]
    last = lasts[-1] if lasts else first
    return max(0.0, round(first["s"] - 0.12, 2)), round(last["e"] + 0.3, 2)
