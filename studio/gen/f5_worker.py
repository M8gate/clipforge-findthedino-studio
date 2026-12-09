"""F5-TTS worker. Run by the Python environment that has F5-TTS installed (not the app's own):

    <f5 env>\\Scripts\\python.exe f5_worker.py

It loads the model once, then reads one JSON request per line on stdin and answers one JSON line each:

    {"ref": "voice.wav", "ref_text": "words in the sample", "text": "line to say", "out": "line.wav", "speed": 1.0}
    -> {"ok": true, "seconds": 4.2}   or   {"ok": false, "error": "..."}

This file imports nothing from the app, so it runs in any environment that has f5_tts. Everything stays on
this PC. Line endings: F5 normally fills exactly the time it estimates for a line, which clips the last word,
so each line gets a little extra time and a short fade (the approach worked out in the Teddy project).
"""
import json
import os
import sys

proto = os.fdopen(os.dup(1), "w", encoding="utf-8")       # the answer channel
os.dup2(2, 1)                                             # anything a library prints goes to stderr instead
sys.stdout = sys.stderr


def say(obj):
    proto.write(json.dumps(obj) + "\n")
    proto.flush()


def main():
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from f5_tts.api import F5TTS
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text

        tts = F5TTS()
    except Exception as e:  # noqa: BLE001
        say({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return 1
    quiet = lambda *a, **k: None  # noqa: E731
    refs = {}
    say({"ready": True, "device": str(getattr(tts, "device", "")),
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("quit"):
                break
            ref, ref_text, text = req["ref"], req["ref_text"], req["text"].strip()
            speed = max(0.6, min(1.6, float(req.get("speed") or 1.0)))
            if not text:
                raise ValueError("there is nothing to say")
            if ref not in refs:                                # measure the sample once: seconds per character
                path, clean = preprocess_ref_audio_text(ref, ref_text, show_info=quiet)
                secs = sf.info(path).duration
                refs[ref] = (secs, secs / max(1, len(clean.encode("utf-8"))))
            ref_sec, per_byte = refs[ref]
            want = per_byte * len(text.encode("utf-8")) / speed
            if want <= 20:                                     # one pass, with room for the last word
                wav, sr, _ = tts.infer(ref, ref_text, text, show_info=quiet, progress=None, seed=int(req.get("seed") or 7),
                                       fix_duration=ref_sec + want + 0.3)
            else:                                              # a long line: let F5 split it into sentences
                wav, sr, _ = tts.infer(ref, ref_text, text, show_info=quiet, progress=None, seed=int(req.get("seed") or 7),
                                       speed=speed)
            wav = np.asarray(wav, dtype=np.float32).copy()
            n = min(len(wav), int(0.04 * sr))
            if n:
                wav[len(wav) - n:] *= np.linspace(1, 0, n)
            wav = np.concatenate([wav, np.zeros(int(0.25 * sr), wav.dtype)])
            sf.write(req["out"], np.clip(wav, -1, 1), sr, subtype="PCM_16")
            say({"ok": True, "seconds": round(len(wav) / sr, 3)})
        except Exception as e:  # noqa: BLE001 - report, keep serving
            say({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
