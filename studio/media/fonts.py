"""Fonts: every font installed on this PC, fonts you import, and an optional open-licence font pack.

Imported and downloaded fonts live in data/fonts and are loaded at start-up (no install needed)."""
from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from ..config import DATA

FONT_DIR = DATA / "fonts"
FONT_EXTS = {".ttf", ".otf", ".ttc"}
_G = "https://github.com/google/fonts/raw/main/"

# Open-licence display fonts that suit short-form video. Downloaded only when you click Get in the Fonts manager.
FONT_PACK: list[dict[str, str]] = [
    {"family": "Anton", "file": "Anton-Regular.ttf", "url": _G + "ofl/anton/Anton-Regular.ttf", "vibe": "tall, loud headline", "license": "OFL"},
    {"family": "Bebas Neue", "file": "BebasNeue-Regular.ttf", "url": _G + "ofl/bebasneue/BebasNeue-Regular.ttf", "vibe": "clean all-caps", "license": "OFL"},
    {"family": "Bangers", "file": "Bangers-Regular.ttf", "url": _G + "ofl/bangers/Bangers-Regular.ttf", "vibe": "comic-book punch", "license": "OFL"},
    {"family": "Luckiest Guy", "file": "LuckiestGuy-Regular.ttf", "url": _G + "apache/luckiestguy/LuckiestGuy-Regular.ttf", "vibe": "chunky cartoon", "license": "Apache 2.0"},
    {"family": "Poppins", "file": "Poppins-Black.ttf", "url": _G + "ofl/poppins/Poppins-Black.ttf", "vibe": "modern geometric (Black)", "license": "OFL"},
    {"family": "Poppins", "file": "Poppins-Bold.ttf", "url": _G + "ofl/poppins/Poppins-Bold.ttf", "vibe": "modern geometric (Bold)", "license": "OFL"},
    {"family": "Montserrat", "file": "Montserrat[wght].ttf", "url": _G + "ofl/montserrat/Montserrat%5Bwght%5D.ttf", "vibe": "the creator-caption standard", "license": "OFL"},
    {"family": "Archivo Black", "file": "ArchivoBlack-Regular.ttf", "url": _G + "ofl/archivoblack/ArchivoBlack-Regular.ttf", "vibe": "heavy grotesque", "license": "OFL"},
    {"family": "Titan One", "file": "TitanOne-Regular.ttf", "url": _G + "ofl/titanone/TitanOne-Regular.ttf", "vibe": "round and friendly", "license": "OFL"},
    {"family": "Lilita One", "file": "LilitaOne-Regular.ttf", "url": _G + "ofl/lilitaone/LilitaOne-Regular.ttf", "vibe": "bubbly gaming", "license": "OFL"},
    {"family": "Permanent Marker", "file": "PermanentMarker-Regular.ttf", "url": _G + "apache/permanentmarker/PermanentMarker-Regular.ttf", "vibe": "handwritten marker", "license": "Apache 2.0"},
    {"family": "Oswald", "file": "Oswald[wght].ttf", "url": _G + "ofl/oswald/Oswald%5Bwght%5D.ttf", "vibe": "condensed news", "license": "OFL"},
    {"family": "Russo One", "file": "RussoOne-Regular.ttf", "url": _G + "ofl/russoone/RussoOne-Regular.ttf", "vibe": "tech and esports", "license": "OFL"},
    {"family": "Black Ops One", "file": "BlackOpsOne-Regular.ttf", "url": _G + "ofl/blackopsone/BlackOpsOne-Regular.ttf", "vibe": "military stencil", "license": "OFL"},
    {"family": "Press Start 2P", "file": "PressStart2P-Regular.ttf", "url": _G + "ofl/pressstart2p/PressStart2P-Regular.ttf", "vibe": "8-bit pixel", "license": "OFL"},
    {"family": "Alfa Slab One", "file": "AlfaSlabOne-Regular.ttf", "url": _G + "ofl/alfaslabone/AlfaSlabOne-Regular.ttf", "vibe": "bold slab serif", "license": "OFL"},
    {"family": "Bungee", "file": "Bungee-Regular.ttf", "url": _G + "ofl/bungee/Bungee-Regular.ttf", "vibe": "signage block", "license": "OFL"},
    {"family": "Righteous", "file": "Righteous-Regular.ttf", "url": _G + "ofl/righteous/Righteous-Regular.ttf", "vibe": "retro rounded", "license": "OFL"},
    {"family": "Pacifico", "file": "Pacifico-Regular.ttf", "url": _G + "ofl/pacifico/Pacifico-Regular.ttf", "vibe": "brush script", "license": "OFL"},
    {"family": "Playfair Display", "file": "PlayfairDisplay[wght].ttf", "url": _G + "ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf", "vibe": "elegant serif", "license": "OFL"},
    {"family": "Creepster", "file": "Creepster-Regular.ttf", "url": _G + "ofl/creepster/Creepster-Regular.ttf", "vibe": "horror drip", "license": "OFL"},
    {"family": "Fjalla One", "file": "FjallaOne-Regular.ttf", "url": _G + "ofl/fjallaone/FjallaOne-Regular.ttf", "vibe": "compact headline", "license": "OFL"},
]

_lock = threading.RLock()
_loaded: dict[str, list[str]] = {}   # file path -> families it provides
_families: list[str] | None = None
_families_low: dict[str, str] | None = None
_resolve_cache: dict[tuple[str | None, tuple[str, ...]], str] = {}


def _invalidate_locked() -> None:
    global _families, _families_low
    _families = None
    _families_low = None
    _resolve_cache.clear()


def load_app_fonts() -> list[str]:
    """Register every font file in data/fonts with Qt. Needs a QGuiApplication."""
    from PySide6.QtGui import QFontDatabase

    added = []
    with _lock:
        for f in sorted(FONT_DIR.iterdir()) if FONT_DIR.exists() else []:
            if f.suffix.lower() in FONT_EXTS and str(f) not in _loaded:
                fid = QFontDatabase.addApplicationFont(str(f))
                fams = list(QFontDatabase.applicationFontFamilies(fid)) if fid >= 0 else []
                _loaded[str(f)] = fams
                added += fams
        _invalidate_locked()
    return added


def families() -> list[str]:
    from PySide6.QtGui import QFontDatabase

    global _families, _families_low
    with _lock:
        if _families is None:
            _families = sorted({f for f in QFontDatabase.families() if not f.startswith("@")}, key=str.lower)
            _families_low = {f.lower(): f for f in _families}
        return list(_families)


def app_families() -> list[str]:
    with _lock:
        return sorted({f for fams in _loaded.values() for f in fams})


def has(family: str) -> bool:
    low = (family or "").lower()
    if not low:
        return False
    with _lock:
        if _families_low is None:
            families()
        return low in (_families_low or {})


def resolve(family: str | None, fallbacks: list[str] | tuple[str, ...] = ()) -> str:
    """The first of family/fallbacks that exists on this PC, else a safe bold default (O(1) cached)."""
    fb = tuple(fallbacks) if fallbacks else ()
    key = (family, fb)
    with _lock:
        hit = _resolve_cache.get(key)
        if hit is not None:
            return hit
        if _families_low is None:
            families()
        low_map = _families_low or {}
        for f in (family, *fb, "Arial Black", "Impact", "Segoe UI", "Arial"):
            if f and f.lower() in low_map:
                ans = low_map[f.lower()]
                _resolve_cache[key] = ans
                return ans
        ans = family or "Arial"
        _resolve_cache[key] = ans
        return ans


def import_font(path: str) -> list[str]:
    src = Path(path)
    if src.suffix.lower() not in FONT_EXTS:
        raise ValueError("Fonts are .ttf, .otf or .ttc files")
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    dst = FONT_DIR / src.name
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    load_app_fonts()
    with _lock:
        fams = list(_loaded.get(str(dst), []))
    if not fams:
        dst.unlink(missing_ok=True)
        raise ValueError("That file isn't a font Qt can read")
    return fams


def remove_font(family: str) -> None:
    from PySide6.QtGui import QFontDatabase

    with _lock:
        for path, fams in list(_loaded.items()):
            if family in fams:
                Path(path).unlink(missing_ok=True)
                _loaded.pop(path, None)
        QFontDatabase.removeAllApplicationFonts()
        _loaded.clear()
        load_app_fonts()


def pack_status() -> list[dict[str, Any]]:
    return [{**e, "installed": (FONT_DIR / e["file"]).exists() or has(e["family"])} for e in FONT_PACK]


def download_pack_font(entry: dict[str, str]) -> list[str]:
    """Fetch one open-licence font from the Google Fonts repository into data/fonts atomically."""
    import httpx

    r = httpx.get(entry["url"], timeout=60, follow_redirects=True)
    if r.status_code != 200 or len(r.content) < 5000:
        raise RuntimeError(f"Couldn't download {entry['family']} (HTTP {r.status_code})")
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    dst = FONT_DIR / entry["file"]
    tmp = dst.with_suffix(dst.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_bytes(r.content)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    load_app_fonts()
    with _lock:
        return list(_loaded.get(str(dst), []))
