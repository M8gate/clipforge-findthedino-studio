"""The sound librarian: writes what each of your sounds is for, so agents that cannot hear can choose them."""
from __future__ import annotations

from typing import Any

from .. import prompts
from ..jobs import check_cancel
from ..media import sfx as sfxlib
from .base import Log, batches, call_json, item_cost, json_block, room


def describe(names: list[str] | None, log: Log) -> int:
    """Ask a model to describe sounds (all that still have an automatic description, or the ones named).
    Returns how many descriptions were updated."""
    sounds = [e for e in sfxlib.all_sounds()
              if not e.get("builtin") and (e["name"] in names if names is not None else e.get("auto_desc"))]
    if not sounds:
        return 0
    system = prompts.LIBRARIAN_SYSTEM.format(moods=", ".join(sfxlib.MOODS))
    items = []
    for e in sounds:
        check_cancel()
        feats = {k: v for k, v in sfxlib.analyse(e["path"]).items() if k in ("attack", "build", "bright_hz", "bpm", "energy")}
        items.append({"name": e["name"], "file": e["path"].replace("\\", "/").rsplit("/", 1)[-1],
                      "kind": "music" if e["kind"] == "music" else "effect", "seconds": e.get("dur"), **feats})
    done = 0
    each = item_cost("librarian", 55) + 180
    for group in batches(items, lambda x: each, max(900, room("librarian", system, prompts.LIBRARIAN_FORMAT, out=150) - 200)):
        ids = {x["name"] for x in group}

        def validate(d: dict, ids: set = ids) -> dict[str, Any]:
            raw = d.get("sounds")
            if not isinstance(raw, dict):
                raise ValueError("'sounds' must be a JSON object mapping sound names to descriptions")
            got = {k: v for k, v in raw.items() if k in ids and isinstance(v, dict) and str(v.get("desc") or "").strip()}
            if not got:
                raise ValueError(f"'sounds' must describe the names {sorted(ids)}")
            return got

        out = call_json("librarian", system, f"THE SOUNDS\n{json_block({'sounds': group})}\n\n{prompts.LIBRARIAN_FORMAT}", validate, log)
        for name, v in out.items():
            fields: dict[str, Any] = {"desc": str(v["desc"])[:160], "auto_desc": False}
            if v.get("mood") in sfxlib.MOODS:
                fields["mood"] = v["mood"]
            sfxlib.update_sound(name, **fields)
            done += 1
        log(f"librarian: described {done}/{len(items)}")
    return done
