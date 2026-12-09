"""The Settings page: models for each agent, async local probes, unified model dialog, telemetry, keys & tools."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFrame, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QSpinBox, QWidget)

from .. import budget, config, llm, store
from ..core import autotools
from . import theme
from .state import hub
from .widgets import Form, button, check, combo, hbox, label, panel, scroll, set_combo, vbox

KEYS = [
    ("ANTHROPIC_API_KEY", "Anthropic (Claude)"),
    ("OPENAI_API_KEY", "OpenAI"),
    ("OPENROUTER_API_KEY", "OpenRouter"),
    ("GEMINI_API_KEY", "Google Gemini"),
]


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


class AddModelDialog(QDialog):
    """Single clean dialog for adding a local (LM Studio / Ollama / Custom) or cloud model profile."""

    _models_fetched = Signal(list, str)

    def __init__(self, mode: str = "local", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._closed = False
        self.result_profile: dict[str, Any] | None = None
        self.setWindowTitle("Add local model" if mode == "local" else "Add cloud model")
        self.resize(500, 340)
        self._models_fetched.connect(self._on_fetched)

        if mode == "local":
            self.source = combo(
                [
                    ("LM Studio (port 1234)", "lmstudio"),
                    ("Ollama (port 11434)", "ollama"),
                    ("Custom OpenAI-compatible", "custom"),
                ],
                self._on_source_changed,
                "lmstudio",
            )
        else:
            self.source = combo(
                [
                    ("Anthropic (Claude)", "anthropic"),
                    ("OpenAI", "openai"),
                    ("OpenRouter", "openrouter"),
                    ("Google Gemini", "gemini"),
                ],
                self._on_source_changed,
                "anthropic",
            )

        self.base_url = QLineEdit()
        self.model_box = QComboBox()
        self.model_box.setEditable(True)
        self.model_box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_box.lineEdit().setPlaceholderText("Click Fetch or type a model ID")
        self.fetch_btn = button("Fetch models", self._fetch)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("Optional display name (defaults to model ID)")
        self.vision = check("Model can see images (vision)", value=(mode == "cloud"))
        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(512, 128000)
        self.max_tokens.setSingleStep(1024)
        self.max_tokens.setValue(16000)
        self.status = label("", "muted", wrap=True)

        f = Form(120)
        f.row("Server" if mode == "local" else "Provider", self.source)
        f.row("Base URL", self.base_url)
        f.row("Model ID", self.model_box, self.fetch_btn)
        f.row("Display label", self.label_edit)
        f.row("Max output", self.max_tokens)
        f.add(self.vision)
        f.end()

        self.setLayout(
            vbox(
                f,
                self.status,
                hbox(None, button("Cancel", self.reject), button("Add model", self._accept, "primary")),
                spacing=10,
                margins=(16, 16, 16, 16),
            )
        )
        self._on_source_changed(self.source.currentData())

    def done(self, r: int) -> None:
        self._closed = True
        super().done(r)

    def _on_source_changed(self, key: str) -> None:
        preset = dict(llm.PRESETS.get(key, llm.PRESETS["custom"]))
        self.base_url.setText(preset.get("base_url", ""))
        self.base_url.setEnabled(self._mode == "local" or key == "custom")
        self.max_tokens.setValue(int(preset.get("max_tokens", 16000)))
        self.vision.setChecked(bool(preset.get("vision", self._mode == "cloud")))
        env = preset.get("api_key_env", "")
        if env and not config.env_is_set(env):
            self.status.setText(f'<span style="color:{theme.WARN}">Add {env} under API keys first to fetch or use this provider.</span>')
        else:
            self.status.setText("Click Fetch models to list available models, or type a model ID directly.")

    def _fetch(self) -> None:
        key = self.source.currentData()
        preset = dict(llm.PRESETS.get(key, llm.PRESETS["custom"]))
        provider = preset["provider"]
        url = self.base_url.text().strip() or preset.get("base_url", "")
        env = preset.get("api_key_env", "")
        if env and not config.env_is_set(env):
            self.status.setText(f'<span style="color:{theme.WARN}">{env} is not set yet.</span>')
            return
        self.fetch_btn.setEnabled(False)
        self.status.setText("Fetching available models…")

        def work() -> None:
            try:
                names = llm.list_remote_models(provider, url, env)
                names = [n for n in names if "embed" not in n.lower()]
                err = "" if names else "Server returned no chat models."
            except Exception as ex:  # noqa: BLE001
                names, err = [], str(ex)
            try:
                self._models_fetched.emit(names, err)
            except RuntimeError:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _on_fetched(self, names: list, err: str) -> None:
        if self._closed:
            return
        self.fetch_btn.setEnabled(True)
        if err:
            self.status.setText(f'<span style="color:{theme.WARN}">{err}</span>')
            return
        cur = self.model_box.currentText().strip()
        self.model_box.clear()
        self.model_box.addItems(names)
        if cur and cur in names:
            self.model_box.setCurrentText(cur)
        self.status.setText(f'<span style="color:{theme.GOOD}">Found {len(names)} model(s).</span>')

    def _accept(self) -> None:
        model_id = self.model_box.currentText().strip()
        if not model_id:
            self.status.setText(f'<span style="color:{theme.WARN}">Enter or pick a model ID first.</span>')
            return
        key = self.source.currentData()
        preset = dict(llm.PRESETS.get(key, llm.PRESETS["custom"]))
        suffix = "local" if self._mode == "local" else self.source.currentText()
        lbl = self.label_edit.text().strip() or f"{model_id} ({suffix})"
        self.result_profile = {
            "label": lbl,
            "provider": preset["provider"],
            "model": model_id,
            "base_url": self.base_url.text().strip() or preset.get("base_url", ""),
            "api_key_env": preset.get("api_key_env", ""),
            "context_chars": preset.get("context_chars", 28000 if self._mode == "local" else 160000),
            "max_tokens": int(self.max_tokens.value()),
            "vision": self.vision.isChecked(),
        }
        self.accept()


class SettingsPage(QWidget):
    _ctx_ready = Signal(int, dict)

    def __init__(self) -> None:
        super().__init__()
        s = store.load_settings()
        self._ctx_gen = 0
        self._ctx_cache: dict[str, int] = {}
        self._ctx_ready.connect(self._on_ctx_ready)

        # ---- models
        self.profiles = QListWidget()
        self.stage_boxes: dict[str, Any] = {}
        self.all_box = combo([], self._use_for_all)
        stages = Form(210)
        stages.row("Use one model for every agent", self.all_box)
        for st in store.LLM_STAGES:
            cb = combo([], lambda v, st=st: self._set_stage(st, v))
            self.stage_boxes[st] = cb
            stages.row(store.STAGE_LABELS[st], cb)
        models = vbox(
            label("Models", "h1"),
            label(
                "Each agent can use a different model: cloud (Claude, GPT, Gemini, OpenRouter) or a free local one "
                "(LM Studio, Ollama). Vision-capable models make the Scout, Judge and Shorts Analyst much sharper.",
                "muted",
                wrap=True,
            ),
            self.profiles,
            hbox(
                button("Add local…", self._add_local, "primary", "From LM Studio, Ollama, or a local server", icon_name="plus"),
                button("Add cloud…", self._add_cloud, icon_name="plus"),
                button("Test", self._test, icon_name="pulse"),
                button("Remove", self._remove, "danger", icon_name="trash"),
                None,
            ),
            self._local_box(s),
            stages,
            margins=(16, 16, 16, 16),
        )
        models.setStretch(2, 1)

        # ---- AI telemetry card
        self.telemetry_summary = label("", "", wrap=True)
        self.telemetry_detail = label("", "muted", wrap=True)
        telemetry_card = QFrame()
        telemetry_card.setObjectName("card")
        telemetry_card.setLayout(
            vbox(
                hbox(label("AI usage telemetry (last 500 calls)", "h2"), None, button("Refresh", self._refresh_telemetry)),
                self.telemetry_summary,
                self.telemetry_detail,
                spacing=6,
                margins=(12, 10, 12, 10),
            )
        )

        # ---- keys
        keys = Form(150)
        keys.add(label("API keys", "h2"))
        keys.add(label("Stored in the .env file next to the app, on this PC only.", "muted", wrap=True))
        self.key_edits: dict[str, QLineEdit] = {}
        for env, name in KEYS:
            e = QLineEdit()
            e.setEchoMode(QLineEdit.EchoMode.Password)
            e.setPlaceholderText("set ✓ (paste to replace)" if config.env_is_set(env) else "not set")
            self.key_edits[env] = e
            keys.row(name, e)
        keys.add(
            hbox(
                button("Save keys", self._save_keys, "primary"),
                button("Import from ClipForge…", self._import_clipforge, tip="Copy API keys and model profiles from your ClipForge folder"),
                None,
            )
        )

        # ---- editing defaults
        ed = Form(190)
        ed.add(label("Editing", "h2"))
        self.whisper = combo(["tiny", "base", "small", "medium", "large-v3"], lambda v: store.save_settings({"whisper_model": v}), s["whisper_model"])
        ed.row("Transcription model", self.whisper, tip="Whisper size. Bigger is more accurate and slower; runs on your GPU when it can.")
        self.lang = QLineEdit(s.get("sub_lang", "en"))
        self.lang.setFixedWidth(60)
        self.lang.editingFinished.connect(lambda: store.save_settings({"sub_lang": self.lang.text().strip() or "en"}))
        ed.row("Caption language", self.lang, tip="Which YouTube caption track to use when a video has one")
        self.encoder = combo([("Automatic (GPU when available)", "auto"), ("CPU (x264)", "x264")], lambda v: store.save_settings({"encoder": v}), s.get("encoder", "auto"))
        ed.row("Export encoder", self.encoder)
        self.ck_proxies = check("Build preview proxies for smooth scrubbing", lambda v: store.save_settings({"make_proxies": bool(v)}), s.get("make_proxies", True))
        self.ck_polish = check("Agents finish with a free-form polish pass (uses the editing tools)", lambda v: store.save_settings({"polish_pass": bool(v)}), s.get("polish_pass", True))
        self.ck_judge = check("The Judge checks every Short the agents make", lambda v: store.save_settings({"judge": {"enabled": bool(v)}}), s["judge"]["enabled"])
        ed.add(self.ck_proxies)
        ed.add(self.ck_polish)
        ed.add(self.ck_judge)
        self.pass_score = QSpinBox()
        self.pass_score.setRange(1, 10)
        self.pass_score.setValue(int(s["judge"]["pass_score"]))
        self.pass_score.valueChanged.connect(lambda v: store.save_settings({"judge": {"pass_score": v}}))
        self.fixes = QSpinBox()
        self.fixes.setRange(0, 3)
        self.fixes.setValue(int(s["judge"]["max_fixes"]))
        self.fixes.valueChanged.connect(lambda v: store.save_settings({"judge": {"max_fixes": v}}))
        ed.row("Judge passes at", self.pass_score, label("/ 10      re-edits", "muted"), self.fixes)
        self.rounds = QSpinBox()
        self.rounds.setRange(1, 4)
        self.rounds.setValue(int(s["max_rounds"]))
        self.rounds.valueChanged.connect(lambda v: store.save_settings({"max_rounds": v}))
        ed.row("Scout ⇄ Critic rounds", self.rounds)

        # ---- downloads and tools
        dl = Form(190)
        dl.add(label("Downloads and tools", "h2"))
        self.browser = combo(
            [("Signed out (default)", ""), ("Firefox", "firefox"), ("Chrome", "chrome"), ("Edge", "edge"), ("Brave", "brave")],
            lambda v: store.save_settings({"downloads": {"cookies_browser": v}}),
            s["downloads"].get("cookies_browser", ""),
        )
        dl.row("Use my sign-in from", self.browser, tip="Only for the sites listed below (some sites only serve videos to signed-in accounts)")
        self.sites = QLineEdit(", ".join(s["downloads"].get("cookie_sites") or []))
        self.sites.setPlaceholderText("e.g. reddit.com")
        self.sites.editingFinished.connect(
            lambda: store.save_settings({"downloads": {"cookie_sites": [x.strip() for x in self.sites.text().split(",") if x.strip()]}})
        )
        dl.row("…for these sites", self.sites)
        self.face = label("", "muted")
        dl.row("Face tracker", self.face, button("Get it (230 KB)", self._get_face, tip="OpenCV's YuNet face detector, so Auto-reframe follows faces"))
        self.body = label("", "muted")
        dl.row("Body tracker", self.body, button("Get it (3.8 MB)", self._get_body,
                                                 tip="The NanoDet people detector, so Auto-reframe can follow someone whose face isn't in view"))
        dl.add(
            hbox(
                button("Open data folder", self._open_data, icon_name="folder"),
                button("Open model call log", self._open_runs),
                None,
            )
        )
        self.tools = label("", "muted", wrap=True)
        dl.add(self.tools)

        right_w = QWidget()
        right_w.setLayout(vbox(telemetry_card, 12, keys, 14, ed, 14, dl, None, margins=(16, 16, 16, 16)))
        self.setLayout(hbox(panel(models), panel(vbox(scroll(right_w))), spacing=10, margins=(10, 10, 10, 10)))
        self.layout().setStretch(0, 5)
        self.layout().setStretch(1, 5)
        self.refresh()

    def _local_box(self, s: dict[str, Any]) -> QWidget:
        """Controls that keep local models inside their token limits."""
        self.think = combo(
            [("A little (recommended)", "low"), ("Not at all (fastest)", "none"), ("As much as they like (slow)", "full")],
            lambda v: (store.save_settings({"local_thinking": v}), hub.status.emit("Saved")),
            s.get("local_thinking", "low"),
        )
        self.think.setToolTip(
            "Thinking models spend output tokens reasoning before they answer. 'A little' keeps quality with far less "
            "waiting. Whatever you pick, a model that thinks past its allowance is cut off and asked again without thinking."
        )
        self.ck_autoload = check(
            "When a local model isn't loaded, load it with a 32k window (instead of LM Studio's small default)",
            lambda v: store.save_settings({"local_autoload": bool(v)}),
            s.get("local_autoload", True),
        )
        f = Form(210)
        f.row("Local models think", self.think)
        f.add(
            label(
                "Every request is sized to the model's real context window before it is sent, long videos are split into "
                "more requests instead of bigger ones, and a request the server still refuses is shrunk and retried.",
                "muted",
                wrap=True,
            )
        )
        f.add(self.ck_autoload)
        f.add(
            hbox(
                button(
                    "Give selected local model a 32k window",
                    self._more_room,
                    tip="Reloads the model in LM Studio with a 32,768-token context and one request at a time",
                ),
                None,
            )
        )
        w = QWidget()
        w.setLayout(vbox(f))
        return w

    def _more_room(self) -> None:
        p = store.get_profile(self._selected())
        if not p or not budget.is_local(p):
            hub.status.emit("Select a local model in the list first")
            return
        hub.status.emit(f"Reloading {p['model']} in LM Studio with a bigger window… (this takes a little while)")
        out: dict[str, str] = {}
        hub.run(
            "reload",
            lambda log: out.update(msg=budget.lmstudio_reload(p["model"], 32768)),
            lambda job: (self.refresh(), hub.status.emit(out.get("msg", "") if job["status"] == "done" else str(job.get("error")))),
        )

    def _open_data(self) -> None:
        config.DATA.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(config.DATA)))

    def _open_runs(self) -> None:
        if store.RUNS_FILE.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(store.RUNS_FILE)))
        else:
            hub.status.emit("No model calls logged yet")

    # ------------------------------------------------------------ models & async local probe
    def _format_profile(self, p: dict[str, Any]) -> str:
        ready = p["provider"] == "mock" or not p.get("api_key_env") or config.env_is_set(p["api_key_env"])
        is_loc = budget.is_local(p)
        where = "local" if is_loc else p["provider"]
        ctx = self._ctx_cache.get(p["id"])
        window = f"   ·   {ctx:,}-token window" if (is_loc and ctx) else ("   ·   probing window…" if is_loc else "")
        return (
            f"{'●' if ready else '○'}  {p['label']}   ·   {where}{window}   ·   "
            f"{'can see images' if llm.can_see(p) else 'text only'}"
            + ("" if ready else f"   ·   needs {p['api_key_env']}")
        )

    def _probe_local_contexts(self, local_profiles: list[dict[str, Any]]) -> None:
        if not local_profiles:
            return
        self._ctx_gen += 1
        gen = self._ctx_gen

        def work() -> None:
            found: dict[str, int] = {}
            for p in local_profiles:
                try:
                    found[p["id"]] = int(budget.context_tokens(p))
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._ctx_ready.emit(gen, found)
            except RuntimeError:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _on_ctx_ready(self, gen: int, found: dict) -> None:
        if gen != self._ctx_gen:
            return
        self._ctx_cache.update(found)
        profiles = {p["id"]: p for p in store.load_profiles()}
        for i in range(self.profiles.count()):
            it = self.profiles.item(i)
            pid = it.data(Qt.ItemDataRole.UserRole)
            if pid in profiles:
                it.setText(self._format_profile(profiles[pid]))

    def _refresh_telemetry(self) -> None:
        u = store.usage_summary(limit=500)
        if not u["calls"]:
            self.telemetry_summary.setText("No AI calls recorded yet.")
            self.telemetry_detail.setText("Run a Create job, Copilot command, or Judge check to see token & latency stats.")
            return
        err_col = theme.BAD if u["errors"] else theme.GOOD
        self.telemetry_summary.setText(
            f"<b>{u['calls']}</b> calls · "
            f"<b>{_fmt_tokens(u['input_tokens'])}</b> in / <b>{_fmt_tokens(u['output_tokens'])}</b> out · "
            f"avg <b>{u['avg_ms'] / 1000:.1f}s</b> · "
            f'<span style="color:{err_col}"><b>{u["errors"]}</b> error(s)</span>'
        )
        parts = []
        for st, d in sorted(u["by_stage"].items(), key=lambda kv: -kv[1]["calls"])[:6]:
            parts.append(f"{st}: {d['calls']}× ({_fmt_tokens(d['in'] + d['out'])} tok)")
        self.telemetry_detail.setText("   ·   ".join(parts))

    def refresh(self) -> None:
        sel = self._selected()
        profiles = store.load_profiles()
        self.profiles.clear()
        locals_to_probe: list[dict[str, Any]] = []
        for p in profiles:
            if budget.is_local(p):
                locals_to_probe.append(p)
            it = QListWidgetItem(self._format_profile(p))
            it.setData(Qt.ItemDataRole.UserRole, p["id"])
            self.profiles.addItem(it)
            if p["id"] == sel:
                self.profiles.setCurrentItem(it)
        self._probe_local_contexts(locals_to_probe)

        s = store.load_settings()
        items = [(p["label"], p["id"]) for p in profiles]
        for st, cb in self.stage_boxes.items():
            cb.blockSignals(True)
            cb.clear()
            for text, pid in items:
                cb.addItem(text, pid)
            set_combo(cb, s["stage_models"].get(st, "mock"))
            cb.blockSignals(False)
        self.all_box.blockSignals(True)
        self.all_box.clear()
        self.all_box.addItem("Choose…", "")
        for text, pid in items:
            self.all_box.addItem(text, pid)
        self.all_box.blockSignals(False)

        for env_name, e in self.key_edits.items():
            e.setPlaceholderText("set ✓ (paste to replace)" if config.env_is_set(env_name) else "not set")
        set_combo(self.whisper, s.get("whisper_model", "small"))
        set_combo(self.encoder, s.get("encoder", "auto"))
        set_combo(self.think, s.get("local_thinking", "low"))
        set_combo(self.browser, (s.get("downloads") or {}).get("cookies_browser", ""))
        for w, val in (
            (self.ck_proxies, s.get("make_proxies", True)),
            (self.ck_polish, s.get("polish_pass", True)),
            (self.ck_judge, (s.get("judge") or {}).get("enabled", True)),
            (self.ck_autoload, s.get("local_autoload", True)),
        ):
            w.blockSignals(True)
            w.setChecked(bool(val))
            w.blockSignals(False)
        for spin, val in (
            (self.pass_score, int((s.get("judge") or {}).get("pass_score", 7))),
            (self.fixes, int((s.get("judge") or {}).get("max_fixes", 1))),
            (self.rounds, int(s.get("max_rounds", 2))),
        ):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)

        self.face.setText("installed ✓" if autotools.face_model_ready() else "not installed (Auto-reframe follows motion instead)")
        self.body.setText("installed ✓" if autotools.body_model_ready() else "not installed (optional: people facing away or far off)")
        ff = config.find_binary("ffmpeg")
        self.tools.setText(f"ffmpeg: {'found' if ff else 'NOT FOUND (winget install Gyan.FFmpeg)'}   ·   data: {config.DATA}")
        self._refresh_telemetry()

    def _set_stage(self, stage: str, pid: str) -> None:
        store.save_settings({"stage_models": {stage: pid}})
        hub.library_changed.emit()

    def _use_for_all(self, pid: str) -> None:
        if pid:
            store.save_settings({"stage_models": {st: pid for st in store.LLM_STAGES}})
            self.refresh()
            hub.library_changed.emit()
            hub.status.emit("Every agent now uses that model")

    def _selected(self) -> str | None:
        it = self.profiles.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _add_local(self) -> None:
        dlg = AddModelDialog("local", self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_profile:
            store.save_profile(dlg.result_profile)
            self.refresh()
            hub.library_changed.emit()

    def _add_cloud(self) -> None:
        dlg = AddModelDialog("cloud", self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_profile:
            store.save_profile(dlg.result_profile)
            self.refresh()
            hub.library_changed.emit()

    def _remove(self) -> None:
        pid = self._selected()
        if pid and not any(p["id"] == pid for p in store.BUILTIN_PROFILES):
            store.delete_profile(pid)
            self._ctx_cache.pop(pid, None)
            s = store.load_settings()
            store.save_settings({"stage_models": {st: ("mock" if m == pid else m) for st, m in s["stage_models"].items()}})
            self.refresh()
            hub.library_changed.emit()
        elif pid:
            hub.status.emit("Built-in models can't be removed")

    def _test(self) -> None:
        pid = self._selected()
        p = store.get_profile(pid)
        if not p:
            return
        hub.status.emit(f"Testing {p['label']}…")
        out: dict[str, Any] = {}

        def work(log: Any) -> None:
            res = llm.complete(
                p,
                "You are a test. Reply with only this JSON.",
                [{"role": "user", "content": 'Reply with {"ok": true}'}],
                role="director",
                max_tokens=min(2000, int(p.get("max_tokens", 2000))),
            )
            out.update(res)

        hub.run(
            "test",
            work,
            lambda job: (
                self._refresh_telemetry(),
                QMessageBox.information(
                    self,
                    "Model test",
                    f"{p['label']} answered in {out.get('latency_ms', 0) / 1000:.1f}s:\n\n{str(out.get('text'))[:300]}"
                    if job["status"] == "done"
                    else f"{p['label']} failed:\n\n{job.get('error')}",
                ),
            ),
        )

    # ------------------------------------------------------------ keys
    def _save_keys(self) -> None:
        n = 0
        for env, e in self.key_edits.items():
            if e.text().strip():
                config.set_env_value(env, e.text().strip())
                e.clear()
                e.setPlaceholderText("set ✓ (paste to replace)")
                n += 1
        self.refresh()
        hub.library_changed.emit()
        hub.status.emit(f"Saved {n} key(s)" if n else "Paste a key first")

    def _import_clipforge(self) -> None:
        guess = config.ROOT.parent / "Self Prompt"
        folder = QFileDialog.getExistingDirectory(
            self,
            "Your ClipForge folder (the one with Start ClipForge.bat)",
            str(guess if guess.exists() else config.ROOT.parent),
        )
        if not folder:
            return
        root = Path(folder)
        keys = models = 0
        env = root / ".env"
        if env.exists():
            for line in env.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                name, _, value = line.partition("=")
                name, value = name.strip(), value.strip().strip('"').strip("'")
                if name in dict(KEYS) and value and not config.env_is_set(name):
                    config.set_env_value(name, value)
                    keys += 1
        data = store.read_json(root / "data" / "models.json")
        plist = data.get("profiles", []) if isinstance(data, dict) else data if isinstance(data, list) else []
        have = {p["id"] for p in store.load_profiles()}
        for p in plist:
            if isinstance(p, dict) and p.get("id") and p.get("provider") in ("anthropic", "openai") and p["id"] not in have:
                store.save_profile(
                    {
                        k: p.get(k)
                        for k in ("id", "label", "provider", "model", "base_url", "api_key_env", "context_chars", "max_tokens", "temperature", "token_param")
                        if p.get(k) not in (None, "")
                    }
                    | {"label": p.get("label") or p.get("model") or p["id"]}
                )
                models += 1
        self.refresh()
        hub.library_changed.emit()
        QMessageBox.information(
            self,
            "Import from ClipForge",
            f"Imported {keys} key(s) and {models} model profile(s).\n\nNow choose which model each agent uses on the left.",
        )

    def _get_body(self) -> None:
        hub.status.emit("Downloading the body tracker…")
        hub.run(
            "body",
            lambda log: autotools.download_body_model(),
            lambda job: (self.refresh(), hub.status.emit("Body tracker installed" if job["status"] == "done" else f"Download failed: {job.get('error')}")),
        )

    def _get_face(self) -> None:
        hub.status.emit("Downloading the face tracker…")
        hub.run(
            "face",
            lambda log: autotools.download_face_model(),
            lambda job: (self.refresh(), hub.status.emit("Face tracker installed" if job["status"] == "done" else f"Download failed: {job.get('error')}")),
        )
