"""One interface over every model backend.

complete(profile, system, messages, role) -> dict(text, input_tokens, output_tokens, latency_ms, stop_reason)

Providers:
  anthropic  - Claude API (anthropic SDK)
  openai     - OpenAI API and anything OpenAI-compatible: Ollama, LM Studio, vLLM,
               OpenRouter, Gemini's OpenAI endpoint, llama.cpp server...
  mock       - deterministic offline stand-in, for testing the pipeline without keys
"""
from __future__ import annotations

import base64
import os
import re
import threading
import time
from typing import Any

from . import budget, mock
from .jobs import check_cancel

PRESETS: dict[str, dict[str, Any]] = {
    "anthropic": {"name": "Anthropic (Claude API)", "provider": "anthropic", "base_url": "",
                  "api_key_env": "ANTHROPIC_API_KEY", "context_chars": 400000, "max_tokens": 32000, "vision": True},
    "openai": {"name": "OpenAI API", "provider": "openai", "base_url": "",
               "api_key_env": "OPENAI_API_KEY", "context_chars": 300000, "max_tokens": 16000, "vision": True},
    "ollama": {"name": "Ollama (local)", "provider": "openai", "base_url": "http://localhost:11434/v1",
               "api_key_env": "", "context_chars": 12000, "max_tokens": 4096, "vision": False},
    "lmstudio": {"name": "LM Studio (local)", "provider": "openai", "base_url": "http://localhost:1234/v1",
                 "api_key_env": "", "context_chars": 12000, "max_tokens": 4096, "vision": False},
    "openrouter": {"name": "OpenRouter", "provider": "openai", "base_url": "https://openrouter.ai/api/v1",
                   "api_key_env": "OPENROUTER_API_KEY", "context_chars": 200000, "max_tokens": 16000, "vision": True},
    "gemini": {"name": "Google Gemini (OpenAI endpoint)", "provider": "openai",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "api_key_env": "GEMINI_API_KEY", "context_chars": 400000, "max_tokens": 16000, "vision": True},
    "custom": {"name": "Custom OpenAI-compatible", "provider": "openai", "base_url": "http://localhost:8000/v1",
               "api_key_env": "", "context_chars": 24000, "max_tokens": 4096, "vision": False},
    "mock": {"name": "Mock (offline)", "provider": "mock", "base_url": "", "api_key_env": "",
             "context_chars": 200000, "max_tokens": 4096, "vision": False},
}


class LLMError(Exception):
    pass


class TransientError(LLMError):
    """The model's server had a passing problem (internal error, overloaded, rate limit, dropped connection).
    Nothing is wrong with the request: waiting and sending it again is the right response."""


_TRANSIENT_NAMES = ("InternalServerError", "APIConnectionError", "APITimeoutError", "RateLimitError", "OverloadedError",
                    "ServiceUnavailableError", "DeadlineExceededError")
_TRANSIENT_WORDS = ("internal server error", "overloaded", "api_error", "rate limit", "rate_limit", "timed out", "timeout",
                    "temporarily", "service unavailable", "bad gateway", "gateway", "connection", "peer closed", "try again")


def is_transient(e: BaseException) -> bool:
    status = getattr(e, "status_code", None)
    if isinstance(status, int):
        return status >= 500 or status in (408, 409, 429)
    if type(e).__name__ in _TRANSIENT_NAMES:
        return True
    msg = str(e).lower()
    return any(w in msg for w in _TRANSIENT_WORDS)


class ContextOverflow(LLMError):
    """The server refused the request because prompt + answer don't fit its context window."""

    def __init__(self, msg: str, n_prompt: int | None = None, n_ctx: int | None = None):
        super().__init__(msg)
        self.n_prompt, self.n_ctx = n_prompt, n_ctx


def _key(profile: dict[str, Any]) -> str | None:
    env = profile.get("api_key_env") or ""
    return os.environ.get(env) if env else None


def _require_key(profile: dict[str, Any]) -> str:
    key = _key(profile)
    if not key:
        raise LLMError(f"{profile.get('api_key_env') or 'An API key'} is not set. Add it in Settings.")
    return key


def _with_images(provider: str, messages: list[dict[str, Any]], images: list[bytes]) -> list[dict[str, Any]]:
    """Attach JPEG frames to the first user message, in the provider's format."""
    if not images or not messages:
        return messages
    data = [base64.b64encode(b).decode("ascii") for b in images]
    first = messages[0]
    if provider == "anthropic":
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": d}} for d in data]
        content.append({"type": "text", "text": first["content"]})
    else:
        content = [{"type": "text", "text": first["content"]}]
        content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{d}"}} for d in data]
    return [{"role": first["role"], "content": content}, *messages[1:]]


_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}
_no_effort: set[str] = set()        # servers that reject the reasoning_effort field


def _server_lock(profile: dict[str, Any]) -> threading.Lock | None:
    """Local servers get one request at a time: parallel requests split or exhaust their context window."""
    if not budget.is_local(profile):
        return None
    with _guard:
        return _locks.setdefault(profile.get("base_url") or "", threading.Lock())


def complete(profile: dict[str, Any], system: str, messages: list[dict[str, str]],
             role: str = "", max_tokens: int | None = None, images: list[bytes] | None = None,
             thinking: str = "default", reason_cap: int | None = None) -> dict[str, Any]:
    """images: JPEG frames for models that can see.
    thinking: none | low | full for local models ("default" leaves the model alone).
    reason_cap: stop the call if the model has thought for this many tokens without starting its answer
    (stop_reason "reasoning_overrun"), so a thinking model can't burn the whole allowance."""
    provider = profile.get("provider")
    max_tokens = int(max_tokens or profile.get("max_tokens") or 4096)
    if images and provider in ("anthropic", "openai"):
        messages = _with_images(provider, messages, images)
    t0 = time.perf_counter()
    reasoning = ""
    if provider == "anthropic":
        text, tin, tout, stop = _anthropic(profile, system, messages, max_tokens)
    elif provider == "openai":
        lock = _server_lock(profile)
        if lock:
            while not lock.acquire(timeout=0.5):
                check_cancel()                      # waiting for the model: still stoppable
        try:
            text, tin, tout, stop, reasoning = _openai(profile, system, messages, max_tokens, thinking, reason_cap)
        finally:
            if lock:
                lock.release()
    elif provider == "mock":
        text = mock.respond(role, system, messages)
        last = messages[-1]["content"]
        tin, tout, stop = len(system + (last if isinstance(last, str) else "")) // 4, len(text) // 4, "end_turn"
    else:
        raise LLMError(f"Unknown provider {provider!r}")
    return {"text": text, "input_tokens": tin, "output_tokens": tout, "stop_reason": stop,
            "reasoning": reasoning, "latency_ms": int((time.perf_counter() - t0) * 1000)}


def _anthropic(profile, system, messages, max_tokens):
    import anthropic

    client = anthropic.Anthropic(api_key=_require_key(profile), base_url=profile.get("base_url") or None,
                                 timeout=600, max_retries=2)
    kwargs: dict[str, Any] = {"model": profile["model"], "max_tokens": max_tokens,
                              "system": system, "messages": messages}
    # Current Claude models think adaptively by default and reject sampling parameters, so neither is sent.
    # How hard the model thinks is the 'effort' setting; left alone, each model uses its own default.
    from . import store

    effort = profile.get("effort") or store.load_settings().get("cloud_effort") or ""
    if effort in ("low", "medium", "high", "xhigh", "max"):
        kwargs["output_config"] = {"effort": effort}
    try:
        # Iterate raw stream events so Stop cancels immediately even during thinking blocks
        with client.messages.stream(**kwargs) as stream:
            for _ in stream:
                check_cancel()
            resp = stream.get_final_message()
    except anthropic.APIError as e:
        if _is_overflow(str(e)):
            raise ContextOverflow(str(e)) from e
        if is_transient(e):
            raise TransientError(str(e)) from e
        raise LLMError(str(e)) from e
    if resp.stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        raise LLMError("the model declined this request" + (f" ({details.category})" if getattr(details, "category", None) else "")
                       + ". Try another model for this agent, or different footage.")
    text = "".join(getattr(b, "text", "") for b in resp.content if b.type == "text")
    return text, resp.usage.input_tokens, resp.usage.output_tokens, resp.stop_reason


def _is_overflow(msg: str) -> bool:
    m = msg.lower()
    return ("exceed" in m and "context" in m) or "context length" in m and ("maximum" in m or "exceed" in m) \
        or "context window" in m and ("exceed" in m or "too long" in m or "overflow" in m) or "prompt is too long" in m \
        or "context overflow" in m or "too many tokens" in m


def _openai(profile, system, messages, max_tokens, thinking="default", reason_cap=None):
    import openai

    base = profile.get("base_url") or None
    key = _key(profile) or ("not-needed" if base else None)
    if not key:
        _require_key(profile)
    client = openai.OpenAI(api_key=key, base_url=base, timeout=900, max_retries=0 if budget.is_local(profile) else 2)
    # The official API wants max_completion_tokens; most compatible servers still use max_tokens.
    param = profile.get("token_param") or ("max_completion_tokens" if not base else "max_tokens")
    kwargs: dict[str, Any] = {"model": profile["model"],
                              "messages": [{"role": "system", "content": system}, *messages],
                              param: max_tokens}
    if profile.get("temperature") not in (None, ""):
        kwargs["temperature"] = float(profile["temperature"])
    effort = {"none": "none", "low": "low"}.get(thinking)
    if not effort and not budget.is_local(profile):
        from . import store

        ce = profile.get("effort") or store.load_settings().get("cloud_effort") or ""
        if ce in ("low", "medium", "high"):
            effort = ce
    with _guard:
        skip_effort = (base or "") in _no_effort
    if effort and not skip_effort:
        kwargs["extra_body"] = {"reasoning_effort": effort}     # LM Studio / Ollama / OpenAI reasoning control
    ratio = budget.ratio(profile)
    local_server = budget.is_local(profile)
    try:
        try:
            stream = client.chat.completions.create(**kwargs, stream=True, stream_options={"include_usage": True})
        except openai.BadRequestError as e:
            err_l = str(e).lower()
            if _is_overflow(str(e)):
                raise
            if ("reasoning" in err_l or "extra_body" in err_l) and "extra_body" in kwargs:
                with _guard:
                    _no_effort.add(base or "")
                kwargs.pop("extra_body")
                try:
                    stream = client.chat.completions.create(**kwargs, stream=True, stream_options={"include_usage": True})
                except openai.BadRequestError:
                    stream = client.chat.completions.create(**kwargs, stream=True)
            elif "stream_options" in err_l or "include_usage" in err_l:
                stream = client.chat.completions.create(**kwargs, stream=True)
            else:
                raise
        text, reasoning, finish, usage = [], [], None, None
        thought = 0
        in_inline_think = False
        has_answer = False
        try:
            for chunk in stream:
                check_cancel()
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                ch = chunk.choices[0]
                d = ch.delta
                if d and d.content:
                    c = d.content
                    text.append(c)
                    low_c = c.lower()
                    if "<think>" in low_c:
                        in_inline_think = True
                    if in_inline_think:
                        thought += len(c)
                        if "</think>" in low_c:
                            in_inline_think = False
                    elif c.strip():
                        has_answer = True
                # thinking models served by LM Studio / vLLM / OpenRouter stream their reasoning separately
                r = d and (getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None))
                if r:
                    reasoning.append(str(r))
                    thought += len(str(r))
                if reason_cap and not has_answer and thought / ratio > reason_cap:
                    finish = "reasoning_overrun"        # all thinking, no answer: stop paying for it
                    break
                if ch.finish_reason:
                    finish = ch.finish_reason
        finally:
            stream.close()
    except openai.APIConnectionError as e:
        msg = f"Cannot reach {base or 'the OpenAI API'}: {e}. Is the model server running?"
        if local_server:
            raise LLMError(msg) from e                  # fail fast when LM Studio / Ollama isn't running
        raise TransientError(msg) from e
    except openai.APIError as e:
        msg = str(e)
        if _is_overflow(msg):
            n_ctx = re.search(r'n_ctx"?\s*[:=]\s*(\d+)', msg) or re.search(r"context size \((\d+) tokens\)", msg) \
                or re.search(r"maximum context length is (\d+)", msg)
            n_prompt = re.search(r'n_prompt_tokens"?\s*[:=]\s*(\d+)', msg) or re.search(r"request \((\d+) tokens\)", msg)
            raise ContextOverflow(msg, int(n_prompt.group(1)) if n_prompt else None,
                                  int(n_ctx.group(1)) if n_ctx else None) from e
        if is_transient(e):
            raise TransientError(msg) from e
        raise LLMError(msg) from e
    out_text = "".join(text)
    if not out_text.strip() and reasoning and finish in ("length", None):
        finish = "reasoning_overrun"
    return (out_text, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None),
            finish, "".join(reasoning))


def list_remote_models(provider: str, base_url: str = "", api_key_env: str = "") -> list[str]:
    """Ask a backend which model ids it serves (for the model picker)."""
    profile = {"provider": provider, "base_url": base_url, "api_key_env": api_key_env}
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=_require_key(profile), base_url=base_url or None, timeout=30)
        return [m.id for m in client.models.list(limit=100)]
    if provider == "openai":
        import openai

        key = _key(profile) or ("not-needed" if base_url else None)
        if not key:
            _require_key(profile)
        client = openai.OpenAI(api_key=key, base_url=base_url or None, timeout=30)
        return sorted(m.id for m in client.models.list())
    if provider == "mock":
        return ["mock-1"]
    raise LLMError(f"Unknown provider {provider!r}")


def can_see(profile: dict[str, Any] | None) -> bool:
    """Can this model be shown frames? Cloud vision models yes; local ones only when the profile says so."""
    if not profile or profile.get("provider") not in ("anthropic", "openai"):
        return False
    if "vision" in profile and profile["vision"] is not None:
        return bool(profile["vision"])
    return profile.get("provider") == "anthropic" or not budget.is_local(profile)
