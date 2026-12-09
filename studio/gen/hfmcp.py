"""Higgsfield through its MCP connector (https://mcp.higgsfield.ai/mcp).

The app is an MCP client of its own: it registers itself with Higgsfield's sign-in server the standard way MCP
apps do (OAuth dynamic client registration), you approve it once in your browser (authorization code + PKCE, a
one-time redirect to this PC), and it keeps the resulting token in the app's data folder. No password or API key
is ever seen by the app. Then it speaks plain MCP: tools/list and tools/call over HTTP.

    python -m studio.gen.hfmcp login     sign in (opens the browser)
    python -m studio.gen.hfmcp tools     write the connector's tool list to data/higgsfield/tools.json
    python -m studio.gen.hfmcp logout    forget the token
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import secrets
import socket
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Callable

import httpx

from .. import config, store
from ..jobs import check_cancel

Log = Callable[[str], None]
SERVER = "https://mcp.higgsfield.ai/mcp"
RESOURCE_META = "https://mcp.higgsfield.ai/.well-known/oauth-protected-resource/mcp"
PROTOCOL = "2025-06-18"
CLIENT_NAME = "ClipForge Studio"
DIR = config.DATA / "higgsfield"
CLIENT_FILE, TOKEN_FILE = DIR / "client.json", DIR / "token.json"
_lock = threading.RLock()
_session: dict[str, Any] = {}            # MCP session id, tool list: per run of the app


class McpError(RuntimeError):
    pass


class NotSignedIn(McpError):
    pass


def _http() -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(60.0, read=900.0), follow_redirects=True,
                        headers={"User-Agent": "ClipForgeStudio-MCP/1.0"})


# ---------------------------------------------------------------- sign-in (OAuth 2.1, PKCE, loopback redirect)
def _metadata(c: httpx.Client) -> dict[str, Any]:
    """Where to sign in: the connector names its authorization server, which describes its endpoints."""
    res = c.get(RESOURCE_META).raise_for_status().json()
    issuer = (res.get("authorization_servers") or [""])[0].rstrip("/")
    if not issuer:
        raise McpError("Higgsfield's connector didn't say where to sign in")
    u = urllib.parse.urlsplit(issuer)
    for url in (f"{issuer}/.well-known/oauth-authorization-server",
                f"{u.scheme}://{u.netloc}/.well-known/oauth-authorization-server{u.path}",
                f"{issuer}/.well-known/openid-configuration"):
        r = c.get(url)
        if r.status_code == 200 and "authorization_endpoint" in r.text:
            meta = r.json()
            meta["scopes_wanted"] = " ".join(res.get("scopes_supported") or ["openid", "offline_access"])
            return meta
    raise McpError("couldn't read Higgsfield's sign-in settings")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _client(c: httpx.Client, meta: dict[str, Any]) -> dict[str, Any]:
    """This app's registration with Higgsfield's sign-in server (made once, then reused)."""
    saved = store.read_json(CLIENT_FILE, {}) or {}
    if saved.get("client_id") and saved.get("issuer") == meta.get("issuer") and _port_free(int(saved.get("port") or 0)):
        return saved
    if not meta.get("registration_endpoint"):
        raise McpError("Higgsfield's sign-in server doesn't accept new apps, so this app can't connect through MCP")
    port = _free_port()
    redirect = f"http://127.0.0.1:{port}/callback"
    r = c.post(meta["registration_endpoint"], json={
        "client_name": CLIENT_NAME, "redirect_uris": [redirect], "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"], "token_endpoint_auth_method": "none", "application_type": "native",
        "scope": meta["scopes_wanted"]})
    if r.status_code not in (200, 201):
        raise McpError(f"Higgsfield wouldn't register this app ({r.status_code}): {r.text[:200]}")
    reg = r.json()
    saved = {"client_id": reg["client_id"], "client_secret": reg.get("client_secret") or "", "issuer": meta.get("issuer"),
             "port": port, "redirect": redirect}
    store.write_json(CLIENT_FILE, saved)
    return saved


class _Catch(http.server.BaseHTTPRequestHandler):
    got: dict[str, str] = {}

    def do_GET(self) -> None:  # noqa: N802
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        if "code" in q or "error" in q:
            _Catch.got = {k: v[0] for k, v in q.items()}
            body = ("<h2>ClipForge Studio is connected to Higgsfield.</h2><p>You can close this tab.</p>" if "code" in q
                    else "<h2>Higgsfield sign-in was not completed.</h2><p>Close this tab and try again from the app.</p>")
        else:
            body = "<p>Waiting for Higgsfield…</p>"
        data = f"<html><body style='font-family:Segoe UI;margin:60px'>{body}</body></html>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_a: Any) -> None:
        pass


def _token_request(c: httpx.Client, meta: dict[str, Any], client: dict[str, Any], form: dict[str, str]) -> dict[str, Any]:
    form = {**form, "client_id": client["client_id"]}
    auth = (client["client_id"], client["client_secret"]) if client.get("client_secret") else None
    r = c.post(meta["token_endpoint"], data=form, auth=auth, headers={"Accept": "application/json"})
    if r.status_code != 200:
        raise McpError(f"Higgsfield's sign-in server refused ({r.status_code}): {r.text[:200]}")
    return r.json()


def _save_token(tok: dict[str, Any], old: dict[str, Any] | None = None) -> dict[str, Any]:
    saved = {"access_token": tok["access_token"], "refresh_token": tok.get("refresh_token") or (old or {}).get("refresh_token", ""),
             "expires_at": time.time() + float(tok.get("expires_in") or 3600) - 60}
    store.write_json(TOKEN_FILE, saved)
    return saved


def login(log: Log = print, wait_seconds: float = 300.0) -> None:
    """Open the browser on Higgsfield's sign-in page and wait for the approval to come back."""
    with _lock, _http() as c:
        meta = _metadata(c)
        client = _client(c, meta)
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        state = secrets.token_urlsafe(24)
        url = meta["authorization_endpoint"] + "?" + urllib.parse.urlencode({
            "response_type": "code", "client_id": client["client_id"], "redirect_uri": client["redirect"],
            "scope": meta["scopes_wanted"], "state": state, "code_challenge": challenge, "code_challenge_method": "S256",
            "resource": SERVER})
        _Catch.got = {}
        server = http.server.HTTPServer(("127.0.0.1", int(client["port"])), _Catch)
        server.timeout = 1.0
        try:
            log("opening your browser to sign in to Higgsfield (approve ClipForge Studio there)")
            if not webbrowser.open(url):
                log("couldn't open a browser: open this address yourself: " + url)
            end = time.time() + wait_seconds
            while not _Catch.got and time.time() < end:
                server.handle_request()
                check_cancel()
        finally:
            server.server_close()
        got = _Catch.got
        if not got:
            raise McpError("The Higgsfield sign-in wasn't finished in the browser. Try again.")
        if got.get("error") or got.get("state") != state:
            raise McpError("Higgsfield sign-in failed: " + (got.get("error_description") or got.get("error") or "the reply didn't match"))
        _save_token(_token_request(c, meta, client, {"grant_type": "authorization_code", "code": got["code"],
                                                     "redirect_uri": client["redirect"], "code_verifier": verifier,
                                                     "resource": SERVER}))
        _session.clear()
        log("signed in to Higgsfield")


def logout() -> None:
    with _lock:
        TOKEN_FILE.unlink(missing_ok=True)
        _session.clear()


def signed_in() -> bool:
    return bool((store.read_json(TOKEN_FILE, {}) or {}).get("access_token"))


def _access(c: httpx.Client, force_refresh: bool = False) -> str:
    tok = store.read_json(TOKEN_FILE, {}) or {}
    if not tok.get("access_token"):
        raise NotSignedIn("Not signed in to Higgsfield yet: click Connect Higgsfield.")
    if force_refresh or time.time() >= float(tok.get("expires_at") or 0):
        if not tok.get("refresh_token"):
            raise NotSignedIn("The Higgsfield sign-in has expired: click Connect Higgsfield.")
        try:
            meta = _metadata(c)
            client = store.read_json(CLIENT_FILE, {}) or {}
            tok = _save_token(_token_request(c, meta, client, {"grant_type": "refresh_token",
                                                               "refresh_token": tok["refresh_token"]}), tok)
        except McpError as e:
            raise NotSignedIn(f"The Higgsfield sign-in has expired ({str(e)[:80]}): click Connect Higgsfield.") from e
    return tok["access_token"]


# ---------------------------------------------------------------- MCP over HTTP
def _read(r: httpx.Response, want_id: int | None) -> dict[str, Any] | None:
    """The JSON-RPC reply: either the body itself or the matching message in an event stream."""
    kind = r.headers.get("content-type", "")
    if "text/event-stream" not in kind:
        r.read()
        return r.json() if r.content.strip() else None
    data: list[str] = []
    for line in r.iter_lines():
        check_cancel()
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line.strip() and data:
            try:
                msg = json.loads("\n".join(data))
            except json.JSONDecodeError:
                msg = None
            data = []
            if isinstance(msg, dict) and (want_id is None or msg.get("id") == want_id) and ("result" in msg or "error" in msg):
                return msg
    if data:
        try:
            msg = json.loads("\n".join(data))
            if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                return msg
        except json.JSONDecodeError:
            pass
    return None


def _post(c: httpx.Client, body: dict[str, Any], retry: bool = True) -> dict[str, Any] | None:
    headers = {"Authorization": "Bearer " + _access(c), "Content-Type": "application/json",
               "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": _session.get("protocol", PROTOCOL)}
    if _session.get("id"):
        headers["Mcp-Session-Id"] = _session["id"]
    with c.stream("POST", SERVER, json=body, headers=headers) as r:
        if r.status_code == 401 and retry:
            r.read()
            _access(c, force_refresh=True)
            return _post(c, body, retry=False)
        if r.status_code == 401:
            raise NotSignedIn("Higgsfield no longer accepts this sign-in: click Connect Higgsfield.")
        if r.status_code == 404 and _session.get("id") and retry:      # the session ended: start a new one
            r.read()
            _session.clear()
            _hello(c)
            return _post(c, body, retry=False)
        if r.status_code >= 400:
            r.read()
            raise McpError(f"Higgsfield's connector answered {r.status_code}: {r.text[:300]}")
        if r.headers.get("mcp-session-id"):
            _session["id"] = r.headers["mcp-session-id"]
        return _read(r, body.get("id"))


def _hello(c: httpx.Client) -> None:
    if _session.get("ready"):
        return
    msg = _post(c, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": CLIENT_NAME, "version": "1.0"}}})
    if not msg or "error" in msg:
        raise McpError("Higgsfield's connector didn't start a session: " + json.dumps((msg or {}).get("error"))[:200])
    _session["protocol"] = (msg["result"] or {}).get("protocolVersion") or PROTOCOL
    _session["info"] = (msg["result"] or {}).get("serverInfo") or {}
    _session["instructions"] = (msg["result"] or {}).get("instructions") or ""
    _session["ready"] = True
    _post(c, {"jsonrpc": "2.0", "method": "notifications/initialized"})


_ids = iter(range(2, 10 ** 9))


def rpc(method: str, params: dict[str, Any] | None = None) -> Any:
    with _lock, _http() as c:
        _hello(c)
        msg = _post(c, {"jsonrpc": "2.0", "id": next(_ids), "method": method, **({"params": params} if params else {})})
    if msg is None:
        raise McpError(f"Higgsfield's connector gave no answer to {method}")
    if "error" in msg:
        err = msg["error"] or {}
        raise McpError(str(err.get("message") or err)[:400])
    return msg.get("result")


def tools(refresh: bool = False) -> list[dict[str, Any]]:
    """The connector's tools: [{name, description, inputSchema}]."""
    if refresh or "tools" not in _session:
        found, cursor = [], None
        while True:
            res = rpc("tools/list", {"cursor": cursor} if cursor else None) or {}
            found += res.get("tools") or []
            cursor = res.get("nextCursor")
            if not cursor:
                break
        _session["tools"] = found
    return _session["tools"]


def call(name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Call one tool. Returns its structured result when it has one, else its text parsed as JSON, else the text.
    Raises McpError with the tool's own message when the tool reports an error."""
    res = rpc("tools/call", {"name": name, "arguments": arguments or {}}) or {}
    text = "\n".join(p.get("text", "") for p in res.get("content") or [] if isinstance(p, dict) and p.get("type") == "text")
    if res.get("isError"):
        raise McpError(text.strip()[:600] or f"{name} failed")
    if res.get("structuredContent") is not None:
        return res["structuredContent"]
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


def instructions() -> str:
    return str(_session.get("instructions") or "")


if __name__ == "__main__":
    import sys

    cmd = (sys.argv[1:] or ["tools"])[0]
    if cmd == "login":
        login()
    elif cmd == "logout":
        logout()
        print("signed out")
    if cmd in ("login", "tools"):
        found = tools(refresh=True)
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / "tools.json").write_text(json.dumps({"server": _session.get("info"), "instructions": instructions(),
                                                    "tools": found}, indent=1), encoding="utf-8")
        print(f"{len(found)} tools:", ", ".join(t["name"] for t in found))
