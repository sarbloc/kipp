"""Streamable-HTTP transport for the MCP server: `kipp mcp --http` (#70).

Same tools as the stdio server, for clients that can't launch a local
command: agents on another machine, cloud agents, a client behind a reverse
proxy. Every request needs ``Authorization: Bearer <token>``, with the token
taken from ``KIPP_MCP_TOKEN``. Only a loopback bind may run without one.

The server is stateless and answers with plain JSON: KIPP never pushes
anything to a client, so there's no session to keep, and a restart doesn't
strand connected clients.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
from typing import Any

from mcp.server.transport_security import TransportSecuritySettings

from kipp.access import Access

TOKEN_ENV = "KIPP_MCP_TOKEN"
MIN_TOKEN_LENGTH = 32
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PATH = "/mcp"

_LOOPBACK_NAMES = ["127.0.0.1", "localhost", "[::1]"]

ASGIApp = Any  # an ASGI callable


class ConfigError(ValueError):
    """The HTTP server can't start with these options."""


def bind_address(host: str) -> str:
    """The address to bind: ``localhost`` becomes 127.0.0.1.

    A name is bound to whatever the resolver says, and ``localhost`` can be
    mapped to a reachable interface; a numeric address can't be redirected.
    """
    return DEFAULT_HOST if host.strip().lower() == "localhost" else host.strip()


def is_loopback(host: str) -> bool:
    """A numeric loopback address. Names don't count: they can resolve anywhere."""
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def normalize_allowed_hosts(names: list[str]) -> list[str]:
    """``--allowed-host`` values, lowercased (Host matching is case-sensitive).

    Raises ConfigError for something that isn't a bare host name or address,
    such as a URL.
    """
    out = []
    for raw in names:
        name = raw.strip().lower()
        if not name or any(c in name for c in "/@?#* \t"):
            raise ConfigError(f"--allowed-host takes a host name, like kipp.example.com, not {raw!r}")
        out.append(_authority(name))
    return out


def _authority(host: str) -> str:
    """``host`` as it appears in a Host header: IPv6 addresses in brackets."""
    try:
        return f"[{host}]" if ipaddress.ip_address(host).version == 6 else host
    except ValueError:
        return host


def is_wildcard(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip("[]")).is_unspecified
    except ValueError:
        return False


def resolve_token(raw: str | None, *, host: str, no_auth: bool) -> str | None:
    """The bearer token to require, or None for ``--no-auth`` on loopback.

    Raises ConfigError for a missing, short or malformed token, or for
    ``--no-auth`` on an address other machines can reach.
    """
    if no_auth:
        if not is_loopback(host):
            raise ConfigError(
                f"--no-auth is only allowed on a loopback address, not {host!r}: "
                f"anyone who can reach the port could read and write memory"
            )
        return None
    token = (raw or "").strip()
    if not token:
        raise ConfigError(
            f"set {TOKEN_ENV} to the bearer token clients must send "
            f"(for example: export {TOKEN_ENV}=$(openssl rand -hex 32)), "
            f"or pass --no-auth on a loopback address"
        )
    if len(token) < MIN_TOKEN_LENGTH:
        raise ConfigError(f"{TOKEN_ENV} must be at least {MIN_TOKEN_LENGTH} characters")
    if not all("!" <= c <= "~" for c in token):
        raise ConfigError(f"{TOKEN_ENV} may only contain printable ASCII without spaces")
    return token


def transport_security(host: str, allowed_hosts: list[str]) -> TransportSecuritySettings:
    """Host and Origin checks (DNS rebinding protection), always on.

    The bound address is accepted, plus the usual loopback names on a
    loopback bind. ``allowed_hosts`` adds the names clients use to reach it:
    the machine's hostname, or a reverse proxy's public name. A wildcard bind
    (0.0.0.0, ::) has no name of its own, so it needs them. Each name is
    accepted with any port or none (a client on port 80 or 443 omits it).
    """
    if is_wildcard(host) and not allowed_hosts:
        raise ConfigError(
            f"binding to {host} needs --allowed-host for each name clients use "
            f"to reach this server (for example --allowed-host kipp.lan)"
        )
    names: list[str] = []
    if not is_wildcard(host):
        names.append(_authority(host.lower()))
    if is_loopback(host):
        names += _LOOPBACK_NAMES
    names += normalize_allowed_hosts(allowed_hosts)
    names = list(dict.fromkeys(names))
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[form for n in names for form in (n, f"{n}:*")],
        allowed_origins=[f"{scheme}://{form}" for n in names for scheme in ("http", "https")
                         for form in (n, f"{n}:*")],
    )


class CanonicalHost:
    """ASGI middleware: lowercase the Host and Origin headers.

    Host names are case-insensitive, but the SDK's Host and Origin checks
    compare exact strings against the (lowercased) allowlist.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope = {**scope, "headers": [
                (k, v.lower()) if k in (b"host", b"origin") else (k, v) for k, v in scope["headers"]
            ]}
        await self.app(scope, receive, send)


class BearerAuth:
    """ASGI middleware: every HTTP request must carry exactly one matching bearer token.

    Lifespan events pass through, so the MCP session manager still starts.
    The token is compared in constant time and never logged.
    """

    def __init__(self, app: ASGIApp, token: str):
        self.app = app
        self._token = token.encode()

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            # No websocket routes exist; refuse rather than pass through unchecked.
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        values = [v for k, v in scope["headers"] if k == b"authorization"]
        if len(values) == 1 and self._matches(values[0]):
            await self.app(scope, receive, send)
            return
        await _unauthorized(send, supplied=bool(values))

    def _matches(self, header: bytes) -> bool:
        scheme, _, credential = header.partition(b" ")
        return scheme.lower() == b"bearer" and hmac.compare_digest(credential.strip(), self._token)


async def _unauthorized(send: Any, *, supplied: bool) -> None:
    challenge = b'Bearer realm="kipp"' + (b', error="invalid_token"' if supplied else b"")
    body = json.dumps({"error": "unauthorized"}).encode()
    await send({
        "type": "http.response.start",
        "status": 401,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"www-authenticate", challenge),
        ],
    })
    await send({"type": "http.response.body", "body": body})


def build_app(
    token: str | None, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
    allowed_hosts: list[str] | None = None, access: Access = Access.ALL,
) -> ASGIApp:
    """The ASGI app serving the KIPP tools at ``PATH``. Raises ConfigError on bad options.

    ``access`` applies to every client of this server: there's one token.
    """
    from kipp.mcp_server import build_server

    server = build_server(
        threaded=True,
        access=access,
        host=host,
        port=port,
        streamable_http_path=PATH,
        stateless_http=True,
        json_response=True,
        transport_security=transport_security(host, allowed_hosts or []),
    )
    app = CanonicalHost(server.streamable_http_app())
    return BearerAuth(app, token) if token is not None else app


def serve(app: ASGIApp, *, host: str, port: int) -> None:
    import logging

    import uvicorn

    # qdrant-client's httpx logs every Qdrant call at INFO: noise in a long-running server.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(app, host=host, port=port, log_level="info")
