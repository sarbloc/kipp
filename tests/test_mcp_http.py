"""Tests for the streamable-HTTP MCP transport (`kipp mcp --http`, #70).

HTTP requests go through Starlette's TestClient, which runs the app's
lifespan (the MCP session manager) in-process: no port is opened. Tools hit
the in-memory Qdrant from test_mcp_server's ``mcp_env`` fixture.
"""

import asyncio
import threading

import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient

from kipp import mcp_http, mcp_server
from kipp.access import Access
from kipp.cli import main
from tests.test_mcp_server import mcp_env  # noqa: F401  (fixture)

TOKEN = "t" * 40
BASE = "http://127.0.0.1:8765"
ACCEPT = {"Accept": "application/json, text/event-stream"}


def _rpc(method, params=None, rpc_id=1):
    return {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params or {}}


def _post(client, body, *, token=TOKEN, headers=None):
    h = dict(ACCEPT)
    if token is not None:
        h["Authorization"] = f"Bearer {token}"
    h.update(headers or {})
    return client.post(mcp_http.PATH, json=body, headers=h)


def _call(client, name, arguments):
    r = _post(client, _rpc("tools/call", {"name": name, "arguments": arguments}))
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert not result.get("isError"), result
    # FastMCP wraps non-dict results as {"result": ...} in structuredContent.
    structured = result["structuredContent"]
    return structured["result"] if set(structured) == {"result"} else structured


@pytest.fixture
def http(mcp_env):  # noqa: F811
    with TestClient(mcp_http.build_app(TOKEN), base_url=BASE) as client:
        yield client


# --- token resolution -------------------------------------------------------

def test_token_required():
    with pytest.raises(mcp_http.ConfigError, match="KIPP_MCP_TOKEN"):
        mcp_http.resolve_token(None, host="127.0.0.1", no_auth=False)
    with pytest.raises(mcp_http.ConfigError, match="KIPP_MCP_TOKEN"):
        mcp_http.resolve_token("   ", host="127.0.0.1", no_auth=False)


def test_token_too_short():
    with pytest.raises(mcp_http.ConfigError, match="at least 32"):
        mcp_http.resolve_token("x" * 31, host="127.0.0.1", no_auth=False)


@pytest.mark.parametrize("bad", ["x" * 20 + " " + "x" * 20, "x" * 40 + "é"])
def test_token_must_be_header_safe(bad):
    with pytest.raises(mcp_http.ConfigError, match="printable ASCII"):
        mcp_http.resolve_token(bad, host="127.0.0.1", no_auth=False)


def test_token_is_stripped():
    assert mcp_http.resolve_token(f"  {TOKEN}\n", host="127.0.0.1", no_auth=False) == TOKEN


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "127.0.0.2"])
def test_no_auth_on_loopback(host):
    assert mcp_http.resolve_token(TOKEN, host=host, no_auth=True) is None


def test_localhost_binds_numeric():
    """A name binds wherever it resolves, so localhost is pinned to 127.0.0.1."""
    assert mcp_http.bind_address("localhost") == "127.0.0.1"
    assert mcp_http.bind_address(" LocalHost ") == "127.0.0.1"
    assert mcp_http.bind_address("::1") == "::1"
    assert mcp_http.bind_address("kipp.lan") == "kipp.lan"


# A name, even localhost, isn't trusted as loopback: it could resolve to a
# reachable interface. The CLI turns localhost into 127.0.0.1 first.
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "kipp.lan", "localhost"])
def test_no_auth_refused_off_loopback(host):
    with pytest.raises(mcp_http.ConfigError, match="loopback"):
        mcp_http.resolve_token(None, host=host, no_auth=True)


# --- host checks ------------------------------------------------------------

def test_wildcard_bind_needs_allowed_host():
    with pytest.raises(mcp_http.ConfigError, match="--allowed-host"):
        mcp_http.transport_security("0.0.0.0", [])
    with pytest.raises(mcp_http.ConfigError, match="--allowed-host"):
        mcp_http.transport_security("::", [])


def test_transport_security_hosts():
    loop = mcp_http.transport_security("127.0.0.1", ["kipp.example.com"])
    assert loop.enable_dns_rebinding_protection
    assert {"127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*", "[::1]:*"} <= set(loop.allowed_hosts)
    assert {"kipp.example.com", "kipp.example.com:*"} <= set(loop.allowed_hosts)
    assert {"https://kipp.example.com", "http://localhost:*"} <= set(loop.allowed_origins)

    other_loop = mcp_http.transport_security("127.0.0.2", [])
    assert {"127.0.0.2", "127.0.0.2:*", "localhost:*"} <= set(other_loop.allowed_hosts)

    lan = mcp_http.transport_security("192.168.1.5", [])
    assert lan.allowed_hosts == ["192.168.1.5", "192.168.1.5:*"]
    v6 = mcp_http.transport_security("fd00::5", [])
    assert v6.allowed_hosts == ["[fd00::5]", "[fd00::5]:*"]

    wild = mcp_http.transport_security("0.0.0.0", ["kipp.lan"])
    assert wild.allowed_hosts == ["kipp.lan", "kipp.lan:*"]


def test_allowed_hosts_lowercased():
    sec = mcp_http.transport_security("127.0.0.1", ["KIPP.Example.com"])
    assert "kipp.example.com:*" in sec.allowed_hosts
    assert "https://kipp.example.com" in sec.allowed_origins


@pytest.mark.parametrize("bad", ["https://kipp.lan", "kipp.lan/mcp", "", "  ", "user@kipp.lan", "*.lan"])
def test_allowed_host_must_be_a_name(bad):
    with pytest.raises(mcp_http.ConfigError, match="host name"):
        mcp_http.transport_security("127.0.0.1", [bad])


def test_mixed_case_allowed_host_accepts_requests(mcp_env):  # noqa: F811
    app = mcp_http.build_app(TOKEN, allowed_hosts=["KIPP.Example.com"])
    with TestClient(app, base_url="http://kipp.example.com") as client:
        assert _post(client, _rpc("tools/list")).status_code == 200


@pytest.mark.parametrize("bind,host_header", [
    ("127.0.0.2", "127.0.0.2:8765"),   # a loopback address other than 127.0.0.1
    ("127.0.0.1", "localhost"),         # port omitted, as on port 80
    ("127.0.0.1", "[::1]:8765"),
])
def test_loopback_host_headers_accepted(mcp_env, bind, host_header):  # noqa: F811
    with TestClient(mcp_http.build_app(TOKEN, host=bind), base_url=BASE) as client:
        assert _post(client, _rpc("tools/list"), headers={"Host": host_header}).status_code == 200


def test_unlisted_origin_refused(http):
    r = _post(http, _rpc("tools/list"), headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_unknown_host_header_refused(http):
    r = _post(http, _rpc("tools/list"), headers={"Host": "evil.example"})
    assert r.status_code == 421


def test_allowed_host_header_accepted(mcp_env):  # noqa: F811
    app = mcp_http.build_app(TOKEN, allowed_hosts=["kipp.example.com"])
    with TestClient(app, base_url="http://kipp.example.com") as client:
        assert _post(client, _rpc("tools/list")).status_code == 200


# --- auth -------------------------------------------------------------------

def test_missing_token_401(http):
    r = _post(http, _rpc("tools/list"), token=None)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == 'Bearer realm="kipp"'
    assert r.json() == {"error": "unauthorized"}


def test_wrong_token_401(http):
    r = _post(http, _rpc("tools/list"), token="u" * 40)
    assert r.status_code == 401
    assert 'error="invalid_token"' in r.headers["www-authenticate"]


@pytest.mark.parametrize("value", [f"Basic {TOKEN}", TOKEN, f"Bearer {TOKEN}x", "Bearer "])
def test_malformed_authorization_401(http, value):
    r = http.post(mcp_http.PATH, json=_rpc("tools/list"), headers={**ACCEPT, "Authorization": value})
    assert r.status_code == 401


def test_bearer_scheme_case_insensitive(http):
    r = http.post(mcp_http.PATH, json=_rpc("tools/list"),
                  headers={**ACCEPT, "Authorization": f"bearer {TOKEN}"})
    assert r.status_code == 200


def test_duplicate_authorization_401(http):
    headers = [*ACCEPT.items(), ("Authorization", f"Bearer {TOKEN}"), ("Authorization", f"Bearer {TOKEN}")]
    r = http.post(mcp_http.PATH, json=_rpc("tools/list"), headers=headers)
    assert r.status_code == 401


def test_other_paths_need_token_too(http):
    assert http.get("/", headers=ACCEPT).status_code == 401
    assert http.get("/", headers={**ACCEPT, "Authorization": f"Bearer {TOKEN}"}).status_code == 404


def test_websocket_refused():
    sent = []

    async def send(message):
        sent.append(message)

    async def inner(scope, receive, send):  # pragma: no cover - must not be reached
        raise AssertionError("websocket reached the app")

    asyncio.run(mcp_http.BearerAuth(inner, TOKEN)({"type": "websocket", "headers": []}, None, send))
    assert sent == [{"type": "websocket.close", "code": 1008}]


def test_no_auth_app_accepts_bare_requests(mcp_env):  # noqa: F811
    with TestClient(mcp_http.build_app(None), base_url=BASE) as client:
        assert _post(client, _rpc("tools/list"), token=None).status_code == 200


# --- tools over HTTP --------------------------------------------------------

def test_lists_every_tool(http):
    r = _post(http, _rpc("tools/list"))
    assert r.status_code == 200
    names = {t["name"] for t in r.json()["result"]["tools"]}
    assert names == {fn.__name__ for fn in mcp_server._TOOLS}
    assert {"memory_store", "memory_search", "memory_get"} <= names


def test_store_then_search_round_trip(http):
    stored = _call(http, "memory_store", {
        "entity_type": "preference", "entity_id": "editor", "content": "Favourite editor is Helix",
    })
    assert stored["id"] == "preference:editor"

    got = _call(http, "memory_get", {"entity_id": "preference:editor"})
    assert [f["text"] for f in got["facts"]] == ["Favourite editor is Helix"]

    hits = _call(http, "memory_search", {"query": "Favourite editor is Helix"})
    assert any(h["id"] == "preference:editor" for h in hits)


def test_tool_error_is_reported_not_raised(http):
    r = _post(http, _rpc("tools/call", {"name": "memory_get", "arguments": {"entity_id": "x", "domain": "nope"}}))
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["isError"]
    assert "Unknown domain" in result["content"][0]["text"]


# --- threading --------------------------------------------------------------

def test_http_tools_match_stdio_schemas():
    async def schemas(server):
        return {t.name: (t.description, t.inputSchema) for t in await server.list_tools()}

    assert asyncio.run(schemas(mcp_server.build_server(threaded=True))) == \
        asyncio.run(schemas(mcp_server.build_server()))


def test_threaded_tool_runs_off_the_event_loop():
    seen = {}

    def tool(x: int) -> int:
        seen["thread"] = threading.get_ident()
        return x + 1

    async def run():
        seen["loop"] = threading.get_ident()
        return await mcp_server._in_thread(tool)(x=1)

    assert asyncio.run(run()) == 2
    assert seen["thread"] != seen["loop"]


def test_slow_call_does_not_block_another():
    """A call parked in a worker thread leaves the loop free for the next one."""
    release = threading.Event()

    def slow() -> str:
        release.wait(5)
        return "slow"

    def fast() -> str:
        release.set()
        return "fast"

    async def run():
        return await asyncio.gather(mcp_server._in_thread(slow)(), mcp_server._in_thread(fast)())

    assert asyncio.run(run()) == ["slow", "fast"]
    assert release.is_set()


def test_embedder_loads_once_across_threads(monkeypatch):
    import kipp.embedder

    loads = []
    gate = threading.Barrier(8)

    class Fake:
        def __init__(self):
            loads.append(1)

    monkeypatch.setattr(kipp.embedder, "Embedder", Fake)
    monkeypatch.setattr(mcp_server, "_embedder", None)
    results = []

    def get():
        gate.wait()
        results.append(mcp_server._embedder_instance())

    threads = [threading.Thread(target=get) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1
    assert len({id(r) for r in results}) == 1


# --- CLI --------------------------------------------------------------------

@pytest.fixture
def served(monkeypatch):
    calls = {}

    def fake_serve(app, *, host, port):
        calls.update(app=app, host=host, port=port)

    monkeypatch.setattr(mcp_http, "serve", fake_serve)
    monkeypatch.delenv(mcp_http.TOKEN_ENV, raising=False)
    return calls


def test_cli_stdio_unchanged(monkeypatch):
    ran = []
    monkeypatch.setattr(mcp_server, "run", ran.append)
    result = CliRunner().invoke(main, ["mcp"])
    assert result.exit_code == 0, result.output
    assert ran == [Access.ALL]


@pytest.mark.parametrize("args", [["--host", "0.0.0.0"], ["--port", "9000"], ["--no-auth"],
                                  ["--allowed-host", "kipp.lan"]])
def test_cli_http_options_need_http(args, monkeypatch):
    monkeypatch.setattr(mcp_server, "run", lambda access: pytest.fail("stdio server started"))
    result = CliRunner().invoke(main, ["mcp", *args])
    assert result.exit_code == 2
    assert "need --http" in result.output


def test_cli_http_without_token_refuses(served):
    result = CliRunner().invoke(main, ["mcp", "--http"])
    assert result.exit_code == 2
    assert "KIPP_MCP_TOKEN" in result.output
    assert served == {}


def test_cli_http_serves_with_token(served, monkeypatch):
    monkeypatch.setenv(mcp_http.TOKEN_ENV, TOKEN)
    result = CliRunner().invoke(main, ["mcp", "--http"])
    assert result.exit_code == 0, result.output
    assert isinstance(served["app"], mcp_http.BearerAuth)
    assert (served["host"], served["port"]) == ("127.0.0.1", 8765)
    assert "http://127.0.0.1:8765/mcp" in result.output
    assert TOKEN not in result.output


def test_cli_http_no_auth_off_loopback_refuses(served):
    result = CliRunner().invoke(main, ["mcp", "--http", "--no-auth", "--host", "192.168.1.5"])
    assert result.exit_code == 2
    assert "loopback" in result.output
    assert served == {}


def test_cli_http_wildcard_needs_allowed_host(served, monkeypatch):
    monkeypatch.setenv(mcp_http.TOKEN_ENV, TOKEN)
    result = CliRunner().invoke(main, ["mcp", "--http", "--host", "0.0.0.0"])
    assert result.exit_code == 2
    assert "--allowed-host" in result.output
    ok = CliRunner().invoke(main, ["mcp", "--http", "--host", "0.0.0.0", "--port", "9000",
                                   "--allowed-host", "kipp.lan"])
    assert ok.exit_code == 0, ok.output
    assert "plain HTTP" in ok.output
    assert (served["host"], served["port"]) == ("0.0.0.0", 9000)


def test_cli_localhost_no_auth_binds_127(served):
    result = CliRunner().invoke(main, ["mcp", "--http", "--no-auth", "--host", "localhost"])
    assert result.exit_code == 0, result.output
    assert served["host"] == "127.0.0.1"


def test_cli_bad_allowed_host_refuses(served, monkeypatch):
    monkeypatch.setenv(mcp_http.TOKEN_ENV, TOKEN)
    result = CliRunner().invoke(main, ["mcp", "--http", "--allowed-host", "https://kipp.lan"])
    assert result.exit_code == 2
    assert "host name" in result.output
    assert served == {}


def test_cli_http_no_auth_on_loopback_warns(served):
    result = CliRunner().invoke(main, ["mcp", "--http", "--no-auth"])
    assert result.exit_code == 0, result.output
    assert "--no-auth" in result.output
    assert not isinstance(served["app"], mcp_http.BearerAuth)


# --- review fixes: host forms, locks, collection races ----------------------

def test_mixed_case_host_header_accepted(mcp_env):  # noqa: F811
    app = mcp_http.build_app(TOKEN, allowed_hosts=["kipp.example.com"])
    with TestClient(app, base_url=BASE) as client:
        r = _post(client, _rpc("tools/list"), headers={"Host": "KIPP.Example.com:8765"})
        assert r.status_code == 200


def test_ipv6_allowed_host_bracketed(mcp_env):  # noqa: F811
    sec = mcp_http.transport_security("::", ["fd00::5", "[fd00::6]"])
    assert {"[fd00::5]", "[fd00::5]:*", "[fd00::6]:*"} <= set(sec.allowed_hosts)
    assert "http://[fd00::5]:*" in sec.allowed_origins
    app = mcp_http.build_app(TOKEN, host="::", allowed_hosts=["fd00::5"])
    with TestClient(app, base_url=BASE) as client:
        r = _post(client, _rpc("tools/list"), headers={"Host": "[fd00::5]:8765"})
        assert r.status_code == 200


def test_host_lock_excludes_threads(tmp_path, monkeypatch):
    from kipp.locks import host_lock

    monkeypatch.setenv("HOME", str(tmp_path))
    order = []

    def second():
        with host_lock("extract-shared"):
            order.append("second")

    with host_lock("extract-shared"):
        t = threading.Thread(target=second)
        t.start()
        t.join(0.2)
        assert t.is_alive()  # blocked behind the first holder
        order.append("first")
    t.join(5)
    assert order == ["first", "second"]


def test_extraction_holds_domain_lock(monkeypatch):
    from contextlib import contextmanager

    from kipp import pipeline

    log = []

    @contextmanager
    def fake_lock(name):
        log.append(("lock", name))
        yield
        log.append(("unlock", name))

    def fake_fetch(client, *, since, domain):
        log.append(("fetch", domain))
        return []

    monkeypatch.setattr(pipeline, "host_lock", fake_lock)
    monkeypatch.setattr(pipeline, "get_unextracted_events", fake_fetch)
    pipeline.run_extraction(None, None, domain="dev")
    assert log == [("lock", "extract-dev"), ("fetch", "dev"), ("unlock", "extract-dev")]


class _RacingClient:
    """create_collection fails because another creator just won."""

    def __init__(self, exists_after):
        self.exists_after = exists_after
        self.indexes = []

    def create_collection(self, **kwargs):
        raise RuntimeError("Collection already exists")

    def collection_exists(self, name):
        return self.exists_after

    def create_payload_index(self, *args, **kwargs):
        self.indexes.append(args)


def test_record_collection_creation_tolerates_losing_race():
    from kipp.client import _create_record_collection

    client = _RacingClient(exists_after=True)
    _create_record_collection(client, "entities")
    assert len(client.indexes) == 3


def test_record_collection_creation_still_raises_real_errors():
    from kipp.client import _create_record_collection

    with pytest.raises(RuntimeError):
        _create_record_collection(_RacingClient(exists_after=False), "entities")
