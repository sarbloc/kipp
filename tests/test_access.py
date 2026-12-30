"""Restricted MCP servers: `kipp mcp --hide-sensitive` / `--only-cleared` (#97).

Every tool is called, through a restricted server, on two stores: one holding
hidden data and one that never did. The answers must match, errors included.
``CASES`` must name every registered tool, so adding a tool without deciding
what it may show fails here.
"""

import asyncio
import json
import re
import threading
from collections import Counter
from datetime import datetime

import pytest
from click.testing import CliRunner
from starlette.testclient import TestClient

from kipp import cli as cli_mod
from kipp import facts as facts_mod
from kipp import flush as flush_mod
from kipp import maintenance as maintenance_mod
from kipp import mcp_http, mcp_server
from kipp import split as split_mod
from kipp.access import Access, inherited, label_of, stricter
from kipp.cli import main
from kipp.client import (
    get_entity,
    get_event,
    mark_event_extracted,
    scroll_entities,
    set_event_label,
    store_event,
)
from kipp.facts import fact_point_id, write_entity
from kipp.labels import apply_labels, plan_labels
from kipp.locks import domain_lock
from kipp.models import Entity, Fact
from kipp.search import search_entities
from tests.test_flush import rec, spool
from tests.test_mcp_http import BASE, TOKEN, _call, _post, _rpc
from tests.test_mcp_server import mcp_env  # noqa: F401  (fixture)

DAY = "2026-03-10"
STAMP = f"{DAY}T12:00:00"
NEVER_YET = "2999-01-01"

SECRET = "Quokka salary is ninety"  # current fact beside visible ones
OLD_SECRET = "Quokka salary was eighty"  # superseded fact beside visible ones
LONE_SECRET = "Quokka diagnosis is confidential"  # the only fact of HIDDEN_ENTITY
EVENT_SECRET = "[person:alice] Quokka resigned on Monday."
HIDDEN_ENTITY = "person:quokka-health"
TO_HIDDEN_EVENT = f"[{HIDDEN_ENTITY}] Something fine happened."  # itself visible
MARKER = "quokka"

VISIBLE_EVENT_ID = "00000000-0000-4000-8000-000000000001"
HIDDEN_EVENT_ID = "00000000-0000-4000-8000-000000000002"
TO_HIDDEN_EVENT_ID = "00000000-0000-4000-8000-000000000003"

# (server access, label on the hidden data)
MODES = [
    pytest.param(Access.HIDE_SENSITIVE, True, id="hide-sensitive"),
    pytest.param(Access.ONLY_CLEARED, True, id="only-cleared"),
    pytest.param(Access.ONLY_CLEARED, None, id="only-cleared-unlabelled"),
]


def _fact(text, sensitive=False, **kw):
    return Fact(text=text, added=DAY, source="test", last_seen=DAY, sensitive=sensitive, **kw)


def _seed(client, embedder, hidden_label, *, hidden: bool, domain="shared"):
    """Visible data, plus with ``hidden`` everything a restricted server must not show."""
    def put(eid, facts, parent=None):
        entity = Entity(id=eid, type=eid.split(":")[0], facts=facts, last_updated=STAMP, parent=parent)
        assert write_entity(client, entity, embedder, domain=domain)

    secret = [
        _fact(SECRET, hidden_label, expires=NEVER_YET),
        _fact("Quokka badge number is six", hidden_label, expires=DAY),  # expired, not yet cleaned up
        _fact(OLD_SECRET, hidden_label, superseded_at=DAY, superseded_by=SECRET),
    ] if hidden else []
    put("person:alice", [
        _fact("Alice manages the auth team"),
        # Replaced by a hidden fact: its superseded_by quotes that fact.
        _fact("Alice earns a wage", superseded_at=DAY, superseded_by=SECRET if hidden else None),
        *secret,
    ])
    put("tool:helix", [_fact("Helix is a text editor")])
    put("person:alice-work", [_fact("Alice works from Leeds")], parent="person:alice")
    put("person:orphan", [_fact("Orphan plays chess")], parent=HIDDEN_ENTITY if hidden else None)
    put("decision:db", [_fact("Use Postgres for billing")])
    if hidden:
        put(HIDDEN_ENTITY, [_fact(LONE_SECRET, hidden_label)], parent="person:alice")
        put("decision:quokka", [_fact("Quokka is let go in June", hidden_label)])

    def event(eid, text, label):
        store_event(client, event_id=eid, text=text, vector=embedder.embed(text),
                    timestamp=STAMP, domain=domain, sensitive=label)

    event(VISIBLE_EVENT_ID, "[person:alice] Alice joined the platform group.", False)
    # Visible, but about an entity this server can't see: must look unmatched.
    event(TO_HIDDEN_EVENT_ID, TO_HIDDEN_EVENT, False)
    if hidden:
        event(HIDDEN_EVENT_ID, EVENT_SECRET, hidden_label)


# Calls per tool. They probe for the hidden data by name, text and id.
CASES = {
    "memory_store": [
        {"entity_type": "person", "entity_id": "alice", "content": "Alice has a dog"},
        {"entity_type": "person", "entity_id": "alice", "content": SECRET},
        {"entity_type": "person", "entity_id": "alice", "content": SECRET, "sensitive": True},
        {"entity_type": "person", "entity_id": "alice", "content": SECRET, "sensitive": False},
        {"entity_type": "person", "entity_id": "alice", "content": "Paid well", "supersedes": SECRET},
        {"entity_type": "person", "entity_id": HIDDEN_ENTITY, "content": "Runs daily"},
        {"entity_type": "person", "entity_id": "new", "content": "Is new", "parent": HIDDEN_ENTITY},
    ],
    "memory_get": [
        {"entity_id": "person:alice"}, {"entity_id": HIDDEN_ENTITY}, {"entity_id": "person:orphan"},
        {"entity_id": "decision:quokka"},
    ],
    "memory_list": [{}, {"entity_type": "person"}, {"entity_type": "decision"}, {"domain": "dev"}],
    "memory_search": [
        {"query": SECRET, "limit": 20}, {"query": LONE_SECRET, "limit": 20},
        {"query": OLD_SECRET, "limit": 20, "as_of": "2026-03-09"},
        {"query": "quokka", "limit": 20}, {"query": "Alice", "limit": 20, "entity_type": "person"},
        # What alice's own vector would be built from if nothing were hidden.
        {"query": "[person] person:alice. Alice manages the auth team", "limit": 20},
    ],
    "memory_move": [
        {"source_id": "person:alice", "target_id": "person:bob",
         "facts": [SECRET, OLD_SECRET, "Alice manages the auth team"]},
        {"source_id": HIDDEN_ENTITY, "target_id": "person:bob", "facts": [LONE_SECRET]},
        {"source_id": "tool:helix", "target_id": HIDDEN_ENTITY, "facts": ["Helix is a text editor"]},
        {"source_id": "tool:helix", "target_id": "person:alice", "facts": [SECRET]},
    ],
    "memory_event": [{"text": SECRET}, {"text": "Fine", "sensitive": False}, {"text": "X", "sensitive": True}],
    "memory_extract": [
        {"process_all": True}, {"process_all": True, "match_untagged": True, "threshold": 0.0},
    ],
    "memory_events_unextracted": [{}, {"limit": 1}],
    "memory_event_resolve": [
        {"event_id": HIDDEN_EVENT_ID}, {"event_id": VISIBLE_EVENT_ID, "created_entity_id": "person:alice"},
    ],
    "memory_embed": [{"text": SECRET}],
    "memory_stats": [{}],
}


def _answer(server, tool, arguments):
    """The tool's whole answer, or its error, as comparable data."""
    try:
        content, structured = asyncio.run(server.call_tool(tool, arguments))
    except Exception as exc:  # noqa: BLE001  (an error message is output too)
        return f"error: {exc}"
    text = json.dumps([c.text for c in content]) + "\n" + json.dumps(structured)
    if tool == "memory_event":  # a new random id
        text = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}", "ID", text)
    return text


def _comparable(answer):
    """``answer`` without write times, and scores to 6 places (float noise below that)."""
    answer = re.sub(r'\d{4}-\d\d-\d\dT[\d:.]+', "TIME", answer)
    return re.sub(r'(score\\?": )([\d.e-]+)', lambda m: f"{m[1]}{float(m[2]):.6f}", answer)


def _store(monkeypatch, embedder):
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    from kipp.client import ALL_COLLECTIONS

    client = QdrantClient(":memory:")
    for name in ALL_COLLECTIONS:
        client.create_collection(
            name, vectors_config=VectorParams(size=len(embedder.embed("x")), distance=Distance.COSINE))
    monkeypatch.setattr(mcp_server, "get_client", lambda *a, **k: client)
    monkeypatch.setattr(mcp_server, "_embedder_instance", lambda: embedder)
    return client


def _hidden_state(client, label):
    """Hidden facts and the hidden event, exactly as stored."""
    facts = Counter(
        (e.id, json.dumps({k: v for k, v in vars(f).items() if k != "embedding"}, sort_keys=True))
        for e in scroll_entities(client) for f in e.facts if _is_hidden(f, label)
    )
    return facts, get_event(client, HIDDEN_EVENT_ID, domain="shared")


def _is_hidden(fact, label):
    return MARKER in fact.text.lower() and fact.sensitive is label


def test_every_tool_has_cases():
    registered = {fn.__name__ for fn in mcp_server._TOOLS}
    assert registered == set(CASES), (
        "decide what this tool may show a restricted server (kipp.access), then add calls to CASES"
    )


@pytest.mark.parametrize("access,label", MODES)
@pytest.mark.parametrize("tool,arguments", [
    pytest.param(tool, args, id=f"{tool}-{i}") for tool, calls in CASES.items() for i, args in enumerate(calls)
])
def test_hidden_data_does_not_show(access, label, tool, arguments, embedder, monkeypatch):
    server = mcp_server.build_server(access=access)
    answers = []
    for hidden in (True, False):
        client = _store(monkeypatch, embedder)
        _seed(client, embedder, label, hidden=hidden)
        before = _hidden_state(client, label)
        answers.append(_answer(server, tool, arguments))
        if hidden:
            facts, event = _hidden_state(client, label)
            assert before[0] <= facts and event == before[1], "changed data it can't see"
    shown, reference = answers

    if MARKER not in json.dumps(arguments).lower():
        assert MARKER not in shown.replace(TO_HIDDEN_EVENT, "").lower()
    # What the call itself passed in may be echoed; anything beyond that is a leak.
    assert _comparable(shown) == _comparable(reference)
    if tool == "memory_search":
        assert MARKER not in shown.lower()


@pytest.mark.parametrize("tool", sorted(CASES))
def test_the_seed_would_leak_without_a_restriction(tool, embedder, monkeypatch):
    """The cases above can tell a filtering tool from one that doesn't filter."""
    if tool in ("memory_embed", "memory_event"):  # neither reads the store
        return
    server = mcp_server.build_server()
    differs = False
    for arguments in CASES[tool]:
        answers = []
        for hidden in (True, False):
            _seed(_store(monkeypatch, embedder), embedder, True, hidden=hidden)
            answers.append(_comparable(_answer(server, tool, arguments)))
        differs |= answers[0] != answers[1]
    if tool == "memory_event_resolve":  # an unrestricted server doesn't check that the id exists
        return
    assert differs


def test_restricted_keyword_search_covers_visible_facts_only(mcp_env, embedder, monkeypatch):  # noqa: F811
    _seed(mcp_env, embedder, True, hidden=True)
    monkeypatch.setattr("kipp.search.search_facts", lambda *a, **k: {})

    def found(query, **kw):
        return [(r.entity.id, r.score) for r in search_entities(
            mcp_env, query, embedder, access=Access.HIDE_SENSITIVE, **kw)]

    assert found("AUTH manages?") == [("person:alice", 0.5)]
    assert found("auth", entity_type="tool") == []
    assert found("quokka") == found("auth quokka") == found("?") == []


def test_search_checks_hits_against_the_entity(mcp_env, embedder, raw_upsert):  # noqa: F811
    """A fact just marked sensitive can still have its old, unlabelled search point."""
    mcp_server.memory_store("person", "bo", "Bo likes tea")
    mcp_server.memory_store("person", "bo", "Bo is ill")
    entity = get_entity(mcp_env, "person:bo")
    entity.facts[1].sensitive = True
    raw_upsert(mcp_env, entity, embedder.embed("x"))
    hit, = search_entities(mcp_env, "Bo is ill", embedder, access=Access.HIDE_SENSITIVE)
    assert [f.text for f in hit.entity.facts] == ["Bo likes tea"]
    assert hit.score < 0.99


def test_http_server_is_restricted_and_the_next_one_is_not(mcp_env, embedder):  # noqa: F811
    _seed(mcp_env, embedder, True, hidden=True)
    with TestClient(mcp_http.build_app(TOKEN, access=Access.HIDE_SENSITIVE), base_url=BASE) as client:
        got = _call(client, "memory_get", {"entity_id": "person:alice"})
        assert SECRET not in json.dumps(got)
        r = _post(client, _rpc("tools/call", {"name": "memory_search", "arguments": {"query": SECRET}}))
        assert MARKER not in r.text.lower()
    with TestClient(mcp_http.build_app(TOKEN), base_url=BASE) as client:
        assert SECRET in json.dumps(_call(client, "memory_get", {"entity_id": "person:alice"}))


def test_access_is_not_a_tool_argument():
    async def schemas(access):
        return {t.name: (t.description, t.inputSchema)
                for t in await mcp_server.build_server(access=access).list_tools()}

    full = asyncio.run(schemas(Access.ALL))
    assert asyncio.run(schemas(Access.HIDE_SENSITIVE)) == full
    assert not any("access" in s["properties"] for _, s in full.values())


# --- labels on writes -------------------------------------------------------

def _store_as(access, **arguments):
    server = mcp_server.build_server(access=access)
    return asyncio.run(server.call_tool("memory_store", {"entity_type": "person", "entity_id": "bo", **arguments}))[1]


def _labels(client, eid="person:bo"):
    return {f.text: f.sensitive for f in get_entity(client, eid).facts}


def test_default_output_has_no_label_until_one_is_set(mcp_env):  # noqa: F811
    mcp_server.memory_store("person", "bo", "Bo likes tea")
    assert "sensitive" not in mcp_server.memory_get("person:bo")["facts"][0]
    mcp_server.memory_store("person", "bo", "Bo is ill", sensitive=True)
    assert mcp_server.memory_get("person:bo")["facts"][1]["sensitive"] is True


def test_a_restricted_server_can_mark_but_not_clear(mcp_env):  # noqa: F811
    result = _store_as(Access.HIDE_SENSITIVE, content="Bo is ill", sensitive=True)
    assert "note" not in result and result["facts"] == 0
    result = _store_as(Access.HIDE_SENSITIVE, content="Bo likes tea", sensitive=False)
    assert result["note"] == mcp_server.CANT_CLEAR
    assert _labels(mcp_env) == {"Bo is ill": True, "Bo likes tea": None}
    assert "note" not in _store_as(Access.ALL, content="Bo likes tea", sensitive=False)
    assert _labels(mcp_env)["Bo likes tea"] is False


def test_sensitive_sticks_when_a_fact_is_stored_again(mcp_env):  # noqa: F811
    mcp_server.memory_store("person", "bo", "Bo is ill", sensitive=True)
    for again in (None, False):
        mcp_server.memory_store("person", "bo", "Bo is ill", sensitive=again)
        assert _labels(mcp_env) == {"Bo is ill": True}


def test_restating_a_hidden_fact_does_not_pile_up(mcp_env):  # noqa: F811
    for _ in range(3):
        _store_as(Access.HIDE_SENSITIVE, content="Bo is ill", sensitive=True)
        _store_as(Access.ONLY_CLEARED, content="Bo likes tea")
    assert len(get_entity(mcp_env, "person:bo").facts) == 2


def test_a_restated_hidden_fact_that_says_more_is_kept_beside_it(mcp_env, embedder):  # noqa: F811
    hidden = _fact("Bo is ill", None, expires=NEVER_YET)
    write_entity(mcp_env, Entity(id="person:bo", type="person", facts=[hidden], last_updated=STAMP), embedder)
    _store_as(Access.ONLY_CLEARED, content="Bo is ill", sensitive=True)
    stored = get_entity(mcp_env, "person:bo").facts
    assert [(f.sensitive, f.expires, f.hit_count) for f in stored] == [(None, NEVER_YET, 1), (True, None, 1)]


@pytest.mark.parametrize("passed,stored", [(None, True), (True, True), (False, False)])
def test_an_update_to_a_sensitive_fact_is_sensitive_unless_told_otherwise(mcp_env, passed, stored):  # noqa: F811
    mcp_server.memory_store("person", "bo", "Bo earns ten", sensitive=True)
    mcp_server.memory_store("person", "bo", "Bo earns twelve", supersedes="Bo earns ten", sensitive=passed)
    assert _labels(mcp_env) == {"Bo earns ten": True, "Bo earns twelve": stored}


def test_facts_take_their_events_label(mcp_env):  # noqa: F811
    mcp_server.memory_store("person", "bo", "Bo likes tea")
    mcp_server.memory_event("[person:bo] Bo resigned.", sensitive=True)
    mcp_server.memory_event("[person:bo] Bo cycles.")
    listed = {e["text"]: e.get("sensitive", "absent") for e in mcp_server.memory_events_unextracted()["events"]}
    assert listed == {"[person:bo] Bo resigned.": True, "[person:bo] Bo cycles.": "absent"}
    mcp_server.memory_extract(process_all=True)
    labels = _labels(mcp_env)
    assert [v for t, v in labels.items() if "resigned" in t] == [True]
    assert [v for t, v in labels.items() if "cycles" in t] == [None]


def test_a_move_keeps_the_stricter_label(mcp_env, embedder):  # noqa: F811
    text = "Bo is ill"
    for eid, label in (("person:bo", True), ("person:bo-health", None)):
        write_entity(mcp_env, Entity(id=eid, type="person", facts=[_fact(text, label)], last_updated=STAMP), embedder)
    mcp_server.memory_move("person:bo", "person:bo-health", [text])
    assert get_entity(mcp_env, "person:bo").facts == []
    assert _labels(mcp_env, "person:bo-health") == {text: True}


def test_a_restricted_move_leaves_a_hidden_copy_on_the_target(mcp_env, embedder):  # noqa: F811
    text = "Bo is ill"
    for eid, label in (("person:bo", None), ("person:bo-health", True)):
        write_entity(mcp_env, Entity(id=eid, type="person", facts=[_fact(text, label)], last_updated=STAMP), embedder)
    server = mcp_server.build_server(access=Access.HIDE_SENSITIVE)
    result = asyncio.run(server.call_tool("memory_move", {
        "source_id": "person:bo", "target_id": "person:bo-health", "facts": [text]}))[1]
    assert result["moved"] == [text] and result["created"] and result["target_facts"] == 1
    assert sorted((f.sensitive for f in get_entity(mcp_env, "person:bo-health").facts), key=str) == [None, True]


def test_a_hidden_fact_on_a_related_entity_does_not_change_a_move(mcp_env, embedder):  # noqa: F811
    """A second "Bo uses Linux" makes it unclear which one replaced Windows, so
    that history would stay behind and ``carried`` would give the copy away."""
    linux = _fact("Bo uses Linux", None)
    windows = _fact("Bo uses Windows", None, superseded_at=DAY, superseded_by=linux.text)
    hidden = _fact(linux.text, True, hit_count=5)
    for eid, facts, parent in (("person:bo", [windows, linux], None), ("person:bo-old", [hidden], "person:bo")):
        write_entity(mcp_env, Entity(id=eid, type="person", facts=facts, last_updated=STAMP, parent=parent), embedder)
    arguments = {"source_id": "person:bo", "target_id": "person:bo-tech", "facts": [linux.text]}
    server = mcp_server.build_server(access=Access.HIDE_SENSITIVE)
    assert asyncio.run(server.call_tool("memory_move", arguments))[1]["carried"] == 1


def test_marking_a_fact_updates_its_search_point(mcp_env):  # noqa: F811
    mcp_server.memory_store("person", "bo", "Bo is ill")
    mcp_server.memory_store("person", "bo", "Bo is ill", sensitive=True)
    points, _ = mcp_env.scroll("facts", with_payload=True)
    assert [p.payload.get("sensitive") for p in points] == [True]


def test_unlabelled_facts_keep_their_search_point_id():
    # Pinned: a different id would make every upgrade re-embed the whole store.
    assert fact_point_id("person:bo", _fact("Bo likes tea", None)) == "de420d29-a723-f410-97ae-c87270ed8cab"
    ids = {fact_point_id("person:bo", _fact("Bo likes tea", label)) for label in (None, True, False)}
    assert len(ids) == 3


@pytest.mark.parametrize("a,b,expected", [
    (True, False, True), (None, True, True), (None, False, None), (False, False, False), (None, None, None)])
def test_stricter(a, b, expected):
    assert stricter(a, b) is expected and stricter(b, a) is expected


def test_an_unreadable_label_counts_as_sensitive():
    assert label_of({"sensitive": "no"}) is True
    assert label_of({"sensitive": 0}) is True
    assert label_of({}) is None


def test_only_a_sensitive_fact_passes_its_label_on():
    assert inherited(None, _fact("x", True)) is True
    assert inherited(None, _fact("x", False)) is None
    assert inherited(None, None) is None


# --- CLI --------------------------------------------------------------------

@pytest.mark.parametrize("flags,access", [
    ([], Access.ALL), (["--hide-sensitive"], Access.HIDE_SENSITIVE), (["--only-cleared"], Access.ONLY_CLEARED)])
def test_mcp_flags(flags, access, monkeypatch):
    ran, built = [], []
    monkeypatch.setattr(mcp_server, "run", ran.append)
    monkeypatch.setattr(mcp_http, "build_app", lambda *a, access, **k: built.append(access))
    monkeypatch.setattr(mcp_http, "serve", lambda *a, **k: None)
    assert CliRunner().invoke(main, ["mcp", *flags]).exit_code == 0
    assert CliRunner().invoke(main, ["mcp", "--http", "--no-auth", *flags]).exit_code == 0
    assert (ran, built) == ([access], [access])


def test_mcp_flags_exclude_each_other(monkeypatch):
    monkeypatch.setattr(mcp_server, "run", lambda access: pytest.fail("started"))
    result = CliRunner().invoke(main, ["mcp", "--hide-sensitive", "--only-cleared"])
    assert result.exit_code == 2 and "not both" in result.output


def _cli(*args, code=0):
    result = CliRunner().invoke(main, list(args))
    assert result.exit_code == code, result.output
    return result.output


def test_cli_store_event_and_get(cli_env):
    store = ["store", "--type", "person", "--id", "bo", "--content"]
    _cli(*store, "Bo is ill", "--sensitive")
    _cli(*store, "Bo likes tea", "--not-sensitive")
    _cli(*store, "Bo runs")
    _cli(*store, "Bo is well", "--supersedes", "Bo is ill")
    assert _labels(cli_env) == {"Bo is ill": True, "Bo likes tea": False, "Bo runs": None, "Bo is well": True}
    out = _cli("get", "person:bo")
    assert out.count("[sensitive]") == 2 and out.count("[cleared]") == 1
    _cli("event", "Bo resigned", "--sensitive")
    points, _ = cli_env.scroll("events", with_payload=True)
    assert [p.payload["sensitive"] for p in points] == [True]


def test_export_and_import_keep_labels(cli_env, embedder, tmp_path):
    facts = [_fact("Bo is ill", True), _fact("Bo likes tea", False), _fact("Bo runs", None),
             _fact("Bo was ill", True, superseded_at=DAY)]
    write_entity(cli_env, Entity(id="person:bo", type="person", facts=facts, last_updated=STAMP), embedder)
    data = json.loads(_cli("export"))
    assert [f.get("sensitive", "absent") for f in data[0]["facts"]] == [True, False, "absent", True]
    assert _cli("export", "--format", "md").count("[sensitive]") == 2
    path = tmp_path / "export.json"
    path.write_text(json.dumps(data))
    expected = _labels(cli_env)
    _cli("delete", "person:bo", "--yes")
    _cli("import", str(path))
    assert _labels(cli_env) == expected
    # Onto a store where the labels were lost, superseded facts included.
    write_entity(cli_env, Entity(id="person:bo", type="person", facts=[_fact(f.text, None, superseded_at=f.superseded_at)
                 for f in facts], last_updated=STAMP, rev=get_entity(cli_env, "person:bo").rev), embedder)
    _cli("import", str(path))
    assert _labels(cli_env) == expected


# --- label-plan / label-apply -----------------------------------------------

def _plan(tmp_path, *flags, name="plan.json"):
    path = tmp_path / name
    _cli("label-plan", "-o", str(path), *flags)
    return path, json.loads(path.read_text())


def test_label_plan_round_trip(cli_env, embedder, tmp_path):
    store = ["store", "--type", "person", "--id", "bo", "--content"]
    _cli(*store, "Bo earns ten")
    _cli(*store, "Bo earns twelve", "--supersedes", "Bo earns ten")
    _cli(*store, "Bo likes tea")
    _cli(*store, "Bo is ill", "--sensitive")
    _cli("event", "Bo resigned")
    path, plan = _plan(tmp_path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert {e["text"] for e in plan["entries"]} == {"Bo earns ten", "Bo earns twelve", "Bo likes tea", "Bo resigned"}

    answers = {"Bo earns ten": True, "Bo earns twelve": True, "Bo likes tea": False, "Bo resigned": True}
    for e in plan["entries"]:
        e["sensitive"] = answers[e["text"]]
    path.write_text(json.dumps(plan))
    before = _labels(cli_env)
    assert "DRY-RUN" in _cli("label-apply", str(path))
    assert _labels(cli_env) == before
    assert "marked 3 sensitive, 1 fine to share; 0 already" in _cli("label-apply", str(path), "--apply")
    assert _labels(cli_env) == {"Bo earns ten": True, "Bo earns twelve": True, "Bo likes tea": False, "Bo is ill": True}
    points, _ = cli_env.scroll("events", with_payload=True)
    assert points[0].payload["sensitive"] is True
    # Running it again changes nothing, and nothing is left to sort.
    assert "marked 0 sensitive, 0 fine to share; 4 already" in _cli("label-apply", str(path), "--apply")
    assert _plan(tmp_path, name="again.json")[1] == {"entries": []}


def test_label_apply_is_the_way_to_clear_a_sensitive_fact(cli_env, tmp_path):
    _cli("store", "--type", "person", "--id", "bo", "--content", "Bo likes tea", "--sensitive")
    path, plan = _plan(tmp_path, "--include-labelled")
    plan["entries"][0]["sensitive"] = False
    path.write_text(json.dumps(plan))
    _cli("label-apply", str(path), "--apply")
    assert _labels(cli_env) == {"Bo likes tea": False}


def test_label_apply_refuses_a_label_changed_since(cli_env, tmp_path):
    store = ["store", "--type", "person", "--id", "bo", "--content", "Bo is ill"]
    _cli(*store)
    path, plan = _plan(tmp_path)
    _cli(*store, "--sensitive")
    plan["entries"][0]["sensitive"] = False
    plan["entries"].append({**plan["entries"][0], "text": "Never stored"})
    path.write_text(json.dumps(plan))
    out = _cli("label-apply", str(path), "--apply")
    assert "its label changed after the plan was made" in out and "not found" in out
    assert _labels(cli_env) == {"Bo is ill": True}


def _event_plan(client, sensitive, **flags):
    plan = plan_labels(client, ["shared"], **flags)
    for e in plan["entries"]:
        e["sensitive"] = sensitive
    return plan


def test_label_apply_waits_for_extraction_and_refuses_what_it_processed(mcp_env, embedder):  # noqa: F811
    _seed(mcp_env, embedder, None, hidden=False)
    event = mcp_server.memory_event("[person:alice] Alice resigned.")["id"]
    plan = _event_plan(mcp_env, True)
    plan["entries"] = [e for e in plan["entries"] if e.get("event") == event]
    results = []
    worker = threading.Thread(target=lambda: results.append(apply_labels(mcp_env, embedder, plan, apply=True)))
    with domain_lock("shared"):  # an extraction in progress, which has read the event
        worker.start()
        worker.join(0.3)
        assert worker.is_alive()
        mark_event_extracted(mcp_env, event)
    worker.join(10)
    (_, reason), = results[0].refused
    assert "processed after the plan was made" in reason and results[0].sensitive == 0
    assert "sensitive" not in get_event(mcp_env, event, domain="shared")


def test_labelling_a_turn_reaches_the_version_an_interrupted_flush_left(mcp_env, embedder):  # noqa: F811
    versions = {}
    for text in ("Bo resigned.", "Bo resigned. He is moving.", "Bo is fine."):
        versions[text] = mcp_server.memory_event(text)["id"]
    first, second, cleared = versions.values()
    mcp_env.set_payload("events", {"turn_id": "t1"}, points=[first, second, cleared])
    assert set_event_label(mcp_env, cleared, False, was=None, domain="shared")
    plan = {"entries": [{"domain": "shared", "event": first, "text": "Bo resigned.",
                         "label": None, "sensitive": True}]}
    apply_labels(mcp_env, embedder, plan, apply=True)
    assert [get_event(mcp_env, e, domain="shared")["sensitive"] for e in versions.values()] == [True, True, False]


def test_label_apply_again_finishes_an_interrupted_one(mcp_env, embedder, monkeypatch):  # noqa: F811
    mcp_server.memory_store("person", "bo", "Bo is ill")
    plan = {"entries": [{"domain": "shared", "entity": "person:bo", "text": "Bo is ill",
                         "label": None, "sensitive": True}]}

    def boom(*a, **k):
        raise RuntimeError("stopped")

    with monkeypatch.context() as m, pytest.raises(RuntimeError):
        m.setattr(facts_mod, "sync_fact_points", boom)
        apply_labels(mcp_env, embedder, plan, apply=True)

    def point_labels():
        return [p.payload.get("sensitive") for p in mcp_env.scroll("facts")[0]]

    assert _labels(mcp_env) == {"Bo is ill": True} and point_labels() == [None]
    assert apply_labels(mcp_env, embedder, plan, apply=True).already == 1
    assert point_labels() == [True]


@pytest.mark.parametrize("label", ["true", [], [False], [True, False]])
@pytest.mark.parametrize("access", [Access.HIDE_SENSITIVE, Access.ONLY_CLEARED])
def test_an_unreadable_label_is_not_counted(access, label, mcp_env):  # noqa: F811
    event = mcp_server.memory_event("Bo resigned.")["id"]
    mcp_env.set_payload("events", {"sensitive": label}, points=[event])
    token = mcp_server._access.set(access)
    try:
        assert mcp_server.memory_stats()["events"]["points"] == 0
    finally:
        mcp_server._access.reset(token)


def _restricted_resolve(event):
    token = mcp_server._access.set(Access.HIDE_SENSITIVE)
    try:
        mcp_server.memory_event_resolve(event)
    finally:
        mcp_server._access.reset(token)


@pytest.mark.parametrize("operation", [
    "move", "repair", "flush", "label", "import", "store", "replace", "cli store", "resolve", "expire",
])
def test_copying_and_labelling_wait_for_each_other(
    operation, mcp_env, cli_env, embedder, monkeypatch, tmp_path,  # noqa: F811
):
    """Each holds the domain's lock from the read to the write, or a copy could miss a label."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(cli_mod, "get_client", lambda *a, **k: mcp_env)
    write_entity(mcp_env, Entity(id="person:bo", type="person", facts=[
        _fact("Bo is ill", None),
        Fact(text="[person:al] Al resigned", added=DAY, source="extract", last_seen=DAY),
    ]), embedder, domain="shared")
    write_entity(mcp_env, Entity(id="person:al", type="person", facts=[]), embedder, domain="shared")
    event = mcp_server.memory_event("Bo resigned.")["id"]
    plan = {"entries": [{"domain": "shared", "entity": "person:bo", "text": "Bo is ill",
                         "label": None, "sensitive": True}]}
    exported = tmp_path / "export.json"
    exported.write_text(_cli("export"))
    spool(rec(1, "Bo is ill"))
    store = ["store", "--type", "person", "--id", "bo", "--content", "Bo is ill", "--sensitive"]
    run = {
        "move": lambda: mcp_server.memory_move("person:bo", "person:bo-health", ["Bo is ill"]),
        "repair": lambda: _cli("repair", "--domain", "shared", "--apply"),
        "flush": lambda: flush_mod.flush_spool(mcp_env, lambda: embedder),
        "label": lambda: apply_labels(mcp_env, embedder, plan, apply=True),
        "import": lambda: _cli("import", str(exported)),
        "store": lambda: mcp_server.memory_store("person", "bo", "Bo is ill", sensitive=True),
        "replace": lambda: mcp_server.memory_store("person", "bo", "Bo is well", supersedes="Bo is ill"),
        "cli store": lambda: _cli(*store),
        "resolve": lambda: _restricted_resolve(event),
        "expire": lambda: maintenance_mod.expire_events(mcp_env, "shared", datetime(2999, 1, 1)),
    }[operation]
    read = []
    for module, name in [
        (split_mod, "get_entity"), (cli_mod, "scroll_entities"), (flush_mod, "sensitive_turns"),
        (facts_mod, "get_entity"), (mcp_server, "get_event"), (maintenance_mod, "label_of"),
    ]:
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, real=real, **k: (read.append(1), real(*a, **k))[1])
    errors = []

    def work():
        try:
            run()
        except BaseException as exc:  # reported by the main thread
            errors.append(exc)

    worker = threading.Thread(target=work)
    with domain_lock("shared"):
        worker.start()
        worker.join(0.3)
        assert worker.is_alive() and not read
    worker.join(10)
    assert not worker.is_alive() and not errors and read


def test_an_ordinary_store_does_not_wait_for_an_extraction(mcp_env):  # noqa: F811
    worker = threading.Thread(target=lambda: mcp_server.memory_store("person", "bo", "Bo likes tea"))
    with domain_lock("shared"):
        worker.start()
        worker.join(10)
        assert not worker.is_alive()


def test_an_event_label_is_only_replaced_if_it_is_the_one_expected(mcp_env):  # noqa: F811
    event = mcp_server.memory_event("Bo resigned.")["id"]
    assert set_event_label(mcp_env, event, True, was=None, domain="shared")
    assert not set_event_label(mcp_env, event, False, was=None, domain="shared")
    assert get_event(mcp_env, event, domain="shared")["sensitive"] is True
    assert set_event_label(mcp_env, event, False, was=True, domain="shared")
    mark_event_extracted(mcp_env, event)
    assert not set_event_label(mcp_env, event, True, was=False, domain="shared")


def test_label_plan_does_not_overwrite(cli_env, tmp_path):
    path = tmp_path / "plan.json"
    path.write_text("mine")
    assert "already exists" in _cli("label-plan", "-o", str(path), code=1)
    assert path.read_text() == "mine"


@pytest.mark.parametrize("change,message", [
    ({"sensitive": "yes"}, "must be true, false or null"),
    ({"domain": "nope"}, "domain must be one of"),
    ({"event": "x"}, 'needs either "entity" or "event"'),
    ({"text": 3}, "must be strings"),
])
def test_label_apply_rejects_a_malformed_plan_before_writing(cli_env, tmp_path, change, message):
    _cli("store", "--type", "person", "--id", "bo", "--content", "Bo is ill")
    good = {"domain": "shared", "entity": "person:bo", "text": "Bo is ill", "label": None, "sensitive": True}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"entries": [good, {**good, **change}]}))
    assert message in _cli("label-apply", str(path), "--apply", code=1)
    assert _labels(cli_env) == {"Bo is ill": None}


def test_label_apply_rejects_contradicting_entries(cli_env, tmp_path):
    good = {"domain": "shared", "entity": "person:bo", "text": "Bo is ill", "label": None, "sensitive": True}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"entries": [good, {**good, "sensitive": False}]}))
    assert "contradicts" in _cli("label-apply", str(path), code=1)
