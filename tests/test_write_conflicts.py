"""Conditional entity writes: a write from a stale read is refused, never applied."""

import contextlib
import uuid
from datetime import datetime

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

import kipp.facts as facts_mod
from kipp import mcp_server
from kipp.client import (
    ALL_COLLECTIONS,
    WriteConflict,
    collection_name,
    delete_entity,
    entity_to_point,
    get_entity,
    store_event,
    upsert_entity,
)
from kipp.facts import WRITE_ATTEMPTS, update_entity, write_entity
from kipp.maintenance import expire_facts
from kipp.models import Entity, Fact
from kipp.pipeline import run_extraction

NOW = datetime(2026, 11, 20, 12, 0, 0)


@pytest.fixture
def client(embedder, monkeypatch):
    dim = len(embedder.embed("dimension probe"))
    c = QdrantClient(":memory:")
    for name in ALL_COLLECTIONS:
        c.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
    monkeypatch.setattr(mcp_server, "get_client", lambda *a, **k: c)
    monkeypatch.setattr(mcp_server, "_embedder_instance", lambda: embedder)
    return c


def _entity(*texts, eid="person:alice"):
    return Entity(id=eid, type="person",
                  facts=[Fact(text=t, added="2026-11-01", source="test") for t in texts])


def _texts(client, eid="person:alice", domain="shared"):
    return [f.text for f in get_entity(client, eid, domain=domain).facts]


def _current(client, eid="person:alice", domain="shared"):
    return [f.text for f in get_entity(client, eid, domain=domain).facts if f.is_current]


def test_a_write_from_a_stale_read_is_refused(client, embedder):
    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    first = get_entity(client, "person:alice")
    second = get_entity(client, "person:alice")
    first.facts.append(Fact(text="Works at Initech.", added="2026-11-02", source="a"))
    write_entity(client, first, embedder, now=NOW)

    second.facts.append(Fact(text="Allergic to penicillin.", added="2026-11-02", source="b"))
    with pytest.raises(WriteConflict) as err:
        write_entity(client, second, embedder, now=NOW)
    assert (err.value.entity_id, err.value.domain) == ("person:alice", "shared")
    assert _texts(client) == ["Lives in London.", "Works at Initech."]


def test_a_create_that_finds_the_entity_taken_is_unconfirmed(client, embedder):
    from kipp.client import WriteUnconfirmed

    # Skipped, or landed and then replaced by a re-created entity: no way to tell.
    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    with pytest.raises(WriteUnconfirmed):
        write_entity(client, _entity("Lives in Leeds."), embedder, now=NOW)
    assert _texts(client) == ["Lives in London."]


def test_each_successful_write_moves_the_revision_on(client, embedder):
    entity = _entity("Lives in London.")
    write_entity(client, entity, embedder, now=NOW)
    first = entity.rev
    entity.facts.append(Fact(text="Works at Initech.", added="2026-11-02", source="a"))
    write_entity(client, entity, embedder, now=NOW)  # the writer's own copy stays usable
    assert first and entity.rev and entity.rev != first
    assert get_entity(client, "person:alice").rev == entity.rev


def test_an_entity_stored_before_revisions_takes_one_write_then_guards(client, embedder):
    legacy = _entity("Lives in London.")
    client.upsert(collection_name("shared", "entities"),
                  [entity_to_point(legacy, embedder.embed("x"))])  # no rev in the payload
    first = get_entity(client, "person:alice")
    second = get_entity(client, "person:alice")
    assert first.rev == "" and second.rev == ""

    first.facts.append(Fact(text="Works at Initech.", added="2026-11-02", source="a"))
    write_entity(client, first, embedder, now=NOW)
    from kipp.client import WriteUnconfirmed
    with pytest.raises(WriteUnconfirmed):  # a first write has no base revision to look for
        write_entity(client, second, embedder, now=NOW)
    assert _texts(client) == ["Lives in London.", "Works at Initech."]
    third = get_entity(client, "person:alice")
    write_entity(client, first, embedder, now=NOW)
    with pytest.raises(WriteConflict):  # guarded from then on
        write_entity(client, third, embedder, now=NOW)


def test_decisions_are_guarded_too(client, embedder):
    d = Entity(id="decision:db", type="decision",
               facts=[Fact(text="Use Postgres.", added="2026-11-01", source="t")])
    upsert_entity(client, d, embedder.embed("x"))
    stale = get_entity(client, "decision:db")
    d.facts.append(Fact(text="Pin version 16.", added="2026-11-02", source="t"))
    upsert_entity(client, d, embedder.embed("x"))
    with pytest.raises(WriteConflict):
        upsert_entity(client, stale, embedder.embed("x"))


def test_update_entity_retries_from_a_fresh_read(client, embedder):
    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    calls = {"n": 0}

    def change(entity):
        calls["n"] += 1
        if calls["n"] == 1:  # another writer lands between our read and our write
            other = get_entity(client, "person:alice")
            other.facts.append(Fact(text="Works at Initech.", added="2026-11-02", source="b"))
            write_entity(client, other, embedder, now=NOW)
        entity.facts.append(Fact(text="Allergic to penicillin.", added="2026-11-02", source="a"))
        return entity

    update_entity(client, embedder, "person:alice", change, now=NOW)
    assert calls["n"] == 2
    assert sorted(_texts(client)) == ["Allergic to penicillin.", "Lives in London.", "Works at Initech."]


def test_update_entity_gives_up_after_its_attempts(client, embedder, caplog):
    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    calls = {"n": 0}

    def change(entity):
        calls["n"] += 1
        other = get_entity(client, "person:alice")
        other.facts.append(Fact(text=f"Fact {calls['n']}.", added="2026-11-02", source="b"))
        write_entity(client, other, embedder, now=NOW)
        entity.facts.append(Fact(text="Never lands.", added="2026-11-02", source="a"))
        return entity

    with pytest.raises(WriteConflict):
        update_entity(client, embedder, "person:alice", change, now=NOW)
    assert calls["n"] == WRITE_ATTEMPTS
    assert "Never lands." not in _texts(client)
    assert len(_texts(client)) == 1 + WRITE_ATTEMPTS
    assert "gave up" in caplog.text


def test_update_entity_skips_a_missing_entity_without_create(client, embedder):
    assert update_entity(client, embedder, "person:nobody", lambda e: e, now=NOW) is None
    assert get_entity(client, "person:nobody") is None


def test_racing_memory_stores_keep_both_facts(client, embedder, monkeypatch):
    mcp_server.memory_store("person", "alice", "Lives in London.")
    real, state = facts_mod.write_entity, {"raced": False}

    def racing(client_, entity, *a, **kw):
        if not state["raced"]:  # a second memory_store lands while the first is mid-write
            state["raced"] = True
            mcp_server.memory_store("person", "alice", "Works at Initech.")
        return real(client_, entity, *a, **kw)

    monkeypatch.setattr(facts_mod, "write_entity", racing)
    out = mcp_server.memory_store("person", "alice", "Allergic to penicillin.")
    assert out["facts"] == 3
    assert sorted(_texts(client)) == ["Allergic to penicillin.", "Lives in London.", "Works at Initech."]


def test_a_supersession_racing_a_store_keeps_both(client, embedder, monkeypatch):
    mcp_server.memory_store("person", "alice", "Lives in London.")
    real, state = facts_mod.write_entity, {"raced": False}

    def racing(client_, entity, *a, **kw):
        if not state["raced"]:
            state["raced"] = True
            mcp_server.memory_store("person", "alice", "Plays chess.")
        return real(client_, entity, *a, **kw)

    monkeypatch.setattr(facts_mod, "write_entity", racing)
    out = mcp_server.memory_store("person", "alice", "Lives in Leeds.", supersedes="Lives in London.")
    assert out["superseded"] == "Lives in London."
    assert sorted(_current(client)) == ["Lives in Leeds.", "Plays chess."]
    assert "Lives in London." in _texts(client)  # kept as history


def test_expire_keeps_a_fact_stored_after_its_scroll(client, embedder, monkeypatch):
    seeded = _entity("Lives in London.", "Short-lived.")
    seeded.facts[1].expires = "2026-11-10T00:00:00"
    write_entity(client, seeded, embedder, now=NOW)
    real, state = facts_mod.get_entity, {"raced": False}

    def racing_read(client_, eid, **kw):
        if not state["raced"]:  # a store lands after expire scrolled, before it re-reads
            state["raced"] = True
            other = real(client_, eid, **kw)
            other.facts.append(Fact(text="Works at Initech.", added="2026-11-15", source="b"))
            write_entity(client_, other, embedder, now=NOW)
        return real(client_, eid, **kw)

    monkeypatch.setattr(facts_mod, "get_entity", racing_read)
    assert expire_facts(client, embedder, "shared", NOW) == 1
    assert state["raced"]
    assert sorted(_texts(client)) == ["Lives in London.", "Works at Initech."]


def test_extraction_does_not_resurrect_an_entity_deleted_mid_run(client, embedder, monkeypatch):
    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    text = "[person:alice] Moved to Leeds."
    store_event(client, str(uuid.uuid4()), text, embedder.embed(text), NOW.isoformat())
    real = facts_mod.get_entity

    def deleted_first(client_, eid, **kw):
        delete_entity(client_, eid, **kw)
        return real(client_, eid, **kw)

    monkeypatch.setattr(facts_mod, "get_entity", deleted_first)
    summary = run_extraction(client, embedder, now=NOW)
    assert summary["matched"] == 1  # it did try to write alice
    assert get_entity(client, "person:alice") is None


def test_a_landed_write_followed_before_its_read_back_is_not_reapplied(client, embedder, monkeypatch):
    # As from another host, which doesn't share this one's lock.
    monkeypatch.setattr(mcp_server, "label_lock", lambda *a: contextlib.nullcontext())
    mcp_server.memory_store("person", "alice", "Lives in London.")
    real, state = client.upsert, {"raced": False}

    def follow(*args, **kwargs):
        result = real(*args, **kwargs)
        if not state["raced"] and kwargs.get("collection_name") == "entities":
            state["raced"] = True  # B supersedes our fact after we land, before our read-back
            mcp_server.memory_store("person", "alice", "Lives in Paris.", supersedes="Lives in Leeds.")
        return result

    monkeypatch.setattr(client, "upsert", follow)
    out = mcp_server.memory_store("person", "alice", "Lives in Leeds.", supersedes="Lives in London.")
    assert out["superseded"] == "Lives in London."
    assert _current(client) == ["Lives in Paris."]
    assert _texts(client) == ["Lives in London.", "Lives in Leeds.", "Lives in Paris."]


def test_the_revision_history_is_bounded(client, embedder):
    from kipp.client import REV_HISTORY

    entity = _entity("Lives in London.")
    for _ in range(REV_HISTORY + 3):
        write_entity(client, entity, embedder, now=NOW)
    stored = get_entity(client, "person:alice")
    assert len(stored.revs) == REV_HISTORY and stored.revs[-1] == stored.rev == entity.rev


def test_an_event_whose_entity_was_deleted_mid_run_stays_pending(client, embedder, monkeypatch):
    from kipp.client import get_unextracted_events

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    text = "[person:alice] Moved to Leeds."
    store_event(client, str(uuid.uuid4()), text, embedder.embed(text), NOW.isoformat())
    real = facts_mod.get_entity

    def deleted_first(client_, eid, **kw):
        delete_entity(client_, eid, **kw)
        return real(client_, eid, **kw)

    monkeypatch.setattr(facts_mod, "get_entity", deleted_first)
    summary = run_extraction(client, embedder, now=NOW)
    assert summary["matched_events"] == 0
    assert [e["text"] for e in get_unextracted_events(client)] == [text]


def test_an_event_whose_entity_went_before_its_write_stays_pending(client, embedder, monkeypatch):
    from kipp.client import get_unextracted_events

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    text = "[person:alice] Moved to Leeds. Plays chess."
    store_event(client, str(uuid.uuid4()), text, embedder.embed(text), NOW.isoformat())
    real = facts_mod.get_entity

    def deleted_first(client_, eid, **kw):
        delete_entity(client_, eid, **kw)
        return real(client_, eid, **kw)

    monkeypatch.setattr(facts_mod, "get_entity", deleted_first)
    summary = run_extraction(client, embedder, now=NOW)
    assert get_entity(client, "person:alice") is None
    assert [e["text"] for e in get_unextracted_events(client)] == [text]
    assert summary["set_aside_events"] == []


def _after_first_entity_upsert(client, monkeypatch, then):
    real, state = client.upsert, {"done": False}

    def wrapped(*args, **kwargs):
        result = real(*args, **kwargs)
        if not state["done"] and kwargs.get("collection_name") == "entities":
            state["done"] = True
            then()
        return result

    monkeypatch.setattr(client, "upsert", wrapped)


def test_a_write_buried_past_the_history_is_unconfirmed_not_replayed(client, embedder, monkeypatch):
    from kipp.client import REV_HISTORY, WriteUnconfirmed

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)

    def bury():
        for i in range(REV_HISTORY):
            other = get_entity(client, "person:alice")
            other.facts.append(Fact(text=f"Follow-up {i}.", added="2026-11-02", source="b"))
            write_entity(client, other, embedder, now=NOW)

    _after_first_entity_upsert(client, monkeypatch, bury)
    calls = {"n": 0}

    def change(entity):
        calls["n"] += 1
        entity.facts.append(Fact(text="Mine.", added="2026-11-02", source="a"))
        return entity

    with pytest.raises(WriteUnconfirmed):
        update_entity(client, embedder, "person:alice", change, now=NOW)
    assert calls["n"] == 1  # never replayed
    assert _texts(client).count("Mine.") == 1


def test_a_store_whose_entity_is_deleted_before_its_read_back_stays_deleted(client, embedder, monkeypatch):
    mcp_server.memory_store("person", "alice", "Lives in London.")
    _after_first_entity_upsert(client, monkeypatch, lambda: delete_entity(client, "person:alice"))
    with pytest.raises(ValueError, match="deleted while storing"):  # no retry, so no re-create
        mcp_server.memory_store("person", "alice", "Mine.")
    assert get_entity(client, "person:alice") is None


def test_a_write_rewritten_by_an_older_kipp_before_its_read_back_is_unconfirmed(
    client, embedder, monkeypatch,
):
    from kipp.client import WriteUnconfirmed

    mcp_server.memory_store("person", "alice", "Lives in London.")

    def legacy_follow():  # reads our result and writes it back without revisions
        theirs = get_entity(client, "person:alice")
        theirs.facts.append(Fact(text="Plays chess.", added="2026-11-02", source="old"))
        client.upsert(collection_name("shared", "entities"), [entity_to_point(theirs, embedder.embed("x"))])

    _after_first_entity_upsert(client, monkeypatch, legacy_follow)
    with pytest.raises(WriteUnconfirmed):
        mcp_server.memory_store("person", "alice", "Lives in Leeds.", supersedes="Lives in London.")
    leeds = [f for f in get_entity(client, "person:alice").facts if f.text == "Lives in Leeds."]
    assert len(leeds) == 1


def test_a_skipped_write_is_a_conflict_even_with_a_full_history(client, embedder):
    from kipp.client import REV_HISTORY

    entity = _entity("Lives in London.")
    for _ in range(REV_HISTORY + 2):
        write_entity(client, entity, embedder, now=NOW)
    stale = get_entity(client, "person:alice")
    write_entity(client, entity, embedder, now=NOW)  # moves on past stale's revision
    with pytest.raises(WriteConflict):
        write_entity(client, stale, embedder, now=NOW)


def test_a_write_whose_entity_is_recreated_before_its_read_back_is_unconfirmed(
    client, embedder, monkeypatch,
):
    from kipp.client import WriteUnconfirmed

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)

    def recreate():  # a restore could carry our write into the new incarnation
        delete_entity(client, "person:alice")
        write_entity(client, _entity("Fresh start."), embedder, now=NOW)

    _after_first_entity_upsert(client, monkeypatch, recreate)
    calls = {"n": 0}

    def change(entity):
        calls["n"] += 1
        entity.facts.append(Fact(text="Mine.", added="2026-11-02", source="a"))
        return entity

    with pytest.raises(WriteUnconfirmed):
        update_entity(client, embedder, "person:alice", change, now=NOW)
    assert calls["n"] == 1
    assert _texts(client) == ["Fresh start."]


def test_a_create_buried_past_the_history_still_counts_as_landed(client, embedder, monkeypatch):
    from kipp.client import REV_HISTORY

    def bury():
        mcp_server.memory_store("person", "alice", "Lives in Paris.", supersedes="Lives in Leeds.")
        for i in range(REV_HISTORY):
            mcp_server.memory_store("person", "alice", f"Follow-up {i}.")

    _after_first_entity_upsert(client, monkeypatch, bury)
    mcp_server.memory_store("person", "alice", "Lives in Leeds.")
    leeds = [f for f in get_entity(client, "person:alice").facts if f.text == "Lives in Leeds."]
    assert len(leeds) == 1 and not leeds[0].is_current


def test_a_stale_write_does_not_recreate_a_deleted_entity(client, embedder):
    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    stale = get_entity(client, "person:alice")
    delete_entity(client, "person:alice")
    stale.facts.append(Fact(text="Mine.", added="2026-11-02", source="a"))
    assert write_entity(client, stale, embedder, now=NOW) is False
    assert get_entity(client, "person:alice") is None
    points, _ = client.scroll("facts", limit=10)
    assert points == []  # no orphaned fact points either


def test_repair_stops_before_stripping_facts_bound_for_a_deleted_target(client, embedder):
    from kipp.client import scroll_entities
    from kipp.repair import EXTRACT_SOURCE, apply_repair, plan_repair

    alice = _entity("[person:bob] Plays chess.", "Lives in London.")
    alice.facts[0].source = EXTRACT_SOURCE
    write_entity(client, alice, embedder, now=NOW)
    write_entity(client, _entity("Bob fact.", eid="person:bob"), embedder, now=NOW)
    entities = scroll_entities(client)
    plan = plan_repair(entities)
    assert plan.moves
    delete_entity(client, "person:bob")  # deleted after planning
    with pytest.raises(WriteConflict):
        apply_repair(client, embedder, "shared", entities, plan, NOW)
    assert "[person:bob] Plays chess." in _texts(client)


def test_an_entity_deleted_between_read_and_write_is_not_re_created(client, embedder, monkeypatch):
    from kipp.client import get_unextracted_events

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    text = "[person:alice] Moved to Leeds."
    store_event(client, str(uuid.uuid4()), text, embedder.embed(text), NOW.isoformat())
    real, state = facts_mod.get_entity, {"n": 0}

    def delete_after_read(client_, eid, **kw):
        entity = real(client_, eid, **kw)
        state["n"] += 1
        if state["n"] == 1:  # update_entity's read; the delete lands before its write
            delete_entity(client_, eid, **kw)
        return entity

    monkeypatch.setattr(facts_mod, "get_entity", delete_after_read)
    summary = run_extraction(client, embedder, now=NOW)
    assert get_entity(client, "person:alice") is None
    # Indistinguishable from a delete just after the write landed: set aside.
    assert get_unextracted_events(client) == []
    assert [i["reason"] for i in summary["set_aside_events"]] == ["unconfirmed"]


def test_memory_store_reports_a_delete_under_its_write(client, embedder, monkeypatch):
    mcp_server.memory_store("person", "alice", "Lives in London.")
    real, state = facts_mod.get_entity, {"n": 0}

    def delete_after_read(client_, eid, **kw):
        entity = real(client_, eid, **kw)
        state["n"] += 1
        if state["n"] == 1:
            delete_entity(client_, eid, **kw)
        return entity

    monkeypatch.setattr(facts_mod, "get_entity", delete_after_read)
    with pytest.raises(ValueError, match="deleted while storing"):
        mcp_server.memory_store("person", "alice", "Mine.")
    assert get_entity(client, "person:alice") is None


def test_a_retry_does_not_re_create_an_entity_deleted_after_the_conflict(client, embedder):
    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    calls = {"n": 0}

    def change(entity):
        calls["n"] += 1
        if calls["n"] == 1:  # another writer lands, then deletes, before our retry reads
            other = get_entity(client, "person:alice")
            write_entity(client, other, embedder, now=NOW)
            delete_entity(client, "person:alice")
        entity.facts.append(Fact(text="Mine.", added="2026-11-02", source="a"))
        return entity

    create = lambda: _entity()  # noqa: E731
    assert update_entity(client, embedder, "person:alice", change, now=NOW, create=create) is None
    assert get_entity(client, "person:alice") is None


def test_an_import_stopped_by_a_conflict_says_how_far_it_got(cli_env, embedder, monkeypatch, tmp_path):
    import json

    from click.testing import CliRunner

    import kipp.cli as cli_mod

    path = tmp_path / "export.json"
    path.write_text(json.dumps([
        {"id": f"person:{n}", "type": "person", "domain": "shared",
         "facts": [{"text": f"{n} fact.", "added": "2026-11-01", "source": "t"}]}
        for n in ("a", "b")
    ]))

    def fail_on_b(client, embedder, entity_id, change, **kw):
        if entity_id == "person:b":
            raise WriteConflict(entity_id, "shared")
        return update_entity(client, embedder, entity_id, change, **kw)

    monkeypatch.setattr(cli_mod, "update_entity", fail_on_b)
    result = CliRunner().invoke(cli_mod.main, ["import", str(path)])
    assert result.exit_code != 0
    assert "record 2 of 2" in result.output and "person:b was not imported" in result.output


@pytest.mark.parametrize("error", ["conflict", "unconfirmed"])
def test_extraction_handles_a_write_error_per_event_and_carries_on(
    client, embedder, monkeypatch, caplog, error,
):
    from kipp.client import WriteUnconfirmed, get_unextracted_events

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    write_entity(client, _entity("Bob fact.", eid="person:bob"), embedder, now=NOW)
    for text in ("[person:alice] Moved to Leeds.", "[person:bob] Plays chess."):
        store_event(client, str(uuid.uuid4()), text, embedder.embed(text), NOW.isoformat())
    real = facts_mod.write_entity
    exc = {"conflict": WriteConflict, "unconfirmed": WriteUnconfirmed}[error]

    def fail_alice(client_, entity, *a, **kw):
        if entity.id == "person:alice":
            raise exc(entity.id, "shared")
        return real(client_, entity, *a, **kw)

    monkeypatch.setattr(facts_mod, "write_entity", fail_alice)
    summary = run_extraction(client, embedder, now=NOW)
    assert "Plays chess." in _texts(client, "person:bob")
    pending = [e["text"] for e in get_unextracted_events(client)]
    if error == "conflict":
        # Provably not applied: retried by the next run.
        assert pending == ["[person:alice] Moved to Leeds."]
        assert summary["set_aside_events"] == []
        assert "left pending" in caplog.text
    else:
        # May have landed: set aside, never replayed (a replay could
        # re-assert a fact superseded since), and reported.
        assert pending == []
        [item] = summary["set_aside_events"]
        assert item["reason"] == "unconfirmed"
        [point] = client.retrieve("events", ids=[item["event"]], with_payload=True)
        assert point.payload["set_aside"] == "unconfirmed" and not point.payload.get("resolved")
        assert "set aside" in caplog.text


def test_extraction_sets_aside_an_event_whose_entity_went_during_the_write(client, embedder, monkeypatch):
    from kipp.client import get_unextracted_events

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    text = "[person:alice] Moved to Leeds."
    store_event(client, str(uuid.uuid4()), text, embedder.embed(text), NOW.isoformat())
    _after_first_entity_upsert(client, monkeypatch, lambda: delete_entity(client, "person:alice"))
    summary = run_extraction(client, embedder, now=NOW)
    monkeypatch.undo()
    # The write may have landed before the delete: never replayed, even
    # once the entity is re-created.
    assert get_unextracted_events(client) == []
    assert [i["reason"] for i in summary["set_aside_events"]] == ["unconfirmed"]
    write_entity(client, _entity("Unrelated."), embedder, now=NOW)
    run_extraction(client, embedder, now=NOW)
    assert _texts(client) == ["Unrelated."]


def test_an_extraction_retry_skips_an_event_another_run_settled(client, embedder, monkeypatch):
    from kipp.client import mark_event_extracted

    write_entity(client, _entity("Plays chess."), embedder, now=NOW)
    event_id = str(uuid.uuid4())
    text = "[person:alice] Plays chess."
    store_event(client, event_id, text, embedder.embed(text), NOW.isoformat())
    real, state = facts_mod.write_entity, {"n": 0}

    def other_run_wins_first(client_, entity, *a, **kw):
        state["n"] += 1
        if state["n"] == 1:  # another extractor applies and settles the event first
            mark_event_extracted(client_, event_id)
            raise WriteConflict(entity.id, "shared")
        return real(client_, entity, *a, **kw)

    monkeypatch.setattr(facts_mod, "write_entity", other_run_wins_first)
    summary = run_extraction(client, embedder, now=NOW)
    assert state["n"] == 1
    assert get_entity(client, "person:alice").facts[0].hit_count == 1
    assert summary["set_aside_events"] == []


def test_a_set_aside_event_is_not_requeued_by_capture(client, embedder):
    from kipp.client import mark_event_set_aside, retired_events

    event_id = str(uuid.uuid4())
    store_event(client, event_id, "text", embedder.embed("text"), NOW.isoformat())
    client.set_payload("events", payload={"extracted": True, "superseded_by": "x"}, points=[event_id])
    assert retired_events(client, [event_id], domain="shared") == {event_id: True}
    mark_event_set_aside(client, event_id, "unconfirmed")
    assert retired_events(client, [event_id], domain="shared") == {event_id: False}


def test_extraction_writes_a_tagged_event_whole_or_not_at_all(client, embedder, monkeypatch):
    from kipp.client import get_unextracted_events

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    text = "[person:alice] Moved to Leeds. Plays chess."
    store_event(client, str(uuid.uuid4()), text, embedder.embed(text), NOW.isoformat())
    calls = []

    def lose(client_, entity, *a, **kw):
        calls.append(entity.id)
        raise WriteConflict(entity.id, "shared")

    monkeypatch.setattr(facts_mod, "write_entity", lose)
    run_extraction(client, embedder, now=NOW)
    # One write per attempt carrying both sentences: nothing half-applied to replay.
    assert calls == ["person:alice"] * WRITE_ATTEMPTS
    assert _texts(client) == ["Lives in London."]
    assert [e["text"] for e in get_unextracted_events(client)] == [text]
    monkeypatch.undo()
    run_extraction(client, embedder, now=NOW)
    assert _texts(client) == ["Lives in London.", "Moved to Leeds.", "Plays chess."]


def test_extraction_sets_aside_an_event_written_to_one_entity_but_not_another(
    client, embedder, monkeypatch,
):
    import kipp.pipeline as pipeline_mod
    from kipp.client import get_unextracted_events
    from kipp.extract import ExtractionResult

    write_entity(client, _entity("Lives in London."), embedder, now=NOW)
    write_entity(client, _entity("Bob fact.", eid="person:bob"), embedder, now=NOW)
    event_id = str(uuid.uuid4())
    text = "Alice moved to Leeds. Bob plays chess."
    store_event(client, event_id, text, embedder.embed(text), NOW.isoformat())

    def split_match(batch, index, *a, **kw):  # stands in for untagged matching
        alice, bob = index.by_id["person:alice"], index.by_id["person:bob"]
        return ExtractionResult(
            matched=[("Alice moved to Leeds.", alice), ("Bob plays chess.", bob)],
            unmatched=[], events_processed=1, matched_event_ids={event_id},
            matched_events=[event_id, event_id],
        )

    real = facts_mod.write_entity

    def lose_bob(client_, entity, *a, **kw):
        if entity.id == "person:bob":
            raise WriteConflict(entity.id, "shared")
        return real(client_, entity, *a, **kw)

    monkeypatch.setattr(pipeline_mod, "extract_events_with_index", split_match)
    monkeypatch.setattr(facts_mod, "write_entity", lose_bob)
    summary = run_extraction(client, embedder, now=NOW)
    assert "Alice moved to Leeds." in _texts(client)
    # Alice's sentence landed: replaying the event could re-assert it after
    # it's superseded, so it's set aside, not left pending.
    assert get_unextracted_events(client) == []
    assert summary["set_aside_events"] == [{"event": event_id, "reason": "partial"}]


def test_a_move_does_not_re_create_a_target_deleted_after_a_conflict(client, embedder, monkeypatch):
    import kipp.split as split_mod
    from kipp.split import move_facts

    write_entity(client, _entity("Lives in London.", "Plays chess."), embedder, now=NOW)
    write_entity(client, _entity("Existing.", eid="person:alice-hobbies"), embedder, now=NOW)
    real, state = split_mod.write_entity, {"n": 0}

    def conflict_then_delete(client_, entity, *a, **kw):
        if entity.id == "person:alice-hobbies" and state["n"] == 0:
            state["n"] += 1
            other = get_entity(client_, entity.id)
            write_entity(client_, other, embedder, now=NOW)  # wins the race...
            try:
                return real(client_, entity, *a, **kw)
            finally:
                delete_entity(client_, entity.id)  # ...then the target is deleted before our retry
        return real(client_, entity, *a, **kw)

    monkeypatch.setattr(split_mod, "write_entity", conflict_then_delete)
    move_facts(client, embedder, "person:alice", "person:alice-hobbies", ["Plays chess."],
               domain="shared", now=NOW)
    assert get_entity(client, "person:alice-hobbies") is None
    assert "Plays chess." in _texts(client)


def test_a_source_retry_keeps_facts_whose_target_copy_went(client, embedder, monkeypatch):
    import kipp.split as split_mod
    from kipp.split import move_facts

    write_entity(client, _entity("Lives in London.", "Plays chess."), embedder, now=NOW)
    real, state = split_mod.write_entity, {"n": 0}

    def source_conflict_then_target_deleted(client_, entity, *a, **kw):
        if entity.id == "person:alice" and state["n"] == 0:
            state["n"] += 1
            other = get_entity(client_, entity.id)
            write_entity(client_, other, embedder, now=NOW)  # wins the race...
            try:
                return real(client_, entity, *a, **kw)
            finally:
                delete_entity(client_, "person:alice-hobbies")  # ...then the target goes
        return real(client_, entity, *a, **kw)

    monkeypatch.setattr(split_mod, "write_entity", source_conflict_then_target_deleted)
    result = move_facts(client, embedder, "person:alice", "person:alice-hobbies",
                        ["Plays chess."], domain="shared", now=NOW)
    assert state["n"] == 1
    assert get_entity(client, "person:alice-hobbies") is None
    assert "Plays chess." in _texts(client)  # its only copy now: kept
    assert result.moved == [] and result.left == ["Plays chess."]


def test_the_requeue_script_replays_repair_on_snapshot_entities(client, embedder, monkeypatch):
    import importlib.util
    from pathlib import Path

    from kipp.client import scroll_entities
    from kipp.repair import EXTRACT_SOURCE

    script = Path(__file__).parent.parent / "scripts" / "requeue_legacy_extracted.py"
    if not script.exists():
        pytest.skip("scripts/ not present (running from the sdist)")
    spec = importlib.util.spec_from_file_location("requeue_legacy_extracted", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dim = len(embedder.embed("probe"))
    monkeypatch.setattr(mod, "ensure_collections", lambda scratch: [
        scratch.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        for name in ALL_COLLECTIONS
    ])

    alice = _entity("[person:bob] Plays chess.", "Lives in London.")
    alice.facts[0].source = EXTRACT_SOURCE
    bob = _entity("Plays chess.", eid="person:bob")
    for e in (alice, bob):
        raw = entity_to_point(e, embedder.embed(e.id))  # legacy: stored before revisions
        client.upsert("entities", points=[raw])
    snapshot = scroll_entities(client)
    assert all(e.rev == "" for e in snapshot)
    # Absorbed into bob's matching fact; before the fix every replay write was a stale update.
    assert mod.repair_absorbers(snapshot, embedder, NOW) == {("person:bob", "Plays chess.", "2026-11-01")}

    fact, vector = bob.facts[0], embedder.embed("probe")
    point = mod.event_point(client, "shared", bob, fact, vector, NOW)
    assert "sensitive" not in point.payload
    client.upsert("events", points=[point])
    client.set_payload("events", {"sensitive": True}, points=[point.id])  # marked between two runs
    assert mod.event_point(client, "shared", bob, fact, vector, NOW).payload["sensitive"] is True
    fact.sensitive, fact.text = True, "Plays chess often."
    assert mod.event_point(client, "shared", bob, fact, vector, NOW).payload["sensitive"] is True
