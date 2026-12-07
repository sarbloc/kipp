"""Tests for the MCP server tools.

Covers the event→entity pipeline fix:
- memory_extract marks ONLY events that enriched an existing entity, leaving
  fully-unmatched events as new-entity candidates (no longer burned).
- memory_events_unextracted lists those candidates (oldest first, limit).
- memory_event_resolve marks an event extracted + records provenance.

Uses an in-memory Qdrant client and the deterministic MockEmbedder, reusing
the same fixture style as the existing suite (conftest `embedder`). The
mcp_server tools call module-level get_client()/_embedder_instance(); we
monkeypatch both to point at the in-memory store.

Note: local (in-memory) Qdrant requires point ids to be valid UUIDs, so
events are seeded with uuid4 ids — matching what the real memory_event tool
does in production.
"""

import uuid
from datetime import datetime, timedelta

import pytest

from kipp import mcp_server
from kipp.client import ALL_COLLECTIONS, store_event, upsert_entity
from kipp.merge import build_search_text
from kipp.models import Entity, Fact

NOW_ISO = "2026-03-10T12:00:00"
TODAY = "2026-03-10"


@pytest.fixture
def mcp_env(embedder, monkeypatch):
    """In-memory Qdrant + mock embedder wired into the mcp_server module.

    Collections are created at the mock embedder's actual vector dimension
    (rather than via ensure_collections, which hardcodes the 384-dim real
    model size). Returns the QdrantClient so tests can assert on the store.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    dim = len(embedder.embed("dimension probe"))
    client = QdrantClient(":memory:")
    for name in ALL_COLLECTIONS:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    monkeypatch.setattr(mcp_server, "get_client", lambda *a, **k: client)
    monkeypatch.setattr(mcp_server, "_embedder_instance", lambda: embedder)
    return client


def _seed_event(client, embedder, text, *, timestamp=NOW_ISO, domain="shared"):
    """Store one event, returning its id (a uuid4 string, as in production)."""
    event_id = str(uuid.uuid4())
    store_event(
        client,
        event_id=event_id,
        text=text,
        vector=embedder.embed(text),
        timestamp=timestamp,
        domain=domain,
    )
    return event_id


def _seed_entity(client, embedder, eid, etype, fact_texts, *, domain="shared"):
    """Upsert an entity; return (entity, its build_search_text)."""
    facts = [Fact(text=t, added=TODAY, source="test", last_seen=TODAY) for t in fact_texts]
    entity = Entity(id=eid, type=etype, facts=facts, last_updated=NOW_ISO)
    st = build_search_text(entity)
    upsert_entity(client, entity, embedder.embed(st), domain=domain)
    return entity, st


# ── memory_extract: stop the burn ────────────────────────

class TestMemoryExtractBurnFix:
    def test_only_matched_events_marked_extracted(self, mcp_env, embedder):
        client = mcp_env
        _, st = _seed_entity(
            client, embedder, "person:alice", "person", ["Manages the auth team"]
        )

        # The blob's fact sentence equals a fact row → matches deterministically.
        matched_id = _seed_event(client, embedder, st)

        # A distinct event that won't match at a 0.95 gate: MockEmbedder cosines
        # floor near 0.7, so only identical text clears 0.95 (see test_pipeline).
        unmatched_id = _seed_event(client, embedder, "grok quaffle.")

        result = mcp_server.memory_extract(
            domain="shared", process_all=True, threshold=0.95, match_untagged=True,
        )

        assert result["events_processed"] == 2
        assert result["matched_events"] == 1

        # The unmatched event must NOT be burned — it still surfaces.
        remaining = {
            e["id"] for e in mcp_server.memory_events_unextracted(domain="shared")["events"]
        }
        assert unmatched_id in remaining
        assert matched_id not in remaining

    def test_no_events_short_circuit(self, mcp_env):
        result = mcp_server.memory_extract(domain="shared", process_all=True)
        assert result == {
            "events_processed": 0,
            "matched": 0,
            "unmatched": 0,
            "matched_events": 0,
            "unmatched_samples": [],
            "unconfirmed_events": [],
        }


# ── memory_events_unextracted ────────────────────────────

class TestMemoryEventsUnextracted:
    def test_shape(self, mcp_env, embedder):
        client = mcp_env
        eid = _seed_event(client, embedder, "Something happened today.")
        out = mcp_server.memory_events_unextracted(domain="shared")
        assert set(out.keys()) == {"events", "returned"}
        assert out["returned"] == 1
        assert len(out["events"]) == 1
        ev = out["events"][0]
        assert set(ev.keys()) == {"id", "text", "timestamp"}
        assert ev["id"] == eid
        assert ev["text"] == "Something happened today."
        assert ev["timestamp"] == NOW_ISO

    def test_empty(self, mcp_env):
        out = mcp_server.memory_events_unextracted(domain="shared")
        assert out == {"events": [], "returned": 0}

    def test_oldest_first(self, mcp_env, embedder):
        client = mcp_env
        # Seed out of chronological order; expect oldest-first output.
        mid = _seed_event(client, embedder, "middle.", timestamp="2026-02-02T00:00:00")
        old = _seed_event(client, embedder, "oldest.", timestamp="2026-01-01T00:00:00")
        new = _seed_event(client, embedder, "newest.", timestamp="2026-03-03T00:00:00")
        out = mcp_server.memory_events_unextracted(domain="shared")
        ids = [e["id"] for e in out["events"]]
        assert ids == [old, mid, new]

    def test_respects_limit(self, mcp_env, embedder):
        client = mcp_env
        ids = []
        for i in range(5):
            ids.append(
                _seed_event(
                    client, embedder, f"event {i}.",
                    timestamp=f"2026-01-0{i + 1}T00:00:00",
                )
            )
        out = mcp_server.memory_events_unextracted(domain="shared", limit=2)
        assert out["returned"] == 2
        # Limit keeps the two oldest.
        assert [e["id"] for e in out["events"]] == ids[:2]

    def test_since_minutes_filters_old(self, mcp_env, embedder):
        client = mcp_env
        # since_minutes is relative to real utcnow(), so seed timestamps
        # relative to now rather than the fixed NOW_ISO used elsewhere.
        now = datetime.utcnow()
        recent = _seed_event(
            client, embedder, "recent.",
            timestamp=(now - timedelta(minutes=10)).isoformat(),
        )
        old = _seed_event(
            client, embedder, "stale.",
            timestamp=(now - timedelta(days=3)).isoformat(),
        )
        out = mcp_server.memory_events_unextracted(domain="shared", since_minutes=1440)
        ids = [e["id"] for e in out["events"]]
        assert out["returned"] == 1
        assert recent in ids
        assert old not in ids


# ── memory_event_resolve ─────────────────────────────────

class TestMemoryEventResolve:
    def test_marks_extracted(self, mcp_env, embedder):
        client = mcp_env
        eid = _seed_event(client, embedder, "Resolve me.")
        # Present before resolve.
        before = {e["id"] for e in mcp_server.memory_events_unextracted(domain="shared")["events"]}
        assert eid in before

        ret = mcp_server.memory_event_resolve(event_id=eid, domain="shared")
        assert ret == {"resolved": eid, "created_entity_id": None}

        # Gone after resolve.
        after = {e["id"] for e in mcp_server.memory_events_unextracted(domain="shared")["events"]}
        assert eid not in after

    def test_records_provenance(self, mcp_env, embedder):
        client = mcp_env
        eid = _seed_event(client, embedder, "Fed an entity.")
        ret = mcp_server.memory_event_resolve(
            event_id=eid, domain="shared", created_entity_id="person:bob"
        )
        assert ret == {"resolved": eid, "created_entity_id": "person:bob"}

        points = client.retrieve("events", ids=[eid], with_payload=True)
        payload = points[0].payload
        assert payload["extracted"] is True
        assert payload["resolved_into"] == "person:bob"

    def test_invalid_domain_rejected(self, mcp_env, embedder):
        with pytest.raises(ValueError):
            mcp_server.memory_event_resolve(event_id="x", domain="bogus")


def test_memory_store_warns_on_long_fact(mcp_env):
    assert "warning" not in mcp_server.memory_store("person", "al", "short fact")
    out = mcp_server.memory_store("person", "al", " ".join(["word"] * 50))
    assert "50 words" in out["warning"]
    # The fact is still stored whole.
    assert any(len(f["text"].split()) == 50 for f in mcp_server.memory_get("person:al")["facts"])


def test_memory_store_flags_oversized_entity_separately(mcp_env, monkeypatch):
    real = mcp_server.oversized_warning
    monkeypatch.setattr(mcp_server, "oversized_warning", lambda e: real(e, threshold=2))
    for text in ("likes tea", "lives in Leeds"):
        out = mcp_server.memory_store("person", "al", text)
        assert "oversized" not in out
    out = mcp_server.memory_store("person", "al", "plays chess on Sundays")
    assert "person:al has 3 current facts" in out["oversized"]
    assert "warning" not in out  # a short fact: no re-store prompt


def test_memory_store_indexes_facts_in_its_domain(mcp_env):
    mcp_server.memory_store("person", "al", "likes tea", domain="dev")
    mcp_server.memory_store("person", "al", "lives in Leeds", domain="dev")
    pts, _ = mcp_env.scroll("dev_facts", limit=10, with_payload=True)
    assert sorted(p.payload["text"] for p in pts) == ["likes tea", "lives in Leeds"]
    assert mcp_env.scroll("facts", limit=10)[0] == []


# ── topic entities: parent, children, memory_move (#52) ──

def test_memory_store_parent_links_child(mcp_env):
    mcp_server.memory_store("person", "al", "lives in Leeds", domain="dev")
    with pytest.raises(ValueError, match="not found"):
        mcp_server.memory_store("person", "al-health", "knee", domain="dev", parent="person:ghost")
    with pytest.raises(ValueError, match="own parent"):
        mcp_server.memory_store("person", "al", "x", domain="dev", parent="person:al")

    mcp_server.memory_store("person", "al-health", "bad knee", domain="dev", parent="person:al")
    # A later store without parent keeps it.
    mcp_server.memory_store("person", "al-health", "sees a physio", domain="dev")

    child = mcp_server.memory_get("person:al-health", domain="dev")
    assert (child["parent"], child["children"]) == ("person:al", [])
    assert mcp_server.memory_get("person:al", domain="dev")["children"] == ["person:al-health"]
    listed = {e["id"]: e["parent"] for e in mcp_server.memory_list(domain="dev")}
    assert listed == {"person:al": None, "person:al-health": "person:al"}


def test_memory_move_tool(mcp_env):
    mcp_server.memory_store("person", "al", "lives in Leeds", domain="dev")
    mcp_server.memory_store("person", "al", "bad knee", domain="dev")

    out = mcp_server.memory_move("person:al", "person:al-health", ["bad knee", "nope"], domain="dev")

    assert out == {
        "source": "person:al", "target": "person:al-health", "domain": "dev",
        "moved": ["bad knee"], "already": [], "unmatched": ["nope"], "left": [], "carried": 0,
        "created": True, "source_facts": 1, "target_facts": 1,
    }
    assert [f["text"] for f in mcp_server.memory_get("person:al-health", domain="dev")["facts"]] == ["bad knee"]
    assert mcp_server.memory_get("person:al", domain="dev")["children"] == ["person:al-health"]


# ── bi-temporal supersession via the MCP surface (issue #21) ──

class TestMemoryStoreSupersession:
    def test_supersedes_marks_old_fact(self, mcp_env):
        mcp_server.memory_store("person", "alice", "lives in London", domain="shared")
        out = mcp_server.memory_store(
            "person", "alice", "lives in Berlin",
            domain="shared", supersedes="lives in London",
        )
        assert out["superseded"] == "lives in London"
        # Count reflects CURRENT facts only — the retired London fact is excluded.
        assert out["facts"] == 1

        # memory_get is the full record — both facts present, old one superseded.
        ent = mcp_server.memory_get("person:alice", domain="shared")
        by_text = {f["text"]: f for f in ent["facts"]}
        assert by_text["lives in London"]["superseded_at"] is not None
        assert by_text["lives in London"]["superseded_by"] == "lives in Berlin"
        assert by_text["lives in Berlin"]["superseded_at"] is None

    def test_supersedes_uses_valid_from_as_supersession_date(self, mcp_env):
        # A backdated replacement must close the old fact at its valid_from, not
        # today — otherwise an as-of query in the gap sees both as valid (Codex
        # review, PR #23).
        mcp_server.memory_store("person", "alice", "lives in London", domain="shared")
        mcp_server.memory_store(
            "person", "alice", "lives in Berlin", domain="shared",
            supersedes="lives in London", valid_from="2026-01-01",
        )
        ent = mcp_server.memory_get("person:alice", domain="shared")
        by_text = {f["text"]: f for f in ent["facts"]}
        assert by_text["lives in London"]["superseded_at"] == "2026-01-01"
        assert by_text["lives in Berlin"]["valid_from"] == "2026-01-01"

    def test_supersedes_no_match_reports_none(self, mcp_env):
        out = mcp_server.memory_store(
            "person", "bob", "first fact", domain="shared", supersedes="nonexistent",
        )
        assert out["superseded"] is None

    def test_search_hides_superseded_by_default(self, mcp_env):
        mcp_server.memory_store("person", "alice", "lives in London", domain="shared")
        mcp_server.memory_store(
            "person", "alice", "lives in Berlin",
            domain="shared", supersedes="lives in London",
        )
        hits = mcp_server.memory_search("where does alice live", domain="shared")
        alice = next(h for h in hits if h["id"] == "person:alice")
        texts = {f["text"] for f in alice["facts"]}
        assert "lives in Berlin" in texts
        assert "lives in London" not in texts

    def test_search_trims_long_facts_to_the_minimum(self, mcp_env):
        total = mcp_server.SEARCH_FACTS_PER_HIT + 5
        for i in range(total):
            text = f"big project fact {i} " + " ".join(f"w{i}x{j}" for j in range(46))
            mcp_server.memory_store("project", "big", text, domain="shared")
        mcp_server.memory_store("project", "small", "small project fact", domain="shared")

        hits = {h["id"]: h for h in mcp_server.memory_search("project fact", domain="shared")}
        big, small = hits["project:big"], hits["project:small"]
        assert len(big["facts"]) == mcp_server.SEARCH_FACTS_PER_HIT
        assert big["facts_omitted"] == 5
        assert "facts_omitted" not in small
        # memory_get is the full record.
        assert len(mcp_server.memory_get("project:big", domain="shared")["facts"]) == total

    def test_search_returns_more_short_facts_within_budget(self, mcp_env):
        total = mcp_server.SEARCH_FACTS_PER_HIT + 5
        for i in range(total):
            mcp_server.memory_store("project", "big", f"big project fact {i}", domain="shared")

        hits = {h["id"]: h for h in mcp_server.memory_search("project fact", domain="shared")}
        assert len(hits["project:big"]["facts"]) == total
        assert "facts_omitted" not in hits["project:big"]

    def test_search_as_of_returns_historical_state(self, mcp_env, embedder):
        client = mcp_env
        # Seed with explicit dates so the as-of window is deterministic.
        old = Fact(
            text="lives in London", added="2026-01-01", source="test",
            last_seen="2026-01-01", superseded_at="2026-03-01",
            superseded_by="lives in Berlin",
        )
        new = Fact(
            text="lives in Berlin", added="2026-03-01", source="test",
            last_seen="2026-03-01", valid_from="2026-03-01",
        )
        entity = Entity(id="person:alice", type="person", facts=[old, new], last_updated=NOW_ISO)
        upsert_entity(client, entity, embedder.embed(build_search_text(entity)), domain="shared")

        # As of Feb → only the London fact was in effect.
        hist = mcp_server.memory_search("alice", domain="shared", as_of="2026-02-01")
        alice = next(h for h in hist if h["id"] == "person:alice")
        assert {f["text"] for f in alice["facts"]} == {"lives in London"}

        # Default (now) → only the current Berlin fact.
        cur = mcp_server.memory_search("alice", domain="shared")
        alice_now = next(h for h in cur if h["id"] == "person:alice")
        assert {f["text"] for f in alice_now["facts"]} == {"lives in Berlin"}

    def test_future_valid_from_rejected(self, mcp_env):
        # Future-effective dating is out of scope for now: the live view assumes
        # is_current == valid-now, which only holds for backdated/same-day facts.
        # memory_store must reject a future valid_from rather than half-apply it
        # (issue #24). Far-future date so it is always ahead of the real "today".
        mcp_server.memory_store("person", "alice", "lives in London", domain="shared")
        with pytest.raises(ValueError):
            mcp_server.memory_store(
                "person", "alice", "lives in Berlin", domain="shared",
                supersedes="lives in London", valid_from="2099-01-01",
            )


# ── as_of search: filter empties before applying the limit (issue #21) ──

class TestSearchTemporalLimit:
    def test_as_of_drops_empties_before_limit(self, mcp_env, embedder):
        client = mcp_env
        # Four CURRENT entities matching "status report" but only valid from a
        # date AFTER the as_of (so they project to empty for that historical
        # query), plus one valid then. They are current → they DO feed the vector
        # and rank highly, so at limit=1 the projected-empty ones must not consume
        # the slot (Codex review of PR #23). Old code sliced to limit BEFORE
        # projecting and would return an empty-fact hit instead. Seeded via
        # upsert_entity to bypass the future-valid_from store guard (issue #24);
        # 2026-05-01 is past the real "today" but ahead of the as_of date.
        for i in range(4):
            e = Entity(
                id=f"project:future{i}", type="project",
                facts=[Fact(
                    text=f"status report {i}", added="2026-05-01", source="t",
                    last_seen="2026-05-01", valid_from="2026-05-01",
                )],
                last_updated="2026-05-01T00:00:00",
            )
            upsert_entity(
                client, e,
                embedder.embed(build_search_text(e, now=datetime(2026, 5, 1))),
                domain="shared",
            )
        alive = Entity(
            id="project:alive", type="project",
            facts=[Fact(text="status report alive", added="2026-01-01", source="t",
                        last_seen="2026-01-01")],
            last_updated="2026-01-01T00:00:00",
        )
        upsert_entity(
            client, alive, embedder.embed(build_search_text(alive)), domain="shared"
        )

        hits = mcp_server.memory_search(
            "status report", domain="shared", as_of="2026-03-01", limit=1,
        )
        assert [h["id"] for h in hits] == ["project:alive"]


class TestFactsWithinBudget:
    def test_empty(self):
        assert mcp_server._facts_within_budget([]) == 0

    def test_long_facts_keep_the_minimum(self):
        texts = ["word " * 100] * 15
        assert mcp_server._facts_within_budget(texts) == mcp_server.SEARCH_FACTS_PER_HIT

    def test_fewer_than_minimum_all_kept(self):
        assert mcp_server._facts_within_budget(["word " * 200] * 3) == 3

    def test_short_facts_fill_the_budget_exactly(self):
        per = 20
        budget_facts = mcp_server.SEARCH_FACT_WORDS // per
        texts = [" ".join(["w"] * per)] * (budget_facts + 10)
        assert mcp_server._facts_within_budget(texts) == budget_facts

    def test_budget_counts_the_minimum_facts(self):
        # 10 facts of 39 words leave 10 words of budget: one 10-word fact fits, the next doesn't.
        texts = [" ".join(["w"] * 39)] * 10 + [" ".join(["w"] * 10)] * 3
        assert mcp_server._facts_within_budget(texts) == 11
