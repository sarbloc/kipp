"""Tests for kipp overlaps (#86): entities that cover the same ground."""

import json
import uuid

import numpy as np
import pytest
from click.testing import CliRunner
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import kipp.cli as cli_mod
from kipp.client import collection_name, get_entity, upsert_entity
from kipp.models import Entity, Fact
from kipp.overlaps import FactIndex, find_overlaps, load_fact_index, nearest_elsewhere, stale_entities

DIM = 16


def _vec(axis: int, lean: int | None = None, amount: float = 0.3) -> list[float]:
    """A unit vector on ``axis``, tilted towards ``lean`` so near-copies aren't identical."""
    v = np.zeros(DIM)
    v[axis] = 1.0
    if lean is not None:
        v[lean] = amount
    return (v / np.linalg.norm(v)).tolist()


def _index(rows: list[tuple[str, str, list[float]]]) -> FactIndex:
    return FactIndex(
        texts=[t for _, t, _ in rows],
        owners=[o for o, _, _ in rows],
        vectors=np.asarray([v for _, _, v in rows], dtype=np.float32),
    )


# Two entities about the same thing, plus one unrelated entity.
DUPES = [
    ("project:alpha", "alpha fact 0", _vec(0)),
    ("project:alpha", "alpha fact 1", _vec(1)),
    ("project:alpha", "alpha fact 2", _vec(2)),
    ("project:alpha-app", "app fact 0", _vec(0, 9)),
    ("project:alpha-app", "app fact 1", _vec(1, 9)),
    ("project:alpha-app", "app fact 5", _vec(5)),
    ("tool:other", "other fact 3", _vec(3)),
    ("tool:other", "other fact 4", _vec(4)),
]


def test_nearest_elsewhere_skips_same_entity():
    index = _index([
        ("a", "a0", _vec(0)),
        ("a", "a0 copy", _vec(0, 1, 0.01)),
        ("b", "b0", _vec(0, 2)),
    ])
    best, scores = nearest_elsewhere(index)
    assert best.tolist() == [2, 2, 0]
    assert scores[0] == pytest.approx(scores[2])


def test_nearest_elsewhere_with_one_entity_finds_nothing():
    best, scores = nearest_elsewhere(_index([("a", "x", _vec(0)), ("a", "y", _vec(1))]))
    assert best.tolist() == [-1, -1]
    assert np.isneginf(scores).all()


def test_nearest_elsewhere_is_the_same_across_chunks(monkeypatch):
    import kipp.overlaps as ov

    index = _index(DUPES)
    whole = nearest_elsewhere(index)
    monkeypatch.setattr(ov, "_CHUNK", 3)
    chunked = nearest_elsewhere(index)
    assert whole[0].tolist() == chunked[0].tolist()
    np.testing.assert_allclose(whole[1], chunked[1])


def test_mutual_overlap_suggests_merge():
    [o] = find_overlaps("dev", _index(DUPES), {})
    assert (o.kind, o.a, o.b) == ("overlap", "project:alpha", "project:alpha-app")
    assert (o.a_votes, o.a_facts, o.b_votes, o.b_facts) == (2, 3, 2, 3)
    assert o.suggestion == "merge"
    # Mutual neighbours: each fact pair is shown once, not once per direction.
    assert len(o.examples) == 2
    assert {frozenset((m.text, m.other)) for m in o.examples} == {
        frozenset(("alpha fact 0", "app fact 0")), frozenset(("alpha fact 1", "app fact 1")),
    }
    assert all(m.score >= 0.6 for m in o.examples)
    assert o.examples == sorted(o.examples, key=lambda m: -m.score)


def test_one_sided_overlap_suggests_folding_the_smaller_entity():
    rows = [
        ("project:big", f"big {i}", _vec(i)) for i in range(8)
    ] + [
        ("project:small", "small 0", _vec(0, 12)),
        ("project:small", "small 1", _vec(1, 12)),
        ("project:small", "small 2", _vec(2, 12)),
    ]
    [o] = find_overlaps("dev", _index(rows), {})
    # small's 3 facts all point at big; big's matching facts are 3 of 8.
    assert (o.a, o.a_votes, o.a_facts) == ("project:small", 3, 3)
    assert (o.b, o.b_votes, o.b_facts) == ("project:big", 3, 8)
    assert o.suggestion == "fold project:small into project:big, or make it a topic of project:big"


def test_weak_neighbours_do_not_vote():
    assert find_overlaps("dev", _index(DUPES), {}, threshold=0.99) == []


def test_min_overlap_and_min_facts_gate_the_pair():
    assert find_overlaps("dev", _index(DUPES), {}, min_overlap=0.7) == []
    assert find_overlaps("dev", _index(DUPES), {}, min_facts=3) == []


def test_parent_pair_reports_parent_facts_nearest_the_topic():
    parents = {"project:alpha-app": "project:alpha"}
    [o] = find_overlaps("dev", _index(DUPES), parents)
    assert (o.kind, o.a, o.b, o.a_votes) == ("parent", "project:alpha", "project:alpha-app", 2)
    assert o.suggestion == "review 2 fact(s) on project:alpha that may belong on project:alpha-app"
    assert {m.text for m in o.examples} == {"alpha fact 0", "alpha fact 1"}


def test_topic_facts_nearest_the_parent_are_expected():
    # Only the topic's facts point at the parent: nothing to report.
    rows = [("project:p", f"p {i}", _vec(i)) for i in range(6)] + [
        ("project:p-topic", "t 0", _vec(0, 12)),
        ("project:p-topic", "t 1", _vec(1, 12)),
    ]
    assert find_overlaps("dev", _index(rows), {"project:p-topic": "project:p"}, min_facts=3) == []


def test_merge_needs_min_facts_on_both_sides():
    # a: 1 of 2 facts nearest b (half, but 1 vote < --min-facts 2). b: 2 of 3.
    rows = [
        ("project:a", "a 0", _vec(0)),
        ("project:a", "a 6", _vec(6)),
        ("project:b", "b 0", _vec(0, 9)),
        ("project:b", "b 0 again", _vec(0, 10)),
        ("project:b", "b 7", _vec(7)),
    ]
    [o] = find_overlaps("dev", _index(rows), {})
    assert (o.a, o.a_votes, o.b, o.b_votes) == ("project:b", 2, "project:a", 1)
    assert o.suggestion == "fold project:b into project:a, or make it a topic of project:a"


def test_entity_smaller_than_min_facts_is_never_covered():
    # A single fact at the threshold is weak evidence, even if it's all a has.
    rows = [
        ("project:a", "a 0", _vec(0)),
        ("project:b", "b 0", _vec(0, 9)),
        ("project:b", "b 0 again", _vec(0, 10)),
        ("project:b", "b 7", _vec(7)),
    ]
    [o] = find_overlaps("dev", _index(rows), {})
    assert (o.a, o.a_votes, o.b, o.b_votes) == ("project:b", 2, "project:a", 1)
    assert o.suggestion.startswith("fold project:b into project:a")
    assert find_overlaps("dev", _index(rows[:2] + rows[3:]), {}) == []


def _entity(eid: str, texts, superseded=(), parent: str | None = None) -> Entity:
    facts = [Fact(text=t, added="2026-01-01", source="t") for t in texts]
    facts += [Fact(text=t, added="2026-01-01", source="t", superseded_at="2026-02-01") for t in superseded]
    return Entity(id=eid, type=eid.split(":")[0], facts=facts, parent=parent)


def _texts(rows, eid):
    return [t for o, t, _ in rows if o == eid]


def test_stale_entities_are_the_ones_whose_points_dont_match():
    entities = [
        # superseded facts have no current point
        _entity("project:alpha", _texts(DUPES, "project:alpha"), superseded=["old"]),
        # partly indexed: a fourth fact has no point
        _entity("project:alpha-app", _texts(DUPES, "project:alpha-app") + ["app fact 6"]),
        _entity("tool:empty", []),
        # same count, but one point still holds replaced text
        _entity("tool:changed", ["new text"]),
    ]
    rows = DUPES + [("tool:changed", "old text", _vec(8))]
    # tool:other has points but no entity: orphaned.
    assert stale_entities(_index(rows), entities) == {"project:alpha-app", "tool:other", "tool:changed"}
    assert stale_entities(_index(DUPES[:3]), entities[:1]) == set()


def test_without_drops_an_entitys_rows():
    index = _index(DUPES).without({"project:alpha-app", "tool:other"})
    assert index.owners == ["project:alpha"] * 3
    assert index.vectors.shape == (3, DIM)


def test_empty_index():
    assert find_overlaps("dev", FactIndex([], [], np.zeros((0, 0))), {}) == []


# --- loading from Qdrant and the CLI ---------------------------------------


def _point(entity_id: str, text: str, vector: list[float], current: bool = True) -> PointStruct:
    return PointStruct(
        id=str(uuid.uuid4()), vector=vector,
        payload={"entity_id": entity_id, "type": entity_id.split(":")[0], "text": text, "current": current},
    )


def _fill(client: QdrantClient, domain: str, rows, superseded=()) -> None:
    coll = collection_name(domain, "facts")
    if client.collection_exists(coll):
        client.delete_collection(coll)
    client.create_collection(coll, vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
    client.upsert(coll, points=[_point(*r) for r in rows] + [_point(*r, current=False) for r in superseded])


def test_load_skips_superseded_facts_and_missing_collections():
    client = QdrantClient(":memory:")
    assert load_fact_index(client, "dev") is None
    _fill(client, "dev", DUPES[:2], superseded=[("project:alpha", "old", _vec(7))])
    index = load_fact_index(client, "dev")
    assert sorted(index.texts) == ["alpha fact 0", "alpha fact 1"]
    assert index.vectors.shape == (2, DIM)
    np.testing.assert_allclose(np.linalg.norm(index.vectors, axis=1), 1.0, rtol=1e-5)


def _store(client, embedder, domain, rows, parents=None) -> None:
    """Fact points for ``rows`` plus an entity per owner holding those facts."""
    _fill(client, domain, rows)
    for eid in dict.fromkeys(o for o, _, _ in rows):
        entity = _entity(eid, _texts(rows, eid), parent=(parents or {}).get(eid))
        upsert_entity(client, entity, embedder.embed(eid), domain=domain)


def test_cli_reports_pairs_per_domain(cli_env, embedder):
    _store(cli_env, embedder, "dev", DUPES)
    _store(cli_env, embedder, "personal", [("person:x", "x", _vec(0)), ("person:y", "y", _vec(1))])
    result = CliRunner().invoke(cli_mod.main, ["overlaps"])
    assert result.exit_code == 0, result.output
    assert "Overlapping entities:" in result.output
    assert "project:alpha (2/3, 67%)  <->  project:alpha-app (2/3, 67%)" in result.output
    assert "suggest: merge" in result.output
    assert "person:" not in result.output
    assert "reindex" not in result.output


def test_cli_lists_parent_pairs_separately(cli_env, embedder):
    _store(cli_env, embedder, "dev", DUPES, parents={"project:alpha-app": "project:alpha"})
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0, result.output
    assert "Overlapping entities:" not in result.output
    assert "Parent facts nearest a topic entity:" in result.output
    assert "review 2 fact(s) on project:alpha that may belong on project:alpha-app" in result.output


def test_cli_json(cli_env, embedder):
    _store(cli_env, embedder, "dev", DUPES)
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev", "--json"])
    assert result.exit_code == 0, result.output
    [pair] = json.loads(result.output)
    assert pair["kind"] == "overlap"
    assert pair["a"] == {"id": "project:alpha", "facts": 3, "votes": 2, "share": 0.667}
    assert pair["suggestion"] == "merge"
    assert pair["examples"][0]["score"] >= 0.6


def test_cli_with_nothing_to_report(cli_env, embedder):
    _store(cli_env, embedder, "dev", DUPES[-2:])
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0
    assert result.output.strip() == "No overlapping entities found."


def test_cli_warns_about_a_missing_fact_index(cli_env):
    cli_env.delete_collection(collection_name("dev", "facts"))
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0
    assert "kipp reindex --domain dev" in result.output


def test_cli_leaves_out_partly_indexed_entities(cli_env, embedder):
    # alpha-app has 20 current facts but only 3 points: its 67% would really be 10%.
    _store(cli_env, embedder, "dev", DUPES)
    more = [f"app fact {i}" for i in range(10, 27)]
    grown = _entity("project:alpha-app", _texts(DUPES, "project:alpha-app") + more)
    grown.rev = get_entity(cli_env, "project:alpha-app", domain="dev").rev
    upsert_entity(cli_env, grown, embedder.embed("app"), domain="dev")
    upsert_entity(cli_env, _entity("tool:unindexed", ["u 0", "u 1"]), embedder.embed("x"), domain="dev")
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0
    assert "dev: 2 entities' fact points don't match their facts and were left out" in result.output
    assert "kipp reindex --domain dev" in result.output
    assert "alpha-app" not in result.output.split("left out")[1]
    assert "No overlapping entities found." in result.output
