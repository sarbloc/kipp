"""Tests for kipp overlaps (#86): entities that cover the same ground."""

import json
import uuid

import numpy as np
import pytest
from click.testing import CliRunner
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import kipp.cli as cli_mod
from kipp.client import collection_name, upsert_entity
from kipp.models import Entity, Fact
from kipp.overlaps import FactIndex, check_index, find_overlaps, load_fact_index, nearest_elsewhere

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


def _entity(eid: str, n: int, superseded: int = 0) -> Entity:
    facts = [Fact(text=f"{eid} {i}", added="2026-01-01", source="t") for i in range(n)]
    facts += [
        Fact(text=f"{eid} old {i}", added="2026-01-01", source="t", superseded_at="2026-02-01")
        for i in range(superseded)
    ]
    return Entity(id=eid, type=eid.split(":")[0], facts=facts)


def test_check_index_flags_facts_missing_from_the_index():
    entities = [_entity("project:alpha", 3, superseded=2), _entity("project:alpha-app", 3)]
    assert check_index(_index(DUPES[:6]), entities) is None
    assert check_index(_index(DUPES[:4]), entities) == "fact index holds 4 of 6 current facts"
    assert check_index(FactIndex([], [], np.zeros((0, 0))), entities) == "fact index holds 0 of 6 current facts"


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


def test_cli_reports_pairs_per_domain(cli_env):
    _fill(cli_env, "dev", DUPES)
    _fill(cli_env, "personal", [("person:x", "x", _vec(0)), ("person:y", "y", _vec(1))])
    result = CliRunner().invoke(cli_mod.main, ["overlaps"])
    assert result.exit_code == 0, result.output
    assert "Overlapping entities:" in result.output
    assert "project:alpha (2/3, 67%)  <->  project:alpha-app (2/3, 67%)" in result.output
    assert "suggest: merge" in result.output
    assert "person:" not in result.output


def test_cli_lists_parent_pairs_separately(cli_env, embedder):
    _fill(cli_env, "dev", DUPES)
    upsert_entity(
        cli_env, Entity(id="project:alpha-app", type="project", parent="project:alpha", facts=[]),
        embedder.embed("project:alpha-app"), domain="dev",
    )
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0, result.output
    assert "Overlapping entities:" not in result.output
    assert "Parent facts nearest a topic entity:" in result.output
    assert "review 2 fact(s) on project:alpha that may belong on project:alpha-app" in result.output


def test_cli_json(cli_env):
    _fill(cli_env, "dev", DUPES)
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev", "--json"])
    assert result.exit_code == 0, result.output
    [pair] = json.loads(result.output)
    assert pair["kind"] == "overlap"
    assert pair["a"] == {"id": "project:alpha", "facts": 3, "votes": 2, "share": 0.667}
    assert pair["suggestion"] == "merge"
    assert pair["examples"][0]["score"] >= 0.6


def test_cli_with_nothing_to_report(cli_env):
    _fill(cli_env, "dev", DUPES[-2:])
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0
    assert result.output.strip() == "No overlapping entities found."


def test_cli_warns_about_a_missing_fact_index(cli_env):
    cli_env.delete_collection(collection_name("dev", "facts"))
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0
    assert "kipp reindex --domain dev" in result.output


def test_cli_skips_a_domain_whose_fact_index_was_never_backfilled(cli_env, embedder):
    upsert_entity(cli_env, _entity("project:alpha", 3), embedder.embed("alpha"), domain="dev")
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0
    assert "dev: fact index holds 0 of 3 current facts, run `kipp reindex --domain dev`. Skipped." in result.output


def test_cli_warns_when_the_fact_index_is_partial(cli_env, embedder):
    _fill(cli_env, "dev", DUPES)
    upsert_entity(cli_env, _entity("project:alpha", 3), embedder.embed("alpha"), domain="dev")
    upsert_entity(cli_env, _entity("project:alpha-app", 3), embedder.embed("app"), domain="dev")
    upsert_entity(cli_env, _entity("tool:other", 2), embedder.embed("other"), domain="dev")
    upsert_entity(cli_env, _entity("tool:unindexed", 2), embedder.embed("x"), domain="dev")
    result = CliRunner().invoke(cli_mod.main, ["overlaps", "--domain", "dev"])
    assert result.exit_code == 0
    assert "fact index holds 8 of 10 current facts" in result.output
    assert "Results may be incomplete." in result.output
    assert "suggest: merge" in result.output
