"""Garbage collection and compaction, per domain.

Shared by the ``kipp expire`` / ``kipp compact`` CLI commands. Each helper
works on exactly one domain so callers choose the blast radius explicitly; the
CLI loops over ``DOMAINS`` for ``--domain all`` (issue #32).
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import PointVectors

from kipp.access import label_of
from kipp.client import collection_name, point_to_entity, replace_with_markers, scroll_entities
from kipp.facts import prune_orphan_fact_points, sync_fact_points, update_entity
from kipp.locks import domain_lock
from kipp.models import Entity
from kipp.merge import MAX_FACTS, build_search_text, build_vector_text, compact, drop_expired


class EmbedderLike(Protocol):
    def embed(self, text: str) -> list[float]: ...


def expire_events(client: QdrantClient, domain: str, now: datetime) -> int:
    """Delete events in ``domain`` whose ``expires`` timestamp has passed.

    Returns the number of events expired. Events with no ``expires`` are kept.

    A captured turn marked sensitive leaves a marker behind: its ids and the
    label, no text. A session resumed later puts its last turn in the spool
    again, and a flush would otherwise store it unlabelled.
    """
    coll = collection_name(domain, "events")
    if not client.collection_exists(coll):
        return 0

    expired_ids: list = []
    marked: list[tuple[str, str]] = []  # (event id, turn id)
    offset = None
    # From the read to the delete, so a mark set in between isn't lost.
    with domain_lock(domain):
        while True:
            points, offset = client.scroll(
                collection_name=coll, limit=256, offset=offset,
                with_payload=["expires", "turn_id", "sensitive"],
            )
            for p in points:
                payload = p.payload or {}
                expires = payload.get("expires")
                if not expires or datetime.fromisoformat(expires) >= now:
                    continue
                if label_of(payload) is True and payload.get("turn_id"):
                    marked.append((p.id, payload["turn_id"]))
                else:
                    expired_ids.append(p.id)
            if offset is None:
                break

        # Write after the scroll completes so deletions can't shift pagination.
        replace_with_markers(client, marked, domain=domain)
        for i in range(0, len(expired_ids), 500):
            client.delete(collection_name=coll, points_selector=expired_ids[i : i + 500])
    return len(expired_ids) + len(marked)


def expire_facts(
    client: QdrantClient, embedder: EmbedderLike, domain: str, now: datetime,
) -> int:
    """Drop expired facts from every entity in ``domain``; re-embed changed ones.

    Returns the number of entities rewritten.
    """
    def change(entity: Entity) -> Entity | None:
        before = len(entity.facts)
        entity.facts = drop_expired(entity.facts, now)
        if len(entity.facts) == before:
            return None
        entity.last_updated = now.isoformat()
        return entity

    updated = 0
    for entity in scroll_entities(client, domain=domain):
        if len(drop_expired(entity.facts, now)) == len(entity.facts):
            continue
        # Re-read inside update_entity: a store since the scroll must survive.
        if update_entity(client, embedder, entity.id, change, domain=domain, now=now) is not None:
            updated += 1
    return updated


def compact_domain(
    client: QdrantClient,
    embedder: EmbedderLike,
    domain: str,
    now: datetime,
    max_facts: int = MAX_FACTS,
) -> int:
    """Compact every entity in ``domain`` holding more than ``max_facts`` facts.

    Returns the number of entities compacted.
    """
    def change(entity: Entity) -> Entity | None:
        if len(entity.facts) <= max_facts:
            return None
        return compact(entity, max_facts=max_facts, now=now)

    compacted = 0
    for entity in scroll_entities(client, domain=domain):
        if len(entity.facts) <= max_facts:
            continue
        if update_entity(client, embedder, entity.id, change, domain=domain, now=now) is not None:
            compacted += 1
    return compacted


def reindex_domain(
    client: QdrantClient, embedder: EmbedderLike, domain: str, now: datetime,
) -> int:
    """Rebuild every entity's vector, ``search_text`` payload and fact points in ``domain``.

    Vectors are only rebuilt when an entity is written, so a change to how they
    are built (``build_vector_text``, issue #49) reaches stored entities only
    through this pass; the same goes for backfilling the per-fact index. Facts
    are never rewritten: only the vector, the ``search_text`` payload and the
    derived fact points are. See ``_reindex_point`` for how a store that lands
    mid-pass is handled. Fact points left by entities that no longer exist are
    pruned at the end.

    Returns the number of entities re-embedded.
    """
    count = 0
    for kind in ("entities", "decisions"):
        coll = collection_name(domain, kind)
        if not client.collection_exists(coll):
            continue
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=coll, limit=100, offset=offset, with_payload=True,
            )
            for p in points:
                _reindex_point(client, embedder, coll, p, now, domain=domain)
                count += 1
            if offset is None:
                break
    prune_orphan_fact_points(client, domain, embedder)
    return count


REINDEX_ATTEMPTS = 5


def _reindex_point(
    client: QdrantClient, embedder: EmbedderLike, coll: str, point, now: datetime,
    *, domain: str,
) -> None:
    """Set one point's vector, ``search_text`` and fact points from its facts, race-safely.

    A concurrent writer (``memory_store``, extraction) may upsert the point
    between our read and our writes; ours would then pin a stale vector and
    keyword text onto its newer facts. So after writing, re-read the point
    and, if its facts changed, rebuild from the fresh copy. A writer that
    lands after our final re-read upserts its own consistent vector, so it
    can't be left stale either.
    """
    for _ in range(REINDEX_ATTEMPTS):
        entity = point_to_entity(point)
        client.update_vectors(
            collection_name=coll,
            points=[PointVectors(id=point.id, vector=embedder.embed(build_vector_text(entity, now=now)))],
        )
        client.set_payload(
            collection_name=coll,
            payload={"search_text": build_search_text(entity, now=now)},
            points=[point.id],
        )
        sync_fact_points(client, entity, embedder, domain=domain, rebuild=True)
        fresh = client.retrieve(coll, ids=[point.id], with_payload=True)
        if not fresh or fresh[0].payload.get("facts") == point.payload.get("facts"):
            return
        point = fresh[0]
    # Qdrant has no compare-and-set, so a writer hitting this one entity on every
    # attempt can still win the last race. Stop loudly rather than continue: the
    # entity's vector may now be stale, and a re-run (or its next write) fixes it.
    raise RuntimeError(
        f"reindex: {coll}/{point.payload.get('entity_id')} changed on each of "
        f"{REINDEX_ATTEMPTS} attempts, so its vector may be stale; re-run kipp reindex"
    )
