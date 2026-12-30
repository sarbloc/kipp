"""Qdrant client wrapper: connection, collection setup, and CRUD helpers.

Collections are organised along two axes:
- **Domain** — `shared`, `dev`, or `personal`. Endurance writes per-domain;
  OpenClaw and existing callers default to `shared`.
- **Kind** — `entities`, `events`, or `decisions`. The original storage shape.

`shared` is the legacy default and uses the original collection names
(`entities`, `events`, `decisions`) for backward compatibility. Other
domains use `<domain>_<kind>` (e.g. `dev_entities`, `personal_events`).

All public CRUD helpers accept an optional `domain="shared"` kwarg, so
existing call sites continue to work unchanged.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from datetime import datetime
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointStruct,
    TextIndexParams,
    TokenizerType,
    UpdateMode,
    VectorParams,
)

# Config resolution and the domain list live in kipp.config, which imports
# only the standard library so the capture hook can load it without Qdrant.
# Re-exported here for existing importers.
from kipp.config import (  # noqa: F401
    CONFIG_ENV_VARS,
    DOMAINS,
    _config_search_paths,
    _xdg_config_home,
    load_config,
)
from kipp.access import Access, label_field, label_of
from kipp.models import Entity, Event, Fact

COLLECTION_KINDS = ["entities", "events", "decisions", "facts"]
VECTOR_SIZE = 384


def collection_name(domain: str, kind: str) -> str:
    """Resolve a (domain, kind) pair to a Qdrant collection name.

    `shared` keeps the legacy bare names so OpenClaw data isn't moved.
    Other domains are namespaced with `<domain>_<kind>`.
    """
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}; expected one of {DOMAINS}")
    if kind not in COLLECTION_KINDS:
        raise ValueError(f"Unknown kind {kind!r}; expected one of {COLLECTION_KINDS}")
    if domain == "shared":
        return kind
    return f"{domain}_{kind}"


ALL_COLLECTIONS = [collection_name(d, k) for d in DOMAINS for k in COLLECTION_KINDS]

# Back-compat alias for callers that imported the legacy 3-collection list.
COLLECTIONS = [collection_name("shared", k) for k in COLLECTION_KINDS]


def qdrant_connection(config: dict | None = None) -> tuple[str, str | None]:
    """Resolve the Qdrant (url, api_key) every client in this package uses."""
    config = config or load_config()
    qdrant_cfg = config.get("qdrant", {})
    url = qdrant_cfg.get("url", "http://127.0.0.1:6333")
    api_key_env = qdrant_cfg.get("api_key_env", "QDRANT_API_KEY")
    return url, os.environ.get(api_key_env)


def get_client(config: dict | None = None, timeout: int | None = None) -> QdrantClient:
    """Create a QdrantClient from config. ``timeout=None`` keeps the 5s default."""
    url, api_key = qdrant_connection(config)
    return QdrantClient(url=url, api_key=api_key, timeout=timeout)


def ensure_collections(client: QdrantClient) -> list[str]:
    """Create all (domain, kind) collections + indexes if missing.

    Returns the list of collection names that were freshly created.
    """
    created = []
    for domain in DOMAINS:
        for kind in COLLECTION_KINDS:
            name = collection_name(domain, kind)
            if client.collection_exists(name):
                continue
            if kind == "facts":
                ensure_fact_collection(client, domain)
            else:
                _create_record_collection(client, name)
            created.append(name)
    return created


def _create_record_collection(client: QdrantClient, name: str) -> None:
    try:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    except Exception:
        # Another process or thread created it first (both saw it missing): fine.
        if not client.collection_exists(name):
            raise
    # Index creation is idempotent, so a racing creator repeating it is harmless.
    client.create_payload_index(
        collection_name=name,
        field_name="search_text",
        field_schema=TextIndexParams(
            type="text",
            tokenizer=TokenizerType.WORD,
            min_token_len=2,
        ),
    )
    client.create_payload_index(name, "type", field_schema=PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "entity_id", field_schema=PayloadSchemaType.KEYWORD)


def ensure_fact_collection(client: QdrantClient, domain: str, size: int = VECTOR_SIZE) -> str:
    """Create the domain's per-fact search collection and its indexes if missing."""
    coll = collection_name(domain, "facts")
    if not client.collection_exists(coll):
        try:
            client.create_collection(
                collection_name=coll,
                vectors_config=VectorParams(size=size, distance=Distance.COSINE),
            )
        except Exception:
            # Another process created it first (both saw it missing): fine.
            if not client.collection_exists(coll):
                raise
        # Index creation is idempotent, so a racing creator repeating it is harmless.
        client.create_payload_index(coll, "entity_id", field_schema=PayloadSchemaType.KEYWORD)
        client.create_payload_index(coll, "type", field_schema=PayloadSchemaType.KEYWORD)
        client.create_payload_index(coll, "current", field_schema=PayloadSchemaType.BOOL)
    return coll


def entity_point_id(entity_id: str) -> str:
    """Deterministic UUID from entity_id for Qdrant point ID."""
    h = hashlib.sha256(entity_id.encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


# Revisions kept on each entity point. A write is recognised as landed while
# fewer than this many writes have followed it before its read-back.
REV_HISTORY = 16


class WriteError(Exception):
    """A conditional entity write that didn't confirm."""

    def __init__(self, message: str, entity_id: str, domain: str):
        super().__init__(message)
        self.entity_id = entity_id
        self.domain = domain


class WriteConflict(WriteError):
    """Another writer changed the entity since it was read; nothing was written."""

    def __init__(self, entity_id: str, domain: str):
        super().__init__(
            f"{domain}/{entity_id} changed since it was read; re-read and retry", entity_id, domain,
        )


class WriteUnconfirmed(WriteError):
    """The write may or may not have landed: too much happened before its read-back.

    Never retried automatically, since replaying a write that landed applies
    it twice. Check the entity before writing again.
    """

    def __init__(self, entity_id: str, domain: str):
        super().__init__(
            f"{domain}/{entity_id}: could not confirm the write landed (the entity was "
            "deleted or rewritten many times meanwhile); check it before retrying",
            entity_id, domain,
        )


def entity_to_point(entity: Entity, vector: list[float], rev: str | None = None) -> PointStruct:
    """Convert an Entity to a Qdrant PointStruct, stamped with revision ``rev``."""
    from kipp.merge import build_search_text

    payload = {
        "entity_id": entity.id,
        "type": entity.type,
        "search_text": build_search_text(entity),
        "facts": [
            {
                "text": f.text,
                "added": f.added,
                "source": f.source,
                "expires": f.expires,
                "last_seen": f.last_seen,
                "hit_count": f.hit_count,
                "valid_from": f.valid_from,
                "superseded_at": f.superseded_at,
                "superseded_by": f.superseded_by,
                **label_field(f.sensitive),
            }
            for f in entity.facts
        ],
        "last_updated": entity.last_updated,
        "parent": entity.parent,
    }
    if rev is not None:
        payload["rev"] = rev
        payload["revs"] = [*entity.revs, rev][-REV_HISTORY:]
        # A write with no base revision starts a new incarnation of the point.
        born = entity.born if entity.rev else rev
        if born is not None:
            payload["born"] = born
    return PointStruct(
        id=entity_point_id(entity.id),
        vector=vector,
        payload=payload,
    )


def point_to_entity(point) -> Entity:
    """Convert a Qdrant point (with payload) back to an Entity."""
    p = point.payload
    facts = [
        Fact(
            text=f["text"],
            added=f["added"],
            source=f["source"],
            expires=f.get("expires"),
            last_seen=f.get("last_seen"),
            hit_count=f.get("hit_count", 1),
            # Bi-temporal fields (issue #21); .get() so pre-existing payloads
            # without these keys load as None — no migration needed.
            valid_from=f.get("valid_from"),
            superseded_at=f.get("superseded_at"),
            superseded_by=f.get("superseded_by"),
            sensitive=label_of(f),
        )
        for f in p.get("facts", [])
    ]
    return Entity(
        id=p["entity_id"],
        type=p["type"],
        facts=facts,
        last_updated=p.get("last_updated", ""),
        parent=p.get("parent"),
        rev=p.get("rev") or "",
        revs=list(p.get("revs") or []),
        born=p.get("born"),
    )


def get_entity(
    client: QdrantClient, entity_id: str, *, domain: str = "shared",
) -> Optional[Entity]:
    """Retrieve a single entity by ID from the given domain. Returns None if missing.

    Decisions and entities live in different collections; this checks both within
    the same domain.
    """
    point_id = entity_point_id(entity_id)
    primary = collection_name(domain, "decisions" if entity_id.startswith("decision:") else "entities")
    fallback = collection_name(domain, "entities" if primary.endswith("decisions") else "decisions")

    if client.collection_exists(primary):
        points = client.retrieve(collection_name=primary, ids=[point_id], with_payload=True)
        if points:
            return point_to_entity(points[0])
    if client.collection_exists(fallback):
        points = client.retrieve(collection_name=fallback, ids=[point_id], with_payload=True)
        if points:
            return point_to_entity(points[0])
    return None


def upsert_entity(
    client: QdrantClient, entity: Entity, vector: list[float], *, domain: str = "shared",
) -> bool:
    """Upsert an entity into the appropriate (domain, kind) collection.

    Low-level primitive: it trusts the entity's facts to be already valid-time
    consistent (no future ``valid_from`` or ``superseded_at``). That invariant is
    enforced at the public write boundaries (``memory_store`` / CLI ``store`` /
    ``import``), not here, so the default ``is_current`` view stays equal to
    "valid now" (#24).

    The write is conditional on ``entity.rev``, the revision it was read at:
    if another writer has stored the entity since, nothing is written and
    ``WriteConflict`` is raised. On success ``entity.rev`` holds the new
    revision, so the same object can be written again. A new entity
    (``rev`` None) is insert-only; any other write is update-only, so a
    write never re-creates an entity deleted since it was read.

    Returns False if the entity is gone by the read-back (deleted since),
    True otherwise.

    A skipped upsert reports success, so the point is read back and the
    outcome decided by one rule: retrying is safe exactly when what this
    write stored is no longer there.

    - Our revision is in the stored history (``revs``, the last
      ``REV_HISTORY``, carried forward by every write), or the point's
      ``born`` is our revision (we created it): landed, even if other
      writers have followed it.
    - The point is gone: deleted before or after our upsert. Treated as
      landed, with no retry (a retry could re-create what was just
      deleted): the result is the same as our write then the delete.
    - The revision we wrote on top of is still in the history of the same
      incarnation (``born``, the revision that created the point): skipped,
      so ``WriteConflict`` and a retry from a fresh read.
    - Anything else (a different incarnation, ``born`` erased by an older
      KIPP, our base evicted too, or a create or first write to a
      pre-revision entity that found the point taken): ours may have
      landed and been carried forward, so ``WriteUnconfirmed``, which
      nothing retries. Replaying a write that landed would apply it twice.
    """
    kind = "decisions" if entity.type == "decision" else "entities"
    coll = collection_name(domain, kind)
    rev = uuid.uuid4().hex
    point = entity_to_point(entity, vector, rev)
    if entity.rev is None:
        client.upsert(collection_name=coll, points=[point], update_mode=UpdateMode.INSERT_ONLY)
    else:
        client.upsert(
            collection_name=coll, points=[point], update_mode=UpdateMode.UPDATE_ONLY,
            update_filter=_revision_filter(entity.rev),
        )
    stored = client.retrieve(
        collection_name=coll, ids=[entity_point_id(entity.id)], with_payload=["revs", "born"],
    )
    if stored:
        payload = stored[0].payload or {}
        history, born = payload.get("revs") or [], payload.get("born")
        if rev not in history and born != rev:
            # Retry only on proof we were skipped: the revision we wrote on
            # top of is still in this incarnation's history, so ours would
            # follow it. Anything else may hide a write that landed.
            if entity.rev and entity.rev in history and born == point.payload.get("born"):
                raise WriteConflict(entity.id, domain)
            raise WriteUnconfirmed(entity.id, domain)
    entity.rev, entity.revs, entity.born = rev, point.payload["revs"], point.payload.get("born")
    return bool(stored)


def _revision_filter(rev: str) -> Filter:
    """Matches the stored point only if it is still at revision ``rev``
    (``""``: a point stored before revisions, which has none)."""
    if rev == "":
        return Filter(must=[IsEmptyCondition(is_empty=PayloadField(key="rev"))])
    return Filter(must=[FieldCondition(key="rev", match=MatchValue(value=rev))])


def delete_entity(
    client: QdrantClient, entity_id: str, *, domain: str = "shared",
) -> bool:
    """Delete an entity by ID from the given domain. Returns True if found and deleted."""
    point_id = entity_point_id(entity_id)
    for kind in ("entities", "decisions"):
        coll = collection_name(domain, kind)
        if not client.collection_exists(coll):
            continue
        points = client.retrieve(collection_name=coll, ids=[point_id], with_payload=False)
        if points:
            # Fact points go first. If a store re-creates the entity mid-delete,
            # the worst case is orphaned fact points (skipped by search, pruned
            # by reindex), never a live entity stripped of its index.
            _delete_fact_points(client, entity_id, domain)
            client.delete(collection_name=coll, points_selector=[point_id])
            return True
    return False


def _delete_fact_points(client: QdrantClient, entity_id: str, domain: str) -> None:
    coll = collection_name(domain, "facts")
    if client.collection_exists(coll):
        client.delete(
            collection_name=coll,
            points_selector=FilterSelector(filter=Filter(
                must=[FieldCondition(key="entity_id", match=MatchValue(value=entity_id))],
            )),
        )


def scroll_entities(
    client: QdrantClient, entity_type: str | None = None, *, domain: str = "shared",
) -> list[Entity]:
    """Scroll through entities + decisions in the given domain, optionally filtered by type."""
    results: list[Entity] = []
    for kind in ("entities", "decisions"):
        coll = collection_name(domain, kind)
        if not client.collection_exists(coll):
            continue
        scroll_filter = None
        if entity_type:
            scroll_filter = Filter(
                must=[FieldCondition(key="type", match=MatchValue(value=entity_type))]
            )
        offset = None
        while True:
            points, next_offset = client.scroll(
                collection_name=coll,
                scroll_filter=scroll_filter,
                limit=100,
                offset=offset,
                with_payload=True,
            )
            for p in points:
                results.append(point_to_entity(p))
            if next_offset is None:
                break
            offset = next_offset
    return results


def list_children(
    client: QdrantClient, parent_id: str, *, domain: str = "shared",
) -> list[str]:
    """Ids of the entities in ``domain`` whose ``parent`` is ``parent_id``, sorted.

    The filter runs without a payload index; at hundreds of entities per
    domain that's a cheap full scan.
    """
    children: list[str] = []
    parent_filter = Filter(must=[FieldCondition(key="parent", match=MatchValue(value=parent_id))])
    for kind in ("entities", "decisions"):
        coll = collection_name(domain, kind)
        if not client.collection_exists(coll):
            continue
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=coll, scroll_filter=parent_filter, limit=100,
                offset=offset, with_payload=["entity_id"],
            )
            children.extend(p.payload["entity_id"] for p in points)
            if offset is None:
                break
    return sorted(children)


def store_event(
    client: QdrantClient, event_id: str, text: str, vector: list[float],
    timestamp: str, source: str = "conversation", agent: str = "main",
    expires: str | None = None,
    *,
    domain: str = "shared",
    run_id: str | None = None,
    session_id: str | None = None,
    profile: str | None = None,
    trigger_source: str | None = None,
    sensitive: bool | None = None,
) -> None:
    """Store a raw event in the events collection of the given domain.

    Provenance fields (run_id/session_id/profile/trigger_source) are
    optional; legacy CLI callers leave them None and the payload omits
    them on read for older rows.
    """
    payload = {
        "text": text,
        "timestamp": timestamp,
        "source": source,
        "agent": agent,
        "extracted": False,
        "expires": expires,
        **label_field(sensitive),
    }
    if run_id is not None:
        payload["run_id"] = run_id
    if session_id is not None:
        payload["session_id"] = session_id
    if profile is not None:
        payload["profile"] = profile
    if trigger_source is not None:
        payload["trigger_source"] = trigger_source

    point = PointStruct(id=event_id, vector=vector, payload=payload)
    client.upsert(collection_name=collection_name(domain, "events"), points=[point])


def get_event(client: QdrantClient, event_id: str, *, domain: str) -> dict | None:
    """One event's payload, or None if it isn't there."""
    points = client.retrieve(
        collection_name=collection_name(domain, "events"), ids=[event_id], with_payload=True,
    )
    return dict(points[0].payload or {}) if points else None


def set_event_label(
    client: QdrantClient, event_id: str, sensitive: bool, *, was: bool | None, domain: str,
) -> bool:
    """Label a waiting event, only if its label is still ``was``. Returns whether it has the new one.

    An event that left the queue isn't labelled: its text is in facts by now
    (or in a newer version of the captured turn), which this wouldn't reach.
    """
    label = (IsEmptyCondition(is_empty=PayloadField(key="sensitive")) if was is None
             else FieldCondition(key="sensitive", match=MatchValue(value=was)))
    client.set_payload(
        collection_name=collection_name(domain, "events"), payload={"sensitive": sensitive},
        points=Filter(must=[
            HasIdCondition(has_id=[event_id]), label,
            FieldCondition(key="extracted", match=MatchValue(value=False)),
        ]),
    )
    event = get_event(client, event_id, domain=domain)
    return event is not None and event.get("sensitive") is sensitive


def sensitive_turns(client: QdrantClient, turn_ids: list[str], *, domain: str) -> set[str]:
    """Which of these captured turns have a version marked sensitive."""
    # Labels are read, not filtered on: a filter for ``True`` misses a broken label.
    flt = Filter(must=[FieldCondition(key="turn_id", match=MatchAny(any=turn_ids))])
    found, offset = set(), None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name(domain, "events"), scroll_filter=flt,
            limit=256, offset=offset, with_payload=["turn_id", "sensitive"], with_vectors=False,
        )
        found |= {p.payload["turn_id"] for p in points if p.payload and label_of(p.payload) is True}
        if offset is None:
            return found


def mark_events_sensitive(client: QdrantClient, event_ids: list[str], *, domain: str) -> None:
    """Mark events sensitive, except any labelled as fine to share."""
    if event_ids:
        client.set_payload(
            collection_name=collection_name(domain, "events"), payload={"sensitive": True},
            points=Filter(
                must=[HasIdCondition(has_id=event_ids)],
                must_not=[FieldCondition(key="sensitive", match=MatchValue(value=False))],
            ),
        )


def replace_with_markers(
    client: QdrantClient, events: list[tuple[str, str]], *, domain: str,
) -> None:
    """Overwrite events, given as ``(event id, turn id)``, with a mark on their turn.

    Nothing of the text stays: the vector, made from it, is replaced too.
    """
    if not events:
        return
    coll = collection_name(domain, "events")
    size = client.get_collection(coll).config.params.vectors.size
    client.upsert(collection_name=coll, points=[
        PointStruct(id=eid, vector=[1.0] + [0.0] * (size - 1),
                    payload={"turn_id": turn, "sensitive": True, "extracted": True})
        for eid, turn in events
    ])


def retired_events(client: QdrantClient, event_ids: list[str], *, domain: str) -> dict[str, bool]:
    """For each of ``event_ids`` that exists in the domain's events: retired, never resolved?

    Retired means a capture flush replaced it (``superseded_by``); a resolved
    event (``mark_event_extracted``) or one extraction set aside
    (``mark_event_set_aside``) counts as handled whatever else happened.
    """
    points = client.retrieve(
        collection_name=collection_name(domain, "events"), ids=event_ids,
        with_payload=["superseded_by", "resolved", "set_aside"], with_vectors=False,
    )
    return {
        str(p.id): bool((p.payload or {}).get("superseded_by"))
        and not (p.payload or {}).get("resolved") and not (p.payload or {}).get("set_aside")
        for p in points
    }


def event_settled(client: QdrantClient, event_id: str, *, domain: str = "shared") -> bool:
    """Whether an event is out of the extraction queue (extracted, or gone)."""
    points = client.retrieve(
        collection_name=collection_name(domain, "events"), ids=[event_id],
        with_payload=["extracted"], with_vectors=False,
    )
    return not points or bool((points[0].payload or {}).get("extracted"))


def requeue_events(client: QdrantClient, event_ids: list[str], *, domain: str) -> None:
    """Put retired events back in the consolidation queue (unextracted, no ``superseded_by``)."""
    if not event_ids:
        return
    coll = collection_name(domain, "events")
    client.set_payload(collection_name=coll, payload={"extracted": False}, points=event_ids)
    client.delete_payload(collection_name=coll, keys=["superseded_by"], points=event_ids)


def unextracted_event_ids_by(
    client: QdrantClient, key: str, values: list[str], *, domain: str,
) -> list[tuple[str, str]]:
    """``(event id, value)`` for unextracted events whose payload ``key`` is in ``values``."""
    flt = Filter(must=[
        FieldCondition(key=key, match=MatchAny(any=values)),
        FieldCondition(key="extracted", match=MatchValue(value=False)),
    ])
    found, offset = [], None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name(domain, "events"), scroll_filter=flt,
            limit=256, offset=offset, with_payload=[key], with_vectors=False,
        )
        found += [(str(p.id), (p.payload or {}).get(key)) for p in points]
        if offset is None:
            return found


def upsert_event_points(client: QdrantClient, points: list[PointStruct], *, domain: str) -> None:
    """Write already-built event points (id, vector, payload) in one request."""
    client.upsert(collection_name=collection_name(domain, "events"), points=points)


def mark_events_superseded(client: QdrantClient, superseded: dict[str, str], *, domain: str) -> None:
    """Retire unextracted events replaced by a newer version: ``{old id: new id}``.

    They're marked extracted (so consolidation skips them) with
    ``superseded_by``; nothing is deleted, so a consolidator resolving an old
    id it already read still finds it.
    """
    for old, new in superseded.items():
        client.set_payload(
            collection_name=collection_name(domain, "events"),
            payload={"extracted": True, "superseded_by": new}, points=[old],
        )


def count_events(
    client: QdrantClient, *, domain: str, source: str | None = None,
    extracted: bool | None = None,
) -> int:
    """Count a domain's events, optionally by ``source`` and ``extracted``."""
    coll = collection_name(domain, "events")
    if not client.collection_exists(coll):
        return 0
    conditions = []
    if source is not None:
        conditions.append(FieldCondition(key="source", match=MatchValue(value=source)))
    if extracted is not None:
        conditions.append(FieldCondition(key="extracted", match=MatchValue(value=extracted)))
    return client.count(
        collection_name=coll, count_filter=Filter(must=conditions) if conditions else None,
        exact=True,
    ).count


def get_unextracted_events(
    client: QdrantClient, since: datetime | None = None, *, domain: str = "shared",
) -> list[dict]:
    """Get events where extracted=false, optionally filtered by time, in a domain."""
    coll = collection_name(domain, "events")
    if not client.collection_exists(coll):
        return []
    conditions = [FieldCondition(key="extracted", match=MatchValue(value=False))]
    scroll_filter = Filter(must=conditions)
    results: list[dict] = []
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=coll,
            scroll_filter=scroll_filter,
            limit=100,
            offset=offset,
            with_payload=True,
        )
        for p in points:
            payload = p.payload
            if since is not None:
                ts = datetime.fromisoformat(payload["timestamp"])
                if ts < since:
                    continue
            results.append({"id": p.id, **payload})
        if next_offset is None:
            break
        offset = next_offset
    return results


def mark_event_extracted(
    client: QdrantClient, event_id: str, *, domain: str = "shared",
    resolved_into: str | None = None,
) -> None:
    """Mark an event as extracted within its domain.

    If ``resolved_into`` is given, also records which entity the event fed
    (provenance) on the event payload, so a resolved event points at the
    entity created/updated from it. ``resolved`` tells an event a consolidator
    handled apart from one the capture flush retired (also ``extracted``).
    """
    payload: dict = {"extracted": True, "resolved": True}
    if resolved_into is not None:
        payload["resolved_into"] = resolved_into
    client.set_payload(
        collection_name=collection_name(domain, "events"),
        payload=payload,
        points=[event_id],
    )


def mark_event_set_aside(
    client: QdrantClient, event_id: str, reason: str, *, domain: str = "shared",
) -> None:
    """Take an event out of the extraction queue without marking it resolved.

    For an event extraction may have partly or wholly applied (``reason``:
    ``"partial"`` or ``"unconfirmed"``): replaying it could re-assert a fact
    superseded since, so it's left for a person to check. ``set_aside`` holds
    the reason; the event expires with the others.
    """
    client.set_payload(
        collection_name=collection_name(domain, "events"),
        payload={"extracted": True, "set_aside": reason},
        points=[event_id],
    )


def collection_stats(client: QdrantClient, access: Access = Access.ALL) -> dict[str, dict]:
    """Get point counts and metadata for every (domain, kind) collection.

    A restricted ``access`` counts only what it can see, from the entities
    themselves, so the counts don't give away that something is hidden.
    """
    if access.restricted:
        return _visible_stats(client, access)
    stats: dict[str, dict] = {}
    for name in ALL_COLLECTIONS:
        if client.collection_exists(name):
            info = client.get_collection(name)
            stats[name] = {"points": info.points_count}
        else:
            stats[name] = {"points": 0, "exists": False}
    return stats


def _count_visible_events(client: QdrantClient, collection: str, access: Access) -> int:
    """Reads each label rather than filter in Qdrant, which matches a list by its elements."""
    count, offset = 0, None
    while True:
        points, offset = client.scroll(
            collection_name=collection, limit=1000, offset=offset,
            with_payload=["sensitive"], with_vectors=False,
        )
        count += sum(access.allows(label_of(p.payload or {})) for p in points)
        if offset is None:
            return count


def _visible_stats(client: QdrantClient, access: Access) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for domain in DOMAINS:
        visible = [e for e in scroll_entities(client, domain=domain) if access.sees(e)]
        decisions = sum(1 for e in visible if e.type == "decision")
        counts = {
            "entities": len(visible) - decisions,
            "decisions": decisions,
            "facts": sum(len(access.facts(e.facts)) for e in visible),
        }
        for kind in COLLECTION_KINDS:
            name = collection_name(domain, kind)
            if not client.collection_exists(name):
                stats[name] = {"points": 0, "exists": False}
            elif kind == "events":
                stats[name] = {"points": _count_visible_events(client, name, access)}
            else:
                stats[name] = {"points": counts[kind]}
    return stats
