"""MCP server exposing KIPP operations as tools.

Started by `kipp mcp`. Talks the Model Context Protocol over stdio so an
MCP client (e.g. Endurance, Claude Code, etc.) can invoke memory operations
without shelling out to the CLI. `kipp mcp --http` serves the same tools over
streamable HTTP instead (see mcp_http.py).

Tools mirror the existing CLI verbs and add an explicit `domain` parameter
for routing between the per-domain Qdrant collections defined in client.py.

`kipp mcp --hide-sensitive` and `--only-cleared` start a server that leaves out
facts by their `sensitive` label (access.py). Every tool that returns or acts on
stored data must go through `_access`: tests/test_access.py fails for a tool
without a case there.
"""

from __future__ import annotations

import functools
import threading
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import anyio
from mcp.server.fastmcp import FastMCP

from kipp.access import Access, inherited, label_field, label_of
from kipp.config import EVENT_TTL_DAYS
from kipp.client import (
    DOMAINS,
    collection_stats,
    delete_entity,
    ensure_collections,
    get_client,
    get_entity,
    get_event,
    get_unextracted_events,
    list_children,
    mark_event_extracted,
    scroll_entities,
    store_event,
)
from kipp.extract import MATCH_THRESHOLD
from kipp.facts import update_entity
from kipp.locks import domain_lock, label_lock
from kipp.merge import (
    compact,
    current_fact_count,
    long_fact_warning,
    mark_superseded,
    merge,
    oversized_warning,
)
from kipp.models import Entity, Fact
from kipp.pipeline import DEFAULT_BATCH_SIZE, run_extraction
from kipp.search import format_results, search_entities
from kipp.split import check_parent, move_facts

# Facts per search hit: always the top SEARCH_FACTS_PER_HIT, then more while the
# hit's facts stay within SEARCH_FACT_WORDS. Short atomic facts get a deeper
# window; entities of long facts return the same 10 as before.
SEARCH_FACTS_PER_HIT = 10
SEARCH_FACT_WORDS = 400

CANT_CLEAR = (
    "stored without a label: this server can mark a fact sensitive but can't clear one "
    "as fine to share"
)

_TOOLS: list[Callable[..., Any]] = []

# What the running tool call may show. Set per call by ``build_server``, so one
# process can hold servers with different access; ALL outside a call.
_access: ContextVar[Access] = ContextVar("kipp_access", default=Access.ALL)


def _tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register ``fn`` as an MCP tool. The function itself is returned unchanged."""
    _TOOLS.append(fn)
    return fn


def _in_thread(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` as a coroutine that runs it in a worker thread.

    FastMCP calls a plain function on the event loop, so one slow call (the
    first model load, an extraction) would stall every other HTTP client.
    The signature and docstring carry over, so the tool schema is the same.
    """
    @functools.wraps(fn)
    async def call(**kwargs: Any) -> Any:
        return await anyio.to_thread.run_sync(functools.partial(fn, **kwargs))

    return call


def _with_access(fn: Callable[..., Any], access: Access) -> Callable[..., Any]:
    """``fn`` limited to what ``access`` may see. The tool schema is the same."""
    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        token = _access.set(access)
        try:
            return fn(*args, **kwargs)
        finally:
            _access.reset(token)

    return call


def build_server(*, threaded: bool = False, access: Access = Access.ALL, **settings: Any) -> FastMCP:
    """A FastMCP server with every KIPP tool.

    ``access`` decides which facts and events its tools can see.

    ``threaded`` runs each call in a worker thread, for transports with
    several clients. stdio has one client and keeps calls on the event loop,
    as before. ``settings`` go to FastMCP (host, port, transport security…).
    """
    server = FastMCP("kipp", **settings)
    for fn in _TOOLS:
        fn = _with_access(fn, access)
        server.add_tool(_in_thread(fn) if threaded else fn)
    return server


_embedder = None
_embedder_lock = threading.Lock()


def _embedder_instance():
    """Lazy-load the embedder so import time stays cheap. Loads once across threads."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                from kipp.embedder import Embedder

                _embedder = Embedder()
    return _embedder


def _entity_to_dict(entity: Entity) -> dict[str, Any]:
    return {
        "id": entity.id,
        "type": entity.type,
        "last_updated": entity.last_updated,
        "parent": entity.parent,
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
    }


def _visible_parent(client: Any, parent: str | None, *, domain: str) -> str | None:
    """``parent``, or None when this server can't see that entity."""
    access = _access.get()
    if parent is None or not access.restricted:
        return parent
    return parent if access.sees(get_entity(client, parent, domain=domain)) else None


def _label_to_store(sensitive: bool | None) -> tuple[bool | None, dict[str, str]]:
    """The label to write, and a note for the result if it isn't the one asked for.

    Clearing a fact widens who sees it, so a restricted server can't do it.
    """
    if sensitive is False and _access.get().restricted:
        return None, {"note": CANT_CLEAR}
    return sensitive, {}


def _validate_domain(domain: str) -> None:
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}; expected one of {DOMAINS}")


@_tool
def memory_store(
    entity_type: str,
    entity_id: str,
    content: str,
    domain: str = "shared",
    supersedes: str | None = None,
    valid_from: str | None = None,
    parent: str | None = None,
    sensitive: bool | None = None,
) -> dict[str, Any]:
    """Upsert an entity with a fact in the given domain.

    Args:
        entity_type: person | project | tool | preference | decision
        entity_id: short id (e.g. 'alice') or full id ('person:alice')
        content: the fact: one short, self-contained claim, key words first.
            Each fact is searched on its own; split longer or mixed-topic
            text into separate facts.
        domain: shared | dev | personal (default shared)
        supersedes: text of an existing CURRENT fact that this
            new fact replaces. When set, that fact is marked superseded (today)
            and dropped from default search/recall, but kept for as-of queries.
            Use this when reality changed (e.g. "lives in Berlin" supersedes
            "lives in London") rather than just adding a new independent fact.
        valid_from: ISO date the new fact became true in the world, if it
            differs from today (when it was recorded). Optional.
        parent: full id of the existing entity this one is a topic of, e.g.
            'person:alice' for 'person:alice-health'. Set it when creating a
            topic entity; ``memory_get`` on the parent then lists it.
        sensitive: true for a fact that servers started with
            ``--hide-sensitive`` must not show; false once it's known to be
            fine to share; leave out if unsure. A fact that replaces a
            sensitive one stays sensitive unless this says false.

    The superseded fact records ``superseded_by=content`` — the replacement text
    as the caller asserted it. That's a descriptive audit trail of intent, not a
    lookup key: if merge dedups ``content`` into an existing current fact with
    longer wording, the surviving fact's text can differ from the recorded
    ``superseded_by`` string. Nothing reads ``superseded_by`` back to resolve a
    fact, so the divergence is cosmetic; tightening it to the post-merge wording
    is deferred (issue #26).

    Returns the entity id, its current fact count, (when supersession fired)
    the superseded fact's text, a ``warning`` when the fact is over 40 words
    (re-store it as shorter facts), and an ``oversized`` note when the entity
    holds over 30 current facts (file later facts on a topic entity named
    ``<id>-<topic>``; nothing is trimmed). A ``note`` says when the
    ``sensitive`` value asked for wasn't used.
    """
    _validate_domain(domain)
    client = get_client()
    ensure_collections(client)
    embedder = _embedder_instance()

    full_id = f"{entity_type}:{entity_id}" if ":" not in entity_id else entity_id
    now = datetime.utcnow()
    today = now.date().isoformat()

    # Future-effective dating (a valid_from past today) is a scheduling feature
    # beyond this system's scope: the live view assumes is_current == valid-now,
    # which only holds for backdated/same-day facts. Reject rather than half-apply
    # it (tracked in issue #24).
    if valid_from is not None and valid_from[:10] > today:
        raise ValueError(
            f"future valid_from {valid_from!r} is not supported yet (today is "
            f"{today}); future-effective dating is tracked in issue #24"
        )

    if parent is not None:
        check_parent(client, full_id, parent, domain=domain, access=_access.get())

    access = _access.get()
    label, note = _label_to_store(sensitive)
    superseded = None

    def change(existing: Entity) -> Entity:
        nonlocal superseded
        if parent is not None:
            existing.parent = parent
        superseded = None
        marked = None
        if supersedes:
            # Record supersession before merging the replacement, so the old fact is
            # already historical and the new one merges as a current fact. The agent
            # decides WHAT supersedes WHAT; the core just records it (issue #21).
            # Close the old fact exactly when the replacement starts (its valid_from,
            # falling back to today): a backdated replacement must end the old fact at
            # the same date, or an as-of query in the gap sees both as valid.
            marked = mark_superseded(
                existing, supersedes, by=content, on_date=valid_from or today,
                access=access,
            )
            superseded = marked.text if marked is not None else None
        new_fact = Fact(
            text=content, added=today, source="mcp:store", valid_from=valid_from,
            sensitive=inherited(label, marked),
        )
        return merge(existing, [new_fact], embedder, now=now, access=access)

    with label_lock(domain, label, supersedes):
        merged = update_entity(
            client, embedder, full_id, change, domain=domain,
            create=lambda: Entity(id=full_id, type=entity_type),
        )
    if merged is None:
        raise ValueError(f"{full_id} was deleted while storing this fact; store it again to re-create it")

    merged = replace(merged, facts=access.facts(merged.facts))
    result: dict[str, Any] = {
        "id": full_id, "facts": current_fact_count(merged), "domain": domain, **note,
    }
    if supersedes:
        result["superseded"] = superseded
    warning = long_fact_warning(content)
    if warning:
        result["warning"] = warning
    # Separate key from ``warning``: agents told to re-store shorter facts on a
    # ``warning`` must not do that for an oversized entity.
    oversized = oversized_warning(merged)
    if oversized:
        result["oversized"] = oversized
    return result


@_tool
def memory_get(entity_id: str, domain: str = "shared") -> dict[str, Any] | None:
    """Retrieve a single entity by id from a domain. Returns None if missing.

    ``parent`` names the entity this one is a topic of; ``children`` lists
    its own topic entities. Facts about a topic may live on a child.
    """
    _validate_domain(domain)
    client = get_client()
    access = _access.get()
    entity = access.public(get_entity(client, entity_id, domain=domain))
    if entity is None:
        return None
    children = list_children(client, entity.id, domain=domain)
    if access.restricted:
        children = [c for c in children if access.sees(get_entity(client, c, domain=domain))]
    return {
        **_entity_to_dict(entity),
        "parent": _visible_parent(client, entity.parent, domain=domain),
        "children": children,
    }


@_tool
def memory_list(
    domain: str = "shared",
    entity_type: str | None = None,
) -> list[dict[str, Any]]:
    """List entities in a domain, optionally filtered by type."""
    _validate_domain(domain)
    client = get_client()
    access = _access.get()
    if access.restricted:
        # Every type, because a parent can be of another type than its topics.
        entities = [e for e in map(access.public, scroll_entities(client, domain=domain)) if e]
        visible = {e.id for e in entities}
        entities = [
            replace(e, parent=e.parent if e.parent in visible else None)
            for e in entities if not entity_type or e.type == entity_type
        ]
    else:
        entities = scroll_entities(client, entity_type=entity_type, domain=domain)
    return [
        {
            "id": e.id, "type": e.type, "facts": len(e.facts),
            "last_updated": e.last_updated, "parent": e.parent,
        }
        for e in entities
    ]


@_tool
def memory_search(
    query: str,
    domain: str = "shared",
    entity_type: str | None = None,
    limit: int = 5,
    as_of: str | None = None,
) -> list[dict[str, Any]]:
    """Semantic search across entities and decisions in a domain.

    Returns hits sorted by score, each with the entity payload and score.
    Each hit carries its best-matching facts first: at least 10, then more
    while they total under about 400 words, so entities of short facts return
    more of them. When more exist, ``facts_omitted`` says how many were left
    out. Use ``memory_get`` for every fact.

    Superseded facts are hidden by default (issue #21). Pass ``as_of`` (an ISO
    date, e.g. "2025-06-01") to see each entity as it was on that date — facts
    valid then are returned, later/replaced ones are not. Use ``memory_get`` for
    the full, unfiltered record including history.

    Each fact is searched on its own as well as the entity as a whole, and an
    entity scores by whichever matches better, so a single matching fact
    surfaces its entity. With ``as_of`` set, superseded facts are searched too,
    so an entity can be found by a fact that has since been replaced.
    """
    _validate_domain(domain)
    client = get_client()
    embedder = _embedder_instance()
    results = search_entities(
        client, query, embedder, entity_type=entity_type, limit=limit,
        domain=domain, as_of=as_of, access=_access.get(),
    )
    return [
        _search_hit(r.score, replace(
            r.entity, parent=_visible_parent(client, r.entity.parent, domain=domain),
        ))
        for r in results
    ]


def _search_hit(score: float, entity: Entity) -> dict[str, Any]:
    """One search result, trimmed to the query's top facts.

    Entities are uncapped (#52), so a hit can carry 100+ facts; returning them
    all made search responses too large for MCP clients. ``search_entities``
    already ranks facts best-first for the query, so the head is what matters.
    """
    hit = {"score": score, **_entity_to_dict(entity)}
    keep = _facts_within_budget([f["text"] for f in hit["facts"]])
    omitted = len(hit["facts"]) - keep
    if omitted > 0:
        hit["facts"] = hit["facts"][:keep]
        hit["facts_omitted"] = omitted
    return hit


def _facts_within_budget(texts: list[str]) -> int:
    """How many leading facts a hit returns: the first SEARCH_FACTS_PER_HIT,
    then each further fact while the running total stays within
    SEARCH_FACT_WORDS."""
    words = 0
    for i, text in enumerate(texts):
        words += len(text.split())
        if i >= SEARCH_FACTS_PER_HIT and words > SEARCH_FACT_WORDS:
            return i
    return len(texts)


@_tool
def memory_move(
    source_id: str,
    target_id: str,
    facts: list[str],
    domain: str = "shared",
) -> dict[str, Any]:
    """Move facts from one entity to another in the same domain.

    Use it to split an oversized entity into topic entities, or to fix a fact
    filed on the wrong entity.

    Args:
        source_id: full id of the entity holding the facts, e.g. 'person:alice'.
        target_id: full id to move them to, e.g. 'person:alice-health'. Created
            if missing, with the type from its prefix and ``parent=source_id``.
        facts: exact texts of the facts to move, as ``memory_get`` returns them.
            Superseded facts follow the fact that replaced them.
        domain: shared | dev | personal (default shared)

    Facts move unchanged (dates, source, hit count). The target is written
    first, so a failure part-way can leave a fact on both entities but never
    on neither; calling again with the same arguments finishes the move.

    Returns ``moved`` (texts moved now), ``already`` (texts only on the target
    already), ``unmatched`` (texts on neither entity), ``left`` (texts still
    on the source because a concurrent write changed them: call again),
    ``carried`` (superseded facts moved with them), ``created`` and each
    side's current fact count.
    """
    _validate_domain(domain)
    client = get_client()
    ensure_collections(client)
    result = move_facts(
        client, _embedder_instance(), source_id, target_id, facts,
        domain=domain, now=datetime.utcnow(), access=_access.get(),
    )
    return {
        "source": result.source,
        "target": result.target,
        "domain": domain,
        "moved": result.moved,
        "already": result.already,
        "unmatched": result.unmatched,
        "left": result.left,
        "carried": result.carried,
        "created": result.created,
        "source_facts": result.source_facts,
        "target_facts": result.target_facts,
    }


@_tool
def memory_event(
    text: str,
    domain: str = "shared",
    source: str = "conversation",
    agent: str = "main",
    run_id: str | None = None,
    session_id: str | None = None,
    profile: str | None = None,
    trigger_source: str | None = None,
    sensitive: bool | None = None,
) -> dict[str, Any]:
    """Log a raw observation. No entity extraction happens immediately.

    Provenance fields (run_id/session_id/profile/trigger_source) are
    persisted on the event payload for later filtering.

    ``sensitive`` works as in ``memory_store``, and carries over to the facts
    extracted from the event.
    """
    _validate_domain(domain)
    client = get_client()
    ensure_collections(client)
    embedder = _embedder_instance()

    now = datetime.utcnow()
    label, note = _label_to_store(sensitive)
    event_id = str(uuid.uuid4())
    vector = embedder.embed(text)
    expires = (now + timedelta(days=EVENT_TTL_DAYS)).isoformat()

    store_event(
        client,
        event_id=event_id,
        text=text,
        vector=vector,
        timestamp=now.isoformat(),
        source=source,
        agent=agent,
        expires=expires,
        domain=domain,
        run_id=run_id,
        session_id=session_id,
        profile=profile,
        trigger_source=trigger_source,
        sensitive=label,
    )
    return {"id": event_id, "domain": domain, **note}


@_tool
def memory_extract(
    domain: str = "shared",
    since_minutes: int | None = None,
    process_all: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threshold: float = MATCH_THRESHOLD,
    match_untagged: bool = False,
) -> dict[str, Any]:
    """Process unextracted events into entity upserts within a domain.

    Routing: an event opening with a ``[type:id]`` tag attaches to that entity
    when it exists; if it doesn't, the event stays unextracted for creation via
    memory_store. Untagged events stay unextracted too unless
    ``match_untagged=True`` opts in to cosine matching — off by default because
    it misattributed most facts in practice (issue #33). Tag your memory_event
    text with its subject so it routes deterministically.

    Events are processed in batches (batch_size); each matched event is marked
    extracted as soon as its writes land, so a large backlog makes
    incremental, kill-safe progress.
    Fully-unmatched events stay unextracted so an external LLM agent can turn
    them into new entities via memory_store, then call memory_event_resolve.
    (Tradeoff: an event with a MIX of matched and unmatched sentences is marked
    extracted because >=1 matched, so its unmatched sentences are not separately
    surfaced. Acceptable for now.)

    An event extraction may have partly or wholly applied (a write it couldn't
    confirm, or one entity written and another not) is set aside rather than
    replayed: it's listed in ``set_aside_events`` with the reason. Check its
    entities with memory_get and re-store any fact that's missing.

    ``threshold`` is the cosine gate for a sentence→fact match, used only with
    ``match_untagged`` (default: the tuned MATCH_THRESHOLD).
    """
    _validate_domain(domain)
    client = get_client()
    embedder = _embedder_instance()

    since_dt = None
    if since_minutes is not None and not process_all:
        since_dt = datetime.utcnow() - timedelta(minutes=since_minutes)

    return run_extraction(
        client, embedder, domain=domain, since=since_dt,
        batch_size=batch_size, threshold=threshold, match_untagged=match_untagged,
        access=_access.get(),
    )


@_tool
def memory_events_unextracted(
    domain: str = "shared", limit: int = 50, since_minutes: int | None = None,
) -> dict[str, Any]:
    """List raw events not yet extracted into entities, oldest first, within a domain.

    Use this to find events that need turning into entities (via memory_store).
    When since_minutes is set, only events newer than that many minutes ago are
    returned (e.g. since_minutes=1440 for the last 24h); otherwise the whole
    unextracted backlog is considered. Results are oldest-first either way.
    Returns {"events": [{"id": str, "text": str, "timestamp": str}], "returned": int}.
    An event with a ``sensitive`` label also carries it: pass the same value to
    memory_store for the facts taken from that event.
    """
    _validate_domain(domain)
    client = get_client()
    since = (
        datetime.utcnow() - timedelta(minutes=since_minutes)
        if since_minutes is not None
        else None
    )
    access = _access.get()
    events = [e for e in get_unextracted_events(client, since=since, domain=domain)
              if access.allows(label_of(e))]
    events.sort(key=lambda e: e.get("timestamp", ""))
    sliced = events[:limit]
    projected = [
        {"id": e["id"], "text": e["text"], "timestamp": e.get("timestamp", ""),
         **label_field(label_of(e))}
        for e in sliced
    ]
    return {"events": projected, "returned": len(projected)}


@_tool
def memory_event_resolve(
    event_id: str, domain: str = "shared", created_entity_id: str | None = None,
) -> dict[str, Any]:
    """Mark a raw event as extracted/resolved, optionally recording which entity it fed.

    Call after creating/updating an entity from the event (pass created_entity_id),
    or to dismiss a non-memory-worthy event (omit created_entity_id).
    Returns {"resolved": event_id, "created_entity_id": created_entity_id}.
    """
    _validate_domain(domain)
    client = get_client()
    access = _access.get()
    with domain_lock(domain) if access.restricted else nullcontext():
        if access.restricted:
            event = get_event(client, event_id, domain=domain)
            if event is None or not access.allows(label_of(event)):
                raise ValueError(f"event {event_id} not found in domain {domain!r}")
        mark_event_extracted(
            client, event_id, domain=domain, resolved_into=created_entity_id,
        )
    return {"resolved": event_id, "created_entity_id": created_entity_id}


@_tool
def memory_embed(text: str) -> list[float]:
    """Return the MiniLM embedding (384 dims) for a string.

    Exposed so consumers (e.g. Endurance's per-turn auto-injection) can
    use the same embedder rather than spinning up their own model.
    """
    return _embedder_instance().embed(text)


@_tool
def memory_stats() -> dict[str, dict[str, Any]]:
    """Per-collection point counts for all (domain, kind) collections."""
    client = get_client()
    return collection_stats(client, _access.get())


def run(access: Access = Access.ALL) -> None:
    """Entry point used by `kipp mcp`: the stdio server."""
    build_server(access=access).run()


if __name__ == "__main__":
    run()
