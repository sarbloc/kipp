"""Extraction pipeline: fetch unextracted events and roll matched sentences
into existing entities, in batches. Tagged events route by id; untagged ones
are cosine-matched only with ``match_untagged`` (issue #33).

This is the single orchestration path shared by the ``kipp extract`` CLI
command and the ``memory_extract`` MCP tool. Keeping both callers on one helper
is deliberate: the CLI previously drifted from the MCP path and silently
re-introduced the burn-all bug (issue #14). One code path, one behaviour.

Events are processed in batches so that:
  - progress is visible on bulk runs (an optional per-batch callback), and
  - partial work survives a kill — each matched event is marked extracted as
    soon as its writes land (issue #12), so a kill replays at most one event.

The entity index is embedded once for the whole run (``build_entity_index``),
not per batch: this is what removes the ``O(events × sentences × entities)``
embedding blowup. Tradeoff: entities enriched earlier in a run do not influence
matching later in the *same* run — those land on the next run. Flat, predictable
cost over the run.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Optional

from kipp.access import Access, label_of
from kipp.client import (
    WriteConflict,
    WriteUnconfirmed,
    event_settled,
    get_unextracted_events,
    mark_event_extracted,
    mark_event_set_aside,
    scroll_entities,
)
from kipp.extract import (
    MATCH_THRESHOLD,
    build_entity_index,
    extract_events_with_index,
)
from kipp.facts import update_entity_outcome
from kipp.locks import host_lock
from kipp.merge import merge
from kipp.models import Entity, Fact

log = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 200

# Shape returned by run_extraction. Kept stable because the MCP memory_extract
# tool returns it verbatim (an Endurance-facing contract).
ProgressFn = Callable[[dict[str, Any]], None]


def _empty_summary() -> dict[str, Any]:
    return {
        "events_processed": 0,
        "matched": 0,
        "unmatched": 0,
        "matched_events": 0,
        "unmatched_samples": [],
        "set_aside_events": [],
    }


def run_extraction(
    client,
    embedder,
    *,
    domain: str = "shared",
    since: Optional[datetime] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threshold: float = MATCH_THRESHOLD,
    now: Optional[datetime] = None,
    progress: Optional[ProgressFn] = None,
    match_untagged: bool = False,
    access: Access = Access.ALL,
) -> dict[str, Any]:
    """Fetch unextracted events in ``domain`` and enrich matched entities.

    Args:
        client: Qdrant client.
        embedder: embedding model.
        domain: shared | dev | personal.
        since: only events newer than this (None = whole backlog).
        batch_size: events per batch (>= 1). Each batch commits before the next.
        threshold: cosine gate for a sentence→entity match (untagged only).
        now: clock override (fact timestamps).
        progress: optional callback invoked once per batch with a dict of
            {batch, total_batches, events_in_batch, matched_in_batch,
             cumulative_events, total_events}.
        match_untagged: also cosine-match events with no ``[type:id]`` tag.
            Off by default (issue #33): tagged events route by id, untagged
            ones stay unextracted for the LLM agent.
        access: which events are processed and which entities they can be
            filed onto. Anything hidden stays queued for an unrestricted run.

    Facts take their event's ``sensitive`` label.

    Returns a summary dict: events_processed, matched, unmatched,
    matched_events, unmatched_samples. ``matched``/``unmatched`` are sentence
    counts; ``matched_events`` is the number of events with >=1 matched
    sentence; ``unmatched_samples`` is the first 10 unmatched sentences.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    # One extraction per domain at a time, across processes and threads: two
    # runs fetching the same pending event would both apply it, since it's
    # only marked extracted once all its writes land.
    with host_lock(f"extract-{domain}"):
        return _run_extraction(
            client, embedder, domain=domain, since=since, batch_size=batch_size,
            threshold=threshold, now=now, progress=progress, match_untagged=match_untagged,
            access=access,
        )


def _run_extraction(
    client,
    embedder,
    *,
    domain: str,
    since: Optional[datetime],
    batch_size: int,
    threshold: float,
    now: Optional[datetime],
    progress: Optional[ProgressFn],
    match_untagged: bool,
    access: Access,
) -> dict[str, Any]:
    events = [e for e in get_unextracted_events(client, since=since, domain=domain)
              if access.allows(label_of(e))]
    if not events:
        return _empty_summary()

    now = now or datetime.utcnow()
    today = now.date().isoformat()

    # Embed the entity corpus ONCE for the whole run (see module docstring) —
    # and only when untagged cosine matching is on; tag routing needs ids only.
    entities = [e for e in map(access.public, scroll_entities(client, domain=domain)) if e is not None]
    labels = {e["id"]: label_of(e) for e in events}
    index = build_entity_index(entities, embedder, embed_facts=match_untagged)

    total_events = 0
    total_matched = 0
    total_unmatched = 0
    matched_event_ids: set[str] = set()
    set_aside: list[dict[str, str]] = []
    unmatched_samples: list[str] = []
    total_batches = (len(events) + batch_size - 1) // batch_size

    for batch_no, start in enumerate(range(0, len(events), batch_size), start=1):
        batch = events[start : start + batch_size]
        result = extract_events_with_index(
            batch, index, embedder, now=now, threshold=threshold,
            match_untagged=match_untagged,
        )

        # Enrich matched entities, one write per (event, entity): a tagged
        # event lands whole or not at all. Each merge starts from a fresh read
        # so a concurrent store isn't overwritten; the index's copy is
        # refreshed with the result, so its embeddings carry over.
        writes: dict[str, dict[str, tuple[Entity, list[str]]]] = {}
        for (sentence, entity), event_id in zip(result.matched, result.matched_events):
            writes.setdefault(event_id, {}).setdefault(entity.id, (entity, []))[1].append(sentence)

        enriched: set[str] = set()
        for event_id, targets in writes.items():
            if event_settled(client, event_id, domain=domain):
                continue  # another run settled it since this one fetched it
            outcomes = [
                _apply(client, embedder, event_id, entity, sentences,
                       domain=domain, now=now, today=today,
                       sensitive=labels[event_id], access=access)
                for entity, sentences in targets.values()
            ]
            if "settled" in outcomes:
                log.info("extract: event %s settled by another run meanwhile", event_id)
                continue
            # Each event is settled as soon as it's done, so a kill replays
            # at most the event in flight.
            if all(o == "landed" for o in outcomes):
                mark_event_extracted(client, event_id, domain=domain)
                enriched.add(event_id)
            elif "landed" not in outcomes and "unconfirmed" not in outcomes:
                # Provably nothing applied (lost the race, or the entity was
                # deleted since the run started): pending for the next run.
                log.warning("extract: event %s left pending", event_id)
            else:
                # Partly applied, or may have landed. Replaying it could
                # re-assert a fact superseded since: set aside for a person.
                reason = "unconfirmed" if "unconfirmed" in outcomes else "partial"
                log.warning("extract: event %s set aside (%s), check it", event_id, reason)
                mark_event_set_aside(client, event_id, reason, domain=domain)
                set_aside.append({"event": event_id, "reason": reason})

        total_events += result.events_processed
        total_matched += len(result.matched)
        total_unmatched += len(result.unmatched)
        matched_event_ids |= enriched
        for s in result.unmatched:
            if len(unmatched_samples) >= 10:
                break
            unmatched_samples.append(s)

        if progress is not None:
            progress(
                {
                    "batch": batch_no,
                    "total_batches": total_batches,
                    "events_in_batch": result.events_processed,
                    "matched_in_batch": len(enriched),
                    "cumulative_events": total_events,
                    "total_events": len(events),
                }
            )

    return {
        "events_processed": total_events,
        "matched": total_matched,
        "unmatched": total_unmatched,
        "matched_events": len(matched_event_ids),
        "unmatched_samples": unmatched_samples,
        "set_aside_events": set_aside,
    }


def _apply(
    client, embedder, event_id: str, entity: Entity, sentences: list[str], *,
    domain: str, now: datetime, today: str, sensitive: bool | None, access: Access,
) -> str:
    """Merge one event's sentences into ``entity``.

    Returns landed, skipped, unconfirmed, or settled (another run settled the
    event while this one was retrying a conflict: applying it would double it).
    """
    attempts = {"n": 0, "settled": False}

    def change(fresh: Entity) -> Entity | None:
        attempts["n"] += 1
        if attempts["n"] > 1 and event_settled(client, event_id, domain=domain):
            attempts["settled"] = True
            return None
        _reuse_embeddings(fresh, entity)
        new = [Fact(text=s, added=today, source="extract", sensitive=sensitive) for s in sentences]
        return merge(fresh, new, embedder, now=now, access=access)

    try:
        merged, sent = update_entity_outcome(
            client, embedder, entity.id, change, domain=domain, now=now,
        )
    except WriteConflict as exc:
        log.warning("extract: %s", exc)
        return "skipped"
    except WriteUnconfirmed as exc:
        log.warning("extract: %s", exc)
        return "unconfirmed"
    if attempts["settled"]:
        return "settled"
    if merged is None:
        # Deleted while being written: it may have landed first, and a replay
        # after a re-create would bring back what the delete removed.
        if sent:
            log.warning("extract: %s/%s deleted while writing to it", domain, entity.id)
            return "unconfirmed"
        return "skipped"  # deleted since the run started; not resurrected
    entity.facts = merged.facts
    return "landed"


def _reuse_embeddings(fresh: Entity, cached: Entity) -> None:
    """Give ``fresh``'s facts the embeddings ``cached`` already holds for the same text."""
    known = {f.text: f.embedding for f in cached.facts if f.embedding is not None}
    for f in fresh.facts:
        if f.embedding is None:
            f.embedding = known.get(f.text)
