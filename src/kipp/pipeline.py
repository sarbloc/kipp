"""Extraction pipeline: fetch unextracted events and roll matched sentences
into existing entities, in batches. Tagged events route by id; untagged ones
are cosine-matched only with ``match_untagged`` (issue #33).

This is the single orchestration path shared by the ``kipp extract`` CLI
command and the ``memory_extract`` MCP tool. Keeping both callers on one helper
is deliberate: the CLI previously drifted from the MCP path and silently
re-introduced the burn-all bug (issue #14). One code path, one behaviour.

Events are processed in batches so that:
  - progress is visible on bulk runs (an optional per-batch callback), and
  - partial work survives a kill — each batch upserts its matched entities and
    marks ONLY that batch's matched events extracted before the next batch
    starts (issue #12).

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

from kipp.client import (
    WriteConflict,
    WriteUnconfirmed,
    get_unextracted_events,
    mark_event_extracted,
    mark_event_unconfirmed,
    scroll_entities,
)
from kipp.extract import (
    MATCH_THRESHOLD,
    build_entity_index,
    extract_events_with_index,
)
from kipp.facts import update_entity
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
        "unconfirmed_events": [],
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

    Returns a summary dict: events_processed, matched, unmatched,
    matched_events, unmatched_samples. ``matched``/``unmatched`` are sentence
    counts; ``matched_events`` is the number of events with >=1 matched
    sentence; ``unmatched_samples`` is the first 10 unmatched sentences.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    events = get_unextracted_events(client, since=since, domain=domain)
    if not events:
        return _empty_summary()

    now = now or datetime.utcnow()
    today = now.date().isoformat()

    # Embed the entity corpus ONCE for the whole run (see module docstring) —
    # and only when untagged cosine matching is on; tag routing needs ids only.
    entities = scroll_entities(client, domain=domain)
    index = build_entity_index(entities, embedder, embed_facts=match_untagged)

    total_events = 0
    total_matched = 0
    total_unmatched = 0
    matched_event_ids: set[str] = set()
    unconfirmed_ids: set[str] = set()
    unmatched_samples: list[str] = []
    total_batches = (len(events) + batch_size - 1) // batch_size

    for batch_no, start in enumerate(range(0, len(events), batch_size), start=1):
        batch = events[start : start + batch_size]
        result = extract_events_with_index(
            batch, index, embedder, now=now, threshold=threshold,
            match_untagged=match_untagged,
        )

        # Enrich matched entities. Each merge starts from a fresh read so a
        # concurrent store isn't overwritten; the index's copy is refreshed
        # with the result, so its embeddings carry over to later matches.
        enriched: set[str] = set()
        skipped: set[str] = set()
        unconfirmed: set[str] = set()
        for (sentence, entity), event_id in zip(result.matched, result.matched_events):
            def change(fresh: Entity, entity: Entity = entity, sentence: str = sentence) -> Entity:
                _reuse_embeddings(fresh, entity)
                return merge(
                    fresh, [Fact(text=sentence, added=today, source="extract")],
                    embedder, now=now,
                )

            try:
                merged = update_entity(client, embedder, entity.id, change, domain=domain, now=now)
            except WriteConflict as exc:
                # Provably not applied: leave the event pending, carry on.
                log.warning("extract: event %s left pending: %s", event_id, exc)
                skipped.add(event_id)
                continue
            except WriteUnconfirmed as exc:
                # May have landed. Replaying it could re-assert a fact
                # superseded since, so it's set aside for a person to check.
                log.warning("extract: event %s set aside, check it: %s", event_id, exc)
                unconfirmed.add(event_id)
                continue
            if merged is not None:  # None: deleted since the run started; not resurrected
                entity.facts = merged.facts
                enriched.add(event_id)
            else:
                skipped.add(event_id)
        # An event with any sentence skipped stays pending as a whole: a
        # re-run after the entity is recreated lands the rest (merge dedups
        # the sentences that did land).
        enriched -= skipped | unconfirmed
        for event_id in unconfirmed:
            mark_event_unconfirmed(client, event_id, domain=domain)
        unconfirmed_ids |= unconfirmed

        # Mark extracted ONLY events that enriched an entity, per batch, so a
        # kill mid-run preserves completed batches. Fully-unmatched events stay
        # unextracted as new-entity candidates, and so does an event whose
        # entity was deleted mid-run (it can land once the entity is recreated).
        for event_id in enriched:
            mark_event_extracted(client, event_id, domain=domain)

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
        "unconfirmed_events": sorted(unconfirmed_ids),
    }


def _reuse_embeddings(fresh: Entity, cached: Entity) -> None:
    """Give ``fresh``'s facts the embeddings ``cached`` already holds for the same text."""
    known = {f.text: f.embedding for f in cached.facts if f.embedding is not None}
    for f in fresh.facts:
        if f.embedding is None:
            f.embedding = known.get(f.text)
