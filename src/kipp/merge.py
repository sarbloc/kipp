"""Merge, compact, expiry, and search text generation — all deterministic, no LLM."""

from __future__ import annotations

from datetime import datetime
from typing import Optional, Protocol

import numpy as np

from kipp.access import Access
from kipp.models import Entity, Fact


# ── Constants ────────────────────────────────────────────

DUPE_THRESHOLD = 0.9
MAX_FACTS = 20           # `kipp compact` default only; nothing enforces it (#52)
SPLIT_THRESHOLD = 30     # current facts above which an entity should be split
HALF_LIFE_DAYS = 30
SEARCH_TEXT_FACTS = 10   # facts in an entity's search text and vector text
VECTOR_FACT_WORDS = 16   # words of each fact embedded (issue #49)
LONG_FACT_WORDS = 40     # memory_store / store warn above this


# ── Embedder protocol (satisfied by both Embedder and MockEmbedder) ──

class EmbedderLike(Protocol):
    def embed(self, text: str) -> list[float]: ...


# ── Helpers ──────────────────────────────────────────────

def ensure_embedded(fact: Fact, embedder: EmbedderLike) -> None:
    """Lazily embed a fact if it doesn't already have an embedding."""
    if fact.embedding is None:
        fact.embedding = embedder.embed(fact.text)


def cosine_sim(a: list[float], b: list[float]) -> float:
    a_, b_ = np.array(a), np.array(b)
    denom = np.linalg.norm(a_) * np.linalg.norm(b_)
    return 0.0 if denom == 0 else float(np.dot(a_, b_) / denom)


def find_duplicate(
    new: Fact, existing: list[Fact], embedder: EmbedderLike
) -> Optional[Fact]:
    """Find the existing fact most similar to `new`. Returns it if above threshold, else None."""
    ensure_embedded(new, embedder)
    best_match = None
    best_score = 0.0
    for ex in existing:
        ensure_embedded(ex, embedder)
        score = cosine_sim(new.embedding, ex.embedding)
        if score > best_score:
            best_score = score
            best_match = ex
    if best_score >= DUPE_THRESHOLD:
        return best_match
    return None


def drop_expired(facts: list[Fact], now: datetime) -> list[Fact]:
    """Remove facts whose expiry date has passed."""
    return [
        f for f in facts
        if f.expires is None or datetime.fromisoformat(f.expires) > now
    ]


# ── Fact scoring (shared by compact and build_search_text) ──

def fact_score(fact: Fact, now: datetime) -> float:
    """Score a fact by frequency × recency × permanence."""
    last = datetime.fromisoformat(fact.last_seen or fact.added)
    age_days = (now - last).total_seconds() / 86400

    frequency = 1 + float(np.log1p(fact.hit_count))
    recency = 2 ** (-age_days / HALF_LIFE_DAYS)
    permanence = 1.2 if fact.expires is None else 1.0

    return frequency * recency * permanence


# ── Core operations ──────────────────────────────────────

def longer_lifetime(a: str | None, b: str | None) -> str | None:
    """The later of two ``expires`` dates; ``None`` (permanent) beats any date."""
    return None if a is None or b is None else max(a, b)


def _merged_label(old: Fact, new: Fact) -> bool | None:
    """Label for ``old`` once ``new`` merges into it. ``sensitive`` always sticks.

    Otherwise the label belongs to the wording it was given to, so it follows
    whichever text survives: a longer unlabelled rewording of a cleared fact
    isn't cleared.
    """
    if old.sensitive is True or new.sensitive is True:
        return True
    if new.text == old.text:
        return old.sensitive if new.sensitive is None else new.sensitive
    return new.sensitive if len(new.text) > len(old.text) else old.sensitive


def _covers(old: Fact, new: Fact) -> bool:
    """Whether storing ``new`` would add nothing to ``old``: same text, already
    permanent, true for at least as long, and labelled at least as strictly."""
    return (
        old.is_current and old.text == new.text and old.expires is None
        and (old.valid_from or old.added) <= (new.valid_from or new.added)
        and (old.sensitive is True or old.sensitive is new.sensitive)
    )


def merge(
    entity: Entity,
    new_facts: list[Fact],
    embedder: EmbedderLike,
    now: datetime | None = None,
    *,
    access: Access = Access.ALL,
) -> Entity:
    """Merge new facts into an entity.

    For each new fact:
      - If a semantic duplicate exists (cosine >= 0.9):
          update last_seen and hit_count; replace text if new is longer;
          keep the longer lifetime (permanent wins) and a ``sensitive`` label.
      - Otherwise: append as a new fact.

    Expired facts are dropped first.

    With a restricted ``access``, facts it can't see are left exactly as they
    are: never merged into, never expired. A new fact it can't see either is
    left out when a stored one already says all of it, so repeating the call
    doesn't pile up copies. The caller can't tell the difference.
    """
    now = now or datetime.utcnow()
    today = now.date().isoformat()

    live = {id(f) for f in drop_expired(entity.facts, now)}
    entity.facts = [f for f in entity.facts if id(f) in live or not access.allows(f.sensitive)]

    for new_fact in new_facts:
        # An incoming fact that is ALREADY superseded is immutable history (e.g.
        # replayed from a backup import). It must never dedup/merge into a current
        # fact — that would drop its supersession metadata — so append it straight
        # to history, deduped against existing history by (text, superseded_at) so
        # a repeated import stays idempotent (issue #21). No embedding needed:
        # history doesn't feed the current vector.
        if not new_fact.is_current:
            already = [
                f for f in entity.facts
                if not f.is_current
                and f.text == new_fact.text
                and f.superseded_at == new_fact.superseded_at
            ]
            for f in already:
                f.sensitive = _merged_label(f, new_fact)
            if not already:
                entity.facts.append(new_fact)
            continue

        ensure_embedded(new_fact, embedder)
        # Dedup only against *current* facts (issue #21). Superseded facts are
        # immutable history: a re-asserted fact must not revive or mutate them —
        # it appends as a new current fact instead, leaving the historical
        # record intact for as-of queries.
        current = [f for f in access.facts(entity.facts) if f.is_current]
        dupe = find_duplicate(new_fact, current, embedder)
        if dupe is None and not access.allows(new_fact.sensitive) and any(
            _covers(f, new_fact) for f in entity.facts
        ):
            continue

        if dupe is not None:
            dupe.hit_count += 1
            dupe.last_seen = today
            # Keep the earliest known valid-time start. A re-assertion that
            # carries an earlier valid_from means we learned the fact was true
            # sooner than recorded; widening the window backwards must not be
            # lost just because the texts deduped (issue #21).
            if new_fact.valid_from is not None:
                existing_start = dupe.valid_from or dupe.added
                if new_fact.valid_from < existing_start:
                    dupe.valid_from = new_fact.valid_from
            # A re-assertion never shortens a fact's life: a permanent copy
            # makes the merged fact permanent, else the later expiry wins (#40).
            dupe.expires = longer_lifetime(dupe.expires, new_fact.expires)
            dupe.sensitive = _merged_label(dupe, new_fact)
            if len(new_fact.text) > len(dupe.text):
                dupe.text = new_fact.text
                dupe.embedding = new_fact.embedding
        else:
            new_fact.last_seen = today
            entity.facts.append(new_fact)

    entity.last_updated = now.isoformat()
    return entity


def compact(entity: Entity, max_facts: int = MAX_FACTS, now: datetime | None = None) -> Entity:
    """Trim facts to max_facts by keeping the highest-scored ones.

    Current facts always outrank superseded ones, so historical facts are the
    first to drop when over the limit (issue #21); within each group the order
    is by score (frequency × recency × permanence — see fact_score). Superseded
    facts are only retained if there is room left after every current fact,
    preserving recent history for as-of queries without crowding out live facts.
    """
    if len(entity.facts) <= max_facts:
        return entity

    now = now or datetime.utcnow()
    scored = sorted(
        entity.facts,
        key=lambda f: (f.is_current, fact_score(f, now)),
        reverse=True,
    )
    entity.facts = scored[:max_facts]
    entity.last_updated = now.isoformat()
    return entity


def _top_fact_texts(entity: Entity, now: datetime | None) -> list[str]:
    """Current facts only, best score first, top ``SEARCH_TEXT_FACTS``.

    Superseded facts are excluded (issue #21) so stale state stops feeding search.
    """
    now = now or datetime.utcnow()
    current = [f for f in entity.facts if f.is_current]
    ranked = sorted(current, key=lambda f: fact_score(f, now), reverse=True)
    return [f.text for f in ranked[:SEARCH_TEXT_FACTS]]


def build_search_text(entity: Entity, now: datetime | None = None) -> str:
    """Full text of the entity's top facts, stored as the ``search_text`` payload.

    Format: "[{type}] {entity_id}. {fact_1}. {fact_2}. ... {fact_10}". The
    keyword index matches against it. The dense vector is built from
    ``build_vector_text`` instead.
    """
    return ". ".join([f"[{entity.type}] {entity.id}", *_top_fact_texts(entity, now)])


def build_vector_text(entity: Entity, now: datetime | None = None) -> str:
    """Text embedded as the entity's dense vector.

    Same facts as ``build_search_text``, each clipped to its first
    ``VECTOR_FACT_WORDS`` words. MiniLM reads only ~254 tokens, so unclipped,
    one paragraph-sized fact fills the window and the rest never reach the
    vector. Clipped, all ten get a share (issue #49: hit@5 0.75 -> 0.91 on the
    live recall eval).
    """
    clipped = [" ".join(t.split()[:VECTOR_FACT_WORDS]) for t in _top_fact_texts(entity, now)]
    return ". ".join([f"[{entity.type}] {entity.id}", *clipped])


def long_fact_warning(text: str) -> str | None:
    """A note for the caller when a fact is too long to search well, else None."""
    words = len(text.split())
    if words <= LONG_FACT_WORDS:
        return None
    return (
        f"fact is {words} words; only the first {VECTOR_FACT_WORDS} reach the "
        f"search vector. Store one short claim per fact and split the rest."
    )


def current_fact_count(entity: Entity) -> int:
    return sum(1 for f in entity.facts if f.is_current)


def oversized_warning(entity: Entity, threshold: int = SPLIT_THRESHOLD) -> str | None:
    """A note for the caller when ``entity`` should be split, else None.

    Size is a signal, not a cap (#52): nothing is trimmed. Only current facts
    count, so superseded history kept for ``as_of`` never triggers it.
    """
    n = current_fact_count(entity)
    if n <= threshold:
        return None
    return (
        f"{entity.id} has {n} current facts (over {threshold}). File new facts "
        f"on a narrower topic entity, e.g. {entity.id}-<topic>."
    )


def mark_superseded(
    entity: Entity, target: str, *, by: str, on_date: str, access: Access = Access.ALL,
) -> Optional[Fact]:
    """Mark the current fact identified by ``target`` as superseded.

    ``target`` matches a current fact by exact text. The first matching current
    fact gets ``superseded_at = on_date`` and
    ``superseded_by = by`` (the replacing fact's text). Already-superseded facts
    are skipped, and so are facts ``access`` can't see. Returns the fact that
    was superseded, or None if nothing matched.

    Deterministic by design (issue #21): this records a supersession the caller
    has already decided on. The core never *infers* that one fact supersedes
    another — that semantic judgement is the LLM agent's job, mirroring how
    extract.py leaves entity creation to the agent.
    """
    for f in access.facts(entity.facts):
        if not f.is_current:
            continue
        if f.text == target:
            f.superseded_at = on_date
            f.superseded_by = by
            return f
    return None
