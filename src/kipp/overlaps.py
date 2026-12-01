"""Find entities that cover the same ground (#86). Read-only.

Each current fact votes for the entity holding its nearest fact elsewhere in
the domain, when that neighbour is close enough. An entity whose facts mostly
vote for one other entity is about the same thing: two ids for one subject,
a renamed entity, or a topic entity that never got a ``parent``.

- **overlap:** two unrelated entities, where at least ``min_facts`` and
  ``min_overlap`` of one side's facts vote for the other. Both sides
  covered: merge them. One side: fold it into the other, or make it a topic
  of it.
- **parent:** a parent and its topic entity. A topic's facts voting for its
  parent is expected; what's reported is parent facts voting for the topic,
  which may belong on it.

Uses the fact vectors already in each domain's ``facts`` collection, so no
model is loaded. Domains whose fact index is missing need ``kipp reindex``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from kipp.client import collection_name
from kipp.models import Entity

THRESHOLD = 0.6     # cosine a fact's nearest neighbour must reach to vote
MIN_OVERLAP = 0.5   # share of an entity's facts voting for one other entity
MIN_FACTS = 2       # votes needed before a share counts
EXAMPLES = 3        # matched fact pairs shown per pair
_CHUNK = 1024       # rows of the similarity matrix computed at a time


@dataclass
class FactIndex:
    """One domain's current fact points: texts, owning entities, unit vectors."""

    texts: list[str]
    owners: list[str]
    vectors: np.ndarray

    def without(self, entity_ids: set[str]) -> FactIndex:
        keep = [i for i, o in enumerate(self.owners) if o not in entity_ids]
        return FactIndex(
            [self.texts[i] for i in keep], [self.owners[i] for i in keep], self.vectors[keep],
        )


@dataclass
class Match:
    text: str
    other: str
    score: float


@dataclass
class Overlap:
    domain: str
    kind: str  # "overlap" or "parent"
    a: str     # for "parent", the parent
    b: str     # for "parent", the topic entity
    a_facts: int
    b_facts: int
    a_votes: int  # a's facts whose nearest neighbour is on b
    b_votes: int
    suggestion: str
    examples: list[Match] = field(default_factory=list)

    @property
    def a_share(self) -> float:
        return self.a_votes / self.a_facts

    @property
    def b_share(self) -> float:
        return self.b_votes / self.b_facts

    @property
    def score(self) -> float:
        return max(self.a_share, self.b_share)

    def to_dict(self) -> dict:
        return {
            "domain": self.domain,
            "kind": self.kind,
            "a": {"id": self.a, "facts": self.a_facts, "votes": self.a_votes, "share": round(self.a_share, 3)},
            "b": {"id": self.b, "facts": self.b_facts, "votes": self.b_votes, "share": round(self.b_share, 3)},
            "suggestion": self.suggestion,
            "examples": [{"fact": m.text, "nearest": m.other, "score": round(m.score, 3)} for m in self.examples],
        }


def load_fact_index(client: QdrantClient, domain: str) -> FactIndex | None:
    """The domain's current fact points, or None if it has no fact index."""
    coll = collection_name(domain, "facts")
    if not client.collection_exists(coll):
        return None
    current = Filter(must=[FieldCondition(key="current", match=MatchValue(value=True))])
    texts: list[str] = []
    owners: list[str] = []
    vectors: list[list[float]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=coll, scroll_filter=current, limit=1000, offset=offset,
            with_payload=True, with_vectors=True,
        )
        for p in points:
            texts.append(p.payload["text"])
            owners.append(p.payload["entity_id"])
            vectors.append(p.vector)
        if offset is None:
            break
    if not vectors:
        return FactIndex([], [], np.zeros((0, 0), dtype=np.float32))
    m = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return FactIndex(texts, owners, m / np.where(norms == 0, 1, norms))


def nearest_elsewhere(index: FactIndex) -> tuple[np.ndarray, np.ndarray]:
    """For each fact, the row of its most similar fact on another entity, and that cosine.

    A fact on an entity with no other entities in the domain gets index -1
    and score -inf.
    """
    n = len(index.owners)
    owners = np.asarray(index.owners)
    best = np.full(n, -1, dtype=np.int64)
    scores = np.full(n, -np.inf)
    for start in range(0, n, _CHUNK):
        sims = index.vectors[start : start + _CHUNK] @ index.vectors.T
        sims[owners[start : start + _CHUNK, None] == owners[None, :]] = -np.inf
        rows = np.arange(sims.shape[0])
        cols = sims.argmax(axis=1)
        top = sims[rows, cols]
        found = np.isfinite(top)
        best[start : start + _CHUNK] = np.where(found, cols, -1)
        scores[start : start + _CHUNK] = top
    return best, scores


def find_overlaps(
    domain: str,
    index: FactIndex,
    parents: dict[str, str | None],
    *,
    threshold: float = THRESHOLD,
    min_overlap: float = MIN_OVERLAP,
    min_facts: int = MIN_FACTS,
) -> list[Overlap]:
    """Overlapping entity pairs in one domain, strongest first."""
    if not index.owners:
        return []
    best, scores = nearest_elsewhere(index)
    counts: dict[str, int] = defaultdict(int)
    for owner in index.owners:
        counts[owner] += 1

    votes: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, (j, s) in enumerate(zip(best.tolist(), scores.tolist())):
        if j >= 0 and s >= threshold:
            votes[(index.owners[i], index.owners[j])].append(i)

    def covered(n_votes: int, n_facts: int) -> bool:
        """Enough of an entity's facts sit nearest the other one."""
        return n_votes >= min_facts and n_votes / n_facts >= min_overlap

    def examples(rows: list[int]) -> list[Match]:
        """The strongest matches, each fact pair once (mutual neighbours match both ways)."""
        out: list[Match] = []
        shown: set[frozenset[int]] = set()
        for r in sorted(rows, key=lambda r: -scores[r]):
            pair = frozenset((r, int(best[r])))
            if pair not in shown:
                shown.add(pair)
                out.append(Match(index.texts[r], index.texts[best[r]], float(scores[r])))
            if len(out) == EXAMPLES:
                break
        return out

    out: list[Overlap] = []
    seen: set[tuple[str, str]] = set()
    for a, b in votes:
        pair = (a, b) if a < b else (b, a)
        if pair in seen:
            continue
        seen.add(pair)
        x, y = pair
        xv, yv = votes.get((x, y), []), votes.get((y, x), [])
        if parents.get(y) == x or parents.get(x) == y:
            parent, topic = (x, y) if parents.get(y) == x else (y, x)
            misfiled = votes.get((parent, topic), [])
            if len(misfiled) >= min_facts:
                out.append(Overlap(
                    domain, "parent", parent, topic, counts[parent], counts[topic],
                    len(misfiled), len(votes.get((topic, parent), [])),
                    f"review {len(misfiled)} fact(s) on {parent} that may belong on {topic}",
                    examples(misfiled),
                ))
            continue
        x_in, y_in = covered(len(xv), counts[x]), covered(len(yv), counts[y])
        if not (x_in or y_in):
            continue
        # a is the side the other covers (the more covered one if both are).
        if y_in and (not x_in or len(yv) / counts[y] > len(xv) / counts[x]):
            x, y, xv, yv = y, x, yv, xv
        out.append(Overlap(
            domain, "overlap", x, y, counts[x], counts[y], len(xv), len(yv),
            "merge" if x_in and y_in else f"fold {x} into {y}, or make it a topic of {y}",
            examples(xv + yv),
        ))
    return sorted(out, key=lambda o: (o.kind != "overlap", -o.score if o.kind == "overlap" else -o.a_votes, o.a, o.b))


def stale_entities(index: FactIndex, entities: list[Entity]) -> set[str]:
    """Entities whose fact points don't match their current facts, plus orphaned points' owners.

    Entities written before fact points existed have none until
    ``kipp reindex``, a partly indexed entity would show inflated shares,
    and an interrupted sync can leave old fact texts indexed, so these are
    left out of the analysis. Compared as multisets of current fact texts.
    """
    indexed: dict[str, Counter[str]] = defaultdict(Counter)
    for owner, text in zip(index.owners, index.texts):
        indexed[owner][text] += 1
    current = {e.id: Counter(f.text for f in e.facts if f.is_current) for e in entities}
    empty: Counter[str] = Counter()
    return {
        eid for eid in current.keys() | indexed.keys()
        if indexed.get(eid, empty) != current.get(eid, empty)
    }
