"""Sort stored facts into sensitive and fine to share: `kipp label-plan` / `label-apply` (#97).

The plan is a JSON file the operator, or an agent they trust with it, fills
in: ``sensitive: true`` or ``false`` per entry, ``null`` to leave it alone. It
holds the full text of every fact, so it's written readable by its owner only.
Applying a plan is the only way to clear a fact that was marked sensitive;
storing it again never does.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient

from kipp.access import label_of
from kipp.client import (
    DOMAINS,
    get_entity,
    get_event,
    get_unextracted_events,
    mark_events_sensitive,
    scroll_entities,
    set_event_label,
    unextracted_event_ids_by,
)
from kipp.facts import EmbedderLike, sync_until_stable, update_entity
from kipp.locks import domain_lock
from kipp.models import Entity


@dataclass
class LabelResult:
    sensitive: int = 0  # entries marked sensitive
    cleared: int = 0
    already: int = 0  # stored label is already the one asked for
    undecided: int = 0  # left at null in the plan
    # Entries not applied, as (entry, reason).
    refused: list[tuple[dict[str, Any], str]] = field(default_factory=list)


def plan_labels(
    client: QdrantClient, domains: list[str], *, include_labelled: bool = False,
) -> dict[str, Any]:
    """Every fact, superseded ones too, and every unextracted event, to be labelled.

    Entries that already have a label are left out unless ``include_labelled``.
    """
    entries: list[dict[str, Any]] = []

    def add(domain: str, kind: str, key: str, text: str, label: bool | None) -> None:
        if label is None or include_labelled:
            entries.append({"domain": domain, kind: key, "text": text, "label": label, "sensitive": None})

    for domain in domains:
        for entity in sorted(scroll_entities(client, domain=domain), key=lambda e: e.id):
            # A text filed twice on one entity is one entry; it's labelled wherever it appears.
            for text, label in dict.fromkeys((f.text, f.sensitive) for f in entity.facts):
                add(domain, "entity", entity.id, text, label)
        for event in get_unextracted_events(client, domain=domain):
            add(domain, "event", str(event["id"]), event["text"], label_of(event))
    return {"entries": entries}


def check_plan(plan: Any) -> list[dict[str, Any]]:
    """The plan's entries. Raises ValueError, naming the entry, if one is malformed."""
    entries = plan.get("entries") if isinstance(plan, dict) else None
    if not isinstance(entries, list):
        raise ValueError('not a label plan: expected {"entries": [...]}')
    decided: dict[tuple, bool] = {}
    for n, e in enumerate(entries, start=1):
        if not isinstance(e, dict):
            raise ValueError(f"entry {n} is not an object")
        if e.get("domain") not in DOMAINS:
            raise ValueError(f"entry {n}: domain must be one of {DOMAINS}")
        if ("entity" in e) == ("event" in e):
            raise ValueError(f'entry {n} needs either "entity" or "event"')
        if not all(isinstance(e.get(k), str) for k in ("text", "entity" if "entity" in e else "event")):
            raise ValueError(f"entry {n}: ids and text must be strings")
        for key in ("label", "sensitive"):
            if key not in e or not (e[key] is None or isinstance(e[key], bool)):
                raise ValueError(f"entry {n}: {key!r} must be true, false or null")
        if e["sensitive"] is not None:
            who = (e["domain"], e.get("entity"), e.get("event"), e["text"], e["label"])
            if decided.setdefault(who, e["sensitive"]) != e["sensitive"]:
                raise ValueError(f"entry {n} contradicts an earlier entry for the same text")
    return entries


def apply_labels(
    client: QdrantClient, embedder: EmbedderLike | None, plan: Any, *, apply: bool,
) -> LabelResult:
    """Label facts and events as ``plan`` says; with ``apply=False``, only report.

    An entry covers the copies of its text that still have the label the plan
    recorded. If none do, somebody labelled it since, and it's refused. So is an
    event that became facts since: those need labelling, not the event. Raises
    ValueError for a malformed plan, before writing anything.
    """
    result = LabelResult()
    by_entity: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    events: list[dict[str, Any]] = []
    for e in check_plan(plan):
        if e["sensitive"] is None:
            result.undecided += 1
        elif "entity" in e:
            by_entity[(e["domain"], e["entity"])].append(e)
        else:
            events.append(e)

    for (domain, entity_id), entries in by_entity.items():
        outcome = [(e, "not found") for e in entries]

        def change(entity: Entity) -> Entity | None:
            nonlocal outcome
            stored = [(f, f.sensitive) for f in entity.facts]
            outcome = []
            for e in entries:
                state = _state(e, [label for f, label in stored if f.text == e["text"]])
                outcome.append((e, state))
                if state == "write":
                    for f, label in stored:
                        if f.text == e["text"] and label is e["label"]:
                            f.sensitive = e["sensitive"]
            return entity if any(state == "write" for _, state in outcome) else None

        if apply:
            with domain_lock(domain):
                written = update_entity(client, embedder, entity_id, change, domain=domain)
                if any(state == "already" for _, state in outcome) and written is None:
                    # An earlier run may have stopped between the entity and its search points.
                    stored = get_entity(client, entity_id, domain=domain)
                    if stored is not None:
                        sync_until_stable(client, stored, embedder, domain=domain)
            if written is None:  # nothing to write, or deleted while writing
                outcome = [(e, "not found" if s == "write" else s) for e, s in outcome]
        else:
            entity = get_entity(client, entity_id, domain=domain)
            if entity is not None:
                change(entity)
        for e, state in outcome:
            _count(result, e, state)

    for e in events:
        if not apply:
            _count(result, e, _event_state(client, e))
            continue
        # Extraction reads an event's label, then writes its facts with it.
        with domain_lock(e["domain"]):
            state = _event_state(client, e)
            if state == "write" and not set_event_label(
                client, e["event"], e["sensitive"], was=e["label"], domain=e["domain"],
            ):
                state = _event_state(client, e)
                if state == "write":
                    raise RuntimeError(f"event {e['event']} could not be labelled")
            if e["sensitive"] and state in ("write", "already"):
                _mark_other_versions(client, e)
        _count(result, e, state)
    return result


def _mark_other_versions(client: QdrantClient, entry: dict[str, Any]) -> None:
    """Mark the other waiting versions of a captured turn: an interrupted flush leaves two."""
    turn = (get_event(client, entry["event"], domain=entry["domain"]) or {}).get("turn_id")
    if turn:
        waiting = unextracted_event_ids_by(client, "turn_id", [turn], domain=entry["domain"])
        mark_events_sensitive(client, [eid for eid, _ in waiting], domain=entry["domain"])


def _event_state(client: QdrantClient, entry: dict[str, Any]) -> str:
    stored = get_event(client, entry["event"], domain=entry["domain"])
    if stored is None or stored.get("text") != entry["text"]:
        return "not found"
    if stored.get("extracted"):
        return "it was processed after the plan was made; make a new plan to label what came of it"
    return _state(entry, [label_of(stored)])


def _state(entry: dict[str, Any], stored: list[bool | None]) -> str:
    """What to do with ``entry``, given the labels its text is stored with."""
    if not stored:
        return "not found"
    if entry["label"] in stored and entry["label"] is not entry["sensitive"]:
        return "write"
    if entry["sensitive"] in stored:
        return "already"
    return "its label changed after the plan was made"


def _count(result: LabelResult, entry: dict[str, Any], state: str) -> None:
    if state == "already":
        result.already += 1
    elif state != "write":
        result.refused.append((entry, state))
    elif entry["sensitive"]:
        result.sensitive += 1
    else:
        result.cleared += 1
