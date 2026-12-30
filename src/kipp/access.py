"""Which facts a server may show, by their ``sensitive`` label (#97).

A label is ``True`` (sensitive), ``False`` (cleared: reviewed and fine to
share) or ``None`` (unlabelled). An ``Access`` is chosen when the MCP server
starts and never by a tool argument, so a client can't widen what it sees.

A restricted server behaves as if the facts it can't see weren't stored: they
don't appear in results, counts, scores or errors, and an entity with nothing
visible left doesn't exist for it. Two consequences for writes:

- it can't change a fact it can't see (supersede, move, merge into, or expire);
- storing a near-duplicate of a hidden fact adds a second fact. Merging them
  would tell the client its guess was right.

Only facts and events have labels. An entity's own fields (type, parent,
``last_updated``) don't, so a server that writes to an entity it couldn't see
gets those back with it.
"""

from __future__ import annotations

from dataclasses import replace
from enum import Enum
from typing import Any, Optional

from qdrant_client.models import (
    Condition,
    FieldCondition,
    Filter,
    IsEmptyCondition,
    MatchValue,
    PayloadField,
)

from kipp.models import Entity, Fact

Label = Optional[bool]


class Access(Enum):
    ALL = "all"
    HIDE_SENSITIVE = "hide-sensitive"  # everything except facts marked sensitive
    ONLY_CLEARED = "only-cleared"      # only facts marked not sensitive

    @property
    def restricted(self) -> bool:
        return self is not Access.ALL

    def allows(self, label: Label) -> bool:
        if self is Access.ALL:
            return True
        if self is Access.HIDE_SENSITIVE:
            return label is None or label is False
        return label is False

    def facts(self, facts: list[Fact]) -> list[Fact]:
        """The visible ones, as the stored objects: use for deciding what to write."""
        return [f for f in facts if self.allows(f.sensitive)]

    def sees(self, entity: Entity | None) -> bool:
        """Whether ``entity`` exists for this server."""
        if entity is None:
            return False
        return self is Access.ALL or any(self.allows(f.sensitive) for f in entity.facts)

    def public(self, entity: Entity | None) -> Entity | None:
        """What this server may show of ``entity``, or None if nothing. Never write it back.

        ``superseded_by`` quotes the replacing fact, so it's kept only when
        that text is itself visible here.
        """
        if entity is None or self is Access.ALL:
            return entity
        visible = self.facts(entity.facts)
        if not visible:
            return None
        texts = {f.text for f in visible}
        return replace(entity, facts=[
            f if f.superseded_by in texts else replace(f, superseded_by=None) for f in visible
        ])

    def restrict(self, flt: Filter | None = None) -> Filter | None:
        """``flt``, limited to points (facts, events) whose ``sensitive`` payload is allowed."""
        if self is Access.ALL:
            return flt
        flt = flt.model_copy() if flt is not None else Filter()
        # Says what's allowed, not what isn't: as in ``label_of``, a value that
        # isn't a label is hidden.
        allowed: Condition = FieldCondition(key="sensitive", match=MatchValue(value=False))
        if self is Access.HIDE_SENSITIVE:
            unlabelled = IsEmptyCondition(is_empty=PayloadField(key="sensitive"))
            allowed = Filter(should=[unlabelled, allowed])
        flt.must = [*(flt.must or []), allowed]
        return flt


def label_of(payload: dict[str, Any]) -> Label:
    """The label on a stored fact or event. A value that isn't a label counts as sensitive."""
    value = payload.get("sensitive")
    return value if value is None or isinstance(value, bool) else True


def label_field(label: Label) -> dict[str, bool]:
    """``label`` as a payload entry; nothing when unlabelled, so records
    without a label look exactly as they did before labels existed."""
    return {} if label is None else {"sensitive": label}


def stricter(a: Label, b: Label) -> Label:
    """The safer label for two copies of one fact: sensitive, else unlabelled, else cleared."""
    if a is True or b is True:
        return True
    return None if a is None or b is None else False


def inherited(label: Label, replaced: Fact | None) -> Label:
    """Label for a fact that replaces ``replaced``: an unlabelled update to a
    sensitive fact is sensitive too."""
    return True if label is None and replaced is not None and replaced.sensitive is True else label
