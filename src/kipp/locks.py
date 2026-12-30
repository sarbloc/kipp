"""Host-wide locks shared by every KIPP process on this machine."""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path


@contextmanager
def host_lock(name: str) -> Iterator[None]:
    """Hold the exclusive lock ``name`` across processes and threads on this host.

    Each call opens its own file, so two threads in one process exclude each
    other too (flock locks belong to the open file, not the process).
    """
    # One fixed place, so a CLI and an MCP server started with different
    # environments still share it.
    base = Path.home() / ".cache" / "kipp"
    base.mkdir(parents=True, exist_ok=True)
    with open(base / f"{name}.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def domain_lock(domain: str) -> AbstractContextManager[None]:
    """Hold while copying stored text to another record, or changing a ``sensitive`` label.

    A copy takes the label its source had when it was read. Without this, a
    label set in between would leave the copy unlabelled and readable. It is
    the lock extraction has always held, so a kipp from before labels shares it
    for that. Not reentrant: taking it twice in one call chain deadlocks.
    """
    return host_lock(f"extract-{domain}")


def label_lock(domain: str, sensitive: bool | None, supersedes: str | None) -> AbstractContextManager[None]:
    """``domain_lock`` for a store that can change a label on a fact already there.

    Restating a fact with a label does, and so does a replacement that takes
    its label from the fact it replaces. Any other store needn't wait.
    """
    return domain_lock(domain) if sensitive is not None or supersedes else nullcontext()
