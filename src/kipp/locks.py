"""Host-wide locks shared by every KIPP process on this machine."""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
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
