"""Snapshot every Qdrant collection to local disk (#38).

``kipp export`` covers only the shared domain's entities, so it is not a
backup. This takes a native Qdrant snapshot of EVERY collection, downloads it,
verifies it against the checksum Qdrant reports, and deletes the server-side
copy (``/qdrant/snapshots`` is not on the data volume, so leftovers pile up in
the container's writable layer).

A run writes into ``<dest>/.partial-<stamp>/`` and is renamed to
``<dest>/<stamp>/`` only once every collection verified, so a directory named
like a stamp is always a complete backup. ``manifest.json`` records each
collection's exact point count and sha256 at backup time.

Same disk as the data: this covers a bad migration, a buggy repair or an
accidental delete — not drive failure.

``kipp restore`` puts collections back from a backup: ``load_backup`` and
``verify_files`` check it against its manifest, ``restore_all`` uploads each
snapshot (Qdrant replaces the collection, or creates it) and counts the
points it ends up with.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

STAMP_RE = re.compile(r"^\d{8}T\d{6}Z$")
# Names restore will act on: KIPP's own are lowercase words and underscores.
# Anything else (a "%", "/" or "..") could reach a different collection or file.
COLLECTION_RE = re.compile(r"^[A-Za-z0-9_-]+$")
PARTIAL_PREFIX = ".partial-"
DEFAULT_KEEP = 7  # ~150 MB each; a week of nightly rollback
CHUNK = 1 << 20
STALE_PARTIAL_SECONDS = 24 * 3600
UPLOAD_PREFIX = "kipp-restore-"  # name of the server-side copy an upload leaves


class SnapshotClient(Protocol):
    """The slice of ``QdrantClient`` a backup needs."""

    def get_collections(self): ...
    def count(self, collection_name: str, exact: bool = True): ...
    def create_snapshot(self, collection_name: str, wait: bool = True): ...
    def delete_snapshot(self, collection_name: str, snapshot_name: str, wait: bool = True): ...
    def collection_exists(self, collection_name: str) -> bool: ...
    def list_snapshots(self, collection_name: str): ...


@dataclass
class BackupResult:
    path: Path
    collections: dict[str, dict] = field(default_factory=dict)  # name -> manifest entry
    pruned: list[Path] = field(default_factory=list)


def backup_all(
    client: SnapshotClient,
    http: httpx.Client,
    dest: Path,
    now: datetime,
    keep: int | None = DEFAULT_KEEP,
) -> BackupResult:
    """Snapshot every collection into ``dest/<stamp>/``, then prune to ``keep``.

    ``keep=None`` prunes nothing (restore's safety backup must not delete
    the backup being restored). ``http`` must target the same Qdrant as
    ``client`` (base_url + api-key header); snapshots are downloaded through
    it because qdrant-client's generated download call decodes the binary
    body as text.
    """
    if keep is not None and keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    final = dest / stamp
    if final.exists():
        raise FileExistsError(f"backup already exists: {final}")
    partial = dest / f"{PARTIAL_PREFIX}{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    partial.mkdir(mode=0o700)

    result = BackupResult(path=final)
    try:
        names = sorted(c.name for c in client.get_collections().collections)
        for name in names:
            points = client.count(name, exact=True).count
            snap = client.create_snapshot(name, wait=True)
            if snap is None:
                raise RuntimeError(f"Qdrant returned no snapshot for {name}")
            try:
                digest, size = _download(http, name, snap.name, partial / f"{name}.snapshot")
            finally:
                client.delete_snapshot(name, snap.name, wait=True)
            if snap.checksum and digest != snap.checksum:
                raise RuntimeError(
                    f"{name}: downloaded sha256 {digest} != Qdrant's {snap.checksum}"
                )
            result.collections[name] = {"points": points, "bytes": size, "sha256": digest}
        _write_private(partial / "manifest.json", json.dumps(
            {"created": now.isoformat(), "collections": result.collections}, indent=2,
        ).encode())
        partial.rename(final)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if keep is not None:
        result.pruned = prune(dest, keep)
    return result


def _download(http: httpx.Client, collection: str, snapshot: str, path: Path) -> tuple[str, int]:
    sha, size = hashlib.sha256(), 0
    with http.stream("GET", f"/collections/{collection}/snapshots/{snapshot}") as resp:
        resp.raise_for_status()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            for chunk in resp.iter_bytes(CHUNK):
                fh.write(chunk)
                sha.update(chunk)
                size += len(chunk)
    if size == 0:
        raise RuntimeError(f"{collection}: empty snapshot download")
    return sha.hexdigest(), size


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def prune(dest: Path, keep: int) -> list[Path]:
    """Delete all but the newest ``keep`` complete backups, plus stale partials.

    Only directories this module names are touched: ``<stamp>`` and
    ``.partial-<stamp>``. Stamps sort chronologically as strings. A partial is
    left by a killed run (SIGKILL skips the cleanup); it is removed once it
    is a day old, so a concurrent run's in-flight directory is never touched.
    """
    removed: list[Path] = []
    complete = sorted(p for p in dest.iterdir() if p.is_dir() and STAMP_RE.fullmatch(p.name))
    for old in complete[:-keep]:
        shutil.rmtree(old)
        removed.append(old)
    cutoff = time.time() - STALE_PARTIAL_SECONDS
    for p in dest.iterdir():
        if (
            p.is_dir()
            and p.name.startswith(PARTIAL_PREFIX)
            and STAMP_RE.fullmatch(p.name[len(PARTIAL_PREFIX):])
            and p.stat().st_mtime < cutoff  # never a run still in flight
        ):
            shutil.rmtree(p)
            removed.append(p)
    return removed


@dataclass
class Backup:
    """A complete backup directory and its manifest."""

    path: Path
    created: str
    collections: dict[str, dict]  # name -> {"points", "bytes", "sha256"}


def load_backup(dest: Path, stamp: str) -> Backup:
    """The backup ``dest/<stamp>/``. Only complete backups have a stamp name."""
    if not STAMP_RE.fullmatch(stamp):
        raise ValueError(f"not a backup stamp: {stamp!r} (expected like 20261207T044500Z)")
    path = dest / stamp
    manifest = path / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"no backup at {path}")
    data = json.loads(manifest.read_text())
    return Backup(path, data.get("created", ""), data["collections"])


def unsafe_names(names: list[str]) -> list[str]:
    """Names restore won't act on: they could reach another collection or file."""
    return [n for n in names if not COLLECTION_RE.fullmatch(n)]


def verify_files(backup: Backup, names: list[str]) -> None:
    """Check each named snapshot file's size and sha256 against the manifest."""
    for name in names:
        entry = backup.collections[name]
        path = backup.path / f"{name}.snapshot"
        if not path.is_file():
            raise RuntimeError(f"{name}: {path} is missing")
        size = path.stat().st_size
        if size != entry["bytes"]:
            raise RuntimeError(f"{name}: {path} is {size} bytes, the manifest says {entry['bytes']}")
        sha = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(CHUNK):
                sha.update(chunk)
        if sha.hexdigest() != entry["sha256"]:
            raise RuntimeError(f"{name}: {path} does not match its sha256 in the manifest")


class RestoreError(RuntimeError):
    """A restore stopped part-way; ``restored`` lists what was replaced before it.

    ``uncertain``: the upload's response was lost (timeout, dropped
    connection), so Qdrant may still be recovering ``name``.
    """

    def __init__(self, name: str, restored: list[str], cause: object, *,
                 uncertain: bool = False, upload: str = ""):
        done = ", ".join(restored) if restored else "none"
        message = f"restoring {name} failed: {cause}. Already restored: {done}."
        if uncertain:
            message += (f" Qdrant may still be recovering {name}: wait until its log shows the "
                        f"recovery finished (or failed) before doing anything else to it, then "
                        f"delete its leftover upload {upload} if it's listed "
                        f"(GET /collections/{name}/snapshots).")
        super().__init__(message)
        self.name, self.restored, self.uncertain = name, restored, uncertain


def restore_all(
    client: SnapshotClient, http: httpx.Client, backup: Backup, names: list[str],
) -> dict[str, int]:
    """Replace each named collection with its snapshot; returns its point count after.

    Stops at the first failure with ``RestoreError``. Qdrant checks each
    upload against the manifest's sha256 and leaves the collection untouched
    on a mismatch.
    """
    bad = unsafe_names(names)
    if bad:
        raise ValueError(f"restore won't act on these collection names: {', '.join(map(repr, bad))}")
    counts: dict[str, int] = {}
    replaced: list[str] = []
    for name in names:
        upload = _upload_name(backup, name)
        try:
            _upload(client, http, backup, name)
        except UploadRefused as exc:  # Qdrant answered: the collection is untouched
            raise RestoreError(name, replaced, exc) from exc
        except KeyboardInterrupt as exc:
            raise RestoreError(name, replaced, "interrupted", uncertain=True, upload=upload) from exc
        except Exception as exc:  # anything short of an answer: the recovery may be running
            raise RestoreError(name, replaced, exc, uncertain=True, upload=upload) from exc
        replaced.append(name)  # before counting: a failed count doesn't undo the upload
        try:
            counts[name] = client.count(name, exact=True).count
        except KeyboardInterrupt as exc:
            raise RestoreError(name, replaced, "interrupted while counting") from exc
        except Exception as exc:
            raise RestoreError(name, replaced, exc) from exc
    return counts


class UploadUncertain(RuntimeError):
    """A 5xx answer: Qdrant failing, or a proxy giving up on it while the recovery runs on."""


class UploadRefused(RuntimeError):
    """Qdrant turned the upload down (a 3xx or 4xx answer): nothing was restored."""


def _upload_name(backup: Backup, name: str) -> str:
    return f"{UPLOAD_PREFIX}{backup.path.name}-{name}.snapshot"


def _upload(client: SnapshotClient, http: httpx.Client, backup: Backup, name: str) -> None:
    upload = _upload_name(backup, name)
    outcome = "uncertain"  # until Qdrant answers for itself
    try:
        with (backup.path / f"{name}.snapshot").open("rb") as fh:
            resp = http.post(
                f"/collections/{urllib.parse.quote(name, safe='')}/snapshots/upload",
                params={"priority": "snapshot", "checksum": backup.collections[name]["sha256"],
                        "wait": "true"},
                files={"snapshot": (upload, fh, "application/octet-stream")},
            )
        if resp.status_code >= 500:  # can't tell Qdrant failing from a proxy timing out
            raise UploadUncertain(f"HTTP {resp.status_code}: {resp.text[:300]}")
        if not resp.is_success:  # a redirect isn't followed, so nothing was restored
            outcome = "refused"
            raise UploadRefused(f"Qdrant refused the snapshot ({resp.status_code}): {resp.text[:300]}")
        outcome = "done"
    finally:
        # An uncertain outcome leaves the upload alone: a recovery still
        # running reads it. RestoreError says to delete it afterwards.
        if outcome != "uncertain":
            _drop_upload(client, name, upload, failed=outcome == "refused")


def _drop_upload(client: SnapshotClient, name: str, upload: str, *, failed: bool) -> None:
    """Delete the server-side copy an upload leaves (not on the data volume)."""
    leftover = f"Qdrant's snapshots/{name}/{upload}"
    try:
        if not client.collection_exists(name):
            if failed:  # Qdrant saves the upload before creating the collection from it
                log.warning("restore: %s didn't get created; delete %s if it's there "
                            "(the API can't reach it without the collection)", name, leftover)
            return
        if any(s.name == upload for s in client.list_snapshots(name)):
            client.delete_snapshot(name, upload, wait=True)
    except Exception as exc:  # cleanup only; never mask the upload's outcome
        log.warning("restore: could not delete %s: %s", leftover, exc)
