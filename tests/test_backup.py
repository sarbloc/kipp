"""Unit tests for backup.py (#38). No Qdrant needed: a fake snapshot client
plus an httpx.MockTransport serving the snapshot bytes."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kipp.backup import PARTIAL_PREFIX, STALE_PARTIAL_SECONDS, backup_all, prune

NOW = datetime(2026, 11, 19, 16, 0, 0)
STAMP = "20261119T160000Z"


class FakeClient:
    def __init__(self, blobs: dict[str, bytes], checksums: dict[str, str] | None = None):
        self.blobs = blobs
        self.checksums = checksums or {n: hashlib.sha256(b).hexdigest() for n, b in blobs.items()}
        self.live: set[tuple[str, str]] = set()
        self.deleted: list[tuple[str, str]] = []

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in self.blobs])

    def count(self, collection_name, exact=True):
        return SimpleNamespace(count=len(collection_name))

    def create_snapshot(self, collection_name, wait=True):
        name = f"{collection_name}-snap.snapshot"
        self.live.add((collection_name, name))
        return SimpleNamespace(name=name, checksum=self.checksums[collection_name])

    def delete_snapshot(self, collection_name, snapshot_name, wait=True):
        self.live.discard((collection_name, snapshot_name))
        self.deleted.append((collection_name, snapshot_name))


def http_for(client: FakeClient, status: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        _, _, collection, _, _ = request.url.path.split("/")
        return httpx.Response(status, content=client.blobs[collection])

    return httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(handler))


def test_backup_writes_verified_snapshots_and_manifest(tmp_path):
    client = FakeClient({"entities": b"E" * 10, "dev_events": b"D" * 3})

    result = backup_all(client, http_for(client), tmp_path, NOW)

    final = tmp_path / STAMP
    assert result.path == final
    assert (final / "entities.snapshot").read_bytes() == b"E" * 10
    assert (final / "dev_events.snapshot").read_bytes() == b"D" * 3
    manifest = json.loads((final / "manifest.json").read_text())
    assert manifest["collections"]["entities"] == {
        "points": len("entities"), "bytes": 10,
        "sha256": hashlib.sha256(b"E" * 10).hexdigest(),
    }
    assert set(manifest["collections"]) == {"entities", "dev_events"}
    assert os.stat(final / "entities.snapshot").st_mode & 0o777 == 0o600
    assert os.stat(final).st_mode & 0o777 == 0o700
    assert not client.live  # every server-side snapshot cleaned up
    assert not list(tmp_path.glob(f"{PARTIAL_PREFIX}*"))


def test_checksum_mismatch_leaves_no_backup(tmp_path):
    client = FakeClient({"entities": b"E", "events": b"V"}, checksums={"entities": "0" * 64, "events": "0" * 64})

    with pytest.raises(RuntimeError, match="sha256"):
        backup_all(client, http_for(client), tmp_path, NOW)

    assert list(tmp_path.iterdir()) == []
    assert not client.live


def test_failed_download_still_deletes_server_snapshot(tmp_path):
    client = FakeClient({"entities": b"E"})

    with pytest.raises(httpx.HTTPStatusError):
        backup_all(client, http_for(client, status=500), tmp_path, NOW)

    assert client.deleted == [("entities", "entities-snap.snapshot")]
    assert not client.live
    assert list(tmp_path.iterdir()) == []


def test_empty_download_is_an_error(tmp_path):
    client = FakeClient({"entities": b""}, checksums={"entities": ""})

    with pytest.raises(RuntimeError, match="empty"):
        backup_all(client, http_for(client), tmp_path, NOW)

    assert list(tmp_path.iterdir()) == []


def test_existing_stamp_is_not_overwritten(tmp_path):
    (tmp_path / STAMP).mkdir()
    client = FakeClient({"entities": b"E"})

    with pytest.raises(FileExistsError):
        backup_all(client, http_for(client), tmp_path, NOW)

    assert not client.deleted  # never reached Qdrant


def test_keep_must_be_positive(tmp_path):
    client = FakeClient({"entities": b"E"})
    with pytest.raises(ValueError):
        backup_all(client, http_for(client), tmp_path, NOW, keep=0)


def test_backup_prunes_to_keep(tmp_path):
    for stamp in ("20261101T000000Z", "20261102T000000Z", "20261103T000000Z"):
        (tmp_path / stamp).mkdir()
    client = FakeClient({"entities": b"E"})

    result = backup_all(client, http_for(client), tmp_path, NOW, keep=2)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["20261103T000000Z", STAMP]
    assert sorted(p.name for p in result.pruned) == ["20261101T000000Z", "20261102T000000Z"]


def test_prune_only_touches_its_own_names(tmp_path):
    for name in ("20261101T000000Z", "20261102T000000Z", "notes", "2026-11-01"):
        (tmp_path / name).mkdir()
    (tmp_path / "20261103T000000Z.tar").write_text("x")  # a file, not a backup dir

    removed = prune(tmp_path, keep=1)

    assert [p.name for p in removed] == ["20261101T000000Z"]
    assert {p.name for p in tmp_path.iterdir()} == {
        "20261102T000000Z", "notes", "2026-11-01", "20261103T000000Z.tar",
    }


def test_prune_removes_only_stale_partials(tmp_path):
    stale = tmp_path / f"{PARTIAL_PREFIX}20261101T000000Z"
    fresh = tmp_path / f"{PARTIAL_PREFIX}20261119T155900Z"
    stale.mkdir()
    fresh.mkdir()
    old = time.time() - STALE_PARTIAL_SECONDS - 60
    os.utime(stale, (old, old))

    removed = prune(tmp_path, keep=14)

    assert removed == [stale]
    assert fresh.exists()  # a concurrent run's in-flight directory


def test_prune_keeps_everything_when_under_limit(tmp_path):
    for stamp in ("20261101T000000Z", "20261102T000000Z"):
        (tmp_path / stamp).mkdir()
    assert prune(tmp_path, keep=14) == []
    assert len(list(Path(tmp_path).iterdir())) == 2


# ── restore ──────────────────────────────────────────────

from kipp.backup import RestoreError, load_backup, restore_all, verify_files  # noqa: E402

BLOBS = {"entities": b"E" * 10, "facts": b"F" * 4, "events": b"V" * 6}


class RestoreClient(FakeClient):
    """A FakeClient that also takes snapshot uploads (via ``http_with_uploads``)."""

    def __init__(self, blobs, points=None):
        super().__init__(blobs)
        self.points = dict(points if points is not None else {n: 1 for n in blobs})
        self.uploads: list[tuple[str, str, dict]] = []  # (collection, filename, params)
        self.server_copies: set[tuple[str, str]] = set()
        self.after_upload: dict[str, int] = {}  # points a collection holds once restored

    def count(self, collection_name, exact=True):
        return SimpleNamespace(count=self.points[collection_name])

    def collection_exists(self, collection_name):
        return collection_name in self.points

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in self.points])

    aliases: tuple[str, ...] = ()

    def get_aliases(self):
        return SimpleNamespace(aliases=[SimpleNamespace(alias_name=a) for a in self.aliases])

    def list_snapshots(self, collection_name):
        return [SimpleNamespace(name=s) for c, s in self.server_copies if c == collection_name]

    def delete_snapshot(self, collection_name, snapshot_name, wait=True):
        self.server_copies.discard((collection_name, snapshot_name))
        super().delete_snapshot(collection_name, snapshot_name, wait)


def http_with_uploads(client: RestoreClient, refuse: set[str] = frozenset()) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        parts = request.url.path.split("/")
        collection = parts[2]
        if request.method == "GET":  # a backup's download
            return httpx.Response(200, content=client.blobs[collection])
        body = request.read()
        filename = body.split(b'filename="')[1].split(b'"')[0].decode()
        client.uploads.append((collection, filename, dict(request.url.params)))
        client.server_copies.add((collection, filename))
        if collection in refuse:
            return httpx.Response(400, json={"status": {"error": "Checksum mismatch"}})
        client.points[collection] = client.after_upload.get(collection, 1)
        return httpx.Response(200, json={"result": True})

    return httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(handler))


def _make_backup(tmp_path, blobs=BLOBS) -> Path:
    client = RestoreClient(blobs)
    backup_all(client, http_with_uploads(client), tmp_path, NOW)
    return tmp_path / STAMP


def test_load_backup_reads_the_manifest(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    assert backup.path == tmp_path / STAMP
    assert set(backup.collections) == set(BLOBS)


@pytest.mark.parametrize("stamp, error", [
    ("latest", ValueError), (f"{PARTIAL_PREFIX}{STAMP}", ValueError), ("20200101T000000Z", FileNotFoundError),
])
def test_load_backup_refuses_anything_but_a_complete_backup(tmp_path, stamp, error):
    _make_backup(tmp_path)
    with pytest.raises(error):
        load_backup(tmp_path, stamp)


@pytest.mark.parametrize("damage, message", [
    (lambda p: p.write_bytes(b"X" * 10), "sha256"),
    (lambda p: p.write_bytes(b"E"), "bytes"),
    (lambda p: p.unlink(), "missing"),
])
def test_verify_files_catches_a_damaged_snapshot(tmp_path, damage, message):
    path = _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    verify_files(backup, ["entities", "facts"])
    damage(path / "entities.snapshot")
    with pytest.raises(RuntimeError, match=message):
        verify_files(backup, ["entities"])
    verify_files(backup, ["facts"])  # only the named files are checked


def test_restore_uploads_each_snapshot_with_its_checksum_and_cleans_up(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS, points={"entities": 99, "facts": 99})
    client.after_upload = {"entities": 7, "facts": 3}

    counts = restore_all(client, http_with_uploads(client), backup, ["entities", "facts"])

    assert counts == {"entities": 7, "facts": 3}
    assert [(c, p["priority"], p["checksum"], p["wait"]) for c, _, p in client.uploads] == [
        ("entities", "snapshot", backup.collections["entities"]["sha256"], "true"),
        ("facts", "snapshot", backup.collections["facts"]["sha256"], "true"),
    ]
    assert not client.server_copies  # the copy each upload leaves is deleted


def test_restore_stops_at_a_refused_upload_and_says_what_was_done(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)

    with pytest.raises(RestoreError, match="Already restored: entities") as info:
        restore_all(client, http_with_uploads(client, refuse={"facts"}), backup,
                    ["entities", "facts", "events"])

    assert info.value.restored == ["entities"]
    assert [c for c, _, _ in client.uploads] == ["entities", "facts"]  # events never touched
    assert not client.server_copies


def test_backup_with_keep_none_prunes_nothing(tmp_path):
    for stamp in ("20261101T000000Z", "20261102T000000Z"):
        (tmp_path / stamp).mkdir()
    client = FakeClient({"entities": b"E"})
    result = backup_all(client, http_for(client), tmp_path, NOW, keep=None)
    assert result.pruned == []
    assert len(list(tmp_path.iterdir())) == 3


# ── kipp restore (CLI) ───────────────────────────────────

@pytest.fixture
def restore_cli(tmp_path, monkeypatch):
    import kipp.cli as cli

    _make_backup(tmp_path)
    client = RestoreClient(BLOBS, points={"entities": 5, "facts": 5, "events": 5})
    client.after_upload = {"entities": 1, "facts": 1, "events": 1}  # what the manifest records
    monkeypatch.setattr(cli, "get_client", lambda **kw: client)
    monkeypatch.setattr(cli, "_snapshot_http", lambda c: http_with_uploads(client))
    monkeypatch.setattr(cli, "datetime", SimpleNamespace(now=lambda tz=None: datetime(2026, 12, 1, 9, 0, 0)))

    def run(*args):
        from click.testing import CliRunner
        return CliRunner().invoke(cli.main, ["restore", *args, "--dest", str(tmp_path)])

    return client, run


def test_restore_dry_run_changes_nothing(restore_cli, tmp_path):
    client, run = restore_cli
    result = run(STAMP)
    assert result.exit_code == 0, result.output
    assert "files verified" in result.output and "Dry run" in result.output
    assert "1 points in backup, 5 now" in result.output
    assert client.uploads == [] and client.live == set()
    assert sorted(p.name for p in tmp_path.iterdir()) == [STAMP]  # no safety backup


def test_restore_apply_takes_a_safety_backup_first(restore_cli, tmp_path):
    client, run = restore_cli
    result = run(STAMP, "--apply")
    assert result.exit_code == 0, result.output
    safety = tmp_path / "20261201T090000Z"
    assert (safety / "manifest.json").is_file()
    # Safety backup holds the pre-restore state; restore came after it.
    assert json.loads((safety / "manifest.json").read_text())["collections"]["entities"]["points"] == 5
    assert sorted(c for c, _, _ in client.uploads) == sorted(BLOBS)
    assert "Restored 3 collection(s)" in result.output


def test_restore_refuses_a_damaged_backup_before_touching_anything(restore_cli, tmp_path):
    client, run = restore_cli
    (tmp_path / STAMP / "facts.snapshot").write_bytes(b"X" * 4)
    result = run(STAMP, "--apply")
    assert result.exit_code != 0 and "failed verification, nothing changed" in result.output
    assert client.uploads == [] and sorted(p.name for p in tmp_path.iterdir()) == [STAMP]


def test_restore_rejects_an_unknown_collection(restore_cli):
    client, run = restore_cli
    result = run(STAMP, "--collection", "nope")
    assert result.exit_code != 0 and "not in backup" in result.output


def test_restore_reports_a_point_count_mismatch_with_a_rollback(restore_cli):
    client, run = restore_cli
    client.after_upload["events"] = 2
    result = run(STAMP, "--apply")
    assert result.exit_code != 0
    assert "point counts differ from the backup for events" in result.output
    assert "kipp restore 20261201T090000Z" in result.output


def test_restore_failure_names_the_rollback(restore_cli, monkeypatch):
    import kipp.cli as cli

    client, run = restore_cli
    monkeypatch.setattr(cli, "_snapshot_http", lambda c: http_with_uploads(client, refuse={"facts"}))
    result = run(STAMP, "--apply", "--collection", "entities", "--collection", "facts")
    assert result.exit_code != 0
    assert "Already restored: entities" in result.output
    assert any(line.strip().startswith("kipp restore 20261201T090000Z")
               and line.strip().endswith("--no-safety-backup") for line in result.output.splitlines())


@pytest.mark.parametrize("selection, noted", [
    (["entities"], True), (["facts"], True), (["entities", "facts"], True),  # decisions left out
    (["events"], False),
])
def test_restoring_part_of_a_domain_notes_the_stale_fact_index(restore_cli, selection, noted):
    client, run = restore_cli
    args = [a for name in selection for a in ("--collection", name)]
    result = run(STAMP, *args)
    assert ("kipp reindex --domain shared" in result.output) is noted


def test_restore_rollback_names_collections_it_created(restore_cli, monkeypatch, tmp_path):
    import kipp.cli as cli

    client, run = restore_cli
    del client.points["entities"]  # missing before the restore: Qdrant creates it
    monkeypatch.setattr(cli, "_snapshot_http", lambda c: http_with_uploads(client, refuse={"facts"}))
    result = run(STAMP, "--apply", "--collection", "entities", "--collection", "facts")
    assert result.exit_code != 0
    lines = [line.strip() for line in result.output.splitlines()]
    assert (f"kipp restore 20261201T090000Z --dest {tmp_path} --collection facts "
            "--apply --no-safety-backup") in lines  # a line of its own: copies cleanly
    assert "then delete these, which didn't exist before the restore: entities" in lines


def test_a_failed_count_still_reports_the_upload_as_done(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)
    client.count = lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("gone"))

    with pytest.raises(RestoreError, match="Already restored: entities") as info:
        restore_all(client, http_with_uploads(client), backup, ["entities", "facts"])
    assert info.value.restored == ["entities"]


def _add_odd_collection(path):
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["collections"]["%65ntities"] = manifest["collections"]["entities"]
    (path / "manifest.json").chmod(0o600)
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_restore_never_acts_on_a_name_that_could_reach_another_collection(tmp_path):
    path = _make_backup(tmp_path)
    _add_odd_collection(path)
    backup = load_backup(tmp_path, STAMP)  # loads: an odd name elsewhere in it is fine
    client = RestoreClient(BLOBS)
    with pytest.raises(ValueError, match="%65ntities"):
        restore_all(client, http_with_uploads(client), backup, ["%65ntities"])
    assert client.uploads == []


def test_the_cli_refuses_odd_names_but_restores_the_rest(restore_cli, tmp_path):
    client, run = restore_cli
    _add_odd_collection(tmp_path / STAMP)
    result = run(STAMP)
    assert result.exit_code != 0 and "%65ntities" in result.output
    result = run(STAMP, "--collection", "entities", "--apply")
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("status, uncertain", [
    (504, True), (502, True), (524, True), (500, True), (307, False), (400, False), (404, False),
])
def test_restore_outcome_by_upload_status(tmp_path, status, uncertain):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)
    http = httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(
        lambda r: httpx.Response(status, headers={"location": "http://elsewhere/"})))
    with pytest.raises(RestoreError) as info:
        restore_all(client, http, backup, ["entities"])
    assert info.value.uncertain is uncertain
    assert info.value.restored == []


def test_an_interrupted_restore_says_what_it_did(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)
    inner = http_with_uploads(client)

    def handler(request):
        if "/facts/" in request.url.path:
            raise KeyboardInterrupt
        return inner._transport.handle_request(request)

    http = httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(handler))
    with pytest.raises(RestoreError, match="interrupted. Already restored: entities") as info:
        restore_all(client, http, backup, ["entities", "facts"])
    assert info.value.uncertain
    assert f"kipp-restore-{STAMP}-facts.snapshot" in str(info.value)


def test_restore_refuses_to_write_through_an_alias(restore_cli):
    client, run = restore_cli
    client.aliases = ("entities",)
    result = run(STAMP, "--apply")
    assert result.exit_code != 0 and "aliases" in result.output
    assert client.uploads == []


def test_restore_plans_around_an_unreadable_collection(restore_cli):
    client, run = restore_cli
    real = client.count

    def broken(collection_name, exact=True):
        if collection_name == "facts":
            raise RuntimeError("No active replica")
        return real(collection_name, exact)

    client.count = broken
    result = run(STAMP, "--collection", "facts")
    assert result.exit_code == 0, result.output
    assert "unreadable now" in result.output


def test_restore_without_a_safety_backup(restore_cli, tmp_path):
    client, run = restore_cli
    result = run(STAMP, "--apply", "--no-safety-backup")
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == [STAMP]
    assert len(client.uploads) == 3


def test_a_lost_upload_response_is_reported_as_maybe_still_running(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)

    def timeout(request):
        raise httpx.ReadTimeout("timed out", request=request)

    http = httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(timeout))
    with pytest.raises(RestoreError, match="may still be recovering entities") as info:
        restore_all(client, http, backup, ["entities"])
    assert info.value.uncertain


def test_a_failed_upload_to_a_missing_collection_warns_of_a_leftover(tmp_path, caplog):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS, points={})  # nothing exists yet
    with pytest.raises(RestoreError):
        restore_all(client, http_with_uploads(client, refuse={"entities"}), backup, ["entities"])
    assert "snapshots/entities/kipp-restore-" in caplog.text


def test_upload_urls_encode_the_collection_name(tmp_path):
    from kipp.backup import Backup, _upload

    seen = []
    snap = tmp_path / "a-b.snapshot"
    snap.write_bytes(b"x")
    http = httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(
        lambda r: seen.append(r.url.raw_path) or httpx.Response(200, json={"result": True})))
    _upload(RestoreClient({}, points={}), http, Backup(tmp_path, "", {"a-b": {"sha256": "0"}}), "a-b")
    assert seen[0].startswith(b"/collections/a-b/snapshots/upload")


def test_an_uncertain_upload_is_left_for_the_recovery_to_read(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)
    inner = http_with_uploads(client)

    def saved_then_gateway(request):
        inner._transport.handle_request(request)  # Qdrant saved it and is recovering...
        return httpx.Response(504)  # ...but the proxy gave up waiting

    http = httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(saved_then_gateway))
    with pytest.raises(RestoreError, match="may still be recovering"):
        restore_all(client, http, backup, ["entities"])
    assert client.server_copies == {("entities", f"kipp-restore-{STAMP}-entities.snapshot")}


def test_an_interrupt_while_counting_still_reports_the_restore(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)

    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    client.count = interrupted
    with pytest.raises(RestoreError, match="Already restored: entities") as info:
        restore_all(client, http_with_uploads(client), backup, ["entities"])
    assert info.value.restored == ["entities"]


def test_identifiers_with_a_trailing_newline_are_refused(tmp_path):
    from kipp.backup import unsafe_names

    _make_backup(tmp_path)
    with pytest.raises(ValueError):
        load_backup(tmp_path, STAMP + "\n")
    assert unsafe_names(["entities\n", "entities"]) == ["entities\n"]


def test_an_unreadable_upload_answer_is_uncertain(tmp_path):
    _make_backup(tmp_path)
    backup = load_backup(tmp_path, STAMP)
    client = RestoreClient(BLOBS)
    http = httpx.Client(base_url="http://qdrant", transport=httpx.MockTransport(
        lambda r: httpx.Response(504, headers={"content-encoding": "gzip"}, content=b"not gzip")))
    with pytest.raises(RestoreError, match="may still be recovering") as info:
        restore_all(client, http, backup, ["entities"])
    assert info.value.uncertain
