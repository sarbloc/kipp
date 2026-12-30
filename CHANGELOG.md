# Changelog

All notable changes to KIPP are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

**Upgrading:** nothing changes until you label a fact. Before you do, restart
every running `kipp mcp`: a process on an older version drops the label when
it rewrites an entity.

### Added
- Facts and events can be marked sensitive or fine to share, and an MCP server
  can be started so it hides them (#97).
  - `sensitive` in `memory_store` and `memory_event`;
    `--sensitive/--not-sensitive` in `kipp store` and `kipp event`.
  - `kipp mcp --hide-sensitive` leaves out what's marked sensitive;
    `--only-cleared` shows only what's marked fine to share. Both cover every
    tool, over stdio and `--http`, and a client can't change them.
  - A mark sticks: storing the fact again doesn't clear it, and an update that
    supersedes it is sensitive too unless told otherwise.
  - `kipp label-plan` and `kipp label-apply` sort facts you already have.
  - This limits an MCP server only. A process that can run `kipp` or reach
    Qdrant still reads everything.

## [0.3.0]

**Upgrading:** needs Qdrant server 1.17 or newer for conditional writes (the
bundled `docker-compose.yml` runs 1.20). Existing data needs no migration.

### Added
- `kipp mcp --http` serves the MCP tools over streamable HTTP, for agents
  that can't launch `kipp` themselves (another machine, a cloud agent).
  - Every request needs `Authorization: Bearer $KIPP_MCP_TOKEN`; the server
    won't start without the token. `--no-auth` is allowed on loopback only.
  - It binds 127.0.0.1:8765 by default. `--host`/`--port` change that;
    `--allowed-host` names the hosts clients use (checked against the `Host`
    header), and a wildcard bind requires it.
  - Tool calls run in worker threads, so one slow call doesn't stall other
    clients. stdio is unchanged.
  - Extraction now runs one at a time per domain, across processes and
    threads, so two clients can't apply the same event twice. Two first
    writes into an empty database no longer race on creating collections.
  - OAuth for claude.ai and ChatGPT connectors is not supported yet (#94).
- `kipp restore <stamp>` puts collections back from a `kipp backup`.
  - It's a dry run by default: it checks every snapshot against the
    backup's manifest (size and sha256) and shows the plan.
  - `--apply` takes a fresh safety backup first, then replaces each
    collection (or one per `--collection`).
  - It then checks the point counts and, on failure, prints the rollback
    command.
  - It replaces the manual `curl` upload in `docs/operations.md`.

### Fixed
- Concurrent writes no longer lose facts. Two processes updating one entity
  at once (two MCP servers, or a store during `kipp expire`) used to leave
  only the later write. Entity writes are now conditional on a per-entity
  revision, and a write that loses the race re-reads and re-applies its
  change. `kipp split-apply` and `memory_move` retry too; `kipp repair`
  stops rather than overwrite (re-run it). Extraction sets aside an event
  it may have partly applied (`set_aside_events` in its summary) rather than
  replay it, and marks each event extracted as soon as it lands.
  A write also no longer re-creates an entity deleted since it was read.
  Requires Qdrant server 1.17+ and `qdrant-client>=1.20`. Existing entities
  need no migration.
- The `mcp` dependency floor is now 1.22: older releases fail to import with
  current pydantic.
- The test suite runs from the sdist (#89): it now ships `tests/conftest.py`,
  the test fixtures and `contrib/eval.example.jsonl`, and the LongMemEval
  harness tests skip when `bench/` is absent.

## [0.2.0]

Conversation capture, `kipp overlaps`, and per-domain export and import.

### Added
- `kipp overlaps` (#86): lists entity pairs that cover the same ground, from
  where each current fact's nearest fact on another entity sits. It suggests a
  merge or a fold, and reports parent facts that may belong on a topic entity
  separately. It's read-only and uses the stored fact vectors, with no model load.
- `bench/longmemeval/run_retrieval.py` and `docs/benchmarks.md`: LongMemEval
  retrieval recall (no LLM) for MiniLM, bge-small and bge-base, on capture's
  round text and on user messages alone.
- `run_retrieval.py --unit both`: scores each round by the better of its round
  and user-text cosines (#83). It's worth about one point, so capture is unchanged.
- `kipp-capture`, a Claude Code hook command that spools each conversation
  turn (the user's message and the assistant's prose) from the session
  transcript. Tool calls and output, thinking, subagent messages and injected
  context are dropped. Known secret formats are redacted, and each side is
  clipped at 4,000 characters. It reads only new transcript bytes, spends at
  most 10 seconds per run (a backlog is caught up over several), never
  imports Qdrant or the model, and always exits 0 in hook mode. The spool and
  its state live in `$XDG_STATE_HOME/kipp/capture`, private to the user.
- `kipp capture flush` embeds the spool into each turn's domain's events
  (`source="capture"`). Each text of a turn is its own event, so a turn
  already stored unchanged is skipped, and an updated turn is queued as a new
  event, retiring an older version not yet consolidated (and requeueing a
  retired version that a rewound transcript makes current again). Events are never
  rewritten, so resolving one acknowledges exactly the text that was read.
  An empty spool exits without loading the model, so it's cheap on a
  short cron. Hooks keep appending while it runs. `kipp stats` now reports
  captured turns not yet consolidated (they expire after 30 days like any
  event) and turns spooled but not flushed (#71).
- `KIPP_CAPTURE=off` in an agent's environment turns the capture hook off for
  that process: one private session, or an agent harness that loads user
  hooks but writes its own memory (#71).
- `contrib/kipp-extract.sh` flushes captured turns before extracting, and
  runs `claude -p` with hooks disabled so it never captures itself. The
  extraction prompt has a section on captured conversation turns (#71).
- `docs/capture.md`: hook setup, domain routing, the flush timer
  (`contrib/systemd/kipp-capture-flush.timer`), extraction sizing, and what
  redaction does and doesn't cover (#71).
- `kipp export --domain shared|dev|personal|all` (default `shared`). JSON
  records now carry a `domain` field, and markdown groups by domain when
  exporting several (#65).
- `kipp import` restores each record to its domain. Records without one
  (older exports) go to `shared`. `--domain` imports only one domain, and an
  unknown domain aborts the import before anything is written (#65).

## [0.1.0]

The first release on PyPI, as `kipp-memory`. It installs the `kipp` command.

### Storage
- Entities hold facts and are updated in place. A new fact that repeats an
  existing one (cosine similarity ≥ 0.9) merges into it instead of being added.
- Data lives in three domains (`shared`, `dev`, `personal`), each with four
  kinds of collection (entities, events, decisions, facts). The `shared` domain
  keeps the original collection names, so existing callers keep working.
- Facts have dates. Each records when it became true; `supersedes` marks a fact
  as replaced while keeping it for `as_of` searches.
- An entity with over 30 current facts is flagged as oversized.
  `kipp split-plan` and `kipp split-apply` split it into topic entities, which
  record the entity they came from in `parent`. `memory_move` moves facts
  between entities and never loses one if it fails part way.

### Search
- Every fact is indexed on its own. Search scores each entity by its best match:
  the entity's own vector, its closest fact, or the keyword text. A detail buried
  in a large entity still surfaces.
- Each fact contributes only its first 16 words to the entity's vector, so every
  top fact reaches it.
- `memory_search` returns at least 10 facts per hit, best match first, then adds
  more while the hit stays under about 400 words.

### Extraction
- Events are raw observations, kept for 30 days. An event that starts with a
  `[type:id]` tag is filed on that entity. Cosine matching of untagged events is
  opt-in (`--match-untagged`).
- Events no existing entity matches are left for the agent to turn into new
  entities. Nothing is created automatically.

### Interfaces
- `kipp mcp` is an MCP stdio server. Its tools cover store, get, list, search,
  move, event, extract, listing and resolving unextracted events, embed, and
  stats, each taking a domain.
- On the command line, `store`, `get`, `delete`, `list`, `search`, `event`,
  `extract`, `split-plan` and `dismiss` take `--domain`. The pre-rename
  `memory` command is not installed: call `kipp`.
- `kipp eval` scores recall (hit@k and MRR) against a JSONL file of questions
  with known answers.

### Operations
- `kipp backup` snapshots every collection, checks each file, and keeps the
  newest 7 backups.
- `kipp expire`, `compact`, `reindex` and `oversized` work on one domain or all
  of them. Example systemd units are in `contrib/systemd/`.

[Unreleased]: https://github.com/sarbloc/kipp/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/sarbloc/kipp/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/sarbloc/kipp/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sarbloc/kipp/releases/tag/v0.1.0
