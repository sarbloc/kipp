# Running KIPP

Configuration, housekeeping and backups for a KIPP install. Finish the
[quick start](../README.md#quick-start) first.

## Configuration

With no configuration, KIPP talks to Qdrant at `http://127.0.0.1:6333` without
an API key, which is what the bundled `docker-compose.yml` runs.

Environment variables override that, no file needed:

| Variable | Meaning |
|----------|---------|
| `QDRANT_URL` | Qdrant endpoint. Takes precedence over any config file. |
| `QDRANT_API_KEY` | API key, if your Qdrant requires one. |
| `KIPP_CONFIG` | Path to a config file, replacing the default location. |

Or write `~/.config/kipp/config.json` (under `$XDG_CONFIG_HOME` if that's set
to an absolute path):

```json
{
  "qdrant": {
    "url": "http://127.0.0.1:6333",
    "api_key_env": "QDRANT_API_KEY"
  }
}
```

`api_key_env` names the environment variable that holds the key, so the key
itself never sits in the file. The pre-rename paths,
`~/.config/entity-memory/config.json` then `~/.openclaw/memory.json`, are
still read, in that order, if the new one is missing.

The CLI, the MCP server and the systemd units all read the same settings, so
configure it once.

### Requiring an API key

The bundled compose file leaves Qdrant open on localhost. To require a key,
start it with one set:

```bash
export QDRANT_API_KEY="$(openssl rand -hex 32)"
docker compose up -d --wait
```

Then make the same `QDRANT_API_KEY` visible to every KIPP process: your shell,
your MCP client's `env` block, and `~/.config/kipp/env` for the timers.

### Concurrent writers

Several KIPP processes can write to one store at once: an MCP server per
agent session, the CLI and the timers. Each entity carries a revision that
changes on every write, and a write only lands if the entity is still at the
revision it was read at. A process that loses the race re-reads the entity
and applies its change again, up to 8 times. If it still loses, `memory_store`
returns an error and the CLI exits non-zero; nothing is half-written, so retry
it. Before this, the later of two overlapping writes silently dropped the
other's facts.

Rarely, a write can't be confirmed. Between the write and its check, the
entity was rewritten 16 or more times, deleted and re-created, or rewritten
by an older KIPP (which doesn't track revisions). Two processes creating the
same new entity at the same moment also land here: one of them gets the
error. KIPP reports that ("could not confirm the write landed") instead of
retrying, because replaying a write that did land would apply it twice, or
re-assert a fact superseded since. Check the entity with `kipp get` before
writing again. Upgrade every process sharing a store together.

Extraction writes each event's sentences to an entity in one write, settles
each event as soon as it's done, and carries on with the rest. An event none
of whose writes landed (lost the race 8 times, or its entity was already gone)
stays pending for the next run. An event that may have partly or wholly
landed (a write it couldn't confirm, an entity deleted while being written,
or with untagged matching one entity written and another not) is set aside: `set_aside` on the event holds the
reason, the run summary lists it (`set_aside_events`, and `SET ASIDE` lines
from `kipp extract`), and it's never replayed automatically, since a replay
could re-assert a fact superseded since. Check its entities and re-store
what's missing. Capture never requeues a set-aside event.

Two extraction runs over one domain at once can still both apply an event
they both fetched; a run skips an event another run settled before it got
there, or while it was retrying. Run one extractor per domain (the timers
do).

This needs Qdrant server 1.17 or newer (conditional writes). The bundled
compose file runs 1.20. Entities written by older KIPP versions have no
revision yet. Their first write takes one and they're guarded from then on.
No migration is needed.

One gap remains: a tool that writes Qdrant points directly, without the
revision check, still overwrites. A write no longer re-creates an entity
deleted since it was read.

## Housekeeping

```bash
kipp expire                  # delete events past 30 days and facts past their expiry date
kipp oversized               # list entities over 30 current facts, all domains
kipp overlaps                # list entities that cover the same ground, all domains
kipp split-plan ID -o p.json # group an entity's facts into topic entities
kipp split-apply p.json      # move them (dry run; --apply to write)
kipp label-plan -o p.json    # list facts with no sensitive label, to be sorted
kipp label-apply p.json      # label them (dry run; --apply to write)
kipp compact                 # lossy: delete all but each entity's top 20 facts
kipp stats                   # point count for every collection, plus the capture backlog
kipp reindex                 # rebuild search vectors and fact points from stored facts
```

`expire`, `compact` and `reindex` default to the `shared` domain. Pass
`--domain dev`, `--domain personal` or `--domain all`.

An entity's vector is only rebuilt when the entity is written. After upgrading
to a release that changes how vectors are built, take a backup and run
`kipp reindex --domain all` once, so existing entities pick up the change.
`reindex` never modifies facts. Since issue #49, each entity's vector reads
the first 16 words of each of its top 10 facts. The full text is still stored,
returned and matched by keyword search.

Each fact also has its own point in its domain's `facts` collection
(`facts`, `dev_facts`, `personal_facts`). Search scores each entity by the
better of its entity vector and its best-matching fact, so one fact among many
still finds its entity. Fact points are derived from the entity and rebuilt on
every write. `kipp reindex` backfills them for entities written before they
existed and deletes points whose entity is gone. Until a domain has been
reindexed, its search uses entity vectors alone.

A long-running process (an MCP server, for example) writes entities with the
code it started with. Restart it on the new release before reindexing, or
reindex again after it restarts, so entities it writes in the meantime aren't
left without fact points.

Run `expire` daily (see [systemd timers](#systemd-timers)).

There is no fact cap (issue #52). Since every fact is searched on its own, a
big entity doesn't hurt recall much, but it does bloat `memory_get` and every
agent's context. Once an entity passes 30 current facts, `memory_store`
returns an `oversized` note and `kipp store` prints one: split it into topic
entities named `<id>-<topic>` (`person:alice-health`, `person:alice-career`).
Superseded facts don't count towards the 30. `kipp oversized` lists every
entity over the line.

### Labelling sensitive facts

`kipp mcp --hide-sensitive` hides facts marked sensitive, and `--only-cleared`
shows only facts marked fine to share. Facts stored before you started
labelling have no label: the first shows them, the second doesn't. To sort
them:

```bash
kipp backup
kipp label-plan -o labels.json       # every fact and waiting event with no label
# edit labels.json: set "sensitive" to true or false, or leave it null
kipp label-apply labels.json         # dry run
kipp label-apply labels.json --apply
rm labels.json
```

- **Restart every running `kipp mcp` first.** One started before labels
  existed drops them when it rewrites an entity.
- **The file holds the full text of your memory.** It's created readable by
  you only. Delete it when you're done.
- **Clearing a mark.** Storing a sensitive fact again never clears it. Use
  `kipp label-plan --include-labelled` and set `"sensitive": false`.
- **Changed since.** An entry is skipped, and reported, if its fact was
  labelled, or its event turned into facts, after the plan was made. Make
  another plan at the end to catch anything stored in the meantime, and
  after an extraction, move or repair that was cut off: it can leave a second
  copy of a text, and labelling one copy doesn't label the other. The new plan
  lists it.
- **If `label-apply` is cut off,** run it again with the same file.

An update that `supersedes` a sensitive fact is sensitive too, unless it says
otherwise. Facts take the label of the event they came from. Captured
conversation turns start with no label; one marked sensitive stays so as the
turn grows. When it expires, its text is deleted and a marker without text
stays, so the turn is still sensitive if its session is resumed. Backups, exports and imports keep labels.

### Splitting an entity

```bash
kipp backup
kipp split-plan person:alice --domain personal -o alice.json
# edit alice.json
kipp split-apply alice.json            # dry run: what would move where
kipp split-apply alice.json --apply
```

`split-plan` only reads. It groups the entity's current facts by topic
(Ward clustering of their embeddings, about 12 facts per group; `--groups N`
overrides) and writes JSON:

```json
{
  "source": "person:alice",
  "domain": "personal",
  "groups": [
    {"target": "person:alice-knee", "keywords": ["knee", "physio"], "facts": ["..."]}
  ],
  "keep": ["..."]
}
```

Rename each `target`, move facts between groups, delete groups you don't
want. Facts in `keep`, or in no group, stay on the source: leave its core
identity there. Groups of fewer than 3 facts start out in `keep`. Each fact
may appear only once.

`split-apply` moves each group with the same code as the `memory_move` MCP
tool:

- Facts match by exact text and move unchanged: dates, source and hit count.
  A text takes only its current facts, so repeating a move takes nothing
  new; history moves only with its replacement.
- Superseded facts follow the fact that replaced them, whichever group moves
  first. If the replacing text occurs more than once, the link goes to the
  latest occurrence in effect on the supersession date, counting ones
  already moved to the source's children; a tie leaves the history where
  it is. Unlinked history stays
  on the source, and so does history whose replacement was later reworded by
  a merge (#26).
- A plan that lists a history-only text in `keep` or another group, while
  its replacement's group would carry it, is rejected before anything moves.
- A target that doesn't exist is created with the type from its id and
  `parent` set to the source. `kipp get` on the source lists its children.
- The target is written before the facts leave the source. If a run is
  interrupted, a fact can be on both, never on neither; run the same plan
  again to finish. Facts already moved are reported as such, and the re-run
  also repairs the search index.
- On a re-run, a leftover copy merges with its original only if both are
  unchanged (same text, dates, source and supersession). If either was
  changed in between, you get a duplicate to clean up, never a lost fact.
- Facts landing on an existing target are not similarity-merged, so a near
  duplicate stays a separate fact.
- Moves in one domain take a lock (`~/.cache/kipp/move-<domain>.lock`), so
  two moves never clobber each other. An ordinary `memory_store` doesn't:
  like any two KIPP writes to the same entity, a store racing a move is
  last-writer-wins. The move re-reads the target before touching the source
  and leaves anything a racing write knocked off it on the source, which
  narrows that window to the gap between two reads. Anything that changed
  during the move is reported as left on the source; re-run to finish.
- `kipp repair` leaves a fact tagged with an entity's id alone when it sits
  in a topic entity of it (`<id>-<topic>`, or a child via `parent`). Apply a split while
  nothing else is writing that entity (pause the agent, or pick a quiet
  moment).

Deleting a parent leaves its children's `parent` pointing at nothing. Nothing
follows parent links except `children` in `kipp get` and `memory_get`.

`compact` still exists but deletes facts, so nothing schedules it. Use it
only after a backup, and only when losing the lowest-scored facts is fine.

### Finding overlapping entities

```bash
kipp overlaps                          # every domain
kipp overlaps --domain dev --json
```

Two entities can end up about the same thing: two ids for one project, a
renamed entity, a topic entity created without `parent`. Search then splits its
votes between them and recall suffers. `kipp overlaps` only reads. For every
current fact it finds the most similar fact on another entity in the same
domain, using the stored fact vectors, so it loads no model and takes a few
seconds. If that neighbour reaches cosine 0.6 (`--threshold`), the fact
counts towards the neighbour's entity.

- **Overlapping entities:** a pair is listed when at least 2 (`--min-facts`)
  of one entity's facts count towards the other, and that's at least half
  (`--min-overlap 0.5`) of its current facts. Both sides over the line:
  merge them. One side: fold it into the other, or make it a topic entity
  of it.
- **Parent facts nearest a topic entity:** a topic entity's facts sitting
  close to its parent's is expected, so those pairs are listed separately.
  What's counted is the parent's facts whose nearest neighbour is on the
  topic. Those may belong on the topic: move them with `memory_move`.

Each pair shows up to three of its strongest fact matches. Nothing is changed:
merge with `memory_move` (or `kipp split-apply`), then delete the emptied
entity. An entity whose fact points don't match its current facts (written
before fact points existed, or mid-write) is left out with a warning, since
its shares would be wrong. `kipp reindex` fixes it.

## Recall evaluation

`kipp eval` scores search against questions whose answer you already know.
Run it before and after any change to search, merge or how facts are written,
and compare the numbers. It only reads.

```bash
kipp eval                          # uses ~/.config/kipp/eval.jsonl
kipp eval path/to/cases.jsonl --k 10
kipp eval --json                   # per-case ranks for scripting
```

A case file is JSON Lines, one question per line. Blank lines and lines
starting with `//` are skipped.

```json
{"query": "who leads the billing team", "expected": "person:alice"}
{"query": "...", "expected": ["project:a", "project:b"], "domain": "dev", "fact": "retries back off"}
```

- `expected`: the entity id that should answer, or a list where any id counts.
- `domain`: `shared` (default), `dev` or `personal`.
- `fact`: optional text from the fact that answers the question. The report
  then says whether that fact starts inside the part of the entity's search
  text the embedding model reads (`window:in`) or past it (`window:out`).
  Facts past the window can't influence the entity's vector.

The report gives hit@1, hit@5 and mean reciprocal rank overall, per domain and
per window group, then lists every question that missed the top 5.
[`contrib/eval.example.jsonl`](../contrib/eval.example.jsonl) matches the
README quick start.

Write questions the way you'd ask them, not by copying fact text, or the
scores will flatter search. A case file built from real memory holds personal
data, so keep it out of version control.

## Backup and restore

```bash
kipp backup
```

This takes a native Qdrant snapshot of every collection in every domain and:

- downloads it to `~/backups/qdrant/<UTC stamp>/`;
- checks each file against the sha256 that Qdrant reports;
- writes a `manifest.json` of point counts and digests;
- deletes the server-side copy.

The newest 7 backups are kept (a week of nightlies; manual runs share the
slots). `--keep N` changes that and `--dest DIR` moves
them. A failed run leaves nothing under a stamp name, so every stamp directory
is a complete backup.

The backups sit on the same disk as the data. They cover a bad migration or an
accidental delete, not a dead drive. To copy them elsewhere, see
[Off-machine copies](#off-machine-copies).

### Restore

```bash
kipp restore <stamp>                       # check the backup, show the plan
kipp restore <stamp> --apply               # replace every collection
kipp restore <stamp> --collection entities --collection facts --apply
```

`<stamp>` is a backup directory's name, such as `20261207T044500Z`. Without
`--apply`, nothing changes. KIPP checks each snapshot file's size and sha256
against the backup's `manifest.json` and lists each collection's point count,
in the backup and now. A damaged backup is refused before anything is touched.

With `--apply`:

1. It takes a fresh backup of every collection. Nothing is pruned, so the
   backup you're restoring from stays.
2. It uploads each snapshot. Qdrant checks it against the manifest's sha256
   and replaces the collection, or creates it if it's missing.
3. It checks each collection's point count against the manifest.

If a step fails, or a count differs, KIPP says which collections were already
restored and prints the command that rolls back to the fresh backup. That
command passes `--no-safety-backup`, since every state is already in one of
the two backups, and a damaged collection can't be snapshotted anyway. If an
upload's outcome is unknown (a timeout, a 5xx answer, or Ctrl-C), Qdrant
may still be recovering that collection: wait for its log to show the
recovery finished before rolling back.

Restore refuses a name that's an alias on the server, and only acts on
collection names made of letters, digits, `_` and `-`.

Stop every KIPP writer first: the MCP servers (agent sessions) and the timers.
A write that lands during a restore is lost, or makes a count differ.

Restore a domain's `entities`, `decisions` and `facts` together, or run
`kipp reindex --domain <domain>` afterwards; KIPP reminds you. The fact index
is derived from the other two, so restoring part of the group leaves search
out of step.

A collection that didn't exist before the restore isn't in the safety backup;
the rollback instructions say to delete it.

## systemd timers

`contrib/systemd/` has three user timers:

| Timer | Runs |
|-------|------|
| `kipp-expire.timer` | `kipp expire --domain all`, daily at 03:30 |
| `kipp-backup.timer` | `kipp backup`, daily at 04:45, after expiry |
| `kipp-capture-flush.timer` | `kipp capture flush`, every 5 minutes; only useful with [capture](capture.md) |

Install them from the repo checkout:

```bash
cp contrib/systemd/kipp-*.service contrib/systemd/kipp-*.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kipp-expire.timer kipp-backup.timer
systemctl --user list-timers 'kipp-*'
```

- **Binary path.** The units run `~/.local/bin/kipp`, where pipx puts it. If
  yours is elsewhere, edit `ExecStart` in the `.service` files.
- **Environment.** If you set `QDRANT_URL` or `QDRANT_API_KEY`, put them in
  `~/.config/kipp/env` as `KEY=value` lines. The units read that file.
- **Without a login session.** User timers only run while you're logged in,
  unless you enable lingering: `loginctl enable-linger "$USER"`.

On macOS, run the same two commands from `launchd` or `cron`.

### Off-machine copies

`kipp backup` writes to the same disk as the data. To survive a dead drive,
copy each backup somewhere else. [rclone](https://rclone.org) does this for
Google Drive, S3, Backblaze B2, Dropbox, an SFTP host and about 70 other
backends. It's a separate install, not a KIPP dependency.

1. Create a remote with `rclone config`. These steps call it `offsite`. A
   backup holds everything in memory as plain data, so keep the remote
   private, and consider wrapping it in an rclone
   [`crypt`](https://rclone.org/crypt/) remote so it's encrypted before it
   leaves the machine.
2. Copy after each successful backup with a drop-in on the backup unit:

   ```bash
   systemctl --user edit kipp-backup.service
   ```

   ```ini
   [Service]
   ExecStartPost=/usr/bin/rclone copy %h/backups/qdrant offsite:kipp-backups --exclude "/.partial-*/**"
   ```

   `ExecStartPost` only runs when `kipp backup` succeeded, so only complete
   backups are copied. Check the path with `command -v rclone`.
3. `rclone copy` never deletes, so old backups pile up on the remote, where
   the local `--keep` doesn't reach. Prune them with a second line, here
   keeping 30 days:

   ```ini
   ExecStartPost=/usr/bin/rclone delete offsite:kipp-backups --min-age 30d
   ExecStartPost=/usr/bin/rclone rmdirs offsite:kipp-backups --leave-root
   ```

Without systemd, the same from cron:

```cron
45 4 * * * $HOME/.local/bin/kipp backup && /usr/bin/rclone copy $HOME/backups/qdrant offsite:kipp-backups --exclude "/.partial-*/**"
```

To restore from the remote, copy one backup back, then restore it as
described in [Backup and restore](#backup-and-restore):

```bash
rclone copy offsite:kipp-backups/<stamp> ~/backups/qdrant/<stamp>
```

### Moving from entity-memory units

Older installs have `entity-memory-expire` and `entity-memory-backup` units.
They call `memory`, which no longer exists, so they fail until you replace
them. Remove them:

```bash
systemctl --user disable --now entity-memory-expire.timer entity-memory-backup.timer
rm ~/.config/systemd/user/entity-memory-{expire,backup}.{service,timer}
```

Then install the `kipp-*` units as above. They also read the old
`~/.config/entity-memory/env`, so existing settings carry over.
