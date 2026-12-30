"""CLI entry point for the memory command."""

import os
import shlex
import uuid
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click
import httpx
from qdrant_client.models import FieldCondition, Filter, MatchValue

from kipp.access import Access, inherited
from kipp.backup import (
    DEFAULT_KEEP,
    RestoreError,
    backup_all,
    load_backup,
    unsafe_names,
    restore_all,
    verify_files,
)
from kipp.config import EVENT_TTL_DAYS
from kipp.client import (
    COLLECTION_KINDS,
    DOMAINS,
    WriteError,
    WriteUnconfirmed,
    collection_name,
    collection_stats,
    count_events,
    delete_entity,
    ensure_collections,
    get_client,
    get_entity,
    list_children,
    qdrant_connection,
    scroll_entities,
    store_event,
)
from kipp.extract import MATCH_THRESHOLD
from kipp.maintenance import compact_domain, expire_events, expire_facts, reindex_domain
from kipp.facts import update_entity
from kipp.locks import domain_lock, label_lock
from kipp.merge import (
    SPLIT_THRESHOLD,
    current_fact_count,
    long_fact_warning,
    mark_superseded,
    merge,
    oversized_warning,
)
from kipp.models import Entity, Fact
from kipp.pipeline import DEFAULT_BATCH_SIZE, run_extraction


def _get_embedder():
    """Lazy-load the embedder (avoids slow import on every CLI call)."""
    from kipp.embedder import Embedder

    return Embedder()


@click.group()
def main():
    """KIPP: entity memory for AI agents."""
    pass


_domain_option = click.option(
    "--domain", type=click.Choice(DOMAINS), default="shared", show_default=True,
    help="Domain to operate on.",
)

_sensitive_option = click.option(
    "--sensitive/--not-sensitive", "sensitive", default=None,
    help="Mark it sensitive (hidden by `kipp mcp --hide-sensitive`) or cleared as fine to "
         "share. Default: no label.",
)


def _label_text(sensitive: bool | None) -> str:
    return {True: " [sensitive]", False: " [cleared]"}.get(sensitive, "")


@main.command()
def init():
    """Create collections and indexes if they don't exist."""
    client = get_client()
    created = ensure_collections(client)
    if created:
        click.echo(f"Created collections: {', '.join(created)}")
    else:
        click.echo("All collections already exist.")


@main.command()
def stats():
    """Show collection sizes and health."""
    client = get_client()
    st = collection_stats(client)
    for name, info in st.items():
        if info.get("exists") is False:
            click.echo(f"{name}: not created")
        else:
            click.echo(f"{name}: {info['points']} points")
    click.echo(_capture_summary(client))


def _capture_summary(client) -> str:
    """Captured turns not yet consolidated (they expire unread) and turns not yet flushed."""
    from kipp.capture import spooled_count
    from kipp.flush import SOURCE

    waiting = {d: count_events(client, domain=d, source=SOURCE, extracted=False) for d in DOMAINS}
    total = sum(waiting.values())
    line = f"captures: {total} unconsolidated"
    if total:
        line += " (" + ", ".join(f"{d} {n}" for d, n in waiting.items() if n) + ")"
    try:
        spooled = f"{spooled_count()} spooled, not yet flushed"
    except (OSError, ValueError) as exc:
        spooled = f"spool unreadable: {exc}"
    return f"{line}; {spooled}"


@main.command()
@click.option("--type", "entity_type", required=True, help="Entity type: person|project|tool|preference|decision")
@click.option("--id", "entity_id", required=True, help="Entity key (e.g. alice, dashboard)")
@click.option("--content", required=True, help="Fact text to store")
@click.option(
    "--supersedes", default=None,
    help="Text of an existing current fact this replaces. "
         "Marks it superseded (kept for --as-of queries, hidden from search).",
)
@click.option(
    "--valid-from", "valid_from", default=None,
    help="ISO date the new fact became true in the world, if not today.",
)
@click.option(
    "--parent", default=None,
    help="Full id of the entity this one was split from, e.g. person:alice.",
)
@_sensitive_option
@_domain_option
def store(
    entity_type: str, entity_id: str, content: str, supersedes: str | None,
    valid_from: str | None, parent: str | None, sensitive: bool | None, domain: str,
):
    """Directly upsert an entity with a fact."""
    client = get_client()
    ensure_collections(client)
    embedder = _get_embedder()

    full_id = f"{entity_type}:{entity_id}" if ":" not in entity_id else entity_id
    now = datetime.utcnow()
    today = now.date().isoformat()

    # Future-effective dating isn't supported yet (issue #24) — see memory_store.
    if valid_from is not None and valid_from[:10] > today:
        raise click.ClickException(
            f"future valid_from {valid_from!r} is not supported yet (today is "
            f"{today}); future-effective dating is tracked in issue #24"
        )

    if parent is not None:
        from kipp.split import check_parent

        try:
            check_parent(client, full_id, parent, domain=domain)
        except ValueError as exc:
            raise click.ClickException(str(exc))

    superseded = None

    def change(existing: Entity) -> Entity:
        nonlocal superseded
        if parent is not None:
            existing.parent = parent
        superseded = None
        marked = None
        if supersedes:
            # Close the old fact exactly when the replacement starts (its valid_from,
            # falling back to today): a backdated replacement must end the old fact at
            # the same date, or an as-of query in the gap sees both as valid (#21).
            marked = mark_superseded(
                existing, supersedes, by=content, on_date=valid_from or today,
            )
            superseded = marked.text if marked is not None else None
        new_fact = Fact(
            text=content, added=today, source="cli:store", valid_from=valid_from,
            sensitive=inherited(sensitive, marked),
        )
        return merge(existing, [new_fact], embedder, now=now)

    try:
        with label_lock(domain, sensitive, supersedes):
            merged = update_entity(
                client, embedder, full_id, change, domain=domain,
                create=lambda: Entity(id=full_id, type=entity_type),
            )
    except WriteError as exc:
        raise click.ClickException(str(exc))
    if merged is None:
        raise click.ClickException(f"{full_id} was deleted while storing; store again to re-create it")

    click.echo(f"Stored: {full_id} ({current_fact_count(merged)} current facts)")
    if supersedes:
        if superseded is not None:
            click.echo(f"  Superseded: {superseded!r}")
        else:
            click.echo(f"  No current fact matched --supersedes {supersedes!r}")
    warning = long_fact_warning(content)
    if warning:
        click.echo(f"  Warning: {warning}", err=True)
    oversized = oversized_warning(merged)
    if oversized:
        click.echo(f"  Oversized: {oversized}", err=True)


@main.command()
@click.argument("entity_id")
@_domain_option
def get(entity_id: str, domain: str):
    """Retrieve a single entity's full detail."""
    client = get_client()
    entity = get_entity(client, entity_id, domain=domain)
    if entity is None:
        click.echo(f"Not found: {entity_id}")
        raise SystemExit(1)

    click.echo(entity.id)
    click.echo(f"Updated: {entity.last_updated}")
    if entity.parent:
        click.echo(f"Parent: {entity.parent}")
    children = list_children(client, entity.id, domain=domain)
    if children:
        click.echo(f"Children: {', '.join(children)}")
    click.echo(f"Facts ({len(entity.facts)}):")
    for f in entity.facts:
        expires = f" [expires {f.expires}]" if f.expires else ""
        superseded = f" [superseded {f.superseded_at}]" if f.superseded_at else ""
        click.echo(f"  [{f.hit_count}x] {f.text} (since {f.added}, last seen {f.last_seen})"
                   f"{expires}{superseded}{_label_text(f.sensitive)}")


@main.command()
@click.argument("entity_id")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
@_domain_option
def delete(entity_id: str, yes: bool, domain: str):
    """Delete an entity permanently."""
    if not yes:
        click.confirm(f"Delete {entity_id} from {domain}?", abort=True)

    client = get_client()
    if delete_entity(client, entity_id, domain=domain):
        click.echo(f"Deleted: {entity_id} ({domain})")
    else:
        click.echo(f"Not found in {domain}: {entity_id}")
        raise SystemExit(1)


@main.command(name="list")
@click.option("--type", "entity_type", default=None, help="Filter by type")
@_domain_option
def list_entities(entity_type: str | None, domain: str):
    """List all known entities."""
    client = get_client()
    entities = scroll_entities(client, entity_type, domain=domain)
    if not entities:
        click.echo("No entities found.")
        return
    for e in entities:
        updated = e.last_updated[:10] if e.last_updated else "unknown"
        click.echo(f"{e.id} ({len(e.facts)} facts, updated {updated})")


@main.command()
@click.argument("query")
@click.option("--type", "entity_type", default=None, help="Filter by entity type")
@click.option("--limit", default=5, help="Max results to return")
@click.option(
    "--as-of", "as_of", default=None,
    help="ISO date: show each entity as it was then (superseded facts in effect "
         "at that date are shown). Default hides superseded facts.",
)
@_domain_option
def search(query: str, entity_type: str | None, limit: int, as_of: str | None, domain: str):
    """Semantic search across all entities."""
    from kipp.search import search_entities, format_results

    client = get_client()
    embedder = _get_embedder()
    results = search_entities(
        client, query, embedder, entity_type=entity_type, limit=limit, as_of=as_of,
        domain=domain,
    )
    click.echo(format_results(results))


@main.command(name="eval")
@click.argument(
    "case_file", required=False, type=click.Path(dir_okay=False, exists=True, path_type=Path),
)
@click.option(
    "--k", default=10, show_default=True, type=click.IntRange(min=5),
    help="Results fetched per question (at least 5, so hit@5 is measurable)",
)
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
def eval_cmd(case_file: Path | None, k: int, as_json: bool):
    """Score search recall against known-answer questions. Read-only.

    CASE_FILE is JSON Lines (default ~/.config/kipp/eval.jsonl). See
    docs/operations.md#recall-evaluation for the format.
    """
    import json as json_mod
    from kipp.evaluate import default_case_path, format_report, load_cases, report_json, run_case

    path = case_file or default_case_path()
    if not path.exists():
        raise click.ClickException(f"No case file at {path}")
    try:
        cases = load_cases(path)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    if not cases:
        raise click.ClickException(f"{path} has no cases")

    client = get_client()
    embedder = _get_embedder()
    results = [
        run_case(client, embedder, c, k, embedder.count_tokens, embedder.window)
        for c in cases
    ]
    if as_json:
        click.echo(json_mod.dumps(report_json(results, k), indent=2))
    else:
        click.echo(format_report(results, k))




@main.command()
@click.argument("text")
@click.option("--source", default="conversation", help="Event source: conversation|task|cron")
@click.option("--agent", default="main", help="Agent name")
@_sensitive_option
@_domain_option
def event(text: str, source: str, agent: str, sensitive: bool | None, domain: str):
    """Log a raw observation. No entity extraction happens immediately."""
    client = get_client()
    ensure_collections(client)
    embedder = _get_embedder()

    now = datetime.utcnow()
    event_id = str(uuid.uuid4())
    vector = embedder.embed(text)
    expires = (now + timedelta(days=EVENT_TTL_DAYS)).isoformat()

    store_event(
        client, event_id=event_id, text=text, vector=vector,
        timestamp=now.isoformat(), source=source, agent=agent, expires=expires,
        domain=domain, sensitive=sensitive,
    )
    click.echo(f"Logged event: {event_id[:8]}...")


@main.group()
def capture():
    """Conversation turns captured by the kipp-capture hook."""


@capture.command("flush")
def capture_flush():
    """Embed spooled turns into their domains' events collections.

    Safe to run on a short cron: an empty spool exits without loading the
    model, and a turn already stored unchanged isn't written again.
    """
    from kipp.flush import flush_spool

    client = get_client()
    ensure_collections(client)
    try:
        r = flush_spool(client, _get_embedder)
    except (OSError, ValueError, TimeoutError) as exc:
        raise click.ClickException(f"capture flush failed: {exc}") from exc
    if r.written:
        by_domain = ", ".join(f"{d} {n}" for d, n in sorted(r.domains.items()))
        click.echo(f"Flushed {r.written} turns ({by_domain}).")
    else:
        click.echo("Nothing new to flush.")
    if r.requeued:
        click.echo(f"Requeued {r.requeued} turns whose earlier text is current again.")
    if r.superseded:
        click.echo(f"Retired {r.superseded} older unconsolidated versions of updated turns.")
    if r.unchanged:
        click.echo(f"Skipped {r.unchanged} turns already stored unchanged.")
    if r.malformed:
        click.echo(f"Skipped {r.malformed} malformed spool records.", err=True)


@main.command()
@click.option("--since", default=None, help="Process events from last N minutes (e.g. 55m)")
@click.option("--all", "process_all", is_flag=True, help="Process all unextracted events")
@click.option(
    "--domain", type=click.Choice(DOMAINS), default="shared",
    help="Domain to extract within: shared|dev|personal",
)
@click.option(
    "--batch", "batch_size", default=DEFAULT_BATCH_SIZE, show_default=True,
    help="Events per batch; each batch commits and reports progress before the next.",
)
@click.option(
    "--threshold", default=MATCH_THRESHOLD, show_default=True, type=float,
    help="Cosine gate for a sentence→fact match (with --match-untagged only).",
)
@click.option(
    "--match-untagged", is_flag=True,
    help="Also cosine-match events with no leading [type:id] tag. Off by "
         "default: it misattributes most facts (issue #33).",
)
def extract(
    since: str | None, process_all: bool, domain: str, batch_size: int,
    threshold: float, match_untagged: bool,
):
    """Process unextracted events into entity upserts.

    Events opening with a [type:id] tag attach to that entity when it exists.
    Events are processed in batches so a large backlog makes visible,
    kill-safe progress. Only events that enriched an existing entity are
    marked extracted; fully-unmatched events stay as new-entity candidates.
    """
    client = get_client()
    embedder = _get_embedder()

    since_dt = None
    if since and not process_all:
        minutes = int(since.rstrip("m"))
        since_dt = datetime.utcnow() - timedelta(minutes=minutes)

    def _progress(info: dict) -> None:
        click.echo(
            f"  batch {info['batch']}/{info['total_batches']}: "
            f"{info['events_in_batch']} events, "
            f"{info['matched_in_batch']} enriched "
            f"({info['cumulative_events']}/{info['total_events']} done)"
        )

    summary = run_extraction(
        client, embedder, domain=domain, since=since_dt,
        batch_size=batch_size, threshold=threshold, progress=_progress,
        match_untagged=match_untagged,
    )

    if summary["events_processed"] == 0:
        click.echo("No unextracted events found.")
        return

    click.echo(f"Processed {summary['events_processed']} events:")
    click.echo(f"  {summary['matched']} sentences matched to entities")
    click.echo(f"  {summary['unmatched']} unmatched sentences")
    for s in summary["unmatched_samples"]:
        click.echo(f"  UNMATCHED: \"{s}\"")
    for item in summary["set_aside_events"]:
        click.echo(f"  SET ASIDE ({item['reason']}): event {item['event']}; check its entities", err=True)


@main.command(name="dismiss")
@click.option(
    "--source", "src", required=True,
    help="Only dismiss unextracted events whose 'source' field equals this "
         "(e.g. claude_ai_import_conversation).",
)
@click.option("--domain", default="shared", help="Domain: shared|dev|personal")
@click.option(
    "--keep", "keep", multiple=True,
    help="Event ID to exclude from dismissal. Repeatable.",
)
@click.option(
    "--apply", "apply_changes", is_flag=True,
    help="Actually mark matched events extracted. Without this flag the command "
         "is a dry-run (prints count + sample, writes nothing).",
)
def dismiss(src: str, domain: str, keep: tuple[str, ...], apply_changes: bool):
    """Bulk-dismiss unextracted events by source, marking them extracted.

    Built for one-time cleanup of bulk imports (e.g. the Claude.ai conversation
    import) whose events are not memory-worthy: it marks them extracted=True
    with no entity created, so the extractor stops reconsidering them. Events
    are NOT deleted — their existing 30-day TTL still applies. Dry-run by
    default; pass --apply to commit.
    """
    client = get_client()
    coll = collection_name(domain, "events")
    if not client.collection_exists(coll):
        click.echo(f"No events collection for domain {domain!r}.")
        raise SystemExit(1)

    keep_set = set(keep)
    scroll_filter = Filter(
        must=[
            FieldCondition(key="extracted", match=MatchValue(value=False)),
            FieldCondition(key="source", match=MatchValue(value=src)),
        ]
    )

    matched_ids: list = []
    sample: list[tuple[str, str]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=coll, scroll_filter=scroll_filter,
            limit=256, offset=offset, with_payload=True,
        )
        for p in points:
            if str(p.id) in keep_set:
                continue
            matched_ids.append(p.id)
            if len(sample) < 5:
                text = (p.payload or {}).get("text", "")
                sample.append((str(p.id), text.replace("\n", " ")[:100]))
        if offset is None:
            break

    click.echo(
        f"Matched {len(matched_ids)} unextracted events "
        f"(source={src!r}, domain={domain!r}, {len(keep_set)} excluded)."
    )
    for eid, snippet in sample:
        click.echo(f"  {eid}  {snippet}")
    if len(matched_ids) > len(sample):
        click.echo(f"  ... and {len(matched_ids) - len(sample)} more")

    if not apply_changes:
        click.echo("DRY-RUN: nothing written. Pass --apply to mark these extracted.")
        return

    if not matched_ids:
        click.echo("Nothing to dismiss.")
        return

    batch = 500
    for i in range(0, len(matched_ids), batch):
        chunk = matched_ids[i : i + batch]
        client.set_payload(
            collection_name=coll, payload={"extracted": True}, points=chunk,
            wait=True,
        )
    click.echo(f"Dismissed {len(matched_ids)} events (extracted=True).")


def _resolve_domains(domain: str) -> list[str]:
    return list(DOMAINS) if domain == "all" else [domain]


# Maintenance commands default to `shared` (the pre-#32 behaviour) so existing
# callers keep their blast radius; `--domain all` opts in to every domain.
_maintenance_domain = click.option(
    "--domain", type=click.Choice([*DOMAINS, "all"]), default="shared",
    show_default=True, help="Domain to operate on, or 'all'.",
)


@main.command()
@click.option(
    "--domain", type=click.Choice([*DOMAINS, "all"]), default="all",
    show_default=True, help="Domain to check, or 'all'.",
)
@click.option(
    "--threshold", type=click.IntRange(min=1), default=SPLIT_THRESHOLD,
    show_default=True, help="Flag entities with more current facts than this.",
)
def oversized(domain: str, threshold: int):
    """List entities that should be split into topic entities. Read-only."""
    client = get_client()
    rows = [
        (current_fact_count(e), d, e.id)
        for d in _resolve_domains(domain)
        for e in scroll_entities(client, domain=d)
        if current_fact_count(e) > threshold
    ]
    if not rows:
        click.echo(f"No entities over {threshold} current facts.")
        return
    for n, d, eid in sorted(rows, key=lambda r: (-r[0], r[1], r[2])):
        click.echo(f"{n:>5}  {d:<9} {eid}")


def _clip(text: str, width: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


@main.command()
@click.option(
    "--domain", type=click.Choice([*DOMAINS, "all"]), default="all",
    show_default=True, help="Domain to check, or 'all'.",
)
@click.option(
    "--min-overlap", type=click.FloatRange(0, 1), default=0.5, show_default=True,
    help="Report a pair when this share of one entity's facts is nearest the other.",
)
@click.option(
    "--threshold", type=click.FloatRange(-1, 1), default=0.6, show_default=True,
    help="Cosine a fact's nearest neighbour must reach to count.",
)
@click.option(
    "--min-facts", type=click.IntRange(min=1), default=2, show_default=True,
    help="Matching facts needed before a share counts.",
)
@click.option("--limit", type=click.IntRange(min=1), default=20, show_default=True, help="Pairs to show per section.")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
def overlaps(domain: str, min_overlap: float, threshold: float, min_facts: int, limit: int, as_json: bool):
    """List entities that cover the same ground. Read-only.

    A fact counts towards entity B when its most similar fact elsewhere in
    the domain is on B. Pairs where most of one side's facts count towards
    the other are candidates to merge, or to fold one into the other as a
    topic entity. Parent/topic pairs are listed separately: parent facts
    nearest the topic may belong on it. Uses the stored fact vectors.
    """
    import json as json_mod

    from kipp.overlaps import find_overlaps, load_fact_index, stale_entities

    client = get_client()
    found = []
    for d in _resolve_domains(domain):
        index = load_fact_index(client, d)
        if index is None:
            click.echo(f"{d}: no fact index, run `kipp reindex --domain {d}`. Skipped.", err=True)
            continue
        entities = scroll_entities(client, domain=d)
        stale = stale_entities(index, entities)
        if stale:
            click.echo(
                f"{d}: {len(stale)} entities' fact points don't match their facts and were left out;"
                f" run `kipp reindex --domain {d}`.",
                err=True,
            )
            index = index.without(stale)
        found += find_overlaps(
            d, index, {e.id: e.parent for e in entities},
            threshold=threshold, min_overlap=min_overlap, min_facts=min_facts,
        )
    pairs = sorted((o for o in found if o.kind == "overlap"), key=lambda o: -o.score)[:limit]
    parents = sorted((o for o in found if o.kind == "parent"), key=lambda o: -o.a_votes)[:limit]

    if as_json:
        click.echo(json_mod.dumps(
            [o.to_dict() for o in pairs + parents], indent=2, ensure_ascii=False,
        ))
        return
    if not pairs and not parents:
        click.echo("No overlapping entities found.")
        return
    for title, group in (("Overlapping entities", pairs), ("Parent facts nearest a topic entity", parents)):
        if not group:
            continue
        click.echo(f"{title}:")
        for o in group:
            click.echo(
                f"\n  {o.domain:<9} {o.a} ({o.a_votes}/{o.a_facts}, {o.a_share:.0%})"
                f"  <->  {o.b} ({o.b_votes}/{o.b_facts}, {o.b_share:.0%})"
            )
            click.echo(f"  {'':<9} suggest: {o.suggestion}")
            for m in o.examples:
                click.echo(f"  {'':<9} {m.score:.2f}  {_clip(m.text)}")
                click.echo(f"  {'':<9}       ~ {_clip(m.other)}")
        click.echo()


@main.command(name="split-plan")
@click.argument("entity_id")
@click.option("--domain", type=click.Choice(DOMAINS), default="shared", show_default=True)
@click.option(
    "--groups", type=click.IntRange(min=1), default=None,
    help="Number of topic groups. Default: current facts / 12, between 2 and 12.",
)
@click.option(
    "-o", "--output", type=click.Path(dir_okay=False, path_type=Path), default=None,
    help="Write the plan here instead of stdout.",
)
def split_plan_cmd(entity_id: str, domain: str, groups: int | None, output: Path | None):
    """Group an entity's facts by topic into an editable split plan. Read-only.

    Edit the JSON: rename each group's target, move facts between groups or
    into "keep" (they stay on the source), delete groups. Then run
    `kipp split-apply`.
    """
    import json as json_mod

    from kipp.split import plan_split

    client = get_client()
    entity = get_entity(client, entity_id, domain=domain)
    if entity is None:
        raise click.ClickException(f"{entity_id} not found in domain {domain!r}")
    plan = plan_split(entity, _get_embedder(), domain=domain, now=datetime.utcnow(), groups=groups)
    text = json_mod.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        click.echo(text, nl=False)
    else:
        output.write_text(text)
    for g in plan["groups"]:
        click.echo(f"{len(g['facts']):>4}  {g['target']}  ({', '.join(g['keywords'])})", err=True)
    click.echo(f"{len(plan['keep']):>4}  keep on {entity.id}", err=True)


@main.command(name="split-apply")
@click.argument("plan_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--apply", "apply_changes", is_flag=True, help="Move the facts. Default is a dry run.")
def split_apply_cmd(plan_file: Path, apply_changes: bool):
    """Move facts into topic entities as a split plan says.

    Dry run by default. Targets are written before facts leave the source, so
    an interrupted run duplicates facts rather than losing them; re-run the
    same plan to finish. Take a backup before --apply.
    """
    import json as json_mod

    from kipp.split import apply_plan

    plan = json_mod.loads(plan_file.read_text())
    client = get_client()
    embedder = _get_embedder() if apply_changes else None
    try:
        results = apply_plan(client, embedder, plan, now=datetime.utcnow(), apply=apply_changes)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    verb = "moved" if apply_changes else "would move"
    for r in results:
        new = " (new)" if r.created else ""
        carried = f", {r.carried} superseded with them" if r.carried else ""
        click.echo(f"{r.target}{new}: {verb} {len(r.moved)}{carried}")
        if r.already:
            click.echo(f"  already moved: {len(r.already)}")
        for text in r.unmatched:
            click.echo(f"  not found: {text[:100]}")
        for text in r.left:
            click.echo(f"  left on the source (changed during the move; re-run): {text[:100]}")
    if apply_changes:
        remaining = results[-1].source_facts if results else None
        if remaining is not None:
            click.echo(f"{plan['source']} keeps {remaining} current facts.")
    else:
        click.echo("DRY-RUN: nothing written. Pass --apply to move facts.")


@main.command(name="label-plan")
@click.option(
    "--domain", type=click.Choice([*DOMAINS, "all"]), default="all",
    show_default=True, help="Domain to list, or 'all'.",
)
@click.option("--include-labelled", is_flag=True, help="List facts that already have a label too.")
@click.option(
    "-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True,
    help="New file to write the plan to, readable by you only.",
)
def label_plan_cmd(domain: str, include_labelled: bool, output: Path):
    """List facts and waiting events with no `sensitive` label, to be sorted. Read-only.

    In the file, set each entry's "sensitive" to true (hide it) or false (fine
    to share), or leave it null to skip it. Then run `kipp label-apply`.
    """
    import json as json_mod

    from kipp.backup import write_private
    from kipp.labels import plan_labels

    plan = plan_labels(get_client(), _resolve_domains(domain), include_labelled=include_labelled)
    text = json_mod.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    try:
        write_private(output, text.encode())
    except FileExistsError:
        raise click.ClickException(f"{output} already exists; choose a new file")
    click.echo(f"Wrote {len(plan['entries'])} entries to {output}")


@main.command(name="label-apply")
@click.argument("plan_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--apply", "apply_changes", is_flag=True, help="Write the labels. Default is a dry run.")
def label_apply_cmd(plan_file: Path, apply_changes: bool):
    """Label facts and events as a filled-in label plan says.

    Dry run by default. Restart every running `kipp mcp` older than this
    version first: it would drop the labels when it rewrites an entity.
    """
    import json as json_mod

    from kipp.labels import apply_labels

    client = get_client()
    embedder = _get_embedder() if apply_changes else None
    try:
        r = apply_labels(client, embedder, json_mod.loads(plan_file.read_text()), apply=apply_changes)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    except WriteError as exc:
        raise click.ClickException(f"{exc}: stopped part-way; run the same plan again to finish")
    verb = "marked" if apply_changes else "would mark"
    click.echo(f"{verb} {r.sensitive} sensitive, {r.cleared} fine to share; "
               f"{r.already} already so, {r.undecided} undecided")
    for entry, reason in r.refused:
        click.echo(f"  skipped {entry['domain']}/{entry.get('entity') or entry.get('event')}: "
                   f"{reason}: {_clip(entry['text'])}", err=True)
    if not apply_changes:
        click.echo("DRY-RUN: nothing written. Pass --apply to write the labels.")


@main.command(name="compact")
@click.option("--max-facts", default=20, help="Max facts per entity")
@_maintenance_domain
def compact_cmd(max_facts: int, domain: str):
    """Delete all but the top facts of every entity over the limit. Lossy.

    Not scheduled anywhere: split oversized entities instead (see
    ``kipp oversized``). Take a backup first.
    """
    client = get_client()
    embedder = _get_embedder()
    now = datetime.utcnow()

    for d in _resolve_domains(domain):
        compacted = compact_domain(client, embedder, d, now, max_facts=max_facts)
        click.echo(f"[{d}] Compacted {compacted} entities (max_facts={max_facts}).")


@main.command()
@_maintenance_domain
def expire(domain: str):
    """Garbage-collect expired events and entity facts."""
    client = get_client()
    embedder = _get_embedder()
    now = datetime.utcnow()

    for d in _resolve_domains(domain):
        expired_events = expire_events(client, d, now)
        updated_entities = expire_facts(client, embedder, d, now)
        click.echo(
            f"[{d}] Expired {expired_events} events, updated {updated_entities} entities."
        )


@main.command()
@_maintenance_domain
def reindex(domain: str):
    """Rebuild every entity's search vector from its current facts.

    Run after upgrading to a version that changes how vectors are built.
    Facts are not modified.
    """
    client = get_client()
    embedder = _get_embedder()
    now = datetime.utcnow()

    for d in _resolve_domains(domain):
        n = reindex_domain(client, embedder, d, now)
        click.echo(f"[{d}] Re-embedded {n} entities.")


@main.command(name="export")
@click.option("--format", "fmt", type=click.Choice(["json", "md"]), default="json", help="Output format")
@_maintenance_domain
def export_cmd(fmt: str, domain: str):
    """Export entities and decisions for backup or inspection.

    JSON records carry their domain, so `kipp import` restores each one to the
    domain it came from.
    """
    import sys
    from kipp.export import export_json, export_markdown

    client = get_client()
    by_domain = {d: scroll_entities(client, domain=d) for d in _resolve_domains(domain)}

    if fmt == "json":
        export_json(by_domain, sys.stdout)
    else:
        export_markdown(by_domain, sys.stdout)


@main.command(name="import")
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--domain", type=click.Choice([*DOMAINS, "all"]), default="all", show_default=True,
    help="Import only records from this domain, or 'all'.",
)
def import_cmd(file: str, domain: str):
    """Import entities from a JSON export. Runs merge logic (won't duplicate).

    Each record goes back to the domain it was exported from; records without
    one (exports from before --domain existed) go to shared.
    """
    import json as json_mod
    from kipp.export import import_json, reject_future_dated_facts

    client = get_client()
    ensure_collections(client)
    embedder = _get_embedder()
    now = datetime.utcnow()

    with open(file) as f:
        data = json_mod.load(f)

    # Validate the whole backup before writing anything, so a bad domain or fact
    # aborts the import atomically rather than half-applying it (issues #24, #65).
    try:
        records = import_json(data)
        reject_future_dated_facts([e for _, e in records], now.date().isoformat())
    except ValueError as exc:
        raise click.ClickException(str(exc))

    wanted = set(_resolve_domains(domain))
    selected = [(d, e) for d, e in records if d in wanted]
    for n, (d, entity) in enumerate(selected, start=1):
        def change(existing: Entity, entity: Entity = entity) -> Entity:
            if existing.parent is None:
                existing.parent = entity.parent
            # Copies: merge mutates incoming facts, and a retry merges them again.
            return merge(existing, [replace(f) for f in entity.facts], embedder, now=now)

        try:
            with domain_lock(d):  # a record can mark a fact already stored
                written = update_entity(
                    client, embedder, entity.id, change, domain=d,
                    create=lambda entity=entity: Entity(id=entity.id, type=entity.type),
                )
        except WriteError as exc:
            this = (f"{entity.id} may have been imported: check it" if isinstance(exc, WriteUnconfirmed)
                    else f"{entity.id} was not imported")
            raise click.ClickException(
                f"{exc}\nImport stopped at record {n} of {len(selected)}. Records before it are "
                f"imported; {this}. Re-importing a record counts its facts' hits again, so "
                "import only the rest."
            )
        if written is None:
            click.echo(f"Skipped {d}/{entity.id}: deleted while importing it.", err=True)

    counts = Counter(d for d, _ in selected)
    summary = ", ".join(f"{d}: {counts[d]}" for d in DOMAINS if counts[d])
    click.echo(f"Imported {len(selected)} entities" + (f" ({summary})." if summary else "."))
    skipped = len(records) - len(selected)
    if skipped:
        click.echo(f"Skipped {skipped} from other domains.")


@main.command()
@click.option(
    "--domain", type=click.Choice([*DOMAINS, "all"]), default="all",
    show_default=True, help="Domain to repair, or 'all'.",
)
@click.option("--apply", "apply_changes", is_flag=True, help="Write the moves. Default is a dry run.")
def repair(domain: str, apply_changes: bool):
    """Move extracted facts whose [type:id] tag names a different entity.

    Dry run by default: prints the planned moves, tags whose entity doesn't
    exist (left in place), and per-entity counts of untagged extracted facts
    (no ground truth, so not moved). Take a backup before --apply.
    """
    from kipp.repair import apply_repair, plan_repair

    client = get_client()
    embedder = _get_embedder() if apply_changes else None
    now = datetime.utcnow()

    for d in DOMAINS if domain == "all" else [domain]:
        # From the read to the write: it copies facts as they were read.
        with domain_lock(d) if apply_changes else nullcontext():
            entities = scroll_entities(client, domain=d)
            plan = plan_repair(entities)
            moves_by_pair = Counter((m.source_id, m.target_id) for m in plan.moves)
            click.echo(
                f"[{d}] {len(plan.moves)} facts to move, "
                f"{sum(plan.missing_targets.values())} with a missing target, "
                f"{sum(plan.untagged_extracted.values())} untagged extracted."
            )
            for (src, dst), n in moves_by_pair.most_common():
                click.echo(f"  move {n:>4}  {src} -> {dst}")
            for tag, n in plan.missing_targets.most_common():
                click.echo(f"  missing {n:>4}  {tag}")
            for eid, n in plan.untagged_extracted.most_common(10):
                click.echo(f"  untagged {n:>4}  {eid}")
            if apply_changes and plan.moves:
                try:
                    rewritten = apply_repair(client, embedder, d, entities, plan, now)
                except WriteUnconfirmed as exc:
                    raise click.ClickException(
                        f"{exc}: stopped; a fact may be on both entities. Check it before "
                        "re-running repair"
                    )
                except WriteError as exc:
                    raise click.ClickException(
                        f"{exc}: stopped before losing anything (a fact may be on both "
                        "entities); re-run repair to finish"
                    )
                click.echo(f"  applied: {rewritten} entities rewritten")

    if not apply_changes:
        click.echo("DRY-RUN: nothing written. Pass --apply to move facts.")


@main.command()
@click.option("--http", "use_http", is_flag=True,
              help="Serve over streamable HTTP instead of stdio. Needs KIPP_MCP_TOKEN.")
@click.option("--host", default=None, help="Address to bind with --http [default: 127.0.0.1].")
@click.option("--port", type=click.IntRange(1, 65535), default=None,
              help="Port to bind with --http [default: 8765].")
@click.option("--allowed-host", "allowed_hosts", multiple=True,
              help="A name clients use to reach the server (hostname or reverse proxy). Repeatable.")
@click.option("--no-auth", is_flag=True,
              help="Accept requests without a token. Loopback addresses only.")
@click.option("--hide-sensitive", is_flag=True,
              help="Leave out facts and events marked sensitive.")
@click.option("--only-cleared", is_flag=True,
              help="Show only facts and events marked as fine to share (--not-sensitive).")
def mcp(use_http, host, port, allowed_hosts, no_auth, hide_sensitive, only_cleared):
    """Run the MCP server: stdio by default (Endurance, Claude Code), or --http.

    --hide-sensitive and --only-cleared apply to every tool and can't be changed
    by a client. They limit this server only: a process that can run kipp or
    reach Qdrant still reads everything.
    """
    if hide_sensitive and only_cleared:
        raise click.UsageError("use --hide-sensitive or --only-cleared, not both")
    access = (Access.HIDE_SENSITIVE if hide_sensitive
              else Access.ONLY_CLEARED if only_cleared else Access.ALL)
    if not use_http:
        if host is not None or port is not None or allowed_hosts or no_auth:
            raise click.UsageError("--host, --port, --allowed-host and --no-auth need --http")
        from kipp.mcp_server import run

        run(access)
        return

    from kipp import mcp_http

    host = mcp_http.bind_address(host or mcp_http.DEFAULT_HOST)
    port = port or mcp_http.DEFAULT_PORT
    try:
        token = mcp_http.resolve_token(os.environ.get(mcp_http.TOKEN_ENV), host=host, no_auth=no_auth)
        app = mcp_http.build_app(token, host=host, port=port, allowed_hosts=list(allowed_hosts),
                                 access=access)
    except mcp_http.ConfigError as e:
        raise click.UsageError(str(e)) from e
    if no_auth:
        click.echo("WARNING: --no-auth: any local process can read and write memory.", err=True)
    elif not mcp_http.is_loopback(host):
        click.echo(
            f"WARNING: listening on {host} over plain HTTP; put TLS in front "
            f"(a reverse proxy) before the token crosses a network you don't trust.",
            err=True,
        )
    shown = f"[{host}]" if ":" in host else host
    click.echo(f"KIPP MCP over HTTP at http://{shown}:{port}{mcp_http.PATH}", err=True)
    mcp_http.serve(app, host=host, port=port)


BACKUP_TIMEOUT = 600  # seconds, for snapshot create + download


_backup_dest = click.option(
    "--dest", type=click.Path(file_okay=False, path_type=Path),
    default=Path.home() / "backups" / "qdrant", show_default=True,
    help="Directory holding one subdirectory per backup",
)


def _snapshot_http(client) -> httpx.Client:
    """An HTTP client for snapshot transfers, on the server ``client`` resolved."""
    _, api_key = qdrant_connection()
    headers = {"api-key": api_key} if api_key else {}
    # client.http.client.host is the endpoint qdrant-client resolved (default
    # port filled in), so transfers hit the same server.
    return httpx.Client(base_url=client.http.client.host, headers=headers, timeout=BACKUP_TIMEOUT)


@main.command(name="backup")
@_backup_dest
@click.option("--keep", default=DEFAULT_KEEP, show_default=True, help="Complete backups to retain")
def backup_cmd(dest: Path, keep: int):
    """Snapshot every Qdrant collection to DEST/<stamp>/ (verified, pruned)."""
    # Snapshot creation of a large collection can outlast the 5s default.
    client = get_client(timeout=BACKUP_TIMEOUT)
    with _snapshot_http(client) as http:
        result = backup_all(client, http, dest, datetime.now(timezone.utc), keep=keep)
    for name, entry in result.collections.items():
        click.echo(f"  {name:20s} {entry['points']:6d} points  {entry['bytes'] / 1e6:7.1f} MB")
    click.echo(f"Backed up {len(result.collections)} collections to {result.path}"
               f" ({len(result.pruned)} old backups pruned).")


@main.command(name="restore")
@click.argument("stamp")
@_backup_dest
@click.option("--collection", "collections", multiple=True,
              help="Restore only this collection (repeatable). Default: all in the backup")
@click.option("--apply", is_flag=True,
              help="Replace the collections. Without it, only checks the backup and shows the plan")
@click.option("--no-safety-backup", is_flag=True,
              help="Skip the safety backup: for rolling back from one a failed restore just took")
def restore_cmd(stamp: str, dest: Path, collections: tuple[str, ...], apply: bool,
                no_safety_backup: bool):
    """Restore collections from the backup DEST/STAMP/ (dry run unless --apply).

    Checks every snapshot file against the backup's manifest first. With
    --apply, takes a fresh backup of everything (to roll back to), replaces
    each collection, and checks its point count against the manifest. Stop
    every KIPP writer (MCP servers, timers) first.
    """
    try:
        backup = load_backup(dest, stamp)
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    names = list(dict.fromkeys(collections)) or sorted(backup.collections)
    unknown = [n for n in names if n not in backup.collections]
    if unknown:
        raise click.ClickException(
            f"not in backup {stamp}: {', '.join(unknown)} (it has: {', '.join(sorted(backup.collections))})"
        )
    bad = unsafe_names(names)
    if bad:
        raise click.ClickException(
            f"restore won't act on {', '.join(map(repr, bad))}: only letters, digits, _ and - are "
            f"safe in a collection name. Pick the others with --collection."
        )
    try:
        verify_files(backup, names)
    except RuntimeError as exc:
        raise click.ClickException(f"backup {stamp} failed verification, nothing changed: {exc}") from exc

    client = get_client(timeout=BACKUP_TIMEOUT)
    aliases = sorted({a.alias_name for a in client.get_aliases().aliases} & set(names))
    if aliases:
        raise click.ClickException(
            f"{', '.join(aliases)} are aliases on this server, not collections; "
            f"restore won't write through an alias"
        )
    click.echo(f"Backup {stamp} ({backup.created or 'no date'}), files verified:")
    missing = [n for n in names if not client.collection_exists(n)]
    for name in names:
        click.echo(f"  {name:20s} {backup.collections[name]['points']:6d} points in backup, "
                   f"{_live_count_text(client, name, missing)}")
    for note in _index_notes(names):
        click.echo(f"Note: {note}")
    if not apply:
        click.echo("Dry run: nothing changed. Re-run with --apply to replace these collections.")
        return

    with _snapshot_http(client) as http:
        if no_safety_backup:
            click.echo("No safety backup (--no-safety-backup).")
            rollback = f"restore again from {stamp} or another backup."  # no safety backup to name
        else:
            safety = backup_all(client, http, dest, datetime.now(timezone.utc), keep=None)
            click.echo(f"Safety backup of every collection: {safety.path}")
            rollback = _rollback_hint(safety.path.name, dest, names, missing)
        try:
            counts = restore_all(client, http, backup, names)
        except RestoreError as exc:
            raise click.ClickException(f"{exc}\nTo roll back: {rollback}") from exc
    off = [n for n in names if counts[n] != backup.collections[n]["points"]]
    for name in names:
        click.echo(f"  {name:20s} restored, {counts[name]} points")
    if off:
        raise click.ClickException(
            f"point counts differ from the backup for {', '.join(off)}: something wrote "
            f"during the restore. Stop KIPP writers and restore again, or roll back.\n"
            f"To roll back: {rollback}"
        )
    click.echo(f"Restored {len(names)} collection(s) from {stamp}.")


def _live_count_text(client, name: str, missing: list[str]) -> str:
    if name in missing:
        return "missing"
    try:
        return f"{client.count(name, exact=True).count} now"
    except Exception as exc:  # a damaged collection mustn't block restoring it
        click.echo(f"Warning: could not count {name}: {exc}", err=True)
        return "unreadable now"


def _rollback_hint(safety: str, dest: Path, names: list[str], missing: list[str]) -> str:
    """How to put back what a restore replaced, from its safety backup.

    Each command sits on a line of its own, so it copies without punctuation.
    """
    existed = [n for n in names if n not in missing]
    lines = []
    if existed:
        args = ["kipp", "restore", safety, "--dest", str(dest)]
        for name in existed:
            args += ["--collection", name]
        # No second safety backup: every state is already in one of the two backups.
        lines += ["run", "    " + shlex.join([*args, "--apply", "--no-safety-backup"])]
    if missing:
        lines.append(f"{'then ' if existed else ''}delete these, which didn't exist before the "
                     f"restore: {', '.join(missing)}")
    return "\n".join(lines)


def _index_notes(names: list[str]) -> list[str]:
    """Part of a domain's entities/decisions/facts restored leaves its fact index out of step."""
    notes = []
    for domain in DOMAINS:
        group = [collection_name(domain, k) for k in COLLECTION_KINDS if k != "events"]
        touched = [n for n in group if n in names]
        if touched and len(touched) < len(group):
            left = [n for n in group if n not in touched]
            notes.append(f"restoring {', '.join(touched)} without {', '.join(left)} leaves "
                         f"{domain}'s fact index out of step; run `kipp reindex --domain {domain}` "
                         f"afterwards.")
    return notes


if __name__ == "__main__":
    main()
