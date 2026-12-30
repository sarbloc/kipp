# Connecting an MCP client

`kipp mcp` is a stdio MCP server. Any client that can launch a local command
and talk MCP over stdin/stdout can use it. For a client that can't (an agent
on another machine, a cloud agent), `kipp mcp --http` serves the same tools
over HTTP: see [Over HTTP](#over-http). Finish the
[quick start](../README.md#quick-start) first, so Qdrant is running and
`kipp search` works from your shell.

**The server name is up to you.** It sets the tool prefix your client shows.
These examples use `kipp`, so Claude Code sees `mcp__kipp__memory_search`. If
you name it something else, use that name wherever a prompt or a permission
rule refers to the tools.

**Use an absolute path for GUI apps.** pipx puts `kipp` in `~/.local/bin`,
which desktop apps often don't have on their `PATH`. Find the full path with:

```bash
command -v kipp        # e.g. /home/you/.local/bin/kipp
```

**Environment.** With the default local Qdrant, `kipp mcp` needs no
environment. If your Qdrant is elsewhere, pass `QDRANT_URL` in the client's
`env` block, or set the URL once in `~/.config/kipp/config.json` (see
[operations.md](operations.md#configuration)). An API key is only ever read
from the environment, so if Qdrant needs one, every client's `env` block must
include `QDRANT_API_KEY`.

**First call is slower.** The server starts in about a second. The first tool
call loads the embedding model, about 5 seconds when it's cached, longer if it
still has to download. Later calls take milliseconds. Running the quick start's
smoke test downloads the model in advance.

## Claude Code

```bash
claude mcp add --scope user kipp -- kipp mcp
claude mcp list          # kipp should show as connected
```

`--scope user` makes it available in every project. Use `--scope project` to
write a `.mcp.json` you can commit for a team instead. Each person then
approves the server the first time they run `claude` in that project; until
then `claude mcp list` shows it as pending approval.

Pass environment with `-e`, **after** the server name. `-e` takes several
values, so a name placed after it is read as another variable and the command
fails:

```bash
claude mcp add --scope user kipp -e QDRANT_URL=http://qdrant.lan:6333 -- kipp mcp
```

Claude Code asks before each tool call until you allow the tools. To allow
them all, add `"mcp__kipp"` to `permissions.allow` in
`~/.claude/settings.json`.

## Claude Desktop

Open **Settings → Developer → Edit Config**. That opens or creates
`claude_desktop_config.json`:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`
- Linux: `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "kipp": {
      "command": "/home/you/.local/bin/kipp",
      "args": ["mcp"]
    }
  }
}
```

Use the absolute path from `command -v kipp`. Add an `"env": { ... }` object
next to `args` if you need `QDRANT_URL` or `QDRANT_API_KEY`. Quit Claude
Desktop completely and restart it. If the server doesn't show up, check
`mcp-server-kipp.log` in Claude's log folder (`~/Library/Logs/Claude` on macOS,
`%APPDATA%\Claude\logs` on Windows, `~/.config/Claude/logs` on Linux).

## Cursor

Global: `~/.cursor/mcp.json`. Per project: `.cursor/mcp.json` in the project.

```json
{
  "mcpServers": {
    "kipp": {
      "type": "stdio",
      "command": "/home/you/.local/bin/kipp",
      "args": ["mcp"]
    }
  }
}
```

Cursor also takes `env` and `envFile`, and expands `${userHome}`, so
`"command": "${userHome}/.local/bin/kipp"` works on any machine. Restart Cursor
after editing. Server logs are in the Output panel under **MCP Logs**.

## Codex CLI

```bash
codex mcp add kipp -- kipp mcp
codex mcp list
```

That writes this to `~/.codex/config.toml`, which you can also edit by hand:

```toml
[mcp_servers.kipp]
command = "kipp"
args = ["mcp"]
```

Use `codex mcp add --env QDRANT_URL=... kipp -- kipp mcp` for environment.

## Anything else

Any stdio MCP client can launch it:

- **command:** `kipp` (absolute path recommended)
- **args:** `["mcp"]`
- **env:** optional `QDRANT_URL`, `QDRANT_API_KEY`, `KIPP_CONFIG`

## Over HTTP

`kipp mcp --http` serves the same tools over streamable HTTP, at
`http://127.0.0.1:8765/mcp` by default. Use it when the client can't launch
`kipp` itself: an agent on another machine, a cloud agent, or several clients
sharing one server (the embedding model then loads once, not per client).

**Every request needs a bearer token.** Generate one and start the server:

```bash
export KIPP_MCP_TOKEN=$(openssl rand -hex 32)   # at least 32 characters
kipp mcp --http                                 # or --port 9000
```

The server refuses to start without `KIPP_MCP_TOKEN`. Requests without the
token, or with the wrong one, get `401`. Treat the token like a password: it
reads and writes all of memory. Only on a loopback address may you skip it
with `--no-auth`.

**It only listens on 127.0.0.1 unless you say otherwise.** To reach it from
another machine, either bind to an address it can reach and name the hosts
clients will use:

```bash
kipp mcp --http --host 0.0.0.0 --allowed-host kipp.lan
```

or, better, keep it on loopback and put a reverse proxy with TLS in front,
passing the proxy's public name:

```bash
kipp mcp --http --allowed-host kipp.example.com
```

The server checks the `Host` header of every request (DNS rebinding
protection), so a name not listed with `--allowed-host` gets `421`. Plain
HTTP sends the token in the clear: use TLS for anything beyond a network you
trust.

**Connecting.** Claude Code:

```bash
claude mcp add --scope user --transport http kipp http://127.0.0.1:8765/mcp \
  --header "Authorization: Bearer $KIPP_MCP_TOKEN"
```

Codex CLI reads the token from an environment variable, so it isn't written
to its config:

```bash
codex mcp add kipp --url http://127.0.0.1:8765/mcp --bearer-token-env-var KIPP_MCP_TOKEN
```

Any other client: URL `http://<host>:<port>/mcp`, header
`Authorization: Bearer <token>`.

**Not yet: claude.ai and ChatGPT connectors.** They need OAuth, which isn't
supported yet ([#94](https://github.com/sarbloc/kipp/issues/94)).

**Running it as a service.** Keep the token out of the unit file and the
command line: put `KIPP_MCP_TOKEN=...` in a file only you can read and load
it with `EnvironmentFile=`. The server holds no sessions, so a restart doesn't
strand clients.

## Hiding sensitive facts

Add `--hide-sensitive` to leave out everything marked sensitive, or
`--only-cleared` to show only what was marked fine to share. Both work with
stdio and `--http`:

```bash
claude mcp add --scope user kipp -- kipp mcp --hide-sensitive
```

In a JSON config, that's `"args": ["mcp", "--hide-sensitive"]`. An `--http`
server applies one setting to all its clients; run two servers, with different
ports and tokens, if they need different ones.

A restricted server can still write. It can mark a fact sensitive but can't
clear one, and it can't change, replace or move a fact it can't see. Its search
matches single facts only, without the whole-entity and keyword matches, because
those are built from hidden facts too; run `kipp reindex` once if the store was
created before facts were indexed. Storing
something close to a hidden fact adds a second fact, because merging them
would confirm a guess. See
[what this does and doesn't protect](../README.md#sensitive-facts).

## Checking it works

Ask your agent to "store a fact that my favourite editor is Helix, then search
memory for my editor". You should see a `memory_store` call followed by a
`memory_search` that returns `preference:editor` (or whichever id the agent
picked). From a shell, `kipp list` shows the same entity: the CLI and the MCP
server both default to the `shared` domain. If the agent passed a `domain`,
add the same `--domain` to `kipp list`, `get`, `search`, `store`, `delete` or
`event`.

Next: [teach your agent when to use these tools](agent-guide.md).
