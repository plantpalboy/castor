# Castor

Castor is a local-first coding harness for MCP clients. A cloud model (Claude Code, Codex, Cursor, Antigravity, or any stdio MCP host) plans the work, reviews the results, and makes the architecture decisions. Castor executes the work locally through a sandboxed coworker running on your own OpenAI-compatible serving engine: Seppia, llama.cpp, llamAmpere, vLLM, SGLang, LM Studio, Ollama, or Strata.

The split keeps the expensive part of the job where it belongs. Cloud tokens go to reasoning; file reads, edits, test runs, and command output stay on your machine.

## The three MCP tools

Castor exposes exactly three tools over stdio:

| Tool | Role |
|---|---|
| `castor_coworker` | Dispatch a bounded slice of work to the local coworker: read, write, edit, search, run commands, run tests. |
| `castor_task` | Control background tasks: `wait`, `status`, `list`, `stats`, `cancel`, `cancel_all`, `kill`. |
| `castor_server` | Manage the local serving engine lifecycle: `status`, `start`, `stop`. |

## The local coworker

The coworker is a lean ten-tool agent that runs under OS-native confinement:

| Tool | Purpose |
|---|---|
| `bash` | Run shell commands in the sandbox. Timeouts and explicit background spawns become jobs the `job` tool manages. |
| `read_file` | Read a file, with line-range windows and byte-budgeted truncation. |
| `write_file` | Create or overwrite a file. Output passes the AST syntax gate before it lands. |
| `edit_file` | Apply exact-match edits with in-memory syntax validation and rollback. |
| `search_code` | Literal pattern search across the workspace, deterministic sorted output. |
| `list_dir` | List directory entries, categorized and sorted. |
| `job` | List, read, wait on, and kill the session's background jobs. |
| `web` | Fetch a URL as clean Markdown, or search the web. |
| `execute` | Run Python in a sandboxed Code-Mode REPL that can compose the other tools. |
| `finish` | Return the grounded completion report for the slice. |

### Completion receipts

Every completed task returns a deterministic receipt: the workspace git diff, the command ledger, and diagnostics from the run. `castor_task(action="wait")` blocks until the task finishes and hands you the receipt; `status`, `list`, and `stats` give you the live picture while it runs.

### Sessions

Sessions are persistent and KV-warm. The coworker reuses one named session across the slices of a single task so the engine's prefix cache stays hot, and rotates to a fresh session when moving between repositories or phases. The default reasoning effort is `high`.

## Benchmark: SWE-rebench `2026_03`

A 10-task stratified subset of [`nebius/SWE-rebench-leaderboard`](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard), seed 42.

| Setup | Solved | Detail |
|---|---|---|
| `castor-delegation` | **9/10** | Matches `opencode-cloud` (9/10) with 87.4% fewer cloud prompt tokens (1.36M vs 10.76M) and 57.5% fewer cloud output tokens (25.8K vs 60.7K). 96.7% of total prompt volume ran locally: 39.97M local tokens at a 98.1% prefix-cache hit rate. |
| `opencode-cloud` | 9/10 | Cloud-only baseline. |
| `castor-local` | **7/10** | Beats `opencode-local` (6/10) on the same local model with 44.2% fewer local prompt tokens (45.47M vs 81.49M). |
| `opencode-local` | 6/10 | Local-only baseline. |

## Install

```bash
# npm
npx -y mcp-castor install --client all

# Cargo
cargo install --git https://github.com/usecastor/castor
castor install --client all
```

Prebuilt binaries for Windows, Linux, and macOS are on the [GitHub Releases](https://github.com/usecastor/castor/releases) page.

## Quickstart

**1. Point Castor at an engine.** Any OpenAI-compatible endpoint works:

```bash
export CASTOR_BASE_URL="http://127.0.0.1:11434/v1"   # Ollama / vLLM / llama.cpp / LM Studio / ...
export CASTOR_MODEL="your-served-model-id"
```

Or use `~/.castor/config.json`:

```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "model": "your-served-model-id"
}
```

**2. Register with your client** (skip if `install --client all` already did it):

```json
{
  "mcpServers": {
    "castor": {
      "command": "npx",
      "args": ["-y", "mcp-castor"]
    }
  }
}
```

Or point `command` at the `castor` binary directly; the default subcommand is `mcp`.

**3. Check in:**

```bash
castor stats        # telemetry card from the local JSONL ledger
castor trace        # interactive trace viewer on :18030
```

Then ask your agent: *"Refactor the auth middleware to use JWT and verify with `cargo test` via Castor."*

## CLI

```bash
castor mcp                            # stdio MCP server (default)
castor run "<task>"                  # one headless agent task, prints the result
castor status                        # status / long-poll HTTP server
castor wait <task-id>                # long-poll a background task to completion
castor trace                         # web trace viewer (:18030)
castor server <status|start|stop>    # engine lifecycle
castor config                        # print effective config (env > file > defaults)
castor install --client all          # register with detected MCP clients
castor contracts --check             # CI gate: fail on contract drift
castor gc                            # archive idle session ledgers as zstd blobs
castor stats [--since 7d] [--json]   # telemetry & cost card
```

## Configuration

Precedence is env > `~/.castor/config.json` > defaults. The config file is strict: unknown keys fail fast. `launch_command` / `stop_command` are optional managed lifecycle hooks; with neither set, Castor connects to an already-running engine at `base_url`. The canonical operating contracts live in the registry rendered by `castor contracts` (`src/contracts/`).

### Sandbox configuration

The child-process sandbox is configured through `sandbox_level` plus granular overrides (each in `~/.castor/config.json` and as a `CASTOR_SANDBOX_*` env var):

| Knob | Env var | Meaning |
|---|---|---|
| `sandbox_level` | `CASTOR_SANDBOX_LEVEL` | `strict`, `standard` (default), or `permissive` |
| `sandbox_allow_network` | `CASTOR_SANDBOX_ALLOW_NETWORK` | Explicit child network override; `null` follows the level (`strict` denies, `standard`/`permissive` allow) |
| `sandbox_allow_ssh` | `CASTOR_SANDBOX_ALLOW_SSH` | Explicit SSH-credential override; `null` follows the level (`permissive` only) |
| `sandbox_extra_read_paths` | `CASTOR_SANDBOX_EXTRA_READ_PATHS` | Comma-separated extra read-only roots beyond the workspace |
| `sandbox_extra_write_paths` | `CASTOR_SANDBOX_EXTRA_WRITE_PATHS` | Comma-separated extra writable roots beyond the workspace |
| `sandbox_env_passthrough` | `CASTOR_SANDBOX_ENV_PASSTHROUGH` | Comma-separated env vars kept for children despite scrubbing |
| `sandbox_fail_closed` | `CASTOR_SANDBOX_FAIL_CLOSED` | Refuse the spawn when confinement cannot be enforced, instead of degrading |

An SSH workflow (children can read `~/.ssh`), for example:

```json
{ "sandbox_allow_ssh": true }
```

or, to relax every level default at once: `{ "sandbox_level": "permissive" }`.

The per-OS confinement mechanisms (Linux Landlock + seccomp, Windows restricted token + Job Object, macOS Seatbelt) and their exact boundaries are documented in [SECURITY.md](SECURITY.md).

## Documentation

- [SECURITY.md](SECURITY.md) — containment model and vulnerability reporting
- [CONTRIBUTING.md](CONTRIBUTING.md) — development workflow and PR requirements
- [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md) — commercial licensing terms

## License

Source is licensed under [AGPL-3.0](LICENSE); commercial licensing without copyleft obligations is described in [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md).