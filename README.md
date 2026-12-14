# Castor

Castor is a hardened, agent-first coding harness exposed over MCP. It pairs any cloud MCP client — Claude Code, Codex, Cursor, Antigravity, or any stdio MCP host — with a fast local peer engineer running on Ollama, Magnitude, vLLM, llama.cpp, LM Studio, Strata, or any OpenAI-compatible server.

## Why Castor

Local inference engines and unsandboxed JS agent harnesses each leave a gap. Castor fills both:

**1. Kernel-grade OS sandboxing.** Every tool call runs inside a 5-layer path-containment policy, with Linux Landlock (ABI v7, requested) + seccomp-bpf confinement, a zero-elevation Windows restricted token (`CreateRestrictedToken` with a per-workspace capability SID) plus hardened Job Object, macOS Seatbelt (`sandbox-exec`) profiles, a fail-closed lexical shell scanner, and in-memory AST syntax validation that rolls back before any write hits disk. Writes are confined to the workspace tree; confinement boundaries and their honest limits are documented in [SECURITY.md](SECURITY.md).

**2. Cycle-aware and stream-level loop detection.** A sliding-window action-hash detector catches periodic and rotating tool-call cycles, while a stream-level circuit breaker halts runaway repetition inside a single model output — before it burns tokens or hangs the session.

**3. A fast, native Rust toolbelt.** Search runs on ripgrep's `ignore` + `grep-searcher` with zero git subprocesses. Edits are atomic multi-edit operations with smart-quote normalization. `ast_search` / `ast_replace` do structural code queries across files. Sessions stay persistent and KV-cache-warm, and the model sees its own remaining context budget on every turn.

**4. First-class observability.** `castor trace` opens an interactive web trace viewer over every execution; `castor stats` renders an operational and cost-savings telemetry card — both backed by an append-only JSONL ledger written locally. No beacons, no phone-home.

## Quickstart (5 minutes)

**1. Install and register** with every detected MCP client:

```bash
npx -y mcp-castor install --client all
# or build from source (Rust 2024):
cargo build --release
```

**2. Point Castor at your engine** — any OpenAI-compatible endpoint works identically:

```bash
export CASTOR_BASE_URL="http://127.0.0.1:11434/v1"   # Ollama / Magnitude / vLLM / llama.cpp / LM Studio / Strata
export CASTOR_MODEL="your-served-model-id"
```

Or use `~/.castor/config.json`:

```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "model": "your-served-model-id"
}
```

**3. Check in:**

```bash
castor stats        # telemetry card from the local JSONL ledger
castor trace        # interactive trace viewer on :18030
```

Then ask your agent: *"Refactor the auth middleware to use JWT and verify with `cargo test` via Castor."*

## The three MCP tools

Castor exposes exactly three tools over stdio:

| Tool | Purpose |
|---|---|
| `castor_coworker` | Dispatch one bounded, single-concern slice to the local peer engineer — the raw file/grep/edit/test loop runs locally at $0 in API tokens |
| `castor_task` | Queue a background task with cancellation and long-poll status |
| `castor_server` | Manage the local serving engine lifecycle (`status` / `start` / `stop`) |

## CLI

```bash
castor mcp                            # stdio MCP server (default)
castor install --client all          # register with detected clients
castor server <status|start|stop>    # engine lifecycle
castor stats [--since 7d] [--json]   # telemetry & cost card
castor trace                         # web trace viewer (:18030)
castor wait <task-id>                # long-poll task completion
castor config                        # print effective config (env > file > defaults)
castor contracts --check             # CI gate: fail on contract drift
```

## Configuration

Precedence is env > `~/.castor/config.json` > defaults. The config file is strict: unknown keys fail fast. `launch_command` / `stop_command` are optional managed lifecycle hooks — with neither set, Castor connects to an already-running engine at `base_url`. The canonical operating contracts live in the registry rendered by `castor contracts` (`src/contracts/`).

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

The per-OS confinement mechanisms and their exact boundaries are documented in [SECURITY.md](SECURITY.md#os-sandbox).

## Documentation

- [SECURITY.md](SECURITY.md) — containment model and vulnerability reporting
- [CONTRIBUTING.md](CONTRIBUTING.md) — development workflow and PR requirements
- [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md) — commercial licensing terms

## License

Source is licensed under [AGPL-3.0](LICENSE); commercial licensing without copyleft obligations is described in [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md).