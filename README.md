<p align="center">
  <a href="https://usecastor.dev">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/usecastor/castor/main/assets/banner-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/usecastor/castor/main/assets/banner-light.png">
      <img src="https://raw.githubusercontent.com/usecastor/castor/main/assets/banner-light.png" alt="Castor — Private AI without the cloud tax" width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://github.com/usecastor/castor"><img src="https://img.shields.io/github/stars/usecastor/castor" alt="GitHub stars"></a>
  <a href="https://www.npmjs.com/package/mcp-castor"><img src="https://img.shields.io/npm/v/mcp-castor" alt="npm"></a>
  <img src="https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-blue" alt="License">
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey" alt="Platforms">
  <a href="https://usecastor.dev"><img src="https://img.shields.io/badge/docs-usecastor.dev-success" alt="Docs"></a>
</p>

**Local execution for cloud coding agents.** Cloud models plan and review; Castor runs repo work locally through a sandboxed coworker on any OpenAI-compatible engine.

## Benchmark: SWE-rebench 2026_03

A 10-task stratified subset of [`nebius/SWE-rebench-leaderboard`](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard), seed 42, oracle grader.

| Setup | Solved | Detail |
|---|---|---|
| `castor-delegation` | **9/10** | Matches cloud-only `opencode-cloud` (9/10) with 87.4% fewer cloud prompt tokens (1.36M vs 10.76M) and 57.5% fewer cloud output tokens (25.8K vs 60.7K). 96.7% of total prompt volume ran locally: 39.97M tokens at a 98.1% prefix-cache hit rate. |
| `opencode-cloud` | 9/10 | Cloud-only baseline. |
| `castor-local` | **7/10** | Beats `opencode-local` (6/10) on the identical local model with 44.2% fewer local prompt tokens (45.47M vs 81.49M). |
| `opencode-local` | 6/10 | Local-only baseline. |

## 30-second quickstart

Install, then register the server with your MCP client (`install --client all` does this automatically):

```bash
npx -y mcp-castor install --client all                          # npm
cargo install --git https://github.com/usecastor/castor        # or grab prebuilt binaries from GitHub Releases
```

```json
{
  "mcpServers": {
    "castor": { "command": "npx", "args": ["-y", "mcp-castor"] }
  }
}
```

Prefer no client? Run a task headless:

```bash
export CASTOR_BASE_URL="http://127.0.0.1:11434/v1"   # any OpenAI-compatible endpoint
export CASTOR_MODEL="your-served-model-id"
castor run "Refactor the auth middleware to JWT and verify with cargo test"
```

The same settings can live in `~/.castor/config.json`:

```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "model": "your-served-model-id"
}
```

Once registered, check in with `castor stats` for the telemetry card or `castor trace` for the interactive trace viewer on port 18022.

## How it works

```
Cloud model (plan / review)  <->  3 MCP tools  <->  Local 10-tool sandboxed coworker  <->  OpenAI-compatible engine
```

Castor exposes exactly three tools over stdio:

| Tool | Role |
|---|---|
| `castor_coworker` | Dispatch a bounded slice of work to the local coworker: read, write, edit, search, run commands, run tests. |
| `castor_task` | Control background tasks with six actions (`status`, `list`, `stats`, `cancel`, `cancel_all`, `kill`). Waiting is HTTP long-poll only (`curl ... /task/{id}/wait?timeout_s=3600`). Every completed task returns a deterministic receipt: git diff, command ledger, and diagnostics. |
| `castor_server` | Manage the serving engine lifecycle: `status`, `start`, `stop`. |

The coworker is a ten-tool agent under OS-native confinement:

| Tool | Purpose |
|---|---|
| `bash` | Shell commands in the sandbox; timeouts and background spawns become jobs. |
| `read_file` | Line-range reads with byte-budgeted truncation. |
| `write_file` | Create or overwrite a file behind the AST syntax gate. |
| `edit_file` | Exact-match edits with in-memory syntax validation and rollback. |
| `search_code` | Deterministic literal-pattern search across the workspace. |
| `list_dir` | Categorized, sorted directory listings. |
| `job` | List, read, wait on, and kill background jobs. |
| `web` | Fetch URLs as clean Markdown, or search the web. |
| `execute` | Sandboxed Python REPL that can compose the other tools. |
| `finish` | Return the grounded completion report for the slice. |

Writes from `write_file` and `edit_file` pass an AST syntax gate before they reach disk. Sessions are persistent and KV-warm: the coworker reuses one named session across the slices of a task so the engine's prefix cache stays hot, and rotates when moving between repositories. Any OpenAI-compatible engine works: Seppia, llama.cpp, llamAmpere, vLLM, SGLang, LM Studio, Ollama, Strata.

## CLI

| Command | Purpose |
|---|---|
| `castor mcp` | stdio MCP server (default when no subcommand is given) |
| `castor run "<task>"` | one headless agent task; prints the result |
| `castor status` | status / long-poll HTTP server (singleton) |
| `castor wait <task-id>` | long-poll a background task to completion |
| `castor trace` | interactive trace viewer on port 18022 |
| `castor server <status\|start\|stop>` | engine lifecycle |
| `castor config [get\|set\|unset]` | print or modify the effective config |
| `castor install --client <name>` | register with detected MCP clients |
| `castor contracts --check` | audit the contract registry; fail on drift |
| `castor gc` | archive idle session ledgers as zstd blobs |
| `castor stats [--since 7d] [--json]` | telemetry and cost card |

## Security & Configuration

Config precedence is env > `~/.castor/config.json` > defaults; the file is strict and fails fast on unknown keys. Sandboxed children run under `sandbox_level` (`strict` / `standard` / `permissive`) plus seven granular overrides, documented with the full knob table in [SECURITY.md](https://github.com/usecastor/castor/blob/main/SECURITY.md). Per-OS confinement uses Landlock + seccomp on Linux, restricted tokens + Job Objects on Windows, and Seatbelt on macOS.

## Documentation

- [usecastor.dev](https://usecastor.dev) and the benchmark write-up at [usecastor.dev/proof](https://usecastor.dev/proof/)
- [SECURITY.md](https://github.com/usecastor/castor/blob/main/SECURITY.md): containment model, sandbox knobs, vulnerability reporting
- [CONTRIBUTING.md](https://github.com/usecastor/castor/blob/main/CONTRIBUTING.md): development workflow, CLA, and PR requirements
- [LICENSE](https://github.com/usecastor/castor/blob/main/LICENSE): AGPL-3.0-only; commercial licensing in [LICENSE-COMMERCIAL.md](https://github.com/usecastor/castor/blob/main/LICENSE-COMMERCIAL.md)

## License

Copyright (c) 2026 Muhammad Abdullah Ali (@ApatheticMioz)

Castor is free software licensed under the **GNU Affero General Public License v3.0 only** (see [LICENSE](https://github.com/usecastor/castor/blob/main/LICENSE)). Alternative commercial licenses are available for organizations that cannot meet AGPL-3.0 terms — see [LICENSE-COMMERCIAL.md](https://github.com/usecastor/castor/blob/main/LICENSE-COMMERCIAL.md).

Castor is an autonomous coding agent: it executes shell commands, file writes, and network requests on your behalf within configurable sandbox boundaries — review its actions and outputs, and keep credentials scoped accordingly.

All third-party product names and trademarks are the property of their respective owners; usecastor is not affiliated with or endorsed by them.