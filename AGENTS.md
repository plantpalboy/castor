# AGENTS.md — Castor Repository Contract

Canonical engineering contract for humans and agents working on `usecastor/castor`.

Precedence: `AGENTS.md` > `CONTRIBUTING.md` > `README.md`.
The peer-to-peer dispatch protocol lives in `src/contracts/cloud.rs` (`LEAD_ARCHITECT_PROTOCOL`) and is rendered by `castor contracts`.

---

## 1. Architecture

Castor is a local-first, hardened agent-first harness written in Rust (2024 edition). A cloud peer calls three MCP tools (`castor_coworker`, `castor_task`, `castor_server`); a local OpenAI-compatible peer engineer performs sandboxed file, shell, AST, and search work on the same codebase. Both sides are peers: the cloud side plans, decomposes, and reviews; the local side executes and is expected to push back on flawed premises, flag architectural risks, and surface ambiguities rather than silently guessing.

```
Cloud peer (planning / review)
    |  MCP over stdio
    v
castor  (Rust MCP server; :18021 wait/status — GET /task/{id}/wait, GET /task/{id}/status, POST /tasks/cancel_all; :18030 trace)
    v
Any OpenAI-compatible engine (:18020) — Strata, Seppia, llama.cpp, vLLM, SGLang, Ollama, ...
```

One wire contract everywhere: `/v1/chat/completions` with SSE streaming, top-level `reasoning_effort`, universal `/health` + `/v1/models` discovery, exact Strata token counting via `POST /v1/messages/count_tokens`, and a single-forward-pass 1-token logit DGI probe (binary ADMIT/REJECT, calibrated reject margin `0.0`). Zero hardcoded backend switches.

Dual-target lib + bin crate; `bin/castor.js` is a thin npm/npx shim. Crate features: `default = ["mcp", "ast"]`.

---

## 2. Build & Verify

Prerequisites: Rust >= 1.85, Git, Node >= 22 (optional shim). No GPU is required for the offline suite.

```bash
cargo build
cargo run -- mcp
./target/debug/castor server status
./target/debug/castor stats --verify
./target/debug/castor contracts --check   # doc/contract drift gate
```

Required gates before committing:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
```

Offline tests never start or interrupt a running serving engine. Live GPU tests are `#[ignore]`-gated and require `ALLOW_ENGINE_INTERRUPT=1`.

---

## 3. Configuration

Precedence: `CASTOR_*` environment > `$CASTOR_STATE_DIR/config.json` > defaults.
Single flat file with `deny_unknown_fields` — no profiles, no `CASTOR_PROFILE`, no `engine_type`.

| Variable | Default | Purpose |
|---|---|---|
| `CASTOR_MODEL` | auto | Model ID (auto-binds when the engine serves one model). |
| `CASTOR_BASE_URL` | `http://127.0.0.1:18020/v1` | OpenAI-compatible API base URL. |
| `CASTOR_API_KEY` | `None` | Bearer token sent to the engine (unset by default). |
| `CASTOR_MAX_CONTEXT` | auto | Context window (adopted from `max_model_len` when unset). |
| `CASTOR_MAX_CONCURRENT_TASKS` | `1` | FIFO `TaskGate` slots (default sequential `N=1`). |
| `CASTOR_LAUNCH_COMMAND` / `CASTOR_STOP_COMMAND` | unset | Optional managed engine start/stop commands. |
| `CASTOR_BOOT_TIMEOUT_SECS` | `180` | Engine boot deadline. |
| `CASTOR_TURN_TIMEOUT_SECS` | `600` | Per-turn watchdog timeout. |
| `CASTOR_MAX_TURN_REASONING_TOKENS` | `16384` | Per-turn reasoning cap (`0` disables). |
| `CASTOR_PORT_ENGINE` / `STATUS` | `18020` / `18021` | Engine and status/wait ports. |
| `CASTOR_STATE_DIR` | `~/.castor` | Tasks, sessions, locks, logs, telemetry. |
| `CASTOR_TOOL_PREFIX` | `castor` | MCP tool namespace. |
| `CASTOR_TOOL_SPILL_BYTES` | `16384` | Tool output size before spilling to disk. |
| `CASTOR_WORKSPACE_SKELETON` | `true` | Include deterministic workspace skeleton. |
| `CASTOR_DGI_REJECT_MARGIN` | `0.0` | DGI log-odds rejection threshold (calibrated at `evals/dgi/calibration_results.json`). |
| `CASTOR_DGI_BYPASS_WARM_SESSION` | `true` | Skip DGI on resumed warm sessions. |
| `CASTOR_REASONING_OPEN_TAG` / `CLOSE_TAG` | `think` tags | Reasoning delimiters stripped from content. |
| `CASTOR_SEARXNG_URL` / `CASTOR_BRAVE_API_KEY` | `http://127.0.0.1:8888` / unset | Web search backends. |
| `CASTOR_SYNC_TIMEOUT_SECS` | `15` | Sync completion window before backgrounding (`0` always backgrounds). |

File-only keys: `extra_body` (extra top-level JSON merged into chat requests without clobbering core fields) and `ports`.

---

## 4. Core Invariants

- **Warm KV prefix:** `build_worker_system_prompt` produces a byte-identical prefix per canonical workspace. Never inject timestamps, session IDs, or prompt text into the system prompt. Keep `reasoning_effort` unchanged across retries and salvage passes so token-0 prefixes stay cached.
- **Sequential FIFO gate (`src/task/semaphore.rs`):** `TaskGate` serializes local GPU execution (`max_concurrent_tasks = 1` default) with cancel-aware waiting, `task_id`-verified RAII slot release, and PID-liveness stale reclaim.
- **Runner & salvage:** Reasoning-budget exhaustion transitions to a bounded streaming salvage pass that emits live `dispatch` telemetry and preserves session `reasoning_effort`. Tier-1 observation masking triggers at 85% of context ceiling. Tool refusals are binding.
- **Sandbox & shell (`src/tools/`):** Core tools are `read_file`, `write_file`, `edit_file`, `list_dir`, `search_code`, `bash`, `web_search`, `web_fetch`, `finish`, plus `ast_search`/`ast_replace`. `read_file` output is byte-budgeted (10 KiB window / 12 KiB total ceiling); `bash` `timeout_ms` clamps into `1_000..=300_000`. Shell execution bounds normal-exit pipe drains, kills the full process tree on exit/timeout, and refuses process-detachment utilities (`nohup`, `setsid`, `disown`). Never weaken containment or scanner rules without explicit approval.
- **Contract registry (`src/contracts/`):** `src/contracts/` is the canonical ground-up registry of every Cloud- and Local-facing LLM contract; `castor contracts [--format summary|full|json|markdown|html] [--check]` renders and drift-gates it. The MCP tool descriptions, `ServerInfo::instructions`, and the worker system-prompt builder all consume their canonical bytes from here. Never edit a served prompt surface without updating its registry entry.
- **Telemetry authority (`src/telemetry/`):** Session ledgers (`sessions/*/events.jsonl`) and terminal task records are the sole source of truth; `stats.json` is a derived projection verified by `castor stats --verify`. Count cache hits and engine velocity only when reported by the engine. Never delete session ledgers or telemetry data.

---

## 5. Style & Releases

- Rust 2024, 4-space indent, `cargo fmt` and `clippy -D warnings` clean. LF line endings (only `*.bat`/`*.cmd` use CRLF).
- Present-state docs only; relative or env-driven paths; fail fast without masking errors.
- **Release triple lock:** `Cargo.toml` version, `package.json` version, and git tag `vX.Y.Z` must match exactly. Publish npm via GitHub OIDC (`--provenance`).
- **Never:** commit `.scratch/` or `*.log`, let tools escape the workspace root, weaken tests, interrupt a running engine during default tests, or bypass the coworker with cloud shell/file tools.
