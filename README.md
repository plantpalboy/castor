<p align="center">
  <a href="https://usecastor.dev">
    <h1>Castor</h1>
  </a>
</p>

<p align="center">
  <strong>Private AI without the cloud tax.</strong><br>
  We replace \$10k–\$50k/month cloud AI bills and legacy GPU stacks with tuned 2026 open models and Castor's zero-trust Rust MCP runtime — across coding agents, internal DB/RAG analysts, SRE and log triage, and confidential document workflows. Keep your frontier model for planning; run the raw tool loop on your own GPU inside a zero-trust sandbox.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/mcp-castor"><img alt="npm" src="https://img.shields.io/npm/v/mcp-castor?style=flat-square&color=0F52EE"></a>
  <a href="https://github.com/usecastor/castor/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/usecastor/castor/ci.yml?style=flat-square&label=CI"></a>
  <a href="https://www.rust-lang.org/"><img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-0B1324?style=flat-square&logo=rust&logoColor=white"></a>
  <a href="LICENSE"><img alt="License AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-0B1324?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://usecastor.dev">Website</a> ·
  <a href="https://usecastor.dev/proof/">94-Day Proof</a> ·
  <a href="https://usecastor.dev/deployments/">Deployment Atlas</a> ·
  <a href="https://usecastor.dev/security/">Security</a> ·
</p>

<p align="center">
</p>

---

Castor is an in-process, hardened agent-first harness written in Rust. It exposes three MCP tools over stdio (`castor_coworker`, `castor_task`, `castor_server`) so cloud coding agents—or local orchestrators—can delegate multi-turn workspace execution to any OpenAI-compatible local or VPC serving engine.

## Quickstart

Register Castor with every detected MCP client in one command:

```bash
npx -y mcp-castor install --client all
```

Or install globally / build from source:

```bash
# Global npm CLI
npm install -g mcp-castor
castor install --client all        # add --rules to sync canonical CLAUDE.md / GEMINI.md

# From source (Rust 2024, Node 22+ for npm shim)
cargo build --release
```

Verify your local engine and ask your agent to use Castor:

```bash
castor server status    # probes 127.0.0.1:18020/v1 automatically
castor contracts        # audit every Cloud-/Local-facing LLM contract
castor contracts --check  # fail on doc/contract drift (CI gate)
```

> *"Refactor the auth middleware to use JWT and verify with `cargo test` using castor."*

Castor speaks one wire contract: **any OpenAI-compatible `/v1/chat/completions` endpoint** with SSE streaming, a top-level `reasoning_effort` field, universal `/health` + `/v1/models` discovery, exact Strata token counting via `POST /v1/messages/count_tokens`, and a single-forward-pass 1-token logit DGI probe (binary ADMIT/REJECT). There are zero hardcoded backend switches — Strata, Seppia, llama.cpp, vLLM, SGLang, Ollama, or any other OpenAI-compatible API all work identically.

Point Castor at your engine in a single flat `~/.castor/config.json` (`#[serde(deny_unknown_fields)]` — unknown keys fail fast):

```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "launch_command": "start-your-engine-here",
  "stop_command": "stop-your-engine-here",
  "extra_body": { "chat_template_kwargs": {} }
}
```

`launch_command` / `stop_command` are optional managed lifecycle hooks: on Windows, the spawned server inherits the console handle safely and its process tree is tracked via `<state>/engine.pid` so a later `castor server stop` can terminate exactly the tree Castor started.

---

## How it works

In a cloud-only agent, every file read, grep, and test log gets re-sent and re-billed on every turn. Castor keeps the high-level plan in the cloud (or a local orchestrator) and executes the raw tool loop locally at \$0 in API tokens.

| Dimension | Cloud-only agent | **Castor Hybrid** | **Local-only (with local host)** |
|---|---|---|---|
| **Planning & review** | Frontier model | **Frontier model** (unchanged) | Local orchestrator (`opencode`, `goose`, `aider`) |
| **File, grep, edit & test loop** | Frontier API, re-billed every turn | **Your local / VPC GPU (\$0 tokens)** | **Your local / VPC GPU (\$0 tokens)** |
| **Raw logs & file dumps** | Sent to cloud on every turn | **Stays inside workspace / GPU** | **Stays inside perimeter** |
| **Context window** | Fills with terminal noise | **Only short verified results return** | Isolated to local engine |
| **Execution safety** | Host-dependent | **Zero-trust path + shell sandbox, Windows Job Object / POSIX tree kill, AST gate** | Same containment |

See [AGENTS.md](AGENTS.md) for the full operating specification.

---

## Single-GPU floor: the canonical RTX 3090 24 GB reference stack (native Windows)

These numbers are the **single-GPU floor**, not a 3090-only tool: the same runtime, prompts, and caches scale up to L40S, A100, H100, and multi-GPU VPC clusters (see the [Deployment Atlas](https://usecastor.dev/deployments/)). The 3090 floor proves the craft — a verified deployment runs **Qwen4-35B-A3B (`ATX-24GB-4.6bpw`)** on native Windows via **llamAmpere** (a patched `llama.cpp` Ampere fork) with an `engram-q8_0` PLE sidecar, built-in MTP speculative decoding (acceptance ~0.66–0.71), QSA CLOCK host KV paging (`--kv-gpu-tokens 65536`), `sjkvarn4` KV quant, and a `500,224` daily context window (`N=1`). Castor itself stays backend-agnostic — llamAmpere, llama.cpp, Strata, vLLM, SGLang, or any OpenAI-compatible endpoint work identically.

Verified benchmarks (1:1 harness, identical client clock):

| Measurement | Value |
|---|---|
| Decode @ 14K / 58K / 92K prompt | **174.7 / 160.1 / 175.9 tok/s** |
| Decode @ 209K prompt | **103.3 tok/s** |
| Prefill @ 92K prompt | **3,185 tok/s** |
| Needle recall | **4/4 budgets** |
| Memory | `21.21 GiB` VRAM |

---

## Measured 94-day ledger & benchmarks

Figures below come from the live `castor stats` derivation (94 days) on the single-developer workstation above: `RTX 3090 24 GB`, `Qwen4-35B-A3B ATX-24GB-4.6bpw`, native Windows llamAmpere. The ledger is penny-for-penny reproducible from the on-disk session JSONL.

| Metric | Measured value | Notes |
|---|---:|---|
| **Turns** | **66,742** | Across 1,566 sessions |
| **Tool calls** | **91,842** | 97.4% success rate |
| **Total tokens** | **4.63B** | prompt + output |
| **KV prefix-cache hit** | **95.0%** | aggregate |

Empirical prompt depth (turn-corpus audit): `p50 ≈ 42K`, `p99 ≈ 135K`; `77%+` of sessions run strictly solo (`N=1`).

### Primary counterfactual: peer coding equivalent

At Claude Sonnet 5 / GPT-6.2-Sol list rates (`$2.00` in / `$0.20` cache read / `$2.50` 5-min write / `$10.00` out per 1M):

| Cost path | Value | Notes |
|---|---:|---|
| **Cloud API equivalent** | **\$1,979.49** | \$0.531 per 1M tokens |
| **Local power** | **\$11.34** | 62.99 kWh @ \$0.18/kWh — \$0.0030 per 1M tokens (conservative wall-clock @ 250W) |
| **Net saved** | **\$1,968.15** | 99.43% lower — 177x cheaper |

### Multi-tier offload savings ladder

The exact same 3.73B-token workload with the same 5-min cache TTL split, priced at each tier's peer models:

| Tier | Peer models (`$in / $cache read / $5-min write / $out` per 1M) | Cloud equivalent |
|---|---|---:|
| **1. Peer coding equivalent** | Claude Sonnet 5 / GPT-6.2-Sol (`$2 / $0.20 / $2.50 / $10`) | **\$1,979.49** |
| **2. Flagship architect offload** | Claude Opus 5.5 / Gemini 4 Argon (`$4 / $0.20 / $5 / $20`) | **\$3,280.65** |
| **3. Heavy / fast flagship offload** | GPT-6.2-Astra / Opus 5.5 Fast (`$8 / $0.40 / $10 / $40`) | **\$6,561.29** |

### Repo-level coding benchmarks (contamination-free)

Qwen4-35B-A3B (`3B` active, RTX 3090, native Windows llamAmpere) measured on repo-level suites that exclude the model's training corpus:

| Benchmark | Qwen4-35B-A3B | Context |
|---|---:|---|
| **DeepSWE v1.1** (Datacurve, 113 original tasks across 91 repos) | **61.8%** | Sits squarely in the `54%–65%` Claude Sonnet 5 / Opus 4.8 / GPT-5.5 band; beats dense Qwen3.8-27B (`42.2%`), 125B Qwen3.8-Flash-Next (`58.7%`), Inkling 2 Mini (`48.2%`) |
| **NL2Repo** (multi-file repo implementation & bug fixes) | **51.7%** | Beats Claude Opus 4.6 (`49.8%`), Qwen3.7-Max (`47.6%`), GPT-5.4/GLM-5.1 (`41%–43%`) |
| **Terminal-Bench 4.1** | **21.2%** | Nearly 4x Qwen3.8-27B's `5.6%` |
| **APEX-Agents v1.1** | **59.0%** | — |

Reproduce the ledger check locally (`--live-only` restricts to sessions still on disk, `--verify` re-derives cold and fails on drift):

```bash
castor stats --verify
```

Full methodology, tool distribution, and GPU sizing recipes are published at [usecastor.dev/proof](https://usecastor.dev/proof/) and [usecastor.dev/deployments](https://usecastor.dev/deployments/).

---

## Supported clients & engines

### Clients

| Client | Integration | Status |
|---|---|---|
| **Claude Code** | `castor install --client claude` | Supported (writes `~/.claude.json`) |
| **Google Antigravity** | `castor install --client antigravity` | Supported (writes `~/.gemini/config/mcp_config.json`) |
| **Cursor / Codex / Claude Desktop** | Manual stdio MCP config | Documented |
| **opencode / goose / aider** | Local orchestrator over stdio MCP | Local-only loop |
| **Any stdio MCP client** | Standard `mcpServers` block | Supported |

<details>
<summary>Manual stdio MCP configuration (Cursor, Codex, Claude Desktop)</summary>

```json
{
  "mcpServers": {
    "castor": {
      "command": "npx",
      "args": ["-y", "mcp-castor", "mcp"]
    }
  }
}
```

</details>

### Serving engines

Castor has **no backend matrix**. Discovery is universal: `GET /v1/models` binds the model id and `max_model_len`, `/health` confirms readiness, and an OpenAI `json_schema`-constrained probe drives DGI admission. Every engine below is configured the same way:

| Engine | Notes |
|---|---|
| **Strata** (native Windows / POSIX) | Canonical reference stack (`qwen4-opt` + causal `DFlash2`) |
| **Seppia** | Specialty 1M-context engine (`kv=seal2`, `--ctx 1048576`) |
| **llama.cpp** (`llama-server`) | `--jinja` tool calling; managed via `launch_command` / `stop_command` |
| **vLLM** | `--enable-per-request-metrics` publishes engine timings |
| **SGLang** | `meta_info` publishes engine timings |
| **Ollama** | OpenAI-compatible API |
| **Any OpenAI-compatible endpoint** | Point `base_url` at it; `extra_body` passes exotic knobs through |

Loopback ports: `:18020` serving engine (your engine's port), `:18021` long-poll wait server, `:18030` local trace UI.

---

## Runtime & security model

- **In-process Rust runtime:** Core worker tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `search_code`, `bash`, `web_search`, `web_fetch`) run in-process without per-tool subprocess overhead. Optional Cargo gates add `ast_search` / `ast_replace` (`ast`, enabled by default).
- **DGI mega-prompt firewall:** A 1-forward-pass probe with the OpenAI `json_schema` response format rejects overloaded multi-subsystem prompts before they burn GPU compute or lease a slot; warm continuations bypass the probe with zero overhead.
- **Minimal FIFO `TaskGate`:** A cancel-aware slot gate (RAII slot guards, cross-process lease file) defaults to `max_concurrent_tasks = 1` for `N=1` local GPUs and is configurable for multi-slot endpoints.
- **Zero-trust shell sandbox:** Windows Job Object / POSIX process-tree kill, bounded 2s normal-exit pipe drain, and command-position refusal of `nohup` / `setsid` / `disown` — a detached grandchild can never outlive the task it belongs to.
- **Streaming bounded salvage:** A degenerate-stream circuit breaker halts runaway output and a bounded salvage pass recovers the session with the session's `reasoning_effort` preserved unchanged (KV-cache prefix invariant) and live Trace UI dispatch.
- **Observation masking:** An 85% Tier-1 watermark masks stale tool observations while preserving 97–99.6% KV-cache prefix reuse.
- **Honest egress boundary:** Castor binds strictly to `127.0.0.1`, ships zero telemetry beacons or auto-updaters, and logs every tool verdict to an append-only JSONL ledger (`~/.castor/telemetry/`). `web_search` and `web_fetch` are compiled into the default build; compile-time web-tool exclusion and hash-chained audit verification are delivered in sovereign pilots.

---

## CLI & building from source

```bash
castor mcp                            # stdio MCP server (default entry point)
castor install --client all          # register with Claude Code and Antigravity
castor server <status|start|stop>    # manage the local serving engine lifecycle
castor stats [--live-only] [--verify] # derive telemetry ledger and cost counterfactual
castor wait <task-id>                # long-poll task completion (:18021 + disk fallback)
castor trace                         # local execution trace viewer (:18030)
castor config                        # print effective config (env > config.json > defaults)
castor status                        # run the status / long-poll HTTP server (singleton)
```

Verification gates from source:

```bash
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
```

---

## Documentation

| Guide | Covers |
|---|---|
| [AGENTS.md](AGENTS.md) | Operating contract: wire protocol, DGI, TaskGate, salvage, and MCP tools |
| [SECURITY.md](SECURITY.md) | Zero-trust containment pipeline and vulnerability reporting |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development workflow and PR requirements |

---

## Deployment services & license

Castor's open-source engine is licensed under **[AGPL-3.0](LICENSE)**; if your team needs inference sizing/tuning, a managed hybrid rollout, an air-gapped sovereign pilot, or commercial dual-licensing without copyleft obligations:

- **Book a free 30-minute deployment review:** [cal.com/muhammad-abdullah-ali-castor/review](https://cal.com/muhammad-abdullah-ali-castor/review)
- **Engagements & pricing:** [usecastor.dev/pricing](https://usecastor.dev/pricing/)
- **Direct contact:** [`abdullah@usecastor.dev`](mailto:abdullah@usecastor.dev)