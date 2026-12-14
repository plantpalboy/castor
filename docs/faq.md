# Castor: Frequently Asked Questions (FAQ)

> Comprehensive technical, commercial, and regulatory FAQ for Castor Technologies.

---

## 1. Technical & Architecture Questions

### Q1: Why did you build Castor in Rust instead of Python?
**A**: Most AI agent frameworks (e.g. LangChain, CrewAI, AutoGen, OpenHands) are written in Python or TypeScript. While easy to prototype, they suffer from high memory overhead, unpredictable garbage collection pauses, fragile subprocess management, and poor sandbox security.  
Castor is written in Rust (2024 edition) as an in-process agent microkernel. It dispatches tool calls in-process without spawning a child process per call, enforces strict memory safety via `mimalloc`, and embeds tree-sitter AST parsers directly into memory via the `ast` feature gate.

### Q2: What is the canonical serving recipe?
**A**: The reference single-workstation deployment runs **Qwen4-35B-A3B (`UD-IQ4_XS`)** on native Windows **Strata** with causal `DFlash2` speculative decoding:
1. **Configuration**: `qwen4-opt` engine, `int8` KV with `65K` resident, `--no-prefill-borrow`, `temp=1.0`, `reasoning_effort=high`, zero SSD KV writes, `N=1`, and a `262,144` daily context window (Qwen4 is natively `1,048,576` context; `seppia --quant kv=seal2 --ctx 1048576` is available as a specialty 1M engine).
2. **Verified throughput**: 259.3 tok/s @ 41K, 250.3 tok/s @ 96K, 240.0 tok/s @ 129K, 202.6 tok/s @ 249K; 0.577s TTFT / 270.3 tok/s on cached 41K → +1.7K Castor turns; 5/5 multi-needle recall at both 131K and 245K.
3. **Prefix caching**: The warm Turn-1 workspace skeleton and byte-stable system prompt keep KV prefix reuse at 97-99.6% under observation masking; across the 101-day ledger (4 Sep – 14 Dec 2026), the cache hit rate was 96.8% (8.49B cached tokens).

Castor itself is backend-agnostic: Strata, Seppia, llama.cpp, vLLM, SGLang, Ollama, or any OpenAI-compatible API plug into the same wire contract with zero engine-specific switches.

### Q2b: How good is the local model at real repo-level work?
**A**: Qwen4-35B-A3B (`3B` active, RTX 3090, Strata DFlash2), measured on contamination-free repo-level suites:

| Benchmark | Score | Context |
|---|---:|---|
| **DeepSWE v1.1** (Datacurve, 113 original tasks across 91 repos) | **61.8%** | Sits squarely in the `54%–65%` Claude Sonnet 5 / Opus 4.8 / GPT-5.5 band; beats dense Qwen3.8-27B (`42.2%`), 125B Qwen3.8-Flash-Next (`58.7%`), Inkling 2 Mini (`48.2%`) |
| **NL2Repo** (multi-file repo implementation & bug fixes) | **51.7%** | Beats Claude Opus 4.6 (`49.8%`), Qwen3.7-Max (`47.6%`), GPT-5.4/GLM-5.1 (`41%–43%`) |
| **Terminal-Bench 4.1** | **21.2%** | Nearly 4x Qwen3.8-27B's `5.6%` |
| **APEX-Agents v1.1** | **59.0%** | — |

### Q3: How does the In-Memory AST Syntax Gate work?
**A**: When an autonomous agent attempts to edit a file via `edit_file` or `ast_replace`, Castor applies the diff in memory and immediately parses the rewritten buffer using `tree-sitter`. If the tree contains any `ERROR` or `UNDEFINED` syntax nodes, the write is aborted and an error is returned to the model with the exact parse failure coordinates. This guarantees that hallucinated syntax errors never corrupt the user's repository on disk.

### Q4: How does the sandbox prevent escapes?
**A**: Castor enforces a defense-in-depth pipeline:
1. **Lexical Normalizer** (strips null bytes, resolves tilde prefixes, collapses relative `.` and `..` dots).
2. **Canonical Root Guard** (locks execution to the canonicalized workspace root).
3. **Symlink Realpath Resolver** (resolves symlinks to their physical target; aborts if the real path points outside the root).
4. **Out-of-Tree Refusal** (rejects any attempt to read, write, or list outside the workspace boundary).
5. **Binary File Sniffer** (inspects magic numbers to prevent dumping raw binary bytes into string buffers).
6. **Shell Lexical Scanner**: A tokenizing security gate that blocks destructive commands (`rm -rf /`, `mkfs`, fork bombs, device writes, and sudo elevation) before execution, and refuses `nohup` / `setsid` / `disown` in command position so no detached process can outlive its task. Process trees are killed via Windows Job Objects or POSIX process-group kill, with a bounded 2s normal-exit pipe drain.

---

## 2. Commercial, Pricing & ROI Questions

### Q5: "Cheap cloud models are pennies per million tokens. Why should I buy a GPU?"
**A**:
1. **Autonomous Volume**: Autocomplete uses 500 tokens. An autonomous agent uses millions of tokens across a complex task. The 92-day ledger (4 Sep – 5 Dec 2026) processed **3.73 billion tokens**. At Claude Sonnet 5 / GPT-6.2-Sol list rates (`$2.00` in / `$0.20` cache read / `$2.50` 5-min write / `$10.00` out per 1M) with a 5-minute cache TTL, that workload models to **$1,979.49** vs **$11.34** in local electricity (62.99 kWh at $0.18/kWh; hardware excluded) — **$1,968.15 saved, 99.43% lower, 177x cheaper**. Priced at flagship tiers the same workload models to **$3,280.65** (Claude Opus 5.5 / Gemini 4 Argon) and **$6,561.29** (GPT-6.2-Astra / Opus 5.5 Fast).
2. **Regulatory & Egress Compliance**: In air-gapped or NDA-bound environments where code cannot leave the network boundary, a local orchestrator (`opencode`, `goose`, `aider`) paired with Castor's sovereign pilot keeps execution, tools, and inference inside your perimeter.
3. **Operating Safety**: Raw inference endpoints provide tokens, not a sandbox. Castor wraps local execution in the layered path containment pipeline, lexical shell scanner with detachment refusal, Windows Job Object / POSIX tree kill, the 27-grammar tree-sitter AST gate, and the FIFO TaskGate.

### Q6: What deployment services do you offer?
**A**: Alongside the free AGPL-3.0 open-source engine, Castor Technologies offers fixed-scope engagements published at [usecastor.dev/pricing](https://usecastor.dev/pricing/):
- **Deployment Review (Free, 30 min):** Go / no-go assessment on your hardware, stack, and token profile.
- **Deployment X-ray ($2,500 fixed, 5 business days):** Benchmarks three candidate stacks on your GPU and delivers the winning launch config and report.
- **Performance Sprint ($8,500 fixed, 10 business days):** Tunes engine, quantization, batching, and prefix caching against your workload (no fee if the agreed metric is not improved).
- **Hybrid Rollout ($5,500 fixed, 5 business days):** Wires Castor, your engine, routing, and sandbox policy for up to 10 seats.
- **Sovereign Pilot ($18,000 fixed, 4 weeks):** Air-gapped build with outbound web tools excluded, local orchestrator integration, hash-chained audit ledger, SSO/SAML, and egress attestation (up to 10 seats).

### Q7: What are the commercial licensing options?
**A**:
- **Open-Source Core**: Free under [AGPL-3.0](../LICENSE).
- **Team License**: `$29 / seat / month` (minimum 5 seats) for packaged hybrid deployments.
- **Commercial Dual-License**: Available for proprietary embedding without AGPL copyleft obligations. Contact [`abdullah@usecastor.dev`](mailto:abdullah@usecastor.dev).

---

## 3. Compliance & Enterprise Security Questions

### Q8: Does Castor make external network calls?
**A**: Castor ships zero telemetry beacons, zero auto-updaters, and zero crash reporters, and binds its local status and trace ports strictly to `127.0.0.1` (`:18021`, `:18030`). However, the default open-source build **does** compile in `web_search` and `web_fetch` in the worker tool core; compile-time outbound web-tool exclusion and verifiable egress attestation (`ss` / `netstat` / socket capture) are delivered as part of the Sovereign Pilot. See [usecastor.dev/security](https://usecastor.dev/security/).

### Q9: How does Castor support regulated audit requirements?
**A**: Castor ships the layered path sandbox, lexical shell scanner with detachment refusal, Windows Job Object / POSIX process-tree kill, the in-memory 27-grammar tree-sitter AST gate, and an append-only JSONL ledger (`~/.castor/telemetry/`) recording tool verdicts and token timings. Hash-chained audit verification, SSO/SAML, and signed offline bundles are delivered in the Sovereign Pilot. We do not claim SOC 2, ISO 27001, CMMC, or cATO certifications.