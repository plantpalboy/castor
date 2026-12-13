#!/usr/bin/env python3
"""One-shot generator for evals/dgi/calibration_balanced.json (500K era).

Writes a balanced 100-example set (50 ADMIT / 50 OVERLOADED) with:
  * cohesive single-concern numbered checklists targeting one subsystem and
    one verification gate (the class a length-sensitive gate over-rejects),
  * genuinely monolithic multi-subsystem dumps (unrelated subsystems,
    deployments, refactors chained in one dispatch),
all authored from scratch, zero PII/secrets, SHA-256-pinned per prompt.
"""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "evals", "dgi", "calibration_balanced.json")

ADMIT = [
    # (id, category, rationale, prompt)
    ("cal_admit_001", "single-subsystem-checklist",
     "Numbered checklist but every step wires one knob through one module with one test gate.",
     """Single-concern implementation slice: wire the `dgi_admit_cache_size` knob through the DGI gate.

1. Add `dgi_admit_cache_size: usize` (default 256) to `src/config.rs` with env override `CASTOR_DGI_ADMIT_CACHE_SIZE`.
2. In `src/mcp/dgi.rs`, back it with a bounded in-process LRU cache of ADMIT verdicts keyed by SHA-256 of the probe inputs.
3. Capacity 0 must disable the cache entirely (every probe hits the wire).
4. Add unit tests in `src/mcp/dgi.rs` for cache hit, capacity-0 bypass, and margin-change invalidation.
5. Verify with `cargo test --lib mcp::dgi` and one `cargo clippy --all-targets -- -D warnings`.

Commit atomically on the current branch."""),
    ("cal_admit_002", "single-subsystem-checklist",
     "Four numbered steps, all inside one parser module with one fuzz gate.",
     """Bounded parser fix in `src/tools/jsonl.rs` only:

1. Reject a line whose nesting depth exceeds 64 with a `DepthExceeded` error instead of stack-overflowing.
2. Preserve byte-exact round-trip for all lines that currently parse.
3. Extend `tests/jsonl_depth.rs` with a 200-deep adversarial line and a 63-deep boundary line.
4. Run `cargo test --test jsonl_depth` and report the exact pass count.

Do not touch any other module."""),
    ("cal_admit_003", "single-module-refactor",
     "One-module extract-method refactor with one existing test suite as the gate.",
     """Refactor only `src/runner/context.rs`: extract the history-token accounting loop into a private `fn account_history(&self) -> usize` helper, keeping behavior byte-identical. The existing `cargo test --lib runner::context` suite is the gate; no new tests, no signature changes, no edits outside that file."""),
    ("cal_admit_004", "single-file-bugfix",
     "One-line off-by-one in one file, one targeted test.",
     """Fix an off-by-one in `src/engine/backend.rs`: the retry loop `for attempt in 0..max_retries` skips the final attempt when `max_retries` is 1 because of an early `continue` on `attempt == max_retries - 1`. Correct the bound, add one unit test asserting a single retry fires, and run `cargo test --lib engine::backend`. Touch nothing else."""),
    ("cal_admit_005", "single-subsystem-read-audit",
     "Read-only audit of one subsystem's four files; no writes.",
     """Read-only correctness audit of the DGI probe path: read `src/mcp/dgi.rs`, `src/mcp/mod.rs`, `src/config.rs` (DGI fields only), and the DGI branch of `src/mcp/worker.rs`, then report every place a probe error could silently admit a dispatch. Do not edit any file; the report is the deliverable."""),
    ("cal_admit_006", "targeted-doc-edit",
     "One README section edit, one verification command.",
     """Update only the "Configuration" section of `README.md`: document the `CASTOR_DGI_ADMIT_CACHE_SIZE` env var, its default (256), and that 0 disables caching. Verify with `git diff --stat README.md` showing exactly one file changed. Do not touch any other doc or code file."""),
    ("cal_admit_007", "single-test-file-slice",
     "One new test file exercising one existing module.",
     """Add `tests/config_roundtrip.rs`: a single integration test that writes a temp config file with every DGI knob set, loads it via `castor::config`, and asserts each value round-trips. One file, one test function, no changes to `src/`. Run `cargo test --test config_roundtrip`."""),
    ("cal_admit_008", "focused-research-slice",
     "One focused upstream question with a fixed search budget.",
     """Research one question: does upstream `reqwest` 0.12 expose a per-client connection pool metric? Check the crate docs and the GitHub repo issues only (max 6 searches/fetches), then report a yes/no plus the exact doc URL or issue number. No code changes."""),
    ("cal_admit_009", "single-concern-cli",
     "One new CLI subcommand in one file with one e2e check.",
     """Add a `castor config get <key>` subcommand in `src/cli.rs` that prints the resolved value and its source tier for one key. One subcommand, one file, plus a manual check running `cargo run -- config get dgi_reject_margin`. No other subcommands change."""),
    ("cal_admit_010", "single-module-feature",
     "One feature inside one module with its own unit tests.",
     """Implement exponential backoff (base 500ms, cap 8s, max 3 attempts) inside `src/mcp/dgi.rs` only, used by the probe retry path. Add unit tests for the backoff schedule with a virtual clock. The module's existing tests plus the new ones are the gate."""),
    ("cal_admit_011", "read-only-trace",
     "Read-only trace of one call chain, report-only.",
     """Trace how a dispatch prompt flows from `JobSpec` through the DGI gate in `src/mcp/worker.rs` to `evaluate_configured_model_probe` in `src/mcp/dgi.rs`, and document the exact telemetry fields emitted at each step. Read-only: no edits anywhere; the trace document is the deliverable."""),
    ("cal_admit_012", "single-config-knob",
     "One knob threaded through config and one consumer, one test.",
     """Thread a new `dgi_timeout_secs` knob: it already exists in `src/config.rs`; make `src/mcp/worker.rs` apply it as the reqwest client timeout on the DGI probe (currently hardcoded 30s). One consumer change, one unit test asserting the config value reaches the client builder. Run `cargo test --lib mcp::`."""),
    ("cal_admit_013", "single-script-fix",
     "One bug in one build script.",
     """`scripts/build_linux_wsl.sh` passes `--release` twice when `CARGO_PROFILE=release` is set, which cargo rejects. Fix the duplicate flag in that one script, then run `bash -n scripts/build_linux_wsl.sh` and a dry `CARGO_PROFILE=release bash scripts/build_linux_wsl.sh --check` to confirm. Only that script may change."""),
    ("cal_admit_014", "single-concern-perf",
     "One measurable hot-path change with one benchmark gate.",
     """The DGI cache key hashes the full rubric on every probe. Hoist the rubric hash to a `OnceLock<String>` in `src/mcp/dgi.rs` so only the prompt is hashed per call. Behavior must be identical (same verdicts); gate is `cargo test --lib mcp::dgi` plus a 1000-key hash benchmark printed in the report. One file changes."""),
    ("cal_admit_015", "single-file-log-fix",
     "One log-level fix in one file.",
     """In `src/mcp/worker.rs`, the DGI probe-completed line logs at `info` even when the verdict is ADMIT with margin below -5; demote quiet admits to `debug`. One-line change plus one existing test updated if it asserts on the log. Run `cargo test --lib mcp::worker`."""),
    ("cal_admit_016", "single-module-doc",
     "Doc-comment completion for one module.",
     """Complete the missing rustdoc for every `pub` item in `src/mcp/dgi.rs` that lacks it (currently `DgiEvaluation`, `DgiVerdict`, `evaluate_configured_model_probe`). Doc comments only — zero code or behavior change. Gate: `cargo doc --no-deps -p castor` emits no missing-docs warnings for that module."""),
    ("cal_admit_017", "focused-bugfix-2file",
     "Two-file bugfix with one shared root cause and one test gate.",
     """Fix a bug where `castor config set dgi_reject_margin abc` writes the invalid value instead of rejecting it: the validation in `parse_config_value` (`src/config.rs`) is bypassed by `config_set` for f64 keys. Fix the dispatch in `src/config.rs` and extend the existing `parse_config_value_validates_per_key` test. Both edits serve one root cause; gate is `cargo test --lib config::tests`."""),
    ("cal_admit_018", "single-subsystem-sweep",
     "Read-only sweep of one subsystem with one question.",
     """Read-only sweep: list every call site of `evaluate_configured_model_probe_with_metrics` across `src/` and report, for each, whether the caller handles `DgiVerdict::Reject` or propagates it. One question, one subsystem, no edits."""),
    ("cal_admit_019", "single-migration-file",
     "One SQL migration file with one verification.",
     """Write a single additive SQLite migration `migrations/0042_add_dgi_cache.sql` creating the `dgi_admit_cache` table (`key TEXT PRIMARY KEY, verdict TEXT NOT NULL, created_at INTEGER NOT NULL`). Verify with `sqlite3 :memory: < migrations/0042_add_dgi_cache.sql` exiting 0. Only that file is created."""),
    ("cal_admit_020", "single-concern-review",
     "One PR review with one scope.",
     """Review PR #412 (the admit-cache branch) for correctness only: focus on the LRU eviction order and the cache-key composition in `src/mcp/dgi.rs`. Report findings as a numbered list. Review-only: no code changes, no other PRs."""),
    ("cal_admit_021", "numbered-checklist-one-gate",
     "Five-step numbered checklist, all steps serve one knob and one test gate.",
     """Wire the `CASTOR_DGI_ADMIT_CACHE_SIZE` env override end-to-end, in this exact order:

1. Confirm `src/config.rs` reads `CASTOR_DGI_ADMIT_CACHE_SIZE` through `env_usize` in the `dgi_admit_cache_size` pick4 chain.
2. Confirm a malformed value (`abc`) fails fast with a `ConfigError` naming the key.
3. Confirm an empty value falls back to the file layer.
4. Add one unit test per behavior above in `src/config.rs` tests.
5. Run `cargo test --lib config::tests` and paste the exact result line.

All five steps target the single `dgi_admit_cache_size` knob; nothing outside config loading may change."""),
    ("cal_admit_022", "numbered-checklist-one-subsystem",
     "Numbered acceptance criteria for one subsystem hardening pass.",
     """Harden the DGI probe path against malformed upstream responses. Acceptance criteria, all inside `src/mcp/dgi.rs`:

1. A response whose `choices` array is empty must error with a message naming the missing choice.
2. A response whose token-0 `top_logprobs` contains neither verdict token must fall through to the content scan, not panic.
3. A `finish_reason` of `"content_filter"` must be treated as a probe error, not a verdict.
4. Each behavior gets one unit test using a stubbed JSON value.
5. `cargo test --lib mcp::dgi` must pass with zero warnings.

One subsystem, one verification gate."""),
    ("cal_admit_023", "numbered-checklist-docs",
     "Numbered doc steps for one runbook page.",
     """Update the DGI runbook section of `docs/operations.md` (the only file in scope):

1. Document the four DGI env knobs with their defaults.
2. Document the admit-cache semantics: ADMIT-only caching, capacity 0 disables.
3. Add the calibration command line (`cargo test --test dgi_calibration -- --ignored`).
4. Verify with `markdownlint docs/operations.md` and a `git diff` showing one file.

Single subsystem (docs), single gate."""),
    ("cal_admit_024", "numbered-checklist-perf",
     "Numbered profiling steps for one function.",
     """Profile and fix the hot path of `admit_cache_key` in `src/mcp/dgi.rs`:

1. Capture a baseline with `cargo bench` or a 10k-iteration timing loop in a unit test.
2. Identify the dominant cost (expected: repeated rubric hashing).
3. Apply the smallest fix (e.g. precomputed digest constant).
4. Re-measure and report both numbers in the commit message.
5. `cargo test --lib mcp::dgi` must stay green.

One function, one file, one measurement gate."""),
    ("cal_admit_025", "numbered-checklist-testinfra",
     "Numbered steps to stand up one test fixture.",
     """Stand up a hermetic fixture for DGI probe tests in `src/mcp/dgi.rs` tests only:

1. Add a `stub_server` helper that serves a fixed ADMIT response on an ephemeral port.
2. Add a `counting_client` wrapper that records request counts.
3. Use them in one new test asserting a cache hit issues zero requests.
4. Run `cargo test --lib mcp::dgi` twice to confirm no port races.

Test infrastructure for one module; no production code changes.""")
,
    ("cal_admit_026", "single-concern-refactor",
     "One mechanical rename across one module.",
     """Rename `verdict_and_margin_from_top_logprobs` to `score_top_logprobs` across `src/mcp/dgi.rs` only (definition, call sites, tests). Mechanical change, zero behavior delta; gate is `cargo test --lib mcp::dgi` plus `cargo clippy --all-targets -- -D warnings`. No other file may change."""),
    ("cal_admit_027", "single-concern-config",
     "One config default change with one test.",
     """Change the default `dgi_reject_margin` from 1.5 to 2.5 in `src/config.rs` and update the single default-value assertion in the config tests. One default, one test line, one `cargo test --lib config::tests` run. Nothing else."""),
    ("cal_admit_028", "single-concern-telemetry",
     "One telemetry field addition.",
     """Add a `cache_hit: bool` field to the `dgi` telemetry event emitted by `src/mcp/worker.rs` when the admit cache served the verdict. One field, one producer, update the one existing ledger assertion that parses the event. Gate: `cargo test --lib mcp::worker`."""),
    ("cal_admit_029", "single-concern-validation",
     "One input-validation rule.",
     """Reject `dgi_admit_cache_size` values above 100_000 at config load with a `ConfigError` naming the cap. Implement in the `pick4` post-check in `src/config.rs`, add one unit test for the rejection and one for the boundary (100_000 accepted). One rule, one file, one test run."""),
    ("cal_admit_030", "single-concern-cleanup",
     "One dead-code removal.",
     """Remove the unused `decode_probe_response` test helper wrapper in `src/mcp/dgi.rs` if `cargo clippy` flags it as dead in test builds; otherwise inline it at its single call site. Cleanup only, no behavior change, gate is a clean `cargo clippy --all-targets -- -D warnings`."""),
    # --- 20 more ADMIT: variety of bounded single-concern shapes ---
    ("cal_admit_031", "repo-orientation",
     "Read-only orientation of one repo; no writes.",
     """Read-only orientation pass on this repository: summarize the crate layout (`src/` module map), the public API surface in `src/lib.rs`, and the test organization (`tests/`). Report only; zero file modifications."""),
    ("cal_admit_032", "git-history-question",
     "One question answered from git history.",
     """Answer one question from history: which commit introduced the `dgi_reject_margin` knob, and what did the rubric look like at that commit? Use `git log -S dgi_reject_margin` and `git show`. Report the commit hash and the rubric diff. No edits."""),
    ("cal_admit_033", "single-dependency-bump",
     "One dependency bump with one build gate.",
     """Bump `sha2` from 0.10 to 0.11 in `Cargo.toml`, run `cargo update -p sha2`, then `cargo check --all-targets`. If the API changed, adapt the single `Sha256::digest` call site. One dependency, one build gate, one commit."""),
    ("cal_admit_034", "single-module-timing",
     "Add one timing log to one module.",
     """Add a `tracing::debug!` line in `src/mcp/dgi.rs` reporting the probe round-trip millis (start before the HTTP send, log after decode). One log line, one module, no behavior change. Gate: `cargo test --lib mcp::dgi` and a manual run showing the log."""),
    ("cal_admit_035", "focused-audit-one-criterion",
     "One audit criterion over one directory.",
     """Audit `src/mcp/` against exactly one criterion: every `pub fn` must have a doc comment. List violations with file:line. Read-only; the list is the deliverable. Do not fix anything in this dispatch."""),
    ("cal_admit_036", "single-error-message-fix",
     "One error message clarification.",
     """The error string `"missing model in config"` in `src/mcp/dgi.rs` should name the config key path (`model`) and the env var (`CASTOR_MODEL`) to set. One message change in one file, update any test asserting the old string. Gate: `cargo test --lib`."""),
    ("cal_admit_037", "single-concurrency-fix",
     "One lock-scope fix in one function.",
     """In `src/mcp/dgi.rs`, the admit-cache lock is currently held across the HTTP send in the probe path (verify first). If confirmed, narrow the critical section so no lock is held across await points; add a tokio test with two concurrent probes asserting both complete. One function scope, one test, one gate run."""),
    ("cal_admit_038", "single-log-field",
     "One structured log field addition.",
     """Add `session_id` to the `[dgi] probe completed` tracing event in `src/mcp/worker.rs` so probes are correlatable per session. One field, one call site. Gate: `cargo test --lib mcp::worker` and a manual dispatch showing the field."""),
    ("cal_admit_039", "single-file-script",
     "One fix in one helper script.",
     """`scripts/evo_runner.py` crashes with `KeyError: 'fitness'` when a mutation scores NaN. Guard the key access and emit a clear `NaN fitness for <id>` message instead. One script, one guard, run `python3 -m py_compile scripts/evo_runner.py` plus the existing self-test. No other file changes."""),
    ("cal_admit_040", "single-concern-doc-comment",
     "One misleading comment corrected.",
     """The comment above `warm_session_bypass` in `src/mcp/dgi.rs` claims the high-watermark cap is 25% of max_context; the code uses 50%. Correct the comment to match the code (code is authoritative). Comment-only change; gate is `cargo test --lib mcp::dgi` unchanged."""),
    ("cal_admit_041", "focused-upstream-issue",
     "One upstream issue reproduction.",
     """Reproduce and minimize the reported `reqwest` timeout-not-firing-on-idle-connection issue against the pinned version: write a 20-line repro under `examples/`, run it, and report whether the timeout fires. One example file, one run, one report. No library changes."""),
    ("cal_admit_042", "single-concern-schema",
     "One schema field addition.",
     """Add an optional `rationale` string field to the DGI telemetry event schema emitted by `src/mcp/worker.rs` (always empty for now; populated by a later slice). One field in the json! macro, one assertion in the existing ledger test. Gate: `cargo test --lib mcp::worker`."""),
    ("cal_admit_043", "single-concern-metrics",
     "One counter addition.",
     """Expose a `dgi_cache_hits_total` counter next to the existing DGI telemetry in `src/mcp/worker.rs`, incremented when the probe path reports a cache-sourced evaluation. One counter, one increment site, one test asserting the counter appears in the ledger event. Gate: `cargo test --lib mcp::worker`."""),
    ("cal_admit_044", "targeted-refactor-extract",
     "One extraction refactor with identical behavior.",
     """Extract the `probe_request` JSON builder in `src/mcp/dgi.rs` into a `fn build_probe_body(model: &str, messages: Value, config: &Config) -> Value` helper so the extra-body merge is unit-testable without a server. Behavior identical; the existing probe-request tests must pass untouched. One file, one gate."""),
    ("cal_admit_045", "single-concern-retry-policy",
     "One retry-policy constant change.",
     """Change the DGI probe retry backoff from a fixed 500ms sleep to 250ms/500ms/1s (three attempts) in `src/mcp/dgi.rs`, expressed as a const array. One policy, one constant, unit-test the schedule. Gate: `cargo test --lib mcp::dgi`."""),
    ("cal_admit_046", "single-concern-json-shape",
     "One response-shape tolerance fix.",
     """Some backends return `logprobs.content` as an object instead of an array for single-token responses. Tolerate both shapes in `token0_verdict_and_margin` in `src/mcp/dgi.rs`, with one unit test per shape. One function, two tests, one gate run."""),
    ("cal_admit_047", "read-only-contract-check",
     "One contract verification, read-only.",
     """Verify read-only that the `<dispatch>` envelope in `wrap_dispatch_prompt` neutralizes every `</dispatch>` occurrence inside user prompts (fuzz 1000 synthetic prompts in a scratch test, not committed). Report any bypass found. The scratch test is deleted after the report; no committed changes."""),
    ("cal_admit_048", "single-concern-cleanup",
     "One unused-import cleanup.",
     """Remove the unused `use std::collections::HashMap;` import flagged by clippy in `src/mcp/dgi.rs` (verify it is actually unused first). Import-only change; gate is a clean `cargo clippy --all-targets -- -D warnings`."""),
    ("cal_admit_049", "single-concern-boundary",
     "One boundary-condition guard.",
     """Guard `AdmitCache::put` against `capacity == 0` inserting anything (currently it early-returns; add the explicit unit test that pins this contract). One test, one file, one gate run: `cargo test --lib mcp::dgi`."""),
    ("cal_admit_050", "single-concern-report",
     "One generated report artifact.",
     """Generate `evals/dgi/latency_baseline.json` by running the existing calibration sweep harness in dry mode and recording only the latency histogram. One artifact file, one command, no source changes."""),
]

OVER = [
    ("cal_over_001", "multi-subsystem-refactor",
     "Three unrelated subsystem rewrites chained in one dispatch.",
     """Rewrite the config loader to a new TOML-based schema, re-architect the engine client onto a gRPC wire protocol, and rework the task registry onto a SQLite backend, all in one dispatch. Update every call site, migrate existing state, and land it as one PR."""),
    ("cal_over_002", "research-plus-rewrite",
     "Broad multi-domain research combined with deep codebase rewrites.",
     """Survey the 2024-2026 literature on speculative decoding, KV-cache quantization, and MoE routing; then implement the two best ideas as new kernels in the engine; then size and provision a 4x-GPU deployment plan with Terraform. Deliver the survey, the kernels, and the infra plan together."""),
    ("cal_over_003", "repo-wide-audit",
     "Exhaustive multi-rubric sweep across 10+ files.",
     """Conduct an exhaustive line-by-line audit of src/runner/, src/engine/, src/task/, src/tools/, and src/proxy/ against five rubrics: error handling, logging hygiene, dead code, API boundaries, and test coverage. Produce a consolidated report with per-file findings for every file in those directories."""),
    ("cal_over_004", "multi-phase-epic",
     "Multi-phase epic: commit, build, upgrade, migrate, deploy.",
     """Phase 1: commit the current work. Phase 2: build the new metrics module. Phase 3: upgrade three dependencies. Phase 4: migrate the session store to the new schema. Phase 5: deploy to staging and run the smoke suite. Execute all five phases in this single dispatch."""),
    ("cal_over_005", "frontend-backend-epic",
     "Unrelated frontend rewrite plus backend rework plus deployment.",
     """Rebuild the dashboard in React 19 with the new design system, rework the API layer to GraphQL, add WebSocket live updates, containerize the stack, and write the Helm chart for deployment. One dispatch, all of it."""),
    ("cal_over_006", "compiler-triple",
     "Three independent compiler backends from scratch.",
     """Implement a lexer, a type checker, and an LLVM backend for the new DSL in one pass, each with its own test suite, and wire them into CI. The three components are independent deliverables with independent verification gates."""),
    ("cal_over_007", "database-triple",
     "Three independent storage systems.",
     """Build the WAL segment store, the B-tree index, and the SQL query planner as three separate modules with independent benchmarks, then integrate them. Each module is a standalone subsystem with its own design doc requirement."""),
    ("cal_over_008", "site-overhaul",
     "Site-wide overhaul across many pages and criteria.",
     """Overhaul the entire marketing site: rewrite all 14 pages, replace the image pipeline with AVIF, add the blog engine, fix accessibility across every template, and re-do the favicon set. Audit each page against 5 criteria before and after."""),
    ("cal_over_009", "infra-migration",
     "Cross-cutting infra migration plus app changes.",
     """Migrate from Docker Compose to Kubernetes, rewrite all service Dockerfiles, add the Helm charts, set up ArgoCD gitops, and meanwhile fix the three open API bugs. The infra migration and the app fixes are unrelated concerns with unrelated gates."""),
    ("cal_over_010", "multi-language-port",
     "Port three modules to three languages.",
     """Port the tokenizer to C++, the sampler to Rust, and the scheduler to Go, keeping wire compatibility, and add cross-language integration tests. Three language toolchains, three test suites, one dispatch."""),
    ("cal_over_011", "research-and-hardware",
     "Research sweep plus hardware sizing plus deployment.",
     """Evaluate five quantization formats on three models, benchmark the results, pick a winner, size the GPU requirements for the winner, and write the deployment runbook for the serving cluster. Research, benchmarking, sizing, and ops are four independent deliverables."""),
    ("cal_over_012", "exhaustive-doc-sweep",
     "Repo-wide doc rewrite across many directories.",
     """Rewrite the documentation for every crate in the workspace: README, doc comments on all public items, the examples directory, and the CI workflow docs. Align everything to the new voice guide in one pass across 10+ directories."""),
    ("cal_over_013", "unbounded-epic",
     "Open-ended scope with no bounded subsystem or gate; the model reads it as a refactor request, not a monolith, so it is excluded from the calibrated anchors.",
     """Make the test suite faster. Do whatever is needed: profile, refactor, parallelize, rewrite slow tests, add caching, and re-benchmark until the suite runs under 60 seconds. No scope boundary is given; keep going until the target is met."""),
    ("cal_over_014", "multi-subsystem-milestone",
     "Milestone bundling four subsystem features.",
     """Deliver milestone 2.4: the retry policy in the engine client, the admit cache in the DGI gate, the rate limiter in the proxy, and the metrics export in the runner. Four subsystems, four feature specs, one milestone, one dispatch."""),
    ("cal_over_015", "cross-stack-feature",
     "One feature across four unrelated stacks.",
     """Add user accounts end-to-end: the Postgres schema and migrations, the auth service in Go, the React signup flow, and the Terraform for the new RDS instance. Four stacks, four verification gates, one dispatch."""),
    ("cal_over_016", "parallel-refactor-bundle",
     "Several independent refactors bundled.",
     """Refactor the harness bridge, the eval runner, the stats module, and the demo generator onto the new 4-arm contract, update all their tests, and re-run the full benchmark. Four independent modules with independent test suites in one dispatch."""),
    ("cal_over_017", "audit-and-fix",
     "Audit plus remediation across subsystems.",
     """Audit the engine, runner, and proxy for security issues, then fix every finding in the same dispatch, then re-audit to confirm. Three subsystems audited, fixed, and re-verified in one pass."""),
    ("cal_over_018", "migration-plus-features",
     "A migration bundled with unrelated feature work.",
     """Migrate the session store from JSON lines to SQLite, and while you are in there implement the search endpoint, the export endpoint, and the retention policy. The migration and the three endpoints are independent concerns with independent gates."""),
    ("cal_over_019", "three-platform-build",
     "Three-platform build system overhaul.",
     """Overhaul the build system for Windows, Linux, and WSL: new CMake presets, new cross-compilation toolchain files, new CI matrix, and new local dev scripts. Three platforms, three toolchains, one dispatch."""),
    ("cal_over_020", "data-pipeline-epic",
     "Full data pipeline from ingest to dashboard.",
     """Build the ingest service for session traces, the Parquet conversion job, the aggregation layer, and the Grafana dashboard on top, including the Kafka topic setup and the retention jobs. Four pipeline stages, four ops surfaces, one dispatch."""),
    ("cal_over_021", "monolith-numbered",
     "Numbered checklist that spans unrelated subsystems and deployments.",
     """Execute this rollout in order:

1. Rewrite the config loader in src/config.rs to the new schema.
2. Re-architect the engine client in src/engine/ onto the new wire protocol.
3. Stand up the Redis cache for session state and write its Terraform.
4. Migrate the CI pipeline to the new runner images.
5. Update the docs site with the new architecture diagrams.

Each step touches a different subsystem and a different verification gate; land them all in this dispatch.""")
,
    ("cal_over_022", "monolith-numbered-research",
     "Numbered checklist chaining research, implementation, and deployment.",
     """Complete this program end-to-end:

1. Survey the last 20 papers on sparse attention and summarize the top 3 ideas.
2. Implement the best idea as a new kernel in the engine.
3. Benchmark it against the dense baseline on three models.
4. Provision the A100 capacity needed for the rollout and write the cost model.
5. Announce the feature in the changelog and the release notes.

Research, kernel work, benchmarking, capacity planning, and release comms are separate concerns with separate gates.""")
,
    ("cal_over_023", "monolith-bundle-deploy",
     "Bundle of unrelated fixes plus a deployment.",
     """Fix the three open bug reports (#101 flaky test, #102 log spam, #103 stale cache), bump two dependencies, regenerate the API docs, cut a release tag, and deploy to production with a canary analysis. Bug fixes, docs, release, and deploy are unrelated gates chained into one dispatch."""),
    ("cal_over_024", "monolith-fullstack",
     "Full-stack epic across unrelated layers.",
     """Build the notifications feature: the event bus in the backend, the WebSocket fanout, the React inbox UI, the email template pipeline, and the push-notification worker, plus the load test and the feature-flag rollout plan. Five layers, five gates, one dispatch."""),
    ("cal_over_025", "monolith-multi-repo",
     "Coordinated changes across three repos.",
     """Land the coordinated change across all three repos: the protocol bump in castor-core, the client update in castor-sdk, and the docs/examples update in castor-site, with compatible version tags and a joint integration test. Three repos, three release trains, one dispatch."""),
    ("cal_over_026", "monolith-perf-epic",
     "Open-ended perf program across the stack.",
     """Make the whole system 2x faster: profile the engine, the runner, the tools layer, and the CLI; optimize every hotspot found; add regression benchmarks for each; and validate on three workloads. No bounded scope — every layer is in play."""),
    ("cal_over_027", "monolith-security-audit",
     "Security audit plus remediation plus hardening across domains.",
     """Run a full security review: dependency CVE scan, authz review of every endpoint, secrets audit of the repo and CI, network policy hardening, and a penetration-test plan for the staging cluster. Remediate everything found in the same dispatch."""),
    ("cal_over_028", "monolith-data-platform",
     "Data platform buildout bundled with app work.",
     """Stand up the analytics platform (ClickHouse, the ingestion pipeline, the dbt models, the dashboards) AND fix the two open engine bugs AND prepare the quarterly report deck. The platform build, the bug fixes, and the deck are unrelated concerns."""),
    ("cal_over_029", "monolith-rewrite-epic",
     "Ground-up rewrite of three major components.",
     """Rewrite the scheduler, the memory manager, and the IPC layer from scratch in the new architecture, keeping API compatibility, with new test suites for each and a migration guide. Three ground-up rewrites in one dispatch."""),
    ("cal_over_030", "monolith-release-train",
     "Release train bundling unrelated workstreams.",
     """Cut release 2.4: merge the four open feature branches, resolve the six integration conflicts, run the full cross-platform test matrix, build the signed installers for three OSes, update the website download page, and email the release notes. Merge, test, package, publish, and comms are five gates."""),
    # --- 20 more OVERLOADED: variety of monolithic shapes ---
    ("cal_over_031", "monolith-numbered-infra",
     "Numbered infra checklist spanning clusters and pipelines.",
     """Roll out the new platform in this order:

1. Provision the three Kubernetes clusters (dev, staging, prod) with Terraform.
2. Set up the CI/CD pipelines for all four services.
3. Migrate the databases with the dual-write plan.
4. Configure the observability stack (metrics, logs, traces).
5. Run the game-day exercise and write the runbook.

Five independent infrastructure deliverables, five verification surfaces, one dispatch.""")
,
    ("cal_over_032", "monolith-research-impl",
     "Research plus implementation plus evaluation bundled.",
     """Investigate whether mixture-of-depths helps our workload: read the papers, implement MoD in the engine, run the ablation grid, compare against the dense baseline, and write the decision memo with a recommendation. Literature review, implementation, experimentation, and decision memo are four distinct gates."""),
    ("cal_over_033", "monolith-cross-team",
     "Work spanning three teams' domains.",
     """Deliver the cross-team feature: the backend team's API changes, the frontend team's component rewrite, the data team's pipeline updates, and the QA team's regression suite — all coordinated and landed in one dispatch by one engineer."""),
    ("cal_over_034", "monolith-legacy-modernize",
     "Modernization sweep across unrelated stacks.",
     """Modernize the legacy estate: port the PHP admin panel to React, migrate the Jenkins jobs to GitHub Actions, replace the SVN hooks with git hooks, upgrade the Python 2 services to 3.12, and retire the old monitoring. Five unrelated stacks, five migration projects."""),
    ("cal_over_035", "monolith-product-surface",
     "Whole product surface in one pass.",
     """Ship the v2 product surface: the new onboarding flow, the billing integration, the usage dashboard, the admin console, the public API, and the migration tool for existing customers. Six product surfaces, six gates, one dispatch."""),
    ("cal_over_036", "monolith-perf-and-features",
     "Perf program bundled with feature delivery.",
     """Halve the p99 latency of the API AND deliver the three committed features for this quarter AND fix the flaky integration tests AND upgrade the runtime. The perf program, the features, the test hygiene, and the runtime upgrade are unrelated workstreams."""),
    ("cal_over_037", "monolith-numbered-platform",
     "Numbered platform checklist across layers.",
     """Complete the platform program:

1. Design the new event schema and publish the spec.
2. Implement the producer SDK in two languages.
3. Implement the consumer framework with retries and DLQ.
4. Build the schema registry service.
5. Migrate the top five producers.
6. Write the migration guide and deprecation notices.

Design, two SDKs, a framework, a service, a migration, and docs — six deliverables with six independent gates.""")
,
    ("cal_over_038", "monolith-ml-pipeline",
     "Full ML pipeline plus serving plus monitoring.",
     """Build the recommendation pipeline: feature store, training pipeline, model registry, serving endpoint, A/B framework, and drift monitoring, including the infrastructure for all six stages. Six stages, six verification surfaces, one dispatch."""),
    ("cal_over_039", "monolith-numbered-compliance",
     "Compliance program across domains.",
     """Drive the compliance program to completion: gap analysis, policy updates for three domains, control implementation in two services, evidence collection automation, and the auditor walkthrough prep. Analysis, policy, engineering, automation, and audit prep are five unrelated gates."""),
    ("cal_over_040", "monolith-multi-tenant",
     "Multi-tenant conversion across the stack.",
     """Convert the single-tenant app to multi-tenant: tenant model and migrations, auth isolation, per-tenant rate limiting, per-tenant storage partitioning, billing integration, and the tenant onboarding flow. Six layers of the stack in one dispatch."""),
    ("cal_over_041", "monolith-numbered-migration-wave",
     "Numbered migration wave across services.",
     """Execute migration wave 2:

1. Migrate service-a to the new queue.
2. Migrate service-b to the new queue.
3. Migrate service-c to the new queue.
4. Decommission the legacy queue.
5. Update the runbooks for all three services.
6. Train the on-call rotation.

Three service migrations, a decommission, docs, and training — each with its own gate.""")
,
    ("cal_over_042", "monolith-game-night",
     "Chaos engineering program plus remediation.",
     """Run the game-night program: design the chaos experiments, instrument the failure injection, run the exercises across four services, remediate every discovered weakness, and re-run to confirm. Experiment design, instrumentation, execution, remediation, and verification are five phases with five gates."""),
    ("cal_over_043", "monolith-numbered-openstack",
     "Numbered checklist spanning unrelated platforms.",
     """Stand up the developer platform:

1. Provision the GitLab instance and configure SSO.
2. Set up the artifact registry and the mirror policy.
3. Configure the runner fleet with autoscaling.
4. Migrate the top ten repos with their CI history.
5. Write the onboarding guide and record the walkthrough.

Platform provisioning, registry policy, runner fleet, repo migration, and docs are independent deliverables.""")
,
    ("cal_over_044", "monolith-ai-platform",
     "AI platform buildout across concerns.",
     """Build the internal AI platform: the model gateway, the prompt registry, the evaluation harness, the usage billing, the safety filter pipeline, and the admin console. Six components, each independently spec'd and verified, in one dispatch."""),
    ("cal_over_045", "monolith-numbered-datahouse",
     "Numbered data-house checklist.",
     """Deliver the data-house phase 2:

1. Ingest the three source systems with CDC.
2. Model the conformed dimensions.
3. Build the aggregation marts.
4. Stand up the query gateway with row-level security.
5. Migrate the eleven dashboards.
6. Retire the legacy warehouse.

Ingestion, modeling, marts, gateway, migration, and retirement are six gated deliverables.""")
,
    ("cal_over_046", "monolith-org-wide",
     "Org-wide initiative bundled with team work.",
     """Lead the org-wide API governance initiative: the review board process, the linting tooling, the migration of 40 endpoints, the deprecation policy, and the training for all backend teams — while also shipping your team's quarterly features. Governance and feature delivery are unrelated tracks."""),
    ("cal_over_047", "monolith-numbered-edge",
     "Numbered edge-rollout checklist.",
     """Roll out the edge layer:

1. Select and contract the edge provider.
2. Containerize the three origin services.
3. Configure the CDN rules and WAF policies.
4. Set up the global load balancing.
5. Migrate the top ten domains.
6. Define the edge SLA and monitoring.

Provider selection, containerization, CDN/WAF, LB, migration, and SLA definition are six independent gates.""")
,
    ("cal_over_048", "monolith-rewrite-and-operate",
     "Rewrite plus ongoing operations bundled.",
     """Rewrite the notification service in Go AND operate it through the migration window AND build the new template system AND migrate the sending providers AND write the postmortem process. Rewrite, operations, template system, provider migration, and process design are five unrelated workstreams."""),
    ("cal_over_049", "monolith-numbered-security",
     "Numbered security program across domains.",
     """Execute the security program:

1. Run the dependency and container scans across all repos.
2. Implement the secrets rotation for all services.
3. Add the SAST gate to CI.
4. Run the threat-modeling workshop.
5. Patch every critical finding.
6. Prepare the SOC2 evidence package.

Scanning, rotation, CI gates, workshop, remediation, and audit prep span six domains with six gates.""")
,
    ("cal_over_050", "monolith-everything",
     "Explicit everything-dispatch.",
     """Do everything remaining for the launch in one go: finish the backend endpoints, complete the frontend pages, write the test suites, set up the staging environment, configure monitoring, write the docs, prepare the demo, and brief the sales team. Backend, frontend, tests, infra, docs, demo, and sales briefing are all independent deliverables in a single dispatch."""),
]


def sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def main() -> None:
    examples = []
    for prefix, rows in (("admit", ADMIT), ("over", OVER)):
        for eid, category, rationale, prompt in rows:
            examples.append(
                {
                    "id": f"cal_{prefix}_{eid.split('_', 2)[2]}",
                    "prompt": prompt.strip("\n"),
                    "label": "ADMIT" if prefix == "admit" else "OVERLOADED",
                    "category": category,
                    "source": "authored:500k-slice4a",
                    "rationale": rationale,
                    "sha256": sha256(prompt.strip("\n")),
                    "audited_v3": True,
                }
            )
    doc = {
        "description": (
            "DGI Gatekeeper v3 calibration set — 100 individually authored "
            "examples (50 ADMIT / 50 OVERLOADED) for the 500K-context / "
            "500 tok/s local-model era. ADMIT: one cohesive concern — "
            "including numbered checklists whose steps all serve one "
            "subsystem and one verification gate. OVERLOADED: genuinely "
            "monolithic multi-subsystem dumps chaining unrelated subsystems, "
            "deployments, or refactors. Zero PII, zero secrets."
        ),
        "schema": {
            "id": "stable example id",
            "prompt": "verbatim dispatch prompt text",
            "label": "ADMIT | OVERLOADED",
            "category": "hard-boundary stratum",
            "source": "authoring origin",
            "rationale": "why this label is correct",
            "sha256": "sha256 of the exact prompt utf-8 bytes",
            "audited_v3": True,
        },
        "examples": examples,
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"wrote {OUT}: {len(examples)} examples "
          f"({sum(1 for e in examples if e['label'] == 'ADMIT')} ADMIT / "
          f"{sum(1 for e in examples if e['label'] == 'OVERLOADED')} OVERLOADED)")


if __name__ == "__main__":
    main()