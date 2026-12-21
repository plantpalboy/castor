# AGENTS.md

Repository engineering rules for any LLM agent (or human) working inside this
repo. These are timeless invariants, not a changelog: state only what must
always be true here.

## Minimalism & build/disk hygiene

Perfection is achieved not when there is nothing left to add, but when there
is nothing left to remove.

- Prefer proven OSS crates over hand-rolled code: `ignore` / `grep-*` for
  search, `chrono` for time, `tempfile` for scratch, `content_inspector` for
  binary sniffing, and similarly established crates for anything solved
  elsewhere.
- Keep dependencies strictly scoped: enable only the `tokio` features actually
  used — never `"full"`.
- Keep `target/` lean and builds/links fast: `rust-lld` as the linker,
  `debug = "line-tables-only"`, and zero stray `.profraw`, scratch binaries,
  or dump files in the tree.

## Zero backward-compatibility shims

Never retain legacy parsers, dead parameter names, fallback branches, or
migration glue in production code. When a schema or format changes, migrate
old data once offline and delete the compat path in the same change. The
canonical schema is the only schema.

## Exact engine-only telemetry

Reported engine metrics must be exact, with an error margin under 0.1%:

- Never approximate or fabricate: no `chars/3` estimates, no client-TTFT
  prefill fallbacks, no wall-clock decode fallbacks, no blended historical
  averages.
- Use only exact engine-reported metrics: inline response timing blocks and
  standard `usage` fields.
- `castor trace` and `castor stats` / ROI output stay clean and
  disclaimer-free: if a metric cannot be measured exactly, it is not
  reported.

## Fast tests & non-blocking harness NFRs

- Unit tests are pure in-process, deterministic, and cross-platform
  (`#[cfg(windows)]` / `#[cfg(unix)]` where behavior differs).
- Tests are fast: virtual time (`start_paused = true`) or injectable short
  deadlines/backoffs. Never `std::env::current_exe()` in lib tests; never
  unbounded real `stdin` reads; never 2s+ dead-port SYN retries.
- Iterate on the exact failing test (`cargo test --lib <name>`,
  `pytest -k <name>`) instead of looping full suites; never `git stash`
  mid-task to probe HEAD.
- Harness hot paths must not bottleneck high-throughput local models:
  persistent file handles, off-critical-path disk writes, O(1) dedup,
  explicit loopback `connect_timeout`, parallel port probing, direct-spawn
  for simple commands, bounded sync-wait, and canonical `old_string` /
  `new_string` tool schemas.

## Present-state comments & minimal root docs

- Comments describe current invariants only. No tickets, audit notes,
  `TODO` / `FIXME` / `HACK`, or "old behavior" references — enforced by
  `contracts::tests::comments_carry_no_drift_markers`.
- Root docs stay minimal: `README.md`, `CONTRIBUTING.md`, `SECURITY.md`,
  `LICENSE-COMMERCIAL.md`, `AGENTS.md`, plus runtime `skills/*/SKILL.md`.
- Never use banned buzzwords (e.g. "microkernel").

## Verification & binary swap discipline

- Keep `cargo clippy --all-targets -- -D warnings` clean, the full unit +
  integration test suite green, and Linux/WSL2 green.
- Commit atomically on a dedicated branch.
- Live-swap the Windows binary via `scripts/dev_swap_binary.ps1`.