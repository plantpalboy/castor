# Security Policy

**Castor** is a local-first MCP coding harness: a cloud peer plans, reviews, and
architecture-decides while a sandboxed local coworker executes the work.

This document describes how to report a security vulnerability in Castor
responsibly, what we consider in-scope, and how we handle reports.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| Latest `main` / latest release | Yes |
| Previous release | Case-by-case (we will advise) |
| Anything older | No |

Please report vulnerabilities against the **latest release** or `main`. If you
believe an older version is affected, note it in your report and we will
assess backporting.

## Workspace Containment

Castor enforces zero-trust containment at every tool boundary:

| Stage | Mechanism | What it blocks |
|---|---|---|
| **1. Path normalizer** | Canonical path resolution & device namespace neutralization | `../../etc/passwd`, `C:\`, `NUL`, `CON` |
| **2. Realpath anchor** | Symlink traversal audit & workspace boundary guard (`refuse_out_of_tree`) | Symlink escapes, out-of-workspace writes, system directories |
| **3. Command filter** | Lexical shell command scanner & signature blocks (`src/tools/shell/`) | `rm -rf /`, `format`, `dd`, fork bombs, `mkfs`, shell injection bypasses |
| **4. AST syntax gate** | Structural syntax parser validation for `write_file` and `edit_file` before disk commit (`[feature: ast]`) | In-memory rollback on syntax error across Rust, TS, JS, Python, JSON |

### Shell sandbox (native Windows + native POSIX)

- **Process-tree kill**: Windows Job Objects on Windows; POSIX process-group/tree kill
  on Linux/macOS.
- **Bounded pipe drain**: normal-exit output is drained for at most 2 s so a
  pipe-holding grandchild can never stall the task.
- **Detachment refusal**: `nohup`, `setsid`, and `disown` are refused when they appear
  in command position (wrapper and argument positions are unaffected), so no detached
  process can outlive the task that spawned it.

### Per-OS confinement

Every sandboxed child additionally runs under an OS-level confinement, configured
through `sandbox_level` (`strict` / `standard` [default] / `permissive`) and the
granular `sandbox_*` knobs tabled below. All levels scrub the child
environment (credentials removed unless listed in `sandbox_env_passthrough`), use
capability-rooted (`cap-std`) file access where the platform allows, and — for
codemode — install a CPython `sys.addaudithook` audit filter before any user code
runs.

### Sandbox knobs

Each knob is set in `~/.castor/config.json` or through the matching
`CASTOR_SANDBOX_*` environment variable.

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

| OS | Mechanism | What it enforces |
|---|---|---|
| **Linux** | Landlock LSM (ABI v7 requested; best-effort downgrade on older kernels) + pure-Rust `seccompiler` BPF filter | Filesystem access allow-listed to the workspace, `.scratch/tmp`, listed `/dev` nodes, and `sandbox_extra_write_paths`; TCP/UDP network denial at the Landlock and seccomp layers (AF_UNIX exempt); `io_uring`, `ptrace`, and cross-process memory access denied. |
| **Windows** | Zero-elevation `CreateRestrictedToken(WRITE_RESTRICTED)` with a per-workspace capability SID (`S-1-32-…`, derived from SHA-256 of the canonical workspace path) + hardened Job Object (`KILL_ON_JOB_CLOSE`, active-process cap, UI restrictions) | Writes succeed only on directories carrying the workspace's inheritable capability ACE; no elevation or admin rights required. |
| **macOS** | `sandbox-exec` Seatbelt profile (default-allow base with explicit `(deny file-write*)` outside the workspace roots, `(deny network*)` when network is denied) | Filesystem writes confined to the workspace roots. |

**Honest boundaries.** Linux Landlock rules are allow-additive within the
workspace root — an obfuscated `bash` script cannot be statically analyzed, so
confinement holds at the kernel layer (paths, network, syscalls), not at the
semantic layer. Windows Tier-1 enforces OS-level write and UI/process
confinement without UAC or admin, but kernel network egress filtering is not
available at this tier — network denial on Windows is policy-level (env scrub,
codemode audit hook), not kernel-enforced; kernel network enforcement exists on
Linux (Landlock/seccomp) and macOS (Seatbelt). On Windows, when the filesystem
or token layer cannot be prepared, the child degrades to the hardened job only
and the degradation is reported (refused outright under
`sandbox_fail_closed: true`).

File edits in `fs.rs` use atomic fsync writes via `NamedTempFile` to prevent torn states.
Writes from `write_file` and `edit_file` pass the AST syntax gate, which rejects
unparseable output before it lands on disk.

The canonical specification of the containment pipeline is the local-audience
contract registry (`src/contracts/local.rs`, rendered by `castor contracts`).
To report a vulnerability, follow this document; never open a public issue.

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for a security vulnerability.**
Public issues are visible to everyone, including the people who would exploit
the flaw before a fix ships.

### Preferred: Private disclosure

1. **Email the maintainer** at [`security@usecastor.dev`](mailto:security@usecastor.dev),
   with the subject line **`[Security] <short description>`**.
2. Include, as far as you can safely provide:
   - A clear description of the vulnerability and its impact.
   - The affected component (e.g. zero-trust sandbox, shell hardening /
     command validator, path canonicalization, MCP server).
   - **Reproducible steps** or a minimal proof-of-concept.
   - The version / commit you tested against.
   - Any mitigation you discovered.
3. If you have a way to encrypt your report (e.g. PGP), please use it.
   We do not currently publish a PGP key; use the private channel in
   `CONTRIBUTING.md` or GitHub's private security advisory feature.

### What to include (and what to redact)

- **Include**: repro steps, error output, affected code paths, version.
- **Redact**: API keys, tokens, private keys, personal home-directory
  paths, and any other credentials. Castor is a *local-first* tool — your
  machine paths and keys are yours, not ours.

## What We Consider a Security Vulnerability

Castor is a **local-first, zero-trust** agent harness. The following are
in-scope and treated as security issues:

- **Sandbox escape** — a tool call, patch, or shell command writing or
  reading **outside** the project root that the zero-trust sandbox is
  supposed to contain (path traversal, symlink/junction escape, UNC path
  tricks, `..` sequences, null-byte injection).
- **Shell / command injection** — a user-controlled value breaking out of
  the shell-quoting / ERE-escaping in the shell executor.
- **Command-validator bypass** — a destructive or privileged command
  (e.g. `rm -rf /`, `powershell -Command …`, `cmd /c …`) that the
  hardening validator fails to block.
- **Credential / secret exposure** — a code path that writes an API key,
  token, or private key to a log, a committed file, or a world-readable
  location.
- **MCP server attack surface** — unauthenticated or
  mis-routed network endpoints, request-smuggling, or stdio-purity
  violations that let a client inject control traffic.
- **Supply-chain** — a dependency that introduces a known malicious or
  vulnerable package.

## What Is Out of Scope

- Behavior that is **documented** and intended (e.g. the harness
  executing the commands you, the operator, explicitly ask it to run).
- Issues that require **physical access** to your machine or a compromised
  / root account.
- Theoretical issues with no realistic attack path in a local-first
  deployment.
- Vulnerabilities in **upstream** projects (Rust, Cargo, vLLM, the LLM
  weights, `ast-grep`, `rmcp`) — please report those to the
  respective maintainers; we will coordinate if it affects Castor.

## Safe Harbor

We consider security research conducted in good faith to be authorized. If
you follow this disclosure policy — private reporting, no privacy violations,
no data destruction, no social engineering, no extortion, and no public
disclosure before a fix ships — we will not pursue legal action against you
for your research, and we will not initiate or support legal action against
anyone who does the same.

## Autonomous Execution & No-Warranty Disclaimer

Castor is an autonomous coding agent: it executes shell commands, reads and
writes files, and makes network requests on the operator's behalf, bounded by
the sandbox configuration described above. **The operator is responsible for**
the sandbox boundaries they choose, the credentials available in their
environment, and the review of outputs produced by the agent and its underlying
models. Castor is provided "AS IS", without warranty of any kind, under
AGPL-3.0-only §§ 15–16 (no warranty; no liability). See the [LICENSE](LICENSE).

## Our Commitments

- **Acknowledgement** within **3 business days** of receiving a valid
  report.
- **Triage** and a severity assessment within **7 calendar days**.
- **Fix** on a best-effort basis, prioritized by severity and exploitability.
  Critical / actively-exploitable issues are fast-tracked.
- **Credit** in the release notes, **if you want it** (we will never
  publish your name or contact details without explicit permission).
- **No public disclosure** of the vulnerability or the reporter's identity
  before a fix is available, unless required by law.

## Severity Guide

| Severity | Definition | Target Response |
| -------- | ---------- | --------------- |
| **Critical** | Sandbox escape, RCE, or credential theft reachable from a normal tool call. | Immediate / same-day |
| **High** | Validator bypass, over-kill of sibling processes, or a contained-but-real escape. | ≤ 7 days |
| **Medium** | Information disclosure, denial-of-service of the local engine, or a hardening gap with a narrow attack path. | ≤ 30 days |
| **Low** | Hardening improvements, defense-in-depth gaps, or issues requiring unusual preconditions. | Best-effort |

## If You Find a Vulnerability in a Dependency

Report it to the dependency's maintainer first, and let us know so we can
pin / patch on our side. We track dependencies via `Cargo.lock` and
`cargo audit` in CI.

---

**Thank you for helping keep Castor safe.** Responsible disclosure makes the
local-first, zero-trust model actually hold up in the wild.
