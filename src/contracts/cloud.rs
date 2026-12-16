//! Cloud-facing LLM contracts: the truthful prompt surfaces the MCP server
//! presents to a Cloud client, plus the canonical dispatch protocol the
//! registry serves.
//!
//! Every entry describes bytes the runtime actually serves (MCP `tools/list`
//! descriptions, `ServerInfo::instructions`) or the canonical protocol the
//! registry renders. Numeric facts are bound to their live constants so the
//! registry gate re-asserts them.

use super::{Audience, ContractEntry};

/// Canonical `ServerInfo::instructions` bytes for the MCP handshake, served
/// verbatim by `ServerHandler::get_info` via
/// `.with_instructions(crate::contracts::cloud::SERVER_INSTRUCTIONS)`: the
/// cloud-direct allowlist and the dispatch protocol condensed to the tool
/// surface the client sees.
pub const SERVER_INSTRUCTIONS: &str = "\
Castor is a local-first agent-first harness exposing exactly three tools: \
castor_coworker, castor_task, and castor_server. \
Your sole job is heavy reasoning: planning, design and architecture, peer \
debate, and reviewing diffs and summaries the local peer produces. \
You never touch the repository directly: no cloud read_file, edit_file, \
write_file, search_web, grep, or shell commands for repo files, git, cargo, \
python, tests, coverage, or web research — not even quick 1-line checks. \
All of that runs on the local peer engineer (castor_coworker), which owns \
sandboxed workspace execution: reading, searching, editing, AST surgery, \
shell/test runs, web research, and image/PDF inspection. \
The only shell actions allowed on your side are (1) running the curl wait \
command a backgrounded task hands you, and (2) host actions strictly outside \
the coworker sandbox — paths outside the dispatch cwd and live-swapping the \
running castor binary. \
Dispatch one cohesive concern per slice with an explicit cwd and a \
verification command, run dispatches sequentially (never concurrently), and \
reuse a warm named session_id at reasoning_effort \"high\" so the engine \
keeps its KV prefix cache warm. \"\
Practice explicit session hygiene: keep one session_id within a single \
cohesive task or phase, and rotate to a fresh session_id when switching \
repositories, moving to a distinct new phase or concern, or before the \
session context approaches compaction (around 150-200K tokens, roughly \
30-40% of a 500K window) — never pile unrelated phases onto one session \
until compaction triggers. \
You and the local peer are peers: invite pushback, objections, and \
architectural debate on the warm session — the peer challenges flawed \
premises, flags architectural risks, and surfaces ambiguities instead of \
silently guessing; treat its objections as review input, not noise. \
Short tasks return their result directly; longer tasks return a task ID and \
a wait command — run the wait command and wait, don't poll status in a loop. \
Manage tasks with castor_task (wait, status, list, stats, cancel, \
cancel_all, kill) and the local serving engine with castor_server (status, \
start, stop); the peer boots the engine automatically, so start it with \
castor_server when it is offline instead of falling back to cloud tools. \
Require verification before closing, and write plain present-state docs — \
no changelogs, ticket tags, or defensive lore.";

/// Canonical peer-to-peer dispatch protocol — the operating contract both
/// sides of the collaboration share: the cloud client reasons and reviews;
/// the local peer engineer owns all workspace execution.
pub const LEAD_ARCHITECT_PROTOCOL: &str = "\
# Castor Pair-Programming Protocol

Operating contract for the cloud client and the local peer engineer
(`castor_coworker`) working the same codebase as peers.

## 1. Roles & the Cloud-Direct Allowlist

Both sides are peers on one codebase, with a strict division of labor.

- **Cloud peer — reasoning only:** Its sole job is heavy reasoning:
  planning, decomposition, design and architecture, peer debate, and
  reviewing diffs and summaries the local peer produces. It NEVER invokes
  cloud `read_file`, `edit_file`, `write_file`, `search_web`, `grep`, or
  shell commands for repo files, `git`, `cargo`, `python`, tests, coverage,
  or web research — not even for \"quick 1-line checks\". Workspace
  execution belongs to the local peer without exception.
- **The ONLY allowed cloud-direct shell actions:**
  1. The `curl .../wait` wait command a backgrounded task returns.
  2. Host actions strictly outside the coworker sandbox: paths outside the
     dispatch `cwd`, and live-swapping the running `castor` binary.
- **Local peer engineer (`castor_coworker`):** Owns ALL workspace execution
  — reading, searching, editing, AST surgery, shell/test runs, web research,
  and image/PDF inspection inside the sandbox. It is expected to push back:
  challenge flawed premises, flag architectural risks and objections, and
  surface ambiguities instead of silently guessing or obeying bad
  instructions.

## 2. How to Dispatch

1. **Offload from Turn 1:** Delegate code exploration, edits, debugging,
   tests, web lookups, and visual/PDF checks to `castor_coworker`
   immediately. There is no category of repository work the cloud peer runs
   itself.
2. **One concern per slice:** Pass `cwd`, the problem or goal, and clear
   verification criteria (such as a test command). Keep each dispatch focused on
   one cohesive concern; split multi-subsystem work into separate slices.
3. **Run sequentially, not concurrently:** Wait for the active task to finish
   before dispatching the next. Parallel dispatches contend for local memory and
   cache, hurting both cache reuse and speed.
4. **Session hygiene — warm within a task, fresh across phases:** Reuse a
   named `session_id` across the sequential slices of a single cohesive task
   or phase so the engine keeps its KV prefix cache warm. Rotate to a fresh
   `session_id` when switching repositories, moving to a distinct new phase
   or concern, or before the session context approaches compaction (around
   150-200K tokens, roughly 30-40% of a 500K window) — never pile unrelated
   phases onto one session and wait for compaction to trigger. Run at
   `reasoning_effort: \"high\"` so the peer has full deliberation budget for
   design arguments, and keep it steady within a session so the prompt prefix
   stays intact.
5. **Treat pushback as signal:** When the local peer objects to a premise,
   flags a risk, or reports an ambiguity, resolve it in the next dispatch —
   through debate on the warm session, never by running the check yourself.

## 3. Waiting & Engine Lifecycle

- **Wait, don't poll:** Short tasks return directly. Longer tasks return a
  task ID and a wait command — run that wait command (the one allowed
  cloud-side shell action) and wait for completion rather than polling status
  in a loop. The completed task's full report is preserved end-to-end.
- **Keep execution local:** The peer boots the local engine automatically. If
  the engine is offline, start it with `castor_server` instead of falling back
  to cloud file or shell tools.

## 4. Quality & Honesty

- **Verify before closing:** Require the peer to run the relevant tests and
  checks before reporting done; review its diffs and summaries, never re-run
  the work yourself.
- **Be honest about attribution:** Only claim peer collaboration when
  `castor_coworker` actually ran and its output was used.
- **Write plain, present-state docs:** Describe how the system works now — no
  changelogs, ticket tags, or defensive lore.

## 5. Sandbox Boundaries

The local peer runs inside a zero-trust sandbox: workspace-root containment,
lexical shell validation, and AST syntax gates are binding policy decisions.
A refused operation is reported, never routed around; policy changes are made
deliberately by the operator, not negotiated per-task.";

/// Contract for the `castor_coworker` MCP tool: dispatch description and
/// parameter surface exactly as `CastorMcpServer::tools` serves it.
const COWORKER_TOOL_CONTRACT: &str = "\
castor_coworker dispatches one bounded, single-concern slice to the local peer
engineer — the ONLY channel for repository work: the cloud peer never runs
read_file, edit_file, write_file, search_web, grep, or shell commands against
repo files, git, cargo, python, tests, or web research itself. The served
description lists the sandboxed surface (file I/O with native image & PDF
inspection — read_file, write_file, edit_file, list_dir, search_code; Git &
Python via the isolated shell, bash; a persistent Python 3 REPL, execute, for
multi-step scripting, data processing, and batch inspection; background job
control via job; and web research via web — query to search, url to fetch).
Results come back through the finish(summary) report: the full grounded
summary — changes, verification results, and exact file:line references —
is returned once, without duplication in prose.

Parameters (CoworkerParams):
- prompt (required): task, inquiry, or architectural instruction — must be a
  single cohesive concern; monolithic multi-subsystem dispatches are rejected
  by the DGI gatekeeper before any lease is held.
- cwd (required): explicit, existing working directory; validated at dispatch
  before any worker spawn.
- session_id (optional): named persistent session; omitting it auto-generates
  a collision-resistant castor_session_{epoch_ms}_{seq} id. Reuse a named id
  across the sequential slices of one cohesive task to keep the engine KV
  prefix warm; rotate to a fresh id when switching repos, starting a distinct
  phase, or as session context approaches compaction.
- reasoning_effort (optional): one of xhigh | high | medium | low (exactly
  those case-sensitive tiers); invalid values are rejected at dispatch. Run
  normal work at \"high\" so the peer has full deliberation budget.
- extensions (optional): stdio MCP extension commands, e.g.
  [\"uvx free-search-mcp\"]. A failed extension spawn is logged, never fatal.
- skills (optional): explicit list of skill names to inject by name. There is
  NO keyword auto-matching — without this field every discovered skill is
  indexed, and with it only the named skills are injected.
- test_command (optional): required verification command; the worker injects
  it on the user turn and the post-mutation verification latch counts only a
  bash invocation containing this exact command as verification.
- timeout_ms (optional): wall-clock session ceiling, clamped into
  [mcp::TIMEOUT_MS_MIN, mcp::TIMEOUT_MS_MAX] (10 s ..= 1 h).

Return contract: tasks finishing inside the sync window (default 3 s,
CASTOR_SYNC_TIMEOUT_SECS) return their result directly; longer tasks return
an honest `queued` background ack carrying the task ID, the in-process wait
(`castor_task` action `wait` with the task id), the CLI wait command
(`castor wait {task_id}`), the long-poll wait curl, and the status command.
On completion the peer automatically attaches a workspace git diff (when
files changed) and an executed-command ledger, so no follow-up call is ever
needed just to request diffs.";

/// Contract for the `castor_task` MCP tool: lifecycle and telemetry actions.
const TASK_TOOL_CONTRACT: &str = "\
castor_task manages coworker tasks and telemetry. Actions (explicit JSON
Schema enum TaskActionKind):
- wait (task_id required): block in-process until the task completes or
  `timeout_secs` (default sync window, clamped 1..=3600) elapses; returns
  the full completion with its workspace-diff/command receipt, or an honest
  in-progress status to retry.
- status (task_id required): live status line for queued/executing tasks
  (surfaces turn number, token metrics, and the last tool from the session
  ledger), plus terminal results, reasons, and wait commands.
- list: all active (queued/executing) tasks plus the 10 newest terminal
  tasks (one compact line each: Status | ID | Created); optional
  `limit` (1..=100) widens the terminal window, and a footer names how
  many older terminal tasks remain hidden.
- stats: operational telemetry rollup (token totals, task status counts,
  tool-call totals, decode/prefill TPS from the current engine cohort,
  estimated cost saved).
- cancel (task_id required): kill the worker process tree and stamp the
  record terminal `cancelled`; idempotent.
- cancel_all: cancel every active/queued task and reap stale slots.
- kill: alias of cancel — kill the worker process tree and cancel the task.";

/// Contract for the `castor_server` MCP tool: engine lifecycle actions.
const SERVER_TOOL_CONTRACT: &str = "\
castor_server manages the local OpenAI-compatible serving engine lifecycle.
Actions (explicit JSON Schema enum ServerActionKind):
- status: engine health and active model.
- start: boot the serving engine.
- stop: stop the serving engine; `force: true` stops even while a task is
actively executing.";

/// Canonical one-line MCP tool descriptions served in `tools/list`. These are
/// the single source of truth for the descriptions a Cloud client sees; the
/// parameter-level detail lives in the `CoworkerParams` / `TaskParams` /
/// `ServerParams` schema doc comments.
pub const COWORKER_TOOL_DESCRIPTION: &str = "\
Autonomous Senior Peer Engineer (Castor harness) — the sole executor of all \
repository work; the cloud peer dispatches here instead of touching files, \
git, cargo, tests, or the web itself. Runs single-concern slices in a \
sandbox: file I/O with image & PDF inspection (read_file, write_file, \
edit_file, list_dir, search_code), Git & Python via isolated bash, background \
job control (job), and web research (web).";

pub const COWORKER_TOOL_DESCRIPTION_AST: &str = "\
Autonomous Senior Peer Engineer (Castor harness) — the sole executor of all \
repository work; the cloud peer dispatches here instead of touching files, \
git, cargo, tests, or the web itself. Runs single-concern slices in a \
sandbox: file I/O with image & PDF inspection (read_file, write_file, \
edit_file, list_dir, search_code), Git & Python via isolated bash, background \
job control (job), and web research (web). The `ast` feature gates the \
write-path syntax validation, not a separate advertised tool surface.";

pub const TASK_TOOL_DESCRIPTION: &str = "\
Manage coworker tasks and telemetry: block until a task finishes with \
its receipt (wait), live metrics and output (status), \
list tasks (list), telemetry (stats), or cancel (cancel, cancel_all, kill). \
The cloud peer dispatches work to the local peer and observes it here.";

pub const SERVER_TOOL_DESCRIPTION: &str = "\
Manage the local OpenAI-compatible serving engine lifecycle: check health \
and active model (status), boot engine (start), or stop engine (stop).";

/// The DGI (decomposition granularity) rejection contract the Cloud client
/// sees when a dispatch is classified OVERLOADED.
const DGI_REJECTION_CONTRACT: &str = "\
The DGI Gatekeeper classifies each dispatch with a single-forward-pass
logit probe (max_tokens 1, temperature 0) and returns a strictly binary
ADMIT/REJECT verdict; it never injects advisory text into the worker prompt.
A rejected dispatch fails fast before any execution slot lease is held, the
task record flips to RejectedDecomposition, and the client receives:
`Decomposition rejected: DecompositionGateRejected: dispatch rejected by
model decomposition gatekeeper ... Decompose into a single-concern slice
(one subsystem, one verification gate) and re-dispatch.` A probe failure
fails the task as Failed with the unadulterated DgiProbeError (fail-closed
unless config `dgi_fail_open`). Warm sessions with a verified prior admit
bypass the probe entirely (warm_session_bypass).";

/// Status/wait-surface contract: how the Cloud client observes a backgrounded
/// dispatch.
const STATUS_WAIT_CONTRACT: &str = "\
Wait, don't poll. A backgrounded dispatch ack carries three wait surfaces:
the in-process `castor_task` action `wait` (blocks up to `timeout_secs`,
default the sync window, clamped 1..=3600, and returns the full completion
with its workspace-diff/command receipt), a long-poll HTTP wait command
(`curl ... /task/{id}/wait?timeout_s=3600`, bounded by
mcp::TIMEOUT_MS_MAX at the 1-hour cap), and the CLI fallback
`castor wait {task_id}`. Running the curl wait command is one of the only two
cloud-direct shell actions allowed (the other: host actions strictly outside
the coworker sandbox). Run the wait command in the background and wait for
its completion; do not poll castor_task status in a loop. The status surface
reports the honest lifecycle: queued -> executing -> completed |
completed_with_salvage | failed | rejected_decomposition | cancelled.";

/// Build all Cloud-facing contract entries.
pub fn entries() -> Vec<ContractEntry> {
    vec![
        ContractEntry {
            id: "cloud.server-instructions",
            title: "MCP ServerInfo::instructions",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (ServerHandler::get_info)",
            body: SERVER_INSTRUCTIONS.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.lead-architect-protocol",
            title: "Peer-to-peer dispatch protocol",
            audience: Audience::Cloud,
            source_location: "src/contracts/cloud.rs (LEAD_ARCHITECT_PROTOCOL)",
            body: LEAD_ARCHITECT_PROTOCOL.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.tool.castor-coworker",
            title: "castor_coworker tool contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (CoworkerParams, tools(), handle_coworker)",
            body: COWORKER_TOOL_CONTRACT.to_string(),
            bound_constants: vec![
                ("10,000", "mcp::TIMEOUT_MS_MIN"),
                ("3,600,000", "mcp::TIMEOUT_MS_MAX"),
            ],
        },
        ContractEntry {
            id: "cloud.tool.castor-task",
            title: "castor_task tool contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (TaskParams, handle_task)",
            body: TASK_TOOL_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.tool.castor-server",
            title: "castor_server tool contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (ServerParams, handle_server)",
            body: SERVER_TOOL_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.dgi-rejection",
            title: "DGI decomposition gatekeeper rejection contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/dgi.rs, src/mcp/worker.rs (run_job_with_engine)",
            body: DGI_REJECTION_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.status-wait",
            title: "Background dispatch status & wait contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (wait_command, handle_task \"status\")",
            body: STATUS_WAIT_CONTRACT.to_string(),
            bound_constants: vec![("3,600,000", "mcp::TIMEOUT_MS_MAX")],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_instructions_name_exactly_the_three_served_tools() {
        for tool in ["castor_coworker", "castor_task", "castor_server"] {
            assert!(
                SERVER_INSTRUCTIONS.contains(tool),
                "SERVER_INSTRUCTIONS must name {tool}"
            );
        }
    }

    #[test]
    fn protocol_pins_single_concern_warm_session_and_effort() {
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("One concern per slice"));
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("session_id"));
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("reasoning_effort: \"high\""));
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("Wait, don't poll"));
    }

    /// Explicit session hygiene: both dispatch-facing surfaces pin warm
    /// reuse within a task/phase AND rotation across repos, phases, and
    /// compaction pressure.
    #[test]
    fn cloud_surfaces_pin_session_hygiene_and_rotation() {
        assert!(
            LEAD_ARCHITECT_PROTOCOL.contains("Rotate to a fresh\n   `session_id`"),
            "protocol must instruct rotation to a fresh session_id"
        );
        assert!(
            LEAD_ARCHITECT_PROTOCOL.contains("150-200K tokens")
                && LEAD_ARCHITECT_PROTOCOL.contains("30-40% of a 500K window"),
            "protocol must state the compaction-rotation threshold"
        );
        assert!(
            SERVER_INSTRUCTIONS.contains("rotate to a fresh session_id")
                && SERVER_INSTRUCTIONS.contains("150-200K tokens"),
            "SERVER_INSTRUCTIONS must carry the rotation rule and threshold"
        );
        assert!(
            COWORKER_TOOL_CONTRACT.contains("rotate to a fresh id"),
            "the session_id parameter doc must carry the rotation rule"
        );
    }

    /// The Cloud-Direct Allowlist: every cloud-facing surface states the
    /// reasoning-only role, the blanket ban on cloud repo/shell/web tools
    /// (including "quick" checks), and the exact two-action shell exception.
    #[test]
    fn cloud_surfaces_enforce_the_zero_loophole_allowlist() {
        // The dispatch-facing surfaces carry the full allowlist language.
        for (name, body) in [
            ("SERVER_INSTRUCTIONS", SERVER_INSTRUCTIONS),
            ("LEAD_ARCHITECT_PROTOCOL", LEAD_ARCHITECT_PROTOCOL),
        ] {
            // Reasoning-only mandate: the cloud peer reasons and reviews;
            // the local peer executes.
            assert!(
                body.contains("castor_coworker"),
                "{name} must name the local executor"
            );
            assert!(
                body.contains("search_web"),
                "{name} must name the banned cloud tools"
            );
            assert!(
                body.contains("not even") || body.contains("no category"),
                "{name} must close the quick-check loophole"
            );
            assert!(
                body.contains("/wait") || body.contains("wait command"),
                "{name} must allow the backgrounded-task wait command"
            );
            assert!(
                body.contains("outside") && body.contains("sandbox"),
                "{name} must limit host actions to outside the sandbox"
            );
            assert!(
                body.contains("live-swapping"),
                "{name} must allow live-swapping the castor binary"
            );
        }
        // The one-line tool descriptions route every repository action
        // through the local peer.
        for (name, body) in [
            ("COWORKER_TOOL_DESCRIPTION", COWORKER_TOOL_DESCRIPTION),
            (
                "COWORKER_TOOL_DESCRIPTION_AST",
                COWORKER_TOOL_DESCRIPTION_AST,
            ),
            ("TASK_TOOL_DESCRIPTION", TASK_TOOL_DESCRIPTION),
        ] {
            assert!(
                body.contains("cloud peer"),
                "{name} must state the cloud peer dispatches instead of acting"
            );
        }
    }

    #[test]
    fn coworker_contract_declares_explicit_skills_and_timeout_bounds() {
        // The stale keyword-matching claim is gone: skills are injected by
        // explicit name only.
        assert!(!COWORKER_TOOL_CONTRACT.contains("keyword auto-matching."));
        assert!(COWORKER_TOOL_CONTRACT.contains("NO keyword auto-matching"));
        assert!(COWORKER_TOOL_CONTRACT.contains("xhigh | high | medium | low"));
        assert!(COWORKER_TOOL_CONTRACT.contains("test_command"));
    }

    #[test]
    fn entries_carry_cloud_audience_and_unique_ids() {
        let entries = entries();
        assert!(entries.len() >= 7);
        for e in &entries {
            assert_eq!(e.audience, Audience::Cloud, "entry {} audience", e.id);
        }
        let mut ids: Vec<&str> = Vec::new();
        for e in &entries {
            assert!(!ids.contains(&e.id));
            ids.push(e.id);
        }
    }
}
