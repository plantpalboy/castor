//! MCP server implementation.
//!
//! Serves three tools over stdio: `<prefix>_coworker`, `<prefix>_task`,
//! `<prefix>_server`.
//!
//! All logging goes to stderr; stdout is reserved for JSON-RPC frames.

pub mod dgi;
pub mod worker;

use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock,
    ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::serve_server;
use rmcp::service::RequestContext;
use rmcp::transport::stdio;
use rmcp::{RoleServer, ServerHandler};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::state::StateDir;
use crate::task::semaphore::TaskGate;

/// Default tool-name prefix (matches `config::Config::tool_prefix` default).
pub const DEFAULT_TOOL_PREFIX: &str = "castor";

/// Base tool names (without prefix).
pub const TOOL_COWORKER: &str = "coworker";
pub const TOOL_TASK: &str = "task";
pub const TOOL_SERVER: &str = "server";

/// The three base tool names, in canonical order.
pub const TOOL_BASE_NAMES: [&str; 3] = [TOOL_COWORKER, TOOL_TASK, TOOL_SERVER];

/// Input schema for the `coworker` tool.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct CoworkerParams {
    /// Single-concern task, inquiry, or architectural instruction for the local peer engineer — the only channel for repository work. The cloud client never runs file, shell, git, cargo, test, or web tools against the repo itself; everything executes sandboxed here (code, diagnostics, and image/PDF inspection included).
    pub prompt: String,
    /// Working directory for the peer's filesystem and shell tools (must be an explicit, valid directory). Cloud-side shell actions stay outside this sandbox: only the backgrounded task's wait command and host actions on paths outside this cwd are allowed.
    pub cwd: String,
    /// Named persistent session ID (maintains KV-cache and conversation context across turns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Per-dispatch reasoning-effort tier (xhigh | high | medium | low). Run normal work at "high" so the peer has full deliberation budget for design arguments ("medium" at minimum for trivial tasks; avoid "low").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional stdio extensions (e.g. `["uvx free-search-mcp"]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Vec<String>>,
    /// Explicit list of skill names to inject (there is no keyword
    /// auto-matching: this is the only skill-selection mechanism).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills: Option<Vec<String>>,
    /// Optional verification test/benchmark command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_command: Option<String>,
    /// Task timeout in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Input schema for the `task` tool.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct TaskParams {
    /// Task ID (required for `status`, `cancel`, and `kill`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Action to perform (status, cancel, cancel_all, list, kill, stats).
    #[schemars(with = "TaskActionKind")]
    pub action: String,
}

/// Input schema for the `server` tool.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct ServerParams {
    /// Lifecycle action (status, start, stop).
    #[schemars(with = "ServerActionKind")]
    pub action: String,
    /// Force stop even if a task is actively executing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<bool>,
}

/// Valid `task` actions. The JSON Schema carries this as an explicit enum
/// (`TaskActionKind`) so MCP clients can self-validate before dispatch.
pub const TASK_ACTIONS: [&str; 6] = [
    "status",
    "cancel",
    "cancel_all",
    "list",
    "kill",
    "stats",
];

/// Valid `server` lifecycle actions (explicit JSON Schema enum via
/// [`ServerActionKind`]).
pub const SERVER_ACTIONS: [&str; 3] = ["status", "start", "stop"];

/// Schema-side enum view of [`TASK_ACTIONS`]. The `serde` renames pin the
/// wire values to the snake_case action strings the dispatch match arms
/// expect (schemars derives the JSON Schema consts from them).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[allow(dead_code)]
pub enum TaskActionKind {
    /// Inspect a live task's status, turn metrics, and output.
    Status,
    /// Cancel one task by id.
    Cancel,
    /// Cancel every active/queued task.
    CancelAll,
    /// List all task records.
    List,
    /// Kill a task's worker process tree and cancel it.
    Kill,
    /// View operational telemetry stats.
    Stats,
}

/// Schema-side enum view of [`SERVER_ACTIONS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[allow(dead_code)]
pub enum ServerActionKind {
    /// Check engine health and active model.
    Status,
    /// Boot the serving engine.
    Start,
    /// Stop the serving engine.
    Stop,
}

/// Safe wall-clock bounds for a dispatch `timeout_ms` (10 s ..= 1 h).
pub const TIMEOUT_MS_MIN: u64 = 10_000;
pub const TIMEOUT_MS_MAX: u64 = 3_600_000;

/// Clamp a dispatch `timeout_ms` into [`TIMEOUT_MS_MIN`, [`TIMEOUT_MS_MAX`]].
/// Values below the floor are raised (a sub-10 s ceiling would kill any real
/// session before its first turn completes); values above the cap are
/// lowered (a >1 h ceiling hides wedged workers from the gate).
pub fn clamp_timeout_ms(ms: u64) -> u64 {
    ms.clamp(TIMEOUT_MS_MIN, TIMEOUT_MS_MAX)
}

/// Monotonic/atomic counter folded into auto-generated default session ids so
/// two dispatches within the same millisecond cannot collide on
/// `castor_session_{ms}`.
static DEFAULT_SESSION_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Generate a collision-resistant default session id:
/// `castor_session_{epoch_ms}_{seq}` where `seq` is a process-local monotonic
/// counter, so back-to-back dispatches in the same millisecond get distinct
/// ids.
pub fn generate_default_session_id() -> String {
    let seq = DEFAULT_SESSION_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("castor_session_{}_{}", now_epoch_ms(), seq)
}

/// Validate a dispatch `cwd` at dispatch time, before any worker spawn: the
/// path must exist and be a directory. Fails fast with a clear error instead
/// of spawning a worker that dies on its first tool call.
pub fn validate_cwd_dir(cwd: &str) -> Result<(), String> {
    let path = std::path::Path::new(cwd);
    if !path.exists() {
        return Err(format!(
            "Error: cwd '{cwd}' does not exist. Provide an explicit, existing working \
             directory."
        ));
    }
    if !path.is_dir() {
        return Err(format!(
            "Error: cwd '{cwd}' is not a directory. Provide an explicit, existing \
             directory."
        ));
    }
    Ok(())
}

fn now_epoch_ms() -> u64 {
    crate::platform::now_epoch_ms()
}

/// Valid reasoning-effort tiers for OpenAI-compatible serving engines
/// (including Qwen4 on Strata, which supports `xhigh`, `high`, and `low`, and
/// maps `medium` to `high`). Reject unknown values early before dispatch.
pub const REASONING_EFFORT_TIERS: [&str; 4] = ["xhigh", "high", "medium", "low"];

/// Validate a per-dispatch `reasoning_effort` value against
/// [`REASONING_EFFORT_TIERS`].
///
/// `Ok(())` when the value is absent or a known tier; `Err` with a clear,
/// self-explanatory message naming the bad value and the valid set when it
/// is not.
pub fn validate_reasoning_effort(v: Option<&str>) -> Result<(), String> {
    let Some(v) = v.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(());
    };
    if REASONING_EFFORT_TIERS.contains(&v) {
        Ok(())
    } else {
        Err(format!(
            "Invalid reasoning_effort '{v}': expected one of [{}]. The served \
             engine template rejects other tiers with HTTP 400.",
            REASONING_EFFORT_TIERS.join(", ")
        ))
    }
}

/// Platform executable suffix for the castor binary (`exe` on Windows,
/// empty elsewhere): `target/release/castor{EXE_SUFFIX}`.
fn worker_bin_name() -> String {
    format!("castor{}", std::env::consts::EXE_SUFFIX)
}

/// Pure resolution core of [`CastorMcpServer::resolve_worker_bin`], split
/// out so the preference rules are unit-testable without spawning processes.
///
/// Preference order:
/// 1. A canonical `target/{release,debug}/castor{EXE_SUFFIX}` that is NEWER
///    than `current_exe`: after `scripts/dev_swap_binary.ps1` renames a
///    running binary to `.prev` and rebuilds, spawned `__worker` processes
///    automatically pick up the fresh release binary without restarting the
///    long-lived MCP server. This also covers `deps/` test binaries, whose
///    canonical build output is the intended dogfood target.
/// 2. `current_exe` itself when it exists — an installed copy outside
///    `target/`, or a `deps/` test binary when no canonical build output
///    exists yet (the historical behavior).
/// 3. The platform fallback `target/{release,debug}/castor{EXE_SUFFIX}`
///    (debug preferred) when `current_exe` no longer exists (e.g. deleted
///    by a rebuild).
fn resolve_worker_bin_with(
    current_exe: &std::path::Path,
    cwd: &std::path::Path,
) -> std::path::PathBuf {
    let name = worker_bin_name();
    let release_bin = cwd.join("target").join("release").join(&name);
    let debug_bin = cwd.join("target").join("debug").join(&name);

    // 1. Dogfood a freshly built canonical binary newer than current_exe.
    let exe_mtime = std::fs::metadata(current_exe)
        .and_then(|m| m.modified())
        .ok();
    for candidate in [&release_bin, &debug_bin] {
        let Some(cand_mtime) = std::fs::metadata(candidate).and_then(|m| m.modified()).ok() else {
            continue;
        };
        // Require a meaningfully newer candidate so same-second rebuilds
        // during `cargo test` do not flap between binaries.
        if exe_mtime.is_none_or(|exe_t| cand_mtime > exe_t) && candidate.exists() {
            return candidate.clone();
        }
    }

    // 2. current_exe is the worker binary.
    if current_exe.exists() {
        return current_exe.to_path_buf();
    }

    // 3. Platform fallback with EXE_SUFFIX.
    if release_bin.exists() {
        return release_bin;
    }
    if debug_bin.exists() {
        return debug_bin;
    }
    current_exe.to_path_buf()
}

/// The MCP server handler.
#[derive(Debug, Clone)]
pub struct CastorMcpServer {
    /// Tool-name prefix (e.g. "castor" → "castor_coworker").
    pub prefix: String,
}

impl CastorMcpServer {
    /// Create a new server with the given tool-name prefix.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Build a prefixed tool name.
    pub fn tool_name(&self, base: &str) -> String {
        if self.prefix.is_empty() {
            base.to_string()
        } else {
            format!("{}_{}", self.prefix, base)
        }
    }

    /// Build the three `Tool` definitions with their JSON schemas.
    pub fn tools(&self) -> Vec<Tool> {
        let empty = std::sync::Arc::new(serde_json::Map::new());
        // The coworker description is feature-aware: the default build exposes
        // the lean 8-tool surface; `ast` adds structural AST surgery. Git and
        // Python run via `bash`.
        // Canonical descriptions come from the contract registry
        // (`crate::contracts::cloud`): the single source of truth for the
        // bytes a Cloud client sees in `tools/list`.
        let coworker_desc = if cfg!(feature = "ast") {
            crate::contracts::cloud::COWORKER_TOOL_DESCRIPTION_AST
        } else {
            crate::contracts::cloud::COWORKER_TOOL_DESCRIPTION
        };
        vec![
            Tool::new(self.tool_name(TOOL_COWORKER), coworker_desc, empty.clone())
                .with_input_schema::<CoworkerParams>(),
            Tool::new(
                self.tool_name(TOOL_TASK),
                crate::contracts::cloud::TASK_TOOL_DESCRIPTION,
                empty.clone(),
            )
            .with_input_schema::<TaskParams>(),
            Tool::new(
                self.tool_name(TOOL_SERVER),
                crate::contracts::cloud::SERVER_TOOL_DESCRIPTION,
                empty,
            )
            .with_input_schema::<ServerParams>(),
        ]
    }

    /// Parse and validate the `coworker` tool's JSON arguments.
    fn parse_coworker_args(args: Option<Value>) -> Result<CoworkerParams, String> {
        let Some(v) = args else {
            return Err("Missing arguments for coworker tool".into());
        };
        let mut params: CoworkerParams =
            serde_json::from_value(v).map_err(|e| format!("Invalid coworker arguments: {e}"))?;
        if params.prompt.trim().is_empty() {
            return Err("Error: Prompt cannot be empty.".into());
        }
        // Fail fast on a bad reasoning tier: the served template would 400
        // the whole session later, so reject at dispatch instead.
        validate_reasoning_effort(params.reasoning_effort.as_deref())
            .map_err(|e| format!("Error: {e}"))?;
        // Fail fast on a missing/non-directory `cwd` before any worker spawn:
        // a worker dispatched into a bad cwd dies on its first tool call and
        // burns a task record for nothing.
        validate_cwd_dir(params.cwd.trim())?;
        // Clamp the wall-clock deadline into safe bounds (10 s ..= 1 h):
        // a sub-10 s ceiling would kill any real session before its first
        // turn completes; a >1 h ceiling hides wedged workers from the gate.
        if let Some(ms) = params.timeout_ms {
            params.timeout_ms = Some(clamp_timeout_ms(ms));
        }
        Ok(params)
    }

    /// Resolve the path to the castor worker binary (see
    /// [`resolve_worker_bin_with`]).
    fn resolve_worker_bin() -> std::path::PathBuf {
        let exe = std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from("castor"));
        let cwd = std::env::current_dir().unwrap_or_default();
        resolve_worker_bin_with(&exe, &cwd)
    }

    /// Sync-window disk-flush grace: resolve a task record right after the
    /// worker exited. A non-terminal (or absent) record can be a flush lag —
    /// the worker's terminal transition writes the disk mirror just before
    /// exit — so `read_disk` is retried briefly (5 x 50 ms) before the caller
    /// concludes the worker died without recording an outcome.
    async fn resolve_sync_window_record(
        registry: &crate::task::registry::TaskRegistry,
        task_id: &str,
    ) -> Option<crate::task::registry::TaskRecord> {
        let mut rec = registry.get(task_id).await.or_else(|| {
            match registry.read_disk(task_id) {
                crate::task::registry::DiskRead::Ok(r) => Some(*r),
                _ => None,
            }
        });
        if rec.as_ref().is_none_or(|r| !r.status.is_terminal()) {
            for _ in 0..5 {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                if let crate::task::registry::DiskRead::Ok(r) = registry.read_disk(task_id) {
                    let terminal = r.status.is_terminal();
                    rec = Some(*r);
                    if terminal {
                        break;
                    }
                }
            }
        }
        rec
    }

    async fn handle_coworker(&self, args: Option<Value>) -> CallToolResult {
        let params = match Self::parse_coworker_args(args) {
            Ok(p) => p,
            Err(e) => return CallToolResult::error(vec![ContentBlock::text(e)]),
        };

        let loaded = match crate::config::load() {
            Ok(c) => c,
            Err(e) => {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Config error: {e}"
                ))]);
            }
        };

        let state = crate::state::StateDir::from_config(&loaded.config);
        if let Err(e) = state.ensure() {
            return CallToolResult::error(vec![ContentBlock::text(format!(
                "Failed to create state dir: {e}"
            ))]);
        }

        ensure_daemons_alive(&state, &loaded.config).await;

        let cwd = params.cwd.trim().to_string();
        if cwd.is_empty() {
            return CallToolResult::error(vec![ContentBlock::text(
                "Missing required parameter: cwd (working directory must be an explicit path)",
            )]);
        }

        // Auto-generated ids carry a monotonic/atomic sequence suffix so two
        // dispatches in the same millisecond never collide.
        let session_id = params
            .session_id
            .unwrap_or_else(generate_default_session_id);

        let registry = crate::task::registry::TaskRegistry::new(&state);
        let task_id = match registry.create(&params.prompt, &cwd, &session_id).await {
            Ok(id) => id,
            Err(e) => {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Failed to register task: {e}"
                ))]);
            }
        };

        let spec = worker::JobSpec {
            task_id: task_id.clone(),
            prompt: params.prompt,
            cwd: cwd.clone(),
            session_id: session_id.clone(),
            reasoning_effort: params.reasoning_effort,
            extensions: params.extensions,
            skills: params.skills,
            test_command: params.test_command,
            timeout_ms: params.timeout_ms,
        };

        // Dispatch specs are inputs, not task outcomes: keep them out of the
        // result directory so audit and telemetry never parse them as tasks.
        let jobs_dir = state.tasks().join("jobs");
        let _ = std::fs::create_dir_all(&jobs_dir);
        let spec_path = jobs_dir.join(format!("job_{task_id}.json"));
        let json_str = serde_json::to_string_pretty(&spec).unwrap_or_default();
        if let Err(e) = std::fs::write(&spec_path, json_str) {
            return CallToolResult::error(vec![ContentBlock::text(format!(
                "Failed to write job spec: {e}"
            ))]);
        }

        // Spawn detached worker process. Every stdio stream is explicitly
        // redirected so none of the spawner's pipes can reach the child:
        // stdin/stdout are NUL, stderr goes to the per-task worker log.
        let bin = Self::resolve_worker_bin();
        let mut cmd = tokio::process::Command::new(&bin);
        cmd.arg("__worker").arg(&spec_path);
        let log_file = jobs_dir.join(format!("worker_{task_id}.log"));
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::null());
        if let Ok(file) = std::fs::File::create(&log_file) {
            cmd.stderr(std::process::Stdio::from(file));
        } else {
            cmd.stderr(std::process::Stdio::null());
        }
        #[cfg(unix)]
        cmd.process_group(0);
        #[cfg(windows)]
        {
            // CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: no console window
            // and a detached process group.
            cmd.creation_flags(0x0800_0200);
            // Sever std-handle inheritance before spawning (see
            // `crate::platform::clear_std_handle_inherit`); the child's
            // explicit NUL/log-file redirects above are unaffected.
            crate::platform::clear_std_handle_inherit();
        }

        match cmd.spawn() {
            Ok(mut child) => {
                if let Some(pid) = child.id() {
                    let scope = crate::platform::host_scope().to_string();
                    let _ = registry
                        .update(&task_id, |r| {
                            r.pid = Some(pid);
                            // Stamp the pid namespace atomically with the pid
                            // itself: a reader (a status server across the
                            // Windows/WSL boundary sharing this state dir) must
                            // never observe a pid with no scope and assume it
                            // is local to the reader's namespace.
                            r.pid_scope = Some(scope);
                        })
                        .await;
                }

                // Zero-Turn Execution Contract: sync window for fast tasks (<15s).
                // Configurable via CASTOR_SYNC_TIMEOUT_SECS (default 15, 0 = immediately background).
                let sync_timeout_secs = std::env::var("CASTOR_SYNC_TIMEOUT_SECS")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(15);

                if sync_timeout_secs > 0 {
                    let sync_dur = std::time::Duration::from_secs(sync_timeout_secs);
                    if let Ok(Ok(_)) = tokio::time::timeout(sync_dur, child.wait()).await {
                        let rec = Self::resolve_sync_window_record(&registry, &task_id).await;

                        // The child exited inside the sync window: never fall
                        // through to the background ack below — that would
                        // report `queued` / `ACTIVELY EXECUTING` for an
                        // already-dead task.
                        if let Some(r) = rec {
                            match r.status {
                                crate::task::registry::TaskStatus::Completed
                                | crate::task::registry::TaskStatus::CompletedWithSalvage => {
                                    let out = r.reason.unwrap_or_else(|| {
                                        "Task completed successfully.".to_string()
                                    });
                                    return CallToolResult::success(vec![ContentBlock::text(out)]);
                                }
                                crate::task::registry::TaskStatus::RejectedDecomposition => {
                                    let err = r.reason.unwrap_or_else(|| {
                                        "Task rejected by decomposition gatekeeper.".to_string()
                                    });
                                    return CallToolResult::error(vec![ContentBlock::text(
                                        format!("Decomposition rejected: {err}"),
                                    )]);
                                }
                                crate::task::registry::TaskStatus::Failed => {
                                    let err =
                                        r.reason.unwrap_or_else(|| "Task failed.".to_string());
                                    return CallToolResult::error(vec![ContentBlock::text(
                                        format!("Task failed: {err}"),
                                    )]);
                                }
                                crate::task::registry::TaskStatus::Cancelled => {
                                    return CallToolResult::success(vec![ContentBlock::text(
                                        format!("Task '{task_id}' was cancelled."),
                                    )]);
                                }
                                // A terminal status we do not map above (or a
                                // non-terminal one stamped by a worker that
                                // already exited): report the record honestly
                                // instead of claiming background execution.
                                other => {
                                    let reason = r.reason.unwrap_or_else(|| {
                                        "Worker exited without a recorded outcome.".to_string()
                                    });
                                    return CallToolResult::error(vec![ContentBlock::text(
                                        format!(
                                            "Task '{task_id}' ended with status '{other}': {reason}"
                                        ),
                                    )]);
                                }
                            }
                        }
                        // The child exited but left no readable record: still
                        // terminal — fail honestly rather than pretend the
                        // task is running in the background.
                        let _ = registry
                            .transition(
                                &task_id,
                                crate::task::registry::TaskStatus::Failed,
                                Some("Worker exited before recording a task status.".into()),
                            )
                            .await;
                        return CallToolResult::error(vec![ContentBlock::text(format!(
                            "Task '{task_id}' worker exited before recording a status."
                        ))]);
                    }
                }
            }
            Err(e) => {
                let _ = registry
                    .transition(
                        &task_id,
                        crate::task::registry::TaskStatus::Failed,
                        Some(format!("Spawn failed: {e}")),
                    )
                    .await;
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Failed to spawn worker child: {e}"
                ))]);
            }
        }

        // Re-verify the status server is healthy right before returning background wait URLs.
        if !daemons_disabled() {
            let active_status =
                crate::task::wait::active_status_port(&state, loaded.config.ports.status);
            if !crate::task::wait::probe_status_port_for_state(&state, active_status).await
                && (active_status == loaded.config.ports.status
                    || !crate::task::wait::probe_status_port_for_state(
                        &state,
                        loaded.config.ports.status,
                    )
                    .await)
            {
                crate::task::wait::ensure_status_server(&state, loaded.config.ports.status).await;
            }
        }
        let status_port = crate::task::wait::active_status_port(&state, loaded.config.ports.status);
        let wait_cmd = wait_command(status_port, &task_id);
        let status_cmd = format!(
            "{}_task(action: \"status\", task_id: \"{task_id}\")",
            self.prefix
        );

        // Honest background ack: the task is queued for a worker slot, not
        // "actively executing" — the ack must not contradict its own status
        // line with a false live-execution claim.
        let text = format!(
            "### Castor Task Dispatched (Background Execution)\n\
             - **Task ID**: `{task_id}` | **Session**: `{session_id}` | **Status**: `queued`\n\
             - **Working Directory**: `{cwd}`\n\
             Task `{task_id}` dispatched to a background worker; it will start \
             executing when an execution slot is available.\n\
             - **CLI Wait (Fallback)**: `castor wait {task_id}`\n\
             - **Wait Command**: `{wait_cmd}`\n\
             - **Status Command**: `{status_cmd}`"
        );

        CallToolResult::success(vec![ContentBlock::text(text)])
    }

    async fn handle_task(&self, args: Option<Value>) -> CallToolResult {
        let params: TaskParams = match args {
            Some(v) => match serde_json::from_value(v) {
                Ok(p) => p,
                Err(e) => {
                    return CallToolResult::error(vec![ContentBlock::text(format!(
                        "Invalid task arguments: {e}"
                    ))]);
                }
            },
            None => {
                return CallToolResult::error(vec![ContentBlock::text(
                    "Missing arguments for task tool",
                )]);
            }
        };

        let loaded = match crate::config::load() {
            Ok(c) => c,
            Err(e) => {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Config error: {e}"
                ))]);
            }
        };
        let state = StateDir::from_config(&loaded.config);
        let _ = state.ensure();
        let registry = crate::task::registry::TaskRegistry::new(&state);
        let gate = TaskGate::new(&state, loaded.config.max_concurrent_tasks as usize);

        match params.action.as_str() {
            "list" => {
                let tasks = registry.list().await;
                if tasks.is_empty() {
                    return CallToolResult::success(vec![ContentBlock::text("No tasks found.")]);
                }
                let mut out = String::from("ID | Status | Session | Created\n---|---|---|---\n");
                for t in tasks {
                    out.push_str(&format!(
                        "`{}` | `{}` | `{}` | {}\n",
                        t.id, t.status, t.session_id, t.created_at
                    ));
                }
                CallToolResult::success(vec![ContentBlock::text(out)])
            }
            "cancel_all" => {
                let _ = gate.reap_slots();
                let tasks = registry.list().await;
                let mut count = 0;
                for t in tasks {
                    if !t.status.is_terminal() {
                        // Never signal a pid from a foreign OS/pid namespace
                        // (a shared Windows/WSL state dir): the recorded pid
                        // means nothing here, and the local process wearing
                        // that number is an unrelated innocent.
                        kill_task_tree_if_local(t.pid, t.pid_scope.as_deref());
                        // Idempotent cancel: never errors on a task whose
                        // worker reached a different terminal state first.
                        let _ = registry
                            .cancel(&t.id, Some("Cancelled by request.".into()))
                            .await;
                        count += 1;
                    }
                }
                // Reap any stale slots left behind by killed workers.
                let _ = gate.reap_slots();
                CallToolResult::success(vec![ContentBlock::text(format!(
                    "Cancelled {count} active/queued task(s)."
                ))])
            }
            "status" => {
                let task_id = match params.task_id {
                    Some(ref id) => id,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(
                            "Error: 'task_id' parameter is required for status.",
                        )]);
                    }
                };
                let rec = match registry.get(task_id).await {
                    Some(r) => r,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(format!(
                            "Task '{task_id}' not found."
                        ))]);
                    }
                };
                let status_port =
                    crate::task::wait::active_status_port(&state, loaded.config.ports.status);
                let text = status_text(&state, status_port, &rec);
                CallToolResult::success(vec![ContentBlock::text(text)])
            }
            "cancel" | "kill" => {
                let _ = gate.reap_slots();
                let task_id = match params.task_id {
                    Some(ref id) => id,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(
                            "Error: 'task_id' parameter is required for cancel.",
                        )]);
                    }
                };
                let rec = match registry.get(task_id).await {
                    Some(r) => r,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(format!(
                            "Task '{task_id}' not found."
                        ))]);
                    }
                };
                // Foreign-scope pids are never signalled (see cancel_all).
                kill_task_tree_if_local(rec.pid, rec.pid_scope.as_deref());
                // Idempotent cancel: stamps terminal `cancelled` + `ended_at`
                // on the disk mirror (what the Trace UI reads) even if the
                // worker races to a different terminal state concurrently, and
                // a repeat cancel is a no-op rather than an AlreadyTerminal
                // error the UI would surface as a stuck live session.
                let _ = registry
                    .cancel(task_id, Some("Cancelled by request.".into()))
                    .await;
                // Reap any stale slot left behind by the killed worker.
                let _ = gate.reap_slots();
                CallToolResult::success(vec![ContentBlock::text(format!(
                    "Task '{task_id}' cancelled."
                ))])
            }
            "stats" => {
                let stats =
                    crate::telemetry::rollup::derive_stats(state.root(), &Default::default());
                let text = format!(
                    "# Castor Telemetry Stats\n\
                     - total_prompt_tokens: {}\n\
                     - total_completion_tokens: {}\n\
                     - total_reasoning_tokens: {}\n\
                     - total_cached_tokens: {}\n\
                     - live_sessions: {}\n\
                     - historical_sessions: {}\n\
                     - total_turns: {}\n\
                     - total_tasks_completed: {}\n\
                     - total_tasks_salvaged: {}\n\
                     - total_tasks_rejected_decomposition: {}\n\
                     - total_tasks_failed: {}\n\
                     - total_tasks_cancelled: {}\n\
                     - total_task_execution_ms: {}\n\
                     - total_tool_calls: {}\n\
                     - total_tool_errors: {}\n\
                     - total_tasks: {}\n\
                     - total_task_statuses: {}\n\
                     - estimated_cost_saved_usd: {:.2}\n\
                     - net_savings_usd: {:.2}\n\
                     - benchmark_model: {}\n\
                     - avg_decode_tps: {}\n\
                     - engine_prefill_tps: {}\n",
                    stats.total_prompt_tokens,
                    stats.total_completion_tokens,
                    stats.total_reasoning_tokens,
                    stats.total_cached_tokens,
                    stats.live_sessions,
                    stats.historical_sessions,
                    stats.total_turns,
                    stats.total_tasks_completed,
                    stats.total_tasks_salvaged,
                    stats.total_tasks_rejected_decomposition,
                    stats.total_tasks_failed,
                    stats.total_tasks_cancelled,
                    stats.total_task_execution_ms,
                    stats.total_tool_calls,
                    stats.total_tool_errors,
                    stats.task_statuses.values().sum::<u64>(),
                    serde_json::to_string(&stats.task_statuses).unwrap_or_default(),
                    stats.estimated_cost_saved_usd,
                    stats.net_savings_usd,
                    stats.benchmark_model,
                    stats
                        .avg_decode_tps
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "unavailable".into()),
                    stats
                        .engine_prefill_tps
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "unavailable".into())
                );
                CallToolResult::success(vec![ContentBlock::text(text)])
            }
            other => CallToolResult::error(vec![ContentBlock::text(format!(
                "Unknown action '{other}' for {}_task.",
                self.prefix
            ))]),
        }
    }

    async fn handle_server(&self, args: Option<Value>) -> CallToolResult {
        let params: ServerParams = match args {
            Some(v) => match serde_json::from_value(v) {
                Ok(p) => p,
                Err(e) => {
                    return CallToolResult::error(vec![ContentBlock::text(format!(
                        "Invalid server arguments: {e}"
                    ))]);
                }
            },
            None => {
                return CallToolResult::error(vec![ContentBlock::text(
                    "Missing arguments for server tool",
                )]);
            }
        };

        let state_dir = std::env::var("CASTOR_STATE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| crate::config::default_state_dir());
        let loaded = match crate::config::load() {
            Ok(c) => c,
            Err(e) => {
                // Name the file the failure came from: a shared Windows/WSL
                // `~/.castor/config.json` edited from either side is the
                // usual suspect, and the bare error hides which one.
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Config error (state dir {}): {e}",
                    state_dir.display()
                ))]);
            }
        };
        let state = crate::state::StateDir::from_config(&loaded.config);
        // Surface state-dir bring-up failures: a read-only or
        // cross-boundary-symlinked state dir makes every later step fail
        // opaquely, so report it here instead of discarding the error.
        if let Err(e) = state.ensure() {
            return CallToolResult::error(vec![ContentBlock::text(format!(
                "State dir error at {}: {e}",
                state.root().display()
            ))]);
        }

        match crate::run_server(
            &params.action,
            &loaded.config,
            &state,
            params.force.unwrap_or(false),
        )
        .await
        {
            Ok((text, ok)) => {
                if ok {
                    CallToolResult::success(vec![ContentBlock::text(text)])
                } else {
                    CallToolResult::error(vec![ContentBlock::text(text)])
                }
            }
            Err(msg) => CallToolResult::error(vec![ContentBlock::text(msg)]),
        }
    }
}

/// Kill a task's worker process tree unless its pid belongs to a foreign
/// OS/pid namespace. A state dir shared across the Windows/WSL boundary can
/// carry a record whose `pid` names a process on the *other* OS: probing or
/// signalling it here would hit an unrelated local process wearing the same
/// number (or fail outright). `None` scopes are legacy records, assumed
/// local.
fn kill_task_tree_if_local(pid: Option<u32>, scope: Option<&str>) {
    if let Some(pid) = pid
        && crate::platform::pid_scope_is_local(scope)
    {
        crate::platform::kill_process_tree(pid);
    }
}

impl ServerHandler for CastorMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                rmcp::model::Implementation::new("castor", env!("CARGO_PKG_VERSION"))
                    .with_description("Castor: Rust MCP toolchain"),
            )
            .with_instructions(crate::contracts::cloud::SERVER_INSTRUCTIONS)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, rmcp::ErrorData> {
        let mut result = ListToolsResult::with_all_items(self.tools());
        result.ttl_ms = Some(300_000);
        result.cache_scope = Some(CacheScope::Public);
        Ok(result)
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, rmcp::ErrorData> {
        let name = request.name.as_ref();
        let args_val = request.arguments.map(Value::Object);
        eprintln!("[castor-mcp] call_tool({name})");

        let result = match name {
            n if n == self.tool_name(TOOL_COWORKER) => self.handle_coworker(args_val).await,
            n if n == self.tool_name(TOOL_TASK) => self.handle_task(args_val).await,
            n if n == self.tool_name(TOOL_SERVER) => self.handle_server(args_val).await,
            _ => {
                return Err(rmcp::ErrorData::method_not_found::<
                    rmcp::model::CallToolRequestMethod,
                >());
            }
        };

        Ok(CallToolResponse::from(result))
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.tools().into_iter().find(|t| t.name.as_ref() == name)
    }
}

/// Serve the MCP server over stdio.
///
/// stdout carries JSON-RPC frames; all logging goes to stderr.
pub async fn serve(prefix: &str) -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("[castor-mcp] serving over stdio (prefix={prefix})");
    let (stdin, stdout) = stdio();
    let server = CastorMcpServer::new(prefix);
    let running = serve_server(server, (stdin, stdout)).await?;
    running.waiting().await?;
    eprintln!("[castor-mcp] stdio closed; shutting down");
    Ok(())
}

fn daemons_disabled() -> bool {
    std::env::var("CASTOR_DISABLE_DAEMONS").as_deref() == Ok("1")
}

/// Ensure the status server (`:18021`) is alive before dispatching or
/// returning wait instructions. Uses a fast HTTP probe when it is already
/// healthy and self-heals the daemon if down.
async fn ensure_daemons_alive(state: &StateDir, config: &crate::config::Config) {
    if daemons_disabled() {
        return;
    }
    let active = crate::task::wait::active_status_port(state, config.ports.status);
    let ok = crate::task::wait::probe_status_port_for_state(state, active).await
        || (active != config.ports.status
            && crate::task::wait::probe_status_port_for_state(state, config.ports.status).await);
    if !ok {
        crate::task::wait::ensure_status_server(state, config.ports.status).await;
    }
}

/// Build the user-facing long-poll wait command for a dispatched task,
/// paired with `castor wait <id>` as the CLI fallback when HTTP is
/// unreachable. The binary is `curl.exe` on Windows and bare `curl` on
/// POSIX (matched to the host platform, no cross-environment bridging).
///
/// It embeds an explicit `?timeout_s=3600` (1 hour). Without it the status
/// server falls back to its 30 s default and returns
/// `{status:"executing", timed_out:true}` with HTTP 200 (curl exits 0) while
/// the task is still running — a false "done" signal that makes callers
/// believe the task finished early.
pub fn wait_command(status_port: u16, task_id: &str) -> String {
    let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
    format!(
        "{curl} -fsS --max-time 3600 --retry 10 --retry-delay 2 --retry-connrefused --retry-all-errors --keepalive-time 30 http://127.0.0.1:{status_port}/task/{task_id}/wait?timeout_s=3600"
    )
}

/// Build a live status line for an active (queued/executing) task from its
/// session event ledger: elapsed seconds since dispatch, the latest turn
/// number, the most recent dispatch's token metrics, and the last tool that
/// ran.
///
/// Returns `None` when the session ledger is absent or has no `dispatch`
/// event yet (e.g. a freshly-queued task that has not started a turn) so
/// callers can simply omit the line.
///
/// Note on ground truth: the ledger (`crate::runner`) writes `dispatch`
/// events (carrying `turn` + `metrics{prompt_tokens, cached_tokens, ttft_ms,
/// tokens_per_sec, reasoning_tokens}` and an embedded `tool_calls[]`) and
/// `tool_result` events (carrying a `name`); it does not write a bare
/// `"type": "tool"` event, though one is accepted here defensively.
/// Render the canonical `[task] id=... status=...` block for a task record:
/// terminal states print their recorded reason (or a canned one), while
/// queued/executing tasks get the live turn status plus the CLI/HTTP wait
/// commands. Shared by the `status` action arm so the sync-window path and
/// the status path can never drift apart.
fn status_text(
    state: &crate::state::StateDir,
    status_port: u16,
    rec: &crate::task::registry::TaskRecord,
) -> String {
    use crate::task::registry::TaskStatus;
    match rec.status {
        TaskStatus::Completed | TaskStatus::CompletedWithSalvage => {
            // Prefer the worker's full final report (`output`) over the short
            // reason line so a >sync-window task never truncates its answer.
            let body = rec
                .output
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| rec.reason.as_deref().unwrap_or("Task completed."));
            format!("[task] id={} status={}\n{}", rec.id, rec.status, body)
        }
        TaskStatus::Failed | TaskStatus::RejectedDecomposition => format!(
            "[task] id={} status={}\nReason: {}",
            rec.id,
            rec.status,
            rec.reason.as_deref().unwrap_or("Unknown failure.")
        ),
        TaskStatus::Cancelled => format!("[task] id={} status=cancelled", rec.id),
        TaskStatus::Queued | TaskStatus::Executing => {
            let wait = wait_command(status_port, &rec.id);
            let mut text = format!("[task] id={} status={}", rec.id, rec.status);
            if let Some(live) = format_live_turn_status(state, rec) {
                text.push('\n');
                text.push_str(&live);
            }
            text.push_str(&format!(
                "\nWait (CLI fallback): castor wait {}\nWait: {wait}",
                rec.id
            ));
            text
        }
    }
}

pub fn format_live_turn_status(
    state: &StateDir,
    rec: &crate::task::registry::TaskRecord,
) -> Option<String> {
    let now_ms = crate::platform::now_epoch_ms();
    let start_ms = rec.started_at.unwrap_or(rec.created_at);
    let elapsed_s = now_ms.saturating_sub(start_ms) / 1000;

    let path = state.sessions().join(&rec.session_id).join("events.jsonl");
    // For huge session ledgers, read only the last 64 KiB so polling `status`
    // is O(1) with respect to total file size: the most recent `dispatch` and
    // `tool_result` events (which is all a live status line needs) always live
    // near the tail of an append-only JSONL file.
    const TAIL_BYTES: u64 = 64 * 1024;
    let mut raw = String::new();
    let file_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if file_len > TAIL_BYTES {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(_) => return None,
        };
        let _ = f.seek(SeekFrom::End(-(TAIL_BYTES as i64)));
        let mut buf = Vec::with_capacity(TAIL_BYTES as usize);
        if f.read_to_end(&mut buf).is_ok() {
            raw = String::from_utf8_lossy(&buf).into_owned();
        }
        // Discard the (possibly partial) first line: our seek landed mid-line,
        // and a truncated line would fail JSON parse anyway. Dropping it up to
        // the first '\n' keeps the remaining lines whole.
        if let Some(pos) = raw.find('\n') {
            raw = raw[pos + 1..].to_string();
        } else {
            raw.clear(); // the whole tail was a single partial line
        }
    } else {
        raw = std::fs::read_to_string(&path).ok()?;
    }

    let mut turn: Option<u64> = None;
    let mut prompt_tokens: Option<u64> = None;
    let mut cached_tokens: Option<u64> = None;
    let mut ttft_ms: Option<u64> = None;
    let mut tokens_per_sec: Option<f64> = None;
    let mut last_tool: Option<String> = None;

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        match val.get("type").and_then(|v| v.as_str()) {
            Some("dispatch") => {
                if let Some(t) = val.get("turn").and_then(|v| v.as_u64()) {
                    turn = Some(t);
                }
                let m = val.get("metrics").unwrap_or(&Value::Null);
                if let Some(p) = m.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    prompt_tokens = Some(p);
                }
                if let Some(c) = m.get("cached_tokens").and_then(|v| v.as_u64()) {
                    cached_tokens = Some(c);
                }
                if let Some(t) = m
                    .get("ttft_ms")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                {
                    // The ledger writer emits fractional f64
                    // (e.g. 916.5416); `as_u64()` returns None for non-integral
                    // floats, which made live status print `ttft_ms=-` on every
                    // real turn. Accept both int and float shapes.
                    ttft_ms = Some(t.round() as u64);
                }
                if let Some(x) = m.get("tokens_per_sec").and_then(|v| v.as_f64()) {
                    tokens_per_sec = Some(x);
                }
                // Fallback: a dispatch also embeds the tool calls it
                // requested, so the last one is the running tool when a
                // tool_result for it has not been logged yet.
                if let Some(n) = val
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.last())
                    .and_then(|o| o.get("name"))
                    .and_then(|v| v.as_str())
                {
                    last_tool = Some(n.to_string());
                }
            }
            // `tool_result` is the real ledger event; `tool` accepted
            // defensively (see module doc note).
            Some("tool_result") | Some("tool") => {
                if let Some(n) = val.get("name").and_then(|v| v.as_str()) {
                    last_tool = Some(n.to_string());
                }
            }
            _ => {}
        }
    }

    let turn = turn?;
    let pt = prompt_tokens
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".into());
    let ct = cached_tokens
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".into());
    let ttft = ttft_ms.map(|n| n.to_string()).unwrap_or_else(|| "-".into());
    let tps = tokens_per_sec
        .map(|x| format!("{x:.1}"))
        .unwrap_or_else(|| "-".into());
    let lt = last_tool.unwrap_or_else(|| "-".into());
    Some(format!(
        "Live: elapsed={elapsed_s}s turn={turn} prompt_tokens={pt} cached_tokens={ct} ttft_ms={ttft} tok_per_s={tps} last_tool={lt}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A workspace-root dispatch cwd for stdio dispatch tests. The dispatch
    /// contract requires an existing directory (`validate_cwd_dir`), and the
    /// literal `/tmp` is not a directory on Windows (MSYS path mangling and
    /// `C:\tmp` confusion made it flaky there), so dispatch tests target the
    /// real repo root.
    fn test_dispatch_cwd() -> String {
        std::env::current_dir()
            .expect("current dir")
            .to_string_lossy()
            .into_owned()
    }

    // ------------------------------------------------------------------
    // Long-poll wait command: must embed an explicit `?timeout_s=3600`
    // (otherwise the status server's 30 s default yields a premature
    // `{status:"executing", timed_out:true}` 200 response).
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // Per-dispatch reasoning_effort tier validation — fail fast on values
    // the served template would 400 on, accept the known set (and absence).
    // ------------------------------------------------------------------

    /// A completed task's full final report (`output`) is returned intact
    /// by `status_text`, taking precedence over the short `reason` line so
    /// a >sync-window task never truncates its answer.
    #[test]
    fn status_text_returns_full_output_for_completed_tasks() {
        let rec = crate::task::registry::TaskRecord {
            id: "task_full".into(),
            status: crate::task::registry::TaskStatus::Completed,
            reason: Some("short reason".into()),
            output: Some("the full multi-paragraph final report".into()),
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "s".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: 0,
            started_at: None,
            ended_at: None,
        };
        // `status_text` only touches the record for terminal statuses; a
        // throwaway state dir is never read.
        let dir = std::env::temp_dir().join("castor_status_text_test");
        let _ = std::fs::remove_dir_all(&dir);
        let state = crate::state::StateDir::new(dir);
        let text = status_text(&state, 18021, &rec);
        assert!(text.contains("the full multi-paragraph final report"), "got: {text}");
        assert!(!text.contains("short reason"), "output must win over reason: {text}");
        // With no `output`, the reason line remains the fallback.
        let mut no_output = rec.clone();
        no_output.output = None;
        let text2 = status_text(&state, 18021, &no_output);
        assert!(text2.contains("short reason"), "got: {text2}");
    }

    #[test]
    fn validate_reasoning_effort_accepts_known_tiers_and_absence() {
        for tier in ["xhigh", "high", "medium", "low", "  high  ", "  xhigh  "] {
            assert!(
                validate_reasoning_effort(Some(tier)).is_ok(),
                "tier {tier:?} must be accepted (whitespace trimmed)"
            );
        }
        assert!(validate_reasoning_effort(None).is_ok());
        assert!(validate_reasoning_effort(Some("")).is_ok());
        assert!(validate_reasoning_effort(Some("   ")).is_ok());
    }

    #[test]
    fn validate_reasoning_effort_rejects_wrong_case() {
        // The served template's valid set is lowercase; an uppercase tier
        // would 400 mid-run, so fail fast at dispatch.
        for tier in ["XHIGH", "High", "Medium", "LOW"] {
            let msg = validate_reasoning_effort(Some(tier)).unwrap_err();
            assert!(msg.contains(tier), "error must name the bad value: {msg}");
        }
    }

    #[test]
    fn validate_reasoning_effort_rejects_invalid_tiers_with_clear_error() {
        for tier in ["bogus", "off", "none", "minimal", "max", "xhigh2"] {
            let msg = validate_reasoning_effort(Some(tier)).unwrap_err(); // must reject
            assert!(msg.contains(tier), "error must name the bad value: {msg}");
            assert!(
                msg.contains("xhigh")
                    && msg.contains("high")
                    && msg.contains("medium")
                    && msg.contains("low"),
                "error must name the valid set: {msg}"
            );
        }
    }

    #[test]
    fn coworker_schema_lists_effort_tier_in_description() {
        // The JSON schema is generated from the field's doc comment; the
        // doc comment must keep advertising the valid tier set so MCP
        // clients can self-validate before dispatch.
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let coworker = server
            .tools()
            .into_iter()
            .find(|t| t.name.as_ref() == "castor_coworker")
            .expect("coworker tool present");
        let schema = coworker.input_schema.as_ref();
        let props = schema
            .get("properties")
            .and_then(|v| v.get("reasoning_effort"))
            .expect("reasoning_effort must be in the input schema properties");
        let field_desc = props
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        assert!(
            field_desc.contains("xhigh")
                && field_desc.contains("high")
                && field_desc.contains("medium")
                && field_desc.contains("low"),
            "the field description must advertise the valid tier set: {field_desc}"
        );
    }

    // ------------------------------------------------------------------
    // Dispatch surface: cwd validation, session-id uniqueness, timeout
    // clamping, and explicit action enums on the task/server schemas.
    // ------------------------------------------------------------------

    #[test]
    fn validate_cwd_dir_rejects_missing_paths_and_files() {
        let dir = tempfile::tempdir().unwrap();
        assert!(validate_cwd_dir(dir.path().to_str().unwrap()).is_ok());

        let missing = dir.path().join("does_not_exist");
        let err = validate_cwd_dir(missing.to_str().unwrap()).unwrap_err();
        assert!(err.contains("does not exist"), "clear error: {err}");

        let file = dir.path().join("a_file.txt");
        std::fs::write(&file, "x").unwrap();
        let err = validate_cwd_dir(file.to_str().unwrap()).unwrap_err();
        assert!(err.contains("not a directory"), "clear error: {err}");

        // The empty-cwd guard still fires earlier in `parse_coworker_args`,
        // but a blank path must never pass validation either.
        assert!(validate_cwd_dir("").is_err());
    }

    #[test]
    fn default_session_ids_are_collision_resistant() {
        // Even dispatches "in the same millisecond" get distinct ids: the
        // monotonic/atomic sequence suffix differs.
        let a = generate_default_session_id();
        let b = generate_default_session_id();
        assert_ne!(a, b, "back-to-back default session ids must differ");
        assert!(
            a.starts_with("castor_session_") && b.starts_with("castor_session_"),
            "ids keep the castor_session_ prefix: {a}, {b}"
        );
        // Format: castor_session_{ms}_{seq}
        for id in [&a, &b] {
            let parts: Vec<&str> = id.split('_').collect();
            assert_eq!(parts.len(), 4, "unexpected id shape: {id}");
            assert!(parts[2].parse::<u64>().is_ok(), "ms slot: {id}");
            assert!(parts[3].parse::<u64>().is_ok(), "seq slot: {id}");
        }
    }

    #[test]
    fn timeout_ms_clamps_into_safe_bounds() {
        assert_eq!(clamp_timeout_ms(0), TIMEOUT_MS_MIN);
        assert_eq!(clamp_timeout_ms(1), TIMEOUT_MS_MIN);
        assert_eq!(clamp_timeout_ms(9_999), TIMEOUT_MS_MIN);
        assert_eq!(clamp_timeout_ms(10_000), 10_000);
        assert_eq!(clamp_timeout_ms(600_000), 600_000);
        assert_eq!(clamp_timeout_ms(3_600_000), 3_600_000);
        assert_eq!(clamp_timeout_ms(3_600_001), TIMEOUT_MS_MAX);
        assert_eq!(clamp_timeout_ms(u64::MAX), TIMEOUT_MS_MAX);
    }

    #[test]
    fn task_and_server_schemas_expose_explicit_action_enums() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let tools = server.tools();

        // schemars emits `#[schemars(with)]` enums as `$ref` + `$defs` with
        // oneOf consts; the enum values live in `$defs.<Name>.oneOf[*].const`
        // and the property carries the `$ref`.
        let resolve_const_enum =
            |schema: &serde_json::Map<String, Value>, prop: &str| -> Option<Vec<String>> {
                let prop_def = schema.get("properties")?.get(prop)?;
                let ref_name = prop_def
                    .get("$ref")?
                    .as_str()?
                    .trim_start_matches("#/$defs/");
                let one_of = schema
                    .get("$defs")?
                    .get(ref_name)?
                    .get("oneOf")?
                    .as_array()?;
                Some(
                    one_of
                        .iter()
                        .filter_map(|v| v.get("const")?.as_str())
                        .map(str::to_lowercase)
                        .collect(),
                )
            };

        let task_schema = tools[1].input_schema.as_ref();
        let task_enum = resolve_const_enum(task_schema, "action")
            .expect("task action must carry an explicit enum");
        let mut expected = TASK_ACTIONS.map(str::to_string);
        expected.sort();
        let mut got = task_enum.clone();
        got.sort();
        assert_eq!(got, expected, "task action enum mismatch: {task_enum:?}");

        let server_schema = tools[2].input_schema.as_ref();
        let server_enum = resolve_const_enum(server_schema, "action")
            .expect("server action must carry an explicit enum");
        let mut expected = SERVER_ACTIONS.map(str::to_string);
        expected.sort();
        let mut got = server_enum.clone();
        got.sort();
        assert_eq!(
            got, expected,
            "server action enum mismatch: {server_enum:?}"
        );
    }

    #[test]
    fn wait_command_embeds_explicit_long_poll_timeout() {
        let cmd = wait_command(8788, "task_abc123");

        assert!(
            cmd.contains("http://127.0.0.1:8788/task/task_abc123/wait"),
            "wait command must hit the status wait endpoint: {cmd}"
        );
        assert!(
            cmd.contains("?timeout_s=3600"),
            "wait command must pass an explicit ?timeout_s=3600 (1 h) so a \
             still-running task is not misreported as done via the 30 s default: {cmd}"
        );
        assert!(
            cmd.contains("--retry 10")
                && cmd.contains("--retry-connrefused")
                && cmd.contains("--retry-all-errors")
                && cmd.contains("--keepalive-time 30"),
            "wait command must retry all errors and send keepalive probes: {cmd}"
        );
        // The binary matches the host platform: `curl.exe` on Windows,
        // bare `curl` on POSIX.
        if cfg!(windows) {
            assert!(cmd.starts_with("curl.exe"), "{cmd}");
        } else {
            assert!(cmd.starts_with("curl "), "{cmd}");
        }
    }

    // ------------------------------------------------------------------
    // In-process: tools/list parity vs manifest constants
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn list_tools_matches_manifest_constants() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let tools = server.tools();

        assert_eq!(tools.len(), 3);
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
        let expected: Vec<String> = TOOL_BASE_NAMES
            .iter()
            .map(|b| format!("{DEFAULT_TOOL_PREFIX}_{b}"))
            .collect();
        assert_eq!(names, expected, "tool names must match manifest constants");

        for t in &tools {
            assert!(
                t.description.as_ref().is_some_and(|d| !d.is_empty()),
                "tool {} must have a description",
                t.name
            );
            let schema = t.input_schema.as_ref();
            assert!(
                schema.get("type").is_some(),
                "tool {} must have an input schema with a type",
                t.name
            );
        }

        let coworker = &tools[0];
        let schema = coworker.input_schema.as_ref();
        let required = schema.get("required").and_then(|v| v.as_array()).map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or(""))
                .collect::<Vec<_>>()
        });
        assert!(
            required
                .as_ref()
                .is_some_and(|r| r.contains(&"prompt") && r.contains(&"cwd")),
            "coworker schema must require `prompt` and `cwd`, got {required:?}"
        );

        let task = &tools[1];
        let schema = task.input_schema.as_ref();
        let required = schema.get("required").and_then(|v| v.as_array()).map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or(""))
                .collect::<Vec<_>>()
        });
        assert!(
            required.as_deref() == Some(&["action"]),
            "task schema must require `action`, got {required:?}"
        );

        let server_tool = &tools[2];
        let schema = server_tool.input_schema.as_ref();
        let required = schema.get("required").and_then(|v| v.as_array()).map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or(""))
                .collect::<Vec<_>>()
        });
        assert!(
            required.as_deref() == Some(&["action"]),
            "server schema must require `action`, got {required:?}"
        );
    }

    // ------------------------------------------------------------------
    // stdio purity: spawn the binary, every stdout line is JSON-RPC
    // ------------------------------------------------------------------

    async fn spawn_and_handshake(
        args: &[&str],
        extra_env: &[(&str, &str)],
    ) -> (
        tokio::process::Child,
        tokio::io::BufReader<tokio::process::ChildStdout>,
        tokio::process::ChildStdin,
        crate::platform::TempDirGuard,
    ) {
        let ext = std::env::consts::EXE_SUFFIX;
        let mut bin = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("target/debug/castor{ext}"));
        if let Ok(exe) = std::env::current_exe() {
            for ancestor in exe.ancestors().skip(1) {
                let candidate = ancestor.join(format!("castor{ext}"));
                if candidate.is_file() {
                    bin = candidate;
                    break;
                }
                let debug_candidate = ancestor.join("debug").join(format!("castor{ext}"));
                if debug_candidate.is_file() {
                    bin = debug_candidate;
                    break;
                }
            }
        }
        let mut cmd = tokio::process::Command::new(&bin);
        // The child must die with the test even if the test panics before
        // `child.wait()`, so its state-dir handles release and the TempDirGuard
        // can remove the dir on Windows.
        cmd.kill_on_drop(true);
        cmd.args(args);
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd.env_clear();
        if let Ok(path) = std::env::var("PATH") {
            cmd.env("PATH", path);
        }
        // Guarded so the spawned child's state dir is removed when the test
        // ends — even on panic (the child has already exited by then).
        let state_guard = crate::platform::TempDirGuard::new("castor-mcp-test");
        let state_dir = state_guard.path().to_path_buf();
        cmd.env("CASTOR_STATE_DIR", state_dir.to_str().unwrap());
        cmd.env("CASTOR_DISABLE_DAEMONS", "1");
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("failed to spawn castor binary");
        let stdout = child.stdout.take().expect("no stdout");
        let stdin = child.stdin.take().expect("no stdin");
        (child, tokio::io::BufReader::new(stdout), stdin, state_guard)
    }

    async fn send_line(stdin: &mut tokio::process::ChildStdin, line: &str) {
        use tokio::io::AsyncWriteExt;
        stdin
            .write_all(format!("{line}\n").as_bytes())
            .await
            .expect("failed to write to stdin");
        stdin.flush().await.expect("failed to flush stdin");
    }

    async fn read_jsonrpc_line(
        reader: &mut tokio::io::BufReader<tokio::process::ChildStdout>,
    ) -> serde_json::Value {
        use tokio::io::AsyncBufReadExt;
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .await
            .expect("failed to read stdout line");
        let trimmed = line.trim();
        assert!(
            !trimmed.is_empty(),
            "stdout must not contain blank lines (JSON-RPC purity)"
        );
        let v: serde_json::Value = serde_json::from_str(trimmed)
            .unwrap_or_else(|e| panic!("stdout line is not valid JSON: {trimmed:?} ({e})"));
        assert!(
            v.get("jsonrpc").is_some(),
            "every stdout line must be a JSON-RPC object, got: {v}"
        );
        v
    }

    #[tokio::test]
    async fn stdio_initialize_over_closed_duplex() {
        // Drives the server-side handshake over an in-memory duplex pair so
        // the EOF path is deterministic and never touches process stdin: the
        // client half is dropped immediately, so the server reads EOF while
        // waiting for the `initialize` request and
        // `serve_server` returns `ServerInitializeError::ConnectionClosed`.
        use rmcp::transport::async_rw::AsyncRwTransport;
        let (client_half, server_half) = tokio::io::duplex(64);
        drop(client_half);
        let transport = AsyncRwTransport::<rmcp::RoleServer, _, _>::new_server(
            server_half,
            tokio::io::duplex(64).1,
        );
        let err = serve_server(CastorMcpServer::new(DEFAULT_TOOL_PREFIX), transport)
            .await
            .expect_err("a closed stdin half must fail the initialize handshake");
        assert!(
            matches!(
                err,
                rmcp::service::ServerInitializeError::ConnectionClosed(_)
            ),
            "closed duplex half must yield ConnectionClosed, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn stdio_purity_initialize_and_tools_list() {
        let (mut child, mut reader, mut stdin, _state_guard) =
            spawn_and_handshake(&[], &[("CASTOR_SYNC_TIMEOUT_SECS", "0")]).await;

        // 1. initialize
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.0.0"}}}"#,
        )
        .await;
        let init_resp = read_jsonrpc_line(&mut reader).await;
        assert_eq!(init_resp["id"], json!(1));
        assert!(
            init_resp.get("result").is_some(),
            "initialize must return a result, got: {init_resp}"
        );

        // 2. notifications/initialized
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        )
        .await;

        // 3. tools/list
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
        )
        .await;
        let list_resp = read_jsonrpc_line(&mut reader).await;
        assert_eq!(list_resp["id"], json!(2));
        let tools = list_resp["result"]["tools"]
            .as_array()
            .expect("tools/list result must contain a tools array");
        let names: Vec<&str> = tools
            .iter()
            .map(|t| t["name"].as_str().unwrap_or(""))
            .collect();
        let expected: Vec<String> = TOOL_BASE_NAMES
            .iter()
            .map(|b| format!("{DEFAULT_TOOL_PREFIX}_{b}"))
            .collect();
        assert_eq!(
            names, expected,
            "tools/list over stdio must match manifest constants"
        );

        // 4. tools/call coworker → real dispatch response
        send_line(
            &mut stdin,
            &format!(
                r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"{}","arguments":{{"prompt":"hello test","cwd":{}}}}}}}"#,
                expected[0],
                serde_json::to_string(&test_dispatch_cwd()).unwrap()
            ),
        )
        .await;
        let call_resp = read_jsonrpc_line(&mut reader).await;
        assert_eq!(call_resp["id"], json!(3));
        let text = call_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        assert!(
            text.contains("Castor Task Dispatched"),
            "coworker dispatch must return dispatch notification, got: {text}"
        );

        // Close stdin → server should exit cleanly.
        drop(stdin);
        let status = child.wait().await.expect("failed to wait for child");
        assert!(
            status.success(),
            "castor must exit cleanly after stdin closes, got: {status}"
        );
    }

    #[tokio::test]
    async fn stdio_purity_tool_prefix_env_override() {
        let (mut child, mut reader, mut stdin, _state_guard) =
            spawn_and_handshake(&[], &[("CASTOR_TOOL_PREFIX", "acme")]).await;

        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.0.0"}}}"#,
        )
        .await;
        let _ = read_jsonrpc_line(&mut reader).await;
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        )
        .await;
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
        )
        .await;
        let list_resp = read_jsonrpc_line(&mut reader).await;
        let names: Vec<&str> = list_resp["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec!["acme_coworker", "acme_task", "acme_server"],
            "CASTOR_TOOL_PREFIX must override the tool-name prefix"
        );

        drop(stdin);
        let _ = child.wait().await;
    }

    #[tokio::test]
    async fn default_subcommand_is_mcp_server() {
        let (mut child, mut reader, mut stdin, _state_guard) = spawn_and_handshake(&[], &[]).await;

        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.0.0"}}}"#,
        )
        .await;
        let init_resp = read_jsonrpc_line(&mut reader).await;
        assert_eq!(init_resp["id"], json!(1));
        assert!(
            init_resp.get("result").is_some(),
            "default subcommand must serve the MCP server, got: {init_resp}"
        );

        drop(stdin);
        let status = child.wait().await.expect("failed to wait for child");
        assert!(status.success());
    }

    #[tokio::test]
    async fn stdio_task_status_and_cancel() {
        let (mut child, mut reader, mut stdin, _state_guard) =
            spawn_and_handshake(&[], &[("CASTOR_SYNC_TIMEOUT_SECS", "0")]).await;

        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.0.0"}}}"#,
        )
        .await;
        let _ = read_jsonrpc_line(&mut reader).await;
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        )
        .await;

        // 1. Dispatch a task
        send_line(
            &mut stdin,
            &format!(
                r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"castor_coworker","arguments":{{"prompt":"check task test","cwd":{}}}}}}}"#,
                serde_json::to_string(&test_dispatch_cwd()).unwrap()
            ),
        )
        .await;
        let call_resp = read_jsonrpc_line(&mut reader).await;
        let text = call_resp["result"]["content"][0]["text"].as_str().unwrap();
        let task_id = text
            .split("/task/")
            .nth(1)
            .and_then(|s| s.split('/').next())
            .expect("must have task id in wait command");

        // 2. Query task status
        send_line(
            &mut stdin,
            &format!(
                r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"castor_task","arguments":{{"action":"status","task_id":"{task_id}"}}}}}}"#
            ),
        )
        .await;
        let status_resp = read_jsonrpc_line(&mut reader).await;
        let status_text = status_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(
            status_text.contains(task_id),
            "status response must mention task_id"
        );

        // 3. Cancel task
        send_line(
            &mut stdin,
            &format!(
                r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"castor_task","arguments":{{"action":"cancel","task_id":"{task_id}"}}}}}}"#
            ),
        )
        .await;
        let cancel_resp = read_jsonrpc_line(&mut reader).await;
        let cancel_text = cancel_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(
            cancel_text.contains("cancelled"),
            "cancel response must confirm cancellation, got: {cancel_text}"
        );

        // 4. Query stats
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"castor_task","arguments":{"action":"stats"}}}"#,
        )
        .await;
        let stats_resp = read_jsonrpc_line(&mut reader).await;
        let stats_text = stats_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            stats_text.contains("total_tasks"),
            "stats response must serialize Stats struct, got: {stats_text}"
        );

        drop(stdin);
        let status = child.wait().await.expect("child wait");
        assert!(status.success());
    }

    /// Regression (MCP stdout leak): `castor_server(action: "stop")` must
    /// never write non-JSON bytes to stdout. The stop path spawns OS kill
    /// helpers (`taskkill` on Windows, whose output starts with `SUCCESS: …`);
    /// if such a child inherits the server's stdout — the JSON-RPC pipe — the
    /// client fails with `invalid character 'S' looking for beginning of
    /// value` and every subsequent call breaks. This drives a real `stop`
    /// over stdio (with a recorded live engine pid so the kill path actually
    /// runs) and asserts every stdout line remains a JSON-RPC object, and
    /// that a follow-up call still parses.
    #[tokio::test]
    async fn stdio_purity_server_stop_never_leaks_child_output() {
        let t_all = std::time::Instant::now();
        let (state_guard, mut child, mut reader, mut stdin) =
            spawn_with_state_for_server_stop().await;
        let state_dir = state_guard.path().to_path_buf();
        eprintln!("[t] spawned {:?} state_dir={:?}", t_all.elapsed(), state_dir);

        // Record a live process as the engine so the stop path reaches the
        // recorded-tree kill (the taskkill / SIGKILL spawn under test). The
        // sleeper is a plain long-running child: the stop path kills it by
        // pid, so its own duration is irrelevant — it only has to outlive the
        // assertions below.
        let mut sleeper = if cfg!(windows) {
            std::process::Command::new("cmd")
                .args(["/c", "ping", "-n", "60", "127.0.0.1", ">nul"])
                .spawn()
                .unwrap()
        } else {
            std::process::Command::new("sleep")
                .arg("60")
                .spawn()
                .unwrap()
        };
        std::fs::write(
            state_dir.join("engine.pid"),
            json!({"pid": sleeper.id()}).to_string(),
        )
        .unwrap();
        eprintln!("[t] pid file written: {:?} exists={}", state_dir.join("engine.pid"), state_dir.join("engine.pid").exists());

        // initialize + initialized
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.0.0"}}}"#,
        )
        .await;
        let _ = read_jsonrpc_line(&mut reader).await;
        eprintln!("[t] init {:?}", t_all.elapsed());
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        )
        .await;
        eprintln!("[t] notified {:?}", t_all.elapsed());

        // castor_server(action: "stop", force: true)
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"castor_server","arguments":{"action":"stop","force":true}}}"#,
        )
        .await;
        let resp = read_jsonrpc_line(&mut reader).await;
        eprintln!("[t] stop resp {:?}", t_all.elapsed());
        assert_eq!(
            resp["id"],
            json!(2),
            "the stop response must be a JSON-RPC object, got: {resp}"
        );
        assert!(
            resp["result"].is_object() || resp["error"].is_object(),
            "stop must return a structured result or error, got: {resp}"
        );

        // A follow-up call must still parse: the leak's signature was that
        // ONE stray non-JSON byte broke every later response.
        send_line(
            &mut stdin,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"castor_server","arguments":{"action":"status"}}}"#,
        )
        .await;
        let follow = read_jsonrpc_line(&mut reader).await;
        eprintln!("[t] follow {:?}", t_all.elapsed());
        assert_eq!(follow["id"], json!(3), "follow-up call corrupted: {follow}");

        let _ = sleeper.kill();
        let _ = sleeper.wait();
        eprintln!("[t] sleeper dead {:?}", t_all.elapsed());
        drop(stdin);
        let _ = child.wait().await;
        eprintln!("[t] child gone {:?}", t_all.elapsed());
    }

    /// Spawn the MCP server with a caller-chosen state dir (so a test can
    /// seed `engine.pid` before the `stop` call reads it).
    async fn spawn_with_state_for_server_stop() -> (
        crate::platform::TempDirGuard,
        tokio::process::Child,
        tokio::io::BufReader<tokio::process::ChildStdout>,
        tokio::process::ChildStdin,
    ) {
        let ext = std::env::consts::EXE_SUFFIX;
        let mut bin = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("target/debug/castor{ext}"));
        if let Ok(exe) = std::env::current_exe() {
            for ancestor in exe.ancestors().skip(1) {
                let candidate = ancestor.join(format!("castor{ext}"));
                if candidate.is_file() {
                    bin = candidate;
                    break;
                }
                let debug_candidate = ancestor.join("debug").join(format!("castor{ext}"));
                if debug_candidate.is_file() {
                    bin = debug_candidate;
                    break;
                }
            }
        }
        let state_guard = crate::platform::TempDirGuard::new("castor-mcp-stop-test");
        let state_dir = state_guard.path().to_path_buf();
        let mut cmd = tokio::process::Command::new(&bin);
        cmd.kill_on_drop(true);
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd.env_clear();
        if let Ok(path) = std::env::var("PATH") {
            cmd.env("PATH", path);
        }
        cmd.env("CASTOR_STATE_DIR", state_dir.to_str().unwrap());
        cmd.env("CASTOR_DISABLE_DAEMONS", "1");
        let mut child = cmd.spawn().expect("failed to spawn castor binary");
        let stdout = child.stdout.take().expect("no stdout");
        let stdin = child.stdin.take().expect("no stdin");
        (state_guard, child, tokio::io::BufReader::new(stdout), stdin)
    }

    #[test]
    fn format_live_turn_status_surfaces_turn_tokens_ttft_tps_and_last_tool() {
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!(
            "castor_live_status_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);

        let session_id = "sess_live_1";
        let session_dir = state.sessions().join(session_id);
        std::fs::create_dir_all(&session_dir).unwrap();
        let events = session_dir.join("events.jsonl");

        // Two dispatch turns (only the last metrics must win) plus tool
        // results; the last tool that ran must be surfaced.
        let mut f = std::fs::File::create(&events).unwrap();
        writeln!(
            f,
            r#"{{"type":"dispatch","turn":1,"metrics":{{"prompt_tokens":100,"cached_tokens":20,"ttft_ms":400,"tokens_per_sec":12.5,"reasoning_tokens":7}}}}"#
        )
        .unwrap();
        writeln!(f, r#"{{"type":"tool_result","turn":2,"name":"read_file"}}"#).unwrap();
        writeln!(
            f,
            r#"{{"type":"dispatch","turn":3,"metrics":{{"prompt_tokens":250,"cached_tokens":180,"ttft_ms":95.4,"tokens_per_sec":42.0,"reasoning_tokens":33}}}}"#
        )
        .unwrap();
        writeln!(f, r#"{{"type":"tool_result","turn":4,"name":"bash"}}"#).unwrap();
        f.flush().unwrap();
        drop(f);

        let rec = crate::task::registry::TaskRecord {
            id: "task_live_1".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: session_id.into(),
            pid: None,
            heartbeat: 0,
            pid_scope: None,
            created_at: 0,
            started_at: Some(0),
            ended_at: None,
        };

        let line = format_live_turn_status(&state, &rec).expect("live status line");
        assert!(line.starts_with("Live: "), "line: {line}");
        assert!(line.contains("elapsed="), "line: {line}");
        // Latest dispatch wins (turn 3, prompt 250, cached 180, ttft 95).
        assert!(line.contains("turn=3 "), "line: {line}");
        assert!(line.contains("prompt_tokens=250"), "line: {line}");
        assert!(line.contains("cached_tokens=180"), "line: {line}");
        assert!(line.contains("ttft_ms=95"), "line: {line}");
        assert!(line.contains("tok_per_s=42.0"), "line: {line}");
        // Latest tool_result name wins.
        assert!(line.contains("last_tool=bash"), "line: {line}");

        // No ledger → None (omitted from the status response).
        let ghost = StateDir::new(dir.join("ghost"));
        let ghost_rec = crate::task::registry::TaskRecord {
            session_id: "does_not_exist".into(),
            ..rec.clone()
        };
        assert!(format_live_turn_status(&ghost, &ghost_rec).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------
    // Worker-binary resolution: EXE_SUFFIX-aware fallbacks plus fresh
    // release dogfooding (the dev_swap_binary.ps1 hot-swap flow).
    // ------------------------------------------------------------------

    #[test]
    fn resolve_worker_bin_prefers_newer_canonical_release_binary() {
        let dir = std::env::temp_dir().join(format!(
            "castor_resolve_bin_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("target/release")).unwrap();
        std::fs::create_dir_all(dir.join("fake_deps")).unwrap();

        let name = worker_bin_name();
        // current_exe: a deps/ test binary stand-in.
        let exe = dir.join("fake_deps").join("castor_test_exe");
        std::fs::write(&exe, b"old test binary").unwrap();

        let release = dir.join("target/release").join(&name);

        // No canonical binary yet: current_exe wins (historical behavior).
        assert_eq!(resolve_worker_bin_with(&exe, &dir), exe);

        // A freshly built canonical release binary NEWER than current_exe
        // is dogfooded by spawned __worker processes. Use explicit mtimes so
        // coarse-granularity filesystems never tie or spin.
        let base = std::time::SystemTime::now();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&exe)
            .unwrap()
            .set_modified(base)
            .unwrap();
        std::fs::write(&release, b"fresh release binary").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&release)
            .unwrap()
            .set_modified(base + std::time::Duration::from_secs(10))
            .unwrap();
        assert_eq!(resolve_worker_bin_with(&exe, &dir), release);

        // An OLDER canonical binary must NOT displace a live current_exe
        // (e.g. a stale target/release after an installed copy upgrade).
        std::fs::write(&exe, b"newer installed binary").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&exe)
            .unwrap()
            .set_modified(base + std::time::Duration::from_secs(20))
            .unwrap();
        assert_eq!(resolve_worker_bin_with(&exe, &dir), exe);

        // A missing current_exe falls back to the EXE_SUFFIX canonical path.
        let missing = dir.join("fake_deps").join("gone");
        assert_eq!(resolve_worker_bin_with(&missing, &dir), release);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_worker_bin_uses_exe_suffix_candidates() {
        // The fallback candidates must carry the platform executable suffix
        // (`.exe` on Windows) so a spawned worker can actually exec them.
        let name = worker_bin_name();
        if cfg!(windows) {
            assert!(
                name.ends_with(".exe"),
                "worker bin name must carry .exe: {name}"
            );
        } else {
            assert_eq!(name, "castor");
        }
        // resolve_worker_bin() itself must always yield an existing path or
        // the unmodified current_exe (never a suffix-less castor).
        let bin = CastorMcpServer::resolve_worker_bin();
        assert!(bin.exists() || bin.to_string_lossy().ends_with(&name));
    }

    /// Seed a task record whose pid belongs to a foreign OS/pid namespace and
    /// whose pid (1) would look ALIVE to a local probe. A scope-blind kill
    /// path would `kill_process_tree(1)`; the scope guard must skip it while
    /// still cancelling the record. Returns the task id.
    fn seed_foreign_scope_task(state: &crate::state::StateDir, id: &str) {
        let dir = state.tasks();
        std::fs::create_dir_all(&dir).unwrap();
        let rec = serde_json::json!({
            "id": id,
            "status": "executing",
            "prompt": "foreign worker",
            "cwd": "/tmp",
            "session_id": "sf",
            "pid": 1,
            "pid_scope": "foreign-os-scope",
            "heartbeat": crate::platform::now_epoch_ms(),
            "created_at": crate::platform::now_epoch_ms(),
            "started_at": crate::platform::now_epoch_ms(),
        });
        std::fs::write(dir.join(format!("{id}.json")), rec.to_string()).unwrap();
    }

    #[test]
    fn kill_task_tree_if_local_skips_foreign_scopes() {
        // The guard both MCP kill paths go through: a foreign scope must
        // never reach kill_process_tree. Pid 1 is the tripwire — a
        // scope-blind call would taskkill/SIGKILL it.
        assert!(!crate::platform::pid_scope_is_local(Some("foreign-os")));
        assert!(crate::platform::pid_scope_is_local(Some(crate::platform::host_scope())));
        // Legacy unscoped records are assumed local (documented contract).
        assert!(crate::platform::pid_scope_is_local(None));
        // Inert foreign call: must not panic or signal anything.
        kill_task_tree_if_local(Some(1), Some("foreign-os"));
    }

    #[tokio::test]
    async fn seeded_foreign_scope_task_is_skipped_by_reaper_and_cancelled() {
        // End-to-end at the data layer the MCP handlers act on: a seeded
        // foreign-scope executing record is left alone by the scope-aware
        // disk reaper (the foreign pid is never probed), and the registry
        // cancel path terminalizes it without touching the pid.
        let guard = crate::platform::TempDirGuard::new("castor-mcp-foreign-data");
        let state = crate::state::StateDir::new(guard.path().to_path_buf());
        state.ensure().unwrap();
        seed_foreign_scope_task(&state, "task_foreign_data_1");
        let reg = crate::task::registry::TaskRegistry::new(&state);

        let _ = reg.reap_orphans_disk().await;
        let rec = reg.get("task_foreign_data_1").await.unwrap();
        assert_eq!(rec.status, crate::task::registry::TaskStatus::Executing);
        assert_eq!(rec.pid_scope.as_deref(), Some("foreign-os-scope"));

        let _ = reg
            .cancel("task_foreign_data_1", Some("Cancelled by request.".into()))
            .await;
        let rec = reg.get("task_foreign_data_1").await.unwrap();
        assert_eq!(rec.status, crate::task::registry::TaskStatus::Cancelled);
    }

    /// The sync-window record resolution must retry `read_disk` while the
    /// record is still non-terminal: a worker whose terminal transition
    /// landed on disk after the `child.wait()` return (flush lag) must be
    /// observed as `completed`, never misreported as a no-record failure.
    #[tokio::test]
    async fn sync_window_retries_disk_until_terminal() {
        let guard = crate::platform::TempDirGuard::new("castor-mcp-sync-flush");
        let state = crate::state::StateDir::new(guard.path().to_path_buf());
        state.ensure().unwrap();
        let registry = crate::task::registry::TaskRegistry::new(&state);
        let task_id = registry.create("p", "/tmp", "sess_sync").await.unwrap();

        // Simulate the flush race: the disk mirror still reads non-terminal
        // (`queued`) when the sync window first looks, then turns terminal a
        // moment later — inside the 5x50ms retry budget.
        let path = registry.task_path(&task_id);
        let writer = {
            let path = path.clone();
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                let rec = crate::task::registry::TaskRecord {
                    id: "t".into(),
                    status: crate::task::registry::TaskStatus::Completed,
                    reason: Some("done".into()),
                    output: None,
                    prompt: "p".into(),
                    cwd: "/tmp".into(),
                    session_id: "sess_sync".into(),
                    pid: None,
                    pid_scope: None,
                    heartbeat: crate::platform::now_epoch_ms(),
                    created_at: 0,
                    started_at: None,
                    ended_at: Some(crate::platform::now_epoch_ms()),
                };
                std::fs::write(&path, serde_json::to_string_pretty(&rec).unwrap()).unwrap();
            })
        };

        let rec = CastorMcpServer::resolve_sync_window_record(&registry, &task_id)
            .await
            .expect("a record must be resolved");
        writer.await.unwrap();

        assert_eq!(
            rec.status,
            crate::task::registry::TaskStatus::Completed,
            "the retry must catch the late terminal flush instead of reporting a no-record failure"
        );
    }

    // ------------------------------------------------------------------
    // Handler-surface tests: argument validation, task actions, server
    // actions, and the live-turn status renderer's edge cases.
    // ------------------------------------------------------------------

    /// `parse_coworker_args` validation surface: missing arguments, an
    /// invalid-JSON shape, an empty prompt, a bad reasoning tier, and a
    /// missing cwd are all typed errors; a valid minimal dispatch clamps
    /// `timeout_ms` into the safe bounds.
    #[test]
    fn parse_coworker_args_validation_surface() {
        // Missing arguments entirely.
        let err = CastorMcpServer::parse_coworker_args(None).unwrap_err();
        assert!(err.contains("Missing arguments"), "{err}");

        // Wrong shape (not an object).
        let err = CastorMcpServer::parse_coworker_args(Some(json!("nope"))).unwrap_err();
        assert!(err.contains("Invalid coworker arguments"), "{err}");

        // Empty prompt.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"prompt": "  ", "cwd": "/tmp"})))
            .unwrap_err();
        assert!(err.contains("Prompt cannot be empty"), "{err}");

        // Bad reasoning tier.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "do the thing",
            "cwd": "/tmp",
            "reasoning_effort": "MAX",
        })))
        .unwrap_err();
        assert!(err.contains("reasoning_effort") || err.contains("tier"), "{err}");

        // Missing / non-directory cwd.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"prompt": "x", "cwd": ""})))
            .unwrap_err();
        assert!(!err.is_empty());

        // Valid dispatch: timeout clamps into the safe bounds.
        let params = CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "do the thing",
            "cwd": std::env::temp_dir().to_string_lossy(),
            "timeout_ms": 1,
        })))
        .expect("valid dispatch must parse");
        assert!(params.timeout_ms.unwrap() >= 10_000, "timeout must clamp up");
    }

    /// `handle_task` argument-validation and action surface: missing
    /// arguments, invalid arguments, an unknown action, and the per-action
    /// `task_id` requirement all fail fast with a typed error.
    #[tokio::test]
    async fn handle_task_argument_and_action_errors() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);

        // Missing arguments.
        let res = server.handle_task(None).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Missing arguments"), "{text}");

        // Invalid arguments (wrong sh        // Invalid arguments (wrong shape).
        let res = server.handle_task(Some(json!("nope"))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Invalid task arguments"), "{text}");

        // Unknown action.
        let res = server.handle_task(Some(json!({"action": "teleport"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Unknown action"), "{text}");
        assert!(text.contains("teleport"), "{text}");

        // `status` without a task_id.
        let res = server.handle_task(Some(json!({"action": "status"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("task_id"), "{text}");

        // `cancel` without a task_id.
        let res = server.handle_task(Some(json!({"action": "cancel"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("task_id"), "{text}");

        // `kill` shares the cancel arm: same task_id requirement.
        let res = server.handle_task(Some(json!({"action": "kill"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("task_id"), "{text}");
    }

    #[test]
    fn status_text_includes_live_block_for_queued_task() {
        let dir = std::env::temp_dir().join(format!(
            "castor_status_live_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let sess = state.sessions().join("sess_live");
        std::fs::create_dir_all(&sess).unwrap();
        std::fs::write(
            sess.join("events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":3,\"metrics\":{\"prompt_tokens\":1200,\"cached_tokens\":800}}\n",
        )
        .unwrap();

        let rec = crate::task::registry::TaskRecord {
            id: "task_live".into(),
            status: crate::task::registry::TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_live".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: crate::platform::now_epoch_ms(),
            started_at: None,
            ended_at: None,
        };
        let text = status_text(&state, 18021, &rec);
        assert!(text.contains("status=queued"), "{text}");
        assert!(text.contains("turn=3"), "{text}");
        assert!(text.contains("prompt_tokens=1200"), "{text}");
        assert!(text.contains("castor wait task_live"), "{text}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `format_live_turn_status` on a ledger larger than the 64 KiB tail
    /// window: the reader seeks to the tail, drops the possibly-partial
    /// first line, and still resolves the latest dispatch metrics.
    #[test]
    fn format_live_turn_status_reads_tail_of_large_ledger() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_tail_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            id: "task_tail".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_tail".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
        };

        let sess = state.sessions().join("sess_tail");
        std::fs::create_dir_all(&sess).unwrap();
        let events = sess.join("events.jsonl");

        // Pad well past the 64 KiB tail window with filler events, then a
        // final dispatch carrying the metrics the status line must surface.
        let mut ledger = String::new();
        let filler = "{\"type\":\"filler\",\"pad\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}\n";
        while ledger.len() < 70 * 1024 {
            ledger.push_str(filler);
        }
        ledger.push_str(
            "{\"type\":\"dispatch\",\"turn\":9,\"metrics\":{\"prompt_tokens\":4321,\"cached_tokens\":0,\"ttft_ms\":12.4,\"tokens_per_sec\":55.5},\"tool_calls\":[{\"name\":\"bash\"}]}\n",
        );
        std::fs::write(&events, ledger).unwrap();

        let line = format_live_turn_status(&state, &rec)
            .expect("tail-window ledger must yield a status line");
        assert!(line.contains("turn=9"), "{line}");
        assert!(line.contains("prompt_tokens=4321"), "{line}");
        assert!(line.contains("ttft_ms=12"), "{line}");
        assert!(line.contains("tok_per_s=55.5"), "{line}");
        assert!(line.contains("last_tool=bash"), "{line}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `format_live_turn_status` surfaces the `tool_result` ledger event as
    /// the running tool (the real event shape the runner emits).
    #[test]
    fn format_live_turn_status_surfaces_tool_result_event() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_tr_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            id: "task_tr".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_tr".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
        };
        let sess = state.sessions().join("sess_tr");
        std::fs::create_dir_all(&sess).unwrap();
        std::fs::write(
            sess.join("events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1}\n{\"type\":\"tool_result\",\"name\":\"read_file\"}\n",
        )
        .unwrap();
        let line = format_live_turn_status(&state, &rec).expect("must yield a line");
        assert!(line.contains("last_tool=read_file"), "{line}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `resolve_worker_bin` always yields an existing path: with the real
    /// test binary present it resolves to a path that exists (the dogfood
    /// candidate, the current exe, or a platform fallback).
    #[test]
    fn resolve_worker_bin_returns_existing_path() {
        let bin = CastorMcpServer::resolve_worker_bin();
        assert!(bin.exists(), "resolved worker bin must exist: {}", bin.display());
    }

    /// path. The state-dir / config-load failure branches are exercised by
    /// the stdio-level tests; here we pin the pure validation surface.
    #[tokio::test]
    async fn handle_server_argument_errors() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);

        // Missing arguments.
        let res = server.handle_server(None).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Missing arguments"), "{text}");

        // Invalid arguments (wrong shape).
        let res = server.handle_server(Some(json!("nope"))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Invalid server arguments"), "{text}");

        // Unknown action: `run_server` returns a typed error string.
        let res = server.handle_server(Some(json!({"action": "reboot"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("unknown action"), "{text}");
    }

    /// `format_live_turn_status` edge cases: an empty ledger yields `None`,
    /// malformed JSONL lines are skipped without failing, a dispatch with no
    /// metrics renders `-` placeholders, and a `tool` (defensive) event
    /// updates the last-tool field.
    #[test]
    fn format_live_turn_status_edge_cases() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_edge_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            id: "task_edge".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_edge".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
        };

        // No ledger at all → None.
        assert!(format_live_turn_status(&state, &rec).is_none());

        let sess = state.sessions().join("sess_edge");
        std::fs::create_dir_all(&sess).unwrap();
        let events = sess.join("events.jsonl");

        // Empty file → None (no dispatch ever seen).
        std::fs::write(&events, "").unwrap();
        assert!(format_live_turn_status(&state, &rec).is_none());

        // Malformed lines are skipped; a bare dispatch (no metrics) renders
        // `-` placeholders; the defensive `tool` event updates last_tool.
        std::fs::write(
            &events,
            "{ not json\n\n{\"type\":\"dispatch\",\"turn\":2}\n{\"type\":\"tool\",\"name\":\"bash\"}\n",
        )
        .unwrap();
        let line = format_live_turn_status(&state, &rec).expect("dispatch must yield a line");
        assert!(line.contains("turn=2"), "{line}");
        assert!(line.contains("prompt_tokens=-"), "{line}");
        assert!(line.contains("cached_tokens=-"), "{line}");
        assert!(line.contains("ttft_ms=-"), "{line}");
        assert!(line.contains("tok_per_s=-"), "{line}");
        assert!(line.contains("last_tool=bash"), "{line}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `status_text` renders every terminal and live status shape: the
    /// failed/rejected reason line, the cancelled one-liner, and the queued
    /// live block with the wait command.
    #[test]
    fn status_text_renders_every_status_shape() {
        let dir = std::env::temp_dir().join(format!(
            "castor_status_shapes_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);

        let base = || crate::task::registry::TaskRecord {
            id: "task_shape".into(),
            status: crate::task::registry::TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_shape".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: crate::platform::now_epoch_ms(),
            started_at: None,
            ended_at: None,
        };

        // Failed with a reason.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::Failed;
        rec.reason = Some("boom".into());
        let text = status_text(&state, 18021, &rec);
        assert!(text.contains("status=failed"), "{text}");
        assert!(text.contains("boom"), "{text}");

        // Failed without a reason: the canned fallback.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::Failed;
        let text = status_text(&state, 18021, &rec);
        assert!(text.contains("Unknown failure"), "{text}");

        // Rejected decomposition.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::RejectedDecomposition;
        rec.reason = Some("gate".into());
        let text = status_text(&state, 18021, &rec);
        assert!(text.contains("status=rejected_decomposition"), "{text}");

        // Cancelled: the one-liner.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::Cancelled;
        let text = status_text(&state, 18021, &rec);
        assert_eq!(text, "[task] id=task_shape status=cancelled", "{text}");

        // Queued: the live block with the wait command.
        let rec = base();
        let text = status_text(&state, 18021, &rec);
        assert!(text.contains("status=queued"), "{text}");
        assert!(text.contains("castor wait task_shape"), "{text}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
