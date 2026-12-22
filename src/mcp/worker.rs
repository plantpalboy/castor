//! In-process background worker for Castor coworker tasks.
//!
//! Dispatched jobs run as in-process tokio tasks inside the MCP server
//! (spawned by `crate::mcp::handle_coworker`); the process-local registry
//! below maps each live task id to its [`tokio::task::AbortHandle`] so
//! cancel paths can abort a job by id.
//!
//! **Prompt composition (KV prefix stability).** The system prompt is a pure
//! function of the *workspace* (static persona + `[Workspace]` root + the
//! deterministic `[Workspace Skeleton]` + the active-skills index) and is
//! **byte-identical across every prompt and every resumed session** in the same
//! workspace — that is the warm KV prefix that makes resumed continuations
//! cache-hit from token 0. The only variable context (the CPG/PPR
//! retrieved-code block) is built separately and attached to the **user
//! message**, never the system prompt, so a new prompt never perturbs the
//! cached prefix.
//!
//! The worker:
//! 1. Takes a [`JobSpec`] directly (no intermediate serialization).
//! 2. Runs the DGI gatekeeper classification; a rejected dispatch fails
//!    fast before any lease is held.
//! 3. Acquires an execution slot from the FIFO [`TaskGate`] (a queued task
//!    whose record turns terminal — e.g. cancelled — aborts without claiming).
//! 4. Transitions the task status to `Executing` in [`TaskRegistry`] and records its PID.
//! 5. Sets up the session [`EventLogger`], indexes relevant skills, and prepares [`CompositeExecutor`].
//! 6. Drives [`crate::runner::run_session`].
//! 7. Mirrors terminal status (`Completed` or `Failed`) to [`TaskRegistry`].
//! 8. Releases the slot (RAII `SlotGuard`) on every exit path.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::json;

use crate::config::Config;
use crate::engine::EngineClient;
use crate::runner::events::EventLogger;
use crate::runner::{self, ChatEngine};
use crate::skills;
use crate::state::StateDir;
use crate::task::registry::{TaskRegistry, TaskStatus};
use crate::task::semaphore::{GateError, TaskGate};
use crate::tools::CompositeExecutor;
use crate::tools::extensions::ExtensionBridge;

use super::receipt;

/// A dispatched job specification, consumed directly by the in-process
/// worker task (no serialization round-trip).
#[derive(Debug, Clone, Default)]
pub struct JobSpec {
    pub task_id: String,
    pub prompt: String,
    pub cwd: String,
    pub session_id: String,
    pub reasoning_effort: Option<String>,
    pub extensions: Option<Vec<String>>,
    pub skills: Option<Vec<String>>,
    pub test_command: Option<String>,
    pub timeout_ms: Option<u64>,
    /// In-memory-only config overrides applied on top of the loaded config
    /// for this dispatch (never written back to user config). `None` fields
    /// keep the loaded value.
    pub overrides: ConfigOverrides,
}

/// In-memory config overrides for a single dispatch.
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub dgi_enabled: Option<bool>,
    pub sandbox_level: Option<crate::config::SandboxLevel>,
    /// Per-dispatch `reasoning_effort` tier; `None` keeps the configured
    /// session tier (default `high`).
    pub reasoning_effort: Option<String>,
}

impl ConfigOverrides {
    /// Apply every set override onto `config` in place.
    pub fn apply(&self, config: &mut Config) {
        if let Some(m) = &self.model {
            config.model = Some(m.clone());
        }
        if let Some(b) = &self.base_url {
            config.base_url = Some(b.clone());
        }
        if let Some(k) = &self.api_key {
            config.api_key = Some(k.clone());
        }
        if let Some(d) = self.dgi_enabled {
            config.dgi_enabled = d;
        }
        if let Some(s) = self.sandbox_level {
            config.sandbox_level = s;
        }
        if let Some(e) = &self.reasoning_effort {
            config.reasoning_effort = e.clone();
        }
    }
}

/// Per-phase boot timings recorded in the session ledger's `dispatch_boot`
/// event. Every phase elapsed since the previous one, so the fields sum to
/// `total_boot_ms` (the span from job start to slot acquisition).
#[derive(Debug, Default, serde::Serialize)]
pub struct BootTimings {
    /// Engine canary/readiness gate (`ensure_running`).
    pub canary_ms: u64,
    /// Wedge-heal round (stop + boot + re-verify); zero when no heal ran.
    pub heal_ms: u64,
    /// DGI gatekeeper probe + verdict.
    pub dgi_ms: u64,
    /// Workspace/skills/system-prompt construction plus user-turn augmentation.
    pub cpg_ms: u64,
    /// Waiting on the FIFO execution-slot gate.
    pub slot_wait_ms: u64,
    /// Total from job start to slot acquisition.
    pub total_boot_ms: u64,
}

fn now_epoch_ms() -> u64 {
    crate::platform::now_epoch_ms()
}

/// The one process-wide lock serializing every `CASTOR_STATE_DIR` env pin in
/// the test suite: the worker tests below AND the `mcp`/`cli`/`config`
/// env-mutating tests all take THIS mutex (via `config::ENV_LOCK`), so a
/// worker-test pin can never flip the state dir out from under a concurrently
/// running `handle_task` test (or vice versa).
#[cfg(test)]
fn state_dir_env_lock() -> &'static tokio::sync::Mutex<()> {
    &crate::config::ENV_LOCK
}

/// Process-local registry of the in-flight in-process worker tasks, keyed by
/// task id. Cancel paths abort a live worker through this map; every entry
/// is removed when its task finishes.
fn worker_registry() -> &'static Mutex<HashMap<String, tokio::task::AbortHandle>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, tokio::task::AbortHandle>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register the abort handle of the currently running worker task under its
/// task id. Call as the first statement of an in-process worker task so
/// cancel paths can abort it by id.
pub fn register_in_process_worker(task_id: &str, handle: tokio::task::AbortHandle) {
    if let Ok(mut map) = worker_registry().lock() {
        map.insert(task_id.to_string(), handle);
    }
}

/// Abort a worker task by id (no-op when no such task is in flight).
pub fn abort_in_process_worker(task_id: &str) {
    let handle = worker_registry()
        .lock()
        .ok()
        .and_then(|mut map| map.remove(task_id));
    if let Some(handle) = handle {
        handle.abort();
    }
}

/// Abort every in-flight worker task and clear the registry (cancel-all
/// paths).
pub fn abort_all_in_process_workers() {
    if let Ok(mut map) = worker_registry().lock() {
        for (_, handle) in map.drain() {
            handle.abort();
        }
    }
}

/// Drop a registry entry without aborting (used when a worker task finishes
/// on its own, so its abort handle never lingers).
pub fn remove_in_process_worker(task_id: &str) {
    if let Ok(mut map) = worker_registry().lock() {
        map.remove(task_id);
    }
}

/// Resolve the wall-clock deadline for a job: `spec.timeout_ms` when set
/// (the caller has already clamped it into safe bounds), else `None` (no
/// ceiling). Pure so the deadline arithmetic is unit-testable.
pub fn resolve_deadline(spec: &JobSpec) -> Option<std::time::Duration> {
    spec.timeout_ms
        .filter(|ms| *ms > 0)
        .map(std::time::Duration::from_millis)
}

/// Probe the repository containing `cwd`'s HEAD commit and dirty state
/// without blocking worker launch. `cwd` is the dispatch's explicit working
/// directory and may be a nested subdirectory of a git repo: containment is
/// checked with `rev-parse --is-inside-work-tree` (not a `.git` marker on
/// `cwd` itself), and the dirty check is scoped with `-- .` so changes in
/// unrelated sibling directories do not mark a clean subdir dirty. Returns
/// `(None, None)` when `cwd` is not inside a work tree, or runs
/// `rev-parse HEAD` and `status --porcelain --untracked-files=no -- .`
/// concurrently with a 1500 ms wall-clock budget.
pub async fn probe_git_provenance(cwd: &std::path::Path) -> (Option<String>, Option<bool>) {
    let inside = tokio::process::Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["rev-parse", "--is-inside-work-tree"])
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true)
        .output()
        .await;
    match inside {
        Ok(out)
            if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "true" => {}
        _ => return (None, None),
    }

    let head_fut = async {
        tokio::process::Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["rev-parse", "HEAD"])
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
    };
    let status_fut = async {
        tokio::process::Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["status", "--porcelain", "--untracked-files=no", "--", "."])
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
    };

    let Ok((head_res, status_res)) =
        tokio::time::timeout(std::time::Duration::from_millis(1500), async {
            tokio::join!(head_fut, status_fut)
        })
        .await
    else {
        return (None, None);
    };

    let base_commit = match head_res {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if s.is_empty() { None } else { Some(s) }
        }
        _ => None,
    };
    let git_dirty = match status_res {
        Ok(out) if out.status.success() => {
            Some(!String::from_utf8_lossy(&out.stdout).trim().is_empty())
        }
        _ => None,
    };

    (base_commit, git_dirty)
}

/// Build the worker system prompt in strict low-churn → high-churn KV prefix
/// order so the Turn-1 prefix is byte-for-byte stable across sessions in the
/// same workspace:
///   (a) Static persona, invariants, and tool-routing hierarchy (most stable)
///   (b) `[Workspace]` root, then the deterministic `[Workspace Skeleton]`
///   (c) The active-skills index (highest churn — skills can vary per dispatch)
///
/// **Byte-identical, workspace-deterministic.** This is a pure function of the
/// workspace's stable shape and the build — *not* of the dispatch prompt or any
/// per-run context. The CPG/PPR retrieved-code block is **deliberately excluded
/// here**; it attaches to the user message (see
/// [`build_user_turn_augmentation`]) so the system prompt stays a 100%
/// deterministic warm KV prefix that resumed sessions reuse byte-for-byte.
///
/// Thin delegation to the canonical contract builder in
/// [`crate::contracts::local`], the single source of truth for the worker
/// system-prompt bytes; the Local-facing registry entry
/// `local.worker-system-prompt` describes exactly these bytes.
pub fn build_worker_system_prompt(
    workspace_root: &std::path::Path,
    skeleton_enabled: bool,
    skeleton: &str,
    skills_index: &str,
) -> String {
    crate::contracts::local::build_system_prompt(
        workspace_root,
        skeleton_enabled,
        skeleton,
        skills_index,
    )
}

/// Build the **variable** Turn-1 augmentation block attached to the **user
/// message** (never the system prompt), keeping the system prompt a stable
/// KV prefix (see [`build_worker_system_prompt`]).
///
/// The block contains the CPG/PPR retrieved-code context — prompt-specific, so
/// it must never land in the system prompt. It is computed only when the
/// workspace-skeleton prefix is enabled; `build_prompt_retrieved_context`
/// yields an empty string when the `ast` feature is disabled, so this is a
/// single call path regardless of feature configuration.
///
/// Returns an empty string when there is neither CPG context nor a
/// verification command, in which case the caller uses the raw dispatch
/// prompt untouched (preserving the fresh `[system, user]` byte shape for
/// zero-invalidation retries).
///
/// The DGI gatekeeper is strictly binary ADMIT/REJECT and never injects any
/// text into the worker prompt: a rejected dispatch fails fast before the
/// session starts, and an admitted dispatch proceeds with the raw prompt.
///
/// `test_command` (when present) is appended as an explicit required
/// verification contract block — **always on the user turn, never the system
/// prompt**, so the byte-identical warm KV prefix invariant holds.
pub async fn build_user_turn_augmentation(
    workspace_root: &std::path::Path,
    skeleton_enabled: bool,
    prompt: &str,
    test_command: Option<&str>,
    cpg_cache_enabled: bool,
) -> String {
    let mut aug = String::new();

    // CPG/PPR retrieved-code context (prompt-specific). The tree-sitter graph
    // build + PPR walk is CPU-bound synchronous work, so it runs on the
    // blocking pool (`spawn_blocking`) to keep the Tokio reactor threads free.
    if skeleton_enabled {
        let workspace_root = workspace_root.to_path_buf();
        let prompt = prompt.to_string();
        let ctx = tokio::task::spawn_blocking(move || {
            runner::skeleton::build_prompt_retrieved_context(
                &workspace_root,
                &prompt,
                cpg_cache_enabled,
            )
        })
        .await
        .unwrap_or_default();
        if !ctx.is_empty() {
            aug.push_str(&ctx);
        }
    }

    // The dispatch-supplied verification command: an explicit required
    // verification contract on the *user* turn (user-specific, so it must
    // never perturb the system-prompt KV prefix).
    if let Some(cmd) = test_command.map(str::trim).filter(|c| !c.is_empty()) {
        if !aug.is_empty() {
            aug.push('\n');
        }
        aug.push_str(&format!(
            "[Required Verification Command]\nBefore concluding, you MUST run this exact \
             verification command via `bash` and confirm clean output: `{cmd}`\n"
        ));
    }

    aug
}

/// Cadence of the worker heartbeat refresh. The boot reaper reaps an
/// `executing` task whose pid it cannot probe once the heartbeat is 60 s old,
/// so a long turn (or a cross-OS reader that cannot probe the pid at all) must
/// never see a gap anywhere near that.
const HEARTBEAT_MS: u64 = 15_000;

/// Refreshes the task heartbeat until the run ends; aborts on drop so a
/// finished run never keeps writing to a terminal record.
struct HeartbeatGuard(tokio::task::JoinHandle<()>);

impl HeartbeatGuard {
    fn spawn(registry: TaskRegistry, task_id: String) -> Self {
        Self(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(HEARTBEAT_MS));
            ticker.tick().await; // the immediate first tick is already stamped by the caller
            loop {
                ticker.tick().await;
                let _ = registry
                    .update(&task_id, |r| r.heartbeat = crate::platform::now_epoch_ms())
                    .await;
            }
        }))
    }
}

impl Drop for HeartbeatGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Marks the task record terminal exactly once: the first `write` arms the
/// record as terminal, and a drop that still sees the record non-terminal
/// (a panic or an early return past every explicit transition) fails the
/// record with a clean message instead of leaving it stuck in `executing`
/// forever. The registry write happens in a spawned best-effort task because
/// `Drop` cannot await.
struct TerminalTransitionGuard {
    registry: TaskRegistry,
    task_id: String,
    armed: bool,
}

impl TerminalTransitionGuard {
    fn new(registry: TaskRegistry, task_id: String) -> Self {
        Self {
            registry,
            task_id,
            armed: false,
        }
    }

    /// Record a terminal transition and mark the guard disarmed.
    fn write(&mut self) {
        self.armed = true;
    }
}

impl Drop for TerminalTransitionGuard {
    fn drop(&mut self) {
        if self.armed {
            return;
        }
        let registry = self.registry.clone();
        let task_id = self.task_id.clone();
        tokio::spawn(async move {
            let terminal = registry
                .get(&task_id)
                .await
                .map(|rec| rec.status.is_terminal())
                .unwrap_or(true);
            if !terminal {
                let _ = registry
                    .transition(
                        &task_id,
                        TaskStatus::Failed,
                        Some("Worker aborted before completing the task.".to_string()),
                    )
                    .await;
            }
        });
    }
}

/// Execute a job specification as an in-process worker task. The caller must
/// have registered this task's abort handle under its task id
/// (`register_in_process_worker`) BEFORE spawning, so cancel paths can abort
/// it by id from the moment it is in flight. The returned string is the
/// worker's final text with the Ground-Truth Receipt (workspace diff +
/// executed-command ledger) appended for completed tasks.
pub async fn run_job_spec(spec: JobSpec) -> Result<String, String> {
    run_job(&spec, &receipt::Baseline::default()).await
}

/// Spawn a [`JobSpec`] as an in-process worker task. The task's own abort
/// handle is registered under its task id synchronously — before this function
/// returns — so a cancel racing the spawn aborts the task, and the entry is
/// removed by a guard even when the task is aborted mid-flight. The
/// completion value carries the Ground-Truth Receipt.
pub fn spawn_in_process_worker(
    spec: JobSpec,
    baseline: receipt::Baseline,
) -> tokio::task::JoinHandle<Result<String, String>> {
    let task_id = spec.task_id.clone();
    let guard_id = task_id.clone();
    // `spawn` is synchronous: the handle exists before this function returns,
    // so the registry entry is live before any caller can cancel.
    let handle = tokio::spawn(async move {
        struct RemoveOnDrop {
            task_id: String,
        }
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                remove_in_process_worker(&self.task_id);
            }
        }
        let _registry_entry = RemoveOnDrop { task_id: guard_id };
        run_job(&spec, &baseline).await
    });
    register_in_process_worker(&task_id, handle.abort_handle());
    handle
}

/// Execute a job specification against the real local engine, loading the
/// effective config and state dir for this dispatch (the in-process worker
/// runs inside the MCP server, so there is no spawner-supplied context).
pub async fn run_job(spec: &JobSpec, baseline: &receipt::Baseline) -> Result<String, String> {
    let job_start = std::time::Instant::now();
    let loaded = crate::config::load().map_err(|e| format!("Config error: {e}"))?;
    let mut config = loaded.config;
    spec.overrides.apply(&mut config);
    let state = StateDir::from_config(&config);
    let registry = TaskRegistry::new(&state);
    let now = now_epoch_ms();
    let _ = registry
        .update(&spec.task_id, |r| {
            r.pid = Some(std::process::id());
            r.pid_scope = Some(crate::platform::host_scope().to_string());
            r.heartbeat = now;
        })
        .await;
    let _heartbeat = HeartbeatGuard::spawn(registry.clone(), spec.task_id.clone());

    // Boot ledger: one `dispatch_boot` event per dispatch with per-phase
    // timings. Created before the engine gate so even a failed boot lands a
    // ledger event explaining the phase reached.
    let boot_logger = EventLogger::new(&state, &spec.session_id);
    let mut boot = BootTimings::default();

    let lc = crate::engine::EngineLifecycle::new(&config, &state);
    if let Err(e) = lc.ensure_running().await {
        boot.canary_ms = job_start.elapsed().as_millis() as u64;
        // Wedge-heal: the engine failed its readiness gate (dead, or wedged
        // behind a health endpoint that cannot serve the configured model).
        // When Castor owns the engine (`engine.pid` present) attempt exactly
        // one serialized stop+boot heal before failing the dispatch; an
        // engine Castor does not own is never touched.
        let owned = state.root().join("engine.pid").exists();
        if owned {
            let heal_start = std::time::Instant::now();
            let heal = async {
                lc.heal().await?;
                lc.ensure_running().await
            };
            match heal.await {
                Ok(()) => boot.heal_ms = heal_start.elapsed().as_millis() as u64,
                Err(heal_err) => {
                    boot.heal_ms = heal_start.elapsed().as_millis() as u64;
                    let _ = boot_logger.append(dispatch_boot_event(
                        &boot,
                        &spec.session_id,
                        &spec.task_id,
                    ));
                    let err_msg =
                        format!("Engine auto-boot failed: {e}; wedge heal failed: {heal_err}");
                    let _ = registry
                        .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                        .await;
                    return Err(err_msg);
                }
            }
        } else {
            let _ = boot_logger.append(dispatch_boot_event(&boot, &spec.session_id, &spec.task_id));
            let err_msg = format!("Engine auto-boot failed: {e}");
            let _ = registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await;
            return Err(err_msg);
        }
    } else {
        boot.canary_ms = job_start.elapsed().as_millis() as u64;
    }

    // Resolve the effective configuration dynamically: bind the model id when
    // unpinned and always adopt the profile's effective context window, which
    // caps a configured `max_context` at the engine-reported ceiling.
    let mut effective_config = config.clone();
    if let Ok(profile) = lc.profile().await {
        if effective_config.model.is_none() {
            effective_config.model = Some(profile.model_id.clone());
        }
        if let Some(max_context) = profile.max_context {
            effective_config.max_context = Some(max_context);
        }
    }

    let engine: Arc<dyn ChatEngine> = match EngineClient::from_config(&effective_config) {
        Ok(eng) => Arc::new(eng),
        Err(e) => {
            let err_msg = e.to_string();
            let _ = registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await;
            return Err(err_msg);
        }
    };
    run_job_with_engine(
        spec,
        &state,
        &effective_config,
        &engine,
        Some(boot),
        baseline,
    )
    .await
}

/// Flatten [`BootTimings`] into the `dispatch_boot` ledger event: identity
/// fields plus every phase timing.
fn dispatch_boot_event(boot: &BootTimings, session_id: &str, task_id: &str) -> serde_json::Value {
    json!({
        "type": "dispatch_boot",
        "sessionId": session_id,
        "taskId": task_id,
        "canary_ms": boot.canary_ms,
        "heal_ms": boot.heal_ms,
        "dgi_ms": boot.dgi_ms,
        "cpg_ms": boot.cpg_ms,
        "slot_wait_ms": boot.slot_wait_ms,
        "total_boot_ms": boot.total_boot_ms,
    })
}

/// Process-wide DGI probe client, cached per `(dgi_timeout_secs,
/// connect_timeout)` pair: connection reuse across probes with no
/// per-probe construction, and a timeout-config change rebuilds the client
/// instead of leaving the old timeouts frozen. Client construction cannot
/// fail (the TLS backend is injected with a guaranteed non-empty root
/// store), so there is no typed-error path here anymore.
async fn dgi_http_client(dgi_timeout_secs: u64) -> reqwest::Client {
    let (_, client) = dgi_http_client_cached(dgi_timeout_secs).await;
    client
}

/// The probe-client cache: keyed on `(dgi_timeout_secs, connect_timeout)`;
/// a config change rebuilds the client, an unchanged config reuses it.
/// Returns the cached key alongside the client so tests can observe which
/// client generation the cache is serving.
async fn dgi_http_client_cached(dgi_timeout_secs: u64) -> (std::time::Duration, reqwest::Client) {
    use std::time::Duration;
    static CLIENT: OnceLock<tokio::sync::Mutex<Option<(Duration, Duration, reqwest::Client)>>> =
        OnceLock::new();
    let cell = CLIENT.get_or_init(|| tokio::sync::Mutex::new(None));
    // Held across the (brief) client construction so concurrent probes never
    // build two clients for the same timeout config.
    let mut guard = cell.lock().await;
    let connect_timeout = Duration::from_millis(150);
    let timeout = Duration::from_secs(dgi_timeout_secs);
    match guard.as_ref() {
        Some((t, c, client)) if *t == timeout && *c == connect_timeout => (*t, client.clone()),
        _ => {
            let client =
                crate::engine::tls::build(|b| b.timeout(timeout).connect_timeout(connect_timeout));
            *guard = Some((timeout, connect_timeout, client.clone()));
            (timeout, client)
        }
    }
}

/// Execute a job specification with a provided [`ChatEngine`] (supports mock engines in tests).
///
/// `boot` carries the engine-phase timings from [`run_job`] (when the job
/// went through the real engine gate); they are folded into the ledger's
/// single `dispatch_boot` event. `None` for direct engine-injection callers.
pub async fn run_job_with_engine(
    spec: &JobSpec,
    state: &StateDir,
    config: &Config,
    engine: &Arc<dyn ChatEngine>,
    boot: Option<BootTimings>,
    baseline: &receipt::Baseline,
) -> Result<String, String> {
    let registry = TaskRegistry::new(state);
    let mut terminal_guard = TerminalTransitionGuard::new(registry.clone(), spec.task_id.clone());
    let max_slots = config.max_concurrent_tasks as usize;
    let max_ctx = config.max_context.unwrap_or(0);
    // Engine phases already elapsed before this call (canary/heal), folded
    // into the single `dispatch_boot` ledger event.
    let mut boot = boot.unwrap_or_default();
    boot.total_boot_ms += boot.canary_ms + boot.heal_ms;

    // 1. DGI gatekeeper: classify the dispatch BEFORE committing to a slot
    //    lease. The gate is strictly binary (ADMIT / REJECT): a rejected or
    //    failed probe never holds a lease and fails fast with the
    //    unadulterated error (no heuristic fallback), and an admitted dispatch
    //    proceeds with the raw prompt — the DGI injects no advisory text into
    //    the worker prompt.
    //    The EventLogger is created BEFORE the gate so rejected dispatches
    //    and probe errors also land a `dgi` event in the session ledger —
    //    the ledger must explain every terminal state, including gate
    //    rejections.
    let logger = EventLogger::new(state, &spec.session_id);
    let mut dgi_telemetry: Option<crate::mcp::dgi::DgiEvaluation> = None;
    let dgi_start = std::time::Instant::now();
    if config.dgi_enabled && config.base_url.is_some() {
        // The DGI cache key, warm-bypass check, and probe all pin the
        // *effective* serving model: the pinned config model when set, else
        // the live engine profile's model id.
        let effective_model = match config.model.clone() {
            Some(m) => Some(m),
            None => crate::engine::EngineLifecycle::new(config, state)
                .profile()
                .await
                .ok()
                .map(|p| p.model_id),
        };
        let dgi = match effective_model {
            // The serving engine exposes no model id, so there is no probe
            // target and no verdict cache identity. Honor `dgi_fail_open`:
            // a failed-open gate admits the dispatch (logging the same
            // `PROBE_ERROR` event a failed probe would, and leaving the
            // task in the ledger as ungated), while a fail-closed gate
            // fails the dispatch rather than run ungated.
            None => {
                let err_msg =
                    "DgiProbeError: no serving model available for the DGI gate".to_string();
                let _ = logger.append(json!({
                    "type": "dgi",
                    "verdict": "PROBE_ERROR",
                    "margin": serde_json::Value::Null,
                    "reject_margin": config.dgi_reject_margin,
                    "source": "probe_error",
                    "error": err_msg,
                }));
                if !config.dgi_fail_open {
                    let _ = registry
                        .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                        .await;
                    terminal_guard.write();
                    return Err(err_msg);
                }
                tracing::warn!(
                    session_id = %spec.session_id,
                    "[dgi] no serving model available; admitting dispatch (dgi_fail_open=true)"
                );
                crate::mcp::dgi::DgiEvaluation {
                    verdict: crate::mcp::dgi::DgiVerdict::Admit,
                    margin: None,
                    source: "missing_model_fail_open",
                }
            }
            Some(model) => {
                if crate::mcp::dgi::warm_session_bypass(config, state, &spec.session_id, &model)
                    .await
                {
                    tracing::info!(
                        session_id = %spec.session_id,
                        "[dgi] warm-session bypass: admitting without probe"
                    );
                    crate::mcp::dgi::DgiEvaluation {
                        verdict: crate::mcp::dgi::DgiVerdict::Admit,
                        margin: None,
                        source: "warm_session_bypass",
                    }
                } else {
                    let http = dgi_http_client(config.dgi_timeout_secs).await;
                    match crate::mcp::dgi::evaluate_configured_model_probe_with_metrics(
                        config,
                        &model,
                        &spec.prompt,
                        &http,
                    )
                    .await
                    {
                        Ok(eval) => {
                            tracing::info!(
                                session_id = %spec.session_id,
                                verdict = if eval.verdict.is_reject() { "REJECT" } else { "ADMIT" },
                                margin = ?eval.margin,
                                reject_margin = config.dgi_reject_margin,
                                "[dgi] probe completed"
                            );
                            eval
                        }
                        Err(err) => {
                            let err_msg = format!("DgiProbeError: {err}");
                            // Terminal-event guarantee: the gate failed the dispatch,
                            // so the ledger must record why before the task flips to
                            // Failed.
                            let _ = logger.append(json!({
                                "type": "dgi",
                                "verdict": "PROBE_ERROR",
                                "margin": serde_json::Value::Null,
                                "reject_margin": config.dgi_reject_margin,
                                "source": "probe_error",
                                "error": err,
                            }));
                            let _ = registry
                                .transition(
                                    &spec.task_id,
                                    TaskStatus::Failed,
                                    Some(err_msg.clone()),
                                )
                                .await;
                            terminal_guard.write();
                            return Err(err_msg);
                        }
                    }
                }
            }
        };

        if let crate::mcp::dgi::DgiVerdict::Reject(sigs) = &dgi.verdict {
            let body = sigs
                .iter()
                .map(|s| format!("  - {s}"))
                .collect::<Vec<_>>()
                .join("\n");
            let reject_msg = format!(
                "DecompositionGateRejected: dispatch rejected by model decomposition gatekeeper:\n{body}\n\
                 Decompose into a single-concern slice (one subsystem, one verification gate) and re-dispatch."
            );
            // Terminal-event guarantee: record the gate rejection in the
            // ledger before the task flips to RejectedDecomposition.
            let _ = logger.append(json!({
                "type": "dgi",
                "verdict": "REJECT",
                "margin": dgi.margin,
                "reject_margin": config.dgi_reject_margin,
                "source": dgi.source,
            }));
            let _ = registry
                .transition(
                    &spec.task_id,
                    TaskStatus::RejectedDecomposition,
                    Some(reject_msg.clone()),
                )
                .await;
            terminal_guard.write();
            return Err(reject_msg);
        }
        dgi_telemetry = Some(dgi);
    }
    boot.dgi_ms = dgi_start.elapsed().as_millis() as u64;

    // 2. Build the system prompt BEFORE committing to a slot lease, so the
    //    slot's static per-lease token reserve can be computed from the
    //    pre-built prompt's footprint (step 3). This only reads the
    //    filesystem (workspace root, skills, skeleton) — no engine call and
    //    no lease is taken, so it never blocks dispatch.
    let host_raw_path = crate::platform::to_host_path(&spec.cwd);
    // Anchor strictly to the dispatch's explicit cwd: never walk up to a
    // parent `.git`/`Cargo.toml`/`package.json` boundary, which would widen
    // the sandbox roots, the prompt skeleton, and git provenance beyond the
    // caller's stated scope. Operators who want repo-wide access pass the
    // repo root as `cwd` or use `sandbox_extra_read_paths` /
    // `sandbox_extra_write_paths`.
    let workspace_root =
        dunce::canonicalize(&host_raw_path).unwrap_or_else(|_| host_raw_path.clone());

    // Discover and index skills (the highest-churn part of the prefix).
    let skill_dirs = [
        workspace_root.join(".agents").join("skills"),
        workspace_root.join("skills"),
        state.root().join("skills"),
    ];
    let all_skills = skills::load_skills(&skill_dirs);
    let active_skills: Vec<_> = if let Some(ref req) = spec.skills {
        all_skills
            .into_iter()
            .filter(|s| req.contains(&s.name))
            .collect()
    } else {
        all_skills
    };
    let skills_index = skills::render_index(&active_skills);

    // Build the system prompt in strict low-churn -> high-churn KV prefix
    // order (delegated to the pure [`build_worker_system_prompt`] helper so the
    // ordering is unit-testable). The skeleton is the bare, prompt-agnostic
    // `[Workspace Skeleton]` — a byte-identical, deterministic warm KV prefix
    // that is a pure function of the workspace's stable top-level shape and the
    // build, so it is identical across every prompt and every resumed session.
    // Prompt-specific context (CPG/PPR retrieval) is NOT part of the system
    // prompt; it attaches to the user message below.
    let skeleton = if config.workspace_skeleton_prefix {
        runner::skeleton::build_workspace_skeleton(&workspace_root)
    } else {
        String::new()
    };
    let system_prompt = build_worker_system_prompt(
        &workspace_root,
        config.workspace_skeleton_prefix,
        &skeleton,
        &skills_index,
    );

    // Build the variable Turn-1 augmentation (the required-verification-command
    // block). The full-repo CPG/PPR retrieval is NOT part of the default
    // Turn-1 path: the tree-sitter graph build is expensive and the worker's
    // own `search_code` / `read_file` tools retrieve code on demand, so the
    // dispatch stays lean. `build_user_turn_augmentation` keeps the retrieval
    // path available for callers that explicitly opt in.
    let user_aug = build_user_turn_augmentation(
        &workspace_root,
        false,
        &spec.prompt,
        spec.test_command.as_deref(),
        config.cpg_cache_enabled,
    )
    .await;
    // The user message: the raw prompt when there is no augmentation (preserves
    // the fresh `[system, user]` byte shape for zero-invalidation retries), or
    // the raw prompt preceded by the variable context block (with exactly one
    // blank line separating them) otherwise.
    let user_prompt = if user_aug.is_empty() {
        spec.prompt.clone()
    } else {
        let mut s = String::with_capacity(user_aug.len() + spec.prompt.len() + 2);
        s.push_str(&user_aug);
        if !user_aug.ends_with('\n') {
            s.push('\n');
        }
        s.push('\n');
        s.push_str(&spec.prompt);
        s
    };

    // 3. Acquire an execution slot from the FIFO gate. If the task reaches a
    //    terminal state (e.g. cancelled) while queued, the wait aborts here
    //    and no slot is ever claimed.
    boot.cpg_ms = dgi_start.elapsed().as_millis() as u64 - boot.dgi_ms;
    let slot_start = std::time::Instant::now();
    let gate = TaskGate::new(state, max_slots);
    let guard = match gate.acquire(&spec.task_id).await {
        Ok(guard) => guard,
        Err(GateError::TaskTerminal { task_id }) => {
            return Err(format!(
                "Task '{task_id}' was cancelled while waiting for an execution slot."
            ));
        }
    };
    boot.slot_wait_ms = slot_start.elapsed().as_millis() as u64;
    boot.total_boot_ms += boot.slot_wait_ms;
    let _ = logger.append(dispatch_boot_event(&boot, &spec.session_id, &spec.task_id));

    // 4. Transition status to Executing and stamp worker PID — but never
    //    resurrect a cancelled task: a cancel that lands while this worker
    //    waits for its slot (or during boot) must stay terminal. If the
    //    on-disk record is already `cancelled`, release the slot just
    //    claimed and exit without touching the record.
    {
        let now = now_epoch_ms();
        let cancelled = registry
            .update(&spec.task_id, |r| {
                if r.status != TaskStatus::Cancelled {
                    r.status = TaskStatus::Executing;
                    r.pid = Some(std::process::id());
                    r.pid_scope = Some(crate::platform::host_scope().to_string());
                    r.started_at = Some(now);
                    r.heartbeat = now;
                }
            })
            .await
            .map(|r| r.status == TaskStatus::Cancelled)
            .unwrap_or(false);
        if cancelled {
            guard.release();
            let _ = gate.reap_slots();
            return Err("Task was cancelled before the worker started.".to_string());
        }
    }

    // 5. Record session start (with git provenance) on the EventLogger
    //    created before the DGI gate (step 1), so the ledger order is
    //    session_start → dgi → dispatch/tool_result → final.
    // The effective tier: the dispatch-supplied override when present, else
    // the configured session tier (default `high`).
    let effective_effort = spec
        .reasoning_effort
        .clone()
        .or_else(|| Some(config.reasoning_effort.clone()))
        .filter(|e| !e.trim().is_empty());
    let (base_commit, git_dirty) = probe_git_provenance(&workspace_root).await;
    let mut session_start = json!({
        "type": "session_start",
        "sessionId": spec.session_id,
        "taskId": spec.task_id,
        "cwd": spec.cwd,
        "prompt": spec.prompt,
        "reasoning_effort": effective_effort,
        "base_commit": base_commit,
        "git_dirty": git_dirty,
    });
    // Engine provenance is stamped exactly once per session: only when the
    // ledger has no `engine_provenance` key yet, so warm dispatches to the
    // same session never re-record (and never overwrite) the first record.
    let ledger_has_provenance = logger
        .read_all()
        .iter()
        .any(|e| e.get("engine_provenance").is_some());
    if !ledger_has_provenance {
        let provenance = runner::provenance::engine_provenance_from_config(config);
        session_start["engine_provenance"] =
            serde_json::to_value(&provenance).unwrap_or(serde_json::Value::Null);
    }
    let _ = logger.append(session_start);
    if let Some(ref dgi) = dgi_telemetry {
        let _ = logger.append(json!({
            "type": "dgi",
            "verdict": if dgi.verdict.is_reject() { "REJECT" } else { "ADMIT" },
            "margin": dgi.margin,
            "reject_margin": config.dgi_reject_margin,
            "source": dgi.source,
        }));
    }

    // 6. Initialize optional extensions and composite tool executor. A spawn
    //    failure is not fatal (a single bad extension must never take down the
    //    dispatch), but it is never silent either: the typed error detail is
    //    logged to stderr and recorded in the session ledger as a typed
    //    `extension_error` event so the diagnostics survive in the audit trail.
    let ext_bridge = if let Some(ref exts) = spec.extensions {
        match ExtensionBridge::spawn(exts).await {
            Ok(bridge) => Some(bridge),
            Err(e) => {
                eprintln!(
                    "[extensions] WARNING: dispatch requested {} extension(s) but none \
                     could be started: {e}",
                    exts.len()
                );
                let _ = logger.append(json!({
                    "type": "extension_error",
                    "sessionId": spec.session_id,
                    "taskId": spec.task_id,
                    "requested": exts.len(),
                    "error": e.to_string(),
                }));
                None
            }
        }
    } else {
        None
    };

    let mut executor = match CompositeExecutor::with_config(
        &workspace_root,
        config.searxng_url.clone(),
        config.brave_api_key.clone(),
        ext_bridge,
    ) {
        Ok(exec) => {
            // Re-baseline the executor against the task's actual working
            // directory (the dispatch cwd, host-path-normalized and canonical
            // through the OS symlink layer by `with_cwd`). This makes the
            // active-task cwd *live* for every dispatch: relative
            // `read_file`/`write_file`/`edit_file`/`list_dir`/`search_code`
            // paths resolve against it and the `bash` child spawns in it,
            // instead of silently falling back to the workspace root. When the
            // dispatch cwd is the workspace root itself (the common case) this
            // is a no-op relative to the prior behavior.
            exec.with_cwd(host_raw_path.clone())
                .with_web_search_timeout(config.web_search_timeout_secs)
        }
        Err(e) => {
            let err_msg = format!("failed to initialize executor: {e}");
            // Terminal event guarantee: `session_start` was already logged
            // above, so append a `final` / `failed` event here too — the
            // event ledger must never end without a terminal event on an
            // error exit.
            let _ = logger.append(json!({
                "type": "final",
                "status": "failed",
                "reason": err_msg.clone(),
            }));
            let _ = registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await;
            terminal_guard.write();
            // The RAII guard releases the slot on scope exit; sweep any
            // other stale slot this crash may have left behind.
            let _ = gate.reap_slots();
            return Err(err_msg);
        }
    };

    let tools = executor.tool_schemas();

    // Terminal artifacts (the reasoning-ceiling salvage report) are persisted
    // under the state dir's `.scratch/`. The per-session reasoning-effort
    // tier (validated at dispatch) is threaded into the runner so every
    // engine call in the session carries it.
    let mut options = runner::SessionOptions::with_state(state.clone())
        .with_reasoning_tags(
            config.reasoning_open_tag.clone(),
            config.reasoning_close_tag.clone(),
        )
        .with_turn_watchdog(config.turn_timeout_secs, config.max_turn_reasoning_tokens);
    options.workspace = Some(workspace_root.clone());
    // Effective tier: dispatch override > configured session tier (default
    // `high`); an explicit `none` (or empty) tier disables the override.
    options.reasoning_effort = effective_effort;
    // 0 when unset → the session-history watermark is disabled (zero behavior
    // change for callers that don't configure a context budget).
    options.max_context = max_ctx as usize;
    // Thread the operator-configured spill ceiling so oversized tool outputs
    // are spooled to the scratch dir (keeping the in-conversation footprint
    // bounded and the Turn-1 prefix stable).
    options.tool_spill_bytes = Some(config.tool_spill_bytes);
    // Thread the dispatch-supplied verification command into the post-mutation
    // verification latch: modifying code without running `test_command` keeps
    // the nudge armed and the nudge names the exact command.
    options.test_command = spec.test_command.clone();
    // Finish-guard budget: how many straggler-aware nudges the session may
    // issue before a finish with live background jobs is allowed to land.
    options.bash_bg_finish_nudges = config.bash_bg_finish_nudges;
    // Pre-computed compaction: lead tokens below the compaction watermark
    // that trigger the background prefix summary, and the share of the
    // watermark the retained verbatim tail may occupy.
    options.compaction_precompute_lead_tokens = config.compaction_precompute_lead_tokens;
    options.compaction_tail_share = config.compaction_tail_share;
    // 8. Run session loop. The system prompt is a stable KV prefix; the
    //    (variable) user message carries the CPG/PPR + DGI augmentation, so a
    //    resumed continuation reuses the same system prompt bytes and its
    //    prior conversation KV prefix stays intact.
    //    When a `timeout_ms` is configured it is a hard wall-clock ceiling on
    //    the whole session: on expiry the future is dropped, the task record
    //    flips terminal `Failed` with a clear timeout reason, and the RAII
    //    `SlotGuard` releases the FIFO gate slot on scope exit.
    let session_fut = runner::run_session(
        engine,
        &executor,
        &logger,
        &system_prompt,
        &user_prompt,
        &tools,
        Some(&options),
    );
    let outcome = match resolve_deadline(spec) {
        Some(deadline) => match tokio::time::timeout(deadline, session_fut).await {
            Ok(res) => res,
            Err(_elapsed) => {
                let ms = spec.timeout_ms.unwrap_or(0);
                let reason = format!(
                    "Task exceeded the {ms} ms wall-clock timeout; the session was terminated \
                     and the execution slot released."
                );
                let _ = logger.append(json!({
                    "type": "final",
                    "status": "failed",
                    "reason": reason.clone(),
                }));
                let _ = registry
                    .transition(&spec.task_id, TaskStatus::Failed, Some(reason.clone()))
                    .await;
                terminal_guard.write();
                // Explicit release: the guard would release on scope exit too,
                // but sweeping now hands the FIFO slot to the next waiter
                // without waiting for worker teardown.
                guard.release();
                let _ = gate.reap_slots();
                let stats_root = state.root().to_path_buf();
                let _ = tokio::task::spawn_blocking(move || {
                    crate::telemetry::rollup::derive_stats(&stats_root, &Default::default())
                })
                .await;
                return Err(reason);
            }
        },
        _ => session_fut.await,
    };

    // 9. Explicit extension teardown before any early return: the session
    //    future is already settled at this point, so the executor's extension
    //    children are closed gracefully here rather than relying on the
    //    executor's `Drop` (whose synchronous kill path only runs when a
    //    runtime is active).
    executor.shutdown_extensions().await;

    // 10. Transition terminal status and release slot.
    match outcome {
        Ok(session_res) => {
            let terminal_status = if session_res.status == "completed" {
                TaskStatus::Completed
            } else if session_res.status == "reasoning_budget_exhausted" {
                let salvage_path = state
                    .root()
                    .join(".scratch")
                    .join(format!("salvage_{}.md", spec.session_id));
                let ws_salvage_path = workspace_root
                    .join(".scratch")
                    .join(format!("salvage_{}.md", spec.session_id));
                let has_salvage = (salvage_path.exists()
                    && std::fs::metadata(&salvage_path)
                        .map(|m| m.len() > 0)
                        .unwrap_or(false))
                    || (ws_salvage_path.exists()
                        && std::fs::metadata(&ws_salvage_path)
                            .map(|m| m.len() > 0)
                            .unwrap_or(false));
                if has_salvage {
                    TaskStatus::CompletedWithSalvage
                } else {
                    TaskStatus::Failed
                }
            } else {
                TaskStatus::Failed
            };
            let reason =
                if terminal_status == TaskStatus::Failed && session_res.final_text.is_empty() {
                    format!("[Task ended with status: {}]", session_res.status)
                } else {
                    session_res.final_text.clone()
                };
            // Persist the worker's full final report alongside the short
            // reason line: async `wait`/`status` readers get the complete
            // response even when the model wrote outside a structured
            // summary field.
            let output = if session_res.final_text.is_empty() {
                None
            } else {
                Some(session_res.final_text.clone())
            };
            let _ = registry
                .transition_with_output(&spec.task_id, terminal_status, Some(reason), output)
                .await;
            terminal_guard.write();
            // The RAII guard releases the slot on scope exit; sweep any
            // other stale slot this worker left behind.
            let _ = gate.reap_slots();
            // Ground-Truth Receipt: workspace diff (only when files changed)
            // + executed-command ledger, appended to the final text.
            let receipt_text = {
                let state_for_diff = state.clone();
                let cwd = spec.cwd.clone();
                let session_id = spec.session_id.clone();
                let test_command = spec.test_command.clone();
                let baseline = baseline.clone();
                let final_text = session_res.final_text.clone();
                tokio::task::spawn_blocking(move || {
                    let diff = receipt::build_workspace_diff_section(
                        std::path::Path::new(&cwd),
                        &baseline,
                    );
                    let commands = receipt::collect_commands(
                        &state_for_diff,
                        &session_id,
                        test_command.as_deref(),
                    );
                    receipt::format_completion(
                        &final_text,
                        &diff,
                        &receipt::format_commands_section(&commands),
                    )
                })
                .await
                .unwrap_or(session_res.final_text.clone())
            };
            // Refresh `telemetry/stats.json` from the final session ledger so
            // the stats file stays current after every completed or failed
            // session (best-effort: a write failure never breaks the worker).
            let stats_root = state.root().to_path_buf();
            let _ = tokio::task::spawn_blocking(move || {
                crate::telemetry::rollup::derive_stats(&stats_root, &Default::default())
            })
            .await;
            Ok(receipt_text)
        }
        Err(e) => {
            let err_msg = e.to_string();
            // Terminal event guarantee: a `run_session` error exit returns
            // before its own `final` event is written, so append a
            // `final` / `failed` event here — the event ledger must never end
            // without a terminal event. Written before `derive_stats` so the
            // stats rollup sees it.
            let _ = logger.append(json!({
                "type": "final",
                "status": "failed",
                "reason": err_msg.clone(),
            }));
            let _ = registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await;
            terminal_guard.write();
            // The RAII guard releases the slot on scope exit; sweep any
            // other stale slot this worker left behind.
            let _ = gate.reap_slots();
            // Explicit extension teardown before the early return, mirroring
            // the terminal path above.
            executor.shutdown_extensions().await;
            // Refresh `telemetry/stats.json` from the final session ledger so
            // the stats file stays current after every completed or failed
            // session (best-effort: a write failure never breaks the worker).
            let stats_root = state.root().to_path_buf();
            let _ = tokio::task::spawn_blocking(move || {
                crate::telemetry::rollup::derive_stats(&stats_root, &Default::default())
            })
            .await;
            Err(err_msg)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Completion, EngineError, Message, Metrics, ToolCall, ToolSchema};
    use crate::tools::FINISH_TOOL_NAME;
    use async_trait::async_trait;
    use std::collections::VecDeque;
    use std::path::PathBuf;

    struct ScriptedEngine {
        responses: tokio::sync::Mutex<VecDeque<Completion>>,
    }

    #[async_trait]
    impl ChatEngine for ScriptedEngine {
        async fn chat(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.responses
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
        }
    }

    fn tmp_state() -> (StateDir, PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new("castor_worker_test");
        let dir = guard.path().to_path_buf();
        let state = StateDir::new(&dir);
        let _ = state.ensure();
        (state, dir, guard)
    }

    #[test]
    fn zzz_cleanup_isolated_cfg_dirs() {
        crate::config::cleanup_isolated_cfg_dirs();
    }

    /// Built-in defaults with the state dir pinned to the test's temp dir —
    /// never the live user config, so tests stay hermetic regardless of what
    /// `~/.castor/config.json` contains.
    fn default_test_config(dir: &std::path::Path) -> crate::config::Config {
        let loaded =
            crate::config::load_isolated_defaults().expect("builtin default config must load");
        // The isolated-config dir exists only to pin `CASTOR_STATE_DIR` during
        // the load; the config's state_dir is immediately overridden by the
        // test's own guard dir, so drop the isolated dir now instead of
        // relying on an end-of-run drain that races parallel test modules.
        crate::config::remove_isolated_cfg_dir(&loaded.config.state_dir);
        loaded.config.with_state_dir(dir.to_path_buf())
    }

    /// A non-DGI mock-engine config: the DGI gate off AND the engine port
    /// pinned to a dead port (`0`), so even a misconfigured gate can never
    /// probe a live engine on `127.0.0.1:18020`. Every test that exercises
    /// the worker pipeline with a mock engine (not the DGI gate itself)
    /// builds on this so it stays hermetic on dev machines with a live
    /// serving engine.
    fn hermetic_non_dgi_config(dir: &std::path::Path) -> crate::config::Config {
        let mut config = default_test_config(dir);
        config.dgi_enabled = false;
        config.ports.engine = 0;
        config
    }

    /// A scripted completion that ends the session via the explicit `finish`
    /// control-flow tool: the `summary` argument becomes the final report and
    /// the session lands in a single turn (no plain-text turn, which would
    /// otherwise be nudged now that the `finish` tool is advertised).
    fn finish_completion(summary: &str) -> Completion {
        Completion {
            content: String::new(),
            reasoning_content: None,
            tool_calls: vec![ToolCall {
                index: 0,
                id: "finish_1".to_string(),
                name: FINISH_TOOL_NAME.to_string(),
                arguments: format!(r#"{{"summary":{summary:?}}}"#),
            }],
            finish_reason: Some("tool_calls".to_string()),
            metrics: Metrics {
                ttft_ms: None,
                total_ms: 10.0,
                tokens_per_sec: None,
                prompt_tokens: None,
                cached_tokens: None,
                completion_tokens: None,
                reasoning_tokens: None,
                ..Metrics::default()
            },
        }
    }

    /// A timeout-config change rebuilds the probe client: the cache slot is
    /// keyed on the timeouts, so a changed `dgi_timeout_secs` replaces the
    /// slot with a freshly built client (a frozen client can never be handed
    /// back), while an unchanged config keeps serving the cached client.
    #[tokio::test]
    async fn dgi_http_client_rebuilds_when_timeout_config_changes() {
        let loaded =
            crate::config::load_isolated_defaults().expect("builtin default config must load");
        crate::config::remove_isolated_cfg_dir(&loaded.config.state_dir);
        let mut config = loaded.config;
        config.dgi_timeout_secs = 30;
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(30));
        // Unchanged config: the cached client is reused.
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(30));

        // Changed timeout config: the slot is replaced, not frozen.
        config.dgi_timeout_secs = 90;
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(90));
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(90));
    }

    /// A worker that never writes a terminal transition (a panic path) must
    /// not leave the task record stuck in `executing`: the drop guard fails
    /// the record with a clean message once the worker future is dropped.
    #[tokio::test]
    async fn terminal_guard_fails_a_non_terminal_record_on_drop() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("guard test", dir.to_str().unwrap(), "sess_guard")
            .await
            .unwrap();
        registry
            .transition(&task_id, TaskStatus::Executing, None)
            .await
            .unwrap();

        {
            let guard = TerminalTransitionGuard::new(registry.clone(), task_id.clone());
            // Dropped without any terminal write: simulates a panic exit.
            drop(guard);
        }
        // The guard's recovery runs on a spawned best-effort task; poll the
        // record until the transition lands (bounded, deterministic).
        let mut rec = registry.get(&task_id).await.unwrap();
        for _ in 0..100 {
            if rec.status.is_terminal() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            rec = registry.get(&task_id).await.unwrap();
        }
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(
            rec.reason.as_deref(),
            Some("Worker aborted before completing the task.")
        );

        // An armed guard (terminal transition already written) changes
        // nothing on drop.
        let task_id2 = registry
            .create("armed guard", dir.to_str().unwrap(), "sess_guard2")
            .await
            .unwrap();
        registry
            .transition(&task_id2, TaskStatus::Executing, None)
            .await
            .unwrap();
        let guard = TerminalTransitionGuard::new(registry.clone(), task_id2.clone());
        registry
            .transition_with_output(
                &task_id2,
                TaskStatus::Completed,
                Some("done".into()),
                Some("the full report".into()),
            )
            .await
            .unwrap();
        drop(guard);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let rec2 = registry.get(&task_id2).await.unwrap();
        assert_eq!(rec2.status, TaskStatus::Completed);
        // A clean `completed` record keeps the report in `output` alone;
        // `reason` is never duplicated there.
        assert_eq!(rec2.output.as_deref(), Some("the full report"));
        assert_eq!(rec2.reason, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_job_happy_path_transitions_to_completed() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("write a test file", dir.to_str().unwrap(), "sess_1")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "write a test file".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_1".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "Task successfully finished.",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert_eq!(res, "Task successfully finished.");

        // Verify task record is Completed. A clean completion carries the
        // full report in `output` alone — `reason` stays empty so the
        // report is never duplicated on the wire.
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        assert_eq!(rec.output.as_deref(), Some("Task successfully finished."));
        assert_eq!(rec.reason, None);

        // Verify event log was written.
        let logger = EventLogger::new(&state, "sess_1");
        let events = logger.read_all();
        let session_start = events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("session_start event present");
        // Unset dispatch effort: the ledger records the *effective* tier —
        // the configured session default (`high`) — so an operator reading
        // the ledger sees exactly what the engine received.
        assert_eq!(
            session_start["reasoning_effort"],
            serde_json::Value::String("high".to_string()),
            "session_start must carry the effective default tier when unset: {session_start}"
        );
        assert!(events.iter().any(|e| e["type"] == "final"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression: a task cancelled while its worker is still booting (before
    /// the Executing stamp) must NOT be resurrected to `executing` by the
    /// worker. The worker must observe the terminal `cancelled` record, release
    /// its slot, and exit — leaving the record terminal so the Trace UI never
    /// shows it as a live QUEUED/executing session again.
    #[tokio::test]
    async fn run_job_never_resurrects_a_cancelled_task() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("cancel race", dir.to_str().unwrap(), "sess_cancel_race")
            .await
            .unwrap();

        // Cancel before the worker ever starts (simulating a cancel that lands
        // during boot / slot wait).
        let rec = registry
            .cancel(&task_id, Some("Cancelled by request.".into()))
            .await
            .unwrap();
        assert_eq!(rec.status, TaskStatus::Cancelled);

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "cancel race".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_cancel_race".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // A session that would complete instantly if the worker ran at all.
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "should never run",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect_err("a cancelled task must not execute");
        assert!(
            err.contains("cancelled"),
            "worker must exit with a cancel explanation, got: {err}"
        );

        // The record must still be terminal `cancelled` with `ended_at` — never
        // resurrected to executing/completed.
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Cancelled);
        assert!(rec.ended_at.is_some());
        assert_eq!(rec.reason.as_deref(), Some("Cancelled by request."));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// When a worker session terminates, the telemetry rollup re-derives the
    /// stats and persists `<state_dir>/telemetry/stats.json`, so the stats
    /// file stays current after every completed or failed session.
    #[tokio::test]
    async fn run_job_persists_telemetry_stats_json_on_session_end() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("telemetry stats test", dir.to_str().unwrap(), "sess_tel")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "telemetry stats test".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_tel".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "Task successfully finished.",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert_eq!(res, "Task successfully finished.");

        // The terminal session is projected into `telemetry/stats.json`.
        let stats_path = state.root().join("telemetry/stats.json");
        assert!(
            stats_path.exists(),
            "session termination must persist telemetry/stats.json"
        );
        let stats: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&stats_path).unwrap()).unwrap();
        assert_eq!(stats["live_sessions"], 1);
        assert_eq!(stats["total_tasks_completed"], 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A dispatch carrying a per-session `reasoning_effort` tier records the
    /// tier on the `session_start` event and threads it into
    /// [`runner::SessionOptions`] (which the runner forwards to the engine on
    /// every chat turn).
    #[tokio::test]
    async fn session_start_carries_reasoning_effort() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("effort test", dir.to_str().unwrap(), "sess_effort")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "effort test".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_effort".to_string(),
            reasoning_effort: Some("xhigh".to_string()),
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "done at xhigh",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert_eq!(res, "done at xhigh");

        // The session_start event carries the tier string.
        let logger = EventLogger::new(&state, "sess_effort");
        let events = logger.read_all();
        let session_start = events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("session_start event present");
        assert_eq!(
            session_start["reasoning_effort"],
            serde_json::json!("xhigh"),
            "session_start must carry the tier string: {session_start}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn session_start_records_engine_provenance_once_per_session() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("provenance once", dir.to_str().unwrap(), "sess_prov_once")
            .await
            .unwrap();

        let mut spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "p".to_string(),
            cwd: dir.to_string_lossy().to_string(),
            session_id: "sess_prov_once".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion("ok")])),
        };
        let config = hermetic_non_dgi_config(&dir);

        run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        let logger = EventLogger::new(&state, "sess_prov_once");
        let starts: Vec<_> = logger
            .read_all()
            .into_iter()
            .filter(|e| e["type"] == "session_start")
            .collect();
        assert_eq!(starts.len(), 1);
        let prov = &starts[0]["engine_provenance"];
        assert!(
            prov.is_object(),
            "first session_start must carry engine_provenance: {starts:?}"
        );
        assert!(prov.get("base_url").is_some());
        assert!(prov.get("cli_flags").is_some());

        // Warm dispatch to the same session: `session_start` is emitted again
        // (one per dispatch), but it must NOT carry `engine_provenance` —
        // the ledger already recorded it on the first dispatch.
        spec.prompt = "second turn".to_string();
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion("ok")])),
        };
        run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        let events = logger.read_all();
        let starts: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "session_start")
            .collect();
        assert_eq!(starts.len(), 2, "warm dispatch re-emits session_start");
        assert!(
            starts[1].get("engine_provenance").is_none(),
            "warm dispatch session_start must not re-record engine_provenance: {starts:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| e.get("engine_provenance").is_some())
                .count(),
            1,
            "engine_provenance is recorded exactly once per session"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_job_marks_task_failed_when_auto_boot_fails() {
        let _guard = crate::platform::TempDirGuard::new("test_boot_fail");
        let dir = _guard.path().to_path_buf();
        let state = StateDir::new(&dir);
        state.ensure().unwrap();

        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("failing boot task", "test", "sess_boot_fail")
            .await
            .unwrap();

        // The production `run_job` path loads config from `CASTOR_STATE_DIR`:
        // pin it to this temp dir with a hermetic config (no launch command,
        // an unreachable engine URL) so the boot readiness gate fails fast.
        std::fs::write(
            dir.join("config.json"),
            r#"{"launch_command": null, "base_url": "http://127.0.0.1:1/v1"}"#,
        )
        .unwrap();
        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test
        // reads the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "failing boot task".into(),
            cwd: "test".into(),
            session_id: "sess_boot_fail".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let res = run_job(&spec, &receipt::Baseline::default()).await;

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }

        assert!(res.is_err());
        assert!(res.unwrap_err().contains("Engine auto-boot failed"));

        let rec = registry.get(&task_id).await.expect("task record exists");
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.reason.unwrap().contains("Engine auto-boot failed"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `abort_in_process_worker` aborts a live in-process task cleanly:
    /// the spawned task parks forever, its abort handle is registered under
    /// the task id, and the abort drops it without ever completing.
    #[tokio::test]
    async fn abort_in_process_worker_aborts_a_live_task() {
        let handle = tokio::spawn(std::future::pending::<()>());
        register_in_process_worker("abort_target", handle.abort_handle());

        abort_in_process_worker("abort_target");

        let join = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("the aborted task must finish promptly")
            .expect_err("an aborted task surfaces as a JoinError");
        assert!(join.is_cancelled());
        // The entry is gone: a second abort is a clean no-op.
        abort_in_process_worker("abort_target");
    }

    /// `abort_all_in_process_workers` aborts every registered worker and
    /// empties the registry; the map is reusable for later dispatches.
    #[tokio::test]
    async fn abort_all_in_process_workers_clears_the_registry() {
        let h1 = tokio::spawn(std::future::pending::<()>());
        let h2 = tokio::spawn(std::future::pending::<()>());
        register_in_process_worker("abort_all_a", h1.abort_handle());
        register_in_process_worker("abort_all_b", h2.abort_handle());

        abort_all_in_process_workers();

        for h in [h1, h2] {
            let join = tokio::time::timeout(std::time::Duration::from_secs(5), h)
                .await
                .expect("both tasks must be aborted")
                .expect_err("an aborted task surfaces as a JoinError");
            assert!(join.is_cancelled());
        }
        assert!(worker_registry().lock().unwrap().is_empty());

        // The registry is reusable: a fresh registration/removal cycle works.
        let h3 = tokio::spawn(std::future::pending::<()>());
        register_in_process_worker("abort_all_c", h3.abort_handle());
        remove_in_process_worker("abort_all_c");
        assert!(worker_registry().lock().unwrap().is_empty());
        h3.abort();
    }

    /// End-to-end in-process dispatch: `spawn_in_process_worker` runs the
    /// job inside this process (no child binary) — the task record reaches a
    /// terminal state and the worker registry drains. A dispatch whose engine
    /// is unreachable fails fast with a typed error, which is exactly the
    /// observable proof that the spec executed in-process.
    #[tokio::test]
    async fn spawn_in_process_worker_completes_without_a_child_process() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("in-process dispatch", dir.to_str().unwrap(), "sess_inproc")
            .await
            .unwrap();

        // Pin the config `run_job` loads: an unreachable engine (closed
        // port, no launch command, DGI off) makes the session fail fast and
        // deterministically.
        std::fs::write(
            dir.join("config.json"),
            r#"{"launch_command": null, "base_url": "http://127.0.0.1:1/v1", "dgi_enabled": false}"#,
        )
        .unwrap();
        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test reads
        // the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "in-process dispatch".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_inproc".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: Some(10_000),
            overrides: Default::default(),
        };

        let handle = spawn_in_process_worker(spec, receipt::Baseline::default());
        let res = tokio::time::timeout(std::time::Duration::from_secs(30), handle)
            .await
            .expect("the in-process worker must finish within the test budget");
        let inner = res.expect("the worker task itself must not panic or hang");
        let err = inner.expect_err("an unreachable engine must fail the dispatch");
        assert!(
            err.contains("Engine auto-boot failed"),
            "the failure must name the engine boot gate: {err}"
        );

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }

        // The task record is terminal (the worker mirrored the failure) and
        // the registry holds no lingering entry for it.
        let rec = registry.get(&task_id).await.expect("task record exists");
        assert!(
            rec.status.is_terminal(),
            "status must be terminal: {}",
            rec.status
        );
        assert!(worker_registry().lock().unwrap().get(&task_id).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `spawn_in_process_worker` registers the task's abort handle under its
    /// task id before returning, so `abort_in_process_worker` aborts a live
    /// in-flight worker immediately: the task is cancelled mid-run, and its
    /// registry entry is dropped by the task's RAII guard.
    #[tokio::test]
    async fn spawn_in_process_worker_abort_handle_aborts_a_live_worker() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("abort-race", dir.to_str().unwrap(), "sess_abort")
            .await
            .unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"launch_command": null, "base_url": "http://127.0.0.1:1/v1", "dgi_enabled": false}"#,
        )
        .unwrap();
        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test reads
        // the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "abort-race".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_abort".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: Some(10_000),
            overrides: Default::default(),
        };

        let handle = spawn_in_process_worker(spec, receipt::Baseline::default());
        // The registration is live the instant `spawn_in_process_worker`
        // returns: cancelling by id aborts the in-flight worker.
        assert!(
            worker_registry().lock().unwrap().contains_key(&task_id),
            "the spawn must register the abort handle before returning"
        );
        abort_in_process_worker(&task_id);
        let join = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("the aborted worker must finish promptly")
            .expect_err("an aborted worker surfaces as a JoinError");
        assert!(join.is_cancelled());
        // The task's RAII guard removed its registry entry on abort.
        assert!(
            worker_registry().lock().unwrap().get(&task_id).is_none(),
            "an aborted worker must not leave a registry entry behind"
        );

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression guard for the KV-prefix ordering invariant: the assembled
    /// worker system prompt MUST place the static persona at byte 0, then the
    /// `[Workspace]` root block, then the deterministic `[Workspace Skeleton]`,
    /// and finally the active-skills index (lowest → highest churn). This is
    /// what keeps the Turn-1 prefix byte-for-byte stable across sessions so the
    /// KV cache hits. Any reordering here silently degrades prefix reuse.
    #[test]
    fn system_prompt_prefix_ordering_is_stable_and_ordered() {
        let root = std::path::PathBuf::from("/work/repo");
        let skeleton = "[Workspace Skeleton]\n- src/\n- Cargo.toml\n- CLAUDE.md\n";

        let skills = vec![
            crate::skills::Skill {
                name: "canary-test-staging".into(),
                description: "Stage changes behind a targeted test file".into(),
                path: std::path::PathBuf::from("/work/repo/skills/canary-test-staging/SKILL.md"),
            },
            crate::skills::Skill {
                name: "hypothesis-generation".into(),
                description: "Structured root-cause hypothesis generation".into(),
                path: std::path::PathBuf::from("/work/repo/skills/hypothesis-generation/SKILL.md"),
            },
        ];
        let skills_index = skills::render_index(&skills);
        let prompt = build_worker_system_prompt(&root, true, skeleton, &skills_index);

        // (a) The static persona is byte-0 and is the FIRST text in the prompt.
        let persona = "You are Castor, an autonomous senior peer engineer";
        assert!(
            prompt.starts_with(persona),
            "persona must be byte 0, got prefix: {prompt:?}"
        );

        // Every section must appear, and each strictly after the last (ordering).
        let workspace = "[Workspace]\nRoot: /work/repo";
        let skeleton_marker = "[Workspace Skeleton]";
        // The skills index block is the `render_index` header (present-state
        // truth is a lowercase, unbracketed "Available skills." line).
        let skills_marker = "Available skills.";

        let p_persona = prompt.find(persona).expect("persona present");
        let p_workspace = prompt.find(workspace).expect("[Workspace] block present");
        let p_skeleton = prompt
            .find(skeleton_marker)
            .expect("[Workspace Skeleton] present");
        let p_skills = prompt.find(skills_marker).expect("skills index present");

        assert_eq!(p_persona, 0, "persona must start at byte 0");
        assert!(
            p_persona < p_workspace,
            "persona must precede [Workspace] (got persona={p_persona}, workspace={p_workspace})"
        );
        assert!(
            p_workspace < p_skeleton,
            "[Workspace] must precede [Workspace Skeleton] (got workspace={p_workspace}, skeleton={p_skeleton})"
        );
        assert!(
            p_skeleton < p_skills,
            "[Workspace Skeleton] must precede the skills index (got skeleton={p_skeleton}, skills={p_skills})"
        );

        // The `[Workspace]` block carries the exact root, and the skeleton
        // header is immediately followed by its deterministic entries.
        assert!(
            prompt.contains("\n\n[Workspace]\nRoot: /work/repo\n[Workspace Skeleton]\n- src/\n- Cargo.toml\n- CLAUDE.md\n"),
            "root and skeleton must be contiguous with a single newline join"
        );

        // The skills index is the terminal block (after the skeleton).
        let skills_suffix = &prompt[p_skills..];
        assert!(
            skills_suffix.contains("- canary-test-staging:")
                && skills_suffix.contains("- hypothesis-generation:"),
            "skills index must list every active skill: {skills_suffix}"
        );
    }

    /// When the workspace-skeleton prefix is disabled, the prompt still opens
    /// with the persona at byte 0, keeps the `[Workspace]` root, and omits the
    /// skeleton block entirely (but still appends the skills index).
    #[test]
    fn system_prompt_without_skeleton_still_ordered() {
        let root = std::path::PathBuf::from("/work/repo");
        let skills_index = skills::render_index(&[crate::skills::Skill {
            name: "hypothesis-generation".into(),
            description: "Structured root-cause hypothesis generation".into(),
            path: std::path::PathBuf::from("/work/repo/skills/hypothesis-generation/SKILL.md"),
        }]);

        // skeleton_enabled=false: even a non-empty skeleton string is ignored.
        let prompt = build_worker_system_prompt(
            &root,
            false,
            "[Workspace Skeleton]\n- src/\n",
            &skills_index,
        );

        assert!(prompt.starts_with("You are Castor, an autonomous senior peer engineer"));
        let p_workspace = prompt
            .find("[Workspace]\nRoot: /work/repo")
            .expect("workspace present");
        let p_skills = prompt
            .find("Available skills.")
            .expect("skills index present");
        assert!(
            p_workspace < p_skills,
            "[Workspace] must precede the skills index when skeleton is disabled"
        );
        assert!(
            !prompt.contains("[Workspace Skeleton]"),
            "skeleton must be omitted when disabled"
        );
    }

    /// The standing `Security & Authority` invariant must be present in the
    /// static (low-churn) persona block: it makes tool denials *binding*,
    /// forbids the `bash`/path bypass, and defines the escalation path to the
    /// cloud peer / operator. This is the normative half of the denial protocol
    /// (the other half is the directive carried by each denial message).
    #[test]
    fn system_prompt_defines_binding_denial_authority() {
        let root = std::path::PathBuf::from("/work/repo");
        let prompt = build_worker_system_prompt(&root, false, "", "");

        assert!(
            prompt.contains("Security & Authority:"),
            "invariant missing: {prompt}"
        );
        for needle in [
            "binding policy decisions",
            "Never route around",
            "`bash`/`cat`/`cp`/`mv`/`tee`",
            "report the constraint",
            "your cloud peer or the operator",
        ] {
            assert!(
                prompt.contains(needle),
                "invariant missing '{needle}': {prompt}"
            );
        }
        // The invariant sits in the static persona block: before [Workspace]
        // (byte-0 persona) and after the tool-routing list.
        let p_inv = prompt
            .find("Security & Authority:")
            .expect("invariant present");
        let p_workspace = prompt.find("[Workspace]").expect("workspace present");
        assert!(
            p_inv < p_workspace,
            "invariant must sit in the static block, before [Workspace]"
        );
    }

    #[tokio::test]
    async fn status_simplification_exhausted_reasoning_marks_task_completed_with_salvage() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("task reasoning fail", dir.to_str().unwrap(), "sess_fail")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "solve task".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_fail".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![
                Completion {
                    content: "".to_string(),
                    reasoning_content: Some("infinite thoughts...".into()),
                    tool_calls: Vec::new(),
                    finish_reason: Some("length".to_string()),
                    metrics: Metrics {
                        ttft_ms: None,
                        total_ms: 10.0,
                        tokens_per_sec: None,
                        prompt_tokens: None,
                        cached_tokens: None,
                        completion_tokens: None,
                        reasoning_tokens: None,
                        ..Metrics::default()
                    },
                },
                Completion {
                    content: "Salvage summary: reasoning ceiling hit".to_string(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    finish_reason: Some("stop".to_string()),
                    metrics: Metrics {
                        ttft_ms: None,
                        total_ms: 10.0,
                        tokens_per_sec: None,
                        prompt_tokens: None,
                        cached_tokens: None,
                        completion_tokens: None,
                        reasoning_tokens: None,
                        ..Metrics::default()
                    },
                },
            ])),
        };

        let config = hermetic_non_dgi_config(&dir);
        // This test exercises the salvage path, not the gate: the helper
        // already keeps DGI off so the dispatch never probes a live engine.

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert!(res.contains("Salvage summary: reasoning ceiling hit"));

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::CompletedWithSalvage);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_job_with_engine_fails_fast_when_dgi_probe_fails() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi fail fast", dir.to_str().unwrap(), "sess_dgi_fail")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_fail".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Bind and drop an ephemeral listener so connection refuses immediately.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://127.0.0.1:{closed_port}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap_err();
        assert!(
            err.starts_with("DgiProbeError:"),
            "expected DgiProbeError fail-fast, got: {err}"
        );

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.reason.unwrap().starts_with("DgiProbeError:"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A DGI-rejected dispatch must (a) flip the task to
    /// `RejectedDecomposition`, (b) never run the engine, and (c) leave a
    /// `dgi` REJECT event in the session ledger (the EventLogger is created
    /// before the gate precisely so rejections are explainable).
    #[tokio::test]
    async fn run_job_with_engine_rejects_monolith_and_logs_dgi_event() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi reject", dir.to_str().unwrap(), "sess_dgi_reject")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "rewrite everything".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_reject".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Stub engine whose probe returns OVERLOADED.
        use axum::Json;
        use axum::Router;
        use axum::routing::post;
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"content": "OVER"},
                        "logprobs": {"content": [{
                            "token": "OVER", "logprob": -0.2,
                            "top_logprobs": [
                                {"token": "OVER", "logprob": -0.2},
                                {"token": "AD", "logprob": -3.0}
                            ]
                        }]}
                    }]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://{addr}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "should never run",
            )])),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect_err("a rejected dispatch must fail fast");
        assert!(
            err.starts_with("DecompositionGateRejected:"),
            "expected gate rejection, got: {err}"
        );

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::RejectedDecomposition);

        // The ledger must carry the gate rejection event.
        let ledger = state
            .sessions()
            .join("sess_dgi_reject")
            .join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).expect("ledger must exist");
        let dgi_events: Vec<&str> = raw
            .lines()
            .filter(|l| l.contains("\"type\":\"dgi\""))
            .collect();
        assert!(
            !dgi_events.is_empty(),
            "rejected dispatch must log a dgi event, ledger was: {raw}"
        );
        assert!(
            dgi_events[0].contains("REJECT"),
            "dgi event must record REJECT, got: {}",
            dgi_events[0]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A probe error must also land a `dgi` PROBE_ERROR event in the ledger
    /// before the task flips to Failed (terminal-event guarantee).
    #[tokio::test]
    async fn run_job_with_engine_logs_dgi_probe_error_event() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi probe error", dir.to_str().unwrap(), "sess_dgi_perr")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_perr".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Bind and drop an ephemeral listener so connection refuses immediately.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://127.0.0.1:{closed_port}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap_err();
        assert!(err.starts_with("DgiProbeError:"), "got: {err}");

        let ledger = state.sessions().join("sess_dgi_perr").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).expect("ledger must exist");
        assert!(
            raw.contains("\"type\":\"dgi\"") && raw.contains("PROBE_ERROR"),
            "probe error must log a dgi PROBE_ERROR event, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `dgi_enabled = false` admits the dispatch without probing: the engine
    /// runs even when the configured endpoint would refuse, and no `dgi`
    /// event is emitted.
    #[tokio::test]
    async fn run_job_with_engine_dgi_disabled_skips_probe() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi disabled", dir.to_str().unwrap(), "sess_dgi_off")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_off".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Bind and drop an ephemeral listener: if the gate probed, it would
        // fail; with dgi_enabled=false it must never be contacted.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://127.0.0.1:{closed_port}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = false;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "done without probing",
            )])),
        };

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("dgi_enabled=false must admit without probing");
        assert_eq!(res, "done without probing");

        let ledger = state.sessions().join("sess_dgi_off").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).unwrap_or_default();
        assert!(
            !raw.contains("\"type\":\"dgi\""),
            "disabled gate must not emit dgi events, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With no serving model resolvable (`model = None` and the engine
    /// profile unreachable) and `dgi_fail_open = true`, the gate logs the
    /// `PROBE_ERROR` event but ADMITS the dispatch: the mock engine runs and
    /// the task completes. Hermetic even with a live engine on port 18020:
    /// `ports.engine = 0` points the profile probe at a dead port.
    #[tokio::test]
    async fn dgi_missing_model_fails_open_when_configured() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi fail open", dir.to_str().unwrap(), "sess_dgi_fo")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_fo".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = default_test_config(&dir);
        config.model = None;
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.ports.engine = 0;
        config.dgi_enabled = true;
        config.dgi_fail_open = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "admitted without a serving model",
            )])),
        };

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("dgi_fail_open=true must admit when no serving model resolves");
        assert_eq!(res, "admitted without a serving model");

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);

        // The fail-open admission still leaves a `dgi` PROBE_ERROR trace in
        // the ledger: the ungated dispatch must be explainable.
        let ledger = state.sessions().join("sess_dgi_fo").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).unwrap_or_default();
        assert!(
            raw.contains("\"type\":\"dgi\"") && raw.contains("PROBE_ERROR"),
            "fail-open admission must log a dgi PROBE_ERROR event, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With no serving model resolvable and `dgi_fail_open = false`, the gate
    /// fails the dispatch fast with the unadulterated DGI error and flips the
    /// task to Failed — the engine never runs. Hermetic via `ports.engine = 0`.
    #[tokio::test]
    async fn dgi_missing_model_fails_closed_when_fail_open_disabled() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi fail closed", dir.to_str().unwrap(), "sess_dgi_fc")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_fc".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = default_test_config(&dir);
        config.model = None;
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.ports.engine = 0;
        config.dgi_enabled = true;
        config.dgi_fail_open = false;

        // Empty script: if the gate ever let the dispatch through, the engine
        // would exhaust its responses — the fail-fast assertion must fire first.
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect_err("dgi_fail_open=false must fail the dispatch");
        assert_eq!(
            err,
            "DgiProbeError: no serving model available for the DGI gate"
        );

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.reason.unwrap().starts_with("DgiProbeError:"));

        let ledger = state.sessions().join("sess_dgi_fc").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).unwrap_or_default();
        assert!(
            raw.contains("\"type\":\"dgi\"") && raw.contains("PROBE_ERROR"),
            "fail-closed rejection must log a dgi PROBE_ERROR event, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The system prompt is a pure function of the workspace's stable shape and
    /// the build — **not** of the dispatch prompt. Two different prompts in the
    /// same workspace must therefore produce **byte-identical** system prompts
    /// (the warm KV prefix that resumed sessions reuse). The prompt-specific
    /// CPG/PPR context must NOT appear in the system prompt; it attaches to the
    /// user message instead.
    #[tokio::test]
    async fn system_prompt_is_byte_identical_across_prompts_and_cpg_goes_to_user_message() {
        let root = std::path::PathBuf::from("/work/repo");
        let skeleton = "[Workspace Skeleton]\n- src/\n- Cargo.toml\n";
        let skills_index = skills::render_index(&[crate::skills::Skill {
            name: "canary-test-staging".into(),
            description: "Stage changes behind a targeted test file".into(),
            path: std::path::PathBuf::from("/work/repo/skills/canary-test-staging/SKILL.md"),
        }]);

        // Two different prompts in the same workspace.
        let prompt_a = "fix the parser in src/ast.rs";
        let prompt_b = "write tests for the graph pagerank module";

        let sys_a = build_worker_system_prompt(&root, true, skeleton, &skills_index);
        let sys_b = build_worker_system_prompt(&root, true, skeleton, &skills_index);
        assert_eq!(
            sys_a, sys_b,
            "byte-identical system prompt is the warm KV prefix invariant"
        );

        // The system prompt is prompt-agnostic: no prompt-specific CPG/PPR
        // context (those land in the user message).
        assert!(
            !sys_a.contains("Retrieved Code Context"),
            "system prompt must NOT carry CPG/PPR retrieved context"
        );
        assert!(
            !sys_a.contains(prompt_a) && !sys_a.contains(prompt_b),
            "system prompt must not embed the dispatch prompt"
        );

        // With no CPG context (skeleton disabled) and no DGI advisory (the gate
        // is strictly binary and injects none), the augmentation is empty, so
        // the caller uses the raw prompt (preserving the fresh `[system, user]`
        // byte shape).
        let empty_aug = build_user_turn_augmentation(&root, false, prompt_a, None, true).await;
        assert!(
            empty_aug.is_empty(),
            "no CPG context and no DGI advisory -> empty augmentation"
        );
    }

    /// With a real workspace and the workspace-skeleton prefix enabled, the
    /// prompt-specific CPG/PPR retrieved-code context is computed and attached
    /// to the **user-message** augmentation (never the system prompt). The
    /// augmentation carries the `[Retrieved Code Context]` block and names the
    /// relevant symbol, but does not embed the raw prompt text (the prompt is
    /// appended after the block by the caller).
    #[cfg(feature = "ast")]
    #[tokio::test]
    async fn user_message_augmentation_carries_cpg_retrieved_context() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(
            src.join("calc.rs"),
            "pub fn calculate_sum(a: i32, b: i32) -> i32 { a + b }\npub fn calculate_product(a: i32, b: i32) -> i32 { a * b }\n",
        )
        .unwrap();

        let prompt = "Need the calculate_sum implementation";
        let aug = build_user_turn_augmentation(tmp.path(), true, prompt, None, true).await;

        assert!(
            !aug.is_empty(),
            "augmentation must carry the CPG/PPR retrieved context for this prompt"
        );
        assert!(
            aug.contains("[Retrieved Code Context]"),
            "the retrieved-code block header must land in the user message: {aug}"
        );
        assert!(
            aug.contains("calculate_sum"),
            "the relevant symbol must be named in the user message: {aug}"
        );
        assert!(
            !aug.contains(prompt),
            "the augmentation is a context prefix; the raw prompt is appended separately"
        );
        let _ = tmp;
    }

    #[tokio::test]
    async fn probe_git_provenance_handles_non_git_clean_and_dirty_repos() {
        let non_git = tempfile::tempdir().unwrap();
        assert_eq!(probe_git_provenance(non_git.path()).await, (None, None));

        let repo = tempfile::tempdir().unwrap();
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .arg("-C")
                .arg(repo.path())
                .args(args)
                .status()
                .expect("git command should run");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init"]);
        run_git(&["config", "user.email", "castor@example.com"]);
        run_git(&["config", "user.name", "Castor Test"]);
        std::fs::write(repo.path().join("tracked.txt"), "v1\n").unwrap();
        run_git(&["add", "tracked.txt"]);
        run_git(&["commit", "-m", "initial"]);

        // Untracked files do not mark git_dirty (--untracked-files=no).
        std::fs::write(repo.path().join("untracked.txt"), "temp\n").unwrap();
        let (head, dirty) = probe_git_provenance(repo.path()).await;
        assert!(
            head.as_ref()
                .is_some_and(|s| s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())),
            "expected 40-char SHA, got {head:?}"
        );
        assert_eq!(dirty, Some(false));

        // Modifying a tracked file flips git_dirty to Some(true).
        std::fs::write(repo.path().join("tracked.txt"), "v2\n").unwrap();
        let (head2, dirty2) = probe_git_provenance(repo.path()).await;
        assert_eq!(head2, head);
        assert_eq!(dirty2, Some(true));
    }

    /// A nested `cwd` inside a git repo is probed through the repo that
    /// contains it (not a `.git` marker on the subdir itself), and the
    /// dirty check is scoped with `-- .`: a dirty sibling must not mark a
    /// clean subdir dirty, while a change inside the subdir must.
    #[tokio::test]
    async fn probe_git_provenance_from_subdir_scopes_dirty_to_subdir() {
        let repo = tempfile::tempdir().unwrap();
        let root = repo.path();
        let run_git = |dir: &std::path::Path, args: &[&str]| {
            let status = std::process::Command::new("git")
                .arg("-C")
                .arg(dir)
                .args(args)
                .status()
                .expect("git command should run");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(root, &["init"]);
        run_git(root, &["config", "user.email", "castor@example.com"]);
        run_git(root, &["config", "user.name", "Castor Test"]);
        std::fs::write(root.join("sibling.txt"), "sibling v1\n").unwrap();
        let sub = root.join("a").join("b").join("task1");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("tracked.txt"), "v1\n").unwrap();
        run_git(root, &["add", "sibling.txt", "a/b/task1/tracked.txt"]);
        run_git(root, &["commit", "-m", "initial"]);

        // Dirty only the sibling: the subdir is clean.
        std::fs::write(root.join("sibling.txt"), "sibling v2\n").unwrap();
        let (head, dirty) = probe_git_provenance(&sub).await;
        assert!(
            head.as_ref()
                .is_some_and(|s| s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())),
            "expected 40-char SHA from subdir probe, got {head:?}"
        );
        assert_eq!(
            dirty,
            Some(false),
            "sibling dirt must not mark a clean subdir dirty"
        );

        // An untracked file inside the subdir does not mark dirty either
        // (--untracked-files=no).
        std::fs::write(sub.join("untracked.txt"), "temp\n").unwrap();
        assert_eq!(probe_git_provenance(&sub).await.1, Some(false));

        // Modifying a tracked file inside the subdir flips dirty.
        std::fs::write(sub.join("tracked.txt"), "v2\n").unwrap();
        let (head2, dirty2) = probe_git_provenance(&sub).await;
        assert_eq!(head2, head);
        assert_eq!(dirty2, Some(true));
    }

    /// `test_command` must land in the **user-turn** augmentation as an
    /// explicit required verification contract — never in the system prompt
    /// (the byte-identical KV-prefix invariant).
    #[tokio::test]
    async fn test_command_is_injected_into_user_turn_and_never_the_system_prompt() {
        let root = std::path::PathBuf::from("/work/repo");
        let skeleton = "[Workspace Skeleton]\n- src/\n";
        let sys = build_worker_system_prompt(&root, false, skeleton, "");
        let cmd = "cargo test --lib";
        let aug =
            build_user_turn_augmentation(&root, false, "fix the parser", Some(cmd), true).await;

        assert!(
            aug.contains("[Required Verification Command]"),
            "the verification contract block must be present: {aug}"
        );
        assert!(
            aug.contains(cmd),
            "the augmentation must name the exact test command: {aug}"
        );
        // The KV-prefix invariant: the system prompt is byte-identical and
        // carries no dispatch-specific text.
        assert!(
            !sys.contains(cmd) && !sys.contains("[Required Verification Command]"),
            "the system prompt must NEVER carry the test_command"
        );

        // Whitespace-only commands are ignored (no empty contract block).
        let blank = build_user_turn_augmentation(&root, false, "p", Some("   "), true).await;
        assert!(
            blank.is_empty(),
            "a blank test_command adds nothing: {blank}"
        );
    }

    /// `resolve_deadline` maps a configured `timeout_ms` to a wall-clock
    /// duration and treats `None` / `0` as "no ceiling".
    #[test]
    fn resolve_deadline_maps_timeout_ms_and_disables_on_zero() {
        let mut spec = JobSpec {
            task_id: "t".into(),
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "s".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        assert_eq!(resolve_deadline(&spec), None);
        spec.timeout_ms = Some(0);
        assert_eq!(resolve_deadline(&spec), None);
        spec.timeout_ms = Some(15_000);
        assert_eq!(
            resolve_deadline(&spec),
            Some(std::time::Duration::from_millis(15_000))
        );
    }

    /// A `timeout_ms` deadline that expires mid-session transitions the task
    /// to terminal `Failed` with a clear timeout reason and releases the FIFO
    /// gate slot (the session never completes).
    #[tokio::test]
    async fn run_job_timeout_ms_deadline_fails_task_and_releases_slot() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("slow task", dir.to_str().unwrap(), "sess_timeout")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "slow task".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_timeout".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            // A short wall-clock ceiling: the engine stalls forever, so the
            // deadline fires in milliseconds. `resolve_deadline` carries the
            // value verbatim into the failure reason, which the assertion
            // below pins exactly.
            timeout_ms: Some(200),
            overrides: Default::default(),
        };

        // An engine that never responds: the timeout must fire first.
        struct HangingEngine;
        #[async_trait]
        impl ChatEngine for HangingEngine {
            async fn chat(
                &self,
                _messages: &[Message],
                _tools: &[ToolSchema],
                _stream: bool,
                _effort: Option<&str>,
            ) -> Result<Completion, EngineError> {
                std::future::pending::<()>().await;
                unreachable!()
            }
        }

        let config = hermetic_non_dgi_config(&dir);

        let err = tokio::time::timeout(
            std::time::Duration::from_secs(120),
            run_job_with_engine(
                &spec,
                &state,
                &config,
                &(Arc::new(HangingEngine) as Arc<dyn ChatEngine>),
                None,
                &receipt::Baseline::default(),
            ),
        )
        .await
        .expect("the worker deadline must fire well inside the test budget")
        .expect_err("a timed-out session must fail the dispatch");

        assert!(
            err.contains("wall-clock timeout"),
            "the failure reason must name the timeout, got: {err}"
        );
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(
            rec.reason
                .as_deref()
                .is_some_and(|r| r.contains("200") && r.contains("timeout")),
            "the task record must carry a clear timeout reason: {:?}",
            rec.reason
        );

        // The FIFO gate slot is cleanly released: no slot files remain.
        let slots_left = std::fs::read_dir(state.task_slots())
            .map(|rd| rd.count())
            .unwrap_or(0);
        assert_eq!(slots_left, 0, "the timed-out worker must release its slot");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
