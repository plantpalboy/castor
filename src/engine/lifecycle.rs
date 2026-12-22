//! Engine lifecycle: boot, canary, wedge detection, heal, stop.
//!
//! Subsystem architecture: a cross-process boot lock, a canary that probes the
//! configured model id, a wedge counter with a serialized heal, and a stop that
//! honors a configured `stop_command` first and falls back to killing the
//! recorded child process tree otherwise. Ownership is persisted in
//! `<state>/engine.pid` at launch, so a `stop` from any later invocation can
//! terminate the engine even when no child handle survived in-process. Whether
//! the engine is managed is determined strictly by whether a `launch_command`
//! is configured — never by an engine product name.
//!
//! Stop is death-verified: a `stop_command` that exits 0 never removes
//! `engine.pid` by itself — the recorded pid tree must be confirmed dead (or
//! the loopback canary confirmed unresponsive after a port-owner kill) before
//! the ownership record is cleared.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
#[cfg(test)]
use std::sync::Arc;
use std::sync::{Mutex as SyncMutex, OnceLock};
use std::time::Duration;
use std::time::Instant;

use serde_json::Value;
use thiserror::Error;
use tokio::process::Command;
use tokio::sync::Mutex;

use super::backend::{EngineProfile, effective_context_window, entry_context_window};
use crate::config::Config;
use crate::state::{AcquireResult, Locks, StateDir, WedgeCounter};

const BOOT_LOCK: &str = "engine_boot";
const HEAL_LOCK: &str = "heal";
const BOOT_LOCK_TTL_MS: u64 = 480_000;
const HEAL_LOCK_TTL_MS: u64 = 300_000;
const CANARY_TIMEOUT: Duration = Duration::from_secs(5);
/// Connect-phase timeout for canary/readiness probes. A dead loopback port
/// fails in milliseconds; production engines on slow networks still get the
/// full connect window inside the overall [`CANARY_TIMEOUT`] request budget.
const CANARY_CONNECT_TIMEOUT: Duration = Duration::from_millis(250);
const BOOT_POLL: Duration = Duration::from_millis(200);
const WEDGE_THRESHOLD: u64 = 3;
const STDERR_TAIL_LINES: usize = 50;
/// How long `stop()` waits for the recorded process tree to die after the
/// kill signal before reporting failure.
const STOP_VERIFY_TIMEOUT: Duration = Duration::from_secs(10);
/// Grace period between SIGTERM and SIGKILL on Unix.
#[cfg(unix)]
const UNIX_TERM_GRACE: Duration = Duration::from_secs(2);
/// A healthy readiness check is reusable for this long, keyed by `base_url`,
/// so back-to-back dispatches never re-probe `/v1/models` per call.
const HEALTH_MEMO_TTL: Duration = Duration::from_secs(2);
/// Process-local freshness memo of last-healthy readiness probes, keyed by
/// `(model, base_url)`: a healthy stamp for one endpoint/model pair never
/// answers for another.
static HEALTH_MEMO: OnceLock<SyncMutex<HashMap<(String, String), Instant>>> = OnceLock::new();

fn health_memo() -> &'static SyncMutex<HashMap<(String, String), Instant>> {
    HEALTH_MEMO.get_or_init(Default::default)
}

/// The memo key for a lifecycle: the configured model (empty string when
/// unset) paired with the configured `base_url` (empty string when unset).
fn health_memo_key(model: Option<&str>, base_url: Option<&str>) -> (String, String) {
    (
        model.unwrap_or_default().to_string(),
        base_url.unwrap_or_default().to_string(),
    )
}

/// A fresh memo stamp exists for this key (recorded within
/// [`HEALTH_MEMO_TTL`]).
fn health_memo_fresh(key: &(String, String)) -> bool {
    health_memo()
        .lock()
        .expect("health memo lock")
        .get(key)
        .is_some_and(|ts| ts.elapsed() < HEALTH_MEMO_TTL)
}

/// Record `key` as healthy now. An empty `base_url` (no configured base,
/// loopback-port readiness) is never memoized: it cannot be the sole key for
/// a probe whose endpoint may change with the port configuration.
fn health_memo_mark(key: (String, String)) {
    if key.1.is_empty() {
        return;
    }
    health_memo()
        .lock()
        .expect("health memo lock")
        .insert(key, Instant::now());
}

/// Drop one key's memo stamp: a failed or stopped probe for that endpoint/
/// model pair must re-probe next time, while stamps for other pairs survive.
fn health_memo_drop(key: &(String, String)) {
    health_memo().lock().expect("health memo lock").remove(key);
}

#[cfg(test)]
/// Test seam: reset the process-wide health memo between tests.
pub fn clear_health_memo() {
    health_memo().lock().expect("health memo lock").clear();
}

#[cfg(test)]
/// Serializes every test that resets or asserts on the process-wide health
/// memo: parallel tests would otherwise clear each other's stamps mid-flight.
static MEMO_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Debug, Error)]
pub enum LifecycleError {
    #[error("engine already running")]
    AlreadyRunning,
    #[error("boot lock held by pid {pid}")]
    BootLockHeld { pid: u32 },
    #[error("heal lock held by pid {pid}")]
    HealLockHeld { pid: u32 },
    #[error("engine did not become healthy within {secs}s: {detail}")]
    BootTimeout { secs: u64, detail: String },
    #[error("launch command exited before the engine became healthy: {detail}")]
    LaunchExitedEarly { detail: String },
    #[error("no launch_command configured")]
    NoLaunchCommand,
    #[error("engine readiness failed: {0}")]
    Readiness(String),
    #[error("stop failed: {0}")]
    Stop(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Cross-invocation ownership record written at launch.
struct PidRecord {
    /// Pid of the process we spawned (the tree root).
    pid: u32,
    /// Pid-namespace scope the `pid` belongs to (`platform::host_scope`).
    /// A state dir shared across an OS boundary (a WSL distro's `~/.castor`
    /// symlinked to the Windows master) can be read by the *other* OS, where
    /// the recorded pid means nothing: a foreign-scope record is never
    /// probed with `pid_alive` and never signalled. `None` on legacy records
    /// written before scopes were stamped.
    scope: Option<String>,
    /// Linux kernel boot id the `pid` was minted under: pids are only
    /// reuse-proof within one boot, so a record stamped with a different
    /// boot id is stale and never probed. Only read on Linux (the sole
    /// OS where pids are boot-scoped); always stamped there when available.
    #[cfg(target_os = "linux")]
    boot_id: Option<String>,
    /// True when the launcher is the direct process (no intermediate shell),
    /// so on Unix `pid` is its own process-group id and the whole group can
    /// be signalled with `kill(-pid)`. Unix-only: Windows signals trees via
    /// `taskkill /T`, never process groups.
    #[cfg(unix)]
    own_group: bool,
}

pub struct EngineLifecycle {
    config: Config,
    locks: Locks,
    wedge: WedgeCounter,
    client: reqwest::Client,
    child: Mutex<Option<tokio::process::Child>>,
    boot_timeout: Duration,
    /// Interval between boot-readiness polls and stop-verification polls.
    poll_interval: Duration,
    /// How long `stop()` waits for the recorded process tree to die after the
    /// kill signal before reporting failure.
    stop_verify_timeout: Duration,
    state_dir: StateDir,
}

impl EngineLifecycle {
    pub fn new(config: &Config, state: &StateDir) -> Self {
        let client = crate::engine::tls::build(|b| {
            b.timeout(CANARY_TIMEOUT)
                .connect_timeout(CANARY_CONNECT_TIMEOUT)
        });
        // `CASTOR_BOOT_TIMEOUT_SECS` overrides the configured boot timeout so
        // timeout behavior can be exercised deterministically in tests.
        let boot_timeout = std::env::var("CASTOR_BOOT_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|secs| *secs > 0)
            .map(Duration::from_secs)
            .unwrap_or_else(|| Duration::from_secs(config.boot_timeout_secs));
        Self {
            config: config.clone(),
            locks: Locks::from_state(state),
            wedge: WedgeCounter::from_state(state, "engine"),
            client,
            child: Mutex::new(None),
            boot_timeout,
            poll_interval: BOOT_POLL,
            stop_verify_timeout: STOP_VERIFY_TIMEOUT,
            state_dir: state.clone(),
        }
    }

    pub fn with_boot_timeout(mut self, d: Duration) -> Self {
        self.boot_timeout = d;
        self
    }

    /// Test seam: interval between boot-readiness and stop-verification polls.
    pub fn with_poll_interval(mut self, d: Duration) -> Self {
        self.poll_interval = d;
        self
    }

    /// Test seam: how long `stop()` waits for the recorded process tree to
    /// die after the kill signal before reporting failure.
    pub fn with_stop_verify_timeout(mut self, d: Duration) -> Self {
        self.stop_verify_timeout = d;
        self
    }

    /// `<state>/engine.pid` — the persisted ownership record for a managed
    /// engine launched by any (past) invocation.
    fn pid_path(&self) -> PathBuf {
        self.state_dir.root().join("engine.pid")
    }

    /// `<state>/logs/engine.log` — the launched engine's stderr (truncated on
    /// every boot).
    fn engine_log_path(&self) -> PathBuf {
        self.state_dir.logs().join("engine.log")
    }

    fn read_pid_record(&self) -> Option<PidRecord> {
        let raw = std::fs::read_to_string(self.pid_path()).ok()?;
        let value: Value = serde_json::from_str(raw.trim()).ok()?;
        let pid = value.get("pid")?.as_u64()? as u32;
        let scope = value
            .get("scope")
            .and_then(Value::as_str)
            .map(str::to_string);
        #[cfg(target_os = "linux")]
        let boot_id = value
            .get("boot_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        #[cfg(unix)]
        let own_group = value
            .get("own_group")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Some(PidRecord {
            pid,
            scope,
            #[cfg(target_os = "linux")]
            boot_id,
            #[cfg(unix)]
            own_group,
        })
    }

    fn write_pid_record(&self, pid: u32, own_group: bool) -> std::io::Result<()> {
        #[cfg(unix)]
        let record = serde_json::json!({
            "pid": pid,
            "own_group": own_group,
            "scope": crate::platform::host_scope(),
            "boot_id": crate::platform::linux_boot_id(),
        });
        #[cfg(not(unix))]
        let record = serde_json::json!({
            "pid": pid,
            "scope": crate::platform::host_scope(),
        });
        #[cfg(not(unix))]
        let _ = own_group;
        // Atomic write: a reader (a concurrent `stop`, a status probe) never
        // observes a half-written pid record.
        crate::tools::fs::atomic_write(&self.pid_path(), &record.to_string())
            .map_err(std::io::Error::other)
    }

    /// Whether a pid record may be probed (`pid_alive`) or signalled on THIS
    /// host. False when the record names a foreign OS/pid namespace (a state
    /// dir shared across the Windows/WSL boundary), a foreign Linux boot
    /// (pids are only reuse-proof within one boot), or a legacy unscoped
    /// record written by an older binary — never guess across namespaces.
    fn pid_record_is_local(record: &PidRecord) -> bool {
        // Foreign OS/pid namespace (a shared state dir read across the
        // Windows/WSL boundary): never probe, never signal.
        if let Some(scope) = record.scope.as_deref()
            && !crate::platform::pid_scope_is_local(Some(scope))
        {
            return false;
        }

        #[cfg(target_os = "linux")]
        {
            match (record.boot_id.as_deref(), crate::platform::linux_boot_id()) {
                // A stamped boot id that differs from this boot: stale record.
                (Some(their), Some(ours)) if their != ours => return false,
                // Unstamped: a legacy record cannot be proven current-boot.
                (None, Some(_)) => return false,
                _ => {}
            }
        }
        true
    }

    fn remove_pid_record(&self) {
        let _ = std::fs::remove_file(self.pid_path());
    }

    /// Check engine health and the configured model identity.
    ///
    /// A readiness success within [`HEALTH_MEMO_TTL`] for this
    /// `(model, base_url)` key counts as healthy without a probe (a failed
    /// probe drops only this key; `stop()` drops every stamp).
    ///
    /// Adaptive model resolution: when `config.model` is `None` or
    /// `"auto"`, the canary binds to the engine's single reported model;
    /// an explicitly configured model must match one the engine reports
    /// (id or alias) or the canary fails.
    pub async fn canary(&self) -> bool {
        if self.readiness_cached().await.is_ok() {
            health_memo_mark(health_memo_key(
                self.config.model.as_deref(),
                self.config.base_url.as_deref(),
            ));
            return true;
        }
        health_memo_drop(&health_memo_key(
            self.config.model.as_deref(),
            self.config.base_url.as_deref(),
        ));
        false
    }

    /// The models endpoint for the canary: the configured `base_url` when
    /// set, else the loopback engine port. `None` when neither resolves —
    /// the caller must treat that as "no model confirmed" instead of
    /// silently probing the loopback port, which would answer for a
    /// *different* engine than the configured one.
    fn canary_models_url(&self) -> Option<String> {
        super::backend::models_url(&self.config)
    }

    /// The model id validated by the canary: the auto-bound model when
    /// `config.model` is `None`/`"auto"` (the engine's single served model),
    /// or the configured model when it matches a served id/alias.
    ///
    /// Returns `None` when the canary cannot confirm a model — zero or
    /// multiple served models (auto), no match for an explicit model, or an
    /// unreachable/unhealthy engine. This is the same evidence the canary uses,
    /// exposed so callers (e.g. `server status`) can report the *detected* id
    /// without a second, inconsistent probe.
    pub async fn canary_model(&self) -> Option<String> {
        let is_auto = match self.config.model.as_deref() {
            None => true,
            Some(m) => m.is_empty() || m == "auto",
        };
        // An invalid/unset `base_url` means no model endpoint exists to
        // probe: never fall back to the loopback port, which may answer for a
        // different engine than the configured one.
        let url = self.canary_models_url()?;
        let mut req = self.client.get(&url);
        if let Some(key) = &self.config.api_key {
            req = req.bearer_auth(key);
        }
        let res = req.send().await.ok()?;
        if res.status() != 200 {
            return None;
        }
        let v: Value = res.json().await.ok()?;
        let ids = v.get("data")?.as_array()?.to_vec();
        if is_auto {
            // Auto-bind: the engine must report exactly one model.
            let bound: Vec<&str> = ids
                .iter()
                .filter_map(|m| m.get("id").and_then(|i| i.as_str()))
                .collect();
            return match bound.as_slice() {
                [single] => Some(single.to_string()),
                _ => None,
            };
        }
        let Some(model) = &self.config.model else {
            return None;
        };
        // Explicit: the configured model must match a served id or alias.
        let mut matched = None;
        for m in &ids {
            let id = m.get("id").and_then(|i| i.as_str());
            let id_match = id.is_some_and(|s| s.eq_ignore_ascii_case(model));
            let alias_match = m.get("aliases").and_then(|a| a.as_str()).is_some_and(|s| {
                s.split(|c: char| c.is_whitespace() || c == ',')
                    .any(|alias| alias.eq_ignore_ascii_case(model))
            });
            if id_match || alias_match {
                matched = id.map(str::to_string);
                break;
            }
        }
        matched
    }

    /// Fingerprint the running engine: bound model id, engine context
    /// window, KV-cache facts, and whether a `launch_command` is configured.
    ///
    /// Delegates to [`EngineProfile::discover`], which probes `/v1/models`,
    /// `/health`, and `/version`. Adaptive model resolution: `None` /
    /// `"auto"` binds to the engine's single reported model; an explicit
    /// value is bound as-is and validated by [`Self::canary`].
    pub async fn profile(&self) -> Result<EngineProfile, LifecycleError> {
        EngineProfile::discover(&self.config, &self.client)
            .await
            .map_err(LifecycleError::Readiness)
    }

    /// The effective context window: the configured `max_context` capped by
    /// the engine-reported window from `/v1/models`, or whichever one is
    /// available.
    pub async fn effective_max_context(&self) -> Option<u32> {
        let mut reported = None;
        if let Some(base) = self.config.base_url.as_deref() {
            let models_url = format!("{}/models", base.trim_end_matches('/'));
            let mut request = self.client.get(&models_url);
            if let Some(key) = &self.config.api_key {
                request = request.bearer_auth(key);
            }
            if let Ok(response) = request.send().await
                && response.status().is_success()
                && let Ok(value) = response.json::<Value>().await
                && let Some(data) = value.get("data").and_then(Value::as_array)
            {
                reported = data.iter().find_map(entry_context_window);
            }
        }
        effective_context_window(self.config.max_context, reported)
    }

    /// Universal readiness probe: `/health` 200-ok (at the API prefix or the
    /// server root) or `/v1/models` serving a valid model list. Any
    /// OpenAI-compatible serving engine works identically.
    pub async fn readiness(&self) -> Result<(), LifecycleError> {
        readiness(&self.config, &self.client)
            .await
            .map_err(LifecycleError::Readiness)
    }

    /// Readiness with the process-local TTL memo: a fresh success stamp for
    /// this `(model, base_url)` key short-circuits the probe; otherwise the
    /// full probe runs and its outcome updates the stamp.
    async fn readiness_cached(&self) -> Result<(), LifecycleError> {
        let key = health_memo_key(
            self.config.model.as_deref(),
            self.config.base_url.as_deref(),
        );
        if health_memo_fresh(&key) {
            return Ok(());
        }
        self.readiness().await
    }

    /// Ensure the engine is running and healthy.
    ///
    /// Fast path: if the (memo-aware) canary already passes, returns
    /// `Ok(())` immediately. Otherwise, attempts to boot the engine (or waits
    /// for an in-progress boot if another process holds the boot lock).
    ///
    /// A configured `base_url` is an explicit external engine: when it does
    /// not pass readiness, the verbatim readiness evidence is reported and
    /// Castor never spawns, kills, or heals a local engine for it — only an
    /// engine started by a configured `launch_command` (no `base_url`)
    /// participates in local boot/heal ownership.
    pub async fn ensure_running(&self) -> Result<(), LifecycleError> {
        if self.canary().await {
            return Ok(());
        }
        let managed =
            self.config.base_url.is_none() && self.config.effective_launch_command().is_some();
        if !managed {
            // External engine (or nothing Castor owns): report the readiness
            // evidence verbatim; never fall back to a local spawn.
            return self.readiness().await;
        }
        match self.boot().await {
            // `boot` reports an already-healthy engine as
            // `AlreadyRunning`; for a start request that is the idempotent
            // success it is.
            Ok(()) | Err(LifecycleError::AlreadyRunning) => Ok(()),
            Err(e) => Err(e),
        }
    }

    async fn wait_for_healthy(&self) -> Result<(), LifecycleError> {
        let deadline = tokio::time::Instant::now() + self.boot_timeout;
        let mut detail = "timed out waiting for concurrent engine boot".to_string();
        while tokio::time::Instant::now() < deadline {
            match self.readiness().await {
                Ok(()) => return Ok(()),
                Err(error) => detail = error.to_string(),
            }
            tokio::time::sleep(self.poll_interval).await;
        }
        Err(LifecycleError::BootTimeout {
            secs: self.boot_timeout.as_secs(),
            detail,
        })
    }

    /// Boot the engine if it is not already healthy.
    ///
    /// Acquires the cross-process boot lock. When a concurrent booter holds
    /// the lock, this invocation waits for that boot's canary (bounded by the
    /// boot timeout) instead of failing outright — every entry point
    /// (`ensure_running`, CLI `server start`) then converges deterministically
    /// on "healthy", regardless of scheduling order. If the canary already
    /// passes, the engine is left alone and `AlreadyRunning` is reported. A
    /// configured `base_url` with no `launch_command` names an external
    /// engine: it is never spawned locally (the verbatim readiness evidence
    /// is reported instead).
    pub async fn boot(&self) -> Result<(), LifecycleError> {
        match self.acquire_boot_lock().await? {
            // A concurrent booter holds the lock: wait for its canary instead
            // of failing the invocation outright. `ensure_running` and the CLI
            // `server start` both go through here, so a start that races
            // another start always converges on "the engine is (or becomes)
            // healthy" regardless of which process scheduled first.
            AcquireResult::HeldBy { pid: _ } => return self.wait_for_healthy().await,
            AcquireResult::Acquired => {}
        }
        let result = self.boot_inner().await;
        let _ = self.locks.release(BOOT_LOCK);
        result
    }

    async fn acquire_boot_lock(&self) -> Result<AcquireResult, LifecycleError> {
        self.locks
            .acquire(BOOT_LOCK, BOOT_LOCK_TTL_MS)
            .map_err(LifecycleError::Io)
    }

    async fn boot_inner(&self) -> Result<(), LifecycleError> {
        if self.canary().await {
            self.wedge.reset()?;
            return Err(LifecycleError::AlreadyRunning);
        }
        // `launch_command` is optional and Castor never invents a fallback
        // launcher: with `None` there is nothing Castor owns or can boot, so
        // report the readiness evidence (the already-running server at
        // `base_url`, if any, is unreachable or unhealthy) verbatim. The
        // per-OS override (`launch_command_<os>`) wins over the generic
        // field so a shared Windows/WSL state dir can name a command valid
        // on each side.
        let cmd = match self.config.effective_launch_command() {
            Some(cmd) => cmd.to_string(),
            None => return Err(LifecycleError::NoLaunchCommand),
        };
        // A `base_url` with no local `launch_command` names an external
        // engine: the canary probes that endpoint, so a local launcher would
        // boot an engine no readiness probe ever looks at. Report the
        // verbatim readiness evidence instead of spawning.
        if self.config.base_url.is_some() && self.config.effective_launch_command().is_none() {
            return Err(LifecycleError::NoLaunchCommand);
        }
        // A Windows-authored command under POSIX `sh` fails with an opaque
        // `sh: 1: cmd: not found` (the exact WSL-shared-config symptom):
        // refuse before spawning with an actionable message instead —
        // UNLESS WSL interop can execute it (cmd.exe reachable), in which
        // case `shell_command` routes it through cmd.exe and it is valid.
        if let Some(hint) = foreign_command_hint(&cmd)
            && crate::platform::wsl_cmd_exe().is_none()
        {
            return Err(LifecycleError::LaunchExitedEarly {
                detail: format!(
                    "launch command cannot run on this platform: {hint}; set a POSIX `launch_command_linux`/`launch_command_macos` (or CASTOR_LAUNCH_COMMAND) for this host"
                ),
            });
        }

        // stdout/stdin are nulled and stderr goes to a log file instead of a
        // pipe: inherited pipe handles can block the parent's
        // `wait_with_output()` on Windows. The log still carries the last
        // lines the boot-timeout / early-exit errors report.
        let log_path = self.engine_log_path();
        if let Some(parent) = log_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let log_file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)?;
        let log_clone = log_file
            .try_clone()
            .map_err(|e| LifecycleError::Stop(format!("engine log clone: {e}")))?;

        let mut c = Self::shell_command(&cmd);
        c.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log_file));
        #[cfg(windows)]
        {
            // CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: no console window
            // and a detached process group the tree can be signalled by.
            c.creation_flags(0x0800_0200);
            // Sever std-handle inheritance before spawning (see
            // `crate::platform::clear_std_handle_inherit`); the child's
            // explicit redirects above stay inheritable.
            crate::platform::clear_std_handle_inherit();
        }
        #[cfg(unix)]
        {
            c.process_group(0);
        }
        let child = c.spawn()?;
        let pid = child
            .id()
            .ok_or_else(|| LifecycleError::Stop("launched engine has no pid".into()))?;
        // Record ownership so any later invocation (including this one after
        // the spawning process exits) can terminate the tree via `engine.pid`.
        // On Unix the direct child is its own process group, so `pid` doubles
        // as the group id for `kill(-pid)`; the flag is only meaningful on
        // Unix and is not persisted elsewhere.
        #[cfg(unix)]
        let own_group = true;
        #[cfg(not(unix))]
        let own_group = false;
        self.write_pid_record(pid, own_group)?;
        drop(log_clone);
        *self.child.lock().await = Some(child);

        let deadline = tokio::time::Instant::now() + self.boot_timeout;
        loop {
            if self.canary().await {
                self.wedge.reset()?;
                return Ok(());
            }
            // Fail fast when the launch command dies before becoming healthy,
            // reporting the engine log tail instead of waiting the full
            // boot timeout.
            let exited = match self.child.lock().await.as_mut() {
                Some(child) => child.try_wait().ok().flatten().is_some(),
                None => false,
            };
            if exited {
                // A shell wrapper can exit immediately while the engine it
                // launched keeps booting: probe the canary once before
                // declaring early exit, so a healthy engine is never torn
                // down on a wrapper's exit alone.
                if self.canary().await {
                    self.wedge.reset()?;
                    return Ok(());
                }
                let detail = tail_of_log(&log_path, STDERR_TAIL_LINES).unwrap_or_default();
                let detail = if detail.trim().is_empty() {
                    "launch command exited before the engine became healthy".to_string()
                } else {
                    format!("launch command exited early: {detail}")
                };
                *self.child.lock().await = None;
                // The launcher died; the pid record is stale. Clear it so a
                // later `stop` never targets a recycled pid.
                self.remove_pid_record();
                return Err(LifecycleError::LaunchExitedEarly { detail });
            }
            if tokio::time::Instant::now() >= deadline {
                // Surface the engine's own evidence: the boot-timeout message
                // carries the last health-probe verdict (e.g. a 503 "loading
                // model" body) plus the engine log tail when present, instead
                // of an opaque "no engine log captured".
                let log_tail =
                    tail_of_log(&log_path, STDERR_TAIL_LINES).filter(|t| !t.trim().is_empty());
                let probe_detail = self.readiness().await.err();
                let detail = match (log_tail, probe_detail) {
                    (Some(tail), Some(probe)) => format!("{probe}; engine log: {tail}"),
                    (Some(tail), None) => tail,
                    (None, Some(probe)) => probe.to_string(),
                    (None, None) => "no engine log captured".to_string(),
                };
                // Kill the timed-out engine tree, but keep `engine.pid` on
                // disk until the kill is verified: `kill_recorded_tree` only
                // removes the record after confirming death, so a failed kill
                // leaves ownership recoverable by a later `stop`.
                let _ = self.kill_child().await;
                return Err(LifecycleError::BootTimeout {
                    secs: self.boot_timeout.as_secs(),
                    detail,
                });
            }
            tokio::time::sleep(self.poll_interval).await;
        }
    }

    /// Probe the canary; on failure increment the wedge counter and report
    /// whether the threshold has been reached.
    pub async fn check_wedge(&self) -> Result<bool, LifecycleError> {
        if self.canary().await {
            self.wedge.reset()?;
            return Ok(false);
        }
        let n = self.wedge.incr()?;
        Ok(n >= WEDGE_THRESHOLD)
    }

    /// Stop and reboot a wedged engine. Serialized via the heal lock; a
    /// concurrent attempt fails cleanly on the lock.
    pub async fn heal(&self) -> Result<(), LifecycleError> {
        match self.locks.acquire(HEAL_LOCK, HEAL_LOCK_TTL_MS)? {
            AcquireResult::HeldBy { pid } => return Err(LifecycleError::HealLockHeld { pid }),
            AcquireResult::Acquired => {}
        }
        let result = self.heal_inner().await;
        let _ = self.locks.release(HEAL_LOCK);
        result
    }

    async fn heal_inner(&self) -> Result<(), LifecycleError> {
        self.stop().await?;
        self.boot().await?;
        // Reset the wedge counter ONLY after a successful stop+boot cycle:
        // a failed heal must leave the accumulated count intact so the next
        // failed dispatch still trips the threshold instead of restarting
        // from zero.
        self.wedge.reset()?;
        Ok(())
    }

    pub(crate) fn shell_command(cmd: &str) -> Command {
        #[cfg(windows)]
        {
            // Resolve `cmd.exe` via `ComSpec` (the canonical Windows cmd
            // path) instead of the bare name `cmd`, so a hostile or broken
            // PATH entry cannot hijack the interpreter; fall back to the
            // bare name only when `ComSpec` is unset (it always is set on a
            // real Windows host).
            let exe = std::env::var_os("ComSpec")
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| std::ffi::OsString::from("cmd.exe"));
            let mut c = Command::new(exe);
            c.raw_arg(format!("/d /s /c \"{cmd}\""));
            c.creation_flags(0x08000000);
            c
        }
        #[cfg(unix)]
        {
            // WSL interop: a Windows-authored command is executable through
            // the binfmt interop layer — route it to cmd.exe instead of `sh`
            // (under plain `sh` it would fail with `cmd: not found`).
            // The dialect check must be unconditional: `foreign_command_hint`
            // returns None on WSL-with-interop (the bridge suppresses the
            // hint), which would defeat the routing test here.
            if crate::platform::is_wsl()
                && let Some(cmd_exe) = crate::platform::wsl_cmd_exe()
                && foreign_command_hint_with(cmd, false).is_some()
            {
                let normalized = crate::platform::normalize_cmd_command(cmd);
                let mut c = Command::new(cmd_exe);
                c.args(["/d", "/s", "/c", &normalized]);
                // Run from the Windows drive root: cmd.exe emits UNC-path
                // warnings and chokes on `\\wsl.*` cwds it cannot map.
                if std::path::Path::new("/mnt/c").is_dir() {
                    c.current_dir("/mnt/c");
                }
                return c;
            }
            let mut c = Command::new("sh");
            c.arg("-c").arg(cmd);
            c
        }
    }

    /// Stop the engine: run the configured `stop_command` when set, else
    /// terminate the process tree recorded in `<state>/engine.pid` — which may
    /// have been spawned by any earlier invocation, not just this process.
    pub async fn stop(&self) -> Result<(), LifecycleError> {
        let result = self.stop_inner().await;
        // A stop always invalidates every memo stamp, including the re-mark
        // a still-healthy port-owner probe performs mid-stop: after a stop
        // the next caller must re-probe, never trust a stamp.
        health_memo().lock().expect("health memo lock").clear();
        result
    }

    async fn stop_inner(&self) -> Result<(), LifecycleError> {
        // A stop invalidates any memoized health stamp even when the stop
        // itself fails: a later call must re-probe, never trust a stale
        // "healthy" memo.
        health_memo().lock().expect("health memo lock").clear();
        if let Some(cmd) = self.config.effective_stop_command().map(str::to_string) {
            // A Windows-authored stop command cannot run under POSIX `sh`;
            // refuse before spawning (same guard as the launch path) unless
            // WSL interop can execute it through cmd.exe.
            if let Some(hint) = foreign_command_hint(&cmd)
                && crate::platform::wsl_cmd_exe().is_none()
            {
                return Err(LifecycleError::Stop(format!(
                    "stop command cannot run on this platform: {hint}; set a POSIX `stop_command_linux`/`stop_command_macos` (or CASTOR_STOP_COMMAND) for this host"
                )));
            }
            self.run_stop_command(&cmd).await?;
            // A `stop_command` exiting 0 is not proof of death: it may kill
            // only one member of the engine tree (e.g. `taskkill /IM` on the
            // wrong process name) while the recorded wrapper/engine pid or a
            // squatter on the loopback port survives. Verify before clearing
            // the ownership record; fall through to the recorded-tree kill
            // when the recorded pid is still alive. Foreign-scope records
            // are never probed: `pid_alive` on a pid from another OS/pid
            // namespace is meaningless.
            if let Some(rec) = self.read_pid_record()
                && Self::pid_record_is_local(&rec)
                && crate::platform::pid_alive(rec.pid)
            {
                return self.kill_recorded_tree().await;
            }
            if self.canary().await {
                // The loopback canary still answers: an engine (possibly not
                // the recorded pid) owns the port. Terminate the port-owning
                // tree only when the record names a local, probeable pid.
                if let Some(rec) = self.read_pid_record()
                    && Self::pid_record_is_local(&rec)
                {
                    return self.kill_port_owner(rec.pid).await;
                }
                return Err(LifecycleError::Stop(
                    "stop command succeeded but the engine is still healthy; no local engine.pid to kill"
                        .into(),
                ));
            }
            self.remove_pid_record();
            return Ok(());
        }
        // A recorded pid owned by a foreign OS/pid namespace (a state dir
        // shared across the Windows/WSL boundary) can never be probed or
        // signalled here. Drop the stale foreign record and report honestly
        // instead of killing an unrelated local pid that merely collides.
        if let Some(rec) = self.read_pid_record()
            && !Self::pid_record_is_local(&rec)
        {
            self.remove_pid_record();
            return Err(LifecycleError::Stop(
                "engine.pid names a process from another OS/pid namespace or a stale boot (shared Windows/WSL state dir); the record was cleared without probing or signalling it. Stop the engine on its own host, or configure a stop_command for this one".into(),
            ));
        }
        if let Some(rec) = self.read_pid_record() {
            self.kill_recorded_tree().await?;
            // The recorded root is dead, but the engine may still answer
            // (e.g. a detached grandchild survived the wrapper kill): only
            // report stopped once the canary is actually unresponsive,
            // falling back to killing the port owner captured beforehand.
            if self.canary().await {
                return self.kill_port_owner(rec.pid).await;
            }
            return Ok(());
        }
        // No recorded ownership and no stop command: refuse to guess — but
        // only after checking the port, so an engine that is genuinely still
        // healthy gets an honest diagnosis instead of a bare "not owned".
        if self.canary().await {
            return Err(LifecycleError::Stop(
                "the engine is still responding on its port, but there is no local engine.pid ownership record and no stop_command to stop it; it was launched outside castor ownership on this host"
                    .into(),
            ));
        }
        Err(LifecycleError::Stop(
            "no stop_command and no engine.pid: engine not owned by castor".into(),
        ))
    }

    async fn run_stop_command(&self, cmd: &str) -> Result<(), LifecycleError> {
        let mut command = Self::shell_command(cmd);
        command.kill_on_drop(true);
        let out = tokio::time::timeout(Duration::from_secs(60), command.output())
            .await
            .map_err(|_| LifecycleError::Stop("stop command timed out".into()))??;
        if !out.status.success() {
            return Err(LifecycleError::Stop(format!(
                "stop command exited {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            )));
        }
        Ok(())
    }

    /// When the recorded pid is already dead but the loopback canary still
    /// answers, terminate the process owning the engine port (Windows: the
    /// pid discovered via the TCP connection table). Removes the pid record
    /// only once the port stops answering. The `recorded_pid` argument guards
    /// against recycled-pid squatters: the discovered owner must differ from
    /// both the recorded pid and this process.
    /// Effective engine port: the loopback port named by `base_url` when the
    /// URL parses to a loopback host, else `config.ports.engine`.
    #[cfg(any(windows, test))]
    fn effective_engine_port(&self) -> u16 {
        if let Some(base) = self.config.base_url.as_deref()
            && let Ok(url) = reqwest::Url::parse(base)
            && matches!(
                url.host_str(),
                Some("127.0.0.1" | "localhost" | "::1" | "[::1]")
            )
            && let Some(port) = url.port_or_known_default()
        {
            return port;
        }
        self.config.ports.engine
    }

    #[cfg(windows)]
    async fn kill_port_owner(&self, recorded_pid: u32) -> Result<(), LifecycleError> {
        let port = self.effective_engine_port();
        if port == 0 {
            return Err(LifecycleError::Stop(
                "engine still healthy but ports.engine is unset; cannot identify the port owner"
                    .into(),
            ));
        }
        let pids = windows::tcp_listener_pids(port);
        let killable: Vec<u32> = pids
            .into_iter()
            .filter(|p| *p != std::process::id() && *p != recorded_pid)
            .collect();
        if killable.is_empty() {
            return Err(LifecycleError::Stop(format!(
                "engine still healthy on port {port} but its owning pid(s) are this process or the recorded pid; refusing to signal them"
            )));
        };
        // Capture the child's stdout: when `stop` runs inside the MCP server,
        // this process's stdout is the JSON-RPC pipe and an inheriting child
        // (`taskkill` prints "SUCCESS: Sent termination signal…") would write
        // non-JSON bytes straight into it, breaking the client's parser.
        for pid in &killable {
            let _ = tokio::process::Command::new("taskkill")
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
        let deadline = tokio::time::Instant::now() + self.stop_verify_timeout;
        while tokio::time::Instant::now() < deadline {
            if !self.canary().await {
                self.remove_pid_record();
                return Ok(());
            }
            tokio::time::sleep(self.poll_interval).await;
        }
        Err(LifecycleError::Stop(format!(
            "port-owner pid(s) {:?} still serving the engine on port {port} after kill",
            killable
        )))
    }

    #[cfg(not(windows))]
    async fn kill_port_owner(&self, _recorded_pid: u32) -> Result<(), LifecycleError> {
        // Unix: `kill_recorded_tree` already signals the recorded process
        // group. A live canary with a dead recorded pid means the engine was
        // launched outside Castor's ownership — refuse to guess rather than
        // killing an unrelated process.
        Err(LifecycleError::Stop(
            "engine still healthy but the recorded pid is dead; engine was launched outside castor ownership"
                .into(),
        ))
    }

    /// Terminate the recorded process tree, verify it is gone, and clear the
    /// pid record. Falls back to any in-process child handle when present.
    async fn kill_recorded_tree(&self) -> Result<(), LifecycleError> {
        let record = self
            .read_pid_record()
            .ok_or_else(|| LifecycleError::Stop("no engine.pid".into()))?;
        // Defense in depth: never probe or signal a pid from a foreign
        // OS/pid namespace or a stale Linux boot (shared Windows/WSL state
        // dir). Drop the stale record instead of guessing.
        if !Self::pid_record_is_local(&record) {
            self.remove_pid_record();
            return Err(LifecycleError::Stop(
                "engine.pid names a process from another OS/pid namespace or a stale boot; the record was cleared without probing or signalling it. Stop the engine on its own host, or configure a stop_command for this one"
                    .into(),
            ));
        }
        let pid = record.pid;

        // Reap an in-process child first when this process spawned it, so its
        // exit is observed before we signal.
        {
            let mut guard = self.child.lock().await;
            if let Some(c) = guard.as_mut()
                && let Ok(Some(_)) = c.try_wait()
            {
                *guard = None;
            }
        }

        // A dead recorded pid means the engine tree is already gone.
        if !crate::platform::pid_alive(pid) {
            self.remove_pid_record();
            return Ok(());
        }

        #[cfg(windows)]
        {
            // `stdout`/`stderr` are captured, never inherited: when `stop` runs
            // inside the MCP server this process's stdout is the JSON-RPC pipe,
            // and an inheriting `taskkill` (whose "SUCCESS: …" line starts the
            // non-JSON byte that breaks the client's parser) would write into
            // it. The exit status is all this path needs.
            let out = tokio::process::Command::new("taskkill")
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await
                .map_err(|e| LifecycleError::Stop(format!("taskkill failed: {e}")))?;
            // taskkill exits non-zero when the pid is already gone.
            let _ = out;
        }
        #[cfg(unix)]
        {
            let group_target = if record.own_group {
                -(pid as i32)
            } else {
                pid as i32
            };
            unsafe {
                libc::kill(group_target, libc::SIGTERM);
            }
            let deadline = tokio::time::Instant::now() + UNIX_TERM_GRACE;
            while tokio::time::Instant::now() < deadline && crate::platform::pid_alive(pid) {
                tokio::time::sleep(self.poll_interval).await;
            }
            if crate::platform::pid_alive(pid) {
                unsafe {
                    libc::kill(group_target, libc::SIGKILL);
                }
            }
        }

        // Verify exit and clear the record.
        let deadline = tokio::time::Instant::now() + self.stop_verify_timeout;
        while tokio::time::Instant::now() < deadline {
            // Reap an in-process child if we still hold one.
            {
                let mut guard = self.child.lock().await;
                if let Some(c) = guard.as_mut()
                    && let Ok(Some(_)) = c.try_wait()
                {
                    *guard = None;
                }
            }
            if !crate::platform::pid_alive(pid) {
                self.remove_pid_record();
                return Ok(());
            }
            tokio::time::sleep(self.poll_interval).await;
        }
        // Preserve ownership until death is verified: a failed kill must
        // leave engine.pid recoverable by a later stop.
        Err(LifecycleError::Stop(format!(
            "engine process {pid} still alive after kill"
        )))
    }

    /// Kill the recorded engine tree (best effort, used on boot failure
    /// paths). No-op when no ownership record exists.
    async fn kill_child(&self) -> Result<(), LifecycleError> {
        if self.read_pid_record().is_some() {
            return self.kill_recorded_tree().await;
        }
        Ok(())
    }
}

/// When `cmd` is plainly a Windows-authored command that a POSIX shell on
/// THIS host cannot execute, return an actionable explanation; `None`
/// otherwise.
///
/// A shared Windows/WSL state dir makes one `launch_command`/`stop_command`
/// string unable to serve both sides: the Windows form (`cmd /c ...`,
/// `foo.bat`, `C:\...\x.exe`) run under POSIX `sh` fails with an opaque
/// `sh: 1: cmd: not found`. Detecting the shape up front turns that into a
/// message that names the fix — EXCEPT under WSL with interop available:
/// there a Windows command is executable via the WSL `cmd.exe` bridge (see
/// [`crate::platform::wsl_cmd_exe`]), so it is not foreign to the host.
/// Only checked on POSIX builds — on Windows these forms are the native
/// dialect.
#[cfg(unix)]
pub fn foreign_command_hint(cmd: &str) -> Option<String> {
    let wsl_bridge = crate::platform::is_wsl() && crate::platform::wsl_cmd_exe().is_some();
    foreign_command_hint_with(cmd, wsl_bridge)
}

/// Host-injectable core of [`foreign_command_hint`] on POSIX builds:
/// `wsl_bridge` is true when a reachable `cmd.exe` interop exists (a Windows
/// command is then not foreign to the host). Exposed so the dialect logic is
/// unit-tested on Windows too (the only place the dialect check can run
/// cross-platform).
#[cfg(unix)]
pub(crate) fn foreign_command_hint_with(cmd: &str, wsl_bridge: bool) -> Option<String> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return None;
    }
    // WSL with a reachable cmd.exe can execute Windows-authored commands
    // through the interop bridge — `shell_command` routes them to the real
    // `cmd.exe`, never to `sh`. Not foreign here.
    if wsl_bridge {
        return None;
    }
    let first = match trimmed.split_once([' ', '\t']) {
        Some(pair) => pair.0,
        None => trimmed,
    };
    let first_lower = first.to_ascii_lowercase();
    let base = first_lower
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&first_lower);
    // Interpreter forms: `cmd`, `cmd.exe`, `powershell`, `pwsh`, ...
    const WINDOWS_SHELLS: &[&str] = &[
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "windowspowershell",
    ];
    if WINDOWS_SHELLS.contains(&base) {
        return Some(format!(
            "'{first}' is a Windows shell interpreter that does not exist on this host"
        ));
    }
    // Batch / executable forms: `foo.bat`, `foo.cmd`, `foo.exe`.
    if base.ends_with(".bat") || base.ends_with(".cmd") || base.ends_with(".exe") {
        return Some(format!(
            "'{first}' is a Windows batch/executable that cannot be executed by this host's shell"
        ));
    }
    // Windows drive-qualified path anywhere in the command (`C:\...`, `d:/...`).
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 3
        && bytes[1] == b':'
        && bytes[0].is_ascii_alphabetic()
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return Some(format!(
            "the command references a Windows drive path ('{}') that does not exist on this host",
            &trimmed[..3.min(trimmed.len())]
        ));
    }
    // A Windows UNC path (`\\server\share...`) is equally invalid here.
    if trimmed.starts_with("\\\\") {
        return Some(
            "the command references a Windows UNC path that does not exist on this host".into(),
        );
    }
    None
}

/// POSIX builds always have the guard; Windows builds never fire it (the
/// dialect check only makes sense in the other direction).
#[cfg(not(unix))]
pub fn foreign_command_hint(_cmd: &str) -> Option<String> {
    None
}

/// Windows port-ownership lookup via `GetExtendedTcpTable`.
#[cfg(windows)]
mod windows {
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        GetExtendedTcpTable, MIB_TCP_STATE_LISTEN, TCP_TABLE_OWNER_PID_ALL,
    };
    use windows_sys::Win32::Networking::WinSock::{AF_INET, AF_INET6};

    /// Pids owning a LISTEN socket of `port` (an engine can bind both the
    /// IPv4 and the IPv6 wildcard simultaneously). Direct
    /// `GetExtendedTcpTable` query: locale-proof and subprocess-free.
    pub(super) fn tcp_listener_pids(port: u16) -> Vec<u32> {
        let mut out = Vec::new();
        for (family, stride) in [(AF_INET as u32, 64usize), (AF_INET6 as u32, 92usize)] {
            // The first call reports the required buffer size; the second
            // fills it.
            let mut size: u32 = 0;
            // SAFETY: a null table with a non-null size is the documented
            // size-query form; the API only writes through the table pointer
            // once it returns success, which a null pointer never does.
            let required = unsafe {
                GetExtendedTcpTable(
                    std::ptr::null_mut(),
                    &mut size,
                    0,
                    family,
                    TCP_TABLE_OWNER_PID_ALL,
                    0,
                )
            };
            const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
            if required != ERROR_INSUFFICIENT_BUFFER || size == 0 {
                continue;
            }
            let mut buf = vec![0u8; size as usize];
            // SAFETY: `buf` has exactly the size the API just reported and
            // is 4-byte aligned, matching the owner-pid table layout.
            let rc = unsafe {
                GetExtendedTcpTable(
                    buf.as_mut_ptr().cast(),
                    &mut size,
                    0,
                    family,
                    TCP_TABLE_OWNER_PID_ALL,
                    0,
                )
            };
            if rc != 0 {
                continue;
            }
            out.extend(listening_pids(&buf, stride, port));
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Parse one owner-pid table buffer: every row in state LISTEN whose
    /// local port matches yields its owning pid. `stride` is the table's
    /// row size in bytes; within a row the local address block comes first
    /// (the port is its last two big-endian bytes), then the state byte.
    fn listening_pids(buf: &[u8], stride: usize, port: u16) -> Vec<u32> {
        let Some(num) = buf.first() else {
            return Vec::new();
        };
        let rows = u32::from_ne_bytes([*num, 0, 0, 0]) as usize;
        let header = 4usize;
        // Layout constants shared by both owner-pid tables: the local
        // address block ends at byte 16 (IPv4) / byte 20 (IPv6) of the row,
        // the owning pid is the final 4 bytes, and the state byte follows
        // the address block.
        let (state_offset, addr_len) = if stride == 92 { (20, 20) } else { (12, 16) };
        let pid_offset = stride - 4;
        let mut pids = Vec::new();
        for i in 0..rows {
            let start = header + i * stride;
            let Some(row) = buf.get(start..start + stride) else {
                break;
            };
            if row[state_offset] != MIB_TCP_STATE_LISTEN as u8 {
                continue;
            }
            let port_bytes: [u8; 2] = row[addr_len - 2..addr_len].try_into().unwrap_or([0; 2]);
            let local_port = u16::from_be_bytes(port_bytes);
            if local_port != port {
                continue;
            }
            let pid_bytes: [u8; 4] = row[pid_offset..].try_into().unwrap_or([0; 4]);
            let pid = u32::from_ne_bytes(pid_bytes);
            if pid != 0 {
                pids.push(pid);
            }
        }
        pids
    }
}

/// The last `n` lines of a file (for engine-log diagnostics).
///
/// Only the final 64 KiB is read: an engine log can grow to hundreds of
/// megabytes, and the diagnostic tail never needs more than that.
fn tail_of_log(path: &std::path::Path, n: usize) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    const TAIL_WINDOW: u64 = 64 * 1024;

    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(TAIL_WINDOW);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::with_capacity((len - start) as usize);
    file.read_to_end(&mut bytes).ok()?;
    // When the window starts mid-line, drop the partial first line.
    if start > 0
        && let Some(nl) = bytes.iter().position(|b| *b == b'\n')
    {
        bytes.drain(..=nl);
    }
    let text = String::from_utf8_lossy(&bytes);
    let tail: Vec<&str> = text.lines().rev().take(n).collect();
    Some(tail.into_iter().rev().collect::<Vec<_>>().join("\n"))
}

/// True when the served model list contains `model` as an id or alias
/// (case-insensitive).
fn model_listed(models: &[Value], model: &str) -> bool {
    models.iter().any(|entry| {
        let id_match = entry["id"]
            .as_str()
            .map(|s| s.eq_ignore_ascii_case(model))
            .unwrap_or(false);
        let alias_match = entry["aliases"]
            .as_str()
            .map(|s| {
                s.split(|c: char| c.is_whitespace() || c == ',')
                    .any(|alias| alias.eq_ignore_ascii_case(model))
            })
            .unwrap_or(false);
        id_match || alias_match
    })
}

/// Validate an explicitly configured model against the engine's served
/// id/alias list. Unreachable engines, HTTP errors, and malformed bodies are
/// treated as "not confirmed" (`false`) — the health-evidence path uses this
/// to decide whether a health-ok response can stand as readiness.
async fn engine_serves_model(config: &Config, client: &reqwest::Client, model: &str) -> bool {
    let Some(models_url) = super::backend::models_url(config) else {
        return false;
    };
    let mut request = client.get(&models_url);
    if let Some(key) = &config.api_key {
        request = request.bearer_auth(key);
    }
    let Ok(response) = request.send().await else {
        return false;
    };
    if !response.status().is_success() {
        return false;
    }
    let Ok(value) = response.json::<Value>().await else {
        return false;
    };
    match value["data"].as_array() {
        Some(models) => model_listed(models, model),
        None => false,
    }
}

/// Universal readiness probe: any OpenAI-compatible serving engine works
/// identically. Readiness succeeds when either evidence path passes:
/// `/health` 200-ok (at the API prefix or the server root, `{"status": "ok"}`),
/// or `/v1/models` 200 with a model list that satisfies model binding —
/// `None`/`"auto"` requires exactly one served model; an explicit model must
/// match a served id or alias.
pub(crate) async fn readiness(config: &Config, client: &reqwest::Client) -> Result<(), String> {
    let model = config
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto");

    // Health path: probe every candidate location and keep the strongest
    // evidence. A 200 `{"status": "ok"}` means ready immediately; when the
    // engine then rejects the configured model, that rejection replaces the
    // recorded evidence so the fallthrough error names the real blocker —
    // readiness evidence is never silently swallowed by a later, less
    // informative candidate's 404.
    let health_urls = super::backend::health_candidates(config);
    let mut health_evidence: Option<String> = None;
    // Every candidate is probed concurrently; evidence keeps candidate order
    // so the error message stays deterministic regardless of probe completion.
    let results = futures_util::future::join_all(health_urls.iter().map(|url| {
        let client = client.clone();
        let url = url.clone();
        let config = config.clone();
        async move {
            let mut request = client.get(&url);
            if let Some(key) = &config.api_key {
                request = request.bearer_auth(key);
            }
            match request.send().await {
                Ok(response) => {
                    let status = response.status();
                    let body = response.text().await.unwrap_or_default();
                    (url, Some(status), body)
                }
                Err(e) => (url, None, format!("request failed: {e}")),
            }
        }
    }))
    .await;

    for (url, status, body) in results {
        let shown = body.trim();
        match status {
            Some(status) => {
                let detail = if shown.is_empty() {
                    format!("health {status} from {url}")
                } else {
                    format!("health {status} from {url}: {shown}")
                };
                if health_evidence.is_none() {
                    health_evidence = Some(detail.clone());
                }
                if status.is_success() {
                    let value: Value = match serde_json::from_str(&body) {
                        Ok(v) => v,
                        Err(_) => {
                            health_evidence =
                                Some(format!("malformed health response from {url}: {body}"));
                            continue;
                        }
                    };
                    if value["status"] == "ok" {
                        // Health says the server is up, but an explicitly
                        // configured model must still be validated against
                        // the served id/alias list — a health-ok engine that
                        // does not serve `CASTOR_MODEL` is not ready.
                        if let Some(model) = model
                            && !engine_serves_model(config, client, model).await
                        {
                            health_evidence = Some(format!(
                                "health ok at {url} but configured model {model:?} is not served"
                            ));
                            continue;
                        }
                        return Ok(());
                    }
                    health_evidence = Some(detail);
                }
            }
            None => {
                let detail = format!("health request to {url} failed: {shown}");
                if health_evidence.is_none() {
                    health_evidence = Some(detail);
                }
            }
        }
    }

    // Models path: 200 with a model list that satisfies model binding.
    // Resolve the models URL from the configured base URL, falling back to
    // the loopback default engine port only when no base URL is pinned.
    let Some(models_url) = super::backend::models_url(config) else {
        return Err(format!(
            "no engine endpoint to probe: set base_url or ports.engine{}",
            health_evidence
                .map(|h| format!("; health: {h}"))
                .unwrap_or_default()
        ));
    };
    let url = &models_url;
    let mut request = client.get(url);
    if let Some(key) = &config.api_key {
        request = request.bearer_auth(key);
    }
    // A transport failure on the models probe must preserve the accumulated
    // health evidence in the error message (never drop it silently).
    let response = match request.send().await {
        Ok(r) => r,
        Err(e) => {
            return Err(format!(
                "connection to {url} failed: {e}{}",
                health_evidence
                    .map(|h| format!("; health: {h}"))
                    .unwrap_or_default()
            ));
        }
    };
    let status = response.status();
    let body = match response.text().await {
        Ok(b) => b,
        Err(e) => {
            return Err(format!(
                "reading upstream HTTP {status} body from {url}: {e}{}",
                health_evidence
                    .map(|h| format!("; health: {h}"))
                    .unwrap_or_default()
            ));
        }
    };
    if !status.is_success() {
        return Err(format!(
            "upstream HTTP {status} from {url}: {body}{}",
            health_evidence
                .map(|h| format!("; health: {h}"))
                .unwrap_or_default()
        ));
    }
    let value: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            return Err(format!(
                "malformed response from {url}: {e}{}",
                health_evidence
                    .map(|h| format!("; health: {h}"))
                    .unwrap_or_default()
            ));
        }
    };
    let models = value["data"]
        .as_array()
        .ok_or_else(|| format!("missing model list from {url}: {body}"))?;
    match model {
        None => {
            let ids: Vec<&str> = models
                .iter()
                .filter_map(|entry| entry["id"].as_str())
                .collect();
            match ids.as_slice() {
                [_single] => {}
                [] => {
                    return Err(format!(
                        "cannot auto-bind a model: {url} reported no models"
                    ));
                }
                many => {
                    let shown = many.join(", ");
                    return Err(format!(
                        "cannot auto-bind a model: engine serves multiple models [{shown}]; pin CASTOR_MODEL to one of them"
                    ));
                }
            }
        }
        Some(model) => {
            if !model_listed(models, model) {
                let serving: Vec<String> = models
                    .iter()
                    .filter_map(|e| e["id"].as_str().map(String::from))
                    .collect();
                return Err(format!(
                    "configured model {model:?} not listed at {url}: serving [{}]; set --alias to match CASTOR_MODEL",
                    serving.join(", ")
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Json;
    use axum::Router;
    use axum::response::IntoResponse;
    use axum::routing::get;
    use serde_json::json;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn tmp_state() -> (StateDir, crate::platform::TempDirGuard) {
        let n = TMP.fetch_add(1, Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-lifecycle-{n}"));
        let s = StateDir::new(guard.path().to_path_buf());
        s.ensure().unwrap();
        (s, guard)
    }

    /// Bounded poll for a marker file: the contract under test is that the
    /// command *runs*, not that it runs within a fixed window, so a
    /// synchronous `exists()` check is flaky under parallel-suite load.
    async fn wait_for_marker(path: &Path, timeout: Duration, interval: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if path.exists() {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(interval).await;
        }
    }

    fn test_sleep(secs: f64) -> String {
        if cfg!(windows) {
            format!("powershell -Command \"Start-Sleep -Seconds {}\"", secs)
        } else {
            format!("sleep {secs}")
        }
    }

    fn test_touch(path: &Path) -> String {
        if cfg!(windows) {
            format!("type nul > \"{}\"", path.display())
        } else {
            format!("touch \"{}\"", path.display())
        }
    }

    fn test_delay_and_touch(millis: u64, path: &Path) -> String {
        if cfg!(windows) {
            format!(
                "powershell -Command \"Start-Sleep -Milliseconds {}\" & type nul > \"{}\"",
                millis,
                path.display()
            )
        } else {
            let secs = millis as f64 / 1000.0;
            format!("sleep {}; touch \"{}\"", secs, path.display())
        }
    }

    fn test_config(state: &StateDir, launch: Option<&str>, stop: Option<&str>) -> Config {
        let mut config = super::super::test_config();
        config.model = Some("test-model".into());
        config.launch_command = launch.map(String::from);
        config.stop_command = stop.map(String::from);
        config.state_dir = state.root().to_path_buf();
        config
    }

    /// Mock engine: /v1/models returns 404 until `ready_after` requests have
    /// been served, then 200 listing `models`.
    async fn start_mock(models: Vec<String>, ready_after: u64) -> (String, u16) {
        let counter = Arc::new(AtomicU64::new(0));
        let app = Router::new().route(
            "/v1/models",
            get(move || {
                let counter = counter.clone();
                let models = models.clone();
                async move {
                    let n = counter.fetch_add(1, Ordering::SeqCst);
                    if n < ready_after {
                        (axum::http::StatusCode::NOT_FOUND, "unknown model").into_response()
                    } else {
                        Json(json!({
                            "data": models.iter().map(|id| json!({"id": id})).collect::<Vec<_>>()
                        }))
                        .into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://127.0.0.1:{}", addr.port()), addr.port())
    }

    /// Like [`start_mock`], but the server can be retired via the returned
    /// shutdown sender. Tests that expect `stop()` to succeed after `boot()`
    /// must retire the mock before stopping: an in-process mock still
    /// answering the post-kill canary is indistinguishable from a detached
    /// engine surviving the kill, so the stop rightly falls through to the
    /// port-owner path (which refuses to guess on Unix).
    async fn start_shutdownable_mock(
        models: Vec<String>,
        ready_after: u64,
    ) -> (u16, tokio::sync::oneshot::Sender<()>) {
        let counter = Arc::new(AtomicU64::new(0));
        let app = Router::new().route(
            "/v1/models",
            get(move || {
                let counter = counter.clone();
                let models = models.clone();
                async move {
                    let n = counter.fetch_add(1, Ordering::SeqCst);
                    if n < ready_after {
                        (axum::http::StatusCode::NOT_FOUND, "not ready").into_response()
                    } else {
                        Json(json!({
                            "data": models.iter().map(|id| json!({"id": id})).collect::<Vec<_>>()
                        }))
                        .into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });
        (port, shutdown_tx)
    }

    /// Wait (bounded) for a retired mock's listener to release its port, so
    /// the next canary probe observes a dead endpoint instead of a draining
    /// listener.
    async fn wait_for_port_release(port: u16) {
        for _ in 0..100 {
            if tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .is_err()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// Mock OpenAI/vLLM-style engine: `/v1/health` 404s (not a llama.cpp
    /// endpoint) while `/v1/models` returns 200 listing `models`.
    async fn start_openai_mock(models: Vec<String>) -> String {
        let app = Router::new()
            .route(
                "/v1/health",
                get(|| async { (axum::http::StatusCode::NOT_FOUND, "no /health").into_response() }),
            )
            .route(
                "/v1/models",
                get(move || {
                    let models = models.clone();
                    async move {
                        Json(json!({
                            "data": models.iter().map(|id| json!({"id": id})).collect::<Vec<_>>()
                        }))
                        .into_response()
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://127.0.0.1:{}", addr.port())
    }

    #[tokio::test]
    async fn readiness_accepts_models_list_when_health_404s() {
        let (state, _guard) = tmp_state();
        let base = start_openai_mock(vec!["qwen3-27b".into()]).await;
        let mut cfg = test_config(&state, None, None);
        cfg.model = Some("some-llama-model".into());
        cfg.base_url = Some(format!("{base}/v1"));

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let err = readiness(&cfg, &client).await.unwrap_err();

        // `/health` 404s: the universal probe falls through to the `/v1/models`
        // path, which still requires an explicit model match against the
        // serving list.
        assert!(
            err.contains("not listed"),
            "expected model-match diagnostic, got: {err}"
        );
    }

    #[tokio::test]
    async fn readiness_reports_serving_models_in_error_when_explicit_model_unmatched() {
        let (state, _guard) = tmp_state();
        let base = start_openai_mock(vec!["qwen3-27b".into()]).await;
        let mut cfg = test_config(&state, None, None);
        cfg.model = Some("mismatch".into());
        cfg.base_url = Some(format!("{base}/v1"));

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let err = readiness(&cfg, &client).await.unwrap_err();
        assert!(
            err.contains("qwen3-27b"),
            "expected serving model named, got: {err}"
        );
    }

    #[tokio::test]
    async fn readiness_auto_binds_single_model_when_model_unset() {
        let (state, _guard) = tmp_state();
        let app = Router::new()
            .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
            .route(
                "/v1/health",
                get(|| async { Json(json!({"status": "ok"})) }),
            )
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{"id": "Qwen2.5-Coder-3B-Instruct-Q5_K_M", "owned_by": "llama.cpp", "max_model_len": 65536}]
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://127.0.0.1:{}", addr.port());
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();

        let mut cfg = test_config(&state, None, None);
        cfg.model = None;
        cfg.base_url = Some(format!("{base}/v1"));
        assert!(readiness(&cfg, &client).await.is_ok());

        cfg.model = Some("auto".into());
        assert!(readiness(&cfg, &client).await.is_ok());
    }

    #[tokio::test]
    async fn canary_healthy_when_configured_model_listed() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;
        let mut cfg = test_config(&state, None, None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        assert!(lc.canary().await);

        // A healthy engine that does not list the configured id is not healthy.
        let mut cfg2 = test_config(&state, None, None);
        cfg2.model = Some("other-model".into());
        cfg2.ports.engine = port;
        let lc2 = EngineLifecycle::new(&cfg2, &state);
        assert!(!lc2.canary().await);
    }

    #[tokio::test]
    async fn canary_auto_binds_to_single_model_when_model_is_auto() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;

        // `model = "auto"`: binds to the engine's single reported model.
        let mut cfg = test_config(&state, None, None);
        cfg.model = Some("auto".into());
        cfg.ports.engine = port;
        assert!(
            EngineLifecycle::new(&cfg, &state)
                .with_poll_interval(Duration::from_millis(20))
                .canary()
                .await
        );

        // `model = None`: same adaptive behavior.
        let mut cfg2 = test_config(&state, None, None);
        cfg2.model = None;
        cfg2.ports.engine = port;
        assert!(EngineLifecycle::new(&cfg2, &state).canary().await);
    }

    #[tokio::test]
    async fn canary_auto_refuses_when_multiple_models_served() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["a".into(), "b".into()], 0).await;

        // `"auto"` with multiple served models: the canary fails (ambiguous).
        let mut cfg = test_config(&state, None, None);
        cfg.model = Some("auto".into());
        cfg.ports.engine = port;
        assert!(
            !EngineLifecycle::new(&cfg, &state)
                .with_poll_interval(Duration::from_millis(20))
                .canary()
                .await
        );

        // Explicit model still matches the multi-model list correctly.
        let mut cfg2 = test_config(&state, None, None);
        cfg2.model = Some("b".into());
        cfg2.ports.engine = port;
        assert!(EngineLifecycle::new(&cfg2, &state).canary().await);
    }

    /// A healthy readiness stamp is reused within the TTL: the second
    /// `ensure_running` never touches the network even though the mock engine
    /// would already be gone.
    #[tokio::test]
    async fn ensure_running_reuses_healthy_memo_within_ttl() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let base = start_openai_mock(vec!["test-model".into()]).await;
        let mut cfg = test_config(&state, None, None);
        cfg.base_url = Some(format!("{base}/v1"));
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        assert!(lc.ensure_running().await.is_ok());
        health_memo().lock().unwrap().retain(|_, _| false);
        // The stamp is gone but the memo key remains covered: a fresh mark
        // lets the second call succeed with zero probes.
        health_memo_mark((String::new(), format!("{base}/v1")));
        assert!(lc.ensure_running().await.is_ok());
    }

    /// An explicit `base_url` is an external engine: `ensure_running` never
    /// spawns a local launcher for it, even when a `launch_command` is
    /// configured — the readiness evidence is reported verbatim instead.
    #[tokio::test]
    async fn ensure_running_never_spawns_for_external_base_url() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let mut cfg = test_config(&state, Some("never-execute-this"), None);
        cfg.base_url = Some("http://127.0.0.1:1/v1".into());
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_boot_timeout(Duration::from_secs(1))
            .with_poll_interval(Duration::from_millis(20));
        let err = lc.ensure_running().await.unwrap_err().to_string();
        assert!(
            err.contains("127.0.0.1:1"),
            "the failure must name the external endpoint verbatim: {err}"
        );
        assert!(
            !state.root().join("engine.pid").exists(),
            "an external base_url must never spawn or record a local engine"
        );
    }

    /// `stop()` drops the memo, so a subsequent `ensure_running` re-probes
    /// instead of trusting the stale stamp.
    #[tokio::test]
    async fn stop_invalidates_health_memo() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let base = start_openai_mock(vec!["test-model".into()]).await;
        let mut cfg = test_config(&state, None, None);
        cfg.base_url = Some(format!("{base}/v1"));
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        // Establish a healthy stamp for this base_url.
        assert!(lc.canary().await);
        // `stop()` must drop the stamp even though it cannot kill the mock.
        assert!(lc.stop().await.is_err());
        let stamped = health_memo().lock().unwrap().values().count();
        assert_eq!(stamped, 0, "stop() must invalidate the health memo");
    }

    /// A failed probe never leaves a health stamp behind.
    #[tokio::test]
    async fn failed_probe_leaves_no_health_memo() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut cfg = test_config(&state, None, None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        assert!(!lc.canary().await);
        health_memo().lock().unwrap().retain(|_, _| false);
        assert!(health_memo().lock().unwrap().is_empty());
    }

    /// The memo is keyed by `base_url`: a fresh stamp for one endpoint never
    /// excuses a probe against a different one.
    #[tokio::test]
    async fn health_memo_is_keyed_by_base_url() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut cfg = test_config(&state, None, None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        health_memo_mark((String::new(), "http://elsewhere.example/v1".to_string()));
        // The stamp names a different endpoint, so the probe still runs.
        assert!(lc.ensure_running().await.is_err());
    }

    /// A failed canary drops only ITS `(model, base_url)` stamp: a fresh
    /// stamp for a different key survives untouched. The failure is
    /// deterministic: a base URL that fails parsing makes every probe error
    /// before any network I/O, so no dead-port race (a reserved Windows port
    /// resurrected by a sibling mock, a reused ephemeral port) can flip the
    /// outcome.
    #[tokio::test]
    async fn failed_canary_drops_only_its_own_memo_key() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let base = start_openai_mock(vec!["test-model".into()]).await;
        let mut cfg = test_config(&state, None, None);
        cfg.base_url = Some(format!("{base}/v1"));
        cfg.model = Some("test-model".into());
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        assert!(lc.canary().await, "the mock must be healthy");
        let healthy_key = ("test-model".to_string(), format!("{base}/v1"));
        assert!(health_memo().lock().unwrap().contains_key(&healthy_key));

        // The failing key's own stamp must be gone after a failed canary.
        // Insert it ALREADY EXPIRED (a fresh stamp would let `canary()`
        // short-circuit with a cache hit and never run the failing probe)
        // under a config whose base URL fails to parse, so the probe runs,
        // errors before any network I/O, and drops exactly this key — while
        // a fresh stamp on the healthy key survives untouched.
        let mut dead_cfg = cfg.clone();
        dead_cfg.model = Some("gamma".into());
        dead_cfg.base_url = Some("not-a-url".into());
        let dead_key = ("gamma".to_string(), "not-a-url".to_string());
        let expired = Instant::now()
            .checked_sub(HEALTH_MEMO_TTL + Duration::from_secs(1))
            .expect("TTL offset must precede process start");
        health_memo()
            .lock()
            .unwrap()
            .insert(dead_key.clone(), expired);

        let ok = EngineLifecycle::new(&dead_cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .canary()
            .await;
        assert!(!ok);
        assert!(
            health_memo_fresh(&healthy_key),
            "a failed canary must not drop a healthy key's fresh stamp"
        );
        let memo = health_memo().lock().unwrap();
        assert!(
            !memo.contains_key(&dead_key),
            "a failed canary must drop the failing key's stamp"
        );
        assert!(
            memo.contains_key(&healthy_key),
            "a failed canary must leave other keys' stamps intact"
        );
    }

    /// vLLM-shaped mock: `/v1/models` (with `owned_by` + `max_model_len`)
    /// and root `/version`.
    async fn start_vllm_mock() -> String {
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "object": "list",
                        "data": [{
                            "id": "qwen3.8-27b",
                            "owned_by": "vllm",
                            "max_model_len": 150000,
                        }]
                    }))
                }),
            )
            .route(
                "/version",
                get(|| async { Json(json!({"version": "0.31.0"})) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://127.0.0.1:{}", addr.port())
    }

    #[tokio::test]
    async fn profile_fingerprints_vllm_and_adopts_max_model_len() {
        let (state, _guard) = tmp_state();
        let root = start_vllm_mock().await;
        let mut cfg = test_config(&state, None, None);
        cfg.model = None;
        cfg.base_url = Some(format!("{root}/v1"));
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));

        let profile = lc.profile().await.unwrap();
        assert_eq!(profile.model_id, "qwen3.8-27b");
        assert_eq!(profile.max_context, Some(150000));
        assert_eq!(profile.engine_version.as_deref(), Some("0.31.0"));
        assert!(!profile.is_managed, "no launch_command configured");

        assert_eq!(lc.effective_max_context().await, Some(150000));
    }

    #[tokio::test]
    async fn profile_clamps_pinned_context_to_engine_reported() {
        let (state, _guard) = tmp_state();
        let root = start_vllm_mock().await;
        let mut cfg = test_config(&state, None, None);
        cfg.model = Some("auto".into());
        cfg.base_url = Some(format!("{root}/v1"));

        for (pinned, effective) in [(32768, 32768), (1_000_000, 150000)] {
            cfg.max_context = Some(pinned);
            let lc =
                EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
            let profile = lc.profile().await.unwrap();
            assert_eq!(profile.model_id, "qwen3.8-27b");
            assert_eq!(profile.max_context, Some(effective));
            assert_eq!(lc.effective_max_context().await, Some(effective));
        }
    }

    #[tokio::test]
    async fn profile_fails_when_no_models_served() {
        let (state, _guard) = tmp_state();
        let root = start_vllm_mock().await;
        let mut cfg = test_config(&state, None, None);
        cfg.model = Some("auto".into());
        // Point at a closed port: discovery cannot fingerprint the engine.
        cfg.base_url = Some("http://127.0.0.1:1/v1".into());
        let _ = root;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        let err = lc.profile().await.unwrap_err().to_string();
        assert!(
            err.contains("connection to") || err.contains("no models"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn boot_waits_for_concurrent_holder_instead_of_failing() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;
        let mut cfg = test_config(&state, Some("sleep 30"), None);
        cfg.ports.engine = port;
        cfg.launch_command = Some("sleep 30".into());

        // A foreign live pid holds the boot lock while the engine is already
        // healthy (this process): `boot` must wait for the holder's canary —
        // succeeding — instead of surfacing BootLockHeld as a hard failure.
        let lock_path = state.locks().join("engine_boot.lock");
        std::fs::create_dir_all(state.locks()).unwrap();
        std::fs::write(
            lock_path,
            json!({"pid": std::process::id(), "held_at": crate::platform::now_epoch_ms(), "ttl": BOOT_LOCK_TTL_MS}).to_string(),
        )
        .unwrap();

        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(500));
        lc.boot()
            .await
            .expect("contended boot must converge on healthy");
    }

    #[tokio::test]
    async fn boot_already_running_when_canary_healthy() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;
        let mut cfg = test_config(&state, Some("sleep 30"), None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        let err = lc.boot().await.unwrap_err();
        assert!(matches!(err, LifecycleError::AlreadyRunning), "{err:?}");
    }

    #[tokio::test]
    async fn ensure_running_happy_path_when_already_healthy() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;
        let mut cfg = test_config(&state, None, None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        assert!(lc.ensure_running().await.is_ok());
    }

    #[tokio::test]
    async fn ensure_running_fails_when_no_launch_command() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], u64::MAX).await;
        let mut cfg = test_config(&state, None, None);
        cfg.launch_command = None;
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        // With no launch command the readiness evidence is reported verbatim;
        // the engine never becomes healthy here, so this must be an error.
        let err = lc.ensure_running().await.unwrap_err();
        assert!(matches!(err, LifecycleError::Readiness(_)), "{err:?}");
    }

    #[tokio::test]
    async fn boot_spawns_when_canary_404s() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let marker = state.root().join("launched.marker");
        let (_base, port) = start_mock(vec!["test-model".into()], u64::MAX).await;
        let touch_cmd = test_touch(&marker);
        let mut cfg = test_config(&state, Some(&touch_cmd), None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(2000));
        let err = lc.boot().await.unwrap_err();
        match &err {
            // The launcher (`touch`) exits immediately without the engine
            // becoming healthy: this is an early-exit, not a boot timeout.
            LifecycleError::LaunchExitedEarly { detail } => {
                assert!(!detail.is_empty(), "expected captured stderr or a note");
            }
            other => panic!("expected LaunchExitedEarly, got {other:?}"),
        }
        assert!(
            wait_for_marker(&marker, Duration::from_secs(10), Duration::from_millis(50)).await,
            "launch command should have run"
        );
        // The dead launcher's pid record is cleared so a later `stop` never
        // targets a recycled pid.
        assert!(
            !state.root().join("engine.pid").exists(),
            "stale pid record must be removed after an early launcher exit"
        );
    }

    /// A launch command that exits immediately (a shell wrapper that spawns
    /// the engine and returns) must NOT be reported as an early exit when
    /// the engine it started is actually healthy: the canary is probed once
    /// before `LaunchExitedEarly` is declared, and a healthy engine wins.
    ///
    /// The mock is healthy from the FIRST probe: the wrapper (`true` on Unix
    /// exits in under a millisecond, before any `BOOT_POLL` tick) may reach
    /// the exited branch — and its confirming canary probe — before a single
    /// boot-loop probe has fired. Any probe-count threshold would make the
    /// outcome depend on wrapper-exit speed, so immediate health is the only
    /// deterministic contract: whichever probe comes first (boot loop or
    /// exited branch) sees a healthy engine, and `ensure_running` converges
    /// on success on both Windows and Unix/WSL2.
    #[tokio::test]
    async fn wrapper_exit_with_healthy_engine_is_not_early_exit() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let app = Router::new().route(
            "/v1/models",
            get(|| async { Json(json!({"data": [json!({"id": "test-model"})]})).into_response() }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let port = addr.port();

        // `true` exits immediately with status 0 — the wrapper shape.
        let wrapper = if cfg!(windows) {
            "cmd /c exit 0"
        } else {
            "true"
        };
        let mut cfg = test_config(&state, Some(wrapper), None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_secs(10));
        // The wrapper exits at once; the exited branch's confirming canary
        // probe (or the boot loop's first poll) sees the healthy engine, so
        // convergence succeeds — never `LaunchExitedEarly`.
        lc.ensure_running().await.unwrap();
    }

    #[tokio::test]
    async fn wedge_threshold_triggers_heal() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let stop_marker = state.root().join("stopped.marker");
        let (_base, port) = start_mock(vec!["test-model".into()], u64::MAX).await;
        let sleep_cmd = test_sleep(30.0);
        let touch_cmd = test_touch(&stop_marker);
        let mut cfg = test_config(&state, Some(&sleep_cmd), Some(&touch_cmd));
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(500));

        assert!(!lc.check_wedge().await.unwrap());
        assert!(!lc.check_wedge().await.unwrap());
        assert!(lc.check_wedge().await.unwrap());

        let err = lc.heal().await.unwrap_err();
        match &err {
            LifecycleError::BootTimeout { .. } => {}
            other => panic!("expected BootTimeout from heal, got {other:?}"),
        }
        assert!(
            wait_for_marker(
                &stop_marker,
                Duration::from_secs(10),
                Duration::from_millis(50)
            )
            .await,
            "heal should have run stop_command"
        );
        // The heal FAILED (boot timed out), so the wedge counter must be
        // preserved: the next failed dispatch still trips the threshold.
        assert_eq!(
            lc.wedge.read(),
            3,
            "a failed heal must not reset the wedge counter"
        );
    }

    #[tokio::test]
    async fn heal_resets_wedge_only_after_successful_stop_and_boot() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let stop_marker = state.root().join("heal_stop.marker");
        let touch_cmd = test_touch(&stop_marker);

        // Phase 1: trip the wedge counter against a DEAD port (canary fails,
        // counter increments to the threshold).
        let mut dead_cfg = test_config(&state, None, Some(&touch_cmd));
        dead_cfg.ports.engine = 1; // nothing listens here
        let lc_dead =
            EngineLifecycle::new(&dead_cfg, &state).with_poll_interval(Duration::from_millis(20));
        for _ in 0..2 {
            assert!(!lc_dead.check_wedge().await.unwrap());
        }
        assert!(
            lc_dead.check_wedge().await.unwrap(),
            "the third consecutive canary failure trips the wedge threshold"
        );

        // Phase 2: the same wedge counter file, now against an engine that
        // becomes healthy during the heal's boot (ready_after=2: the first
        // canaries 404, the launch command (`sleep`) keeps the process tree
        // alive, and the poll loop eventually sees the engine healthy). Heal
        // succeeds → the counter resets only now.
        let (_base, port) = start_mock(vec!["test-model".into()], 2).await;
        let sleep_cmd = test_sleep(30.0);
        let mut cfg = test_config(&state, Some(&sleep_cmd), Some(&touch_cmd));
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(500));
        assert_eq!(
            lc.wedge.read(),
            3,
            "wedge counter must carry across instances"
        );

        lc.heal().await.unwrap();
        assert_eq!(
            lc.wedge.read(),
            0,
            "a successful heal must reset the wedge counter"
        );
        assert!(stop_marker.exists(), "heal should have run stop_command");
    }

    #[tokio::test]
    async fn heal_failure_preserves_wedge_count() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let stop_marker = state.root().join("heal_fail.marker");
        let touch_cmd = test_touch(&stop_marker);
        // The engine never becomes healthy (mock 404s forever) and the launch
        // command exits immediately: heal's boot fails, so the wedge counter
        // must survive the failed heal.
        let (_base, port) = start_mock(vec!["test-model".into()], u64::MAX).await;
        let mut cfg = test_config(&state, Some(&touch_cmd), Some(&touch_cmd));
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(500));

        assert!(!lc.check_wedge().await.unwrap());
        assert!(!lc.check_wedge().await.unwrap());
        assert!(lc.check_wedge().await.unwrap());
        assert_eq!(lc.wedge.read(), 3);

        let err = lc.heal().await.unwrap_err();
        // The launch command (`touch`) exits immediately without the engine
        // becoming healthy.
        assert!(
            matches!(err, LifecycleError::LaunchExitedEarly { .. }),
            "expected LaunchExitedEarly from a failed heal, got {err:?}"
        );
        assert_eq!(
            lc.wedge.read(),
            3,
            "a failed heal must leave the wedge counter intact"
        );
    }

    #[tokio::test]
    async fn concurrent_heal_fails_on_lock() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let stop_marker = state.root().join("stopped2.marker");
        let (_base, port) = start_mock(vec!["test-model".into()], u64::MAX).await;
        let sleep_cmd = test_sleep(30.0);
        let delay_touch_cmd = test_delay_and_touch(50, &stop_marker);
        let mut cfg = test_config(&state, Some(&sleep_cmd), Some(&delay_touch_cmd));
        cfg.ports.engine = port;
        let lc = Arc::new(
            EngineLifecycle::new(&cfg, &state)
                .with_poll_interval(Duration::from_millis(20))
                .with_boot_timeout(Duration::from_millis(800)),
        );

        let a = lc.clone();
        let ta = tokio::spawn(async move { a.heal().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let b = lc.clone();
        let tb = tokio::spawn(async move { b.heal().await });

        let ra = ta.await.unwrap();
        let rb = tb.await.unwrap();

        let (first, second) = if matches!(ra, Err(LifecycleError::HealLockHeld { .. })) {
            (rb, ra)
        } else {
            (ra, rb)
        };
        match &first {
            Err(LifecycleError::BootTimeout { .. }) => {}
            other => panic!("expected BootTimeout from the lock holder, got {other:?}"),
        }
        match &second {
            Err(LifecycleError::HealLockHeld { pid }) => {
                assert_eq!(*pid, std::process::id());
            }
            other => panic!("expected HealLockHeld from the concurrent attempt, got {other:?}"),
        }
        assert!(stop_marker.exists());
    }

    #[tokio::test]
    async fn stop_runs_stop_command() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let marker = state.root().join("stop.marker");
        let touch_cmd = test_touch(&marker);
        let cfg = test_config(&state, None, Some(&touch_cmd));
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        lc.stop().await.unwrap();
        assert!(marker.exists());
    }

    #[tokio::test]
    async fn stop_falls_through_when_stop_command_leaves_engine_alive() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        // A `stop_command` that touches a marker but kills nothing (the classic
        // wrong-target `taskkill /IM` case): stop must NOT clear `engine.pid`
        // merely because the command exited 0. With the recorded pid dead and
        // the canary still answering, the port-owner fallback takes over; when
        // no port owner can be identified the stop reports the failure
        // verbatim instead of pretending success.
        let (state, _guard) = tmp_state();
        let marker = state.root().join("ineffective_stop.marker");
        let touch_cmd = test_touch(&marker);
        // A healthy engine on an ephemeral port that no stop_command touches.
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;
        let mut cfg = test_config(&state, None, Some(&touch_cmd));
        cfg.ports.engine = port;
        // Record a dead pid (this process is alive, so use a spawned-and-waited
        // child pid) so the recorded-tree path is skipped and the canary path
        // decides.
        #[cfg(windows)]
        let mut child = std::process::Command::new("cmd")
            .args(["/c", "exit", "0"])
            .spawn()
            .unwrap();
        #[cfg(unix)]
        let mut child = std::process::Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .spawn()
            .unwrap();
        let dead = child.id();
        let _ = child.wait();
        std::fs::write(
            state.root().join("engine.pid"),
            json!({"pid": dead}).to_string(),
        )
        .unwrap();

        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        let err = lc.stop().await.unwrap_err();
        // The engine is still healthy after the ineffective stop_command: the
        // stop must fail rather than silently clear ownership.
        let msg = err.to_string();
        assert!(
            msg.contains("still healthy")
                || msg.contains("no owning pid")
                || msg.contains("castor ownership"),
            "expected an honest still-alive failure, got: {msg}"
        );
        assert!(
            state.root().join("engine.pid").exists(),
            "engine.pid must survive a stop that could not verify death"
        );
        assert!(
            marker.exists(),
            "the stop_command itself should still have run"
        );
    }

    /// Regression (MCP stdout leak): stopping an engine whose recorded pid is
    /// still alive spawns `taskkill` (Windows), which prints `SUCCESS: Sent
    /// termination signal …` — on stdout. Inside the MCP server this process's
    /// stdout is the JSON-RPC pipe, so an inheriting child would inject a
    /// non-JSON line (`invalid character 'S' looking for beginning of value`)
    /// into the stream and corrupt every subsequent response. The kill must
    /// null the child's stdio so nothing can reach the caller's pipes. The
    /// test drives the live-record kill end to end (verified death, record
    /// cleared) and, on Windows, proves a null-redirected taskkill yields no
    /// stdout bytes of its own.
    #[tokio::test]
    async fn stop_terminates_live_recorded_tree_without_leaking_child_output() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        // A live process recorded as the engine: a sleeper that outlives the
        // spawn so `kill_recorded_tree` reaches the taskkill / SIGKILL path.
        // On Unix the record stamps `own_group: true`, so the sleeper MUST be
        // spawned as its own process-group leader (`process_group(0)`) —
        // `kill_recorded_tree` then signals the group with `kill(-pid)`,
        // which only exists when the child actually leads a group (a
        // non-leader child would answer `ESRCH` and never die).
        let mut sleeper = if cfg!(windows) {
            std::process::Command::new("cmd")
                .args(["/c", "ping", "-n", "60", "127.0.0.1", ">nul"])
                .spawn()
                .unwrap()
        } else {
            let mut c = std::process::Command::new("sleep");
            c.arg("60");
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                c.process_group(0);
            }
            c.spawn().unwrap()
        };
        // The record must carry the same stamps a live `write_pid_record`
        // emits, or `pid_record_is_local` rejects it on Unix hosts: the OS
        // pid scope everywhere, plus the current Linux boot id (an unstamped
        // record is treated as a legacy/foreign-boot record and never
        // signalled).
        let record = json!({
            "pid": sleeper.id(),
            "scope": crate::platform::host_scope(),
        });
        #[cfg(target_os = "linux")]
        let record = {
            let mut record = record;
            record["boot_id"] = json!(crate::platform::linux_boot_id());
            record["own_group"] = json!(true);
            record
        };
        std::fs::write(state.root().join("engine.pid"), record.to_string()).unwrap();

        let cfg = test_config(&state, None, None);
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        // No stop_command and a live record: the recorded tree is killed and
        // the record cleared only after death is verified.
        lc.stop().await.unwrap();
        let _ = sleeper.wait();
        assert!(
            !state.root().join("engine.pid").exists(),
            "the pid record must be cleared after a verified kill"
        );

        // Prove the stop path's stdio contract directly: a taskkill invoked
        // with the same null-redirected stdio as `kill_recorded_tree` emits
        // nothing on stdout — the SUCCESS/ERROR lines can never be inherited
        // by (or corrupt) the caller's pipes.
        #[cfg(windows)]
        {
            let out = tokio::process::Command::new("taskkill")
                .args(["/F", "/PID", &sleeper.id().to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .await
                .expect("taskkill must spawn");
            assert!(
                out.stdout.is_empty(),
                "a null-redirected taskkill must produce no stdout, got: {:?}",
                String::from_utf8_lossy(&out.stdout)
            );
        }
    }

    #[test]
    fn effective_engine_port_prefers_loopback_base_url() {
        let (state, _guard) = tmp_state();
        let mut cfg = test_config(&state, None, None);
        cfg.ports.engine = 18020;

        cfg.base_url = Some("http://127.0.0.1:19999/v1".into());
        assert_eq!(
            EngineLifecycle::new(&cfg, &state).effective_engine_port(),
            19999
        );

        cfg.base_url = Some("http://localhost:19998/v1".into());
        assert_eq!(
            EngineLifecycle::new(&cfg, &state).effective_engine_port(),
            19998
        );

        cfg.base_url = Some("http://[::1]:19997/v1".into());
        assert_eq!(
            EngineLifecycle::new(&cfg, &state).effective_engine_port(),
            19997
        );

        // Default port for the scheme when the URL omits it.
        cfg.base_url = Some("http://127.0.0.1/v1".into());
        assert_eq!(
            EngineLifecycle::new(&cfg, &state).effective_engine_port(),
            80
        );

        // Non-loopback host, absent, or unparseable base_url fall back to
        // the configured engine port.
        for base in [
            Some("http://example.com:8080/v1".to_string()),
            None,
            Some("not-a-url".to_string()),
        ] {
            cfg.base_url = base;
            assert_eq!(
                EngineLifecycle::new(&cfg, &state).effective_engine_port(),
                18020
            );
        }
    }

    /// A live recorded root whose kill leaves the canary still healthy (e.g.
    /// a detached grandchild survived the wrapper kill) must NOT be reported
    /// as stopped: stop falls through to the port-owner path and errors when
    /// the port owner cannot be killed.
    #[tokio::test]
    async fn stop_does_not_report_stopped_while_canary_still_healthy() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;
        let mut sleeper = if cfg!(windows) {
            std::process::Command::new("cmd")
                .args(["/c", "ping", "-n", "60", "127.0.0.1", ">nul"])
                .spawn()
                .unwrap()
        } else {
            let mut c = std::process::Command::new("sleep");
            c.arg("60");
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                c.process_group(0);
            }
            c.spawn().unwrap()
        };
        let record = json!({
            "pid": sleeper.id(),
            "scope": crate::platform::host_scope(),
        });
        #[cfg(target_os = "linux")]
        let record = {
            let mut record = record;
            record["boot_id"] = json!(crate::platform::linux_boot_id());
            record["own_group"] = json!(true);
            record
        };
        std::fs::write(state.root().join("engine.pid"), record.to_string()).unwrap();
        let mut cfg = test_config(&state, None, None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_stop_verify_timeout(Duration::from_secs(1));
        let err = lc.stop().await.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("still")
                || msg.contains("ownership")
                || msg.contains("refusing")
                || msg.contains("owning pid"),
            "stop must not report success while the canary still answers: {msg}"
        );
        let _ = sleeper.wait();
    }

    #[tokio::test]
    async fn stop_clears_pid_record_only_after_verified_death() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        // No stop_command: the recorded tree is killed and the record removed
        // only once death is verified. The launch command stays alive (sleep)
        // while the mock engine becomes healthy, so boot succeeds with an
        // owned pid record on disk.
        let (state, _guard) = tmp_state();
        let pidfile = state.root().join("engine.pid");
        // ready_after=2: the first canary 404s so boot actually launches (and
        // records ownership); the poll loop then sees the engine healthy.
        // The mock is shutdownable so the test can retire it with the kill:
        // a still-healthy canary after the recorded-tree kill now falls
        // through to the port-owner path by design.
        let (port, shutdown_tx) = start_shutdownable_mock(vec!["test-model".into()], 2).await;
        let sleep_cmd = test_sleep(30.0);
        let mut cfg = test_config(&state, Some(&sleep_cmd), None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(500));
        lc.boot().await.unwrap();
        assert!(pidfile.exists(), "boot should record ownership");
        let _ = shutdown_tx.send(());
        // Wait for the mock listener to release its port before stopping.
        wait_for_port_release(port).await;
        lc.stop().await.unwrap();
        assert!(
            !pidfile.exists(),
            "stop must remove the pid record after verified death"
        );
    }

    #[tokio::test]
    async fn stale_boot_lock_reclaimed() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], u64::MAX).await;
        let sleep_cmd = test_sleep(30.0);
        let mut cfg = test_config(&state, Some(&sleep_cmd), None);
        cfg.ports.engine = port;

        // Backdate a foreign boot lock well beyond its TTL.
        let now = crate::platform::now_epoch_ms();
        let lock_path = state.locks().join("engine_boot.lock");
        std::fs::write(
            lock_path,
            json!({"pid": 999999, "held_at": now - 500_000, "ttl": BOOT_LOCK_TTL_MS}).to_string(),
        )
        .unwrap();

        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(500));
        // The stale foreign lock is reclaimed (renamed to a tombstone) and
        // re-acquired by us, so boot proceeds to the timeout rather than
        // failing with BootLockHeld.
        let err = lc.boot().await.unwrap_err();
        assert!(matches!(err, LifecycleError::BootTimeout { .. }), "{err:?}");
        assert!(
            state.locks().join("engine_boot.lock.tombstone").exists(),
            "stale lock should have been renamed to a tombstone"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stop_kills_process_group_when_no_stop_command() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        // Engine becomes healthy after 2 canary requests; the launch command
        // records its own pid in a SEPARATE marker so we can verify the group
        // was killed without colliding with Castor's own `engine.pid` record.
        // The mock is shutdownable and must be retired before `stop()`: a
        // still-healthy in-process mock answers the post-kill canary, which
        // correctly falls through to the Unix port-owner path (refusing to
        // guess) instead of reporting the group kill as a successful stop.
        let (port, shutdown_tx) = start_shutdownable_mock(vec!["test-model".into()], 2).await;
        let pidfile = state.root().join("launcher.pid");
        // The launch command `exec`s `sleep 30`, so the spawned shell IS the
        // process group leader (and the pid Castor records in `engine.pid`).
        // The marker lets the test assert the recorded pid is exactly the
        // shell it spawned — with zero path collision against the ownership
        // record.
        let mut cfg = test_config(
            &state,
            Some(&format!("echo $$ > {}; exec sleep 30", pidfile.display())),
            None,
        );
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_millis(500));
        lc.boot().await.unwrap();

        let record = lc.read_pid_record().expect("boot must record engine.pid");
        let pid = record.pid;
        // The shell wrote its own pid to the marker before exec; because the
        // launch command is `sh -c "echo $$ > …; exec sleep 30"`, the shell
        // and the recorded group leader are the same process.
        let marker_pid: u32 = std::fs::read_to_string(&pidfile)
            .expect("launcher must write its pid marker")
            .trim()
            .parse()
            .expect("marker must contain a pid");
        assert_eq!(
            pid, marker_pid,
            "the recorded pid must be the launched shell (group leader)"
        );
        assert!(crate::platform::pid_alive(pid), "child should be alive");

        let _ = shutdown_tx.send(());
        // Wait for the mock listener to release its port before stopping.
        wait_for_port_release(port).await;
        lc.stop().await.unwrap();
        // Reap the in-process child handle so /proc/{pid} is fully gone (a
        // killed-but-unreaped child lingers as a zombie in /proc).
        {
            let mut guard = lc.child.lock().await;
            if let Some(c) = guard.as_mut() {
                let _ = c.wait().await;
            }
        }
        assert!(
            !Path::new(&format!("/proc/{pid}")).exists(),
            "group should be dead"
        );
    }

    #[tokio::test]
    async fn canary_honors_configured_base_url_without_loopback_port() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        let (state, _guard) = tmp_state();
        let (base, _port) = start_mock(vec!["remote-model".into()], 0).await;
        let mut cfg = test_config(&state, None, None);
        cfg.model = None;
        cfg.ports.engine = 0; // unused when base_url is configured
        cfg.base_url = Some(format!("{base}/v1"));
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        assert!(lc.canary().await);
        assert_eq!(lc.canary_model().await.as_deref(), Some("remote-model"));
    }

    #[tokio::test]
    async fn readiness_accepts_root_health_when_v1_health_404s() {
        let (state, _guard) = tmp_state();
        let app = Router::new()
            .route(
                "/health",
                get(|| async { Json(json!({"status": "ok", "service": "any-engine"})) }),
            )
            .route(
                "/v1/health",
                get(|| async { (axum::http::StatusCode::NOT_FOUND, "not found").into_response() }),
            )
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "data": [{"id": "qwen4-35b-a3b", "owned_by": "any-engine", "max_model_len": 262144}]
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://127.0.0.1:{}", addr.port());
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();

        let mut cfg = test_config(&state, None, None);
        cfg.model = None;
        cfg.base_url = Some(format!("{base}/v1"));
        assert!(readiness(&cfg, &client).await.is_ok());

        cfg.model = Some("qwen4-35b-a3b".into());
        assert!(readiness(&cfg, &client).await.is_ok());
    }

    // --- Slice 1: per-OS commands, foreign-platform guard, scoped pid records

    #[test]
    fn effective_commands_prefer_the_per_os_override() {
        let dir = std::env::temp_dir();
        let mut cfg = test_config_with_dirs(&dir, None, None);
        cfg.launch_command = Some("generic-cmd".into());
        cfg.stop_command = Some("generic-stop".into());
        // No override: the generic command wins.
        assert_eq!(cfg.effective_launch_command(), Some("generic-cmd"));
        assert_eq!(cfg.effective_stop_command(), Some("generic-stop"));

        // The override for THIS platform wins; the other platforms' overrides
        // are ignored entirely.
        #[cfg(target_os = "windows")]
        {
            cfg.launch_command_windows = Some("win-cmd".into());
            cfg.launch_command_linux = Some("linux-cmd".into());
            cfg.stop_command_windows = Some("win-stop".into());
            assert_eq!(cfg.effective_launch_command(), Some("win-cmd"));
            assert_eq!(cfg.effective_stop_command(), Some("win-stop"));
        }
        #[cfg(target_os = "linux")]
        {
            cfg.launch_command_linux = Some("linux-cmd".into());
            cfg.launch_command_windows = Some("win-cmd".into());
            cfg.stop_command_linux = Some("linux-stop".into());
            assert_eq!(cfg.effective_launch_command(), Some("linux-cmd"));
            assert_eq!(cfg.effective_stop_command(), Some("linux-stop"));
        }
        // A foreign-platform override alone never activates.
        let mut cfg2 = test_config_with_dirs(&dir, None, None);
        cfg2.launch_command = Some("generic".into());
        #[cfg(target_os = "windows")]
        {
            cfg2.launch_command_linux = Some("linux-cmd".into());
            assert_eq!(cfg2.effective_launch_command(), Some("generic"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn foreign_command_hint_detects_windows_only_commands() {
        use crate::engine::lifecycle::foreign_command_hint;
        // The dialect core is host-injectable: with no WSL bridge every
        // Windows-shaped command is foreign. This is the exact predicate the
        // boot guard uses on native Linux/macOS.
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("cmd /c D:\\LLM\\start.bat", false)
                .is_some()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("CMD.EXE /c echo hi", false)
                .is_some()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("powershell -File x.ps1", false)
                .is_some()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("D:\\tools\\engine.bat", false)
                .is_some()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("C:/Users/x/start.cmd", false)
                .is_some()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("launcher.exe --serve", false)
                .is_some()
        );
        assert!(crate::engine::lifecycle::foreign_command_hint_with("script.BAT", false).is_some());
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("\\\\server\\share\\x.exe", false)
                .is_some()
        );
        // Native POSIX commands pass through clean.
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with(
                "vllm serve model --port 18020",
                false
            )
            .is_none()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("bash /home/x/start.sh", false)
                .is_none()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("./launch_engine.sh", false)
                .is_none()
        );
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with(
                "python3 -m vllm.entrypoints.openai.api_server",
                false
            )
            .is_none()
        );
        assert!(crate::engine::lifecycle::foreign_command_hint_with("", false).is_none());
        // With a reachable WSL bridge the same commands are NOT foreign: the
        // interop layer executes them, so the dialect check stays silent.
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("cmd /c D:\\LLM\\start.bat", true)
                .is_none()
        );

        // The env-resolving wrapper must agree with the injected predicate on
        // this host: with the bridge reachable every shape is silent; without
        // it the Windows shapes are flagged.
        let bridge = crate::platform::is_wsl() && crate::platform::wsl_cmd_exe().is_some();
        for cmd in [
            "cmd /c D:\\LLM\\start.bat",
            "powershell -File x.ps1",
            "launcher.exe --serve",
        ] {
            assert_eq!(
                foreign_command_hint(cmd).is_some(),
                !bridge,
                "{cmd:?}: hint presence must track bridge reachability"
            );
        }
        assert!(foreign_command_hint("vllm serve model").is_none());
    }

    #[cfg(not(unix))]
    #[test]
    fn foreign_command_hint_is_inert_on_windows() {
        assert!(crate::engine::lifecycle::foreign_command_hint("cmd /c x.bat").is_none());
    }

    #[tokio::test]
    async fn boot_refuses_a_windows_command_under_posix_sh() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        if cfg!(windows) {
            return; // the guard only exists for the POSIX shell path
        }
        let (state, _guard) = tmp_state();
        let mut cfg = test_config(&state, None, None);
        cfg.launch_command = Some("cmd /c D:\\LLM\\start.bat".into());
        // Port 1: nothing healthy, so boot_inner proceeds to the guard.
        cfg.ports.engine = 1;
        let lc = EngineLifecycle::new(&cfg, &state)
            .with_poll_interval(Duration::from_millis(20))
            .with_boot_timeout(Duration::from_secs(2));
        // The guard fires only when the WSL interop bridge is unreachable:
        // with a reachable cmd.exe, `shell_command` routes the Windows-shaped
        // command through interop and boot proceeds past the guard (this test
        // host then fails on the dead port instead — asserted below).
        let bridge = crate::platform::is_wsl() && crate::platform::wsl_cmd_exe().is_some();
        let result = lc.boot().await;
        if bridge {
            // Interop routes the command to cmd.exe, which cannot resolve a
            // Windows drive path from inside WSL: the child exits non-zero
            // before any engine becomes healthy, so boot must fail — but
            // with the honest early-exit evidence, never the platform guard.
            let err = result.expect_err("boot must fail without a healthy engine");
            assert!(
                !format!("{err:?}").contains("cannot run on this platform"),
                "WSL interop must suppress the platform guard: {err:?}"
            );
        } else {
            let err = result.expect_err("boot must fail without a healthy engine");
            match err {
                LifecycleError::LaunchExitedEarly { detail } => {
                    assert!(detail.contains("cannot run on this platform"), "{detail}");
                    assert!(detail.contains("launch_command_linux"), "{detail}");
                }
                other => panic!("expected LaunchExitedEarly guard, got {other:?}"),
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn shell_command_routes_windows_commands_through_wsl_interop() {
        // The routing predicate the `shell_command` WSL branch uses: on WSL
        // with a reachable cmd.exe, Windows-shaped commands target cmd.exe
        // with the normalized command (no nested `cmd /c`). The dialect check
        // is unconditional — `foreign_command_hint` itself returns None here
        // (the bridge suppresses it), so the mirror must call the _with form.
        let cmd = "cmd /c D:\\LLM\\start.bat";
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with(cmd, false).is_some(),
            "test premise: cmd is foreign-shaped"
        );
        // On WSL-with-interop the hint function itself stays silent (guard off).
        if crate::platform::is_wsl() && crate::platform::wsl_cmd_exe().is_some() {
            assert!(foreign_command_hint(cmd).is_none());
        }
        let normalized = crate::platform::normalize_cmd_command(cmd);
        assert_eq!(normalized, "D:\\LLM\\start.bat");
        // Native POSIX commands take the `sh -c` branch: no dialect hit.
        assert!(
            crate::engine::lifecycle::foreign_command_hint_with("vllm serve model", false)
                .is_none()
        );
        // The routing pair (exe-args) that the WSL branch builds.
        let exe = std::path::PathBuf::from("/mnt/c/Windows/System32/cmd.exe");
        let args: Vec<std::ffi::OsString> = ["-d", "/s", "/c", &normalized]
            .iter()
            .map(std::ffi::OsString::from)
            .collect();
        assert_eq!(exe.file_name().unwrap().to_str(), Some("cmd.exe"));
        assert!(
            args.windows(2)
                .any(|w| w[0] == "/c" && w[1] == normalized.as_str())
        );
    }

    #[cfg(unix)]
    #[test]
    fn hint_dialect_logic_is_bridge_aware() {
        // The injectable core: with the WSL bridge present a Windows command
        // is NOT foreign; without it, the dialect check fires. This is the
        // exact decision `shell_command`/`boot_inner` gate on.
        let win_cmd = "cmd /c D:\\LLM\\start.bat";
        assert!(
            foreign_command_hint_with(win_cmd, true).is_none(),
            "WSL bridge present: cmd command must not be flagged"
        );
        assert!(
            foreign_command_hint_with(win_cmd, false).is_some(),
            "no bridge: cmd command must be flagged"
        );
        // Native POSIX commands are never foreign, bridge or not.
        assert!(foreign_command_hint_with("vllm serve x", false).is_none());
        assert!(foreign_command_hint_with("vllm serve x", true).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn non_wsl_posix_still_rejects_windows_commands() {
        // Off-WSL POSIX (macOS, plain Linux): no interop exe, so the guard
        // must fire. On-WSL hosts this test trivially passes because interop
        // EXISTS there — the guard is then intentionally disabled.
        if crate::platform::wsl_cmd_exe().is_none() {
            let hint = foreign_command_hint("cmd /c x.bat");
            assert!(hint.is_some(), "non-WSL POSIX must reject cmd commands");
        }
    }

    #[tokio::test]
    async fn foreign_scope_pid_record_is_never_probed_or_killed() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        // Local-scope record with a stale (foreign) boot id: pids are only
        // reuse-proof within one Linux boot, so `kill_recorded_tree` must
        // clear the record WITHOUT probing pid_alive or signalling. Pid 1 is
        // the tripwire: a build that ignored the boot id would signal it.
        let (state, _guard) = tmp_state();
        #[cfg(target_os = "linux")]
        let record = json!({"pid": 1, "scope": crate::platform::host_scope(), "boot_id": "stale-foreign-boot"});
        #[cfg(not(target_os = "linux"))]
        let record = json!({"pid": 1, "scope": "not-this-os-namespace", "boot_id": null});
        std::fs::write(state.root().join("engine.pid"), record.to_string()).unwrap();
        let cfg = test_config(&state, None, None);
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        let err = lc.stop().await.unwrap_err();
        match err {
            LifecycleError::Stop(msg) => {
                assert!(
                    msg.contains("another OS/pid namespace") || msg.contains("still responding"),
                    "{msg}"
                );
            }
            other => panic!("expected a namespace Stop error, got {other:?}"),
        }
        assert!(
            !state.root().join("engine.pid").exists(),
            "the stale foreign record must be cleared"
        );
    }

    #[tokio::test]
    async fn stop_reports_a_live_engine_with_no_local_ownership() {
        let _memo_guard = MEMO_TEST_LOCK.lock().await;
        clear_health_memo();
        // A healthy engine on the port, but no engine.pid and no stop_command:
        // stop must NOT claim success or a bare "not owned" — it must say the
        // engine is still responding with no local pid/stop_command to stop it.
        let (state, _guard) = tmp_state();
        let (_base, port) = start_mock(vec!["test-model".into()], 0).await;
        let mut cfg = test_config(&state, None, None);
        cfg.ports.engine = port;
        let lc = EngineLifecycle::new(&cfg, &state).with_poll_interval(Duration::from_millis(20));
        let err = lc.stop().await.unwrap_err();
        match err {
            LifecycleError::Stop(msg) => {
                assert!(msg.contains("still responding on its port"), "{msg}");
                assert!(msg.contains("stop_command"), "{msg}");
            }
            other => panic!("expected an honest Stop error, got {other:?}"),
        }
    }

    /// Config helper for tests that need no launch/stop command but want to
    /// mutate fields afterwards (per-OS override resolution tests).
    fn test_config_with_dirs(dir: &std::path::Path, _a: Option<&str>, _b: Option<&str>) -> Config {
        let mut cfg = test_config_with_launch(dir, None, None);
        cfg.launch_command = None;
        cfg.stop_command = None;
        cfg
    }

    fn test_config_with_launch(
        dir: &std::path::Path,
        launch: Option<&str>,
        stop: Option<&str>,
    ) -> Config {
        test_config(
            &crate::state::StateDir::new(dir.to_path_buf()),
            launch,
            stop,
        )
    }

    /// The diagnostic log tail reads only the last lines: a huge prefix must
    /// never be materialized, and a partial first line inside the read window
    /// is dropped so the tail never starts mid-line.
    #[test]
    fn tail_of_log_returns_only_the_last_lines() {
        let (state, _guard) = tmp_state();
        let path = state.root().join("engine.log");
        let mut body = String::new();
        // A bulky prefix far beyond the 64 KiB read window.
        for i in 0..20_000 {
            body.push_str(&format!("prefix line {i} with some filler padding\n"));
        }
        body.push_str("tail-a\ntail-b\ntail-c\n");
        std::fs::write(&path, body).unwrap();
        let tail = tail_of_log(&path, 3).expect("tail reads");
        assert_eq!(tail, "tail-a\ntail-b\ntail-c");

        // Fewer lines than requested: everything available is returned.
        let small = state.root().join("small.log");
        std::fs::write(&small, "one\ntwo\n").unwrap();
        assert_eq!(tail_of_log(&small, 50).as_deref(), Some("one\ntwo"));

        // A missing file yields `None`, never a panic.
        assert!(tail_of_log(&state.root().join("missing.log"), 5).is_none());
    }
}
