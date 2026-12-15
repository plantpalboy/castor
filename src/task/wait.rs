//! Status / long-poll HTTP server.
//!
//! Architecture and invariants:
//!
//! - **Singleton**: acquires `Locks::acquire("status")` at startup. If the
//!   lock is held by another live process, the server exits 0 with a single
//!   stderr line `"status server already running"`.
//! - **GET /task/:id/wait?timeout_s=N** — long-poll. Wakes on a terminal
//!   transition (per-task broadcast channel) or a disk-mirror poll (500 ms)
//!   for tasks owned by other instances. Terminal ⇒ ALWAYS HTTP 200 JSON
//!   (success OR failure — never masked). Timeout ⇒ 200 `{status:"executing",
//!   timed_out:true}`. Unknown id ⇒ 404.
//! - **GET /task/:id/status** — computed `elapsed_s` (queued AND executing).
//!   Malformed disk file ⇒ 400 `{error}` (never 500).
//!
//! The `mcp` subcommand spawns this as a detached child (lock → probe →
//! spawn if down → release), best-effort, never blocking the MCP server.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::json;

use crate::platform::now_epoch_ms as now_ms;
use crate::state::{AcquireResult, Locks, StateDir};
use crate::task::registry::{DiskRead, TaskRecord, TaskRegistry, TaskStatus};

/// Disk-mirror poll interval for cross-instance waiters (500 ms).
const DISK_POLL_MS: u64 = 500;

/// Hard ceiling on a long-poll wait (24 h): an absurd `timeout_s` can never
/// pin a server connection forever.
const MAX_WAIT_TIMEOUT_S: u64 = 86_400;

/// The status server, cheaply cloneable (all state behind `Arc`).
#[derive(Clone)]
pub struct StatusServer {
    inner: Arc<Inner>,
}

struct Inner {
    state: StateDir,
    registry: TaskRegistry,
    locks: Locks,
}

impl StatusServer {
    pub fn new(state: &StateDir) -> Self {
        let registry = TaskRegistry::new(state);
        let locks = Locks::from_state(state);
        Self {
            inner: Arc::new(Inner {
                state: state.clone(),
                registry,
                locks,
            }),
        }
    }

    /// Acquire the singleton lock. Returns `true` if we own it, `false` if
    /// another live process holds it (caller should exit 0).
    pub fn try_acquire_lock(&self) -> bool {
        match self.try_acquire_lock_result() {
            Ok(AcquireResult::Acquired) => true,
            Ok(AcquireResult::HeldBy { .. }) => false,
            Err(e) => {
                eprintln!("castor: status lock acquire error: {e}");
                false
            }
        }
    }

    fn try_acquire_lock_result(&self) -> std::io::Result<AcquireResult> {
        let ttl = 30_000; // 30 s TTL; liveness-checked against active holder pid.
        self.inner.locks.acquire("status", ttl)
    }

    /// Acquire the singleton lock, retrying up to `retries` times with `delay_ms`
    /// backoff to avoid TOCTOU startup races when spawned by `ensure_status_server`.
    pub async fn try_acquire_lock_with_retry(&self, retries: usize, delay_ms: u64) -> bool {
        for i in 0..=retries {
            if self.try_acquire_lock() {
                return true;
            }
            if i < retries {
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            }
        }
        false
    }

    /// Release the singleton lock (best-effort).
    pub fn release_lock(&self) {
        let _ = self.inner.locks.release("status");
    }

    /// Build the axum router.
    fn router(&self) -> Router {
        Router::new()
            .route("/task/{id}/wait", get(wait_handler))
            .route("/task/{id}/status", get(status_handler))
            .route("/tasks/cancel_all", post(cancel_all_handler))
            .with_state(self.clone())
            .merge(super::trace::trace_router(
                self.inner.registry.state_dir().clone(),
            ))
    }

    /// Listen on the given port. Blocks until the server is dropped or the
    /// process is signalled.
    pub async fn serve(self, port: u16) -> std::io::Result<()> {
        // Boot reaper: reconcile orphans left behind by a reboot/crash before
        // serving, guarded by the `task_reap` lock so only one instance does it.
        boot_reap(self.inner.registry.state_dir()).await;

        // Periodic slot/task reaper: while the status server runs, every 30 s
        // reclaim orphaned slot leases (dead owner or bound task terminal) and
        // reconcile orphaned tasks. This is what keeps slots from staying
        // locked indefinitely after a worker that died without releasing them.
        let reaper_handle = {
            let registry = self.inner.registry.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_secs(30));
                ticker.tick().await; // skip the first (immediate) tick
                loop {
                    ticker.tick().await;
                    let _ = registry.reap_orphans().await;
                    let reclaimed = registry.reap_slots().await;
                    if reclaimed > 0 {
                        eprintln!("[castor-status] reaper reclaimed {reclaimed} orphaned slot(s)");
                    }
                }
            })
        };

        // Periodic lock heartbeat: refresh `"status"` lock every 10 s (30 s TTL)
        // so other instances never reclaim it as stale while we are alive.
        let heartbeat_handle = {
            let server = self.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_secs(10));
                ticker.tick().await; // skip the first (immediate) tick
                loop {
                    ticker.tick().await;
                    match server.inner.locks.refresh("status", 30_000) {
                        Ok(true) => {}
                        Ok(false) => {
                            let _ = server.try_acquire_lock();
                        }
                        Err(e) => {
                            eprintln!("[castor-status] lock refresh error: {e}");
                        }
                    }
                }
            })
        };

        // One ordered, deduplicated candidate list shared with the bring-up
        // probes and the wait CLI, so every site considers the same ports.
        let candidate_ports = status_port_candidates(port);
        let mut bound_listener = None;
        for &p in &candidate_ports {
            // A single probe settles both questions: an occupied port must
            // serve this state dir, else it belongs to a foreign instance.
            if p != 0
                && probe_status_port(p).await
                && !probe_status_port_for_state(&self.inner.state, p).await
            {
                eprintln!(
                    "[castor-status] port {p} is serving a different state_dir, trying next candidate"
                );
                continue;
            }
            let addr = SocketAddr::from(([127, 0, 0, 1], p));
            match tokio::net::TcpListener::bind(addr).await {
                Ok(l) => {
                    bound_listener = Some(l);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
                    eprintln!("[castor-status] port {p} in use, trying next candidate");
                    continue;
                }
                Err(e) => {
                    heartbeat_handle.abort();
                    reaper_handle.abort();
                    return Err(e);
                }
            }
        }
        let listener = match bound_listener {
            Some(l) => l,
            None => {
                heartbeat_handle.abort();
                reaper_handle.abort();
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AddrInUse,
                    "all candidate status ports in use",
                ));
            }
        };
        let bound_addr = listener.local_addr()?;
        let bound_port = bound_addr.port();
        eprintln!("[castor-status] listening on {bound_addr}");

        // Record active port atomically into the scope-stamped port file:
        // a Windows server and a WSL server sharing one state dir must never
        // clobber or delete each other's record (each OS loopback is a
        // separate address space, so each keeps its own).
        record_status_port(self.inner.registry.state_dir(), bound_port);

        let res = axum::serve(listener, self.router()).await;
        heartbeat_handle.abort();
        reaper_handle.abort();
        // Remove the recorded port only if it is still this server's record:
        // a successor server may already have written its own.
        let port_file = status_port_file(self.inner.registry.state_dir());
        if std::fs::read_to_string(&port_file).ok().as_deref()
            == Some(bound_port.to_string().as_str())
        {
            let _ = std::fs::remove_file(&port_file);
        }
        res
    }

    /// Listen on an ephemeral port (for tests). Returns the bound address.
    pub async fn serve_ephemeral(self) -> std::io::Result<SocketAddr> {
        self.serve_ephemeral_bound().await.map(|(addr, _)| addr)
    }

    /// Ephemeral bind that also hands back the router, so a test can drive
    /// handlers in-process without a listener.
    pub async fn serve_ephemeral_bound(self) -> std::io::Result<(SocketAddr, Router)> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let router = self.router();
        let served = router.clone();
        tokio::spawn(async move {
            let _ = axum::serve(listener, served).await;
        });
        Ok((addr, router))
    }
}

// ---------------------------------------------------------------------------
// Query params
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct WaitQuery {
    #[serde(default = "default_timeout")]
    timeout_s: u64,
}

fn default_timeout() -> u64 {
    3600
}

impl WaitQuery {
    /// The effective wait, clamped to the 24 h ceiling so an absurd value
    /// can never pin a connection forever.
    fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_s.min(MAX_WAIT_TIMEOUT_S))
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// GET /task/:id/wait?timeout_s=N
///
/// Long-poll: waits until the task reaches a terminal state or the timeout
/// elapses. Terminal ⇒ 200 JSON (always, even on failure). Timeout ⇒ 200
/// `{status:"executing", timed_out:true}`. Unknown id ⇒ 404.
async fn wait_handler(
    State(server): State<StatusServer>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Query(q): Query<WaitQuery>,
) -> Response {
    let reg = &server.inner.registry;

    // Fast path: already terminal (memory or disk). A hard worker crash is
    // reconciled here too: a non-terminal record whose local-scope pid is
    // dead is failed immediately (one probe, one transition) so the crash
    // does not wait out the 30 s background reaper tick.
    if let Some(rec) = reg.get(&id).await {
        if rec.status.is_terminal() {
            return task_response(&rec).into_response();
        }
        if let Some(rec) = reconcile_dead_worker(reg, &id).await {
            return task_response(&rec).into_response();
        }
    } else {
        // Not in memory: check disk.
        let disk = tokio::task::spawn_blocking({
            let reg = reg.clone();
            let id = id.clone();
            move || reg.read_disk(&id)
        })
        .await;
        match disk {
            Ok(DiskRead::Ok(rec)) if rec.status.is_terminal() => {
                return task_response(&rec).into_response();
            }
            Ok(DiskRead::Ok(_)) => {
                if let Some(rec) = reconcile_dead_worker(reg, &id).await {
                    return task_response(&rec).into_response();
                }
            }
            Ok(DiskRead::NotFound) => {
                return (
                    StatusCode::NOT_FOUND,
                    json!({"error": "task not found"}).to_string(),
                )
                    .into_response();
            }
            Ok(DiskRead::Corrupt(msg)) => {
                return (
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!("malformed task file: {msg}")}).to_string(),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": format!("disk read failed: {e}")}).to_string(),
                )
                    .into_response();
            }
        }
    }

    // Not terminal yet: subscribe and wait.
    let rx = reg.subscribe_terminal(&id).await;
    let timeout = q.timeout();

    wait_for_terminal(rx, reg, &id, timeout).await;

    // Re-read after the wait: the task may have gone terminal.
    if let Some(rec) = reg.get(&id).await
        && rec.status.is_terminal()
    {
        return task_response(&rec).into_response();
    }
    // Also check disk (cross-instance), off the async worker threads.
    let reg = reg.clone();
    let id_for_disk = id.clone();
    if let Ok(DiskRead::Ok(rec)) =
        tokio::task::spawn_blocking(move || reg.read_disk(&id_for_disk)).await
        && rec.status.is_terminal()
    {
        return task_response(&rec).into_response();
    }

    // Timed out.
    (
        StatusCode::OK,
        json!({"status": "executing", "timed_out": true}).to_string(),
    )
        .into_response()
}

/// Reconcile a single non-terminal task whose recorded worker pid is dead:
/// one `pid_alive` probe + at most one `Failed` transition, no directory
/// scan. Returns the reconciled record when the task was found non-terminal
/// with a dead local-scope pid (the caller then serves it immediately
/// instead of waiting out the 30 s background reaper tick).
///
/// Foreign-namespace pids (shared Windows/WSL state dir) are never probed:
/// the pid names a process in another namespace, so liveness is unknown here
/// and the background reaper stays the authority.
async fn reconcile_dead_worker(reg: &TaskRegistry, id: &str) -> Option<TaskRecord> {
    let rec = match tokio::task::spawn_blocking({
        let reg = reg.clone();
        let id = id.to_string();
        move || reg.read_disk(&id)
    })
    .await
    {
        Ok(DiskRead::Ok(rec)) => *rec,
        _ => return None,
    };
    if rec.status.is_terminal() {
        return None;
    }
    let pid = rec.pid?;
    // An in-process worker's pid is this process: it is always alive from
    // the probe's point of view, and cancelling it goes through the abort
    // registry, never the dead-worker reconciliation.
    if pid == std::process::id() {
        return None;
    }
    if !crate::platform::pid_scope_is_local(rec.pid_scope.as_deref()) {
        return None;
    }
    if crate::platform::pid_alive(pid) {
        return None;
    }
    match reg
        .transition(id, TaskStatus::Failed, Some("orphaned worker died".into()))
        .await
    {
        Ok(rec) => Some(rec),
        // Lost the race (worker reached a terminal state first, or another
        // reconciler won): serve whatever the record now says.
        Err(_) => match reg.read_disk(id) {
            DiskRead::Ok(r) => Some(*r),
            _ => None,
        },
    }
}

/// Wait for a terminal transition on a task, polling the disk mirror for
/// cross-instance tasks. Returns when the task is terminal or the timeout
/// elapses.
async fn wait_for_terminal(
    mut rx: tokio::sync::broadcast::Receiver<u64>,
    reg: &TaskRegistry,
    id: &str,
    timeout: Duration,
) {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return;
        }
        // Wait for either a broadcast wake or the poll interval.
        let poll = Duration::from_millis(DISK_POLL_MS);
        let wait_dur = remaining.min(poll);
        tokio::select! {
            _ = rx.recv() => {
                // Woken by a terminal transition; check state.
                if let Some(rec) = reg.get(id).await
                    && rec.status.is_terminal() {
                        return;
                    }
            }
            _ = tokio::time::sleep(wait_dur) => {
                // Poll the disk mirror (cross-instance fallback), off the
                // async worker threads.
                if let Ok(DiskRead::Ok(rec)) =
                    tokio::task::spawn_blocking({
                        let reg = reg.clone();
                        let id = id.to_string();
                        move || reg.read_disk(&id)
                    })
                    .await
                    && rec.status.is_terminal()
                {
                    return;
                }
            }
        }
    }
}

/// GET /task/:id/status
///
/// Returns the task's current status with a computed `elapsed_s`.
/// Malformed disk file ⇒ 400 `{error}` (never 500). Unknown id ⇒ 404.
async fn status_handler(
    State(server): State<StatusServer>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    let reg = &server.inner.registry;

    // Memory first.
    if let Some(rec) = reg.get(&id).await {
        if rec.status.is_terminal() {
            return task_response(&rec).into_response();
        }
        if let Some(rec) = reconcile_dead_worker(reg, &id).await {
            return task_response(&rec).into_response();
        }
        return task_response(&rec).into_response();
    }

    // Disk fallback (off the async worker threads).
    let disk = tokio::task::spawn_blocking({
        let reg = reg.clone();
        let id = id.to_string();
        move || reg.read_disk(&id)
    })
    .await;
    match disk {
        Ok(DiskRead::Ok(rec)) => {
            if rec.status.is_terminal() {
                return task_response(&rec).into_response();
            }
            if let Some(rec) = reconcile_dead_worker(reg, &id).await {
                return task_response(&rec).into_response();
            }
            task_response(&rec).into_response()
        }
        Ok(DiskRead::NotFound) => (
            StatusCode::NOT_FOUND,
            json!({"error": "task not found"}).to_string(),
        )
            .into_response(),
        Ok(DiskRead::Corrupt(msg)) => (
            StatusCode::BAD_REQUEST,
            json!({"error": format!("malformed task file: {msg}")}).to_string(),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": format!("disk read failed: {e}")}).to_string(),
        )
            .into_response(),
    }
}

/// Cross-site-request guard for state-changing endpoints.
///
/// A browser drives a drive-by HTML form only with `Sec-Fetch-Site` set to a
/// non-same-origin value, and (modern browsers) an `Origin` header pointing at
/// a non-loopback site. Either signal — or a `Sec-Fetch-Site` that is present
/// and neither `same-origin` nor `none` — rejects the request with 403, while
/// local CLI/curl/UI calls (no such headers, or same-origin/none) pass with
/// zero friction.
fn cross_site_request(headers: &axum::http::HeaderMap) -> bool {
    if let Some(site) = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok())
        && !matches!(site, "same-origin" | "none")
    {
        return true;
    }
    headers
        .get(axum::http::header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|origin| {
            !origin.starts_with("http://127.0.0.1")
                && !origin.starts_with("http://localhost")
                && !origin.starts_with("http://[::1]")
        })
}

/// POST /tasks/cancel_all
///
/// Cancels every active (queued or executing) task, sharing the exact
/// cancellation semantics of the MCP `castor_task(action="cancel_all")`
/// handler: kill each task's recorded worker process tree, cancel the record
/// idempotently (a worker that already reached a different terminal state
/// first keeps that state), and reap stale slot leases before and after.
/// Returns `{"cancelled": count, "task_ids": [...]}`.
async fn cancel_all_handler(
    State(server): State<StatusServer>,
    headers: axum::http::HeaderMap,
) -> Response {
    if cross_site_request(&headers) {
        return (
            StatusCode::FORBIDDEN,
            json!({"error": "cross-site request rejected"}).to_string(),
        )
            .into_response();
    }
    let inner = &server.inner;
    let gate = crate::task::semaphore::TaskGate::new(&inner.state, 1);
    let gate2 = gate.clone();
    let _ = tokio::task::spawn_blocking(move || gate2.reap_slots()).await;
    let tasks = inner.registry.list().await;
    let mut cancelled: Vec<String> = Vec::new();
    for t in tasks {
        if !t.status.is_terminal() {
            // In-process workers are aborted through the registry; foreign
            // or legacy pids are only signalled when local-scope (a shared
            // Windows/WSL state dir can carry a pid from another namespace).
            if t.pid == Some(std::process::id()) {
                #[cfg(feature = "mcp")]
                crate::mcp::worker::abort_in_process_worker(&t.id);
            } else if let Some(pid) = t.pid
                && crate::platform::pid_scope_is_local(t.pid_scope.as_deref())
            {
                crate::platform::kill_process_tree(pid);
            }
            // Idempotent cancel: never errors on a task whose worker reached
            // a different terminal state first.
            #[cfg(feature = "mcp")]
            if let Ok(rec) = inner
                .registry
                .cancel(&t.id, Some("Cancelled by request.".into()))
                .await
            {
                crate::mcp::append_cancelled_tombstone(&inner.state, &rec.id, &rec.session_id);
            }
            #[cfg(not(feature = "mcp"))]
            let _ = inner
                .registry
                .cancel(&t.id, Some("Cancelled by request.".into()))
                .await;
            cancelled.push(t.id);
        }
    }
    // Reap any stale slots left behind by killed workers.
    let _ = tokio::task::spawn_blocking(move || gate.reap_slots()).await;
    (
        StatusCode::OK,
        json!({"cancelled": cancelled.len(), "task_ids": cancelled}).to_string(),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Response builders
// ---------------------------------------------------------------------------

/// Build the task-status response JSON (always 200, never masked): the
/// record's fields plus the computed `elapsed_s`. `output` carries the
/// worker's full final report so a >sync-window task never loses its
/// complete response. Shared by the wait long-poll (terminal records) and
/// the status endpoint.
/// Serialize the terminal/active task payload for wait & status responses.
/// `reason` and `output` appear only when set, so a completed record carries
/// its full report exactly once (`output`) and never duplicates it as
/// `reason`.
fn task_response(rec: &TaskRecord) -> (StatusCode, String) {
    let now = now_ms();
    let elapsed_s = elapsed_seconds(rec, now);
    let mut body = json!({
        "found": true,
        "id": rec.id,
        "status": rec.status,
        "session_id": rec.session_id,
        "cwd": rec.cwd,
        "elapsed_s": elapsed_s,
        "created_at": rec.created_at,
        "started_at": rec.started_at,
        "ended_at": rec.ended_at,
    });
    if let Some(reason) = &rec.reason {
        body["reason"] = json!(reason);
    }
    if let Some(output) = &rec.output {
        body["output"] = json!(output);
    }
    (StatusCode::OK, body.to_string())
}

/// Compute elapsed seconds from the task's creation (or start) to now.
///
/// - `queued`: elapsed since `created_at`.
/// - `executing`: elapsed since `started_at` (falling back to `created_at`).
/// - terminal: elapsed since `created_at` to `ended_at`.
fn elapsed_seconds(rec: &TaskRecord, now: u64) -> u64 {
    let end = rec.ended_at.unwrap_or(now);
    let start = match rec.status {
        TaskStatus::Executing => rec.started_at.unwrap_or(rec.created_at),
        _ => rec.created_at,
    };
    end.saturating_sub(start) / 1000
}

// ---------------------------------------------------------------------------
// Spawn helper (used by the `mcp` subcommand)
// ---------------------------------------------------------------------------

/// The canonical fallback status port (matches `config.ports.status`'s
/// built-in default): the first candidate when no config override applies.
pub const DEFAULT_STATUS_PORT: u16 = 18021;

/// Ordered, deduplicated status-server port candidates: the configured (or
/// given) port first, then the canonical fallback and the documented
/// alternates, then `0` (ephemeral). Shared by [`StatusServer::serve`], the
/// bring-up probes, and the wait CLI so every site considers the same ports.
pub fn status_port_candidates(preferred: u16) -> Vec<u16> {
    let mut out: Vec<u16> = Vec::new();
    for p in [preferred, DEFAULT_STATUS_PORT, 18023, 18024, 18025] {
        if p != 0 && !out.contains(&p) {
            out.push(p);
        }
    }
    out.push(0);
    out
}

/// Scope-stamped port-file name: `status.<scope-token>.port`. The token
/// replaces path/host separators so the file name stays portable across the
/// Windows/WSL boundary (`windows`, `linux-<boot-id-prefix>`, …).
pub fn status_port_file_name() -> String {
    let scope = crate::platform::host_scope();
    let token: String = scope
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    format!("status.{token}.port")
}

/// The scope-stamped port file for this host's status server.
pub fn status_port_file(state: &StateDir) -> std::path::PathBuf {
    state.ports().join(status_port_file_name())
}

/// Read the active status port recorded by a running status server, falling back
/// to `default_port` if absent or invalid. Reads this host's scope-stamped port
/// file only.
pub fn active_status_port(state: &StateDir, default_port: u16) -> u16 {
    std::fs::read_to_string(status_port_file(state))
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .unwrap_or(default_port)
}

/// Record the active status port in the scope-stamped port file, creating the
/// ports directory on demand.
fn record_status_port(state: &StateDir, port: u16) {
    if let Err(e) = crate::tools::fs::atomic_write(&status_port_file(state), &port.to_string()) {
        eprintln!("[castor] failed to record status port file: {e}");
    }
}

/// Best-effort, non-blocking bring-up of the status server, invoked by the
/// `mcp` subcommand before it starts serving.
///
/// The sequence is **lock → probe → release & spawn if down**:
///
/// 1. **lock** — try to acquire the `status` singleton lock. If another live
///    process already holds it, a status server is running; we do not spawn.
/// 2. **probe** — check whether something is already listening on the active status
///    port (a live keeper may hold a stale lock, or a foreign process may own
///    the port). If the port is already serving, we do not spawn.
/// 3. **release & spawn** — release the lock first so the child process can acquire
///    it without a TOCTOU race, then spawn a detached `castor status` child.
///
/// Before any of that, the lock-guarded **boot reaper** runs once (reconcile
/// orphans + reclaim stale slots) so a reboot immediately heals stuck tasks.
///
/// Every step is best-effort: a failure is logged to stderr and swallowed.
/// This never blocks the MCP server from starting.
pub async fn ensure_status_server(state: &StateDir, port: u16) {
    let server = StatusServer::new(state);

    // 1. The configured port is authoritative: probe it FIRST and never let a
    //    stale recorded port shadow it. A recorded port that answers for this
    //    state dir is honored; anything else (stale file, foreign server) is
    //    discarded in favor of the configured port.
    let recorded_port = active_status_port(state, port);
    let mut active_port = port;
    let mut already_up = false;
    if probe_status_port_for_state(state, port).await {
        active_port = port;
        already_up = true;
        if recorded_port != port {
            let _ = std::fs::remove_file(status_port_file(state));
        }
    } else if recorded_port != port && probe_status_port_for_state(state, recorded_port).await {
        active_port = recorded_port;
        already_up = true;
    } else if recorded_port != port {
        // Stale record: the recorded port is not serving this state dir.
        let _ = std::fs::remove_file(status_port_file(state));
    }
    if already_up {
        eprintln!("[castor] status server already up (port {active_port}); not spawning");
        return;
    }

    // 2. lock & spawn if down.
    match server.try_acquire_lock_result() {
        Ok(AcquireResult::Acquired) => {
            // Re-probe in case another process finished booting right before
            // lock acquire: the configured port first, then any recorded port.
            if probe_status_port_for_state(state, port).await
                || (recorded_port != port
                    && probe_status_port_for_state(state, recorded_port).await)
            {
                server.release_lock();
                return;
            }
            // Release our lock before spawning so the child process can acquire
            // it cleanly without a TOCTOU race.
            server.release_lock();
            spawn_and_wait(state, port).await;
        }
        Ok(AcquireResult::HeldBy { pid }) => {
            eprintln!(
                "[castor] status server unreachable on port {recorded_port}, lock held by pid {pid}; waiting briefly to retry"
            );
            for _ in 0..5 {
                tokio::time::sleep(Duration::from_millis(150)).await;
                if probe_status_port_for_state(state, port).await
                    || (recorded_port != port
                        && probe_status_port_for_state(state, recorded_port).await)
                {
                    return;
                }
            }
            match server.try_acquire_lock_result() {
                Ok(AcquireResult::Acquired) => {
                    server.release_lock();
                    spawn_and_wait(state, port).await;
                }
                Ok(AcquireResult::HeldBy { pid: holder_pid }) => {
                    eprintln!(
                        "[castor] status server still unreachable on port {recorded_port} (lock held by pid {holder_pid})"
                    );
                }
                Err(e) => {
                    eprintln!("[castor] status lock retry error: {e}");
                }
            }
        }
        Err(e) => {
            eprintln!("[castor] status lock acquire error: {e}");
        }
    }
}

async fn spawn_and_wait(state: &StateDir, port: u16) {
    let Some(mut child) = spawn_detached(state, port) else {
        return;
    };
    for _ in 0..20 {
        // The configured port is authoritative; a recorded port is only a
        // fallback signal (the spawned child records it once it binds).
        let recorded = active_status_port(state, port);
        if probe_status_port_for_state(state, port).await
            || (recorded != port && probe_status_port_for_state(state, recorded).await)
        {
            return;
        }
        if let Ok(Some(exit_status)) = child.try_wait() {
            if !probe_status_port_for_state(state, port).await
                && (recorded == port || !probe_status_port_for_state(state, recorded).await)
            {
                eprintln!(
                    "[castor] status server child exited early ({exit_status}); see {}",
                    state.logs().join("status_server.log").display()
                );
            }
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    eprintln!(
        "[castor] status server did not become ready within 2s (port {port}); see {}",
        state.logs().join("status_server.log").display()
    );
}

/// Lock-guarded boot-time orphan reconciliation.
///
/// Acquires the `task_reap` lockfile (60 s TTL) so that at most one process
/// (across all `mcp` / `status` instances sharing a state dir) performs the
/// reconciliation on a given boot. When held, it:
///
/// 1. runs [`TaskRegistry::reap_orphans_disk`] — reaps `executing` tasks whose
///    worker died (reboot / crash) and stale `queued` tasks whose worker never
///    started, persisting honest terminal states to the disk mirror;
/// 2. reclaims orphaned slot leases via [`TaskRegistry::reap_slots`] — deletes
///    any `slot_N.json` whose owner pid is dead (including zombies) or whose
///    bound task is terminal, so a worker that died before releasing its slot
///    cannot keep the slot locked (and deadlocking other tenants) indefinitely.
///
/// All steps are best-effort and never block the caller: a failure is logged
/// to stderr and swallowed.
///
/// Invoked once per process at startup, from the status server's
/// [`StatusServer::serve`] and from the `mcp` subcommand's startup path
/// (`crate::cli`). The `task_reap` lock guarantees at most one instance
/// performs the work per boot, so calling it from more than one site in a
/// single process is harmless (the second call observes the lock as held by
/// itself, or the work is idempotent).
pub async fn boot_reap(state: &StateDir) {
    let locks = Locks::from_state(state);
    match locks.acquire("task_reap", 60_000) {
        Ok(AcquireResult::Acquired) => {
            let registry = TaskRegistry::new(state);
            let reaped = registry.reap_orphans_disk().await;
            if reaped > 0 {
                eprintln!("[castor] boot reaper: reconciled {reaped} orphaned task(s)");
            }
            let slots = registry.reap_slots().await;
            if slots > 0 {
                eprintln!("[castor] boot reaper: reclaimed {slots} orphaned slot(s)");
            }
            let _ = locks.release("task_reap");
        }
        Ok(AcquireResult::HeldBy { .. }) => {
            // Another live instance is reconciling right now; skip.
        }
        Err(e) => {
            eprintln!("[castor] boot reaper lock error: {e}");
        }
    }
}

async fn send_context_probe(port: u16) -> Option<reqwest::Response> {
    if port == 0 {
        return None;
    }
    let client = crate::engine::tls::build(|b| b.timeout(Duration::from_millis(800)));
    let url = format!("http://127.0.0.1:{port}/api/context");
    let resp = client.get(&url).send().await.ok()?;
    resp.status().is_success().then_some(resp)
}

fn state_dirs_match(expected: &std::path::Path, reported: &str) -> bool {
    if reported.is_empty() {
        return false;
    }
    let reported_path = std::path::Path::new(reported);
    if let (Ok(a), Ok(b)) = (
        dunce::canonicalize(expected),
        dunce::canonicalize(reported_path),
    ) {
        return a == b;
    }
    let normalize = |s: &str| -> String {
        let replaced = s.replace('\\', "/");
        let trimmed = if replaced.len() > 1 {
            replaced.trim_end_matches('/')
        } else {
            &replaced
        };
        if cfg!(windows) {
            trimmed.to_ascii_lowercase()
        } else {
            trimmed.to_string()
        }
    };
    normalize(&expected.to_string_lossy()) == normalize(reported)
}

/// Probe the status port with a short-timeout HTTP GET on `/api/context`.
/// Returns `true` only if a Castor status server responds with 2xx.
pub async fn probe_status_port(port: u16) -> bool {
    send_context_probe(port).await.is_some()
}

/// Probe the status port with `/api/context` and return `true` iff it responds
/// with 2xx and its reported `stateDir` matches `state.root()`.
pub async fn probe_status_port_for_state(state: &StateDir, port: u16) -> bool {
    let Some(resp) = send_context_probe(port).await else {
        return false;
    };
    let Ok(val) = resp.json::<serde_json::Value>().await else {
        return false;
    };
    let Some(reported) = val.get("stateDir").and_then(|v| v.as_str()) else {
        return false;
    };
    state_dirs_match(state.root(), reported)
}

/// Spawn the status server as a fully detached child process (new process
/// group on Unix, detached console on Windows, stdout/stderr appended to
/// `<state>/logs/status_server.log`). Never waits for the child.
fn spawn_detached(state: &StateDir, port: u16) -> Option<std::process::Child> {
    let Some(exe) = std::env::current_exe().ok() else {
        eprintln!("[castor] cannot determine current exe; skipping status server spawn");
        return None;
    };
    let state_str = state.root().to_string_lossy().into_owned();
    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("status")
        .arg("--state-dir")
        .arg(&state_str)
        .arg("--port")
        .arg(port.to_string())
        .stdin(std::process::Stdio::null());

    let logs_dir = state.logs();
    let _ = std::fs::create_dir_all(&logs_dir);
    let log_path = logs_dir.join("status_server.log");
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        Ok(file) => {
            if let Ok(dup) = file.try_clone() {
                cmd.stdout(dup);
            } else {
                cmd.stdout(std::process::Stdio::null());
            }
            cmd.stderr(file);
        }
        Err(e) => {
            eprintln!("[castor] failed to open {}: {e}", log_path.display());
            cmd.stdout(std::process::Stdio::null());
            cmd.stderr(std::process::Stdio::null());
        }
    }

    // Detach: put the child in its own process group (pgid 0 = the child's
    // own pid) so it survives the parent and is not reaped with it.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW (0x08000000) | CREATE_NEW_PROCESS_GROUP (0x00000200).
        // Do not combine with DETACHED_PROCESS (0x00000008), which is mutually
        // exclusive with CREATE_NO_WINDOW on CreateProcessW.
        cmd.creation_flags(0x0800_0200);
        // Sever std-handle inheritance before spawning (see
        // `crate::platform::clear_std_handle_inherit`).
        crate::platform::clear_std_handle_inherit();
    }
    match cmd.spawn() {
        Ok(child) => {
            eprintln!("[castor] status server spawned (port {port})");
            Some(child)
        }
        Err(e) => {
            eprintln!("[castor] failed to spawn status server: {e}");
            None
        }
    }
}

/// Fetch candidate wait URLs in order until one succeeds.
///
/// Returns `Some(body)` for the first candidate that answers 2xx. A 404 (or
/// any other non-2xx) response, a transport error (connection refused,
/// timeout, DNS), or a failed body read on a candidate does **not** end the
/// loop — the *next* candidate is tried. If every candidate fails, returns
/// `None` and the caller falls back to disk polling.
async fn try_wait_candidate_urls(client: &reqwest::Client, urls: &[String]) -> Option<String> {
    for url in urls {
        // A transport error (refused/timeout/DNS) must continue to the next
        // candidate, NOT abort the loop — hence an explicit match, not `?`.
        let resp = match client.get(url).send().await {
            Ok(resp) => resp,
            Err(_) => continue,
        };
        if !resp.status().is_success() {
            // Non-2xx (notably 404): the probed instance does not serve this
            // task — continue to the next candidate instead of bailing to
            // disk polling.
            continue;
        }
        match resp.text().await {
            Ok(text) => return Some(text),
            Err(_) => continue,
        }
    }
    None
}

/// CLI handler for `castor wait <task_id> [--timeout-s N] [--port P] [--state-dir D]`.
///
/// Waits for a task to reach a terminal state:
/// 1. If the task is already terminal on disk, immediately outputs the JSON response.
/// 2. Attempts HTTP long-poll to the StatusServer on 127.0.0.1.
/// 3. If HTTP is unreachable or refused (due to NAT, firewall, or down server), seamlessly
///    falls back to direct disk-mirror polling until terminal or timeout.
/// 4. Returns the exact JSON response.
pub async fn run_wait_cli(
    state: &StateDir,
    task_id: &str,
    timeout_s: u64,
    override_port: Option<u16>,
) -> Result<String, String> {
    let reg = TaskRegistry::new(state);

    // Fast-path: check if task is already terminal on disk.
    match reg.read_disk(task_id) {
        DiskRead::Ok(rec) if rec.status.is_terminal() => {
            let (_, body) = task_response(&rec);
            return Ok(body);
        }
        DiskRead::Corrupt(msg) => {
            return Err(format!("malformed task file: {msg}"));
        }
        _ => {}
    }

    // The configured port (CLI override, then `CASTOR_PORT_STATUS`, then the
    // recorded active port) anchors the candidate walk; a stale recorded port
    // can never shadow the configured one.
    let configured = override_port
        .or_else(|| {
            std::env::var("CASTOR_PORT_STATUS")
                .ok()
                .and_then(|v| v.trim().parse::<u16>().ok())
                .filter(|p| *p != 0)
        })
        .unwrap_or_else(|| active_status_port(state, DEFAULT_STATUS_PORT));

    // Every candidate port that could host this state dir's status server,
    // in the same order the server itself binds them: a server that fell
    // back off the configured port is still found.
    let mut candidate_urls = Vec::new();
    for p in status_port_candidates(configured) {
        if p == 0 {
            continue;
        }
        candidate_urls.push(format!(
            "http://127.0.0.1:{p}/task/{task_id}/wait?timeout_s={timeout_s}"
        ));
    }

    let http_client = crate::engine::tls::build(|b| {
        b.timeout(Duration::from_secs(timeout_s.saturating_add(5)))
            // A candidate that is not listening must fail in milliseconds: the
            // sequential candidate walk would otherwise pay the full connect
            // timeout (and Windows' ~2 s dead-loopback SYN retry) per candidate.
            .connect_timeout(Duration::from_millis(300))
    });

    // Try HTTP long-poll to StatusServer. A 404 or transport error on one
    // candidate does not end the loop — every candidate is probed (in
    // parallel: a walk of five dead loopback ports would otherwise pay the
    // connect timeout five times over) before falling back to disk polling
    // (a server that owns the state dir but not this task must not mask a
    // healthy instance on another candidate).
    let mut probe = tokio::task::JoinSet::new();
    for url in &candidate_urls {
        let client = http_client.clone();
        let url = url.clone();
        probe.spawn(async move { try_wait_candidate_urls(&client, &[url]).await });
    }
    while let Some(joined) = probe.join_next().await {
        if let Ok(Some(body)) = joined {
            return Ok(body);
        }
    }

    // Disk fallback: poll the disk mirror directly until terminal or timeout.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_s);
    let poll_interval = Duration::from_millis(DISK_POLL_MS);

    loop {
        match reg.read_disk(task_id) {
            DiskRead::Ok(rec) if rec.status.is_terminal() => {
                let (_, body) = task_response(&rec);
                return Ok(body);
            }
            DiskRead::Ok(_) => {
                // A hard worker crash is reconciled here too (one pid probe,
                // one transition): the CLI never waits out the background
                // reaper tick for a task whose worker is already dead.
                if let Some(rec) = reconcile_dead_worker(&reg, task_id).await {
                    let (_, body) = task_response(&rec);
                    return Ok(body);
                }
            }
            DiskRead::Corrupt(msg) => {
                return Err(format!("malformed task file: {msg}"));
            }
            _ => {}
        }

        if tokio::time::Instant::now() >= deadline {
            let body = json!({
                "status": "executing",
                "timed_out": true
            });
            return Ok(body.to_string());
        }

        tokio::time::sleep(poll_interval).await;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as Ord};

    static TMP: AtomicUsize = AtomicUsize::new(0);

    fn tmp_state() -> (StateDir, crate::platform::TempDirGuard) {
        let n = TMP.fetch_add(1, Ord::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-wait-{n}"));
        let s = StateDir::new(guard.path().to_path_buf());
        s.ensure().unwrap();
        (s, guard)
    }

    /// The wait/status response carries the worker's full final report:
    /// a completed record's `output` survives into the JSON body verbatim.
    #[test]
    fn task_response_carries_full_output() {
        let rec = crate::task::registry::TaskRecord {
            id: "t1".into(),
            status: crate::task::registry::TaskStatus::Completed,
            reason: None,
            output: Some("the full multi-paragraph report".into()),
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "s".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: 0,
            started_at: None,
            ended_at: None,
            baseline: None,
        };
        let (_, body) = task_response(&rec);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["output"],
            serde_json::json!("the full multi-paragraph report")
        );
        assert!(
            v.get("reason").is_none(),
            "completed wait payload must omit reason: {body}"
        );
    }

    /// A failed record omits the null `output` and keeps its `reason`: the
    /// wire shape never carries null-valued `reason`/`output` keys.
    #[test]
    fn task_response_omits_null_output_and_keeps_reason_on_failure() {
        let rec = crate::task::registry::TaskRecord {
            id: "t2".into(),
            status: crate::task::registry::TaskStatus::Failed,
            reason: Some("engine error".into()),
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "s".into(),
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            created_at: 0,
            started_at: None,
            ended_at: None,
            baseline: None,
        };
        let (_, body) = task_response(&rec);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["reason"], serde_json::json!("engine error"));
        assert!(
            v.get("output").is_none(),
            "failed wait payload must omit null output: {body}"
        );
    }

    /// End-to-end contract over HTTP: a completed `/task/:id/wait` JSON
    /// omits `reason` (never duplicating `output`), and a failed wait
    /// omits `output` while keeping its `reason`.
    #[tokio::test]
    async fn wait_json_never_doubles_output_and_omits_null_fields() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let done = reg.create("do it", "/tmp", "s1").await.unwrap();
        let report = "the full multi-paragraph report".to_string();
        let _ = reg
            .transition_with_output(&done, TaskStatus::Completed, None, Some(report.clone()))
            .await
            .unwrap();
        let (_, body) = http_get(&addr, &format!("/task/{done}/wait")).await;
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["output"], serde_json::json!(report));
        assert!(
            v.get("reason").is_none(),
            "completed wait JSON must omit reason: {body}"
        );

        let failed = reg.create("do it", "/tmp", "s2").await.unwrap();
        let _ = reg
            .transition(&failed, TaskStatus::Failed, Some("engine error".into()))
            .await
            .unwrap();
        let (_, body) = http_get(&addr, &format!("/task/{failed}/wait")).await;
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["reason"], serde_json::json!("engine error"));
        assert!(
            v.get("output").is_none(),
            "failed wait JSON must omit null output: {body}"
        );
    }

    /// A dead pid (spawn a child, wait for it to exit).
    fn dead_pid() -> u32 {
        #[cfg(windows)]
        let mut c = std::process::Command::new("cmd")
            .args(["/c", "exit", "0"])
            .spawn()
            .unwrap();
        #[cfg(not(windows))]
        let mut c = std::process::Command::new("true").spawn().unwrap();
        let pid = c.id();
        let _ = c.wait();
        pid
    }

    /// Make an HTTP GET and return (status_code, body).
    async fn http_get(addr: &SocketAddr, path: &str) -> (u16, String) {
        let url = format!("http://{addr}{path}");
        let client = reqwest::Client::new();
        let res = client.get(&url).send().await.unwrap();
        let status = res.status().as_u16();
        let body = res.text().await.unwrap();
        (status, body)
    }

    async fn http_post(addr: &SocketAddr, path: &str) -> (u16, String) {
        let url = format!("http://{addr}{path}");
        let client = reqwest::Client::new();
        let res = client.post(&url).send().await.unwrap();
        let status = res.status().as_u16();
        let body = res.text().await.unwrap();
        (status, body)
    }

    #[tokio::test]
    async fn cancel_all_endpoint_cancels_every_active_task() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        // Seed two active tasks and one already-terminal task.
        let id_q = reg.create("queued dispatch", "/tmp", "sq").await.unwrap();
        let id_e = reg
            .create("executing dispatch", "/tmp", "se")
            .await
            .unwrap();
        let _ = reg
            .transition(&id_e, TaskStatus::Executing, None)
            .await
            .unwrap();
        let id_d = reg.create("done dispatch", "/tmp", "sd").await.unwrap();
        let _ = reg
            .transition(&id_d, TaskStatus::Completed, Some("ok".into()))
            .await
            .unwrap();

        let (status, body) = http_post(&addr, "/tasks/cancel_all").await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["cancelled"], 2,
            "both active tasks must be cancelled: {body}"
        );
        let ids: Vec<String> = serde_json::from_value(v["task_ids"].clone()).unwrap();
        assert!(ids.contains(&id_q) && ids.contains(&id_e), "ids: {ids:?}");
        assert!(
            !ids.contains(&id_d),
            "terminal task must not be listed: {ids:?}"
        );

        // Both records are now cancelled on disk.
        let q = reg.read_disk(&id_q);
        let e = reg.read_disk(&id_e);
        match q {
            crate::task::registry::DiskRead::Ok(rec) => {
                assert_eq!(rec.status, TaskStatus::Cancelled);
            }
            other => panic!("queued task should be readable on disk: {other:?}"),
        }
        match e {
            crate::task::registry::DiskRead::Ok(rec) => {
                assert_eq!(rec.status, TaskStatus::Cancelled);
            }
            other => panic!("executing task should be readable on disk: {other:?}"),
        }

        // A second call is idempotent: nothing left to cancel.
        let (status2, body2) = http_post(&addr, "/tasks/cancel_all").await;
        assert_eq!(status2, 200);
        let v2: serde_json::Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(v2["cancelled"], 0);
        assert_eq!(v2["task_ids"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn cancel_all_never_signals_a_foreign_scope_pid() {
        // A task whose worker pid belongs to a foreign OS/pid namespace
        // (shared Windows/WSL state dir): the endpoint must cancel the
        // record but NEVER kill_process_tree the pid — pid 1 would be
        // signalled by a scope-blind build (on Windows taskkill /F /T /PID 1
        // fails harmlessly, on Unix kill(-1) would be catastrophic; the
        // assertion below is on the record + the absence of any kill path).
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let id = reg.create("foreign worker", "/tmp", "sf").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let _ = reg
            .update(&id, |r| {
                r.pid = Some(1);
                r.pid_scope = Some("foreign-os-scope".into());
            })
            .await
            .unwrap();

        let (status, body) = http_post(&addr, "/tasks/cancel_all").await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["cancelled"], 1);
        match reg.read_disk(&id) {
            crate::task::registry::DiskRead::Ok(rec) => {
                assert_eq!(rec.status, TaskStatus::Cancelled);
            }
            other => panic!("record must be cancelled on disk: {other:?}"),
        }
    }

    #[test]
    fn status_port_candidates_are_deduped_and_ordered() {
        // The configured port leads; duplicates collapse; ephemeral 0 last.
        let c = status_port_candidates(18021);
        assert_eq!(c.first(), Some(&18021));
        assert_eq!(c.last(), Some(&0));
        let mut seen = std::collections::HashSet::new();
        for p in &c {
            assert!(seen.insert(*p), "duplicate candidate {p}");
        }
        assert!(c.contains(&18023) && c.contains(&18024) && c.contains(&18025));
        // A custom port is honored and does not duplicate the default.
        let c2 = status_port_candidates(19099);
        assert_eq!(c2.first(), Some(&19099));
        assert!(!c2.contains(&19099) || c2.iter().filter(|&&p| p == 19099).count() == 1);
    }

    #[tokio::test]
    async fn status_port_file_is_scope_stamped_and_isolated() {
        // Two state dirs on one host: each records its own scope-stamped
        // port file; the stamped name carries the host scope token.
        let (state, _guard) = tmp_state();
        let file = status_port_file(&state);
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("status."), "{name}");
        assert!(name.ends_with(".port"), "{name}");
        assert!(
            name.contains(crate::platform::host_scope().split(':').next().unwrap()),
            "port file must carry the host scope token: {name}"
        );

        std::fs::create_dir_all(state.ports()).unwrap();
        std::fs::write(&file, "4321").unwrap();
        assert_eq!(active_status_port(&state, 18021), 4321);
    }

    #[tokio::test]
    async fn cancel_all_requires_post() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();
        // GET on the cancel_all path must 405 (route is POST-only).
        let (status, _) = http_get(&addr, "/tasks/cancel_all").await;
        assert_eq!(status, 405);
    }

    #[tokio::test]
    async fn wait_wakes_on_completed() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let id = reg.create("do it", "/tmp", "s1").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();

        // Spawn a wait with a 5s timeout; transition to completed after 100ms.
        let reg2 = reg.clone();
        let id2 = id.clone();
        let handle = tokio::spawn(async move {
            let url = format!("http://{addr}/task/{id2}/wait?timeout_s=5");
            let client = reqwest::Client::new();
            let res = client.get(&url).send().await.unwrap();
            (res.status().as_u16(), res.text().await.unwrap())
        });

        // Give the wait a moment to subscribe, then transition.
        tokio::time::sleep(Duration::from_millis(200)).await;
        let _ = reg2
            .transition(&id, TaskStatus::Completed, None)
            .await
            .unwrap();

        let (status, body) = handle.await.unwrap();
        assert_eq!(status, 200, "wait should return 200 on terminal");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "completed");
        assert_eq!(v["found"], true);
        assert!(
            !v.get("timed_out")
                .and_then(|t| t.as_bool())
                .unwrap_or(false)
        );
    }

    #[tokio::test]
    async fn wait_wakes_on_failed_with_honest_status() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let id = reg.create("do it", "/tmp", "s2").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();

        let reg2 = reg.clone();
        let id2 = id.clone();
        let handle = tokio::spawn(async move {
            let url = format!("http://{addr}/task/{id2}/wait?timeout_s=5");
            let client = reqwest::Client::new();
            let res = client.get(&url).send().await.unwrap();
            (res.status().as_u16(), res.text().await.unwrap())
        });

        tokio::time::sleep(Duration::from_millis(200)).await;
        let _ = reg2
            .transition(&id, TaskStatus::Failed, Some("engine error".into()))
            .await
            .unwrap();

        let (status, body) = handle.await.unwrap();
        assert_eq!(status, 200, "failure must be 200, not 500");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "failed");
        assert_eq!(v["reason"], "engine error");
    }

    #[tokio::test]
    async fn wait_timeout_path() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let id = reg.create("do it", "/tmp", "s3").await.unwrap();
        // Leave it executing; no transition.

        let (status, body) = http_get(&addr, &format!("/task/{id}/wait?timeout_s=1")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "executing");
        assert_eq!(v["timed_out"], true);
    }

    #[tokio::test]
    async fn wait_404_unknown_id() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();

        let (status, body) = http_get(&addr, "/task/nonexistent_xyz/wait").await;
        assert_eq!(status, 404);
        assert!(
            body.to_lowercase().contains("not found"),
            "body should mention not found: {body}"
        );
    }

    /// A hard worker crash (dead pid on an `executing` record) must be
    /// reconciled on the first status/wait request — one pid probe plus one
    /// transition — instead of parking the caller until the 30 s background
    /// reaper tick. A foreign-namespace pid is never probed (the record stays
    /// non-terminal for the reaper to own).
    #[tokio::test]
    async fn dead_pid_executing_task_is_reconciled_immediately() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        // Local-scope executing task whose worker pid is dead.
        let id = reg.create("crashed worker", "/tmp", "sc").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let dead = dead_pid();
        let _ = reg
            .update(&id, |r| {
                r.pid = Some(dead);
                r.pid_scope = Some(crate::platform::host_scope().to_string());
            })
            .await
            .unwrap();

        let (status, body) = http_get(&addr, &format!("/task/{id}/status")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["status"], "failed",
            "dead-pid executing task must reconcile to failed: {body}"
        );
        assert_eq!(
            v["reason"], "orphaned worker died",
            "reconcile reason must be honest: {body}"
        );
        // The record on disk is terminal too (the wait path reads it next).
        let rec = match reg.read_disk(&id) {
            crate::task::registry::DiskRead::Ok(r) => *r,
            other => panic!("task must be readable on disk: {other:?}"),
        };
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.ended_at.is_some());

        // Foreign-namespace pid: never probed, record stays non-terminal.
        let id_foreign = reg.create("foreign worker", "/tmp", "sf").await.unwrap();
        let _ = reg
            .transition(&id_foreign, TaskStatus::Executing, None)
            .await
            .unwrap();
        let _ = reg
            .update(&id_foreign, |r| {
                r.pid = Some(1);
                r.pid_scope = Some("foreign-os-scope".to_string());
            })
            .await
            .unwrap();
        let (status, body) = http_get(&addr, &format!("/task/{id_foreign}/status")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["status"], "executing",
            "a foreign-scope pid must never be declared dead: {body}"
        );
    }

    /// A task record stamped with this process's pid names an in-process
    /// worker: the dead-worker reconciler must treat it as alive (the
    /// process is, trivially) and leave the record non-terminal — canceling
    /// it goes through the abort registry, not orphan reconciliation.
    #[tokio::test]
    async fn self_pid_task_is_never_reconciled_as_dead() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let id = reg.create("in-process worker", "/tmp", "sc").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let _ = reg
            .update(&id, |r| {
                r.pid = Some(std::process::id());
                r.pid_scope = Some(crate::platform::host_scope().to_string());
            })
            .await
            .unwrap();

        let (status, body) = http_get(&addr, &format!("/task/{id}/status")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["status"], "executing",
            "a self-pid task must never reconcile to failed: {body}"
        );
    }

    #[tokio::test]
    async fn status_malformed_file_returns_400() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();

        // Write a corrupt task file.
        let path = state.tasks().join("task_corrupt.json");
        std::fs::write(&path, "{ not valid json !").unwrap();

        let (status, body) = http_get(&addr, "/task/task_corrupt/status").await;
        assert_eq!(status, 400, "malformed file must be 400, not 500");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(
            v["error"].as_str().unwrap().contains("malformed"),
            "error should name the problem: {body}"
        );
    }

    #[tokio::test]
    async fn status_elapsed_queued_and_executing() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        // Queued task: created 60s ago.
        let id_q = reg.create("q", "/tmp", "sq").await.unwrap();
        let _ = reg
            .update(&id_q, |r| {
                r.created_at = now_ms() - 60_000;
            })
            .await
            .unwrap();
        let (status, body) = http_get(&addr, &format!("/task/{id_q}/status")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "queued");
        let elapsed = v["elapsed_s"].as_u64().unwrap();
        assert!(
            (55..=65).contains(&elapsed),
            "queued elapsed should be ~60s, got {elapsed}"
        );

        // Executing task: started 30s ago.
        let id_e = reg.create("e", "/tmp", "se").await.unwrap();
        let _ = reg
            .transition(&id_e, TaskStatus::Executing, None)
            .await
            .unwrap();
        let _ = reg
            .update(&id_e, |r| {
                r.created_at = now_ms() - 90_000;
                r.started_at = Some(now_ms() - 30_000);
            })
            .await
            .unwrap();
        let (status, body) = http_get(&addr, &format!("/task/{id_e}/status")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "executing");
        let elapsed = v["elapsed_s"].as_u64().unwrap();
        assert!(
            (25..=35).contains(&elapsed),
            "executing elapsed should be ~30s, got {elapsed}"
        );
    }

    #[tokio::test]
    async fn background_reaper_converges_orphan_to_terminal() {
        // A wait reconciles a dead-pid `executing` record on demand (one pid
        // probe, one transition) instead of parking the caller for the 30 s
        // background tick; the durable reaper stays idempotent afterwards.
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        // Create an executing task with a dead pid and a heartbeat old enough
        // to clear the disk reaper's 60 s cross-namespace grace window.
        let id = reg.create("orphan", "/tmp", "so").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let dead = dead_pid();
        let old = crate::platform::now_epoch_ms().saturating_sub(120_000);
        let _ = reg
            .update(&id, |r| {
                r.pid = Some(dead);
                r.pid_scope = Some(crate::platform::host_scope().to_string());
                r.heartbeat = old;
            })
            .await
            .unwrap();

        // The wait itself reconciles the dead-pid record to `failed`.
        let (status, body) = http_get(&addr, &format!("/task/{id}/wait?timeout_s=0")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["status"], "failed",
            "a dead-pid executing task must reconcile on wait: {body}"
        );

        // The durable reaper has nothing left to converge, and stays idempotent.
        assert_eq!(reg.reap_orphans_disk().await, 0);
        let rec = reg.get(&id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(reg.reap_orphans_disk().await, 0);
    }

    #[tokio::test]
    async fn singleton_lock_held_exits_cleanly() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        // First acquire succeeds.
        assert!(server.try_acquire_lock());
        // Second server (same state dir) should find the lock held.
        let server2 = StatusServer::new(&state);
        assert!(
            !server2.try_acquire_lock(),
            "second server must see lock held"
        );
        // Release; now the second can acquire.
        server.release_lock();
        assert!(server2.try_acquire_lock());
        server2.release_lock();
    }

    #[tokio::test]
    async fn status_server_port_fallback_and_active_port_file() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);

        // Bind an ephemeral listener to simulate a port conflict.
        let blocker = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let blocked_port = blocker.local_addr().unwrap().port();

        // Spawn server on the blocked port. The server should hit AddrInUse on blocked_port
        // and fall back to one of candidate ports [port, 18023, 18024, 18025, 0],
        // then write the bound port to the scope-stamped port file.
        let server_clone = server.clone();
        tokio::spawn(async move {
            let _ = server_clone.serve(blocked_port).await;
        });

        // Give server a moment to bind and record port.
        let mut active_port = 0;
        for _ in 0..50 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let p = active_status_port(&state, 0);
            if p > 0 && p != blocked_port {
                active_port = p;
                break;
            }
        }

        assert_ne!(
            active_port, 0,
            "status server must bind to fallback port and write the scope-stamped port file"
        );
        assert_ne!(
            active_port, blocked_port,
            "status server must have fallen back away from blocked port"
        );

        // Verify the server responds on the active port.
        let reg = server.inner.registry.clone();
        let id = reg.create("status test", "/tmp", "s1").await.unwrap();
        let addr = SocketAddr::from(([127, 0, 0, 1], active_port));
        let (code, _) = http_get(&addr, &format!("/task/{id}/status")).await;
        assert_eq!(code, 200, "status server should respond on active port");
    }

    #[tokio::test]
    async fn test_run_wait_cli_instant_terminal_disk() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("quick", "/tmp", "s_quick").await.unwrap();
        reg.transition(&id, TaskStatus::Completed, Some("all done".into()))
            .await
            .unwrap();

        let output = run_wait_cli(&state, &id, 5, None).await.unwrap();
        let v: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(v["status"], "completed");
        assert!(v.get("reason").is_none(), "completed wait must omit reason");
    }

    #[tokio::test]
    async fn test_run_wait_cli_http_long_poll() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let id = reg.create("http_task", "/tmp", "s_http").await.unwrap();
        reg.transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();

        let id_clone = id.clone();
        let reg_clone = reg.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let _ = reg_clone
                .transition(
                    &id_clone,
                    TaskStatus::Completed,
                    Some("http success".into()),
                )
                .await;
        });

        let output = run_wait_cli(&state, &id, 5, Some(addr.port()))
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(v["status"], "completed");
        assert!(v.get("reason").is_none(), "completed wait must omit reason");
    }

    #[tokio::test]
    async fn test_run_wait_cli_disk_fallback_offline_server() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("offline_task", "/tmp", "s_off").await.unwrap();
        reg.transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();

        let id_clone = id.clone();
        let reg_clone = reg.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let _ = reg_clone
                .transition(
                    &id_clone,
                    TaskStatus::Completed,
                    Some("disk rescued".into()),
                )
                .await;
        });

        // Pass a dark port where no server is listening to verify seamless disk fallback.
        let output = run_wait_cli(&state, &id, 5, Some(59999)).await.unwrap();
        let v: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(v["status"], "completed");
        assert!(v.get("reason").is_none(), "completed wait must omit reason");
    }

    /// Spin up an axum router on an ephemeral `127.0.0.1:0` and return the
    /// base URL of its single `/wait` route.
    async fn bind_ephemeral_wait(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/wait")
    }

    async fn candidate_404() -> Response {
        (StatusCode::NOT_FOUND, r#"{"error":"task not found"}"#).into_response()
    }

    async fn candidate_200() -> Response {
        (
            StatusCode::OK,
            r#"{"found":true,"status":"completed","reason":"via second candidate"}"#,
        )
            .into_response()
    }

    /// 404-continue, tested directly against [`try_wait_candidate_urls`]
    /// (no global state): candidate 1 answers 404,
    /// candidate 2 (a second ephemeral `127.0.0.1:0` server) answers 200.
    /// The helper must *continue* past the 404 and return candidate 2's
    /// body. Bailing out on the 404 would yield `None` and fail the
    /// assertions — testing the helper directly (rather than through a
    /// global fetch log) keeps the discrimination local and side-effect
    /// free.
    ///
    /// Two other branches are pinned for completeness: every candidate 404
    /// ⇒ `None` (the caller then falls back to disk polling), and a
    /// transport error on one candidate (no listener on the port) must also
    /// continue to the next candidate rather than aborting the loop.
    #[tokio::test]
    async fn try_wait_candidate_urls_404_first_continues_to_second() {
        let url404 = bind_ephemeral_wait(Router::new().route("/wait", get(candidate_404))).await;
        let url200 = bind_ephemeral_wait(Router::new().route("/wait", get(candidate_200))).await;
        let client = reqwest::Client::new();

        // 404 on the first candidate must not end the loop: the second
        // candidate's 200 body is surfaced verbatim.
        let body = try_wait_candidate_urls(&client, &[url404.clone(), url200.clone()])
            .await
            .expect("a 200 candidate must win over a 404 candidate");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "completed");
        assert_eq!(v["reason"], "via second candidate");

        // All candidates 404 ⇒ None (caller falls back to disk polling).
        assert!(
            try_wait_candidate_urls(&client, &[url404.clone(), url404])
                .await
                .is_none(),
            "all-404 candidates must yield None"
        );

        // A transport error (no listener on the port) must also continue to
        // the next candidate rather than aborting the loop.
        let dead = "http://127.0.0.1:1/wait".to_string();
        let body = try_wait_candidate_urls(&client, &[dead, url200])
            .await
            .expect("a transport error on candidate 1 must continue to candidate 2");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "completed");
    }

    #[tokio::test]
    async fn probe_status_port_requires_http_2xx_context() {
        assert!(!probe_status_port(0).await);

        // Raw TCP listener (accepts TCP without serving HTTP /api/context) must fail probe.
        let raw_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let raw_port = raw_tcp.local_addr().unwrap().port();
        let raw_accept = tokio::spawn(async move {
            let _ = raw_tcp.accept().await;
        });
        assert!(
            !probe_status_port(raw_port).await,
            "raw TCP listener without HTTP /api/context must not pass readiness probe"
        );
        raw_accept.abort();

        // Live StatusServer must pass readiness probe on /api/context.
        let (state, _guard) = tmp_state();
        let addr = StatusServer::new(&state).serve_ephemeral().await.unwrap();
        assert!(
            probe_status_port(addr.port()).await,
            "live StatusServer must pass HTTP /api/context readiness probe"
        );
    }

    #[tokio::test]
    async fn ensure_status_server_cleans_stale_status_port_and_finds_default_port() {
        let (state, _guard) = tmp_state();
        let live_addr = StatusServer::new(&state).serve_ephemeral().await.unwrap();
        let live_port = live_addr.port();

        // Write a stale port into this host's scope-stamped port file, pointing
        // at an unreachable port.
        let unused = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stale_port = unused.local_addr().unwrap().port();
        drop(unused);
        let port_file = status_port_file(&state);
        std::fs::write(&port_file, stale_port.to_string()).unwrap();

        ensure_status_server(&state, live_port).await;
        assert!(
            !port_file.exists(),
            "stale port file must be removed when configured default port is live"
        );
    }

    #[tokio::test]
    async fn probe_status_port_for_state_distinguishes_state_dirs() {
        let (state_a, _guard) = tmp_state();
        let (state_b, _guard) = tmp_state();
        let addr = StatusServer::new(&state_a).serve_ephemeral().await.unwrap();

        assert!(!probe_status_port_for_state(&state_a, 0).await);
        assert!(
            probe_status_port_for_state(&state_a, addr.port()).await,
            "probe_status_port_for_state must return true for matching StateDir"
        );
        assert!(
            !probe_status_port_for_state(&state_b, addr.port()).await,
            "probe_status_port_for_state must return false for a different StateDir"
        );
    }

    /// The disk-mirror poll wake path: a wait whose in-process registry never
    /// sees the terminal transition still wakes from the 500 ms disk poll when
    /// another instance writes the terminal record. The waiter's registry is
    /// a distinct clone that never loads the record into memory, so the wake
    /// can only come from `read_disk` inside `wait_for_terminal`.
    #[tokio::test]
    async fn wait_wakes_via_disk_mirror_poll() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();

        // Create the record through a throwaway registry. The completing
        // writer is a distinct registry instance, so its terminal broadcast
        // never reaches the server's registry: the waiter can only wake from
        // the disk-mirror poll inside `wait_for_terminal`.
        let writer = TaskRegistry::new(&state);
        let id = writer.create("cross instance", "/tmp", "sx").await.unwrap();

        let id2 = id.clone();
        let state2 = state.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            let w = TaskRegistry::new(&state2);
            let _ = w
                .transition(&id2, TaskStatus::Completed, Some("done elsewhere".into()))
                .await;
        });

        let (status, body) = http_get(&addr, &format!("/task/{id}/wait?timeout_s=5")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "completed");
        assert!(v.get("reason").is_none(), "completed wait must omit reason");
    }

    /// A corrupt task file on the wait path is a 400, never a 500 and never
    /// an endless poll.
    #[tokio::test]
    async fn wait_corrupt_file_returns_400() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();

        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(state.tasks().join("task_corrupt_wait.json"), "{ not json").unwrap();

        let (status, body) = http_get(&addr, "/task/task_corrupt_wait/wait?timeout_s=1").await;
        assert_eq!(status, 400, "malformed file must be 400, not 500");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(
            v["error"].as_str().unwrap().contains("malformed"),
            "error should name the problem: {body}"
        );
    }

    /// The status endpoint reconciles a dead-pid record found on disk (not
    /// in this process's memory) with the same one-probe-one-transition
    /// semantics as the in-memory path.
    #[tokio::test]
    async fn status_reconciles_dead_pid_from_disk() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();

        // Write an executing record with a dead local-scope pid directly to
        // disk, bypassing the registry's in-memory map entirely.
        let dead = dead_pid();
        let rec = serde_json::json!({
            "id": "disk_crash",
            "status": "executing",
            "prompt": "crashed",
            "cwd": "/tmp",
            "session_id": "sdc",
            "pid": dead,
            "pid_scope": crate::platform::host_scope(),
            "heartbeat": 0,
            "created_at": crate::platform::now_epoch_ms(),
        });
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(state.tasks().join("disk_crash.json"), rec.to_string()).unwrap();

        let (status, body) = http_get(&addr, "/task/disk_crash/status").await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["status"], "failed",
            "a dead-pid executing record must reconcile to failed: {body}"
        );
    }

    /// The CLI wait surfaces a corrupt task file as an error instead of
    /// polling forever.
    #[tokio::test]
    async fn run_wait_cli_corrupt_file_errors() {
        let (state, _guard) = tmp_state();
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(state.tasks().join("bad_cli.json"), "{ not json").unwrap();

        let err = run_wait_cli(&state, "bad_cli", 1, None)
            .await
            .expect_err("corrupt task file must surface an error");
        assert!(
            err.contains("malformed"),
            "error must name the problem: {err}"
        );
    }

    /// The CLI disk-fallback loop times out honestly: a task that never goes
    /// terminal yields the `timed_out` marker instead of blocking forever.
    #[tokio::test]
    async fn run_wait_cli_disk_fallback_times_out() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("never finishes", "/tmp", "s_to").await.unwrap();
        // Leave the task queued (non-terminal). A dark port forces the disk
        // fallback path; the 1 s timeout must then elapse.
        let output = run_wait_cli(&state, &id, 1, Some(59998)).await.unwrap();
        let v: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(v["status"], "executing");
        assert_eq!(v["timed_out"], true);
    }

    /// [`state_dirs_match`] comparison semantics: an empty report never
    /// matches, the exact root and trailing-slash variants match, and a
    /// different directory never matches.
    /// The wait long-poll wakes from the broadcast channel when the terminal
    /// transition happens in-process: a subscriber registered before the
    /// transition is woken immediately, not by the 500 ms disk poll.
    #[tokio::test]
    async fn wait_broadcast_wake_returns_terminal() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();

        let id = reg.create("broadcast wake", "/tmp", "sb").await.unwrap();
        let mut rx = reg.subscribe_terminal(&id).await;

        // The transition wakes the subscriber.
        let _ = reg
            .transition(&id, TaskStatus::Completed, Some("done".into()))
            .await
            .unwrap();
        let woke = tokio::time::timeout(Duration::from_millis(500), rx.recv()).await;
        assert!(
            matches!(woke, Ok(Ok(_))),
            "terminal transition must wake the subscriber"
        );

        // The waiter that re-reads after the wake sees the terminal record.
        let rec = reg.get(&id).await.expect("record must exist");
        assert!(rec.status.is_terminal());
    }

    /// The wait handler's disk-fallback terminal read: a task that reached a
    /// terminal state on disk between the in-memory check and the post-wait
    /// re-read is served from disk.
    #[tokio::test]
    async fn wait_serves_terminal_from_disk_after_wait() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        // Create the task, then complete it through a separate registry so
        // the server's in-memory map stays blind to the terminal state.
        let id = reg.create("disk terminal", "/tmp", "sdt").await.unwrap();
        let writer = TaskRegistry::new(&state);
        let _ = writer
            .transition(&id, TaskStatus::Completed, Some("via disk".into()))
            .await
            .unwrap();

        let (status, body) = http_get(&addr, &format!("/task/{id}/wait?timeout_s=2")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "completed");
        assert!(v.get("reason").is_none(), "completed wait must omit reason");
    }

    /// The status endpoint's in-memory terminal fast path: a task completed
    /// through the server's own registry is served without any disk read.
    #[tokio::test]
    async fn status_serves_terminal_from_memory() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        let id = reg.create("mem terminal", "/tmp", "sm").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Completed, Some("done".into()))
            .await
            .unwrap();

        let (status, body) = http_get(&addr, &format!("/task/{id}/status")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "completed");
        assert!(
            v.get("reason").is_none(),
            "completed status must omit reason"
        );
    }

    /// `boot_reap` reconciles orphaned tasks and stale slot leases under the
    /// `task_reap` lock, and is a no-op when another instance holds it.
    #[tokio::test]
    async fn boot_reap_reconciles_orphans_and_slots() {
        let (state, _guard) = tmp_state();

        // An executing task whose worker pid is dead: the boot reaper must
        // converge it to a terminal state.
        let reg = TaskRegistry::new(&state);
        let id = reg.create("crashed at boot", "/tmp", "sbr").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let dead = dead_pid();
        let _ = reg
            .update(&id, |r| {
                r.pid = Some(dead);
                r.pid_scope = Some(crate::platform::host_scope().to_string());
                // Age the heartbeat past the 60 s grace window: the disk
                // reaper only converges records whose worker has been quiet
                // long enough to rule out a slow cross-OS heartbeat.
                r.heartbeat = crate::platform::now_epoch_ms().saturating_sub(120_000);
            })
            .await
            .unwrap();

        // A stale slot lease owned by the dead pid.
        let slots = state.task_slots();
        std::fs::create_dir_all(&slots).unwrap();
        let slot = serde_json::json!({
            "tenant": dead,
            "task_id": id,
            "at": crate::platform::now_epoch_ms(),
        });
        std::fs::write(slots.join("slot_0.json"), slot.to_string()).unwrap();

        boot_reap(&state).await;

        match reg.read_disk(&id) {
            crate::task::registry::DiskRead::Ok(rec) => {
                assert!(
                    rec.status.is_terminal(),
                    "boot reaper must converge the orphan: {:?}",
                    rec.status
                );
            }
            other => panic!("record must be readable on disk: {other:?}"),
        }
        assert!(
            !slots.join("slot_0.json").exists(),
            "boot reaper must reclaim the dead owner's slot"
        );
    }

    /// `try_acquire_lock_with_retry` succeeds immediately when the lock is
    /// free and exhausts its retries when another live process holds it.
    #[tokio::test]
    async fn try_acquire_lock_with_retry_succeeds_and_exhausts() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);

        // Free lock: first attempt succeeds.
        assert!(server.try_acquire_lock_with_retry(0, 1).await);
        server.release_lock();

        // Held by this process: every retry fails, then false.
        assert!(server.try_acquire_lock());
        assert!(!server.try_acquire_lock_with_retry(2, 1).await);
        server.release_lock();
    }

    /// The wait handler's in-memory fast paths: an already-terminal record
    /// served from the registry's memory, and a non-terminal record with a
    /// dead local pid reconciled on the wait path (not the status path).
    #[tokio::test]
    async fn wait_fast_paths_memory_terminal_and_reconcile() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let reg = server.inner.registry.clone();
        let addr = server.serve_ephemeral().await.unwrap();

        // Memory-terminal fast path.
        let id_done = reg.create("done fast", "/tmp", "sdf").await.unwrap();
        let _ = reg
            .transition(&id_done, TaskStatus::Completed, Some("ok".into()))
            .await
            .unwrap();
        let (status, body) = http_get(&addr, &format!("/task/{id_done}/wait")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "completed");

        // Dead-pid reconcile fast path on the wait endpoint.
        let id_dead = reg.create("dead worker", "/tmp", "sdw").await.unwrap();
        let _ = reg
            .transition(&id_dead, TaskStatus::Executing, None)
            .await
            .unwrap();
        let dead = dead_pid();
        let _ = reg
            .update(&id_dead, |r| {
                r.pid = Some(dead);
                r.pid_scope = Some(crate::platform::host_scope().to_string());
            })
            .await
            .unwrap();
        let (status, body) = http_get(&addr, &format!("/task/{id_dead}/wait")).await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            v["status"], "failed",
            "wait must reconcile a dead-pid record immediately: {body}"
        );
    }

    /// The CLI disk-fallback loop reconciles a dead-pid record on its poll
    /// tick instead of waiting out the timeout.
    #[tokio::test]
    async fn run_wait_cli_disk_fallback_reconciles_dead_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("cli crash", "/tmp", "scc").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let dead = dead_pid();
        let _ = reg
            .update(&id, |r| {
                r.pid = Some(dead);
                r.pid_scope = Some(crate::platform::host_scope().to_string());
            })
            .await
            .unwrap();

        // A dark port forces the disk-fallback loop; the first poll tick must
        // reconcile the dead worker rather than time out.
        let output = run_wait_cli(&state, &id, 5, Some(59997)).await.unwrap();
        let v: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(v["status"], "failed");
        assert_eq!(v["reason"], "orphaned worker died");
    }

    /// A status server already listening on the configured port short-circuits
    /// `ensure_status_server`: no spawn, and the recorded port file is left
    /// untouched.
    #[tokio::test]
    async fn ensure_status_server_returns_when_port_already_live() {
        let (state, _guard) = tmp_state();
        let live = StatusServer::new(&state).serve_ephemeral().await.unwrap();
        let port = live.port();

        std::fs::create_dir_all(state.ports()).unwrap();
        std::fs::write(status_port_file(&state), port.to_string()).unwrap();

        ensure_status_server(&state, port).await;

        // The live server answers probes on the recorded port.
        assert!(probe_status_port_for_state(&state, port).await);
    }

    /// `probe_status_port_for_state` rejects a server that answers 2xx but
    /// reports a different state dir, and a non-JSON body.
    #[tokio::test]
    async fn probe_status_port_for_state_rejects_foreign_state() {
        // A server answering with a foreign stateDir must not match.
        let app = axum::Router::new().route(
            "/api/context",
            axum::routing::get(|| async move {
                (
                    axum::http::StatusCode::OK,
                    serde_json::json!({"stateDir": "/somewhere/else"}).to_string(),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let (state, _guard) = tmp_state();
        assert!(
            !probe_status_port_for_state(&state, addr.port()).await,
            "a foreign stateDir must not match"
        );
    }

    /// The status endpoint's disk-fallback branches: an unknown id is 404,
    /// and a non-terminal disk record with a live worker is served as-is.
    #[tokio::test]
    async fn status_disk_fallback_unknown_and_live() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();

        // Unknown id: 404.
        let (status, body) = http_get(&addr, "/task/no_such_task/status").await;
        assert_eq!(status, 404);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"], "task not found");

        // A queued record with no worker pid: served as-is from disk.
        std::fs::create_dir_all(state.tasks()).unwrap();
        let rec = serde_json::json!({
            "id": "disk_only",
            "status": "queued",
            "prompt": "p",
            "cwd": "/tmp",
            "session_id": "sdo",
            "created_at": crate::platform::now_epoch_ms(),
        });
        std::fs::write(state.tasks().join("disk_only.json"), rec.to_string()).unwrap();

        let (status, body) = http_get(&addr, "/task/disk_only/status").await;
        assert_eq!(status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "queued");
        assert_eq!(v["found"], true);
    }

    /// The wait handler's disk-fallback branches: an unknown id 404s and a
    /// corrupt file 400s, both without parking the caller.
    #[tokio::test]
    async fn wait_disk_fallback_unknown_and_corrupt() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();

        // Unknown id: 404.
        let (status, _) = http_get(&addr, "/task/definitely_missing/wait?timeout_s=1").await;
        assert_eq!(status, 404);

        // Corrupt file: 400.
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(state.tasks().join("wait_corrupt.json"), "{ broken").unwrap();
        let (status, body) = http_get(&addr, "/task/wait_corrupt/wait?timeout_s=1").await;
        assert_eq!(status, 400);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(v["error"].as_str().unwrap().contains("malformed"));
    }

    /// `state_dirs_match` normalizes trailing slashes and case on the
    /// non-canonical fallback path (a path that cannot be canonicalized).
    #[test]
    fn state_dirs_match_fallback_normalization() {
        // A path that does not exist cannot be canonicalized, forcing the
        // string-normalization fallback.
        let missing = std::path::Path::new("/nonexistent/castor/state/dir");
        assert!(state_dirs_match(missing, "/nonexistent/castor/state/dir/"));
        assert!(!state_dirs_match(missing, "/nonexistent/castor/other/dir"));
        // The empty report never matches even on the fallback path.
        assert!(!state_dirs_match(missing, ""));
    }

    #[test]
    fn state_dirs_match_normalizes_paths() {
        let (state, _guard) = tmp_state();
        let root = state.root();

        // Empty report never matches.
        assert!(!state_dirs_match(root, ""));

        // The exact root and a trailing-slash variant both match.
        assert!(state_dirs_match(root, &root.to_string_lossy()));
        let with_slash = format!("{}/", root.to_string_lossy().trim_end_matches('/'));
        assert!(state_dirs_match(root, &with_slash));

        // A different directory never matches.
        let other =
            std::env::temp_dir().join(format!("castor-wait-mismatch-{}", std::process::id()));
        assert!(!state_dirs_match(root, &other.to_string_lossy()));
    }

    /// A foreign-scope lockfile (stamped with another OS's pid namespace) is
    /// never probed and is treated as reclaimable — the same guarantee the
    /// `status` lock and the boot reaper rely on over a shared Windows/WSL
    /// state dir.
    #[test]
    fn foreign_scope_status_lock_is_reclaimable() {
        let (state, _guard) = tmp_state();
        let locks = Locks::from_state(&state);
        let path = locks.path("status");
        std::fs::create_dir_all(locks.dir()).unwrap();

        // A foreign-scope lockfile stamped with a local-looking pid must be
        // reclaimable: the pid names another namespace, so liveness is
        // unknown here and the lock is not considered held.
        let foreign = serde_json::json!({
            "pid": std::process::id(),
            "held_at": crate::platform::now_epoch_ms(),
            "ttl": 60_000,
            "scope": "foreign-os:test",
        })
        .to_string();
        std::fs::write(&path, foreign).unwrap();
        assert!(
            matches!(
                locks.acquire("status", 30_000).unwrap(),
                AcquireResult::Acquired
            ),
            "a foreign-scope lockfile must be reclaimable, never reported as held"
        );
        let _ = locks.release("status");
    }

    /// The configured port wins over a stale recorded port: `ensure_status_server`
    /// probes the configured port first, finds the live server for this state
    /// dir on it, and never lets the stale port file (pointing elsewhere) mask
    /// it. The CLI override path resolves the same way.
    #[tokio::test]
    async fn stale_port_file_does_not_shadow_configured_port() {
        let (state, _guard) = tmp_state();
        // A live server for this state dir on the configured port.
        let configured = StatusServer::new(&state).serve_ephemeral().await.unwrap();
        // A stale port file pointing at an unrelated (dead) port.
        let dead = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stale_port = dead.local_addr().unwrap().port();
        drop(dead);
        std::fs::create_dir_all(state.ports()).unwrap();
        std::fs::write(status_port_file(&state), stale_port.to_string()).unwrap();

        ensure_status_server(&state, configured.port()).await;

        // The configured port is honored: still answering for this state dir.
        assert!(
            probe_status_port_for_state(&state, configured.port()).await,
            "configured port must win over a stale recorded port"
        );
        // The stale record is discarded rather than left to shadow the
        // configured port on the next bring-up.
        assert!(
            !status_port_file(&state).exists(),
            "stale port file must be discarded when the configured port is live"
        );
        // And the CLI candidate walk anchors on the configured port.
        assert_eq!(
            status_port_candidates(configured.port()).first(),
            Some(&configured.port())
        );
    }

    /// `run_wait_cli` resolves its anchor port as: explicit override, then
    /// `CASTOR_PORT_STATUS`, then the recorded active port — never a stale
    /// recorded port shadowing an env-configured one.
    #[tokio::test]
    async fn wait_cli_anchor_prefers_env_over_stale_port_file() {
        let (state, _guard) = tmp_state();
        // Stale recorded port pointing nowhere.
        std::fs::create_dir_all(state.ports()).unwrap();
        std::fs::write(status_port_file(&state), "1").unwrap();

        let live = StatusServer::new(&state).serve_ephemeral().await.unwrap();
        let id = {
            let reg = TaskRegistry::new(&state);
            let id = reg.create("anchor", "/tmp", "s_anchor").await.unwrap();
            reg.transition(&id, TaskStatus::Completed, Some("done".into()))
                .await
                .unwrap();
            id
        };

        // The env-configured port anchors the walk; the wait completes through
        // the live server on that port despite the stale port file.
        // SAFETY: the test process is single-threaded for env access here; the
        // var is set and cleared within this test only.
        unsafe {
            std::env::set_var("CASTOR_PORT_STATUS", live.port().to_string());
        }
        let out = run_wait_cli(&state, &id, 5, None).await.unwrap();
        unsafe {
            std::env::remove_var("CASTOR_PORT_STATUS");
        }
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["status"], "completed");
    }

    /// The wait long-poll timeout is clamped to the 24 h ceiling: an absurd
    /// `timeout_s` can never pin the connection forever.
    #[tokio::test]
    async fn wait_timeout_is_clamped_to_ceiling() {
        let q = WaitQuery {
            timeout_s: u64::MAX,
        };
        assert_eq!(
            q.timeout(),
            std::time::Duration::from_secs(MAX_WAIT_TIMEOUT_S)
        );
        let q = WaitQuery { timeout_s: 60 };
        assert_eq!(q.timeout(), std::time::Duration::from_secs(60));
    }

    /// A cross-site browser request to `POST /tasks/cancel_all` (foreign
    /// `Sec-Fetch-Site` or non-loopback `Origin`) is rejected with 403, while
    /// same-origin/none fetch-site, loopback origins, and plain local CLI
    /// calls (no such headers) pass.
    #[tokio::test]
    async fn cancel_all_rejects_cross_site_requests() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();
        let client = reqwest::Client::new();
        let url = format!("http://{addr}/tasks/cancel_all");

        // Foreign Sec-Fetch-Site: 403.
        let res = client
            .post(&url)
            .header("sec-fetch-site", "cross-site")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 403, "cross-site fetch-site must be rejected");

        // Non-loopback Origin: 403.
        let res = client
            .post(&url)
            .header("origin", "https://evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 403, "non-loopback origin must be rejected");

        // Same-origin fetch-site: allowed.
        let res = client
            .post(&url)
            .header("sec-fetch-site", "same-origin")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);

        // None fetch-site (bookmarked/opener-less navigation): allowed.
        let res = client
            .post(&url)
            .header("sec-fetch-site", "none")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);

        // Loopback Origin: allowed.
        let res = client
            .post(&url)
            .header("origin", "http://127.0.0.1:9")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);

        // No security headers at all (CLI/curl): allowed.
        let res = client.post(&url).send().await.unwrap();
        assert_eq!(res.status(), 200);
    }

    /// The router rejects any request whose `Host` is not loopback
    /// (DNS-rebinding defense): a rebinding domain resolving to loopback is
    /// refused, while loopback hosts (with or without a port) pass.
    #[tokio::test]
    async fn router_rejects_non_loopback_host() {
        let (state, _guard) = tmp_state();
        let server = StatusServer::new(&state);
        let addr = server.serve_ephemeral().await.unwrap();
        let client = reqwest::Client::builder()
            .resolve(
                "evil.example",
                std::net::SocketAddr::from(([127, 0, 0, 1], 80)),
            )
            .build()
            .unwrap();

        // Rebinding Host: 403.
        let res = client
            .get(format!("http://evil.example:{}/api/context", addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 403, "non-loopback Host must be rejected");

        // Loopback Host with explicit port: allowed.
        let res = client
            .get(format!("http://127.0.0.1:{}/api/context", addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);

        // Loopback `localhost` Host: allowed.
        let res = client
            .get(format!("http://localhost:{}/api/context", addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);
    }
}
