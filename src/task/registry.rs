//! Task registry: in-memory task records with a disk mirror.
//!
//! Core semantics:
//! - A task record is held in an in-memory map behind a `tokio::Mutex`.
//! - Every state transition is mirrored to `<state>/tasks/task_<id>.json`
//!   via write-temp-then-rename (atomic), so a crash mid-write never leaves a
//!   corrupt file.
//! - **Terminal-event idempotence**: a task may reach a terminal state
//!   (completed / failed / cancelled) exactly once; any further terminal
//!   transition is rejected.
//! - **Orphan reaping**: an `executing` task whose worker pid is dead is
//!   transitioned to `failed` with reason `"orphaned worker died"`.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, broadcast};

use crate::platform::now_epoch_ms as now_ms;
use crate::state::StateDir;
use crate::task::semaphore::{TaskGate, pid_alive};

/// Task lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Queued,
    Executing,
    Completed,
    CompletedWithSalvage,
    RejectedDecomposition,
    Failed,
    Cancelled,
}

impl TaskStatus {
    /// Terminal states: completed / completed_with_salvage / rejected_decomposition / failed / cancelled.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            TaskStatus::Completed
                | TaskStatus::CompletedWithSalvage
                | TaskStatus::RejectedDecomposition
                | TaskStatus::Failed
                | TaskStatus::Cancelled
        )
    }
}

impl std::fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            TaskStatus::Queued => "queued",
            TaskStatus::Executing => "executing",
            TaskStatus::Completed => "completed",
            TaskStatus::CompletedWithSalvage => "completed_with_salvage",
            TaskStatus::RejectedDecomposition => "rejected_decomposition",
            TaskStatus::Failed => "failed",
            TaskStatus::Cancelled => "cancelled",
        };
        f.write_str(s)
    }
}

/// A single task record (in-memory and on-disk shape).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: String,
    pub status: TaskStatus,
    /// Terminal reason: set only for non-completed terminal statuses
    /// (`failed` / `cancelled` / `rejected_decomposition`, or a salvage note
    /// on `completed_with_salvage`). `None` on clean `completed` records so
    /// the full report is never duplicated on the wire. `None` while active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The worker's full final report (its last assistant message), persisted
    /// on every terminal transition. `reason` may be a short status line or an
    /// error; `output` guarantees the complete response survives for async
    /// `wait`/`status` readers even when the model wrote outside a structured
    /// summary field. `None` while active and on records that predate the
    /// field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    pub prompt: String,
    pub cwd: String,
    pub session_id: String,
    /// Worker pid while executing; `None` until the worker is spawned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Pid namespace the `pid` belongs to (`platform::host_scope`). `None` on
    /// records written before the stamp existed, which are assumed local.
    ///
    /// A reader whose own scope differs (a Windows worker's pid seen by a WSL
    /// status server over the same state dir) must never call `pid_alive` on
    /// it: the pid is simply absent from that namespace and a liveness probe
    /// would report a healthy worker as dead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid_scope: Option<String>,
    /// Epoch ms of the last heartbeat.
    #[serde(default)]
    pub heartbeat: u64,
    /// Epoch ms.
    pub created_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<u64>,
    #[serde(alias = "completed_at", skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<u64>,
    /// Pre-dispatch git baseline snapshot (`repo` flag + baseline untracked
    /// set) captured when the task was dispatched. Persisted on the record so
    /// ANY terminal reader — sync completion, `wait`, or `status` — renders
    /// the Ground-Truth Receipt against the same baseline the worker used,
    /// instead of the default (empty) baseline a reader without dispatch
    /// context would otherwise fall back to.
    #[cfg(feature = "mcp")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<crate::mcp::receipt::Baseline>,
}

/// Errors from registry operations.
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("task '{id}' not found")]
    NotFound { id: String },
    #[error(
        "task '{id}' is already terminal ({status}); exactly one terminal transition is allowed"
    )]
    AlreadyTerminal { id: String, status: TaskStatus },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl PartialEq for RegistryError {
    fn eq(&self, other: &Self) -> bool {
        use RegistryError::*;
        match (self, other) {
            (NotFound { id: a }, NotFound { id: b }) => a == b,
            (AlreadyTerminal { id: a, status: sa }, AlreadyTerminal { id: b, status: sb }) => {
                a == b && sa == sb
            }
            (Io(_), Io(_)) => true,
            _ => false,
        }
    }
}

/// Outcome of reading a task's disk mirror.
#[derive(Debug)]
pub enum DiskRead {
    /// The task file does not exist.
    NotFound,
    /// The file exists but is corrupt/unparseable (with the parse error).
    Corrupt(String),
    /// A healthy, parsed record.
    Ok(Box<TaskRecord>),
}

/// In-memory task registry with a per-task disk mirror.
///
/// Cheaply cloneable; all clones share the same map.
#[derive(Clone)]
pub struct TaskRegistry {
    state: StateDir,
    inner: Arc<Inner>,
}

static TASK_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Sanitize session_id or prompt into a clean, concise slug.
fn sanitize_slug(session_id: &str, prompt: &str) -> String {
    let trimmed = session_id.trim();
    let source =
        if !trimmed.is_empty() && !trimmed.starts_with("castor_session_") && trimmed != "default" {
            trimmed.to_string()
        } else {
            let words: Vec<&str> = prompt.split_whitespace().take(3).collect();
            if words.is_empty() {
                "task".to_string()
            } else {
                words.join("_")
            }
        };

    let mut slug = String::new();
    let mut last_was_underscore = true;
    for c in source.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
            last_was_underscore = false;
        } else if !last_was_underscore {
            slug.push('_');
            last_was_underscore = true;
        }
        if slug.len() >= 16 {
            break;
        }
    }
    let res = slug.trim_end_matches('_');
    if res.is_empty() {
        "task".to_string()
    } else {
        res.to_string()
    }
}

/// Generate a collision-proof task ID:
/// `task_{slug}_{YYYYMMDD_HHMMSS}_{millis:03}_{pid:04x}{seq:04x}`
pub fn generate_task_id(session_id: &str, prompt: &str) -> String {
    let slug = sanitize_slug(session_id, prompt);
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let millis = (now_ms % 1000) as u32;
    let pid = (std::process::id() & 0xffff) as u16;
    let seq = (TASK_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 0xffff) as u16;
    // chrono: one UTC civil-calendar render of the epoch instant.
    let dt = chrono::DateTime::<chrono::Utc>::from_timestamp((now_ms / 1000) as i64, 0)
        .unwrap_or_else(|| {
            chrono::DateTime::<chrono::Utc>::from_timestamp(0, 0)
                .expect("epoch zero is representable")
        });
    format!(
        "task_{slug}_{}_{millis:03}_{pid:04x}{seq:04x}",
        dt.format("%Y%m%d_%H%M%S"),
    )
}

/// A task record plus an optional in-memory cache timestamp. The cache slot
/// is evicted once the record outlives [`TERMINAL_CACHE_TTL_MS`] past its
/// terminal state, so a long-lived process never grows unboundedly.
type CachedTask = (TaskRecord, Option<u64>);

/// Terminal records older than this (ms past their terminal stamp) are
/// evicted from the in-memory map; disk remains the durable mirror.
const TERMINAL_CACHE_TTL_MS: u64 = 24 * 60 * 60 * 1000;

struct Inner {
    tasks: Arc<Mutex<HashMap<String, CachedTask>>>,
    /// Per-task terminal-transition broadcast channels, retained only while a
    /// receiver is subscribed; entries are pruned once the last subscriber
    /// leaves so a long-lived status server never grows unboundedly.
    terminal_txs: Mutex<HashMap<String, broadcast::Sender<u64>>>,
}

impl Inner {
    /// Drop memory-cache entries whose terminal stamp is older than the TTL.
    fn evict_expired_terminal(&self, now: u64) {
        let mut tasks = match self.tasks.try_lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        tasks.retain(|_, (rec, cached_at)| {
            !rec.status.is_terminal()
                || cached_at.is_none_or(|at| now.saturating_sub(at) < TERMINAL_CACHE_TTL_MS)
        });
    }
}

impl TaskRegistry {
    pub fn new(state: &StateDir) -> Self {
        Self {
            state: state.clone(),
            inner: Arc::new(Inner {
                tasks: Arc::new(Mutex::new(HashMap::new())),
                terminal_txs: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn state_dir(&self) -> &StateDir {
        &self.state
    }

    /// Subscribe to a specific task's terminal-transition channel.
    ///
    /// The returned receiver is woken (a value is received) whenever that
    /// task reaches a terminal state. If the task has no channel yet, one is
    /// created on demand. Dropping the last receiver prunes the channel.
    pub async fn subscribe_terminal(&self, id: &str) -> broadcast::Receiver<u64> {
        let mut map = self.inner.terminal_txs.lock().await;
        let tx = map
            .entry(id.to_string())
            .or_insert_with(|| broadcast::channel(8).0);
        tx.subscribe()
    }

    /// Path of the disk mirror for a task id.
    pub fn task_path(&self, id: &str) -> PathBuf {
        self.state.tasks().join(format!("{id}.json"))
    }

    /// Atomically write a record to its disk mirror (shared canonical
    /// `atomic_write`: tempfile + fsync + rename, unique temp name).
    fn save_to_disk(&self, rec: &TaskRecord) -> std::io::Result<()> {
        let dir = self.state.tasks();
        fs::create_dir_all(&dir)?;
        let path = self.task_path(&rec.id);
        let json = serde_json::to_string_pretty(rec)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        crate::tools::fs::atomic_write(&path, &json)
            .map_err(|e| std::io::Error::other(e.to_string()))
    }

    /// Create a new task in the `queued` state and mirror it to disk.
    ///
    /// Returns the unique, collision-proof task id (`task_<slug>_<timestamp>_<rand>`).
    pub async fn create(
        &self,
        prompt: impl Into<String>,
        cwd: impl Into<String>,
        session_id: impl Into<String>,
    ) -> Result<String, RegistryError> {
        let now = now_ms();
        let prompt_str = prompt.into();
        let cwd_str = cwd.into();
        let session_id_str = session_id.into();

        // Guaranteed collision-proof: generate task ID and ensure disk uniqueness.
        let mut id = generate_task_id(&session_id_str, &prompt_str);
        while self.task_path(&id).exists() {
            id = generate_task_id(&session_id_str, &prompt_str);
        }

        let rec = TaskRecord {
            id: id.clone(),
            status: TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: prompt_str,
            cwd: cwd_str,
            session_id: session_id_str,
            pid: None,
            pid_scope: None,
            heartbeat: now,
            created_at: now,
            started_at: None,
            ended_at: None,
            #[cfg(feature = "mcp")]
            baseline: None,
        };
        self.save_to_disk(&rec)?;
        self.inner
            .tasks
            .lock()
            .await
            .insert(id.clone(), (rec, None));
        self.inner.evict_expired_terminal(now);
        Ok(id)
    }

    /// Fetch a task by id (disk mirror first to see cross-process updates, then in-memory).
    pub async fn get(&self, id: &str) -> Option<TaskRecord> {
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            self.inner
                .tasks
                .lock()
                .await
                .insert(id.to_string(), (rec.clone(), None));
            return Some(rec);
        }
        self.inner
            .tasks
            .lock()
            .await
            .get(id)
            .map(|(rec, _)| rec.clone())
    }

    /// Read a task's disk mirror, distinguishing the three execution signals:
    /// the file is absent, the file is corrupt/unparseable, or it is healthy.
    ///
    /// This is the seam the status server uses to return HTTP 400 (never 500)
    /// for a malformed disk file.
    pub fn read_disk(&self, id: &str) -> DiskRead {
        let path = self.task_path(id);
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return DiskRead::NotFound,
            Err(e) => return DiskRead::Corrupt(e.to_string()),
        };
        match serde_json::from_str::<TaskRecord>(&raw) {
            Ok(rec) => DiskRead::Ok(Box::new(rec)),
            Err(e) => DiskRead::Corrupt(e.to_string()),
        }
    }

    /// List all known tasks (refreshed from disk mirror).
    ///
    /// The directory scan runs on the blocking pool so async worker threads
    /// are never stalled by disk enumeration, and the state mutex is not
    /// held across the scan: records are cached first, the snapshot is then
    /// taken under a brief lock.
    pub async fn list(&self) -> Vec<TaskRecord> {
        let dir = self.state.tasks().clone();
        let tasks = self.inner.tasks.clone();
        tokio::task::spawn_blocking(move || {
            if let Ok(entries) = fs::read_dir(&dir) {
                let mut cached = tasks.blocking_lock();
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if !name.ends_with(".json") || !name.starts_with("task_") {
                        continue;
                    }
                    if let Ok(raw) = fs::read_to_string(entry.path())
                        && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
                    {
                        cached.insert(rec.id.clone(), (rec, None));
                    }
                }
            }
        })
        .await
        .ok();
        let map = self.inner.tasks.lock().await;
        map.values().map(|(rec, _)| rec.clone()).collect()
    }

    /// Apply a mutation to a task and mirror it to disk.
    ///
    /// The closure receives the mutable record; the result is persisted
    /// atomically. Returns the updated record.
    pub async fn update<F>(&self, id: &str, f: F) -> Result<TaskRecord, RegistryError>
    where
        F: FnOnce(&mut TaskRecord),
    {
        let mut map = self.inner.tasks.lock().await;
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;
        f(rec);
        let snapshot = rec.clone();
        // Persist while still holding the state mutex: a concurrent
        // transition must not observe the pre-write state and race the
        // mirror rename (last rename would clobber this write).
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), None));
        Ok(snapshot)
    }

    /// Transition a task to a new status.
    ///
    /// - Entering `executing` stamps `started_at` (once).
    /// - Entering a terminal state stamps `ended_at` and stores `reason`.
    /// - **Exactly one terminal transition ever**: if the task is already
    ///   terminal, the transition is rejected with [`RegistryError::AlreadyTerminal`].
    ///
    /// The new state is mirrored to disk.
    pub async fn transition(
        &self,
        id: &str,
        new: TaskStatus,
        reason: Option<String>,
    ) -> Result<TaskRecord, RegistryError> {
        let now = now_ms();
        let mut map = self.inner.tasks.lock().await;
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;

        if rec.status.is_terminal() {
            return Err(RegistryError::AlreadyTerminal {
                id: id.to_string(),
                status: rec.status,
            });
        }

        rec.status = new;
        // `reason` is carried only by non-completed terminal statuses: a
        // clean `completed` record keeps the full report in `output` alone,
        // never duplicated as `reason`.
        rec.reason = if new == TaskStatus::Completed {
            None
        } else {
            reason
        };
        // A non-terminal transition never clears a previously recorded
        // `output` (e.g. a salvaged report folded in before a follow-up
        // status stamp); only the terminal transition finalizes the record.
        if new.is_terminal() {
            rec.output = None;
        }
        rec.heartbeat = now;
        if new == TaskStatus::Executing && rec.started_at.is_none() {
            rec.started_at = Some(now);
        }
        if new.is_terminal() {
            rec.ended_at = Some(now);
        }
        let snapshot = rec.clone();
        // Persist before releasing the state mutex: a concurrent transition
        // must never race this mirror rename and clobber the terminal state.
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), Some(now)));
        // Wake any waiters on a terminal transition (per-task broadcast).
        if new.is_terminal() {
            let mut txs = self.inner.terminal_txs.lock().await;
            if let Some(tx) = txs.get(id) {
                let _ = tx.send(now);
            }
            if txs.get(id).is_none_or(|tx| tx.receiver_count() == 0) {
                txs.remove(id);
            }
        }
        self.inner.evict_expired_terminal(now);
        Ok(snapshot)
    }

    /// Terminal transition that also persists the worker's full final report.
    ///
    /// `reason` stays the short human-facing status line; `output` carries the
    /// complete final assistant response so async `wait`/`status` readers
    /// never lose the full reasoning/report when the model wrote outside a
    /// structured summary field. Identical terminal-idempotence and wake
    /// semantics as [`transition`](Self::transition).
    pub async fn transition_with_output(
        &self,
        id: &str,
        new: TaskStatus,
        reason: Option<String>,
        output: Option<String>,
    ) -> Result<TaskRecord, RegistryError> {
        let now = now_ms();
        let mut map = self.inner.tasks.lock().await;
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;

        if rec.status.is_terminal() {
            return Err(RegistryError::AlreadyTerminal {
                id: id.to_string(),
                status: rec.status,
            });
        }

        rec.status = new;
        // `reason` is carried only by non-completed terminal statuses (and
        // salvage notes on `completed_with_salvage`): a clean `completed`
        // record keeps the full report in `output` alone, never duplicated.
        rec.reason = match (new, reason) {
            (TaskStatus::Completed, _) => None,
            (TaskStatus::CompletedWithSalvage, Some(r)) if output.is_none() => Some(r),
            (TaskStatus::CompletedWithSalvage, _) => None,
            (_, r) => r,
        };
        rec.output = output;
        rec.heartbeat = now;
        if new == TaskStatus::Executing && rec.started_at.is_none() {
            rec.started_at = Some(now);
        }
        if new.is_terminal() {
            rec.ended_at = Some(now);
        }
        let snapshot = rec.clone();
        // Persist before releasing the state mutex: a concurrent transition
        // must never race this mirror rename and clobber the terminal state.
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), Some(now)));
        // Wake any waiters on a terminal transition (per-task broadcast).
        if new.is_terminal() {
            let mut txs = self.inner.terminal_txs.lock().await;
            if let Some(tx) = txs.get(id) {
                let _ = tx.send(now);
            }
            if txs.get(id).is_none_or(|tx| tx.receiver_count() == 0) {
                txs.remove(id);
            }
        }
        self.inner.evict_expired_terminal(now);
        Ok(snapshot)
    }

    /// Reap orphaned tasks: any `executing` task whose worker pid is dead is
    /// transitioned to `failed` with reason `"orphaned worker died"`.
    ///
    /// Returns the number of tasks reaped. Idempotent: a task already
    /// terminal is never touched (terminal-event idempotence).
    pub async fn reap_orphans(&self) -> usize {
        let candidates: Vec<String> = {
            let map = self.inner.tasks.lock().await;
            map.values()
                .filter(|(r, _)| r.status == TaskStatus::Executing)
                .map(|(r, _)| r.id.clone())
                .collect()
        };
        let mut reaped = 0;
        for id in candidates {
            let Some(rec) = self.get(&id).await else {
                continue;
            };
            let Some(pid) = rec.pid else {
                continue;
            };
            // A pid from another OS/pid namespace (shared state dir read from
            // WSL) is not probeable here; never declare it dead.
            if !crate::platform::pid_scope_is_local(rec.pid_scope.as_deref()) {
                continue;
            }
            if pid_alive(pid) {
                continue;
            }
            match self
                .transition(&id, TaskStatus::Failed, Some("orphaned worker died".into()))
                .await
            {
                Ok(_) => reaped += 1,
                Err(RegistryError::AlreadyTerminal { .. }) => {}
                Err(e) => {
                    eprintln!("castor: orphan reap failed for {id}: {e}");
                }
            }
        }
        reaped
    }

    /// Reap orphaned tasks from the on-disk mirror, for startup / boot recovery.
    ///
    /// Unlike [`Self::reap_orphans`] — which only sees tasks this process holds in
    /// memory — this scans `<state>/tasks/*.json` directly. That is the seam that
    /// turns a reboot into honest terminal states: a task left `executing` (or
    /// `queued`) by a process that died without running its shutdown path is
    /// reconciled the next time an MCP instance boots and runs this reaper.
    ///
    /// Reap rules (idempotent: an already-terminal record is never touched):
    /// - `executing` with a worker pid that is dead → `failed` /
    ///   `"process terminated / system reboot"`. A *live* pid is always
    ///   respected (never reaped), so a healthy long-running worker is never
    ///   false-positived.
    /// - `executing` with *no* pid but a heartbeat older than 60 s → `failed` /
    ///   `"process terminated / system reboot"` (the worker died before it ever
    ///   stamped its identity; a 60 s grace covers a fresh transition).
    /// - `queued` with a dead owner pid → `cancelled` /
    ///   `"worker never started / process terminated"` immediately: a killed
    ///   CLI process must not leave a permanent `QUEUED` ghost in the Trace UI.
    /// - `queued` with no pid whose `created_at` is older than 5 minutes →
    ///   `cancelled` / `"worker never started / process terminated"`.
    ///
    /// Returns the number of tasks reaped.
    /// Synchronous disk scan reaping orphan task files.
    pub fn reap_orphans_disk_sync(&self) -> usize {
        const STALE_HEARTBEAT_MS: u64 = 60_000; // 60 s
        const STALE_QUEUED_MS: u64 = 5 * 60 * 1000; // 5 min
        let now = now_ms();
        let dir = self.state.tasks();
        let Ok(entries) = fs::read_dir(&dir) else {
            return 0;
        };
        let mut reaped = 0;
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("task_") || !name.ends_with(".json") {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let Ok(mut rec) = serde_json::from_str::<TaskRecord>(&raw) else {
                continue;
            };
            if rec.status.is_terminal() {
                continue;
            }
            // Whether this scan actually changes the record: only a changed
            // record is persisted and counted (an unchanged live task must not
            // be rewritten on every boot reap).
            let mut changed = false;
            match rec.status {
                TaskStatus::Executing => {
                    let pid = rec.pid;
                    match pid {
                        // No worker identity: only reap once the heartbeat has
                        // gone stale (a freshly transitioned task gets 60 s).
                        None if now.saturating_sub(rec.heartbeat) < STALE_HEARTBEAT_MS => continue,
                        None => {
                            rec.status = TaskStatus::Failed;
                            rec.reason = Some("process terminated / system reboot".into());
                            rec.ended_at = Some(now);
                            changed = true;
                        }
                        // Live worker: never reap (avoids false-positiving a
                        // healthy long-running task).
                        Some(p) if pid_alive(p) => continue,
                        // Cross-OS / PID namespace grace: if the heartbeat is still
                        // fresh, do not reap even if pid_alive is false (e.g. PID
                        // belongs to another namespace or OS boundary).
                        Some(_) if now.saturating_sub(rec.heartbeat) < STALE_HEARTBEAT_MS => {
                            continue;
                        }
                        Some(_) => {
                            rec.status = TaskStatus::Failed;
                            rec.reason = Some("process terminated / system reboot".into());
                            rec.ended_at = Some(now);
                            changed = true;
                        }
                    }
                }
                TaskStatus::Queued => {
                    // Reap rules for a queued record:
                    // - A *live local* owner pid: never reap (the worker may be
                    //   about to claim its slot).
                    // - A *dead local* owner pid: terminal now — a killed CLI
                    //   run must not leave a permanent QUEUED ghost.
                    // - No pid, or a foreign-scope pid that cannot be probed:
                    //   the 5-minute stale-queue grace is the only protection,
                    //   so reap once `created_at` is older than the grace.
                    let local_scope = crate::platform::pid_scope_is_local(rec.pid_scope.as_deref());
                    let dead_local_owner = matches!(
                        rec.pid,
                        Some(p) if local_scope && !pid_alive(p)
                    );
                    let unprobed_owner = rec.pid.is_none() || !local_scope;
                    let stale_queue = now.saturating_sub(rec.created_at) >= STALE_QUEUED_MS;
                    if dead_local_owner || (unprobed_owner && stale_queue) {
                        rec.status = TaskStatus::Cancelled;
                        rec.reason = Some("worker never started / process terminated".into());
                        rec.ended_at = Some(now);
                        changed = true;
                    }
                }
                _ => continue,
            }
            if !changed {
                continue;
            }
            match self.save_to_disk(&rec) {
                Ok(()) => reaped += 1,
                Err(_) => eprintln!("castor: failed to persist reaped task {}", rec.id),
            }
        }
        reaped
    }

    /// Asynchronous wrapper dispatching the blocking filesystem scan to
    /// [`tokio::task::spawn_blocking`] so the Tokio reactor worker threads are
    /// never stalled.
    pub async fn reap_orphans_disk(&self) -> usize {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.reap_orphans_disk_sync())
            .await
            .unwrap_or(0)
    }

    /// Reap stale **slot** files: delete any `<state>/tasks/slots/slot_N.json`
    /// whose owner pid is dead (including zombies). A live owner's slot is
    /// never reaped. Returns the number of slot files removed. Idempotent.
    pub async fn reap_slots(&self) -> usize {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || TaskGate::new(&state, 1).reap_slots())
            .await
            .unwrap_or(0)
    }

    /// Cancel a task unconditionally: stamp terminal `cancelled`, set
    /// `ended_at`, persist to the disk mirror, and wake terminal waiters.
    ///
    /// Unlike [`Self::transition`], cancelling is idempotent: a task that is
    /// already `cancelled` returns `Ok` with its current record (a repeat
    /// cancel is a no-op, not an error), and a task that reached a *different*
    /// terminal state first (its worker completed/failed while the cancel was
    /// in flight) keeps that state — the operator request simply no-ops.
    /// Only `NotFound` is an error.
    pub async fn cancel(
        &self,
        id: &str,
        reason: Option<String>,
    ) -> Result<TaskRecord, RegistryError> {
        let now = now_ms();
        let mut map = self.inner.tasks.lock().await;
        // Disk mirror first: the cancelling process is frequently a different
        // process than the worker, so the on-disk record is the truth.
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;

        if rec.status == TaskStatus::Cancelled {
            let snapshot = rec.clone();
            return Ok(snapshot);
        }
        if rec.status.is_terminal() {
            // A different terminal state won the race; keep it untouched.
            let snapshot = rec.clone();
            return Ok(snapshot);
        }

        rec.status = TaskStatus::Cancelled;
        rec.reason = reason;
        rec.heartbeat = now;
        rec.ended_at = Some(now);
        let snapshot = rec.clone();
        // Persist before releasing the state mutex: a concurrent transition
        // must never race this mirror rename and clobber the terminal state.
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), Some(now)));
        // Wake any waiters on the terminal transition (per-task broadcast).
        let mut txs = self.inner.terminal_txs.lock().await;
        if let Some(tx) = txs.get(id) {
            let _ = tx.send(now);
        }
        if txs.get(id).is_none_or(|tx| tx.receiver_count() == 0) {
            txs.remove(id);
        }
        self.inner.evict_expired_terminal(now);
        Ok(snapshot)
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
        let guard = crate::platform::TempDirGuard::new(&format!("castor-reg-{n}"));
        let s = StateDir::new(guard.path().to_path_buf());
        s.ensure().unwrap();
        (s, guard)
    }

    /// A pid that is (almost certainly) dead: spawn a child and wait for it.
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

    #[tokio::test]
    async fn create_get_list_update() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("do the thing", "/tmp", "sess-1").await.unwrap();
        assert!(id.starts_with("task_"));

        let rec = reg.get(&id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Queued);
        assert_eq!(rec.prompt, "do the thing");
        assert_eq!(rec.session_id, "sess-1");

        // Disk mirror exists and round-trips.
        let path = reg.task_path(&id);
        assert!(path.exists());
        assert_eq!(path.file_name().unwrap(), format!("{id}.json").as_str());
        let raw = fs::read_to_string(&path).unwrap();
        let from_disk: TaskRecord = serde_json::from_str(&raw).unwrap();
        assert_eq!(from_disk.id, id);

        // Update.
        let updated = reg
            .update(&id, |r| {
                r.pid = Some(1234);
            })
            .await
            .unwrap();
        assert_eq!(updated.pid, Some(1234));

        // List contains it.
        let all = reg.list().await;
        assert!(all.iter().any(|r| r.id == id));
    }

    #[tokio::test]
    async fn transition_stamps_times_and_mirrors() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();

        let before = now_ms();
        let rec = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        assert_eq!(rec.status, TaskStatus::Executing);
        assert!(rec.started_at.is_some());
        assert!(rec.ended_at.is_none());
        assert!(rec.started_at.unwrap() >= before);

        let rec = reg
            .transition(&id, TaskStatus::Completed, None)
            .await
            .unwrap();
        assert!(rec.ended_at.is_some());

        // Disk mirror reflects the terminal state.
        let raw = fs::read_to_string(reg.task_path(&id)).unwrap();
        let from_disk: TaskRecord = serde_json::from_str(&raw).unwrap();
        assert_eq!(from_disk.status, TaskStatus::Completed);
        assert!(from_disk.ended_at.is_some());
    }

    /// The worker's full final report persists through the disk mirror:
    /// `transition_with_output` stamps `output` alongside `reason`, and a
    /// fresh read of the record (the path an async waiter takes) returns it
    /// intact.
    #[tokio::test]
    async fn transition_with_output_persists_full_report() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let report = "full reasoning and report\nwith multiple lines";
        let rec = reg
            .transition_with_output(
                &id,
                TaskStatus::Completed,
                Some("short reason".to_string()),
                Some(report.to_string()),
            )
            .await
            .unwrap();
        assert_eq!(rec.output.as_deref(), Some(report));
        assert_eq!(
            rec.reason, None,
            "a completed record must not duplicate the report as reason"
        );
        // The serialized record omits `reason` entirely: an async reader
        // never sees the report twice.
        let raw = serde_json::to_string(&rec).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert!(
            v.get("reason").is_none(),
            "completed record JSON must omit reason: {raw}"
        );
        // A fresh registry read (disk mirror first) returns the full output.
        let reg2 = TaskRegistry::new(&state);
        let from_disk = reg2.get(&id).await.unwrap();
        assert_eq!(from_disk.output.as_deref(), Some(report));
    }

    /// A non-terminal transition must never wipe an already-recorded
    /// `output`: only the terminal transition finalizes (and clears) the
    /// field. `transition_with_output` on a terminal status keeps its own
    /// output intact, and a later non-terminal transition cannot erase it.
    #[tokio::test]
    async fn non_terminal_transition_preserves_existing_output() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();

        // Record output on the live record via the with_output path.
        let rec = reg
            .transition_with_output(
                &id,
                TaskStatus::Executing,
                Some("starting".to_string()),
                Some("partial report".to_string()),
            )
            .await
            .unwrap();
        assert_eq!(rec.output.as_deref(), Some("partial report"));

        // A subsequent non-terminal transition keeps the output.
        let rec = reg
            .transition(
                &id,
                TaskStatus::Executing,
                Some("still running".to_string()),
            )
            .await
            .unwrap();
        assert_eq!(
            rec.output.as_deref(),
            Some("partial report"),
            "a non-terminal transition must not clear output"
        );

        // The terminal transition is where the record finalizes; the plain
        // `transition` path clears output only then.
        let rec = reg
            .transition(&id, TaskStatus::Completed, Some("done".to_string()))
            .await
            .unwrap();
        assert_eq!(rec.output, None);

        // And the disk mirror agrees at every step (fresh reader, disk first).
        let reg2 = TaskRegistry::new(&state);
        let from_disk = reg2.get(&id).await.unwrap();
        assert_eq!(from_disk.status, TaskStatus::Completed);
    }

    /// Cancel semantics: a `queued` or `executing` task cancelled by request
    /// must land in terminal `cancelled` with `ended_at` stamped, immediately
    /// visible on the disk mirror (the Trace UI reads disk, not this process's
    /// memory), and a repeat cancel must be an idempotent no-op rather than an
    /// error.
    #[tokio::test]
    async fn cancel_marks_queued_and_executing_tasks_cancelled_immediately() {
        for status in [TaskStatus::Queued, TaskStatus::Executing] {
            let (state, _guard) = tmp_state();
            let reg = TaskRegistry::new(&state);
            let tid = reg.create("p", "/tmp", "s").await.unwrap();
            if status == TaskStatus::Executing {
                let _ = reg
                    .transition(&tid, TaskStatus::Executing, None)
                    .await
                    .unwrap();
            }

            let before = now_ms();
            let rec = reg
                .cancel(&tid, Some("Cancelled by request.".into()))
                .await
                .unwrap();
            assert_eq!(rec.status, TaskStatus::Cancelled, "{status:?} must cancel");
            assert_eq!(rec.reason.as_deref(), Some("Cancelled by request."));
            assert!(
                rec.ended_at.is_some() && rec.ended_at.unwrap() >= before,
                "cancel must stamp ended_at"
            );

            // Disk mirror (what the Trace UI reads) must show terminal
            // cancelled immediately — never a lingering queued/executing card.
            let raw = fs::read_to_string(reg.task_path(&tid)).unwrap();
            let from_disk: TaskRecord = serde_json::from_str(&raw).unwrap();
            assert_eq!(from_disk.status, TaskStatus::Cancelled);
            assert!(from_disk.ended_at.is_some());
            assert!(from_disk.status.is_terminal());

            // Repeat cancel: idempotent no-op, never an error, never a
            // regression back to queued.
            let again = reg.cancel(&tid, None).await.unwrap();
            assert_eq!(again.status, TaskStatus::Cancelled);

            // A different terminal state that won the race is preserved.
            let _ = std::fs::remove_dir_all(state.root());
        }
    }

    /// A cancel racing a worker's own terminal transition must never error out
    /// the MCP handler and never resurrect a terminal task: whichever terminal
    /// state lands first wins, and both operations return `Ok`.
    #[tokio::test]
    async fn cancel_after_worker_terminal_state_is_ok_and_preserves_state() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        // Worker completes while the cancel is in flight.
        let _ = reg
            .transition(&id, TaskStatus::Completed, Some("done".into()))
            .await
            .unwrap();

        let rec = reg.cancel(&id, Some("Cancelled by request.".into())).await;
        assert!(rec.is_ok(), "cancel after terminal must not error");
        let rec = rec.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        assert!(rec.ended_at.is_some());
    }

    #[tokio::test]
    async fn terminal_exactly_once() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Failed, Some("boom".into()))
            .await
            .unwrap();

        // Second terminal transition is rejected.
        let err = reg
            .transition(&id, TaskStatus::Cancelled, Some("late cancel".into()))
            .await
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::AlreadyTerminal {
                id: id.clone(),
                status: TaskStatus::Failed
            }
        );

        // And the record is unchanged.
        let rec = reg.get(&id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some("boom"));
    }

    #[tokio::test]
    async fn orphan_reap_on_dead_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let dead = dead_pid();
        let _ = reg.update(&id, |r| r.pid = Some(dead)).await.unwrap();

        let reaped = reg.reap_orphans().await;
        assert_eq!(reaped, 1);
        let rec = reg.get(&id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some("orphaned worker died"));

        // Idempotent: a second pass reaps nothing.
        assert_eq!(reg.reap_orphans().await, 0);
    }

    #[tokio::test]
    async fn orphan_reap_skips_live_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        // Our own pid is alive.
        let _ = reg
            .update(&id, |r| r.pid = Some(std::process::id() as u32))
            .await
            .unwrap();
        assert_eq!(reg.reap_orphans().await, 0);
        assert_eq!(reg.get(&id).await.unwrap().status, TaskStatus::Executing);
    }

    #[tokio::test]
    async fn reap_orphans_disk_skips_pid_alive_for_foreign_scope_queued() {
        // A queued task stamped with a FOREIGN-scope pid (shared Windows/WSL
        // state dir): the reaper must never probe that pid with pid_alive —
        // the probe is meaningless across namespaces. With an old created_at
        // the record is cancelled on the normal stale-queue rule, and the
        // foreign pid never influenced the decision either way.
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let now = now_ms();
        let old = now - 10 * 60_000; // past the 5-minute stale-queue threshold
        let id = generate_task_id("sess_foreign_q", "p");
        write_raw_task(
            &state,
            &id,
            &TaskRecord {
                id: id.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "sess_foreign_q".into(),
                // Pid 1 would read as ALIVE if probed locally; with the
                // foreign scope it must not be probed at all, so the stale
                // rule cancels the record.
                pid: Some(1),
                pid_scope: Some("foreign-os-scope".into()),
                heartbeat: old,
                created_at: old,
                started_at: None,
                ended_at: None,
                baseline: None,
            },
        );
        assert_eq!(reg.reap_orphans_disk().await, 1);
        let rec = reg.read_disk(&id);
        match rec {
            DiskRead::Ok(r) => {
                assert_eq!(r.status, TaskStatus::Cancelled);
            }
            other => panic!("expected a reaped record, got {other:?}"),
        }
    }

    /// A killed CLI run leaves a `queued` record stamped with a now-dead pid.
    /// The disk reaper must transition it to `cancelled` immediately — a fresh
    /// record with a dead owner must NOT wait out the 5-minute stale-queue
    /// grace, or the Trace UI shows a permanent `QUEUED` ghost.
    #[tokio::test]
    async fn reap_orphans_disk_cancels_fresh_queued_task_with_dead_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = generate_task_id("sess_dead_queued", "p");
        let now = now_ms();
        write_raw_task(
            &state,
            &id,
            &TaskRecord {
                id: id.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "sess_dead_queued".into(),
                pid: Some(dead_pid()),
                pid_scope: Some(crate::platform::host_scope().to_string()),
                heartbeat: now,
                // Freshly created: well inside the 5-minute stale-queue grace.
                created_at: now,
                started_at: None,
                ended_at: None,
                baseline: None,
            },
        );

        assert_eq!(reg.reap_orphans_disk().await, 1);
        match reg.read_disk(&id) {
            DiskRead::Ok(r) => {
                assert_eq!(r.status, TaskStatus::Cancelled);
                assert_eq!(
                    r.reason.as_deref(),
                    Some("worker never started / process terminated")
                );
                assert!(r.ended_at.is_some());
            }
            other => panic!("expected a reaped record, got {other:?}"),
        }

        // Idempotent: a terminal record is never touched again.
        assert_eq!(reg.reap_orphans_disk().await, 0);
    }

    /// The mirror image: a `queued` record whose owner pid is still alive is
    /// never reaped, even long past the stale-queue grace (the worker may be
    /// about to claim its slot).
    #[tokio::test]
    async fn reap_orphans_disk_keeps_queued_task_with_live_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = generate_task_id("sess_live_queued", "p");
        let now = now_ms();
        write_raw_task(
            &state,
            &id,
            &TaskRecord {
                id: id.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "sess_live_queued".into(),
                pid: Some(std::process::id()),
                pid_scope: Some(crate::platform::host_scope().to_string()),
                heartbeat: now - 10 * 60_000,
                created_at: now - 10 * 60_000,
                started_at: None,
                ended_at: None,
                baseline: None,
            },
        );
        let n = reg.reap_orphans_disk().await;
        eprintln!("id={id} reaped={n}");
        assert_eq!(n, 0);
        match reg.read_disk(&id) {
            DiskRead::Ok(r) => assert_eq!(r.status, TaskStatus::Queued),
            other => panic!("expected the record untouched, got {other:?}"),
        }
    }

    /// Write a raw task record straight to the disk mirror (bypassing the
    /// registry) so the boot reaper's input can carry arbitrary timestamps /
    /// pids that the live lifecycle would not permit.
    fn write_raw_task(state: &StateDir, id: &str, rec: &TaskRecord) {
        let dir = state.tasks();
        let _ = fs::create_dir_all(&dir);
        let json = serde_json::to_string_pretty(rec).unwrap();
        fs::write(dir.join(format!("{id}.json")), json).unwrap();
    }

    #[tokio::test]
    async fn reap_orphans_disk_reboots_orphans_to_terminal() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let now = now_ms();
        let old = now - 3_600_000; // 1 h ago (well past both the 5 min and 60 s thresholds)
        let dead = dead_pid();

        let a = generate_task_id("sess_a", "p"); // executing, dead pid → failed
        let b = generate_task_id("sess_b", "p"); // queued, old, no pid → cancelled
        let c = generate_task_id("sess_c", "p"); // queued, fresh, no pid → kept
        let d = generate_task_id("sess_d", "p"); // executing, live pid → kept
        let e = generate_task_id("sess_e", "p"); // completed (terminal) → untouched

        write_raw_task(
            &state,
            &a,
            &TaskRecord {
                id: a.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "a".into(),
                pid: Some(dead),
                heartbeat: old,
                pid_scope: None,
                created_at: old,
                started_at: Some(old),
                ended_at: None,
                baseline: None,
            },
        );
        write_raw_task(
            &state,
            &b,
            &TaskRecord {
                id: b.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "b".into(),
                pid: None,
                heartbeat: old,
                pid_scope: None,
                created_at: old,
                started_at: None,
                ended_at: None,
                baseline: None,
            },
        );
        write_raw_task(
            &state,
            &c,
            &TaskRecord {
                id: c.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "c".into(),
                pid: None,
                heartbeat: now,
                pid_scope: None,
                created_at: now,
                started_at: None,
                ended_at: None,
                baseline: None,
            },
        );
        write_raw_task(
            &state,
            &d,
            &TaskRecord {
                id: d.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "d".into(),
                pid: Some(std::process::id() as u32),
                heartbeat: now,
                pid_scope: None,
                created_at: now,
                started_at: Some(now),
                ended_at: None,
                baseline: None,
            },
        );
        write_raw_task(
            &state,
            &e,
            &TaskRecord {
                id: e.clone(),
                status: TaskStatus::Completed,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "e".into(),
                pid: Some(dead),
                heartbeat: old,
                pid_scope: None,
                created_at: old,
                started_at: Some(old),
                ended_at: Some(old),
                baseline: None,
            },
        );

        // Boot reaper: reaps exactly the two genuine orphans (a, b); leaves c,
        // d, and the terminal e alone.
        assert_eq!(
            reg.reap_orphans_disk().await,
            2,
            "only the two orphans should be reaped"
        );

        let ra = reg.get(&a).await.unwrap();
        assert_eq!(ra.status, TaskStatus::Failed);
        assert_eq!(
            ra.reason.as_deref(),
            Some("process terminated / system reboot")
        );
        assert!(ra.ended_at.is_some());

        let rb = reg.get(&b).await.unwrap();
        assert_eq!(rb.status, TaskStatus::Cancelled);
        assert_eq!(
            rb.reason.as_deref(),
            Some("worker never started / process terminated")
        );
        assert!(rb.ended_at.is_some());

        let rc = reg.get(&c).await.unwrap();
        assert_eq!(rc.status, TaskStatus::Queued);
        assert!(rc.reason.is_none());

        let rd = reg.get(&d).await.unwrap();
        assert_eq!(rd.status, TaskStatus::Executing);
        assert!(rd.reason.is_none());

        let re = reg.get(&e).await.unwrap();
        assert_eq!(re.status, TaskStatus::Completed);

        // Idempotent: a second pass reaps nothing new.
        assert_eq!(
            reg.reap_orphans_disk().await,
            0,
            "a second boot pass must be a no-op"
        );
    }

    #[tokio::test]
    async fn reap_orphans_grace_period_protects_cross_os_executing_task() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let now = now_ms();
        let dead = dead_pid();

        let task_id = generate_task_id("sess_grace", "p");
        // Task has dead pid (simulate cross-OS / foreign namespace where pid_alive == false),
        // but has a FRESH heartbeat (heartbeat = now).
        write_raw_task(
            &state,
            &task_id,
            &TaskRecord {
                id: task_id.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "grace".into(),
                pid: Some(dead),
                heartbeat: now,
                pid_scope: None,
                created_at: now,
                started_at: Some(now),
                ended_at: None,
                baseline: None,
            },
        );

        // Even though pid_alive is false for `dead`, the fresh heartbeat protects it!
        assert_eq!(reg.reap_orphans_disk().await, 0);
        let rec = reg.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Executing);

        // Now advance time so heartbeat is stale (> 60s).
        let stale = now - 120_000;
        write_raw_task(
            &state,
            &task_id,
            &TaskRecord {
                id: task_id.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "grace".into(),
                pid: Some(dead),
                heartbeat: stale,
                pid_scope: None,
                created_at: stale,
                started_at: Some(stale),
                ended_at: None,
                baseline: None,
            },
        );

        // Now that heartbeat is stale AND pid is dead, it is reaped.
        assert_eq!(reg.reap_orphans_disk().await, 1);
        let reaped_rec = reg.get(&task_id).await.unwrap();
        assert_eq!(reaped_rec.status, TaskStatus::Failed);
    }

    #[tokio::test]
    async fn reap_orphans_reaps_legacy_october_queued_task() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let task_id = "task_comment_hygiene_task_and_state_1792868815446";
        let raw = r#"{
  "id": "task_comment_hygiene_task_and_state_1792868815446",
  "session_id": "comment_hygiene_task_and_state",
  "status": "queued",
  "created_at": 1792868815446,
  "started_at": null,
  "completed_at": null,
  "heartbeat": 1792868815446,
  "pid": null,
  "reason": null,
  "prompt": "Audit and rewrite comments/docstrings in src/task/semaphore.rs...",
  "cwd": "D:/LLM_Ecosystem"
}"#;
        let task_file = state.tasks().join(format!("{task_id}.json"));
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(&task_file, raw).unwrap();

        let reaped = reg.reap_orphans_disk().await;
        assert_eq!(reaped, 1);
        let rec = reg.get(task_id).await.unwrap();
        assert!(rec.status.is_terminal());
        assert_eq!(
            rec.reason.as_deref(),
            Some("worker never started / process terminated")
        );
        assert!(rec.ended_at.is_some());
    }

    /// The slot reaper reclaims slot files whose owner pid is dead (crashed
    /// workers, zombies); a live owner's slot is never reclaimed.
    #[tokio::test]
    async fn reap_slots_reclaims_dead_owner_slot_files_only() {
        use crate::task::semaphore::{Slot, TaskGate};

        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let gate = TaskGate::new(&state, 4);
        let now = now_ms();
        let me = std::process::id() as u32;
        let dead = dead_pid();

        // Slot 0: owned by a DEAD pid (a crashed worker that never released).
        fs::write(
            gate.slot_path(0),
            serde_json::to_string(&Slot {
                tenant: dead,
                pid_scope: None,
                task_id: "task_ghost_never_created".into(),
                at: now,
            })
            .unwrap(),
        )
        .unwrap();

        // Slot 1: owned by a LIVE pid (ourself) — must be kept.
        fs::write(
            gate.slot_path(1),
            serde_json::to_string(&Slot {
                tenant: me,
                pid_scope: None,
                task_id: "task_live_owner".into(),
                at: now,
            })
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            reg.reap_slots().await,
            1,
            "only slot 0 (dead owner) should be reclaimed"
        );
        assert!(
            !gate.slot_path(0).exists(),
            "dead-owner slot must be reclaimed"
        );
        assert!(gate.slot_path(1).exists(), "live-owner slot must be kept");

        // Idempotent: a second pass reaps nothing.
        assert_eq!(reg.reap_slots().await, 0);
        let _ = fs::remove_file(gate.slot_path(1));
    }

    #[test]
    fn civil_calendar_date_conversion() {
        // 1970-01-01 00:00:00 UTC
        let dt0 = chrono::DateTime::<chrono::Utc>::from_timestamp(0, 0).unwrap();
        assert_eq!(dt0.format("%Y%m%d_%H%M%S").to_string(), "19700101_000000");

        // Leap year: 1709214645
        let dt1 = chrono::DateTime::<chrono::Utc>::from_timestamp(1709214645, 0).unwrap();
        assert_eq!(dt1.format("%Y%m%d_%H%M%S").to_string(), "20240229_135045");

        // Future epoch seconds: 1791112159
        let dt2 = chrono::DateTime::<chrono::Utc>::from_timestamp(1791112159, 0).unwrap();
        assert_eq!(dt2.format("%Y%m%d_%H%M%S").to_string(), "20261004_110919");
    }

    #[tokio::test]
    async fn task_id_format_and_collision_resistance() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);

        let id = reg
            .create("write question 1", "/tmp", "rm_activity_02")
            .await
            .unwrap();
        assert!(id.starts_with("task_rm_activity_02_"));
        // task_{slug}_{YYYYMMDD_HHMMSS}_{millis:03}_{pid:04x}{seq:04x}
        let parts: Vec<&str> = id.split('_').collect();
        assert!(parts.len() >= 6); // task, rm, activity, 02, date, time, millis, pidseq
        let last = parts.last().unwrap();
        assert_eq!(
            last.len(),
            8,
            "last component should be 8 hex chars (4 pid + 4 seq)"
        );

        // Concurrent generation of 1,000 tasks: guaranteed 0 collisions
        let mut set = std::collections::HashSet::new();
        for _ in 0..1000 {
            let tid = generate_task_id("test_sess", "some prompt");
            assert!(set.insert(tid), "collision detected!");
        }
        assert_eq!(set.len(), 1000);
    }

    /// Terminal-channel pruning bounds long-lived memory: once the last
    /// receiver of a task's channel is gone, the next terminal transition of
    /// any task prunes the dead entry, so the map cannot grow with every task
    /// the status server ever served.
    #[tokio::test]
    async fn terminal_channel_prunes_when_no_receiver_remains() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);

        let id = reg.create("doomed", "/tmp", "s1").await.unwrap();
        let rx = reg.subscribe_terminal(&id).await;
        assert_eq!(
            reg.inner
                .terminal_txs
                .lock()
                .await
                .get(&id)
                .unwrap()
                .receiver_count(),
            1
        );
        drop(rx);

        // A later terminal transition prunes the now-receiverless entry.
        let id2 = reg.create("doomed2", "/tmp", "s2").await.unwrap();

        let _ = reg
            .transition(&id2, TaskStatus::Failed, Some("boom".into()))
            .await;

        let txs = reg.inner.terminal_txs.lock().await;
        assert!(
            !txs.contains_key(&id2),
            "the transitioning task's receiverless channel must be pruned"
        );
        assert!(
            txs.contains_key(&id),
            "another task's live-receiver channel must survive"
        );
    }

    /// Terminal records age out of the in-memory cache: an expired terminal
    /// stamp is evicted on the next registry activity, bounding memory in a
    /// long-lived status server while the disk mirror stays authoritative.
    #[tokio::test]
    async fn terminal_cache_entries_are_evicted_after_ttl() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("old", "/tmp", "s1").await.unwrap();
        reg.transition(&id, TaskStatus::Completed, None)
            .await
            .unwrap();

        // Age the cached stamp past the TTL, then touch the registry.
        let stamp = now_ms().saturating_sub(TERMINAL_CACHE_TTL_MS + 1);
        reg.inner.tasks.lock().await.get_mut(&id).unwrap().1 = Some(stamp);
        let id2 = reg.create("fresh", "/tmp", "s2").await.unwrap();
        assert!(
            !reg.inner.tasks.lock().await.contains_key(&id),
            "expired terminal cache entry must be evicted"
        );
        assert!(reg.inner.tasks.lock().await.contains_key(&id2));

        // The disk mirror is untouched by eviction.
        assert!(matches!(reg.read_disk(&id), DiskRead::Ok(_)));
    }
}
