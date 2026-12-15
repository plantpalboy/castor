//! Cross-process FIFO task-slot gate.
//!
//! Slots are JSON slot files at `<state>/tasks/slots/slot_N.json` (N in
//! `0..max_slots`) claimed with an atomic O_EXCL create, published via
//! write-temp-then-rename, and freed by an ownership-checked unlink. A slot
//! whose owner pid is dead (including Linux zombies) is stale and reclaimed
//! by the next claimant or by [`TaskGate::reap_slots`].
//!
//! Semantics:
//! - **Mutual exclusion**: at most `max_slots` live holders across all
//!   processes; `max_slots == 1` is the default single-worker gate.
//! - **FIFO**: in-process waiters queue in arrival order; a release wakes the
//!   head waiter. Cross-process hand-offs are picked up by a poll timeout.
//!   A new claimant may fast-path claim any slot that is already free before
//!   its own turn at the queue head (barging), so ordering among competing
//!   claimants is best-effort, not a strict FIFO hand-off.
//! - **Cancel-aware waiting**: while queued, the bound task's on-disk record
//!   is polled; once it reaches a terminal state the waiter aborts with
//!   [`GateError::TaskTerminal`] and never claims a slot (a cancel that lands
//!   during the slot wait stays terminal — the queued task never resurrects).
//! - **RAII**: [`SlotGuard`] releases the slot on drop, so every exit path
//!   (success, error, panic) frees the slot exactly once.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::oneshot;
use tokio::time::sleep;

use crate::platform::now_epoch_ms as now_ms;
pub use crate::platform::pid_alive;
use crate::state::StateDir;

/// Default cross-process poll cadence (ms) while waiting for a slot.
const DEFAULT_POLL_MS: u64 = 1_000;
/// Cadence (ms) at which a queued waiter re-reads its task record to detect
/// a cancel (terminal state) while waiting.
const TASK_POLL_MS: u64 = 250;
/// A zero-byte slot file older than this (ms) is an abandoned claim: a worker
/// that crashed between the O_EXCL create and the publish rename leaves no
/// pid to probe, so age is the only reclamation signal. 30 s comfortably
/// exceeds any legitimate create-to-publish window (two same-directory IO
/// ops), so a live writer is never reclaimed.
const ZERO_BYTE_SLOT_STALE_MS: u64 = 30_000;

/// A slot record as persisted on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slot {
    /// Owning tenant (process id).
    pub tenant: u32,
    /// Pid namespace the tenant pid belongs to (`platform::host_scope`).
    /// `None` on leases written before the stamp existed (assumed local).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid_scope: Option<String>,
    /// Task id bound to this slot.
    pub task_id: String,
    /// Epoch ms at which the slot was claimed.
    pub at: u64,
}

/// Error from a cancel-aware [`TaskGate::acquire`] wait.
#[derive(Debug, Error)]
pub enum GateError {
    /// The bound task reached a terminal state while queued; no slot was
    /// claimed and the waiter aborted.
    #[error("task '{task_id}' reached terminal state while waiting for a slot")]
    TaskTerminal { task_id: String },
}

/// Cross-process FIFO task-slot gate.
///
/// Cheaply cloneable (all shared state lives behind an `Arc`); clones share
/// the same slots dir, capacity, and in-process FIFO queue.
#[derive(Clone)]
pub struct TaskGate {
    inner: Arc<Inner>,
}

#[derive(Default)]
struct Waiters {
    queue: VecDeque<u64>,
    channels: HashMap<u64, oneshot::Sender<()>>,
}

struct Inner {
    slots_dir: PathBuf,
    state: StateDir,
    max_slots: usize,
    poll_interval: Duration,
    /// Zero-byte-slot staleness threshold (ms) for [`TaskGate::reap_slots`].
    /// Tests shorten it; production always uses [`ZERO_BYTE_SLOT_STALE_MS`].
    zero_byte_stale_ms: u64,
    waiters: Mutex<Waiters>,
    next_id: AtomicU64,
}

impl TaskGate {
    /// Build a gate over `state` with `max_slots` slots (clamped to >= 1) and
    /// the default 1s poll interval.
    pub fn new(state: &StateDir, max_slots: usize) -> Self {
        Self::with_poll_interval(state, max_slots, DEFAULT_POLL_MS)
    }

    /// Build with an explicit poll interval (tests use short intervals to keep
    /// cross-process hand-offs tight).
    pub fn with_poll_interval(state: &StateDir, max_slots: usize, poll_ms: u64) -> Self {
        Self {
            inner: Arc::new(Inner {
                slots_dir: state.task_slots(),
                state: state.clone(),
                max_slots: max_slots.max(1),
                poll_interval: Duration::from_millis(poll_ms.max(1)),
                zero_byte_stale_ms: ZERO_BYTE_SLOT_STALE_MS,
                waiters: Mutex::new(Waiters::default()),
                next_id: AtomicU64::new(0),
            }),
        }
    }

    pub fn max_slots(&self) -> usize {
        self.inner.max_slots
    }

    /// Path of slot index `i` (`<state>/tasks/slots/slot_{i}.json`).
    pub fn slot_path(&self, i: usize) -> PathBuf {
        self.inner.slots_dir.join(format!("slot_{i}.json"))
    }

    /// Acquire a slot for `task_id`, waiting (FIFO) until one is available.
    ///
    /// Aborts with [`GateError::TaskTerminal`] if the task's on-disk record
    /// reaches a terminal state while waiting; on that path no slot is held.
    pub async fn acquire(&self, task_id: &str) -> Result<SlotGuard, GateError> {
        loop {
            // Fast path: try to claim any free (or stale) slot.
            for i in 0..self.inner.max_slots {
                if let Some(guard) = self.try_claim(i, task_id) {
                    return Ok(guard);
                }
            }

            // Slow path: enqueue in FIFO order, then wait for a wake (release),
            // the poll timeout, or the bound task turning terminal.
            let (tx, rx) = oneshot::channel::<()>();
            let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
            {
                let mut w = self.inner.waiters.lock().unwrap_or_else(|e| e.into_inner());
                w.queue.push_back(id);
                w.channels.insert(id, tx);
            }
            let result = {
                let state = self.inner.state.clone();
                let tid = task_id.to_string();
                let cancelled = async move {
                    loop {
                        sleep(Duration::from_millis(TASK_POLL_MS)).await;
                        let path = state.tasks().join(format!("{tid}.json"));
                        if let Ok(raw) = fs::read_to_string(&path)
                            && let Ok(rec) =
                                serde_json::from_str::<crate::task::registry::TaskRecord>(&raw)
                            && rec.status.is_terminal()
                        {
                            return true;
                        }
                    }
                };
                tokio::select! {
                    _ = rx => false,
                    _ = sleep(self.inner.poll_interval) => false,
                    done = cancelled => done,
                }
            };

            // Dequeue (idempotent) before re-checking the fast path.
            {
                let mut w = self.inner.waiters.lock().unwrap_or_else(|e| e.into_inner());
                w.queue.retain(|&q| q != id);
                w.channels.remove(&id);
            }
            if result || self.task_is_terminal(task_id) {
                return Err(GateError::TaskTerminal {
                    task_id: task_id.to_string(),
                });
            }
        }
    }

    /// Whether the bound task's on-disk record exists and is terminal.
    ///
    /// A missing or unparseable record is treated as *not* terminal: only an
    /// explicit terminal status (e.g. `cancelled`) aborts a queued wait.
    fn task_is_terminal(&self, task_id: &str) -> bool {
        let path = self.inner.state.tasks().join(format!("{task_id}.json"));
        fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<crate::task::registry::TaskRecord>(&raw).ok())
            .is_some_and(|rec| rec.status.is_terminal())
    }

    /// Try to claim slot `i` in one step: reclaim if stale, then O_EXCL create
    /// and publish. Returns `None` when the slot is held by a live tenant.
    fn try_claim(&self, i: usize, task_id: &str) -> Option<SlotGuard> {
        let path = self.slot_path(i);
        let _ = fs::create_dir_all(&self.inner.slots_dir);
        let tenant = std::process::id() as u32;

        match fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
        {
            Ok(_f) => {
                let slot = Slot {
                    tenant,
                    pid_scope: Some(crate::platform::host_scope().to_string()),
                    task_id: task_id.to_string(),
                    at: now_ms(),
                };
                if publish(&path, &slot) {
                    return Some(SlotGuard {
                        gate: self.clone(),
                        index: i,
                        path,
                        slot,
                        held: true,
                    });
                }
                // Publish failed: roll back the lock so the slot is not left
                // half-claimed.
                let _ = fs::remove_file(&path);
                return None;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }

        // Exists: reclaim only if the owner is dead (or the file is corrupt).
        // A zero-byte file is an in-flight claim by a live writer and is
        // never reclaimed (the original claimant publishes to it next).
        let existing = read_slot(&path);
        match &existing {
            None if fs::metadata(&path).map(|m| m.len() == 0).unwrap_or(false) => return None,
            // A lease whose owner pid lives in another OS/pid namespace (a WSL
            // status server looking at a Windows worker's lease over a shared
            // state dir) cannot be probed here; treat it as alive so a live
            // worker is never double-booked onto the same GPU.
            Some(s) if !crate::platform::pid_scope_is_local(s.pid_scope.as_deref()) => return None,
            Some(s) if pid_alive(s.tenant) => return None,
            _ => {
                let _ = fs::remove_file(&path);
            }
        }
        match fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
        {
            Ok(_f) => {
                let slot = Slot {
                    tenant,
                    pid_scope: Some(crate::platform::host_scope().to_string()),
                    task_id: task_id.to_string(),
                    at: now_ms(),
                };
                if publish(&path, &slot) {
                    return Some(SlotGuard {
                        gate: self.clone(),
                        index: i,
                        path,
                        slot,
                        held: true,
                    });
                }
                let _ = fs::remove_file(&path);
                None
            }
            Err(_) => None,
        }
    }

    /// Reap stale slot files (dead owner pid, corrupt/unreadable, or a
    /// zero-byte claim abandoned before its first publish) and return how
    /// many were removed. Idempotent.
    ///
    /// A zero-byte slot file is normally an in-flight claim by a live writer
    /// (between the O_EXCL create and the publish rename). If the worker
    /// crashes in that window the file would wedge the slot forever — no pid
    /// is recorded to probe — so a zero-byte file whose mtime is older than
    /// [`ZERO_BYTE_SLOT_STALE_MS`] is treated as abandoned and reclaimed.
    pub fn reap_slots(&self) -> usize {
        let entries = match fs::read_dir(&self.inner.slots_dir) {
            Ok(e) => e,
            Err(_) => return 0,
        };
        let now = now_ms();
        let mut reaped = 0;
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            if !name.starts_with("slot_") || !name.ends_with(".json") {
                continue;
            }
            if let Some(slot) = read_slot(&path) {
                if crate::platform::pid_scope_is_local(slot.pid_scope.as_deref())
                    && !pid_alive(slot.tenant)
                    && fs::remove_file(&path).is_ok()
                {
                    reaped += 1;
                }
                continue;
            }
            // Unreadable slot: a zero-byte file is an unpublished claim. It
            // is only reclaimable once provably old (see doc above); a fresh
            // empty file belongs to a live writer mid-publish.
            if let Ok(meta) = fs::metadata(&path)
                && meta.len() == 0
                && let Ok(modified) = meta.modified()
                && let Some(age_ms) = modified
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()
                    .map(|d| d.as_millis() as u64)
                    .and_then(|mtime_ms| now.checked_sub(mtime_ms))
                && age_ms > self.inner.zero_byte_stale_ms
                && fs::remove_file(&path).is_ok()
            {
                reaped += 1;
            }
        }
        reaped
    }

    /// Test seam: shorten the zero-byte-slot staleness threshold so the
    /// abandoned-claim reclaim is observable without wall-clock waits.
    #[cfg(test)]
    fn with_zero_byte_stale_ms(mut self, ms: u64) -> Self {
        Arc::get_mut(&mut self.inner)
            .expect("gate must not be cloned before tuning")
            .zero_byte_stale_ms = ms;
        self
    }
}

/// Read a slot file; `None` if absent, zero-byte (in-flight claim), or corrupt.
fn read_slot(path: &Path) -> Option<Slot> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Write-temp-then-rename so concurrent readers never observe a torn slot
/// file (the temp is same-directory, so the rename is atomic on one volume).
fn publish(path: &Path, slot: &Slot) -> bool {
    let Ok(json) = serde_json::to_string(slot) else {
        return false;
    };
    let Some(dir) = path.parent() else {
        return false;
    };
    let tmp = dir.join(format!(
        "slot_{}.{}_tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("x"),
        std::process::id()
    ));
    if fs::write(&tmp, &json).is_ok() && fs::rename(&tmp, path).is_err() {
        // The atomic rename failed (a foreign holder or an AV scan window):
        // fall back to an in-place write so the claim is not lost, and log
        // the degraded path for diagnosis.
        eprintln!(
            "castor: slot publish rename failed for {}; falling back to in-place write",
            path.display()
        );
        let ok = fs::write(path, &json).is_ok();
        let _ = fs::remove_file(&tmp);
        return ok;
    }
    true
}

/// RAII handle to a held slot: the slot file is unlinked on drop (exactly
/// once), the head in-process waiter is woken, and any waiter whose task is
/// now terminal is released to abort.
pub struct SlotGuard {
    gate: TaskGate,
    index: usize,
    path: PathBuf,
    slot: Slot,
    held: bool,
}

impl std::fmt::Debug for SlotGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotGuard")
            .field("index", &self.index)
            .field("task_id", &self.slot.task_id)
            .finish()
    }
}

impl SlotGuard {
    pub fn task_id(&self) -> &str {
        &self.slot.task_id
    }

    pub fn index(&self) -> usize {
        self.index
    }

    /// Explicitly release the slot (idempotent; drop releases anyway).
    pub fn release(mut self) {
        self.held = false;
        self.do_release();
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        if self.held {
            self.do_release();
        }
    }
}

impl SlotGuard {
    fn do_release(&self) {
        let me = std::process::id() as u32;
        let my_scope = crate::platform::host_scope();
        match read_slot(&self.path) {
            // Exact-match ownership: this guard's own live claim still holds
            // the slot; unlink it.
            Some(cur)
                if cur.tenant == me
                    && cur.task_id == self.slot.task_id
                    && cur.pid_scope.as_deref() == Some(my_scope) => {}
            // A live foreign claim owns the slot now: this guard's claim was
            // reclaimed and re-granted while it slept (a live same-pid
            // `task_id` match covers the pid-reuse / worker-restart case), so
            // unlinking here would steal the live holder's slot. A foreign
            // claim whose owner is dead is a stale lease: fall through and
            // reclaim it.
            Some(cur)
                if (cur.tenant != me
                    || cur.task_id != self.slot.task_id
                    || cur.pid_scope.as_deref() != Some(my_scope))
                    && crate::platform::pid_scope_is_local(cur.pid_scope.as_deref())
                    && pid_alive(cur.tenant) =>
            {
                return;
            }
            // A dead or foreign-namespace tenant: a crashed holder's stale
            // lease, safe to unlink so the next claimant reclaims the slot.
            // A live same-pid foreign-task claim already returned above.
            _ => {}
        }
        let _ = fs::remove_file(&self.path);

        // Wake the head in-process waiter (FIFO) so it can try to claim.
        // Queued waiters whose bound task went terminal while they waited
        // abort on their own task-record poll (the authoritative cancel
        // detector); this wake only advances the FIFO head.
        let woken = {
            let mut w = self
                .gate
                .inner
                .waiters
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(&head) = w.queue.front() {
                w.queue.pop_front();
                w.channels.remove(&head)
            } else {
                None
            }
        };
        if let Some(tx) = woken {
            let _ = tx.send(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_state(tag: &str) -> (StateDir, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_gate_{tag}"));
        let state = StateDir::new(guard.path().to_path_buf());
        state.ensure().unwrap();
        (state, guard)
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    /// Spawn a trivial child, wait for it to exit; its pid is (almost
    /// certainly) dead by the time this returns.
    fn spawn_and_wait_dead_pid() -> u32 {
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

    #[test]
    fn single_slot_mutual_exclusion() {
        let (state, _guard) = tmp_state("mutex");
        let gate = TaskGate::with_poll_interval(&state, 1, 50);
        let a = rt().block_on(gate.acquire("a")).unwrap();
        // A second claimant cannot get in while `a` holds the only slot.
        let blocked = rt().block_on(async {
            let g = gate.clone();
            tokio::time::timeout(Duration::from_millis(150), g.acquire("b")).await
        });
        assert!(blocked.is_err(), "second acquire must block");
        a.release();
        let b = rt().block_on(gate.acquire("b")).unwrap();
        assert_eq!(b.task_id(), "b");
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn two_slots_allow_concurrency_and_queue_the_third() {
        let (state, _guard) = tmp_state("conc");
        let gate = TaskGate::with_poll_interval(&state, 2, 50);
        let a = gate.acquire("a").await.unwrap();
        let b = gate.acquire("b").await.unwrap();
        assert_ne!(a.index(), b.index());
        let c = tokio::time::timeout(Duration::from_millis(150), gate.acquire("c")).await;
        assert!(c.is_err(), "third acquire must block with 2 slots busy");
        a.release();
        let c = tokio::time::timeout(Duration::from_millis(300), gate.acquire("c"))
            .await
            .expect("c acquires after a releases")
            .unwrap();
        assert_eq!(c.task_id(), "c");
        b.release();
        c.release();
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn stale_slot_of_dead_pid_is_reclaimed() {
        let (state, _guard) = tmp_state("stale");
        let gate = TaskGate::new(&state, 1);
        // Simulate a crashed worker's slot file: a dead pid holds slot 0.
        let dead = spawn_and_wait_dead_pid();
        fs::write(
            gate.slot_path(0),
            serde_json::to_string(&Slot {
                tenant: dead,
                pid_scope: None,
                task_id: "ghost".into(),
                at: now_ms(),
            })
            .unwrap(),
        )
        .unwrap();
        let guard = gate.acquire("live").await.unwrap();
        assert_eq!(guard.task_id(), "live");
        assert_eq!(gate.reap_slots(), 0, "live slot must not be reaped");
        guard.release();
        let _ = fs::remove_dir_all(state.root());
    }

    /// A zero-byte slot file is a worker that crashed between the O_EXCL
    /// create and the publish rename: with no pid recorded, age is the only
    /// reclamation signal. A fresh zero-byte file (a live writer mid-publish)
    /// must survive; one older than the staleness threshold must be reclaimed
    /// so the slot never wedges permanently.
    #[tokio::test]
    async fn zero_byte_slot_is_reclaimed_once_stale() {
        let (state, _guard) = tmp_state("zero_byte");
        // 100 ms threshold: long enough that the fresh file below is well
        // inside the live-writer window, short enough to age out in-test.
        let gate = TaskGate::new(&state, 1).with_zero_byte_stale_ms(100);

        // Fresh zero-byte claim: untouched.
        fs::write(gate.slot_path(0), b"").unwrap();
        assert_eq!(
            gate.reap_slots(),
            0,
            "a fresh zero-byte slot is a live writer mid-publish"
        );
        assert!(gate.slot_path(0).exists());

        // Age past the threshold, then reclaim.
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(
            gate.reap_slots(),
            1,
            "an abandoned zero-byte slot must be reclaimed"
        );
        assert!(!gate.slot_path(0).exists());

        // The slot is free again: a fresh acquire succeeds.
        let guard = gate.acquire("after").await.unwrap();
        assert_eq!(guard.task_id(), "after");
        guard.release();
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_while_queued_aborts_without_claiming() {
        let (state, _guard) = tmp_state("cancel");
        let gate = TaskGate::with_poll_interval(&state, 1, 25);
        let holder = gate.acquire("holder").await.unwrap();
        // Create the waiting task's record as `queued`.
        let rec = crate::task::registry::TaskRecord {
            id: "waiter".into(),
            status: crate::task::registry::TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "s".into(),
            pid: None,
            heartbeat: now_ms(),
            pid_scope: None,
            created_at: now_ms(),
            started_at: None,
            ended_at: None,
            baseline: None,
        };
        fs::write(
            state.tasks().join("waiter.json"),
            serde_json::to_string(&rec).unwrap(),
        )
        .unwrap();

        let waiter = tokio::spawn({
            let gate = gate.clone();
            async move { gate.acquire("waiter").await }
        });
        // While queued, the operator cancels the task.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let mut terminal = rec;
        terminal.status = crate::task::registry::TaskStatus::Cancelled;
        fs::write(
            state.tasks().join("waiter.json"),
            serde_json::to_string(&terminal).unwrap(),
        )
        .unwrap();

        let err = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter must wake promptly on cancel")
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, GateError::TaskTerminal { .. }));
        // The waiter never claimed a slot: the holder still owns slot 0.
        assert_eq!(gate.reap_slots(), 0);
        holder.release();
        let _ = fs::remove_dir_all(state.root());
    }

    /// Invariant: a release must never unlink a slot file
    /// owned by a *different* slot instance of the same tenant pid. PIDs are
    /// reused on every OS; a stale guard from a crashed/restarted worker whose
    /// pid now matches the new owner must not delete the live owner's claim.
    #[tokio::test]
    async fn release_never_unlinks_a_foreign_task_slot_of_same_pid() {
        let (state, _guard) = tmp_state("tenant_reuse");
        let gate = TaskGate::with_poll_interval(&state, 1, 25);
        let holder = gate.acquire("worker-A").await.unwrap();

        // Simulate pid reuse: a second worker in a process that happens to
        // share this pid claims a *different* task into the same slot index
        // (the holder's guard is now stale, as after a crash-and-restart).
        let foreign = Slot {
            tenant: std::process::id() as u32,
            pid_scope: Some(crate::platform::host_scope().to_string()),
            task_id: "worker-B".into(),
            at: now_ms(),
        };
        publish(&gate.slot_path(0), &foreign);

        // The stale guard releases: it must NOT unlink worker-B's live claim.
        holder.release();
        let cur = read_slot(&gate.slot_path(0)).expect("foreign slot survives");
        assert_eq!(cur.task_id, "worker-B", "stale guard stole the slot");

        fs::remove_file(gate.slot_path(0)).ok();
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn drop_releases_slot_and_no_leftover_files() {
        let (state, _guard) = tmp_state("drop");
        let gate = TaskGate::new(&state, 1);
        {
            let _g = gate.acquire("dropper").await.unwrap();
            assert!(gate.slot_path(0).exists());
        } // drop here
        assert!(!gate.slot_path(0).exists(), "drop must unlink the slot");
        let _g = gate.acquire("again").await.unwrap();
        drop(_g);
        let entries = fs::read_dir(state.task_slots()).unwrap().count();
        assert_eq!(entries, 0, "zero leftover slot files");
        let _ = fs::remove_dir_all(state.root());
    }

    /// A guard whose lease was reclaimed (its recorded owner pid is dead, e.g.
    /// after pid reuse) still releases cleanly: the dead lease is unlinked so
    /// the slot returns to the free pool instead of wedging.
    #[tokio::test]
    async fn release_unlinks_a_reclaimed_dead_lease() {
        let (state, _guard) = tmp_state("dead_lease");
        let gate = TaskGate::new(&state, 1);
        let holder = gate.acquire("worker-x").await.unwrap();
        let dead = spawn_and_wait_dead_pid();
        // Same tenant + task identity as the guard (pid-reuse shape), but the
        // recorded owner pid is dead: the lease is stale and reclaimable.
        let reclaimed = Slot {
            tenant: dead,
            pid_scope: Some(crate::platform::host_scope().to_string()),
            task_id: holder.task_id().to_string(),
            at: now_ms(),
        };
        publish(&gate.slot_path(0), &reclaimed);
        // The slot's recorded owner is dead: releasing must unlink it.
        holder.release();
        assert!(
            !gate.slot_path(0).exists(),
            "dead-lease slot must be unlinked on release"
        );
        let _ = fs::remove_dir_all(state.root());
    }
}
