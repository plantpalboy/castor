//! Persistent state layout and the lockfile / wedge-counter primitives.
//!
//! Provides filesystem-backed synchronization across processes: O_EXCL lockfiles
//! with TTL-based stale recovery via rename-to-tombstone, PID-ownership-checked
//! release, and an atomic (write-temp-then-rename) wedge counter.
//!
//! Layout under the state dir:
//! ```text
//! <state>/
//!   tasks/
//!     slots/
//!   sessions/
//!   telemetry/
//!   locks/
//!     <name>.lock          # {pid, held_at, ttl}
//!     <name>.lock.tombstone# inert, left in place
//!     <name>.count         # wedge counter (integer)
//!   logs/
//!     status_server.log   # daemon stdout/stderr (append)
//! ```

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

static LOCK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// In-creation grace window: an empty (pid 0) lockfile younger than this is
/// treated as a concurrent creator mid-write (the no-hardlink fallback
/// creates the file before its content lands) rather than a reclaimable
/// stale lock.
const LOCK_CREATION_GRACE_MS: u64 = 5_000;

/// The castor state directory and its typed sub-paths.
#[derive(Debug, Clone)]
pub struct StateDir {
    root: PathBuf,
}

impl StateDir {
    /// Build from an effective [`crate::config::Config`] (honors `state_dir`).
    pub fn from_config(config: &crate::config::Config) -> Self {
        Self {
            root: config.state_dir.clone(),
        }
    }

    /// Build directly from a root path.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn tasks(&self) -> PathBuf {
        self.root.join("tasks")
    }

    pub fn task_slots(&self) -> PathBuf {
        self.root.join("tasks").join("slots")
    }

    pub fn sessions(&self) -> PathBuf {
        self.root.join("sessions")
    }

    pub fn telemetry(&self) -> PathBuf {
        self.root.join("telemetry")
    }

    pub fn locks(&self) -> PathBuf {
        self.root.join("locks")
    }

    pub fn ports(&self) -> PathBuf {
        self.root.join("ports")
    }

    pub fn logs(&self) -> PathBuf {
        self.root.join("logs")
    }

    /// Create the full directory layout on demand (idempotent).
    pub fn ensure(&self) -> io::Result<()> {
        for p in [
            self.tasks(),
            self.task_slots(),
            self.sessions(),
            self.telemetry(),
            self.locks(),
            self.ports(),
            self.logs(),
        ] {
            fs::create_dir_all(&p)?;
        }
        let _ = Locks::from_state(self).cleanup_expired_tombstones(now_millis());
        Ok(())
    }
}

/// Metadata stored inside a lockfile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockInfo {
    pub pid: u32,
    /// Unix epoch milliseconds at which the lock was (re)acquired.
    pub held_at: u64,
    /// TTL in milliseconds; a lock older than this is stale and reclaimable.
    pub ttl_ms: u64,
    /// Pid-namespace scope the `pid` belongs to (`platform::host_scope`).
    /// A state dir shared across the Windows/WSL boundary makes a recorded
    /// pid meaningless on the other OS: a foreign-scope holder must never be
    /// probed with `pid_alive` (a colliding local pid would falsely read as
    /// a live holder and strand the lock forever, while a foreign pid with no
    /// local counterpart would falsely read as dead and allow a double-holder
    /// race). `None` on legacy lockfiles written before scopes were stamped.
    pub scope: Option<String>,
}

/// Outcome of an [`Locks::acquire`] attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireResult {
    /// We now hold the lock.
    Acquired,
    /// The lock is held by another (live) process.
    HeldBy { pid: u32 },
}

/// Error from [`Locks::release`].
#[derive(Debug, Error)]
pub enum ReleaseError {
    #[error("lock '{name}' is held by foreign pid {pid}")]
    Foreign { name: String, pid: u32 },
    #[error("lock '{name}' is not held")]
    NotHeld { name: String },
    #[error("io error releasing lock '{name}': {source}")]
    Io {
        name: String,
        #[source]
        source: io::Error,
    },
}

impl From<io::Error> for ReleaseError {
    fn from(e: io::Error) -> Self {
        ReleaseError::Io {
            name: String::new(),
            source: e,
        }
    }
}

impl PartialEq for ReleaseError {
    fn eq(&self, other: &Self) -> bool {
        use ReleaseError::*;
        match (self, other) {
            (Foreign { name: a, pid: pa }, Foreign { name: b, pid: pb }) => a == b && pa == pb,
            (NotHeld { name: a }, NotHeld { name: b }) => a == b,
            (Io { name: a, .. }, Io { name: b, .. }) => a == b,
            _ => false,
        }
    }
}

/// Exclusive lockfiles under `<state>/locks/`.
#[derive(Debug, Clone)]
pub struct Locks {
    dir: PathBuf,
}

impl Locks {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn from_state(state: &StateDir) -> Self {
        Self::new(state.locks())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Path of the lockfile for `name`.
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.lock"))
    }

    /// Atomically acquire the exclusive lock `name` with a TTL.
    ///
    /// - Fresh O_EXCL create wins immediately.
    /// - An existing lock younger than `ttl_ms` whose recorded `pid` is no
    ///   longer alive (including Linux zombies) is reaped immediately —
    ///   rename-to-tombstone plus a fresh create — instead of waiting for
    ///   the TTL to expire. A live holder is never reaped: the holder pid is
    ///   re-verified right before the reclaim rename.
    /// - An existing lock younger than `ttl_ms` held by a live pid is
    ///   rejected with its holder pid.
    /// - An expired lock is atomically renamed to `<name>.lock.tombstone`
    ///   (inert) and a fresh O_EXCL is attempted; a raced loser fails cleanly.
    /// - A reclaim whose rename raced a concurrent live acquirer is detected
    ///   by comparing the tombstone's `(pid, held_at)` against the dead
    ///   record: when they differ, the tombstone holds a live holder's lock
    ///   and is restored in place instead of being replaced — the caller then
    ///   reports `HeldBy` rather than double-holding.
    pub fn acquire(&self, name: &str, ttl_ms: u64) -> io::Result<AcquireResult> {
        self.acquire_with(name, ttl_ms)
    }

    fn acquire_with(&self, name: &str, ttl_ms: u64) -> io::Result<AcquireResult> {
        self.acquire_with_inner(name, ttl_ms, None)
    }

    /// `on_after_rename` is a test-only hook fired after the stale lockfile
    /// has been renamed to the tombstone and before the fresh create: it
    /// deterministically injects the concurrent-acquirer race the reclaim
    /// identity check exists for. Production callers pass `None`.
    fn acquire_with_inner(
        &self,
        name: &str,
        ttl_ms: u64,
        on_after_rename: Option<&dyn Fn()>,
    ) -> io::Result<AcquireResult> {
        fs::create_dir_all(&self.dir)?;
        let path = self.path(name);
        let pid = std::process::id();
        let now = now_millis();

        // 1. Fresh atomic create (staging file + hard_link avoids an empty 0-byte window).
        if self.try_create_exclusive(name, &path, pid, now, ttl_ms)? {
            return Ok(AcquireResult::Acquired);
        }

        // An in-TTL lock counts as held only while its recorded pid is
        // alive: a dead holder can never refresh or release its lock, so
        // waiting out the TTL would only strand it. A pid from a FOREIGN
        // OS/pid namespace (a shared Windows/WSL state dir) is never probed:
        // probing it answers for an unrelated local process, so the lock is
        // treated as reclaimable instead (the other OS's daemon runs in its
        // own pid namespace and never contends with this one).
        let is_held = |info: &LockInfo| {
            now.saturating_sub(info.held_at) < ttl_ms
                && crate::platform::pid_scope_is_local(info.scope.as_deref())
                && crate::platform::pid_alive(info.pid)
        };

        // 2. Exists: reject if still active.
        let stale: Option<LockInfo> = if let Some(info) = read_lock_stable(&path) {
            if is_held(&info) {
                return Ok(AcquireResult::HeldBy { pid: info.pid });
            }
            // An empty lockfile younger than the in-creation grace window is
            // a concurrent creator mid-write (the no-hardlink fallback
            // creates the file before its content lands): treat it as held
            // instead of reclaiming it.
            if info.pid == 0 && now.saturating_sub(info.held_at) < LOCK_CREATION_GRACE_MS {
                return Ok(AcquireResult::HeldBy { pid: 0 });
            }
            Some(info)
        } else {
            // The file is missing or persistently unreadable (zero-byte,
            // corrupt JSON, NUL-filled). Distinguish a racer gap (NotFound)
            // from corrupt garbage left on disk: the former is reported as
            // held, the latter self-heals once its mtime is older than the
            // in-creation grace window.
            match fs::metadata(&path) {
                Err(_) => return Ok(AcquireResult::HeldBy { pid: 0 }),
                Ok(meta) => {
                    let mtime_ms = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);
                    if now.saturating_sub(mtime_ms) < LOCK_CREATION_GRACE_MS {
                        return Ok(AcquireResult::HeldBy { pid: 0 });
                    }
                    // Treat the corrupt file as a stale pid-0 record stamped
                    // with its mtime so it flows through the normal
                    // tombstone-rename + exclusive-create reclaim path.
                    Some(LockInfo {
                        pid: 0,
                        held_at: mtime_ms,
                        ttl_ms: 0,
                        scope: None,
                    })
                }
            }
        };
        let Some(stale) = stale else {
            // No lockfile at all: a racer created (or removed) one in the
            // gap — report it as held rather than racing the create below.
            return Ok(AcquireResult::HeldBy { pid: 0 });
        };

        // 3. Dead-pid or expired: rename to tombstone and exclusive create.
        //    A failed rename means a racer already moved (or removed) the
        //    file: never create over it — report the current holder instead.
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("{name}.lock"));
        let tombstone = self.dir.join(format!("{fname}.tombstone"));
        if tombstone.exists() {
            let _ = fs::remove_file(&tombstone);
        }
        if fs::rename(&path, &tombstone).is_err() {
            let holder = read_lock_stable(&path).map(|i| i.pid).unwrap_or(0);
            return Ok(AcquireResult::HeldBy { pid: holder });
        }
        if let Some(hook) = on_after_rename {
            hook();
        }

        if self.try_create_exclusive(name, &path, pid, now, ttl_ms)? {
            return Ok(AcquireResult::Acquired);
        }

        // Raced loser. Distinguish two cases by the tombstone's identity:
        // when it still carries the exact dead record we renamed, our create
        // simply lost to a fresh lock (report that holder). When it carries a
        // DIFFERENT record, a concurrent acquirer reclaimed first and its own
        // rename moved OUR fresh lockfile into the tombstone: restore it in
        // place so the live holder's lock is never destroyed, and report it.
        if let Ok(Some(tomb)) = read_lock(&tombstone)
            && (tomb.pid, tomb.held_at) != (stale.pid, stale.held_at)
            && fs::rename(&tombstone, &path).is_ok()
        {
            return Ok(AcquireResult::HeldBy { pid: tomb.pid });
        }
        let holder = read_lock_stable(&path).map(|i| i.pid).unwrap_or(0);
        Ok(AcquireResult::HeldBy { pid: holder })
    }

    fn try_create_exclusive(
        &self,
        name: &str,
        path: &Path,
        pid: u32,
        now: u64,
        ttl_ms: u64,
    ) -> io::Result<bool> {
        let seq = LOCK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(format!(".{name}.lock.tmp.{pid}.{seq}"));
        let mut f = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        if let Err(err) = write_lock(&mut f, pid, now, ttl_ms) {
            drop(f);
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        drop(f);

        let link_res = fs::hard_link(&tmp, path);
        let _ = fs::remove_file(&tmp);
        match link_res {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
            Err(e) if e.kind() == io::ErrorKind::Unsupported => {
                match OpenOptions::new().create_new(true).write(true).open(path) {
                    Ok(mut f) => {
                        write_lock(&mut f, pid, now, ttl_ms)?;
                        Ok(true)
                    }
                    Err(err) if err.kind() == io::ErrorKind::AlreadyExists => Ok(false),
                    Err(err) => Err(err),
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Release the lock `name` only if owned by this process.
    ///
    /// Returns [`ReleaseError::Foreign`] if another pid holds it, or
    /// [`ReleaseError::NotHeld`] if there is no lockfile.
    pub fn release(&self, name: &str) -> Result<(), ReleaseError> {
        let path = self.path(name);
        match read_lock(&path)? {
            Some(info) if info.pid == std::process::id() => {
                // Stamped with our pid: normally we hold it — remove and
                // report success. A lockfile that survives into a new process
                // with the same pid stamp is not detectable here (the stamp is
                // indistinguishable from a live hold), so the same-pid case is
                // treated as a genuine release.
                fs::remove_file(&path)?;
                Ok(())
            }
            Some(info) => Err(ReleaseError::Foreign {
                name: name.to_string(),
                pid: info.pid,
            }),
            None => Err(ReleaseError::NotHeld {
                name: name.to_string(),
            }),
        }
    }

    /// Refresh the `held_at` timestamp of lock `name` if owned by this
    /// process, keeping a long-lived daemon's lock fresh (never stale) so
    /// other instances' `acquire` never reclaim it while the
    /// holder is alive. Returns `Ok(true)` when refreshed, or `Ok(false)` if
    /// the lock is absent or currently owned by another pid.
    pub fn refresh(&self, name: &str, ttl_ms: u64) -> io::Result<bool> {
        let path = self.path(name);
        let Some(info) = read_lock(&path)? else {
            return Ok(false);
        };
        if info.pid != std::process::id() {
            return Ok(false);
        }
        let seq = LOCK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!(".{name}.lock.refresh.{}.{seq}", std::process::id()));
        let mut f = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        if let Err(err) = write_lock(&mut f, info.pid, now_millis(), ttl_ms) {
            drop(f);
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        drop(f);
        match fs::rename(&tmp, &path) {
            Ok(()) => Ok(true),
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    /// Remove any tombstone files in the locks directory whose TTL has expired.
    pub fn cleanup_expired_tombstones(&self, now: u64) -> usize {
        let mut cleaned = 0;
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return 0;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".tombstone") {
                continue;
            }
            let p = entry.path();
            let is_expired = if let Ok(Some(info)) = read_lock(&p) {
                now.saturating_sub(info.held_at) > info.ttl_ms
            } else {
                true
            };
            if is_expired && fs::remove_file(&p).is_ok() {
                cleaned += 1;
            }
        }
        cleaned
    }
}

/// Read a lockfile into [`LockInfo`]; `None` if absent.
fn read_lock(path: &Path) -> io::Result<Option<LockInfo>> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let v: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let pid = v.get("pid").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let held_at = v.get("held_at").and_then(|x| x.as_u64()).unwrap_or(0);
    let ttl_ms = v.get("ttl").and_then(|x| x.as_u64()).unwrap_or(0);
    let scope = v
        .get("scope")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    Ok(Some(LockInfo {
        pid,
        held_at,
        ttl_ms,
        scope,
    }))
}

/// Read a lockfile cleanly, tolerating transient empty/partial reads during
/// non-hardlink fallback creation and returning `None` for missing or
/// persistently unreadable files.
fn read_lock_stable(path: &Path) -> Option<LockInfo> {
    for attempt in 0..5 {
        match read_lock(path) {
            Ok(info) => return info,
            Err(_) if attempt < 4 => std::thread::sleep(std::time::Duration::from_millis(2)),
            Err(_) => return None,
        }
    }
    None
}

/// Serialize a lock payload to an open file.
fn write_lock(f: &mut File, pid: u32, held_at: u64, ttl_ms: u64) -> io::Result<()> {
    let json = serde_json::json!({
        "pid": pid,
        "held_at": held_at,
        "ttl": ttl_ms,
        "scope": crate::platform::host_scope(),
    })
    .to_string();
    f.write_all(json.as_bytes())?;
    f.flush()
}

/// Test helper: write a lockfile with explicit metadata.
#[cfg(test)]
fn write_lock_file(path: &Path, pid: u32, held_at: u64, ttl_ms: u64) -> io::Result<()> {
    let mut f = File::create(path)?;
    write_lock(&mut f, pid, held_at, ttl_ms)
}

fn now_millis() -> u64 {
    crate::platform::now_epoch_ms()
}

/// In-process serialization for wedge-counter read-modify-write cycles.
///
/// The mutex makes concurrent in-process `incr`/`reset` calls lossless; the
/// counter file itself is swapped atomically (temp write + rename), so a
/// reader never observes a torn value. Cross-process increment atomicity is
/// NOT provided: concurrent writers in different processes each read-modify-
/// write the file and the last rename wins.
static COUNTER_LOCK: Mutex<()> = Mutex::new(());

/// An atomic (write-temp-then-rename) counter at `<locks>/<name>.count`.
#[derive(Debug, Clone)]
pub struct WedgeCounter {
    path: PathBuf,
}

impl WedgeCounter {
    pub fn new(locks_dir: impl AsRef<Path>, name: &str) -> Self {
        Self {
            path: locks_dir.as_ref().join(format!("{name}.count")),
        }
    }

    pub fn from_state(state: &StateDir, name: &str) -> Self {
        Self::new(state.locks(), name)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Current count (0 if absent or unreadable).
    pub fn read(&self) -> u64 {
        fs::read_to_string(&self.path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    }

    /// Atomically increment and return the new value.
    pub fn incr(&self) -> io::Result<u64> {
        let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let next = self.read() + 1;
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        crate::tools::fs::atomic_write(&self.path, &next.to_string())
            .map_err(|e| io::Error::other(e.to_string()))?;
        Ok(next)
    }

    /// Reset the counter to zero (same atomic write path as [`incr`]).
    pub fn reset(&self) -> io::Result<()> {
        let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        crate::tools::fs::atomic_write(&self.path, "0")
            .map_err(|e| io::Error::other(e.to_string()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn tmp_dir() -> (PathBuf, crate::platform::TempDirGuard) {
        let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-state-{n}"));
        (guard.path().to_path_buf(), guard)
    }

    #[test]
    fn state_dir_layout() {
        let (root, _guard) = tmp_dir();
        let s = StateDir::new(&root);
        s.ensure().unwrap();
        assert!(s.tasks().is_dir());
        assert!(s.task_slots().is_dir());
        assert!(s.sessions().is_dir());
        assert!(s.telemetry().is_dir());
        assert!(s.locks().is_dir());
        assert!(s.ports().is_dir());
        assert!(s.logs().is_dir());
        assert_eq!(s.task_slots(), root.join("tasks").join("slots"));
    }

    #[test]
    fn fresh_acquire() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let res = locks.acquire("boot", 60_000).unwrap();
        assert_eq!(res, AcquireResult::Acquired);
        assert!(locks.path("boot").exists());
        let info = read_lock(&locks.path("boot")).unwrap().unwrap();
        assert_eq!(info.pid, std::process::id());
        assert_eq!(info.ttl_ms, 60_000);
    }

    /// Spawn a short-lived child, capture its pid, and reap it: the pid is
    /// guaranteed dead by the time this returns (on Windows a just-exited
    /// pid may linger briefly as a handle-holder, so poll until confirmed).
    fn spawn_and_reap_child() -> u32 {
        #[cfg(unix)]
        let mut child = std::process::Command::new("true").spawn().unwrap();
        #[cfg(windows)]
        let mut child = std::process::Command::new("cmd")
            .args(["/c", "exit", "0"])
            .spawn()
            .unwrap();
        let dead_pid = child.id();
        let _ = child.wait();
        // Windows: the pid may still answer OpenProcess until all handles
        // close; poll up to ~2s for the liveness probe to agree it is dead.
        for _ in 0..200 {
            if !crate::platform::pid_alive(dead_pid) {
                return dead_pid;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        dead_pid
    }

    #[test]
    fn acquire_reclaims_dead_pid_with_long_unexpired_ttl() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let dead_pid = spawn_and_reap_child();

        // A 10-minute TTL lock freshly written by a now-dead pid: the TTL
        // has NOT expired, yet `acquire` must reap it immediately instead
        // of returning HeldBy and stranding the lock for ten minutes.
        let now = now_millis();
        write_lock_file(&locks.path("engine_boot"), dead_pid, now, 600_000).unwrap();
        assert_eq!(
            locks.acquire("engine_boot", 600_000).unwrap(),
            AcquireResult::Acquired
        );
        let info = read_lock(&locks.path("engine_boot")).unwrap().unwrap();
        assert_eq!(info.pid, std::process::id());
        // The dead holder's lock was renamed to an inert tombstone.
        assert!(dir.join("engine_boot.lock.tombstone").exists());
    }

    #[test]
    fn in_ttl_live_pid_reject_with_held_by() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        // A lock held by THIS (live) process must be respected, not reaped.
        let res = locks.acquire("x", 60_000).unwrap();
        assert_eq!(res, AcquireResult::Acquired);
        let res2 = locks.acquire("x", 60_000).unwrap();
        assert_eq!(
            res2,
            AcquireResult::HeldBy {
                pid: std::process::id()
            }
        );
        // original lock untouched
        let info = read_lock(&locks.path("x")).unwrap().unwrap();
        assert_eq!(info.pid, std::process::id());
    }

    #[test]
    fn acquire_reclaims_dead_pid_within_ttl() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        #[cfg(unix)]
        let mut child = std::process::Command::new("true").spawn().unwrap();
        #[cfg(windows)]
        let mut child = std::process::Command::new("cmd")
            .args(["/c", "exit", "0"])
            .spawn()
            .unwrap();
        let dead_pid = child.id();
        let _ = child.wait();

        let now = now_millis();
        write_lock_file(&locks.path("live_dead"), dead_pid, now, 60_000).unwrap();
        assert_eq!(
            locks.acquire("live_dead", 60_000).unwrap(),
            AcquireResult::Acquired
        );
        let info = read_lock(&locks.path("live_dead")).unwrap().unwrap();
        assert_eq!(info.pid, std::process::id());
    }

    #[test]
    fn acquire_respects_live_pid_within_ttl() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        assert_eq!(
            locks.acquire("live_alive", 60_000).unwrap(),
            AcquireResult::Acquired
        );
        assert_eq!(
            locks.acquire("live_alive", 60_000).unwrap(),
            AcquireResult::HeldBy {
                pid: std::process::id()
            }
        );
    }

    #[test]
    fn acquire_concurrent_contention_single_winner() {
        let (dir, _guard) = tmp_dir();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(16));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let b = barrier.clone();
            let d = dir.clone();
            handles.push(std::thread::spawn(move || {
                let locks = Locks::new(&d);
                b.wait();
                locks.acquire("race_live", 60_000).unwrap()
            }));
        }
        let outcomes: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let winners = outcomes
            .iter()
            .filter(|r| matches!(r, AcquireResult::Acquired))
            .count();
        assert_eq!(winners, 1, "exactly one racer may acquire: {outcomes:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn acquire_reclaims_unreaped_linux_zombie() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let zombie_pid = child.id();
        // Poll until the child enters State: Z (<defunct>) without waiting on it.
        let status_path = format!("/proc/{zombie_pid}/status");
        let mut became_zombie = false;
        for _ in 0..400 {
            if fs::read_to_string(&status_path)
                .unwrap_or_default()
                .lines()
                .any(|l| {
                    l.starts_with("State:")
                        && l.trim_start_matches("State:").trim_start().starts_with('Z')
                })
            {
                became_zombie = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            became_zombie,
            "child {zombie_pid} did not enter State: Z within 2s"
        );

        let now = now_millis();
        write_lock_file(&locks.path("zombie_live"), zombie_pid, now, 60_000).unwrap();
        assert_eq!(
            locks.acquire("zombie_live", 60_000).unwrap(),
            AcquireResult::Acquired
        );
        let _ = child.wait();
    }

    #[test]
    fn stale_reclaim() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let now = now_millis();
        // backdate well beyond the 30s TTL
        write_lock_file(&locks.path("y"), 999999, now - 100_000, 30_000).unwrap();
        let res = locks.acquire("y", 30_000).unwrap();
        assert_eq!(res, AcquireResult::Acquired);
        let info = read_lock(&locks.path("y")).unwrap().unwrap();
        assert_eq!(info.pid, std::process::id());
    }

    #[test]
    fn tombstone_race() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);

        // Scenario A: a competitor renamed a stale lock to a tombstone and
        // created a fresh lock held by a LIVE process; we must fail cleanly
        // without clobbering.
        let name = "race";
        let path = locks.path(name);
        let now = now_millis();
        write_lock_file(&path, 999999, now - 100_000, 30_000).unwrap();
        let tombstone = dir.join(format!("{name}.lock.tombstone"));
        fs::rename(&path, &tombstone).unwrap();
        let self_pid = std::process::id();
        write_lock_file(&path, self_pid, now, 60_000).unwrap();
        let res = locks.acquire(name, 60_000).unwrap();
        assert_eq!(res, AcquireResult::HeldBy { pid: self_pid });
        // competitor's fresh lock is intact
        assert_eq!(read_lock(&path).unwrap().unwrap().pid, self_pid);
        // tombstone is inert (still present, does not block)
        assert!(tombstone.exists());

        // Scenario B: a bare tombstone (no live lock) allows fresh acquire.
        let name2 = "bare";
        let t2 = dir.join(format!("{name2}.lock.tombstone"));
        fs::write(&t2, "stale").unwrap();
        let res2 = locks.acquire(name2, 60_000).unwrap();
        assert_eq!(res2, AcquireResult::Acquired);
    }

    /// TOCTOU regression: the reclaim rename raced a concurrent LIVE acquirer
    /// whose fresh lockfile ended up in the tombstone (identity differs from
    /// the dead record we renamed). The racer must restore the live holder's
    /// lock in place and report `HeldBy` — never hold a second lock. The
    /// race is injected deterministically through the post-rename hook.
    #[test]
    fn reclaim_race_with_live_acquirer_restores_and_reports_held_by() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let name = "toctou";
        let path = locks.path(name);
        let tombstone = dir.join(format!("{name}.lock.tombstone"));
        let now = now_millis();

        // A dead holder's expired lock: our reclaim target.
        write_lock_file(&path, 999999, now - 100_000, 30_000).unwrap();

        // The concurrent acquirer wins the race between our rename and our
        // create: it moves our (now-tombstoned) dead record aside and plants
        // its own fresh, live lockfile in the lock path.
        let racer_pid = std::process::id();
        let hook_racer_pid = racer_pid;
        let res = locks
            .acquire_with_inner(
                name,
                30_000,
                Some(&|| {
                    let _ = std::fs::remove_file(&tombstone);
                    write_lock_file(&path, hook_racer_pid, now_millis(), 60_000).unwrap();
                }),
            )
            .unwrap();

        // We must NOT hold a second lock: the live racer's lock survives.
        assert!(
            matches!(res, AcquireResult::HeldBy { pid } if pid == racer_pid),
            "expected HeldBy the racer's pid, got {res:?}"
        );
        // The racer's lockfile was restored in place (identity check fired:
        // the tombstone carried a DIFFERENT record than the dead one).
        let info = read_lock(&path).unwrap().expect("racer lock restored");
        assert_eq!(info.pid, racer_pid);
        // The tombstone no longer exists (it was restored to the lock path).
        assert!(!tombstone.exists(), "tombstone must be restored, not left");
    }

    /// An empty (pid 0) lockfile younger than the in-creation grace window is
    /// treated as a concurrent creator mid-write, not a reclaimable stale
    /// lock (the no-hardlink filesystem window).
    #[test]
    fn empty_recent_lockfile_is_not_reclaimed() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let path = locks.path("fresh_create");
        // Empty file just "created" by a concurrent creator.
        std::fs::write(&path, "").unwrap();
        let res = locks.acquire("fresh_create", 60_000).unwrap();
        assert_eq!(
            res,
            AcquireResult::HeldBy { pid: 0 },
            "empty recent lockfile must be treated as in-creation, got {res:?}"
        );
        assert!(path.exists(), "the creator's file must not be touched");
    }

    #[test]
    fn corrupt_or_nul_lockfile_is_reclaimed_after_grace() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let cases: [(&str, Vec<u8>); 3] = [
            ("zero_byte", Vec::new()),
            ("nul_filled", vec![0u8; 67]),
            ("invalid_json", b"{not valid json".to_vec()),
        ];
        for (name, content) in cases {
            let path = locks.path(name);
            std::fs::write(&path, &content).unwrap();
            // Backdate the file mtime beyond the in-creation grace window.
            let backdated = std::time::SystemTime::now() - std::time::Duration::from_secs(10);
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(backdated)
                .unwrap();
            let res = locks.acquire(name, 60_000).unwrap();
            assert_eq!(
                res,
                AcquireResult::Acquired,
                "backdated corrupt lockfile {name} must be reclaimed"
            );
            let info = read_lock(&path).unwrap().unwrap();
            assert_eq!(info.pid, std::process::id(), "{name}: fresh valid pid");
            assert!(
                dir.join(format!("{name}.lock.tombstone")).exists(),
                "{name}: corrupt lockfile must be moved to a tombstone"
            );
        }
    }

    #[test]
    fn foreign_scope_lock_is_reclaimable_not_held() {
        // A lockfile stamped with a foreign OS scope (shared Windows/WSL
        // state dir): its pid names a process in another namespace, so it
        // must NEVER be probed with pid_alive — a colliding local pid would
        // falsely read as a live holder and strand the lock. The lock is
        // reclaimable instead.
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let path = locks.path("status");
        let now = now_millis();
        // pid 1 with a foreign scope and a fresh held_at: a scope-blind build
        // would see pid 1 as alive (in-TTL) and refuse the acquire.
        let raw = serde_json::json!({
            "pid": 1,
            "held_at": now,
            "ttl": 60_000,
            "scope": "foreign-os-scope",
        })
        .to_string();
        fs::write(&path, raw).unwrap();
        let res = locks.acquire("status", 60_000).unwrap();
        assert_eq!(res, AcquireResult::Acquired);
        // The new lock carries this host's scope.
        let info = read_lock(&path).unwrap().unwrap();
        assert_eq!(info.scope.as_deref(), Some(crate::platform::host_scope()));
    }

    #[test]
    fn local_scope_live_holder_still_blocks() {
        // Sanity counterpart: a lock held by THIS host's live process (this
        // test process) is still reported as HeldBy — the scope guard must
        // not weaken same-host singletons.
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        write_lock_file(
            &locks.path("status"),
            std::process::id(),
            now_millis(),
            60_000,
        )
        .unwrap();
        let res = locks.acquire("status", 60_000).unwrap();
        assert_eq!(
            res,
            AcquireResult::HeldBy {
                pid: std::process::id()
            }
        );
    }

    #[test]
    fn foreign_pid_release_refused() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let now = now_millis();
        write_lock_file(&locks.path("f"), 777777, now, 60_000).unwrap();
        let err = locks.release("f").unwrap_err();
        assert_eq!(
            err,
            ReleaseError::Foreign {
                name: "f".into(),
                pid: 777777
            }
        );
        assert!(locks.path("f").exists(), "foreign lock must be preserved");
    }

    #[test]
    fn owner_release_and_reacquire() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        assert_eq!(locks.acquire("o", 60_000).unwrap(), AcquireResult::Acquired);
        locks.release("o").unwrap();
        assert!(!locks.path("o").exists());
        // re-acquire after release
        assert_eq!(locks.acquire("o", 60_000).unwrap(), AcquireResult::Acquired);
        locks.release("o").unwrap();
    }

    #[test]
    fn release_not_held() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let err = locks.release("ghost").unwrap_err();
        assert_eq!(
            err,
            ReleaseError::NotHeld {
                name: "ghost".into()
            }
        );
    }

    #[test]
    fn refresh_updates_held_at_when_owned() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        let old_ts = now_millis().saturating_sub(25_000);
        write_lock_file(&locks.path("status"), std::process::id(), old_ts, 30_000).unwrap();
        assert!(locks.refresh("status", 30_000).unwrap());
        let info = read_lock(&locks.path("status")).unwrap().unwrap();
        assert_eq!(info.pid, std::process::id());
        assert_eq!(info.ttl_ms, 30_000);
        assert!(info.held_at > old_ts, "held_at must advance on refresh");
    }

    #[test]
    fn refresh_returns_false_when_missing_or_foreign() {
        let (dir, _guard) = tmp_dir();
        let locks = Locks::new(&dir);
        assert!(!locks.refresh("missing", 30_000).unwrap());

        write_lock_file(&locks.path("foreign"), 999_999, now_millis(), 30_000).unwrap();
        assert!(!locks.refresh("foreign", 30_000).unwrap());
        let info = read_lock(&locks.path("foreign")).unwrap().unwrap();
        assert_eq!(
            info.pid, 999_999,
            "foreign lock must remain intact on failed refresh"
        );
    }

    #[tokio::test]
    async fn wedge_counter_concurrent() {
        let (dir, _guard) = tmp_dir();
        let counter = WedgeCounter::new(&dir, "engine");
        let n = 8;
        let mut handles = Vec::new();
        for _ in 0..n {
            let c = counter.clone();
            handles.push(tokio::spawn(async move { c.incr().unwrap() }));
        }
        let mut max = 0;
        for h in handles {
            max = max.max(h.await.unwrap());
        }
        assert_eq!(max, n as u64);
        assert_eq!(counter.read(), n as u64);
        // no leftover temp file
        assert!(!dir.join("engine.count.tmp").exists());
    }

    #[test]
    fn wedge_counter_sequential() {
        let (dir, _guard) = tmp_dir();
        let counter = WedgeCounter::new(&dir, "w");
        assert_eq!(counter.read(), 0);
        assert_eq!(counter.incr().unwrap(), 1);
        assert_eq!(counter.incr().unwrap(), 2);
        assert_eq!(counter.read(), 2);
    }
}
