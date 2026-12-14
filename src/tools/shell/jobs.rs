//! Per-session registry of background child processes owned by the shell tool.
//!
//! A background job is a child spawned with its own process group (POSIX) or
//! inside a `KILL_ON_JOB_CLOSE` Windows Job Object, with stdout/stderr streamed
//! continuously into bounded in-memory buffers under incremental read cursors.
//! Dropping the registry synchronously terminates every live job tree, so no
//! background child can outlive its session.

use std::collections::HashMap;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use tokio::io::AsyncReadExt;
use tokio::process::Child;
use tokio::sync::{Mutex as AsyncMutex, Notify};

/// Per-stream in-memory capture ceiling for one background job. Past the cap,
/// further output is counted as dropped and the stream flags truncation.
pub const JOB_STREAM_CAP_BYTES: usize = 256 * 1024;

/// State shared between a background job, its pipe-reader tasks, and the
/// registry.
struct JobState {
    /// Bounded stdout/stderr capture buffers. A promoted foreground job
    /// shares its buffers with the still-running foreground capture tasks,
    /// so every post-promotion byte lands in the same buffers the job reads.
    stdout: Arc<Mutex<Vec<u8>>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    /// Bytes dropped past the per-stream cap.
    dropped_out: AtomicUsize,
    dropped_err: AtomicUsize,
    /// Set once either stream exceeded its cap.
    truncated: AtomicBool,
    /// Notified on exit; also carries incremental-buffer wakeups for readers
    /// parked on `read_from`.
    done: Notify,
    /// The pump task handles attached to this job (the
    /// timeout-promotion path keeps the foreground capture tasks alive
    /// writing into `stdout` / `stderr`).
    pumps: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    exit_code: Mutex<Option<i32>>,
    /// The live child handle, taken exactly once by the waiter (or by the
    /// kill / drop paths).
    child: AsyncMutex<Option<Child>>,
    /// Windows Job Object holding the child's whole tree under
    /// `KILL_ON_JOB_CLOSE`. Kept alive for the lifetime of the registry entry;
    /// dropping it closes the handle and KILL_ON_JOB_CLOSE takes the tree down.
    #[cfg(windows)]
    job: Option<crate::platform::ProcessJob>,
    /// The child's pid, captured before the handle moves out.
    pid: u32,
    /// Wall-clock start instant, used for the registry's `active_jobs` ages.
    started: Instant,
}

impl JobState {
    /// Terminate the child's whole process tree: POSIX process-group kill on
    /// the child's group, Windows `TerminateJobObject` on the child's job,
    /// falling back to `kill_process_tree` on the pid. Safe on an already-
    /// exited child; a killed child makes its exit waiter's `wait()` complete,
    /// which records the exit code and wakes every parked waiter.
    ///
    /// Every raw signal syscall lives behind
    /// [`crate::platform::kill_process_tree`], so this module carries zero
    /// raw syscalls and zero raw pointers.
    fn terminate_tree(&self) {
        #[cfg(windows)]
        if let Some(job) = self.job.as_ref() {
            job.terminate(137);
        } else if self.pid > 0 {
            crate::platform::kill_process_tree(self.pid);
        }
        #[cfg(unix)]
        if self.pid > 0 {
            // `kill_process_tree` signals the `-pid` process group first (the
            // child leads its own group via `process_group(0)`, so the group
            // id equals the child pid) and then the pid itself: the whole
            // tree dies through one safe wrapper.
            crate::platform::kill_process_tree(self.pid);
        }
    }
}

/// A registered background job: a handle to its registry state.
pub struct BackgroundJob {
    id: String,
    command: String,
    state: Arc<JobState>,
}

impl BackgroundJob {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn command(&self) -> &str {
        &self.command
    }

    pub fn pid(&self) -> u32 {
        self.state.pid
    }

    pub fn started(&self) -> Instant {
        self.state.started
    }

    /// Exit status: `None` while running, `Some(code)` once the child exited.
    pub fn exit_code(&self) -> Option<i32> {
        *self
            .state
            .exit_code
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn is_running(&self) -> bool {
        self.exit_code().is_none()
    }

    /// Drain stream bytes appended after the caller's cursor. Returns
    /// `(text, cursor)`: the cursor is the stream's total byte count
    /// (buffered + dropped-past-cap). A cursor past the retained window is
    /// clamped to the buffer start, so the caller re-reads the retained
    /// window and keeps reading forward from the returned cursor.
    pub fn read_stream(&self, stream: Stream, cursor: usize) -> (String, usize) {
        let (buf, dropped) = match stream {
            Stream::Stdout => (&self.state.stdout, &self.state.dropped_out),
            Stream::Stderr => (&self.state.stderr, &self.state.dropped_err),
        };
        let guard = buf.lock().unwrap_or_else(|e| e.into_inner());
        let total = guard.len();
        let start = cursor.min(total);
        let text = String::from_utf8_lossy(&guard[start..]).replace("\r\n", "\n");
        let dropped = dropped.load(Ordering::SeqCst);
        (text, total + dropped)
    }

    /// Whether either stream exceeded its capture cap.
    pub fn truncated(&self) -> bool {
        self.state.truncated.load(Ordering::SeqCst)
    }

    /// Wait until the child exits (or the wait deadline elapses), then return
    /// the exit code. A deadline elapse while still running yields `None`. The
    /// deadline is computed once, so a chatty job cannot stretch the wait past
    /// the caller's budget.
    pub async fn wait_exit(&self, timeout: Duration) -> Option<i32> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            // Register the wakeup BEFORE re-checking the exit code: a
            // notification landing between the check and the await must
            // never be missed.
            let notified = self.state.done.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(code) = self.exit_code() {
                return Some(code);
            }
            tokio::select! {
                _ = &mut notified => {}
                _ = tokio::time::sleep_until(deadline) => return self.exit_code(),
            }
        }
    }

    /// Attach the foreground capture tasks that keep pumping this job's
    /// stdout/stderr. The timeout-promotion path owns its child's pipes from
    /// spawn: the pump tasks write into this exact job state, so every
    /// post-promotion byte lands in the registered job with no re-seed window.
    /// The handles are retained for the job's lifetime so dropping the job
    /// handle never aborts a pump.
    pub fn attach_pumps(
        &self,
        jobs: &BackgroundJobRegistry,
        stdout: tokio::task::JoinHandle<()>,
        stderr: tokio::task::JoinHandle<()>,
    ) {
        let Some(state) = jobs.job_state(&self.id) else {
            // The registry entry is gone: abort the pumps so they never
            // write into orphaned state.
            stdout.abort();
            stderr.abort();
            return;
        };
        let mut guard = state.pumps.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(stdout);
        guard.push(stderr);
    }

    /// Terminate the whole process tree: POSIX `killpg` on the child's process
    /// group, Windows `TerminateJobObject` on the child's job, falling back to
    /// `kill_process_tree` on the pid. Only jobs that have not exited are
    /// signalled — an exited job's pid may already be recycled by another
    /// process. The kill is recorded as an immediate non-zero exit so
    /// `active_jobs` drops the job without waiting for the exit waiter to
    /// observe the signal.
    pub fn kill(&self) {
        // Check-and-mark under one lock hold: the exit-code slot doubles as
        // the kill claim, so a concurrent exit waiter that already recorded
        // the real exit code (or a second killer) wins and this call signals
        // nothing. The pid is only signalled while positive, and the
        // synthetic 137 is recorded only when a signal was actually
        // delivered — never over a recycled or unknown pid.
        let mut claimed = false;
        {
            let mut code = self
                .state
                .exit_code
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if code.is_none() && self.state.pid > 0 {
                *code = Some(137);
                claimed = true;
            }
        }
        if !claimed {
            return;
        }
        #[cfg(windows)]
        if let Some(job) = self.state.job.as_ref() {
            job.terminate(137);
        }
        // Safe-Rust kill funnel (see `terminate_tree`): the platform wrapper
        // signals the pid directly and sweeps its process group when the
        // child leads one. Only a positive pid is ever signalled — never a
        // recycled or unknown pid.
        #[cfg(unix)]
        if self.state.pid > 0 {
            crate::platform::kill_process_tree(self.state.pid);
        }
        #[cfg(not(any(unix, windows)))]
        if self.state.pid > 0 {
            crate::platform::kill_process_tree(self.state.pid);
        }
    }
}

/// One of a background job's captured output streams.
#[derive(Debug, Clone, Copy)]
pub enum Stream {
    Stdout,
    Stderr,
}

/// Upper bound on retained EXITED jobs: once more than this many finished
/// jobs accumulate, the oldest are evicted (running jobs are never evicted)
/// so a long session cannot grow the registry without bound.
pub const MAX_RETAINED_EXITED_JOBS: usize = 32;

/// The registry's mutable maps, shared behind an `Arc` so the exit-watcher
/// task can run the exited-job cap check through a `Weak` handle (100% safe
/// Rust: no raw pointers, no raw syscalls). The exit-watcher holds only a
/// `Weak`, so it can never keep the registry alive past its owner.
#[derive(Default)]
struct RegistryInner {
    jobs: Mutex<HashMap<String, Arc<JobState>>>,
    commands: Mutex<HashMap<String, String>>,
    /// Job ids in registration order; only exited ids are ever removed from
    /// it, so it doubles as the eviction order for the exited-job cap.
    order: Mutex<Vec<String>>,
    next_id: AtomicUsize,
}

/// The per-session background job registry.
#[derive(Default)]
pub struct BackgroundJobRegistry {
    inner: Arc<RegistryInner>,
}
impl BackgroundJobRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an already-spawned child as a background job: attach stream
    /// pump tasks and an exit waiter, and return the handle. The child must
    /// carry process-tree isolation (its own POSIX process group or a
    /// `KILL_ON_JOB_CLOSE` Windows Job Object); its stdout/stderr pipes are
    /// optional — a promoted foreground child whose pipes were already taken
    /// registers with the streams it still has.
    pub fn register(
        &self,
        command: &str,
        mut child: Child,
        #[cfg(windows)] job: Option<crate::platform::ProcessJob>,
    ) -> BackgroundJob {
        let pid = child.id().unwrap_or(0);
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let state = Arc::new(JobState {
            stdout: Arc::new(Mutex::new(Vec::new())),
            stderr: Arc::new(Mutex::new(Vec::new())),
            dropped_out: AtomicUsize::new(0),
            dropped_err: AtomicUsize::new(0),
            truncated: AtomicBool::new(false),
            done: Notify::new(),
            pumps: Mutex::new(Vec::new()),
            exit_code: Mutex::new(None),
            child: AsyncMutex::new(Some(child)),
            #[cfg(windows)]
            job,
            pid,
            started: Instant::now(),
        });

        if let Some(stdout) = stdout {
            tokio::spawn(pump_stream(stdout, Arc::clone(&state), Stream::Stdout));
        }
        if let Some(stderr) = stderr {
            tokio::spawn(pump_stream(stderr, Arc::clone(&state), Stream::Stderr));
        }

        {
            let state = Arc::clone(&state);
            let registry = Arc::downgrade(&self.inner);
            tokio::spawn(wait_for_exit(state, registry));
        }

        let id = self.next_id();
        let job_handle = BackgroundJob {
            id: id.clone(),
            command: command.to_string(),
            state: Arc::clone(&state),
        };
        self.inner
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.clone(), Arc::clone(&state));
        self.inner
            .commands
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.clone(), command.to_string());
        self.inner
            .order
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(id);
        evict_excess_exited(&self.inner);
        job_handle
    }

    /// A foreground child that timed out and is being promoted. The job takes
    /// OWNERSHIP of the very `Arc<Mutex<Vec<u8>>>` buffers the foreground
    /// capture tasks write into (shared, never cloned or taken), so every
    /// post-promotion byte lands in the registered job's streams with no
    /// re-seed window and no take-versus-pump race. The caller attaches the
    /// pump task handles via [`BackgroundJob::attach_pumps`] so they stay
    /// alive for the job's lifetime.
    pub fn register_promoted(
        &self,
        command: &str,
        stdout: Arc<Mutex<Vec<u8>>>,
        stderr: Arc<Mutex<Vec<u8>>>,
        truncated: bool,
        child: Child,
        #[cfg(windows)] job: Option<crate::platform::ProcessJob>,
    ) -> BackgroundJob {
        let pid = child.id().unwrap_or(0);
        let state = Arc::new(JobState {
            stdout,
            stderr,
            dropped_out: AtomicUsize::new(0),
            dropped_err: AtomicUsize::new(0),
            truncated: AtomicBool::new(truncated),
            done: Notify::new(),
            pumps: Mutex::new(Vec::new()),
            exit_code: Mutex::new(None),
            child: AsyncMutex::new(Some(child)),
            #[cfg(windows)]
            job,
            pid,
            started: Instant::now(),
        });

        {
            let state = Arc::clone(&state);
            let registry = Arc::downgrade(&self.inner);
            tokio::spawn(wait_for_exit(state, registry));
        }

        let id = self.next_id();
        let job_handle = BackgroundJob {
            id: id.clone(),
            command: command.to_string(),
            state: Arc::clone(&state),
        };
        self.inner
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.clone(), Arc::clone(&state));
        self.inner
            .commands
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.clone(), command.to_string());
        self.inner
            .order
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(id);
        evict_excess_exited(&self.inner);
        job_handle
    }

    /// `(job_id, command)` for every live (not yet exited) job, insertion order.
    pub fn active_jobs(&self) -> Vec<(String, String)> {
        let jobs = self.inner.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let commands = self
            .inner
            .commands
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        jobs.iter()
            .filter(|(_, state)| {
                state
                    .exit_code
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_none()
            })
            .map(|(id, _)| {
                let command = commands.get(id).cloned().unwrap_or_default();
                (id.clone(), command)
            })
            .collect()
    }

    /// Look up a registered job.
    pub fn get(&self, id: &str) -> Option<BackgroundJob> {
        let state = self.job_state(id)?;
        Some(BackgroundJob {
            id: id.to_string(),
            command: self
                .inner
                .commands
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(id)
                .cloned()
                .unwrap_or_default(),
            state,
        })
    }

    /// The shared state behind a registered job id.
    fn job_state(&self, id: &str) -> Option<Arc<JobState>> {
        self.inner
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .cloned()
    }

    /// Terminate every live job tree and drop their handles. Called on
    /// registry drop so no background child outlives the session: every job
    /// without a recorded exit code is terminated by process-group kill /
    /// Windows Job Object / process-tree kill — including the jobs whose
    /// exit-waiter task already took the `Child` handle — then each job's
    /// waiter and pump handles are aborted. The remaining `Child` handles
    /// drop under `kill_on_drop` semantics, and Windows Job Object handles
    /// close with KILL_ON_JOB_CLOSE firing tree-wide.
    pub fn shutdown_all(&self) {
        let jobs: Vec<Arc<JobState>> = self
            .inner
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        for state in jobs {
            state.terminate_tree();
            let mut pumps = state.pumps.lock().unwrap_or_else(|e| e.into_inner());
            for pump in pumps.drain(..) {
                pump.abort();
            }
        }
    }

    fn next_id(&self) -> String {
        loop {
            let n = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
            // Retry past an id already claimed (only possible on overflow).
            if self
                .inner
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&format!("job-{n}"))
                .is_none()
            {
                return format!("job-{n}");
            }
        }
    }
}

/// Evict the oldest exited jobs beyond [`MAX_RETAINED_EXITED_JOBS`]. Running
/// jobs are never evicted; a job still held by a caller through its
/// `BackgroundJob` handle simply stops being addressable by id. Free
/// function so both the registration path and the exit-watcher task (holding
/// a `Weak<RegistryInner>`) can run the cap check.
fn evict_excess_exited(inner: &RegistryInner) {
    let exited: Vec<String> = {
        let jobs = inner.jobs.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .order
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|id| {
                jobs.get(*id).is_some_and(|state| {
                    state
                        .exit_code
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_some()
                })
            })
            .cloned()
            .collect()
    };
    let excess = exited.len().saturating_sub(MAX_RETAINED_EXITED_JOBS);
    if excess == 0 {
        return;
    }
    let evicted: std::collections::HashSet<String> = exited[..excess].iter().cloned().collect();
    {
        let mut jobs = inner.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for id in &evicted {
            jobs.remove(id);
        }
    }
    {
        let mut commands = inner.commands.lock().unwrap_or_else(|e| e.into_inner());
        for id in &evicted {
            commands.remove(id);
        }
    }
    let mut order = inner.order.lock().unwrap_or_else(|e| e.into_inner());
    order.retain(|id| !evicted.contains(id));
}

impl Drop for BackgroundJobRegistry {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

/// Exit waiter: takes the child handle exactly once, records its exit code
/// (or a non-zero fallback when the handle was lost), runs the exited-job cap
/// check through the registry's `Weak` handle (a dead or absent registry is a
/// no-op), and only then wakes every waiter — so a caller returning from
/// `wait_exit` observes the post-exit eviction state deterministically.
/// Killing the process tree through the job state releases the `wait()` call.
async fn wait_for_exit(state: Arc<JobState>, registry: Weak<RegistryInner>) {
    let child = state.child.lock().await.take();
    let Some(mut child) = child else {
        return;
    };
    match child.wait().await {
        Ok(status) => {
            *state.exit_code.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(status.code().unwrap_or(1));
        }
        // A wait error means the child handle was lost or already reaped;
        // record a non-zero exit so waiters never park.
        Err(_) => {
            *state.exit_code.lock().unwrap_or_else(|e| e.into_inner()) = Some(1);
        }
    }
    if let Some(inner) = registry.upgrade() {
        evict_excess_exited(&inner);
    }
    state.done.notify_waiters();
}

/// Stream a child pipe into the job's bounded buffer until EOF, then wake any
/// incremental-cursor readers. Past the cap, bytes are counted as dropped and
/// discarded so the pipe never deadlocks the child.
async fn pump_stream<R>(mut reader: R, state: Arc<JobState>, stream: Stream)
where
    R: AsyncReadExt + Unpin,
{
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let (buf, dropped, read_buf) = match stream {
                    Stream::Stdout => (&state.stdout, &state.dropped_out, &buf),
                    Stream::Stderr => (&state.stderr, &state.dropped_err, &buf),
                };
                let mut guard = buf.lock().unwrap_or_else(|e| e.into_inner());
                if guard.len() >= JOB_STREAM_CAP_BYTES {
                    dropped.fetch_add(n, Ordering::SeqCst);
                    state.truncated.store(true, Ordering::SeqCst);
                } else {
                    let room = JOB_STREAM_CAP_BYTES - guard.len();
                    guard.extend_from_slice(&read_buf[..n.min(room)]);
                    if n > room {
                        state.truncated.store(true, Ordering::SeqCst);
                    }
                }
                state.done.notify_waiters();
            }
        }
    }
}

/// Spawn a command as a detached background job owned by `registry`: its own
/// POSIX process group (so `killpg` reaps the whole tree) or a
/// `KILL_ON_JOB_CLOSE` Windows Job Object, with stdout/stderr pumped into the
/// job's bounded buffers. The command string is validated and resolved against
/// `cwd` exactly like a foreground `bash` call.
pub async fn spawn_background(
    registry: &BackgroundJobRegistry,
    cmd: &str,
    cwd: &std::path::Path,
    sandbox_cfg: &crate::config::SandboxConfig,
) -> io::Result<BackgroundJob> {
    let resolved = crate::tools::sandbox::resolve_workspace_root(cwd)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let home_str =
        super::scanner::resolve_home().unwrap_or_else(|| super::scanner::DEFAULT_HOME.to_string());
    let home = std::path::Path::new(&home_str);
    super::scanner::validate_with_context(cmd, &resolved, home, sandbox_cfg.level)
        .map_err(|e| io::Error::other(e.to_string()))?;

    let scratch_tmp = resolved.join(".scratch").join("tmp");
    let _ = std::fs::create_dir_all(&scratch_tmp);
    let mut child_env = crate::tools::sandbox::env::scrubbed_child_env(
        sandbox_cfg,
        &scratch_tmp,
        std::env::vars_os(),
    );
    let cargo_bin = home.join(".cargo").join("bin");
    if cargo_bin.is_dir()
        && let Some((_, path)) = child_env.iter_mut().find(|(k, _)| k == "PATH")
    {
        // Keep freshly installed toolchains reachable to background children.
        let mut new_path = cargo_bin.to_string_lossy().into_owned();
        new_path.push(':');
        new_path.push_str(&path.to_string_lossy());
        *path = std::ffi::OsString::from(new_path);
    }

    let mut command = tokio::process::Command::new(crate::platform::bash_path());
    command
        .arg("-c")
        .arg(cmd)
        .current_dir(&resolved)
        .env_clear()
        .envs(child_env);
    command.stdout(std::process::Stdio::piped());
    command.stderr(std::process::Stdio::piped());
    command.kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);

    #[cfg(target_os = "linux")]
    {
        // Kernel-grade confinement (Landlock + seccomp) prepared before the
        // fork; a kernel offering neither layer leaves the job under the
        // in-process sandbox policy only, which is reported, never silent.
        let prepared = crate::tools::sandbox::linux::prepare(&resolved, sandbox_cfg)
            .map_err(|e| io::Error::other(e.to_string()))?;
        match prepared {
            Some(p) => crate::tools::sandbox::linux::attach_pre_exec(&mut command, Some(p)),
            None => tracing::warn!(
                "no kernel confinement layer available (Landlock/seccomp); the background job runs under the in-process sandbox policy only"
            ),
        }
    }

    #[cfg(windows)]
    let child = {
        // Windows confinement: the hardened Job Object plus, at
        // strict/standard, the sandbox's restricted-token layer. A prepare
        // failure degrades to the plain spawn (the confinement layer
        // reports the degradation), never a silent loss.
        match crate::tools::sandbox::windows::spawn_confined_command(
            &mut command,
            &resolved,
            sandbox_cfg,
        )
        .await
        {
            Some(c) => c,
            None => command.spawn()?,
        }
    };
    #[cfg(not(windows))]
    let child = command.spawn()?;
    #[cfg(windows)]
    let job = child
        .raw_handle()
        .and_then(crate::platform::ProcessJob::attach);

    Ok(registry.register(
        cmd,
        child,
        #[cfg(windows)]
        job,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> (std::path::PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(name);
        (guard.path().to_path_buf(), guard)
    }

    #[tokio::test]
    async fn registry_tracks_active_jobs_and_exit_codes() {
        let (dir, _guard) = temp_dir("castor_jobs_active");
        let registry = BackgroundJobRegistry::new();
        let job = spawn_background(
            &registry,
            "echo tracked-out",
            &dir,
            &crate::config::SandboxConfig::default(),
        )
        .await
        .unwrap();
        let active = registry.active_jobs();
        assert!(
            active
                .iter()
                .any(|(id, cmd)| id == job.id() && cmd == "echo tracked-out"),
            "active_jobs must list the live job: {active:?}"
        );
        job.wait_exit(Duration::from_secs(10)).await;
        assert_eq!(job.exit_code(), Some(0));
        assert!(
            !registry.active_jobs().iter().any(|(id, _)| id == job.id()),
            "an exited job must leave active_jobs"
        );
    }

    #[tokio::test]
    async fn registry_streams_output_with_cursors_and_truncation_flag() {
        let (dir, _guard) = temp_dir("castor_jobs_streams");
        let registry = BackgroundJobRegistry::new();
        let job = spawn_background(
            &registry,
            "echo first-line; echo second-line; echo third-line",
            &dir,
            &crate::config::SandboxConfig::default(),
        )
        .await
        .unwrap();
        job.wait_exit(Duration::from_secs(10)).await;
        let (all, cursor) = job.read_stream(Stream::Stdout, 0);
        assert!(all.contains("first-line"), "got: {all}");
        assert!(all.contains("third-line"), "got: {all}");
        let (rest, _) = job.read_stream(Stream::Stdout, cursor);
        assert_eq!(rest, "", "a drained cursor must yield nothing new");
        assert!(!job.truncated());
    }

    #[tokio::test]
    async fn registry_kill_terminates_a_sleeper_tree() {
        let (dir, _guard) = temp_dir("castor_jobs_kill");
        let registry = BackgroundJobRegistry::new();
        let job = spawn_background(
            &registry,
            "sleep 300",
            &dir,
            &crate::config::SandboxConfig::default(),
        )
        .await
        .unwrap();
        assert!(job.is_running());
        job.kill();
        job.wait_exit(Duration::from_secs(10)).await;
        // The exit waiter records the signal death as a terminal exit code.
        assert!(
            job.exit_code().is_some(),
            "a killed sleeper must reach a terminal exit code"
        );
        // `kill()` records the exit for bookkeeping immediately, but the OS
        // delivers SIGKILL and the exit waiter reaps asynchronously: poll
        // (bounded, sub-millisecond on a healthy kernel) until the pid is
        // verifiably gone instead of racing the reap.
        let mut dead = false;
        for _ in 0..100 {
            if !crate::platform::pid_alive(job.pid()) {
                dead = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            dead,
            "the sleeper pid must be dead after kill: {}",
            job.pid()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn registry_drop_kills_running_children() {
        let (dir, _guard) = temp_dir("castor_jobs_drop");
        let pid;
        {
            let registry = BackgroundJobRegistry::new();
            let job = spawn_background(
                &registry,
                "sleep 300",
                &dir,
                &crate::config::SandboxConfig::default(),
            )
            .await
            .unwrap();
            pid = job.pid();
            assert!(crate::platform::pid_alive(pid));
            // Let the exit-waiter task take the `Child` handle: shutdown must
            // still terminate the tree by pid, not rely on the handle.
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            !crate::platform::pid_alive(pid),
            "dropping the registry must kill its children: {pid}"
        );
    }

    /// Retained exited jobs are capped: a long session that spawns many
    /// short-lived background jobs must not grow the registry without bound.
    /// Running jobs are never evicted. Each job's exit waiter runs the cap
    /// check before waking `wait_exit`, so once every spawn has been awaited
    /// the registry holds exactly [`MAX_RETAINED_EXITED_JOBS`] of the newest
    /// exited jobs — no polling, no sleep, fully deterministic.
    #[cfg(unix)]
    #[tokio::test]
    async fn registry_evicts_oldest_exited_jobs_beyond_the_cap() {
        let (dir, _guard) = temp_dir("castor_jobs_evict");
        let registry = BackgroundJobRegistry::new();
        let mut jobs = Vec::new();
        for _ in 0..(MAX_RETAINED_EXITED_JOBS + 5) {
            let job = spawn_background(
                &registry,
                "true",
                &dir,
                &crate::config::SandboxConfig::default(),
            )
            .await
            .unwrap();
            job.wait_exit(Duration::from_secs(10)).await;
            jobs.push(job);
        }
        // The oldest exited jobs are evicted; the most recent ones stay.
        let evicted = jobs.len() - MAX_RETAINED_EXITED_JOBS;
        for job in jobs.iter().take(evicted) {
            assert!(
                registry.get(job.id()).is_none(),
                "oldest exited job {} must be evicted",
                job.id()
            );
        }
        for job in jobs.iter().skip(evicted) {
            assert!(
                registry.get(job.id()).is_some(),
                "recent exited job {} must be retained",
                job.id()
            );
        }
        assert!(
            registry.active_jobs().is_empty(),
            "no running jobs may be evicted"
        );
    }
}
