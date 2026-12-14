//! Platform detection and OS-specific process management.

use std::sync::OnceLock;

/// Current wall-clock time as Unix-epoch milliseconds.
pub fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Liveness probe for a pid (signal 0 on Unix, PROCESS_QUERY_LIMITED_INFORMATION on Windows).
/// Conservative: a probe that errors with EPERM means the process exists and is treated as alive.
///
/// On Linux a successful `kill(pid, 0)` also reports for **zombie** (`<defunct>`) processes.
/// A zombie has already exited — it cannot execute code, heartbeat, or release its slot —
/// so we re-inspect `/proc/{pid}/status` and treat `State: Z` as dead.
#[cfg(unix)]
pub fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() as u32 {
        return true;
    }
    let r = unsafe { libc::kill(pid as i32, 0) };
    if r == 0 {
        #[cfg(target_os = "linux")]
        {
            return !is_linux_zombie(pid);
        }
        #[cfg(not(target_os = "linux"))]
        {
            return true;
        }
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(target_os = "linux")]
fn is_linux_zombie(pid: u32) -> bool {
    let path = format!("/proc/{pid}/status");
    let content = match std::fs::read_to_string(&path) {
        Ok(c) => c,
        Err(_) => return false,
    };
    content
        .lines()
        .find(|l| l.starts_with("State:"))
        .map(|l| l.trim_start_matches("State:").trim_start().starts_with('Z'))
        .unwrap_or(false)
}

#[cfg(windows)]
pub fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, ERROR_ACCESS_DENIED};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        const STILL_ACTIVE: u32 = 259;
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            // ERROR_ACCESS_DENIED means the process EXISTS but this account
            // cannot query it (mirrors Unix EPERM): treat it as alive rather
            // than falsely reclaiming its locks.
            return windows_sys::Win32::Foundation::GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut exit_code: u32 = 0;
        let success = GetExitCodeProcess(handle, &mut exit_code);
        CloseHandle(handle);
        success != 0 && exit_code == STILL_ACTIVE
    }
}

#[cfg(all(not(unix), not(windows)))]
pub fn pid_alive(_pid: u32) -> bool {
    false
}

/// Identity of the OS process-ID namespace this process's pids belong to.
///
/// A pid is only meaningful inside the namespace that minted it, and Castor
/// state dirs are routinely shared across an OS boundary (a WSL distro's
/// `~/.castor` is often a symlink to `/mnt/c/Users/<user>/.castor`). A task
/// record written by a Windows worker is therefore read by a Linux status
/// server, and `pid_alive(windows_pid)` answers "dead" for a perfectly healthy
/// worker. Consumers compare this string with the scope stamped into the record
/// (and into a slot lease) before trusting a pid probe.
static HOST_SCOPE: std::sync::LazyLock<String> = std::sync::LazyLock::new(host_scope_detect);

fn host_scope_detect() -> String {
    if cfg!(windows) {
        // Windows pids are machine-wide for every Windows process.
        return "windows".to_string();
    }
    if cfg!(target_os = "linux") {
        // A Linux pid is only reuse-proof within one kernel boot, and a WSL
        // distro is a different namespace from the Windows host that shares
        // the same state directory.
        return match std::fs::read_to_string("/proc/sys/kernel/random/boot_id") {
            Ok(id) => format!("linux:{}", id.trim()),
            Err(_) => "linux:unknown".to_string(),
        };
    }
    format!("{}:unknown", std::env::consts::OS)
}

/// The namespace token for this process (see [`host_scope_detect`]).
pub fn host_scope() -> &'static str {
    HOST_SCOPE.as_str()
}

/// The Linux kernel boot id (`/proc/sys/kernel/random/boot_id`), or `None`
/// on non-Linux or when unreadable. Pids are only reuse-proof within one
/// boot: a pid record stamped with a different boot id names a process that
/// cannot exist on this boot and must never be probed or signalled.
pub fn linux_boot_id() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// True when `scope` — as stamped at dispatch time — belongs to this host's pid
/// namespace. Records written before scopes were stamped carry `None` and are
/// assumed local, so a same-host reader keeps the exact previous behaviour.
pub fn pid_scope_is_local(scope: Option<&str>) -> bool {
    match scope {
        None => true,
        Some(s) => s == host_scope(),
    }
}

/// True when this process runs inside WSL (any distro, WSL1 or WSL2).
///
/// Detection order: the env markers WSL always sets (`WSL_DISTRO_NAME`,
/// `WSL_INTEROP`), then the kernel release string (`microsoft` / `WSL2`).
/// Always `false` on non-Linux targets.
pub fn is_wsl() -> bool {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("WSL_DISTRO_NAME").is_some()
            || std::env::var_os("WSL_INTEROP").is_some()
        {
            return true;
        }
        if let Ok(release) = std::fs::read_to_string("/proc/sys/kernel/osrelease") {
            let lower = release.to_ascii_lowercase();
            return lower.contains("microsoft") || lower.contains("wsl");
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// The Windows `cmd.exe` reachable from this process, for executing
/// Windows-authored commands through WSL interop.
///
/// Inside WSL: the canonical `C:\Windows\System32\cmd.exe` mount path
/// (`/mnt/c/Windows/System32/cmd.exe`, executable via the binfmt interop
/// layer), falling back to a `cmd.exe` on PATH. On native Windows: the
/// `ComSpec` value (fallback `cmd.exe`). `None` on other POSIX hosts —
/// there is no way to run a Windows command there.
pub fn wsl_cmd_exe() -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    {
        Some(
            std::env::var_os("ComSpec")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from("cmd.exe")),
        )
    }
    #[cfg(unix)]
    {
        if is_wsl() {
            let canonical = std::path::PathBuf::from("/mnt/c/Windows/System32/cmd.exe");
            if canonical.is_file() {
                return Some(canonical);
            }
            // Fallback: a `cmd.exe` earlier on PATH (e.g. a Windows Tools
            // directory mounted into WSL's PATH).
            if let Some(path) = std::env::var_os("PATH") {
                for dir in std::env::split_paths(&path) {
                    let candidate = dir.join("cmd.exe");
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }
    #[cfg(not(any(windows, unix)))]
    {
        None
    }
}

/// Normalize a Windows command string for `cmd.exe /d /s /c` execution:
/// strips a redundant leading `cmd` / `cmd.exe` + `/c` prefix (case-
/// insensitively) so the interpreter is not nested inside itself.
pub fn normalize_cmd_command(cmd: &str) -> String {
    let trimmed = cmd.trim_start();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let head = parts.next().unwrap_or("");
    let rest = parts.next().map(str::trim_start).unwrap_or("");
    let head_base = head.rsplit(['/', '\\']).next().unwrap_or(head);
    let head_is_cmd =
        head_base.eq_ignore_ascii_case("cmd") || head_base.eq_ignore_ascii_case("cmd.exe");
    if head_is_cmd {
        let mut rest_parts = rest.splitn(2, char::is_whitespace);
        let flag = rest_parts.next().unwrap_or("");
        if flag.eq_ignore_ascii_case("/c") || flag.eq_ignore_ascii_case("/k") {
            return rest_parts.next().unwrap_or("").trim().to_string();
        }
    }
    trimmed.to_string()
}

/// Clear `HANDLE_FLAG_INHERIT` on this process's std handles (Windows only).
///
/// `CreateProcessW` with `bInheritHandles = TRUE` (what `std::process` uses on
/// Windows) passes every handle whose inherit flag is set into the child. The
/// process's std handles are inheritable by default, so a detached child
/// spawned while the caller's stdout/stderr were piped (e.g. `cargo test |
/// tail`, an MCP client pipe) would inherit those pipe write-ends and keep
/// them open after the spawner exits — the upstream reader then never sees
/// EOF and blocks forever. Clearing the flag here does not affect a child's
/// explicit `Stdio::null()` / log-file redirects, which the child receives
/// through its own startup info.
#[cfg(windows)]
pub fn clear_std_handle_inherit() {
    use windows_sys::Win32::Foundation::{
        HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, SetHandleInformation,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    for handle in [
        unsafe { GetStdHandle(STD_INPUT_HANDLE) },
        unsafe { GetStdHandle(STD_OUTPUT_HANDLE) },
        unsafe { GetStdHandle(STD_ERROR_HANDLE) },
    ] {
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            continue;
        }
        unsafe {
            SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
        }
    }
}

/// Terminate a process and its whole process group.
///
/// Unix: signals the `-pid` process group first — effective when the child
/// was spawned as its own group leader (`process_group(0)` / `setsid`), since
/// the group id then equals the child pid — and then signals the pid itself,
/// so a child that was never group-leader is still terminated directly.
/// Windows: `taskkill /F /T` walks the process tree.
pub fn kill_process_tree(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(unix)]
    unsafe {
        libc::kill(-(pid as i32), libc::SIGKILL);
        libc::kill(pid as i32, libc::SIGKILL);
    }
    #[cfg(windows)]
    {
        match std::process::Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .output()
        {
            Ok(out) => {
                if !out.status.success() && pid_alive(pid) {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    tracing::warn!(
                        pid,
                        status = ?out.status.code(),
                        stderr = %stderr.trim(),
                        "taskkill failed while process is still alive"
                    );
                }
            }
            Err(e) => {
                tracing::warn!(pid, error = %e, "failed to spawn taskkill");
            }
        }
    }
}

/// RAII guard for a Windows Job Object configured with
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Assigning a spawned child process
/// ensures the Windows kernel terminates the entire process tree (including
/// MSYS2 / Git Bash pipeline grandchildren) on [`Self::terminate`] or drop.
#[cfg(windows)]
pub struct ProcessJob {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for ProcessJob {}
#[cfg(windows)]
unsafe impl Sync for ProcessJob {}

#[cfg(windows)]
impl ProcessJob {
    /// Create a job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` and
    /// assign `process_handle` to it. Returns `None` if the OS refuses job
    /// creation or assignment.
    pub fn attach(process_handle: std::os::windows::io::RawHandle) -> Option<Self> {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                let err = std::io::Error::last_os_error();
                tracing::warn!(error = %err, "CreateJobObjectW failed when attaching ProcessJob");
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                CloseHandle(job);
                tracing::warn!(
                    error = %err,
                    "SetInformationJobObject failed when attaching ProcessJob"
                );
                return None;
            }
            if AssignProcessToJobObject(job, process_handle as _) == 0 {
                let err = std::io::Error::last_os_error();
                CloseHandle(job);
                tracing::warn!(
                    error = %err,
                    "AssignProcessToJobObject failed when attaching ProcessJob"
                );
                return None;
            }
            Some(Self { handle: job })
        }
    }

    /// Terminate every process currently assigned to this job object.
    pub fn terminate(&self, exit_code: u32) {
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        unsafe {
            let _ = TerminateJobObject(self.handle, exit_code);
        }
    }
}

#[cfg(windows)]
impl Drop for ProcessJob {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        unsafe {
            CloseHandle(self.handle);
        }
    }
}

/// Translates a path to the host environment's native path format.
///
/// Windows: normalizes Windows drive-letter paths to canonical backslash form
/// (e.g. `d:/foo/bar` -> `D:\foo\bar`); other paths pass through unchanged.
/// POSIX: returns the path unchanged (paths are already native).
pub fn to_host_path(p: impl AsRef<std::path::Path>) -> std::path::PathBuf {
    let path = p.as_ref();
    #[cfg(unix)]
    {
        return path.to_path_buf();
    }
    #[cfg(windows)]
    {
        return std::path::PathBuf::from(to_windows_path(path));
    }
    #[allow(unreachable_code)]
    path.to_path_buf()
}

/// RAII guard for a test-owned temporary directory.
///
/// Creates the directory on construction and removes it on drop, so a test
/// (or a panicking test) never leaks temp residue. Windows removal goes
/// through `std::fs::remove_dir_all`, which unlinks symlink/junction fixtures
/// *without* following them — so a workspace containing symlink escapes
/// (e.g. `castor_sandbox_*` policy fixtures) is cleaned up completely instead
/// of leaving dangling reparse points behind.
#[cfg(any(test, feature = "castor-test-support"))]
pub struct TempDirGuard {
    path: std::path::PathBuf,
}

#[cfg(any(test, feature = "castor-test-support"))]
impl TempDirGuard {
    /// Creates `<temp_dir()>/<prefix>_<pid>_<n>` (creating parent dirs as
    /// needed) and returns the guard. The directory exists on return.
    pub fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    /// The guarded directory path.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

#[cfg(any(test, feature = "castor-test-support"))]
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        // `remove_dir_all` removes symlinks/junctions as entries without
        // traversing them. Windows can lag a few ms behind process exit
        // releasing directory handles, and a `kill_on_drop` child spawned by a
        // test only gets its kill signal after this guard drops (destructured
        // bindings drop in reverse declaration order — the guard is last), so a
        // single attempt can hit a transient sharing violation and leak the
        // directory. Retry briefly on non-NotFound errors; this also covers a
        // telemetry rollup task holding `castor_tel_*` files momentarily after
        // the test body ends.
        for _ in 0..10 {
            match std::fs::remove_dir_all(&self.path) {
                Ok(()) => return,
                // Already gone: nothing to clean, stop retrying.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
    }
}

/// Normalizes a Windows path to canonical `D:\...` backslash form.
///
/// Handles:
/// - Windows drive-letter paths (normalizing separators and upper-casing the drive).
/// - Preserves non-drive paths as-is.
pub fn to_windows_path(p: impl AsRef<std::path::Path>) -> String {
    let s = p.as_ref().to_string_lossy();
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        let drive = (bytes[0] as char).to_ascii_uppercase();
        let rest = if bytes.len() >= 3 && (bytes[2] == b'\\' || bytes[2] == b'/') {
            &trimmed[3..]
        } else {
            &trimmed[2..]
        };
        let clean_rest = rest.replace('/', "\\");
        let trimmed_rest = clean_rest.trim_start_matches('\\');
        if trimmed_rest.is_empty() {
            format!("{drive}:\\")
        } else {
            format!("{drive}:\\{trimmed_rest}")
        }
    } else {
        trimmed.to_string()
    }
}

#[cfg(any(windows, test))]
const WINDOWS_GIT_BASH_CANDIDATES: [&str; 4] = [
    r"C:\Program Files\Git\bin\bash.exe",
    r"C:\Program Files (x86)\Git\bin\bash.exe",
    r"C:\Program Files\Git\usr\bin\bash.exe",
    r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
];

#[cfg(any(windows, test))]
fn env_git_bash_candidates_from(
    var_fn: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Vec<std::path::PathBuf> {
    let mut candidates = Vec::new();
    for var in [
        "LOCALAPPDATA",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramW6432",
    ] {
        let Some(val) = var_fn(var) else {
            continue;
        };
        if val.is_empty() {
            continue;
        }
        let base = std::path::PathBuf::from(val);
        let git_dir = if var == "LOCALAPPDATA" {
            base.join("Programs").join("Git")
        } else {
            base.join("Git")
        };
        candidates.push(git_dir.join("bin").join("bash.exe"));
        candidates.push(git_dir.join("usr").join("bin").join("bash.exe"));
    }
    candidates
}

/// Returns candidate Git for Windows `bash.exe` paths derived from
/// `%LOCALAPPDATA%\Programs\Git`, `%ProgramFiles%\Git`,
/// `%ProgramFiles(x86)%\Git`, and `%ProgramW6432%\Git`
/// (`bin\bash.exe` and `usr\bin\bash.exe` for each).
#[cfg(any(windows, test))]
fn env_git_bash_candidates() -> Vec<std::path::PathBuf> {
    env_git_bash_candidates_from(|k| std::env::var_os(k))
}

/// Returns `true` when `path` is the Windows WSL stub
/// (`System32\bash.exe` or `SysWOW64\bash.exe`).
#[cfg(any(windows, test))]
fn is_wsl_bash_stub(path: &std::path::Path) -> bool {
    let lower = path
        .to_string_lossy()
        .replace('/', "\\")
        .to_ascii_lowercase();
    lower.ends_with(r"\system32\bash.exe") || lower.ends_with(r"\syswow64\bash.exe")
}

/// Selects the first non-stub, existing `bash.exe` path from `where.exe bash.exe`
/// output, skipping `System32\bash.exe` and `SysWOW64\bash.exe`.
#[cfg(any(windows, test))]
fn select_bash_from_where_output_with(
    stdout: &str,
    exists: impl Fn(&std::path::Path) -> bool,
) -> Option<std::path::PathBuf> {
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let candidate = std::path::Path::new(trimmed);
        if !is_wsl_bash_stub(candidate) && exists(candidate) {
            return Some(candidate.to_path_buf());
        }
    }
    None
}

/// Resolves `bash.exe` relative to a discovered `git.exe` path
/// (`<git_dir>\<subdir>\git.exe`), preferring `bin\bash.exe` and falling back
/// to `usr\bin\bash.exe`.
#[cfg(any(windows, test))]
fn bash_from_git_exe(git_path: &std::path::Path) -> Option<std::path::PathBuf> {
    let git_dir = git_path.parent()?.parent()?;
    [
        git_dir.join("bin").join("bash.exe"),
        git_dir.join("usr").join("bin").join("bash.exe"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}

/// Resolved bash path, memoized for the process lifetime: resolution can
/// spawn `where.exe` probes, and only a successfully resolved (existing)
/// path is cached — the bare `"bash"` fallback is never memoized, so a host
/// where resolution failed can succeed on a later call.
static BASH_PATH: OnceLock<std::path::PathBuf> = OnceLock::new();

/// Returns the path to the bash executable.
///
/// On Windows, prefers Git for Windows bash (`bin\bash.exe`, falling back to
/// `usr\bin\bash.exe`) over Windows' System32 `bash.exe` stub (which redirects
/// to WSL). A successfully resolved path is cached after the first call.
pub fn bash_path() -> std::path::PathBuf {
    BASH_PATH.get().cloned().unwrap_or_else(resolve_bash_path)
}

fn resolve_bash_path() -> std::path::PathBuf {
    let resolved = resolve_bash_path_inner();
    // Only a RESOLVED (existing) path is memoized: the bare `"bash"`
    // fallback means resolution failed on this host, and permanently caching
    // it would freeze that negative answer for the process lifetime even
    // after Git Bash (or any candidate) appears. A later call re-resolves.
    if resolved.is_file() {
        // `set` only fails if another thread raced us; either value is correct.
        let _ = BASH_PATH.set(resolved.clone());
    }
    resolved
}

fn resolve_bash_path_inner() -> std::path::PathBuf {
    #[cfg(windows)]
    {
        for candidate in env_git_bash_candidates() {
            if candidate.is_file() {
                return candidate;
            }
        }
        for candidate in WINDOWS_GIT_BASH_CANDIDATES {
            let p = std::path::Path::new(candidate);
            if p.is_file() {
                return p.to_path_buf();
            }
        }
        if let Ok(output) = std::process::Command::new("where.exe")
            .arg("git.exe")
            .output()
            && output.status.success()
        {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                let git_path = std::path::Path::new(line.trim());
                if let Some(bash_bin) = bash_from_git_exe(git_path) {
                    return bash_bin;
                }
            }
        }
        if let Ok(output) = std::process::Command::new("where.exe")
            .arg("bash.exe")
            .output()
            && output.status.success()
        {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(bash_bin) = select_bash_from_where_output_with(&stdout, |p| p.is_file()) {
                return bash_bin;
            }
        }
    }
    std::path::PathBuf::from("bash")
}

/// Parses a Windows WSL UNC path (`\\wsl.localhost\<distro>\<posix>` or
/// `\\wsl$\<distro>\<posix>`, including the `\\?\UNC\` long-path form) into
/// the distro name and the in-distro POSIX path.
///
/// Returns `None` for any other path. A WSL UNC path cannot be used as a
/// Windows process working directory (`CreateProcess` rejects UNC current
/// directories), so the shell executor runs the command inside the distro
/// instead of spawning Git Bash in that directory.
#[cfg(any(windows, test))]
pub fn wsl_unc_target(path: &std::path::Path) -> Option<(String, String)> {
    let raw = path.to_string_lossy().replace('/', "\\");
    let rest = raw
        .strip_prefix(r"\\?\UNC\")
        .or_else(|| raw.strip_prefix(r"\\"))?;
    let mut parts = rest.splitn(3, '\\');
    let server = parts.next()?;
    if !server.eq_ignore_ascii_case("wsl.localhost") && !server.eq_ignore_ascii_case("wsl$") {
        return None;
    }
    let distro = parts.next().filter(|d| !d.is_empty())?;
    let tail = parts.next().unwrap_or("");
    let posix = if tail.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", tail.trim_start_matches('\\').replace('\\', "/"))
    };
    Some((distro.to_string(), posix))
}

/// True when `path` is a WSL UNC share (`\\wsl.localhost\<distro>\...`).
///
/// Available on every platform so call sites do not need their own `cfg`:
/// builds without a WSL bridge always answer `false`.
pub fn is_wsl_unc(path: &std::path::Path) -> bool {
    #[cfg(windows)]
    {
        wsl_unc_target(path).is_some()
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

/// The `wsl.exe` launcher used to run commands inside a WSL distro.
#[cfg(any(windows, test))]
pub fn wsl_exe() -> std::path::PathBuf {
    let root = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
    root.join("System32").join("wsl.exe")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_to_host_path() {
        #[cfg(unix)]
        {
            // POSIX: paths are already native, no translation.
            assert_eq!(
                to_host_path("D:\\LLM_Ecosystem"),
                std::path::PathBuf::from("D:\\LLM_Ecosystem")
            );
            assert_eq!(
                to_host_path("/home/alice/project"),
                std::path::PathBuf::from("/home/alice/project")
            );
            assert_eq!(
                to_host_path("relative/path"),
                std::path::PathBuf::from("relative/path")
            );
        }
        #[cfg(windows)]
        {
            assert_eq!(
                to_host_path("D:\\LLM_Ecosystem"),
                std::path::PathBuf::from("D:\\LLM_Ecosystem")
            );
            assert_eq!(
                to_host_path("d:/LLM_Ecosystem/scripts"),
                std::path::PathBuf::from("D:\\LLM_Ecosystem\\scripts")
            );
            assert_eq!(
                to_host_path("relative/path"),
                std::path::PathBuf::from("relative/path")
            );
        }
    }

    #[test]
    fn test_to_windows_path() {
        assert_eq!(to_windows_path("D:\\LLM_Ecosystem"), "D:\\LLM_Ecosystem");
        assert_eq!(to_windows_path("d:/LLM_Ecosystem"), "D:\\LLM_Ecosystem");
        assert_eq!(to_windows_path("d:"), "D:\\");
        assert_eq!(to_windows_path("relative/path"), "relative/path");
        assert_eq!(to_windows_path("/tmp/castor-x"), "/tmp/castor-x");
    }

    #[test]
    fn test_windows_git_bash_candidates_and_usr_bin_fallback() {
        assert_eq!(
            WINDOWS_GIT_BASH_CANDIDATES,
            [
                r"C:\Program Files\Git\bin\bash.exe",
                r"C:\Program Files (x86)\Git\bin\bash.exe",
                r"C:\Program Files\Git\usr\bin\bash.exe",
                r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
            ]
        );

        let root = std::env::temp_dir().join(format!(
            "castor_platform_bash_fallback_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let cmd_dir = root.join("cmd");
        let bin_dir = root.join("bin");
        let usr_bin_dir = root.join("usr").join("bin");
        std::fs::create_dir_all(&cmd_dir).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&usr_bin_dir).unwrap();

        let git_exe = cmd_dir.join("git.exe");
        std::fs::write(&git_exe, b"").unwrap();
        assert_eq!(bash_from_git_exe(&git_exe), None);

        let usr_bin_bash = usr_bin_dir.join("bash.exe");
        std::fs::write(&usr_bin_bash, b"").unwrap();
        assert_eq!(
            bash_from_git_exe(&git_exe),
            Some(usr_bin_bash.clone()),
            "should fall back to <git_dir>/usr/bin/bash.exe when bin/bash.exe is absent"
        );

        let bin_bash = bin_dir.join("bash.exe");
        std::fs::write(&bin_bash, b"").unwrap();
        assert_eq!(
            bash_from_git_exe(&git_exe),
            Some(bin_bash),
            "should prefer <git_dir>/bin/bash.exe when both exist"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_env_git_bash_candidates_and_system32_filtering() {
        let _ = env_git_bash_candidates();

        let candidates = env_git_bash_candidates_from(|key| match key {
            "LOCALAPPDATA" => Some("local_app".into()),
            "ProgramFiles" => Some("prog_files".into()),
            "ProgramFiles(x86)" => Some("prog_files_x86".into()),
            "ProgramW6432" => Some("prog_w6432".into()),
            _ => None,
        });
        assert_eq!(
            candidates,
            vec![
                std::path::PathBuf::from("local_app")
                    .join("Programs")
                    .join("Git")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("local_app")
                    .join("Programs")
                    .join("Git")
                    .join("usr")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("prog_files")
                    .join("Git")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("prog_files")
                    .join("Git")
                    .join("usr")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("prog_files_x86")
                    .join("Git")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("prog_files_x86")
                    .join("Git")
                    .join("usr")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("prog_w6432")
                    .join("Git")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("prog_w6432")
                    .join("Git")
                    .join("usr")
                    .join("bin")
                    .join("bash.exe"),
            ]
        );

        assert!(is_wsl_bash_stub(std::path::Path::new(
            r"C:\Windows\System32\bash.exe"
        )));
        assert!(is_wsl_bash_stub(std::path::Path::new(
            r"c:\windows\syswow64\bash.exe"
        )));
        assert!(!is_wsl_bash_stub(std::path::Path::new(
            r"D:\Scoop\shims\bash.exe"
        )));

        let where_stdout = "\
C:\\Windows\\System32\\bash.exe\r\n\
C:\\Windows\\SysWOW64\\bash.exe\r\n\
D:\\Tools\\Git\\bin\\bash.exe\r\n";
        let picked = select_bash_from_where_output_with(where_stdout, |_| true);
        assert_eq!(
            picked,
            Some(std::path::PathBuf::from(r"D:\Tools\Git\bin\bash.exe"))
        );

        let only_stubs = "C:\\Windows\\System32\\bash.exe\nC:\\Windows\\SysWOW64\\bash.exe\n";
        assert_eq!(
            select_bash_from_where_output_with(only_stubs, |_| true),
            None
        );
    }

    #[test]
    fn wsl_unc_paths_map_to_distro_and_posix_path() {
        assert_eq!(
            wsl_unc_target(std::path::Path::new(
                r"\\wsl.localhost\Ubuntu\home\apath\Work\temp"
            )),
            Some(("Ubuntu".to_string(), "/home/apath/Work/temp".to_string()))
        );
        assert_eq!(
            wsl_unc_target(std::path::Path::new(r"\\wsl$\Ubuntu\home\apath")),
            Some(("Ubuntu".to_string(), "/home/apath".to_string()))
        );
        assert_eq!(
            wsl_unc_target(std::path::Path::new(
                r"\\?\UNC\wsl.localhost\Ubuntu\srv\app"
            )),
            Some(("Ubuntu".to_string(), "/srv/app".to_string()))
        );
        assert_eq!(
            wsl_unc_target(std::path::Path::new(r"\\wsl.localhost\Ubuntu")),
            Some(("Ubuntu".to_string(), "/".to_string()))
        );
        assert_eq!(
            wsl_unc_target(std::path::Path::new(r"D:\usecastor\castor")),
            None
        );
        assert_eq!(
            wsl_unc_target(std::path::Path::new(r"\\server\share\dir")),
            None
        );
    }

    #[test]
    fn normalize_cmd_command_strips_redundant_prefixes() {
        // The exact WSL-shared-config shape: a redundant `cmd /c` prefix is
        // dropped so the interop cmd.exe is not nested inside itself.
        assert_eq!(
            normalize_cmd_command("cmd /c D:\\LLM\\start.bat"),
            "D:\\LLM\\start.bat"
        );
        assert_eq!(normalize_cmd_command("cmd.exe /c echo hi"), "echo hi");
        assert_eq!(normalize_cmd_command("CMD /C x.bat"), "x.bat");
        assert_eq!(normalize_cmd_command("cmd /k stay.exe"), "stay.exe");
        // Bare /c without a cmd head is left untouched.
        assert_eq!(normalize_cmd_command("/c echo hi"), "/c echo hi");
        // A non-cmd head is left untouched.
        assert_eq!(normalize_cmd_command("foo.bat /c"), "foo.bat /c");
        // Empty-ish inputs are safe.
        assert_eq!(normalize_cmd_command(""), "");
        assert_eq!(normalize_cmd_command("cmd"), "cmd");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wsl_cmd_exe_resolves_on_wsl_and_is_absent_off_wsl() {
        // Inside WSL the canonical interop path must resolve; the env probe
        // must at least not panic. Off-WSL the function may return None.
        let exe = wsl_cmd_exe();
        if is_wsl() {
            assert!(exe.is_some(), "WSL must resolve a cmd.exe interop path");
        }
    }

    /// `bash_path` must memoize only a resolved (existing) path: the bare
    /// `"bash"` fallback is never permanently cached, so a host where the
    /// first resolution failed can succeed on a later call.
    #[test]
    fn bash_path_never_memoizes_the_fallback() {
        let path = bash_path();
        if path.is_file() {
            // Resolved: the memo must hold exactly this path.
            assert_eq!(BASH_PATH.get(), Some(&path));
        } else {
            // Fallback ("bash" on PATH or a bare name): must NOT be memoized.
            assert!(
                BASH_PATH.get().is_none(),
                "the unresolved bash fallback must never be memoized"
            );
        }
    }

    /// `now_epoch_ms` reflects the wall clock: it is far past 2024 and
    /// monotonic-forward across successive reads.
    #[test]
    fn now_epoch_ms_is_sane_and_monotonic() {
        let first = now_epoch_ms();
        assert!(
            first > 1_704_067_200_000,
            "epoch ms must be past Jan 2024, got {first}"
        );
        let second = now_epoch_ms();
        assert!(second >= first, "clock reads must not go backwards");
    }

    /// Pid 0 is never a live process; the calling process's own pid is
    /// always alive.
    #[test]
    fn pid_alive_zero_is_dead_and_self_is_alive() {
        assert!(!pid_alive(0));
        assert!(pid_alive(std::process::id()));
    }

    /// The host scope token is never empty, matches the documented shape for
    /// this platform, and `pid_scope_is_local` accepts `None` plus an exact
    /// self-match while rejecting foreign scopes.
    #[test]
    fn host_scope_and_pid_scope_locality() {
        let scope = host_scope();
        assert!(!scope.is_empty());
        if cfg!(windows) {
            assert_eq!(scope, "windows");
        } else if cfg!(target_os = "linux") {
            assert!(
                scope == "linux:unknown" || scope.starts_with("linux:"),
                "linux scope must carry the boot id: {scope}"
            );
        }
        assert!(pid_scope_is_local(None), "unstamped records stay local");
        assert!(pid_scope_is_local(Some(scope)));
        assert!(!pid_scope_is_local(Some("definitely-not-this-host")));
    }

    /// The Linux boot id, when present, is a non-empty trimmed token; on
    /// other platforms it is absent.
    #[test]
    fn linux_boot_id_shape() {
        #[cfg(target_os = "linux")]
        {
            if let Some(id) = linux_boot_id() {
                assert!(!id.is_empty());
                assert_eq!(id, id.trim(), "boot id must be trimmed");
                assert!(!id.contains('\n'));
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            assert!(linux_boot_id().is_none());
        }
    }

    /// WSL detection answers without panicking, and when it reports `true`
    /// the WSL interop `cmd.exe` resolves.
    #[test]
    fn is_wsl_is_consistent_with_cmd_exe() {
        if is_wsl() {
            assert!(
                wsl_cmd_exe().is_some(),
                "WSL hosts must resolve a cmd.exe interop path"
            );
        }
    }

    /// `wsl.exe` resolves under `SystemRoot\System32` on Windows and falls
    /// back to the canonical `C:\Windows` root when `SystemRoot` is unset.
    #[cfg(windows)]
    #[test]
    fn wsl_exe_anchors_under_system_root() {
        let exe = wsl_exe();
        assert_eq!(exe.file_name().and_then(|s| s.to_str()), Some("wsl.exe"));
        assert_eq!(
            exe.parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str()),
            Some("System32")
        );
        let root = std::env::var_os("SystemRoot").map(std::path::PathBuf::from);
        let expected_root = root.unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        assert_eq!(exe, expected_root.join("System32").join("wsl.exe"));
    }

    /// `kill_process_tree(0)` is a no-op guard: it returns without
    /// signalling anything.
    #[test]
    fn kill_process_tree_zero_is_a_noop() {
        kill_process_tree(0);
    }

    /// `to_windows_path` normalization corners: bare drive, drive with a
    /// separator directly after the colon, empty/whitespace input, and the
    /// non-drive passthrough.
    #[test]
    fn to_windows_path_edge_shapes() {
        assert_eq!(to_windows_path(""), "");
        assert_eq!(to_windows_path("   "), "");
        assert_eq!(to_windows_path("e:"), "E:\\");
        assert_eq!(to_windows_path("e:\\tools"), "E:\\tools");
        assert_eq!(to_windows_path("z:/a/b/c"), "Z:\\a\\b\\c");
        assert_eq!(to_windows_path("relative"), "relative");
    }

    /// `env_git_bash_candidates_from` skips unset and empty variables while
    /// keeping the per-variable `bin` / `usr\bin` pairing.
    #[test]
    fn env_git_bash_candidates_skips_missing_and_empty_vars() {
        let candidates = env_git_bash_candidates_from(|key| match key {
            "LOCALAPPDATA" => Some(String::new().into()),
            "ProgramFiles" => Some("pf".into()),
            _ => None,
        });
        assert_eq!(
            candidates,
            vec![
                std::path::PathBuf::from("pf")
                    .join("Git")
                    .join("bin")
                    .join("bash.exe"),
                std::path::PathBuf::from("pf")
                    .join("Git")
                    .join("usr")
                    .join("bin")
                    .join("bash.exe"),
            ]
        );
    }

    /// `select_bash_from_where_output_with` skips blank lines, honors the
    /// existence predicate, and returns `None` when every candidate fails.
    #[test]
    fn select_bash_skips_blank_lines_and_missing_files() {
        let stdout = "\r\n   \r\nC:\\Tools\\git\\bin\\bash.exe\r\n";
        assert_eq!(
            select_bash_from_where_output_with(stdout, |p| p
                .to_string_lossy()
                .contains("bin\\bash.exe")),
            Some(std::path::PathBuf::from(r"C:\Tools\git\bin\bash.exe"))
        );
        assert_eq!(select_bash_from_where_output_with(stdout, |_| false), None);
        assert_eq!(select_bash_from_where_output_with("", |_| true), None);
    }

    /// `bash_from_git_exe` needs two directory levels above `git.exe`; a
    /// shallow path yields `None`.
    #[test]
    fn bash_from_git_exe_needs_two_parent_levels() {
        assert_eq!(bash_from_git_exe(std::path::Path::new("git.exe")), None);
        assert_eq!(
            bash_from_git_exe(std::path::Path::new("cmd\\git.exe")),
            None
        );
    }

    /// `wsl_unc_target` rejects an empty distro segment and matches the
    /// server name case-insensitively.
    #[test]
    fn wsl_unc_target_rejects_empty_distro_and_matches_case_insensitively() {
        assert_eq!(
            wsl_unc_target(std::path::Path::new(r"\\wsl.localhost\")),
            None
        );
        assert_eq!(
            wsl_unc_target(std::path::Path::new(r"\\WSL.LOCALHOST\Ubuntu\srv")),
            Some(("Ubuntu".to_string(), "/srv".to_string()))
        );
    }
}
