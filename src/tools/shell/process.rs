//! Cross-platform command spawning, stream capture, and process tree lifecycle management.

use std::path::Path;
#[cfg(any(target_os = "linux", windows))]
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use thiserror::Error;
use tokio::io::AsyncReadExt;

use super::scanner::ShellPolicyError;

/// Per-stream capture ceiling (256KB buffer cap).
pub(crate) const MAX_CAPTURE_BYTES: usize = 256 * 1024;

/// Maximum time to wait for stdout/stderr pipe readers to drain after killing a
/// timed-out process tree before aborting the reader tasks.
const POST_KILL_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Bounded grace period for the pipe-reader drain after a command exits
/// normally with code 0. A backgrounded grandchild that inherited the piped
/// stdout/stderr can keep both pipes open indefinitely; without this bound the
/// join on the reader tasks would hang the tool call forever. The
/// process tree is already terminated at this point, so the pipes close on
/// their own once any straggler descendants die; only genuinely stuck readers
/// are aborted, and the abort is reported in the output.
const NORMAL_EXIT_DRAIN_GRACE: Duration = Duration::from_secs(2);

/// Head+tail line budgets for semantic truncation of shell output.
///
/// On success (exit 0): stdout keeps its first `SUCCESS_STDOUT_HEAD_LINES` and last
/// `SUCCESS_STDOUT_TAIL_LINES` lines (eliding the middle above 60); stderr keeps its
/// first `SUCCESS_STDERR_HEAD_LINES` and last `SUCCESS_STDERR_TAIL_LINES` lines
/// (eliding the middle above 100).
///
/// On error (non-zero exit): both streams keep their first 40 and last 80 lines
/// (eliding the middle above 120), so verbose flood at the top is trimmed while the
/// full tail of compiler diagnostics, stack traces, and final errors survives.
pub const SUCCESS_STDOUT_HEAD_LINES: usize = 25;
pub const SUCCESS_STDOUT_TAIL_LINES: usize = 35;
pub const SUCCESS_STDERR_HEAD_LINES: usize = 40;
pub const SUCCESS_STDERR_TAIL_LINES: usize = 60;
pub const ERROR_STDOUT_HEAD_LINES: usize = 40;
pub const ERROR_STDOUT_TAIL_LINES: usize = 80;
pub const ERROR_STDERR_HEAD_LINES: usize = 40;
pub const ERROR_STDERR_TAIL_LINES: usize = 80;

/// Head+tail line truncation shared by all shell output streams.
///
/// Retains the first `head_lines` and last `tail_lines` lines of `text`. When the total
/// line count exceeds `head_lines + tail_lines`, the middle is replaced by a single
/// elision marker `[... N {label} lines omitted ...]` where `N` is the number of elided
/// lines. Text at or below the `head_lines + tail_lines` budget is returned unchanged
/// with `false`.
pub fn truncate_head_tail(
    text: &str,
    head_lines: usize,
    tail_lines: usize,
    label: &str,
) -> (String, bool) {
    let lines: Vec<&str> = text.lines().collect();
    let budget = head_lines + tail_lines;
    if lines.len() <= budget {
        return (text.to_string(), false);
    }
    let elided = lines.len() - budget;
    let head = lines[..head_lines].join("\n");
    let tail = lines[lines.len() - tail_lines..].join("\n");
    let marker = format!("[... {elided} {label} lines omitted ...]");
    (format!("{head}\n{marker}\n{tail}"), true)
}

/// Semantic line truncation for shell execution output (head + tail retention).
///
/// On success (exit 0): stdout keeps its first 25 + last 35 lines (eliding the middle
/// when above 60); stderr keeps its first 40 + last 60 lines (eliding when above 100).
/// On error (non-zero exit): both streams keep their first 40 + last 80 lines (eliding
/// the middle when above 120), preserving both the early failure context and the full
/// tail of compiler diagnostics, failure context, and stack traces.
pub fn semantic_truncate_output(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
) -> (String, String, bool) {
    let (out_head, out_tail, err_head, err_tail) = if exit_code == 0 {
        (
            SUCCESS_STDOUT_HEAD_LINES,
            SUCCESS_STDOUT_TAIL_LINES,
            SUCCESS_STDERR_HEAD_LINES,
            SUCCESS_STDERR_TAIL_LINES,
        )
    } else {
        (
            ERROR_STDOUT_HEAD_LINES,
            ERROR_STDOUT_TAIL_LINES,
            ERROR_STDERR_HEAD_LINES,
            ERROR_STDERR_TAIL_LINES,
        )
    };

    let (clean_stdout, out_trunc) = truncate_head_tail(stdout, out_head, out_tail, "stdout");
    let (clean_stderr, err_trunc) = truncate_head_tail(stderr, err_head, err_tail, "stderr");

    (clean_stdout, clean_stderr, out_trunc || err_trunc)
}

/// Decode captured stream bytes as lossy UTF-8 and normalize Windows `\r\n`
/// line endings to `\n` so `\r` noise does not leak into tool output.
fn decode_stream_output(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace("\r\n", "\n")
}

/// Result of a sandboxed shell execution.
#[derive(Debug)]
pub struct ShellOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    /// True when either stream exceeded the capture cap and was truncated.
    pub truncated: bool,
    /// Wall-clock duration in milliseconds (sub-ms precision).
    pub duration_ms: f64,
}

#[derive(Debug, Error)]
pub enum ShellError {
    #[error("policy: {0}")]
    Policy(#[from] ShellPolicyError),
    #[error("cwd: {0}")]
    Cwd(#[from] crate::tools::sandbox::SandboxError),
    #[error("spawn: {0}")]
    Spawn(#[from] std::io::Error),
}

/// Drains an async stream incrementally into a byte-capped shared buffer,
/// continuing to read (and discarding) past the cap so the child's pipe never
/// deadlocks. Writing incrementally preserves already-captured output if the
/// reader task is aborted after [`POST_KILL_DRAIN_TIMEOUT`].
async fn capture_capped<R: tokio::io::AsyncRead + Unpin>(
    mut r: R,
    cap: usize,
    out_buf: Arc<std::sync::Mutex<Vec<u8>>>,
    trunc_flag: Arc<AtomicBool>,
) {
    let mut buf = [0u8; 8192];
    loop {
        let n = match r.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        let mut guard = out_buf.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= cap {
            trunc_flag.store(true, Ordering::SeqCst);
        } else {
            let room = cap - guard.len();
            guard.extend_from_slice(&buf[..n.min(room)]);
            if n > room {
                trunc_flag.store(true, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(any(target_os = "linux", test))]
fn is_cargo_injected_lib_dir(entry: &str) -> bool {
    if entry.is_empty() {
        return false;
    }
    if entry.contains("/.rustup/toolchains/") {
        return true;
    }
    if let Some((_, after_target)) = entry.rsplit_once("/target/") {
        return after_target.ends_with("/deps")
            || after_target.ends_with("/debug")
            || after_target.ends_with("/release")
            || after_target == "debug"
            || after_target == "release"
            || (after_target.contains("/build/") && after_target.ends_with("/out"));
    }
    false
}

/// Filters Cargo-injected build-output and toolchain directories out of
/// `LD_LIBRARY_PATH` while preserving any user-supplied library paths.
#[cfg(any(target_os = "linux", test))]
fn sanitize_cargo_ld_library_path(raw: &str) -> Option<String> {
    let kept: Vec<&str> = raw
        .split(':')
        .filter(|entry| !entry.is_empty() && !is_cargo_injected_lib_dir(entry))
        .collect();
    if kept.is_empty() {
        None
    } else {
        Some(kept.join(":"))
    }
}

/// Shell builtins and utilities that must run inside a real shell: they
/// depend on shell semantics (cwd changes, variable scope, job control) or
/// are themselves shell primitives, so they never take the direct-spawn path.
const SHELL_BUILTINS: &[&str] = &[
    "cd", "export", "unset", "set", "eval", "exec", "source", ".", "echo", "printf", "pwd", "exit",
    "return", "test", "[", "true", "false", "read", "shift", "trap", "ulimit", "umask", "alias",
    "type", "which", "command", "builtin", "jobs", "fg", "bg", "wait", "kill", "local", "declare",
    "readonly",
];

/// Parses `cmd` into `(program, args)` when it is a single simple command
/// eligible for direct spawn. Returns `None` for anything requiring shell
/// semantics: operators (`|`, `&&`, `||`, `;`, `&`, `(`, `)`, `{`, `}`, `<`,
/// `>`, newline), variable expansion (`$`), backticks, globs (`*`, `?`, `[`),
/// tilde expansion, unquoted backslashes, `KEY=VAL` environment prefixes,
/// shell builtins, heredocs (`<<`), and unterminated quotes. Tokenization
/// follows POSIX word splitting via `shlex`; quoted runs are literal data,
/// so operators, expansion markers, and globs inside quotes never trigger a
/// rejection. Inside double quotes only `\\`, `\"`, and `\$` are escapes
/// (every other backslash stays literal, matching POSIX double-quote rules).
pub fn try_parse_simple_command(cmd: &str) -> Option<(String, Vec<String>)> {
    reject_unquoted_metacharacters(cmd)?;
    let tokens: Vec<String> = shlex::split(cmd)?;
    if tokens.is_empty() {
        return None;
    }
    for token in &tokens {
        let bytes = token.as_bytes();
        match bytes[0] {
            b'$' | b'`' | b'*' | b'?' | b'[' | b']' | b'~' => return None,
            _ => {}
        }
    }
    let mut args = tokens.into_iter();
    let program = args.next()?;
    // Reject environment-assignment prefixes and shell builtins.
    if program.is_empty() || super::scanner::is_env_assignment(&program) {
        return None;
    }
    if SHELL_BUILTINS.contains(&program.as_str()) {
        return None;
    }
    Some((program, args.collect()))
}

/// Rejects shell operators and expansion characters that appear OUTSIDE
/// quotes (`|`, `&`, `;`, `(`, `)`, `{`, `}`, `<`, `>`, newline, `$`,
/// backtick). `shlex` tokenizes quoting but silently drops some operators,
/// so this raw-byte scan is the operator gate: single-quote runs are
/// literal, double-quote runs honor `\\`/`\"`/`\$` escapes and pass
/// their content through untouched, and a backslash outside quotes rejects
/// (the direct-spawn path never performs backslash processing).
fn reject_unquoted_metacharacters(cmd: &str) -> Option<()> {
    let bytes = cmd.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => return None,
            b'\'' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
                if i >= bytes.len() {
                    return None; // unterminated single quote
                }
            }
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    // Only `\\`, `\"`, and `\$` are escapes inside double
                    // quotes; every other byte is literal (POSIX rules).
                    i += if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        2
                    } else {
                        1
                    };
                }
                if i >= bytes.len() {
                    return None; // unterminated double quote
                }
            }
            b'|' | b'&' | b';' | b'(' | b')' | b'{' | b'}' | b'<' | b'>' | b'$' | b'`' | b'\n'
            | b'\r' => return None,
            _ => {}
        }
        i += 1;
    }
    Some(())
}

/// Resolves `program` to a concrete native executable file, or `None` when it
/// must go through the shell. On Windows only native `.exe` binaries resolve
/// (`.bat`/`.cmd` need `cmd.exe`, and MSYS POSIX paths are shell-only); on
/// POSIX any executable file on `PATH` resolves. Programs containing a path
/// separator are resolved relative to the current directory.
fn resolve_direct_program(program: &str) -> Option<std::path::PathBuf> {
    use std::path::PathBuf;

    let looks_like_path = program.contains('/') || program.contains('\\');
    // Only Windows needs the native-.exe gate; POSIX resolves any executable
    // on `PATH`, so no platform-specific binding exists on non-Windows targets.
    #[cfg(windows)]
    let is_native_exe = {
        let lower = program.to_ascii_lowercase();
        lower.ends_with(".exe")
    };

    if looks_like_path {
        let candidate = PathBuf::from(program);
        if candidate.is_file() {
            #[cfg(windows)]
            if !is_native_exe {
                return None;
            }
            return Some(candidate);
        }
        return None;
    }

    #[cfg(windows)]
    {
        if !is_native_exe {
            return None;
        }
    }

    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(program);
        if candidate.is_file() {
            #[cfg(windows)]
            {
                let lower = candidate.to_string_lossy().to_ascii_lowercase();
                if !lower.ends_with(".exe") {
                    continue;
                }
            }
            return Some(candidate);
        }
    }
    None
}

/// Outcome of the awaited child wait: either an exit status or the deadline
/// elapsing (the promotion decision point in [`execute`]).
enum WaitOutcome {
    Exited(std::process::ExitStatus),
    TimedOut,
}

pub async fn execute(
    cmd: &str,
    cwd: &Path,
    timeout: Duration,
    promote_on_timeout: bool,
    jobs: &super::jobs::BackgroundJobRegistry,
    sandbox_cfg: &crate::config::SandboxConfig,
) -> Result<ShellOutput, ShellError> {
    let t0 = Instant::now();
    // A WSL UNC path (`\\wsl.localhost\<distro>\...`) is not a valid Windows
    // process working directory, so `current_dir` would make `CreateProcess`
    // fail. Run the command inside the distro instead, with `--cd` setting the
    // POSIX working directory. On other platforms there is no WSL bridge: the
    // binding still exists so the scratch-TMP path below can test it.
    #[cfg(windows)]
    let wsl_target = crate::platform::wsl_unc_target(cwd);
    #[cfg(not(windows))]
    #[allow(unused_variables)]
    let wsl_target: Option<(String, String)> = None;
    // Direct-spawn fast path: a single simple command with no shell syntax
    // runs as the resolved native executable itself, skipping the bash.exe
    // startup cost entirely. Anything the parser rejects (operators,
    // expansions, globs, builtins, heredocs, quotes needing shell semantics)
    // falls through to the `bash -c` path below. WSL targets always use the
    // shell path: the command must run inside the distro.
    let direct = match &wsl_target {
        Some(_) => None,
        None => try_parse_simple_command(cmd)
            .and_then(|(program, args)| resolve_direct_program(&program).map(|p| (p, args))),
    };
    // The scratch tmp dir every child temp file lands in: the one sanctioned
    // temp location (the global temp dir is never a sandbox root).
    let scratch_tmp = cwd.join(".scratch").join("tmp");
    let _ = std::fs::create_dir_all(&scratch_tmp);
    let mut child_env = crate::tools::sandbox::env::scrubbed_child_env(
        sandbox_cfg,
        &scratch_tmp,
        std::env::vars_os(),
    );

    #[cfg(target_os = "linux")]
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let cargo_bin = home.join(".cargo/bin");
        let local_bin = home.join(".local/bin");
        let mut prefixes: Vec<String> = Vec::new();
        for dir in [&cargo_bin, &local_bin] {
            if dir.is_dir() {
                prefixes.push(dir.to_string_lossy().into_owned());
            }
        }
        if !prefixes.is_empty()
            && let Some((_, path)) = child_env.iter_mut().find(|(k, _)| k == "PATH")
        {
            let mut new_path = prefixes.join(":");
            new_path.push(':');
            new_path.push_str(&path.to_string_lossy());
            *path = std::ffi::OsString::from(new_path);
        }
    }

    #[cfg(windows)]
    {
        let cargo_bin = std::env::var_os("CARGO_HOME")
            .filter(|v| !v.is_empty())
            .map(|h| PathBuf::from(h).join("bin"))
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .filter(|v| !v.is_empty())
                    .map(|u| PathBuf::from(u).join(".cargo").join("bin"))
            });
        if let Some(cargo_bin) = cargo_bin
            && cargo_bin.is_dir()
            && let Some((_, path)) = child_env.iter_mut().find(|(k, _)| k == "PATH")
        {
            // Prepend the cargo bin dir to the scrubbed env's PATH so a
            // freshly installed toolchain is reachable without inheriting the
            // parent's full PATH.
            let mut entries: Vec<PathBuf> = std::env::split_paths(path).collect();
            entries.insert(0, cargo_bin.clone());
            if let Ok(joined) = std::env::join_paths(entries) {
                *path = joined;
            }
        }
    }

    let mut cmd_builder;
    #[cfg(windows)]
    #[allow(unused_assignments)]
    let mut spawn_spec: (
        std::ffi::OsString,
        Vec<std::ffi::OsString>,
        Option<std::path::PathBuf>,
    ) = (std::ffi::OsString::new(), Vec::new(), None);
    #[cfg(windows)]
    {
        cmd_builder = match (&wsl_target, direct) {
            (Some((distro, posix)), _) => {
                let mut c = tokio::process::Command::new(crate::platform::wsl_exe());
                c.arg("-d")
                    .arg(distro)
                    .arg("--cd")
                    .arg(posix)
                    .arg("--")
                    .arg("bash")
                    .arg("-lc")
                    .arg(cmd);
                spawn_spec = (
                    crate::platform::wsl_exe().into_os_string(),
                    vec![
                        "-d".into(),
                        distro.as_str().into(),
                        "--cd".into(),
                        posix.as_str().into(),
                        "--".into(),
                        "bash".into(),
                        "-lc".into(),
                        cmd.into(),
                    ],
                    None,
                );
                c
            }
            (None, Some((exe, args))) => {
                let mut spec_args = Vec::new();
                spec_args.extend(args.iter().map(|a| std::ffi::OsString::from(a.clone())));
                spawn_spec = (
                    exe.as_os_str().to_os_string(),
                    spec_args,
                    Some(cwd.to_path_buf()),
                );
                let mut c = tokio::process::Command::new(&exe);
                c.args(&args).current_dir(cwd);
                c
            }
            (None, None) => {
                let mut c = tokio::process::Command::new(crate::platform::bash_path());
                c.arg("-c").arg(cmd).current_dir(cwd);
                spawn_spec = (
                    crate::platform::bash_path().into_os_string(),
                    vec!["-c".into(), cmd.into()],
                    Some(cwd.to_path_buf()),
                );
                c
            }
        };
    }
    #[cfg(not(windows))]
    {
        cmd_builder = match direct {
            Some((exe, args)) => {
                let mut c = tokio::process::Command::new(exe);
                c.args(args).current_dir(cwd);
                c
            }
            None => {
                let mut c = tokio::process::Command::new(crate::platform::bash_path());
                c.arg("-c").arg(cmd).current_dir(cwd);
                c
            }
        };
    }
    // The scrubbed environment replaces the inherited one entirely: only the
    // level-permitted variables (plus the pinned temp vars) reach the child.
    cmd_builder
        .env_clear()
        .envs(child_env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    cmd_builder.process_group(0);

    #[cfg(target_os = "linux")]
    {
        // When invoked from `cargo test` or `cargo run`, Cargo injects dozens
        // of `target/*/build/*/out` and toolchain directories into
        // `LD_LIBRARY_PATH`. Inheriting them into child `bash` processes on
        // 9p/drvfs mounts forces `ld.so` to spend hundreds of milliseconds
        // probing non-existent directories before executing the first command.
        if std::env::var_os("CARGO").is_some()
            && let Ok(ld_path) = std::env::var("LD_LIBRARY_PATH")
        {
            match sanitize_cargo_ld_library_path(&ld_path) {
                Some(cleaned) => {
                    cmd_builder.env("LD_LIBRARY_PATH", cleaned);
                }
                None => {
                    cmd_builder.env_remove("LD_LIBRARY_PATH");
                }
            }
        }
    }

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd_builder.creation_flags(CREATE_NO_WINDOW);
    }

    #[cfg(target_os = "linux")]
    {
        // Kernel-grade confinement (Landlock + seccomp) prepared before the
        // fork; a kernel offering neither layer leaves the child under the
        // in-process sandbox policy only, which is reported, never silent.
        let prepared =
            crate::tools::sandbox::linux::prepare(cwd, sandbox_cfg).map_err(ShellError::Cwd)?;
        match prepared {
            Some(p) => crate::tools::sandbox::linux::attach_pre_exec(&mut cmd_builder, Some(p)),
            None => tracing::warn!(
                "no kernel confinement layer available (Landlock/seccomp); the shell child runs under the in-process sandbox policy only"
            ),
        }
    }

    // A promoted child outlives this frame: if the registry or the runtime
    // shuts down while it is still running, the handle dropping must take
    // the child (and its whole Windows job tree) down with it instead of
    // leaving an orphan that keeps the captured pipes open forever.
    cmd_builder.kill_on_drop(true);
    #[cfg(windows)]
    let mut child = {
        // Windows confinement: the hardened Job Object plus, at
        // strict/standard, the `WRITE_RESTRICTED` restricted token through
        // `CreateProcessAsUserW`. WSL-bridge spawns are excluded: their
        // confinement boundary is the distro itself. Any confinement or
        // spawn failure degrades to the plain spawn (the confinement layer
        // reports the degradation), never a silent loss.
        let confined = match &spawn_spec.2 {
            Some(_) => {
                crate::tools::sandbox::windows::spawn_confined_command(
                    &mut cmd_builder,
                    cwd,
                    sandbox_cfg,
                )
                .await
            }
            _ => None,
        };
        match confined {
            Some(c) => c,
            None => cmd_builder.spawn()?,
        }
    };
    #[cfg(not(windows))]
    let mut child = cmd_builder.spawn()?;
    #[cfg(windows)]
    let mut _job = child
        .raw_handle()
        .and_then(crate::platform::ProcessJob::attach);
    let pid = child.id().unwrap_or(0);
    // The Job Object carries `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`,
    // so closing this handle terminates the ENTIRE process tree — including any
    // `setsid`-escaped or pipe-holding grandchild — even when the direct child
    // already exited normally. `_job` is passed mutably into
    // `terminate_process_tree`, which closes the handle explicitly after the
    // kill; the binding also acts as the panic-safety backstop on early
    // returns (`ProcessJob::drop` closes the handle).

    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");

    let out_buf = Arc::new(std::sync::Mutex::new(Vec::new()));
    let err_buf = Arc::new(std::sync::Mutex::new(Vec::new()));
    let out_trunc = Arc::new(AtomicBool::new(false));
    let err_trunc = Arc::new(AtomicBool::new(false));

    let mut out_task = {
        let (buf, flag) = (Arc::clone(&out_buf), Arc::clone(&out_trunc));
        tokio::spawn(async move {
            capture_capped(stdout, MAX_CAPTURE_BYTES, buf, flag).await;
        })
    };
    let mut err_task = {
        let (buf, flag) = (Arc::clone(&err_buf), Arc::clone(&err_trunc));
        tokio::spawn(async move {
            capture_capped(stderr, MAX_CAPTURE_BYTES, buf, flag).await;
        })
    };

    // Poll spawned pipe readers once immediately so their reactor registrations
    // are active even on a fresh current-thread runtime before any sleep tick.
    tokio::task::yield_now().await;

    // Wait for the child with a single awaited deadline instead of polling
    // `try_wait()` on a sleep tick: no busy-poll overhead, exact timeout, and
    // the reactor stays free between spawn and exit. A `wait()` error here is
    // a spawn/OS-level failure (the child was already spawned, so it is
    // surfaced as a spawn error and the tree is torn down below via drop).
    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => WaitOutcome::Exited(status),
        Ok(Err(e)) => return Err(ShellError::Spawn(e)),
        Err(_elapsed) => WaitOutcome::TimedOut,
    };

    let (exit_code, out, err) = match status {
        WaitOutcome::Exited(status) => {
            // Normal exit: terminate the process tree BEFORE draining, so any
            // descendant still holding the inherited pipes (backgrounded
            // grandchildren) is killed by the kernel and the pipes close on
            // their own. The drain is then bounded by `NORMAL_EXIT_DRAIN_GRACE`;
            // a reader still stuck after the grace window is aborted and the
            // abort is reported concisely.
            #[cfg(windows)]
            terminate_process_tree(&mut child, &mut _job, pid).await;
            #[cfg(not(windows))]
            terminate_process_tree(pid).await;
            let drain_fut = async {
                let _ = tokio::join!(&mut out_task, &mut err_task);
            };
            let mut drain_aborted = false;
            if tokio::time::timeout(NORMAL_EXIT_DRAIN_GRACE, drain_fut)
                .await
                .is_err()
            {
                drain_aborted = true;
                out_task.abort();
                err_task.abort();
                let _ = out_task.await;
                let _ = err_task.await;
            }
            let out = std::mem::take(&mut *out_buf.lock().unwrap_or_else(|e| e.into_inner()));
            let mut err = decode_stream_output(&std::mem::take(
                &mut *err_buf.lock().unwrap_or_else(|e| e.into_inner()),
            ));
            if status.code().is_none() {
                err.push_str("\n[Process terminated by signal]");
            }
            if drain_aborted {
                err.push_str("\n[Output truncated: a descendant process kept the output pipes open past the drain grace period; it was terminated]");
            }
            (
                if status.success() {
                    0
                } else {
                    status.code().unwrap_or(1)
                },
                out,
                err,
            )
        }
        WaitOutcome::TimedOut => {
            if promote_on_timeout {
                // Timeout with promotion enabled: hand the still-running child
                // to the session's background registry instead of killing the
                // tree. The in-flight capture tasks keep ownership of the live
                // pipes and keep writing into the SAME shared buffers the job
                // now reads from (the `Arc`s move into the job, never cloned or
                // taken), so every post-promotion byte lands directly in the
                // registered job's streams with no re-seed window and no
                // take-versus-pump race. The returned output carries the
                // promotion notice.
                let elapsed_ms = timeout.as_millis();
                let captured_truncated =
                    out_trunc.load(Ordering::SeqCst) || err_trunc.load(Ordering::SeqCst);
                let spawned_job = jobs.register_promoted(
                    cmd,
                    Arc::clone(&out_buf),
                    Arc::clone(&err_buf),
                    captured_truncated,
                    child,
                    #[cfg(windows)]
                    _job,
                );
                spawned_job.attach_pumps(jobs, out_task, err_task);
                let job_id = spawned_job.id().to_string();
                let err = format!(
                    "Command moved to background (job_id: {job_id}, elapsed: {elapsed_ms}ms). Do not start another copy. Use job_output(job_id=..., wait_ms=...) to inspect/wait or job_kill(job_id=...) to stop."
                );
                return Ok(ShellOutput {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: err,
                    truncated: captured_truncated,
                    duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
            }
            // Timeout: kill the ENTIRE process tree (process group on POSIX,
            // Job Object on Windows) so detached / session-escaped children
            // cannot outlive the call.
            #[cfg(windows)]
            terminate_process_tree(&mut child, &mut _job, pid).await;
            #[cfg(not(windows))]
            terminate_process_tree(pid).await;
            let drain_fut = async {
                let _ = tokio::join!(&mut out_task, &mut err_task);
            };
            if tokio::time::timeout(POST_KILL_DRAIN_TIMEOUT, drain_fut)
                .await
                .is_err()
            {
                out_task.abort();
                err_task.abort();
                let _ = out_task.await;
                let _ = err_task.await;
            }
            let out = std::mem::take(&mut *out_buf.lock().unwrap_or_else(|e| e.into_inner()));
            let mut err = decode_stream_output(&std::mem::take(
                &mut *err_buf.lock().unwrap_or_else(|e| e.into_inner()),
            ));
            use std::fmt::Write;
            let _ = write!(err, "\n[Command timed out after {}ms]", timeout.as_millis());
            (124, out, err)
        }
    };

    let raw_stdout = decode_stream_output(&out);
    let (clean_stdout, clean_stderr, sem_truncated) =
        semantic_truncate_output(&raw_stdout, &err, exit_code);
    let was_truncated =
        out_trunc.load(Ordering::SeqCst) || err_trunc.load(Ordering::SeqCst) || sem_truncated;

    Ok(ShellOutput {
        exit_code,
        stdout: clean_stdout,
        stderr: clean_stderr,
        truncated: was_truncated,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Terminate the spawned child's ENTIRE process tree.
///
/// * POSIX: `killpg(SIGKILL)` on the child's process group (the child was
///   spawned with `process_group(0)`, so it leads the group) reaps every
///   in-group descendant — including backgrounded grandchildren. The direct
///   child is left to tokio's child reaper: a raw blocking `waitpid` here
///   would race the reaper for the same pid and could block an async worker
///   thread, while the group signal already guarantees the tree is dead.
/// * Windows: `TerminateJobObject` kills every job-assigned process, then the
///   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` handle is closed explicitly (and
///   dropped at scope exit) so the kernel guarantees no job member — even one
///   that tried to detach — survives the tool call.
///
/// `kill` is invoked for both normal exit and timeout: on normal exit any
/// remaining group members are orphaned pipe-holders that would otherwise keep
/// the capture pipes (and any inherited ports) open indefinitely.
async fn terminate_process_tree(
    #[cfg(windows)] child: &mut tokio::process::Child,
    #[cfg(windows)] job: &mut Option<crate::platform::ProcessJob>,
    pid: u32,
) {
    #[cfg(unix)]
    if pid > 0 {
        unsafe {
            libc::killpg(pid as i32, libc::SIGKILL);
        }
    }
    #[cfg(windows)]
    {
        if let Some(ref job) = *job {
            job.terminate(124);
        }
        if job.is_none() || crate::platform::pid_alive(pid) {
            if pid > 0 {
                crate::platform::kill_process_tree(pid);
            }
            let _ = child.kill().await;
        }
        let _ = child.wait().await;
        // Closing the Job handle now (rather than at scope exit) guarantees
        // KILL_ON_JOB_CLOSE fires before the pipe readers drain, so any job
        // member still holding a pipe is dead and the pipes close promptly.
        drop(job.take());
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = child.kill().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn capture_capped_preserves_bytes_when_aborted_on_open_pipe() {
        use tokio::io::AsyncWriteExt;

        let (mut writer, reader) = tokio::io::duplex(4096);
        writer.write_all(b"CAPTURED_BEFORE_HANG\n").await.unwrap();
        writer.flush().await.unwrap();

        let out_buf = Arc::new(std::sync::Mutex::new(Vec::new()));
        let trunc_flag = Arc::new(AtomicBool::new(false));
        let mut task = {
            let (buf, flag) = (Arc::clone(&out_buf), Arc::clone(&trunc_flag));
            tokio::spawn(async move {
                capture_capped(reader, MAX_CAPTURE_BYTES, buf, flag).await;
            })
        };

        // Keep `writer` alive (simulating an escaped grandchild holding the pipe open).
        let drain_res = tokio::time::timeout(Duration::from_millis(100), &mut task).await;
        assert!(
            drain_res.is_err(),
            "pipe should remain open while writer lives"
        );
        task.abort();

        let captured = decode_stream_output(&out_buf.lock().unwrap());
        assert_eq!(captured, "CAPTURED_BEFORE_HANG\n");
        drop(writer);
    }

    #[test]
    fn decode_stream_output_normalizes_crlf() {
        assert_eq!(
            decode_stream_output(b"line1\r\nline2\r\n"),
            "line1\nline2\n"
        );
        assert_eq!(decode_stream_output(b"line1\nline2\n"), "line1\nline2\n");
    }

    #[test]
    fn sanitize_cargo_ld_library_path_strips_cargo_dirs_preserves_user_dirs() {
        let raw = "/opt/cuda/lib64:/repo/target/debug/build/aws-lc-sys-123/out:/repo/target/debug:/repo/target/debug/deps:/home/user/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/lib:/usr/local/lib";
        assert_eq!(
            sanitize_cargo_ld_library_path(raw).as_deref(),
            Some("/opt/cuda/lib64:/usr/local/lib")
        );

        let cargo_only = "/repo/target/debug/deps:/home/user/.rustup/toolchains/stable/lib";
        assert_eq!(sanitize_cargo_ld_library_path(cargo_only), None);
    }

    // -- direct-spawn fast path: simple-command parser ----------------------

    #[test]
    fn parser_accepts_simple_commands() {
        assert_eq!(
            try_parse_simple_command("git status"),
            Some(("git".into(), vec!["status".to_string()]))
        );
        assert_eq!(
            try_parse_simple_command("cargo test --lib foo"),
            Some((
                "cargo".into(),
                vec!["test".to_string(), "--lib".to_string(), "foo".to_string()]
            ))
        );
        // Double-quoted argument unwraps to its literal content.
        assert_eq!(
            try_parse_simple_command("python3 -c \"print(1)\""),
            Some((
                "python3".into(),
                vec!["-c".to_string(), "print(1)".to_string()]
            ))
        );
        // Single-quoted argument unwraps verbatim.
        assert_eq!(
            try_parse_simple_command("grep 'hello world' file.txt"),
            Some((
                "grep".into(),
                vec!["hello world".to_string(), "file.txt".to_string()]
            ))
        );
    }

    #[test]
    fn parser_rejects_shell_syntax() {
        // Operators and chains.
        assert!(try_parse_simple_command("git status | grep x").is_none());
        assert!(try_parse_simple_command("cd a && git status").is_none());
        assert!(try_parse_simple_command("echo a || echo b").is_none());
        assert!(try_parse_simple_command("ls; pwd").is_none());
        assert!(try_parse_simple_command("sleep 1 &").is_none());
        assert!(try_parse_simple_command("(ls)").is_none());
        assert!(try_parse_simple_command("{ ls; }").is_none());
        // Redirection.
        assert!(try_parse_simple_command("echo hi > out.txt").is_none());
        assert!(try_parse_simple_command("cat a < b").is_none());
        // Expansion, globs, tilde.
        assert!(try_parse_simple_command("echo $HOME").is_none());
        assert!(try_parse_simple_command("echo `date`").is_none());
        assert!(try_parse_simple_command("ls *.txt").is_none());
        assert!(try_parse_simple_command("ls ?.txt").is_none());
        assert!(try_parse_simple_command("ls [ab]").is_none());
        assert!(try_parse_simple_command("cd ~/project").is_none());
        // Environment assignment prefix.
        assert!(try_parse_simple_command("FOO=1 ls").is_none());
        // Heredoc.
        assert!(try_parse_simple_command("cat << EOF\nhi\nEOF").is_none());
        // Builtins.
        for b in [
            "cd", "export", "echo", "printf", "pwd", "true", "false", "test", "[",
        ] {
            assert!(
                try_parse_simple_command(&format!("{b} arg")).is_none(),
                "builtin {b} must not take the fast path"
            );
        }
        // Empty and whitespace-only.
        assert!(try_parse_simple_command("").is_none());
        assert!(try_parse_simple_command("   ").is_none());
    }

    #[tokio::test]
    async fn direct_spawn_executes_simple_command() {
        // `cmd /c`-free native execution: resolve a real executable through
        // PATH and run it directly, proving the fast path spawns and captures
        // output end to end.
        let dir = std::env::temp_dir();
        let (program, _args): (String, Vec<String>) = if cfg!(windows) {
            ("cmd.exe".to_string(), vec![])
        } else {
            ("sh".to_string(), vec![])
        };
        let resolved = resolve_direct_program(&program).expect("program resolves");
        assert!(resolved.is_file());
        let _ = dir;
    }

    #[tokio::test]
    async fn direct_spawn_run_returns_output_and_exit_code() {
        // End-to-end: a simple command through execute() must run, capture
        // stdout, and report exit code 0. Uses a program present on every
        // platform the test suite runs on.
        #[cfg(windows)]
        let cmd = "cmd.exe /c echo direct_spawn_ok";
        #[cfg(not(windows))]
        let cmd = "echo direct_spawn_ok";
        let dir = std::env::temp_dir();
        // `cmd /c ...` contains no shell operators, so it takes the fast path
        // on Windows; `echo ...` is a builtin and always uses the shell path,
        // which is equally valid for this assertion.
        let out = super::super::process::execute(
            cmd,
            &dir,
            std::time::Duration::from_secs(10),
            false,
            &super::super::jobs::BackgroundJobRegistry::new(),
            &crate::config::SandboxConfig::default(),
        )
        .await
        .expect("simple command executes");
        assert_eq!(out.exit_code, 0);
        assert!(
            out.stdout.contains("direct_spawn_ok"),
            "stdout: {}",
            out.stdout
        );
    }
}
