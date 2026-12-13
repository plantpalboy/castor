//! Code-Mode REPL: the `execute` tool.
//!
//! A lazy, per-session persistent Python 3 worker executes model-written code
//! over newline-delimited JSON-RPC on the worker's saved original stdin/stdout:
//! the bootstrap redirects `sys.stdout` / `sys.stderr` into `io.StringIO`, and
//! `sys.stdin` into an empty `io.StringIO` (stdin is a request-only channel),
//! so user `print()` or `input()` can never corrupt protocol framing. The
//! Python globals namespace persists across turns of the same session; the
//! last expression of each chunk is evaluated (via Python `ast`) and its value
//! returned. A `tools` proxy exposes the built-in Castor tools (`read_file`,
//! `edit_file`, `write_file`, `list_dir`, `search_code`, `ast_search`,
//! `ast_replace`, `bash`, `web_search`, `web_fetch`) and routes each call
//! synchronously back into the Rust [`CompositeExecutor`], preserving the full
//! sandbox, AST gate, and shell scanner enforcement. Recursive `tools.execute`
//! and any proxy name outside `PROXY_TOOLS` are refused.
//!
//! Output is capped at [`MAX_OUTPUT_BYTES`] (16 KiB) with a truncation notice.
//! Failures report the exact error plus the most recent
//! [`MAX_RAN_CALLS_REPORTED`] entries of the worker's `ran_calls` ledger, so a
//! retry never duplicates side effects. On timeout or worker crash the worker
//! is killed and reset; the next `execute` call respawns it cleanly.
//!
//! Confinement boundary: on Linux the worker runs under the same Landlock
//! ruleset as a shell child (workspace read-write, system paths read-only,
//! best-effort — a kernel that rejects `restrict_self` degrades to the
//! in-process sandbox); on other platforms the worker is confined only by
//! the in-process tool sandbox that every proxied call routes through.
//! Network access is not restricted by either layer: the confinement is
//! filesystem-level plus the tool-proxy allowlist.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

use crate::engine::ToolSchema;
use crate::runner::{ToolError, ToolExecutor, ToolOutcome};

/// Canonical tool name of the Code-Mode REPL.
pub const TOOL_NAME: &str = "execute";

/// Default wall-clock budget for one `execute` call, in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 60_000;

/// Maximum wall-clock budget for one `execute` call, in milliseconds.
pub const MAX_TIMEOUT_MS: u64 = 300_000;

/// Hard cap on a single stdout line buffered from the worker. A runaway
/// `print()` cannot grow the protocol buffer without bound: a line beyond
/// this cap kills the worker (the protocol is line-delimited JSON, so an
/// overlong line is a broken worker, not a long answer).
const MAX_STDOUT_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Deterministic per-call output cap, in bytes.
pub const MAX_OUTPUT_BYTES: usize = 16 * 1024;

/// How many of the most recent `ran_calls` a failure report lists.
pub const MAX_RAN_CALLS_REPORTED: usize = 10;

/// Truncation notice appended when an output exceeds [`MAX_OUTPUT_BYTES`].
pub const TRUNCATION_NOTICE: &str = "\n[output truncated at 16384 bytes]";

/// Canonical one-line description served in the tool schema.
pub const EXECUTE_TOOL_DESCRIPTION: &str = "\
Execute Python 3 code in a persistent per-session REPL worker: variables and \
imports survive across calls within the session, and the last expression's \
value is returned as its repr. Use tools.<name>(...) for Castor's built-in \
tools (read_file, edit_file, write_file, list_dir, search_code, ast_search, \
ast_replace, bash, web_search, web_fetch); every call routes through the same \
sandbox, AST gate, and shell scanner as a direct tool call. Recursive \
tools.execute is refused. Output is capped at 16 KiB; failures list the \
already-executed ran_calls so retries never duplicate side effects.";

/// The built-in tools the worker's `tools` proxy exposes. Recursive `execute`
/// and every name outside this list are refused by the worker.
pub const PROXY_TOOLS: [&str; 10] = [
    "read_file",
    "edit_file",
    "write_file",
    "list_dir",
    "search_code",
    "ast_search",
    "ast_replace",
    "bash",
    "web_search",
    "web_fetch",
];

/// The `PROXY_TOOLS` list rendered as a Python set literal, embedded in the
/// worker bootstrap so the allowlist exists exactly once.
fn proxy_tools_py_set() -> String {
    let items: Vec<String> = PROXY_TOOLS
        .iter()
        .map(|t| format!("'{t}'"))
        .collect();
    format!("{{{}}}", items.join(", "))
}

/// The embedded bootstrap program, run as
/// `python -u -X utf8 -c <BOOTSTRAP>` with cwd = the workspace root.
///
/// It saves the original stdout binary layer, redirects `sys.stdout` /
/// `sys.stderr` into `io.StringIO`, and `sys.stdin` into an empty
/// `io.StringIO` (the request channel is read in Rust, so user `input()` can
/// never consume protocol lines), then serves newline-delimited JSON-RPC: one
/// request line `{"id":N,"source":...}` (or `{"id":N,"ok":...,"result"/
/// "error":...}` when delivering the answer of a parked `tools` call) per
/// turn, one response line per turn. Response shapes:
///
/// - `{"ok":true,"stdout":...,"stderr":...}` after a successful turn;
/// - `{"tool_call":name,"id":n,"args_json":...}` when user code calls
///   `tools.<name>(...)` — the Rust side executes the real tool and replies
///   on the next request line;
/// - `{"ok":false,"error":...,"ran_calls":[...]}` on failure, listing the
///   most recent [`MAX_RAN_CALLS_REPORTED`] ledger entries.
///
/// Source semantics: the chunk compiles in `exec` mode; when its final
/// statement is a bare expression, its value (not `None`) is appended to the
/// turn output as its repr (or as the string itself). User code may append
/// text to the `castor_out` global to add to the turn output. `__PROXY_TOOLS__`
/// is substituted with the `PROXY_TOOLS` set literal at spawn time.
const BOOTSTRAP: &str = r#"
import sys, io, ast, json, builtins, traceback

_real_out = sys.stdout.buffer if sys.stdout is not None and hasattr(sys.stdout, 'buffer') else None
if _real_out is None:
    _real_out = sys.stderr.buffer if sys.stderr is not None else None

def _w(obj):
    _real_out.write(json.dumps(obj, ensure_ascii=False, default=repr).encode('utf-8') + b'\n')
    _real_out.flush()

sys.stdout = io.StringIO()
sys.stderr = io.StringIO()
# User code reading stdin gets an empty stream (an `input()` call hits EOF
# instead of consuming the request channel); the server loop below reads the
# real stdin directly.
sys.stdin = io.StringIO()

ran_calls = []
_ledger_seq = 0

def _record(name):
    # Each entry's number is its position in the ledger at call time; the
    # list itself is bounded so a long session cannot grow it without limit.
    global _ledger_seq
    _ledger_seq += 1
    ran_calls.append({'n': _ledger_seq, 'tool': name, 'args': {}})
    if len(ran_calls) > 64:
        del ran_calls[0]
    return _ledger_seq

g = {'__name__': '__main__', '__builtins__': builtins, 'tools': None, 'ran_calls': ran_calls}

PROXY_TOOLS = __PROXY_TOOLS__

class _Tools:
    def __getattr__(self, name):
        def call(*args, **kwargs):
            if name == 'execute' or name not in PROXY_TOOLS:
                raise RuntimeError('tool not exposed through the proxy: ' + name)
            if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
                merged = dict(args[0])
            else:
                merged = dict(kwargs)
                if args:
                    merged['path'] = args[0]
            args_json = json.dumps(merged, default=str)
            n = _record(name)
            ran_calls[-1]['args'] = json.loads(args_json)
            _w({'tool_call': name, 'id': n, 'args_json': args_json})
            reply = json.loads(sys.__stdin__.readline())
            if not reply.get('ok', False):
                err = str(reply.get('error') or 'tool call failed')
                raise RuntimeError('tool call failed: ' + err)
            return reply.get('result')
        return call

g['tools'] = _Tools()

def _run(src):
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    err = None
    out = ''
    err_out = ''
    try:
        tree = ast.parse(src, mode='exec')
        tail = tree.body[-1] if tree.body else None
        if isinstance(tail, ast.Expr):
            tree.body = tree.body[:-1]
            if tree.body:
                exec(compile(tree, '<execute>', 'exec'), g)
            value = eval(compile(ast.Expression(body=tail.value), '<execute>', 'eval'), g)
        else:
            exec(compile(tree, '<execute>', 'exec'), g)
            value = None
        captured = g.pop('castor_out', None)
        out = sys.stdout.getvalue()
        if isinstance(captured, str):
            out += captured
        if value is not None:
            out += value if isinstance(value, str) else repr(value)
        err_out = sys.stderr.getvalue()
    except BaseException:
        err = traceback.format_exc()
        err_out = sys.stderr.getvalue()
    return {'err': err, 'out': out, 'err_out': err_out}

while True:
    # The real stdin, read directly: the `sys.stdin` global belongs to user
    # code and may have been rebound.
    _line = sys.__stdin__.readline()
    if not _line:
        break
    try:
        _req = json.loads(_line)
    except Exception:
        # A malformed request line breaks the framing contract: report the
        # breakage on the protocol stream and exit so the Rust side fails
        # fast instead of the worker silently desyncing.
        _w({'ok': False, 'error': 'malformed request line'})
        break
    _r = _run(_req.get('source', ''))
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    if _r['err'] is not None:
        _w({'ok': False, 'error': _r['err'], 'ran_calls': ran_calls[-10:]})
    else:
        _w({'ok': True, 'stdout': _r['out'], 'stderr': _r['err_out']})
"#;

/// Truncate `text` to at most [`MAX_OUTPUT_BYTES`], appending
/// [`TRUNCATION_NOTICE`] when bytes were cut. The cut lands on a `char`
/// boundary so multi-byte UTF-8 never splits.
pub(crate) fn cap_output(text: &str) -> String {
    if text.len() <= MAX_OUTPUT_BYTES {
        return text.to_string();
    }
    let mut end = MAX_OUTPUT_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + TRUNCATION_NOTICE.len());
    out.push_str(&text[..end]);
    out.push_str(TRUNCATION_NOTICE);
    out
}

/// Format a failure report: the exact error plus the most recent
/// [`MAX_RAN_CALLS_REPORTED`] `ran_calls` entries (oldest first) so a retry
/// never duplicates side effects.
pub(crate) fn failure_report(error: &str, ran_calls: &[Value]) -> String {
    let recent: Vec<&Value> = ran_calls
        .iter()
        .rev()
        .take(MAX_RAN_CALLS_REPORTED)
        .collect();
    let mut out = format!("error: {error}");
    if !recent.is_empty() {
        out.push_str("\nran_calls already executed (do not repeat these side effects):\n");
        for c in recent.into_iter().rev() {
            let n = c.get("n").and_then(Value::as_u64).unwrap_or(0);
            let tool = c.get("tool").and_then(Value::as_str).unwrap_or("?");
            let args = c.get("args").unwrap_or(&Value::Null);
            let args = serde_json::to_string(args).unwrap_or_else(|_| args.to_string());
            out.push_str(&format!("{n}. {tool} {args}\n"));
        }
    }
    cap_output(&out)
}

/// Render one worker response line into tool output text.
pub(crate) fn render_response(resp: &Value) -> String {
    if resp.get("ok").and_then(Value::as_bool) == Some(true) {
        let mut text = String::new();
        if let Some(stdout) = resp.get("stdout").and_then(Value::as_str) {
            text.push_str(stdout);
        }
        if let Some(stderr) = resp.get("stderr").and_then(Value::as_str)
            && !stderr.is_empty()
        {
            if !text.is_empty() && !text.ends_with('\n') {
                text.push('\n');
            }
            text.push_str("stderr:\n");
            text.push_str(stderr);
        }
        if text.is_empty() {
            text = "(no output)".to_string();
        }
        cap_output(&text)
    } else {
        let error = resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("worker reported failure");
        let ran: &[Value] = resp
            .get("ran_calls")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        failure_report(error, ran)
    }
}

/// One spawned worker: the process, its writable stdin, its line reader, and
/// (Windows) the `KILL_ON_JOB_CLOSE` job holding the whole process tree.
struct Worker {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::io::BufReader<tokio::process::ChildStdout>,
    #[cfg(windows)]
    _job: Option<crate::platform::ProcessJob>,
}

impl Worker {
    /// Spawn the Python worker, trying `python`/`python3` spellings in
    /// platform-preferred order.
    async fn spawn(workspace_root: &Path) -> Result<Self, ToolError> {
        let bootstrap = BOOTSTRAP.replace("__PROXY_TOOLS__", &proxy_tools_py_set());
        let candidates = if cfg!(windows) {
            ["python", "python3"]
        } else {
            ["python3", "python"]
        };
        let mut last_err = None;
        for name in candidates {
            let mut cmd = tokio::process::Command::new(name);
            cmd.arg("-u")
                .arg("-X")
                .arg("utf8")
                .arg("-c")
                .arg(&bootstrap)
                .current_dir(workspace_root)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                // The bootstrap owns stderr for diagnostics; the protocol
                // never uses it, so a stray interpreter warning cannot
                // interleave with protocol framing on stdout.
                .stderr(Stdio::null())
                .kill_on_drop(true);
            #[cfg(windows)]
            {
                // CREATE_NO_WINDOW: the worker never owns a console window.
                cmd.creation_flags(0x0800_0000);
            }
            #[cfg(target_os = "linux")]
            {
                // Kernel-level filesystem confinement: the worker sees the
                // same Landlock ruleset as a shell child (workspace read-write,
                // system paths read-only). Best-effort: a kernel or virtualization
                // layer that rejects `restrict_self` degrades to the in-process
                // sandbox rather than failing the spawn.
                if let Ok(ruleset) = crate::tools::shell::process::build_landlock_ruleset(workspace_root) {
                    let mut ruleset_opt = Some(ruleset);
                    // SAFETY: the closure runs on the child between fork and
                    // exec, single-threaded, and only touches the captured
                    // ruleset (taken exactly once) plus the process's own
                    // Landlock state.
                    unsafe {
                        cmd.pre_exec(move || {
                            if let Some(r) = ruleset_opt.take() {
                                let _ = r.restrict_self();
                            }
                            Ok(())
                        });
                    }
                }
            }
            let spawned = cmd.spawn();
            match spawned {
                Ok(mut child) => {
                    #[cfg(windows)]
                    let job = child
                        .raw_handle()
                        .and_then(crate::platform::ProcessJob::attach);
                    let stdin = child.stdin.take().expect("piped stdin");
                    let stdout = tokio::io::BufReader::new(
                        child.stdout.take().expect("piped stdout"),
                    );
                    return Ok(Self {
                        child,
                        stdin,
                        stdout,
                        #[cfg(windows)]
                        _job: job,
                    });
                }
                Err(e) => last_err = Some(e),
            }
        }
        Err(ToolError::Execute {
            name: TOOL_NAME.to_string(),
            message: format!(
                "failed to spawn Python 3 worker ({}): {}",
                if cfg!(windows) { "python / python3" } else { "python3 / python" },
                last_err.map(|e| e.to_string()).unwrap_or_else(|| "not found".into())
            ),
        })
    }

    /// Terminate the worker and its whole process tree, then reap it.
    async fn kill(&mut self) {
        #[cfg(windows)]
        if let Some(job) = self._job.as_ref() {
            job.terminate(1);
        }
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

/// The per-session worker slot: `Empty` until the first `execute` call spawns
/// the worker lazily; `Live` between calls so the Python globals namespace
/// persists for the session.
enum Slot {
    Empty,
    Live(Box<Worker>),
}

/// The Code-Mode REPL state holder owned by [`super::CompositeExecutor`]: one
/// persistent Python worker per executor (i.e. per session), spawned lazily on
/// the first `execute` call.
pub struct Codemode {
    workspace_root: PathBuf,
    slot: Mutex<Slot>,
}

impl Codemode {
    /// Create the holder for a workspace root. No worker is spawned until the
    /// first `execute` call.
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: crate::platform::to_host_path(workspace_root.into()),
            slot: Mutex::new(Slot::Empty),
        }
    }

    /// The canonical `execute` tool schema.
    pub fn tool_schema() -> ToolSchema {
        ToolSchema {
            name: TOOL_NAME.to_string(),
            description: EXECUTE_TOOL_DESCRIPTION.to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "code": { "type": "string", "description": "Python 3 source to execute in the persistent REPL namespace (the last expression's value is returned)" },
                    "timeout_ms": { "type": "integer", "description": "Wall-clock budget in milliseconds (default: 60000; clamped into 1..=300000)" }
                },
                "required": ["code"],
                "additionalProperties": false
            }),
        }
    }

    /// Execute one `execute` call: parse the canonical schema args, then run
    /// the request against the session worker. Nested `tools.<name>` calls
    /// route back into `inner` (the [`super::CompositeExecutor`]), preserving
    /// full sandbox / AST gate / shell scanner enforcement.
    pub async fn run(
        &self,
        inner: &(dyn ToolExecutor + Sync),
        args_json: &str,
    ) -> Result<ToolOutcome, ToolError> {
        let args: Value = serde_json::from_str(args_json).map_err(|e| ToolError::Execute {
            name: TOOL_NAME.to_string(),
            message: format!("invalid JSON args: {e}"),
        })?;
        let code = args.get("code").and_then(Value::as_str).ok_or_else(|| {
            ToolError::Execute {
                name: TOOL_NAME.to_string(),
                message: "missing required argument 'code'".to_string(),
            }
        })?;
        let timeout = Duration::from_millis(
            args.get("timeout_ms")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_TIMEOUT_MS)
                .clamp(1, MAX_TIMEOUT_MS),
        );

        // Take the session worker out of its slot (short lock; no await under
        // the guard). `Empty` (first call, or after a reset) spawns fresh.
        let taken = {
            let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *slot, Slot::Empty)
        };
        let mut worker = match taken {
            Slot::Live(w) => *w,
            Slot::Empty => Worker::spawn(&self.workspace_root).await?,
        };

        let result = run_request(&mut worker, inner, code, timeout).await;
        match result {
            Ok(_) => {
                // Worker survived: keep it for the next call.
                let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                *slot = Slot::Live(Box::new(worker));
            }
            Err(_) => {
                // Timeout or crash: kill and reset so the next call respawns
                // cleanly.
                worker.kill().await;
            }
        }
        result
    }
}

impl Drop for Codemode {
    fn drop(&mut self) {
        // `start_kill` is the sync-safe kill; dropping the `Worker` (and its
        // Windows job object) then guarantees the whole tree dies with
        // KILL_ON_JOB_CLOSE.
        if let Ok(mut slot) = self.slot.lock()
            && let Slot::Live(ref mut worker) = *slot
        {
            let _ = worker.child.start_kill();
        }
    }
}

/// Drive one request/response conversation with the worker until a final
/// response line arrives, parking on nested `tools.<name>` calls. The whole
/// conversation is bounded by `timeout`: on expiry the future is dropped and
/// the caller kills and resets the worker.
async fn run_request(
    worker: &mut Worker,
    inner: &(dyn ToolExecutor + Sync),
    code: &str,
    timeout: Duration,
) -> Result<ToolOutcome, ToolError> {
    tokio::time::timeout(timeout, async {
        let mut reply: Option<Value> = None;
        loop {
            let request = reply
                .take()
                .unwrap_or_else(|| json!({ "id": 1, "source": code }));
            let mut line = request.to_string();
            line.push('\n');
            // The worker's request channel is its real stdin: the bootstrap
            // rebinds the `sys.stdin` global for user code, so protocol lines
            // go to `sys.__stdin__` directly.
            worker
                .stdin
                .write_all(line.as_bytes())
                .await
                .map_err(|e| dead_worker(&format!("write failed: {e}")))?;
            worker.stdin.flush().await.ok();

            // Bounded line read: a runaway `print()` cannot grow the
            // protocol buffer without bound — an overlong line is a
            // broken worker, not a long answer.
            let mut buf = Vec::new();
            let read = worker.stdout.read_until(b'\n', &mut buf).await;
            match read {
                Ok(0) => return Err(dead_worker("protocol stream closed (worker exited)")),
                Ok(_) => {}
                Err(e) => return Err(dead_worker(&format!("read failed: {e}"))),
            }
            if buf.len() > MAX_STDOUT_LINE_BYTES {
                return Err(dead_worker("stdout line exceeded the protocol cap"));
            }
            let line = String::from_utf8_lossy(&buf);
            let parsed: Value = match serde_json::from_str(line.trim()) {
                Ok(v) => v,
                // The protocol is line-delimited JSON: a non-JSON line
                // means the worker's framing is broken. Fail fast and
                // kill the worker instead of silently discarding lines
                // forever.
                Err(_) => {
                    return Err(dead_worker("non-JSON line on the protocol stream"));
                }
            };
            if let Some(tool) = parsed.get("tool_call").and_then(Value::as_str) {
                let args_json = parsed
                    .get("args_json")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                // The reply carries the worker's own ledger sequence number
                // so the answer is paired with the parked call, not a
                // hardcoded id.
                let call_id = parsed.get("id").and_then(Value::as_u64).unwrap_or(0);
                let outcome = inner.execute(tool, args_json).await;
                reply = Some(match outcome {
                    Ok(o) => json!({ "id": call_id, "ok": true, "result": o.text }),
                    Err(e) => json!({ "id": call_id, "ok": false, "error": e.to_string() }),
                });
                continue; // deliver the tool result to the worker, read again
            }
            let text = render_response(&parsed);
            return Ok(ToolOutcome::ok(text));
        }
    })
    .await
    .map_err(|_elapsed| ToolError::Execute {
        name: TOOL_NAME.to_string(),
        message: format!(
            "timed out after {} ms; the worker was killed and reset — the next execute call respawns cleanly",
            timeout.as_millis()
        ),
    })?
}

fn dead_worker(detail: &str) -> ToolError {
    ToolError::Execute {
        name: TOOL_NAME.to_string(),
        message: format!("worker crashed ({detail}); it was reset — the next execute call respawns cleanly"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::TempDirGuard;
    use crate::tools::CompositeExecutor;

    fn temp_workspace() -> (PathBuf, TempDirGuard) {
        let guard = TempDirGuard::new("castor_codemode_test");
        (guard.path().to_path_buf(), guard)
    }

    /// Run one `execute` call through the real executor dispatch.
    async fn run(exec: &CompositeExecutor, code: &str) -> Result<String, ToolError> {
        let args = json!({ "code": code });
        exec.execute("execute", &args.to_string()).await.map(|o| o.text)
    }

    #[tokio::test]
    async fn persistent_namespace_across_calls() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        assert_eq!(run(&exec, "x = 40\nx + 2").await.unwrap(), "42");
        assert_eq!(run(&exec, "x * 3").await.unwrap(), "120");
        // Imports persist too.
        assert_eq!(
            run(&exec, "import math\nmath.floor(7.9)").await.unwrap(),
            "7"
        );
    }

    #[tokio::test]
    async fn nested_tools_read_and_search_through_real_sandbox() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        exec.execute("write_file", r#"{"path":"notes.md","content":"alpha beacon\n"}"#)
            .await
            .unwrap();
        let out = run(
            &exec,
            "r = tools.read_file(path='notes.md')\nlen(r)",
        )
        .await
        .unwrap();
        // `read_file` returns the numbered-window rendering (header + numbered
        // lines), not the raw file bytes, so the length is bounded below by the
        // content and above by the read budget — assert the nested read
        // surfaced the file rather than an empty or error result.
        let len: usize = out
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("read_file length must be a number, got {out:?}: {e}"));
        assert!(
            (12..=10_240).contains(&len),
            "nested read_file must return the numbered window, got len={len}"
        );
        let s = run(&exec, "tools.search_code(query='beacon')").await.unwrap();
        assert!(s.contains("notes.md"), "search hit: {s}");
    }

    #[tokio::test]
    async fn nested_tool_workspace_escape_is_blocked() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        // A nested sandbox refusal rides back as the turn's output text (the
        // proxy re-raises it as a Python exception, so the exact denial and
        // the ran_calls ledger both surface) — the outside content never
        // leaks, and the worker stays alive for the next turn.
        let text = run(&exec, "tools.read_file(path='../../Windows/win.ini')")
            .await
            .expect("the turn renders the refusal as its output text");
        assert!(
            text.contains("Access denied") || text.contains("PathEscapeError"),
            "escape must be refused: {text}"
        );
        assert!(
            !text.contains("[fonts]"),
            "outside content must not leak: {text}"
        );
        // The nested refusal keeps the worker alive: the next turn answers.
        assert_eq!(run(&exec, "1 + 1").await.unwrap(), "2");
    }

    #[tokio::test]
    async fn escaping_multiline_quotes_backslash_utf8() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        // The code string itself carries embedded newlines, double quotes,
        // backslashes, and non-ASCII UTF-8; JSON round-trips it losslessly.
        let code = "s = \"quote\\\" back\\\\slash héllo 世界\"\nprint(s)\ns";
        let out = run(&exec, code).await.unwrap();
        assert!(out.contains("héllo 世界"), "utf-8 survives: {out}");
        assert!(out.contains("back\\slash"), "backslash survives: {out}");
        assert!(out.contains("quote\" back"), "quote survives: {out}");
    }

    #[tokio::test]
    async fn failure_lists_capped_ran_calls() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        // 200 proxy calls exceed the 64-entry retention cap: the ledger must
        // stay bounded, the failure report must still show the newest entries,
        // and the worker must survive the loop.
        let out = run(
            &exec,
            "for i in range(200):\n    tools.list_dir()\nraise ValueError('boom')",
        )
        .await
        .unwrap();
        assert!(out.contains("ValueError: boom"), "exact error: {out}");
        assert!(
            out.contains("ran_calls already executed"),
            "ledger listed: {out}"
        );
        // Capped at the 10 most recent: entries 191..=200 shown, older dropped.
        assert!(out.contains("200. list_dir"), "last entry shown: {out}");
        assert!(out.contains("191. list_dir"), "cap window start: {out}");
        assert!(
            !out.contains("\n190. list_dir"),
            "entries outside the window are dropped: {out}"
        );
        assert!(
            run(&exec, "len(ran_calls)").await.unwrap() == "64",
            "the ledger retains at most 64 entries"
        );
    }

    #[tokio::test]
    async fn proxy_refuses_unlisted_tools_and_input_cannot_read_stdin() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        let out = run(&exec, "tools.job_output(job_id='x')").await.unwrap();
        assert!(
            out.contains("not exposed through the proxy"),
            "unlisted tool refused: {out}"
        );
        let out = run(&exec, "input()").await.unwrap();
        assert!(
            out.contains("EOF when reading a line"),
            "stdin is an empty StringIO: {out}"
        );
    }

    #[tokio::test]
    async fn timeout_kills_worker_and_next_call_respawns_cleanly() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        run(&exec, "marker = 'persisted'").await.unwrap();
        let err = exec
            .execute(
                "execute",
                &json!({ "code": "while True:\n    pass", "timeout_ms": 500 }).to_string(),
            )
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("timed out"), "timeout reported: {msg}");
        // Clean respawn: the killed worker's namespace is gone, a fresh one
        // answers normally.
        let out = run(&exec, "1 + 1").await.unwrap();
        assert_eq!(out, "2");
        assert!(
            run(&exec, "'marker' in globals()").await.unwrap() == "False",
            "reset worker must not carry the old namespace"
        );
    }

    #[tokio::test]
    async fn recursive_tools_execute_is_refused() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        let out = run(&exec, "tools.execute(code='print(1)')").await.unwrap();
        assert!(
            out.contains("not exposed through the proxy"),
            "recursion refused: {out}"
        );
    }

    #[test]
    fn cap_output_respects_char_boundaries() {
        let big = "界".repeat(MAX_OUTPUT_BYTES); // 3 bytes per char
        let capped = cap_output(&big);
        assert!(capped.ends_with(TRUNCATION_NOTICE));
        assert!(capped.len() < big.len());
        // The retained body must be valid UTF-8 up to the notice.
        let body = capped.trim_end_matches(TRUNCATION_NOTICE);
        assert!(body.len() <= MAX_OUTPUT_BYTES);
    }

    #[test]
    fn failure_report_lists_at_most_ten_entries() {
        let calls: Vec<Value> = (1..=15)
            .map(|i| json!({"n": i, "tool": "write_file", "args": {"path": format!("file{i}.txt")}}))
            .collect();
        let report = failure_report("boom", &calls);
        assert!(report.contains("15. write_file"));
        assert!(report.contains("6. write_file"));
        // The cut window is entries 6..=15; "5. write_file" is a substring of
        // "15. write_file", so assert on the line-initial form.
        assert!(!report.contains("\n5. write_file"), "oldest cut: {report}");
    }

    #[tokio::test]
    async fn malformed_protocol_line_is_reported_and_worker_reset() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        // A non-JSON request line breaks the framing contract: the worker
        // reports the breakage on the protocol stream and exits, so the
        // session does not desync silently — and the next call respawns
        // cleanly through the executor path.
        let mut worker = Worker::spawn(&ws).await.unwrap();
        worker
            .stdin
            .write_all(b"not json at all\n")
            .await
            .unwrap();
        worker.stdin.flush().await.unwrap();
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            run_request(&mut worker, &exec, "1 + 1", Duration::from_secs(5)),
        )
        .await
        .expect("a malformed request line must be reported, not hang");
        // The worker's own error report rides back as the turn's output.
        let text = outcome.unwrap().text;
        assert!(
            text.contains("malformed request line"),
            "framing break must be reported: {text}"
        );
        worker.kill().await;
        let out = run(&exec, "1 + 1").await.unwrap();
        assert_eq!(out, "2");
    }
}