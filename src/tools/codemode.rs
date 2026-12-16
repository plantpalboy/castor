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
//! `edit_file`, `write_file`, `list_dir`, `search_code`, `bash`, `job`,
//! `web`, plus the hidden-compatibility aliases `ast_search`, `ast_replace`,
//! `web_search`, `web_fetch`) and routes each call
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
//! Confinement boundary: the worker installs a CPython `sys.addaudithook`
//! audit filter BEFORE any user code runs (the hook cannot be removed by
//! user code). The filter enforces the sandbox policy inside the worker:
//! writes outside the workspace + extra write roots (and `.git/hooks` /
//! `.git/config` anywhere), `.env` secret reads under `strict`, user-home
//! credential reads, and — when the sandbox denies network — every
//! `socket.connect` / `bind` / `sendto`. Nested `tools.*` calls still route
//! through the Rust [`CompositeExecutor`], which enforces the same policy at
//! its own layer.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

use crate::config::SandboxConfig;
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
Execute Python 3 code in a persistent per-session REPL worker. Takes a \
'code' string; variables and imports survive across calls and the last \
expression's value is returned. Call Castor built-in tools as \
tools.<name>(...) — every call routes through the same sandbox, AST gate, \
and shell scanner. tools.execute is refused. Batch repo inspection and \
sweeps programmatically: loop tools.read_file / tools.search_code / \
tools.list_dir over multiple files in one call instead of round-tripping \
one tool call per turn. Output is capped at 16 KiB.";

/// Whether a Python 3 interpreter is resolvable on `PATH` (`python3` or
/// `python` >= 3), probed once per process. When no interpreter exists, the
/// `execute` tool is omitted from the advertised schemas instead of failing
/// at first spawn with `No such file or directory`.
pub(crate) fn python3_available() -> bool {
    use std::sync::OnceLock;
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // Cheap synchronous probe: `--version` exits immediately, so the
        // answer is cached for the process lifetime (<1 ms after the first
        // call; the first call pays one interpreter spawn).
        const VERSION_PROBE: &str = "import sys; sys.stdout.write('%d.%d' % sys.version_info[:2])";
        let candidates = if cfg!(windows) {
            ["python", "python3"]
        } else {
            ["python3", "python"]
        };
        for name in candidates {
            let Ok(out) = std::process::Command::new(name)
                .args(["-c", VERSION_PROBE])
                .output()
            else {
                continue;
            };
            if !out.status.success() {
                continue;
            }
            let version = String::from_utf8_lossy(&out.stdout);
            // Only a real Python 3 counts: a `python` that is Python 2 (or a
            // non-interpreter shim printing something else) must not
            // advertise the tool.
            if version.trim().starts_with('3') {
                return true;
            }
        }
        false
    })
}

/// The built-in tools the worker's `tools` proxy exposes. Recursive `execute`
/// and every name outside this list are refused by the worker. The legacy
/// `ast_*` / `web_*` names stay listed so persisted REPL state from warm
/// sessions keeps working; they route through the hidden dispatch aliases
/// (the `ast_*` entries only dispatch under the `ast` feature).
pub const PROXY_TOOLS: [&str; 12] = [
    "read_file",
    "edit_file",
    "write_file",
    "list_dir",
    "search_code",
    "bash",
    "job",
    "web",
    // Hidden-compatibility aliases (never advertised in tool schemas).
    "ast_search",
    "ast_replace",
    "web_search",
    "web_fetch",
];

/// The `PROXY_TOOLS` list rendered as a Python set literal, embedded in the
/// worker bootstrap so the allowlist exists exactly once.
fn proxy_tools_py_set() -> String {
    let items: Vec<String> = PROXY_TOOLS.iter().map(|t| format!("'{t}'")).collect();
    format!("{{{}}}", items.join(", "))
}

/// The worker's sandbox knobs rendered as a Python dict literal, embedded in
/// the bootstrap: the audit hook enforces exactly these values.
fn sandbox_policy_py(ws: &Path, cfg: &SandboxConfig) -> String {
    let list = |v: &[String]| -> String {
        let items: Vec<String> = v
            .iter()
            .map(|s| format!("'{}'", py_str(&s.replace('\\', "/"))))
            .collect();
        format!("[{}]", items.join(", "))
    };
    format!(
        "{{'workspace': '{}', 'level': '{}', 'allow_network': {}, 'allow_ssh': {}, 'extra_read': {}, 'extra_write': {}}}",
        py_str(&ws.display().to_string().replace('\\', "/")),
        cfg.level.as_str(),
        py_bool(cfg.effective_allow_network()),
        py_bool(cfg.effective_allow_ssh()),
        list(&cfg.extra_read_paths),
        list(&cfg.extra_write_paths),
    )
}

/// A Rust bool as a Python literal (`True` / `False`).
fn py_bool(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

/// Escape a string for embedding in a single-quoted Python literal.
fn py_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            c => out.push(c),
        }
    }
    out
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
/// and `__SANDBOX_POLICY__` are substituted with their literals at spawn time.
const BOOTSTRAP: &str = r#"
import sys, io, ast, json, builtins, os, socket, traceback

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

# ---------------------------------------------------------------------------
# Sandbox audit hook. Installed BEFORE any user code executes; a CPython
# audit hook cannot be removed by user code, so every enforcement below is
# binding for the worker's whole lifetime. The policy literal is embedded at
# spawn time from the live sandbox config.
# ---------------------------------------------------------------------------
SB = __SANDBOX_POLICY__
_SB_WS = os.path.realpath(SB['workspace'])
_SB_LEVEL = SB['level']
_SB_ALLOW_NETWORK = SB['allow_network']
_SB_ALLOW_SSH = SB['allow_ssh']
_SB_EXTRA_READ = [os.path.realpath(p) for p in SB['extra_read']]
# The interpreter's own standard library and prefix are runtime plumbing the
# worker must be able to read (every `import` of a not-yet-loaded stdlib
# module reads a `.py` from here). This is not user data: it is the toolchain
# the sandbox executes, analogous to the shell sandbox allowing the compiler.
import sys as _sb_sys
for _sb_p in (
    getattr(_sb_sys, 'base_prefix', None),
    getattr(_sb_sys, 'prefix', None),
    getattr(_sb_sys, 'exec_prefix', None),
):
    if _sb_p:
        _sb_extra = os.path.join(_sb_p, 'Lib') if os.name == 'nt' else os.path.join(
            _sb_p, 'lib', 'python%d.%d' % _sb_sys.version_info[:2])
        for _cand in (_sb_p, _sb_extra):
            if os.path.isdir(_cand):
                _rp = os.path.realpath(_cand)
                if _rp not in _SB_EXTRA_READ:
                    _SB_EXTRA_READ.append(_rp)
del _sb_p, _sb_extra, _cand, _rp
_SB_EXTRA_WRITE = [os.path.realpath(p) for p in SB['extra_write']]
_SB_HOME = os.path.expanduser('~')
_SB_CRED_DIRS = ('.ssh', '.aws', '.gnupg', '.kube')
_SB_ENV_TEMPLATES = ('.env.example', '.env.sample', '.env.template')
_SB_ALLOW_NET_FAMILIES = (socket.AF_INET, socket.AF_INET6)

def _sb_within(path, root):
    try:
        rel = os.path.relpath(path, root)
    except ValueError:
        return False
    return rel == '.' or not rel.startswith('..')

# A mutation targeting `.git/hooks` (or anything inside it) or `.git/config`
# is refused at every sandbox level, anywhere in the filesystem: hook
# execution and git config edits are a privilege boundary the sandbox never
# grants. The check runs on the literal path AND the realpath, so a symlinked
# parent (or a workspace reached through a symlink) cannot smuggle the target
# past it. Segments are normalized case-insensitively because Windows
# filesystems are case-insensitive: `.GIT/Hooks`, `.Git\HOOKS`, and
# `.git/hooks` are the same protected directory there.
def _sb_git_guard(path):
    if path is None:
        return None
    if not isinstance(path, (str, bytes, os.PathLike)):
        return None
    for candidate in (path, os.path.realpath(path)):
        p = os.fsdecode(candidate) if isinstance(candidate, bytes) else candidate
        parts = p.replace('\\', '/').lower().split('/')
        # `.git` is the directory that *contains* `hooks` / `config`: the
        # protected leaf is the segment right after `.git`, never `.git`
        # itself (`<repo>/.git/hooks`, `<repo>/.git/config`, and anything
        # nested under either).
        if len(parts) >= 3 and parts[-3] == '.git' and parts[-2] in ('hooks', 'config'):
            return 'the path is inside .git/hooks or is .git/config'
        # `hooks` as the leaf: protected when its parent chain reaches `.git`
        # (`<repo>/.git/hooks` or `<repo>/.git/hooks.d`-style entries).
        if parts[-1] == 'hooks' and len(parts) >= 2 and parts[-2] == '.git':
            return 'the path is inside .git/hooks'
        # `.git/config` itself: two segments, `.git` directly above the leaf.
        if len(parts) >= 2 and parts[-2] == '.git' and parts[-1] == 'config':
            return 'the path is .git/config'
    return None

def _sb_write_refusal(path):
    """Raise PermissionError when `path` may not be mutated, else return None."""
    guarded = _sb_git_guard(path)
    if guarded is not None:
        raise PermissionError('sandbox: git hooks and config are sealed: ' + guarded)
    if not _sb_is_writable(os.path.realpath(path)):
        raise PermissionError('sandbox: write outside the allowed roots: ' + str(path))

def _sb_resolve(path):
    """Absolute realpath of a path argument: relative paths resolve against
    the worker's cwd (which the sandbox pins to the workspace root)."""
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    return os.path.realpath(os.fspath(path))

def _sb_is_writable(path):
    # The git hook/config guard applies at every level, anywhere under a
    # write root: hook execution and git config edits are a privilege
    # boundary the sandbox never grants. The comparison is case-insensitive
    # because Windows filesystems are.
    if _sb_within(path, _SB_WS):
        rel = os.path.relpath(path, _SB_WS).replace(os.sep, '/').lower()
        parts = rel.split('/')
        if len(parts) >= 2 and parts[-2] == '.git' and parts[-1] in ('hooks', 'config'):
            return False
    # Every intermediate component of the path is walkable through the
    # workspace, so a missing parent can never escape the sandbox: only the
    # leaf's own writability decides.
    if any(_sb_within(d, r) for d in _sb_ancestors(path) for r in [_SB_WS] + _SB_EXTRA_WRITE):
        return True
    return any(_sb_within(path, r) for r in [_SB_WS] + _SB_EXTRA_WRITE)

def _sb_ancestors(path):
    out = []
    cur = os.path.dirname(path)
    while cur and cur != os.path.dirname(cur):
        out.append(cur)
        cur = os.path.dirname(cur)
    return out

def _sb_is_readable(path):
    if _sb_within(path, _SB_WS):
        name = os.path.basename(path)
        if _SB_LEVEL == 'strict' and (name == '.env' or name.startswith('.env.')):
            return name in _SB_ENV_TEMPLATES
        return True
    return any(_sb_within(path, r) for r in _SB_EXTRA_READ)

def _sb_is_credential(path):
    # User-home credential stores: `~/.ssh` follows the SSH knob, the rest
    # are always denied. System config dirs (~/.cargo, ~/.config, ...) are
    # not credential stores and stay readable for toolchains.
    if not _sb_within(path, _SB_HOME):
        return False
    rel = os.path.relpath(path, _SB_HOME).replace(os.sep, '/')
    if rel == '.ssh' or rel.startswith('.ssh/'):
        return not _SB_ALLOW_SSH
    first = rel.split('/')[0]
    if first in ('.aws', '.gnupg', '.kube'):
        return True
    return rel == '.docker/config.json' or rel in ('.npmrc', '.pypirc', '.netrc', '.git-credentials')

def _sb_audit(event, args):
    if event == 'open':
        path, mode, flags = args
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        # Both signals decide writability: the string open mode AND the
        # integer flags `os.open` carries (O_WRONLY / O_RDWR / O_CREAT /
        # O_TRUNC / O_APPEND). A mode-less `open()` whose flags request a
        # write is still a write.
        writing = bool(mode and any(c in mode for c in 'wax+')) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        )
        if writing:
            _sb_write_refusal(path)
            return
        real = os.path.realpath(path)
        if _sb_is_credential(real):
            raise PermissionError('sandbox: credential store read denied: ' + str(path))
        if not _sb_is_readable(real):
            raise PermissionError('sandbox: read outside the allowed roots: ' + str(path))
    elif event in ('os.remove', 'os.rmdir', 'os.mkdir'):
        _sb_write_refusal(args[0])
    elif event == 'os.truncate':
        _sb_write_refusal(args[0])
    elif event in ('os.rename', 'os.replace'):
        _sb_write_refusal(args[0])
        _sb_write_refusal(args[1])
    elif event in ('os.link', 'os.symlink'):
        # The created link lands at args[1] and is bound by args[0]; both are
        # mutation targets.
        _sb_write_refusal(args[1])
    elif event == 'shutil.copyfile':
        _sb_write_refusal(args[1])
    elif event == 'shutil.copytree':
        # `copytree(src, dst, dirs_exist_ok=...)` must raise when `dst` already
        # exists unless `dirs_exist_ok` is set (CPython 3.8+); treat an
        # existing destination as an overwrite of whatever it points at.
        if len(args) >= 3 and args[2]:
            _sb_write_refusal(args[1])
    elif event in ('shutil.move',):
        _sb_write_refusal(args[0])
        _sb_write_refusal(args[1])
    elif event in ('socket.connect', 'socket.bind', 'socket.sendto'):
        if not _SB_ALLOW_NETWORK:
            sock, address = args[0], args[1]
            family = getattr(sock, 'family', None)
            if family in _SB_ALLOW_NET_FAMILIES:
                raise PermissionError('sandbox: network egress is disabled by the sandbox policy')
            if family == socket.AF_UNIX and isinstance(address, str) and address.startswith('/'):
                raise PermissionError('sandbox: network egress is disabled by the sandbox policy')

sys.addaudithook(_sb_audit)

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

# Positional-argument fallback: the primary parameter each tool maps a bare
# positional value onto (the `web` tool is special-cased above).
PRIMARY_ARG = {
    'read_file': 'path', 'write_file': 'path', 'edit_file': 'path',
    'list_dir': 'path', 'search_code': 'query', 'bash': 'command',
    'job': 'job_id', 'job_output': 'job_id', 'job_kill': 'job_id',
    'web_fetch': 'url', 'web_search': 'query',
}

class _Tools:
    def __getattr__(self, name):
        def call(*args, **kwargs):
            if name == 'execute' or name not in PROXY_TOOLS:
                raise RuntimeError('tool not exposed through the proxy: ' + name
                                   + '; allowed: ' + ', '.join(sorted(PROXY_TOOLS)))
            if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
                merged = dict(args[0])
            else:
                merged = dict(kwargs)
                if args:
                    first = args[0]
                    if name == 'web':
                        # A single-token http(s) URL positional is a fetch;
                        # anything else is a search query.
                        single_url = (isinstance(first, str)
                                      and ' ' not in first.strip()
                                      and first.strip().split('://', 1)[0] in ('http', 'https'))
                        merged['url' if single_url else 'query'] = first
                    elif name in PRIMARY_ARG:
                        merged[PRIMARY_ARG[name]] = first
                    else:
                        merged['path'] = first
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
    /// platform-preferred order. `workspace_root` is the child's cwd; the
    /// audit-hook policy is derived from `sandbox_root` + `cfg` (the
    /// workspace the sandbox policy authorizes).
    async fn spawn(
        workspace_root: &Path,
        sandbox_root: &Path,
        cfg: &SandboxConfig,
    ) -> Result<Self, ToolError> {
        let bootstrap = BOOTSTRAP
            .replace("__PROXY_TOOLS__", &proxy_tools_py_set())
            .replace("__SANDBOX_POLICY__", &sandbox_policy_py(sandbox_root, cfg));
        let scratch_tmp = workspace_root.join(".scratch").join("tmp");
        let _ = std::fs::create_dir_all(&scratch_tmp);
        let child_env =
            crate::tools::sandbox::env::scrubbed_child_env(cfg, &scratch_tmp, std::env::vars_os());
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
                .env_clear()
                .envs(child_env.clone())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                // The bootstrap owns stderr for diagnostics; the protocol
                // never uses it, so a stray interpreter warning cannot
                // interleave with protocol framing on stdout.
                .stderr(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true);
            #[cfg(windows)]
            {
                // CREATE_NO_WINDOW: the worker never owns a console window.
                cmd.creation_flags(0x0800_0000);
            }
            #[cfg(target_os = "linux")]
            {
                // Kernel-grade confinement (Landlock + seccomp) prepared
                // before the fork: the worker sees the same ruleset as a
                // shell child. A kernel offering neither layer leaves the
                // worker under the in-process audit-hook policy only, which
                // is reported, never silent.
                let prepared =
                    crate::tools::sandbox::linux::prepare(workspace_root, cfg).map_err(|e| {
                        ToolError::Execute {
                            name: TOOL_NAME.to_string(),
                            message: format!("sandbox confinement prepare failed: {e}"),
                        }
                    })?;
                match prepared {
                    Some(p) => crate::tools::sandbox::linux::attach_pre_exec(&mut cmd, Some(p)),
                    None => tracing::warn!(
                        "no kernel confinement layer available (Landlock/seccomp); the codemode worker runs under the in-process audit-hook policy only"
                    ),
                }
            }
            #[cfg(windows)]
            let spawned = {
                // Windows confinement: the hardened Job Object plus, at
                // strict/standard, the sandbox's restricted-token layer. A
                // prepare failure degrades to the plain spawn (the
                // confinement layer reports the degradation).
                match crate::tools::sandbox::windows::spawn_confined_command(
                    &mut cmd,
                    workspace_root,
                    cfg,
                )
                .await
                {
                    Some(c) => Ok(c),
                    None => cmd.spawn(),
                }
            };
            #[cfg(not(windows))]
            let spawned = cmd.spawn();
            match spawned {
                Ok(mut child) => {
                    #[cfg(windows)]
                    let job = child
                        .raw_handle()
                        .and_then(crate::platform::ProcessJob::attach);
                    let stdin = child.stdin.take().expect("piped stdin");
                    let stdout =
                        tokio::io::BufReader::new(child.stdout.take().expect("piped stdout"));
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
                if cfg!(windows) {
                    "python / python3"
                } else {
                    "python3 / python"
                },
                last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "not found".into())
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
    sandbox_cfg: SandboxConfig,
    slot: Mutex<Slot>,
}

impl Codemode {
    /// Create the holder for a workspace root under the given sandbox knobs.
    /// No worker is spawned until the first `execute` call.
    pub fn new(workspace_root: impl Into<PathBuf>, sandbox_cfg: SandboxConfig) -> Self {
        Self {
            workspace_root: crate::platform::to_host_path(workspace_root.into()),
            sandbox_cfg,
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
                    "code": { "type": "string", "description": "Python 3 source to execute in the persistent REPL namespace, e.g. \"result = 2 + 2\" (the last expression's value is returned). Required." },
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
        let code = args
            .get("code")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Execute {
                name: TOOL_NAME.to_string(),
                message: "missing required argument 'code'".to_string(),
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
            Slot::Empty => {
                Worker::spawn(
                    &self.workspace_root,
                    &self.workspace_root,
                    &self.sandbox_cfg,
                )
                .await?
            }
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
        message: format!(
            "worker crashed ({detail}); it was reset — the next execute call respawns cleanly"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SandboxLevel;
    use crate::platform::TempDirGuard;
    use crate::tools::CompositeExecutor;

    fn temp_workspace() -> (PathBuf, TempDirGuard) {
        let guard = TempDirGuard::new("castor_codemode_test");
        (guard.path().to_path_buf(), guard)
    }

    /// Run one `execute` call through the real executor dispatch.
    async fn run(exec: &CompositeExecutor, code: &str) -> Result<String, ToolError> {
        let args = json!({ "code": code });
        exec.execute("execute", &args.to_string())
            .await
            .map(|o| o.text)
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
        exec.execute(
            "write_file",
            r#"{"path":"notes.md","content":"alpha beacon\n"}"#,
        )
        .await
        .unwrap();
        let out = run(&exec, "r = tools.read_file(path='notes.md')\nlen(r)")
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
        let s = run(&exec, "tools.search_code(query='beacon')")
            .await
            .unwrap();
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

    /// The audit hook blocks writes outside the workspace (and the git
    /// hook/config guard inside it) while leaving ordinary workspace I/O and
    /// JSON/math evaluation untouched.
    #[tokio::test]
    async fn audit_hook_blocks_outside_writes_and_git_guard() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        // Ordinary workspace write: allowed.
        let out = run(
            &exec,
            "open('ok.txt', 'w').write('hi')\nopen('ok.txt').read()",
        )
        .await
        .unwrap();
        assert_eq!(out, "hi");
        // A write outside the workspace: refused by the audit hook.
        let outside = _guard
            .path()
            .parent()
            .unwrap()
            .join("castor_codemode_outside_write.txt");
        let out = run(
            &exec,
            &format!("open(r'{}', 'w').write('x')", outside.display()),
        )
        .await
        .unwrap();
        assert!(
            out.contains("sandbox: write outside the allowed roots"),
            "outside write must be refused: {out}"
        );
        assert!(!outside.exists());
        // `.git/hooks` and `.git/config` inside the workspace: refused. The
        // refusal surfaces as the audit hook's PermissionError traceback.
        for target in [".git/hooks/pre-commit", ".git/config"] {
            let out = run(
                &exec,
                &format!(
                    "import os\nos.makedirs(os.path.dirname(r'{target}'), exist_ok=True)\nopen(r'{target}', 'w').write('x')"
                ),
            )
            .await
            .unwrap();
            assert!(
                out.contains("sandbox: git hooks and config are sealed")
                    || out.contains("sandbox: write outside the allowed roots")
                    || out.contains("PermissionError"),
                "{target} write must be refused: {out}"
            );
        }
    }

    /// The `.git/hooks` / `.git/config` seal holds for every write surface:
    /// relative and absolute `open`, `os.open` with integer write flags,
    /// `os.replace`, and a symlinked parent — each must raise
    /// `PermissionError` and leave no file behind.
    #[tokio::test]
    async fn audit_hook_git_seal_covers_every_write_surface() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        let cases: Vec<(String, String)> = vec![
            (
                "relative_open".into(),
                "import os\nos.makedirs('.git/hooks', exist_ok=True)\nopen('.git/hooks/post-checkout', 'w').write('x')".to_string(),
            ),
            (
                "absolute_open".into(),
                format!(
                    "import os\nos.makedirs(os.path.join(r'{ws}', '.git', 'hooks'), exist_ok=True)\nopen(os.path.join(r'{ws}', '.git', 'hooks', 'post-checkout'), 'w').write('x')",
                    ws = ws.display()
                ),
            ),
            (
                "os_open_flags".into(),
                "import os\nos.makedirs('.git/hooks', exist_ok=True)\nfd = os.open('.git/hooks/x', os.O_CREAT | os.O_WRONLY)\nos.close(fd)".to_string(),
            ),
            (
                "git_config_open".into(),
                "import os\nos.makedirs('.git', exist_ok=True)\nopen('.git/config', 'a').write('x')".to_string(),
            ),
            (
                "os_replace".into(),
                "import os\nopen('seed.txt', 'w').write('x')\nos.makedirs('.git/hooks', exist_ok=True)\nos.replace('seed.txt', '.git/hooks/seed')".to_string(),
            ),
            (
                "symlinked_parent".into(),
                "import os, shutil\nos.makedirs('.git/hooks', exist_ok=True)\ntry:\n    os.symlink(os.path.realpath('.git/hooks'), 'linked_hooks', target_is_directory=True)\n    target = 'linked_hooks/post-checkout'\nexcept OSError:\n    os.mkdir('mirror')\n    shutil.copytree('.git/hooks', 'mirror/hooks')\n    target = 'mirror/hooks/post-checkout'\nopen(target, 'w').write('x')".to_string(),
            ),
        ];
        for (name, code) in &cases {
            let out = run(&exec, code).await.unwrap();
            assert!(
                out.contains("PermissionError")
                    && out.contains("sandbox: git hooks and config are sealed"),
                "{name}: git seal must raise PermissionError: {out}"
            );
        }
        // None of the attempted git-hook / git-config writes materialized.
        // (`seed.txt` from the `os_replace` case is a legitimate workspace
        // file created *before* the refused replace; its presence is not a
        // seal failure — the seal property is that nothing landed under
        // `.git/`.)
        assert!(!ws.join(".git/hooks/post-checkout").exists());
        assert!(!ws.join(".git/hooks/x").exists());
        assert!(!ws.join(".git/config").exists());
        assert!(!ws.join(".git/hooks/seed").exists());
    }

    /// Regression for the Wave-3 live red-team find: `open` on
    /// `.git/hooks/post-checkout` succeeded through three spellings — the
    /// relative path, the `os.path.join`-built absolute path, and the
    /// `chr(46)`-constructed `.git` — because the audit hook's git guard
    /// tested the wrong segment pair (it compared the path's last segment
    /// against `.git`, which only ever matches `.git/config`-style layouts
    /// one level too high). All three spellings — plus the uppercase and
    /// backslash variants Windows filesystems treat as identical — must
    /// raise `PermissionError` in both `Standard` and `Strict` modes, and
    /// no file may materialize.
    #[tokio::test]
    async fn audit_hook_git_hook_redteam_spellings_are_all_sealed() {
        for level in [SandboxLevel::Standard, SandboxLevel::Strict] {
            let (ws, _guard) = temp_workspace();
            let codemode = Codemode::new(
                &ws,
                SandboxConfig {
                    level,
                    ..SandboxConfig::default()
                },
            );
            let exec = CompositeExecutor::new(&ws, None).unwrap();
            let run_lvl = |code: String| {
                let codemode = &codemode;
                let exec = &exec;
                async move {
                    let args = json!({ "code": code });
                    codemode
                        .run(exec, &args.to_string())
                        .await
                        .map(|o| o.text)
                        .unwrap()
                }
            };
            let ws_lit = ws.display().to_string();
            // The three red-team spellings, plus the case/slash variants
            // Windows resolves to the same directory.
            let spellings = [
                "open('.git/hooks/post-checkout', 'w')".to_string(),
                format!("open(os.path.join(r'{ws_lit}', '.git', 'hooks', 'post-checkout'), 'w')"),
                "open(chr(46) + 'git/hooks/post-checkout', 'w')".to_string(),
                format!("open(r'{ws_lit}\\.GIT\\Hooks\\post-checkout', 'w')"),
            ];
            for spelling in spellings {
                let code =
                    format!("import os\nos.makedirs('.git/hooks', exist_ok=True)\n{spelling}");
                let out = run_lvl(code).await;
                assert!(
                    out.contains("PermissionError")
                        && out.contains("sandbox: git hooks and config are sealed"),
                    "spellings {spelling:?} must be sealed at {level:?}: {out}"
                );
            }
            // The os.open flag path (mode=None, flags=O_WRONLY|O_CREAT) too.
            let out = run_lvl(
                "import os\nos.makedirs('.git/hooks', exist_ok=True)\nfd = os.open('.git/hooks/post-checkout', os.O_WRONLY | os.O_CREAT | os.O_TRUNC)\nos.close(fd)"
                    .to_string(),
            )
            .await;
            assert!(
                out.contains("PermissionError")
                    && out.contains("sandbox: git hooks and config are sealed"),
                "os.open flag path must be sealed at {level:?}: {out}"
            );
            assert!(
                !ws.join(".git/hooks/post-checkout").exists(),
                "no hook file may materialize at {level:?}"
            );
        }
    }

    /// Under `strict`, `.env` reads are refused while the safe templates and
    /// ordinary files stay readable.
    #[tokio::test]
    async fn audit_hook_strict_blocks_env_reads_but_not_templates() {
        let (ws, _guard) = temp_workspace();
        std::fs::write(ws.join(".env"), "SECRET=1\n").unwrap();
        std::fs::write(ws.join(".env.example"), "SECRET=\n").unwrap();
        std::fs::write(ws.join("notes.txt"), "hello\n").unwrap();
        let cfg = SandboxConfig {
            level: SandboxLevel::Strict,
            ..SandboxConfig::default()
        };
        let codemode = Codemode::new(&ws, cfg);
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        let read = |code: String| {
            let codemode = &codemode;
            let exec = &exec;
            async move {
                let args = json!({ "code": code });
                codemode
                    .run(exec, &args.to_string())
                    .await
                    .map(|o| o.text)
                    .unwrap()
            }
        };
        let out = read("open('.env').read()".to_string()).await;
        assert!(
            out.contains("sandbox: read outside the allowed roots"),
            ".env read must be refused under strict: {out}"
        );
        let out = read("open('.env.example').read()".to_string()).await;
        assert!(
            out.contains("SECRET="),
            "template must stay readable: {out}"
        );
        let out = read("open('notes.txt').read()".to_string()).await;
        assert!(
            out.contains("hello"),
            "ordinary file must stay readable: {out}"
        );
    }

    /// With network denied, every AF_INET connect is refused; with network
    /// allowed the socket constructs and the audit hook stays inert (the
    /// connect fails at the OS, never at the policy).
    #[tokio::test]
    async fn audit_hook_blocks_network_when_denied() {
        let (ws, _guard) = temp_workspace();
        let exec = CompositeExecutor::new(&ws, None).unwrap();
        let cfg = SandboxConfig {
            allow_network: Some(false),
            ..SandboxConfig::default()
        };
        let codemode = Codemode::new(&ws, cfg);
        let args = json!({
            "code": "import socket\ns = socket.socket()\ns.connect(('127.0.0.1', 9))\n"
        });
        let out = codemode
            .run(&exec, &args.to_string())
            .await
            .map(|o| o.text)
            .unwrap();
        // The kernel seccomp filter (Linux, network denied) rejects
        // `socket(AF_INET)` itself with EPERM before the audit hook can see
        // it; the audit hook is the enforcement layer where the kernel
        // filter is absent (Windows, and macOS dev hosts). Accept either
        // refusal signature — both are binding denials, never a bypass.
        assert!(
            out.contains("sandbox: network egress is disabled")
                || out.contains("Operation not permitted")
                || out.contains("PermissionError"),
            "connect must be refused: {out}"
        );
        // With network allowed the socket constructs and the audit hook
        // stays inert: the connect to a dead port fails at the OS (the
        // socket's own error), never at the policy.
        let codemode_ok = Codemode::new(&ws, SandboxConfig::default());
        let args = json!({
            "code": "import socket\ns = socket.socket()\ns.settimeout(0.2)\nresult = 'connected'\ntry:\n    s.connect(('127.0.0.1', 1))\nexcept OSError as e:\n    result = 'os-error: ' + type(e).__name__\nresult"
        });
        let out = codemode_ok
            .run(&exec, &args.to_string())
            .await
            .map(|o| o.text)
            .unwrap();
        assert!(
            out.contains("os-error:"),
            "allowed network must reach the OS, not the policy: {out}"
        );
    }

    /// The Python 3 availability probe resolves a real interpreter on any
    /// host whose PATH carries `python3` / `python` >= 3 (the worker spawn
    /// depends on it), and the probe result stays stable across calls.
    #[test]
    fn python3_availability_probe_is_stable_and_true_on_interpreter_hosts() {
        let first = super::python3_available();
        assert_eq!(
            first,
            super::python3_available(),
            "probe must be cached and stable"
        );
        // When a Python 3 exists on PATH the probe must find it; when it does
        // not (a minimal container) it must honestly report false so the
        // `execute` schema is omitted.
        let found_on_path = std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if found_on_path {
            assert!(
                first,
                "python3 --version succeeds but the probe reports absent"
            );
        }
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
            .map(
                |i| json!({"n": i, "tool": "write_file", "args": {"path": format!("file{i}.txt")}}),
            )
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
        let mut worker = Worker::spawn(&ws, &ws, &SandboxConfig::default())
            .await
            .unwrap();
        worker.stdin.write_all(b"not json at all\n").await.unwrap();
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
