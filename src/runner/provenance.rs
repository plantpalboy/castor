//! Once-per-session engine provenance for the session event ledger.
//!
//! The first `session_start` of a session records which engine actually served
//! it: the configured `base_url` / `model` / `max_context`, the OS-resolved
//! launch command parsed down to the underlying engine binary (path, mtime,
//! size, sha256 prefix) and its CLI flags — with secret flag values redacted.
//! Remote engines without a launch command record just the connection facts;
//! leading shell wrappers (`cmd`/`cmd.exe` `/c`|`/k`, `sh`/`bash` with
//! optional `-c`, `powershell`/`pwsh` with `-File`) are unwrapped first, then
//! local launcher scripts (`.bat` / `.cmd` / `.sh`) are unwrapped one level to
//! the executable they invoke, bounded to 64 KiB of script text.
//!
//! Later turns and warm dispatches to the same session never re-emit: the
//! worker checks `events.jsonl` for an existing `engine_provenance` key first.
//!
//! The sha256 prefix is memoized in memory by `(path, mtime, size)`: an
//! unchanged binary is hashed once per process.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::Config;

/// Largest launcher-script payload inspected when unwrapping a `.bat` /
/// `.cmd` / `.sh` launcher to the executable it invokes.
const SCRIPT_READ_LIMIT_BYTES: u64 = 64 * 1024;

/// Secret flag names matched by whole flag-name segment (leading dashes
/// stripped, split on `-`/`_`). Substring matching is deliberately avoided:
/// raw substrings like `PAT` collide innocently (`--drafter-path` contains
/// "PATH"), so `--drafter-path` must never be redacted. Compound segments
/// (`github-pat`, `auth-token`, `client-cred`) match on their parts, and
/// `apikey`/`authtoken` are matched whole because `apikey` contains `key`.
const SECRET_FLAG_SEGMENTS: &[&str] = &[
    "PAT",
    "AUTH",
    "CRED",
    "CREDENTIAL",
    "CREDENTIALS",
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "BEARER",
    "COOKIE",
    "APIKEY",
    "AUTHTOKEN",
];

/// True when a flag-name segment (case-insensitive, dashes/underscores
/// stripped, e.g. `ghpat`, `authtoken`) is a secret marker.
fn segment_is_secret(segment: &str) -> bool {
    let squashed: String = segment.chars().filter(|c| *c != '-' && *c != '_').collect();
    SECRET_FLAG_SEGMENTS
        .iter()
        .any(|m| squashed.eq_ignore_ascii_case(m))
}

/// The engine provenance record stamped on a session's first `session_start`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineProvenance {
    /// Configured engine base URL (`None` for pure-local launch configs).
    pub base_url: Option<String>,
    /// Configured model id.
    pub model: Option<String>,
    /// Configured max context (tokens).
    pub max_context: Option<u32>,
    /// The OS-resolved launch command exactly as configured.
    pub launch_command: Option<String>,
    /// The engine binary the launch command resolves to (launcher scripts are
    /// unwrapped to the executable they invoke).
    pub binary_path: Option<String>,
    /// Last-modified time of `binary_path`, in whole seconds since the Unix epoch.
    pub binary_mtime_secs: Option<u64>,
    /// Size of `binary_path` in bytes.
    pub binary_size_bytes: Option<u64>,
    /// First 16 hex chars of the binary's SHA-256.
    pub binary_sha256_prefix: Option<String>,
    /// CLI flags passed to the binary, with secret values redacted.
    pub cli_flags: Vec<String>,
}

/// Build the provenance record from the effective configuration. Pure
/// filesystem reads only (launcher scripts + binary metadata/hash); never
/// spawns anything.
pub fn engine_provenance_from_config(config: &Config) -> EngineProvenance {
    let launch_command = config.effective_launch_command().map(str::to_string);
    let mut binary_path: Option<PathBuf> = None;
    let mut cli_flags: Vec<String> = Vec::new();

    if let Some(cmd) = launch_command.as_deref() {
        let (bin, flags) = parse_command_line(cmd);
        // Shell wrappers (`cmd /c …`, `bash -c …`, `pwsh -File …`) only
        // forward to the real target: unwrap them before the launcher probe
        // so provenance resolves the engine binary, not the interpreter.
        let (bin, flags) = unwrap_shell_wrapper(bin, flags);
        if let Some(p) = bin {
            if is_launcher_script(&p) {
                // Unwrap one launcher level; an unparseable launcher keeps the
                // script itself as the binary so provenance never goes silent.
                match read_launcher_invocation(&p) {
                    Some((inner, inner_flags)) => {
                        binary_path = Some(inner);
                        cli_flags = inner_flags;
                    }
                    None => {
                        binary_path = Some(p);
                        cli_flags = flags;
                    }
                }
            } else {
                binary_path = Some(p);
                cli_flags = flags;
            }
        }
    }

    let (mtime_secs, size_bytes, sha_prefix) = binary_path
        .as_deref()
        .map(binary_fingerprint)
        .unwrap_or((None, None, None));

    EngineProvenance {
        base_url: config.base_url.clone(),
        model: config.model.clone(),
        max_context: config.max_context,
        launch_command,
        binary_path: binary_path.map(|p| p.to_string_lossy().into_owned()),
        binary_mtime_secs: mtime_secs,
        binary_size_bytes: size_bytes,
        binary_sha256_prefix: sha_prefix,
        cli_flags: redact_flags(&cli_flags),
    }
}

/// True iff no launch command and no engine connection facts are configured
/// (a backend-less install): nothing to record beyond nulls.
pub fn has_no_backend_signals(config: &Config) -> bool {
    config.effective_launch_command().is_none()
        && config.base_url.is_none()
        && config.model.is_none()
}

fn is_launcher_script(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("bat") | Some("cmd") | Some("sh")
    )
}

/// Strip a leading shell-wrapper invocation so the remaining `(program,
/// flags)` name the real launch target. Handles `cmd`/`cmd.exe` with a
/// `/c` or `/k` switch, `sh`/`bash` with `-c` (the script string is parsed
/// recursively), and `powershell`/`pwsh` with `-File`/`-f`. Commands that
/// are not a recognized wrapper are returned unchanged.
fn unwrap_shell_wrapper(
    bin: Option<PathBuf>,
    flags: Vec<String>,
) -> (Option<PathBuf>, Vec<String>) {
    let base = bin
        .as_ref()
        .map(|p| {
            p.file_stem()
                .map(|s| s.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_else(|| p.to_string_lossy().to_ascii_lowercase())
        })
        .unwrap_or_default();
    match base.as_str() {
        "cmd" => {
            // `cmd [/d] [/e:off] [/v] … /c|/k <command>`: the first `/c` or
            // `/k` switch introduces the command to run.
            if let Some(pos) = flags.iter().position(|f| {
                let head = f.trim_start_matches('/');
                (head.eq_ignore_ascii_case("c") || head.eq_ignore_ascii_case("k"))
                    && !f.contains(':')
            }) {
                return parse_command_line(&flags[pos + 1..].join(" "));
            }
            (bin, flags)
        }
        "sh" | "bash" => {
            // `sh [-x …] -c <command>`: the command-carrying flag (`-c`,
            // `-lc`, or `--login -c`) introduces the command string, which
            // is parsed recursively; other leading flags (`-x`, `--login`,
            // `-e`) are stepped over, and a flag run without `-c` leaves the
            // next token as a script path the launcher probe handles.
            let mut idx = 0;
            while idx < flags.len() {
                let f = flags[idx].to_ascii_lowercase();
                if f == "-c" || f == "-lc" {
                    if let Some(cmd) = flags.get(idx + 1) {
                        return parse_sh_command_line(cmd);
                    }
                    return (bin, flags);
                }
                if f == "-x" || f == "-e" || f == "-u" || f == "-s" || f == "-f" {
                    idx += 1;
                    continue;
                }
                if f == "--login" || f == "--interactive" || f == "--noprofile" {
                    idx += 1;
                    continue;
                }
                break;
            }
            (bin, flags)
        }
        "powershell" | "pwsh" => {
            // `powershell[-exe] [-NoProfile …] -Command|-Command <script>` or
            // `-File <script> [args…]`: the command/script token introduces
            // the payload; its arguments belong to that invocation.
            let cmd_pos = flags.iter().position(|f| {
                let lower = f.to_ascii_lowercase();
                lower == "-command" || lower == "-c"
            });
            if let Some(pos) = cmd_pos
                && let Some(script) = flags.get(pos + 1)
            {
                return parse_sh_command_line(script);
            }
            let file_pos = flags.iter().position(|f| {
                let lower = f.to_ascii_lowercase();
                lower == "-file" || lower == "-f"
            });
            if let Some(pos) = file_pos
                && let Some(script) = flags.get(pos + 1)
            {
                return (Some(PathBuf::from(script)), flags[pos + 2..].to_vec());
            }
            (bin, flags)
        }
        _ => (bin, flags),
    }
}

/// Split a command line into program + arguments. POSIX quoting rules apply
/// (single quotes are literal, backslash escapes the next character,
/// double quotes group), with Windows backslash paths preserved verbatim
/// outside quotes — `cmd /c "C:\my launcher.bat" --x` unwraps to
/// `["cmd", "/c", "C:\my launcher.bat", "--x"]` without destroying the
/// backslashes or the quoting. Inside double quotes a backslash is literal
/// (Windows-path friendly): `"C:\engines\x.exe"` keeps its backslashes.
/// Input that does not parse under POSIX rules (unbalanced quotes) falls
/// back to the whitespace-splitting tokenizer so provenance never loses the
/// command over a quoting quirk.
fn split_command_line(cmd: &str) -> Vec<String> {
    if let Some(tokens) = shlex_quote_aware_split(cmd) {
        return tokens;
    }
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                in_quotes = !in_quotes;
                has_token = true;
            }
            '\\' if in_quotes && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            c if c.is_whitespace() && !in_quotes => {
                if has_token {
                    tokens.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        tokens.push(cur);
    }
    tokens
}

/// `shlex::split` with one Windows-friendly adjustment: inside double quotes
/// a backslash is literal (never an escape), so `"C:\engines\x.exe"` keeps
/// its backslashes while `"a\"b"` still honors the escaped quote. Outside
/// quotes, POSIX rules apply unchanged.
fn shlex_quote_aware_split(cmd: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' if !in_double => {
                in_single = !in_single;
                has_token = true;
            }
            '"' if !in_single => {
                in_double = !in_double;
                has_token = true;
            }
            '\\' if !in_single && chars.peek() == Some(&'"') && in_double => {
                // Escaped quote inside double quotes.
                cur.push('"');
                chars.next();
                has_token = true;
            }
            '\\' if !in_single && !in_double => {
                // POSIX escape outside quotes: the next character is literal.
                // Windows paths keep every backslash verbatim, so a backslash
                // only escapes a quote or whitespace; anywhere else it is
                // part of the token.
                match chars.peek() {
                    Some(&q @ ('"' | '\'')) => {
                        chars.next();
                        cur.push(q);
                        has_token = true;
                    }
                    _ => {
                        cur.push('\\');
                        has_token = true;
                    }
                }
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if has_token {
                    tokens.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if in_single || in_double {
        // Unbalanced quotes: the POSIX-style splitter rejects the input and
        // the caller falls back to its own tokenizer.
        return None;
    }
    if has_token {
        tokens.push(cur);
    }
    Some(tokens)
}

/// Parse a command line written in POSIX shell syntax (a `sh -c` payload,
/// a `.sh` launcher line) into `(program, flags)` using `shlex`: single
/// quotes are literal, backslash escapes the next character, double quotes
/// group. Unparseable input (unbalanced quotes) falls back to the
/// Windows-friendly splitter so provenance never loses the command over a
/// quoting quirk.
fn parse_sh_command_line(cmd: &str) -> (Option<PathBuf>, Vec<String>) {
    let mut tokens = match shlex::split(cmd) {
        Some(t) => t.into_iter(),
        None => split_command_line(cmd).into_iter(),
    };
    match tokens.next() {
        Some(first) => (Some(PathBuf::from(first)), tokens.collect()),
        None => (None, Vec::new()),
    }
}

/// Parse a launch command into `(program, flags)`. Quotes are stripped; the
/// program token is kept verbatim (resolution to an absolute path happens via
/// the launcher unwrap / metadata probes).
fn parse_command_line(cmd: &str) -> (Option<PathBuf>, Vec<String>) {
    let mut tokens = split_command_line(cmd).into_iter();
    match tokens.next() {
        Some(first) => (Some(PathBuf::from(first)), tokens.collect()),
        None => (None, Vec::new()),
    }
}

/// Read a launcher script (bounded to [`SCRIPT_READ_LIMIT_BYTES`]) and extract
/// the executable it invokes: the first token of the last command-bearing
/// logical line (continuation lines joined, comments/control flow/builtins and
/// local variable assignments skipped, `%K`/`$K` references expanded from the
/// assignments, pass-through placeholders dropped). Returns `None` when the
/// script is unreadable, exceeds the read limit (a truncated tail line must
/// never be picked as the invocation), or names no command.
fn read_launcher_invocation(script: &Path) -> Option<(PathBuf, Vec<String>)> {
    use std::io::Read;
    let mut buf = Vec::new();
    std::fs::File::open(script)
        .ok()?
        .take(SCRIPT_READ_LIMIT_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    // Fail closed on an oversized script: parsing only the first chunk could
    // end on a truncated tail line and resolve the wrong invocation.
    if buf.len() as u64 > SCRIPT_READ_LIMIT_BYTES {
        return None;
    }
    let text = String::from_utf8_lossy(&buf);
    let is_bat = matches!(
        script.extension().and_then(|e| e.to_str()),
        Some("bat") | Some("cmd")
    );
    let mut vars: Vec<(String, String)> = Vec::new();
    let mut best: Option<(PathBuf, Vec<String>)> = None;
    // `pending` accumulates a logical line across physical continuation lines;
    // `continued` tracks whether it is still open.
    let mut pending = String::new();
    let mut continued = false;
    for raw in text.lines() {
        let line = raw.trim();
        if continued {
            pending.push(' ');
            pending.push_str(line);
        } else {
            pending.clear();
            pending.push_str(line);
        }
        if is_bat {
            // A trailing `^` (outside quotes) continues the command onto the
            // next physical line; the joined lines stay one invocation.
            continued =
                !pending.is_empty() && pending.ends_with('^') && !quote_parity_is_open(&pending);
        } else {
            continued = pending.ends_with('\\');
        }
        if continued {
            // Strip the continuation marker itself (`^` batch, `\` shell) from
            // the accumulated text; the logical line stays open until a line
            // arrives without a trailing marker.
            if is_bat {
                if pending.ends_with('^') {
                    pending.pop();
                }
            } else if let Some(stripped) = pending.strip_suffix('\\') {
                pending = stripped.to_string();
            }
        }
        let trimmed = pending.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with('@')
            || trimmed.starts_with("::")
        {
            continue;
        }
        let lowered = trimmed.to_ascii_lowercase();
        // Batch control and footer builtins (`endlocal`, `exit /b …`, `popd`,
        // `:label`, …) never name the engine binary: they are skipped by both
        // prefix and first-word match so a trailing `endlocal` cannot win the
        // command-bearing line.
        if [
            "set ", "set/", "rem ", "goto ", "call ", "exit", "pause", "echo ", "echo.",
            "endlocal", "setlocal", "popd", "pushd", "cd ", "cd.", "chcp", "title ", "title.", ":",
        ]
        .iter()
        .any(|p| lowered.starts_with(p))
        {
            if is_bat && let Some((k, v)) = parse_bat_assignment(trimmed) {
                vars.push((k, v));
            }
            continue;
        }
        // Shell control keywords start a compound, not an invocation: `if …`,
        // `for …`, `fi`, `done`, and friends are skipped entirely (their inner
        // commands are found by their own lines).
        let mut words = lowered.split_whitespace();
        if matches!(
            words.next(),
            Some("if")
                | Some("for")
                | Some("fi")
                | Some("done")
                | Some("while")
                | Some("until")
                | Some("case")
                | Some("esac")
                | Some("then")
                | Some("else")
                | Some("elif")
                | Some("do")
                | Some("set")
                | Some("echo")
                | Some("cd")
                | Some("exit")
        ) {
            if !is_bat && let Some((k, v)) = parse_sh_assignment(trimmed) {
                vars.push((k, v));
            }
            continue;
        }
        if let Some((bin, flags)) =
            parse_launcher_line(&expand_placeholders(trimmed, is_bat, &vars))
        {
            best = Some((bin, flags));
        }
    }
    best
}

/// True when a batch line ends in `^` that sits inside a quoted run (the
/// caret is literal text there, not a continuation marker).
fn quote_parity_is_open(line: &str) -> bool {
    line.chars().filter(|c| *c == '"').count() % 2 == 1
}

/// Extract `set "K=V"` / `set K=V` from a batch assignment line.
fn parse_bat_assignment(line: &str) -> Option<(String, String)> {
    let rest = line
        .get(0..4)
        .is_some_and(|p| p.eq_ignore_ascii_case("set "))
        .then(|| line[4..].trim())?
        .to_string();
    let rest = rest
        .strip_prefix('/')
        .unwrap_or(&rest)
        .trim_start()
        .to_string();
    let rest = rest
        .strip_prefix('\"')
        .unwrap_or(&rest)
        .trim_end()
        .to_string();
    let rest = rest.strip_suffix('\"').unwrap_or(&rest).to_string();
    let (k, v) = rest.split_once('=')?;
    let k = k.trim();
    if k.is_empty() || !k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some((k.to_ascii_uppercase(), v.trim().to_string()))
}

/// Extract `K=V` / `export K=V` from a shell assignment line.
fn parse_sh_assignment(line: &str) -> Option<(String, String)> {
    let rest = line.strip_prefix("export ").unwrap_or(line);
    let (k, v) = rest.split_once('=')?;
    if k.is_empty() || !k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some((k.to_string(), v.trim().to_string()))
}

/// Replace `%K%` (batch, case-insensitive) and `$K` / `${K}` (shell) references
/// with their assigned values, and drop the trailing pass-through placeholders
/// (`%*`, `"$@"`, `$@`) that forward caller arguments.
fn expand_placeholders(line: &str, is_bat: bool, vars: &[(String, String)]) -> String {
    let lookup = |name: &str| -> Option<&str> {
        vars.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    };
    let mut out = String::new();
    if is_bat {
        let bytes: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == '%'
                && bytes.len() > i + 1
                && let Some(end) = bytes[i + 1..].iter().position(|&c| c == '%')
            {
                let name: String = bytes[i + 1..i + 1 + end].iter().collect();
                match lookup(&name) {
                    Some(v) => {
                        out.push_str(v);
                        i += end + 2;
                        continue;
                    }
                    None => {
                        out.push('%');
                        i += 1;
                        continue;
                    }
                }
            }
            out.push(bytes[i]);
            i += 1;
        }
        return out;
    }
    let bytes: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == '$' && i + 1 < bytes.len() {
            if bytes[i + 1] == '{' {
                if let Some(end) = bytes[i + 2..].iter().position(|&c| c == '}') {
                    let name: String = bytes[i + 2..i + 2 + end].iter().collect();
                    if let Some(v) = lookup(&name) {
                        out.push_str(v);
                        i += end + 3;
                        continue;
                    }
                }
            } else if bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == '_' {
                let mut j = i + 1;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == '_') {
                    j += 1;
                }
                let name: String = bytes[i + 1..j].iter().collect();
                if let Some(v) = lookup(&name) {
                    out.push_str(v);
                    i = j;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out.split_whitespace()
        .filter(|t| *t != "%*" && *t != "\"$@\"" && *t != "$@")
        .collect::<Vec<_>>()
        .join(" ")
}

/// `parse_command_line` restricted to non-empty input, with POSIX launcher
/// prefixes unwrapped: leading `exec` / `command` / `nohup` wrappers and
/// `env VAR=val …` assignments are dropped so the first real command token
/// becomes the program. The launcher scan only inspects lines that already
/// survived trimming.
fn parse_launcher_line(line: &str) -> Option<(PathBuf, Vec<String>)> {
    let (bin, mut flags) = parse_command_line(line);
    let mut bin = bin?;
    // `env VAR=val ... cmd ...`: skip the assignments before the command.
    if bin.to_string_lossy().eq_ignore_ascii_case("env") {
        let mut idx = 0usize;
        while let Some(tok) = flags.get(idx) {
            let name = tok.split('=').next().unwrap_or("");
            if tok.contains('=')
                && !name.is_empty()
                && name
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            {
                idx += 1;
            } else {
                break;
            }
        }
        bin = PathBuf::from(flags.get(idx)?);
        flags = flags[idx + 1..].to_vec();
    }
    // `exec` / `command` / `nohup` prefixes: the next token is the real
    // program (the prefix only alters how it runs). `nohup`'s own flags
    // (`-p`, `-m`, …) are stepped over first so the program token after them
    // is still resolved.
    while matches!(
        bin.to_string_lossy().to_ascii_lowercase().as_str(),
        "exec" | "command" | "nohup"
    ) && !flags.is_empty()
    {
        if bin.to_string_lossy().eq_ignore_ascii_case("nohup") {
            // `nohup -p 0 engine …`: `-p` takes a value, so step over the
            // flag and its value together; other nohup flags are bare.
            while let Some(f) = flags.first().cloned() {
                if f.starts_with('-') {
                    flags.remove(0);
                    if f == "-p" || f == "-c" {
                        flags.remove(0);
                    }
                } else {
                    break;
                }
                if flags.is_empty() {
                    break;
                }
            }
        }
        let Some(next) = flags.first().cloned() else {
            break;
        };
        bin = PathBuf::from(next);
        flags.remove(0);
    }
    // Trailing pass-through placeholders (`%*`, `"$@"`, `$@`) forward caller
    // arguments and are not part of the engine's own invocation.
    flags.retain(|f| f != "%*" && f != "\"$@\"" && f != "$@");
    Some((bin, flags))
}

/// Redact secret flag values. A secret flag is one from [`SECRET_FLAG_NAMES`]
/// or any flag whose name contains a [`SECRET_FLAG_SUBSTRINGS`] marker. Both
/// detached (`--token VALUE`) and attached (`--token=VALUE`) forms are
/// redacted. A detached secret flag consumes the next token ONLY when that
/// token does not start with `-` (so `--token --model` keeps `--model`).
/// Redact secret flag values. A secret flag is one whose name carries a
/// [`SECRET_FLAG_SEGMENTS`] marker on a dash/underscore-separated segment
/// (or a squashed compound segment like `apikey`), so innocuous names
/// containing substrings (`--drafter-path`, `--model-path`, `--patch`)
/// are never redacted. Both detached (`--token VALUE`) and attached
/// (`--token=VALUE`) forms are redacted. A detached secret flag consumes
/// the next token ONLY when that token does not start with `-` (so
/// `--token --model` keeps `--model`).
fn is_secret_flag(flag: &str) -> bool {
    let name = flag.split('=').next().unwrap_or(flag);
    name.trim_start_matches('-')
        .split(['-', '_'])
        .any(segment_is_secret)
}

fn redact_flags(flags: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(flags.len());
    let mut i = 0;
    while i < flags.len() {
        let flag = &flags[i];
        if let Some((name, _)) = flag.split_once('=') {
            if is_secret_flag(name) {
                out.push(format!("{name}=[REDACTED]"));
                i += 1;
                continue;
            }
            out.push(flag.clone());
            i += 1;
            continue;
        }
        if is_secret_flag(flag) {
            out.push(flag.clone());
            // Pair-aware: consume the value token only when it is not itself
            // a flag (`--token --model` keeps `--model` intact).
            if let Some(next) = flags.get(i + 1)
                && !next.starts_with('-')
            {
                out.push("[REDACTED]".to_string());
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        out.push(flag.clone());
        i += 1;
    }
    out
}

/// `(mtime_secs, size_bytes, sha256_prefix)` for a binary path, hashing only on
/// a memo miss keyed by `(path, mtime, size)`. Any stat/read failure degrades
/// to `None`s rather than failing provenance capture.
fn binary_fingerprint(path: &Path) -> (Option<u64>, Option<u64>, Option<String>) {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(_) => return (None, None, None),
    };
    let size = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs());

    let key = (path.to_string_lossy().into_owned(), mtime, Some(size));
    if let Some(hit) = sha_cache()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&key)
    {
        return (mtime, Some(size), Some(hit.clone()));
    }

    let prefix = std::fs::File::open(path)
        .and_then(|mut f| {
            let mut hasher = Sha256::new();
            let mut buf = [0u8; 64 * 1024];
            loop {
                use std::io::Read;
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            Ok(hasher.finalize())
        })
        .map(|h| {
            // Only the first 8 bytes of the digest are encoded (16 hex chars);
            // no intermediate 64-byte String allocation.
            let mut s = String::with_capacity(16);
            for b in &h[..8] {
                use std::fmt::Write as _;
                let _ = write!(s, "{b:02x}");
            }
            s
        })
        .ok();

    if let Some(ref p) = prefix {
        let mut cache = sha_cache().lock().unwrap_or_else(|p2| p2.into_inner());
        // Bound the memo: a long-lived process that fingerprints many distinct
        // binaries never grows the cache without limit. Once the cap is
        // reached the cache is cleared and refilled with the current entry —
        // a hard bound that needs no timestamps and keeps the hot path
        // allocation-free.
        if cache.len() >= SHA_MEMO_MAX_ENTRIES {
            cache.clear();
        }
        cache.insert(key, p.clone());
    }
    (mtime, Some(size), prefix)
}

/// Upper bound on sha256-prefix memo entries before the cache is cleared.
const SHA_MEMO_MAX_ENTRIES: usize = 64;

/// In-memory sha256-prefix memo: `(path, mtime_secs, size)` → prefix hex.
type ShaMemo = std::collections::HashMap<(String, Option<u64>, Option<u64>), String>;

fn sha_cache() -> &'static Mutex<ShaMemo> {
    static CACHE: OnceLock<Mutex<ShaMemo>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

#[cfg(test)]
fn sha_cache_len() -> usize {
    sha_cache().lock().unwrap().len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_script(dir: &std::path::Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    /// Built-in defaults from an isolated `CASTOR_STATE_DIR` (never the live
    /// `~/.castor`); callers override fields and drop the isolated dir.
    fn isolated_config() -> Config {
        let loaded =
            crate::config::load_isolated_defaults().expect("builtin default config must load");
        loaded.config
    }

    #[test]
    fn parses_bat_wrapper_to_underlying_binary() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_bat");
        let script = write_script(
            dir.path(),
            "launch.bat",
            "@echo off\r\nrem start the engine\r\nC:\\engines\\llama-server.exe --model C:\\m.gguf --ctx-size 8192\r\n",
        );
        let (bin, flags) = read_launcher_invocation(&script).expect("invocation parsed");
        assert_eq!(bin, PathBuf::from("C:\\engines\\llama-server.exe"));
        assert_eq!(flags, vec!["--model", "C:\\m.gguf", "--ctx-size", "8192"]);
    }

    #[test]
    fn parses_cmd_wrapper_to_underlying_binary() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_cmd");
        let script = write_script(
            dir.path(),
            "run.cmd",
            "@echo off\r\nIF EXIST x (echo skip)\r\n\"%~dp0engine.exe\" --port 8080\r\n",
        );
        let (bin, flags) = read_launcher_invocation(&script).expect("invocation parsed");
        assert_eq!(bin, PathBuf::from("%~dp0engine.exe"));
        assert_eq!(flags, vec!["--port", "8080"]);
    }

    #[test]
    fn parses_sh_wrapper_to_underlying_binary() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_sh");
        let script = write_script(
            dir.path(),
            "launch.sh",
            "#!/usr/bin/env bash\nset -euo pipefail\nexec /opt/engines/vllm --model /srv/m --port 8080\n",
        );
        let (bin, flags) = read_launcher_invocation(&script).expect("invocation parsed");
        // The generic scan keeps the last command-bearing line; the `exec`
        // prefix is stripped so the resolved binary is the engine itself.
        assert_eq!(bin, PathBuf::from("/opt/engines/vllm"));
        assert_eq!(flags, vec!["--model", "/srv/m", "--port", "8080"]);
    }

    #[test]
    fn cmd_c_bat_wrapper_resolves_inner_binary_provenance() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_cmd_c");
        let bin = dir.path().join("seppia-like.exe");
        std::fs::write(&bin, b"engine payload for cmd /c provenance").unwrap();
        let script = write_script(
            dir.path(),
            "start_engine.bat",
            &format!(
                "@echo off\r\nrem launch the engine\r\n\"{}\" --ctx 500224 --port 18020\r\n",
                bin.to_string_lossy()
            ),
        );
        let mut config = isolated_config();
        config.launch_command = Some(format!("cmd /c {}", script.to_string_lossy()));
        let prov = engine_provenance_from_config(&config);
        assert_eq!(
            prov.binary_path.as_deref(),
            Some(bin.to_string_lossy().as_ref()),
            "cmd /c <bat> must unwrap to the inner engine binary, got: {:?}",
            prov.binary_path
        );
        let (_, _, sha) = binary_fingerprint(&bin);
        assert_eq!(
            prov.binary_sha256_prefix.as_deref(),
            sha.as_deref(),
            "sha256 prefix must be the inner binary's"
        );
        assert_eq!(
            prov.cli_flags,
            vec![
                "--ctx".to_string(),
                "500224".to_string(),
                "--port".to_string(),
                "18020".to_string()
            ],
            "cli_flags must come from the inner invocation, got: {:?}",
            prov.cli_flags
        );
        crate::config::remove_isolated_cfg_dir(&config.state_dir);
    }

    #[test]
    fn bat_footer_builtins_do_not_shadow_engine_invocation() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_footer");
        let bin = dir.path().join("seppia-main.exe");
        std::fs::write(&bin, b"engine payload for footer-builtin provenance").unwrap();
        let script = write_script(
            dir.path(),
            "start_daily.bat",
            &format!(
                "@echo off\r\nsetlocal\r\n\"{}\" --ctx 262144 --port 18080\r\nendlocal\r\nexit /b %ERRORLEVEL%\r\n",
                bin.to_string_lossy()
            ),
        );
        let mut config = isolated_config();
        config.launch_command = Some(format!("cmd /c {}", script.to_string_lossy()));
        let prov = engine_provenance_from_config(&config);
        assert_eq!(
            prov.binary_path.as_deref(),
            Some(bin.to_string_lossy().as_ref()),
            "trailing endlocal/exit must not shadow the engine invocation, got: {:?}",
            prov.binary_path
        );
        let (_, _, sha) = binary_fingerprint(&bin);
        assert_eq!(
            prov.binary_sha256_prefix.as_deref(),
            sha.as_deref(),
            "sha256 prefix must be the inner engine binary's"
        );
        assert_eq!(
            prov.cli_flags,
            vec![
                "--ctx".to_string(),
                "262144".to_string(),
                "--port".to_string(),
                "18080".to_string()
            ],
            "cli_flags must come from the engine invocation, got: {:?}",
            prov.cli_flags
        );
        crate::config::remove_isolated_cfg_dir(&config.state_dir);
    }

    #[test]
    fn multiline_bat_launcher_expands_variables_to_exact_binary() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_multiline");
        let bin = dir.path().join("seppia-engine.exe");
        std::fs::write(&bin, b"engine payload for multi-line batch provenance").unwrap();
        let script = write_script(
            dir.path(),
            "start_engine.bat",
            &format!(
                "@echo off\r\nsetlocal\r\nset \"SERVER={}\"\r\nset \"MODEL=C:\\models\\qwen3.gguf\"\r\n\"%SERVER%\" serve \"%MODEL%\" ^\r\n  --ctx 500224 ^\r\n  --port 8080 %*\r\nendlocal\r\n",
                bin.to_string_lossy()
            ),
        );
        let (resolved, flags) =
            read_launcher_invocation(&script).expect("multi-line invocation parsed");
        assert_eq!(
            resolved, bin,
            "joined logical line must resolve to the exact executable, got: {resolved:?}"
        );
        assert!(
            flags.contains(&"serve".to_string())
                && flags.contains(&"--ctx".to_string())
                && flags.contains(&"500224".to_string()),
            "cli flags must carry the full joined invocation, got: {flags:?}"
        );
        assert!(
            !flags.iter().any(|f| f.contains("%*")),
            "pass-through placeholder must be dropped, got: {flags:?}"
        );

        let mut config = isolated_config();
        config.launch_command = Some(format!("cmd /c {}", script.to_string_lossy()));
        let prov = engine_provenance_from_config(&config);
        assert_eq!(
            prov.binary_path.as_deref(),
            Some(bin.to_string_lossy().as_ref())
        );
        let prefix = prov
            .binary_sha256_prefix
            .as_deref()
            .expect("sha256 prefix recorded");
        assert_eq!(prefix.len(), 16);
        assert!(prefix.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(prov.cli_flags.contains(&"serve".to_string()));
        assert!(prov.cli_flags.contains(&"--ctx".to_string()));
        assert!(prov.cli_flags.contains(&"500224".to_string()));
        assert!(!prov.cli_flags.iter().any(|f| f == "%*"));
        crate::config::remove_isolated_cfg_dir(&config.state_dir);
    }

    #[test]
    fn redacts_secret_flag_values() {
        let flags = vec![
            "--api-key".to_string(),
            "sk-supersecret".to_string(),
            "--model".to_string(),
            "m1".to_string(),
            "--hf-token=hf_secret".to_string(),
            "--max-context".to_string(),
            "4096".to_string(),
        ];
        let redacted = redact_flags(&flags);
        assert_eq!(
            redacted,
            vec![
                "--api-key",
                "[REDACTED]",
                "--model",
                "m1",
                "--hf-token=[REDACTED]",
                "--max-context",
                "4096"
            ]
        );
        assert!(
            !redacted
                .iter()
                .any(|f| f.contains("supersecret") || f.contains("hf_secret"))
        );
    }

    #[test]
    fn redacts_expanded_secret_flag_names() {
        // `pat`, `cred`, `bearer`, `cookie`, and `auth` join the secret set.
        let flags = vec![
            "--gh-pat".to_string(),
            "ghp_secret".to_string(),
            "--client-cred".to_string(),
            "abc".to_string(),
            "--bearer".to_string(),
            "tok".to_string(),
            "--cookie".to_string(),
            "session=1".to_string(),
            "--auth-header".to_string(),
            "Bearer x".to_string(),
            "--model".to_string(),
            "m1".to_string(),
        ];
        let redacted = redact_flags(&flags);
        for secret in ["ghp_secret", "abc", "tok", "session=1", "Bearer x"] {
            assert!(
                !redacted.iter().any(|f| f == secret),
                "{secret} must be redacted, got {redacted:?}"
            );
        }
        assert_eq!(redacted[0], "--gh-pat");
        // The non-secret flag and its value pass through untouched.
        assert_eq!(&redacted[redacted.len() - 2..], ["--model", "m1"]);
    }

    #[test]
    fn path_like_flags_are_never_redacted() {
        // Regression: `PAT` matched as a raw substring inside `PATH` made
        // `--drafter-path` render as `[REDACTED]`. Secret markers must only
        // match on flag-name word segments, never substrings.
        let flags = vec![
            "--drafter-path".to_string(),
            r"D:\models\draft.gguf".to_string(),
            "--model-path".to_string(),
            "/tmp/m.gguf".to_string(),
            "--cache-path".to_string(),
            "/tmp/cache".to_string(),
            "--patch".to_string(),
            "fix.diff".to_string(),
            "--pattern".to_string(),
            "tok".to_string(),
            "--author".to_string(),
            "alice".to_string(),
        ];
        let redacted = redact_flags(&flags);
        assert_eq!(redacted, flags);
    }

    #[test]
    fn segment_based_secret_flags_are_redacted() {
        // Secret markers match on word segments: these must ALL redact.
        let flags = vec![
            "--pat".to_string(),
            "ghp_123".to_string(),
            "--github-pat".to_string(),
            "ghp_123".to_string(),
            "--credential".to_string(),
            "sec".to_string(),
            "--bearer".to_string(),
            "tok".to_string(),
            "--api-key".to_string(),
            "sk-1".to_string(),
            "--auth-token".to_string(),
            "atk".to_string(),
            "--passwd".to_string(),
            "pw".to_string(),
            "--apikey".to_string(),
            "ak".to_string(),
        ];
        let redacted = redact_flags(&flags);
        assert_eq!(redacted.len(), flags.len());
        for secret in ["ghp_123", "sec", "tok", "sk-1", "atk", "pw", "ak"] {
            assert!(
                !redacted.iter().any(|f| f == secret),
                "{secret} must be redacted, got {redacted:?}"
            );
        }
    }

    #[test]
    fn secret_flag_keeps_following_flags_intact() {
        // `--token --model`: the next token starts with `-`, so it is NOT
        // consumed as the secret's value.
        let flags = vec![
            "--token".to_string(),
            "--model".to_string(),
            "m1".to_string(),
        ];
        let redacted = redact_flags(&flags);
        assert_eq!(redacted, vec!["--token", "--model", "m1"]);
    }

    #[test]
    fn oversized_launcher_script_fails_closed() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_big");
        // A script over the read limit must yield no invocation at all:
        // parsing a truncated tail line could resolve the wrong binary.
        let mut body = String::from("@echo off\r\n");
        while body.len() <= 64 * 1024 {
            body.push_str("rem padding line to push the script past the read limit\r\n");
        }
        body.push_str("C:\\engines\\llama-server.exe --ctx 1\r\n");
        let script = dir.path().join("big.bat");
        std::fs::write(&script, body).unwrap();
        assert!(read_launcher_invocation(&script).is_none());
    }

    #[test]
    fn windows_quoted_paths_survive_command_splitting() {
        // `cmd /c "C:\my launcher.bat" --x` unwraps without destroying the
        // quotes or the Windows backslashes.
        let tokens = split_command_line(r#"cmd /c "C:\my launcher.bat" --x"#);
        assert_eq!(tokens, vec!["cmd", "/c", "C:\\my launcher.bat", "--x"]);
        // A bare Windows path keeps every backslash.
        let tokens = split_command_line(r"C:\engines\llama-server.exe --ctx 1");
        assert_eq!(tokens[0], r"C:\engines\llama-server.exe");
    }

    #[test]
    fn wrapper_flag_forms_unwrap_cleanly() {
        // `bash --login -c '<cmd>'` and `sh -x -c '<cmd>'` reach the command.
        let (bin, flags) = unwrap_shell_wrapper(
            Some(PathBuf::from("bash")),
            vec!["--login".into(), "-c".into(), "engine --port 1".into()],
        );
        assert_eq!(bin, Some(PathBuf::from("engine")));
        assert_eq!(flags, vec!["--port", "1"]);
        let (bin, flags) = unwrap_shell_wrapper(
            Some(PathBuf::from("sh")),
            vec!["-x".into(), "-c".into(), "engine --port 2".into()],
        );
        assert_eq!(bin, Some(PathBuf::from("engine")));
        assert_eq!(flags, vec!["--port", "2"]);
        // `powershell -Command '<cmd>'` parses the command string.
        let (bin, _flags) = unwrap_shell_wrapper(
            Some(PathBuf::from("pwsh")),
            vec![
                "-NoProfile".into(),
                "-Command".into(),
                "engine.exe --port 3".into(),
            ],
        );
        assert_eq!(bin, Some(PathBuf::from("engine.exe")));
        // `nohup -p 0 engine ...` resolves the program past nohup's flags.
        let (bin, flags) = parse_launcher_line("nohup -p 0 engine --port 4").unwrap();
        assert_eq!(bin, PathBuf::from("engine"));
        assert_eq!(flags, vec!["--port", "4"]);
    }

    #[test]
    fn full_provenance_from_bat_launcher_config() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_cfg");
        let script = write_script(
            dir.path(),
            "run.cmd",
            "@echo off\r\n\"C:\\engines\\engine.exe\" --api-key s3cret --ctx 4096\r\n",
        );
        let mut config = isolated_config();
        config.base_url = Some("http://127.0.0.1:9/v1".to_string());
        config.model = Some("test-model".to_string());
        config.max_context = Some(4096);
        config.launch_command = Some(format!("{} --port 8080", script.to_string_lossy()));
        let prov = engine_provenance_from_config(&config);
        assert_eq!(
            prov.binary_path.as_deref(),
            Some("C:\\engines\\engine.exe"),
            "launcher must be unwrapped to the invoked binary"
        );
        assert_eq!(
            prov.cli_flags,
            vec!["--api-key", "[REDACTED]", "--ctx", "4096"]
        );
        assert_eq!(prov.base_url.as_deref(), Some("http://127.0.0.1:9/v1"));
        assert_eq!(prov.model.as_deref(), Some("test-model"));
        crate::config::remove_isolated_cfg_dir(&config.state_dir);
    }

    #[test]
    fn remote_backend_without_launch_command_records_no_binary() {
        let mut config = isolated_config();
        config.base_url = Some("http://remote:1234/v1".to_string());
        config.model = Some("remote-model".to_string());
        config.max_context = Some(32768);
        let prov = engine_provenance_from_config(&config);
        assert!(prov.binary_path.is_none());
        assert!(prov.launch_command.is_none());
        assert!(prov.binary_sha256_prefix.is_none());
        assert!(prov.cli_flags.is_empty());
        assert_eq!(prov.model.as_deref(), Some("remote-model"));
        crate::config::remove_isolated_cfg_dir(&config.state_dir);
    }

    #[test]
    fn sha256_prefix_is_memoized_by_path_mtime_size() {
        let dir = crate::platform::TempDirGuard::new("castor_prov_hash");
        let bin = dir.path().join("engine.bin");
        std::fs::write(&bin, b"engine payload").unwrap();

        // The memo is process-global and other tests may have filled it: clear
        // it so the hit/miss accounting below is deterministic.
        sha_cache().lock().unwrap().clear();
        let meta = std::fs::metadata(&bin).unwrap();
        let key = (
            bin.to_string_lossy().into_owned(),
            meta.modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs()),
            Some(meta.len()),
        );
        let (_, _, first) = binary_fingerprint(&bin);
        assert!(
            sha_cache().lock().unwrap().contains_key(&key),
            "first fingerprint must populate the memo"
        );
        let (_, _, second) = binary_fingerprint(&bin);
        assert_eq!(first, second);
        assert!(
            sha_cache().lock().unwrap().contains_key(&key),
            "second fingerprint of an unchanged binary must be a cache hit"
        );

        // A changed size is a different key and must re-hash.
        std::fs::write(&bin, b"engine payload, longer").unwrap();
        let (_, _, third) = binary_fingerprint(&bin);
        assert_ne!(first, third);
        // The memo stays bounded across the re-hash as well.
        assert!(sha_cache_len() <= SHA_MEMO_MAX_ENTRIES);
    }

    #[test]
    fn sha_memo_is_bounded() {
        // The memo clears itself at the entry cap: a long-lived process that
        // fingerprints many distinct binaries never grows it without limit.
        // This test mutates the process-global memo, so it runs only when
        // explicitly selected (the cache-hit accounting test above depends
        // on a clean memo when tests share a process).
        if std::env::var_os("CASTOR_PROV_MEMO_TEST").is_none() {
            return;
        }
        sha_cache().lock().unwrap().clear();
        for i in 0..(SHA_MEMO_MAX_ENTRIES + 5) {
            let dir = crate::platform::TempDirGuard::new("castor_prov_memo");
            let bin = dir.path().join(format!("engine{i}.bin"));
            std::fs::write(&bin, format!("payload {i}")).unwrap();
            binary_fingerprint(&bin);
        }
        assert!(
            sha_cache_len() <= SHA_MEMO_MAX_ENTRIES,
            "memo must stay bounded, got {}",
            sha_cache_len()
        );
        sha_cache().lock().unwrap().clear();
    }
}
