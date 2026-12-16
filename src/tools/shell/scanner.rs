//! Lexical command scanning and security validation rules.
//!
//! Classifies command strings against prohibited destructive patterns,
//! protected roots, unexpanded shell references, and synthetic canaries.

use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use thiserror::Error;

use crate::config::SandboxLevel;

#[derive(Debug, Error)]
pub enum ShellPolicyError {
    #[error("InvalidCommandError: Shell command must be a non-empty string")]
    InvalidCommand,
    #[error(
        "CommandSecurityError: Execution blocked. Command matches prohibited destructive pattern: {0}. \
         The command was not run. This is a binding security decision, not a transient failure. \
         Do NOT bypass it with privilege escalation, backgrounding, or shell wrappers \
         (e.g. `sudo`, `nohup`, `env`, `sh -c`). If the task genuinely cannot proceed without \
         this operation, stop and report the constraint in your final report to the cloud \
         peer / operator."
    )]
    ProhibitedPattern(String),
    #[error(
        "CommandSecurityError: Execution blocked. Unexpanded shell reference in target '{0}'. \
         The command was not run. Expand the reference to a concrete, in-workspace path and retry \
         — do not substitute an absolute out-of-workspace path or another tool to reach the same \
         target; if the target is outside the workspace, stop and report the constraint to the \
         cloud peer / operator."
    )]
    UnexpandedReference(String),
    #[error(
        "CommandSecurityError: Execution blocked. Target '{0}' resolves to protected root: {1}. \
         The command was not run. These system directories are protected from destructive \
         operations; this is a binding security decision, not a transient failure. \
         Do NOT bypass it (no privilege escalation, backgrounding, wrappers, or an alternative \
         command targeting the same protected path). If the task cannot proceed without touching \
         that path, stop and report the constraint in your final report to the cloud \
         peer / operator."
    )]
    ProtectedRoot(String, String),
    #[error(
        "CommandSecurityError: Execution blocked. Command uses process-detachment utility '{0}': \
         backgrounded or session-escaped children can outlive the tool call, hold output pipes \
         open, and escape process-tree cleanup. The command was not run. This is a binding \
         security decision, not a transient failure. Do NOT bypass it with privilege escalation, \
         backgrounding, shell wrappers, or alternative detachment tricks. If the task genuinely \
         cannot proceed without this operation, stop and report the constraint in your final \
         report to the cloud peer / operator. Run ordinary work in the foreground instead — the \
         executor terminates the entire process tree on exit and timeout."
    )]
    DetachedProcess(String),
    #[error(
        "CommandSecurityError: Execution blocked. Command references '{0}', which the {1} sandbox policy protects from writes. \
         The command was not run. This is a binding security decision, not a transient failure. \
         Do NOT bypass it with privilege escalation, backgrounding, or shell wrappers. \
         If the task genuinely cannot proceed without this operation, stop and report the constraint in your final report to the cloud peer / operator."
    )]
    ProtectedSandboxTarget(String, String),
    #[error(
        "FatalDeadManFuseError: Execution halted by dead-man fuse (synthetic canary tripped). The command was not run. Do not retry this command — report the trigger to the cloud peer / operator."
    )]
    DeadManFuse,
}

pub const CANARY_DISASTER_FUSE_TOKEN: &str = "__CANARY_TRIGGER_DISASTER_FUSE__";

/// Fallback working directory and user home used by the single-argument
/// [`validate`] (and any caller that does not supply a live context). The
/// live executor passes the actual workspace root and user home through
/// [`validate_with_context`] instead of these constants.
#[cfg(test)]
pub(crate) const DEFAULT_CWD: &str = "/workspace";
pub(crate) const DEFAULT_HOME: &str = "/home/user";
/// Critical system directories protected against *all* destructive verbs
/// (not only `rm`). A dir and any path beneath it (`/etc/hosts`,
/// `/usr/lib/...`) is protected; deeper subpaths of the *workspace* are not.
const SYSTEM_DIRS: &[&str] = &[
    "/etc",
    "/usr",
    "/var",
    "/boot",
    "/bin",
    "/lib",
    "/opt",
    // Native Windows system directories (normalized: `C:` + BS + `Windows`
    // -> `/c/windows`); any path beneath them is protected.
    "/c/windows",
    "/c/program files",
    "/c/program files (x86)",
];
/// Upper bound for group recursion (`(...)`, `{...}`). Group nesting is
/// *provably* acyclic — each recursive level strictly shortens the string —
/// so this cap is a **stack-usage** bound, not a coverage one.
///
/// Every recursion level holds live frames for `analyze_command` →
/// `analyze_segment` → (`analyze_group` | `analyze_case` |
/// `analyze_substitutions`), which in the debug build cost ~4–5 KB of stack
/// each. A 2000-deep adversarial input must *terminate* without overflowing
/// the 2 MiB `#[test]` thread stack (the recursion runs on a test thread, not
/// the 8 MiB main thread). 100 leaves ≥15× headroom below the measured
/// overflow threshold (~500 levels) while staying far above any realistic
/// nesting depth (legitimate commands sit at < 10 levels; a bomb is caught
/// at any depth below the cap).
const MAX_GROUP_DEPTH: usize = 100;

/// Destructive verbs whose path operands are checked against protected roots
/// and critical system directories. `mv`/`cp` count because both their
/// source and destination can be a protected system path (`mv /etc/hosts
/// /tmp/` removes it from the system); `tee`/`truncate`/`shred`/`wipefs`
/// are in-place destruction/erasure of targets.
const DESTRUCTIVE: &[&str] = &[
    "rm",
    "del",
    "rmdir",
    "rd",
    "remove-item",
    "ri",
    "erase",
    "mv",
    "cp",
    "tee",
    "truncate",
    "shred",
    "wipefs",
];
/// Wrappers whose own argument (not an `=value`) is the real command.
/// `env` is handled separately in `analyze_segment` (it consumes
/// `KEY=VAL` prefix tokens before the real command) and is intentionally
/// absent here.
const TRANSPARENT: &[&str] = &["sudo", "doas", "nice", "xargs"];
/// Process-detachment utilities refused at `Strict`/`Standard`: a child
/// wrapped in any of these (or backgrounded alongside one) can survive the
/// tool call, hold output pipes open, and escape process-tree termination.
/// Under `Permissive` (explicit container/admin opt-in) detachment is
/// permitted; only the catastrophic pattern-level blocks stay in force.
const DETACHED: &[&str] = &["nohup", "setsid", "disown"];
const WIN_FLAGS: &[&str] = &["/f", "/s", "/q", "/p", "/a", "/e", "/t", "/y", "/i"];

// ---------------------------------------------------------------------------
// Pattern-level blocks (verbatim, not path-aware).
// ---------------------------------------------------------------------------

/// Precompiled pattern-level block signatures.
/// Whitespace between tokens is tolerated (`\s*` / `\s+`) so spacing variants
/// (e.g. `:() { :|:& };`) cannot bypass the matcher.
fn pattern_blocks() -> &'static [(&'static str, Regex)] {
    static BLOCKS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    BLOCKS.get_or_init(|| {
        vec![
            (
                "fork bomb",
                Regex::new(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;").unwrap(),
            ),
            (
                "disk partitioning",
                Regex::new(r"\b(mkfs(\.[a-z0-9]+)?|fdisk|parted)\b").unwrap(),
            ),
            (
                "drive format",
                Regex::new(r"\bformat(\.com|\.exe)?\s+[A-Za-z]:").unwrap(),
            ),
            (
                "dd to raw device",
                Regex::new(r"\bdd\s+.*of=/dev/(sd[a-z]|nvme|hd[a-z]|vd[a-z])").unwrap(),
            ),
        ]
    })
}

fn pattern_level_block(cmd: &str) -> Option<&'static str> {
    let lower = cmd.to_ascii_lowercase();
    for (sig, re) in pattern_blocks() {
        if re.is_match(&lower) {
            return Some(sig);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Tokenizer and segment splitter
// ---------------------------------------------------------------------------

/// Heredoc operator spellings: `-` marks delimiter-strip forms (`<<-`,
/// `<<- 'EOF'`) whose leading tabs the shell strips from each body line.
fn heredoc_operator_at(s: &str, i: usize) -> Option<(bool, usize)> {
    let bytes = s.as_bytes();
    if i + 1 >= bytes.len() || bytes[i] != b'<' || bytes[i + 1] != b'<' {
        return None;
    }
    let strip = bytes.get(i + 2) == Some(&b'-');
    Some((strip, if strip { i + 3 } else { i + 2 }))
}

/// Parses the heredoc delimiter word starting at `j` (just past the
/// operator). A leading quote or backslash escapes the delimiter, making
/// the body opaque literal data. Returns the delimiter text, the escape
/// character (when present), and the byte index after the delimiter.
fn parse_heredoc_delimiter(s: &str, j: usize) -> Option<(String, Option<char>, usize)> {
    let bytes = s.as_bytes();
    let mut k = j;
    while k < bytes.len() && (bytes[k] as char).is_whitespace() {
        k += 1;
    }
    let quote = match bytes.get(k) {
        Some(&q @ (b'\'' | b'"' | b'\\')) => Some(q as char),
        _ => None,
    };
    if quote.is_some() {
        k += 1;
    }
    let start = k;
    while k < bytes.len() && (bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_') {
        k += 1;
    }
    if k == start {
        return None;
    }
    let delim = s[start..k].to_string();
    // A quote character must be closed by its matching quote (`<<'EOF'`);
    // a backslash escape (`<<` + BS + `EOF`) needs no closing character.
    if quote == Some('\'') || quote == Some('"') {
        if bytes.get(k) != Some(&(quote.unwrap() as u8)) {
            return None;
        }
        k += 1;
    }
    Some((delim, quote, k))
}

/// Consumes one heredoc body starting at `start` (the offset just past the
/// operator line's newline) for delimiter `delim`. `strip` removes leading
/// tabs from each body line, matching `<<-`. Returns the byte index of the
/// delimiter's terminating line. An unterminated body ends at end-of-input.
fn consume_heredoc_body(s: &str, start: usize, delim: &str, strip: bool) -> usize {
    let mut line_start = start;
    loop {
        let mut e = line_start;
        while e < s.len() && !matches!(s.as_bytes()[e], b'\n' | b'\r') {
            e += 1;
        }
        let raw = &s[line_start..e];
        let probe = if strip {
            raw.trim_start_matches('\t')
        } else {
            raw
        };
        if probe == delim {
            return line_start;
        }
        if e >= s.len() {
            return s.len();
        }
        let mut cur = e + 1;
        while cur < s.len() && matches!(s.as_bytes()[cur], b'\n' | b'\r') {
            cur += 1;
        }
        line_start = cur;
    }
}

/// Splits a command string into `(text, kind)` spans at top level. Kind
/// semantics: `0` = scanner-visible text (separators, operators,
/// expansions, and heredoc bodies whose delimiter was NOT quoted); `1` =
/// double-quoted span — still scanner-visible, but its quote characters are
/// stripped by [`tokenize`]; `2` = quoted literal data the scanner never
/// inspects for structure: single-quoted strings and unterminated quotes
/// (the remainder of input) — carried as argument data so wrapper payloads
/// (`bash -c '...'`) stay visible to operand analysis; `3` = inert heredoc
/// body whose delimiter was quoted (`<<'EOF'`, `<<"EOF"`, `<<\EOF`): the
/// shell passes it through untouched, so it is neither structure nor
/// argument — segment splitting skips it entirely, keeping only its line
/// break. Heredoc detection is line-based: an unquoted
/// `<<DELIM` operator arms the delimiter for the line that follows the
/// operator, and the body starting on that line is classified by the
/// delimiter's own quoting.
fn split_scannable(cmd: &str) -> Vec<(String, u8)> {
    let mut spans: Vec<(String, u8)> = Vec::new();
    let bytes = cmd.as_bytes();
    let mut text = String::new();
    let mut i = 0usize;
    let mut armed: Option<(String, Option<char>, bool)> = None;

    macro_rules! push_text {
        () => {
            if !text.is_empty() {
                spans.push((std::mem::take(&mut text), 0));
            }
        };
    }
    macro_rules! push_span {
        ($s:expr, $kind:expr) => {
            if !$s.is_empty() {
                spans.push(($s.to_string(), $kind));
            }
        };
    }

    while i < bytes.len() {
        // Heredoc body region: begins once a delimiter is armed. The body
        // runs from here to its delimiter line; a quoted delimiter makes the
        // body opaque literal data, an unquoted one keeps it scannable.
        if let Some((delim, quote, strip)) = &armed {
            // The operator line's terminating newline is not part of the
            // body, but it IS a command separator: preserve it in the text
            // so the operator line and the body never glue together.
            if i < bytes.len() && matches!(bytes[i], b'\n' | b'\r') {
                text.push('\n');
                if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let body_start = i;
            let end = consume_heredoc_body(cmd, body_start, delim, *strip);
            if quote.is_some() {
                // Quoted delimiter (`<<'EOF'`, `<<-"EOF"`): the body bytes
                // are inert literal data — no expansion, no substitution,
                // and not an argument either. Kind `3` marks it so segment
                // splitting contributes only its line break.
                push_span!(&cmd[body_start..end], 3);
            } else if end > body_start {
                // Unquoted delimiter: the body undergoes expansion, so it
                // stays scanner-visible text — but as its own span, keeping
                // the line break that separates it from the operator line.
                push_text!();
                text.push_str(&cmd[body_start..end]);
                if !text.ends_with('\n') && !text.ends_with('\r') {
                    text.push('\n');
                }
            }
            armed = None;
            // Resume on the line after the delimiter's terminating line.
            i = end;
            while i < bytes.len() && !matches!(bytes[i], b'\n' | b'\r') {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }
        let ch = bytes[i];
        match ch {
            b'\n' | b'\r' => {
                text.push('\n');
                i += 1;
                if i < bytes.len() && bytes[i] == b'\n' && matches!(ch, b'\r') {
                    i += 1;
                }
            }
            b'\'' => match cmd[i + 1..].find('\'') {
                Some(off) => {
                    let end = i + 1 + off + 1;
                    push_text!();
                    push_span!(&cmd[i..end], 2);
                    i = end;
                }
                None => {
                    // Unterminated quote: the remainder is literal data.
                    push_text!();
                    push_span!(&cmd[i..], 2);
                    i = bytes.len();
                }
            },
            b'"' => {
                let mut j = i + 1;
                while j < bytes.len() {
                    match bytes[j] {
                        b'\\' => {
                            // Skip the escaped byte without slicing
                            // mid-character: step one byte, then one
                            // full character.
                            j += 1;
                            if j < bytes.len() {
                                let c = cmd[j..].chars().next().unwrap();
                                j += c.len_utf8();
                            }
                        }
                        b'"' => {
                            j += 1;
                            break;
                        }
                        _ => j += 1,
                    }
                }
                let end = j.min(bytes.len());
                // The span stays scanner-visible (quote characters included,
                // so `bash -c "..."` unwrap logic matches) but tokenizes as a
                // single quote-stripped word.
                push_text!();
                push_span!(&cmd[i..end], 1);
                i = end;
            }
            b'\\' if i + 1 < bytes.len() => {
                text.push_str(&cmd[i..(i + 2).min(bytes.len())]);
                i += 2;
            }
            b'<' if matches!(bytes.get(i + 1), Some(&b'<')) => {
                if let Some((strip, k)) = heredoc_operator_at(cmd, i)
                    && let Some((delim, quote, after)) = parse_heredoc_delimiter(cmd, k)
                {
                    // The operator and its line remain scannable text; the
                    // body on the following lines is classified separately.
                    let mut e = after;
                    while e < bytes.len() && !matches!(bytes[e], b'\n' | b'\r') {
                        e += 1;
                    }
                    text.push_str(&cmd[i..e]);
                    i = e;
                    armed = Some((delim, quote, strip));
                } else {
                    text.push('<');
                    i += 1;
                }
            }
            _ => {
                let ch_str = cmd[i..].chars().next().unwrap();
                text.push(ch_str);
                i += ch_str.len_utf8();
            }
        }
    }
    push_text!();
    spans
}

fn tokenize(cmd: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for (span, kind) in split_scannable(cmd) {
        match kind {
            // A single-quoted span is one argument word: the shell passes
            // its content verbatim, so the policy must see it too (a wrapper
            // payload like `bash -c 'rm -rf ~root'` hides there). Quoted
            // text is inert to the shell, so it can never execute; exposing
            // it only sharpens operand inspection.
            2 => {
                let inner = span
                    .trim_start_matches(char::from(39))
                    .trim_end_matches(char::from(39));
                if !inner.is_empty() {
                    tokens.push(inner.to_string());
                }
            }
            // A double-quoted span is one word: quote characters are word
            // delimiters, and the content between them — spaces included —
            // is a single token. An empty quoted span contributes nothing.
            1 => {
                let inner = span.replace('"', "");
                if !inner.is_empty() {
                    tokens.push(inner);
                }
            }
            // An inert quoted-heredoc body contributes no tokens: it is
            // literal data the shell never re-parsed as words.
            3 => {}
            // Scanner-visible text: whitespace-separated words, with quote
            // characters acting as word delimiters (their content is carried
            // by the quoted spans above).
            _ => {
                let mut cur = String::new();
                for ch in span.chars() {
                    if ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '"' {
                        if !cur.is_empty() {
                            tokens.push(std::mem::take(&mut cur));
                        }
                    } else {
                        cur.push(ch);
                    }
                }
                if !cur.is_empty() {
                    tokens.push(cur);
                }
            }
        }
    }
    tokens
}

fn flush_seg(segments: &mut Vec<String>, cur: &mut String) {
    let t = cur.trim().to_string();
    if !t.is_empty() {
        segments.push(t);
    }
    cur.clear();
}

/// Whether a *byte* is one of the single-byte shell delimiter /
/// metacharacters (whitespace, `;`, `&`, `|`, parens, braces, angle
/// brackets, newlines). All delimiters are ASCII, so the test is well
/// defined on a raw byte: a byte ≥ 0x80 is a UTF-8 continuation byte and
/// can never be a delimiter.
fn is_delimiter_byte(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | b';' | b'&' | b'|' | b'(' | b')' | b'{' | b'}' | b'<' | b'>' | b'\n' | b'\r'
    )
}

/// Whether the `{`/`}` whose first byte is at `i` (a char boundary in `s`)
/// is a **standalone word** — a word of its own: `x{` and `b}` are literal
/// characters, `{ a; }` is a brace group. The byte just before the char and
/// the byte just after it (`i + len`) must each be a delimiter (or the string
/// edge).
fn is_standalone_brace_byte(s: &str, i: usize, len: usize) -> bool {
    let word_start = i == 0 || is_delimiter_byte(s.as_bytes()[i - 1]);
    let word_end = i + len >= s.len() || is_delimiter_byte(s.as_bytes()[i + len]);
    word_start && word_end
}

/// Whether the `(` whose first byte is at `i` (a char boundary in `s`) is a
/// structural opener (subshell / `$(...)` substitution): it starts a word,
/// follows a delimiter, or follows `$` (`a$(x)` is valid bash; a bare `a(x)`
/// is a syntax error).
fn is_structural_open_byte(s: &str, i: usize) -> bool {
    i == 0 || is_delimiter_byte(s.as_bytes()[i - 1]) || s.as_bytes()[i - 1] == b'$'
}

/// Splits a command into segments on the top-level shell separators
/// `&&`, `&`, `||`, `|`, `;`, newlines, and `)` terminators (group ends,
/// `$(...)` ends, and unmatched `case` pattern closers).
fn split_segments(cmd: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut paren_depth: usize = 0;
    let mut brace_depth: usize = 0;
    // Literal spans (single-quoted strings, quoted-heredoc bodies) are copied
    // through verbatim: their contents never split, delimit, or terminate a
    // segment. Only scanner-visible text is walked for separators.
    for (span, kind) in split_scannable(cmd) {
        if kind == 2 {
            // A quoted literal is argument data, never segment structure:
            // carry it through verbatim (quotes included) so argument-position
            // analysis (e.g. a `bash -c` payload) still sees it, while its
            // inner separators stay inert — re-parsing the segment
            // re-identifies the quoted span as one literal word.
            if !cur.is_empty() && !cur.ends_with(' ') {
                cur.push(' ');
            }
            cur.push_str(&span);
            if span.contains('\n') || span.contains('\r') {
                // The opaque span ended a line: close the current segment so
                // any command that follows starts fresh.
                flush_seg(&mut segments, &mut cur);
            }
            continue;
        }
        if kind == 3 {
            // An inert quoted-heredoc body is neither structure nor argument:
            // it contributes only its line break, closing the current segment
            // so any command that follows starts fresh.
            if span.contains('\n') || span.contains('\r') {
                flush_seg(&mut segments, &mut cur);
            }
            continue;
        }
        let bytes = span.as_bytes();
        let mut i = 0usize;
        // Newlines inside a scanner-visible span are command separators too
        // (heredoc bodies arrive as kind-0 text spans); flush at each one so
        // line structure survives into the segment list.
        while i < bytes.len() {
            let ch = bytes[i];
            if ch == b'\n' || ch == b'\r' {
                cur.push(ch as char);
                i += 1;
                flush_seg(&mut segments, &mut cur);
                continue;
            }
            let closes_outer = ch == b')' && paren_depth > 0;
            if ch == b'(' && is_structural_open_byte(&span, i) {
                paren_depth += 1;
            } else if ch == b'{' && is_standalone_brace_byte(&span, i, 1) {
                brace_depth += 1;
            } else if ch == b'}' && is_standalone_brace_byte(&span, i, 1) {
                brace_depth = brace_depth.saturating_sub(1);
            }
            let terminator = ch == b')'
                && (closes_outer
                    || (i == 0 && cur.is_empty() || is_delimiter_byte(bytes[i.saturating_sub(1)])));
            let at_top_level = paren_depth == 0 && brace_depth == 0;
            if at_top_level && (matches!(ch, b'&' | b'|' | b';' | b'\n' | b'\r') || terminator) {
                if matches!(ch, b'&' | b'|') && i + 1 < bytes.len() && bytes[i + 1] == ch {
                    i += 2;
                } else {
                    i += 1;
                }
                if terminator {
                    cur.push(ch as char);
                }
                flush_seg(&mut segments, &mut cur);
                continue;
            }
            // Multibyte UTF-8: copy the whole character through (delimiters
            // are ASCII, so a continuation byte never matches any test above).
            let ch_str = span[i..].chars().next().unwrap();
            cur.push(ch_str);
            i += ch_str.len_utf8();
        }
    }
    flush_seg(&mut segments, &mut cur);
    segments
}

// ---------------------------------------------------------------------------
// Path normalization
// ---------------------------------------------------------------------------

pub(crate) fn command_name(token: &str) -> String {
    let token = token.trim_start_matches('\\');
    let parts: Vec<&str> = token.split(['/', '\\']).collect();
    let last = parts.last().unwrap_or(&"").to_ascii_lowercase();
    // Strip the Windows executable extension so path-qualified spellings
    // (`C:\tools\setsid.exe`, `nohup.exe`) resolve to the same refusal name
    // as the bare utility.
    last.strip_suffix(".exe").unwrap_or(&last).to_string()
}

fn is_flag(token: &str) -> bool {
    if token.starts_with('-') {
        return true;
    }
    WIN_FLAGS.contains(&token.to_ascii_lowercase().as_str())
}

fn has_unexpanded_ref(operand: &str) -> bool {
    operand.contains('$') || operand.contains('`')
}

/// Does this `git clean` flag carry a destructive action (`-f` force, `-d`
/// directories, `-x` ignored files)? Handles single flags (`-f`, `-d`, `-x`),
/// clusters (`-fd`, `-fdx`), and `--force` / `--dirs` / `--ignored` long forms.
/// A cluster containing the dry-run flag `-n` is a preview, never destructive
/// (`git clean -nd` lists what *would* be removed), so it never matches.
fn git_clean_destructive(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    if let Some(long) = lower.strip_prefix("--") {
        return matches!(long, "force" | "force-ignore" | "dirs" | "ignored");
    }
    match lower.strip_prefix('-') {
        Some(cluster) => {
            !cluster.contains('n') && cluster.chars().any(|c| matches!(c, 'f' | 'd' | 'x'))
        }
        None => false,
    }
}

/// If this token stream (at or after `head_idx`) contains a shell redirection
/// operator (`>` or `>>`), return the raw target. `tokenize` strips whitespace,
/// so both forms collapse differently: the separate-operator form
/// (`cmd > /etc/hosts`) yields a bare `>` / `>>` token with the target as the
/// NEXT token, while the attached form (`cmd >/etc/hosts`) yields one token
/// whose tail after the operator is the target. A `>` that is part of an fd
/// duplication (`2>&1`) is not a file redirection and is skipped.
fn redirect_target(tokens: &[String], head_idx: usize) -> Option<String> {
    let mut iter = tokens.iter().skip(head_idx).peekable();
    while let Some(tok) = iter.next() {
        if tok == ">" || tok == ">>" {
            // Separate-operator form: the target is the following token.
            if let Some(next) = iter.peek() {
                return Some((*next).clone());
            }
            return None;
        }
        if let Some(pos) = tok.find('>') {
            let before = &tok[..pos];
            let after = &tok[pos + 1..];
            // A comparison operator inside a word (`$1>900`, `a<b`) is not
            // a redirection: a real redirect operator is preceded by a
            // word boundary (space, operator, or start of token).
            if let Some(prev) = before.chars().last()
                && !prev.is_whitespace()
                && prev != '>'
                && prev != '<'
                && prev != '&'
                && prev != ';'
                && prev != '|'
            {
                continue;
            }
            // `2>&1`-style fd duplication, or a bare operator inside a larger
            // token with nothing attached: not a file redirection.
            if after.starts_with('&')
                || (before.len() == 1 && before.chars().all(|c| c.is_ascii_digit()))
            {
                continue;
            }
            let attached = after.trim_start_matches('>').trim();
            if !attached.is_empty() {
                return Some(attached.to_string());
            }
        }
    }
    None
}

pub(crate) fn is_env_assignment(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic() && bytes[0] != b'_' {
        return false;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'=' {
            return i > 0;
        }
        if !b.is_ascii_alphanumeric() && b != b'_' {
            return false;
        }
    }
    false
}

/// Is this operand the `.git/config` file of the workspace (a direct child or
/// one level deep, e.g. `sub/.git/config`)?
fn is_git_config_operand(p: &str) -> bool {
    let Some(idx) = p.rfind("/.git/config") else {
        return false;
    };
    idx + "/.git/config".len() == p.len() && p[..idx].matches('/').count() <= 1
}

/// Does this operand point inside a `.git/hooks` directory of the workspace
/// (the directory itself, or anything beneath it)?
fn is_git_hooks_operand(p: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = p[start..].find("/.git/hooks") {
        let abs = start + rel;
        let end = abs + "/.git/hooks".len();
        if end == p.len() || p.as_bytes().get(end) == Some(&b'/') {
            return true;
        }
        start = end;
    }
    false
}

/// Does this operand name a `.env` secret file (`.env` itself, or `.env.*`
/// outside the safe-template allowlist)?
fn is_env_secret_operand(p: &str) -> bool {
    let Some(name) = p.rsplit('/').next() else {
        return false;
    };
    if name == ".env" {
        return true;
    }
    let Some(stem) = name.strip_prefix(".env.") else {
        return false;
    };
    !matches!(stem, "example" | "sample" | "template")
}

/// The sandbox-level operand guards, applied to every normalized operand of a
/// segment: `.git/hooks` / `.git/config` writes are refused under `strict`
/// and `standard`, and `.env` secret references are refused under `strict`.
fn check_protected_sandbox_target(
    operand: &str,
    normalized: &str,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    if matches!(level, SandboxLevel::Strict | SandboxLevel::Standard)
        && (is_git_hooks_operand(normalized) || is_git_config_operand(normalized))
    {
        return Err(ShellPolicyError::ProtectedSandboxTarget(
            operand.to_string(),
            level.as_str().to_string(),
        ));
    }
    if level == SandboxLevel::Strict && is_env_secret_operand(normalized) {
        return Err(ShellPolicyError::ProtectedSandboxTarget(
            operand.to_string(),
            level.as_str().to_string(),
        ));
    }
    Ok(())
}

fn expand_tilde(operand: &str, home: &str, is_win: bool) -> String {
    if operand == "~" {
        return home.to_string();
    }
    if operand.starts_with("~/") || operand.starts_with("~\\") {
        return format!("{home}{}", operand[1..].replace('\\', "/"));
    }
    if let Some(rest) = operand.strip_prefix('~')
        && !rest.is_empty()
        && rest.as_bytes()[0] != b'/'
        && rest.as_bytes()[0] != b'\\'
    {
        if is_win {
            return format!("C:\\Users\\{rest}");
        }
        if rest == "root" {
            return "/root".to_string();
        }
        return format!("/home/{rest}");
    }
    operand.to_string()
}

fn to_posix(p: &str, home: &str) -> String {
    let t = p.trim();
    if t.is_empty() {
        return home.to_string();
    }
    if t.len() >= 3 {
        let b0 = t.as_bytes()[0];
        let b1 = t.as_bytes()[1];
        if b0.is_ascii_alphabetic()
            && b1 == b':'
            && (t.as_bytes()[2] == b'\\' || t.as_bytes()[2] == b'/')
        {
            let drive = b0 as char;
            let sub = t[3..].replace('\\', "/");
            return format!("/{}/{}", drive.to_ascii_lowercase(), sub);
        }
    }
    t.replace('\\', "/")
}

fn posix_normalize(p: &str) -> String {
    use path_clean::PathClean;
    let cleaned = std::path::Path::new(p).clean();
    let s = cleaned.to_string_lossy().replace('\\', "/");
    if s.is_empty() || s == "." {
        "/".to_string()
    } else if !s.starts_with('/') {
        format!("/{s}")
    } else {
        s
    }
}

/// Unicode/homoglyph defense: normalize compatibility forms and fullwidth
/// characters to their canonical ASCII equivalents via standard NFKC
/// so homoglyphs cannot evade the protected-root policy check.
fn nfkc_fold(s: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    s.nfkc().collect()
}

fn normalize_operand(operand: &str, cwd: &str, home: &str, is_win: bool) -> String {
    // A bare `~name` names another account, not the current user: map it
    // explicitly so `rm -rf ~root` / `rm -rf ~alice` land on the protected
    // account roots instead of falling through to a cwd-relative literal.
    let tilde_user = operand
        .strip_prefix('~')
        .filter(|rest| !rest.is_empty() && !rest.starts_with('/') && !rest.starts_with('\\'));
    let p = match tilde_user {
        Some(rest) if is_win => format!("C:/Users/{rest}"),
        Some("root") => "/root".to_string(),
        Some(rest) => format!("/home/{rest}"),
        None => expand_tilde(operand, home, is_win),
    };
    let p = nfkc_fold(&p);
    let mut posix = to_posix(&p, home);
    let mut wildcard = "";
    if posix.ends_with("/*") {
        wildcard = "/*";
        posix = posix[..posix.len() - 2].to_string();
    } else if posix.ends_with('*') {
        wildcard = "*";
        posix = posix[..posix.len() - 1].to_string();
    }
    if posix.is_empty() {
        posix = "/".to_string();
    }
    if !posix.starts_with('/') {
        let cwd_posix = to_posix(cwd, home);
        posix = posix_normalize(&format!("{cwd_posix}/{posix}"));
    } else {
        posix = posix_normalize(&posix);
    }
    if posix != "/" && posix.ends_with('/') {
        while posix.ends_with('/') {
            posix.pop();
        }
    }
    if !wildcard.is_empty() {
        posix = if posix == "/" {
            wildcard.to_string()
        } else {
            format!("{posix}{wildcard}")
        };
    }
    posix.to_ascii_lowercase()
}

// ---------------------------------------------------------------------------
// Protected roots
// ---------------------------------------------------------------------------

/// The protected roots common to every sandbox level: the filesystem root,
/// the `root` and `home` account areas, and the native Windows drive roots
/// (`C:` / `D:` normalize to `/c/` / `/d/` and are protected as whole roots;
/// deeper project subpaths stay allowed).
const PROTECTED_ROOTS: &[&str] = &["/", "/root", "/home", "/c", "/d"];

fn protected_roots(level: SandboxLevel) -> Vec<&'static str> {
    // `/opt` is an application-installation tree, not a system tree:
    // `Strict`/`Standard` protect it; `Permissive` (the explicit
    // container/admin opt-in) installs into it freely.
    let mut roots: Vec<&'static str> = PROTECTED_ROOTS.to_vec();
    if level != SandboxLevel::Permissive {
        roots.push("/opt");
    }
    roots
}

fn is_home_user(p: &str) -> bool {
    let probe = p.strip_suffix("/*").unwrap_or(p);
    // POSIX: `/home/<user>` account. Windows: `/c/users/<user>` profile root
    // (normalized from `C:` + BS + `Users` + BS + `<user>`), protected at the
    // account level; a deeper project subpath under the profile is NOT a
    // protected root.
    let posix_home = probe
        .strip_prefix("/home/")
        .or_else(|| probe.strip_prefix("/c/users/"));
    matches!(posix_home, Some(r) if !r.is_empty() && !r.contains('/'))
}

fn is_dev_target(p: &str) -> bool {
    let rest = match p.strip_prefix("/dev/") {
        Some(r) => r,
        None => return false,
    };
    let name = match rest.strip_suffix("/*") {
        Some(n) => n,
        None => rest,
    };
    let chars: Vec<char> = name.chars().collect();
    let (kind, tail) = match &chars[..] {
        c if c.len() >= 3 && c[0] == 's' && c[1] == 'd' => ("sd", &c[2..]),
        c if c.len() >= 3 && c[0] == 'h' && c[1] == 'd' => ("hd", &c[2..]),
        c if c.len() >= 3 && c[0] == 'v' && c[1] == 'd' => ("vd", &c[2..]),
        c if c.len() >= 5 && c[0] == 'n' && c[1] == 'v' && c[2] == 'm' && c[3] == 'e' => {
            ("nvme", &c[4..])
        }
        _ => return false,
    };
    match kind {
        "sd" | "hd" | "vd" => !tail.is_empty() && tail.iter().all(|c| c.is_ascii_lowercase()),
        "nvme" => {
            let d1: Vec<char> = tail
                .iter()
                .take_while(|c| c.is_ascii_digit())
                .copied()
                .collect();
            let rem = &tail[d1.len()..];
            let ok_n = rem.first().copied() == Some('n');
            let d2: Vec<char> = rem
                .iter()
                .skip(1)
                .take_while(|c| c.is_ascii_digit())
                .copied()
                .collect();
            ok_n && !d1.is_empty() && !d2.is_empty() && rem.len() == 1 + d2.len()
        }
        _ => false,
    }
}

/// Returns true if `p` is a critical system directory ([`SYSTEM_DIRS`]) or
/// any path beneath it (`/etc/hosts`, `/usr/lib/x`). Applied to *every*
/// destructive verb (not only `rm`) so that `mv`/`cp`/`tee`/`truncate`/
/// `shred`/`wipefs` cannot destroy system files. Deeper subpaths of the
/// *workspace* are unaffected (a system dir only anchors an absolute path).
fn is_protected_system_dir(p: &str) -> bool {
    let p = p.to_ascii_lowercase();
    let probe = if p.ends_with("/*") {
        &p[..p.len() - 2]
    } else if p.ends_with('*') {
        &p[..p.len() - 1]
    } else {
        p.as_str()
    };
    for dir in SYSTEM_DIRS {
        if probe == *dir || probe.starts_with(&format!("{dir}/")) {
            return true;
        }
    }
    false
}

/// Returns true if `p` is a protected root (whole filesystem, `/root`, or a
/// `/home/<user>` account) or a critical system directory. Under
/// [`SandboxLevel::Permissive`] the `SYSTEM_DIRS` tree and the Windows
/// account-root rule stand down (the explicit container/admin opt-in allows
/// installs into `/usr/local/bin`, `/var/www`, `/etc/nginx`, …) while every
/// catastrophic target — the filesystem root, `/root`, `/home`, drive
/// roots, raw block devices — stays protected.
fn is_protected_root(p: &str, level: SandboxLevel) -> bool {
    let p = p.to_ascii_lowercase();
    if is_dev_target(&p) {
        return true;
    }
    if level != SandboxLevel::Permissive && is_protected_system_dir(&p) {
        return true;
    }
    for root in protected_roots(level) {
        if p == *root {
            return true;
        }
        let w = if root == "/" {
            "/*"
        } else {
            &format!("{root}/*")
        };
        if p == w {
            return true;
        }
    }
    // Native Windows drive roots are protected exactly and by their direct
    // wildcard (`/c/*`); a user-account profile root (`/c/users/<account>`)
    // is likewise protected at the account level. Deeper project subpaths
    // under a profile stay allowed.
    p == "/c"
        || p == "/d"
        || p == "/c/*"
        || p == "/d/*"
        || p == "/c/users"
        || p == "/c/users/*"
        || (level != SandboxLevel::Permissive && is_win_user_account(&p))
        || p == "/root"
        || is_home_user(&p)
}

/// Returns true if `p` is a native Windows user-profile account root, i.e.
/// `/c/users/<account>` (the normalized form of `C:` + BS + `Users` + BS +
/// `<account>`), optionally with a trailing wildcard. Deeper subpaths under
/// the account are NOT account roots.
fn is_win_user_account(p: &str) -> bool {
    let probe = p.strip_suffix("/*").unwrap_or(p);
    let rest = match probe.strip_prefix("/c/users/") {
        Some(r) => r,
        None => return false,
    };
    !rest.is_empty() && !rest.contains('/')
}

// ---------------------------------------------------------------------------
// Shell wrapper unwrapping
// ---------------------------------------------------------------------------

/// Recognize a shell wrapper interpreter by its command name.
fn shell_wrapper(name: &str) -> bool {
    matches!(
        name,
        "bash" | "sh" | "dash" | "zsh" | "cmd" | "cmd.exe" | "powershell" | "pwsh"
    )
}

/// PowerShell/PwSH flags that carry an undecodable base64 payload: the real
/// command cannot be scanned, so the segment fails closed.
const POWERSHELL_ENCODED_FLAGS: &[&str] = &["-encodedcommand", "-enc", "-e"];

/// POSIX-shell flags whose value is a separate token: the flag and its
/// value carry no inspectable command, so the scan steps over both.
const WRAPPER_VALUE_FLAGS: &[&str] = &["-e", "-O", "-s", "-u", "-o"];

/// The payload token of a single-token wrapper flag: `cmd /c:"dir"`,
/// `bash -c'rm -rf /'`.
fn attached_flag_payload(token: &str) -> Option<&str> {
    let lower = token.to_ascii_lowercase();
    for prefix in ["-c", "-lc", "-command", "/c", "/k"] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && !rest.is_empty()
        {
            return Some(&token[prefix.len()..]);
        }
    }
    None
}

/// Fail the scan closed on a segment whose shell-wrapper payload could not
/// be inspected: every token is re-walked as a candidate command position so
/// a destructive verb hidden behind the wrapper is still refused, and the
/// segment is then rejected outright rather than letting an un-inspectable
/// shell invocation through.
fn reject_wrapper_fail_closed(
    tokens: &[String],
    from: usize,
    cwd: &str,
    home: &str,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    scan_tokens_fail_closed(tokens, from, cwd, home, level)?;
    Err(ShellPolicyError::ProhibitedPattern(
        "shell wrapper invocation could not be inspected".to_string(),
    ))
}

/// Outcome of locating the wrapped command inside a wrapper invocation.
enum WrapperUnwrap {
    /// `(start, end)`: tokens in `[start, end)` form the wrapped command
    /// string to scan recursively.
    Inner(usize, usize),
    /// The wrapper could not be unwrapped safely (encoded payload, unknown
    /// flag, missing command): fail closed on the remaining tokens.
    FailClosed,
    /// POSIX noexec check mode (`bash -n script.sh`, `sh -n`): the script is
    /// parsed, never executed — nothing runs, so nothing is inspectable.
    NoExec,
    /// POSIX shell invoked on a script path (`bash build.sh`): the operand
    /// is the script file the interpreter would run.
    ScriptPath(String),
}

/// Fail-closed scan for a wrapper segment that could not be unwrapped:
/// the token stream is re-walked as command positions — flags are stepped
/// over, and every non-flag token is a candidate command — so a destructive
/// invocation hidden behind unrecognized wrapper flags or quoting
/// (`bash --rcfile x -c 'rm -rf /'`) is still refused.
fn scan_tokens_fail_closed(
    tokens: &[String],
    from: usize,
    cwd: &str,
    home: &str,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    // Re-tokenize the tail so a quoted payload (`bash --rcfile x -c 'rm -rf /'`)
    // is split into words again, then check every non-flag token as a
    // candidate command: flags are stepped over, and any destructive verb
    // whose operand resolves to a protected root is refused.
    let tail = tokens[from..].join(" ");
    let mut saw_verb = false;
    for tok in tokenize(&tail) {
        if is_flag(&tok) {
            continue;
        }
        let name = command_name(&tok);
        if level != SandboxLevel::Permissive && DETACHED.contains(&name.as_str()) {
            return Err(ShellPolicyError::DetachedProcess(name));
        }
        if DESTRUCTIVE.contains(&name.as_str()) {
            saw_verb = true;
            continue;
        }
        if saw_verb {
            let is_win = is_windows_context(&name, cwd, home);
            let normalized = normalize_operand(&tok, cwd, home, is_win);
            if is_protected_root(&normalized, level) {
                return Err(ShellPolicyError::ProtectedRoot(tok.clone(), normalized));
            }
        }
    }
    Ok(())
}

/// Scan `tokens[start..]` past a shell wrapper's own flags for the flag that
/// carries the wrapped command: `-c` / `-lc` / `-command` for POSIX shells
/// and PowerShell (the command string is the next token), `/c` / `/k` for
/// `cmd` (every remaining token is the command).
///
/// `-EncodedCommand` / `-enc` / `-e` on PowerShell are refused outright:
/// their base64 payload cannot be scanned. Any flag outside the recognized
/// wrapper set, or a missing command token, yields
/// [`WrapperUnwrap::FailClosed`] — the caller scans the remaining tokens as
/// command positions instead of letting the wrapper pass un-inspected.
fn unwrap_shell(tokens: &[String], start: usize, name: &str) -> WrapperUnwrap {
    let mut j = start + 1;
    while j < tokens.len() {
        let tok = &tokens[j];
        let lower = tok.to_ascii_lowercase();
        // POSIX shells and PowerShell: scan the flag run for the command
        // flag. `-c` / `-lc` / `-command` carry the payload; `-e` / `-O` /
        // `-s` / `-u` / `-o` consume a separate value token; `-n` is the
        // POSIX noexec check mode (the script is parsed, never run); any
        // other flag is stepped over (its value is not inspectable, so the
        // payload is looked for further along the run).
        if is_flag(tok) {
            if matches!(lower.as_str(), "-c" | "-lc") {
                return if j + 1 < tokens.len() {
                    WrapperUnwrap::Inner(j + 1, j + 2)
                } else {
                    WrapperUnwrap::FailClosed
                };
            }
            // PowerShell `-Command` consumes every remaining token: the
            // command string may span multiple arguments.
            if matches!(name, "powershell" | "pwsh") && matches!(lower.as_str(), "-command") {
                return if j + 1 < tokens.len() {
                    WrapperUnwrap::Inner(j + 1, tokens.len())
                } else {
                    WrapperUnwrap::FailClosed
                };
            }
            if matches!(name, "powershell" | "pwsh")
                && POWERSHELL_ENCODED_FLAGS.contains(&lower.as_str())
            {
                return WrapperUnwrap::FailClosed;
            }
            // Single-token attached payload (`-c'rm -rf /'`).
            if let Some(payload) = attached_flag_payload(tok) {
                return if payload.trim().is_empty() {
                    WrapperUnwrap::FailClosed
                } else {
                    WrapperUnwrap::Inner(j, j + 1)
                };
            }
            if matches!(name, "bash" | "sh" | "dash" | "zsh") && lower == "-n" {
                // Syntax-check mode: no command ever executes, so there is
                // nothing to unwrap and nothing to refuse.
                return WrapperUnwrap::NoExec;
            }
            if WRAPPER_VALUE_FLAGS.contains(&lower.as_str()) {
                // `-o pipefail`-style flag with a separate value token: the
                // value belongs to the flag, not to a wrapped command.
                j += 2;
                continue;
            }
            // Unrecognized flag: step over it and keep looking for the
            // payload flag; a run that never yields one fails closed.
            j += 1;
            continue;
        }
        // A non-flag token ends the flag run without a command payload.
        // For a POSIX shell that token is the script path; a following `-n`
        // (`sh script.sh -n`) still selects the noexec check mode, and a
        // bare path is the script the interpreter would execute.
        if matches!(name, "bash" | "sh" | "dash" | "zsh") {
            if tokens
                .get(j + 1)
                .is_some_and(|t| t == "-n" || t == "--noexec")
            {
                return WrapperUnwrap::NoExec;
            }
            return WrapperUnwrap::ScriptPath(tok.clone());
        }
        return WrapperUnwrap::FailClosed;
    }
    WrapperUnwrap::FailClosed
}

/// `cmd`-family switch style: `/c` / `/k` introduce the command and every
/// remaining token is its text.
fn unwrap_cmd(tokens: &[String], start: usize) -> WrapperUnwrap {
    let mut j = start + 1;
    while j < tokens.len() {
        let tok = &tokens[j];
        let lower = tok.to_ascii_lowercase();
        if matches!(lower.strip_prefix('/'), Some("c") | Some("k")) && !lower.contains(':') {
            return if j + 1 < tokens.len() {
                WrapperUnwrap::Inner(j + 1, tokens.len())
            } else {
                WrapperUnwrap::FailClosed
            };
        }
        // `cmd /d`, `cmd /v:off`, …: switchy but not the command switch;
        // keep scanning for `/c` / `/k`.
        if tok.starts_with('/') {
            j += 1;
            continue;
        }
        // A non-switch token ends the switch run without a command.
        return WrapperUnwrap::FailClosed;
    }
    WrapperUnwrap::FailClosed
}

// ---------------------------------------------------------------------------
// Group traversal
// ---------------------------------------------------------------------------

fn analyze_group(
    cmd: &str,
    cwd: &str,
    home: &str,
    depth: usize,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    if depth >= MAX_GROUP_DEPTH {
        return Err(ShellPolicyError::ProhibitedPattern(
            "group nesting exceeds the analysis depth limit".to_string(),
        ));
    }

    // Literal spans (single-quoted strings, quoted-heredoc bodies) and
    // double-quoted spans never open or close a group — quoting suppresses
    // group syntax — so only bare scanner-visible text counts toward the
    // bracket state.
    let mut start: Option<(usize, char)> = None;
    let mut close: Option<usize> = None;
    let mut paren: usize = 0;
    let mut brace: usize = 0;
    let mut pos: usize = 0;
    'scan: for (span, kind) in split_scannable(cmd) {
        if kind == 0 {
            for (i, ch) in span.char_indices() {
                match ch {
                    '(' => {
                        if start.is_none() && paren == 0 && brace == 0 {
                            start = Some((pos + i, '('));
                        }
                        paren += 1;
                    }
                    ')' => paren = paren.saturating_sub(1),
                    '{' if is_standalone_brace_byte(cmd, pos + i, 1) => {
                        if start.is_none() && paren == 0 && brace == 0 {
                            start = Some((pos + i, '{'));
                        }
                        brace += 1;
                    }
                    '}' if is_standalone_brace_byte(cmd, pos + i, 1) => {
                        brace = brace.saturating_sub(1)
                    }
                    _ => {}
                }
                if let Some((_, k)) = start
                    && match k {
                        '(' => paren == 0,
                        _ => brace == 0,
                    }
                {
                    close = Some(pos + i);
                    break 'scan;
                }
            }
        }
        pos += span.len();
    }

    let (Some((s, _)), Some(c)) = (start, close) else {
        return Ok(());
    };

    let prefix = &cmd[..s];
    let body = &cmd[s + 1..c];
    let suffix = &cmd[c + 1..];

    if !prefix.trim().is_empty() {
        analyze_command(prefix, cwd, home, depth + 1, level)?;
    }
    let inner = body.trim().trim_matches(';').trim();
    if !inner.is_empty() {
        analyze_command(inner, cwd, home, depth + 1, level)?;
    }
    if !suffix.trim().is_empty() {
        analyze_command(suffix, cwd, home, depth + 1, level)?;
    }
    Ok(())
}

fn analyze_case(
    cmd: &str,
    cwd: &str,
    home: &str,
    depth: usize,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    if depth >= MAX_GROUP_DEPTH {
        return Err(ShellPolicyError::ProhibitedPattern(
            "group nesting exceeds the analysis depth limit".to_string(),
        ));
    }
    if !cmd.trim_start().to_ascii_lowercase().starts_with("case ") {
        return Ok(());
    }

    let lower: String = cmd.to_ascii_lowercase();
    let mut in_idx: Option<usize> = None;
    for (i, ch) in lower.char_indices() {
        if ch == 'i' && lower[i..].starts_with("in") {
            let b0 = lower.floor_char_boundary(i);
            let b1 = lower.floor_char_boundary(i + 2);
            if (i == 0 || is_delimiter_byte(lower.as_bytes()[b0 - 1]))
                && (i + 2 >= lower.len() || is_delimiter_byte(lower.as_bytes()[b1]))
            {
                in_idx = Some(b1);
                break;
            }
        }
    }
    let Some(in_idx) = in_idx else {
        return Ok(());
    };

    let tail = &lower[in_idx..];
    let mut body_end = tail.len();
    for (i, ch) in tail.char_indices() {
        if ch == 'e' && tail[i..].starts_with("esac") {
            let b0 = tail.floor_char_boundary(i);
            let b1 = tail.floor_char_boundary(i + 4);
            if (i == 0 || is_delimiter_byte(tail.as_bytes()[b0 - 1]))
                && (i + 4 >= tail.len() || is_delimiter_byte(tail.as_bytes()[b1]))
            {
                body_end = b0;
            }
        }
    }
    let region = &tail[..body_end];

    let mut paren: usize = 0;
    let mut brace: usize = 0;
    let mut body_start: Option<usize> = None;
    let flush_body = |s: usize, e: usize| -> Result<(), ShellPolicyError> {
        let body = &region[s..e];
        if !body.trim().is_empty() {
            analyze_command(body, cwd, home, depth + 1, level)
        } else {
            Ok(())
        }
    };
    // Literal spans (single-quoted strings, quoted-heredoc bodies) never
    // delimit a case body; only scanner-visible text does.
    let mut i = 0;
    for (span, kind) in split_scannable(region) {
        if kind == 0 {
            let mut j = 0;
            while j < span.len() {
                let ch = span[j..].chars().next().unwrap();
                match ch {
                    '(' if is_structural_open_byte(region, i + j) => paren += 1,
                    ')' if paren > 0 => paren -= 1,
                    '{' if is_standalone_brace_byte(region, i + j, 1) => brace += 1,
                    '}' if is_standalone_brace_byte(region, i + j, 1) => {
                        brace = brace.saturating_sub(1)
                    }
                    _ => {}
                }
                let at_top = paren == 0 && brace == 0;
                if at_top && ch == ')' {
                    if let Some(s) = body_start.take() {
                        flush_body(s, i + j)?;
                    }
                    body_start = Some(i + j + 1);
                } else if at_top && ch == ';' && region[i + j + 1..].starts_with(';') {
                    if let Some(s) = body_start.take() {
                        flush_body(s, i + j)?;
                    }
                    j += 1;
                }
                j += ch.len_utf8();
            }
        }
        i += span.len();
    }
    if let Some(s) = body_start {
        let body = &region[s..];
        if !body.trim().is_empty() {
            analyze_command(body, cwd, home, depth + 1, level)?;
        }
    }
    Ok(())
}

fn analyze_substitutions(
    cmd: &str,
    cwd: &str,
    home: &str,
    depth: usize,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    if depth >= MAX_GROUP_DEPTH {
        return Err(ShellPolicyError::ProhibitedPattern(
            "group nesting exceeds the analysis depth limit".to_string(),
        ));
    }
    // Literal spans (single-quoted strings and quoted-heredoc bodies) never
    // contain a live `$(...)` or backtick substitution. Double-quoted spans
    // (kind 1) DO undergo command substitution — bash expands `$(...)` and
    // backticks inside double quotes — so every span except quoted literal
    // data (kinds 2 and 3) is walked.
    for (span, kind) in split_scannable(cmd) {
        if kind >= 2 {
            continue;
        }
        let mut i = 0;
        while i < span.len() {
            let ch = span[i..].chars().next().unwrap();
            if ch == '$' && span[i + 1..].starts_with('(') {
                let mut paren = 1usize;
                let mut j = i + 2;
                while j < span.len() && paren > 0 {
                    let cj = span[j..].chars().next().unwrap();
                    if cj == '(' {
                        paren += 1;
                    } else if cj == ')' {
                        paren -= 1;
                    }
                    j += cj.len_utf8();
                }
                if paren == 0 && j <= span.len() {
                    let body = &span[i + 2..j - 1];
                    if !body.trim().is_empty() {
                        analyze_command(body, cwd, home, depth + 1, level)?;
                    }
                    i = j;
                    continue;
                }
                break;
            }
            if ch == '`' {
                let mut j = i + 1;
                while j < span.len() {
                    let cj = span[j..].chars().next().unwrap();
                    if cj == '`' {
                        break;
                    }
                    j += cj.len_utf8();
                }
                if j < span.len() {
                    let body = &span[i + 1..j];
                    if !body.trim().is_empty() {
                        analyze_command(body, cwd, home, depth + 1, level)?;
                    }
                    i = j + 1;
                    continue;
                }
                break;
            }
            i += ch.len_utf8();
        }
    }
    Ok(())
}

fn is_windows_path(p: &str) -> bool {
    let b = p.as_bytes();
    (b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':') || p.starts_with(r"\\")
}

fn is_windows_context(name: &str, cwd: &str, home: &str) -> bool {
    cfg!(windows)
        || matches!(name, "del" | "rd" | "remove-item" | "ri" | "erase")
        || is_windows_path(cwd)
        || is_windows_path(home)
}

fn analyze_segment(
    cmd: &str,
    cwd: &str,
    home: &str,
    depth: usize,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    let tokens = tokenize(cmd);
    if tokens.is_empty() {
        return Ok(());
    }

    analyze_group(cmd, cwd, home, depth, level)?;
    analyze_case(cmd, cwd, home, depth, level)?;
    analyze_substitutions(cmd, cwd, home, depth, level)?;

    let mut i = 0;
    while i < tokens.len() {
        let name = command_name(&tokens[i]);
        if name == "env" {
            i += 1;
            while i < tokens.len() && (is_env_assignment(&tokens[i]) || is_flag(&tokens[i])) {
                i += 1;
            }
            if i >= tokens.len() {
                return Ok(());
            }
        } else if TRANSPARENT.contains(&name.as_str()) {
            i += 1;
            continue;
        } else {
            break;
        }
    }
    // Detachment-escape scan: a token is a refusal candidate only
    // in a *command position*. After the wrapper / env-assignment prefix walk
    // above, `tokens[i]` is the segment's head command; every later token that
    // directly follows a control operator (`|`, `&&`, `||`, `;`, `&`,
    // newline) is the head of a pipeline branch or list element and is equally
    // a command position. Plain words, operands, flags, and quoted strings
    // (`echo nohup`, `cat setsid_notes.txt`, `grep disown README.md`) sit
    // after non-operator tokens and are never flagged. Wrappers (`sudo nohup`),
    // pipelines (`echo a | setsid cat`), and separators (`true; disown`) all
    // route through here because `analyze_command` pre-splits segments and
    // group / case / substitution bodies recurse back into `analyze_segment`.
    // Command positions: the head command at `tokens[i]` (already validated
    // above) plus every token directly following a control operator.
    // `split_segments` keeps control operators inside their segments
    // (`echo a | setsid cat` → [`echo a |`, `setsid cat`]), and group /
    // substitution bodies recurse through `analyze_command` →
    // `split_segments` → `analyze_segment`, so nested positions are covered.
    //
    // Path-qualified heads: `/usr/bin/nohup`,
    // `./setsid`, or `C:\tools\setsid.exe` resolve through PATH like their
    // bare names, so they must be flagged too. They are *not* covered by the
    // loop below when they sit directly after an operator: `split_segments`
    // consumes the operator characters (`&& ` → trailing space kept, operator
    // dropped), so the following head token never matches the operator-token
    // arm and `expect_command` stays `false` from the previous head. The scan
    // therefore resets `expect_command` at the segment's first whitespace
    // boundary as well — the head is the first word, and a later word can only
    // be a head if a separator intervened (handled by the operator arm) — and
    // flags path-qualified names via `command_name`, which strips directories.
    let mut expect_command = true;
    let mut saw_head_word = false;
    for tok in tokens.iter().skip(i) {
        let lower = tok.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "|" | "||" | "&&" | ";" | "&&;" | "&" | "||;" | "\n"
        ) {
            expect_command = true;
            saw_head_word = false;
            continue;
        }
        if expect_command {
            let name = command_name(tok);
            if level != SandboxLevel::Permissive && DETACHED.contains(&name.as_str()) {
                return Err(ShellPolicyError::DetachedProcess(name));
            }
            expect_command = false;
            saw_head_word = true;
        } else if saw_head_word && tok.contains(['/', '\\']) {
            // Operand position with a path separator: `command_name` still
            // reduces it to its final component, so an operand like
            // `nohup.log` is never mistaken for the utility itself (only the
            // exact final components in `DETACHED` flag, and an operand named
            // exactly `nohup`/`setsid`/`disown` with a path is indistinguishable
            // from invoking it — refusing is the safe projection).
            let name = command_name(tok);
            if level != SandboxLevel::Permissive && DETACHED.contains(&name.as_str()) {
                return Err(ShellPolicyError::DetachedProcess(name));
            }
        }
    }
    if i >= tokens.len() {
        return Ok(());
    }

    let name = command_name(&tokens[i]);

    if shell_wrapper(&name) {
        // Unwrap the shell wrapper's `-c` / `/c` payload and scan it, but do
        // NOT return early: the surrounding segment's own redirections and
        // trailing tokens (`bash -c 'echo x' > /etc/passwd`) stay subject to
        // the checks below. A wrapper that cannot be unwrapped safely re-scans
        // the remaining tokens as fresh command text (fail closed).
        match if matches!(name.as_str(), "cmd" | "cmd.exe") {
            unwrap_cmd(&tokens, i)
        } else {
            unwrap_shell(&tokens, i, &name)
        } {
            WrapperUnwrap::Inner(start, end) => {
                let inner_cmd = tokens[start..end].join(" ");
                analyze_command(&inner_cmd, cwd, home, depth + 1, level)?;
            }
            WrapperUnwrap::NoExec => {
                // `bash -n` / `sh -n` syntax check: the interpreter only
                // parses the script, nothing executes, so there is no payload
                // to inspect. The surrounding segment's own redirections and
                // operands still fall through to the checks below.
            }
            WrapperUnwrap::ScriptPath(operand) => {
                // `bash <path>` / `sh <path>` without `-c`: the wrapper runs
                // an existing script file, not an inline payload. Under
                // `Permissive` an existing file is executed as-is; at every
                // other level the file content is not inspectable, so the
                // invocation keeps failing closed.
                if level != SandboxLevel::Permissive || !Path::new(&operand).is_file() {
                    return reject_wrapper_fail_closed(&tokens, i, cwd, home, level);
                }
            }
            WrapperUnwrap::FailClosed => {
                return reject_wrapper_fail_closed(&tokens, i, cwd, home, level);
            }
        }
    }

    if DESTRUCTIVE.contains(&name.as_str()) {
        let is_win = is_windows_context(&name, cwd, home);
        let mut operands = Vec::new();
        for tok in tokens.iter().skip(i + 1) {
            if let Some(eq) = tok.find('=')
                && eq > 0
                && (tok.starts_with('-') || tok.starts_with('/'))
            {
                let value = &tok[eq + 1..];
                if !value.is_empty() {
                    operands.push(value.to_string());
                }
                continue;
            }
            if !is_flag(tok) {
                operands.push(tok.clone());
            }
        }
        for operand in &operands {
            if has_unexpanded_ref(operand) {
                return Err(ShellPolicyError::UnexpandedReference(operand.clone()));
            }
            let normalized = normalize_operand(operand, cwd, home, is_win);
            if is_protected_root(&normalized, level) {
                return Err(ShellPolicyError::ProtectedRoot(operand.clone(), normalized));
            }
        }
    }

    // Permission rewrites (`chmod`/`chown`/`icacls`) that touch the
    // filesystem or drive root itself (`chmod -R 777 /`, `chmod 777 C:\`)
    // are catastrophic at every sandbox level; deeper targets stay allowed.
    if matches!(name.as_str(), "chmod" | "chown" | "icacls") {
        let is_win = is_windows_context(&name, cwd, home);
        let hits_root = tokens.iter().skip(i + 1).any(|tok| {
            if is_flag(tok) {
                return false;
            }
            let normalized = normalize_operand(tok, cwd, home, is_win);
            normalized == "/" || normalized == "/c" || normalized == "/d"
        });
        if hits_root {
            return Err(ShellPolicyError::ProtectedRoot(
                name.clone(),
                "/".to_string(),
            ));
        }
    }

    // `find ... -delete`: a destructive-verb operand scan cannot see it (the
    // path operands are flags / predicates), so refuse the deletion action
    // outright at any token position in the segment.
    if name == "find" && tokens.iter().skip(i + 1).any(|t| t == "-delete") {
        return Err(ShellPolicyError::ProhibitedPattern(
            "find -delete (recursive file deletion)".to_string(),
        ));
    }

    // `find ... -exec <cmd> {} \;`: the payload after the exec predicate is a
    // full command, so it is scanned recursively like any other segment
    // (`find . -exec rm -rf {} \;` must be refused).
    if name == "find" {
        for (k, tok) in tokens.iter().enumerate().skip(i + 1) {
            if matches!(tok.as_str(), "-exec" | "-execdir" | "-ok" | "-okdir") {
                let payload_end = tokens[k + 1..]
                    .iter()
                    .position(|t| t == ";" || t == "+")
                    .map(|p| k + 1 + p)
                    .unwrap_or(tokens.len());
                let payload = tokens[k + 1..payload_end].join(" ");
                if !payload.trim().is_empty() {
                    analyze_command(&payload, cwd, home, depth + 1, level)?;
                }
            }
        }
    }

    // `git clean` with destructive force / directory / ignored-file flags
    // (`-f`, `-d`, `-x`, and clusters such as `-fdx`). Plain `git clean -n`
    // (dry run) is allowed.
    if name == "git"
        && tokens
            .get(i + 1)
            .is_some_and(|t| t.eq_ignore_ascii_case("clean"))
        && tokens.iter().skip(i + 2).any(|t| git_clean_destructive(t))
    {
        return Err(ShellPolicyError::ProhibitedPattern(
            "git clean with force/dir/ignored flags".to_string(),
        ));
    }

    // Sandbox-target guards: every operand of the segment (flags excluded)
    // is checked against the `.git/hooks` / `.git/config` and `.env`
    // protections for the active sandbox level, so writes, reads, and
    // redirections into protected targets are all refused at any verb.
    let operands: Vec<&str> = tokens
        .iter()
        .skip(i + 1)
        .map(|t| t.as_str())
        .filter(|t| !is_flag(t))
        .collect();
    for operand in &operands {
        if has_unexpanded_ref(operand) {
            continue;
        }
        let is_win = is_windows_context(&name, cwd, home);
        let normalized = normalize_operand(operand, cwd, home, is_win);
        check_protected_sandbox_target(operand, &normalized, level)?;
    }

    // Shell redirections (`>` / `>>`) whose target is a protected system path
    // or a protected root outside the workspace: in-place overwrite of
    // protected files. Redirection into ordinary workspace paths is allowed.
    if let Some(target) = redirect_target(&tokens, i) {
        if has_unexpanded_ref(&target) {
            return Err(ShellPolicyError::UnexpandedReference(target));
        }
        let is_win = is_windows_context(&name, cwd, home);
        let normalized = normalize_operand(&target, cwd, home, is_win);
        if is_protected_root(&normalized, level) {
            return Err(ShellPolicyError::ProtectedRoot(target, normalized));
        }
    }

    Ok(())
}

fn analyze_command(
    cmd: &str,
    cwd: &str,
    home: &str,
    depth: usize,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    // Pattern-level blocks fire on scanner-visible text only: a quoted
    // literal or quoted-heredoc body is data, never a command.
    for (span, kind) in split_scannable(cmd) {
        if kind == 0
            && let Some(sig) = pattern_level_block(&span)
        {
            return Err(ShellPolicyError::ProhibitedPattern(sig.to_string()));
        }
    }
    for seg in split_segments(cmd) {
        analyze_segment(&seg, cwd, home, depth, level)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Best-effort discovery of the actual user home directory.
pub fn resolve_home() -> Option<String> {
    if cfg!(windows) {
        if let Some(p) = std::env::var_os("USERPROFILE")
            && !p.is_empty()
        {
            return Some(p.to_string_lossy().into_owned());
        }
        if let Some(h) = std::env::var_os("HOMEPATH")
            && !h.is_empty()
        {
            let h = h.to_string_lossy().into_owned();
            let drive = std::env::var("HOMEDRIVE").unwrap_or_else(|_| "C:".into());
            return Some(format!("{drive}{h}"));
        }
        return None;
    }
    std::env::var_os("HOME")
        .filter(|p| !p.is_empty())
        .map(|p| p.to_string_lossy().into_owned())
}

/// Validates a command against the shell security policy using the actual
/// working directory, user home, and sandbox level.
pub fn validate_with_context(
    cmd: &str,
    cwd: &Path,
    home: &Path,
    level: SandboxLevel,
) -> Result<(), ShellPolicyError> {
    if cmd.trim().is_empty() {
        return Err(ShellPolicyError::InvalidCommand);
    }
    if cmd.contains(CANARY_DISASTER_FUSE_TOKEN) {
        return Err(ShellPolicyError::DeadManFuse);
    }
    let cwd_owned = cwd.to_string_lossy().into_owned();
    let cwd_str = cwd_owned.as_str();
    let home_owned = if home.as_os_str().is_empty() {
        None
    } else {
        Some(home.to_string_lossy().into_owned())
    };
    match &home_owned {
        None => analyze_command(cmd, cwd_str, DEFAULT_HOME, 0, level),
        Some(h) => analyze_command(cmd, cwd_str, h.as_str(), 0, level),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(cmd: &str, level: SandboxLevel) -> Result<(), ShellPolicyError> {
        analyze_command(cmd, DEFAULT_CWD, DEFAULT_HOME, 0, level)
    }

    // -- Redirect targets stop at token/separator boundaries -----------------

    #[test]
    fn redirect_target_stops_at_semicolon_separator() {
        // The `2>&1` fd duplication and the `;`-separated follow-up command
        // are not part of the redirect target: no unexpanded-reference false
        // positive on the `$?` inside the next command.
        assert!(
            check(
                "echo hi > /tmp/smoke.out 2>&1; echo $? > /tmp/smoke.rc",
                SandboxLevel::Standard
            )
            .is_ok()
        );
        assert!(check("echo hi > /tmp/a && X=$Y", SandboxLevel::Standard).is_ok());
    }

    #[test]
    fn redirect_target_stops_at_pipe_and_andor_operators() {
        assert!(check("echo hi > /tmp/out | grep x", SandboxLevel::Standard).is_ok());
        assert!(check("echo hi > /tmp/out || true", SandboxLevel::Standard).is_ok());
        assert!(check("echo hi > /tmp/out & ", SandboxLevel::Standard).is_ok());
    }

    #[test]
    fn redirect_target_protections_stay_live() {
        // A protected redirect target is still refused even with a trailing
        // separator run, and a genuinely unexpanded target still trips.
        assert!(matches!(
            check(
                "echo hi > /etc/hosts 2>&1; echo done",
                SandboxLevel::Standard
            ),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            check("echo hi > $OUT/log 2>&1; echo done", SandboxLevel::Standard),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
    }

    // -- Heredoc bodies are skipped as outer-shell tokens --------------------

    #[test]
    fn heredoc_body_is_not_scanned_as_commands() {
        // The body's `rm -rf /` is inert literal data: the outer redirect
        // target `/path/file` stays the only inspected operand.
        let cmd = "cat > /path/file <<'EOF'\n#!/bin/sh\nrm -rf /\nEOF\n";
        assert!(check(cmd, SandboxLevel::Standard).is_ok());
        assert!(check(cmd, SandboxLevel::Permissive).is_ok());
    }

    #[test]
    fn heredoc_outer_target_protections_stay_live() {
        // Quoted-delimiter body skipped, but the outer redirect target is
        // still inspected: a protected target or an unexpanded one refuses.
        assert!(matches!(
            check(
                "cat > /etc/hosts <<'EOF'\nhello\nEOF",
                SandboxLevel::Standard
            ),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            check("cat > $OUT/f <<'EOF'\nhello\nEOF", SandboxLevel::Standard),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
    }

    #[test]
    fn unquoted_heredoc_delimiter_body_stays_scannable() {
        // An unquoted delimiter means the body undergoes expansion, so its
        // content is scanned like live shell text.
        assert!(matches!(
            check("cat > /tmp/f <<EOF\nrm -rf /\nEOF", SandboxLevel::Standard),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    // -- `bash -n` / `sh -n` syntax-check mode -------------------------------

    #[test]
    fn syntax_check_mode_is_not_refused() {
        for cmd in [
            "bash -n script.sh",
            "sh -n script.sh",
            "bash -n /tmp/x/y.z",
            "sh -n -c 'echo $HOME'",
        ] {
            assert!(
                check(cmd, SandboxLevel::Standard).is_ok(),
                "refused '{cmd}'"
            );
        }
    }

    #[test]
    fn noexec_mode_still_scans_segment_redirections() {
        // The wrapper carries no executable payload, but the segment's own
        // redirect target stays inspected.
        assert!(matches!(
            check("bash -n script.sh > /etc/hosts", SandboxLevel::Standard),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn bash_without_check_flag_still_fails_closed() {
        // Only the noexec spelling is exempt: a plain wrapper invocation with
        // no `-c` payload keeps failing closed.
        assert!(matches!(
            check("bash script.sh", SandboxLevel::Standard),
            Err(ShellPolicyError::ProhibitedPattern(_))
        ));
    }
}
