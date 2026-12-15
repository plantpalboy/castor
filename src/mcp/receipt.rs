//! Deterministic Ground-Truth Receipt for completed coworker tasks.
//!
//! Zero-LLM: a baseline git snapshot is captured before dispatch, the
//! executed-command ledger is read from the session event ledger after the
//! session, and completion appends a bounded `## Workspace Diff` and
//! `## Commands Executed` receipt to the worker's final text. Read-only
//! tasks (no workspace changes) omit the diff section entirely.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// Command-ledger caps (bytes/chars, char-boundary safe).
const LEDGER_MAX_COMMANDS: usize = 6;
const LEDGER_MAX_SNIPPET_CHARS: usize = 160;
const LEDGER_MAX_TAIL_CHARS: usize = 600;
const LEDGER_SECTION_MAX_BYTES: usize = 2048;
/// Workspace-diff section cap.
const DIFF_SECTION_MAX_BYTES: usize = 12 * 1024;

/// Paths whose changes never belong in the receipt.
const CACHE_DIRS: [&str; 5] = [
    ".scratch",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
];

/// Pre-dispatch workspace baseline: whether git answered, plus the baseline
/// untracked set. `None` (or `untracked == None`) means "skip git cleanly".
#[derive(Debug, Clone, Default)]
pub struct Baseline {
    /// `Some` only when git is available and `cwd` sits inside a repo.
    pub repo: bool,
    /// Baseline untracked paths (repo-relative); `None` when unavailable.
    pub untracked: Option<Vec<String>>,
}

impl Baseline {
    /// Capture the baseline for `cwd`. Never fails: a missing repo, missing
    /// git, or a probe error yields the empty baseline (receipt skips git).
    pub fn capture(cwd: &Path) -> Self {
        let out = match Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["rev-parse", "--show-toplevel"])
            .output()
        {
            Ok(o) if o.status.success() => o,
            _ => return Self::default(),
        };
        let top = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if top.is_empty() {
            return Self::default();
        }
        let untracked_out = match Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["status", "--porcelain", "--untracked-files=all"])
            .output()
        {
            Ok(o) if o.status.success() => o.stdout,
            _ => {
                return Self {
                    repo: true,
                    untracked: None,
                };
            }
        };
        let top = PathBuf::from(top);
        let paths: Vec<String> = String::from_utf8_lossy(&untracked_out)
            .lines()
            .filter_map(|l| l.get(3..).map(str::to_string))
            .filter(|p| !is_cache_path(&top.join(p)))
            .collect();
        Self {
            repo: true,
            untracked: Some(paths),
        }
    }
}

/// True when any path component is a cache directory or the repo `.git` dir.
fn is_cache_path(p: &Path) -> bool {
    p.components().any(|c| {
        let s = c.as_os_str().to_string_lossy();
        s == ".git" || CACHE_DIRS.contains(&s.as_ref())
    })
}

fn git(cwd: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(args)
        .output()
        .ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        None
    }
}

/// Bounded unified diff of one newly created text file (`/dev/null` vs the
/// file), with the noisy `diff --git`/`index` headers stripped. `None` for
/// binary or non-UTF-8 content.
fn new_file_preview(cwd: &Path, rel: &str) -> Option<String> {
    let bytes = std::fs::read(cwd.join(rel)).ok()?;
    if bytes.contains(&0) || String::from_utf8(bytes).is_err() {
        return None;
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args([
            "--no-pager",
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-index",
            "--",
            "/dev/null",
            rel,
        ])
        .output()
        .ok()?;
    // Exit 1 means "files differ"; the payload is on stdout either way.
    let raw = String::from_utf8_lossy(&out.stdout);
    if raw.trim().is_empty() {
        return None;
    }
    let body: String = raw
        .lines()
        .filter(|l| !l.starts_with("diff --git") && !l.starts_with("index "))
        .collect::<Vec<_>>()
        .join("\n");
    Some(body)
}

/// Trim `text` to `max` bytes on a UTF-8 char boundary, appending
/// `suffix` when bytes were cut (total stays <= `max`).
fn truncate_to_bytes(text: &str, max: usize, suffix: &str) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let keep = max.saturating_sub(suffix.len());
    let mut end = keep.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(max);
    out.push_str(&text[..end]);
    out.push_str(suffix);
    out
}

/// Trim `text` to `max` chars, appending `suffix` when chars were cut.
fn truncate_to_chars(text: &str, max: usize, suffix: &str) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let keep = max.saturating_sub(suffix.chars().count());
    let cut: String = text.chars().take(keep).collect();
    format!("{cut}{suffix}")
}

/// One executed `bash`/`execute` call, recovered from the session ledger.
#[derive(Debug, Clone)]
pub struct CommandEntry {
    /// First line of the command snippet (<= 160 chars).
    pub snippet: String,
    /// Human-readable status: `ok`, `error: <first line>`, or `no output`.
    pub status: String,
    /// True when the call failed — such calls always keep their tail.
    pub failed: bool,
    /// Bounded output tail (<= 600 chars) for failed calls and the final
    /// verification command.
    pub tail: String,
}

/// Read the executed-command ledger from the session's event file: the last
/// `bash`/`execute` calls, with command snippets from the dispatch events
/// that requested them and output tails for failed / final verification
/// calls. Returns an empty vec when the ledger is absent or has no matching
/// calls.
pub fn collect_commands(
    state: &crate::state::StateDir,
    session_id: &str,
    test_command: Option<&str>,
) -> Vec<CommandEntry> {
    let dir = state.sessions().join(session_id);
    let raw = match crate::runner::events::read_session_ledger(&dir) {
        Some(r) => r,
        None => return Vec::new(),
    };
    let mut snippets: Vec<(String, String)> = Vec::new(); // (tool_call_id, snippet)
    let mut results: Vec<Value> = Vec::new();
    for line in raw.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        match v.get("type").and_then(|t| t.as_str()) {
            Some("dispatch") => {
                if let Some(calls) = v.get("tool_calls").and_then(|c| c.as_array()) {
                    for c in calls {
                        let is_cmd = matches!(
                            c.get("name").and_then(|n| n.as_str()),
                            Some("bash") | Some("execute")
                        );
                        if !is_cmd {
                            continue;
                        }
                        let args: Value = serde_json::from_str(
                            c.get("arguments").and_then(|a| a.as_str()).unwrap_or("{}"),
                        )
                        .unwrap_or(Value::Null);
                        let cmd = args
                            .get("command")
                            .or_else(|| args.get("code"))
                            .and_then(|x| x.as_str())
                            .unwrap_or("");
                        if let Some(id) = c.get("id").and_then(|i| i.as_str()) {
                            snippets.push((id.to_string(), cmd.to_string()));
                        }
                    }
                }
            }
            Some("tool_result") => {
                if matches!(
                    v.get("name").and_then(|n| n.as_str()),
                    Some("bash") | Some("execute")
                ) {
                    results.push(v);
                }
            }
            _ => {}
        }
    }

    let verify = test_command.map(str::trim).filter(|c| !c.is_empty());
    let verify_key = verify.map(command_key);
    let last_result_idx = results.len().checked_sub(1);
    let mut entries: Vec<CommandEntry> = Vec::new();
    for (i, r) in results.iter().enumerate() {
        let snippet = r
            .get("tool_call_id")
            .and_then(|id| id.as_str())
            .and_then(|id| {
                snippets
                    .iter()
                    .find(|(sid, _)| sid == id)
                    .map(|(_, s)| s.clone())
            })
            .unwrap_or_default();
        let failed = r.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false);
        let output = r.get("output").and_then(|o| o.as_str()).unwrap_or("");
        let status = if failed {
            format!("error: {}", first_line(output))
        } else {
            "ok".to_string()
        };
        let verify_hit = verify_key
            .as_deref()
            .is_some_and(|k| command_key(&snippet) == k);
        let tail = if failed || verify_hit || Some(i) == last_result_idx {
            truncate_to_chars(output.trim_end(), LEDGER_MAX_TAIL_CHARS, "…")
        } else {
            String::new()
        };
        entries.push(CommandEntry {
            snippet: truncate_to_chars(snippet.trim(), LEDGER_MAX_SNIPPET_CHARS, "…"),
            status,
            failed,
            tail,
        });
    }
    if entries.len() > LEDGER_MAX_COMMANDS {
        entries.drain(..entries.len() - LEDGER_MAX_COMMANDS);
    }
    entries
}

fn first_line(s: &str) -> String {
    truncate_to_chars(s.lines().next().unwrap_or(""), 120, "…")
}

/// Normalized comparison key for a command line (whitespace-collapsed).
fn command_key(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Render the `## Commands Executed` section, capped at 2 KiB. Empty (and
/// omitted) when no commands ran.
pub fn format_commands_section(entries: &[CommandEntry]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut out = String::from("## Commands Executed\n");
    for e in entries {
        out.push_str(&format!("- `{}` → {}\n", e.snippet, e.status));
        if !e.tail.is_empty() {
            out.push_str(&format!("  ```\n{}\n  ```\n", e.tail));
        }
    }
    if out.len() > LEDGER_SECTION_MAX_BYTES {
        out = truncate_to_bytes(&out, LEDGER_SECTION_MAX_BYTES, "\n[... truncated ...]");
    }
    out
}

/// Build the `## Workspace Diff` section for a completed task in the git repo
/// at `cwd`, compared against the pre-dispatch baseline. Returns an empty
/// string when nothing changed (read-only task) or git is unavailable — the
/// section is then omitted entirely so zero tokens are spent on it.
pub fn build_workspace_diff_section(cwd: &Path, baseline: &Baseline) -> String {
    if !baseline.repo {
        return String::new();
    }
    let status = match git(cwd, &["status", "--porcelain", "--untracked-files=all"]) {
        Some(s) => s,
        None => return String::new(),
    };
    // Changed set = current status minus the pristine baseline snapshot.
    let changed: Vec<String> = status
        .lines()
        .filter(|l| !is_cache_path(Path::new(l.get(3..).unwrap_or(""))))
        .filter(|l| {
            !baseline
                .untracked
                .as_deref()
                .is_some_and(|b| b.iter().any(|u| u == l.get(3..).unwrap_or("")))
        })
        .map(|l| l.to_string())
        .collect();
    if changed.is_empty() {
        return String::new();
    }

    let mut body = String::from("## Workspace Diff\n```\n");
    // Compact filtered status (cap the line count; the diff carries detail).
    const STATUS_LINE_CAP: usize = 40;
    for (i, l) in changed.iter().enumerate() {
        if i >= STATUS_LINE_CAP {
            body.push_str(&format!("... ({} more changed paths)\n", changed.len() - i));
            break;
        }
        body.push_str(l);
        body.push('\n');
    }
    body.push_str("```\n\n");

    // Tracked-file diff (worktree vs index, then staged).
    let mut diff =
        git(cwd, &["--no-pager", "diff", "--no-color", "--no-ext-diff"]).unwrap_or_default();
    let staged = git(
        cwd,
        &[
            "--no-pager",
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--cached",
        ],
    )
    .unwrap_or_default();
    if !staged.trim().is_empty() {
        if !diff.is_empty() {
            diff.push('\n');
        }
        diff.push_str(&staged);
    }
    // No-index preview of each newly created untracked text file.
    for l in &changed {
        let path = l.get(3..).unwrap_or("");
        if !l.starts_with("??")
            || std::fs::metadata(cwd.join(path))
                .map(|m| !m.is_file())
                .unwrap_or(true)
        {
            continue;
        }
        if let Some(text) = new_file_preview(cwd, path) {
            if !diff.is_empty() {
                diff.push('\n');
            }
            diff.push_str(&truncate_to_bytes(
                &text,
                4096,
                "\n[... preview truncated ...]",
            ));
        }
    }

    if !diff.trim().is_empty() {
        body.push_str("```diff\n");
        body.push_str(diff.trim_end());
        body.push_str("\n```\n");
    }

    if body.len() > DIFF_SECTION_MAX_BYTES {
        let marker = format!("\n[... truncated, {} bytes total ...]\n", body.len());
        let keep = DIFF_SECTION_MAX_BYTES.saturating_sub(marker.len());
        let mut end = keep;
        while end > 0 && !body.is_char_boundary(end) {
            end -= 1;
        }
        body = format!("{}{}", &body[..end], marker);
    }
    body
}

/// Remove reasoning-tag spillover (`<thinking>`/`<think>`, `<reasoning>`/
/// `<reasoning_content>` blocks and their closers, plus stray openers) from
/// the final text. Matching is byte-based so indices stay valid in the
/// original string.
pub fn sanitize_final_text(text: &str) -> String {
    static PATTERNS: &[(&str, &str)] = &[
        ("<thinking>", "</thinking>"),
        ("<think>", "</think>"),
        ("<reasoning_content>", "</reasoning_content>"),
        ("<reasoning>", "</reasoning>"),
    ];
    let mut out = text.to_string();
    // Repeat until a pass removes nothing: stripping one pattern can expose
    // a nested opener of another.
    loop {
        let mut removed = false;
        for (open, close) in PATTERNS {
            let ob = open.as_bytes();
            let cb = close.as_bytes();
            let hay = out.as_bytes();
            if let Some(rel) = find_sub(hay, ob, 0) {
                let end = match find_sub(hay, cb, rel) {
                    Some(c) => c + cb.len(),
                    // Unclosed opener: drop the tag itself, keep the body.
                    None => rel + ob.len(),
                };
                out.replace_range(rel..end, "");
                removed = true;
                break;
            }
        }
        if !removed {
            break;
        }
    }
    out.trim().to_string()
}

fn find_sub(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.len() > hay.len().saturating_sub(from) {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| from + p)
}

/// Format a completed task's return: sanitized final text, then the
/// workspace-diff and command sections when non-empty. Single formatter for
/// both the sync `castor_coworker` completion and `castor_task(wait)`.
pub fn format_completion(final_text: &str, diff_section: &str, commands_section: &str) -> String {
    let mut out = sanitize_final_text(final_text);
    for section in [diff_section, commands_section] {
        let s = section.trim();
        if !s.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(s);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn git_ok(dir: &Path, args: &[&str]) {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .expect("git available");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// Init a repo with one committed file; the guard keeps the temp dir
    /// alive for the test's duration.
    fn init_repo() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path().to_path_buf();
        git_ok(&root, &["init", "-q"]);
        git_ok(&root, &["config", "user.email", "t@t"]);
        git_ok(&root, &["config", "user.name", "t"]);
        std::fs::write(root.join("base.txt"), "base\n").unwrap();
        git_ok(&root, &["add", "base.txt"]);
        git_ok(&root, &["commit", "-qm", "init"]);
        (dir, root)
    }

    #[test]
    fn baseline_captures_untracked_and_skips_cache_dirs() {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path();
        git_ok(root, &["init", "-q"]);
        std::fs::create_dir_all(root.join("__pycache__")).unwrap();
        std::fs::write(root.join("__pycache__").join("x.pyc"), "").unwrap();
        std::fs::write(root.join("new.txt"), "hi").unwrap();
        let b = Baseline::capture(root);
        assert!(b.repo);
        let untracked = b.untracked.unwrap();
        assert!(untracked.iter().any(|p| p == "new.txt"), "{untracked:?}");
        assert!(!untracked.iter().any(|p| p.contains("__pycache__")));
    }

    #[test]
    fn diff_section_renders_modified_new_and_excludes_cache() {
        let (_dir, root) = init_repo();
        let baseline = Baseline::capture(&root);
        std::fs::write(root.join("base.txt"), "changed\n").unwrap();
        std::fs::write(root.join("fresh.rs"), "fn main() {}\n").unwrap();
        std::fs::create_dir_all(root.join("node_modules").join("pkg")).unwrap();
        std::fs::write(root.join("node_modules").join("pkg").join("i.js"), "//").unwrap();

        let section = build_workspace_diff_section(&root, &baseline);
        assert!(section.starts_with("## Workspace Diff"));
        assert!(section.contains("-base.txt") || section.contains("base.txt"));
        assert!(section.contains("changed"));
        assert!(section.contains("fresh.rs"));
        assert!(section.contains("fn main()"));
        assert!(
            !section.contains("node_modules"),
            "cache dirs must be excluded"
        );
    }

    #[test]
    fn read_only_task_omits_diff_section() {
        let (_dir, root) = init_repo();
        let baseline = Baseline::capture(&root);
        assert!(build_workspace_diff_section(&root, &baseline).is_empty());
    }

    #[test]
    fn non_repo_workspace_yields_empty_diff_without_error() {
        let dir = tempfile::tempdir().unwrap();
        let baseline = Baseline::capture(dir.path());
        // Not a repo: baseline says so and the diff section stays empty.
        assert!(!baseline.repo);
        assert!(build_workspace_diff_section(dir.path(), &baseline).is_empty());
    }

    #[test]
    fn diff_section_respects_byte_cap_with_marker() {
        let (_dir, root) = init_repo();
        let baseline = Baseline::capture(&root);
        // Enough new text files that the accumulated no-index previews push
        // the section past the 12 KiB cap; truncation must keep the total
        // within the cap and carry an explicit byte-total marker.
        for i in 0..12 {
            let body = format!("line {i}\n").repeat(600);
            std::fs::write(root.join(format!("f{i:02}.txt")), body).unwrap();
        }
        let section = build_workspace_diff_section(&root, &baseline);
        assert!(
            section.len() <= DIFF_SECTION_MAX_BYTES,
            "len {}",
            section.len()
        );
        assert!(section.contains("[... truncated,"), "{section}");
        assert!(section.contains("bytes total"), "{section}");
    }

    #[test]
    fn truncate_helpers_respect_char_boundaries() {
        let s = "é".repeat(100); // 2 bytes per char
        let t = truncate_to_bytes(&s, 51, "…");
        assert!(t.len() <= 51);
        assert!(t.ends_with('…'));
        let t2 = truncate_to_chars(&s, 10, "…");
        assert_eq!(t2.chars().count(), 10);
    }

    #[test]
    fn sanitize_strips_reasoning_spillover() {
        let s = "answer\n<thinking>secret plans</thinking>\nmore\n<reasoning>u</reasoning>";
        let out = sanitize_final_text(s);
        assert_eq!(out, "answer\n\nmore");
        assert!(!out.contains("secret"));
    }

    #[test]
    fn commands_section_omitted_when_empty_and_capped_when_large() {
        assert!(format_commands_section(&[]).is_empty());
        let entries: Vec<CommandEntry> = (0..6)
            .map(|i| CommandEntry {
                snippet: format!("cargo test --package crate_{i}"),
                status: "ok".into(),
                failed: false,
                tail: "y".repeat(600),
            })
            .collect();
        let s = format_commands_section(&entries);
        assert!(s.starts_with("## Commands Executed"));
        assert!(s.len() <= LEDGER_SECTION_MAX_BYTES, "len {}", s.len());
    }

    #[test]
    fn collect_commands_reads_ledger_and_caps() {
        let dir = tempfile::tempdir().unwrap();
        let state = crate::state::StateDir::new(dir.path().join("state"));
        let sess = state.sessions().join("s1");
        std::fs::create_dir_all(&sess).unwrap();
        let mut lines = Vec::new();
        for i in 0..8 {
            lines.push(format!(
                "{{\"type\":\"dispatch\",\"tool_calls\":[{{\"id\":\"c{i}\",\"name\":\"bash\",\"arguments\":\"{{\\\"command\\\":\\\"echo hi {i}\\\"}}\"}}]}}"
            ));
            lines.push(format!(
                "{{\"type\":\"tool_result\",\"tool_call_id\":\"c{i}\",\"name\":\"bash\",\"is_error\":{},\"output\":\"out {i}\"}}",
                i == 3
            ));
        }
        std::fs::write(sess.join("events.jsonl"), lines.join("\n")).unwrap();
        let entries = collect_commands(&state, "s1", Some("echo hi 3"));
        assert_eq!(entries.len(), LEDGER_MAX_COMMANDS, "last 6 kept");
        assert!(entries.iter().all(|e| !e.failed || !e.tail.is_empty()));
        // The failed call keeps its tail even when not last.
        let failed = entries.iter().find(|e| e.failed).expect("failed kept");
        assert!(failed.tail.contains("out 3"));
        assert!(entries.last().unwrap().tail.contains("out 7"));
    }
}
