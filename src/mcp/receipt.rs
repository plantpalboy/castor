//! Deterministic Ground-Truth Receipt for completed coworker tasks.
//!
//! Zero-LLM: a baseline git snapshot is captured before dispatch, the
//! executed-command ledger is read from the session event ledger after the
//! session, and completion appends a bounded `## Workspace Diff` and
//! `## Commands Executed` receipt to the worker's final text. Read-only
//! tasks (no workspace changes) omit the diff section entirely.

use std::path::{Component, Path, PathBuf};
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
/// untracked set scoped to `cwd`'s subtree (`-- .`). `None` (or
/// `untracked == None`) means "skip git cleanly".
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Baseline {
    /// `Some` only when git is available and `cwd` sits inside a repo.
    pub repo: bool,
    /// Baseline untracked paths (git-toplevel-relative, scoped to `cwd`'s
    /// subtree); `None` when unavailable. Porcelain v1 paths are
    /// toplevel-relative even when `git -C <subdir>` is run, so these must
    /// be resolved against the repo toplevel, never against `cwd`.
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
            .args(["status", "--porcelain", "--untracked-files=all", "--", "."])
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

/// The git toplevel containing `cwd`, or `None` when `cwd` is not inside a
/// work tree. Porcelain paths and `git diff` headers are toplevel-relative,
/// so callers resolve them against this root, never against `cwd` itself.
fn repo_toplevel(cwd: &Path) -> Option<PathBuf> {
    let out = git(cwd, &["rev-parse", "--show-toplevel"])?;
    let trimmed = out.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(PathBuf::from(trimmed))
    }
}

/// Whether `rel` is a safe, repo-relative path: relative, with no `..`
/// component. Guards every `toplevel.join(rel)` on git-supplied paths so a
/// malformed or hostile porcelain entry can never escape the repo root.
fn is_safe_repo_relative(rel: &str) -> bool {
    let p = Path::new(rel);
    !p.is_absolute() && !p.components().any(|c| matches!(c, Component::ParentDir))
}

/// Bounded unified diff of one newly created text file (`/dev/null` vs the
/// file), with the noisy `diff --git`/`index` headers stripped. `None` for
/// binary or non-UTF-8 content. `rel` is toplevel-relative (see
/// [`Baseline::untracked`]), so it is resolved against `toplevel`, not
/// against a subdirectory `cwd`.
fn new_file_preview(toplevel: &Path, rel: &str) -> Option<String> {
    if !is_safe_repo_relative(rel) {
        return None;
    }
    let bytes = std::fs::read(toplevel.join(rel)).ok()?;
    if bytes.contains(&0) || String::from_utf8(bytes).is_err() {
        return None;
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(toplevel)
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
    /// Up to 6 unique diagnostic lines (ERROR/Traceback/FAILED/
    /// AssertionError/RuntimeError/panicked) found anywhere in the full
    /// captured output — surfaced even for calls that exited cleanly.
    pub diagnostics: Vec<String>,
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
        // Diagnostics are scanned over the FULL captured output so hidden
        // ERROR/Traceback lines surface even when the call exited cleanly
        // (is_error == false) and outside the tail window.
        let diagnostics = collect_diagnostics(output, &tail);
        entries.push(CommandEntry {
            snippet: truncate_to_chars(snippet.trim(), LEDGER_MAX_SNIPPET_CHARS, "…"),
            status,
            failed,
            tail,
            diagnostics,
        });
    }
    if entries.len() > LEDGER_MAX_COMMANDS {
        entries.drain(..entries.len() - LEDGER_MAX_COMMANDS);
    }
    entries
}

/// Markers of embedded diagnostics: an exited-cleanly `bash`/`execute` call
/// can still carry swallowed errors in its full output (a failing assertion
/// inside a passing wrapper, a logged exception, a panic recovered by the
/// harness). Matching is case-sensitive to keep false positives down.
const DIAGNOSTIC_MARKERS: [&str; 6] = [
    "ERROR",
    "Traceback",
    "FAILED",
    "AssertionError",
    "RuntimeError",
    "panicked at",
];

/// Diagnostic-line cap per command and the per-line render cap.
const DIAGNOSTIC_MAX_LINES: usize = 6;
const DIAGNOSTIC_MAX_LINE_CHARS: usize = 160;

/// Up to `DIAGNOSTIC_MAX_LINES` unique diagnostic lines from `output` that
/// are not already visible in `tail` (each rendered to <= 160 chars).
fn collect_diagnostics(output: &str, tail: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in output.lines() {
        let t = line.trim();
        if t.is_empty()
            || !DIAGNOSTIC_MARKERS.iter().any(|m| t.contains(m))
            || tail.contains(t)
            || out.iter().any(|e| e == t)
        {
            continue;
        }
        out.push(truncate_to_chars(t, DIAGNOSTIC_MAX_LINE_CHARS, "…"));
        if out.len() == DIAGNOSTIC_MAX_LINES {
            break;
        }
    }
    out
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
        if !e.diagnostics.is_empty() {
            out.push_str("  diagnostics:\n");
            for d in &e.diagnostics {
                out.push_str(&format!("  - {d}\n"));
            }
        }
    }
    if out.len() > LEDGER_SECTION_MAX_BYTES {
        out = truncate_to_bytes(&out, LEDGER_SECTION_MAX_BYTES, "\n[... truncated ...]");
    }
    out
}

/// Build the `## Workspace Diff` section for a completed task in the git repo
/// containing `cwd`, compared against the pre-dispatch baseline. The status
/// and `diff HEAD` queries are scoped to `cwd`'s subtree (`-- .`), so when
/// `cwd` is a nested subdirectory of a repo, unrelated sibling changes are
/// excluded; when `cwd` is the repo root, `-- .` is a no-op. Returns an
/// empty string only when the `cwd` subtree is genuinely read-only — no
/// tracked changes and no new untracked files — or git is unavailable, so
/// zero tokens are spent on the section. A follow-up or correction slice
/// over an already dirty `cwd` subtree still reports the ground-truth
/// `git diff HEAD -- .` state so the orchestrator can verify what remains
/// modified after any edit or revert.
pub fn build_workspace_diff_section(cwd: &Path, baseline: &Baseline) -> String {
    if !baseline.repo {
        return String::new();
    }
    let status = match git(
        cwd,
        &["status", "--porcelain", "--untracked-files=all", "--", "."],
    ) {
        Some(s) => s,
        None => return String::new(),
    };
    // Porcelain paths are toplevel-relative even for a subdirectory `cwd`
    // (verified empirically), so resolve every path below against the
    // toplevel — never `cwd.join(path)`, which would double-join a
    // subdirectory. Fall back to `cwd` only if the toplevel probe fails
    // (status just succeeded, so this is defensive).
    let toplevel = repo_toplevel(cwd).unwrap_or_else(|| cwd.to_path_buf());
    // Changed set = current status minus the pristine baseline snapshot:
    // files this task touched that were not already dirty/untracked at
    // dispatch. New untracked files (outside cache dirs) count even when the
    // task did not create them, so a fresh file is never invisible.
    let changed: Vec<String> = status
        .lines()
        .filter(|l| !is_cache_path(&toplevel.join(l.get(3..).unwrap_or(""))))
        .filter(|l| {
            !baseline
                .untracked
                .as_deref()
                .is_some_and(|b| b.iter().any(|u| u == l.get(3..).unwrap_or("")))
        })
        .map(|l| l.to_string())
        .collect();
    // Ground truth of the `cwd` subtree: tracked changes against HEAD
    // (not just this task's own writes) plus any new untracked file. This is
    // what makes a follow-up slice over an already-dirty subtree still
    // report the real state; the section is omitted only when BOTH are
    // empty (genuinely read-only).
    let head_diff = git(
        cwd,
        &[
            "--no-pager",
            "diff",
            "--no-color",
            "--no-ext-diff",
            "HEAD",
            "--",
            ".",
        ],
    )
    .unwrap_or_default();
    let has_new_untracked = changed.iter().any(|l| l.starts_with("??"));
    if head_diff.trim().is_empty() && !has_new_untracked {
        return String::new();
    }

    let mut body = String::from("## Workspace Diff\n```\n");
    // Compact filtered status (cap the line count; the diff carries detail).
    // When nothing new changed but the tree carries pre-existing tracked
    // diffs, list the full tracked-change set instead of an empty list.
    const STATUS_LINE_CAP: usize = 40;
    let status_lines: Vec<&str> = if changed.is_empty() && !head_diff.trim().is_empty() {
        status
            .lines()
            .filter(|l| !is_cache_path(&toplevel.join(l.get(3..).unwrap_or(""))))
            .collect()
    } else {
        changed.iter().map(String::as_str).collect()
    };
    for (i, l) in status_lines.iter().enumerate() {
        if i >= STATUS_LINE_CAP {
            body.push_str(&format!(
                "... ({} more changed paths)\n",
                status_lines.len() - i
            ));
            break;
        }
        body.push_str(l);
        body.push('\n');
    }
    body.push_str("```\n\n");

    // Tracked-file diff: the ground-truth worktree-vs-HEAD diff (covers
    // staged and unstaged changes in one pass, and pre-existing changes the
    // baseline could not know about).
    let mut diff = head_diff;
    // No-index preview of each newly created untracked text file. `path` is
    // toplevel-relative, so resolve it against `toplevel` (never `cwd`)
    // and refuse `..`-escaping entries outright.
    for l in &changed {
        let path = l.get(3..).unwrap_or("");
        if !l.starts_with("??")
            || !is_safe_repo_relative(path)
            || std::fs::metadata(toplevel.join(path))
                .map(|m| !m.is_file())
                .unwrap_or(true)
        {
            continue;
        }
        if let Some(text) = new_file_preview(&toplevel, path) {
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
/// both the sync `castor_coworker` completion and the HTTP long-poll wait
/// endpoint.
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

    /// From a nested `cwd` inside a git repo, the baseline and the diff
    /// section are scoped to the `cwd` subtree (`-- .`): a dirty sibling
    /// must be invisible, while a modified tracked file and a new untracked
    /// file inside the subdir must be reported. Porcelain paths are
    /// toplevel-relative, so the new-file preview must resolve against the
    /// repo toplevel, not `cwd` (a `cwd.join(path)` would double-join).
    #[test]
    fn diff_section_from_subdir_excludes_siblings_and_previews_new_files() {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path().to_path_buf();
        git_ok(&root, &["init", "-q"]);
        git_ok(&root, &["config", "user.email", "t@t"]);
        git_ok(&root, &["config", "user.name", "t"]);
        std::fs::write(root.join("sibling.txt"), "sibling v1\n").unwrap();
        let sub = root.join("a").join("b").join("task1");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("tracked.txt"), "v1\n").unwrap();
        git_ok(&root, &["add", "sibling.txt", "a/b/task1/tracked.txt"]);
        git_ok(&root, &["commit", "-qm", "init"]);

        let baseline = Baseline::capture(&sub);
        assert!(baseline.repo);
        assert_eq!(baseline.untracked.as_deref(), Some(&[][..]));

        // Dirty only the sibling: the subdir section stays empty.
        std::fs::write(root.join("sibling.txt"), "sibling v2\n").unwrap();
        std::fs::write(root.join("sibling_new.txt"), "sib\n").unwrap();
        assert!(
            build_workspace_diff_section(&sub, &baseline).is_empty(),
            "sibling dirt must not leak into a subdir receipt"
        );

        // Change inside the subdir: reported, sibling still excluded.
        std::fs::write(sub.join("tracked.txt"), "v2\n").unwrap();
        std::fs::write(sub.join("new.txt"), "fn sub_new() {}\n").unwrap();
        let section = build_workspace_diff_section(&sub, &baseline);
        assert!(section.starts_with("## Workspace Diff"), "{section}");
        assert!(
            section.contains("-v1") && section.contains("+v2"),
            "{section}"
        );
        assert!(section.contains("a/b/task1/new.txt"), "{section}");
        assert!(
            section.contains("fn sub_new()"),
            "new-file preview must resolve against the toplevel: {section}"
        );
        assert!(
            !section.contains("sibling"),
            "sibling must not appear in a subdir receipt: {section}"
        );

        // Baseline from the subdir stores toplevel-relative paths.
        let baseline2 = Baseline::capture(&sub);
        let untracked = baseline2.untracked.unwrap();
        assert!(
            untracked.iter().any(|p| p == "a/b/task1/new.txt"),
            "porcelain paths are toplevel-relative: {untracked:?}"
        );
        assert!(
            !untracked.iter().any(|p| p.contains("sibling")),
            "baseline must be scoped to the subdir: {untracked:?}"
        );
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
                diagnostics: Vec::new(),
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

    #[test]
    fn followup_slice_over_dirty_repo_still_reports_head_diff() {
        // A follow-up/correction slice dispatches into a repo that was
        // ALREADY dirty before its baseline was captured: the task itself
        // changed nothing, yet the receipt must still carry the ground-truth
        // `git diff HEAD` so the orchestrator can verify what remains
        // modified after any edit or revert.
        let (_dir, root) = init_repo();
        std::fs::write(root.join("base.txt"), "pre-existing change\n").unwrap();
        let baseline = Baseline::capture(&root);
        // No new writes after the baseline: still not read-only.
        let section = build_workspace_diff_section(&root, &baseline);
        assert!(
            section.starts_with("## Workspace Diff"),
            "dirty-tree follow-up must render: {section}"
        );
        assert!(section.contains("pre-existing change"), "{section}");
        assert!(section.contains("base.txt"), "{section}");
    }

    #[test]
    fn diagnostics_surface_from_clean_exit_output() {
        let dir = tempfile::tempdir().unwrap();
        let state = crate::state::StateDir::new(dir.path().join("state"));
        let sess = state.sessions().join("s1");
        std::fs::create_dir_all(&sess).unwrap();
        // Exit-0 command whose long stdout hides an ERROR line and a
        // Traceback in the middle (outside any tail window).
        let mut output = String::new();
        for i in 0..80 {
            output.push_str(&format!("noise line {i}\n"));
        }
        output.push_str("ERROR: connection refused upstream\n");
        for i in 0..80 {
            output.push_str(&format!("more noise {i}\n"));
        }
        output.push_str("Traceback (most recent call last):\n");
        output.push_str("RuntimeError: boom\n");
        let escaped = serde_json::to_string(&output).unwrap();
        std::fs::write(
            sess.join("events.jsonl"),
            format!(
                "{{\"type\":\"dispatch\",\"tool_calls\":[{{\"id\":\"c0\",\"name\":\"bash\",\"arguments\":\"{{\\\"command\\\":\\\"make test\\\"}}\"}}]}}\n{{\"type\":\"tool_result\",\"tool_call_id\":\"c0\",\"name\":\"bash\",\"is_error\":false,\"output\":{escaped}}}\n"
            ),
        )
        .unwrap();
        let entries = collect_commands(&state, "s1", None);
        assert_eq!(entries.len(), 1);
        let e = &entries[0];
        assert!(!e.failed, "command exited cleanly");
        assert!(
            e.diagnostics
                .iter()
                .any(|d| d.contains("ERROR: connection refused")),
            "{:#?}",
            e.diagnostics
        );
        assert!(
            e.diagnostics.iter().any(|d| d.contains("Traceback")),
            "{:#?}",
            e.diagnostics
        );
        assert!(
            e.diagnostics
                .iter()
                .any(|d| d.contains("RuntimeError: boom")),
            "{:#?}",
            e.diagnostics
        );
        // The rendered section carries the diagnostics block within the cap.
        let section = format_commands_section(&entries);
        assert!(section.contains("diagnostics:"), "{section}");
        assert!(section.len() <= LEDGER_SECTION_MAX_BYTES);
    }

    #[test]
    fn diagnostics_dedupe_and_cap_at_six_lines() {
        let output = (0..10)
            .map(|i| format!("ERROR: repeated failure {i}\n"))
            .collect::<String>();
        let got = collect_diagnostics(&output, "");
        assert_eq!(got.len(), DIAGNOSTIC_MAX_LINES);
        // Lines already visible in the tail are not repeated, so the cap
        // is consumed by the next distinct lines instead.
        let tail = "ERROR: repeated failure 3".to_string();
        let got = collect_diagnostics(&output, &tail);
        assert!(!got.iter().any(|d| d == "ERROR: repeated failure 3"));
        assert_eq!(got.len(), DIAGNOSTIC_MAX_LINES);
        assert!(got.iter().all(|d| d != "ERROR: repeated failure 3"));
    }
}
