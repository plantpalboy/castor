//! Filesystem tools on the runner's `ToolExecutor` surface.
//!
//! Tools: `read_file`, `write_file`, `edit_file`, `list_dir`, `search_code`.
//! All paths flow through the sandbox layers in [`super::sandbox`].

use std::fs;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde_json::Value;
use thiserror::Error;

use crate::runner::{ToolError, ToolExecutor, ToolOutcome};

use super::sandbox::{self, AccessClass, SandboxError, SandboxPolicy};

use base64::prelude::*;

#[derive(Debug, Error)]
pub enum FsError {
    #[error("{0}")]
    Sandbox(#[from] SandboxError),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    InvalidArgs(String),
    #[error("{0}")]
    EditError(String),
}

/// Standard RFC 4648 base64 encoder for image data URLs.
pub fn base64_encode(data: &[u8]) -> String {
    BASE64_STANDARD.encode(data)
}

/// Default line window when `end_line` is omitted: 300 lines.
pub const DEFAULT_READ_WINDOW_LINES: usize = 300;
/// Per-line character cap inside the numbered read window.
pub const MAX_READ_LINE_CHARS: usize = 2000;

/// Numbered read-window byte budget (header + numbered lines). Kept well
/// below the tool spill threshold (`crate::runner::skeleton::SPILL_THRESHOLD_BYTES`,
/// 16 KiB) so a `read_file` output can never be the trigger for a
/// middle-deleting spill.
pub const MAX_READ_OUTPUT_BYTES: usize = 10_240;
/// Hard ceiling for `read_file` output *including* the AST outline appended
/// under the `ast` feature (the header, the numbered window, and the outline
/// together must stay at or below this budget — zero-spill invariant).
pub const MAX_TOTAL_READ_BYTES: usize = 12_288;

/// Append `outline` to `out` while keeping the combined output at or below
/// [`MAX_TOTAL_READ_BYTES`] (strictly below the tool spill threshold).
/// Truncates trailing outline item lines if needed, or omits the outline when
/// even the header and truncation footer cannot fit.
#[cfg(feature = "ast")]
fn append_outline_within_budget(out: &mut String, outline: &str) {
    let remaining = MAX_TOTAL_READ_BYTES.saturating_sub(out.len());
    if remaining == 0 {
        return;
    }
    if outline.len() <= remaining {
        out.push_str(outline);
        return;
    }
    let Some((header, body_with_close)) = outline.split_once(":\n") else {
        return;
    };
    let header_prefix = format!("{header}:\n");
    let footer = "\n  ... (outline truncated to fit byte budget)\n]";
    if header_prefix.len() + footer.len() > remaining {
        return;
    }
    let body = body_with_close
        .strip_suffix("\n]")
        .unwrap_or(body_with_close);
    let mut built = header_prefix;
    let mut items_added = 0usize;
    for line in body.lines() {
        let sep = usize::from(items_added > 0);
        if built.len() + sep + line.len() + footer.len() > remaining {
            break;
        }
        if sep == 1 {
            built.push('\n');
        }
        built.push_str(line);
        items_added += 1;
    }
    if items_added == 0 {
        return;
    }
    built.push_str(footer);
    out.push_str(&built);
}

/// Search context shared by the two `fallback_search` passes: the query, a
/// pre-folded ASCII lowercase form used by the case-insensitive pass (empty
/// on the exact-case pass), the result cap, and the base directory from
/// which match prefixes are computed.
#[derive(Clone)]
struct SearchCtx {
    query: String,
    lowered: String,
    case_insensitive: bool,
    max_results: usize,
    base: PathBuf,
}

impl SearchCtx {
    /// Exact-case context for a query.
    fn exact(query: &str, max_results: usize, base: &Path) -> Self {
        Self {
            query: query.to_string(),
            lowered: String::new(),
            case_insensitive: false,
            max_results,
            base: base.to_path_buf(),
        }
    }

    /// ASCII case-insensitive context for a query.
    fn case_insensitive(query: &str, max_results: usize, base: &Path) -> Self {
        Self {
            query: query.to_string(),
            lowered: query.to_ascii_lowercase(),
            case_insensitive: true,
            max_results,
            base: base.to_path_buf(),
        }
    }
}

/// Accumulated results of a search walk: the matched lines (sorted
/// deterministically before truncation by the caller) and the files skipped
/// along the way (oversized `>= 500 KB` files and non-UTF8 files that could
/// not be read as text).
#[derive(Default)]
struct WalkOut {
    matches: Vec<String>,
    skipped: Vec<String>,
}

/// The filesystem tool executor. Cheaply [`Clone`]able because both fields are
/// value types: [`SandboxPolicy`] is a plain data holder (root lists + an
/// `AccessClass`), and the resolution base is an `Option<PathBuf>`. Cloning is
/// what lets [`super::CompositeExecutor::with_cwd`] hand a re-baselined copy to
/// the executor without touching the caller's.
#[derive(Clone)]
pub struct FsExecutor {
    policy: SandboxPolicy,
    /// Relative-path resolution base (the active task cwd). `None` = the
    /// workspace root (the policy's primary write root).
    base: Option<PathBuf>,
}

impl FsExecutor {
    /// Construct with the tight single-root policy (workspace only). This is
    /// what the eval replay runner uses, where only the workspace may be
    /// touched.
    pub fn new(root: &Path) -> Result<Self, FsError> {
        let policy = SandboxPolicy::workspace_only(root);
        Ok(Self { policy, base: None })
    }

    /// Construct with an explicit [`SandboxPolicy`] (e.g. the production policy
    /// built by [`crate::tools::CompositeExecutor::with_config`], which adds the
    /// read-only state dir and, on Linux, the system read roots).
    pub fn with_policy(policy: SandboxPolicy) -> Self {
        Self { policy, base: None }
    }

    /// Set the base directory against which *relative* paths are resolved (the
    /// active task's working directory). Absolute paths are unaffected and are
    /// still containment-checked against the policy's roots. A base that is
    /// outside the allowed roots makes any relative path it resolves to fall
    /// out of the sandbox, so a caller that needs the base to be an allowed
    /// location must validate it separately.
    pub fn with_base(mut self, base: Option<PathBuf>) -> Self {
        self.base = base;
        self
    }

    /// Access the underlying [`SandboxPolicy`] (used by the filesystem and
    /// shell executors to validate paths).
    pub fn policy(&self) -> &SandboxPolicy {
        &self.policy
    }

    /// The base directory for relative-path resolution and relative display:
    /// the active task cwd when one is set, otherwise the primary write root
    /// (the workspace).
    fn root(&self) -> &Path {
        self.base.as_deref().unwrap_or_else(|| {
            self.policy
                .write_roots()
                .first()
                .map(|p| p.as_path())
                .unwrap_or_else(|| Path::new("."))
        })
    }

    /// Resolve `input` for a **read** operation (RW ∪ RO roots allowed).
    fn resolve_read(&self, input: &str) -> Result<PathBuf, FsError> {
        self.resolve_with(input, AccessClass::ReadOnly)
    }

    /// Resolve `input` for a **write** operation (RW roots only).
    fn resolve_write(&self, input: &str) -> Result<PathBuf, FsError> {
        self.resolve_with(input, AccessClass::ReadWrite)
    }

    fn resolve_with(&self, input: &str, required: AccessClass) -> Result<PathBuf, FsError> {
        let resolved = self.policy.resolve_with_base(input, self.base.as_deref())?;
        let ok = match required {
            AccessClass::ReadWrite => resolved.class == AccessClass::ReadWrite,
            AccessClass::ReadOnly => resolved.permits_read(),
            AccessClass::Deny => false,
        };
        if !ok {
            return Err(SandboxError::PathEscape(format!(
                "PathEscapeError: Access denied. Path '{}' is read-only and does not permit this operation.{}",
                input,
                sandbox::BINDING_DENIAL_DIRECTIVE
            ))
            .into());
        }
        Ok(resolved.path)
    }

    fn read_file(
        &self,
        path: &str,
        start_line: usize,
        end_line: Option<usize>,
    ) -> Result<String, FsError> {
        let resolved = self.resolve_read(path)?;
        if !resolved.exists() {
            return Err(FsError::InvalidArgs(format!("File not found: {path}")));
        }
        // Guard against non-regular files (FIFOs, sockets, device nodes): opening
        // one for reading would block a tokio worker thread on an unbounded
        // read. `symlink_metadata` inspects the path itself, so a symlink that
        // points at a regular file still passes (it is dereferenced by the reads
        // below) while a symlink to a FIFO is refused here instead of hanging.
        let meta = resolved.symlink_metadata()?;
        if !meta.file_type().is_file() {
            return Err(FsError::InvalidArgs(format!(
                "Cannot read non-regular file (FIFO, socket, or device): {path}"
            )));
        }
        let ext = resolved.extension().and_then(|e| e.to_str()).unwrap_or("");
        let is_pdf = ext.eq_ignore_ascii_case("pdf");
        let is_image = matches!(
            ext.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp"
        );
        let content = if is_pdf {
            let bytes = fs::read(&resolved)?;
            let pdf_res = super::web::extract_pdf_text(&bytes, None)
                .map_err(|e| FsError::InvalidArgs(format!("PDF parse error: {e}")))?;
            pdf_res.text
        } else if is_image {
            let bytes = fs::read(&resolved)?;
            if bytes.is_empty() {
                return Err(FsError::InvalidArgs(format!(
                    "Image file '{}' is empty (0 bytes)",
                    resolved.display()
                )));
            }
            const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
            if bytes.len() > MAX_IMAGE_BYTES {
                return Err(FsError::InvalidArgs(format!(
                    "Image file '{}' exceeds maximum allowed size ({} bytes > 20 MB ceiling)",
                    resolved.display(),
                    bytes.len()
                )));
            }
            let mime = match ext.to_ascii_lowercase().as_str() {
                "png" => "image/png",
                "jpg" | "jpeg" => "image/jpeg",
                "webp" => "image/webp",
                "gif" => "image/gif",
                "bmp" => "image/bmp",
                _ => "image/png",
            };
            let b64 = base64_encode(&bytes);
            return Ok(format!(
                "[IMAGE_ATTACHMENT:data:{mime};base64,{b64}:path:{}]\nSuccessfully loaded image file '{}' for visual inspection.",
                resolved.display(),
                resolved.display()
            ));
        } else {
            sandbox::check_binary(&resolved)?;
            fs::read_to_string(&resolved)?
        };
        let lines: Vec<&str> = content.split('\n').collect();
        let total = lines.len();
        let (raw_start, raw_end) = match end_line {
            Some(e) => {
                let s = start_line.max(1);
                let e = e.max(1);
                (s.min(e), s.max(e))
            }
            None => {
                let s = start_line.max(1);
                (
                    s,
                    s.saturating_add(DEFAULT_READ_WINDOW_LINES)
                        .saturating_sub(1),
                )
            }
        };
        let start = raw_start.saturating_sub(1).min(total);
        let end = raw_end.min(total).max(start);
        let slice = &lines[start..end];
        // Byte-budgeted read window: number lines in order, accumulating each
        // line's display width (line-number prefix + truncated content + one
        // separator byte) until the budget is reached. At least one line is
        // always included (a single line is capped at `MAX_READ_LINE_CHARS`, so
        // it can never blow the budget on its own). This guarantees `read_file`
        // output stays bounded, so a read can never be the trigger for a
        // middle-deleting spill (see `spill_tool_output`) — the tool now returns
        // a cleanly truncated window plus, under the `ast` feature, an outline
        // of the unread tail instead of a raw oversized blob.
        let mut numbered: Vec<String> = Vec::new();
        let mut acc: usize = 0;
        for (i, line) in slice.iter().enumerate() {
            let content = truncate_line(line, MAX_READ_LINE_CHARS);
            let n = format!("{}: {}", start + i + 1, content);
            let cost = n.len() + 1; // the trailing "\n" separator
            if !numbered.is_empty() && acc + cost > MAX_READ_OUTPUT_BYTES {
                break;
            }
            numbered.push(n);
            acc += cost;
        }
        let actual_end = start + numbered.len();
        let showing_start = if numbered.is_empty() {
            start
        } else {
            start + 1
        };
        let out = format!(
            "{} (total: {} lines, showing: {}-{})\n{}",
            resolved.display(),
            total,
            showing_start,
            actual_end,
            numbered.join("\n")
        );
        // When the `ast` feature is active and the read window stops short of
        // the end of the file, append a compact symbol outline of the unread
        // tail so a truncated read still surfaces the remaining top-level and
        // nested declarations as an index. Only code-language extensions have
        // a grammar behind the outline; prose and config formats (`.md`,
        // `.json`, …) produce nothing. The output is shadowed with a mutable
        // copy so the base binding stays immutable when the feature is off.
        #[cfg(feature = "ast")]
        let out = {
            let mut out = out;
            if !is_pdf
                && !is_image
                && actual_end < total
                && let Some(outline) =
                    crate::tools::ast::outline_after_line(&resolved, &content, actual_end + 1)
            {
                append_outline_within_budget(&mut out, &outline);
            }
            out
        };
        Ok(out)
    }

    fn write_file(&self, path: &str, content: &str, overwrite: bool) -> Result<String, FsError> {
        let resolved = self.resolve_write(path)?;
        if resolved == self.root() {
            return Err(FsError::InvalidArgs(format!(
                "Target path '{path}' resolves to the workspace root directory, not a file"
            )));
        }
        if resolved.exists() {
            let meta = fs::metadata(&resolved)?;
            if meta.is_dir() {
                return Err(FsError::InvalidArgs(format!(
                    "Target path '{path}' is an existing directory, cannot overwrite as file"
                )));
            }
            if !overwrite {
                return Err(FsError::InvalidArgs(format!(
                    "File already exists and overwrite is false: {path}"
                )));
            }
        }

        // AST gate: when the `ast` feature is enabled, parse the candidate
        // content in memory before committing it to disk. If the resolved
        // grammar flags an ERROR/UNDEFINED/MISSING node, the write is refused
        // and the file is not created or modified. Without the feature,
        // `write_file` performs a direct write.
        #[cfg(feature = "ast")]
        if let Err(e) = super::ast::validate_file_syntax(&resolved, content) {
            let detail = match e {
                super::ast::AstError::SyntaxFailure(detail) => detail,
                other => other.to_string(),
            };
            return Err(FsError::EditError(format!(
                "SyntaxValidationError: write introduces syntax errors in {path}. No write performed. {detail}"
            )));
        }

        self.atomic_write(&resolved, content)?;
        let lines = content.lines().count();
        Ok(format!(
            "Successfully wrote {} ({} lines)",
            resolved.display(),
            lines
        ))
    }

    fn render_diff_snippet(target: &str, replacement: &str) -> String {
        use similar::{ChangeTag, TextDiff};
        use std::fmt::Write;

        let diff = TextDiff::from_lines(target, replacement);
        let mut out = String::from("\n```diff\n");
        for (count, change) in diff.iter_all_changes().enumerate() {
            if count >= 12 {
                out.push_str("  ...\n");
                break;
            }
            let sign = match change.tag() {
                ChangeTag::Delete => "-",
                ChangeTag::Insert => "+",
                ChangeTag::Equal => " ",
            };
            let line = change.value().trim_end_matches(['\r', '\n']);
            let _ = writeln!(out, "{sign} {line}");
        }
        out.push_str("```");
        out
    }

    fn edit_file(
        &self,
        path: &str,
        target: &str,
        replacement: &str,
        replace_all: bool,
    ) -> Result<String, FsError> {
        if target.is_empty() {
            return Err(FsError::EditError("target_content cannot be empty".into()));
        }
        let resolved = self.resolve_write(path)?;
        if !resolved.exists() {
            return Err(FsError::InvalidArgs(format!(
                "File not found for edit: {path}"
            )));
        }
        let original = fs::read_to_string(&resolved)?;

        let crlf_target = target.replace("\r\n", "\n").replace('\n', "\r\n");
        let lf_target = target.replace("\r\n", "\n");

        let not_found_msg = |path: &str| {
            format!(
                "Target content not found in file: {path}. \
                 Verify the exact lines and relative indentation with read_file before retrying."
            )
        };

        // Tier 1: Exact substring match (including CRLF/LF variations)
        let exact_candidate = if original.contains(target) {
            Some((target.to_string(), line_ending_style(target)))
        } else if crlf_target != target && original.contains(&crlf_target) {
            Some((crlf_target, Some("crlf")))
        } else if lf_target != target && original.contains(&lf_target) {
            Some((lf_target, Some("lf")))
        } else {
            None
        };

        // Per-site effective (original-spelling, replacement-spelling) pairs in
        // document order. Tier 1 (exact substring) replaces every occurrence
        // with the same normalized replacement, so all sites share one pair.
        let (updated, count, effective_pairs) = if let Some((eff_target, local_style)) =
            exact_candidate
        {
            let matches: Vec<usize> = original
                .match_indices(&eff_target)
                .map(|(idx, _)| idx)
                .collect();
            let count = matches.len();
            if count == 0 {
                return Err(FsError::EditError(not_found_msg(path)));
            }
            if count > 1 && !replace_all {
                let candidate_lines: Vec<String> = matches
                    .iter()
                    .map(|idx| (original[..*idx].matches('\n').count() + 1).to_string())
                    .collect();
                return Err(FsError::EditError(format!(
                    "AmbiguousTargetError: target_content found {count} times in file: {path} (candidate lines: {}). \
                     Provide a longer unique target or pass replace_all: true. No write performed.",
                    candidate_lines.join(", ")
                )));
            }
            let effective_replacement = normalize_line_endings(replacement, local_style);
            let updated = if replace_all {
                original.replace(&eff_target, &effective_replacement)
            } else {
                original.replacen(&eff_target, &effective_replacement, 1)
            };
            (
                updated,
                count,
                vec![(eff_target.to_string(), effective_replacement)],
            )
        } else {
            // Tier 2 & Tier 3: Resilient line-based matching (trailing whitespace & relative indentation alignment)
            let target_lines: Vec<&str> = target.lines().collect();
            if target_lines.is_empty() {
                return Err(FsError::EditError("target_content cannot be empty".into()));
            }

            struct FileLine {
                line_no: usize,
                byte_start: usize,
                byte_end: usize,
                content: String,
            }
            let mut file_lines = Vec::new();
            let mut offset = 0;
            for (i, line) in original.split_inclusive('\n').enumerate() {
                let start = offset;
                let end = start + line.len();
                file_lines.push(FileLine {
                    line_no: i + 1,
                    byte_start: start,
                    byte_end: end,
                    content: line.to_string(),
                });
                offset = end;
            }
            if offset < original.len() {
                file_lines.push(FileLine {
                    line_no: file_lines.len() + 1,
                    byte_start: offset,
                    byte_end: original.len(),
                    content: original[offset..].to_string(),
                });
            }

            let k = target_lines.len();
            if file_lines.len() < k {
                return Err(FsError::EditError(not_found_msg(path)));
            }

            fn indent_to_spaces(s: &str) -> String {
                s.replace('\t', "    ")
            }

            fn compute_signature(lines: &[&str]) -> (usize, Vec<Option<(usize, String)>>) {
                let mut entries: Vec<Option<(usize, String)>> = Vec::with_capacity(lines.len());
                let mut non_empty_indents = Vec::new();

                for line in lines {
                    let trimmed = line.trim_end_matches(['\r', '\n', ' ', '\t']);
                    let content = trimmed.trim_start_matches([' ', '\t']);
                    if content.is_empty() {
                        entries.push(None);
                    } else {
                        let ws = &trimmed[..trimmed.len() - content.len()];
                        let ws_spaces = indent_to_spaces(ws);
                        let indent_len = ws_spaces.len();
                        non_empty_indents.push(indent_len);
                        entries.push(Some((indent_len, content.to_string())));
                    }
                }

                let min_indent = non_empty_indents.iter().copied().min().unwrap_or(0);
                let rel_sig = entries
                    .into_iter()
                    .map(|opt| {
                        opt.map(|(indent, content)| (indent.saturating_sub(min_indent), content))
                    })
                    .collect();
                (min_indent, rel_sig)
            }

            let (target_min_indent, target_sig) = compute_signature(&target_lines);

            struct MatchCandidate {
                start_line: usize,
                byte_start: usize,
                byte_end: usize,
                win_base_ws: String,
            }

            let mut candidates = Vec::new();

            for i in 0..=(file_lines.len() - k) {
                let window = &file_lines[i..i + k];
                let window_line_strs: Vec<&str> =
                    window.iter().map(|l| l.content.as_str()).collect();
                let (_, win_sig) = compute_signature(&window_line_strs);

                if win_sig == target_sig {
                    let first_non_empty_ws = window_line_strs
                        .iter()
                        .find(|l| {
                            !l.trim_end_matches(['\r', '\n', ' ', '\t'])
                                .trim_start_matches([' ', '\t'])
                                .is_empty()
                        })
                        .map(|l| {
                            let trimmed = l.trim_end_matches(['\r', '\n', ' ', '\t']);
                            let content = trimmed.trim_start_matches([' ', '\t']);
                            trimmed[..trimmed.len() - content.len()].to_string()
                        })
                        .unwrap_or_default();

                    candidates.push(MatchCandidate {
                        start_line: window[0].line_no,
                        byte_start: window[0].byte_start,
                        byte_end: window[k - 1].byte_end,
                        win_base_ws: first_non_empty_ws,
                    });
                }
            }

            if candidates.is_empty() {
                return Err(FsError::EditError(not_found_msg(path)));
            }

            if candidates.len() > 1 && !replace_all {
                let candidate_lines: Vec<String> = candidates
                    .iter()
                    .map(|c| c.start_line.to_string())
                    .collect();
                return Err(FsError::EditError(format!(
                    "AmbiguousTargetError: target_content found {} times in file: {path} (candidate lines: {}). \
                     Provide a longer unique target or pass replace_all: true. No write performed.",
                    candidates.len(),
                    candidate_lines.join(", ")
                )));
            }

            let target_first_ws = target_lines
                .iter()
                .find(|l| {
                    !l.trim_end_matches(['\r', '\n', ' ', '\t'])
                        .trim_start_matches([' ', '\t'])
                        .is_empty()
                })
                .map(|l| {
                    let trimmed = l.trim_end_matches(['\r', '\n', ' ', '\t']);
                    let content = trimmed.trim_start_matches([' ', '\t']);
                    trimmed[..trimmed.len() - content.len()].to_string()
                })
                .unwrap_or_default();

            let repl_lines: Vec<&str> = replacement.lines().collect();
            let target_has_crlf = original.contains("\r\n");
            let newline_sep = if target_has_crlf { "\r\n" } else { "\n" };

            fn reindent_replacement(
                repl_lines: &[&str],
                target_first_ws: &str,
                target_min_indent: usize,
                win_base_ws: &str,
                newline_sep: &str,
                trailing_newline: bool,
            ) -> String {
                let mut out_lines = Vec::new();
                for line in repl_lines {
                    let trimmed = line.trim_end_matches(['\r', '\n', ' ', '\t']);
                    let content = trimmed.trim_start_matches([' ', '\t']);
                    if content.is_empty() {
                        out_lines.push(String::new());
                    } else if !target_first_ws.is_empty() && line.starts_with(target_first_ws) {
                        let rel = &line[target_first_ws.len()..];
                        out_lines.push(format!(
                            "{}{}",
                            win_base_ws,
                            rel.trim_end_matches(['\r', '\n'])
                        ));
                    } else {
                        let ws = &trimmed[..trimmed.len() - content.len()];
                        let ws_spaces = indent_to_spaces(ws);
                        let rel_indent = ws_spaces.len().saturating_sub(target_min_indent);
                        let extra_spaces = " ".repeat(rel_indent);
                        out_lines.push(format!("{}{}{}", win_base_ws, extra_spaces, content));
                    }
                }
                if out_lines.is_empty() {
                    return String::new();
                }
                let mut res = out_lines.join(newline_sep);
                if trailing_newline {
                    res.push_str(newline_sep);
                }
                res
            }

            let count = candidates.len();
            let mut updated = original.to_string();
            // Every effective (original-spelling, replacement-spelling) pair
            // across ALL applied sites, in document order. For a
            // `replace_all` edit the diff snippet must represent every
            // replacement, not just the last one, so the snippet is rendered
            // per site when there is more than one.
            let mut effective_pairs: Vec<(String, String)> = Vec::new();

            for cand in candidates.iter().rev() {
                let cand_raw = &original[cand.byte_start..cand.byte_end];
                let trailing_newline = cand_raw.ends_with('\n');
                let reindented = reindent_replacement(
                    &repl_lines,
                    &target_first_ws,
                    target_min_indent,
                    &cand.win_base_ws,
                    newline_sep,
                    trailing_newline,
                );

                updated.replace_range(cand.byte_start..cand.byte_end, &reindented);
                effective_pairs.push((cand_raw.to_string(), reindented));
            }
            effective_pairs.reverse();

            (updated, count, effective_pairs)
        };

        // AST gate: when the `ast` feature is enabled, parse both the original
        // and the fully-rewritten content in memory before committing.
        //
        // - If the original is already clean, any introduced syntax error is
        //   rejected (the strict gate): a clean file must not get worse.
        // - If the original ALREADY has syntax errors, the edit is allowed only
        //   when it does not *increase* the error count (a fix, or a neutral
        //   non-worsening change is fine); an edit that adds MORE errors is
        //   rejected with a SyntaxValidationError. This lets already-broken
        //   files be incrementally repaired instead of being locked behind a
        //   full-file fix.
        //
        // Without the feature, `edit_file` performs the plain exact-substring
        // replacement only (no compile, no AST call).
        #[cfg(feature = "ast")]
        {
            let original_clean = super::ast::validate_file_syntax(&resolved, &original).is_ok();

            if original_clean {
                // Strict gate: a clean file must stay clean.
                if let Err(e) = super::ast::validate_file_syntax(&resolved, &updated) {
                    let detail = match e {
                        super::ast::AstError::SyntaxFailure(detail) => detail,
                        other => other.to_string(),
                    };
                    return Err(FsError::EditError(format!(
                        "SyntaxValidationError: replacement introduces syntax errors in {path}. No write performed. {detail}"
                    )));
                }
            } else if let Some(orig_errs) = super::ast::count_syntax_errors(&resolved, &original) {
                // The original is already broken. Count errors before and
                // after; allow the edit only if it does not make things worse.
                if let Some(new_errs) = super::ast::count_syntax_errors(&resolved, &updated)
                    && new_errs > orig_errs
                {
                    let detail = match super::ast::validate_file_syntax(&resolved, &updated) {
                        Err(e) => match e {
                            super::ast::AstError::SyntaxFailure(detail) => detail,
                            other => other.to_string(),
                        },
                        Ok(()) => {
                            "updated content has more syntax errors than the original".to_string()
                        }
                    };
                    return Err(FsError::EditError(format!(
                        "SyntaxValidationError: replacement worsens syntax errors in {path} (original {orig_errs} -> updated {new_errs}). No write performed. {detail}"
                    )));
                }
            }
        }

        self.atomic_write(&resolved, &updated)?;
        // Render one diff snippet per replacement site so a `replace_all`
        // edit's snippet accurately represents EVERY replacement (the old
        // behavior showed only the last effective target, hiding the other
        // sites). Sites are emitted in document order.
        use std::fmt::Write;
        let mut diff_snippet = String::from("\n```diff\n");
        for (i, (target, replacement)) in effective_pairs.iter().enumerate() {
            if effective_pairs.len() > 1 {
                let _ = writeln!(diff_snippet, "--- site {} ---", i + 1);
            }
            let snippet = Self::render_diff_snippet(target, replacement);
            // `render_diff_snippet` wraps the hunk in its own fence
            // (`\n```diff\n` ... `hunk````, no trailing newline); strip both
            // fences so multi-site output stays one block.
            let hunk = snippet
                .trim_start_matches('\n')
                .strip_prefix("```diff\n")
                .and_then(|s| s.strip_suffix("```"))
                .unwrap_or(&snippet);
            diff_snippet.push_str(hunk);
            // Ensure each site's hunk ends on its own line.
            if !diff_snippet.ends_with('\n') {
                diff_snippet.push('\n');
            }
        }
        diff_snippet.push_str("```\n");
        Ok(format!(
            "Replaced {} occurrence(s) in {}:{diff_snippet}",
            if replace_all { count } else { 1 },
            resolved.display()
        ))
    }

    fn list_dir(&self, path: &str, max_depth: usize) -> Result<String, FsError> {
        let resolved = self.resolve_read(path)?;
        if !resolved.exists() {
            return Err(FsError::InvalidArgs(format!("Directory not found: {path}")));
        }
        let meta = fs::metadata(&resolved)?;
        if !meta.is_dir() {
            return Err(FsError::InvalidArgs(format!(
                "Path is not a directory: {path}"
            )));
        }

        let mut items = Vec::new();
        let mut truncated = false;
        let mut partial = false;
        let max_items = 100;

        let walker = walkdir::WalkDir::new(&resolved)
            .min_depth(1)
            .max_depth(max_depth)
            .sort_by(|a, b| a.file_name().cmp(b.file_name()))
            .into_iter()
            .filter_entry(|e| {
                if e.depth() == 0 {
                    return true;
                }
                let name = e.file_name().to_string_lossy();
                !IGNORED_DIRS.contains(&name.as_ref())
            });

        for entry in walker {
            match entry {
                Ok(e) => {
                    if items.len() >= max_items {
                        truncated = true;
                        break;
                    }
                    let rel = e
                        .path()
                        .strip_prefix(&resolved)
                        .unwrap_or_else(|_| e.path());
                    let rel_str = rel.to_string_lossy().to_string();
                    let kind = if e.file_type().is_dir() {
                        "dir"
                    } else {
                        "file"
                    };
                    items.push((kind.to_string(), rel_str));
                }
                Err(_) => {
                    partial = true;
                }
            }
        }

        use std::fmt::Write;
        let mut out = format!("{} ({} items):\n", resolved.display(), items.len());
        for (kind, rel) in &items {
            let _ = writeln!(out, "  [{kind}] {rel}");
        }
        if truncated {
            out.push_str("  ... [list truncated: maximum 100 items reached; specify deeper path or lower max_depth]\n");
        }
        if partial {
            out.push_str("  [partial: some directories were unreadable]\n");
        }
        Ok(out)
    }

    fn search_code(&self, query: &str, path: &str, max_results: usize) -> Result<String, FsError> {
        let resolved = self.resolve_read(path)?;
        // When the caller passes a single file, do NOT widen the search to its
        // parent directory: `path` names exactly what should be searched, so
        // matches are constrained to that one file (sibling files are excluded).
        if resolved.is_file() {
            if self.is_inside_git_repo(&resolved) && !self.is_git_ignored(&resolved) {
                return self.git_grep_file(query, &resolved, max_results);
            }
            return self.search_single_file(query, &resolved, max_results);
        }
        let search_dir = resolved;

        if self.is_inside_git_repo(&search_dir) {
            // `git grep` only sees tracked files plus explicitly `--untracked`
            // ones, and its pathspec is resolved against the repo root. If the
            // search root lives inside a gitignored directory (e.g. a temp
            // workspace nested under `.scratch/`) or outside the workspace root
            // entirely (an allowed out-of-root read path, e.g. the state dir),
            // `git grep` would fail or silently return no results even though
            // the files exist on disk. Fall back to the filesystem walk, which
            // reads them directly.
            let inside_root = search_dir.starts_with(self.root());
            if !self.is_git_ignored(&search_dir) && inside_root {
                return self.git_grep(query, &search_dir, max_results);
            }
        }
        self.fallback_search(query, &search_dir, max_results)
    }

    /// Search a single file with `git grep` by passing its workspace-relative
    /// path as the pathspec, so only that file is searched.
    fn git_grep_file(
        &self,
        query: &str,
        file: &Path,
        max_results: usize,
    ) -> Result<String, FsError> {
        let rel = file.strip_prefix(self.root()).unwrap_or(file);
        let rel_str = rel.to_string_lossy().to_string();
        self.git_grep_with_pathspec(query, Some(&rel_str), max_results)
    }

    fn is_git_ignored(&self, dir: &Path) -> bool {
        let abs = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        let output = match std::process::Command::new("git")
            .args(["check-ignore", "-q", "--", abs.to_str().unwrap_or_default()])
            .current_dir(self.root())
            .output()
        {
            Ok(o) => o,
            Err(_) => return false,
        };
        output.status.success()
    }

    fn is_inside_git_repo(&self, dir: &Path) -> bool {
        let mut d = dir.to_path_buf();
        loop {
            if d.join(".git").exists() {
                return true;
            }
            match d.parent() {
                Some(p) if p != d => d = p.to_path_buf(),
                _ => return false,
            }
        }
    }

    fn git_grep(
        &self,
        query: &str,
        search_dir: &Path,
        max_results: usize,
    ) -> Result<String, FsError> {
        // Constrain the search to `search_dir` by passing its workspace-relative
        // path as the `git grep` pathspec.
        let rel = search_dir.strip_prefix(self.root()).unwrap_or(search_dir);
        let rel_str = rel.to_string_lossy().to_string();
        let pathspec = if rel_str.is_empty() || rel_str == "." {
            None
        } else {
            Some(rel_str.as_str())
        };
        self.git_grep_with_pathspec(query, pathspec, max_results)
    }

    /// Run `git grep` with an explicit pathspec (or `None` to search the whole
    /// worktree). Shared by the directory-based [`Self::git_grep`] and the
    /// single-file [`Self::git_grep_file`] entry points.
    ///
    /// The primary pass is exact-case (`-F`). When it matches nothing and the
    /// pattern contains ASCII letters, a case-insensitive second pass (`-i`)
    /// runs; its matches are returned with a `[No exact-case matches; showing
    /// case-insensitive matches:]` header so the caller can tell the two apart.
    fn git_grep_with_pathspec(
        &self,
        query: &str,
        pathspec: Option<&str>,
        max_results: usize,
    ) -> Result<String, FsError> {
        let mut args = vec!["grep", "-n", "-I", "-F", "--untracked", "-e", query];
        if let Some(ps) = pathspec {
            args.push("--");
            args.push(ps);
        }

        let output = std::process::Command::new("git")
            .args(&args)
            .current_dir(self.root())
            .output()?;

        if output.status.code() == Some(1) {
            // Exact-case miss. Fall back to a case-insensitive pass when the
            // pattern has any casing to vary.
            if pattern_is_ascii_alpha(query) {
                let mut ci_args = args.clone();
                let dash_e = ci_args.iter().position(|a| *a == "-e").unwrap();
                ci_args.insert(dash_e, "-i");
                let ci_output = std::process::Command::new("git")
                    .args(&ci_args)
                    .current_dir(self.root())
                    .output()?;
                if ci_output.status.code() != Some(1) && ci_output.status.success() {
                    let ci_stdout = String::from_utf8_lossy(&ci_output.stdout);
                    if !ci_stdout.trim().is_empty() {
                        return Ok(format!(
                            "[No exact-case matches; showing case-insensitive matches:]\n{}",
                            self.format_git_grep_output(&ci_stdout, query, max_results)
                        ));
                    }
                }
            }
            return Ok("No matches found.".into());
        }
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(FsError::InvalidArgs(format!("git grep failed: {stderr}")));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(self.format_git_grep_output(&stdout, query, max_results))
    }

    /// Deterministically format raw `git grep` output: lexicographically
    /// sorted lines (multi-threaded `git grep` emits matches in a
    /// non-deterministic order; sorting before truncation keeps the first
    /// `max_results` matches stable across repeated invocations), per-line
    /// truncation, and a trailing count header.
    fn format_git_grep_output(&self, stdout: &str, query: &str, max_results: usize) -> String {
        let mut lines: Vec<&str> = stdout.lines().collect();
        lines.sort();
        let matches: Vec<String> = lines
            .iter()
            .take(max_results)
            .map(|l| truncate_line(l, MAX_SEARCH_LINE_CHARS))
            .collect();

        use std::fmt::Write;
        let mut out = format!("{} match(es) for '{query}':\n", matches.len());
        for m in &matches {
            let _ = writeln!(out, "  {m}");
        }
        if lines.len() > max_results {
            let _ = writeln!(
                out,
                "  ... ({} more matches truncated)",
                lines.len() - max_results
            );
        }
        out
    }

    /// Filesystem-walk search (non-git workspaces and gitignored trees).
    /// Two-pass: an exact-case walk first; when it finds nothing and the
    /// pattern contains ASCII letters, a case-insensitive walk (ASCII
    /// case-folding) runs second, and its matches are returned under the
    /// `[No exact-case matches; showing case-insensitive matches:]` header.
    /// Matches from both passes are lexicographically sorted before
    /// truncation so the emitted order is deterministic regardless of
    /// platform directory-enumeration order.
    fn fallback_search(
        &self,
        query: &str,
        search_dir: &Path,
        max_results: usize,
    ) -> Result<String, FsError> {
        let ctx = SearchCtx::exact(query, max_results, search_dir);
        let exact = self.walk(&ctx, search_dir)?;

        let mut ci = WalkOut::default();
        if exact.matches.is_empty() && pattern_is_ascii_alpha(query) {
            // A fresh `WalkOut`: binary files were already counted during the
            // exact pass, so the CI pass must not double-report them.
            ci = self.walk(
                &SearchCtx::case_insensitive(query, max_results, search_dir),
                search_dir,
            )?;
        }

        let (ci_mode, matches) = if !ci.matches.is_empty() {
            (true, &ci.matches)
        } else {
            (false, &exact.matches)
        };

        // A pattern matched by neither pass (and with no skipped files to
        // report) yields the canonical no-match string, matching the git path.
        if matches.is_empty() && exact.skipped.is_empty() {
            return Ok("No matches found.".into());
        }

        let mut out = String::new();
        if ci_mode {
            out.push_str("[No exact-case matches; showing case-insensitive matches:]\n");
        }
        use std::fmt::Write;
        let _ = writeln!(out, "{} match(es) for '{query}':", matches.len());
        for m in matches {
            let _ = writeln!(out, "  {m}");
        }
        // The skipped-file footer always prints when anything was skipped
        // (oversized `>= 500 KB`, binary extension, or non-UTF8), even when
        // matches WERE found — the model must see the blind spots of the walk.
        if !exact.skipped.is_empty() {
            let _ = writeln!(
                out,
                "  ({} file(s) skipped: oversized (>= 500 KB), binary, or non-UTF8)",
                exact.skipped.len()
            );
        }
        Ok(out)
    }

    /// Shared recursive walk behind both [`Self::fallback_search`] passes and
    /// [`Self::search_single_file`]. Files are matched line-by-line; a
    /// [`SearchCtx`] with `case_insensitive` set switches the per-line test to
    /// ASCII case-folding against its pre-folded query. Directory entries are
    /// enumerated into a sorted `Vec` (by `file_name()`) before recursing so
    /// the walk order is deterministic and independent of the platform's raw
    /// enumeration. Each match is recorded as `rel:1-based line:line text`,
    /// truncated to [`MAX_SEARCH_LINE_CHARS`]. The walk stops adding matches
    /// once the context's cap is reached (it is truncated by the caller
    /// anyway); `out` therefore never overflows the cap.
    fn walk(&self, ctx: &SearchCtx, current: &Path) -> Result<WalkOut, FsError> {
        let mut out = WalkOut::default();
        if out.matches.len() >= ctx.max_results {
            return Ok(out);
        }
        let dir_iter = match fs::read_dir(current) {
            Ok(e) => e,
            Err(_) => return Ok(out),
        };
        let mut entries: Vec<fs::DirEntry> = dir_iter.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name().to_string_lossy().into_owned());
        for entry in entries {
            if out.matches.len() >= ctx.max_results {
                break;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if IGNORED_DIRS.contains(&name.as_str()) || is_env_file(&name) {
                continue;
            }
            let full = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                let sub = self.walk(ctx, &full)?;
                out.matches.extend(sub.matches);
                out.skipped.extend(sub.skipped);
            } else if ft.is_file() {
                let size = entry.metadata()?.len();
                if size >= 500_000 {
                    let rel = full.strip_prefix(&ctx.base).unwrap_or(&full);
                    out.skipped.push(format!(
                        "{} (skipped-oversize: >= 500 KB)",
                        rel.to_string_lossy()
                    ));
                    continue;
                }
                if is_binary_extension(&name) {
                    let rel = full.strip_prefix(&ctx.base).unwrap_or(&full);
                    out.skipped.push(format!(
                        "{} (skipped-binary: extension '{}')",
                        rel.to_string_lossy(),
                        name
                    ));
                    continue;
                }
                match fs::read_to_string(&full) {
                    Ok(content) => {
                        let rel = full.strip_prefix(&ctx.base).unwrap_or(&full);
                        let rel_str = rel.to_string_lossy().to_string();
                        for (i, line) in content.lines().enumerate() {
                            if out.matches.len() >= ctx.max_results {
                                break;
                            }
                            let hit = if ctx.case_insensitive {
                                line.to_ascii_lowercase().contains(ctx.lowered.as_str())
                            } else {
                                line.contains(&ctx.query)
                            };
                            if hit {
                                out.matches.push(format!(
                                    "{rel_str}:{}:{}",
                                    i + 1,
                                    truncate_line(line, MAX_SEARCH_LINE_CHARS)
                                ));
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                        let rel = full.strip_prefix(&ctx.base).unwrap_or(&full);
                        out.skipped
                            .push(format!("{} (skipped-non-utf8)", rel.to_string_lossy()));
                    }
                    Err(_) => {}
                }
            }
        }
        out.matches.sort();
        out.matches.truncate(ctx.max_results);
        Ok(out)
    }

    /// Search a single file by reading it directly and matching line-by-line.
    /// Used as the non-git fallback when `search_code` is given a file path.
    /// The match prefix is the file's workspace-relative path, so output stays
    /// consistent with the directory-walk format.
    ///
    /// Like [`Self::fallback_search`], the match is two-pass: exact-case
    /// first, then an ASCII case-insensitive retry when nothing exact-case was
    /// found and the query has ASCII letters, under the same fallback header.
    fn search_single_file(
        &self,
        query: &str,
        file: &Path,
        max_results: usize,
    ) -> Result<String, FsError> {
        let rel = file.strip_prefix(self.root()).unwrap_or(file);
        let rel_str = rel.to_string_lossy().to_string();
        let content = fs::read_to_string(file)?;
        let ci = pattern_is_ascii_alpha(query);

        let collect = |case_insensitive: bool| -> Vec<String> {
            let lower = if case_insensitive {
                Some(query.to_ascii_lowercase())
            } else {
                None
            };
            let mut hits: Vec<String> = Vec::new();
            for (i, line) in content.lines().enumerate() {
                if hits.len() >= max_results {
                    break;
                }
                let hit = match &lower {
                    Some(q) => line.to_ascii_lowercase().contains(q.as_str()),
                    None => line.contains(query),
                };
                if hit {
                    hits.push(format!(
                        "{rel_str}:{}:{}",
                        i + 1,
                        truncate_line(line, MAX_SEARCH_LINE_CHARS)
                    ));
                }
            }
            hits.sort();
            hits.truncate(max_results);
            hits
        };

        let exact = collect(false);
        let mut ci_matches = Vec::new();
        if exact.is_empty() && ci {
            ci_matches = collect(true);
        }

        // A truly absent pattern (exact and, when applicable, case-insensitive
        // both empty) reports the canonical no-match string so the model sees
        // the same result whether the search ran through `git grep` or this
        // per-file walk.
        if exact.is_empty() && ci_matches.is_empty() {
            return Ok("No matches found.".into());
        }

        let (ci_mode, matches) = if !ci_matches.is_empty() {
            (true, &ci_matches)
        } else {
            (false, &exact)
        };

        let mut out = String::new();
        if ci_mode {
            out.push_str("[No exact-case matches; showing case-insensitive matches:]\n");
        }
        use std::fmt::Write;
        let _ = writeln!(out, "{} match(es) for '{query}':", matches.len());
        for m in matches {
            let _ = writeln!(out, "  {m}");
        }
        Ok(out)
    }

    fn atomic_write(&self, target: &Path, content: &str) -> Result<(), FsError> {
        atomic_write(target, content)
    }
}

/// Atomic file write shared by [`FsExecutor::atomic_write`] and the `ast`
/// tools (`ast_replace`). `tempfile::NamedTempFile::new_in(parent)` creates
/// the temp file with 0600 on the same filesystem as the target, so
/// `persist`'s rename is atomic; the pre-existing file mode (if any) is
/// captured and restored so a rewrite never downgrades permissions. Every
/// failure maps to [`FsError::Io`] and leaves the target untouched.
pub(crate) fn atomic_write(target: &Path, content: &str) -> Result<(), FsError> {
    use std::io::Write;

    let parent = target.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;

    // `tempfile::NamedTempFile` creates its temp file with 0600, and
    // `persist`'s rename keeps those bits — so a rewrite of an existing
    // file would silently downgrade its permissions (e.g. 0644 → 0600).
    // Capture the current permissions up front and restore them after the
    // swap so a rewrite preserves the original file mode.
    let original_perms = target
        .exists()
        .then(|| fs::metadata(target).ok())
        .flatten()
        .map(|m| m.permissions());

    // Crate-first atomic write: `tempfile::NamedTempFile::new_in(parent)`
    // guarantees the temp file lives on the same filesystem as the target
    // (so `persist`'s rename is atomic), `write_all` + `sync_all` force the
    // bytes to disk before the swap, and `persist(target)` atomically
    // renames it into place. Every failure maps to `FsError::Io`.
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(content.as_bytes())?;
    tmp.as_file().sync_all()?;
    if let Err(e) = tmp.persist(target) {
        // `PersistError` carries the underlying `io::Error` (rename/lock
        // failure) plus the un-persisted temp file, which is cleaned up by
        // its `Drop`. Map it to a plain IO error; the existing target is
        // left untouched.
        let io_err: std::io::Error = e.into();
        return Err(FsError::Io(io_err));
    }
    // Restore the pre-existing permissions (if the file already existed)
    // so a rewrite does not downgrade the mode to the tempfile default.
    if let Some(perms) = original_perms {
        fs::set_permissions(target, perms)?;
    }
    Ok(())
}

const IGNORED_DIRS: &[&str] = &[
    ".venv",
    "venv",
    "node_modules",
    ".git",
    "__pycache__",
    "target",
    "target-staged",
    "dist",
    "build",
    "vendor",
    ".idea",
    ".vscode",
    ".scratch",
    ".evo",
    ".claude",
];

fn is_env_file(name: &str) -> bool {
    name == ".env" || name.starts_with(".env.")
}

fn is_binary_extension(name: &str) -> bool {
    let dot = match name.rfind('.') {
        Some(d) if d < name.len() - 1 => d,
        _ => return false,
    };
    let ext = &name[dot + 1..];
    matches!(
        ext.to_lowercase().as_str(),
        "pdf"
            | "png"
            | "jpg"
            | "jpeg"
            | "webp"
            | "gif"
            | "ico"
            | "zip"
            | "gz"
            | "tar"
            | "7z"
            | "bz2"
            | "xz"
            | "wasm"
            | "exe"
            | "dll"
            | "so"
            | "dylib"
            | "bin"
            | "mp3"
            | "mp4"
            | "avi"
            | "mov"
            | "wav"
            | "woff"
            | "woff2"
            | "ttf"
            | "otf"
            | "sqlite"
            | "db"
    )
}

/// Whether a search pattern contains at least one ASCII alphabetic character.
/// The case-insensitive fallback path only activates for patterns of this
/// shape: a purely numeric or symbol-only pattern has no alternate casing to
/// retry, and a pattern whose distinguishing characters are non-ASCII is not
/// case-folded by the ASCII fallback.
fn pattern_is_ascii_alpha(pattern: &str) -> bool {
    pattern.bytes().any(|b| b.is_ascii_alphabetic())
}

fn line_ending_style(text: &str) -> Option<&'static str> {
    let has_crlf = text.contains("\r\n");
    let has_bare_lf = text.replace("\r\n", "").contains('\n');
    if has_crlf && has_bare_lf {
        Some("mixed")
    } else if has_crlf {
        Some("crlf")
    } else if has_bare_lf {
        Some("lf")
    } else {
        None
    }
}

fn normalize_line_endings(text: &str, style: Option<&str>) -> String {
    match style {
        Some("crlf") => text.replace("\r\n", "\n").replace('\n', "\r\n"),
        Some("lf") => text.replace("\r\n", "\n"),
        _ => text.to_string(),
    }
}

/// Per-line character cap for `search_code` match output.
pub const MAX_SEARCH_LINE_CHARS: usize = 300;

fn truncate_line(line: &str, max_chars: usize) -> String {
    if line.chars().count() > max_chars {
        let mut t: String = line.chars().take(max_chars).collect();
        t.push_str(" ... [line truncated]");
        t
    } else {
        line.to_string()
    }
}

#[async_trait]
impl ToolExecutor for FsExecutor {
    async fn execute(&self, name: &str, args_json: &str) -> Result<ToolOutcome, ToolError> {
        let args: Value = serde_json::from_str(args_json).map_err(|e| ToolError::Execute {
            name: name.to_string(),
            message: format!("invalid JSON args: {e}"),
        })?;

        let result = match name {
            "read_file" => {
                let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let start_line =
                    args.get("start_line").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
                let end_line = args
                    .get("end_line")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize);
                self.read_file(path, start_line, end_line)
            }
            "write_file" => {
                let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
                let overwrite = args
                    .get("overwrite")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                self.write_file(path, content, overwrite)
            }
            "edit_file" => {
                let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let target = args
                    .get("target_content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let replacement = args
                    .get("replacement_content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let replace_all = args
                    .get("replace_all")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                self.edit_file(path, target, replacement, replace_all)
            }
            "list_dir" => {
                let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
                let max_depth =
                    args.get("max_depth").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                self.list_dir(path, max_depth)
            }
            "search_code" => {
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let path = args
                    .get("path")
                    .or(args.get("dirPath"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(".");
                let max_results = args
                    .get("max_results")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(25) as usize;
                self.search_code(query, path, max_results)
            }
            _ => Err(FsError::InvalidArgs(format!("unknown tool: {name}"))),
        };

        result
            .map(|text| ToolOutcome { text })
            .map_err(|e| ToolError::Execute {
                name: name.to_string(),
                message: e.to_string(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root(name: &str) -> (PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_fs_{name}"));
        (guard.path().to_path_buf(), guard)
    }

    /// Test root for the Unix-only tests (permission modes, FIFOs).
    ///
    /// `std::env::temp_dir()` can land on a non-Unix filesystem (e.g. a Windows
    /// drvfs 9p mount when `TMPDIR` points at a Windows path) where `chmod` and
    /// `mkfifo` are no-ops / unsupported, which would make these tests fail for
    /// reasons unrelated to the code under test. Probe the base by round-tripping
    /// a `chmod` and fall back to `/tmp` (always a real Unix FS on Linux) when
    /// the mode does not stick.
    #[cfg(unix)]
    fn unix_test_root(name: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        fn base_dir() -> PathBuf {
            let probe =
                std::env::temp_dir().join(format!("_castor_perm_probe_{}", std::process::id()));
            if fs::create_dir_all(&probe).is_ok() {
                let f = probe.join("m");
                let ok = fs::write(&f, "x").is_ok()
                    && fs::set_permissions(&f, fs::Permissions::from_mode(0o644)).is_ok()
                    && fs::metadata(&f)
                        .ok()
                        .map(|m| m.permissions().mode() & 0o777 == 0o644)
                        .unwrap_or(false);
                let _ = fs::remove_dir_all(&probe);
                if ok {
                    return std::env::temp_dir();
                }
            }
            PathBuf::from("/tmp")
        }

        let root = base_dir().join(format!("castor_fs_{name}"));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn executor(root: &Path) -> FsExecutor {
        FsExecutor::new(root).unwrap()
    }

    #[test]
    fn edit_zero_occurrences_error_untouched() {
        let (root, _guard) = test_root("edit_zero");
        let file = root.join("a.txt");
        fs::write(&file, "hello world\n").unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file("a.txt", "not present", "x", false)
            .unwrap_err();
        assert!(matches!(err, FsError::EditError(_)));
        assert_eq!(fs::read_to_string(&file).unwrap(), "hello world\n");
    }

    #[test]
    fn edit_two_occurrences_error_untouched() {
        let (root, _guard) = test_root("edit_two");
        let file = root.join("a.txt");
        fs::write(&file, "foo bar foo\n").unwrap();
        let ex = executor(&root);

        let err = ex.edit_file("a.txt", "foo", "baz", false).unwrap_err();
        assert!(matches!(err, FsError::EditError(_)));
        assert_eq!(fs::read_to_string(&file).unwrap(), "foo bar foo\n");
    }

    #[test]
    fn edit_one_occurrence_applied() {
        let (root, _guard) = test_root("edit_one");
        let file = root.join("a.txt");
        fs::write(&file, "hello world\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("a.txt", "world", "there", false).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "hello there\n");
    }

    #[test]
    fn edit_crlf_preserved() {
        let (root, _guard) = test_root("edit_crlf");
        let file = root.join("a.txt");
        fs::write(&file, "line1\r\nline2\r\nline3\r\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("a.txt", "line2", "LINE2", false).unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"line1\r\nLINE2\r\nline3\r\n");
    }

    #[test]
    fn edit_lf_preserved() {
        let (root, _guard) = test_root("edit_lf");
        let file = root.join("a.txt");
        fs::write(&file, "line1\nline2\nline3\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("a.txt", "line2", "LINE2", false).unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"line1\nLINE2\nline3\n");
    }

    #[test]
    fn atomic_write_failure_leaves_target_untouched() {
        let (root, _guard) = test_root("atomic_fail");
        let file = root.join("a.txt");
        fs::write(&file, "original\n").unwrap();
        let ex = executor(&root);

        let err = ex
            .write_file("a.txt/sub.txt", "new content", true)
            .unwrap_err();
        assert!(matches!(err, FsError::Io(_)));
        assert_eq!(fs::read_to_string(&file).unwrap(), "original\n");
    }

    #[test]
    fn binary_read_fail_fast() {
        let (root, _guard) = test_root("binary");
        let bin = root.join("binary.bin");
        fs::write(
            &bin,
            [0x7F, b'E', b'L', b'F', 0x02, 0x01, 0x01, 0x00, 0, 0, 0, 0],
        )
        .unwrap();
        let ex = executor(&root);

        let err = ex.read_file("binary.bin", 1, None).unwrap_err();
        assert!(matches!(
            err,
            FsError::Sandbox(SandboxError::BinaryFile { .. })
        ));
    }

    #[test]
    fn read_file_image_returns_attachment() {
        let (root, _guard) = test_root("image_read");
        let png = root.join("img.png");
        fs::write(
            &png,
            [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0],
        )
        .unwrap();
        let ex = executor(&root);

        let out = ex.read_file("img.png", 1, None).unwrap();
        assert!(out.starts_with("[IMAGE_ATTACHMENT:data:image/png;base64,"));
        assert!(out.contains("Successfully loaded image file"));
    }

    #[test]
    fn read_file_pdf_extracts_text() {
        let (root, _guard) = test_root("pdf_read");
        let pdf = root.join("doc.pdf");
        let pdf_bytes = super::super::web::tests::build_minimal_pdf();
        fs::write(&pdf, &pdf_bytes).unwrap();
        let ex = executor(&root);

        let out = ex.read_file("doc.pdf", 1, None).unwrap();
        assert!(out.contains("Hello"), "PDF text must be extracted: {out}");
    }

    #[test]
    fn out_of_tree_path_refused() {
        let (root, _guard) = test_root("outofree");
        let ex = executor(&root);

        let err = ex.read_file("/etc/passwd", 1, None).unwrap_err();
        assert!(matches!(err, FsError::Sandbox(SandboxError::PathEscape(_))));
    }

    /// The tool-level refusal (runner → model) is `Error: {SandboxError}`: the
    /// path-escape denial must reach the model carrying the binding directive
    /// (no-bypass + escalate to the Lead Architect / user), not a bare refusal.
    #[test]
    fn out_of_tree_denial_reaches_model_with_directive() {
        let (root, _guard) = test_root("directive_tool");
        let ex = executor(&root);

        let err = ex.read_file("/etc/passwd", 1, None).unwrap_err();
        let msg = format!("Error: {err}");
        assert!(msg.contains("Error: PathEscapeError"), "{msg}");
        for needle in [
            "binding sandbox policy decision",
            "Do NOT attempt to bypass",
            "report the constraint",
            "Lead Architect / user",
        ] {
            assert!(
                msg.contains(needle),
                "model-facing denial missing '{needle}': {msg}"
            );
        }
    }

    /// A write into a read-only root is a denial too, and carries the same
    /// binding directive (not just "not permitted").
    #[test]
    fn write_to_read_only_root_carries_binding_directive() {
        let (ws, _guard) = test_root("directive_ro_write");
        // An explicit RW/RO split (as the sandbox `rw_ro_policy` helper does):
        // RW = workspace, RO = state dir. A write under the state dir is a
        // read-only-root denial — independent of the OS `temp_dir()` write root
        // that `for_workspace` would otherwise add.
        let _state_guard = crate::platform::TempDirGuard::new("castor_directive_ro");
        let state = _state_guard.path().to_path_buf();
        let policy = SandboxPolicy::new(
            vec![sandbox::canonical_or_self(&ws)],
            vec![
                sandbox::canonical_or_self(&ws),
                sandbox::canonical_or_self(&state),
            ],
        );
        let ex = FsExecutor::with_policy(policy);
        let target = state.join("x.txt");

        let err = ex
            .write_file(&target.to_string_lossy(), "x\n", true)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("is read-only"), "{msg}");
        assert!(msg.contains("Do NOT attempt to bypass"), "{msg}");
        assert!(msg.contains("Lead Architect / user"), "{msg}");
    }

    #[test]
    fn base64_rfc4648_test_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn read_file_image_case_insensitive_and_empty_check() {
        let (root, _guard) = test_root("image_edge_cases");
        let ex = executor(&root);

        // Case-insensitivity: .PNG uppercase extension
        let upper_png = root.join("TEST.PNG");
        fs::write(&upper_png, [0x89, b'P', b'N', b'G', 1, 2, 3]).unwrap();
        let out = ex.read_file("TEST.PNG", 1, None).unwrap();
        assert!(out.starts_with("[IMAGE_ATTACHMENT:data:image/png;base64,"));

        // Empty 0-byte image fails fast
        let empty_jpg = root.join("empty.jpg");
        fs::write(&empty_jpg, []).unwrap();
        let err = ex.read_file("empty.jpg", 1, None).unwrap_err();
        assert!(matches!(err, FsError::InvalidArgs(msg) if msg.contains("0 bytes")));

        // Directory with image extension is rejected (non-regular file guard)
        let img_dir = root.join("folder.webp");
        fs::create_dir_all(&img_dir).unwrap();
        let err_dir = ex.read_file("folder.webp", 1, None).unwrap_err();
        assert!(matches!(err_dir, FsError::InvalidArgs(msg) if msg.contains("non-regular file")));
    }

    #[test]
    fn edit_file_returns_unified_diff() {
        let (root, _guard) = test_root("edit_diff");
        let file = root.join("test.rs");
        fs::write(&file, "fn old_logic() -> bool { true }\n").unwrap();
        let ex = executor(&root);

        let out = ex
            .edit_file(
                "test.rs",
                "fn old_logic() -> bool { true }",
                "fn new_logic() -> bool { false }",
                false,
            )
            .unwrap();
        assert!(out.contains("Replaced 1 occurrence(s)"));
        assert!(out.contains("```diff"));
        assert!(out.contains("- fn old_logic() -> bool { true }"));
        assert!(out.contains("+ fn new_logic() -> bool { false }"));
    }

    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_rejects_syntax_error_without_writing() {
        // With the `ast` feature on, an edit whose result does not parse must be
        // refused with a SyntaxValidationError and the file must stay untouched.
        let (root, _guard) = test_root("edit_syntax_gate");
        let file = root.join("lib.rs");
        let original = "fn broken_marker() {}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file(
                "lib.rs",
                "fn broken_marker() {}",
                "fn broken_marker() { let x = ;;; }",
                false,
            )
            .unwrap_err();
        assert!(
            matches!(err, FsError::EditError(_)),
            "expected an EditError, got {err:?}"
        );
        assert!(
            err.to_string().contains("SyntaxValidationError"),
            "error must be labelled SyntaxValidationError, got: {err}"
        );
        assert!(
            err.to_string().contains("No write performed"),
            "error must state that no write was performed, got: {err}"
        );
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            original,
            "file must be byte-identical after a refused edit"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_allows_valid_rust_edit() {
        // A syntactically valid rewrite passes the gate and is committed.
        let (root, _guard) = test_root("edit_syntax_ok");
        let file = root.join("lib.rs");
        let original = "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        let out = ex
            .edit_file(
                "lib.rs",
                "fn add(a: i32, b: i32) -> i32 {",
                "fn add_two(a: i32, b: i32) -> i32 {",
                false,
            )
            .unwrap();
        assert!(out.contains("Replaced 1 occurrence(s)"));
        let after = fs::read_to_string(&file).unwrap();
        assert!(after.contains("fn add_two("));
        assert!(after.contains("a + b"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn write_file_rejects_syntax_errors_without_creating_file() {
        let (root, _guard) = test_root("write_syntax_gate");
        let ex = executor(&root);

        // 1. Python with broken syntax
        let py_err = ex
            .write_file("bad.py", "def broken(x y):\n    pass\n", true)
            .unwrap_err();
        assert!(
            py_err.to_string().contains("SyntaxValidationError"),
            "expected SyntaxValidationError, got: {py_err}"
        );
        assert!(
            py_err.to_string().contains("No write performed"),
            "expected 'No write performed', got: {py_err}"
        );
        assert!(
            !root.join("bad.py").exists(),
            "file must not be created on disk"
        );

        // 2. TypeScript with broken syntax
        let ts_err = ex
            .write_file(
                "bad.ts",
                "interface User { name: string age: number; }",
                true,
            )
            .unwrap_err();
        assert!(ts_err.to_string().contains("SyntaxValidationError"));
        assert!(
            !root.join("bad.ts").exists(),
            "file must not be created on disk"
        );

        // 3. JSON with broken syntax
        let json_err = ex.write_file("bad.json", "{\"key\": ,}", true).unwrap_err();
        assert!(json_err.to_string().contains("SyntaxValidationError"));
        assert!(
            !root.join("bad.json").exists(),
            "file must not be created on disk"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn write_file_allows_valid_code_across_languages() {
        let (root, _guard) = test_root("write_syntax_ok");
        let ex = executor(&root);

        ex.write_file(
            "good.rs",
            "pub fn sum(a: i32, b: i32) -> i32 { a + b }\n",
            true,
        )
        .unwrap();
        assert!(root.join("good.rs").exists());

        ex.write_file("good.py", "def sum(a, b):\n    return a + b\n", true)
            .unwrap();
        assert!(root.join("good.py").exists());

        ex.write_file(
            "good.ts",
            "export const sum = (a: number, b: number): number => a + b;\n",
            true,
        )
        .unwrap();
        assert!(root.join("good.ts").exists());

        ex.write_file(
            "good.go",
            "package main\nfunc sum(a, b int) int { return a + b }\n",
            true,
        )
        .unwrap();
        assert!(root.join("good.go").exists());

        ex.write_file("good.json", "{\"status\": \"ok\", \"count\": 42}\n", true)
            .unwrap();
        assert!(root.join("good.json").exists());

        ex.write_file(
            "good.html",
            "<!DOCTYPE html><html><body><h1>Title</h1></body></html>\n",
            true,
        )
        .unwrap();
        assert!(root.join("good.html").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_rejects_syntax_errors_across_languages() {
        let (root, _guard) = test_root("edit_multilang_gate");
        let ex = executor(&root);

        // Python
        let py_file = root.join("app.py");
        let py_orig = "def compute(x):\n    return x * 2\n";
        fs::write(&py_file, py_orig).unwrap();
        let err = ex
            .edit_file("app.py", "return x * 2", "return x * *", false)
            .unwrap_err();
        assert!(err.to_string().contains("SyntaxValidationError"));
        assert_eq!(fs::read_to_string(&py_file).unwrap(), py_orig);

        // TypeScript
        let ts_file = root.join("app.ts");
        let ts_orig = "export function compute(x: number): number {\n    return x * 2;\n}\n";
        fs::write(&ts_file, ts_orig).unwrap();
        let err = ex
            .edit_file("app.ts", "return x * 2;", "return x * ;", false)
            .unwrap_err();
        assert!(err.to_string().contains("SyntaxValidationError"));
        assert_eq!(fs::read_to_string(&ts_file).unwrap(), ts_orig);

        // Go
        let go_file = root.join("app.go");
        let go_orig = "package main\nfunc compute(x int) int {\n    return x * 2\n}\n";
        fs::write(&go_file, go_orig).unwrap();
        let err = ex
            .edit_file("app.go", "return x * 2", "return x * *", false)
            .unwrap_err();
        assert!(err.to_string().contains("SyntaxValidationError"));
        assert_eq!(fs::read_to_string(&go_file).unwrap(), go_orig);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_allows_non_worsening_edit_on_broken_rust() {
        // An already-broken file (1 syntax error) may be edited as long as the
        // edit does not increase the error count. Fixing the one broken line
        // (1 -> 0) must be allowed and committed.
        let (root, _guard) = test_root("edit_broken_fix");
        let file = root.join("lib.rs");
        let broken = "fn a() {\n    let x = 1;\n}\nfn b() {\n    let y = ;\n}\n";
        fs::write(&file, broken).unwrap();
        let ex = executor(&root);

        let out = ex
            .edit_file("lib.rs", "let y = ;", "let y = 2;", false)
            .unwrap();
        assert!(out.contains("Replaced 1 occurrence(s)"), "{out}");
        let after = fs::read_to_string(&file).unwrap();
        assert!(
            after.contains("let y = 2;"),
            "fix must be committed: {after}"
        );
        assert!(
            !after.contains("let y = ;"),
            "broken line must be gone: {after}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_rejects_more_errors_on_broken_rust() {
        // An already-broken file (1 syntax error) must be refused when the edit
        // adds MORE errors (1 -> 2): the file is left byte-identical and the
        // error is labelled SyntaxValidationError, reporting both counts.
        let (root, _guard) = test_root("edit_broken_worsen");
        let file = root.join("lib.rs");
        let broken = "fn a() {\n    let x = 1;\n}\nfn b() {\n    let y = ;\n}\n";
        fs::write(&file, broken).unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file("lib.rs", "let x = 1;", "let x = ;", false)
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, FsError::EditError(_)),
            "expected an EditError, got {err:?}"
        );
        assert!(
            msg.contains("SyntaxValidationError"),
            "error must be labelled SyntaxValidationError, got: {msg}"
        );
        assert!(
            msg.contains("No write performed"),
            "error must state that no write was performed, got: {msg}"
        );
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            broken,
            "file must be byte-identical after a refused edit"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_dir_caps_at_100_items() {
        let (root, _guard) = test_root("list_cap");
        let sub = root.join("files");
        fs::create_dir_all(&sub).unwrap();
        for i in 0..105 {
            fs::write(sub.join(format!("file_{i:03}.txt")), "data").unwrap();
        }
        let ex = executor(&root);
        let out = ex.list_dir("files", 1).unwrap();
        assert!(out.contains("100 items"));
        assert!(out.contains("list truncated: maximum 100 items reached"));
    }

    #[test]
    fn search_code_truncates_long_matched_lines() {
        let (root, _guard) = test_root("search_long_line");
        let file = root.join("bundle.js");
        let long_line = format!("const x = 'hello'; {}", "a".repeat(1000));
        fs::write(&file, &long_line).unwrap();
        let ex = executor(&root);
        let out = ex.search_code("hello", "bundle.js", 10).unwrap();
        assert!(out.contains("match(es) for 'hello'"));
        assert!(out.contains("... [line truncated]"));
        assert!(out.len() < 500);
    }

    /// The fallback `search_code` path (filesystem walk) must return
    /// matches in a deterministic order that is independent of the platform's
    /// raw directory-enumeration order. `walk` collects each directory's
    /// entries into a `Vec` and sorts by `file_name()` before recursing, so the
    /// emitted order is stable (depth-first, siblings sorted).
    #[test]
    fn fallback_search_order_is_deterministic_sorted_by_filename() {
        let (root, _guard) = test_root("search_order");
        // Create in a non-alphabetical order so a naive enumeration-order
        // assertion would fail; the sorted walk must still come out ordered.
        for n in ["zeta.txt", "alpha.txt", "mid.txt"] {
            fs::write(root.join(n), format!("line with needle-{}\n", n)).unwrap();
        }
        let ex = executor(&root);
        let out = ex.fallback_search("needle", &root, 100).unwrap();
        assert_eq!(out.lines().next().unwrap(), "3 match(es) for 'needle':");
        let a = out.find("alpha.txt").unwrap();
        let m = out.find("mid.txt").unwrap();
        let z = out.find("zeta.txt").unwrap();
        assert!(
            a < m && m < z,
            "expected alpha < mid < zeta (sorted by file_name), got:\n{out}"
        );
        // Run a second time to confirm determinism across repeated invocations.
        let out2 = ex.fallback_search("needle", &root, 100).unwrap();
        assert_eq!(out, out2, "fallback search order must be deterministic");
    }

    #[test]
    fn read_file_truncates_oversized_single_line() {
        let (root, _guard) = test_root("read_long_line");
        let file = root.join("min.js");
        let long_line = "b".repeat(5000);
        fs::write(&file, &long_line).unwrap();
        let ex = executor(&root);
        let out = ex.read_file("min.js", 1, None).unwrap();
        assert!(out.contains("... [line truncated]"));
        assert!(out.len() < 3000);
    }

    /// Parse the upper bound (`Y`) from the `showing: X-Y` header line.
    fn showing_end(out: &str) -> usize {
        let rest = out
            .split_once("showing: ")
            .expect("header carries the window")
            .1;
        let (_, tail) = rest.split_once('-').expect("window is `X-Y`");
        tail.split(')')
            .next()
            .expect("window end is numeric")
            .parse()
            .unwrap()
    }

    #[test]
    fn read_file_byte_budget_stops_cleanly_without_spilling() {
        let (root, _guard) = test_root("read_byte_budget");
        let file = root.join("big.rs");
        // 400 function lines whose raw content totals ~50 KB, so the default
        // 300-line window would far exceed the 10 KiB byte budget.
        let content = (1..=400)
            .map(|i| {
                format!(
                    "pub fn fn_{i:03}_with_a_long_descriptive_name(alpha_param: u64, beta_param: u64) -> u64 {{ alpha_param.wrapping_add(beta_param) }}"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            content.len() > 40_000,
            "fixture should exceed 40 KB: {}",
            content.len()
        );
        fs::write(&file, &content).unwrap();
        let ex = executor(&root);

        let out = ex.read_file("big.rs", 1, None).unwrap();

        // The byte budget stops the numbered window well before line 300.
        let actual_end = showing_end(&out);
        assert!(
            actual_end < 300,
            "byte budget must truncate the window: actual_end={actual_end}"
        );
        assert!(actual_end >= 1, "at least one line must always be returned");
        // The whole output (header + numbered lines + outline) stays at or
        // below the 12 KiB total read budget, which is strictly below the
        // default 16 KiB spill threshold — a read can never trigger a
        // middle-deleting spill of its own output.
        assert!(
            out.len() <= MAX_TOTAL_READ_BYTES,
            "output of {} bytes must stay at or below the {}-byte total read budget",
            out.len(),
            MAX_TOTAL_READ_BYTES
        );
        // The numbered window alone stays within the 10 KiB window budget.
        let window_len = out.find("\n[Outline of unread lines").unwrap_or(out.len());
        assert!(
            window_len <= MAX_READ_OUTPUT_BYTES + 256,
            "numbered window of {window_len} bytes must stay near the {}-byte window budget",
            MAX_READ_OUTPUT_BYTES
        );
        // The numbered lines are contiguous from 1..=actual_end with no gaps:
        // each appears as `"\n{n}: "` at a line start (the leading newline
        // disambiguates `"5: "` from a `"15: "` prefix).
        for n in 1..=actual_end {
            assert!(
                out.contains(&format!("\n{n}: ")),
                "expected numbered line {n} to be present contiguously"
            );
        }
        // The first line past the window is not included as a numbered line.
        assert!(
            !out.contains(&format!("\n{}: ", actual_end + 1)),
            "line {} must not be a numbered line",
            actual_end + 1
        );
        // Under the `ast` feature, the unread tail is surfaced as an outline
        // starting at `actual_end + 1` (no raw middle-deletion), truncated if
        // necessary to stay within the total read budget.
        if cfg!(feature = "ast") {
            assert!(
                out.contains(&format!("[Outline of unread lines {}..", actual_end + 1)),
                "outline must start at actual_end+1; got: {out}"
            );
        }
    }

    #[test]
    fn read_file_omitted_end_line_defaults_to_300_lines() {
        let (root, _guard) = test_root("read_default_300");
        let file = root.join("lines.txt");
        let content = (1..=400)
            .map(|i| format!("l{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&file, &content).unwrap();
        let ex = executor(&root);

        let out = ex.read_file("lines.txt", 1, None).unwrap();
        assert_eq!(showing_end(&out), 300, "omitted end_line must cap at 300");
        assert!(out.contains("showing: 1-300"), "got: {out}");
        assert!(out.contains("\n300: l300"));
        assert!(!out.contains("\n301: "));
        assert!(
            out.len() < 8_192,
            "small-file output must stay well under the spill threshold: {}",
            out.len()
        );
    }

    #[test]
    fn read_file_inverted_bounds_auto_swaps_and_does_not_panic() {
        let (root, _guard) = test_root("read_inverted_bounds");
        let file = root.join("test.txt");
        let content = (1..=50)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&file, &content).unwrap();
        let ex = executor(&root);

        // Inverted bounds: start 30, end 10
        let out = ex.read_file("test.txt", 30, Some(10)).unwrap();
        assert!(out.contains("showing: 10-30"));
        assert!(out.contains("10: line 10"));
        assert!(out.contains("30: line 30"));
        assert!(!out.contains("9: line 9"));
        assert!(!out.contains("31: line 31"));

        // Single line when start == end
        let out_single = ex.read_file("test.txt", 15, Some(15)).unwrap();
        assert!(out_single.contains("showing: 15-15"));
        assert!(out_single.contains("15: line 15"));

        // Out of bounds start
        let out_oob = ex.read_file("test.txt", 100, Some(200)).unwrap();
        assert!(out_oob.contains("showing: 50-50"));
    }

    /// Rewriting an existing file must preserve its mode (e.g. 0644), not
    /// downgrade it to the `tempfile` 0600 default. A brand-new file keeps the
    /// 0600 tempfile default (nothing to preserve).
    #[cfg(unix)]
    #[test]
    fn atomic_write_preserves_existing_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let root = unix_test_root("atomic_perms");
        let file = root.join("perm.txt");
        fs::write(&file, "original\n").unwrap();
        let mut p = fs::metadata(&file).unwrap().permissions();
        p.set_mode(0o644);
        fs::set_permissions(&file, p).unwrap();
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o644
        );

        let ex = executor(&root);
        // Rewrite the existing file: its 0644 mode must survive.
        ex.write_file("perm.txt", "rewritten\n", true).unwrap();
        let after = fs::metadata(&file).unwrap().permissions();
        assert_eq!(
            after.mode() & 0o777,
            0o644,
            "rewrite must preserve the original 0644 mode"
        );

        // A brand-new file has no prior mode to preserve, so it stays at the
        // tempfile default (0600) rather than being promoted to 0644.
        let fresh = root.join("fresh.txt");
        ex.write_file("fresh.txt", "new\n", true).unwrap();
        assert_eq!(
            fs::metadata(&fresh).unwrap().permissions().mode() & 0o777,
            0o600,
            "a new file must keep the 0600 tempfile default"
        );
    }

    /// `read_file` must refuse non-regular files (FIFOs, sockets, devices, and
    /// directories) with `InvalidArgs` instead of blocking on an unbounded read.
    #[cfg(unix)]
    #[test]
    fn read_file_rejects_non_regular_files() {
        use std::os::unix::fs::PermissionsExt;
        let root = unix_test_root("nonregular_read");
        let ex = executor(&root);

        // FIFO: opening it for read would block the worker thread.
        let fifo = root.join("pipe.fifo");
        let cstr = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        let perms = std::fs::Permissions::from_mode(0o644);
        let rc = unsafe { libc::mkfifo(cstr.as_ptr(), perms.mode()) };
        assert_eq!(rc, 0, "libc::mkfifo should succeed");
        let err = ex.read_file("pipe.fifo", 1, None).unwrap_err();
        assert!(
            matches!(err, FsError::InvalidArgs(ref msg) if msg.contains("non-regular file")),
            "FIFO must be refused with InvalidArgs, got {err:?}"
        );

        // Directory: non-regular file, refused with the same guard.
        let d = root.join("adirectory");
        fs::create_dir_all(&d).unwrap();
        let err_d = ex.read_file("adirectory", 1, None).unwrap_err();
        assert!(
            matches!(err_d, FsError::InvalidArgs(ref msg) if msg.contains("non-regular file")),
            "directory must be refused with InvalidArgs, got {err_d:?}"
        );
    }

    /// Searching with a *file* path (non-git workspace) must return matches from
    /// that file only, never from sibling files, even though a directory search
    /// would return both.
    #[test]
    fn search_code_constrained_to_single_file() {
        let (root, _guard) = test_root("search_single_file");
        fs::write(root.join("alpha.txt"), "alpha NEEDLE line\n").unwrap();
        fs::write(root.join("beta.txt"), "beta NEEDLE line\n").unwrap();
        let ex = executor(&root);

        // Directory search finds both siblings.
        let dir_out = ex.search_code("NEEDLE", ".", 100).unwrap();
        assert!(dir_out.contains("alpha.txt"), "{dir_out}");
        assert!(dir_out.contains("beta.txt"), "{dir_out}");

        // File search is constrained to that one file.
        let file_out = ex.search_code("NEEDLE", "alpha.txt", 100).unwrap();
        assert!(file_out.contains("alpha.txt"), "{file_out}");
        assert!(
            !file_out.contains("beta.txt"),
            "sibling file must not appear in a single-file search: {file_out}"
        );
        assert!(file_out.contains("1 match(es)"), "{file_out}");
    }

    /// Same as above but inside a git repo, exercising the `git grep` pathspec
    /// branch (`git_grep_file`) rather than the filesystem-walk fallback.
    #[test]
    fn search_code_constrained_to_single_file_in_git_repo() {
        let (root, _guard) = test_root("search_single_file_git");
        fs::write(root.join("alpha.txt"), "alpha NEEDLE line\n").unwrap();
        fs::write(root.join("beta.txt"), "beta NEEDLE line\n").unwrap();
        let init = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&root)
            .output()
            .unwrap();
        assert!(init.status.success(), "git init failed: {init:?}");

        let ex = executor(&root);

        // Directory search (git grep --untracked) finds both siblings.
        let dir_out = ex.search_code("NEEDLE", ".", 100).unwrap();
        assert!(dir_out.contains("alpha.txt"), "{dir_out}");
        assert!(dir_out.contains("beta.txt"), "{dir_out}");

        // File search uses the file as the git grep pathspec → only that file.
        let file_out = ex.search_code("NEEDLE", "alpha.txt", 100).unwrap();
        assert!(file_out.contains("alpha.txt"), "{file_out}");
        assert!(
            !file_out.contains("beta.txt"),
            "sibling file must not appear in a single-file git search: {file_out}"
        );
        assert!(file_out.contains("1 match(es)"), "{file_out}");
    }

    // ----------------------------------------------------------------
    // Adversarial outline & case-insensitive fallback tests
    // ----------------------------------------------------------------

    /// Test 1: A complete read (`end == total`) appends no outline block, even
    /// for a code-language file.
    #[cfg(feature = "ast")]
    #[test]
    fn outline_no_block_on_complete_read() {
        let (root, _guard) = test_root("outline_complete_rs");
        let rust = root.join("lib.rs");
        let rust_src = (1..=5)
            .map(|i| format!("fn f_{i}() {{ let x = {i}; }}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&rust, &rust_src).unwrap();

        let (root2, _guard) = test_root("outline_complete_py");
        let py = root2.join("mod.py");
        let py_src = (1..=5)
            .map(|i| format!("def f_{i}():\n    return {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&py, &py_src).unwrap();

        // Complete read of a Rust file: no outline.
        let ex = executor(&root);
        let total_rust = rust_src.lines().count();
        let out = ex.read_file("lib.rs", 1, Some(total_rust)).unwrap();
        assert!(
            !out.contains("[Outline of unread lines"),
            "complete Rust read must not append an outline: {out}"
        );

        // Complete read of a Python file: no outline.
        let ex2 = executor(&root2);
        let total_py = py_src.lines().count();
        let out2 = ex2.read_file("mod.py", 1, Some(total_py)).unwrap();
        assert!(
            !out2.contains("[Outline of unread lines"),
            "complete Python read must not append an outline: {out2}"
        );

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&root2);
    }

    /// Test 2: A truncated read of a Rust file whose unread tail holds an
    /// `impl Foo { fn bar() {} }` plus a broken region extracts `impl Foo` and
    /// the nested `fn bar` with accurate 1-based line numbers while the ERROR
    /// node from the broken region is ignored.
    #[cfg(feature = "ast")]
    #[test]
    fn outline_truncated_read_nested_and_broken() {
        let (root, _guard) = test_root("outline_nested");
        let file = root.join("widget.rs");
        // Lines 1-10 are the already-read prologue. The unread tail
        // (lines 11+) carries the `impl` with a nested method, then a
        // top-level `let`, which is invalid as a Rust item and recovers as an
        // ERROR node.
        let content = concat!(
            "// prologue line 1\n",  // 1
            "// prologue line 2\n",  // 2
            "// prologue line 3\n",  // 3
            "// prologue line 4\n",  // 4
            "// prologue line 5\n",  // 5
            "// prologue line 6\n",  // 6
            "// prologue line 7\n",  // 7
            "// prologue line 8\n",  // 8
            "// prologue line 9\n",  // 9
            "// prologue line 10\n", // 10
            "impl Foo {\n",          // 11
            "    fn bar() {\n",      // 12
            "        0\n",           // 13
            "    }\n",               // 14
            "}\n",                   // 15
            "\n",                    // 16
            "let broken = ;;;\n",    // 17 (top-level `let` → ERROR node)
        );
        fs::write(&file, content).unwrap();

        let ex = executor(&root);
        // Reading only lines 1..10 leaves the rest unread → outline appended.
        let out = ex.read_file("widget.rs", 1, Some(10)).unwrap();
        assert!(
            out.contains("[Outline of unread lines 11.."),
            "truncated read must append an outline for the unread tail: {out}"
        );
        // `impl Foo` (line 11) is a top-level container: 2-space indent.
        assert!(out.contains("  L11: impl Foo"), "impl item expected: {out}");
        // The nested method sits two scopes deeper (source_file → impl_item →
        // block → function_item = depth 3): 6-space indent, exact line.
        assert!(
            out.contains("      L12: fn bar()"),
            "nested method with correct depth/line expected: {out}"
        );
        // The broken top-level `let` is an ERROR node: it must never appear
        // as an outline item, and no error-kind marker may leak.
        assert!(!out.contains("L17"), "ERROR node must be skipped: {out}");
        assert!(!out.contains("broken"), "ERROR text must be skipped: {out}");
        for bad in ["ERROR", "UNDEFINED", "MISSING"] {
            assert!(!out.contains(bad), "error node kind leaked: {out}");
        }

        let _ = fs::remove_dir_all(&root);
    }

    /// Test 3: A truncated read of an unsupported (prose/config) file appends
    /// no outline and does not error.
    #[test]
    fn outline_unsupported_file_no_block_no_error() {
        let (root, _guard) = test_root("outline_md");
        let md = root.join("notes.md");
        let md_src = (1..=50)
            .map(|i| format!("# Heading {i}\n\nSome prose line {i}.\n"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&md, &md_src).unwrap();

        let ex = executor(&root);
        let out = ex.read_file("notes.md", 1, Some(10)).unwrap();
        assert!(
            !out.contains("[Outline of unread lines"),
            "a .md file must not produce an outline: {out}"
        );
        assert!(out.contains("showing: 1-10"), "{out}");

        let (root2, _guard) = test_root("outline_json");
        let json = root2.join("data.json");
        let json_src = (1..=60)
            .map(|i| format!("  \"key{i}\": {i},"))
            .collect::<Vec<_>>()
            .join("\n");
        let json_full = format!("{{\n{json_src}\n}}");
        fs::write(&json, &json_full).unwrap();
        let ex2 = executor(&root2);
        let out2 = ex2.read_file("data.json", 1, Some(10)).unwrap();
        assert!(
            !out2.contains("[Outline of unread lines"),
            "a .json file must not produce an outline: {out2}"
        );

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&root2);
    }

    /// Test 4: A file with 100 functions after the read window caps the
    /// outline at 40 items plus a `(60 more declarations)` summary.
    #[cfg(feature = "ast")]
    #[test]
    fn outline_caps_at_40_with_more_summary() {
        let (root, _guard) = test_root("outline_cap");
        let file = root.join("many.rs");
        // A short header (2 lines) then 100 functions, so functions 1-100
        // all fall in the unread tail after reading lines 1..2.
        let mut src = String::from("// header\n// header2\n");
        for i in 0..100 {
            src.push_str(&format!("fn f_{i:02}() {{ }}\n"));
        }
        fs::write(&file, &src).unwrap();

        let ex = executor(&root);
        let out = ex.read_file("many.rs", 1, Some(2)).unwrap();
        assert!(
            out.contains("[Outline of unread lines 3.."),
            "expected outline header: {out}"
        );
        // Exactly 40 declaration lines, each indented at top level (2 spaces).
        let decl_lines: Vec<&str> = out
            .lines()
            .filter(|l| l.starts_with("  L") && l.chars().nth(2) == Some('L') && l.contains(": fn"))
            .collect();
        assert_eq!(
            decl_lines.len(),
            40,
            "outline must be capped at 40 declaration items: {out}"
        );
        assert!(
            out.contains("... (60 more declarations)"),
            "remaining count summary expected: {out}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// Test 5: Searching for a lowercased name when the file holds a
    /// CamelCase version returns the case-insensitive match with the fallback
    /// header; a truly nonexistent string still returns "No matches found."
    #[test]
    fn search_code_case_insensitive_fallback() {
        let (root, _guard) = test_root("search_ci_fallback");
        let file = root.join("module.js");
        fs::write(&file, "function MyFunction(a) {\n  return a;\n}\n").unwrap();
        let ex = executor(&root);

        // Lowercase query against a CamelCase identifier → CI match + header.
        let out = ex.search_code("myfunction", "module.js", 100).unwrap();
        assert!(
            out.contains("[No exact-case matches; showing case-insensitive matches:]"),
            "expected the CI fallback header: {out}"
        );
        assert!(out.contains("MyFunction"), "CI match must surface: {out}");
        assert!(out.contains("match(es) for 'myfunction'"), "{out}");

        // A truly nonexistent string (with ASCII letters) → no matches.
        let out_none = ex
            .search_code("zzzdefinitelyabsent", "module.js", 100)
            .unwrap();
        assert!(
            out_none.contains("No matches found."),
            "truly absent string must report no matches: {out_none}"
        );
        assert!(
            !out_none.contains("case-insensitive matches"),
            "no header when the CI pass also finds nothing: {out_none}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn edit_tier2_3_empty_replacement_deletes_without_stray_newline() {
        let (root, _guard) = test_root("tier2_3_delete");
        let file = root.join("sample.txt");
        // File uses 4-space indentation; target uses 2-space indentation so Tier 1
        // does not match and Tier 2/3 relative-indentation matching runs.
        fs::write(&file, "before\n    line_a\n    line_b\nafter\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("sample.txt", "  line_a\n  line_b", "", false)
            .unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "before\nafter\n",
            "deleting a multi-line block via Tier 2/3 must leave no stray blank line"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn search_code_default_max_results_is_25() {
        let (root, _guard) = test_root("search_default_25");
        let content = (1..=40)
            .map(|i| format!("match_token_{i:02}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(root.join("many.txt"), content).unwrap();
        let ex = executor(&root);

        let out = ex
            .execute("search_code", r#"{"query":"match_token"}"#)
            .await
            .unwrap()
            .text;
        assert!(
            out.starts_with("25 match(es) for 'match_token':"),
            "default search_code max_results must be 25, got: {out}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// A `replace_all` edit whose targets match at multiple sites (Tier 2/3
    /// line-based matching) must render a diff snippet that represents EVERY
    /// replacement site, not just the last effective target.
    #[test]
    fn edit_replace_all_tier2_3_diff_covers_every_site() {
        let (root, _guard) = test_root("replace_all_diff");
        let file = root.join("multi.txt");
        // Two identical 4-space-indented blocks; the target uses 2-space
        // indentation so Tier 1 does not match and Tier 2/3 runs twice.
        fs::write(
            &file,
            "header\n    keep_a\n    keep_b\nmiddle\n    keep_a\n    keep_b\nfooter\n",
        )
        .unwrap();
        let ex = executor(&root);

        let out = ex
            .edit_file(
                "multi.txt",
                "  keep_a\n  keep_b",
                "  done_a\n  done_b",
                true,
            )
            .unwrap();
        assert!(out.contains("Replaced 2 occurrence(s)"), "got: {out}");
        // Both sites must appear as replacement sites in the snippet, and the
        // reindented replacement must show up twice.
        assert!(
            out.contains("--- site 1 ---") && out.contains("--- site 2 ---"),
            "both replacement sites must be labeled: {out}"
        );
        assert_eq!(
            out.matches("done_a").count(),
            2,
            "snippet must show the replacement at both sites: {out}"
        );
        assert_eq!(
            out.matches("keep_a").count(),
            2,
            "snippet must show the original at both sites: {out}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// `search_code` against an allowed out-of-root read path (e.g. a state
    /// dir registered as a read-only root) must fall back to the filesystem
    /// walk instead of failing `git grep` with a pathspec that resolves
    /// outside the repo. The temp workspace has no `.git` of its own, but its
    /// parent chain may; without the out-of-root check the git-grep branch
    /// would run with a pathspec outside the repo and find nothing.
    #[test]
    fn search_code_out_of_root_read_path_walks_filesystem() {
        let (root, _guard) = test_root("search_out_of_root");
        let (outside, outside_guard) = test_root("search_out_of_root_state");
        let outside_dir = outside.join("state-root");
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(outside_dir.join("notes.txt"), "needle in the state dir\n").unwrap();

        let canon_root = dunce::canonicalize(&root).unwrap_or_else(|_| root.clone());
        let policy = sandbox::SandboxPolicy::new(
            vec![canon_root.clone()],
            vec![
                canon_root,
                dunce::canonicalize(&outside_dir).unwrap_or_else(|_| outside_dir.clone()),
            ],
        );
        let ex = FsExecutor::with_policy(policy);

        let out = ex
            .search_code("needle", outside_dir.to_str().unwrap(), 25)
            .unwrap();
        assert!(
            out.contains("notes.txt"),
            "out-of-root walk must find the file: {out}"
        );
        assert!(out.contains("needle"), "match line must surface: {out}");

        drop(outside_guard);
        let _ = fs::remove_dir_all(&root);
    }

    /// The walk's skipped-file footer (oversized `>= 500 KB` and non-UTF8
    /// files) must print even when matches WERE found — the model must see
    /// the blind spots of the search.
    #[cfg(unix)]
    #[test]
    fn search_code_skipped_footer_prints_with_matches() {
        let (root, _guard) = test_root("search_skip_footer");
        fs::write(root.join("hit.txt"), "NEEDLE here\n").unwrap();
        // Oversized file: 600 KB of padding (>= the 500 KB skip threshold).
        fs::write(root.join("huge.txt"), "x".repeat(600_000)).unwrap();
        // Non-UTF8 file: invalid byte sequence in a text-ish extension.
        fs::write(root.join("bad.bin.rs"), b"\xff\xfe\xfd").unwrap();

        let ex = executor(&root);
        let out = ex.search_code("NEEDLE", ".", 25).unwrap();
        assert!(out.contains("1 match(es)"), "match must be found: {out}");
        assert!(
            out.contains("file(s) skipped"),
            "skipped footer must print even with matches: {out}"
        );
        assert!(
            out.contains("huge.txt") || out.contains("2 file(s) skipped"),
            "oversized file must be accounted for in the footer: {out}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// A `replace_all` Tier-1 edit renders one diff hunk covering the shared
    /// replacement; the occurrence count reflects every replaced site.
    #[test]
    fn edit_replace_all_tier1_counts_all_sites() {
        let (root, _guard) = test_root("replace_all_tier1");
        let file = root.join("plain.txt");
        fs::write(&file, "foo bar foo baz foo\n").unwrap();
        let ex = executor(&root);

        let out = ex.edit_file("plain.txt", "foo", "qux", true).unwrap();
        assert!(out.contains("Replaced 3 occurrence(s)"), "got: {out}");
        // The Tier-1 snippet diffs the target vs replacement text (the shared
        // replacement every site receives).
        assert!(out.contains("- foo"), "got: {out}");
        assert!(out.contains("+ qux"), "got: {out}");
        assert!(
            !out.contains("--- site"),
            "a single shared Tier-1 replacement needs no site labels: {out}"
        );
        assert_eq!(fs::read_to_string(&file).unwrap(), "qux bar qux baz qux\n");

        let _ = fs::remove_dir_all(&root);
    }
}
