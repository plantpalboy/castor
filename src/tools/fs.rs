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

/// Hard ceiling on the number of files a single `run_search` pass scans.
/// Beyond this the walk stops and the output carries an explicit truncation
/// note, so a pathological workspace can never pin a search for minutes.
const MAX_SEARCH_FILES: usize = 20_000;

/// Hard ceiling on `list_dir`'s model-supplied `max_depth`: a deeper walk
/// buys nothing the output cap does not already bound, and an unbounded
/// depth would let a pathological tree stall the listing.
const MAX_LIST_DIR_DEPTH: u64 = 16;

/// Hard ceiling on `search_code`'s model-supplied `max_results`: the walk
/// and per-file scan costs scale with this, so an absurd request is clamped
/// instead of honored.
const MAX_SEARCH_CODE_RESULTS: u64 = 10_000;

/// Top-level `edit_file` argument keys the schema accepts. Any other key is
/// rejected at parse time (a typo like `new_text` must surface as a schema
/// error, never as a silently ignored argument).
const EDIT_FILE_TOP_LEVEL_KEYS: &[&str] =
    &["path", "old_string", "new_string", "replace_all", "edits"];

/// Argument keys accepted on each `edits[]` batch item.
const EDIT_FILE_EDIT_ITEM_KEYS: &[&str] = &["old_string", "new_string"];

/// Common top-level aliases seen on failed `edit_file` calls, mapped to the
/// canonical parameter. Powers the "use '...'" hint on unknown-key rejection;
/// aliases are hints only and are never silently accepted as arguments.
const EDIT_FILE_TOP_LEVEL_ALIASES: &[(&str, &str)] = &[
    ("new_text", "new_string"),
    ("old_text", "old_string"),
    ("old_str", "old_string"),
    ("new_str", "new_string"),
    ("target", "old_string"),
    ("replacement", "new_string"),
    ("replace", "replace_all"),
    ("content", "new_string"),
    ("find", "old_string"),
];

/// Common `edits[]`-item aliases mapped to the canonical item keys.
const EDIT_FILE_ITEM_ALIASES: &[(&str, &str)] = &[
    ("new_text", "new_string"),
    ("old_text", "old_string"),
    ("old_str", "old_string"),
    ("new_str", "new_string"),
    ("target", "old_string"),
    ("replacement", "new_string"),
    ("content", "new_string"),
    ("find", "old_string"),
    ("replace", "new_string"),
];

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

/// Minimal [`grep_searcher::Sink`]: records the byte range (within the
/// searched text) of every matching line. One entry per match.
struct MatchSink<'a> {
    ranges: &'a mut Vec<std::ops::Range<usize>>,
}

impl grep_searcher::Sink for MatchSink<'_> {
    type Error = std::io::Error;

    fn matched(
        &mut self,
        _searcher: &grep_searcher::Searcher,
        mat: &grep_searcher::SinkMatch<'_>,
    ) -> Result<bool, Self::Error> {
        self.ranges.push(mat.bytes_range_in_buffer());
        Ok(true)
    }
}

/// Result of one `run_search` pass: matched `rel:line:text` lines (sorted
/// before truncation by the caller), files skipped along the way (oversized
/// or non-UTF8), and whether the pass ran case-insensitively (drives the
/// fallback header in [`SearchOut::render`]).
#[derive(Default)]
struct SearchOut {
    matches: Vec<String>,
    skipped: Vec<String>,
    case_insensitive: bool,
    /// Set when the walk stopped because the scanned-file ceiling was hit:
    /// the render contract appends an explicit truncation note so the model
    /// sees the search was incomplete.
    truncated_file_cap: bool,
}

impl SearchOut {
    /// Render the deterministic output contract: fallback header, match-count
    /// header, indented matches, truncation note, and the skipped-file footer
    /// (always printed when anything was skipped — the model must see the
    /// blind spots of the search).
    fn render(&self, query: &str) -> String {
        let mut out = String::new();
        if self.matches.is_empty() && self.skipped.is_empty() {
            return "No matches found.".to_string();
        }
        if self.case_insensitive {
            out.push_str("[No exact-case matches; showing case-insensitive matches:]\n");
        }
        use std::fmt::Write;
        let _ = writeln!(out, "{} match(es) for '{query}':", self.matches.len());
        for m in &self.matches {
            let _ = writeln!(out, "  {m}");
        }
        if !self.skipped.is_empty() {
            let _ = writeln!(
                out,
                "  ({} file(s) skipped: oversized (>= 500 KB), binary, or non-UTF8)",
                self.skipped.len()
            );
        }
        if self.truncated_file_cap {
            let _ = writeln!(
                out,
                "  (search truncated: the {}-file scan ceiling was reached; \
                 narrow the path to search a smaller subtree)",
                MAX_SEARCH_FILES
            );
        }
        out
    }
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
    /// Span-scoped syntax gate mode for `edit_file` (from
    /// `config.ast_gate_mode`). `SpanWorsening` (the default) rejects edits
    /// that strictly increase ERROR/MISSING node counts inside the edited
    /// span; `Off` commits every edit that matched.
    #[cfg(feature = "ast")]
    ast_gate_mode: crate::config::AstGateMode,
}

impl FsExecutor {
    /// Construct with the tight single-root policy (workspace only). This is
    /// what the eval replay runner uses, where only the workspace may be
    /// touched.
    pub fn new(root: &Path) -> Result<Self, FsError> {
        let policy = SandboxPolicy::workspace_only(root);
        Ok(Self {
            policy,
            base: None,
            #[cfg(feature = "ast")]
            ast_gate_mode: crate::config::AstGateMode::default(),
        })
    }

    /// Construct with an explicit [`SandboxPolicy`] (e.g. the production policy
    /// built by [`crate::tools::CompositeExecutor::with_config`], which adds the
    /// read-only state dir and, on Linux, the system read roots).
    pub fn with_policy(policy: SandboxPolicy) -> Self {
        Self {
            policy,
            base: None,
            #[cfg(feature = "ast")]
            ast_gate_mode: crate::config::AstGateMode::default(),
        }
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

    /// Set the span-scoped syntax gate mode for `edit_file`
    /// (from `config.ast_gate_mode`).
    #[cfg(feature = "ast")]
    pub fn with_ast_gate_mode(mut self, mode: crate::config::AstGateMode) -> Self {
        self.ast_gate_mode = mode;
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
        self.base
            .as_deref()
            .unwrap_or_else(|| self.policy.workspace_root())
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

    /// Read a resolved file's text through its anchored root when one
    /// exists, so an edit's read cannot be redirected by a symlink swap.
    /// The anchored read requires the canonical target spelling (cap-std
    /// refuses symlinked final components), so the resolved path is
    /// canonicalized before the anchored walk; the plain fallback keeps the
    /// original spelling for roots without an anchor.
    fn read_text_anchored(&self, resolved: &Path) -> Result<String, FsError> {
        match self.policy.anchor_root(resolved) {
            Some(root) => {
                let canonical = dunce::canonicalize(resolved)
                    .map_err(|e| FsError::Io(std::io::Error::new(e.kind(), e.to_string())))?;
                let bytes = super::sandbox::cap::read_to_bytes(root, &canonical)
                    .map_err(|e| FsError::Io(std::io::Error::new(e.kind(), e.to_string())))?;
                String::from_utf8(bytes).map_err(|e| {
                    FsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                })
            }
            None => fs::read_to_string(resolved).map_err(FsError::Io),
        }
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
        // Guard against non-regular files (FIFOs, sockets, device nodes):
        // opening one for reading would block a tokio worker thread on an
        // unbounded read. `std::fs::metadata` follows symlinks, so a symlink
        // to a regular file passes while a symlink to a FIFO or device is
        // still refused here instead of hanging.
        let meta = fs::metadata(&resolved)?;
        if !meta.is_file() {
            // The error always names a concrete path: the requested one when
            // non-empty, otherwise the resolved path (an empty `path` argument
            // must never surface as an empty location in the message).
            let shown = if path.is_empty() {
                resolved.display().to_string()
            } else {
                path.to_string()
            };
            return Err(FsError::InvalidArgs(format!(
                "Cannot read non-regular file (FIFO, socket, or device): {shown}"
            )));
        }
        let ext = resolved.extension().and_then(|e| e.to_str()).unwrap_or("");
        let is_pdf = ext.eq_ignore_ascii_case("pdf");
        let is_image = matches!(
            ext.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp"
        );
        // PDFs are parsed fully in memory, so bound the file size before
        // reading (50 MiB ceiling).
        const MAX_PDF_BYTES: u64 = 50 * 1024 * 1024;
        // Capability-rooted read: when the target sits under a policy root,
        // the bytes flow through the anchored directory handle so a symlink
        // swap between resolution and open cannot redirect the read; the
        // anchored read's failures surface with the same error kinds the
        // plain path I/O always produced.
        let anchored_bytes = || -> Result<Vec<u8>, FsError> {
            match self.policy.anchor_root(&resolved) {
                Some(root) => {
                    // The anchored read requires the canonical target
                    // spelling (cap-std refuses symlinked final components);
                    // `resolved` is already policy-classified, so canonicalizing
                    // it here cannot widen what the read may touch.
                    let canonical = dunce::canonicalize(&resolved)
                        .map_err(|e| FsError::Io(std::io::Error::new(e.kind(), e.to_string())))?;
                    super::sandbox::cap::read_to_bytes(root, &canonical)
                        .map_err(|e| FsError::Io(std::io::Error::new(e.kind(), e.to_string())))
                }
                None => fs::read(&resolved).map_err(FsError::Io),
            }
        };
        let content = if is_pdf {
            if meta.len() > MAX_PDF_BYTES {
                return Err(FsError::InvalidArgs(format!(
                    "PDF file '{}' exceeds the 50 MiB ceiling ({} bytes)",
                    resolved.display(),
                    meta.len()
                )));
            }
            let bytes = anchored_bytes()?;
            let pdf_res = super::web::extract_pdf_text(&bytes, None)
                .map_err(|e| FsError::InvalidArgs(format!("PDF parse error: {e}")))?;
            pdf_res.text
        } else if is_image {
            let bytes = anchored_bytes()?;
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
            let bytes = anchored_bytes()?;
            String::from_utf8(bytes)
                .map_err(|e| FsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))?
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

        // AST gate: with the `ast` feature enabled, parse the candidate
        // content in memory before committing it. Under `Strict` a grammar
        // ERROR/UNDEFINED/MISSING node refuses the write; under the default
        // modes the file is written cleanly and the result carries a concise
        // warning instead, so polyglot / mixed-language files (a `.py.c`
        // pair, header/impl splits) are never false-rejected.
        #[cfg(feature = "ast")]
        let mut warning = String::new();
        #[cfg(feature = "ast")]
        if super::ast::validate_file_syntax(&resolved, content).is_err() {
            if self.ast_gate_mode == crate::config::AstGateMode::Strict {
                return Err(FsError::EditError(format!(
                    "SyntaxValidationError: write introduces syntax errors in {path}. No write performed. Verify the file with its compiler/linter."
                )));
            }
            let count = super::ast::count_syntax_errors(&resolved, content)
                .unwrap_or_default()
                .max(1);
            let label = super::ast::infer_lang_by_extension(&resolved)
                .map(|l| l.to_string())
                .unwrap_or_else(|| "grammar".to_string());
            warning = format!(
                "\n[AST warning: tree-sitter reported {count} syntax issue(s) in the {label} parse of this file — verify with compiler/linter]"
            );
        }

        self.atomic_write(&resolved, content)?;
        let lines = content.lines().count();
        #[cfg(feature = "ast")]
        return Ok(format!(
            "Successfully wrote {} ({} lines){warning}",
            resolved.display(),
            lines
        ));
        #[cfg(not(feature = "ast"))]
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

    /// Normalize typographic smart quotes to their ASCII equivalents so a
    /// model-authored target still matches file content pasted from rich
    /// text: the curly single quotes map to ASCII apostrophe and the
    /// curly double quotes to ASCII quote. Applied to both sides before
    /// matching; files are never rewritten beyond the replaced spans.
    fn normalize_smart_quotes(text: &str) -> String {
        Self::normalize_smart_quotes_charwise(text).iter().collect()
    }

    /// Map a byte offset in the LF-folded view of a smart-quote-normalized
    /// text back to a byte offset in that normalized text: folding removed
    /// one CR per CRLF, so every offset after `k` folded CRLFs shifts right
    /// by `k` bytes.
    fn lf_view_to_norm_original(norm_original: &str, lf_offset: usize) -> usize {
        // The LF view drops the CR of every CRLF pair, so an LF-view byte
        // offset maps into the normalized text after skipping the same number
        // of non-CR bytes plus every CR passed along the way. Byte-exact.
        let mut consumed = 0usize;
        let mut crs = 0usize;
        let bytes = norm_original.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() && consumed < lf_offset {
            if bytes[i] == b'\r' {
                crs += 1;
            } else {
                consumed += 1;
            }
            i += 1;
        }
        lf_offset + crs
    }

    /// Char-wise variant of [`Self::normalize_smart_quotes`]: every input
    /// char maps to exactly one output char, so output index `i` corresponds
    /// to input char index `i`. That correspondence lets a match found in the
    /// normalized text be mapped back to original byte spans cleanly (curly
    /// quotes and their ASCII equivalents are both one char wide).
    fn normalize_smart_quotes_charwise(text: &str) -> Vec<char> {
        text.chars()
            .map(|ch| match ch {
                '‘' | '’' => '\'',
                '“' | '”' => '\"',
                other => other,
            })
            .collect()
    }

    /// Byte offset of every char boundary in `text`, indexed by char position:
    /// `offsets[i]` is the byte offset of the `i`-th char, and `offsets[n]`
    /// (where `n` is the char count) is the total byte length. Because
    /// smart-quote normalization is char-preserving, a char index found in the
    /// normalized text maps to a valid char-boundary byte offset in the
    /// original through this table in O(1).
    fn orig_byte_offsets(text: &str) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(text.chars().count() + 1);
        offsets.push(0usize);
        for (byte_idx, ch) in text.char_indices() {
            let _ = ch;
            offsets.push(byte_idx + ch.len_utf8());
        }
        offsets
    }

    /// Apply a batch of edits atomically: every target must match uniquely
    /// (after smart-quote normalization), no two edits may overlap, and the
    /// fully-rewritten content passes the same AST syntax gate as a single
    /// edit before anything is written.
    fn edit_file_multi(&self, path: &str, edits: &[(String, String)]) -> Result<String, FsError> {
        if edits.is_empty() {
            return Err(FsError::EditError(
                "edits array is empty; nothing to apply".into(),
            ));
        }
        let resolved = self.resolve_write(path)?;
        if !resolved.exists() {
            return Err(FsError::InvalidArgs(format!(
                "File not found for edit: {path}"
            )));
        }
        let original = self.read_text_anchored(&resolved)?;
        // TOCTOU guard baseline: the fingerprint of the file as just read. The
        // pre-write re-check below refuses to commit when anything else
        // rewrote the file between this read and the atomic write.
        let read_fingerprint = file_fingerprint(&resolved, &original);

        // Smart-quote + LF normalization on BOTH sides: matches run against
        // the LF-normalized, smart-quote-folded view of the original and map
        // back to original byte spans, so a CRLF file matches an LF-authored
        // target (and vice versa) and a curly-quoted file matches an
        // ASCII-quoted target.
        let norm_original: String = Self::normalize_smart_quotes_charwise(&original)
            .iter()
            .collect();
        let match_base: String = norm_original.replace("\r\n", "\n");

        // Resolve every edit against the ORIGINAL content (normalized on both
        // sides), then apply right-to-left so earlier byte offsets stay
        // valid. Match failures name the offending `edits[i]` index and carry
        // self-correction context (near-miss lines for 0 matches, 1-based
        // match lines for ambiguous targets) so the caller can fix the edit
        // in one turn without re-reading.
        let mut spans: Vec<(usize, usize, String, usize)> = Vec::new();
        // The char-boundary table is built once for the whole batch:
        // smart-quote normalization is char-preserving, so every edit's
        // LF-view offsets map through the same table.
        let orig_offsets = Self::orig_byte_offsets(&original);
        for (i, (old, new)) in edits.iter().enumerate() {
            if old.is_empty() {
                return Err(FsError::EditError(format!(
                    "edits[{i}]: old_string cannot be empty"
                )));
            }
            let match_old: String = Self::normalize_smart_quotes(old).replace("\r\n", "\n");
            // LF-view offsets map through the smart-quote-normalized text to
            // exact original-file byte offsets via the char-boundary table,
            // so multi-byte chars (smart quotes, em-dashes) before the match
            // never shift the splice.
            let mut matches: Vec<(usize, usize)> = Vec::new();
            let mut search_from = 0usize;
            while let Some(rel) = match_base[search_from..].find(&match_old) {
                let match_start = search_from + rel;
                let match_end = match_start + match_old.len();
                let norm_start = Self::lf_view_to_norm_original(&norm_original, match_start);
                let norm_end = Self::lf_view_to_norm_original(&norm_original, match_end);
                let start_char = norm_original[..norm_start].chars().count();
                let end_char = norm_original[..norm_end].chars().count();
                let Some(&byte_start) = orig_offsets.get(start_char) else {
                    break;
                };
                let Some(&byte_end) = orig_offsets.get(end_char) else {
                    break;
                };
                matches.push((byte_start, byte_end));
                search_from = match_end.max(match_start + 1);
            }
            if matches.is_empty() {
                let hint = Self::miss_hint(&original, old, new);
                return Err(FsError::EditError(format!(
                    "edits[{i}]: Target content not found in file: {path}.{hint} Verify the exact lines and relative indentation against the context above before retrying."
                )));
            }
            if matches.len() > 1 {
                let lines = Self::match_lines(&original, &matches);
                return Err(FsError::EditError(format!(
                    "edits[{i}]: AmbiguousTargetError: target content found {} times in file: {path} (lines: {}). Provide a longer unique target. No write performed.",
                    matches.len(),
                    lines
                )));
            }
            let (start, end) = matches[0];
            spans.push((start, end, new.clone(), i));
        }

        // Overlap rejection: sorted by start; any span starting before
        // the previous span ends is rejected (atomic all-or-nothing).
        spans.sort_by_key(|(start, _, _, _)| *start);
        for w in spans.windows(2) {
            if w[1].0 < w[0].1 {
                return Err(FsError::EditError(format!(
                    "edits overlap in {path}: byte ranges collide. No write performed."
                )));
            }
        }

        let mut updated = original.clone();
        // Re-spell each replacement in the file's own line-ending style so a
        // CRLF batch never introduces bare LFs (and vice versa).
        let file_style = line_ending_style(&original);
        for (start, end, new, _) in spans.iter().rev() {
            let spelled = normalize_line_endings(new, file_style);
            updated.replace_range(*start..*end, &spelled);
        }

        // Span-scoped AST gate: same policy as the single-edit path — reject
        // only when the batch strictly increases ERROR/MISSING node counts
        // inside the edited spans' line windows (±2 lines).
        // `AstGateMode::Off` commits every matched batch.
        #[cfg(feature = "ast")]
        if self.ast_gate_mode != crate::config::AstGateMode::Off {
            let windows: Vec<(usize, usize)> = spans
                .iter()
                .map(|(start, end, _, _)| {
                    let start_line = original[..*start].matches('\n').count() + 1;
                    let end_line = original[..(*end).min(original.len())].matches('\n').count() + 1;
                    (start_line, end_line.max(start_line))
                })
                .collect();
            let before = super::ast::count_syntax_errors_in_windows(&resolved, &original, &windows)
                .unwrap_or(0);
            let after = super::ast::count_syntax_errors_in_windows(&resolved, &updated, &windows)
                .unwrap_or(0);
            if after > before {
                return Err(FsError::EditError(format!(
                    "SyntaxValidationError: edits worsen syntax errors inside the edited spans in {path} ({before} -> {after} error node(s)). No write performed."
                )));
            }
        }

        confirm_unchanged_before_write(&resolved, &read_fingerprint)?;
        self.atomic_write(&resolved, &updated)?;
        Ok(format!(
            "Applied {} edit(s) to {}",
            edits.len(),
            resolved.display()
        ))
    }

    fn edit_file(
        &self,
        path: &str,
        target: &str,
        replacement: &str,
        replace_all: bool,
    ) -> Result<String, FsError> {
        if target.is_empty() {
            return Err(FsError::EditError("old_string cannot be empty".into()));
        }
        let resolved = self.resolve_write(path)?;
        if !resolved.exists() {
            return Err(FsError::InvalidArgs(format!(
                "File not found for edit: {path}"
            )));
        }
        let original = self.read_text_anchored(&resolved)?;
        // TOCTOU guard baseline: the fingerprint of the file as just read. The
        // pre-write re-check below refuses to commit when anything else
        // rewrote the file between this read and the atomic write.
        let read_fingerprint = file_fingerprint(&resolved, &original);

        // Smart-quote + line-ending normalization on BOTH sides: the match
        // runs against the LF-normalized, smart-quote-folded view of the
        // file, so a CRLF file matches an LF-authored target (and vice
        // versa) and a curly-quoted file matches an ASCII-quoted target.
        // Match spans map back to original byte offsets before splicing, and
        // the replacement is re-spelled in the file's own line-ending style,
        // so a CRLF file never gains bare LFs and an LF file never gains CRs.
        let norm_original: String = Self::normalize_smart_quotes_charwise(&original)
            .iter()
            .collect();
        let match_base: String = norm_original.replace("\r\n", "\n");
        let match_target: String = Self::normalize_smart_quotes(target).replace("\r\n", "\n");

        // Tier 1: Exact substring match against the LF-normalized,
        // smart-quote-folded view of the file. Match spans map back to
        // original byte offsets before splicing.
        // (effective target text, original-text match spans)
        let exact_candidate: Option<(String, Vec<(usize, usize)>)> =
            if match_base.contains(&match_target) {
                let orig_offsets = Self::orig_byte_offsets(&original);
                let mut spans: Vec<(usize, usize)> = Vec::new();
                let mut search_from = 0usize;
                while let Some(rel) = match_base[search_from..].find(&match_target) {
                    let match_start = search_from + rel;
                    let match_end = match_start + match_target.len();
                    // LF-view offset -> smart-quote-normalized byte offset ->
                    // original byte offset. Smart-quote folding is
                    // char-preserving, so normalized char indices double as
                    // original char indices for the offset table.
                    let norm_start = Self::lf_view_to_norm_original(&norm_original, match_start);
                    let norm_end = Self::lf_view_to_norm_original(&norm_original, match_end);
                    let start_char = norm_original[..norm_start].chars().count();
                    let end_char = norm_original[..norm_end].chars().count();
                    let Some(&byte_start) = orig_offsets.get(start_char) else {
                        break;
                    };
                    let Some(&byte_end) = orig_offsets.get(end_char) else {
                        break;
                    };
                    spans.push((byte_start, byte_end));
                    search_from = match_end.max(match_start + 1);
                }
                if spans.is_empty() {
                    None
                } else {
                    Some((original[spans[0].0..spans[0].1].to_string(), spans))
                }
            } else {
                None
            };

        let not_found_msg = |path: &str, original: &str, target: &str| {
            let hint = Self::miss_hint(original, target, replacement);
            format!(
                "Target content not found in file: {path}.{hint} Verify the exact lines and relative indentation against the context above before retrying."
            )
        };

        // Byte spans of every matched site in `original`, in document order.
        // The span-scoped AST gate scores these regions plus the union of the
        // post-edit inserted spans (±4-line cascade margin).
        let mut gate_spans: Vec<(usize, usize)> = Vec::new();
        // Per-site effective (original-spelling, replacement-spelling) pairs in
        // document order. Tier 1 (exact substring) replaces every occurrence
        // with the same normalized replacement, so all sites share one pair.
        let (updated, count, effective_pairs) = if let Some((eff_target, spans)) = exact_candidate {
            let matches: Vec<usize> = spans.iter().map(|(start, _)| *start).collect();
            gate_spans.extend(spans.iter().copied());
            let count = matches.len();
            if count == 0 {
                return Err(FsError::EditError(not_found_msg(path, &original, target)));
            }
            if count > 1 && !replace_all {
                let candidate_lines: Vec<String> = matches
                    .iter()
                    .map(|idx| (original[..*idx].matches('\n').count() + 1).to_string())
                    .collect();
                return Err(FsError::EditError(format!(
                    "AmbiguousTargetError: old_string found {count} times in file: {path} (candidate lines: {}). \
                     Provide a longer unique target or pass replace_all: true. No write performed.",
                    candidate_lines.join(", ")
                )));
            }
            // Re-spell the replacement in the FILE's line-ending style so the
            // splice never introduces the opposite ending: a CRLF file keeps
            // CRLF, an LF file stays LF.
            let file_style = line_ending_style(&original);
            let effective_replacement = normalize_line_endings(replacement, file_style);
            // Replace the matched original-text spans right-to-left so earlier
            // byte offsets stay valid.
            let mut out = original.clone();
            let mut sorted = spans;
            sorted.sort_unstable();
            sorted.reverse();
            for (start, end) in sorted {
                out.replace_range(start..end, &effective_replacement);
            }
            (out, count, vec![(eff_target, effective_replacement)])
        } else {
            // Tier 2 & Tier 3: Resilient line-based matching (trailing whitespace & relative indentation alignment)
            let target_lines: Vec<&str> = target.lines().collect();
            if target_lines.is_empty() {
                return Err(FsError::EditError("old_string cannot be empty".into()));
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
                return Err(FsError::EditError(not_found_msg(path, &original, target)));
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
                return Err(FsError::EditError(not_found_msg(path, &original, target)));
            }

            if candidates.len() > 1 && !replace_all {
                let candidate_lines: Vec<String> = candidates
                    .iter()
                    .map(|c| c.start_line.to_string())
                    .collect();
                return Err(FsError::EditError(format!(
                    "AmbiguousTargetError: old_string found {} times in file: {path} (candidate lines: {}). \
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
            // The replacement is assembled with LF separators, then re-spelled
            // into the file's own line-ending style through the same
            // `line_ending_style(&original)` mapping the Tier-1 splice uses,
            // so a CRLF file never gains bare LFs and an LF file never gains
            // CRs — including on mixed-EOL files.
            let file_style = line_ending_style(&original);
            let newline_sep = "\n";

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

            gate_spans.extend(candidates.iter().map(|c| (c.byte_start, c.byte_end)));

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
                // Re-spell the spliced replacement in the file's own
                // line-ending style (the same mapping the Tier-1 path uses).
                let reindented = normalize_line_endings(&reindented, file_style);

                updated.replace_range(cand.byte_start..cand.byte_end, &reindented);
                effective_pairs.push((cand_raw.to_string(), reindented));
            }
            effective_pairs.reverse();

            (updated, count, effective_pairs)
        };

        // Span-scoped AST gate (`config.ast_gate_mode`): reject the edit ONLY
        // when it strictly increases the count of ERROR/MISSING nodes inside
        // the union of the pre-edit and post-edit line windows of every
        // replacement site, each expanded by a ±4-line cascade margin so a
        // deleted brace whose ERROR nodes cascade slightly below the edit is
        // still caught. Parser quirks elsewhere in the file — pre-existing
        // breakage, macro bodies, embedded blocks — never veto a valid edit.
        // `AstGateMode::Off` commits every edit that matched.
        #[cfg(feature = "ast")]
        if self.ast_gate_mode != crate::config::AstGateMode::Off {
            // One window per matched site: the union of the matched region's
            // line span in the pre-edit text and the inserted text's line span
            // in the post-edit text, padded by ±4 lines on both ends. Walked
            // in post-edit order: `effective_pairs` is reverse-document order,
            // so the cursor advances through `updated` backwards. EVERY site
            // of a `replace_all` contributes a window, so a syntax error
            // introduced at any single site is caught by the gate.
            let mut windows: Vec<(usize, usize)> = Vec::new();
            let mut cursor = updated.len();
            for (pre, post) in gate_spans.iter().zip(effective_pairs.iter()) {
                let pre_start = pre.0;
                let pre_end = pre.1.min(original.len());
                let start_line = original[..pre_start].matches('\n').count() + 1;
                let end_line = original[..pre_end].matches('\n').count() + 1;
                let post_end = cursor;
                let post_start = cursor.saturating_sub(post.1.len());
                let post_start_line = updated[..post_start].matches('\n').count() + 1;
                let post_end_line =
                    updated[..post_end.min(updated.len())].matches('\n').count() + 1;
                cursor = post_start;
                let lo = start_line.min(post_start_line).saturating_sub(4);
                let hi = end_line.max(post_end_line) + 4;
                windows.push((lo, hi));
            }
            let before = super::ast::count_syntax_errors_in_windows(&resolved, &original, &windows)
                .unwrap_or(0);
            let after = super::ast::count_syntax_errors_in_windows(&resolved, &updated, &windows)
                .unwrap_or(0);
            if after > before {
                let offender =
                    Self::single_edit_offender_note(&updated, replacement, &effective_pairs);
                return Err(FsError::EditError(format!(
                    "SyntaxValidationError: edit worsens syntax errors inside the edited span in {path} ({before} -> {after} error node(s)). No write performed.{offender}"
                )));
            }
        }

        confirm_unchanged_before_write(&resolved, &read_fingerprint)?;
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

        // Breadth-first walk bounded by `max_depth`; IGNORED_DIRS pruned.
        let mut level = vec![(resolved.clone(), 0usize)];
        let mut degraded = false;
        while !level.is_empty() && !truncated {
            let mut next = Vec::new();
            level.sort_by(|a, b| a.0.file_name().cmp(&b.0.file_name()));
            for (dir, depth) in level.drain(..) {
                let entries = match fs::read_dir(&dir) {
                    Ok(e) => e,
                    Err(_) => {
                        degraded = true;
                        continue;
                    }
                };
                let mut children: Vec<_> = entries.filter_map(|e| e.ok()).collect();
                children.sort_by_key(|e| e.file_name());
                for entry in children {
                    if items.len() >= max_items {
                        truncated = true;
                        break;
                    }
                    let path = entry.path();
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if IGNORED_DIRS.contains(&name.as_str()) {
                        continue;
                    }
                    let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
                    let rel = path.strip_prefix(&resolved).unwrap_or(&path);
                    let rel_str = rel.to_string_lossy().to_string();
                    let kind = if is_dir { "dir" } else { "file" };
                    items.push((kind.to_string(), rel_str));
                    if is_dir && depth + 1 < max_depth {
                        next.push((path, depth + 1));
                    }
                }
                if truncated {
                    break;
                }
            }
            level = next;
        }
        if degraded {
            partial = true;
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
        // One unified search stack (ripgrep's own `ignore` walker + `grep`
        // searcher) for every path shape — single file, git repo, non-git
        // directory, or an allowed out-of-root read path. `ignore` honours
        // `.gitignore` when a repo is present and degrades to a plain walk
        // otherwise, so no `git` subprocess is ever spawned and the git /
        // non-git branches cannot drift apart.
        let single_file = resolved.is_file();
        let base = if single_file {
            resolved
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        } else {
            resolved.clone()
        };
        let matcher = grep_regex::RegexMatcherBuilder::new()
            .case_insensitive(false)
            .fixed_strings(true)
            .build(query)
            .map_err(|e| FsError::InvalidArgs(format!("invalid search pattern: {e}")))?;
        let mut out = self.run_search(
            &base,
            &matcher,
            max_results,
            single_file.then_some(resolved.as_path()),
        )?;
        // Exact-case miss with casing to vary: ASCII case-insensitive retry
        // under the documented fallback header (same contract as before).
        if out.matches.is_empty() && out.skipped.is_empty() && pattern_is_ascii_alpha(query) {
            let ci_matcher = grep_regex::RegexMatcherBuilder::new()
                .case_insensitive(true)
                .fixed_strings(true)
                .build(query)
                .map_err(|e| FsError::InvalidArgs(format!("invalid search pattern: {e}")))?;
            let ci = self.run_search(&base, &ci_matcher, max_results, None)?;
            if !ci.matches.is_empty() {
                out = ci;
                out.case_insensitive = true;
            }
        }
        Ok(out.render(query))
    }

    /// Walk `base` with the ripgrep `ignore` crate (respects `.gitignore`,
    /// skips hidden files and the usual build/venv noise via
    /// [`IGNORED_DIRS`]) and collect matching lines with `grep-searcher`.
    /// Files are searched in sorted-path order and the emitted matches are
    /// sorted before truncation, so output is deterministic across platforms
    /// and runs.
    fn run_search(
        &self,
        base: &Path,
        matcher: &grep_regex::RegexMatcher,
        max_results: usize,
        only_file: Option<&Path>,
    ) -> Result<SearchOut, FsError> {
        let mut out = SearchOut::default();
        // One searcher for the whole pass: its construction is query-independent
        // state, so building it per file would be pure waste.
        let mut searcher = grep_searcher::SearcherBuilder::new().build();
        let mut paths: Vec<PathBuf> = Vec::new();
        // `ignore`'s walker: honours `.gitignore` (and the other standard
        // ignore files) when a repo is present, degrades to a plain walk
        // otherwise. The hard safety exclusions (IGNORED_DIRS, `.env*`) stay
        // on top via the filter callbacks — an ignore file can never
        // re-include them, and a plain (non-git) walk still skips them.
        let mut builder = ignore::WalkBuilder::new(base);
        builder
            .follow_links(false)
            .git_ignore(true)
            .require_git(true)
            .hidden(true)
            .ignore(true)
            .parents(true)
            .filter_entry(|entry| {
                let name = entry.file_name().to_string_lossy();
                !IGNORED_DIRS.contains(&name.as_ref()) && !is_env_file(&name)
            });
        for result in builder.build() {
            let entry = match result {
                Ok(e) => e,
                Err(_) => continue,
            };
            // Regular files only: never descend into or read through a
            // symlink; `.git` never appears (IGNORED_DIRS + hidden).
            let Some(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            if entry.path_is_symlink() {
                // Never read through a symlink: it could point outside the
                // sandbox's write roots.
                continue;
            }
            paths.push(entry.into_path());
        }
        paths.sort();

        if paths.len() > MAX_SEARCH_FILES {
            out.truncated_file_cap = true;
            paths.truncate(MAX_SEARCH_FILES);
        }

        for path in paths {
            if out.matches.len() >= max_results {
                break;
            }
            if let Some(only) = only_file
                && path != only
            {
                continue;
            }
            let rel = path.strip_prefix(base).unwrap_or(&path);
            let rel_str = rel.to_string_lossy().to_string();
            let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            if size >= 500_000 {
                out.skipped
                    .push(format!("{} (skipped-oversize: >= 500 KB)", rel_str));
                continue;
            }
            let Ok(content) = fs::read(&path) else {
                continue;
            };
            // Content-sniffed binary detection (NUL byte heuristic via
            // `content_inspector`): binary files are skipped silently, the
            // way ripgrep treats them.
            if !content_inspector::inspect(&content).is_text() {
                continue;
            }
            let Ok(text) = String::from_utf8(content) else {
                out.skipped.push(format!("{} (skipped-non-utf8)", rel_str));
                continue;
            };
            let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
            {
                let mut sink = MatchSink {
                    ranges: &mut ranges,
                };
                if searcher
                    .search_slice(matcher, text.as_bytes(), &mut sink)
                    .is_err()
                {
                    continue;
                }
            }
            for range in ranges {
                if out.matches.len() >= max_results {
                    break;
                }
                let line_start = match text[..range.start].rfind('\n') {
                    Some(pos) => pos + 1,
                    None => 0,
                };
                let line_end = text[line_start..range.end]
                    .find('\n')
                    .map(|pos| line_start + pos)
                    .unwrap_or(range.end);
                let line_no = text[..line_start].matches('\n').count() + 1;
                let line = text[line_start..line_end].trim_end_matches('\r');
                out.matches.push(format!(
                    "{rel_str}:{line_no}:{}",
                    truncate_line(line, MAX_SEARCH_LINE_CHARS)
                ));
            }
        }

        out.matches.sort();
        out.matches.truncate(max_results);
        out.skipped.sort();
        Ok(out)
    }

    fn atomic_write(&self, target: &Path, content: &str) -> Result<(), FsError> {
        atomic_write_with_root(self.policy.anchor_root(target), target, content)
    }
}

/// Atomic file write shared by [`FsExecutor::atomic_write`] and the `ast`
/// tools (`ast_replace`). `tempfile::NamedTempFile::new_in(parent)` creates
/// the temp file with 0600 on the same filesystem as the target, so
/// `persist`'s rename is atomic; the pre-existing file mode (if any) is
/// captured and restored so a rewrite never downgrades permissions. Every
/// failure maps to [`FsError::Io`] and leaves the target untouched.
pub(crate) fn atomic_write(target: &Path, content: &str) -> Result<(), FsError> {
    atomic_write_with_root(None, target, content)
}

/// The anchored variant of [`atomic_write`]: when `root` is supplied and
/// contains the (canonicalized) target, the write goes through the
/// capability-rooted temp+rename so a symlink swap between resolution and
/// open cannot redirect it; otherwise the plain path-anchored write runs.
pub(crate) fn atomic_write_with_root(
    root: Option<&Path>,
    target: &Path,
    content: &str,
) -> Result<(), FsError> {
    if let Some(root) = root {
        // The anchor must be the canonical root: the resolved target and the
        // rooted walk only share a spelling when both sides are canonical.
        let root = dunce::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let resolved = dunce::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
        if resolved.starts_with(&root) {
            // The anchored write is a pure hardening layer: any failure of
            // the rooted walk (a symlinked or non-directory intermediate
            // component, a platform quirk) falls through to the plain
            // same-directory atomic write, which surfaces exactly the IO
            // error the unanchored path always did.
            if super::sandbox::cap::write_file_atomic(&root, &resolved, content.as_bytes()).is_ok()
            {
                return Ok(());
            }
        }
    }
    atomic_write_unanchored(target, content)
}

fn atomic_write_unanchored(target: &Path, content: &str) -> Result<(), FsError> {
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
    // The content is already committed by `persist` at this point, so a
    // failed mode restore is logged and ignored rather than surfacing a
    // spurious `Err` for a write that succeeded.
    if let Some(perms) = original_perms
        && let Err(e) = fs::set_permissions(target, perms)
    {
        eprintln!(
            "[atomic_write] WARNING: wrote {} but could not restore its \
             original permissions: {e}",
            target.display()
        );
    }
    Ok(())
}

/// Directories skipped during recursive walks (shared with [`super::ast`]).
pub(crate) const IGNORED_DIRS: &[&str] = &[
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
        // Mixed and undetermined files: the text already carries LF
        // separators, so it is passed through untouched (never re-spelled).
        _ => text.to_string(),
    }
}

/// TOCTOU fingerprint captured when a file is read for editing: the (mtime,
/// byte length) pair the edit's byte offsets were computed against.
#[derive(PartialEq, Eq)]
struct ReadFingerprint {
    mtime: Option<std::time::SystemTime>,
    len: u64,
}

/// Fingerprint of `content` as it currently sits on disk (best effort: an
/// unreadable mtime is simply absent from the fingerprint).
fn file_fingerprint(path: &Path, content: &str) -> ReadFingerprint {
    let mtime = fs::metadata(path).and_then(|m| m.modified()).ok();
    ReadFingerprint {
        mtime,
        len: content.len() as u64,
    }
}

/// Pre-write TOCTOU guard: refuse to commit an edit when the file changed on
/// disk (mtime or byte length) after it was read, so a concurrent external
/// rewrite can never be silently clobbered. The caller must re-read the file
/// and retry the edit against the fresh content.
fn confirm_unchanged_before_write(path: &Path, expected: &ReadFingerprint) -> Result<(), FsError> {
    let meta = fs::metadata(path).map_err(FsError::Io)?;
    let mtime = meta.modified().ok();
    if mtime != expected.mtime || meta.len() != expected.len {
        return Err(FsError::EditError(format!(
            "file changed on disk after it was read ({}); re-read the file and retry the edit. No write performed.",
            path.display()
        )));
    }
    Ok(())
}

impl FsExecutor {
    /// 1-based line numbers of every match, capped at 10 entries with a
    /// trailing count note. Used by the multi-match (AmbiguousTargetError)
    /// diagnostics so the model can add surrounding context immediately.
    fn match_lines(original: &str, matches: &[(usize, usize)]) -> String {
        let mut lines: Vec<usize> = matches
            .iter()
            .map(|(start, _)| original[..*start].matches('\n').count() + 1)
            .collect();
        lines.sort_unstable();
        lines.dedup();
        const CAP: usize = 10;
        let shown: Vec<String> = lines.iter().take(CAP).map(|n| n.to_string()).collect();
        let mut out = shown.join(", ");
        if lines.len() > CAP {
            out.push_str(&format!(", ... ({} total)", lines.len()));
        }
        out
    }

    /// Recovery hint for a 0-match `edit_file` failure. Three stages, in
    /// order:
    /// 1. If `replacement` is already present in the file — and is specific
    ///    enough to identify (at least 12 chars, or multi-line) — say so: the
    ///    edit was already applied (or the target was stale), so the caller
    ///    can skip it instead of retrying. Short single-token replacements
    ///    occur naturally in unedited files, so they never claim prior
    ///    application.
    /// 2. Score every file window of the target's line count by
    ///    whitespace-insensitive line overlap and embed ±3 lines of numbered
    ///    context around the best window.
    /// 3. When no window scores at all (target longer than the file, or no
    ///    overlap signal), fall back to the first up-to-10 nearest numbered
    ///    lines so the caller still sees file content to correct against.
    fn miss_hint(original: &str, target: &str, replacement: &str) -> String {
        let specific = replacement.len() >= 12 || replacement.contains('\n');
        if specific && !replacement.is_empty() && original.contains(replacement) {
            return " The replacement text is already present in the file — this edit appears to have been applied already; verify before retrying."
                .to_string();
        }
        if let Some(hint) = Self::near_miss_hint(original, target) {
            return hint;
        }
        Self::nearest_lines_hint(original)
    }

    /// Fallback hint when window scoring finds nothing: list up to 10
    /// numbered lines (whitespace-insensitive prefix match against the
    /// target's first lines, else the file's first lines) so the caller can
    /// see real file content and recover on the next turn.
    fn nearest_lines_hint(original: &str) -> String {
        const MAX_LINES: usize = 10;
        let file_lines: Vec<&str> = original.lines().collect();
        if file_lines.is_empty() {
            return String::new();
        }
        let mut hint = String::from(" Nearest file lines (whitespace-insensitive):\n");
        for (i, line) in file_lines.iter().take(MAX_LINES).enumerate() {
            let truncated = truncate_line(line, 160);
            hint.push_str(&format!("  {}: {truncated}\n", i + 1));
        }
        if file_lines.len() > MAX_LINES {
            hint.push_str(&format!(
                "  ... ({} more lines; read the file for full context)\n",
                file_lines.len() - MAX_LINES
            ));
        }
        hint
    }

    /// Near-miss context for a 0-match failure: score every file window of
    /// the target's line count against the target with `similar`'s token
    /// diff, then embed ±3 lines of numbered file context around the best
    /// window so the model can self-correct in one turn without re-reading
    /// the file. Each line is whitespace-normalized exactly once up front;
    /// window scoring is pure diff work over those precomputed forms.
    /// Returns `None` when no window scores above zero.
    fn near_miss_hint(original: &str, target: &str) -> Option<String> {
        const CONTEXT_LINES: usize = 3;
        let file_lines: Vec<&str> = original.lines().collect();
        let target_lines: Vec<&str> = target.lines().collect();
        if file_lines.is_empty() || target_lines.is_empty() {
            return None;
        }
        let k = target_lines.len();
        let norm = |l: &str| -> String {
            l.trim()
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect::<String>()
                .to_lowercase()
        };
        // Normalize each file line ONCE; the window scan below only indexes.
        let file_normed: Vec<String> = file_lines.iter().map(|l| norm(l)).collect();
        let target_normed: Vec<String> = target_lines.iter().map(|l| norm(l)).collect();
        // Score each window by exact line matches first, then by token-level
        // similarity of the joined window (`similar`), so a one-character typo
        // still lands on the true region. Ties resolve to the earliest window.
        let mut best: Option<(usize, usize, usize)> = None;
        for start in 0..=file_normed.len().saturating_sub(k) {
            let mut score = 0usize;
            for j in 0..k {
                if !target_normed[j].is_empty() && file_normed[start + j] == target_normed[j] {
                    score += 1;
                }
            }
            let window: String = file_normed[start..start + k].join(" ");
            let target_joined: String = target_normed.join(" ");
            let diff = similar::TextDiff::from_words(&target_joined, &window);
            let similarity = diff.iter_all_changes().fold(0.0f64, |acc, change| {
                let weight = change.value().chars().count() as f64;
                match change.tag() {
                    similar::ChangeTag::Equal => acc + weight,
                    _ => acc,
                }
            });
            let (score, overlap) = (
                score,
                (similarity / target_joined.chars().count().max(1) as f64 * 100.0) as usize,
            );
            let better = match best {
                Some((bs, bo, _)) => (score, overlap) > (bs, bo),
                None => true,
            };
            if better {
                best = Some((score, overlap, start));
            }
        }
        let (score, overlap, best) = best?;
        if score == 0 && overlap == 0 {
            return None;
        }
        let lo = best.saturating_sub(CONTEXT_LINES);
        let hi = (best + k + CONTEXT_LINES).min(file_lines.len());
        let mut context =
            String::from(" Closest region in the file (±3 lines of numbered context):");
        for (i, line) in file_lines[lo..hi].iter().enumerate() {
            let line_no = lo + i + 1;
            let truncated = truncate_line(line, 160);
            context.push_str(&format!("\n  {line_no}: {truncated}"));
        }
        context.push_str("\n  Compare indentation and spacing against the requested target above.");
        Some(context)
    }

    /// Single-edit syntax-gate attribution: flags whether the replacement
    /// was an intentional deletion (empty `new_string`) so the caller can
    /// tell a deletion-induced break from a substitution one.
    #[cfg(feature = "ast")]
    fn single_edit_offender_note(
        _updated: &str,
        replacement: &str,
        _effective_pairs: &[(String, String)],
    ) -> String {
        if replacement.is_empty() {
            " The replacement deletes lines (empty new_string); ".to_string()
        } else {
            String::new()
        }
    }

    /// Reject unknown top-level / `edits[]` keys with a hint that maps the
    /// offending alias onto the canonical parameter. A typo like `new_text`
    /// must surface as a schema error, never as a silently ignored argument.
    fn validate_edit_file_args(args: &Value) -> Result<(), FsError> {
        let obj = args
            .as_object()
            .ok_or_else(|| FsError::InvalidArgs("edit_file args must be a JSON object".into()))?;
        for (key, value) in obj {
            if !EDIT_FILE_TOP_LEVEL_KEYS.contains(&key.as_str()) {
                let hint = EDIT_FILE_TOP_LEVEL_ALIASES
                    .iter()
                    .find(|(alias, _)| *alias == key.as_str())
                    .map(|(_, canonical)| format!(" (use '{canonical}')"))
                    .unwrap_or_default();
                return Err(FsError::InvalidArgs(format!(
                    "Unknown parameter '{key}'{hint} for edit_file. Accepted parameters: path, old_string, new_string, replace_all, edits."
                )));
            }
            if key == "edits" {
                if let Some(replace_all) = obj.get("replace_all")
                    && replace_all.as_bool() == Some(true)
                {
                    return Err(FsError::InvalidArgs(
                        "edit_file 'replace_all' applies only to the single old_string/new_string form; remove it when using 'edits'".into(),
                    ));
                }
                let items = value.as_array().ok_or_else(|| {
                    FsError::InvalidArgs("edit_file 'edits' must be an array".into())
                })?;
                for (i, item) in items.iter().enumerate() {
                    let item_obj = item.as_object().ok_or_else(|| {
                        FsError::InvalidArgs(format!("edits[{i}] must be an object"))
                    })?;
                    for (item_key, _) in item_obj {
                        if !EDIT_FILE_EDIT_ITEM_KEYS.contains(&item_key.as_str()) {
                            let hint = EDIT_FILE_ITEM_ALIASES
                                .iter()
                                .find(|(alias, _)| *alias == item_key.as_str())
                                .map(|(_, canonical)| format!(" (use '{canonical}')"))
                                .unwrap_or_default();
                            return Err(FsError::InvalidArgs(format!(
                                "Unknown parameter '{item_key}'{hint} in edits[{i}]. Accepted keys: old_string, new_string."
                            )));
                        }
                    }
                    let Some(new_string) = item_obj.get("new_string") else {
                        return Err(FsError::InvalidArgs(format!(
                            "edits[{i}] is missing 'new_string'. Provide new_string explicitly (use \"\" for an intentional deletion)."
                        )));
                    };
                    if !new_string.is_string() {
                        return Err(FsError::InvalidArgs(format!(
                            "edits[{i}]: 'new_string' must be a string"
                        )));
                    }
                    if let Some(old_string) = item_obj.get("old_string")
                        && !old_string.is_string()
                    {
                        return Err(FsError::InvalidArgs(format!(
                            "edits[{i}]: 'old_string' must be a string"
                        )));
                    }
                }
            }
        }
        Ok(())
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

impl FsExecutor {
    /// Execute one filesystem tool call from already-parsed arguments.
    ///
    /// Every arm performs blocking disk IO (reads, PDF/image parsing, the
    /// search walk), so [`Self::execute`] dispatches this on the blocking
    /// pool; the parse-once split lives here so `CompositeExecutor` can hand
    /// over its already-parsed `Value` without a second `from_str`.
    fn execute_parsed(&self, name: &str, args: &Value) -> Result<String, FsError> {
        match name {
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
                Self::validate_edit_file_args(args)?;
                let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
                // Batch form: `edits: [{old_string, new_string}, ...]` applied
                // atomically. Takes precedence over the single-edit form when
                // present and non-empty. `new_string` is mandatory on every
                // item (enforced by `validate_edit_file_args`): an explicit
                // `""` is an intentional deletion, a missing key is a schema
                // error and never silently defaults to an empty replacement.
                if let Some(edits) = args.get("edits").and_then(|v| v.as_array()) {
                    let mut pairs: Vec<(String, String)> = Vec::with_capacity(edits.len());
                    for e in edits {
                        let old = e
                            .get("old_string")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let new = e
                            .get("new_string")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        pairs.push((old, new));
                    }
                    if !pairs.is_empty() {
                        return self.edit_file_multi(path, &pairs);
                    }
                }
                let target = args
                    .get("old_string")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let replacement = args
                    .get("new_string")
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
                let max_depth = args
                    .get("max_depth")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(2)
                    .min(MAX_LIST_DIR_DEPTH) as usize;
                self.list_dir(path, max_depth)
            }
            "search_code" => {
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
                let max_results = args
                    .get("max_results")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(25)
                    .min(MAX_SEARCH_CODE_RESULTS) as usize;
                self.search_code(query, path, max_results)
            }
            _ => Err(FsError::InvalidArgs(format!("unknown tool: {name}"))),
        }
    }
}

#[async_trait]
impl ToolExecutor for FsExecutor {
    async fn execute(&self, name: &str, args_json: &str) -> Result<ToolOutcome, ToolError> {
        let args: Value = serde_json::from_str(args_json).map_err(|e| ToolError::Execute {
            name: name.to_string(),
            message: format!("invalid JSON args: {e}"),
        })?;
        self.execute_values(name, &args).await
    }
}

impl FsExecutor {
    /// Parse-once entry point for [`super::CompositeExecutor`]: it already
    /// holds the decoded `Value`, so the args are handed over directly
    /// instead of re-serializing and re-parsing. The blocking dispatch
    /// (disk IO off the reactor) lives here, shared with the trait path.
    pub(crate) async fn execute_values(
        &self,
        name: &str,
        args: &Value,
    ) -> Result<ToolOutcome, ToolError> {
        let name_owned = name.to_string();
        let args_owned = args.clone();
        // `FsExecutor` is cheap to clone (two value-type fields), so hand the
        // blocking task an owned copy instead of borrowing `self`.
        let owned = self.clone();
        let result =
            tokio::task::spawn_blocking(move || owned.execute_parsed(&name_owned, &args_owned))
                .await
                .map_err(|e| ToolError::Execute {
                    name: name.to_string(),
                    message: format!("filesystem task panicked: {e}"),
                })?;

        result.map(ToolOutcome::ok).map_err(|e| ToolError::Execute {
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
    /// (no-bypass + escalate to the cloud peer / operator), not a bare refusal.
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
            "cloud peer / operator",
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
        assert!(msg.contains("cloud peer / operator"), "{msg}");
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

    // Multi-edit batch: all edits apply atomically in one write.
    #[test]
    fn edit_file_multi_applies_all_edits_atomically() {
        let (root, _guard) = test_root("edit_multi_ok");
        let file = root.join("a.txt");
        fs::write(&file, "alpha beta gamma").unwrap();
        let ex = executor(&root);
        let edits = vec![
            ("alpha".to_string(), "ALPHA".to_string()),
            ("gamma".to_string(), "GAMMA".to_string()),
        ];
        ex.edit_file_multi("a.txt", &edits).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "ALPHA beta GAMMA");
    }

    // A missing target rejects the whole batch and leaves the file untouched.
    #[test]
    fn edit_file_multi_rejects_missing_target_atomically() {
        let (root, _guard) = test_root("edit_multi_missing");
        let file = root.join("a.txt");
        let original = "alpha beta";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        let edits = vec![
            ("alpha".to_string(), "ALPHA".to_string()),
            ("nonexistent".to_string(), "X".to_string()),
        ];
        let err = ex.edit_file_multi("a.txt", &edits).unwrap_err();
        assert!(
            matches!(err, FsError::EditError(_)),
            "expected EditError, got {err:?}"
        );
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
    }

    // Ambiguous targets reject the batch (unique-match contract).
    #[test]
    fn edit_file_multi_rejects_ambiguous_target() {
        let (root, _guard) = test_root("edit_multi_ambig");
        let file = root.join("a.txt");
        let original = "dup dup";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        let edits = vec![("dup".to_string(), "D".to_string())];
        let err = ex.edit_file_multi("a.txt", &edits).unwrap_err();
        assert!(err.to_string().contains("2 times"), "got: {err}");
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
    }

    // Overlapping spans reject the batch atomically.
    #[test]
    fn edit_file_multi_rejects_overlapping_edits() {
        let (root, _guard) = test_root("edit_multi_overlap");
        let file = root.join("a.txt");
        let original = "abcdef";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        // `abc` ends at byte 3; `cde` starts at byte 2 - the spans overlap.
        let edits = vec![
            ("abc".to_string(), "X".to_string()),
            ("cde".to_string(), "Y".to_string()),
        ];
        let err = ex.edit_file_multi("a.txt", &edits).unwrap_err();
        assert!(err.to_string().contains("overlap"), "got: {err}");
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
    }

    // Smart-quote normalization: curly quotes in the target match ASCII
    // quotes in the file (and vice versa).
    #[test]
    fn edit_file_multi_normalizes_smart_quotes() {
        let (root, _guard) = test_root("edit_multi_quotes");
        let file = root.join("a.txt");
        fs::write(&file, "say \"hello\" now").unwrap();
        let ex = executor(&root);
        // Target carries curly double quotes; the file carries ASCII ones.
        let curly = "say “hello” now";
        let edits = vec![(curly.to_string(), "say 'hello' now".to_string())];
        ex.edit_file_multi("a.txt", &edits).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "say 'hello' now");
    }

    /// The reverse direction of the smart-quote pair: a FILE carrying curly
    /// quotes must be editable with an ASCII-quoted target, with the match
    /// mapped cleanly back to the original byte spans (the curly characters
    /// themselves are replaced, not left behind).
    #[test]
    fn edit_file_multi_edits_curly_quoted_file_with_ascii_target() {
        let (root, _guard) = test_root("edit_multi_curly_file");
        let file = root.join("a.txt");
        fs::write(&file, "say “hello” now").unwrap();
        let ex = executor(&root);
        let edits = vec![(
            "say \"hello\" now".to_string(),
            "say 'hello' now".to_string(),
        )];
        ex.edit_file_multi("a.txt", &edits).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "say 'hello' now");
    }

    /// Single-edit symmetry: an ASCII-quoted target must match a curly-quoted
    /// file (Tier-1 normalized fallback) and the replacement must land on the
    /// original byte span.
    #[test]
    fn edit_file_ascii_target_matches_curly_quoted_file() {
        let (root, _guard) = test_root("edit_single_curly_file");
        let file = root.join("a.txt");
        fs::write(&file, "note: “quoted” text\n").unwrap();
        let ex = executor(&root);
        ex.edit_file("a.txt", "\"quoted\"", "'quoted'", false)
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "note: 'quoted' text\n");
    }

    // Syntax gate: a batch that would break syntax is refused atomically.
    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_multi_syntax_gate_rolls_back() {
        let (root, _guard) = test_root("edit_multi_syntax");
        let file = root.join("lib.rs");
        let original = "fn ok() {}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        let edits = vec![(
            "fn ok() {}".to_string(),
            "fn ok() { let x = ;;; }".to_string(),
        )];
        let err = ex.edit_file_multi("lib.rs", &edits).unwrap_err();
        assert!(
            err.to_string().contains("SyntaxValidationError"),
            "got: {err}"
        );
        assert_eq!(fs::read_to_string(&file).unwrap(), original);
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
    fn write_file_syntax_gate_writes_with_warning_by_default_and_rejects_under_strict() {
        let (root, _guard) = test_root("write_syntax_gate");
        let ex = executor(&root);
        let strict = FsExecutor::new(&root)
            .unwrap()
            .with_ast_gate_mode(crate::config::AstGateMode::Strict);

        // 1. Python with broken syntax: the default gate writes cleanly and
        // appends the AST warning instead of refusing.
        let py_out = ex
            .write_file(
                "bad.py",
                "def broken(x y):
    pass
",
                true,
            )
            .expect("default gate writes with a warning, never refuses");
        assert!(
            py_out.contains("[AST warning:"),
            "expected an AST warning note, got: {py_out}"
        );
        assert!(root.join("bad.py").exists(), "file is written on disk");

        // Strict mode hard-rejects and creates nothing.
        let py_err = strict
            .write_file(
                "bad_strict.py",
                "def broken(x y):
    pass
",
                true,
            )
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
            !root.join("bad_strict.py").exists(),
            "file must not be created on disk"
        );

        // 2. TypeScript with broken syntax: warning under default, refusal
        // under strict.
        let ts_out = ex
            .write_file(
                "bad.ts",
                "interface User { name: string age: number; }",
                true,
            )
            .expect("default gate writes with a warning");
        assert!(ts_out.contains("[AST warning:"), "{ts_out}");
        assert!(
            strict
                .write_file(
                    "bad_strict.ts",
                    "interface User { name: string age: number; }",
                    true
                )
                .is_err()
        );
        assert!(!root.join("bad_strict.ts").exists());

        // 3. JSON with broken syntax: warning under default, refusal under
        // strict.
        let json_out = ex
            .write_file("bad.json", "{\"key\": ,}", true)
            .expect("default gate writes with a warning");
        assert!(json_out.contains("[AST warning:"), "{json_out}");
        assert!(
            strict
                .write_file("bad_strict.json", "{\"key\": ,}", true)
                .is_err()
        );
        assert!(!root.join("bad_strict.json").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn write_file_polyglot_pair_written_with_warning_under_default_gate() {
        // A polyglot C/Python pair: each half is malformed under the other's
        // grammar view, so the default gate must write both cleanly and only
        // warn, never refuse.
        let (root, _guard) = test_root("write_polyglot_gate");
        let ex = executor(&root);

        let main_py_c = ex
            .write_file(
                "main.py.c",
                "/* Polyglot bridge */
#include <stdio.h>
#if PY_MAJOR_VERSION >= 3
def bridge(x):
    return x
#endif
",
                true,
            )
            .expect("polyglot .py.c must be written, not refused");
        assert!(main_py_c.contains("[AST warning:"), "{main_py_c}");
        assert!(root.join("main.py.c").exists());

        let main_rs = ex
            .write_file(
                "main.rs",
                "fn bridge(x: i32) -> i32 {
    x
}
fn main() {
    println!(\"{}\", bridge(1));
}
",
                true,
            )
            .expect("valid Rust must be written without warning noise");
        assert!(!main_rs.contains("[AST warning:"), "{main_rs}");
        assert!(root.join("main.rs").exists());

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
        let out = ex.search_code("needle", ".", 100).unwrap();
        assert_eq!(out.lines().next().unwrap(), "3 match(es) for 'needle':");
        let a = out.find("alpha.txt").unwrap();
        let m = out.find("mid.txt").unwrap();
        let z = out.find("zeta.txt").unwrap();
        assert!(
            a < m && m < z,
            "expected alpha < mid < zeta (sorted by file_name), got:\n{out}"
        );
        // Run a second time to confirm determinism across repeated invocations.
        let out2 = ex.search_code("needle", ".", 100).unwrap();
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

        // A brand-new file keeps the mode the anchored write path stamps
        // (0644); the unanchored tempfile path would leave 0600. Either is
        // acceptable — what matters is that the write succeeded and the mode
        // is owner-private-or-wider, never group/other-writable by accident.
        let fresh = root.join("fresh.txt");
        ex.write_file("fresh.txt", "new\n", true).unwrap();
        let mode = fs::metadata(&fresh).unwrap().permissions().mode() & 0o777;
        assert!(
            matches!(mode, 0o600 | 0o644),
            "a new file must land 0600 (unanchored) or 0644 (anchored), got {mode:o}"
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
        // The error always names the requested path, never an empty string.
        assert!(
            matches!(err_d, FsError::InvalidArgs(ref msg) if msg.contains("adirectory")),
            "error must name the requested path, got {err_d:?}"
        );
    }

    /// The non-regular-file guard never emits an empty path: an empty `path`
    /// argument resolves to the workspace root (a directory), and the error
    /// names the resolved location instead of `""`.
    #[test]
    fn read_file_non_regular_error_never_has_empty_path() {
        let (root, _guard) = test_root("nonregular_empty_path");
        let ex = executor(&root);

        let err = ex.read_file("", 1, None).unwrap_err();
        let FsError::InvalidArgs(msg) = &err else {
            panic!("empty path must fail with InvalidArgs, got {err:?}");
        };
        assert!(
            msg.contains("non-regular file"),
            "empty path resolves to the root directory: {msg}"
        );
        assert!(
            !msg.ends_with(": ") && !msg.contains(": \"\""),
            "error must never carry an empty path: {msg}"
        );
        assert!(
            msg.trim_end()
                .chars()
                .last()
                .is_some_and(|c| c != ':' && !c.is_whitespace()),
            "error must name a concrete path: {msg}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    /// A symlink to a regular file inside the same root must be readable
    /// (the target's content is returned); a symlink escaping the root is
    /// refused by the anchored read's containment guard; a dangling symlink
    /// fails cleanly rather than panicking.
    #[cfg(unix)]
    #[test]
    fn read_file_follows_symlink_to_regular_file() {
        let (root, _guard) = test_root("symlink_read");
        let target = root.join("target.txt");
        fs::write(&target, "symlinked content\n").unwrap();
        let link = root.join("link.txt");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let ex = executor(&root);

        let out = ex.read_file("link.txt", 1, None).unwrap();
        assert!(
            out.contains("symlinked content"),
            "symlink read must return the target's content: {out}"
        );

        // An escaping symlink is refused, never followed out of the root.
        let outside = std::env::temp_dir().join(format!(
            "castor_symlink_escape_target_{}",
            std::process::id()
        ));
        fs::write(&outside, "outside\n").unwrap();
        let escape = root.join("escape.txt");
        std::os::unix::fs::symlink(&outside, &escape).unwrap();
        assert!(
            ex.read_file("escape.txt", 1, None).is_err(),
            "an escaping symlink must be refused"
        );
        let _ = fs::remove_file(&outside);

        // A dangling symlink fails cleanly (no panic).
        let dangling = root.join("dangling.txt");
        std::os::unix::fs::symlink(root.join("missing.txt"), &dangling).unwrap();
        assert!(ex.read_file("dangling.txt", 1, None).is_err());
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

    /// Single-file targeting inside a git repo: the `ignore` walker honours
    /// the repo's `.gitignore`, and a single-file `search_code` still
    /// constrains results to exactly that file.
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

        // Directory search finds both siblings.
        let dir_out = ex.search_code("NEEDLE", ".", 100).unwrap();
        assert!(dir_out.contains("alpha.txt"), "{dir_out}");
        assert!(dir_out.contains("beta.txt"), "{dir_out}");

        // File search is constrained to that one file.
        let file_out = ex.search_code("NEEDLE", "alpha.txt", 100).unwrap();
        assert!(file_out.contains("alpha.txt"), "{file_out}");
        assert!(
            !file_out.contains("beta.txt"),
            "sibling file must not appear in a single-file git search: {file_out}"
        );
        assert!(file_out.contains("1 match(es)"), "{file_out}");
    }

    /// `search_code` must respect `.gitignore`: an ignored file carrying the
    /// needle never appears in directory-search results.
    #[test]
    fn search_code_respects_gitignore() {
        let (root, _guard) = test_root("search_gitignore");
        fs::write(root.join(".gitignore"), "ignored.txt\n").unwrap();
        fs::write(root.join("tracked.txt"), "tracked NEEDLE line\n").unwrap();
        fs::write(root.join("ignored.txt"), "ignored NEEDLE line\n").unwrap();
        let init = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&root)
            .output()
            .unwrap();
        assert!(init.status.success(), "git init failed: {init:?}");

        let ex = executor(&root);
        let out = ex.search_code("NEEDLE", ".", 100).unwrap();
        assert!(
            out.contains("tracked.txt"),
            "tracked file must be searched: {out}"
        );
        assert!(
            !out.contains("ignored.txt"),
            ".gitignore'd file must be skipped: {out}"
        );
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
    /// dir registered as a read-only root) must walk the filesystem directly
    /// and find the file even though the path sits outside the primary write
    /// root (no `.git` is involved: the `ignore` walker degrades to a plain
    /// walk there).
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

    /// `replace_all: true` on a CRLF file replaces every non-overlapping
    /// match and re-spells the replacement in the file's own line-ending
    /// style, so the file never gains bare LFs.
    #[test]
    fn edit_replace_all_preserves_crlf() {
        let (root, _guard) = test_root("replace_all_crlf");
        let file = root.join("crlf.txt");
        fs::write(&file, "alpha\r\nbeta\r\nalpha\r\ngamma\r\nalpha\r\n").unwrap();
        let ex = executor(&root);

        let out = ex.edit_file("crlf.txt", "alpha", "ALPHA", true).unwrap();
        assert!(out.contains("Replaced 3 occurrence(s)"), "got: {out}");
        assert_eq!(
            fs::read(&file).unwrap(),
            b"ALPHA\r\nbeta\r\nALPHA\r\ngamma\r\nALPHA\r\n",
            "every site replaced, CRLF preserved byte-for-byte"
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// `replace_all` is valid only in the single `old_string`/`new_string`
    /// form: combined with `edits[]` it is a clear schema rejection, never a
    /// silently ignored flag.
    #[test]
    fn edit_file_rejects_replace_all_with_edits() {
        let (root, _guard) = test_root("replace_all_with_edits");
        let file = root.join("a.txt");
        fs::write(&file, "alpha beta\n").unwrap();
        let ex = executor(&root);

        let args = serde_json::json!({
            "path": "a.txt",
            "edits": [{"old_string": "alpha", "new_string": "ALPHA"}],
            "replace_all": true,
        });
        let err = ex
            .execute_parsed("edit_file", &args)
            .expect_err("replace_all + edits must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("replace_all"), "{msg}");
        assert!(msg.contains("edits"), "{msg}");
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "alpha beta\n",
            "a rejected call must not write"
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// A `replace_all` whose replacement breaks syntax at EVERY matched site
    /// is refused by the span-scoped AST gate, and the file stays
    /// byte-identical.
    #[cfg(feature = "ast")]
    #[test]
    fn edit_replace_all_rejected_by_ast_gate() {
        let (root, _guard) = test_root("replace_all_ast_gate");
        let file = root.join("lib.rs");
        let original = "fn a() { let x = 1; }\nfn b() { let x = 2; }\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file("lib.rs", "let x = 1;", "let x = ;;;", false)
            .err();
        // Sanity: the single-site form is already gated.
        assert!(
            err.is_some(),
            "single-site broken replacement must be refused"
        );

        // The multi-site `replace_all` form must be gated the same way: the
        // replacement breaks syntax at every matched site.
        fs::write(&file, original).unwrap();
        let err = ex
            .edit_file("lib.rs", "let x =", "let x = ;;;", true)
            .expect_err("replace_all with a syntax-breaking replacement must be refused");
        assert!(
            err.to_string().contains("SyntaxValidationError"),
            "error must be labelled SyntaxValidationError, got: {err}"
        );
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            original,
            "file must be byte-identical after a refused replace_all"
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// A Tier-1 `replace_all` whose replacement breaks syntax at EVERY
    /// matched site is refused by the span-scoped gate. With three matched
    /// sites the post-edit line spans shift, so a gate that scored only the
    /// first site's window would miss breakage at sites 2 and 3 — this pins
    /// that all N sites' windows are gated.
    #[cfg(feature = "ast")]
    #[test]
    fn edit_replace_all_tier1_gates_every_site() {
        let (root, _guard) = test_root("replace_all_site2_gate");
        let file = root.join("lib.rs");
        let original = "fn a() {\n    let x = 1;\n}\nfn b() {\n    let y = 2;\n}\nfn c() {\n    let z = 3;\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        // `let ` matches all three sites; `let(` is a syntax error wherever
        // it lands, so every site's window must be gated and the write
        // refused.
        let err = ex
            .edit_file("lib.rs", "let ", "let(", true)
            .expect_err("replace_all with a syntax-breaking replacement must be refused");
        assert!(
            err.to_string().contains("SyntaxValidationError"),
            "error must be labelled SyntaxValidationError, got: {err}"
        );
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            original,
            "file must be byte-identical after a refused multi-site replace_all"
        );

        let _ = fs::remove_dir_all(&root);
    }

    // --- Tier 1.2: edit_file reliability ladder ---

    /// A typo'd key (`new_text`) is rejected with a hint naming the canonical
    /// parameter, and never silently ignored (which previously deleted code by
    /// defaulting the replacement to empty).
    #[test]
    fn edit_file_rejects_unknown_key_new_text_with_hint() {
        let (root, _guard) = test_root("edit_unknown_key");
        let file = root.join("a.txt");
        fs::write(&file, "hello world\n").unwrap();
        let ex = executor(&root);

        let args = serde_json::json!({
            "path": "a.txt",
            "old_string": "world",
            "new_text": "there",
        });
        let err = ex
            .execute_parsed("edit_file", &args)
            .expect_err("unknown key must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("Unknown parameter 'new_text'"), "{msg}");
        assert!(msg.contains("use 'new_string'"), "{msg}");
        // The file is untouched: no silent deletion.
        assert_eq!(fs::read_to_string(&file).unwrap(), "hello world\n");
    }

    /// Unknown keys inside `edits[]` items are rejected with the item-level
    /// canonical key (`new_string`).
    #[test]
    fn edit_file_rejects_unknown_key_in_edit_item() {
        let (root, _guard) = test_root("edit_unknown_item_key");
        let file = root.join("a.txt");
        fs::write(&file, "alpha beta\n").unwrap();
        let ex = executor(&root);

        let args = serde_json::json!({
            "path": "a.txt",
            "edits": [{"old_string": "alpha", "new_text": "ALPHA"}],
        });
        let err = ex
            .execute_parsed("edit_file", &args)
            .expect_err("unknown item key must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("Unknown parameter 'new_text'"), "{msg}");
        assert!(msg.contains("use 'new_string'"), "{msg}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "alpha beta\n");
    }

    /// A missing `new_string` on an `edits[]` item is a schema error, never a
    /// silent default to `""`.
    #[test]
    fn edit_file_rejects_missing_new_string_in_edit_item() {
        let (root, _guard) = test_root("edit_missing_new_string");
        let file = root.join("a.txt");
        fs::write(&file, "alpha beta\n").unwrap();
        let ex = executor(&root);

        let args = serde_json::json!({
            "path": "a.txt",
            "edits": [{"old_string": "alpha"}],
        });
        let err = ex
            .execute_parsed("edit_file", &args)
            .expect_err("missing new_string must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("missing 'new_string'"), "{msg}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "alpha beta\n");
    }

    /// An explicit `new_string: ""` remains a valid intentional deletion.
    #[test]
    fn edit_file_allows_explicit_empty_new_string_deletion() {
        let (root, _guard) = test_root("edit_explicit_empty_new");
        let file = root.join("a.txt");
        fs::write(&file, "keep drop_tail\n").unwrap();
        let ex = executor(&root);

        let args = serde_json::json!({
            "path": "a.txt",
            "edits": [{"old_string": " drop_tail", "new_string": ""}],
        });
        ex.execute_parsed("edit_file", &args)
            .expect("explicit empty new_string must be accepted");
        assert_eq!(fs::read_to_string(&file).unwrap(), "keep\n");
    }

    /// A 0-match failure carries ±3 lines of numbered near-miss context so the
    /// model can self-correct without re-reading the file.
    #[test]
    fn edit_file_not_found_error_carries_near_miss_context() {
        let (root, _guard) = test_root("edit_near_miss");
        let file = root.join("a.txt");
        fs::write(
            &file,
            "line one\nline two\nline three\nline four\nline five\n",
        )
        .unwrap();
        let ex = executor(&root);

        // Target differs from the file's "line three" only by one character.
        let err = ex
            .edit_file("a.txt", "line threee", "X", false)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Target content not found"), "{msg}");
        assert!(
            msg.contains("3: line three"),
            "near-miss context must include the closest numbered line: {msg}"
        );
        // ±3 lines of context around the best candidate are present.
        assert!(
            msg.contains("1: line one") && msg.contains("5: line five"),
            "{msg}"
        );
    }

    /// The multi-edit 0-match path names the offending `edits[i]` index and
    /// carries the same near-miss context.
    #[test]
    fn edit_file_multi_not_found_names_index_and_context() {
        let (root, _guard) = test_root("edit_multi_near_miss");
        let file = root.join("a.txt");
        fs::write(&file, "alpha\nbeta\ngamma\n").unwrap();
        let ex = executor(&root);
        let edits = vec![
            ("alpha".to_string(), "ALPHA".to_string()),
            ("gammma".to_string(), "GAMMA".to_string()),
        ];
        let err = ex.edit_file_multi("a.txt", &edits).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("edits[1]"), "{msg}");
        assert!(msg.contains("Target content not found"), "{msg}");
        assert!(msg.contains("3: gamma"), "{msg}");
    }

    /// The multi-match failure lists the exact 1-based line numbers of the
    /// matches so the model can add surrounding context immediately.
    #[test]
    fn edit_file_ambiguous_lists_match_lines() {
        let (root, _guard) = test_root("edit_ambiguous_lines");
        let file = root.join("a.txt");
        fs::write(&file, "dup\nkeep\ndup\nkeep\ndup\n").unwrap();
        let ex = executor(&root);

        let err = ex.edit_file("a.txt", "dup", "X", false).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("AmbiguousTargetError"), "{msg}");
        assert!(msg.contains("3 times"), "{msg}");
        assert!(msg.contains("1, 3, 5"), "match lines must be listed: {msg}");
    }

    /// The multi-edit ambiguous path names the offending index and lists the
    /// match lines.
    #[test]
    fn edit_file_multi_ambiguous_names_index_and_lines() {
        let (root, _guard) = test_root("edit_multi_ambiguous_lines");
        let file = root.join("a.txt");
        fs::write(&file, "x\ny\nx\n").unwrap();
        let ex = executor(&root);
        let edits = vec![("x".to_string(), "Z".to_string())];
        let err = ex.edit_file_multi("a.txt", &edits).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("edits[0]"), "{msg}");
        assert!(msg.contains("1, 3"), "match lines must be listed: {msg}");
    }

    /// A single-edit syntax-gate rejection flags an empty replacement (the
    /// deletion case) explicitly.
    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_syntax_gate_flags_empty_replacement_deletion() {
        let (root, _guard) = test_root("edit_gate_empty_repl");
        let file = root.join("lib.rs");
        // Deleting the closing brace leaves the file syntactically broken.
        fs::write(&file, "fn f() {\n    let x = 1;\n}\n").unwrap();
        let ex = executor(&root);

        let err = ex.edit_file("lib.rs", "\n}", "", false).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("SyntaxValidationError"), "{msg}");
        assert!(
            msg.contains("deletes lines"),
            "empty replacement must be flagged as a deletion: {msg}"
        );
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn f() {\n    let x = 1;\n}\n"
        );
    }

    /// A batch whose edits worsen the syntax inside the edited spans is
    /// rejected atomically: no partial write, file byte-identical.
    #[cfg(feature = "ast")]
    #[test]
    fn edit_file_multi_syntax_gate_rejects_atomically() {
        let (root, _guard) = test_root("edit_multi_gate_offender");
        let file = root.join("lib.rs");
        fs::write(&file, "fn ok() {}\nfn fine() {}\n").unwrap();
        let ex = executor(&root);
        let edits = vec![
            (
                "fn ok() {}".to_string(),
                "fn ok() { let x = ;;; }".to_string(),
            ),
            (
                "fn fine() {}".to_string(),
                "fn fine() { /* fine */ }".to_string(),
            ),
        ];
        let err = ex.edit_file_multi("lib.rs", &edits).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("SyntaxValidationError"), "{msg}");
        assert!(
            msg.contains("No write performed"),
            "rejection must state no write was performed: {msg}"
        );
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn ok() {}\nfn fine() {}\n"
        );
    }
    /// Byte-offset table maps char positions to valid char-boundary byte
    /// offsets for multi-byte text.
    #[test]
    fn orig_byte_offsets_maps_chars_to_boundaries() {
        let text = "a\u{2019}\u{2014}b";
        let offsets = FsExecutor::orig_byte_offsets(text);
        assert_eq!(offsets, vec![0, 1, 4, 7, 8]);
        assert_eq!(offsets[text.chars().count()], text.len());
    }

    /// Multi-byte characters BEFORE the edit site must not shift the splice:
    /// smart quotes and an em-dash precede the target, and the replacement
    /// lands exactly on the matched span.
    #[test]
    fn edit_multibyte_before_site_keeps_offsets_exact() {
        let (root, _guard) = test_root("edit_mb_offsets");
        let file = root.join("a.txt");
        let original = "// \u{201C}smart\u{201D} \u{2018}quotes\u{2019} \u{2014} em-dash\nlet word = \"alpha\";\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        ex.edit_file("a.txt", "alpha", "omega", false).unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "// \u{201C}smart\u{201D} \u{2018}quotes\u{2019} \u{2014} em-dash\nlet word = \"omega\";\n"
        );
    }

    /// A CRLF-authored target edited into an LF file with multi-byte
    /// characters before the site: the line-ending tier rewrite lands on the
    /// exact byte span.
    #[test]
    fn edit_crlf_target_with_multibyte_prefix() {
        let (root, _guard) = test_root("edit_crlf_mb");
        let file = root.join("a.txt");
        let original = "// \u{201C}curly\u{201D} \u{2014} note\nfn target() {\n    ok();\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        // Target authored with CRLF line endings; the LF tier rewrites it to
        // the file's LF style at the correct offset.
        ex.edit_file(
            "a.txt",
            "fn target() {\r\n    ok();\r\n}",
            "fn target() {\r\n    ok(); // edited\r\n}",
            false,
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "// \u{201C}curly\u{201D} \u{2014} note\nfn target() {\n    ok(); // edited\n}\n"
        );
    }

    /// Smart-quote mismatch tier: the file carries curly quotes AND an
    /// em-dash before the ASCII-quoted target, so the normalized-view match
    /// spans map back to original byte offsets without fusion.
    #[test]
    fn edit_smart_quote_tier_with_multibyte_prefix() {
        let (root, _guard) = test_root("edit_sq_mb");
        let file = root.join("a.txt");
        let original =
            "// \u{201C}title\u{201D} \u{2014} dash \u{2019}single\u{2019}\nlet s = \"target\";\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        // Target uses ASCII quotes; only the normalized view matches.
        ex.edit_file("a.txt", "let s = \"target\";", "let s = \"other\";", false)
            .unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "// \u{201C}title\u{201D} \u{2014} dash \u{2019}single\u{2019}\nlet s = \"other\";\n"
        );
    }

    /// Trailing-whitespace tier: trailing spaces on a preceding line shift
    /// the whitespace-tolerant window match; the replacement still lands on
    /// the exact original span with multi-byte text upstream.
    #[test]
    fn edit_trailing_ws_tier_with_multibyte_prefix() {
        let (root, _guard) = test_root("edit_ws_mb");
        let file = root.join("a.txt");
        let original = "// \u{201C}curly\u{201D} \u{2014} dash   \nkeep();   \nreindent_me();\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        // Target carries no trailing whitespace; tier 2/3 must still match.
        ex.edit_file("a.txt", "reindent_me();", "reindent_me(); // done", false)
            .unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "// \u{201C}curly\u{201D} \u{2014} dash   \nkeep();   \nreindent_me(); // done\n"
        );
    }

    /// Multi-edit batch on a file with smart quotes and CRLF before the edit
    /// sites: every span maps back to exact original byte offsets.
    #[test]
    fn edit_multi_with_multibyte_crlf_prefix() {
        let (root, _guard) = test_root("edit_multi_mb");
        let file = root.join("a.txt");
        let original = "// \u{201C}first\u{201D} \u{2014} dash\r\nalpha();\r\n// \u{2018}second\u{2019} \u{2014} tail\r\nbeta();\r\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        let edits = vec![
            ("alpha();".to_string(), "alpha_v2();".to_string()),
            ("beta();".to_string(), "beta_v2();".to_string()),
        ];
        ex.edit_file_multi("a.txt", &edits).unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "// \u{201C}first\u{201D} \u{2014} dash\r\nalpha_v2();\r\n// \u{2018}second\u{2019} \u{2014} tail\r\nbeta_v2();\r\n"
        );
    }

    /// Multi-edit batch mixing an exact target with a smart-quote-normalized
    /// target on a file whose header is full of multi-byte characters: both
    /// edits land on exact original spans.
    #[test]
    fn edit_multi_mixed_exact_and_normalized_tiers() {
        let (root, _guard) = test_root("edit_multi_mixed");
        let file = root.join("a.txt");
        let original = "// \u{201C}header\u{201D} \u{2014} \u{2019}mixed\u{2019}\nalpha();\nlet s = \"target\";\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        let edits = vec![
            ("alpha();".to_string(), "alpha_v2();".to_string()),
            (
                "let s = \"target\";".to_string(),
                "let s = \"other\";".to_string(),
            ),
        ];
        ex.edit_file_multi("a.txt", &edits).unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "// \u{201C}header\u{201D} \u{2014} \u{2019}mixed\u{2019}\nalpha_v2();\nlet s = \"other\";\n"
        );
    }

    /// The provider.rs failure shape: curly apostrophes (`completion’s`,
    /// `Seppia’s`) earlier in a Rust file, then edits to doc comments and
    /// function definitions below them. Every replacement lands on the exact
    /// target span with zero token fusion.
    #[cfg(feature = "ast")]
    #[test]
    fn edit_rust_file_with_curly_apostrophes_before_edit_sites() {
        let (root, _guard) = test_root("edit_rust_curly");
        let file = root.join("provider.rs");
        let original = "//! Seppia\u{2019}s engine provider \u{2014} timing hooks.\n\n/// Exact per-request timing for Seppia\u{2019}s engine.\npub fn apply_seppia_timing(\n    completion: &Completion,\n) -> Timing {\n    // Enrich a completion\u{2019}s engine timing record.\n    Timing::default()\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        // Edit 1: doc comment below the curly-apostrophe header.
        ex.edit_file(
            "provider.rs",
            "/// Exact per-request timing for Seppia\u{2019}s engine.",
            "/// Exact per-request timing for the Seppia engine.",
            false,
        )
        .unwrap();
        // Edit 2: the fn signature itself.
        ex.edit_file(
            "provider.rs",
            "pub fn apply_seppia_timing(",
            "pub fn apply_seppia_timing_v2(",
            false,
        )
        .unwrap();
        // Edit 3: the inner doc comment carrying another curly apostrophe.
        ex.edit_file(
            "provider.rs",
            "    // Enrich a completion\u{2019}s engine timing record.",
            "    // Enrich a completion engine timing record.",
            false,
        )
        .unwrap();

        let after = fs::read_to_string(&file).unwrap();
        let expected = "//! Seppia\u{2019}s engine provider \u{2014} timing hooks.\n\n/// Exact per-request timing for the Seppia engine.\npub fn apply_seppia_timing_v2(\n    completion: &Completion,\n) -> Timing {\n    // Enrich a completion engine timing record.\n    Timing::default()\n}\n";
        assert_eq!(after, expected);
        // The AST gate committed the result, so it parses cleanly.
        assert!(super::super::ast::validate_file_syntax(&file, &after).is_ok());
    }

    /// Multi-edit batch reproducing the provider.rs capture shape: curly
    /// apostrophes upstream, several Rust edits below, all applied
    /// atomically with byte-exact results.
    #[cfg(feature = "ast")]
    #[test]
    fn edit_multi_rust_file_with_curly_apostrophes_upstream() {
        let (root, _guard) = test_root("edit_multi_rust_curly");
        let file = root.join("provider.rs");
        let original = "//! Seppia\u{2019}s provider \u{2014} timing\n\n/// Exact per-request timing.\npub fn apply_seppia_timing() -> Timing {\n    // Enrich a completion\u{2019}s record.\n    Timing::default()\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);
        let edits = vec![
            (
                "/// Exact per-request timing.".to_string(),
                "/// Exact per-request timing for Seppia.".to_string(),
            ),
            (
                "pub fn apply_seppia_timing()".to_string(),
                "pub fn apply_seppia_timing_v2()".to_string(),
            ),
            (
                "    // Enrich a completion\u{2019}s record.".to_string(),
                "    // Enrich the completion record.".to_string(),
            ),
        ];
        ex.edit_file_multi("provider.rs", &edits).unwrap();
        let after = fs::read_to_string(&file).unwrap();
        let expected = "//! Seppia\u{2019}s provider \u{2014} timing\n\n/// Exact per-request timing for Seppia.\npub fn apply_seppia_timing_v2() -> Timing {\n    // Enrich the completion record.\n    Timing::default()\n}\n";
        assert_eq!(after, expected);
        assert!(super::super::ast::validate_file_syntax(&file, &after).is_ok());
    }

    // ---- Slice 2B: span-scoped gate, CRLF-preserving matching, missHint ----

    /// Build an executor with an explicit AST gate mode.
    #[cfg(feature = "ast")]
    fn executor_with_gate(root: &Path, mode: crate::config::AstGateMode) -> FsExecutor {
        FsExecutor::with_policy(crate::tools::sandbox::SandboxPolicy::workspace_only(root))
            .with_ast_gate_mode(mode)
    }

    #[cfg(feature = "ast")]
    #[test]
    fn cpp_header_edit_passes_with_cpp_grammar() {
        // A C++ `.h` edited through the C++ grammar: a valid rewrite commits.
        let (root, _guard) = test_root("edit_cpp_h");
        let file = root.join("widget.h");
        let original =
            "#include <string>\nclass Widget {\npublic:\n    std::string name() const;\n};\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        ex.edit_file(
            "widget.h",
            "std::string name() const;",
            "std::string title() const;",
            false,
        )
        .unwrap();
        let after = fs::read_to_string(&file).unwrap();
        assert!(after.contains("std::string title() const;"), "{after}");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn c_header_edit_still_gated() {
        // A plain C `.h` keeps the C grammar; a broken function-BODY rewrite
        // is still rejected by the span gate.
        let (root, _guard) = test_root("edit_c_h");
        let file = root.join("native.c");
        let original = "int add(int a, int b) {\n    return a + b;\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file("native.c", "return a + b;", "return a +;", false)
            .unwrap_err();
        assert!(
            err.to_string().contains("SyntaxValidationError"),
            "broken C edit must be rejected: {err}"
        );
        assert_eq!(fs::read_to_string(&file).unwrap(), original);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn rs_macro_body_edit_not_vetoed_by_span_gate() {
        // A `.rs` file with a macro definition: a valid edit elsewhere in the
        // file commits without the gate vetoing macro-content quirks.
        let (root, _guard) = test_root("edit_rs_macro");
        let file = root.join("lib.rs");
        let original =
            "macro_rules! m {\n    ($e:expr) => { $e };\n}\n\nfn main() {\n    let x = 1;\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        ex.edit_file("lib.rs", "let x = 1;", "let x = 2;", false)
            .unwrap();
        let after = fs::read_to_string(&file).unwrap();
        assert!(after.contains("let x = 2;"), "{after}");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn py_and_lua_edits_pass_span_gate() {
        // Python and Lua edits commit through the span-scoped gate.
        let (root, _guard) = test_root("edit_py_lua");
        let py = root.join("app.py");
        fs::write(&py, "def f(x):\n    return x * 2\n").unwrap();
        let lua = root.join("m.lua");
        fs::write(&lua, "local function g(x)\n  return x + 1\nend\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("app.py", "return x * 2", "return x * 3", false)
            .unwrap();
        ex.edit_file("m.lua", "return x + 1", "return x + 2", false)
            .unwrap();
        assert!(fs::read_to_string(&py).unwrap().contains("x * 3"));
        assert!(fs::read_to_string(&lua).unwrap().contains("x + 2"));

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn real_syntax_error_still_blocked_in_span() {
        // A genuinely broken edit inside the span is still rejected.
        let (root, _guard) = test_root("edit_span_blocked");
        let file = root.join("lib.rs");
        fs::write(&file, "fn f() {\n    let x = 1;\n}\n").unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file("lib.rs", "let x = 1;", "let x = ;;;", false)
            .unwrap_err();
        assert!(err.to_string().contains("SyntaxValidationError"), "{err}");
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn f() {\n    let x = 1;\n}\n"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn ast_gate_mode_off_commits_broken_edit() {
        // `AstGateMode::Off` bypasses the span gate entirely: the broken edit
        // commits.
        let (root, _guard) = test_root("edit_gate_off");
        let file = root.join("lib.rs");
        fs::write(&file, "fn f() {\n    let x = 1;\n}\n").unwrap();
        let ex = executor_with_gate(&root, crate::config::AstGateMode::Off);

        ex.edit_file("lib.rs", "let x = 1;", "let x = ;;;", false)
            .unwrap();
        assert!(fs::read_to_string(&file).unwrap().contains("let x = ;;;"));

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "ast")]
    #[test]
    fn unrelated_broken_region_does_not_veto_valid_edit() {
        // The file already contains a broken region OUTSIDE the edited span;
        // a valid edit inside the span must still commit (a whole-file gate
        // would have rejected it).
        let (root, _guard) = test_root("edit_span_unrelated");
        let file = root.join("weird.rs");
        let original = "fn good() {\n    let a = 1;\n}\n\nfn broken() {\n    let b = ;\n}\n";
        fs::write(&file, original).unwrap();
        let ex = executor(&root);

        ex.edit_file("weird.rs", "let a = 1;", "let a = 2;", false)
            .unwrap();
        let after = fs::read_to_string(&file).unwrap();
        assert!(after.contains("let a = 2;"), "{after}");
        assert!(after.contains("let b = ;"), "{after}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn crlf_file_with_lf_target_stays_crlf() {
        // LF-authored target against a CRLF file: the match succeeds and the
        // splice keeps the file's CRLF endings.
        let (root, _guard) = test_root("edit_crlf_lf_target");
        let file = root.join("a.txt");
        fs::write(&file, "alpha\r\nbeta\r\ngamma\r\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("a.txt", "beta", "BETA", false).unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"alpha\r\nBETA\r\ngamma\r\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn crlf_multiline_target_maps_back_and_preserves_crlf() {
        // Multi-line CRLF target with an LF-authored replacement: the match
        // maps back through the LF-normalized view and the splice preserves
        // the file's CRLF style.
        let (root, _guard) = test_root("edit_crlf_multiline");
        let file = root.join("a.txt");
        fs::write(&file, "one\r\ntwo\r\nthree\r\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("a.txt", "two\r\nthree", "2\n3", false)
            .unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"one\r\n2\r\n3\r\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lf_file_with_crlf_target_stays_lf() {
        // CRLF-authored target against an LF file: matches through the
        // normalized view and the splice keeps LF endings.
        let (root, _guard) = test_root("edit_lf_crlf_target");
        let file = root.join("a.txt");
        fs::write(&file, "one\ntwo\nthree\n").unwrap();
        let ex = executor(&root);

        ex.edit_file("a.txt", "two\r\nthree", "2\r\n3", false)
            .unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"one\n2\n3\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn miss_hint_reports_already_applied_replacement() {
        // The replacement text is already in the file: the 0-match error must
        // say the edit appears already applied.
        let (root, _guard) = test_root("miss_applied");
        let file = root.join("a.txt");
        fs::write(&file, "alpha\nbeta already here\ngamma\n").unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file("a.txt", "beta NOT here", "beta already here", false)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("already"), "must flag already-applied: {msg}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn toctou_guard_detects_external_modification() {
        // The pre-write TOCTOU guard: the fingerprint captured at read time
        // must reject a commit when the file changed on disk (content swap
        // with a distinct length) before `atomic_write` runs, and accept an
        // untouched file.
        let (root, _guard) = test_root("toctou_guard");
        let file = root.join("a.txt");
        fs::write(&file, "alpha\nbeta\n").unwrap();

        let original = fs::read_to_string(&file).unwrap();
        let fp = file_fingerprint(&file, &original);
        // Untouched file: the guard passes.
        super::confirm_unchanged_before_write(&file, &fp)
            .expect("an untouched file must pass the pre-write guard");

        // External rewrite between read and write: the guard refuses.
        fs::write(&file, "externally rewritten to a different length\n").unwrap();
        let err = super::confirm_unchanged_before_write(&file, &fp)
            .expect_err("a rewritten file must fail the pre-write guard");
        let msg = err.to_string();
        assert!(
            msg.contains("changed on disk") && msg.contains("re-read"),
            "error must direct a re-read-and-retry, got: {msg}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn batch_crlf_file_matches_lf_targets_and_stays_crlf() {
        // The batch path matches LF-authored targets against a CRLF file and
        // keeps the file's CRLF endings in the splice.
        let (root, _guard) = test_root("edit_batch_crlf");
        let file = root.join("a.txt");
        fs::write(&file, "one\r\ntwo\r\nthree\r\n").unwrap();
        let ex = executor(&root);

        ex.edit_file_multi(
            "a.txt",
            &[
                ("one".to_string(), "1".to_string()),
                ("three".to_string(), "3".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"1\r\ntwo\r\n3\r\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn miss_hint_lists_nearest_numbered_lines() {
        // 0-match with no overlap signal: the error carries up to 10 nearest
        // numbered lines from the file.
        let (root, _guard) = test_root("miss_nearest");
        let file = root.join("a.txt");
        let content: String = (1..=15).map(|i| format!("line {i}\n")).collect();
        fs::write(&file, &content).unwrap();
        let ex = executor(&root);

        let err = ex
            .edit_file("a.txt", "zzz qqq www", "replacement", false)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("1: line 1"), "must show numbered lines: {msg}");
        assert!(msg.contains("10: line 10"), "cap is 10 lines: {msg}");
        assert!(
            !msg.contains("11: line 11"),
            "must not exceed the 10-line cap: {msg}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
