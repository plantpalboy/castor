//! Tool output spilling and deterministic workspace skeleton generation.

use std::fs;
use std::path::{Path, PathBuf};

/// Default tool-output spill threshold (16 KiB). The `read_file` tool keeps
/// its output at or below `tools::fs::MAX_TOTAL_READ_BYTES` (12 KiB), so a
/// read can never be the trigger for a middle-deleting spill.
pub const SPILL_THRESHOLD_BYTES: usize = 16_384;

/// Spill one oversized tool output to disk and return the in-conversation
/// pointer text. `spill_scope` namespaces the spill file (the session id):
/// tool-call ids are only unique within a session, so two sessions replaying
/// the same id never overwrite each other's spill file.
pub fn spill_tool_output(
    output: &str,
    spill_scope: &str,
    tool_call_id: &str,
    scratch_root: Option<&Path>,
    threshold: Option<usize>,
) -> (String, Option<(usize, PathBuf)>) {
    let threshold = threshold.unwrap_or(SPILL_THRESHOLD_BYTES);
    let bytes = output.len();
    if bytes <= threshold {
        return (output.to_string(), None);
    }

    let sanitize = |raw: &str| -> String {
        let safe: String = raw
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .take(64)
            .collect();
        if safe.is_empty() {
            "out".to_string()
        } else {
            safe
        }
    };
    let safe_scope = sanitize(spill_scope);
    let safe_id = sanitize(tool_call_id);

    let fallback_scratch = std::env::temp_dir().join("castor_scratch");
    let base = scratch_root.unwrap_or(&fallback_scratch);
    let scratch_dir = base.join(".scratch");
    let _ = fs::create_dir_all(&scratch_dir);
    let file_path = scratch_dir.join(format!("tool_out_{safe_scope}_{safe_id}.txt"));

    match fs::write(&file_path, output) {
        Ok(()) => {
            let reported = dunce::canonicalize(&file_path).unwrap_or(file_path);
            let head: String = output.chars().take(1024).collect();
            let tail: String = output
                .chars()
                .rev()
                .take(1024)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let pointer = format!(
                "[Tool output spilled to disk. Full payload saved to: {}]\n\n\
--- Head preview ---\n{head}\n\
... [content elided] ...\n\
--- Tail preview ---\n{tail}\n\n\
Hint: use read_file with start_line/end_line or search_code to inspect specific regions of {}.",
                reported.display(),
                reported.display()
            );
            (pointer, Some((bytes, reported)))
        }
        Err(e) => {
            let head: String = output.chars().take(2048).collect();
            let truncated = format!(
                "[ToolOutputSpillError: could not write to {}: {e}]\n\n{head}\n\n... [remaining content truncated] ...",
                file_path.display()
            );
            (truncated, None)
        }
    }
}

const WORKSPACE_SKELETON_MAX_ENTRIES: usize = 40;

const WORKSPACE_SKELETON_IGNORED: &[&str] = &[".git", "target", "node_modules", ".scratch"];

const WORKSPACE_SKELETON_MANIFESTS: &[&str] = &[
    "Cargo.toml",
    "package.json",
    "pyproject.toml",
    "AGENTS.md",
    "README.md",
];

pub fn build_workspace_skeleton(workspace: &Path) -> String {
    let mut out = String::from("[Workspace Skeleton]\n");
    let mut dirs: Vec<String> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    if let Ok(iter) = fs::read_dir(workspace) {
        for entry in iter.filter_map(|e| e.ok()) {
            let name = entry.file_name().to_string_lossy().into_owned();
            let is_hidden = name.starts_with('.');
            let is_dir = entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
            if is_dir {
                if !is_hidden && !WORKSPACE_SKELETON_IGNORED.contains(&name.as_str()) {
                    dirs.push(name);
                }
            } else if WORKSPACE_SKELETON_MANIFESTS.contains(&name.as_str()) {
                files.push(name);
            }
        }
    }
    dirs.sort();
    dirs.dedup();
    files.sort();
    files.dedup();
    for d in dirs.iter().take(WORKSPACE_SKELETON_MAX_ENTRIES) {
        out.push_str(&format!("- {d}/\n"));
    }
    let more_dirs = dirs.len().saturating_sub(WORKSPACE_SKELETON_MAX_ENTRIES);
    for f in &files {
        out.push_str(&format!("- {f}\n"));
    }
    if more_dirs > 0 {
        out.push_str(&format!("({more_dirs} more…)\n"));
    }
    out
}

/// Hard character cap for the CPG/PPR prompt-retrieved context block.
pub const CPG_CONTEXT_CHAR_CAP: usize = 10_000;

/// Retrieve top relevant code symbols using the Code Property Graph & PageRank
/// and format them into a bounded prompt context block (hard-capped at
/// [`CPG_CONTEXT_CHAR_CAP`] characters).
///
/// `cache_enabled` gates the process-local graph cache: when false the graph
/// is rebuilt from the live tree on every call and nothing is cached.
#[cfg(feature = "ast")]
pub fn build_prompt_retrieved_context(
    workspace: &Path,
    prompt: &str,
    cache_enabled: bool,
) -> String {
    let graph = if cache_enabled {
        crate::tools::graph::CodePropertyGraph::build_from_workspace_for_prompt(
            workspace, 120, prompt,
        )
    } else {
        // Bypass: build directly from the live tree, never consulting or
        // populating the process-local cache.
        crate::tools::graph::CodePropertyGraph::build_from_workspace_for_prompt_uncached(
            workspace, 120, prompt,
        )
    };
    let relevant = graph.retrieve_relevant_symbols(prompt, 8);
    crate::tools::graph::render_graph_context(&relevant, CPG_CONTEXT_CHAR_CAP)
}

#[cfg(not(feature = "ast"))]
pub fn build_prompt_retrieved_context(
    _workspace: &Path,
    _prompt: &str,
    _cache_enabled: bool,
) -> String {
    String::new()
}

/// Build workspace skeleton augmented with PageRank-retrieved code context
/// when a prompt is provided.
pub fn build_workspace_skeleton_with_prompt(
    workspace: &Path,
    prompt: Option<&str>,
    cpg_cache_enabled: bool,
) -> String {
    let mut base = build_workspace_skeleton(workspace);
    if let Some(p) = prompt {
        let ctx = build_prompt_retrieved_context(workspace, p, cpg_cache_enabled);
        if !ctx.is_empty() {
            base.push('\n');
            base.push_str(&ctx);
        }
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the cache disabled the graph is rebuilt from the live tree on
    /// every call: the retrieved context always reflects the current file
    /// contents, and the shared cache stays untouched.
    #[cfg(feature = "ast")]
    #[test]
    fn cpg_cache_disabled_bypasses_and_sees_live_edits() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(
            tmp.path().join("a.rs"),
            "pub fn cache_probe_original() {}\n",
        )
        .unwrap();
        let prompt = "cache_probe_original";

        let first = build_prompt_retrieved_context(tmp.path(), prompt, false);
        assert!(first.contains("cache_probe_original"), "{first}");

        fs::write(tmp.path().join("a.rs"), "pub fn cache_probe_renamed() {}\n").unwrap();
        let second = build_prompt_retrieved_context(tmp.path(), prompt, false);
        assert!(
            second.contains("cache_probe_renamed"),
            "a disabled cache must reflect the live tree: {second}"
        );
        assert!(
            !second.contains("cache_probe_original"),
            "the stale symbol must not survive a disabled-cache rebuild: {second}"
        );
    }

    #[test]
    fn tool_output_spill_below_threshold_returns_unchanged() {
        let (out, spilled) = spill_tool_output("short", "sess", "id1", None, Some(100));
        assert_eq!(out, "short");
        assert!(spilled.is_none());
    }

    #[test]
    fn tool_output_spill_above_threshold_spills_to_scratch() {
        let tmp = tempfile::tempdir().unwrap();
        let payload = "x".repeat(200);
        let (out, spilled) =
            spill_tool_output(&payload, "sess", "call_123", Some(tmp.path()), Some(100));
        assert!(out.contains("[Tool output spilled to disk"));
        assert!(spilled.is_some());
        let (bytes, path) = spilled.unwrap();
        assert_eq!(bytes, 200);
        assert!(path.exists());
        assert_eq!(fs::read_to_string(path).unwrap(), payload);
    }

    #[test]
    fn build_workspace_skeleton_is_deterministic_sorted_and_excludes_build_state() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("target")).unwrap();
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::write(root.join("Cargo.toml"), "[package]").unwrap();
        fs::write(root.join("random_output.mp4"), "binary").unwrap();

        let skeleton = build_workspace_skeleton(root);
        assert!(skeleton.contains("- src/\n"));
        assert!(!skeleton.contains("- target/"));
        assert!(!skeleton.contains("- .git/"));
        assert!(skeleton.contains("- Cargo.toml\n"));
        assert!(!skeleton.contains("random_output.mp4"));
    }
}
