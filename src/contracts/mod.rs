//! Canonical contract registry for every LLM-facing contract Castor serves.
//!
//! Each [`ContractEntry`] records one prompt surface the runtime actually
//! sends to a model: the Cloud-facing contracts ([`cloud`]) that the Lead
//! Architect (MCP client) reads, and the Local-facing contracts ([`local`])
//! the worker runtime composes for the sandboxed peer engineer. [`all_contracts`]
//! is the ground-up registry over both audiences.
//!
//! Contract bodies live next to the live constants they describe, and bound
//! numeric facts are re-asserted against those constants in the unit tests at
//! the bottom of this file so a drifted literal fails the gate.

pub mod cloud;
pub mod local;
pub mod render;

/// The model-facing audience a contract is addressed to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Audience {
    /// Cloud MCP client (Lead Architect): tool schemas, dispatch protocol,
    /// `ServerInfo::instructions`.
    Cloud,
    /// Local sandboxed worker (peer engineer): system prompt, tool schemas,
    /// in-session runtime directives.
    Local,
}

/// One registered LLM contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractEntry {
    /// Stable, unique registry id (kebab-case).
    pub id: &'static str,
    /// Human-readable title.
    pub title: &'static str,
    /// Target audience.
    pub audience: Audience,
    /// Where the contract lives or is emitted (`file:line`, MCP surface, or
    /// doc root).
    pub source_location: &'static str,
    /// The contract text itself (the prompt bytes, or a truthful description
    /// of the surface's exact bytes).
    pub body: String,
    /// Numeric facts the body asserts, bound to their live Rust constants
    /// (e.g. `"10,240" -> fs::MAX_READ_OUTPUT_BYTES`).
    pub bound_constants: Vec<(&'static str, &'static str)>,
}

/// The full ground-up registry of Cloud- and Local-facing contracts.
pub fn all_contracts() -> Vec<ContractEntry> {
    let mut entries = cloud::entries();
    entries.extend(local::entries());
    #[cfg(feature = "mcp")]
    entries.push(local::dgi_rubric_contract());
    entries
}

#[cfg(test)]
mod tests {
    use super::{render, *};

    #[test]
    fn every_entry_body_is_non_empty() {
        for e in all_contracts() {
            assert!(
                !e.body.trim().is_empty(),
                "contract '{}' has an empty body",
                e.id
            );
            assert!(
                !e.title.trim().is_empty(),
                "contract '{}' has an empty title",
                e.id
            );
            assert!(
                !e.source_location.trim().is_empty(),
                "contract '{}' has an empty source_location",
                e.id
            );
        }
    }

    #[test]
    fn ids_are_unique() {
        let entries = all_contracts();
        let mut seen: Vec<&str> = Vec::new();
        for e in &entries {
            assert!(!seen.contains(&e.id), "duplicate contract id '{}'", e.id);
            seen.push(e.id);
        }
    }

    /// Comment-hygiene gate: every comment line under `src/` and `tests/`
    /// must state present-state facts. Ticket/audit tags, stale-work markers,
    /// and the retired brand word are banned so drift cannot regress. The
    /// banned patterns are assembled from fragments at runtime and this
    /// function's own body is skipped, so the gate never matches itself.
    #[test]
    fn comments_carry_no_drift_markers() {
        const HASH: char = '#';
        fn join(parts: &[&str]) -> String {
            parts.join("")
        }
        let banned: Vec<String> = [
            join(&["micro", "kernel"]),
            join(&["Issue", " ", &HASH.to_string()]),
            join(&["issue", " ", &HASH.to_string()]),
            join(&["Audit", " ", "fix"]),
            join(&["Step", " ", "10a"]),
            join(&["adversarial", " ", "audit"]),
            join(&["old", " ", "behavior"]),
            join(&["TO", "DO:"]),
            join(&["FIX", "ME:"]),
            join(&["HA", "CK:"]),
        ]
        .into_iter()
        .map(|p| p.to_lowercase())
        .collect();
        const GATE_FN: &str = "comments_carry_no_drift_markers";

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut violations: Vec<String> = Vec::new();
        let mut stack = vec![root.join("src"), root.join("tests")];
        while let Some(d) = stack.pop() {
            for entry in
                std::fs::read_dir(&d).unwrap_or_else(|e| panic!("cannot read {}: {e}", d.display()))
            {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.extension().is_none_or(|x| x != "rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
                let lines: Vec<&str> = text.lines().collect();
                // Locate the gate function body so its own source is exempt.
                let gate_start = lines
                    .iter()
                    .position(|l| l.contains(GATE_FN) && l.contains("fn "))
                    .unwrap_or(usize::MAX);
                let gate_end = lines[gate_start.min(lines.len().saturating_sub(1))..]
                    .iter()
                    .position(|l| l.trim() == "}")
                    .map(|p| gate_start + p)
                    .unwrap_or(usize::MAX);
                for (i, line) in lines.iter().enumerate() {
                    if i >= gate_start && i <= gate_end {
                        continue;
                    }
                    let trimmed = line.trim_start();
                    let is_comment = trimmed.starts_with("//")
                        || trimmed.starts_with("/*")
                        || trimmed.starts_with('*');
                    if !is_comment {
                        continue;
                    }
                    let lower = line.to_lowercase();
                    for pat in &banned {
                        if lower.contains(pat.as_str()) {
                            violations.push(format!(
                                "{}:{}: '{}' in '{}'",
                                path.strip_prefix(root).unwrap_or(&path).display(),
                                i + 1,
                                pat,
                                line.trim()
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            violations.is_empty(),
            "comment hygiene violations (present-state comments only):\n{}",
            violations.join("\n")
        );
    }

    /// Version single-source-of-truth gate: `package.json` must carry the
    /// same version as `Cargo.toml` (surfaced via `CARGO_PKG_VERSION`), and
    /// no `.rs` file under `src/` may hardcode the package version as a
    /// literal — every surface reads `crate::CASTOR_VERSION`.
    #[test]
    fn version_single_source_of_truth_holds() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let package_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(manifest_dir.join("package.json"))
                .expect("package.json must be readable"),
        )
        .expect("package.json must be valid JSON");
        let pkg_version = package_json["version"]
            .as_str()
            .expect("package.json must carry a string version");
        assert_eq!(
            pkg_version,
            env!("CARGO_PKG_VERSION"),
            "package.json version drifted from Cargo.toml"
        );
        assert_eq!(pkg_version, crate::CASTOR_VERSION);

        // Scan every Rust source under `src/` for a hardcoded copy of the
        // version literal; this gate's own body never contains it (the needle
        // is built at runtime), so no self-exemption is needed.
        let needle: &str = pkg_version;
        let mut stack = vec![manifest_dir.join("src")];
        let mut offenders: Vec<String> = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir)
                .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
            {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.extension().is_none_or(|x| x != "rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
                for (i, line) in text.lines().enumerate() {
                    if line.contains(needle) {
                        offenders.push(format!(
                            "{}:{}: {}",
                            path.strip_prefix(manifest_dir).unwrap_or(&path).display(),
                            i + 1,
                            line.trim()
                        ));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "hardcoded version literal '{needle}' found under src/ (read crate::CASTOR_VERSION instead):\n{}",
            offenders.join("\n")
        );
    }

    #[test]
    fn bound_constants_match_live_values() {
        let entries = all_contracts();
        let mut checked = 0;
        for e in &entries {
            for (value, constant) in &e.bound_constants {
                // Parse the claimed value and compare against the live
                // constant it names.
                let live: u64 = match *constant {
                    "fs::MAX_READ_OUTPUT_BYTES" => crate::tools::fs::MAX_READ_OUTPUT_BYTES as u64,
                    "fs::MAX_TOTAL_READ_BYTES" => crate::tools::fs::MAX_TOTAL_READ_BYTES as u64,
                    "fs::DEFAULT_READ_WINDOW_LINES" => {
                        crate::tools::fs::DEFAULT_READ_WINDOW_LINES as u64
                    }
                    "fs::MAX_READ_LINE_CHARS" => crate::tools::fs::MAX_READ_LINE_CHARS as u64,
                    "skeleton::SPILL_THRESHOLD_BYTES" => {
                        crate::runner::skeleton::SPILL_THRESHOLD_BYTES as u64
                    }
                    "ast::MAX_MATCHES" => crate::tools::ast::MAX_MATCHES as u64,
                    "tools::codemode::MAX_OUTPUT_BYTES" => {
                        crate::tools::codemode::MAX_OUTPUT_BYTES as u64
                    }
                    "tools::codemode::DEFAULT_TIMEOUT_MS" => {
                        crate::tools::codemode::DEFAULT_TIMEOUT_MS
                    }
                    "tools::codemode::MAX_TIMEOUT_MS" => crate::tools::codemode::MAX_TIMEOUT_MS,
                    "tools::codemode::MAX_RAN_CALLS_REPORTED" => {
                        crate::tools::codemode::MAX_RAN_CALLS_REPORTED as u64
                    }
                    "fs::MAX_SEARCH_LINE_CHARS" => crate::tools::fs::MAX_SEARCH_LINE_CHARS as u64,
                    #[cfg(feature = "mcp")]
                    "mcp::TIMEOUT_MS_MIN" => crate::mcp::TIMEOUT_MS_MIN,
                    #[cfg(feature = "mcp")]
                    "mcp::TIMEOUT_MS_MAX" => crate::mcp::TIMEOUT_MS_MAX,
                    "shell::BASH_TEST_TIMEOUT_CEILING_MS" => {
                        crate::contracts::local::BASH_TEST_TIMEOUT_CEILING_MS
                    }
                    "skeleton::CPG_CONTEXT_CHAR_CAP" => {
                        crate::runner::skeleton::CPG_CONTEXT_CHAR_CAP as u64
                    }
                    "shell::jobs::JOB_STREAM_CAP_BYTES" => {
                        crate::tools::shell::jobs::JOB_STREAM_CAP_BYTES as u64
                    }
                    // Context watermarks: bind the tier percentages asserted
                    // by the context-budget contract to the live constants.
                    "context::MASK_WATERMARK_PCT" => crate::runner::context::MASK_WATERMARK_PCT,
                    "context::COMPACTION_WATERMARK_PCT" => {
                        crate::runner::context::COMPACTION_WATERMARK_PCT
                    }
                    "context::IN_FLIGHT_CEILING_PCT" => {
                        crate::runner::context::IN_FLIGHT_CEILING_PCT
                    }
                    other => panic!("contract '{}' binds unknown constant '{other}'", e.id),
                };
                let claimed: u64 = value.replace(',', "").parse().unwrap_or_else(|_| {
                    panic!(
                        "contract '{}' binds non-numeric value '{value}' for '{constant}'",
                        e.id
                    )
                });
                assert_eq!(
                    claimed, live,
                    "contract '{}' binds '{constant}' to {value} but the live value is {live}",
                    e.id
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "no bound constants registered at all");
    }

    #[test]
    fn rendered_formats_carry_the_full_registry() {
        // The `--format json` / `--format html` renderers must present every
        // registered contract (and nothing from a deleted v1 path).
        let entries = all_contracts();
        let json = render::render_json(&entries);
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        let arr = parsed.as_array().expect("JSON array");
        assert_eq!(arr.len(), entries.len());
        for e in &entries {
            assert_eq!(
                arr[0..]
                    .iter()
                    .find(|v| v["id"] == e.id)
                    .map(|v| v["body"].as_str().unwrap_or("")),
                Some(e.body.as_str()),
                "json body mismatch for {}",
                e.id
            );
        }
        let html = render::render_html(&entries);
        assert!(html.contains("<!doctype html>"));
        for e in &entries {
            assert!(html.contains(e.id), "html missing {}", e.id);
        }
    }
}
