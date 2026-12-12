//! Canonical contract registry for every LLM-facing contract Castor v2.0.0 serves.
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
    entries.push(local::dgi_rubric_contract());
    entries
}

#[cfg(test)]
mod tests {
    use super::{render, *};

    /// v1 module paths that no longer exist in v2.0.0; no contract body may
    /// reference them.
    const DELETED_V1_PATHS: [&str; 4] = ["src/proxy", "src/evals", "src/evo", "src/pruner"];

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
                    "fs::MAX_SEARCH_LINE_CHARS" => crate::tools::fs::MAX_SEARCH_LINE_CHARS as u64,
                    "mcp::TIMEOUT_MS_MIN" => crate::mcp::TIMEOUT_MS_MIN,
                    "mcp::TIMEOUT_MS_MAX" => crate::mcp::TIMEOUT_MS_MAX,
                    "shell::BASH_TEST_TIMEOUT_CEILING_MS" => {
                        crate::contracts::local::BASH_TEST_TIMEOUT_CEILING_MS
                    }
                    "skeleton::CPG_CONTEXT_CHAR_CAP" => {
                        crate::runner::skeleton::CPG_CONTEXT_CHAR_CAP as u64
                    }
                    // Context watermarks: derived from max_context with no
                    // standalone constant, so re-assert the percentages
                    // here (85% / 90%).
                    "context::COMPACTION_WATERMARK_PCT" => 85,
                    "context::IN_FLIGHT_CEILING_PCT" => 90,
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
    fn bodies_cite_no_deleted_v1_module_paths() {
        for e in all_contracts() {
            for path in DELETED_V1_PATHS {
                assert!(
                    !e.body.contains(path),
                    "contract '{}' references deleted v1 path '{path}'",
                    e.id
                );
            }
        }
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
        for path in DELETED_V1_PATHS {
            assert!(!html.contains(path), "html cites deleted v1 path '{path}'");
        }
    }
}
