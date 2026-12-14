//! Message shaping, think-tag stripping, delimiter sanitization, tool-call
//! argument normalization, and metrics projection.

use crate::engine::{Completion, Message, Metrics, ToolCall};

/// Extract the best available text from a completion (`content`, falling back
/// to trimmed `reasoning_content` when `content` is whitespace-only).
pub(crate) fn completion_text(completion: &Completion) -> String {
    if !completion.content.trim().is_empty() {
        completion.content.clone()
    } else if let Some(rc) = completion
        .reasoning_content
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        rc.to_string()
    } else {
        completion.content.clone()
    }
}

pub(crate) fn msg(role: &str, content: impl Into<String>) -> Message {
    Message {
        role: role.into(),
        content: content.into(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        reasoning_content: None,
    }
}

/// Normalize the assistant turn's interleaved reasoning trace for history:
/// `None` for a blank/whitespace-only trace so the echoed message never
/// carries an empty `reasoning_content`. The caller strips raw thinking tags
/// from `content` before persisting, so the trace is never duplicated into
/// `content`.
pub(crate) fn normalize_reasoning_trace(rc: Option<String>) -> Option<String> {
    rc.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Strip reasoning traces from an assistant message before persisting it in
/// multi-turn conversation history, preventing context bloat and prompt-cache
/// invalidation.
pub(crate) fn strip_think_tags(content: &str) -> String {
    strip_reasoning_tags(content, concat!("<th", "ink>"), concat!("</th", "ink>"))
}

/// Generic reasoning-tag stripper: removes `open_tag`..`close_tag` spans from
/// `content` and trims a dangling open tag.
pub(crate) fn strip_reasoning_tags(content: &str, open_tag: &str, close_tag: &str) -> String {
    let mut result = content.to_string();
    while let Some(start) = result.find(open_tag) {
        let abs = start;
        if let Some(rel_end) = result[abs..].find(close_tag) {
            result.replace_range(abs..abs + rel_end + close_tag.len(), "");
        } else {
            result.truncate(abs);
            break;
        }
    }
    result.trim().to_string()
}

/// Insert a zero-width space after `<` in any occurrence of `open_tag` or
/// `close_tag` inside `text`, so downstream tool-call parsers never see a
/// valid XML-like delimiter embedded in reasoning content. The insertion
/// point is advanced by one full `char`, so the split never lands inside a
/// multi-byte character.
pub(crate) fn sanitize_tool_delimiters(text: &str, open_tag: &str, close_tag: &str) -> String {
    let mut result = text.to_string();
    for tag in [open_tag, close_tag] {
        let mut from = 0;
        while from <= result.len() {
            match result[from..].find(tag) {
                Some(rel) => {
                    let pos = from + rel;
                    let char_len = result[pos..].chars().next().map_or(1, |c| c.len_utf8());
                    result.insert(pos + char_len, '\u{200b}');
                    from = pos + char_len + tag.len();
                }
                None => break,
            }
        }
    }
    result
}

/// Resolve the final report from the turn's assistant `content` and the
/// optional `finish(summary)` payload: the sibling `content` is never
/// silently dropped, and neither half is duplicated when one subsumes the
/// other. Each side is trimmed; an empty/absent summary yields the content
/// alone, empty content yields the summary alone, an equal or substring
/// summary yields the content alone, and a summary that contains the
/// content yields the summary alone. Two distinct non-subsumed halves join
/// as `content`, a `---` separator, then the summary.
pub(crate) fn resolve_final_report(content: &str, summary: Option<String>) -> String {
    let c = content.trim();
    let s = summary.as_deref().map(str::trim).filter(|s| !s.is_empty());
    match s {
        None => c.to_string(),
        Some(s) if c.is_empty() => s.to_string(),
        Some(s) if s == c || c.contains(s) => c.to_string(),
        Some(s) if s.contains(c) => s.to_string(),
        Some(s) => format!("{c}\n\n---\n\n{s}"),
    }
}

/// Outcome of validating a completion's tool calls against the OpenAI
/// `/chat/completions` contract before the assistant message is recorded in
/// `messages` history.
pub(crate) struct ToolCallValidation {
    /// The tool calls with every `arguments` payload normalized to a string
    /// that parses as a JSON object (never raw truncated / non-object JSON).
    pub calls: Vec<ToolCall>,
    /// One entry per invalid tool call: `(index, name, raw_arguments)` where
    /// `raw_arguments` is the exact payload the model emitted.
    pub invalid: Vec<(usize, String, String)>,
}

/// Validate the tool calls of a completion on receipt: any `arguments` that
/// is not valid JSON *object* text (truncated fragments like `{"command": "ls`,
/// non-object JSON like `null` / `[]` / `"ls"` / `42` / `true`, or empty
/// strings) is normalized via [`crate::engine::sanitize_tool_call_arguments`]
/// so the poisoned payload never enters `messages` history and 400s the next
/// upstream `/chat/completions` call. The raw payloads are returned so the
/// session loop can answer the model with an explicit retry error.
pub(crate) fn validate_tool_calls(calls: &[ToolCall]) -> ToolCallValidation {
    let mut out = Vec::with_capacity(calls.len());
    let mut invalid = Vec::new();
    for (i, tc) in calls.iter().enumerate() {
        let trimmed = tc.arguments.trim();
        let valid = trimmed.starts_with('{')
            && trimmed.ends_with('}')
            && serde_json::from_str::<serde_json::Value>(trimmed)
                .map(|v| v.is_object())
                .unwrap_or(false);
        if !valid {
            invalid.push((i, tc.name.clone(), tc.arguments.clone()));
        }
        let mut normalized = tc.clone();
        normalized.arguments = crate::engine::sanitize_tool_call_arguments(&tc.arguments);
        out.push(normalized);
    }
    ToolCallValidation {
        calls: out,
        invalid,
    }
}

/// The tool-result text answering the model when it emitted tool calls whose
/// `arguments` were not a valid JSON object, so it can retry with correct
/// arguments instead of the raw payload poisoning conversation history.
pub(crate) fn invalid_tool_arguments_message(name: &str, raw: &str) -> String {
    let preview: String = raw.chars().take(300).collect();
    format!(
        "Error: the arguments for tool '{name}' were not a valid JSON object and \
         were rejected before execution. Received (truncated to 300 chars): \
         {preview:?} Re-emit the tool call with arguments as a single JSON object, \
         e.g. {{\"command\": \"ls -la\"}}."
    )
}

/// The per-turn `metrics` object embedded in a `dispatch` event.
pub(crate) fn metrics_json(m: &Metrics) -> serde_json::Value {
    let mut o = serde_json::Map::new();
    if let Some(p) = m.prompt_tokens {
        o.insert("prompt_tokens".into(), serde_json::json!(p));
    }
    if let Some(k) = m.cached_tokens {
        o.insert("cached_tokens".into(), serde_json::json!(k));
    }
    if let Some(c) = m.completion_tokens {
        o.insert("completion_tokens".into(), serde_json::json!(c));
    }
    if let Some(r) = m.reasoning_tokens {
        o.insert("reasoning_tokens".into(), serde_json::json!(r));
    }
    if let Some(r) = m.tokens_per_sec {
        o.insert("tokens_per_sec".into(), serde_json::json!(r));
    }
    if let Some(t) = m.ttft_ms {
        o.insert("ttft_ms".into(), serde_json::json!(t));
    }
    o.insert("total_ms".into(), serde_json::json!(m.total_ms));
    if m.engine.source != crate::engine::TimingSource::Unavailable {
        o.insert(
            "timing_source".into(),
            serde_json::json!(m.engine.source.as_str()),
        );
    }
    if let Some(n) = m.engine.prompt_tokens {
        o.insert("engine_prompt_tokens".into(), serde_json::json!(n));
    }
    if let Some(ms) = m.engine.prompt_ms {
        o.insert("engine_prompt_ms".into(), serde_json::json!(ms));
    }
    if let Some(n) = m.engine.decode_tokens {
        o.insert("engine_decode_tokens".into(), serde_json::json!(n));
    }
    if let Some(ms) = m.engine.decode_ms {
        o.insert("engine_decode_ms".into(), serde_json::json!(ms));
    }
    serde_json::Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_reasoning_trace_drops_blank_and_trims() {
        assert_eq!(normalize_reasoning_trace(None), None);
        assert_eq!(normalize_reasoning_trace(Some(String::new())), None);
        assert_eq!(normalize_reasoning_trace(Some("  \n ".into())), None);
        assert_eq!(
            normalize_reasoning_trace(Some("  weighing the options  ".into())),
            Some("weighing the options".to_string())
        );
    }

    #[test]
    fn assistant_history_never_duplicates_reasoning_into_content() {
        // The session strips raw thinking tags from `content` and carries the
        // trace separately in `reasoning_content`; the stripped content must
        // not contain the trace text, and the trace survives normalization.
        let open = concat!("<", "think>");
        let close = concat!("</", "think>");
        let raw = format!("{open}the answer is 42{close}Done.");
        let stripped = strip_reasoning_tags(&raw, open, close);
        assert_eq!(stripped, "Done.");
        assert!(!stripped.contains("the answer is 42"));
        let m = msg("assistant", stripped);
        assert_eq!(
            normalize_reasoning_trace(Some("the answer is 42".into())),
            Some("the answer is 42".to_string())
        );
        // The echoed message keeps content and trace disjoint.
        let mut echoed = m;
        echoed.reasoning_content = normalize_reasoning_trace(Some("the answer is 42".into()));
        assert!(
            !echoed
                .content
                .contains(echoed.reasoning_content.as_deref().unwrap())
        );
        assert_eq!(
            echoed.reasoning_content.as_deref(),
            Some("the answer is 42")
        );
    }

    #[test]
    fn strip_reasoning_tags_removes_open_and_close_span() {
        let open = concat!("<th", "ink>");
        let close = concat!("</th", "ink>");
        let content = format!("before {open} reasoning {close} after");
        assert_eq!(strip_reasoning_tags(&content, open, close), "before  after");
    }

    #[test]
    fn strip_reasoning_tags_truncates_dangling_open_tag() {
        let open = concat!("<th", "ink>");
        let close = concat!("</th", "ink>");
        assert_eq!(
            strip_reasoning_tags(&format!("start {open} tail"), open, close),
            "start"
        );
    }

    #[test]
    fn strip_reasoning_tags_is_noop_when_absent() {
        let open = concat!("<th", "ink>");
        let close = concat!("</th", "ink>");
        assert_eq!(
            strip_reasoning_tags("no tags here", open, close),
            "no tags here"
        );
    }

    #[test]
    fn sanitize_tool_delimiters_inserts_zwsp_after_open_angle() {
        let open = concat!("<th", "ink>");
        let close = concat!("</th", "ink>");
        let text = format!("here {open} body {close} done");
        let out = sanitize_tool_delimiters(&text, open, close);
        assert!(out.contains('\u{200b}'), "expected ZWSP: {out:?}");
        assert!(!out.contains(open), "raw open tag survived: {out:?}");
        assert!(!out.contains(close), "raw close tag survived: {out:?}");
        assert_eq!(out.chars().count(), text.chars().count() + 2);
    }

    #[test]
    fn sanitize_tool_delimiters_is_char_boundary_safe() {
        // A multi-byte character directly after the tag: the ZWSP must land
        // after the whole character, never split inside it (which would
        // panic on the string slice).
        let open = concat!("<th", "ink>");
        let close = concat!("</th", "ink>");
        let text = format!("{open}\u{e9}tail {close}\u{4e2d}\u{6587}");
        let out = sanitize_tool_delimiters(&text, open, close);
        assert!(!out.contains(open), "raw open tag survived: {out:?}");
        assert!(!out.contains(close), "raw close tag survived: {out:?}");
        assert!(out.contains('\u{e9}'), "character split: {out:?}");
        assert!(out.contains("\u{4e2d}\u{6587}"), "character split: {out:?}");
    }

    #[test]
    fn resolve_final_report_never_drops_content_and_never_duplicates() {
        // No summary: the content is the report.
        assert_eq!(resolve_final_report("full report", None), "full report");
        // Empty/whitespace summary: content alone.
        assert_eq!(resolve_final_report("report", Some("   ".into())), "report");
        // Empty content: the summary alone.
        assert_eq!(resolve_final_report("", Some("summary".into())), "summary");
        // Summary subsumed by content: no duplicate echo.
        assert_eq!(
            resolve_final_report("prefix summary suffix", Some("summary".into())),
            "prefix summary suffix"
        );
        // Equal (post-trim) strings collapse to one copy.
        assert_eq!(
            resolve_final_report("same text", Some("  same text  ".into())),
            "same text"
        );
        // Content subsumed by summary: the summary alone.
        assert_eq!(
            resolve_final_report("brief", Some("a long summary about brief".into())),
            "a long summary about brief"
        );
        // Two distinct halves: both preserved, joined by the separator.
        assert_eq!(
            resolve_final_report("detail A", Some("detail B".into())),
            "detail A\n\n---\n\ndetail B"
        );
    }

    #[test]
    fn validate_tool_calls_flags_truncated_json() {
        let calls = vec![ToolCall {
            index: 0,
            id: "c1".into(),
            name: "bash".into(),
            arguments: r#"{"command": "ls"#.into(),
        }];
        let v = validate_tool_calls(&calls);
        assert_eq!(v.invalid.len(), 1);
        assert_eq!(v.invalid[0].1, "bash");
        assert_eq!(v.invalid[0].2, r#"{"command": "ls"#);
        // Normalized call parses as a JSON object and preserves the raw text.
        let parsed: serde_json::Value = serde_json::from_str(&v.calls[0].arguments).unwrap();
        assert!(parsed.is_object());
        assert_eq!(
            parsed[crate::engine::RAW_ARGUMENTS_KEY].as_str(),
            Some(r#"{"command": "ls"#)
        );
    }

    #[test]
    fn validate_tool_calls_flags_non_object_json() {
        for raw in ["null", "[]", "\"ls\"", "42", "true"] {
            let calls = vec![ToolCall {
                index: 0,
                id: "c1".into(),
                name: "bash".into(),
                arguments: raw.into(),
            }];
            let v = validate_tool_calls(&calls);
            assert_eq!(v.invalid.len(), 1, "{raw} must be flagged invalid");
            let parsed: serde_json::Value = serde_json::from_str(&v.calls[0].arguments).unwrap();
            assert!(parsed.is_object(), "{raw} normalized to non-object");
        }
    }

    #[test]
    fn validate_tool_calls_flags_empty_arguments() {
        let calls = vec![ToolCall {
            index: 0,
            id: "c1".into(),
            name: "bash".into(),
            arguments: String::new(),
        }];
        let v = validate_tool_calls(&calls);
        assert_eq!(v.invalid.len(), 1);
        assert_eq!(v.calls[0].arguments, "{}");
    }

    #[test]
    fn validate_tool_calls_accepts_valid_objects() {
        let calls = vec![
            ToolCall {
                index: 0,
                id: "c1".into(),
                name: "bash".into(),
                arguments: r#"{"command":"ls -la"}"#.into(),
            },
            ToolCall {
                index: 1,
                id: "c2".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"Cargo.toml"}"#.into(),
            },
        ];
        let v = validate_tool_calls(&calls);
        assert!(v.invalid.is_empty());
        assert_eq!(v.calls[0].arguments, r#"{"command":"ls -la"}"#);
        assert_eq!(v.calls[1].arguments, r#"{"path":"Cargo.toml"}"#);
    }

    #[test]
    fn invalid_tool_arguments_message_names_tool_and_previews_raw() {
        let m = invalid_tool_arguments_message("bash", r#"{"command": "ls"#);
        assert!(m.contains("bash"), "{m}");
        assert!(m.contains("not a valid JSON object"), "{m}");
        assert!(m.contains("command"), "{m}");
    }
}
