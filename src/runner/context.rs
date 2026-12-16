//! Token counting, in-flight ceilings, and session message persistence.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::engine::{Message, ToolCall};
use crate::state::StateDir;

use super::messages::strip_think_tags;

pub(crate) const CONTEXT_CEILING_DIRECTIVE: &str = "[System: Working context budget has reached 95%. Do not execute further workspace tools. \
     Keep reasoning minimal so your complete finish(summary) or final synthesis fits inside the remaining 5% headroom, and respond immediately.]";

pub(crate) const MAX_IN_FLIGHT_COMPACTIONS: u32 = 2;

pub(crate) const IN_FLIGHT_COMPACTION_PROMPT: &str = "[System: Working context budget has reached 90%. Do NOT call any workspace tools. \
     Write a concise, dense engineering checkpoint preserving all verified findings, exact `file:line` coordinates, \
     files created or modified, passing and failing tests/checks, and the remaining checklist so execution can continue cleanly.]";

pub(crate) const PRECOMPUTE_COMPACTION_PROMPT: &str = "[System: Background checkpoint precompute — do NOT call any workspace tools. \
     Summarize the conversation so far in exactly four sections: Objective; Decisions; Work State; Next Move. \
     Keep every verified finding, exact `file:line` coordinate, file created or modified, and passing or failing \
     check. The most recent turns are retained verbatim; this summary replaces only the older prefix.]";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PersistedMessage {
    pub(crate) role: String,
    pub(crate) content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tool_calls: Vec<PersistedToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tool_call_id: Option<String>,
    /// The assistant turn's interleaved reasoning trace, persisted so a
    /// resumed session replays the same `reasoning_content` history. Absent
    /// (or `None`) serializes to no key at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PersistedToolCall {
    pub(crate) index: usize,
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: String,
}
impl From<&PersistedMessage> for Message {
    fn from(p: &PersistedMessage) -> Self {
        Message {
            role: p.role.clone(),
            content: p.content.clone(),
            tool_calls: p
                .tool_calls
                .iter()
                .map(|t| ToolCall {
                    index: t.index,
                    id: t.id.clone(),
                    name: t.name.clone(),
                    arguments: t.arguments.clone(),
                })
                .collect(),
            tool_call_id: p.tool_call_id.clone(),
            reasoning_content: p.reasoning_content.clone(),
        }
    }
}

pub(crate) fn to_persisted(m: &Message) -> PersistedMessage {
    let content = if m.role == "assistant" {
        strip_think_tags(&m.content)
    } else {
        m.content.clone()
    };
    PersistedMessage {
        role: m.role.clone(),
        content,
        tool_calls: m
            .tool_calls
            .iter()
            .map(|t| PersistedToolCall {
                index: t.index,
                id: t.id.clone(),
                name: t.name.clone(),
                arguments: t.arguments.clone(),
            })
            .collect(),
        tool_call_id: m.tool_call_id.clone(),
        reasoning_content: m.reasoning_content.clone(),
    }
}

pub(crate) fn session_messages_path(state: &StateDir, session_id: &str) -> PathBuf {
    state.sessions().join(session_id).join("messages.json")
}

/// Serialize the persistable message history (system messages dropped).
pub(crate) fn prepare_persisted(messages: &[Message]) -> Vec<PersistedMessage> {
    messages
        .iter()
        .filter(|m| m.role != "system")
        .map(to_persisted)
        .collect()
}

/// Write a prepared history to `<state>/sessions/<id>/messages.json`.
pub(crate) fn write_persisted(state: &StateDir, session_id: &str, sanitized: &[PersistedMessage]) {
    let path = session_messages_path(state, session_id);
    if let Some(parent) = path.parent()
        && let Err(e) = fs::create_dir_all(parent)
    {
        warn!(session = %session_id, "failed to create session history dir: {e}");
        return;
    }
    // Compact JSON: `messages.json` is machine-read on resume only; the
    // pretty-printed bytes cost IO and disk on every turn for no consumer.
    match serde_json::to_vec(sanitized) {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            // Temp + atomic rename via the shared fs helper: a reader never
            // observes a half-written history, even if the write fails
            // mid-way.
            if let Err(e) = crate::tools::fs::atomic_write(&path, &text) {
                warn!(session = %session_id, "failed to persist session history: {e}");
            }
        }
        Err(e) => {
            warn!(session = %session_id, "failed to serialize session history: {e}");
        }
    }
}

pub(crate) fn load_messages(state: &StateDir, session_id: &str) -> Option<Vec<Message>> {
    let path = session_messages_path(state, session_id);
    let bytes = fs::read(&path).ok()?;
    let persisted: Vec<PersistedMessage> = serde_json::from_slice(&bytes).ok()?;
    Some(persisted.iter().map(Message::from).collect())
}

pub(crate) fn approx_tokens(text: &str) -> usize {
    text.chars().count() / 4
}

/// Conservative token accounting for message content: the same chars/3
/// sizing [`uncounted_tail_tokens`] uses for code/JSON (content tokenizes
/// closer to ~3 chars/token than chars/4).
fn message_content_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(3)
}

/// Conservative token estimate for the assistant `tool_calls` carried on one
/// message: tool name, JSON `arguments`, ids, and per-call framing overhead.
/// Shared by [`history_tokens`] and [`uncounted_tail_tokens`] so the whole
/// history and the uncounted tail are accounted identically.
fn tool_calls_tokens(tool_calls: &[ToolCall]) -> usize {
    tool_calls
        .iter()
        .map(|tc| {
            let chars = tc.name.len() + tc.arguments.chars().count() + tc.id.chars().count() + 16;
            chars.div_ceil(3)
        })
        .sum()
}

/// Conservative token estimate of the fixed prompt baseline: the system
/// prompt plus the tool-schema block the engine sends with every call.
/// `history_tokens` deliberately *includes* this baseline (the system prompt
/// is not persisted in `messages.json`) so a resumed/carryover history is
/// measured the way the engine actually counts it — a multi-KB system prompt
/// plus schemas is hundreds of tokens a content-only chars/4 count would
/// drop, letting an undercounted history sail past the Tier-1 mask watermark
/// when the engine does not serve `/tokenize`.
pub const PROMPT_BASELINE_TOKENS: usize = 512;

/// Corrected whole-history token estimate: message content + assistant
/// `tool_calls` (names, arguments, framing) + the system-prompt/tool-schema
/// baseline ([`PROMPT_BASELINE_TOKENS`]). This is the number the resume
/// watermark, the DGI warm-session high-watermark, and the `observation_mask`
/// telemetry all consume — never a content-only chars/4 undercount.
pub(crate) fn history_tokens(messages: &[Message]) -> usize {
    let content: usize = messages
        .iter()
        .map(|m| message_content_tokens(&m.content))
        .sum();
    let tool_calls: usize = messages
        .iter()
        .map(|m| tool_calls_tokens(&m.tool_calls))
        .sum();
    content + tool_calls + PROMPT_BASELINE_TOKENS
}

/// Resume watermark for a persisted session: 95% of `max_context` — the
/// same fraction the in-flight ceiling uses (`in_flight_ceiling_tokens`),
/// so a warm session at any level below the in-flight ceiling resumes its
/// byte-identical KV prefix instead of being rolled over.
pub(crate) fn watermark_tokens(max_context: usize) -> usize {
    in_flight_ceiling_tokens(max_context)
}

/// The last non-empty assistant response in a persisted history (scanned
/// backwards, so the most recent substantive reply wins), reasoning tags
/// stripped. `None` when the history holds no such message.
pub(crate) fn last_non_empty_assistant(history: &[Message]) -> Option<String> {
    // Scan backwards, *skipping* whitespace-only assistant messages (including
    // ones that become empty once reasoning tags are stripped) until the most
    // recent substantive reply is found. Filtering the single `find` result
    // would stop at a recent-but-empty assistant and never reach the one
    // before it.
    history
        .iter()
        .rev()
        .filter(|m| m.role == "assistant")
        .map(|m| strip_think_tags(&m.content))
        .find(|t| !t.is_empty())
}

/// The file-mutating tools whose successful results count as ground-truth
/// mutations (the same set the post-mutation verification gate watches).
fn is_file_mutating_tool(name: &str) -> bool {
    matches!(name, "edit_file" | "write_file" | "ast_replace")
}

/// Extract the `"path"` argument from a tool call's JSON `arguments`.
fn tool_call_path(arguments: &str) -> Option<String> {
    let v = serde_json::from_str::<serde_json::Value>(arguments).ok()?;
    Some(v.get("path")?.as_str()?.to_string())
}

/// Deterministic ground-truth list of file paths the prior session *actually*
/// mutated: scans `history` for `edit_file` / `write_file` / `ast_replace`
/// tool calls whose corresponding `role: "tool"` result did **not** start with
/// `Error` / `error` (a failed edit changed nothing on disk and is excluded).
/// Paths are collected in first-seen order, de-duplicated, and capped at 20.
/// This anchors a rolled-over session in real tool state so it cannot
/// hallucinate which files were modified.
fn mutated_file_paths(history: &[Message]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut paths = Vec::new();
    for (i, m) in history.iter().enumerate() {
        if m.role != "assistant" || m.tool_calls.is_empty() {
            continue;
        }
        for tc in &m.tool_calls {
            if !is_file_mutating_tool(&tc.name) {
                continue;
            }
            // The matching `role: "tool"` result carries the same
            // `tool_call_id` and appears after the assistant message.
            let result = match history.get(i + 1..) {
                Some(tail) => tail.iter().find(|r| {
                    r.role == "tool" && r.tool_call_id.as_deref() == Some(tc.id.as_str())
                }),
                None => None,
            };
            // A failed result (leading `Error` / `error`) did not mutate the
            // file, so it is excluded from the receipt.
            if result
                .is_some_and(|r| r.content.starts_with("Error") || r.content.starts_with("error"))
            {
                continue;
            }
            let Some(path) = tool_call_path(&tc.arguments) else {
                continue;
            };
            if seen.insert(path.clone()) && paths.len() < 20 {
                paths.push(path);
            }
        }
    }
    paths
}

/// Compact `[Prior Session Summary]` block prepended to the new tail user
/// prompt when a persisted history rolls over over the resume ceiling, so
/// the rolled session keeps the prior run's conclusions.
///
/// The block carries, at the top, a grounded `Mutated files:` receipt (the
/// ground-truth list of source paths the prior session successfully modified,
/// from [`mutated_file_paths`]) above the last non-empty assistant synthesis.
/// `None` when the history holds no substantive assistant reply (the receipt
/// is only emitted alongside a real summary).
pub(crate) fn prior_session_summary_block(history: &[Message]) -> Option<String> {
    let text = last_non_empty_assistant(history)?;
    let mut block = String::from("[Prior Session Summary]\n");
    let mutated = mutated_file_paths(history);
    if !mutated.is_empty() {
        block.push_str("Mutated files: ");
        block.push_str(&mutated.join(", "));
        block.push('\n');
    }
    block.push_str(&text);
    block.push('\n');
    Some(block)
}

/// Tier-1 observation-masking watermark: 85% of `max_context`. Below it the
/// history is 100% append-only — the KV prefix stays fully cached; crossing
/// it is the first (non-destructive-prefix) signal that pressure is rising.
pub(crate) const MASK_WATERMARK_PCT: u64 = 85;
/// Tier-2 compaction watermark: 90% of `max_context`. Tier-1 masking gets
/// real runway (85% → 90%) to reclaim space before Tier-2 summarization
/// busts the checkpoint boundary.
pub(crate) const COMPACTION_WATERMARK_PCT: u64 = 90;
/// Tier-3 hard in-flight ceiling: 95% of `max_context`. The remaining 5%
/// headroom carries the final `finish(summary)` / synthesis completion
/// (`compute_turn_max_tokens` clamps the turn budget to the actual remaining
/// headroom; its 512-token floor applies only when the headroom can carry it,
/// so small windows near the ceiling never overshoot `max_context`).
pub(crate) const IN_FLIGHT_CEILING_PCT: u64 = 95;

pub(crate) fn mask_watermark_tokens(max_context: usize) -> usize {
    (max_context as u64 * MASK_WATERMARK_PCT / 100) as usize
}

/// Compute an explicit per-turn `max_tokens` ceiling when `max_context > 0`.
/// Caps completions to the remaining context headroom
/// (`max_context - current_tokens`), applying the `512` floor only when the
/// headroom can carry it: when `headroom < 512` (small windows sitting near
/// the 95% ceiling) the exact headroom is returned instead — with a safe `>= 1`
/// lower bound when fully saturated — so `current_tokens + returned` never
/// exceeds `max_context` whenever `current_tokens < max_context`. Also bounded
/// by `max_turn_reasoning_tokens + 8192` when a per-turn reasoning budget is set.
pub(crate) fn compute_turn_max_tokens(
    max_context: usize,
    current_tokens: usize,
    max_turn_reasoning_tokens: u32,
) -> Option<u32> {
    if max_context == 0 {
        return None;
    }
    const MIN_MAX_TOKENS_FLOOR: usize = 512;
    const OUTPUT_HEADROOM_TOKENS: usize = 8_192;
    let headroom = max_context.saturating_sub(current_tokens);
    if headroom < MIN_MAX_TOKENS_FLOOR {
        // The floor would push `current_tokens + turn_max` past `max_context`
        // on small windows at the ceiling: clamp to the actual headroom
        // (never exceeding it), keeping a safe `>= 1` lower bound.
        return Some(headroom.max(1).min(u32::MAX as usize) as u32);
    }
    let floor = MIN_MAX_TOKENS_FLOOR;
    let capped = if max_turn_reasoning_tokens > 0 {
        let turn_cap = (max_turn_reasoning_tokens as usize).saturating_add(OUTPUT_HEADROOM_TOKENS);
        headroom.min(turn_cap)
    } else {
        headroom
    };
    let effective = capped.max(floor).min(max_context);
    Some(effective.min(u32::MAX as usize) as u32)
}

pub(crate) fn compaction_watermark_tokens(max_context: usize) -> usize {
    (max_context as u64 * COMPACTION_WATERMARK_PCT / 100) as usize
}

pub(crate) fn in_flight_ceiling_tokens(max_context: usize) -> usize {
    (max_context as u64 * IN_FLIGHT_CEILING_PCT / 100) as usize
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MaskOutcome {
    pub(crate) masked_count: usize,
    pub(crate) freed_chars: usize,
    /// Number of assistant `tool_calls` whose oversized superseded arguments
    /// were replaced with a compact placeholder (Tier-1b masking).
    pub(crate) tool_args_masked: usize,
}

/// Minimum `tool_calls` argument length (chars) that Tier-1b masking replaces
/// with a compact placeholder for superseded `write_file` / `finish` calls.
pub(crate) const TOOL_ARGS_MASK_THRESHOLD_CHARS: usize = 1_500;

/// Replace an oversized superseded `tool_calls` argument payload with a
/// compact placeholder, keeping the arguments valid JSON (the `id`, `name`,
/// and `index` slots are untouched — only the `arguments` string is
/// condensed). Returns `Some(freed_chars)` when the call was masked.
fn mask_tool_call_arguments(tc: &mut ToolCall) -> Option<usize> {
    if tc.arguments.chars().count() <= TOOL_ARGS_MASK_THRESHOLD_CHARS
        || tc.arguments.starts_with('"')
    {
        return None;
    }
    // The placeholder is emitted as a JSON *string* so the condensed
    // `arguments` stay valid JSON (a resumed engine call replays them
    // verbatim; a bare bracketed phrase would not parse).
    let label = match tc.name.as_str() {
        "write_file" => format!(
            "[masked write_file content: {} chars]",
            tc.arguments.chars().count()
        ),
        "edit_file" | "ast_replace" => {
            format!(
                "[masked edit arguments: {} chars]",
                tc.arguments.chars().count()
            )
        }
        "finish" => format!(
            "[masked prior finish summary: {} chars]",
            tc.arguments.chars().count()
        ),
        other => format!(
            "[masked {other} arguments: {} chars]",
            tc.arguments.chars().count()
        ),
    };
    let placeholder = serde_json::Value::String(label).to_string();
    let freed = tc
        .arguments
        .chars()
        .count()
        .saturating_sub(placeholder.chars().count());
    tc.arguments = placeholder;
    Some(freed)
}

/// Tier 1 observation masking: replace verbose `role: "tool"` outputs older
/// than the most recent `keep_recent_turns` assistant turns with a compact
/// single-line anchor. Preserves `messages[0..2]` (`system` + initial `user`),
/// `role`, `tool_call_id`, short (`<= 256` bytes) outputs, already-masked
/// outputs, and error outputs (so `mutated_file_paths` stays accurate).
pub(crate) fn mask_old_observations(
    messages: &mut [Message],
    keep_recent_turns: usize,
) -> MaskOutcome {
    if messages.len() <= 2 || keep_recent_turns == 0 {
        return MaskOutcome::default();
    }
    let total_assistants = messages.iter().filter(|m| m.role == "assistant").count();
    if total_assistants <= keep_recent_turns {
        return MaskOutcome::default();
    }
    let mut seen = 0usize;
    let mut cutoff = None;
    for (idx, m) in messages.iter().enumerate().rev() {
        if m.role == "assistant" {
            seen += 1;
            if seen == keep_recent_turns {
                cutoff = Some(idx);
                break;
            }
        }
    }
    let Some(cutoff_idx) = cutoff else {
        return MaskOutcome::default();
    };
    if cutoff_idx <= 2 {
        return MaskOutcome::default();
    }

    let mut outcome = MaskOutcome::default();
    for m in &mut messages[2..cutoff_idx] {
        // Summarized-away turns no longer need their reasoning trace: drop
        // it so long-horizon context stays lean (the trace only carries
        // continuity value inside the recent keep window).
        m.reasoning_content = None;
        // Tier-1b: superseded assistant `tool_calls` outside the recent
        // keep-window can accumulate 200K unmasked tokens across long
        // sessions (a 100KB `write_file` body replayed verbatim every turn).
        // Replace oversized payloads with a compact placeholder that keeps
        // the arguments valid JSON and preserves `id`/`name`/`index`.
        if m.role == "assistant" && !m.tool_calls.is_empty() {
            for tc in &mut m.tool_calls {
                if let Some(freed) = mask_tool_call_arguments(tc) {
                    outcome.tool_args_masked += 1;
                    outcome.freed_chars += freed;
                }
            }
            continue;
        }
        if m.role != "tool" {
            continue;
        }
        if m.content.len() <= 256
            || m.content.starts_with("[Observation masked")
            || m.content.starts_with("Error")
            || m.content.starts_with("error")
        {
            continue;
        }
        let orig_chars = m.content.chars().count();
        let first_line_raw = m
            .content
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("tool output");
        let first_line = if first_line_raw.chars().count() > 120 {
            let prefix: String = first_line_raw.chars().take(119).collect();
            format!("{prefix}…")
        } else {
            first_line_raw.to_string()
        };
        let replacement = format!(
            "[Observation masked: {first_line} — {orig_chars} chars omitted; re-read if needed]"
        );
        let new_chars = replacement.chars().count();
        m.content = replacement;
        outcome.masked_count += 1;
        outcome.freed_chars += orig_chars.saturating_sub(new_chars);
    }
    outcome
}

/// The checkpoint user message shared by both Tier-2 compaction shapes: the
/// original `user` prompt (stripped of any prior `[In-Flight Checkpoint #...]`
/// block so repeated compactions do not stack), the ground-truth
/// `Mutated files:` receipt from `mutated_file_paths`, and the checkpoint
/// summary under a `[In-Flight Checkpoint #N]` header.
fn checkpoint_user_message(
    original_user: &str,
    mutated: &[String],
    checkpoint_summary: &str,
    compaction_index: u32,
) -> String {
    let mut compacted_user =
        format!("{original_user}\n\n[In-Flight Checkpoint #{compaction_index}]\n");
    if !mutated.is_empty() {
        compacted_user.push_str("Mutated files: ");
        compacted_user.push_str(&mutated.join(", "));
        compacted_user.push('\n');
    }
    compacted_user.push_str(checkpoint_summary.trim());
    compacted_user
}

/// Tier 2 in-flight checkpoint compaction: preserves `messages[0]` (`system`)
/// and the original `user` prompt from `messages[1]`, and resets `messages`
/// to `[system, compacted_user]`.
pub(crate) fn apply_in_flight_compaction(
    messages: &mut Vec<Message>,
    checkpoint_summary: &str,
    compaction_index: u32,
) {
    if messages.len() < 2 {
        return;
    }
    let raw_user = &messages[1].content;
    let original_user = match raw_user.find("\n\n[In-Flight Checkpoint #") {
        Some(pos) => &raw_user[..pos],
        None => raw_user.as_str(),
    };
    let mutated = mutated_file_paths(messages);
    let compacted_user = checkpoint_user_message(
        original_user,
        &mutated,
        checkpoint_summary,
        compaction_index,
    );

    let system_msg = messages[0].clone();
    *messages = vec![
        system_msg,
        Message {
            role: "user".into(),
            content: compacted_user,
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        },
    ];
}

/// Tier 2 tail-preserving checkpoint compaction: like
/// [`apply_in_flight_compaction`], preserves `messages[0]` (`system`) and the
/// original `user` prompt from `messages[1]`, then additionally keeps
/// `messages[anchor_idx..]` verbatim as live messages following the checkpoint
/// user message. The checkpoint user message carries only a compact tail
/// count note — the tail itself is the verbatim messages that immediately
/// follow, so rendering it a second time inside the envelope would duplicate
/// every token it costs.
pub(crate) fn apply_checkpoint_compaction(
    messages: &mut Vec<Message>,
    checkpoint_summary: &str,
    compaction_index: u32,
    anchor_idx: usize,
) {
    if messages.len() < 2 {
        return;
    }
    let raw_user = &messages[1].content;
    let original_user = match raw_user.find("\n\n[In-Flight Checkpoint #") {
        Some(pos) => &raw_user[..pos],
        None => raw_user.as_str(),
    };
    let mutated = mutated_file_paths(messages);
    let tail_count = messages.len().saturating_sub(anchor_idx);
    let compacted_user = checkpoint_user_message(
        original_user,
        &mutated,
        checkpoint_summary,
        compaction_index,
    );

    let system_msg = messages[0].clone();
    let tail: Vec<Message> = messages.get(anchor_idx..).unwrap_or(&[]).to_vec();
    let mut next = vec![
        system_msg,
        Message {
            role: "user".into(),
            content: format!(
                "{compacted_user}\n\n[Recent context: the {tail_count} most recent messages are retained verbatim below.]"
            ),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        },
    ];
    next.extend(tail);
    *messages = next;
}

/// Conservative token estimate for a single message: content, `reasoning_content`
/// (same chars/3 sizing as content), and the assistant `tool_calls` framing.
/// Reasoning counts because a reasoning-heavy tail must fit `tail_budget`
/// just like a verbose tool-output tail.
fn message_tokens(m: &Message) -> usize {
    let reasoning = m
        .reasoning_content
        .as_deref()
        .map(message_content_tokens)
        .unwrap_or(0);
    message_content_tokens(&m.content) + reasoning + tool_calls_tokens(&m.tool_calls)
}

/// Tail-preserving anchor for the inline (non-precomputed) compaction
/// fallback: the index of the latest assistant turn whose verbatim tail
/// `messages[anchor..]` fits `tail_budget` tokens, so the fallback reuses
/// the same retention shape as [`apply_checkpoint_compaction`]. Returns
/// `messages.len()` (no tail retained — the caller lands the plain
/// [`apply_in_flight_compaction`] reset) when the conversation is too short
/// to summarize (no assistant turn would remain in the summarized prefix),
/// when even the smallest viable tail exceeds the budget, or when the
/// conversation ends with an assistant carrying pending `tool_calls` (a
/// retained tail would end with those calls stranded — no tool results —
/// so the plain reset absorbs them into the summary instead).
///
/// Anchor candidates are assistant messages only, so a retained tail never
/// starts mid tool-result sequence.
pub(crate) fn tail_preserving_anchor(messages: &[Message], tail_budget: usize) -> usize {
    // A dangling trailing assistant makes tail preservation unsafe: the
    // tail would end with unanswered tool calls. Retain nothing.
    if let Some(last) = messages.last()
        && last.role == "assistant"
        && !last.tool_calls.is_empty()
    {
        return messages.len();
    }
    let mut acc = 0usize;
    let mut anchor = messages.len();
    for (idx, m) in messages.iter().enumerate().rev() {
        acc += message_tokens(m);
        if m.role != "assistant" {
            continue;
        }
        if acc > tail_budget {
            break;
        }
        // The summarized prefix must keep at least one assistant turn: with
        // no assistant before the anchor there is nothing meaningful to
        // summarize — the conversation is too short for tail preservation.
        if !messages[..idx].iter().any(|m| m.role == "assistant") {
            break;
        }
        anchor = idx;
    }
    anchor
}

/// Conservative token estimate for newly appended messages not yet measured by
/// an engine `usage.prompt_tokens` report (code/JSON tokenizes closer to ~2.8
/// chars/token than 4 chars/token, and includes tool-call arguments and
/// `reasoning_content` — a reasoning-heavy tail must fit `tail_budget`).
pub(crate) fn uncounted_tail_tokens(messages: &[Message]) -> usize {
    messages.iter().map(message_tokens).sum()
}

/// Effective in-flight context footprint in tokens.
///
/// Prefers the last engine-reported `prompt_tokens` (exact upstream tokenizer
/// count for `messages[..accounted_msgs]` + tool schemas + chat template) plus
/// a conservative token count for any messages appended since that call, falling
/// back to `history_tokens` only before the first engine usage report.
pub(crate) fn in_flight_context_tokens(
    messages: &[Message],
    accounted_msgs: usize,
    last_prompt_tokens: Option<usize>,
) -> usize {
    match last_prompt_tokens {
        Some(pt) => {
            let tail = messages.get(accounted_msgs..).unwrap_or(&[]);
            pt.saturating_add(uncounted_tail_tokens(tail))
        }
        None => history_tokens(messages),
    }
}

/// Resume decision for a persisted history: the approximate token cost of
/// `history` plus the new user prompt must stay within `watermark_tokens`
/// (95% of `max_context`, aligned with the in-flight ceiling). `0`
/// `max_context` disables the check (always resume).
pub(crate) fn should_resume(
    history: &[Message],
    new_user_prompt: &str,
    max_context: usize,
) -> bool {
    if max_context == 0 {
        return true;
    }
    let wm = watermark_tokens(max_context);
    let est = history_tokens(history) + approx_tokens(new_user_prompt);
    est <= wm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::messages::msg;

    fn tmp_state() -> (StateDir, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new("castor_test_ctx");
        (StateDir::new(guard.path().to_path_buf()), guard)
    }

    fn tc(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall {
            index: 0,
            id: id.into(),
            name: name.into(),
            arguments: args.into(),
        }
    }

    #[test]
    fn save_and_load_round_trips_sanitized_non_system_history() {
        let (state, _guard) = tmp_state();
        let messages = vec![
            msg("system", "SYS"),
            msg("user", "do the thing"),
            Message {
                role: "assistant".into(),
                content: "<think> reasoning 42 </think> the answer is 42".into(),
                tool_calls: vec![tc("c1", "bash", r#"{"cmd":"ls"}"#)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "file1".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
        ];
        write_persisted(&state, "roundtrip", &prepare_persisted(&messages));

        let path = state.sessions().join("roundtrip").join("messages.json");
        assert!(path.exists(), "messages.json must be written: {path:?}");

        let loaded = load_messages(&state, "roundtrip").expect("history must load");
        assert_eq!(loaded.len(), 3, "system must be dropped; got {loaded:?}");
        assert!(!loaded.iter().any(|m| m.role == "system"));

        let assistant = loaded.iter().find(|m| m.role == "assistant").unwrap();
        assert!(!assistant.content.contains("<think>"));
        assert!(assistant.content.contains("42"));
        assert_eq!(assistant.tool_calls.len(), 1);
        assert_eq!(assistant.tool_calls[0].name, "bash");
        assert_eq!(assistant.tool_calls[0].id, "c1");

        let tool = loaded.iter().find(|m| m.role == "tool").unwrap();
        assert_eq!(tool.tool_call_id.as_deref(), Some("c1"));
        assert_eq!(tool.content, "file1");

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[test]
    fn reasoning_content_round_trips_and_omits_when_absent() {
        let (state, _guard) = tmp_state();
        let messages = vec![
            msg("user", "weigh it up"),
            Message {
                role: "assistant".into(),
                content: "the answer is 42".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: Some("weighing the options".into()),
            },
            Message {
                role: "assistant".into(),
                content: "done".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        write_persisted(&state, "rc_roundtrip", &prepare_persisted(&messages));

        // The trace persists for assistant turns that carry one; a turn
        // without a trace writes no `reasoning_content` key at all.
        let raw: Vec<serde_json::Value> = serde_json::from_str(
            &std::fs::read_to_string(state.sessions().join("rc_roundtrip").join("messages.json"))
                .unwrap(),
        )
        .unwrap();
        assert!(raw[0].get("reasoning_content").is_none());
        assert_eq!(raw[1]["reasoning_content"], "weighing the options");
        assert!(raw[2].get("reasoning_content").is_none());

        let loaded = load_messages(&state, "rc_roundtrip").expect("history must load");
        assert_eq!(loaded[0].reasoning_content, None);
        assert_eq!(
            loaded[1].reasoning_content.as_deref(),
            Some("weighing the options")
        );
        assert_eq!(loaded[2].reasoning_content, None);

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[test]
    fn mask_old_observations_clears_reasoning_content_of_older_assistant_turns() {
        // system, user, assistant(reasoning, no tool_calls), tool, user,
        // assistant(reasoning, tool_calls), tool, user, assistant(reasoning),
        // tool — with `keep_recent_turns = 1` only the newest assistant turn
        // is verbatim; every older assistant turn loses its trace.
        let mut messages = vec![
            msg("system", "SYS"),
            msg("user", "u1"),
            Message {
                role: "assistant".into(),
                content: "a1".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: Some("old thought".into()),
            },
            Message {
                role: "tool".into(),
                content: "x".repeat(300),
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            msg("user", "u2"),
            Message {
                role: "assistant".into(),
                content: "a2".into(),
                tool_calls: vec![tc("c2", "bash", "{}")],
                tool_call_id: None,
                reasoning_content: Some("middle thought".into()),
            },
            Message {
                role: "tool".into(),
                content: "ok".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c2".into()),
                reasoning_content: None,
            },
            msg("user", "u3"),
            Message {
                role: "assistant".into(),
                content: "a3".into(),
                tool_calls: vec![tc("c3", "bash", "{}")],
                tool_call_id: None,
                reasoning_content: Some("recent thought".into()),
            },
            Message {
                role: "tool".into(),
                content: "fine".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c3".into()),
                reasoning_content: None,
            },
        ];
        mask_old_observations(&mut messages, 1);
        // Older assistant turns (outside the keep window) lost their traces.
        assert_eq!(messages[2].reasoning_content, None);
        assert_eq!(messages[5].reasoning_content, None);
        // The recent assistant turn (inside the keep window) keeps its trace.
        assert_eq!(
            messages[8].reasoning_content.as_deref(),
            Some("recent thought")
        );
    }

    #[test]
    fn load_messages_absent_file_is_none() {
        let (state, _guard) = tmp_state();
        let loaded = load_messages(&state, "never_saved");
        assert!(loaded.is_none());
        let _ = std::fs::remove_dir_all(state.root());
    }

    #[test]
    fn persisted_history_with_poisoned_arguments_resumes_clean() {
        // Simulate an already-poisoned persisted history: raw non-object
        // `arguments` on disk. The outbound wire shape (via `ToolCall::
        // to_json`) must normalize them so a resumed session never 400s.
        let (state, _guard) = tmp_state();
        let poisoned = vec![Message {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: vec![
                tc("c1", "bash", r#"{"command": "ls"#),
                tc("c2", "bash", "null"),
            ],
            tool_call_id: None,
            reasoning_content: None,
        }];
        write_persisted(&state, "poisoned", &prepare_persisted(&poisoned));
        let loaded = load_messages(&state, "poisoned").expect("history loads");
        assert_eq!(loaded.len(), 1);
        for m in &loaded {
            for tc in &m.tool_calls {
                let json = tc.to_json();
                let args = json["function"]["arguments"].as_str().unwrap();
                let parsed: serde_json::Value = serde_json::from_str(args).unwrap();
                assert!(
                    parsed.is_object(),
                    "resumed wire arguments must be a JSON object, got {args}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(state.root());
    }

    #[test]
    fn watermark_within_budget_resumes() {
        let history = vec![msg("user", "a".repeat(400))];
        assert!(
            should_resume(&history, &"b".repeat(100), 1000),
            "history within the 95% ceiling-aligned watermark must resume"
        );
    }

    #[test]
    fn watermark_over_budget_rolls_over() {
        let history = vec![msg("user", "a".repeat(400))];
        assert!(
            !should_resume(&history, &"b".repeat(100), 100),
            "history over the 95% ceiling-aligned watermark must roll over"
        );
    }

    #[test]
    fn watermark_aligns_with_in_flight_ceiling() {
        // The resume watermark equals the 95% in-flight ceiling at every
        // `max_context` value so any warm session below the ceiling resumes.
        for max_context in [0, 1, 79, 100, 150_000] {
            assert_eq!(
                watermark_tokens(max_context),
                in_flight_ceiling_tokens(max_context),
                "watermark must align with the in-flight ceiling at {max_context}"
            );
        }
    }

    /// `history_tokens` counts assistant `tool_calls` (names + arguments +
    /// framing) and the system-prompt/tool-schema baseline — not just content
    /// chars/4 — so a history heavy on `write_file` arguments is measured the
    /// way the engine counts it.
    #[test]
    fn history_tokens_counts_tool_calls_and_baseline() {
        let content_only: Vec<Message> = vec![
            msg("user", "a".repeat(300)),
            msg("assistant", "b".repeat(300)),
        ];
        let base_content = history_tokens(&content_only);

        let with_tool_calls = vec![
            msg("user", "a".repeat(300)),
            Message {
                role: "assistant".into(),
                content: "b".repeat(300),
                tool_calls: vec![tc("c1", "write_file", &"x".repeat(900))],
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        let measured = history_tokens(&with_tool_calls);
        assert!(
            measured > base_content,
            "tool_calls arguments must add tokens: {measured} vs {base_content}"
        );

        // Baseline is included even for an empty history (the system prompt
        // and tool schemas are always on the wire).
        assert_eq!(history_tokens(&[]), PROMPT_BASELINE_TOKENS);

        // The count is materially larger than a content-only chars/4
        // undercount for the same history (the 6.7x regression guard).
        let old_style_chars4: usize = with_tool_calls
            .iter()
            .map(|m| m.content.chars().count() / 4)
            .sum();
        assert!(
            measured >= old_style_chars4 * 2,
            "corrected count must at least double the old undercount: {measured} vs {old_style_chars4}"
        );
    }

    /// Tier-1b masking: a superseded assistant `tool_calls` argument over
    /// [`TOOL_ARGS_MASK_THRESHOLD_CHARS`] chars (outside the recent
    /// keep-window) is replaced with a compact placeholder that keeps the
    /// arguments valid JSON and preserves `id` / `name` / `index`; small and
    /// keep-window calls stay untouched, and masking is idempotent.
    #[test]
    fn tier1_mask_oversized_superseded_tool_call_arguments() {
        let big = "y".repeat(2_000);
        let small = "z".repeat(100);
        let mut messages = vec![
            msg("system", "sys"),
            msg("user", "task"),
            // Superseded assistant turn with an oversized write_file body.
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("old_1", "write_file", &big)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "ok".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("old_1".into()),
                reasoning_content: None,
            },
            // Superseded assistant turn with a large finish summary.
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("old_2", "finish", &big)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Task completed.".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("old_2".into()),
                reasoning_content: None,
            },
            // Recent assistant turns (the 2-turn keep-window): one with a
            // small argument and one with an oversized argument that must
            // both stay intact — masking never touches the keep-window.
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("new_1", "read_file", &small)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "file".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("new_1".into()),
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("new_2", "write_file", &big)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "ok".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("new_2".into()),
                reasoning_content: None,
            },
        ];

        let outcome = mask_old_observations(&mut messages, 2);
        assert_eq!(
            outcome.tool_args_masked, 2,
            "exactly the two superseded oversized calls are masked"
        );

        let old_1 = &messages[2].tool_calls[0];
        assert_eq!(old_1.id, "old_1", "id must be preserved");
        assert_eq!(old_1.name, "write_file", "name must be preserved");
        // The placeholder is a valid JSON string carrying the compact anchor.
        let v1: serde_json::Value = serde_json::from_str(&old_1.arguments).unwrap_or_else(|e| {
            panic!("arguments must stay valid JSON: {} ({e})", old_1.arguments)
        });
        let s1 = v1.as_str().expect("placeholder is a JSON string");
        assert!(
            s1.starts_with("[masked write_file content:"),
            "write_file args get the compact placeholder: {s1}"
        );
        assert!(
            s1.contains("2000 chars"),
            "placeholder names the size: {s1}"
        );

        let old_2 = &messages[4].tool_calls[0];
        let v2: serde_json::Value = serde_json::from_str(&old_2.arguments).unwrap_or_else(|e| {
            panic!(
                "finish arguments must stay valid JSON: {} ({e})",
                old_2.arguments
            )
        });
        let s2 = v2.as_str().expect("placeholder is a JSON string");
        assert!(
            s2.starts_with("[masked prior finish summary:"),
            "finish args get the summary placeholder: {s2}"
        );

        // The recent keep-window assistant turns are untouched — including
        // the oversized `new_2` argument (masking never crosses the window).
        let new_1 = &messages[6].tool_calls[0];
        assert_eq!(new_1.arguments, small, "keep-window calls stay intact");
        let new_2 = &messages[8].tool_calls[0];
        assert_eq!(
            new_2.arguments, big,
            "keep-window oversized calls stay intact"
        );

        // Idempotence: a second pass masks nothing new.
        let again = mask_old_observations(&mut messages, 2);
        assert_eq!(again.tool_args_masked, 0, "masking is idempotent");
    }

    #[test]
    fn prior_session_summary_block_extracts_last_non_empty_assistant() {
        let history = vec![
            msg("user", "do it"),
            Message {
                role: "assistant".into(),
                content: "first attempt".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            msg("user", "again"),
            Message {
                role: "assistant".into(),
                content: "second answer".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            msg("tool", "x"),
        ];
        let block = prior_session_summary_block(&history).expect("summary block");
        assert_eq!(block, "[Prior Session Summary]\nsecond answer\n");
        assert_eq!(
            last_non_empty_assistant(&history).as_deref(),
            Some("second answer")
        );
    }

    #[test]
    fn prior_session_summary_block_strips_reasoning_tags_and_skips_empty() {
        let open = concat!("<th", "ink>");
        let close = concat!("</th", "ink>");
        let history = vec![
            msg("user", "u"),
            Message {
                role: "assistant".into(),
                content: format!("{open} deliberation {close} the conclusion"),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            msg("user", "v"),
            Message {
                role: "assistant".into(),
                content: "   ".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        let block = prior_session_summary_block(&history).expect("summary block");
        assert_eq!(block, "[Prior Session Summary]\nthe conclusion\n");
        // An all-empty / no-assistant history yields no block.
        assert!(prior_session_summary_block(&[msg("user", "u")]).is_none());
        let only_empty = vec![
            msg("user", "u"),
            Message {
                role: "assistant".into(),
                content: "  ".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        assert!(prior_session_summary_block(&only_empty).is_none());
    }

    #[test]
    fn watermark_disabled_when_max_context_zero() {
        let history = vec![msg("user", "a".repeat(1_000_000))];
        assert!(
            should_resume(&history, "prompt", 0),
            "zero max_context disables the watermark — always resume"
        );
    }

    #[test]
    fn in_flight_context_tokens_prefers_engine_prompt_tokens_plus_tail() {
        let messages = vec![
            msg("system", "sys"),
            msg("user", "u"),
            msg("assistant", "a"),
            msg("tool", "x".repeat(30)),
        ];
        assert_eq!(in_flight_ceiling_tokens(150_000), 142_500);
        // Without engine usage, falls back to history_tokens.
        assert_eq!(
            in_flight_context_tokens(&messages, 0, None),
            history_tokens(&messages)
        );
        // With engine prompt_tokens=1000 covering the first 3 messages, adds only the 30-char tail (10 tokens).
        assert_eq!(in_flight_context_tokens(&messages, 3, Some(1000)), 1010);
    }

    // (E) Grounded rollover receipt: a successful `edit_file` path is included
    // in the `Mutated files:` receipt; a failed `edit_file` result (leading
    // `Error`) changed nothing on disk and is excluded. The receipt is anchored
    // above the last assistant synthesis, never after it.
    #[test]
    fn prior_session_summary_block_grounded_mutated_files_receipt() {
        let history = vec![
            msg("user", "please fix both files"),
            // Assistant turn issuing two edit_file calls.
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![
                    tc("e1", "edit_file", r#"{"path":"src/a.rs","content":"x"}"#),
                    tc("e2", "edit_file", r#"{"path":"src/b.rs","content":"y"}"#),
                ],
                tool_call_id: None,
                reasoning_content: None,
            },
            // The matching tool results: `e1` succeeded, `e2` failed.
            Message {
                role: "tool".into(),
                content: "Applied edit to src/a.rs".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("e1".into()),
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Error: Target content not found".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("e2".into()),
                reasoning_content: None,
            },
            // Final assistant synthesis (becomes the last non-empty assistant).
            Message {
                role: "assistant".into(),
                content: "Applied the a.rs fix; b.rs edit failed and was left as-is.".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        ];

        let block = prior_session_summary_block(&history).expect("summary block");
        // The grounded receipt appears, carries only the *successful* path,
        // and sits at the top of the block (before the synthesis).
        assert!(
            block.starts_with("[Prior Session Summary]\nMutated files: src/a.rs\n"),
            "receipt must lead the block with only the successful path, got: {block}"
        );
        assert!(
            block.contains("Applied the a.rs fix"),
            "the last assistant synthesis must follow the receipt: {block}"
        );
        // The failed path must never appear in the receipt.
        assert!(
            !block.contains("src/b.rs"),
            "a failed edit must not be reported as mutated: {block}"
        );

        // A history with *only* failed edits yields a summary with no receipt
        // line at all (the synthesis is still carried).
        let failed_only = vec![
            msg("user", "try again"),
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc(
                    "f1",
                    "write_file",
                    r#"{"path":"src/c.rs","content":"z"}"#,
                )],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Error: Access denied".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("f1".into()),
                reasoning_content: None,
            },
            msg("assistant", "Could not write c.rs."),
        ];
        let block2 = prior_session_summary_block(&failed_only).expect("summary block");
        assert!(
            block2 == "[Prior Session Summary]\nCould not write c.rs.\n",
            "failed-only edits produce no receipt line, got: {block2}"
        );

        // No mutations at all: the block is unchanged (just the synthesis).
        let no_mut = vec![msg("user", "u"), msg("assistant", "final answer")];
        let block3 = prior_session_summary_block(&no_mut).expect("summary block");
        assert_eq!(block3, "[Prior Session Summary]\nfinal answer\n");
    }

    #[test]
    fn watermark_helpers_match_85_90_95_percent() {
        // The Tier-1 mask watermark sits at 85%: a lower trigger fires
        // mid-context on large windows and needlessly nukes the KV prefix.
        assert_eq!(mask_watermark_tokens(1_000), 850);
        assert_eq!(compaction_watermark_tokens(1_000), 900);
        assert_eq!(in_flight_ceiling_tokens(1_000), 950);
        assert_eq!(mask_watermark_tokens(0), 0);
        assert_eq!(compaction_watermark_tokens(0), 0);
        // 262K context: 85% = 222,822 — all 9 observed 155K mask events would
        // NOT fire, while the 95% ceiling (249,036) still guards overflow.
        assert_eq!(mask_watermark_tokens(262_144), 222_822);
        // Tier ordering and separation hold at every window size, including
        // the 500K flagship window and the smaller 64K/128K windows: mask
        // (85%) < compaction (90%) < ceiling (95%), leaving real runway for
        // Tier-1 masking before Tier-2 summarization and safe completion
        // headroom under the ceiling.
        for max_context in [500_000, 262_144, 131_072, 65_536, 1_000] {
            let mask = mask_watermark_tokens(max_context);
            let compact = compaction_watermark_tokens(max_context);
            let ceiling = in_flight_ceiling_tokens(max_context);
            assert!(
                mask < compact && compact < ceiling,
                "{max_context}: {mask}/{compact}/{ceiling}"
            );
            assert!(
                ceiling < max_context,
                "ceiling must leave completion headroom: {max_context}"
            );
        }
        // 500K window: 85% / 90% / 95% exactly.
        assert_eq!(mask_watermark_tokens(500_000), 425_000);
        assert_eq!(compaction_watermark_tokens(500_000), 450_000);
        assert_eq!(in_flight_ceiling_tokens(500_000), 475_000);
        // 64K window: the 95% ceiling still leaves 3,200+ tokens of
        // completion headroom (and compute_turn_max_tokens floors at 512).
        assert_eq!(mask_watermark_tokens(65_536), 55_705);
        assert_eq!(compaction_watermark_tokens(65_536), 58_982);
        assert_eq!(in_flight_ceiling_tokens(65_536), 62_259);
        assert!(65_536 - in_flight_ceiling_tokens(65_536) >= 512);
    }

    #[test]
    fn tail_preserving_anchor_bounds_by_budget_and_assistant_boundaries() {
        let tc = |id: &str| ToolCall {
            index: 0,
            id: id.into(),
            name: "bash".into(),
            arguments: "{\"cmd\":\"t\"}".into(),
        };
        let assistant = |id: &str, content: &str| Message {
            role: "assistant".into(),
            content: content.into(),
            tool_calls: vec![tc(id)],
            tool_call_id: None,
            reasoning_content: None,
        };
        let tool = |id: &str, content: &str| Message {
            role: "tool".into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(id.into()),
            reasoning_content: None,
        };
        // [system, user, (assistant, tool) x 4] — every turn ~16 tokens.
        let mut messages = vec![msg("system", "SYS"), msg("user", "task")];
        for i in 0..4 {
            messages.push(assistant(&format!("a{i}"), "turn"));
            messages.push(tool(&format!("t{i}"), "ok"));
        }
        let whole_tail = uncounted_tail_tokens(&messages[2..]);

        // A budget covering the whole tail anchors at the FIRST assistant
        // whose prefix keeps one assistant turn behind it (messages[4]).
        let anchor = tail_preserving_anchor(&messages, whole_tail);
        assert_eq!(anchor, 4);
        assert!(uncounted_tail_tokens(&messages[anchor..]) <= whole_tail);

        // A budget too small for even the last turn retains no tail.
        assert_eq!(tail_preserving_anchor(&messages, 1), messages.len());

        // A conversation too short to summarize (no assistant before the
        // only candidate anchor) retains no tail.
        let short = vec![
            msg("system", "SYS"),
            msg("user", "task"),
            assistant("a0", "turn"),
            tool("t0", "ok"),
        ];
        assert_eq!(
            tail_preserving_anchor(&short, whole_tail + 1_000),
            short.len()
        );

        // A trailing assistant with pending tool_calls makes tail
        // preservation unsafe (the tail would end with those calls
        // stranded): nothing is retained and the plain reset absorbs them.
        let dangling = vec![
            msg("system", "SYS"),
            msg("user", "task"),
            assistant("a0", "turn"),
            tool("t0", "ok"),
            assistant("a1", "turn"),
            tool("t1", "ok"),
            assistant("a2", "turn"),
        ];
        assert_eq!(
            tail_preserving_anchor(&dangling, 10_000),
            dangling.len(),
            "a dangling trailing assistant retains no tail"
        );

        // With no earlier complete assistant boundary, the conversation is
        // too short for tail preservation: nothing is retained and the caller
        // lands the plain reset.
        let solo = vec![
            msg("system", "SYS"),
            msg("user", "task"),
            assistant("a0", "turn"),
            tool("t0", "ok"),
        ];
        assert_eq!(
            tail_preserving_anchor(&solo, 10_000),
            solo.len(),
            "no summarizable prefix retains nothing"
        );

        // A reasoning-heavy tail is counted: `reasoning_content` participates
        // in both the tail accounting and the anchor budget check.
        let heavy = Message {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: Some("y".repeat(3_000)),
        };
        assert_eq!(uncounted_tail_tokens(std::slice::from_ref(&heavy)), 1_000);
        let anchored = vec![
            msg("system", "SYS"),
            msg("user", "task"),
            assistant("a0", "turn"),
            tool("t0", "ok"),
            heavy,
        ];
        let reasoning_tokens = uncounted_tail_tokens(&anchored[4..]);
        assert_eq!(
            tail_preserving_anchor(&anchored, reasoning_tokens - 1),
            anchored.len(),
            "a budget below the reasoning-inclusive tail size retains nothing"
        );
        assert_eq!(
            tail_preserving_anchor(&anchored, reasoning_tokens + 1_000),
            4,
            "a budget covering the reasoning-heavy tail retains it verbatim"
        );
    }

    #[test]
    fn inline_fallback_compaction_preserves_verbatim_tail_and_receipt() {
        // The inline (non-precomputed) compaction fallback reuses the
        // tail-preserving anchor: the ground-truth `Mutated files:` receipt
        // lands in the checkpoint envelope while the most recent assistant/
        // tool turns survive verbatim below it.
        let mut messages = vec![
            msg("system", "SYS"),
            msg("user", "fix the bug"),
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("e1", "edit_file", r#"{"path":"src/a.rs"}"#)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Edited src/a.rs".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("e1".into()),
                reasoning_content: None,
            },
            msg("assistant", "mid-work synthesis"),
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("w1", "write_file", r#"{"path":"src/c.rs"}"#)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Wrote src/c.rs".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("w1".into()),
                reasoning_content: None,
            },
        ];
        let anchor = tail_preserving_anchor(&messages, 10_000);
        assert!(anchor < messages.len(), "the tail must be retained");
        let expected_tail_len = messages.len() - anchor;
        apply_checkpoint_compaction(&mut messages, "root cause found", 1, anchor);
        // The envelope keeps the original prompt, the grounded receipt, and
        // the compact tail note.
        assert!(
            messages[1]
                .content
                .starts_with("fix the bug\n\n[In-Flight Checkpoint #1]")
        );
        assert!(
            messages[1]
                .content
                .contains("Mutated files: src/a.rs, src/c.rs")
        );
        assert!(messages[1].content.contains("root cause found"));
        assert!(messages[1].content.contains("retained verbatim below"));
        // The verbatim tail follows the envelope intact.
        let tail = &messages[2..];
        assert!(
            tail.iter()
                .any(|m| m.role == "assistant" && m.content == "mid-work synthesis")
        );
        assert_eq!(tail.len(), expected_tail_len);
    }

    #[test]
    fn compute_turn_max_tokens_bounds_by_headroom_floor_and_reasoning_budget() {
        assert_eq!(compute_turn_max_tokens(0, 0, 16_384), None);
        assert_eq!(
            compute_turn_max_tokens(150_000, 10_000, 16_384),
            Some(24_576)
        );
        assert_eq!(
            compute_turn_max_tokens(150_000, 135_000, 16_384),
            Some(15_000)
        );
        assert_eq!(compute_turn_max_tokens(150_000, 149_900, 16_384), Some(100));
        assert_eq!(compute_turn_max_tokens(150_000, 50_000, 0), Some(100_000));
        assert_eq!(compute_turn_max_tokens(256, 250, 0), Some(6));
        // Fully saturated window: the safe >= 1 lower bound (no context left).
        assert_eq!(compute_turn_max_tokens(150_000, 150_000, 0), Some(1));
    }

    #[test]
    fn compute_turn_max_tokens_never_overshoots_context_on_small_windows() {
        // 8K and 10K windows: at the 95% in-flight ceiling the 512-token floor
        // must not push `current_tokens + turn_max_tokens` past `max_context`
        // — the budget clamps to the actual headroom instead.
        for max_context in [8_192usize, 10_240] {
            let ceiling = in_flight_ceiling_tokens(max_context);
            for current_tokens in (ceiling.saturating_sub(600)..=max_context).step_by(7) {
                let turn_max =
                    compute_turn_max_tokens(max_context, current_tokens, 0).expect("budget");
                assert!(
                    current_tokens.saturating_add(turn_max as usize) <= max_context,
                    "max_context={max_context} current={current_tokens} turn_max={turn_max} overshoots"
                );
            }
            // Exactly at the ceiling: 8K leaves 410 tokens (< 512 floor), 10K
            // leaves exactly 512 — both stay inside the window.
            let ceiling_max = compute_turn_max_tokens(max_context, ceiling, 0).expect("budget");
            assert_eq!(ceiling.saturating_add(ceiling_max as usize), max_context);
            // Saturated window keeps the safe >= 1 lower bound.
            assert_eq!(
                compute_turn_max_tokens(max_context, max_context, 0),
                Some(1)
            );
        }
    }

    #[test]
    fn mask_old_observations_preserves_prefix_recent_turns_errors_and_ids() {
        let long_ok = format!("src/lib.rs (total: 400 lines)\n{}", "x".repeat(400));
        let long_err = format!("Error: file not found\n{}", "y".repeat(400));
        let short_ok = "short output".to_string();
        let long_first_line = format!("{}\nrest", "z".repeat(160));

        // Only 4 assistant turns -> nothing masked.
        let mut four_turns = vec![
            msg("system", "SYS"),
            msg("user", "task"),
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("c1", "read_file", "{}")],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: long_ok.clone(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            msg("assistant", "t2"),
            msg("assistant", "t3"),
            msg("assistant", "t4"),
        ];
        assert_eq!(mask_old_observations(&mut four_turns, 4).masked_count, 0);
        assert_eq!(four_turns[3].content, long_ok);

        // 7 assistant turns -> turns 1..=3 are strictly before the last 4 turns.
        let mut messages = vec![
            msg("system", "SYS"),
            msg("user", "original user prompt"),
            // Turn 1: verbose read (>256 bytes) -> masked
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("c1", "read_file", "{}")],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: long_ok.clone(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            // Turn 2: error (>256 bytes) + short (<=256 bytes) -> both preserved
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("c2", "edit_file", "{}"), tc("c3", "bash", "{}")],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: long_err.clone(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c2".into()),
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: short_ok.clone(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c3".into()),
                reasoning_content: None,
            },
            // Turn 3: long first line (>120 chars) + >256 bytes -> masked with truncated anchor
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("c4", "bash", "{}")],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: format!("{long_first_line}\n{}", "w".repeat(200)),
                tool_calls: Vec::new(),
                tool_call_id: Some("c4".into()),
                reasoning_content: None,
            },
            // Last 4 assistant turns (turns 4..=7) -> all preserved verbatim
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("c5", "read_file", "{}")],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: long_ok.clone(),
                tool_calls: Vec::new(),
                tool_call_id: Some("c5".into()),
                reasoning_content: None,
            },
            msg("assistant", "t5"),
            msg("assistant", "t6"),
            msg("assistant", "t7"),
        ];

        let outcome = mask_old_observations(&mut messages, 4);
        assert_eq!(outcome.masked_count, 2);
        assert!(outcome.freed_chars > 0);
        assert_eq!(messages[0].content, "SYS");
        assert_eq!(messages[1].content, "original user prompt");
        assert!(
            messages[3]
                .content
                .starts_with("[Observation masked: src/lib.rs (total: 400 lines) — ")
        );
        assert_eq!(messages[3].role, "tool");
        assert_eq!(messages[3].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(messages[5].content, long_err);
        assert_eq!(messages[6].content, short_ok);
        assert!(messages[8].content.starts_with("[Observation masked: "));
        assert!(messages[8].content.contains('…'));
        assert_eq!(messages[8].tool_call_id.as_deref(), Some("c4"));
        assert_eq!(messages[10].content, long_ok);

        // Idempotent when invoked again immediately.
        let second = mask_old_observations(&mut messages, 4);
        assert_eq!(second, MaskOutcome::default());
    }

    #[test]
    fn apply_in_flight_compaction_preserves_prompt_receipt_and_does_not_stack() {
        let mut messages = vec![
            msg("system", "SYS"),
            msg("user", "fix the bug"),
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![
                    tc("e1", "edit_file", r#"{"path":"src/a.rs"}"#),
                    tc("e2", "edit_file", r#"{"path":"src/b.rs"}"#),
                ],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Edited src/a.rs".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("e1".into()),
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Error: target not found".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("e2".into()),
                reasoning_content: None,
            },
        ];

        apply_in_flight_compaction(&mut messages, "Found root cause in src/a.rs:10.", 1);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "SYS");
        assert_eq!(
            messages[1].content,
            "fix the bug\n\n[In-Flight Checkpoint #1]\nMutated files: src/a.rs\nFound root cause in src/a.rs:10."
        );

        // Second compaction strips `[In-Flight Checkpoint #1]` instead of stacking.
        messages.push(Message {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: vec![tc("w1", "write_file", r#"{"path":"src/c.rs"}"#)],
            tool_call_id: None,
            reasoning_content: None,
        });
        messages.push(Message {
            role: "tool".into(),
            content: "Wrote src/c.rs".into(),
            tool_calls: Vec::new(),
            tool_call_id: Some("w1".into()),
            reasoning_content: None,
        });
        apply_in_flight_compaction(&mut messages, "Added test in src/c.rs:1.", 2);
        assert_eq!(messages.len(), 2);
        assert!(!messages[1].content.contains("[In-Flight Checkpoint #1]"));
        assert_eq!(
            messages[1].content,
            "fix the bug\n\n[In-Flight Checkpoint #2]\nMutated files: src/c.rs\nAdded test in src/c.rs:1."
        );
    }
}
