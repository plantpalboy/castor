//! Autonomous multi-turn session loop and terminal outcome resolution.

use futures_util::future::join_all;
use std::collections::{BTreeMap, HashMap, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::engine::{ChatOptions, Message, ToolCall, ToolSchema};
use crate::runner::context::{
    CONTEXT_CEILING_DIRECTIVE, IN_FLIGHT_COMPACTION_PROMPT, MAX_IN_FLIGHT_COMPACTIONS,
    PRECOMPUTE_COMPACTION_PROMPT, apply_checkpoint_compaction, apply_in_flight_compaction,
    compaction_watermark_tokens, compute_turn_max_tokens, in_flight_ceiling_tokens,
    in_flight_context_tokens, last_non_empty_assistant, load_messages, mask_old_observations,
    mask_watermark_tokens, prepare_persisted, prior_session_summary_block, should_resume,
    tail_preserving_anchor, uncounted_tail_tokens, watermark_tokens, write_persisted,
};
use crate::runner::events::EventLogger;
use crate::runner::loop_detector::{LOOP_THRESHOLD, LOOP_WINDOW, TOOL_ERROR_STREAK, extract_path};
use crate::runner::loop_detector::{LoopDetector, LoopState};
use crate::runner::messages::{
    completion_text, invalid_tool_arguments_message, metrics_json, msg, normalize_reasoning_trace,
    resolve_final_report, sanitize_tool_delimiters, strip_reasoning_tags,
};
use crate::runner::salvage::{
    extract_finish_summary, is_reasoning_ceiling, run_degenerate_final_salvage,
    run_reasoning_ceiling_salvage,
};
use crate::runner::skeleton::spill_tool_output;
use crate::runner::watchdog::chat_with_watchdog_bounded;
use crate::runner::{
    ChatEngine, RunnerError, SessionOptions, SessionResult, ToolExecutor, ToolOutcome,
};
use crate::tools::FINISH_TOOL_NAME;

/// Maximum consecutive plain-text (no-tool-call) turns the runner will nudge
/// before landing the session, when the session opted into the explicit
/// `finish` control-flow tool. Bounded so a model that neither calls tools nor
/// calls `finish` can never loop the session on repeated nudges.
const MAX_NO_TOOL_NUDGES: u32 = 2;

/// Character cap for the `reasoning_content` field persisted on a `dispatch`
/// event: the model's rationale is recorded for the Trace UI, trimmed of
/// surrounding whitespace and capped at 65,536 chars (64 KiB — sized for
/// deep reasoning turns well past the 32,768-token per-turn budget) on a
/// char boundary.
const REASONING_CONTENT_CHAR_CAP: usize = 64 * 1024;

/// The `reasoning_content` field for a `dispatch` event: the engine's
/// rationale trimmed and capped at [`REASONING_CONTENT_CHAR_CAP`] chars on a
/// char boundary. `None` (omitted from the event) when the engine streamed no
/// rationale or only whitespace.
fn dispatch_reasoning_content(reasoning: Option<&str>) -> Option<String> {
    let trimmed = reasoning?.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Only materialize the prefix when the rationale actually exceeds the
    // cap: deep reasoning turns stay allocation-free.
    match trimmed.char_indices().nth(REASONING_CONTENT_CHAR_CAP) {
        Some((byte_idx, _)) => Some(trimmed[..byte_idx].to_string()),
        None => Some(trimmed.to_string()),
    }
}

/// A live background precompute compaction: the message-list index the
/// summary covers (`messages[..anchor]` is summarized; `messages[anchor..]
/// is the verbatim tail) and the task handle producing the summary plus its
/// completion/failure flags.
type PrecomputeHandle = (
    usize,
    tokio::task::JoinHandle<(
        String,
        Arc<std::sync::atomic::AtomicBool>,
        Arc<std::sync::atomic::AtomicBool>,
    )>,
);

/// RAII guard around the background precompute handle: the spawned task
/// holds an owned `Arc<dyn ChatEngine>` clone, so it never borrows session
/// state; this guard aborts a still-running task on every unwind path
/// (`?` early return, panic) so no orphaned LLM request survives the
/// session frame. Aborting a finished task is a no-op.
struct PrecomputeGuard(Option<PrecomputeHandle>);

impl Drop for PrecomputeGuard {
    fn drop(&mut self) {
        if let Some((_, handle)) = self.0.take() {
            handle.abort();
        }
    }
}

/// Spawned background precompute compaction: summarizes the conversation
/// prefix and reports whether the summary is usable. Fully owned (no
/// borrows) so a plain `tokio::spawn` can hold it; the session aborts the
/// handle on exit when the summary is never consumed.
struct PrecomputeTask {
    engine: Arc<dyn ChatEngine>,
    messages: Vec<Message>,
    effort: Option<String>,
    open_tag: String,
    close_tag: String,
    session_id: String,
    completed: Arc<std::sync::atomic::AtomicBool>,
    failed: Arc<std::sync::atomic::AtomicBool>,
}

impl PrecomputeTask {
    async fn run(
        self,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicBool>,
        Arc<std::sync::atomic::AtomicBool>,
    ) {
        let mut req = self.messages;
        req.push(msg("user", PRECOMPUTE_COMPACTION_PROMPT));
        let result = self
            .engine
            // The summary request never dispatches tools: an empty tool list
            // keeps the call from spending tokens on tool definitions or
            // attempting a tool call mid-summary.
            .chat(&req, &[], false, self.effort.as_deref())
            .await;
        match result {
            Ok(c) => {
                let text = strip_reasoning_tags(&c.content, &self.open_tag, &self.close_tag);
                self.completed
                    .store(!text.trim().is_empty(), std::sync::atomic::Ordering::SeqCst);
                (text, self.completed, self.failed)
            }
            Err(err) => {
                tracing::warn!(
                    session = %self.session_id,
                    "precompute compaction call failed: {err}"
                );
                self.failed.store(true, std::sync::atomic::Ordering::SeqCst);
                (String::new(), self.completed, self.failed)
            }
        }
    }
}

/// Push queued visual attachment `user` messages after all `role: "tool"`
/// messages of a turn have been appended, replacing any earlier visual
/// attachment to respect the 1-image limit.
fn push_image_attachments(messages: &mut Vec<Message>, attachments: Vec<String>) {
    for data_url in attachments {
        for m in messages.iter_mut() {
            if m.role == "user" && m.content.starts_with("[Visual Inspection Attachment:") {
                m.content = "[Prior visual attachment cleared to stay within the 1-image limit]"
                    .to_string();
            }
        }
        messages.push(Message {
            role: "user".into(),
            content: format!("[Visual Inspection Attachment: {data_url}]"),
            tool_call_id: None,
            tool_calls: Vec::new(),
            reasoning_content: None,
        });
    }
}

/// Persist the turn's message history.
/// Render the model-visible remaining-context budget note appended to the
/// newest tool result of a turn: `[context: ~USED/MAX tokens (PCT% remaining)]`.
/// `used` is the in-flight footprint (engine-reported prompt tokens plus the
/// uncounted tail); `max` is the session's `max_context`. Returns `None` when
/// `max_context` is unset (`0`), so sessions without a known budget never
/// carry the note.
fn context_budget_note(used: usize, max_context: usize) -> Option<String> {
    if max_context == 0 {
        return None;
    }
    let remaining = max_context.saturating_sub(used);
    let pct = (remaining.saturating_mul(100)) / max_context;
    Some(format!(
        "[context: ~{used}/{max_context} tokens ({pct}% remaining)]"
    ))
}

/// The finish-guard nudge injected when the model tries to finish while
/// background jobs are still live: it lists every active `(job_id, command)`
/// pair and tells the model to inspect/wait or stop with the `job` tool.
/// `attempt` is 1-based; after the attempt numbered `max`, the
/// next finish attempt lands (the jobs detach).
fn bg_finish_nudge_text(active: &[(String, String)], attempt: u32, max: u32) -> String {
    let pairs: Vec<String> = active
        .iter()
        .map(|(id, cmd)| format!("({id}, {cmd})"))
        .collect();
    format!(
        "[System: Finish deferred — {n} background job(s) are still running: {pairs}. \
         Inspect or wait for them with job(job_id=..., wait_ms=...), or stop \
         them with job(job_id=..., kill=true). Nudge {attempt}/{max}; finishing again after \
         nudge {max} will detach the jobs and end the session.]",
        n = active.len(),
        pairs = pairs.join(", "),
    )
}

/// Persist the turn's message history. The persisted shape is prepared
/// synchronously (so the written bytes always reflect the message list at
/// this point in the loop); the atomic disk write runs on a serialized
/// blocking task so the next LLM call never waits on IO.
fn persist_and_record_turn(
    options: Option<&SessionOptions>,
    session_id: &str,
    messages: &[Message],
    pending_save: &mut Option<tokio::task::JoinHandle<()>>,
) {
    if let Some(state) = options.and_then(|o| o.state.as_ref()) {
        let state = std::clone::Clone::clone(state);
        let session_id = session_id.to_string();
        let sanitized = prepare_persisted(messages);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            // Chain behind the previous save inside one spawned task: the
            // prior handle is awaited before this write runs, so every
            // history write lands strictly in order on disk.
            let prev = pending_save.take();
            *pending_save = Some(handle.spawn(async move {
                if let Some(h) = prev {
                    let _ = h.await;
                }
                let _ = tokio::task::spawn_blocking(move || {
                    write_persisted(&state, &session_id, &sanitized);
                })
                .await;
            }));
        } else {
            // No tokio runtime in scope (a synchronous caller): persist
            // inline so the history is still durable.
            write_persisted(&state, &session_id, &sanitized);
        }
    }
}

/// Await the outstanding background save so the session is durable before the
/// caller returns. Every `run_session` return path awaits this internally.
async fn await_pending_save(pending_save: &mut Option<tokio::task::JoinHandle<()>>) {
    if let Some(handle) = pending_save.take() {
        let _ = handle.await;
    }
}

/// Append one `role: "tool"` result message and ledger event for a Phase-4
/// `finish` call, in the caller's dispatch order — preserving the
/// `assistant(tool_calls)` → `tool(results)` alternation a resumed session
/// requires.
fn append_finish_results(
    messages: &mut Vec<Message>,
    logger: &EventLogger,
    turns: u32,
    finish_calls: &[(usize, &ToolCall)],
    result: &str,
) {
    for (_idx, tc) in finish_calls {
        messages.push(Message {
            role: "tool".into(),
            content: result.to_string(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tc.id.clone()),
            reasoning_content: None,
        });
        let _ = logger.append(serde_json::json!({
            "type": "tool_result",
            "turn": turns,
            "tool_call_id": tc.id,
            "name": tc.name,
            "is_error": false,
            "output": result,
        }));
    }
}

/// Helper to decide whether a resumed history should be kept: the 95%
/// ceiling-aligned watermark (`in_flight_ceiling_tokens` / `watermark_tokens`)
/// is checked against the history plus the new prompt.
fn check_resume(
    history: &[Message],
    new_user_prompt: &str,
    options: Option<&SessionOptions>,
) -> bool {
    let max_context = options.map(|o| o.max_context).unwrap_or(0);
    should_resume(history, new_user_prompt, max_context)
}

/// Tools executing in Phase 1 (Concurrent read-only exploration).
fn is_phase1_read(name: &str) -> bool {
    matches!(
        name,
        "read_file"
            | "list_dir"
            | "search_code"
            | "ast_search"
            | "web"
            | "web_search"
            | "web_fetch"
    )
}

/// A `bash` call qualifies for the concurrent Phase-1 read lane when its
/// command is provably read-only (see
/// [`crate::tools::shell::readonly::is_read_only_bash_command`]) and it does
/// not ask for a background spawn. Background spawns mutate the session's job
/// registry semantics and must stay on the serialized barrier.
fn is_readonly_bash_call(tc: &ToolCall) -> bool {
    if tc.name != "bash" {
        return false;
    }
    let Ok(args) = serde_json::from_str::<serde_json::Value>(&tc.arguments) else {
        return false;
    };
    if args
        .get("run_in_background")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return false;
    }
    let Some(cmd) = args
        .get("command")
        .or_else(|| args.get("cmd"))
        .and_then(|v| v.as_str())
    else {
        return false;
    };
    crate::tools::shell::readonly::is_read_only_bash_command(cmd)
}

/// Tools executing in Phase 2 (Partitioned file mutations).
fn is_phase2_write(name: &str) -> bool {
    matches!(name, "write_file" | "edit_file" | "ast_replace")
}

/// Resolve the canonical target file key for a Phase 2 mutation call so
/// writes to distinct files execute concurrently while writes to the same
/// file serialize in dispatch order. Returns `None` for directory-wide or
/// unkeyed mutations (such as workspace-wide `ast_replace`), which execute as
/// a sequential barrier.
fn canonical_write_key(tc: &ToolCall, workspace: Option<&Path>) -> Option<PathBuf> {
    let args: serde_json::Value = serde_json::from_str(&tc.arguments).ok()?;
    let raw = args.get("path").and_then(|v| v.as_str())?.trim();
    if raw.is_empty() {
        return None;
    }
    let host_path = crate::platform::to_host_path(raw);
    let joined = if host_path.is_absolute() {
        host_path
    } else if let Some(ws) = workspace {
        ws.join(host_path)
    } else {
        host_path
    };

    let mut norm = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !norm.pop() {
                    norm.push(comp);
                }
            }
            other => norm.push(other),
        }
    }

    if tc.name == "ast_replace" && norm.is_dir() {
        return None;
    }

    if let Ok(canon) = std::fs::canonicalize(&norm) {
        return Some(canon);
    }

    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = norm.as_path();
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        if let Some(parent) = cur.parent() {
            let probe = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            if let Ok(canon_parent) = std::fs::canonicalize(probe) {
                let mut out = canon_parent;
                for seg in tail.into_iter().rev() {
                    #[cfg(windows)]
                    let seg = std::ffi::OsString::from(seg.to_string_lossy().to_ascii_lowercase());
                    out.push(seg);
                }
                return Some(out);
            }
            cur = parent;
        } else {
            break;
        }
    }

    #[cfg(windows)]
    let norm = PathBuf::from(norm.to_string_lossy().to_ascii_lowercase());
    Some(norm)
}

async fn execute_phase2_writes<'a>(
    executor: &dyn ToolExecutor,
    phase2: Vec<(usize, &'a ToolCall)>,
    workspace: Option<&Path>,
    tool_starts: &Mutex<HashMap<usize, std::time::Instant>>,
) -> Vec<(usize, &'a ToolCall, ToolOutcome)> {
    async fn run_one<'a>(
        executor: &dyn ToolExecutor,
        idx: usize,
        tc: &'a ToolCall,
        tool_starts: &Mutex<HashMap<usize, std::time::Instant>>,
    ) -> (usize, &'a ToolCall, ToolOutcome) {
        tool_starts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(idx, std::time::Instant::now());
        let outcome = match executor.execute(&tc.name, &tc.arguments).await {
            Ok(o) => o,
            Err(e) => ToolOutcome::error(format!("Error: {e}")),
        };
        (idx, tc, outcome)
    }

    async fn flush_wave<'a>(
        executor: &dyn ToolExecutor,
        wave: &mut BTreeMap<PathBuf, Vec<(usize, &'a ToolCall)>>,
        results: &mut Vec<(usize, &'a ToolCall, ToolOutcome)>,
        tool_starts: &Mutex<HashMap<usize, std::time::Instant>>,
    ) {
        if wave.is_empty() {
            return;
        }
        let groups = std::mem::take(wave);
        // Wave groups run concurrently (the file partition is the isolation
        // boundary); the shared start registry is guarded so each call stamps
        // its own instant.
        let futs = groups.into_values().map(|calls| async move {
            let mut group_out = Vec::with_capacity(calls.len());
            for (idx, tc) in calls {
                tool_starts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(idx, std::time::Instant::now());
                let outcome = match executor.execute(&tc.name, &tc.arguments).await {
                    Ok(o) => o,
                    Err(e) => ToolOutcome::error(format!("Error: {e}")),
                };
                group_out.push((idx, tc, outcome));
            }
            group_out
        });
        for group_out in join_all(futs).await {
            results.extend(group_out);
        }
    }

    let mut results = Vec::with_capacity(phase2.len());
    let mut wave: BTreeMap<PathBuf, Vec<(usize, &'a ToolCall)>> = BTreeMap::new();
    for (idx, tc) in phase2 {
        match canonical_write_key(tc, workspace) {
            Some(key) => wave.entry(key).or_default().push((idx, tc)),
            None => {
                flush_wave(executor, &mut wave, &mut results, tool_starts).await;
                results.push(run_one(executor, idx, tc, tool_starts).await);
            }
        }
    }
    flush_wave(executor, &mut wave, &mut results, tool_starts).await;
    results
}

/// Idempotent read-only tools whose results may be deduplicated: re-reading
/// the same coordinate without a mutation in between yields identical bytes.
fn is_idempotent_read(name: &str) -> bool {
    matches!(
        name,
        "read_file" | "list_dir" | "search_code" | "ast_search"
    )
}

/// Mutating tools that can change a file's bytes between two reads.
fn is_mutating_tool(name: &str) -> bool {
    matches!(name, "edit_file" | "write_file" | "ast_replace" | "bash")
}

/// The file extensions (ASCII-lowercased) that count as executable / compiled
/// source code: a successful mutation of a file with one of these extensions is
/// a change that a build or test command can verify.
const VERIFIABLE_CODE_EXTENSIONS: [&str; 33] = [
    "rs", "py", "js", "mjs", "cjs", "jsx", "ts", "mts", "cts", "tsx", "go", "c", "cc", "cpp",
    "cxx", "h", "hpp", "java", "cs", "rb", "php", "swift", "kt", "kts", "scala", "dart", "sol",
    "hs", "ex", "exs", "lua", "sh", "bash",
];

/// Pure decision: does a tool call count as a *verifiable code mutation* —
/// a successful `edit_file` / `write_file` / `ast_replace` on a source file?
///
/// Returns `false` when the call errored (`is_error`) or the tool name is not
/// one of the three file-mutation tools. Otherwise it extracts the `"path"`
/// argument from `args_json` (via `serde_json`) and rejects any path that
/// contains a `.scratch` segment. The file extension (ASCII-lowercased) must
/// be one of [`VERIFIABLE_CODE_EXTENSIONS`] for the call to be verifiable.
/// Documentation, data, and other non-source files (`.md`, `.json`, `.toml`,
/// `.yaml`, `.html`, `.css`, `.lock`, extensionless, …) are *not* verifiable:
/// editing them never requires a build/test verification command.
///
/// This is the loop-proof gate for the post-mutation verification nudge.
pub(crate) fn is_verifiable_code_mutation(
    tool_name: &str,
    args_json: &str,
    is_error: bool,
) -> bool {
    if is_error {
        return false;
    }
    if !matches!(tool_name, "edit_file" | "write_file" | "ast_replace") {
        return false;
    }
    let Ok(args) = serde_json::from_str::<serde_json::Value>(args_json) else {
        return false;
    };
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return false;
    };

    // A `.scratch` segment (the sanctioned scratchpad) is never verifiable
    // code: scratch artifacts are throwaway, not shipped source.
    if path.split(['/', '\\']).any(|seg| seg == ".scratch") {
        return false;
    }

    // The ASCII-lowercased extension must be a known source-code extension.
    let ext = path.rsplit('.').next().unwrap_or("");
    VERIFIABLE_CODE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

/// Apply the post-mutation verification guard bookkeeping for one executed
/// tool call: a `bash` call disarms the unverified flag; a successful
/// verifiable code mutation arms it. No-op on the ceiling synthesis turn
/// (tool dispatch is disabled there).
///
/// When the session carries a dispatch-supplied `test_command`
/// ([`SessionOptions::test_command`]), only a `bash` call whose `command`
/// argument contains that exact command counts as verification — an
/// unrelated `bash` invocation no longer silently disarms the latch, so
/// modifying code without running the required `test_command` keeps the
/// verification nudge armed.
fn record_verification_state(
    unverified_code_edit: &mut bool,
    break_after_turn: bool,
    tc: &ToolCall,
    outcome_is_error: bool,
    test_command: Option<&str>,
) {
    if break_after_turn {
        return;
    }
    if tc.name == "bash" {
        if bash_runs_test_command(tc, test_command) {
            *unverified_code_edit = false;
        }
    } else if is_verifiable_code_mutation(&tc.name, &tc.arguments, outcome_is_error) {
        *unverified_code_edit = true;
    }
}

/// Pure decision: does this `bash` tool call run the dispatch-supplied
/// `test_command`? With no `test_command` configured, any `bash` call counts
/// (the latch applies to any `bash` call). With one configured, the call's parsed
/// JSON `command` argument must *contain* the exact command string; a
/// different shell invocation does not verify.
fn bash_runs_test_command(tc: &ToolCall, test_command: Option<&str>) -> bool {
    let Some(expected) = test_command.map(str::trim).filter(|c| !c.is_empty()) else {
        return true;
    };
    let Ok(args) = serde_json::from_str::<serde_json::Value>(&tc.arguments) else {
        return false;
    };
    let Some(cmd) = args.get("command").and_then(|v| v.as_str()) else {
        return false;
    };
    cmd.contains(expected)
}

/// The verification nudge text for a session: names the exact
/// dispatch-supplied `test_command` when present, otherwise falls back to the
/// generic `bash` advisory.
fn verification_nudge_text(test_command: Option<&str>) -> String {
    match test_command.map(str::trim).filter(|c| !c.is_empty()) {
        Some(cmd) => format!(
            "[System: Code modified without running the required verification command. \
             Run `{cmd}` via `bash` (and confirm clean output) before concluding.]"
        ),
        None => "[System: Code modified without verification command. \
                 Verify your changes via `bash` or conclude.]"
            .to_string(),
    }
}

/// Tail-only byte-identical tool-result deduplication.
///
/// Called with `messages` already containing the current turn's assistant
/// message (so the current call is part of the history) but *before* the new
/// tail `role: "tool"` message is pushed. Scans the earlier messages backwards
/// for a prior tool message whose content is byte-identical to
/// `sanitized_tool_content` and whose corresponding assistant `ToolCall` has
/// the exact same `(name, arguments)`. Only idempotent read tools are
/// deduplicated; `read_file` additionally requires a byte-identical result of
/// at least 256 bytes and no mutating tool call between the prior read and
/// the current call (a small-file re-read with a possible mutation in between
/// is left untouched). When a match exists the *new tail* message carries
/// only a compact pointer; the earlier message is never mutated, so the KV
/// prefix cache stays 100% intact.
/// Strip one trailing model-visible budget footer (`\n[context: ~USED/MAX
/// tokens (PCT% remaining)]`) from a persisted tool message before a dedup
/// comparison: the footer is stamped by the session, not produced by the
/// tool, so identical tool bytes across turns (with different footers) must
/// still deduplicate.
fn strip_budget_footer(content: &str) -> &str {
    let Some(nl) = content.rfind('\n') else {
        return content;
    };
    let (head, footer) = content.split_at(nl);
    let footer = &footer[1..]; // skip the '\n'
    if footer.starts_with("[context: ~") && footer.ends_with(']') && footer.contains(" tokens (") {
        head
    } else {
        content
    }
}

/// Content-hash index backing O(1) tool-result dedup lookups: maps the hash
/// of a prior tool message's footer-stripped content to the `(message index,
/// tool_call_id)` of its newest occurrence. Messages are append-only within a
/// session, so one forward pass maintains the index; hash hits are confirmed
/// by the caller's exact verification, so a 64-bit collision can only skip a
/// dedup, never produce a wrong one.
#[derive(Default)]
struct DedupIndex {
    /// Number of `messages` entries already folded into the index.
    scanned: usize,
    by_hash: HashMap<u64, (usize, String)>,
}

impl DedupIndex {
    /// Fold any messages appended since the last scan into the index.
    fn sync(&mut self, messages: &[Message]) {
        for (i, m) in messages.iter().enumerate().skip(self.scanned) {
            if m.role != "tool" {
                continue;
            }
            let content = strip_budget_footer(&m.content);
            let mut hasher = DefaultHasher::new();
            content.hash(&mut hasher);
            if let Some(id) = &m.tool_call_id {
                self.by_hash.insert(hasher.finish(), (i, id.clone()));
            }
        }
        self.scanned = messages.len();
    }
}

/// O(1) lookup of a prior tool message whose footer-stripped content is
/// byte-identical to `sanitized` (equal-length hash hit; the caller still
/// verifies `(name, arguments)` exactly before compressing).
fn find_dedup_match(index: &DedupIndex, messages: &[Message], sanitized: &str) -> Option<usize> {
    let mut hasher = DefaultHasher::new();
    sanitized.hash(&mut hasher);
    let (idx, _) = *index.by_hash.get(&hasher.finish())?;
    let m = messages.get(idx)?;
    if m.role == "tool" && strip_budget_footer(&m.content).len() == sanitized.len() {
        Some(idx)
    } else {
        None
    }
}

fn dedup_tool_content(
    index: &mut DedupIndex,
    messages: &[Message],
    tc: &ToolCall,
    sanitized: &str,
) -> String {
    let is_read = tc.name == "read_file";
    if !is_idempotent_read(&tc.name) {
        return sanitized.to_string();
    }
    if is_read {
        // A byte-identical re-read of a small file carries little KV savings;
        // only compress once the result is substantive.
        if sanitized.len() <= 256 {
            return sanitized.to_string();
        }
    }

    index.sync(messages);
    let Some(i) = find_dedup_match(index, messages, sanitized) else {
        return sanitized.to_string();
    };
    let m = &messages[i];
    let prior_id = m.tool_call_id.as_deref();
    // Find the assistant message whose tool call produced this prior
    // result (matched by the result's tool_call_id).
    let Some((ai, am)) = messages.iter().enumerate().find(|(_, a)| {
        a.role == "assistant"
            && a.tool_calls
                .iter()
                .any(|c| prior_id.is_some_and(|p| c.id.as_str() == p))
    }) else {
        return sanitized.to_string();
    };
    let Some(prior) = am
        .tool_calls
        .iter()
        .find(|c| prior_id.is_some_and(|p| c.id.as_str() == p))
    else {
        return sanitized.to_string();
    };
    if prior.name != tc.name || prior.arguments != tc.arguments {
        return sanitized.to_string();
    }
    if is_read
        && messages
            .iter()
            .enumerate()
            .filter(|(k, _)| *k > ai && *k < i)
            .filter(|(_, a)| a.role == "assistant")
            .any(|(_, a)| a.tool_calls.iter().any(|c| is_mutating_tool(&c.name)))
    {
        return sanitized.to_string();
    }
    format!(
        "[Unchanged: byte-identical to prior `{}` result earlier in this session. \
         Reuse the content already in context above.]",
        tc.name
    )
}

/// Record one `dispatch` ledger event for a completed turn: the engine's
/// per-turn token usage, the model's rationale, and the additive wall clock
/// of this single attempt. `retry` marks a dispatch that replaces an earlier
/// discarded completion for the same turn (the derivation counts each turn's
/// tokens once, on the newest dispatch event).
#[allow(clippy::too_many_arguments)]
fn record_dispatch_event(
    logger: &EventLogger,
    turns: u32,
    retry: bool,
    completion: &crate::engine::Completion,
    turn_started: std::time::Instant,
) -> Result<(), RunnerError> {
    let mut event = serde_json::json!({
        "type": "dispatch",
        "turn": turns,
        "finish_reason": completion.finish_reason,
        "content": completion.content,
        "reasoning_content": dispatch_reasoning_content(completion.reasoning_content.as_deref()),
        "tool_calls": completion
            .tool_calls
            .iter()
            .map(|tc| serde_json::json!({
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
            }))
            .collect::<Vec<_>>(),
        "turn_ms": turn_started.elapsed().as_millis().min(u64::MAX as u128) as u64,
        "metrics": metrics_json(&completion.metrics),
    });
    if retry && let Some(obj) = event.as_object_mut() {
        obj.insert("retry".to_string(), serde_json::json!(true));
    }
    logger.append(event).map_err(RunnerError::Io)
}

/// Execute one `chat_with_watchdog_bounded` turn with a single transient-SSE retry.
#[allow(clippy::too_many_arguments)]
async fn chat_turn_with_sse_retry(
    engine: &dyn ChatEngine,
    messages: &[Message],
    tools: &[ToolSchema],
    effort: Option<&str>,
    wd_timeout: u64,
    wd_max_reasoning: u32,
    max_tokens: Option<u32>,
    logger: &EventLogger,
    turns: u32,
) -> Result<crate::engine::Completion, RunnerError> {
    let primary = chat_with_watchdog_bounded(
        engine,
        messages,
        tools,
        effort,
        &crate::runner::watchdog::TurnBudget {
            timeout: std::time::Duration::from_secs(wd_timeout),
            reasoning_tokens: wd_max_reasoning,
        },
        max_tokens,
        logger,
        turns,
    )
    .await;
    match primary {
        Ok(c) => Ok(c),
        Err(crate::engine::EngineError::Sse(err)) => {
            tracing::warn!("Transient SSE stream error on turn {turns}: {err}; retrying once");
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            let chat_options = ChatOptions {
                max_tokens,
                max_turn_reasoning_tokens: Some(wd_max_reasoning),
                stream_chunk_idle_timeout: None,
            };
            // The retry runs under the same
            // wall-clock ceiling as the primary call. A bare await here let a
            // stalled retry freeze the session forever even when
            // `turn_timeout_secs` was configured.
            let retry = engine.chat_with_options(messages, tools, true, effort, chat_options);
            if wd_timeout > 0 {
                match tokio::time::timeout(std::time::Duration::from_secs(wd_timeout), retry).await
                {
                    Ok(r) => r.map_err(RunnerError::Engine),
                    Err(_elapsed) => {
                        tracing::warn!(
                            "SSE retry on turn {turns} stalled on wall-clock timeout ({}s)",
                            wd_timeout
                        );
                        Err(RunnerError::Engine(crate::engine::EngineError::Http {
                            status: 408,
                            body: format!("SSE retry timed out after {wd_timeout}s"),
                        }))
                    }
                }
            } else {
                retry.await.map_err(RunnerError::Engine)
            }
        }
        Err(err) => Err(RunnerError::Engine(err)),
    }
}

/// Run a multi-turn agent session.
///
/// Builds the message list (tool schemas last, for the vLLM APC contract),
/// calls the engine, executes any tool calls via the [`ToolExecutor`], appends
/// the results as tool messages, and continues until the model produces a
/// final or the turn budget is exhausted.
///
/// `options` supplies the state / workspace context the runner needs for
/// terminal artifacts. It is optional: pass `None` for callers that only
/// care about the in-band [`SessionResult`] (e.g. the offline eval replay).
/// When present and the session terminates at its reasoning ceiling, the
/// salvage pass writes a plain-text report to
/// `<state_or_workspace>/.scratch/salvage_<session_id>.md` (see
/// [`SessionOptions`] and the deliberation-ceiling salvage path below).
#[allow(clippy::too_many_arguments)] // each argument is a distinct session dependency
pub async fn run_session(
    engine: &Arc<dyn ChatEngine>,
    executor: &dyn ToolExecutor,
    logger: &EventLogger,
    system_prompt: &str,
    user_prompt: &str,
    tools: &[ToolSchema],
    options: Option<&SessionOptions>,
) -> Result<SessionResult, RunnerError> {
    // The owned handle the background precompute task clones; every other
    // engine use inside the session goes through the `&dyn` shim below.
    let engine_handle = Arc::clone(engine);
    // Deref shim: per-call engine uses take `&dyn ChatEngine`.
    let engine: &dyn ChatEngine = engine.as_ref();
    let session_id = logger.session_id();

    // Wall-clock start: the `final` event reports `duration_ms` (the total
    // session runtime) so the telemetry duration series has a source.
    let started = std::time::Instant::now();

    // Named sessions resume their persisted history (see the module docs):
    // the system prompt is re-supplied first, the sanitized non-system history
    // is prepended (if present and within the 95% ceiling-aligned resume
    // watermark — the same fraction as the in-flight ceiling), and the new
    // user prompt is appended last. `None` state or an empty/absent history
    // yields the original fresh `[system, user]` shape.
    let mut messages = vec![msg("system", system_prompt)];
    let user_prompt = {
        if let Some(state) = options.and_then(|o| o.state.as_ref())
            && let Some(history) = load_messages(state, session_id)
            && !history.is_empty()
        {
            let max_context = options.map(|o| o.max_context).unwrap_or(0);
            let fits_watermark = if max_context > 0 {
                let mut candidate = Vec::with_capacity(messages.len() + history.len() + 1);
                candidate.extend(messages.iter().cloned());
                candidate.extend(history.iter().cloned());
                candidate.push(msg("user", user_prompt));
                if let Some(exact) = engine.count_tokens(&candidate, tools).await {
                    exact <= watermark_tokens(max_context)
                } else {
                    check_resume(&history, user_prompt, options)
                }
            } else {
                check_resume(&history, user_prompt, options)
            };
            if fits_watermark {
                messages.extend(history);
                user_prompt.to_string()
            } else {
                tracing::info!(
                    session = %session_id,
                    "persisted history exceeds the 95% max_context resume ceiling; \
                     rolling over to a fresh session with a prior-session summary"
                );
                let _ = logger.append(serde_json::json!({
                    "type": "session_rollover",
                    "session": session_id,
                    "reason": "resume_ceiling",
                }));
                // Carry the prior run's last substantive answer into the new
                // tail user message so the rolled session keeps the prior
                // conclusions instead of starting from amnesia.
                match prior_session_summary_block(&history) {
                    Some(block) => format!("{block}{user_prompt}"),
                    None => user_prompt.to_string(),
                }
            }
        } else {
            user_prompt.to_string()
        }
    };
    messages.push(msg("user", &user_prompt));
    let mut loop_detector = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
    // O(1) content-hash index for tool-result dedup lookups (append-only
    // messages, maintained incrementally across turns).
    let mut dedup_index = DedupIndex::default();
    // Serialized background `save_messages` writes: the prior handle is
    // awaited before the next spawn, and every return path awaits the final
    // handle so session durability is preserved.
    let mut pending_save: Option<tokio::task::JoinHandle<()>> = None;
    let mut turns: u32 = 0;
    let mut final_text;
    let mut tool_activity = false;
    let mut status = "completed".to_string();

    // Per-session reasoning-effort override, applied uniformly to every
    // engine call in the session (main turns, salvage, synthesis) — a
    // mid-session tier change would break the prefix cache, so the tier
    // is session-scoped. `None` leaves the payload byte-identical to the
    // no-override shape (the server-side default applies).
    let effort = options
        .and_then(|o| o.reasoning_effort.as_deref())
        .filter(|e| !e.is_empty());

    // Per-turn stall watchdog. `0` disables each trigger;
    // both default to disabled so callers without a watchdog are unchanged.
    let (wd_timeout, wd_max_reasoning) = match options {
        Some(o) => (
            o.turn_timeout_secs.unwrap_or(0),
            o.max_turn_reasoning_tokens.unwrap_or(0),
        ),
        None => (0, 0),
    };

    // Reasoning-delimiter tag pair for the session (reserved defaults when
    // `SessionOptions` does not override them). Hoisted once so the per-turn
    // assistant strip, the main tool loop, and the severed-stop continuation
    // all share the same pair (DRY) instead of each re-deriving it.
    let open_tag = options
        .map(|o| o.effective_open_tag())
        .unwrap_or_else(|| concat!("<th", "ink>").to_string());
    let close_tag = options
        .map(|o| o.effective_close_tag())
        .unwrap_or_else(|| concat!("</th", "ink>").to_string());

    // Tiered in-flight context management (re-checked every turn):
    // - Tier 1 (85%): mask old `role: "tool"` outputs beyond the last 4 turns
    //   (subject to a 4-turn cooldown so masking batches cleanly without KV thrash).
    // - Tier 2 (90%): in-flight checkpoint compaction (up to 2 times).
    // - Tier 3 (95%): hard ceiling — disable tool dispatch, append
    //   `CONTEXT_CEILING_DIRECTIVE`, and land the final completion.
    // `0` disables all three gates.
    let max_context = options.map(|o| o.max_context).unwrap_or(0);
    let mask_tokens = mask_watermark_tokens(max_context);
    let compact_tokens = compaction_watermark_tokens(max_context);
    let ceiling_tokens = in_flight_ceiling_tokens(max_context);
    // Pre-computed compaction: `effective_lead` tokens of warning below the
    // compaction watermark trigger a background prefix summary while the
    // prompt cache is warm; the ceiling swap then installs it without paying
    // summary latency. `tail_share` bounds how much of the watermark the
    // retained verbatim tail may occupy. `lead = 0` disables pre-compute.
    let precompute_lead = options
        .map(|o| o.compaction_precompute_lead_tokens)
        .unwrap_or(0) as usize;
    let precompute_tail_share = options
        .map(|o| o.compaction_tail_share)
        .unwrap_or(0.4)
        .clamp(0.05, 0.90);
    let effective_lead = precompute_lead.min(compact_tokens / 2);
    // Tail-share admission: a held precompute handle is swapped in only while
    // the verbatim tail `messages[anchor..]` fits inside
    // `compact_tokens * compaction_tail_share`; otherwise the precompute is
    // dropped and the compaction degrades to a fresh inline call.
    let tail_budget = (compact_tokens as f32 * precompute_tail_share) as usize;
    // The background precompute handle lives in the RAII guard: every exit
    // path (normal, `?` early return, panic) aborts a still-running task, so
    // no orphaned LLM request can outlive the session frame. The swap path
    // takes the handle out of the guard to await it.
    let mut precompute_guard = PrecomputeGuard(None);
    let mut last_mask_turn: Option<u32> = None;
    let mut compaction_count: u32 = 0;
    let mut ceiling_triggered = false;
    let mut break_after_turn = false;
    // Post-mutation verification guard state (see [`is_verifiable_code_mutation`]).
    // `unverified_code_edit` flips true on a successful source-code mutation and
    // resets on any `bash` call (a verification command). `verification_nudge_sent`
    // is a one-shot latch: the verification advisory is injected at most once per
    // session, so the advisory cannot re-fire on every subsequent unverified edit
    // turn and the session can never loop on it.
    let mut unverified_code_edit = false;
    let mut verification_nudge_sent = false;
    // The dispatch-supplied verification command (from `test_command`): when
    // set, only a `bash` call running this exact command disarms the latch
    // and the nudges name it explicitly. `None` preserves the
    // any-`bash`-counts semantics.
    let test_command = options
        .and_then(|o| o.test_command.as_deref())
        .map(str::trim)
        .filter(|c| !c.is_empty());
    // Explicit `finish` opt-in, detected by *schema name presence*: the session
    // is considered to have advertised the `finish` control-flow tool iff some
    // tool schema in the (unchanged, byte-identical) list is named `finish`
    // (the `function.name` slot in the OpenAI wire shape; the Rust
    // [`ToolSchema`] carries it directly as `.name`). This preserves every
    // existing mock-tool test — they pass plain `tool_schema(name)` fixtures
    // that are never named `finish` — so `explicit_finish_enabled` stays
    // `false` and the new nudge / Phase-4 interception paths remain inert for
    // them. Detection never mutates `tools`, so the KV prefix cache stays
    // intact.
    let explicit_finish_enabled = tools.iter().any(|t| t.name == FINISH_TOOL_NAME);
    // Bounded plain-text nudge counter (explicit `finish` sessions only):
    // reset on any turn that executes at least one tool call; at most
    // `MAX_NO_TOOL_NUDGES` consecutive no-tool turns get a nudge before the
    // session lands, so a model that neither calls tools nor `finish` can
    // never loop the session.
    let mut consecutive_no_tool_nudges: u32 = 0;
    // One-shot latch: an empty / malformed `finish(summary)` is rejected (with
    // a tool result asking for a non-empty summary) at most once per session.
    let mut empty_finish_rejected = false;
    // Active-Background finish guard: a finish attempt (explicit `finish`
    // call or plain-text completion) while background jobs are live is
    // nudged — listing the active `(job_id, command)` pairs — up to
    // `bash_bg_finish_nudges` times; the attempt after the last nudge lands
    // and the jobs detach. `0` disables the guard entirely.
    let bg_finish_max = options.map(|o| o.bash_bg_finish_nudges as u32).unwrap_or(0);
    let mut bg_finish_nudges_used: u32 = 0;
    let msg_shape = |ms: &[Message]| (ms.len(), ms.iter().map(|m| m.content.len()).sum::<usize>());
    let mut last_prompt_tokens: Option<usize> = if ceiling_tokens > 0 {
        engine.count_tokens(&messages, tools).await
    } else {
        None
    };
    let mut accounted_msgs: usize = if last_prompt_tokens.is_some() {
        messages.len()
    } else {
        0
    };
    // Shape (message count, total content bytes) of the message list the
    // last `count_tokens` probe covered; `None` forces the next probe.
    let mut last_count_shape: Option<(usize, usize)> =
        last_prompt_tokens.is_some().then(|| msg_shape(&messages));
    loop {
        turns += 1;
        // Additive per-turn wall clock: reset at the top of every turn so the
        // `dispatch` event's `turn_ms` measures this turn alone, never a
        // cumulative session total.
        let turn_started = std::time::Instant::now();

        if !ceiling_triggered && ceiling_tokens > 0 {
            // Skip the count_tokens round-trip when the message list is
            // unchanged since the last successful count (append-only turns
            // re-count; a repeated identical shape does not).
            let count_shape = msg_shape(&messages);
            if accounted_msgs < messages.len()
                && Some(count_shape) != last_count_shape
                && let Some(exact) = engine.count_tokens(&messages, tools).await
            {
                last_prompt_tokens = Some(exact);
                accounted_msgs = messages.len();
                last_count_shape = Some(count_shape);
            }
            let mut current_tokens =
                in_flight_context_tokens(&messages, accounted_msgs, last_prompt_tokens);

            // Tier 1 (85%): Watermarked observation masking with 4-turn cooldown
            // so masking batches cleanly instead of invalidating the KV prefix every turn.
            const MASK_COOLDOWN_TURNS: u32 = 4;
            let mask_cooldown_ok =
                last_mask_turn.is_none_or(|prev| turns.saturating_sub(prev) >= MASK_COOLDOWN_TURNS);
            if current_tokens >= mask_tokens && mask_cooldown_ok {
                // Capture the exact engine-reported footprint that tripped the
                // watermark before the mask pass invalidates it.
                let pre_mask_exact = last_prompt_tokens;
                let mask_res = mask_old_observations(&mut messages, 4);
                // Advance the cooldown anchor even when the pass masked
                // nothing (every eligible observation already masked or
                // within the keep-window): otherwise an above-watermark
                // session re-runs the (no-op) mask pass every turn forever.
                last_mask_turn = Some(turns);
                if mask_res.masked_count > 0 {
                    accounted_msgs = 0;
                    // The pre-mask engine count no longer describes the
                    // message list; drop it so the gate math falls back to
                    // the corrected history estimate until the next exact
                    // report (the ledger only ever carries exact values).
                    last_prompt_tokens = None;
                    if let Some(exact) = engine.count_tokens(&messages, tools).await {
                        last_prompt_tokens = Some(exact);
                        accounted_msgs = messages.len();
                        last_count_shape = Some(msg_shape(&messages));
                    }
                    current_tokens =
                        in_flight_context_tokens(&messages, accounted_msgs, last_prompt_tokens);
                    // Honest pre-mask telemetry: report the exact engine-
                    // reported footprint that tripped the watermark —
                    // captured before the drop above; an estimated count is
                    // never reported as a token metric.
                    if let Some(pre_mask_tokens) = pre_mask_exact {
                        tracing::info!(
                            session = %session_id,
                            turn = turns,
                            masked_count = mask_res.masked_count,
                            tool_args_masked = mask_res.tool_args_masked,
                            freed_chars = mask_res.freed_chars,
                            pre_mask_tokens,
                            context_tokens = current_tokens,
                            "Tier 1 observation masking applied"
                        );
                        let _ = logger.append(serde_json::json!({
                            "type": "observation_mask",
                            "turn": turns,
                            "masked_count": mask_res.masked_count,
                            "tool_args_masked": mask_res.tool_args_masked,
                            "freed_chars": mask_res.freed_chars,
                            "pre_mask_tokens": pre_mask_tokens,
                            "context_tokens": current_tokens,
                        }));
                    }
                }
            }

            // Tier 2 (90%): In-flight checkpoint compaction. A held precompute
            // handle covers the prefix `messages[..anchor]`; the swap installs
            // it with the verbatim tail `messages[anchor..]` when that tail
            // still fits the configured tail share, and any failed, cancelled,
            // or stale handle degrades to the fresh inline compaction call —
            // which is tail-preserving too: it summarizes only the prefix
            // ahead of `tail_preserving_anchor` and keeps the same bounded
            // verbatim tail.
            let assistant_count = messages.iter().filter(|m| m.role == "assistant").count();
            if current_tokens >= compact_tokens
                && compaction_count < MAX_IN_FLIGHT_COMPACTIONS
                && assistant_count > 4
            {
                let (raw_summary, precomputed_used, swap_anchor) = match precompute_guard.0.take() {
                    Some((anchor, handle)) => {
                        let tail = messages.get(anchor..).unwrap_or(&[]);
                        let tail_fits = uncounted_tail_tokens(tail) <= tail_budget;
                        if tail_fits {
                            match handle.await {
                                Ok((summary, completed, failed))
                                    if completed.load(std::sync::atomic::Ordering::SeqCst)
                                        && !failed.load(std::sync::atomic::Ordering::SeqCst)
                                        && !summary.trim().is_empty() =>
                                {
                                    (Some(summary), true, anchor)
                                }
                                _ => (None, false, tail_preserving_anchor(&messages, tail_budget)),
                            }
                        } else {
                            (None, false, tail_preserving_anchor(&messages, tail_budget))
                        }
                    }
                    None => (None, false, tail_preserving_anchor(&messages, tail_budget)),
                };
                // Tail-preserving checkpoint shape whenever a viable verbatim
                // tail remains (`swap_anchor < messages.len()`); the plain
                // [system, compacted user] reset otherwise (conversation too
                // short to summarize, or the tail exceeds the budget).
                let retain_tail = swap_anchor < messages.len();
                let summarized_end = if retain_tail {
                    swap_anchor
                } else {
                    messages.len()
                };
                let raw_summary = match raw_summary {
                    Some(summary) => Some(summary),
                    None => {
                        // Fresh (or degraded) compaction: summarize inline
                        // exactly the history the checkpoint envelope
                        // replaces — the summarized prefix when a verbatim
                        // tail is retained, else the full history, exactly as
                        // the synchronous path does.
                        let mut compaction_messages = messages[..summarized_end].to_vec();
                        compaction_messages.push(msg("user", IN_FLIGHT_COMPACTION_PROMPT));
                        match engine
                            .chat(&compaction_messages, tools, false, effort)
                            .await
                        {
                            Ok(c) => {
                                let text = strip_reasoning_tags(&c.content, &open_tag, &close_tag);
                                if text.trim().is_empty() {
                                    None
                                } else {
                                    Some(text)
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    session = %session_id,
                                    turn = turns,
                                    "in-flight checkpoint compaction call failed: {err}"
                                );
                                None
                            }
                        }
                    }
                };
                let summary = raw_summary.unwrap_or_else(|| {
                    last_non_empty_assistant(&messages[..summarized_end])
                        .unwrap_or_else(|| "Continue remaining task checklist.".to_string())
                });
                let tokens_before = current_tokens;
                compaction_count += 1;
                if retain_tail {
                    // Zero-pause swap (precomputed) or tail-preserving inline
                    // fallback: the prefix summary plus the verbatim recent
                    // tail, inside the conversation-checkpoint envelope with
                    // the ground-truth `Mutated files:` receipt.
                    apply_checkpoint_compaction(
                        &mut messages,
                        &summary,
                        compaction_count,
                        swap_anchor,
                    );
                } else {
                    apply_in_flight_compaction(&mut messages, &summary, compaction_count);
                }
                accounted_msgs = 0;
                last_prompt_tokens = None;
                if let Some(exact) = engine.count_tokens(&messages, tools).await {
                    last_prompt_tokens = Some(exact);
                    accounted_msgs = messages.len();
                    last_count_shape = Some(msg_shape(&messages));
                }
                current_tokens =
                    in_flight_context_tokens(&messages, accounted_msgs, last_prompt_tokens);
                tracing::info!(
                    session = %session_id,
                    turn = turns,
                    compaction_index = compaction_count,
                    precomputed = precomputed_used,
                    tokens_before,
                    context_tokens = current_tokens,
                    "Tier 2 in-flight checkpoint compaction applied"
                );
                let _ = logger.append(serde_json::json!({
                    "type": "context_compaction",
                    "turn": turns,
                    "compaction_index": compaction_count,
                    "precomputed": precomputed_used,
                    "tokens_before": tokens_before,
                    "context_tokens": current_tokens,
                }));
            } else if effective_lead > 0
                && precompute_guard.0.is_none()
                && current_tokens >= compact_tokens.saturating_sub(effective_lead)
            {
                // Lead window entered with no handle held: spawn the background
                // prefix summary over `messages` (the verbatim tail kept for
                // the swap is exactly `messages[anchor..]`). The task is fully
                // owned; the session aborts the handle on every early exit.
                let completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let task = PrecomputeTask {
                    engine: Arc::clone(&engine_handle),
                    messages: messages.clone(),
                    effort: effort.map(str::to_string),
                    open_tag: open_tag.clone(),
                    close_tag: close_tag.clone(),
                    session_id: session_id.to_string(),
                    completed: Arc::clone(&completed),
                    failed: Arc::clone(&failed),
                };
                let anchor = messages.len();
                let handle = tokio::spawn(task.run());
                precompute_guard.0 = Some((anchor, handle));
                let _ = logger.append(serde_json::json!({
                    "type": "compaction_precompute_started",
                    "turn": turns,
                    "context_tokens": current_tokens,
                }));
            }

            // Tier 3 (95%): Hard in-flight context ceiling.
            if current_tokens >= ceiling_tokens {
                tracing::info!(
                    session = %session_id,
                    context_tokens = current_tokens,
                    ceiling_tokens,
                    "in-flight 95% context ceiling reached; disabling tool dispatch and \
                     landing a final completion in the remaining headroom"
                );
                let _ = logger.append(serde_json::json!({
                    "type": "context_ceiling",
                    "turn": turns,
                    "history_tokens": current_tokens,
                    "max_context": ceiling_tokens,
                }));
                messages.push(msg("user", CONTEXT_CEILING_DIRECTIVE));
                ceiling_triggered = true;
                break_after_turn = true;
            }
        }

        // The tool schema prefix must stay byte-identical across every turn of
        // the session — the vLLM APC prompt keeps it fixed so the warm KV
        // prefix is never invalidated — including the ceiling synthesis turn.
        // On that turn, any tool call the engine still emits is never executed
        // (the loop lands the completion and breaks below).
        let active_tools: &[ToolSchema] = tools;
        let pre_call_tokens =
            in_flight_context_tokens(&messages, accounted_msgs, last_prompt_tokens);
        let turn_max_tokens =
            compute_turn_max_tokens(max_context, pre_call_tokens, wd_max_reasoning);
        accounted_msgs = messages.len();
        let mut completion = chat_turn_with_sse_retry(
            engine,
            &messages,
            active_tools,
            effort,
            wd_timeout,
            wd_max_reasoning,
            turn_max_tokens,
            logger,
            turns,
        )
        .await?;

        // Receipt-side guard: normalize any tool-call `arguments` that are not
        // valid JSON objects (truncated fragments, `null` / arrays / scalars,
        // empty strings) BEFORE they enter `messages` history — a raw
        // non-object payload 400s every subsequent upstream
        // `/chat/completions` call. Invalid calls are answered with an
        // explicit tool-error so the model can retry with well-formed
        // arguments; valid calls dispatch normally.
        let mut tool_validation =
            crate::runner::messages::validate_tool_calls(&completion.tool_calls);
        if !tool_validation.invalid.is_empty() {
            completion.tool_calls = std::mem::take(&mut tool_validation.calls);
            for (name, raw) in tool_validation
                .invalid
                .iter()
                .map(|(_, name, raw)| (name.clone(), raw.clone()))
            {
                let _ = logger.append(serde_json::json!({
                    "type": "invalid_tool_arguments",
                    "turn": turns,
                    "name": name,
                    "raw_arguments": raw,
                }));
            }
        }

        // Record the dispatch event (with the engine's per-turn token usage,
        // so current Rust runs contribute to the telemetry token totals, plus
        // the model's rationale and the additive wall clock of this turn).
        record_dispatch_event(logger, turns, false, &completion, turn_started)?;

        if let Some(pt) = completion.metrics.prompt_tokens {
            last_prompt_tokens = Some(pt as usize);
        }

        // Strip reasoning traces from the assistant content in-flight, on both
        // tool-call and non-tool-call turns, exactly as `to_persisted` strips
        // them on load — a resumed session then replays byte-identical
        // assistant content, so resuming never invalidates the KV prefix.
        let sanitized_content = strip_reasoning_tags(&completion.content, &open_tag, &close_tag);
        messages.push(Message {
            role: "assistant".into(),
            content: sanitized_content,
            tool_calls: completion.tool_calls.clone(),
            tool_call_id: None,
            // Interleaved-reasoning continuity: echo the turn's thinking back
            // on the assistant message (`content` above already has the raw
            // tags stripped, so thinking is never duplicated).
            reasoning_content: normalize_reasoning_trace(completion.reasoning_content.clone()),
        });

        // Answer every invalid tool call with an explicit error result so the
        // model can retry with well-formed arguments. The assistant message
        // above already carries normalized `arguments`, so no raw non-object
        // payload ever reaches the next upstream `/chat/completions` call.
        for (i, tc) in completion.tool_calls.iter().enumerate() {
            if tool_validation.invalid.iter().any(|(idx, _, _)| *idx == i) {
                let raw = tool_validation
                    .invalid
                    .iter()
                    .find(|(idx, _, _)| *idx == i)
                    .map(|(_, _, raw)| raw.as_str())
                    .unwrap_or("");
                let error_text = invalid_tool_arguments_message(&tc.name, raw);
                let _ = logger.append(serde_json::json!({
                    "type": "tool_result",
                    "turn": turns,
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "is_error": true,
                    "output": error_text,
                }));
                messages.push(Message {
                    role: "tool".into(),
                    content: error_text,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(tc.id.clone()),
                    reasoning_content: None,
                });
            }
        }

        if break_after_turn {
            // The in-flight 95% context ceiling: no workspace tool is executed
            // on this turn. The initial ceiling call preserves the session's
            // `effort` for zero KV invalidation; only if it returns empty
            // `length` (`is_reasoning_ceiling` with empty content) and `effort`
            // was not already `Some("low")`, pop the empty assistant message
            // and retry once at `Some("low")`. If still empty `length`, record
            // `ceiling_reasoning_exhausted` and terminate honestly as
            // `"reasoning_budget_exhausted"`.
            if completion.tool_calls.is_empty()
                && is_reasoning_ceiling(&completion)
                && completion.content.trim().is_empty()
                && effort != Some("low")
            {
                tracing::warn!(
                    session = %session_id,
                    turn = turns,
                    "95% context ceiling turn exhausted remaining headroom inside reasoning; \
                     retrying once with low effort"
                );
                messages.pop();
                let fallback_tokens =
                    in_flight_context_tokens(&messages, accounted_msgs, last_prompt_tokens);
                let fallback_max_tokens =
                    compute_turn_max_tokens(max_context, fallback_tokens, wd_max_reasoning);
                completion = chat_turn_with_sse_retry(
                    engine,
                    &messages,
                    active_tools,
                    Some("low"),
                    wd_timeout,
                    wd_max_reasoning,
                    fallback_max_tokens,
                    logger,
                    turns,
                )
                .await?;
                // The low-effort retry replaces the exhausted turn's
                // completion: the dispatch event is recorded once, marked
                // `retry: true`, so the derivation never counts the discarded
                // pre-retry completion.
                record_dispatch_event(logger, turns, true, &completion, turn_started)?;
                let sanitized_retry =
                    strip_reasoning_tags(&completion.content, &open_tag, &close_tag);
                messages.push(Message {
                    role: "assistant".into(),
                    content: sanitized_retry,
                    tool_calls: completion.tool_calls.clone(),
                    tool_call_id: None,
                    reasoning_content: normalize_reasoning_trace(
                        completion.reasoning_content.clone(),
                    ),
                });
            }

            if !completion.tool_calls.is_empty() {
                let finish_summary = completion
                    .tool_calls
                    .iter()
                    .rev()
                    .find(|tc| tc.name == FINISH_TOOL_NAME)
                    .and_then(|tc| extract_finish_summary(&tc.arguments));
                for tc in &completion.tool_calls {
                    let response = if tc.name == FINISH_TOOL_NAME {
                        "Task completed.".to_string()
                    } else {
                        "Skipped: 95% working-context ceiling reached.".to_string()
                    };
                    messages.push(Message {
                        role: "tool".into(),
                        content: response.clone(),
                        tool_calls: Vec::new(),
                        tool_call_id: Some(tc.id.clone()),
                        reasoning_content: None,
                    });
                    let _ = logger.append(serde_json::json!({
                        "type": "tool_result",
                        "turn": turns,
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "is_error": false,
                        "output": response,
                    }));
                }
                final_text = resolve_final_report(&completion_text(&completion), finish_summary);
            } else if is_reasoning_ceiling(&completion) && completion.content.trim().is_empty() {
                tracing::warn!(
                    session = %session_id,
                    turn = turns,
                    "95% context ceiling turn exhausted remaining headroom inside reasoning with empty content"
                );
                let _ = logger.append(serde_json::json!({
                    "type": "ceiling_reasoning_exhausted",
                    "turn": turns,
                }));
                final_text = "The session terminated at the 95% working-context ceiling \
                              (reasoning_budget_exhausted) before producing final output; \
                              the conversation history is preserved in the session event ledger."
                    .to_string();
                status = "reasoning_budget_exhausted".to_string();
            } else {
                final_text = completion_text(&completion);
            }
            break;
        }

        if completion.tool_calls.is_empty() {
            let ceiling_hit = is_reasoning_ceiling(&completion);

            // Active-Background finish guard: a plain-text completion is a
            // finish attempt. While background jobs are live and nudges
            // remain, inject the straggler listing instead of landing.
            if bg_finish_max > 0 {
                let active = executor.active_background_jobs();
                if !active.is_empty() && bg_finish_nudges_used < bg_finish_max {
                    bg_finish_nudges_used += 1;
                    let _ = logger.append(serde_json::json!({
                        "type": "bg_finish_nudge",
                        "turn": turns,
                        "nudge": bg_finish_nudges_used,
                        "max": bg_finish_max,
                        "jobs": active.iter().map(|(id, cmd)| serde_json::json!({"job_id": id, "command": cmd})).collect::<Vec<_>>(),
                    }));
                    messages.push(msg(
                        "user",
                        bg_finish_nudge_text(&active, bg_finish_nudges_used, bg_finish_max),
                    ));
                    continue;
                }
            }

            final_text = completion_text(&completion);

            if ceiling_hit {
                // Reasoning ceiling: salvage first, never nudged.
                let outcome = run_reasoning_ceiling_salvage(
                    engine,
                    executor,
                    logger,
                    &mut messages,
                    tools,
                    effort,
                    turns,
                    options,
                    session_id,
                )
                .await;
                final_text = outcome.final_text;
                status = outcome.status;
                break;
            }

            // Degenerate empty final after real tool activity: salvage second,
            // never nudged.
            if final_text.trim().is_empty() && tool_activity {
                // The salvage reply replaces the empty final verbatim; the
                // salvage turn has no sibling assistant content to merge.
                let outcome =
                    run_degenerate_final_salvage(engine, logger, &mut messages, effort, turns)
                        .await?;
                final_text = outcome.final_text;
                status = outcome.status;
                break;
            }

            // After both salvage paths: when the session opted into the
            // explicit `finish` tool, nudge a plain-text (no-tool-call) turn at
            // most `MAX_NO_TOOL_NUDGES` times in a row before landing. Zero
            // prose regexes — the decision is purely structural. Any turn that
            // does call tools (below) resets the counter.
            if explicit_finish_enabled && consecutive_no_tool_nudges < MAX_NO_TOOL_NUDGES {
                consecutive_no_tool_nudges += 1;
                let _ = logger.append(serde_json::json!({
                    "type": "no_tool_nudge",
                    "turn": turns,
                    "count": consecutive_no_tool_nudges,
                }));
                messages.push(msg(
                    "user",
                    "[System: No tool call received. Continue calling tools if work remains, or \
                     call `finish(summary)` to return your final response.]",
                ));
                continue;
            }

            break;
        }

        // 3-Phase Concurrent Tool Execution:
        // Phase 1: Read-only tools dispatched concurrently.
        // Phase 2: Mutation tools executed after Phase 1.
        // Phase 3: Shell commands (bash) barrier executed after Phase 2.
        // Phase 4: the explicit `finish` control-flow tool — partitioned out of
        // Phases 1–3 so it is *never* dispatched to the workspace executor;
        // Phases 1 → 2 → 3 always run before `finish` is evaluated.
        let mut phase1 = Vec::new();
        let mut phase2 = Vec::new();
        let mut phase3 = Vec::new();
        let mut phase4_finish = Vec::new();
        let mut deferred_advisory: Option<String> = None;

        for (i, tc) in completion.tool_calls.iter().enumerate() {
            // Invalid-argument calls were already answered with an explicit
            // retry error above; never dispatch them to the executor. They
            // still feed the loop detector so a model repeating the same
            // broken call trips loop detection instead of spinning.
            if tool_validation.invalid.iter().any(|(idx, _, _)| *idx == i) {
                match loop_detector.record(&tc.name, &tc.arguments) {
                    LoopState::Ok => {}
                    LoopState::Advisory => {
                        deferred_advisory = Some(
                            "[System: Loop Advisory] You have repeated the same action sequence \
                             multiple times in a row. Change your approach or synthesize your \
                             findings."
                                .to_string(),
                        );
                    }
                    LoopState::LoopDetected => {
                        await_pending_save(&mut pending_save).await;
                        return Err(RunnerError::LoopDetected {
                            name: tc.name.clone(),
                        });
                    }
                }
                continue;
            }
            if tc.name == FINISH_TOOL_NAME {
                phase4_finish.push((i, tc));
            } else if is_phase1_read(&tc.name) || is_readonly_bash_call(tc) {
                phase1.push((i, tc));
            } else if is_phase2_write(&tc.name) {
                phase2.push((i, tc));
            } else {
                // Phase 3 (serialized barrier): `bash` and the Code-Mode
                // `execute` REPL both mutate workspace state and hold
                // session-global resources, so they run one at a time here —
                // never concurrently with each other or with Phases 1/2 —
                // plus any extension tool.
                phase3.push((i, tc));
            }
        }

        // Per-tool execution start registry, keyed by dispatch index: every
        // executed call (concurrent phases or serialized barrier) stamps its
        // own start instant, so each `tool_result` carries an exact additive
        // `duration_ms`.
        let tool_starts: Mutex<HashMap<usize, std::time::Instant>> = Mutex::new(HashMap::new());

        // Phase 1 (Concurrent Reads)
        let phase1_futures = phase1.into_iter().map(|(idx, tc)| {
            tool_starts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(idx, std::time::Instant::now());
            async move {
                let outcome = match executor.execute(&tc.name, &tc.arguments).await {
                    Ok(o) => o,
                    Err(e) => ToolOutcome::error(format!("Error: {e}")),
                };
                (idx, tc, outcome)
            }
        });
        let phase1_results = join_all(phase1_futures).await;

        // Phase 2 (File-Partitioned Concurrent Writes - Barrier 1)
        let workspace_dir = options.and_then(|o| o.workspace.as_deref());
        let phase2_results =
            execute_phase2_writes(executor, phase2, workspace_dir, &tool_starts).await;

        // Phase 3 (Bash Barrier - Barrier 2)
        let mut phase3_results = Vec::with_capacity(phase3.len());
        for (idx, tc) in phase3 {
            tool_starts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(idx, std::time::Instant::now());
            let outcome = match executor.execute(&tc.name, &tc.arguments).await {
                Ok(o) => o,
                Err(e) => ToolOutcome::error(format!("Error: {e}")),
            };
            phase3_results.push((idx, tc, outcome));
        }

        // Deterministic Reassembly (Index-Sorted for KV Prefix Invariant)
        //
        // Any turn that executed at least one tool call resets the no-tool
        // nudge counter (the counter only counts *consecutive* no-tool turns).
        consecutive_no_tool_nudges = 0;

        let mut all_results = Vec::with_capacity(completion.tool_calls.len());
        all_results.extend(phase1_results);
        all_results.extend(phase2_results);
        all_results.extend(phase3_results);
        all_results.sort_by_key(|(idx, _, _)| *idx);

        let has_bash = completion.tool_calls.iter().any(|tc| tc.name == "bash");
        let mut pending_image_attachments: Vec<String> = Vec::new();
        // Index of the newest tool message appended this turn: the context
        // budget note is stamped ONCE, after the whole turn's results are
        // pushed, onto this final tool message only (stamping inside the loop
        // would append a second note to the same message on every iteration
        // and pollute every intermediate result).
        let mut turn_last_tool_idx: Option<usize> = None;
        for (idx, tc, outcome) in all_results {
            tool_activity = true;
            let duration_ms = tool_starts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&idx)
                .map(|start| start.elapsed().as_millis().min(u64::MAX as u128) as u64)
                .unwrap_or(0);
            record_verification_state(
                &mut unverified_code_edit,
                break_after_turn,
                tc,
                outcome.is_error,
                test_command,
            );

            let (raw_tool_content, image_attachment) =
                if outcome.text.starts_with("[IMAGE_ATTACHMENT:") {
                    if let Some(end_idx) = outcome.text.find(']') {
                        let header = &outcome.text[..end_idx];
                        let rest = outcome.text[end_idx + 1..].trim_start_matches(['\r', '\n']);
                        let data_url = header.strip_prefix("[IMAGE_ATTACHMENT:").unwrap_or("");
                        let data_url = data_url.split(":path:").next().unwrap_or("");
                        (rest.to_string(), Some(data_url.to_string()))
                    } else {
                        (outcome.text.clone(), None)
                    }
                } else {
                    (outcome.text.clone(), None)
                };

            let scratch_root = options.and_then(|o| o.scratch_root());
            let spill_threshold = options.and_then(|o| o.tool_spill_bytes);
            let (tool_content, spilled) = spill_tool_output(
                &raw_tool_content,
                session_id,
                &tc.id,
                scratch_root.as_deref(),
                spill_threshold,
            );
            if let Some((bytes, path)) = spilled {
                let _ = logger.append(serde_json::json!({
                    "type": "tool_output_spilled",
                    "sessionId": session_id,
                    "toolCallId": tc.id,
                    "toolName": tc.name,
                    "bytes": bytes,
                    "path": path.to_string_lossy(),
                }));
            }

            let sanitized_tool_content =
                sanitize_tool_delimiters(&tool_content, &open_tag, &close_tag);
            let tool_message_content =
                dedup_tool_content(&mut dedup_index, &messages, tc, &sanitized_tool_content);
            let tool_msg_idx = messages.len();
            messages.push(Message {
                role: "tool".into(),
                content: tool_message_content,
                tool_call_id: Some(tc.id.clone()),
                tool_calls: Vec::new(),
                reasoning_content: None,
            });
            turn_last_tool_idx = Some(tool_msg_idx);

            if let Some(data_url) = image_attachment {
                pending_image_attachments.push(data_url);
            }

            logger
                .append(serde_json::json!({
                    "type": "tool_result",
                    "turn": turns,
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "is_error": outcome.is_error,
                    "duration_ms": duration_ms,
                    "output": tool_content,
                }))
                .map_err(RunnerError::Io)?;

            // Anti-thrash signals: the per-file consecutive-error circuit
            // breaker and failed-call fuzzy-retry stagnation stop a stuck
            // retry loop with an actionable diagnostic instead of burning the
            // remaining turn budget.
            let outcome_is_error = outcome.is_error;
            let file_streak =
                loop_detector.record_file_error(&tc.name, &tc.arguments, outcome_is_error);
            let fuzzy_storm = loop_detector.record_failed_mutating_call(
                &tc.name,
                &tc.arguments,
                outcome_is_error,
            );
            if file_streak >= TOOL_ERROR_STREAK || fuzzy_storm {
                let file = extract_path(&tc.arguments).unwrap_or_else(|| "unknown".to_string());
                tracing::warn!(
                    session = %session_id,
                    turn = turns,
                    tool = %tc.name,
                    file = %file,
                    "per-file circuit breaker tripped"
                );
                let _ = logger.append(serde_json::json!({
                    "type": "file_error_breaker",
                    "turn": turns,
                    "tool": tc.name,
                    "file": file,
                }));
                await_pending_save(&mut pending_save).await;
                let reason = if fuzzy_storm && file_streak < TOOL_ERROR_STREAK {
                    format!(
                        "{TOOL_ERROR_STREAK} consecutive failing near-identical `{}` calls \
                         detected (mutated retry storm); stopped to avoid burning the turn \
                         budget on retries",
                        tc.name
                    )
                } else {
                    format!(
                        "{TOOL_ERROR_STREAK} consecutive `{}` errors on `{file}`; stopped \
                         with the file's error streak intact for diagnosis",
                        tc.name
                    )
                };
                return Err(RunnerError::AntiThrashBreak { reason });
            }

            match loop_detector.record(&tc.name, &tc.arguments) {
                LoopState::Ok => {}
                LoopState::Advisory => {
                    deferred_advisory = Some(if tc.name == "read_file" {
                        "[System: Read Advisory] You have repeated the exact same read on this coordinate \
multiple times. If you are facing contradictory requirements across files or an architectural \
impasse, state your findings and ask for alignment rather than continuing to re-read."
                            .to_string()
                    } else {
                        "[System: Loop Advisory] You have repeated the same action sequence multiple times in a \
                         row. Change your approach or synthesize your findings."
                            .to_string()
                    });
                }
                LoopState::LoopDetected => {
                    await_pending_save(&mut pending_save).await;
                    return Err(RunnerError::LoopDetected {
                        name: tc.name.clone(),
                    });
                }
            }
        }

        // Model-visible remaining-context budget: stamped ONCE per turn onto
        // the final tool result of this turn (after every tool result is
        // pushed). Prior messages are never touched, so the conversation KV
        // prefix stays byte-stable and cache-hot.
        if max_context > 0
            && let Some(note) = context_budget_note(
                in_flight_context_tokens(&messages, accounted_msgs, last_prompt_tokens),
                max_context,
            )
            && let Some(idx) = turn_last_tool_idx
            && let Some(last) = messages.get_mut(idx)
        {
            last.content.push('\n');
            last.content.push_str(&note);
        }

        // Phase 4: the explicit `finish` control-flow tool. The Phases 1→2→3
        // workspace calls above have all been executed and their `role: "tool"`
        // results appended in dispatch-index order *before* `finish` is
        // evaluated. `finish` itself was never dispatched to the executor
        // (partitioned out above) and never fed to the loop detector. We now
        // resolve it, appending its canned result(s) in dispatch-index order
        // so the turn ends on a clean `assistant(tool_calls)` +
        // `tool(results)` tail with no dangling, unanswered `tool_call`.
        if !phase4_finish.is_empty() {
            // Active-Background finish guard: an explicit `finish` while
            // background jobs are live is nudged (straggler listing) up to
            // `bash_bg_finish_nudges` times; the attempt after the last nudge
            // lands and the jobs detach.
            if bg_finish_max > 0 {
                let active = executor.active_background_jobs();
                if !active.is_empty() && bg_finish_nudges_used < bg_finish_max {
                    bg_finish_nudges_used += 1;
                    let _ = logger.append(serde_json::json!({
                        "type": "bg_finish_nudge",
                        "turn": turns,
                        "nudge": bg_finish_nudges_used,
                        "max": bg_finish_max,
                        "jobs": active.iter().map(|(id, cmd)| serde_json::json!({"job_id": id, "command": cmd})).collect::<Vec<_>>(),
                    }));
                    append_finish_results(
                        &mut messages,
                        logger,
                        turns,
                        &phase4_finish,
                        &bg_finish_nudge_text(&active, bg_finish_nudges_used, bg_finish_max),
                    );
                    persist_and_record_turn(options, session_id, &messages, &mut pending_save);
                    continue;
                }
            }

            // The last `finish` call carries the report; when its `summary`
            // is empty/malformed, fall back to the turn's own synthesis.
            let resolved_summary = phase4_finish
                .last()
                .and_then(|(_, tc)| extract_finish_summary(&tc.arguments))
                .or_else(|| {
                    let ct = completion_text(&completion);
                    if ct.trim().is_empty() { None } else { Some(ct) }
                });

            if unverified_code_edit && !has_bash && !verification_nudge_sent {
                // One-shot verification intercept: verifiable code changed this
                // turn without a `bash` verification command. Defer `finish`
                // with a tool result telling the model to verify first; set the
                // latch so the duplicate end-of-turn advisory (below) is
                // skipped.
                verification_nudge_sent = true;
                let _ = logger.append(serde_json::json!({
                    "type": "finish_deferred",
                    "turn": turns,
                    "reason": "unverified_code_edit",
                }));
                let defer_msg = match test_command {
                    Some(cmd) => format!(
                        "Finish deferred: verifiable code was modified without running the \
                         required verification command `{cmd}` via bash. Run `{cmd}` now \
                         (and confirm clean output), then call finish(summary)."
                    ),
                    None => "Finish deferred: verifiable code was modified without running \
                     verification via bash. Run verification now, then call finish(summary)."
                        .to_string(),
                };
                append_finish_results(&mut messages, logger, turns, &phase4_finish, &defer_msg);
                push_image_attachments(&mut messages, pending_image_attachments);
                persist_and_record_turn(options, session_id, &messages, &mut pending_save);
                continue;
            }

            if resolved_summary.is_none() && tool_activity && !empty_finish_rejected {
                // One-shot empty/malformed guard: reject the empty `finish`
                // once, asking for a non-empty grounded summary, then let the
                // model retry.
                empty_finish_rejected = true;
                let _ = logger.append(serde_json::json!({
                    "type": "finish_rejected",
                    "turn": turns,
                    "reason": "empty_summary",
                }));
                append_finish_results(
                    &mut messages,
                    logger,
                    turns,
                    &phase4_finish,
                    "Finish rejected: provide a non-empty grounded `summary` argument.",
                );
                push_image_attachments(&mut messages, pending_image_attachments);
                persist_and_record_turn(options, session_id, &messages, &mut pending_save);
                continue;
            }

            // Clean terminal completion: acknowledge `finish`, land the report
            // as the final text, and break *before* pushing trailing `user`
            // image attachments, loop advisories, or nudges so `messages.json`
            // ends on the clean `assistant(tool_calls)` + `tool(results)` tail.
            append_finish_results(
                &mut messages,
                logger,
                turns,
                &phase4_finish,
                "Task completed.",
            );
            final_text = resolve_final_report(&completion_text(&completion), resolved_summary);
            break;
        }

        push_image_attachments(&mut messages, pending_image_attachments);

        if let Some(advisory) = deferred_advisory {
            messages.push(msg("user", advisory));
        } else if unverified_code_edit && !has_bash && !verification_nudge_sent {
            // One-shot latch: set the instant the advisory is injected, so it
            // fires at most once per session even if the model keeps making
            // unverified code edits on subsequent turns.
            verification_nudge_sent = true;
            let _ = logger.append(serde_json::json!({
                "type": "verification_advisory",
                "turn": turns,
            }));
            messages.push(msg("user", verification_nudge_text(test_command)));
        }

        // End of turn: persist the sanitized history so a later dispatch can
        // resume it (subject to the 95% ceiling-aligned resume watermark on load).
        persist_and_record_turn(options, session_id, &messages, &mut pending_save);
    }

    // Record the final event.
    let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    logger
        .append(serde_json::json!({
            "type": "final",
            "turn": turns,
            "status": status,
            "final_text": final_text,
            "duration_ms": elapsed_ms,
        }))
        .map_err(RunnerError::Io)?;

    // Normal completion: persist the final sanitized history so a later dispatch
    // resumes from here. The outstanding background write (if any) is awaited
    // so the session is durable before `run_session` returns.
    if let Some(state) = options.and_then(|o| o.state.as_ref()) {
        let state = std::clone::Clone::clone(state);
        let session_id = session_id.to_string();
        let sanitized = prepare_persisted(&messages);
        if let Some(prior) = pending_save.take() {
            let _ = prior.await;
        }
        tokio::task::spawn_blocking(move || {
            write_persisted(&state, &session_id, &sanitized);
        })
        .await
        .map_err(|e| RunnerError::Io(std::io::Error::other(e)))?;
    } else {
        await_pending_save(&mut pending_save).await;
    }

    Ok(SessionResult {
        final_text,
        turns,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Completion, EngineError, Metrics};
    use crate::runner::ToolError;
    use crate::state::StateDir;
    use async_trait::async_trait;
    use std::collections::VecDeque;

    /// A scripted completion. `None` `prompt_tokens` leaves the in-flight
    /// token tracking on its `chars / 4` approximation.
    fn comp(content: &str, tool_calls: Vec<ToolCall>, prompt_tokens: Option<u64>) -> Completion {
        let finish = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        Completion {
            content: content.into(),
            reasoning_content: None,
            tool_calls,
            finish_reason: Some(finish.into()),
            metrics: Metrics {
                ttft_ms: None,
                total_ms: 1.0,
                tokens_per_sec: None,
                prompt_tokens,
                cached_tokens: None,
                completion_tokens: None,
                reasoning_tokens: None,
                ..Metrics::default()
            },
        }
    }

    fn tc(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall {
            index: 0,
            id: id.into(),
            name: name.into(),
            arguments: args.into(),
        }
    }

    fn tool_schema(name: &str) -> ToolSchema {
        ToolSchema {
            name: name.into(),
            description: format!("{name} tool"),
            parameters: serde_json::json!({"type": "object"}),
        }
    }

    /// One recorded `chat` call: the exact messages and tool schemas it was
    /// invoked with.
    #[derive(Default, Clone, Debug)]
    struct RecordedCall {
        messages: Vec<Message>,
        tools: Vec<ToolSchema>,
    }

    /// A scripted engine that records calls via a shared recorder.
    struct RecordingEngine {
        responses: tokio::sync::Mutex<VecDeque<Completion>>,
        calls: tokio::sync::Mutex<Vec<RecordedCall>>,
    }

    impl RecordingEngine {
        fn new(responses: Vec<Completion>) -> Self {
            Self {
                responses: tokio::sync::Mutex::new(responses.into()),
                calls: tokio::sync::Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl ChatEngine for RecordingEngine {
        async fn chat(
            &self,
            messages: &[Message],
            tools: &[ToolSchema],
            _stream: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.calls.lock().await.push(RecordedCall {
                messages: messages.to_vec(),
                tools: tools.to_vec(),
            });
            self.responses
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
        }
    }

    /// A mock executor that returns canned results in order. A result whose
    /// text starts with `"Error:"` is returned with `is_error` set, the way
    /// a real executor flags a failed call.
    struct MockExecutor {
        results: tokio::sync::Mutex<VecDeque<String>>,
    }

    #[async_trait]
    impl ToolExecutor for MockExecutor {
        async fn execute(&self, name: &str, _args: &str) -> Result<ToolOutcome, ToolError> {
            let text = self
                .results
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| ToolError::Execute {
                    name: name.to_string(),
                    message: "no scripted result".into(),
                })?;
            let is_error = text.starts_with("Error:");
            Ok(ToolOutcome { text, is_error })
        }
    }

    fn tmp_state() -> (StateDir, crate::platform::TempDirGuard) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor_sess_{n}"));
        let state = StateDir::new(guard.path().to_path_buf());
        let _ = state.ensure();
        (state, guard)
    }

    // (a) The ceiling synthesis turn passes the full tool schema list — the
    // tool prefix stays byte-identical to earlier turns (never `&[]`), so the
    // vLLM APC prompt prefix is preserved across the ceiling turn.
    #[tokio::test]
    async fn ceiling_turn_passes_tools_unchanged() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_a");
        let big_prompt = "x".repeat(3_700); // 925 content + 512 baseline > 950 (95% of 1000)
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "I have the core evidence. Let me run a final verification pass.",
                Vec::new(),
                Some(950),
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 1_000;
        options.compaction_precompute_lead_tokens = 0;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            &big_prompt,
            &[tool_schema("bash")],
            Some(&options),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");
        assert_eq!(
            res.final_text,
            "I have the core evidence. Let me run a final verification pass."
        );

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 1, "ceiling turn passes full tools");
        assert_eq!(calls[0].tools.len(), 1);
        assert_eq!(calls[0].tools[0].name, "bash");
        let events = logger.read_all();
        assert!(
            events.iter().any(|e| e["type"] == "context_ceiling"),
            "a context_ceiling event must be recorded: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (b) An announced-intent completion on a normal (non-ceiling) turn
    // completes cleanly without artificial string regex stalls.
    #[tokio::test]
    async fn announcement_does_not_stall_or_inject_nudges() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_b");
        let text = "I have the core evidence. Now let me run a final verification pass.";
        let engine = Arc::new(RecordingEngine::new(vec![comp(text, Vec::new(), None)]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.final_text, text);
        assert_eq!(res.turns, 1);

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (c) A duplicate byte-identical `read_file` result compresses the new
    // (tail) tool message into a compact pointer, while the first turn's
    // message content stays untouched.
    #[tokio::test]
    async fn duplicate_byte_identical_read_compresses_tail_only() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_c");
        let big = "x".repeat(300); // > 256 bytes
        let args = r#"{"path":"f.txt"}"#;
        let engine = Arc::new(RecordingEngine::new(vec![
            comp("", vec![tc("c1", "read_file", args)], None),
            comp("", vec![tc("c2", "read_file", args)], None),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec![big.clone(), big.clone()].into()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 3);
        // First read: full content.
        let first_result = calls[1]
            .messages
            .iter()
            .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("c1"))
            .expect("first tool result");
        assert_eq!(
            first_result.content, big,
            "first read must stay full-content"
        );
        // Second (tail) read: compressed to the pointer (the KV prefix keeps
        // the full first result, so only the new tail is deduplicated).
        let second_result = calls[2]
            .messages
            .iter()
            .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("c2"))
            .expect("second tool result");
        assert!(
            second_result
                .content
                .contains("[Unchanged: byte-identical to prior `read_file`"),
            "second identical read must be compressed, got: {}",
            second_result.content
        );
        assert!(
            !second_result.content.contains("bytes)"),
            "dedup pointer must not emit byte-count noise, got: {}",
            second_result.content
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // The model-visible remaining-context budget note lands on the newest
    // tool result of each turn; prior tool results keep their exact bytes
    // (append-only, so the KV prefix stays cache-hot), and a session without
    // a known `max_context` never carries the note.
    #[tokio::test]
    async fn budget_footer_appends_to_newest_tool_result_only() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_budget");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "",
                vec![tc("c1", "read_file", "{\"path\":\"a.txt\"}")],
                None,
            ),
            comp(
                "",
                vec![tc("c2", "read_file", "{\"path\":\"b.txt\"}")],
                None,
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec!["first".to_string(), "second".to_string()].into(),
            ),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 10_000;
        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file")],
            Some(&options),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");
        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 3);
        // The footer is stamped on each turn's newest tool result and is NEVER
        // rewritten afterwards: the turn-1 result keeps the single note it was
        // appended with while it was the newest, so every prior message stays
        // byte-identical across later turns (append-only KV prefix).
        let first = calls[1]
            .messages
            .iter()
            .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("c1"))
            .expect("first tool result visible on turn 2");
        assert_eq!(
            first.content, "first\n[context: ~532/10000 tokens (94% remaining)]",
            "turn-1 result must keep exactly the note stamped when it was newest"
        );
        // Turn 3's engine call sees the newest result carrying the note.
        let second = calls[2]
            .messages
            .iter()
            .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("c2"))
            .expect("second tool result visible on turn 3");
        assert!(
            second.content.contains("[context: ~") && second.content.contains("/10000 tokens"),
            "newest tool result must carry the budget note, got: {}",
            second.content
        );
        let _ = std::fs::remove_dir_all(state.root());
    }

    /// The budget note is inert without a known `max_context`.
    #[test]
    fn context_budget_note_requires_max_context() {
        assert_eq!(context_budget_note(100, 0), None);
        let note = context_budget_note(2_500, 10_000).unwrap();
        assert_eq!(note, "[context: ~2500/10000 tokens (75% remaining)]");
    }

    // One turn with TWO tool calls: the budget note is stamped exactly ONCE,
    // on the FINAL tool message of the turn — never once per call.
    #[tokio::test]
    async fn budget_note_stamped_once_on_final_tool_result_of_multi_call_turn() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_budget_multi");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "",
                vec![
                    tc("m1", "read_file", "{\"path\":\"a.txt\"}"),
                    tc("m2", "read_file", "{\"path\":\"b.txt\"}"),
                ],
                None,
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec!["first".to_string(), "second".to_string()].into(),
            ),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 10_000;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file")],
            Some(&options),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");

        let calls = engine.calls.lock().await;
        // The second engine call observes the whole turn-1 tail.
        let tail: Vec<_> = calls[1]
            .messages
            .iter()
            .filter(|m| m.role == "tool")
            .cloned()
            .collect();
        assert_eq!(tail.len(), 2);
        assert!(
            !tail[0].content.contains("[context:"),
            "only the final tool message of the turn carries the note, got: {}",
            tail[0].content
        );
        assert!(
            tail[1].content.starts_with("second\n[context: ~")
                && tail[1].content.contains("/10000 tokens"),
            "the final tool message must carry exactly one budget note, got: {}",
            tail[1].content
        );
        assert_eq!(
            tail[1].content.matches("[context:").count(),
            1,
            "exactly one note per turn: {}",
            tail[1].content
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // Cross-turn dedup with `max_context > 0`: the first read carries the
    // budget note; the identical re-read on a later turn must still
    // deduplicate (the note is stripped before comparison), not silently
    // defeat dedup because the stored bytes differ.
    #[tokio::test]
    async fn identical_reread_dedups_across_turns_despite_budget_note() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_budget_dedup");
        let big = "x".repeat(300); // > 256 bytes, dedup-eligible
        let args = r#"{"path":"f.txt"}"#;
        let engine = Arc::new(RecordingEngine::new(vec![
            comp("", vec![tc("d1", "read_file", args)], None),
            comp("", vec![tc("d2", "read_file", args)], None),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec![big.clone(), big.clone()].into()),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 10_000;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file")],
            Some(&options),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");

        let calls = engine.calls.lock().await;
        // Turn 1's stored result keeps its note (append-only bytes).
        let first = calls[1]
            .messages
            .iter()
            .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("d1"))
            .expect("first tool result");
        assert!(first.content.starts_with(&big));
        assert!(
            first.content.contains("[context: ~"),
            "first read carries the budget note: {}",
            first.content
        );
        // Turn 2's identical re-read must compress despite the first copy's
        // trailing note: dedup strips the footer before comparing.
        let second = calls[2]
            .messages
            .iter()
            .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("d2"))
            .expect("second tool result");
        assert!(
            second
                .content
                .contains("[Unchanged: byte-identical to prior `read_file`"),
            "identical re-read must dedup across turns with a budget note, got: {}",
            second.content
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // The footer strip is a precise structural match: unrelated trailing
    // bracket lines are never eaten, and a footerless message round-trips.
    #[test]
    fn strip_budget_footer_only_matches_exact_footer_shape() {
        let stamped = "body\n[context: ~532/10000 tokens (94% remaining)]";
        assert_eq!(strip_budget_footer(stamped), "body");
        assert_eq!(strip_budget_footer("body"), "body");
        // A near-miss footer (no `~` usage marker) is preserved verbatim.
        assert_eq!(
            strip_budget_footer("body\n[context: 532/10000]"),
            "body\n[context: 532/10000]"
        );
        // A trailing bracket line that is not a context footer survives.
        assert_eq!(strip_budget_footer("body\n[done]"), "body\n[done]");
    }

    // Tier-1 mask cooldown: once a mask pass runs (even one that masks
    // nothing — every eligible observation already masked), the anchor
    // advances, so the pass is not re-run every turn while the watermark is
    // exceeded. A session whose prompt tokens already sit above the 85%
    // mask watermark but below the 90% compaction watermark must keep looping
    // cleanly: the no-op mask pass advances the cooldown instead of spinning.
    #[tokio::test]
    async fn mask_cooldown_advances_without_maskable_observations() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_mask_cd");
        // Budget 10_000: mask watermark 8_500, compaction 9_000, ceiling
        // 9_500. The scripted engine reports 8_600 prompt tokens — above the
        // mask watermark (the Tier-1 pass fires and finds nothing maskable in
        // the tiny history) but below both higher gates, so the session runs
        // normally.
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "",
                vec![tc("k1", "read_file", "{\"path\":\"a.txt\"}")],
                Some(8_600),
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["tiny".to_string()].into()),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 10_000;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file")],
            Some(&options),
        )
        .await
        .unwrap();
        // No `observation_mask` events: nothing was maskable, and the empty
        // pass must not have wedged the loop.
        let events = logger.read_all();
        assert!(
            !events.iter().any(|e| e["type"] == "observation_mask"),
            "an empty mask pass must not emit an observation_mask event: {events:?}"
        );
        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "Done.");

        let _ = std::fs::remove_dir_all(state.root());
    }

    // Pure gate: only a *successful* source-code mutation by the three file
    // tools counts as verifiable. Errors, non-mutating tools, non-source
    // extensions, `.scratch` paths, and malformed args are all rejected.
    #[test]
    fn is_verifiable_code_mutation_gate() {
        // Error result: never verifiable.
        assert!(!is_verifiable_code_mutation(
            "edit_file",
            r#"{"path":"src/lib.rs"}"#,
            true
        ));
        // Non-mutating tool: never verifiable even on a .rs path.
        assert!(!is_verifiable_code_mutation(
            "bash",
            r#"{"cmd":"echo hi"}"#,
            false
        ));
        assert!(!is_verifiable_code_mutation(
            "read_file",
            r#"{"path":"src/lib.rs"}"#,
            false
        ));
        // Source-code mutation: verifiable.
        assert!(is_verifiable_code_mutation(
            "edit_file",
            r#"{"path":"src/lib.rs"}"#,
            false
        ));
        assert!(is_verifiable_code_mutation(
            "write_file",
            r#"{"path":"src/main.py"}"#,
            false
        ));
        assert!(is_verifiable_code_mutation(
            "ast_replace",
            r#"{"path":"pkg/index.ts","pattern":"x"}"#,
            false
        ));
        // Non-source extensions: not verifiable.
        for p in [
            "README.md",
            "notes.txt",
            "data.json",
            "config.toml",
            "flow.yaml",
            "flow.yml",
            "paper.tex",
            "index.html",
            "site.css",
            "Cargo.lock",
        ] {
            assert!(
                !is_verifiable_code_mutation("write_file", &format!("{{\"path\":\"{p}\"}}"), false),
                "{p} must not be verifiable"
            );
        }
        // Extensionless file: not verifiable.
        assert!(!is_verifiable_code_mutation(
            "write_file",
            r#"{"path":"Makefile"}"#,
            false
        ));
        // A `.scratch` segment disqualifies even a source extension.
        assert!(!is_verifiable_code_mutation(
            "write_file",
            r#"{"path":".scratch/foo.rs"}"#,
            false
        ));
        assert!(!is_verifiable_code_mutation(
            "write_file",
            r#"{"path":"deep/.scratch/x.rs"}"#,
            false
        ));
        // Malformed args: not verifiable.
        assert!(!is_verifiable_code_mutation("edit_file", "not-json", false));
        assert!(!is_verifiable_code_mutation(
            "edit_file",
            r#"{"foo":"bar"}"#,
            false
        ));
        // A `.scratch` segment disqualifies even when a source extension also
        // appears in another segment.
        assert!(!is_verifiable_code_mutation(
            "write_file",
            r#"{"path":".scratch/archive/keep.rs"}"#,
            false
        ));
        // A source extension (`.sh`) in a non-`.scratch` path is verifiable.
        assert!(is_verifiable_code_mutation(
            "write_file",
            r#"{"path":"src/verifier.sh"}"#,
            false
        ));
    }

    // (A) Loop-proof refusal: the agent edits source, tries to stop; the
    // verification advisory fires at the end of the edit turn; the agent replies with text
    // and the session terminates immediately on that reply. `turns` is 2 (edit turn + final answer).
    #[tokio::test]
    async fn verification_nudge_fires_once_and_session_terminates() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_va");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Editing the module.",
                vec![tc(
                    "e1",
                    "edit_file",
                    r#"{"path":"src/lib.rs","content":"fn x(){}"}"#,
                )],
                None,
            ),
            comp("Applied the change.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string()].into()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file"), tool_schema("bash")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(
            res.final_text, "Applied the change.",
            "session must terminate on the reply"
        );
        assert_eq!(
            res.turns, 2,
            "turn 1 (edit) + turn 2 (final answer) — no extra turns (never loops)"
        );
        assert_eq!(res.status, "completed");

        let events = logger.read_all();
        let advisory_count = events
            .iter()
            .filter(|e| e["type"] == "verification_advisory")
            .count();
        assert_eq!(
            advisory_count, 1,
            "the verification advisory must fire once at turn end: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (A2) With a dispatch-supplied `test_command`, an unrelated `bash` call
    // does NOT disarm the verification latch, and the end-of-turn nudge names
    // the exact command.
    #[tokio::test]
    async fn test_command_latch_requires_exact_verification_command() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_tc_latch");
        // Turn 1: verifiable code edit. Turn 2: an unrelated bash call
        // (does NOT verify). The nudge must fire at the end of turn 2 naming
        // the exact command.
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Editing the module.",
                vec![tc(
                    "e1",
                    "edit_file",
                    r#"{"path":"src/lib.rs","content":"fn x(){}"}"#,
                )],
                None,
            ),
            comp(
                "Ran something unrelated.",
                vec![tc("b1", "bash", r#"{"command":"echo hi"}"#)],
                None,
            ),
            comp("Applied the change.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string(), "hi".to_string()].into()),
        };

        let mut options = SessionOptions::with_state(state.clone());
        options.test_command = Some("cargo test --lib".to_string());

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file"), tool_schema("bash")],
            Some(&options),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");

        let events = logger.read_all();
        let advisory_count = events
            .iter()
            .filter(|e| e["type"] == "verification_advisory")
            .count();
        assert_eq!(
            advisory_count, 1,
            "an unrelated bash call must NOT disarm the latch: {events:?}"
        );
        // The injected nudge names the exact required command.
        let calls = engine.calls.lock().await;
        let nudge = calls
            .iter()
            .flat_map(|c| c.messages.iter())
            .find(|m| m.content.contains("[System: Code modified"))
            .expect("a verification nudge must be injected");
        assert!(
            nudge.content.contains("cargo test --lib"),
            "the nudge must name the exact test_command: {}",
            nudge.content
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (A3) Running the exact `test_command` via bash disarms the latch: no
    // verification advisory fires.
    #[tokio::test]
    async fn running_the_exact_test_command_disarms_the_latch() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_tc_ok");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Editing the module.",
                vec![tc(
                    "e1",
                    "edit_file",
                    r#"{"path":"src/lib.rs","content":"fn x(){}"}"#,
                )],
                None,
            ),
            comp(
                "Verified.",
                vec![tc("b1", "bash", r#"{"command":"cargo test --lib"}"#)],
                None,
            ),
            comp("Applied the change.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string(), "test ok".to_string()].into()),
        };

        let mut options = SessionOptions::with_state(state.clone());
        options.test_command = Some("cargo test --lib".to_string());

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file"), tool_schema("bash")],
            Some(&options),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");

        // The advisory fires once at the end of the *edit* turn (before any
        // verification has had a chance to run — the nudge is what prompts
        // the model to run the command). What must NOT happen is a *second*
        // advisory after the exact `test_command` ran: the latch is disarmed.
        let events = logger.read_all();
        let advisory_count = events
            .iter()
            .filter(|e| e["type"] == "verification_advisory")
            .count();
        assert_eq!(
            advisory_count, 1,
            "the edit-turn nudge fires once; running the exact test_command \
             must not re-arm it: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (B) Non-code edits are ignored: editing a `.md`, `.toml`, and a
    // `.scratch/*.rs` file never arms the verification gate, so stopping after
    // them produces zero nudges.
    #[tokio::test]
    async fn non_code_edits_do_not_trigger_verification_nudge() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_vb");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Updating docs and scratch.",
                vec![
                    tc("m1", "write_file", r#"{"path":"README.md","content":"hi"}"#),
                    tc("m2", "edit_file", r#"{"path":"Cargo.toml","content":"x"}"#),
                    tc(
                        "m3",
                        "write_file",
                        r#"{"path":".scratch/foo.rs","content":"x"}"#,
                    ),
                ],
                None,
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec!["ok".to_string(), "ok".to_string(), "ok".to_string()].into(),
            ),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("write_file"), tool_schema("edit_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.final_text, "Done.");
        assert_eq!(res.turns, 2);
        let events = logger.read_all();
        let advisory_count = events
            .iter()
            .filter(|e| e["type"] == "verification_advisory")
            .count();
        assert_eq!(
            advisory_count, 0,
            "non-code edits must never trigger the advisory: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (C) A *failed* code edit is ignored: the tool returns `Error: ...`, so no
    // mutation actually occurred and the nudge does not fire.
    #[tokio::test]
    async fn failed_code_edit_does_not_trigger_verification_nudge() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_vc");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Editing the module.",
                vec![tc(
                    "e1",
                    "edit_file",
                    r#"{"path":"src/lib.rs","content":"x"}"#,
                )],
                None,
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec!["Error: Target content not found".to_string()].into(),
            ),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.final_text, "Done.");
        assert_eq!(res.turns, 2);
        let events = logger.read_all();
        let advisory_count = events
            .iter()
            .filter(|e| e["type"] == "verification_advisory")
            .count();
        assert_eq!(
            advisory_count, 0,
            "a failed edit must not trigger the advisory: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (D) A code edit followed by a `bash` command in the batch clears the
    // unverified flag, so no advisory fires.
    #[tokio::test]
    async fn code_edit_then_bash_clears_verification_flag() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_vd");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Editing the module and checking.",
                vec![
                    tc("e1", "edit_file", r#"{"path":"src/lib.rs","content":"x"}"#),
                    tc("b1", "bash", r#"{"command":"cargo check"}"#),
                ],
                None,
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string(), "ok".to_string()].into()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file"), tool_schema("bash")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.final_text, "Done.");
        assert_eq!(res.turns, 2);
        let events = logger.read_all();
        let advisory_count = events
            .iter()
            .filter(|e| e["type"] == "verification_advisory")
            .count();
        assert_eq!(
            advisory_count, 0,
            "a post-edit bash command clears the flag: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (E) One-shot latch: two consecutive code-edit turns with no `bash`
    // between them. The verification advisory is injected on the first edit
    // turn only (`advisory_count == 1`) — the one-shot latch must prevent it
    // from re-firing at the end of the second edit turn, which would loop
    // the session on repeated identical nudges.
    #[tokio::test]
    async fn consecutive_unverified_code_edits_advisory_fires_exactly_once() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_ve");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Editing the module.",
                vec![tc(
                    "e1",
                    "edit_file",
                    r#"{"path":"src/lib.rs","content":"fn x(){}"}"#,
                )],
                None,
            ),
            comp(
                "Editing again.",
                vec![tc(
                    "e2",
                    "edit_file",
                    r#"{"path":"src/lib.rs","content":"fn y(){}"}"#,
                )],
                None,
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string(), "ok".to_string()].into()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file"), tool_schema("bash")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.final_text, "Done.");
        assert_eq!(
            res.turns, 3,
            "turn 1 (edit) + turn 2 (edit) + turn 3 (final answer) — no extra turns"
        );
        assert_eq!(res.status, "completed");

        let events = logger.read_all();
        let advisory_count = events
            .iter()
            .filter(|e| e["type"] == "verification_advisory")
            .count();
        assert_eq!(
            advisory_count, 1,
            "the verification advisory must fire exactly once across two consecutive \
             unverified edit turns: {events:?}"
        );

        // The advisory message must be present in the history seen on the
        // second edit turn (turn 2) and on the final turn (turn 3).
        let calls = engine.calls.lock().await;
        let advisory_marker = "[System: Code modified without verification";
        assert!(
            !calls[0]
                .messages
                .iter()
                .any(|m| m.content.contains(advisory_marker)),
            "first edit turn must not already carry the advisory"
        );
        assert!(
            calls[1]
                .messages
                .iter()
                .any(|m| m.content.contains(advisory_marker)),
            "the advisory must be injected at the end of the first edit turn"
        );
        assert!(
            calls[2]
                .messages
                .iter()
                .any(|m| m.content.contains(advisory_marker)),
            "the advisory must remain in context on the final turn"
        );
        assert_eq!(
            calls[2]
                .messages
                .iter()
                .filter(|m| m.content.contains(advisory_marker))
                .count(),
            1,
            "the advisory message must not be duplicated into the history"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (1) The explicit `finish` control-flow tool terminates the session in a
    // single turn: it is never dispatched to the executor (no workspace side
    // effect) and its non-empty `summary` argument becomes the final report.
    // Anti-thrash breaker (unit level): a mutated retry storm — four
    // near-identical failing `edit_file` calls against the same file — trips
    // the per-file circuit breaker and lands the session on
    // `AntiThrashBreak`, naming the file and the streak.
    #[tokio::test]
    async fn mutated_retry_storm_trips_anti_thrash_break() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_thrash_storm");
        let base =
            "fn handle_cli(args: Vec<String>) -> Result<(), CliError> { parse(args)?; run() }";
        let mut responses = Vec::new();
        for i in 1..=4 {
            responses.push(comp(
                "",
                vec![tc(
                    &format!("s{i}"),
                    "edit_file",
                    &format!(
                        r#"{{"path":"src/patch_cli.py","content":"{base} // patch number {i}"}}"#
                    ),
                )],
                None,
            ));
        }
        responses.push(comp("never reached", Vec::new(), None));
        let engine = Arc::new(RecordingEngine::new(responses));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        // Every attempt errors: the executor runs out of scripted results.
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::<String>::new()),
        };
        let err = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .expect_err("retry storm must break the session");
        match err {
            RunnerError::AntiThrashBreak { reason } => {
                assert!(
                    reason.contains("patch_cli.py"),
                    "reason names the file: {reason}"
                );
                assert!(reason.contains('4'), "reason names the streak: {reason}");
            }
            other => panic!("expected AntiThrashBreak, got {other:?}"),
        }
        let events = logger.read_all();
        assert_eq!(
            events
                .iter()
                .filter(|e| e["type"] == "file_error_breaker")
                .count(),
            1,
            "exactly one breaker event: {events:?}"
        );
        // Durability holds: the session history is on disk before the error.
        let path = state
            .sessions()
            .join("sess_thrash_storm")
            .join("messages.json");
        assert!(
            path.exists(),
            "history persisted before the break: {path:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // Anti-thrash breaker (unit level): four consecutive failing edits on the
    // same file trip the per-file circuit breaker with a diagnostic naming the
    // file and the streak.
    #[tokio::test]
    async fn same_file_error_streak_trips_file_circuit_breaker() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_thrash_file");
        let args = r#"{"path":"src/broken.py","content":"x"}"#;
        let engine = Arc::new(RecordingEngine::new(vec![
            comp("", vec![tc("f1", "edit_file", args)], None),
            comp("", vec![tc("f2", "edit_file", args)], None),
            comp("", vec![tc("f3", "edit_file", args)], None),
            comp("", vec![tc("f4", "edit_file", args)], None),
            comp("never reached", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::<String>::new()),
        };
        let err = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("edit_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .expect_err("error streak must break the session");
        match err {
            RunnerError::AntiThrashBreak { reason } => {
                assert!(
                    reason.contains("broken.py"),
                    "reason names the file: {reason}"
                );
                assert!(reason.contains('4'), "reason names the streak: {reason}");
            }
            other => panic!("expected AntiThrashBreak, got {other:?}"),
        }
        let events = logger.read_all();
        let breaker: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "file_error_breaker")
            .collect();
        assert_eq!(breaker.len(), 1, "exactly one breaker event: {events:?}");
        assert_eq!(breaker[0]["file"].as_str(), Some("src/broken.py"));

        let _ = std::fs::remove_dir_all(state.root());
    }

    // Healthy interleaving never false-triggers: distinct sequential edits to
    // different files, repeated distinct reads, and a run of near-identical
    // *successful* bash calls all complete normally — neither anti-thrash
    // signal fires on healthy work.
    #[tokio::test]
    async fn healthy_distinct_work_never_trips_anti_thrash() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_thrash_healthy");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp("", vec![tc("h1", "read_file", r#"{"path":"a.rs"}"#)], None),
            comp(
                "",
                vec![tc(
                    "h2",
                    "edit_file",
                    r#"{"path":"a.rs","content":"fn a(){}"}"#,
                )],
                None,
            ),
            comp("", vec![tc("h3", "read_file", r#"{"path":"a.rs"}"#)], None),
            comp(
                "",
                vec![tc(
                    "h4",
                    "edit_file",
                    r#"{"path":"b.rs","content":"fn b(){}"}"#,
                )],
                None,
            ),
            comp(
                "",
                vec![tc(
                    "h5",
                    "edit_file",
                    r#"{"path":"c.rs","content":"fn c(){}"}"#,
                )],
                None,
            ),
            comp(
                "",
                vec![tc(
                    "h6",
                    "bash",
                    r#"{"command":"cargo test --lib runner::"}"#,
                )],
                None,
            ),
            comp(
                "",
                vec![tc(
                    "h7",
                    "bash",
                    r#"{"command":"cargo test --lib runner::"}"#,
                )],
                None,
            ),
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec![
                    "A".to_string(),
                    "ok".into(),
                    "A".into(),
                    "ok".into(),
                    "ok".into(),
                    "test result: ok".into(),
                    "test result: ok".into(),
                ]
                .into(),
            ),
        };
        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file"), tool_schema("edit_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .expect("healthy work must not trip any anti-thrash signal");
        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "Done.");
        let events = logger.read_all();
        assert!(
            !events.iter().any(|e| e["type"] == "fuzzy_retry_stagnation"
                || e["type"] == "file_error_breaker"),
            "no anti-thrash event on healthy work: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn finish_tool_terminates_session_with_summary() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_1");
        let engine = Arc::new(RecordingEngine::new(vec![comp(
            "Full grounded report with evidence.",
            vec![tc(
                "f1",
                FINISH_TOOL_NAME,
                r#"{"summary":"All work done and verified."}"#,
            )],
            None,
        )]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        // The sibling assistant `content` carries the full grounded report;
        // the `finish(summary)` condenses it, so both halves survive: the
        // report first, then the summary — nothing is dropped or duplicated.
        assert_eq!(
            res.final_text,
            "Full grounded report with evidence.\n\n---\n\nAll work done and verified.",
            "the sibling content and the finish summary both land in the report"
        );
        assert_eq!(res.turns, 1);

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 1, "the session must land on the `finish` turn");

        // `finish` is a control-flow tool: the executor must never run it, so
        // no scripted workspace result is consumed and no other call is made.
        let events = logger.read_all();
        assert!(
            events.iter().any(|e| {
                e["type"] == "tool_result"
                    && e["tool_call_id"] == "f1"
                    && e["output"] == "Task completed."
            }),
            "the `finish` call must be acknowledged with a canned result: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (2) A `finish` call with an empty / malformed `summary` (after real
    // prior tool activity) is rejected — a non-empty-summary request is
    // appended as the `finish` tool result — and the session continues rather
    // than terminating.
    #[tokio::test]
    async fn empty_tool_call_with_explicit_finish_nudges_and_continues() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_2");
        let engine = Arc::new(RecordingEngine::new(vec![
            // Real tool activity first: `tool_activity` becomes true, which is
            // the precondition for the empty-`finish` rejection guard.
            comp("", vec![tc("b1", "bash", r#"{"command":"echo hi"}"#)], None),
            comp(
                "",
                vec![tc("f1", FINISH_TOOL_NAME, r#"{"summary":""}"#)],
                None,
            ),
            comp(
                "",
                vec![tc("f2", FINISH_TOOL_NAME, r#"{"summary":"Done now."}"#)],
                None,
            ),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string()].into()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(
            res.final_text, "Done now.",
            "the retried non-empty summary wins"
        );
        assert_eq!(
            res.turns, 3,
            "turn 1 (bash) + turn 2 (empty finish, rejected) + turn 3 (good finish)"
        );

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 3);
        // The rejection result must be in context on the retry turn.
        assert!(
            calls[2]
                .messages
                .iter()
                .any(|m| m.content.contains("provide a non-empty grounded")),
            "the retry turn must carry the rejection tool result: {calls:?}"
        );
        // One-shot latch: exactly one `finish_rejected` event across the run.
        let events = logger.read_all();
        let rejected = events
            .iter()
            .filter(|e| e["type"] == "finish_rejected")
            .count();
        assert_eq!(
            rejected, 1,
            "the empty-`finish` rejection must fire exactly once: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (3) A model that answers every turn with plain text (no tool calls, no
    // `finish`) gets nudged at most `MAX_NO_TOOL_NUDGES` times before the
    // session lands — it can never loop on repeated nudges.
    #[tokio::test]
    async fn empty_tool_call_nudge_is_bounded_and_terminates() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_3");
        // Three plain-text answers with no tool calls. `prompt_tokens` stays
        // well under the 95% in-flight ceiling (950 of 1000), so the nudge
        // path — not the ceiling — governs termination.
        let engine = Arc::new(RecordingEngine::new(vec![
            comp("Still working on it…", Vec::new(), Some(100)),
            comp("Still working on it…", Vec::new(), Some(100)),
            comp("Okay, I am done.", Vec::new(), Some(100)),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 1_000; // 95% ceiling = 950 > 100, so it never trips
        options.compaction_precompute_lead_tokens = 0;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&options),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(
            res.final_text, "Okay, I am done.",
            "lands on the third plain turn"
        );
        assert_eq!(
            res.turns, 3,
            "turn 1 (nudge 1) + turn 2 (nudge 2) + turn 3 (land) — bounded, never loops"
        );

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 3);
        let events = logger.read_all();
        let nudges = events
            .iter()
            .filter(|e| e["type"] == "no_tool_nudge")
            .count();
        assert_eq!(
            nudges, 2,
            "at most `MAX_NO_TOOL_NUDGES` (2) nudges, then the session lands: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (4) A `finish` issued on the same turn as an unverified code edit is
    // deferred once (verification nudge). After the model runs `bash` and
    // retries `finish`, the session completes.
    #[tokio::test]
    async fn finish_after_unverified_edit_defers_once_then_completes_after_bash() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_4");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "Editing then stopping.",
                vec![
                    tc(
                        "e1",
                        "edit_file",
                        r#"{"path":"src/lib.rs","content":"fn x(){}"}"#,
                    ),
                    tc("f1", FINISH_TOOL_NAME, r#"{"summary":"Done."}"#),
                ],
                None,
            ),
            comp(
                "Verifying then stopping.",
                vec![
                    tc("b1", "bash", r#"{"command":"cargo check"}"#),
                    tc(
                        "f2",
                        FINISH_TOOL_NAME,
                        r#"{"summary":"Verified and done."}"#,
                    ),
                ],
                None,
            ),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string(), "ok".to_string()].into()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[
                tool_schema("edit_file"),
                tool_schema("bash"),
                tool_schema(FINISH_TOOL_NAME),
            ],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(
            res.final_text, "Verifying then stopping.\n\n---\n\nVerified and done.",
            "the sibling content and the post-bash retry `finish` summary both land"
        );
        assert_eq!(res.turns, 2);

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 2);
        // The deferred `finish` on turn 1 must not land the session: the retry
        // turn carries the deferral tool result.
        assert!(
            calls[1]
                .messages
                .iter()
                .any(|m| m.content.contains("Run verification now")),
            "the retry turn must carry the deferral tool result: {calls:?}"
        );
        let events = logger.read_all();
        let deferred = events
            .iter()
            .filter(|e| e["type"] == "finish_deferred")
            .count();
        assert_eq!(
            deferred, 1,
            "the verification intercept must fire exactly once: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (5) A single turn mixing a phase-1 read, a phase-2 write, a phase-3
    // bash, and a `finish` executes the workspace calls in phase order
    // (read → write → bash) and lands on the `finish` summary — all in one
    // turn, `finish` partitioned out of the executor entirely.
    #[tokio::test]
    async fn batched_phases_1_2_3_and_finish_execute_in_order() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_5");
        let engine = Arc::new(RecordingEngine::new(vec![comp(
            "",
            vec![
                tc("r1", "read_file", r#"{"path":"src/lib.rs"}"#),
                tc(
                    "w1",
                    "write_file",
                    r#"{"path":"src/lib.rs","content":"fn y(){}"}"#,
                ),
                tc("b1", "bash", r#"{"command":"cargo check"}"#),
                tc("f1", FINISH_TOOL_NAME, r#"{"summary":"All phases ran."}"#),
            ],
            None,
        )]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        // Phase order: phase 1 read → phase 2 write → phase 3 bash.
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec!["READ".to_string(), "WRITE".to_string(), "BASH".to_string()].into(),
            ),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[
                tool_schema("read_file"),
                tool_schema("write_file"),
                tool_schema("bash"),
                tool_schema(FINISH_TOOL_NAME),
            ],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "All phases ran.");
        assert_eq!(res.turns, 1, "all four calls resolve on a single turn");

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 1, "a single turn");
        drop(calls);

        // The `tool_result` ledger events are appended in dispatch-index
        // order, so their sequence proves the phase ordering (read → write →
        // bash) and that `finish` (last) carried the canned result rather than
        // a workspace side effect.
        let events = logger.read_all();
        let results: Vec<(&str, &str, &str)> = events
            .iter()
            .filter(|e| e["type"] == "tool_result")
            .map(|e| {
                (
                    e["tool_call_id"].as_str().unwrap_or(""),
                    e["name"].as_str().unwrap_or(""),
                    e["output"].as_str().unwrap_or(""),
                )
            })
            .collect();
        assert_eq!(
            results,
            vec![
                ("r1", "read_file", "READ"),
                ("w1", "write_file", "WRITE"),
                ("b1", "bash", "BASH"),
                ("f1", FINISH_TOOL_NAME, "Task completed."),
            ],
            "workspace phases run read → write → bash, `finish` last with a canned \
             result (never dispatched to the executor): {results:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (6) On the 95% in-flight ceiling turn the model still emits a `finish`
    // plus a workspace tool: no tool is executed, every `tool_call` is closed
    // with a well-formed `role: "tool"` result (no dangling call on resume),
    // the `finish` summary becomes the report, and the turn is not nudged.
    #[tokio::test]
    async fn context_ceiling_95_percent_with_finish_extracts_summary_and_closes_tool_calls() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_6");
        let big_prompt = "x".repeat(3_700); // 925 content + 512 baseline → triggers the 95% gate at max_context=1000
        let engine = Arc::new(RecordingEngine::new(vec![comp(
            "done",
            vec![
                tc("f1", FINISH_TOOL_NAME, r#"{"summary":"Ceiling report."}"#),
                tc("b1", "bash", r#"{"command":"cargo check"}"#),
            ],
            Some(950),
        )]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 1_000;
        options.compaction_precompute_lead_tokens = 0;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            &big_prompt,
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&options),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(
            res.final_text, "done\n\n---\n\nCeiling report.",
            "the ceiling turn keeps the sibling content alongside the finish summary"
        );
        assert_eq!(res.turns, 1);

        let calls = engine.calls.lock().await;
        assert_eq!(
            calls.len(),
            1,
            "the ceiling turn lands without another chat call"
        );

        // Every emitted `tool_call` must be answered by a `role: "tool"` result
        // so a resumed session carries no dangling, unanswered call.
        let events = logger.read_all();
        let finish_res = events
            .iter()
            .find(|e| e["type"] == "tool_result" && e["tool_call_id"] == "f1")
            .expect("the `finish` call must be closed");
        assert_eq!(finish_res["output"], "Task completed.");
        let bash_res = events
            .iter()
            .find(|e| e["type"] == "tool_result" && e["tool_call_id"] == "b1")
            .expect("the workspace `bash` call must be closed");
        assert_eq!(
            bash_res["output"],
            "Skipped: 95% working-context ceiling reached."
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (7) On the 95% in-flight ceiling turn the model answers with plain text
    // (no tool calls): the session lands immediately without injecting a
    // `no_tool_nudge` (the ceiling path bypasses the nudge).
    #[tokio::test]
    async fn context_ceiling_95_percent_with_plain_text_breaks_without_nudging() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_7");
        let big_prompt = "x".repeat(3_700);
        let engine = Arc::new(RecordingEngine::new(vec![comp(
            "Final synthesis.",
            Vec::new(),
            Some(950),
        )]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.max_context = 1_000;
        options.compaction_precompute_lead_tokens = 0;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            &big_prompt,
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&options),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "Final synthesis.");
        assert_eq!(res.turns, 1);

        let calls = engine.calls.lock().await;
        assert_eq!(
            calls.len(),
            1,
            "the plain-text ceiling turn must not trigger a nudge turn"
        );
        let events = logger.read_all();
        assert!(
            events.iter().any(|e| e["type"] == "context_ceiling"),
            "a context_ceiling event must be recorded: {events:?}"
        );
        assert!(
            !events.iter().any(|e| e["type"] == "no_tool_nudge"),
            "the ceiling turn must break without a `no_tool_nudge`: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (8) A `length` reasoning-ceiling turn in an explicit-`finish` session
    // runs the salvage path first (never nudged), and a `finish(summary)`
    // during salvage is adopted directly — no redundant empty-tools synthesis
    // call is made.
    #[tokio::test]
    async fn reasoning_ceiling_length_with_explicit_finish_runs_salvage_without_nudging() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_8");
        // Force the `length` finish reason on the ceiling turn.
        let mut ceiling = comp("partial thoughts", Vec::new(), None);
        ceiling.finish_reason = Some("length".into());
        let engine = Arc::new(RecordingEngine::new(vec![
            ceiling,
            comp(
                "",
                vec![tc(
                    "f1",
                    FINISH_TOOL_NAME,
                    r#"{"summary":"Salvaged finish report."}"#,
                )],
                None,
            ),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(
            res.status, "reasoning_budget_exhausted",
            "the honest ceiling status is preserved"
        );
        assert!(
            res.final_text.contains("Salvaged finish report."),
            "the `finish` summary adopted during salvage becomes the report: {}",
            res.final_text
        );

        let calls = engine.calls.lock().await;
        assert_eq!(
            calls.len(),
            2,
            "ceiling turn + one salvage call; a `finish` during salvage must skip the \
             redundant empty-tools synthesis (no third call): {calls:?}"
        );
        let events = logger.read_all();
        assert!(
            !events.iter().any(|e| e["type"] == "no_tool_nudge"),
            "the reasoning-ceiling path must salvage, never nudge: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (9) A degenerate empty final after real tool activity in an
    // explicit-`finish` session runs the (empty-final) salvage path before any
    // nudge, and the salvage retry's text becomes the report.
    #[tokio::test]
    async fn degenerate_empty_final_with_explicit_finish_runs_salvage_without_nudging() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_9");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "",
                vec![tc("b1", "bash", r#"{"command":"cargo check"}"#)],
                None,
            ),
            comp("", Vec::new(), None),
            comp("Degenerate salvage summary.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["ok".to_string()].into()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(
            res.final_text, "Degenerate salvage summary.",
            "the empty-final salvage retry text becomes the report"
        );
        assert_eq!(res.turns, 2);

        let calls = engine.calls.lock().await;
        assert_eq!(
            calls.len(),
            3,
            "tool turn + empty final + one salvage retry"
        );
        let events = logger.read_all();
        assert!(
            events.iter().any(|e| e["type"] == "salvage"),
            "a salvage event must be recorded: {events:?}"
        );
        assert!(
            !events.iter().any(|e| e["type"] == "no_tool_nudge"),
            "the degenerate path must salvage, never nudge: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    // (10) A persisted session that ended on a clean `assistant(tool_calls)` +
    // `tool(results)` `finish` tail resumes with a well-formed message list
    // (every assistant `tool_call` answered by a matching `role: "tool"`
    // result, alternating) and the resumed turn continues from there.
    #[tokio::test]
    async fn resumed_session_after_finish_preserves_valid_message_alternation() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_fin_10");

        // Seed a persisted history exactly as the Phase-4 `finish` path would
        // land it: a `finish` tool call closed by its canned `role: "tool"`
        // result, with no dangling unanswered call.
        let prior = vec![
            msg("user", "work"),
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tc("f1", FINISH_TOOL_NAME, r#"{"summary":"Prior done."}"#)],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "Task completed.".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("f1".into()),
                reasoning_content: None,
            },
        ];
        crate::runner::context::write_persisted(
            &state,
            logger.session_id(),
            &crate::runner::context::prepare_persisted(&prior),
        );

        // The resumed session immediately calls `finish` again (clean
        // termination) — one chat call. Its *pre-turn* message snapshot
        // includes the persisted history plus the new user prompt, which is
        // what we validate for valid alternation.
        let engine = Arc::new(RecordingEngine::new(vec![comp(
            "",
            vec![tc(
                "f2",
                FINISH_TOOL_NAME,
                r#"{"summary":"More work done."}"#,
            )],
            None,
        )]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "more work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");
        assert_eq!(res.turns, 1, "the resumed session lands on its single turn");
        assert_eq!(res.final_text, "More work done.");

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 1, "one chat call on the resumed session");
        let msgs = &calls[0].messages;

        // The persisted `finish` tail must be replayed verbatim (system is
        // re-prepended, the `role: "tool"` result keeps its `tool_call_id`),
        // and the resumed turn's new user prompt is appended last.
        assert!(msgs.iter().any(|m| m.role == "system"));
        // The new user prompt is present (the session resumed, not rolled over).
        assert!(
            msgs.iter()
                .any(|m| m.role == "user" && m.content == "more work"),
            "the new user prompt must be present in the resumed context: {msgs:?}"
        );
        // The persisted finish tool call and its result must both be present.
        assert!(
            msgs.iter().any(|m| {
                m.role == "assistant" && m.tool_calls.iter().any(|t| t.name == FINISH_TOOL_NAME)
            }),
            "the prior `finish` tool call must be replayed: {msgs:?}"
        );
        assert!(
            msgs.iter()
                .any(|m| { m.role == "tool" && m.tool_call_id.as_deref() == Some("f1") }),
            "the prior `finish` tool result (tool_call_id = f1) must be replayed: {msgs:?}"
        );

        // Every assistant message that carries `tool_calls` must be followed by
        // a `role: "tool"` message answering the first call — no dangling call.
        for (i, m) in msgs.iter().enumerate() {
            if m.role == "assistant" && !m.tool_calls.is_empty() {
                let first_id = m.tool_calls[0].id.clone();
                let answered = msgs.get(i + 1..).is_some_and(|tail| {
                    tail.iter().any(|r| {
                        r.role == "tool" && r.tool_call_id.as_deref() == Some(first_id.as_str())
                    })
                });
                assert!(
                    answered,
                    "assistant tool_call {first_id} at index {i} must be answered: {msgs:?}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn image_attachment_preserves_tool_adjacency_with_other_tool_and_finish() {
        // Case A: `[read_file(img), other_tool]` -> `assistant(tool_calls)` ->
        // `tool(img)` -> `tool(other_tool)` -> `user(image)`.
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_img_adj_other");
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "",
                vec![
                    tc("r1", "read_file", r#"{"path":"img.png"}"#),
                    tc("b1", "bash", r#"{"command":"echo ok"}"#),
                ],
                None,
            ),
            comp(
                "",
                vec![tc("f1", FINISH_TOOL_NAME, r#"{"summary":"Inspected."}"#)],
                None,
            ),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec![
                    "[IMAGE_ATTACHMENT:data:image/png;base64,iVBORw0KGgo=:path:img.png]\nLoaded image."
                        .to_string(),
                    "ok".to_string(),
                ]
                .into(),
            ),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "inspect",
            &[
                tool_schema("read_file"),
                tool_schema("bash"),
                tool_schema(FINISH_TOOL_NAME),
            ],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 2);
        let turn2_msgs = &calls[1].messages;
        let roles: Vec<&str> = turn2_msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            roles,
            vec!["system", "user", "assistant", "tool", "tool", "user"],
            "tool results must stay contiguous before trailing visual attachment: {turn2_msgs:?}"
        );
        assert_eq!(turn2_msgs[3].tool_call_id.as_deref(), Some("r1"));
        assert_eq!(turn2_msgs[4].tool_call_id.as_deref(), Some("b1"));
        assert!(
            turn2_msgs[5]
                .content
                .starts_with("[Visual Inspection Attachment: data:image/png;base64,"),
            "visual attachment must appear after all tool results: {:?}",
            turn2_msgs[5]
        );
        drop(calls);
        let _ = std::fs::remove_dir_all(state.root());

        // Case B: `[read_file(img), finish]` -> `assistant(tool_calls)` ->
        // `tool(img)` -> `tool(finish)` with no trailing `user(image)` message.
        let (state2, _guard) = tmp_state();
        let logger2 = EventLogger::new(&state2, "sess_img_adj_finish");
        let engine2 = Arc::new(RecordingEngine::new(vec![comp(
            "",
            vec![
                tc("r1", "read_file", r#"{"path":"img.png"}"#),
                tc("f1", FINISH_TOOL_NAME, r#"{"summary":"Done with image."}"#),
            ],
            None,
        )]));
        let engine2_handle: Arc<dyn ChatEngine> = engine2.clone();
        let executor2 = MockExecutor {
            results: tokio::sync::Mutex::new(
                vec![
                    "[IMAGE_ATTACHMENT:data:image/png;base64,iVBORw0KGgo=:path:img.png]\nLoaded image."
                        .to_string(),
                ]
                .into(),
            ),
        };

        let res2 = run_session(
            &engine2_handle,
            &executor2,
            &logger2,
            "sys",
            "inspect",
            &[tool_schema("read_file"), tool_schema(FINISH_TOOL_NAME)],
            Some(&SessionOptions::with_state(state2.clone())),
        )
        .await
        .unwrap();
        assert_eq!(res2.status, "completed");
        assert_eq!(res2.final_text, "Done with image.");

        let persisted = crate::runner::context::load_messages(&state2, logger2.session_id())
            .expect("persisted history must exist");
        let persisted_roles: Vec<&str> = persisted.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            persisted_roles,
            vec!["user", "assistant", "tool", "tool"],
            "terminal finish must omit trailing user image attachment: {persisted:?}"
        );
        assert_eq!(persisted[2].tool_call_id.as_deref(), Some("r1"));
        assert_eq!(persisted[3].tool_call_id.as_deref(), Some("f1"));

        let _ = std::fs::remove_dir_all(state2.root());
    }

    /// An executor with scripted tool results and a mutable list of live
    /// background jobs, exercising the Active-Background finish guard.
    struct JobsExecutor {
        results: tokio::sync::Mutex<VecDeque<String>>,
        jobs: std::sync::Arc<std::sync::Mutex<Vec<(String, String)>>>,
    }

    #[async_trait]
    impl ToolExecutor for JobsExecutor {
        async fn execute(&self, name: &str, _args: &str) -> Result<ToolOutcome, ToolError> {
            let text = self
                .results
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| ToolError::Execute {
                    name: name.to_string(),
                    message: "no scripted result".into(),
                })?;
            Ok(ToolOutcome::ok(text))
        }

        fn active_background_jobs(&self) -> Vec<(String, String)> {
            self.jobs.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
    }

    /// With live background jobs, three finish attempts are nudged (each nudge
    /// lists the active `(job_id, command)` pair); the fourth attempt lands.
    #[tokio::test]
    async fn bg_finish_guard_nudges_three_times_then_allows_finish() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_bgnudge");
        let finish_tc = |id: &str| tc(id, FINISH_TOOL_NAME, r#"{"summary":"All done."}"#);
        let engine = Arc::new(RecordingEngine::new(vec![
            comp("", vec![finish_tc("f1")], None),
            comp("", vec![finish_tc("f2")], None),
            comp("", vec![finish_tc("f3")], None),
            comp("", vec![finish_tc("f4")], None),
            comp("", vec![finish_tc("f5")], None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = JobsExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
            jobs: std::sync::Arc::new(std::sync::Mutex::new(vec![(
                "job-0".to_string(),
                "sleep 30".to_string(),
            )])),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.bash_bg_finish_nudges = 3;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&options),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "All done.");
        assert_eq!(
            res.turns, 4,
            "three nudged finish attempts plus the landing attempt"
        );

        let events = logger.read_all();
        let nudges: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "bg_finish_nudge")
            .collect();
        assert_eq!(nudges.len(), 3, "exactly three nudges fired: {events:?}");
        assert_eq!(nudges[0]["nudge"], 1);
        assert_eq!(nudges[0]["max"], 3);
        assert_eq!(nudges[0]["jobs"][0]["job_id"], "job-0");
        assert_eq!(nudges[0]["jobs"][0]["command"], "sleep 30");

        let calls = engine.calls.lock().await;
        assert_eq!(calls.len(), 4);
        assert!(
            calls[1]
                .messages
                .iter()
                .any(|m| m.content.contains("(job-0, sleep 30)")),
            "the nudge must list the active (job_id, command) pair: {:?}",
            calls[1].messages
        );
        assert!(
            calls[1]
                .messages
                .iter()
                .any(|m| m.content.contains("Nudge 1/3")),
            "the nudge must carry the nudge counter: {:?}",
            calls[1].messages
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    /// A scripted engine that answers every finish attempt while the jobs
    /// list is non-empty, then lands the final plain-text answer once the
    /// list is empty — mirroring a job that completes on its own mid-session.
    struct WatcherEngine {
        jobs: std::sync::Arc<std::sync::Mutex<Vec<(String, String)>>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl ChatEngine for WatcherEngine {
        async fn chat(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // Yield so concurrently-running watchers (the job-completion
            // simulation) get scheduled between turns.
            tokio::task::yield_now().await;
            let jobs_live = !self
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty();
            if jobs_live {
                Ok(comp(
                    "",
                    vec![tc(
                        &format!("w{n}"),
                        FINISH_TOOL_NAME,
                        r#"{"summary":"done"}"#,
                    )],
                    None,
                ))
            } else {
                Ok(comp("done", Vec::new(), None))
            }
        }
    }

    /// The background job completes on its own after the first nudge; the
    /// very next finish attempt then lands without further nudges — the
    /// guard re-checks liveness on every attempt.
    #[tokio::test]
    async fn bg_finish_guard_allows_finish_once_jobs_complete() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_bgdone");
        let jobs = std::sync::Arc::new(std::sync::Mutex::new(vec![(
            "job-0".to_string(),
            "sleep 30".to_string(),
        )]));
        let engine = Arc::new(WatcherEngine {
            jobs: std::sync::Arc::clone(&jobs),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = JobsExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
            jobs: std::sync::Arc::clone(&jobs),
        };
        // The job exits the moment the first nudge lands in the ledger, so
        // the next finish attempt observes a clean registry.
        let jobs_for_watcher = std::sync::Arc::clone(&jobs);
        let ledger = std::sync::Arc::new(logger.clone());
        let watcher = tokio::spawn(async move {
            loop {
                let nudged = ledger
                    .read_all()
                    .iter()
                    .any(|e| e["type"] == "bg_finish_nudge");
                if nudged {
                    jobs_for_watcher
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    return;
                }
                tokio::task::yield_now().await;
            }
        });

        let mut options = SessionOptions::with_state(state.clone());
        options.bash_bg_finish_nudges = 3;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&options),
        )
        .await
        .unwrap();
        watcher.await.unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "done");
        let events = logger.read_all();
        let nudges = events
            .iter()
            .filter(|e| e["type"] == "bg_finish_nudge")
            .count();
        assert_eq!(
            nudges, 1,
            "exactly one nudge before the job cleared, then a clean landing: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    /// Read-only `bash` calls route into the concurrent Phase-1 lane while
    /// mutating ones stay on the serialized Phase-3 barrier. Two read-only
    /// bash calls must execute concurrently: each arrival waits for the
    /// other, so a serialized dispatch deadlocks (caught by the test's
    /// watchdog) instead of passing.
    #[tokio::test]
    async fn readonly_bash_routes_to_concurrent_phase1_lane() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static ARRIVALS: AtomicUsize = AtomicUsize::new(0);

        struct OverlapMock {
            /// Held for the whole test: every bash call takes it, so two
            /// calls can only both complete when they overlap (concurrent
            /// Phase-1 dispatch). Serialized Phase-3 execution would still
            /// pass, but the arrival assertion below pins the lane routing.
            gate: tokio::sync::Mutex<()>,
        }

        #[async_trait]
        impl ToolExecutor for OverlapMock {
            async fn execute(&self, name: &str, _args: &str) -> Result<ToolOutcome, ToolError> {
                if name == "bash" {
                    ARRIVALS.fetch_add(1, Ordering::SeqCst);
                    let _guard = self.gate.lock().await;
                }
                Ok(ToolOutcome::ok("ok"))
            }
        }

        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_p1lane");
        // Turn 1: two read-only bash calls (Phase 1) plus one mutating bash
        // (`rm`, Phase 3). Turn 2: finish.
        let engine = Arc::new(RecordingEngine::new(vec![
            comp(
                "",
                vec![
                    tc("b1", "bash", r#"{"command":"git status"}"#),
                    tc("b2", "bash", r#"{"command":"ls -la"}"#),
                    tc("b3", "bash", r#"{"command":"rm -rf build"}"#),
                ],
                None,
            ),
            comp(
                "",
                vec![tc("f1", FINISH_TOOL_NAME, r#"{"summary":"done"}"#)],
                None,
            ),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = OverlapMock {
            gate: tokio::sync::Mutex::new(()),
        };

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .expect("the session must complete: concurrent Phase-1 dispatch unblocks the overlap wait");

        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "done");
        assert_eq!(
            ARRIVALS.load(Ordering::SeqCst),
            3,
            "all three bash calls must execute"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    /// `bash_bg_finish_nudges = 0` disables the guard: a finish with live
    /// background jobs lands immediately.
    /// The `dispatch` event persists the engine's `reasoning_content`
    /// verbatim (trimmed), the additive per-turn `turn_ms`, and every
    /// `tool_result` carries its own `duration_ms`.
    #[tokio::test]
    async fn dispatch_carries_reasoning_content_and_additive_timings() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_rat");
        let mut first = comp("", vec![tc("c1", "read_file", r#"{"path":"a.txt"}"#)], None);
        first.reasoning_content = Some("  deliberate then act  ".to_string());
        let engine = Arc::new(RecordingEngine::new(vec![
            first,
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["file-a".to_string()].into()),
        };
        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();
        assert_eq!(res.status, "completed");

        let events = logger.read_all();
        let dispatch = events
            .iter()
            .find(|e| e["type"] == "dispatch" && e["turn"] == serde_json::json!(1))
            .expect("first dispatch event");
        assert_eq!(
            dispatch["reasoning_content"],
            serde_json::json!("deliberate then act"),
            "the rationale is persisted trimmed"
        );
        assert!(
            dispatch["turn_ms"].is_number(),
            "every dispatch carries an additive per-turn turn_ms: {dispatch:?}"
        );
        // The final dispatch (no tool calls) carries no rationale value.
        let final_dispatch = events
            .iter()
            .rev()
            .find(|e| e["type"] == "dispatch")
            .expect("final dispatch event");
        assert!(
            final_dispatch["reasoning_content"].is_null(),
            "an empty rationale is omitted, never fabricated: {final_dispatch:?}"
        );
        let tool_result = events
            .iter()
            .find(|e| e["type"] == "tool_result" && e["tool_call_id"] == serde_json::json!("c1"))
            .expect("tool result event");
        assert!(
            tool_result["duration_ms"].is_number(),
            "every tool result carries its own duration_ms: {tool_result:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    /// A rationale longer than the char cap is trimmed and cut at the cap
    /// on a char boundary (never mid-codepoint), and the cut stays exact.
    #[tokio::test]
    async fn dispatch_reasoning_content_caps_at_char_cap_on_char_boundary() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_cap");
        // Cap + 1,000 three-byte chars: a byte-slice cap would split a codepoint.
        let rationale = "\u{4e2d}".repeat(REASONING_CONTENT_CHAR_CAP + 1_000);
        let mut c = comp("", vec![tc("c1", "read_file", r#"{"path":"a.txt"}"#)], None);
        c.reasoning_content = Some(rationale);
        let engine = Arc::new(RecordingEngine::new(vec![
            c,
            comp("Done.", Vec::new(), None),
        ]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = MockExecutor {
            results: tokio::sync::Mutex::new(vec!["file-a".to_string()].into()),
        };
        run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("read_file")],
            Some(&SessionOptions::with_state(state.clone())),
        )
        .await
        .unwrap();

        let events = logger.read_all();
        let dispatch = events
            .iter()
            .find(|e| e["type"] == "dispatch" && e["turn"] == serde_json::json!(1))
            .expect("dispatch event");
        let persisted = dispatch["reasoning_content"]
            .as_str()
            .expect("rationale persisted");
        assert_eq!(
            persisted.chars().count(),
            REASONING_CONTENT_CHAR_CAP,
            "the rationale is capped at exactly the char cap"
        );
        assert!(
            persisted.chars().all(|ch| ch == '\u{4e2d}'),
            "char-boundary-safe cut"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn bg_finish_guard_disabled_finishes_immediately() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "sess_bgoff");
        let engine = Arc::new(RecordingEngine::new(vec![comp(
            "",
            vec![tc("f1", FINISH_TOOL_NAME, r#"{"summary":"landed"}"#)],
            None,
        )]));
        let engine_handle: Arc<dyn ChatEngine> = engine.clone();
        let executor = JobsExecutor {
            results: tokio::sync::Mutex::new(VecDeque::new()),
            jobs: std::sync::Arc::new(std::sync::Mutex::new(vec![(
                "job-0".to_string(),
                "sleep 30".to_string(),
            )])),
        };
        let mut options = SessionOptions::with_state(state.clone());
        options.bash_bg_finish_nudges = 0;

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "work",
            &[tool_schema("bash"), tool_schema(FINISH_TOOL_NAME)],
            Some(&options),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(res.final_text, "landed");
        assert_eq!(res.turns, 1, "the guard must not nudge when disabled");
        let events = logger.read_all();
        assert!(
            !events.iter().any(|e| e["type"] == "bg_finish_nudge"),
            "no nudge event may fire when the guard is disabled: {events:?}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }
}
