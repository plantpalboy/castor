//! Salvage recovery pass when a model reaches its reasoning budget ceiling.

use std::fs;
use std::path::{Path, PathBuf};

use tracing::warn;

use crate::engine::{ChatOptions, Completion, Message, ToolSchema};
use crate::runner::events::EventLogger;
use crate::runner::messages::{completion_text, metrics_json, msg, strip_reasoning_tags};
use crate::runner::skeleton::spill_tool_output;
use crate::runner::{ChatEngine, RunnerError, SessionOptions, ToolExecutor, ToolOutcome};
use crate::tools::FINISH_TOOL_NAME;

/// Extract a trimmed, non-empty `summary` string from a `finish` tool call's
/// JSON `arguments`. Returns `None` when the arguments are malformed, the
/// `summary` field is absent or not a string, or it trims to empty. This is
/// the single source of truth shared by the session Phase-4 `finish` handler
/// and the reasoning-ceiling salvage path, so both agree on what counts as a
/// usable final report.
pub(crate) fn extract_finish_summary(arguments: &str) -> Option<String> {
    let value = serde_json::from_str::<serde_json::Value>(arguments).ok()?;
    let summary = value.get("summary")?.as_str()?.trim();
    if summary.is_empty() {
        None
    } else {
        Some(summary.to_string())
    }
}

pub(crate) const REASONING_CEILING_FINISH: &str = "length";

/// Explicit bounded `max_tokens` ceiling for the reasoning-ceiling salvage
/// call: salvage must never spin unboundedly, so every salvage
/// dispatch carries this hard cap instead of an uncapped request.
pub(crate) const SALVAGE_MAX_TOKENS: u32 = 2048;

pub(crate) const SALVAGE_PROMPT: &str = "[System: Salvage] Reasoning budget ceiling reached for this dispatch. \
    As an autonomous peer engineer, provide your collaborative status report: \
    (1) summarize the findings, conclusions, and implementations you have reached so far, \
    (2) present any data tables, metrics, or scratchpad artifacts produced, and \
    (3) identify remaining blockers, failing test coordinates, or open questions for the next slice. \
    You have full tools available if you need to inspect scratchpad outputs or verify test logs to ground your report.";

pub(crate) fn is_reasoning_ceiling(completion: &Completion) -> bool {
    completion.tool_calls.is_empty()
        && completion
            .finish_reason
            .as_deref()
            .is_some_and(|f| f == REASONING_CEILING_FINISH)
}

pub(crate) fn salvage_report_path(
    scratch_root: Option<&Path>,
    session_id: &str,
) -> Option<PathBuf> {
    let base = scratch_root?;
    Some(
        base.join(".scratch")
            .join(format!("salvage_{session_id}.md")),
    )
}

pub(crate) fn write_salvage_report(
    path: &Path,
    session_id: &str,
    turns: u32,
    body: &str,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let report = format!(
        "# Salvage report — session `{session_id}`\n\n\
         - **status:** `reasoning_budget_exhausted`\n\
         - **turns consumed:** {turns}\n\n\
         The model reached its reasoning ceiling before completing the task. The \
         conversation history is preserved in the session event ledger; the plain-text \
         summary below was extracted in a single non-coercive salvage turn (streaming, \
         session effort preserved for KV-cache prefix invariance, bounded completion \
         cap).\n\n---\n\n{body}\n"
    );
    fs::write(path, report)
}

/// Outcome of a salvage pass: the resulting final text and session status.
#[derive(Debug, Clone)]
pub(crate) struct SalvageOutcome {
    pub final_text: String,
    pub status: String,
}

/// Wall-clock ceiling (seconds) for a single salvage dispatch. When the
/// session carries a `turn_timeout_secs`, that value bounds the salvage call;
/// otherwise this default applies so a hung salvage can never freeze the
/// terminal pass indefinitely.
pub(crate) const SALVAGE_TIMEOUT_SECS: u64 = 120;

/// One bounded salvage dispatch: streaming (`stream: true`) with an explicit
/// `max_tokens` cap and a wall-clock timeout, preserving the exact active
/// session `reasoning_effort` so the KV-cache prefix stays valid.
/// Never downgrades `effort` — a mid-session effort change mutates the
/// token-0 chat-template headers and invalidates the entire cached prefix.
async fn bounded_salvage_call(
    engine: &dyn ChatEngine,
    messages: &[Message],
    tools: &[ToolSchema],
    effort: Option<&str>,
    options: ChatOptions,
    turn_timeout_secs: Option<u64>,
) -> Result<Completion, crate::engine::EngineError> {
    let timeout_secs = turn_timeout_secs
        .filter(|&s| s > 0)
        .unwrap_or(SALVAGE_TIMEOUT_SECS);
    let call = engine.chat_with_options(messages, tools, true, effort, options);
    match tokio::time::timeout(std::time::Duration::from_secs(timeout_secs), call).await {
        Ok(result) => result,
        Err(_elapsed) => {
            warn!(
                timeout_secs = timeout_secs,
                "salvage dispatch stalled on wall-clock timeout"
            );
            Err(crate::engine::EngineError::Http {
                status: 408,
                body: format!("Salvage dispatch timed out after {timeout_secs}s"),
            })
        }
    }
}

/// Executes the deliberation-ceiling salvage pass when the model stopped at its
/// reasoning ceiling on a non-tool turn.
///
/// Preserves accumulated conversation history intact, empowers the peer
/// engineer with full tools to inspect scratchpads or verify test outputs,
/// logs all salvage events, optionally persists a `.scratch/salvage_<session_id>.md`
/// report, and returns the honest `reasoning_budget_exhausted` outcome.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_reasoning_ceiling_salvage(
    engine: &dyn ChatEngine,
    executor: &dyn ToolExecutor,
    logger: &EventLogger,
    messages: &mut Vec<Message>,
    tools: &[ToolSchema],
    effort: Option<&str>,
    turns: u32,
    options: Option<&SessionOptions>,
    session_id: &str,
) -> SalvageOutcome {
    let status = "reasoning_budget_exhausted".to_string();
    let final_text;

    // 1. History is preserved: the full `messages` (system prompt,
    //    user prompt, every assistant turn and tool result so far)
    //    is passed intact to the salvage call — never cleared.
    // 2. Inject the non-coercive, peer-empowered salvage prompt.
    messages.push(msg("user", SALVAGE_PROMPT));
    // 3. Call the engine with full tools enabled to give the peer
    //    engineer full agency to inspect scratchpad files or check
    //    logs before reporting.
    //    KV-cache prefix invariance: the salvage dispatch
    //    preserves the EXACT active session `reasoning_effort` — never
    //    downgraded to `low` / `none` / `None`, which would mutate the
    //    token-0 chat-template headers and invalidate the entire cached
    //    prefix, forcing a catastrophic cold prefill mid-salvage. The call
    //    is bounded instead via streaming, an explicit `max_tokens` cap, and
    //    a wall-clock timeout.
    let salvage_options = ChatOptions {
        max_tokens: Some(SALVAGE_MAX_TOKENS),
        // The session's reasoning budget already tripped (that is why we are
        // salvaging); disable the mid-stream reasoning cutoff so salvage can
        // finish inside the bounded completion cap.
        max_turn_reasoning_tokens: Some(0),
        // Default per-chunk idle ceiling (stalled streams fail fast).
        stream_chunk_idle_timeout: None,
    };
    let salvage = bounded_salvage_call(
        engine,
        messages,
        tools,
        effort,
        salvage_options,
        options.and_then(|o| o.turn_timeout_secs),
    )
    .await;
    match salvage {
        Ok(mut sc) => {
            // If the peer engineer executed tools during salvage,
            // run each tool call, log results, append them to history,
            // and perform a single-shot synthesis call.
            if !sc.tool_calls.is_empty() {
                // Receipt-side guard (same contract as the main session
                // loop): normalize any non-object `arguments` payloads so a
                // truncated / scalar salvage tool call can never poison the
                // persisted history or the next upstream request.
                let validation = crate::runner::messages::validate_tool_calls(&sc.tool_calls);
                sc.tool_calls = validation.calls;
                let open_tag = options
                    .map(|o| o.effective_open_tag())
                    .unwrap_or_else(|| concat!("<th", "ink>").to_string());
                let close_tag = options
                    .map(|o| o.effective_close_tag())
                    .unwrap_or_else(|| concat!("</th", "ink>").to_string());
                messages.push(Message {
                    role: "assistant".into(),
                    content: strip_reasoning_tags(&sc.content, &open_tag, &close_tag),
                    tool_calls: sc.tool_calls.clone(),
                    tool_call_id: None,
                    reasoning_content: crate::runner::messages::normalize_reasoning_trace(
                        sc.reasoning_content.clone(),
                    ),
                });
                // If the peer engineer called `finish` during salvage, that is
                // the explicit terminal signal: a control-flow tool we never
                // execute, acknowledged with a canned result. Its non-empty
                // `summary` (if any) becomes the recovered report directly.
                let mut finish_summary: Option<String> = None;
                for (i, tc) in sc.tool_calls.iter().enumerate() {
                    if validation.invalid.iter().any(|(idx, _, _)| *idx == i) {
                        // Invalid arguments: never dispatched to the executor;
                        // answer with an explicit retry error instead.
                        let raw = validation
                            .invalid
                            .iter()
                            .find(|(idx, _, _)| *idx == i)
                            .map(|(_, _, raw)| raw.as_str())
                            .unwrap_or("");
                        let error_text =
                            crate::runner::messages::invalid_tool_arguments_message(&tc.name, raw);
                        let _ = logger.append(serde_json::json!({
                            "type": "tool_result",
                            "turn": turns + 1,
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
                        continue;
                    }
                    if tc.name == FINISH_TOOL_NAME {
                        if finish_summary.is_none() {
                            finish_summary = extract_finish_summary(&tc.arguments);
                        }
                        let _ = logger.append(serde_json::json!({
                            "type": "tool_result",
                            "turn": turns + 1,
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "is_error": false,
                            "output": "Task completed.",
                        }));
                        messages.push(Message {
                            role: "tool".into(),
                            content: "Task completed.".into(),
                            tool_calls: vec![],
                            tool_call_id: Some(tc.id.clone()),
                            reasoning_content: None,
                        });
                        continue;
                    }
                    let outcome = match executor.execute(&tc.name, &tc.arguments).await {
                        Ok(o) => o,
                        Err(e) => ToolOutcome::error(format!("Error: {e}")),
                    };
                    let scratch_root = options.and_then(|o| o.scratch_root());
                    let spill_threshold = options.and_then(|o| o.tool_spill_bytes);
                    let (tool_content, spilled) = spill_tool_output(
                        &outcome.text,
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
                    let _ = logger.append(serde_json::json!({
                        "type": "tool_result",
                        "turn": turns + 1,
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "is_error": outcome.is_error,
                        "output": tool_content,
                    }));
                    messages.push(Message {
                        role: "tool".into(),
                        content: tool_content,
                        tool_calls: vec![],
                        tool_call_id: Some(tc.id.clone()),
                        reasoning_content: None,
                    });
                }
                if let Some(finish) = finish_summary {
                    // Explicit termination with a grounded summary: adopt it
                    // directly as the recovered report, skipping the redundant
                    // empty-tools synthesis call.
                    sc = Completion {
                        content: finish,
                        reasoning_content: None,
                        tool_calls: vec![],
                        finish_reason: Some("stop".into()),
                        metrics: sc.metrics,
                    };
                } else {
                    // Single follow-up request to synthesize findings from the
                    // salvage tool outputs when no `finish(summary)` was emitted.
                    // Same KV-invariant bounded dispatch as the primary
                    // salvage call: streaming, capped, effort-preserving.
                    match bounded_salvage_call(
                        engine,
                        messages,
                        &[],
                        effort,
                        salvage_options,
                        options.and_then(|o| o.turn_timeout_secs),
                    )
                    .await
                    {
                        Ok(follow_up) => {
                            sc = follow_up;
                        }
                        Err(e) => {
                            warn!(session = %session_id, "salvage tool follow-up synthesis failed: {e}");
                        }
                    }
                }
            }

            // Ledger the salvage turn (history stays in `messages`).
            let _ = logger.append(serde_json::json!({
                "type": "salvage",
                "turn": turns + 1,
                "reason": "reasoning_ceiling",
                "content": sc.content,
            }));
            // Emit a live `dispatch` event so the Trace UI updates during the
            // salvage pass instead of freezing on the last regular turn
            // same shape as a regular turn dispatch, carrying the
            // engine's per-turn token usage and timing.
            let _ = logger.append(serde_json::json!({
                "type": "dispatch",
                "turn": turns + 1,
                "salvage": true,
                "reason": "reasoning_ceiling",
                "finish_reason": sc.finish_reason,
                "content": sc.content,
                "tool_calls": sc
                    .tool_calls
                    .iter()
                    .map(|tc| serde_json::json!({
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }))
                    .collect::<Vec<_>>(),
                "metrics": metrics_json(&sc.metrics),
            }));
            let recovered = completion_text(&sc);
            let trimmed = recovered.trim();
            if trimmed.is_empty() {
                // Salvage produced no text: honest status, clean log,
                // no crash, and the prior turn's content (if any) is
                // kept as the in-band note.
                warn!(
                    session = %session_id,
                    "salvage produced no content; preserving honest status \
                     reasoning_budget_exhausted"
                );
                final_text = "The session terminated at its reasoning ceiling \
                             (reasoning_budget_exhausted). The salvage pass returned \
                             no content, so no summary is available; the conversation \
                             history is preserved in the session event ledger."
                    .to_string();
            } else {
                // 4. Persist the salvage report to .scratch/.
                let written_path = match salvage_report_path(
                    options.and_then(|o| o.scratch_root()).as_deref(),
                    session_id,
                ) {
                    Some(p) => match write_salvage_report(&p, session_id, turns, trimmed) {
                        Ok(()) => Some(p),
                        Err(e) => {
                            warn!(
                                session = %session_id,
                                "failed to write salvage report: {e}"
                            );
                            None
                        }
                    },
                    None => {
                        warn!(
                            session = %session_id,
                            "no state/workspace available for the salvage report"
                        );
                        None
                    }
                };
                let path_note = match written_path {
                    Some(p) => format!(
                        "Salvage report written to: {}\n\nSalvage summary:\n{}",
                        p.display(),
                        trimmed
                    ),
                    None => format!("Salvage summary:\n{trimmed}"),
                };
                // 5. Honest status is never masked as success; the
                //    salvage path is annotated in final_text.
                final_text = format!(
                    "The session terminated at its reasoning ceiling \
                     (status: reasoning_budget_exhausted); a salvage pass recovered the \
                     summary below.\n\n{path_note}"
                );
            }
        }
        Err(e) => {
            // 6. Salvage call failed: log cleanly, never crash, and
            //    keep the honest status.
            warn!(
                session = %session_id,
                "salvage call failed: {e}; preserving honest status \
                 reasoning_budget_exhausted"
            );
            let _ = logger.append(serde_json::json!({
                "type": "salvage",
                "turn": turns + 1,
                "reason": "reasoning_ceiling",
                "error": e.to_string(),
            }));
            final_text = format!(
                "The session terminated at its reasoning ceiling \
                 (status: reasoning_budget_exhausted); the salvage pass failed ({e}), \
                 so no summary is available. The conversation history is preserved in \
                 the session event ledger."
            );
        }
    }

    SalvageOutcome { final_text, status }
}

/// Salvage retry pass when the model produced an empty / whitespace response
/// after real tool activity.
pub(crate) async fn run_degenerate_final_salvage(
    engine: &dyn ChatEngine,
    logger: &EventLogger,
    messages: &mut Vec<Message>,
    effort: Option<&str>,
    turns: u32,
) -> Result<SalvageOutcome, RunnerError> {
    messages.push(msg(
        "user",
        "[System: Salvage] Your previous response was empty. Provide a proper summary of \
         your findings and the work you have completed.",
    ));
    let salvage = engine.chat(messages, &[], true, effort).await?;
    let salvage_text = completion_text(&salvage);
    logger
        .append(serde_json::json!({
            "type": "salvage",
            "turn": turns + 1,
            "content": salvage_text,
        }))
        .map_err(RunnerError::Io)?;
    if !salvage_text.trim().is_empty() {
        Ok(SalvageOutcome {
            final_text: salvage_text,
            status: "completed".to_string(),
        })
    } else {
        Ok(SalvageOutcome {
            status: "failed".to_string(),
            final_text: "DegenerateFinalError: the model produced an empty final after \
                          tool activity; the salvage retry also produced no content."
                .to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{ChatOptions, EngineError, Metrics};

    /// One recorded salvage call: the exact `stream` flag, `reasoning_effort`,
    /// and `ChatOptions` the salvage pass invoked the engine with.
    #[derive(Clone, Debug)]
    struct RecordedSalvageCall {
        stream: bool,
        effort: Option<String>,
        options: ChatOptions,
    }

    /// A scripted engine that records every salvage call's stream flag,
    /// reasoning effort, and options so the tests can assert the KV-cache
    /// prefix invariance contract.
    #[derive(Default)]
    struct RecordingSalvageEngine {
        responses: tokio::sync::Mutex<std::collections::VecDeque<Completion>>,
        calls: tokio::sync::Mutex<Vec<RecordedSalvageCall>>,
    }

    impl RecordingSalvageEngine {
        fn new(responses: Vec<Completion>) -> Self {
            Self {
                responses: tokio::sync::Mutex::new(responses.into()),
                calls: tokio::sync::Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait::async_trait]
    impl ChatEngine for RecordingSalvageEngine {
        async fn chat(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            stream: bool,
            effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.calls.lock().await.push(RecordedSalvageCall {
                stream,
                effort: effort.map(str::to_string),
                options: ChatOptions::default(),
            });
            self.responses
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
        }

        async fn chat_with_options(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            stream: bool,
            effort: Option<&str>,
            options: ChatOptions,
        ) -> Result<Completion, EngineError> {
            self.calls.lock().await.push(RecordedSalvageCall {
                stream,
                effort: effort.map(str::to_string),
                options,
            });
            self.responses
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
        }
    }

    struct NoopExecutor;

    #[async_trait::async_trait]
    impl ToolExecutor for NoopExecutor {
        async fn execute(
            &self,
            name: &str,
            _args: &str,
        ) -> Result<ToolOutcome, crate::runner::ToolError> {
            Ok(ToolOutcome::ok(format!("{name} ok")))
        }
    }

    /// A salvage completion carrying real usage metrics so the dispatch event
    /// can be asserted to carry prompt / cached / completion / reasoning tokens.
    fn salvage_completion(content: &str) -> Completion {
        Completion {
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            finish_reason: Some("stop".into()),
            metrics: Metrics {
                prompt_tokens: Some(40_000),
                cached_tokens: Some(39_600),
                completion_tokens: Some(120),
                reasoning_tokens: Some(96),
                ..Metrics::default()
            },
        }
    }

    fn tmp_state() -> (crate::state::StateDir, crate::platform::TempDirGuard) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor_salvage_{n}"));
        (
            crate::state::StateDir::new(guard.path().to_path_buf()),
            guard,
        )
    }

    /// The salvage call must stream (`stream: true`), never block on
    /// a non-streaming request.
    #[tokio::test]
    async fn salvage_call_streams_not_blocks() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "salv_stream");
        let engine = RecordingSalvageEngine::new(vec![salvage_completion("Salvaged report.")]);
        let executor = NoopExecutor;
        let mut messages = vec![msg("user", "work")];

        run_reasoning_ceiling_salvage(
            &engine,
            &executor,
            &logger,
            &mut messages,
            &[],
            Some("high"),
            3,
            Some(&SessionOptions::with_state(state.clone())),
            "salv_stream",
        )
        .await;

        let calls = engine.calls.lock().await;
        assert!(!calls.is_empty(), "the salvage pass must call the engine");
        for (i, call) in calls.iter().enumerate() {
            assert!(
                call.stream,
                "salvage call #{i} must use the streaming path (stream: true), not a \
                 blocking non-stream request: {call:?}"
            );
        }
        let _ = std::fs::remove_dir_all(state.root());
    }

    /// Architectural invariant: the salvage call must preserve the
    /// exact active session `reasoning_effort` — downgrading it mid-session
    /// invalidates the KV-cache prefix and forces a catastrophic cold prefill.
    #[tokio::test]
    async fn salvage_preserves_session_reasoning_effort() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "salv_effort");
        let engine = RecordingSalvageEngine::new(vec![salvage_completion("Salvaged report.")]);
        let executor = NoopExecutor;
        let mut messages = vec![msg("user", "work")];

        run_reasoning_ceiling_salvage(
            &engine,
            &executor,
            &logger,
            &mut messages,
            &[],
            Some("high"),
            2,
            Some(&SessionOptions::with_state(state.clone())),
            "salv_effort",
        )
        .await;

        let calls = engine.calls.lock().await;
        assert!(!calls.is_empty());
        for (i, call) in calls.iter().enumerate() {
            assert_eq!(
                call.effort.as_deref(),
                Some("high"),
                "salvage call #{i} must preserve the exact session reasoning_effort \
                 (never downgrade to low/none/None — that invalidates the KV prefix): {call:?}"
            );
        }

        // The `Some("medium")` session effort is preserved byte-identically too.
        let engine2 = RecordingSalvageEngine::new(vec![salvage_completion("Salvaged report.")]);
        let mut messages2 = vec![msg("user", "work")];
        run_reasoning_ceiling_salvage(
            &engine2,
            &executor,
            &logger,
            &mut messages2,
            &[],
            Some("medium"),
            2,
            Some(&SessionOptions::with_state(state.clone())),
            "salv_effort",
        )
        .await;
        let calls2 = engine2.calls.lock().await;
        for call in calls2.iter() {
            assert_eq!(call.effort.as_deref(), Some("medium"));
        }
        let _ = std::fs::remove_dir_all(state.root());
    }

    /// The salvage call must set an explicit bounded `max_tokens`
    /// cap so it can never spin unboundedly.
    #[tokio::test]
    async fn salvage_sets_explicit_bounded_max_tokens() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "salv_cap");
        let engine = RecordingSalvageEngine::new(vec![salvage_completion("Salvaged report.")]);
        let executor = NoopExecutor;
        let mut messages = vec![msg("user", "work")];

        run_reasoning_ceiling_salvage(
            &engine,
            &executor,
            &logger,
            &mut messages,
            &[],
            Some("high"),
            2,
            Some(&SessionOptions::with_state(state.clone())),
            "salv_cap",
        )
        .await;

        let calls = engine.calls.lock().await;
        assert!(!calls.is_empty());
        for (i, call) in calls.iter().enumerate() {
            let cap = call.options.max_tokens.expect(
                "salvage call must carry an explicit bounded max_tokens cap, never None / uncapped",
            );
            assert!(
                (1..=SALVAGE_MAX_TOKENS).contains(&cap),
                "salvage call #{i} max_tokens cap {cap} must be bounded by \
                 SALVAGE_MAX_TOKENS ({SALVAGE_MAX_TOKENS})"
            );
        }
        let _ = std::fs::remove_dir_all(state.root());
    }

    /// The salvage pass must emit a live `dispatch` event with real
    /// token metrics so the Trace UI updates instead of freezing on Turn 1.
    #[tokio::test]
    async fn salvage_emits_dispatch_event_with_metrics() {
        let (state, _guard) = tmp_state();
        let logger = EventLogger::new(&state, "salv_dispatch");
        let engine = RecordingSalvageEngine::new(vec![salvage_completion("Salvaged report.")]);
        let executor = NoopExecutor;
        let mut messages = vec![msg("user", "work")];

        let outcome = run_reasoning_ceiling_salvage(
            &engine,
            &executor,
            &logger,
            &mut messages,
            &[],
            Some("high"),
            3,
            Some(&SessionOptions::with_state(state.clone())),
            "salv_dispatch",
        )
        .await;
        assert_eq!(outcome.status, "reasoning_budget_exhausted");

        let events = logger.read_all();
        let dispatch = events
            .iter()
            .find(|e| e["type"] == "dispatch" && e["salvage"] == serde_json::json!(true))
            .unwrap_or_else(|| {
                panic!("salvage must emit a live `dispatch` event to the trace sink: {events:?}")
            });
        assert_eq!(
            dispatch["turn"],
            serde_json::json!(4),
            "salvage dispatch carries the salvage turn number"
        );
        let metrics = &dispatch["metrics"];
        assert_eq!(metrics["prompt_tokens"], serde_json::json!(40_000));
        assert_eq!(metrics["cached_tokens"], serde_json::json!(39_600));
        assert_eq!(metrics["completion_tokens"], serde_json::json!(120));
        assert_eq!(metrics["reasoning_tokens"], serde_json::json!(96));
        assert!(
            metrics.get("total_ms").is_some() || dispatch.get("duration_ms").is_some(),
            "the salvage dispatch event must carry timing telemetry: {dispatch:?}"
        );
        let _ = std::fs::remove_dir_all(state.root());
    }

    #[test]
    fn detects_reasoning_ceiling_on_length_with_tokens() {
        let completion = Completion {
            content: "partial thoughts".into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            finish_reason: Some("length".into()),
            metrics: Metrics {
                reasoning_tokens: Some(16384),
                ..Default::default()
            },
        };
        assert!(is_reasoning_ceiling(&completion));
    }

    #[test]
    fn non_length_finish_is_not_reasoning_ceiling() {
        let completion = Completion {
            content: "done".into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            finish_reason: Some("stop".into()),
            metrics: Metrics {
                reasoning_tokens: Some(16384),
                ..Default::default()
            },
        };
        assert!(!is_reasoning_ceiling(&completion));
    }

    #[test]
    fn extract_finish_summary_parses_and_trims() {
        assert_eq!(
            extract_finish_summary(r#"{"summary": "  All work done.  "}"#),
            Some("All work done.".to_string())
        );
        assert_eq!(
            extract_finish_summary(r#"{"summary":"x","extra":"y"}"#),
            Some("x".to_string())
        );
    }

    #[test]
    fn extract_finish_summary_rejects_malformed_or_empty() {
        assert_eq!(extract_finish_summary("not json"), None);
        assert_eq!(extract_finish_summary(r#"{}"#), None);
        assert_eq!(extract_finish_summary(r#"{"summary":""}"#), None);
        assert_eq!(extract_finish_summary(r#"{"summary":"   "}"#), None);
        assert_eq!(extract_finish_summary(r#"{"summary":42}"#), None);
        assert_eq!(extract_finish_summary(r#"{"other":"x"}"#), None);
    }
}
