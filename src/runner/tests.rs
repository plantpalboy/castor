use super::context::{load_messages, prepare_persisted, should_resume, write_persisted};
use super::events::EventLogger;
use super::messages::*;
use super::skeleton::{SPILL_THRESHOLD_BYTES, build_workspace_skeleton, spill_tool_output};
use super::watchdog::*;
use super::*;
use crate::engine::{Completion, Metrics, ToolCall};
use crate::state::StateDir;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

/// One recorded engine call: the message history, the tool schemas, and
/// the stream flag (the flag lets tests verify the salvage call runs
/// streaming like every other dispatch).
#[derive(Default, Clone)]
struct RecordedCall {
    messages: Vec<Message>,
    tools: Vec<ToolSchema>,
    stream: bool,
}

/// A recorder that captures engine calls for assertions.
#[derive(Default)]
struct CallRecorder {
    calls: tokio::sync::Mutex<Vec<RecordedCall>>,
}

/// A scripted engine that records calls via a shared recorder.
struct RecordingEngine {
    responses: tokio::sync::Mutex<VecDeque<Completion>>,
    recorder: std::sync::Arc<CallRecorder>,
}

impl RecordingEngine {
    fn new(responses: Vec<Completion>, recorder: std::sync::Arc<CallRecorder>) -> Self {
        Self {
            responses: tokio::sync::Mutex::new(responses.into()),
            recorder,
        }
    }
}

#[async_trait]
impl ChatEngine for RecordingEngine {
    async fn chat(
        &self,
        messages: &[Message],
        tools: &[ToolSchema],
        stream: bool,
        _reasoning_effort: Option<&str>,
    ) -> Result<Completion, EngineError> {
        self.recorder.calls.lock().await.push(RecordedCall {
            messages: messages.to_vec(),
            tools: tools.to_vec(),
            stream,
        });
        self.responses
            .lock()
            .await
            .pop_front()
            .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
    }
}

/// A mock executor that records calls and returns canned results.
struct MockExecutor {
    results: tokio::sync::Mutex<VecDeque<String>>,
    calls: tokio::sync::Mutex<Vec<(String, String)>>,
}

impl MockExecutor {
    fn new(results: Vec<String>) -> Self {
        Self {
            results: tokio::sync::Mutex::new(results.into()),
            calls: tokio::sync::Mutex::new(Vec::new()),
        }
    }

    async fn calls(&self) -> Vec<(String, String)> {
        self.calls.lock().await.clone()
    }
}

#[async_trait]
impl ToolExecutor for MockExecutor {
    async fn execute(&self, name: &str, args_json: &str) -> Result<ToolOutcome, ToolError> {
        self.calls
            .lock()
            .await
            .push((name.to_string(), args_json.to_string()));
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
}

fn comp(content: &str, tool_calls: Vec<ToolCall>) -> Completion {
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
            prompt_tokens: None,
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

/// One recorded `chat` call from [`ScriptedEngine`]: the wall-clock instant,
/// the exact messages it was invoked with, and the tool list (so tests can
/// assert the ceiling turn sent an empty tool list).
type ScriptedCall = (std::time::Instant, Vec<Message>, Vec<ToolSchema>);

/// A recording engine that replays a fixed sequence of scripted
/// [`Completion`]s and, per `chat` call, records the wall-clock [`Instant`]
/// plus the exact `&[Message]` it was invoked with (and the tool list).
/// This lets a test assert on the in-flight context ceiling (directive
/// appended, empty tool list on the final call) *and* order external
/// events (e.g. an older lease release) against the turn calls.
struct ScriptedEngine {
    responses: tokio::sync::Mutex<VecDeque<Completion>>,
    calls: tokio::sync::Mutex<Vec<ScriptedCall>>,
    /// The engine-reported prompt-token count `count_tokens` serves for the
    /// current message list; `None` until the first scripted turn reports.
    reported_tokens: tokio::sync::Mutex<Option<usize>>,
    /// When set, `count_tokens` serves this value while NO message carries
    /// the `[Observation masked` marker and `None` once one appears —
    /// modeling an engine whose exact count is only served pre-mask (the
    /// post-mask re-probe yields no count, so no estimate ever leaks in).
    mask_aware_reported: Option<usize>,
}

/// Build a [`Completion`] with the given content / tool calls and a small
/// deterministic token footprint (`prompt_tokens` reported, no cached /
/// completion tokens).
fn comp_metrics(content: &str, tool_calls: Vec<ToolCall>, prompt_tokens: u64) -> Completion {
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
            prompt_tokens: Some(prompt_tokens),
            cached_tokens: None,
            completion_tokens: None,
            reasoning_tokens: None,
            ..Metrics::default()
        },
    }
}

#[async_trait]
impl ChatEngine for ScriptedEngine {
    async fn chat(
        &self,
        messages: &[Message],
        tools: &[ToolSchema],
        _stream: bool,
        _reasoning_effort: Option<&str>,
    ) -> Result<Completion, EngineError> {
        self.calls.lock().await.push((
            std::time::Instant::now(),
            messages.to_vec(),
            tools.to_vec(),
        ));
        let completion = self
            .responses
            .lock()
            .await
            .pop_front()
            .ok_or_else(|| EngineError::Malformed("no scripted response".into()))?;
        // The next turn's tier gates read this turn's scripted watermark —
        // unless a mask-aware probe overrides it.
        if self.mask_aware_reported.is_none() {
            *self.reported_tokens.lock().await =
                completion.metrics.prompt_tokens.map(|t| t as usize);
        }
        Ok(completion)
    }

    /// Exact prompt-token probe: the mask-aware answer when set (the
    /// pre-mask value while the sentinel observation is unmasked, `None`
    /// once it has been masked), otherwise the scripted watermark position
    /// the tier gates read for the current message list.
    async fn count_tokens(&self, messages: &[Message], _tools: &[ToolSchema]) -> Option<usize> {
        if let Some(pre_mask) = self.mask_aware_reported {
            // The pre-mask value is only meaningful once a scripted turn has
            // reported it; before that the probe serves nothing (the session
            // start must not trip the watermark on a hypothetical count).
            let reported = self.reported_tokens.lock().await;
            if reported.is_none() {
                return None;
            }
            let masked = messages
                .iter()
                .any(|m| m.role == "tool" && m.content.starts_with("[Observation masked"));
            return if masked { None } else { Some(pre_mask) };
        }
        *self.reported_tokens.lock().await
    }
}

static TMP_RUNNER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn tmp_state() -> (StateDir, crate::platform::TempDirGuard) {
    let n = TMP_RUNNER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let guard = crate::platform::TempDirGuard::new(&format!("castor_runner_{n}"));
    let state = StateDir::new(guard.path().to_path_buf());
    let _ = state.ensure();
    (state, guard)
}

fn logger_for(state: &StateDir) -> EventLogger {
    EventLogger::new(state, "test_session")
}

#[tokio::test]
async fn happy_path_tool_then_final() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", "{\"cmd\":\"ls\"}")]),
            comp("All done.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["file1\nfile2".into()]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "do the thing",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.final_text, "All done.");
    assert_eq!(res.status, "completed");
    assert_eq!(res.turns, 2);

    // The tool was executed.
    let calls = executor.calls().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "bash");

    // The tool result was appended as a tool message (visible in the 2nd call).
    let second_call_msgs = &recorder.calls.lock().await[1].messages;
    assert!(
        second_call_msgs
            .iter()
            .any(|m| m.role == "tool" && m.content == "file1\nfile2")
    );

    // The final event was recorded.
    let events = logger.read_all();
    let final_ev = events
        .iter()
        .find(|e| e["type"] == "final" && e["status"] == "completed")
        .expect("final event recorded");
    // The final event reports the session wall-clock runtime (always
    // present, even if zero for an instant run).
    assert!(
        final_ev
            .get("duration_ms")
            .and_then(|v| v.as_u64())
            .is_some(),
        "final event must carry duration_ms: {final_ev}"
    );
}

#[tokio::test]
async fn image_tool_outcome_attaches_visual_block() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "read_file", "{\"path\":\"img.png\"}")]),
            comp("I see a button in the screenshot.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec![
            "[IMAGE_ATTACHMENT:data:image/png;base64,iVBORw0KGgo=:path:img.png]\nSuccessfully loaded image file 'img.png' (12 bytes) for visual inspection.".into(),
        ]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "look at img.png",
        &[tool_schema("read_file")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.final_text, "I see a button in the screenshot.");
    assert_eq!(res.turns, 2);

    let second_call_msgs = &recorder.calls.lock().await[1].messages;
    assert!(
        second_call_msgs
            .iter()
            .any(|m| m.role == "tool" && m.content.contains("Successfully loaded image file"))
    );
    assert!(second_call_msgs.iter().any(|m| {
        m.role == "user"
            && m.content
                .contains("[Visual Inspection Attachment: data:image/png;base64,iVBORw0KGgo=]")
    }));
}

#[tokio::test]
async fn multi_turn_continuation() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "read", "{\"path\":\"a\"}")]),
            comp("", vec![tc("c2", "read", "{\"path\":\"b\"}")]),
            comp("Done.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["content-a".into(), "content-b".into()]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "read two files",
        &[tool_schema("read")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.final_text, "Done.");
    assert_eq!(res.status, "completed");
    assert_eq!(res.turns, 3);

    // Both tools were executed in order.
    let calls = executor.calls().await;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "read");
    assert_eq!(calls[1].0, "read");
}

#[tokio::test]
async fn multi_turn_natural_completion_without_turn_budget() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // The model keeps calling tools and then produces its final answer naturally.
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", "1")]),
            comp("", vec![tc("c2", "bash", "2")]),
            comp("", vec![tc("c3", "bash", "3")]),
            comp("Final answer after multiple steps.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["r1".into(), "r2".into(), "r3".into()]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "work",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.status, "completed");
    assert_eq!(res.final_text, "Final answer after multiple steps.");
    assert_eq!(res.turns, 4);
}

#[tokio::test]
async fn degenerate_final_triggers_salvage_retry() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // Tool call, then an empty final, then a salvage response.
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", r#"{"cmd":"x"}"#)]),
            comp("   ", Vec::new()),
            comp("Salvaged summary.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["ok".into()]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "work",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.final_text, "Salvaged summary.");
    assert_eq!(res.status, "completed");

    // The salvage prompt was injected into a call's messages.
    let calls = recorder.calls.lock().await;
    let salvage_injected = calls.iter().any(|c| {
        c.messages
            .iter()
            .any(|m| m.content.contains("[System: Salvage]"))
    });
    assert!(
        salvage_injected,
        "salvage prompt must be present in messages"
    );
}

#[tokio::test]
async fn repeated_identical_tool_call_trips_loop_detection() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // The model repeats the identical tool call past the loop-break count.
    let mut responses = Vec::new();
    let mut outputs = Vec::new();
    for i in 0..7 {
        responses.push(comp("", vec![tc(&format!("c{i}"), "bash", "same")]));
        outputs.push("r".into());
    }
    let engine = Arc::new(RecordingEngine::new(responses, recorder.clone()));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(outputs);

    let err = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "work",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap_err();

    assert!(
        matches!(err, RunnerError::LoopDetected { .. }),
        "expected LoopDetected, got {err:?}"
    );

    // The advisory was injected into a call's messages.
    let calls = recorder.calls.lock().await;
    let advisory_injected = calls.iter().any(|c| {
        c.messages
            .iter()
            .any(|m| m.content.contains("[System: Loop Advisory]"))
    });
    assert!(
        advisory_injected,
        "loop advisory must be present in messages"
    );
}

#[tokio::test]
async fn tool_error_becomes_a_message_and_loop_continues() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // A tool that errors, then a final.
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", "boom")]),
            comp("Recovered.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    // The executor returns an error for the first call.
    // We need the executor to return an error. Use a custom one.
    struct ErrExecutor {
        calls: tokio::sync::Mutex<Vec<(String, String)>>,
    }
    #[async_trait]
    impl ToolExecutor for ErrExecutor {
        async fn execute(&self, name: &str, args_json: &str) -> Result<ToolOutcome, ToolError> {
            self.calls
                .lock()
                .await
                .push((name.to_string(), args_json.to_string()));
            Err(ToolError::Execute {
                name: name.to_string(),
                message: "boom failed".into(),
            })
        }
    }
    let err_exec = ErrExecutor {
        calls: tokio::sync::Mutex::new(Vec::new()),
    };

    let res = run_session(
        &engine_handle,
        &err_exec,
        &logger,
        "sys",
        "work",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.final_text, "Recovered.");
    assert_eq!(res.status, "completed");

    // The tool error became a message (visible in the 2nd call).
    let calls = recorder.calls.lock().await;
    let second_call_msgs = &calls[1].messages;
    assert!(
        second_call_msgs
            .iter()
            .any(|m| m.role == "tool" && m.content.contains("Error:"))
    );
}

#[tokio::test]
async fn tool_schemas_are_sent_last() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let engine = RecordingEngine::new(vec![comp("Done.", Vec::new())], recorder.clone());
    let executor = MockExecutor::new(Vec::new());

    let tools = vec![tool_schema("bash"), tool_schema("read")];
    let res = run_session(
        &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
        &executor,
        &logger,
        "sys",
        "work",
        &tools,
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.final_text, "Done.");
    assert_eq!(res.status, "completed");

    // The tools were sent in the request.
    let calls = recorder.calls.lock().await;
    let first_call_tools = &calls[0].tools;
    assert_eq!(first_call_tools.len(), 2);
    assert_eq!(first_call_tools[0].name, "bash");
    assert_eq!(first_call_tools[1].name, "read");
}

/// A completion with a chosen `finish_reason` (used to emit the
/// reasoning-ceiling sentinel `"length"`).
fn comp_finish(content: &str, finish: &str) -> Completion {
    Completion {
        content: content.into(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        finish_reason: Some(finish.into()),
        metrics: Metrics {
            ttft_ms: None,
            total_ms: 1.0,
            tokens_per_sec: None,
            prompt_tokens: None,
            cached_tokens: None,
            completion_tokens: None,
            reasoning_tokens: None,
            ..Metrics::default()
        },
    }
}

#[tokio::test]
async fn reasoning_ceiling_on_last_turn_is_not_reclassified_as_cooperative() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // Budget of 1: the single loop turn hits the ceiling (turns == budget
    // after the turn), then the salvage call. Without the honest-status
    // guard, the trailing "landed on the last turn" branch would mask
    // `reasoning_budget_exhausted` as `completed_budget_exhausted`.
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp_finish("died on the last allowed turn", "length"),
            comp_finish("gap: did not finish", "stop"),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(Vec::new());

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "SYS",
        "THE-PROMPT",
        &[tool_schema("bash")],
        Some(&SessionOptions::with_state(state.clone())),
    )
    .await
    .unwrap();

    // The honest status survives the last-turn cooperative-landing branch.
    assert_eq!(
        res.status, "reasoning_budget_exhausted",
        "the reasoning ceiling must not be reclassified as cooperative landing"
    );
    assert_eq!(res.turns, 1);

    let _ = std::fs::remove_dir_all(state.root());
}

/// A scripted engine that errors on a chosen call index (0-based).
///
/// Used to verify the salvage path logs a failed salvage cleanly without
/// propagating an error out of `run_session`.
struct FailAtEngine {
    responses: tokio::sync::Mutex<VecDeque<Completion>>,
    fail_at: usize,
    calls: tokio::sync::Mutex<usize>,
}
#[async_trait]
impl ChatEngine for FailAtEngine {
    async fn chat(
        &self,
        _messages: &[Message],
        _tools: &[ToolSchema],
        _stream: bool,
        _reasoning_effort: Option<&str>,
    ) -> Result<Completion, EngineError> {
        let n = *self.calls.lock().await;
        if n == self.fail_at {
            return Err(EngineError::Malformed("salvage engine blew up".into()));
        }
        *self.calls.lock().await = n + 1;
        self.responses
            .lock()
            .await
            .pop_front()
            .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
    }
}

#[tokio::test]
async fn reasoning_ceiling_salvage_preserves_history_and_writes_report() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // Two tool turns (building history), then the model hits its reasoning
    // ceiling on a non-tool turn (finish_reason "length"), then the salvage
    // call returns a plain-text report.
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", r#"{"cmd":"a"}"#)]),
            comp("", vec![tc("c2", "read", r#"{"path":"b"}"#)]),
            comp_finish("partial reasoning, then the ceiling", "length"),
            comp_finish(
                "Findings: X=42. Table: [row1, row2]. Gap: did not run the tests.",
                "stop",
            ),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["RESULT-A".into(), "RESULT-B".into()]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "SYS",
        "THE-PROMPT",
        &[tool_schema("bash")],
        Some(&SessionOptions::with_state(state.clone())),
    )
    .await
    .unwrap();

    // (5) Honest status invariant: never masked as success.
    assert_eq!(res.status, "reasoning_budget_exhausted");
    // The salvage path is annotated in final_text.
    assert!(
        res.final_text.contains("reasoning_budget_exhausted"),
        "final_text must annotate the honest status: {}",
        res.final_text
    );

    let calls = recorder.calls.lock().await;
    // calls: 0=turn1(tool), 1=turn2(tool), 2=ceiling turn, 3=salvage.
    let salvage_call = &calls[3];
    // (3) The salvage call has full tools enabled and runs streaming.
    //     Salvage streams like a normal dispatch — never blocks on
    //     a non-streaming request, and never downgrades `reasoning_effort`
    //     (that would invalidate the KV-cache prefix).
    assert_eq!(
        salvage_call.tools.len(),
        1,
        "salvage must have full tools enabled"
    );
    assert!(
        salvage_call.stream,
        "salvage must run streaming (never a blocking non-stream request)"
    );
    // The normal loop turns ran streaming (consistency).
    assert!(calls[0].stream, "turn 1 must be streaming");

    // (1) Conversation history is preserved: the salvage call sees the full
    //     history — the original user prompt, both tool results, and the
    //     injected non-coercive salvage prompt.
    let salvage_msgs = &salvage_call.messages;
    let has = |needle: &str| salvage_msgs.iter().any(|m| m.content.contains(needle));
    assert!(has("THE-PROMPT"), "original user prompt must be preserved");
    assert!(has("RESULT-A"), "first tool result must be preserved");
    assert!(has("RESULT-B"), "second tool result must be preserved");
    assert!(
        has("[System: Salvage]"),
        "the non-coercive salvage prompt must be injected"
    );
    // (2) The salvage prompt is peer-empowering: it asks for grounded
    //     summaries, metrics, and blockers without coercive imperatives.
    let salvage_prompt = salvage_msgs
        .iter()
        .find(|m| m.content.contains("[System: Salvage]"))
        .expect("salvage prompt present");
    let p = salvage_prompt.content.to_lowercase();
    assert!(
        p.contains("summarize"),
        "salvage prompt must ask for a summary: {salvage_prompt:?}"
    );
    assert!(
        !p.contains("land now"),
        "salvage prompt must not carry a coercive 'land now' imperative"
    );

    // (4) The report was written to <state>/.scratch/salvage_<session_id>.md.
    let report = state
        .root()
        .join(".scratch")
        .join("salvage_test_session.md");
    assert!(
        report.exists(),
        "salvage report must be written: {report:?}"
    );
    let body = std::fs::read_to_string(&report).unwrap();
    assert!(body.contains("reasoning_budget_exhausted"));
    assert!(body.contains("Findings: X=42"));
    assert!(body.contains("Gap: did not run the tests"));

    // The ledger recorded a salvage event tagged with the ceiling reason.
    let events = logger.read_all();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "salvage" && e["reason"] == "reasoning_ceiling"),
        "a salvage event tagged reasoning_ceiling must be in the ledger"
    );

    let _ = std::fs::remove_dir_all(state.root());
}

#[tokio::test]
async fn reasoning_ceiling_salvage_executes_tool_call_and_synthesizes() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", r#"{"command":"cargo test"}"#)]),
            comp_finish("thinking... reached ceiling", "length"),
            comp(
                "",
                vec![tc("c2", "read", r#"{"path":".scratch/audit.log"}"#)],
            ),
            comp_finish(
                "Findings: scratchpad log verified 100% pass rate across all suites.",
                "stop",
            ),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec![
        "CARGO_TEST_OUTPUT".into(),
        "SCRATCHPAD_LOG_CONTENT: 100% pass".into(),
    ]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "SYS",
        "THE-PROMPT",
        &[tool_schema("bash"), tool_schema("read")],
        Some(&SessionOptions::with_state(state.clone())),
    )
    .await
    .unwrap();

    assert_eq!(res.status, "reasoning_budget_exhausted");
    assert!(
        res.final_text
            .contains("scratchpad log verified 100% pass rate")
    );

    let calls = recorder.calls.lock().await;
    assert_eq!(calls.len(), 4);
    assert_eq!(
        calls[2].tools.len(),
        2,
        "salvage call must receive full tools"
    );
    assert!(
        calls[3].tools.is_empty(),
        "follow-up synthesis must be plain text"
    );

    let events = logger.read_all();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "tool_result"
                && e["output"] == "SCRATCHPAD_LOG_CONTENT: 100% pass")
    );
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "salvage" && e["reason"] == "reasoning_ceiling")
    );

    let _ = std::fs::remove_dir_all(state.root());
}

#[tokio::test]
async fn reasoning_ceiling_salvage_empty_does_not_crash_or_mask() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // Tool turn, then ceiling, then a salvage that returns whitespace.
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", "a")]),
            comp_finish("died mid-thought", "length"),
            comp("   ", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["ok".into()]);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "SYS",
        "THE-PROMPT",
        &[tool_schema("bash")],
        Some(&SessionOptions::with_state(state.clone())),
    )
    .await
    .unwrap();

    // Honest status is preserved (never flipped to "failed" or success).
    assert_eq!(res.status, "reasoning_budget_exhausted");
    // The in-band note is honest about the empty salvage.
    assert!(
        res.final_text.contains("no content"),
        "final_text must say no salvage content was available: {}",
        res.final_text
    );
    // No report file is written when the salvage is empty.
    let report = state
        .root()
        .join(".scratch")
        .join("salvage_test_session.md");
    assert!(!report.exists(), "no report when the salvage is empty");

    // The ledger still records the (empty) salvage attempt.
    let events = logger.read_all();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "salvage" && e["reason"] == "reasoning_ceiling")
    );

    let _ = std::fs::remove_dir_all(state.root());
}

#[tokio::test]
async fn reasoning_ceiling_salvage_error_is_logged_not_propagated() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    // Tool turn (call 0), ceiling turn (call 1), salvage errors (call 2).
    let engine = Arc::new(FailAtEngine {
        responses: tokio::sync::Mutex::new(VecDeque::from(vec![
            comp("", vec![tc("c1", "bash", "a")]),
            comp_finish("hit the ceiling", "length"),
        ])),
        fail_at: 2,
        calls: tokio::sync::Mutex::new(0),
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["ok".into()]);

    // Must return Ok (not Err): a failed salvage is logged, not propagated.
    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "SYS",
        "THE-PROMPT",
        &[tool_schema("bash")],
        Some(&SessionOptions::with_state(state.clone())),
    )
    .await
    .expect("a failed salvage must not propagate as an error");

    assert_eq!(res.status, "reasoning_budget_exhausted");
    assert!(
        res.final_text.contains("salvage"),
        "final_text must annotate that the salvage failed: {}",
        res.final_text
    );
    // The failed salvage is recorded in the ledger with the error.
    let events = logger.read_all();
    assert!(events.iter().any(|e| e["type"] == "salvage"
        && e["reason"] == "reasoning_ceiling"
        && e.get("error").is_some()));

    let _ = std::fs::remove_dir_all(state.root());
}

// --- Multi-action loop integration tests --------------------------------

#[tokio::test]
async fn alternating_command_cycle_trips_loop_detector() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let cmd1 = r#"{"command":"git status"}"#;
    let cmd2 = r#"{"command":"git diff"}"#;
    // Alternating cycle: (cmd1, cmd2) repeated 3 times = 6 actions total (trips advisory),
    // then 7th action trips LoopDetected.
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", cmd1)]),
            comp("", vec![tc("c2", "bash", cmd2)]),
            comp("", vec![tc("c3", "bash", cmd1)]),
            comp("", vec![tc("c4", "bash", cmd2)]),
            comp("", vec![tc("c5", "bash", cmd1)]),
            comp("", vec![tc("c6", "bash", cmd2)]),
            comp("", vec![tc("c7", "bash", cmd1)]),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec![
        "s1".into(),
        "d1".into(),
        "s2".into(),
        "d2".into(),
        "s3".into(),
        "d3".into(),
        "s4".into(),
    ]);

    let err = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "work",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap_err();

    assert!(
        matches!(err, RunnerError::LoopDetected { .. }),
        "alternating action cycles must trip LoopDetector: {err:?}"
    );

    let calls = recorder.calls.lock().await;
    let loop_advisory_injected = calls.iter().any(|c| {
        c.messages
            .iter()
            .any(|m| m.content.contains("[System: Loop Advisory]"))
    });
    assert!(
        loop_advisory_injected,
        "loop advisory must be injected after 3 cycles before hard stop"
    );

    let _ = std::fs::remove_dir_all(state.root());
}

/// The `fix_2_clean` shape: the exact same `bash` command repeated while
/// interleaved with other read commands. The windowed repeated-action signal
/// advisories at the 4th occurrence of the repeated command and breaks
/// cleanly at the 6th, even though no two repetitions are adjacent.
#[tokio::test]
async fn interleaved_repeated_command_spin_loops_cleanly() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let spin = r#"{"command":"cat /tmp/fix_2_clean.log"}"#;
    let read_a = r#"{"path":"src/a.rs"}"#;
    let read_b = r#"{"path":"src/b.rs"}"#;
    // Interleaved: spin, read, spin, read, spin, read, spin (4th spin →
    // advisory), read, spin (5th), spin (6th → clean loop break).
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", spin)]),
            comp("", vec![tc("c2", "read_file", read_a)]),
            comp("", vec![tc("c3", "bash", spin)]),
            comp("", vec![tc("c4", "read_file", read_b)]),
            comp("", vec![tc("c5", "bash", spin)]),
            comp("", vec![tc("c6", "read_file", read_a)]),
            comp("", vec![tc("c7", "bash", spin)]),
            comp("", vec![tc("c8", "read_file", read_b)]),
            comp("", vec![tc("c9", "bash", spin)]),
            comp("", vec![tc("c10", "bash", spin)]),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec![
        "s1".into(),
        "a".into(),
        "s2".into(),
        "b".into(),
        "s3".into(),
        "a".into(),
        "s4".into(),
        "b".into(),
        "s5".into(),
        "s6".into(),
    ]);

    let err = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "work",
        &[tool_schema("bash"), tool_schema("read_file")],
        None,
    )
    .await
    .unwrap_err();

    assert!(
        matches!(err, RunnerError::LoopDetected { .. }),
        "interleaved repeated command must trip LoopDetected: {err:?}"
    );

    let calls = recorder.calls.lock().await;
    let advisory_injected = calls.iter().any(|c| {
        c.messages
            .iter()
            .any(|m| m.content.contains("[System: Loop Advisory]"))
    });
    assert!(
        advisory_injected,
        "the advisory must be injected before the hard stop"
    );

    let _ = std::fs::remove_dir_all(state.root());
}

#[tokio::test]
async fn long_compiler_or_test_sequence_never_trips_false_impasse() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // 14 distinct commands (compilation, diagnostics, testing).
    // Without ProbeTracker, the session completes without any artificial impasse.
    let mut responses = Vec::new();
    let mut outputs = Vec::new();
    for i in 0..14 {
        let cmd = format!(r#"{{"command":"tectonic run --flag {i}"}}"#);
        responses.push(comp("", vec![tc(&format!("c{i}"), "bash", &cmd)]));
        outputs.push(format!("build pass {i}"));
    }
    responses.push(comp("Document built successfully.", Vec::new()));

    let engine = Arc::new(RecordingEngine::new(responses, recorder.clone()));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(outputs);

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "compile the document to PDF using tectonic",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.status, "completed");
    assert_eq!(res.final_text, "Document built successfully.");

    let _ = std::fs::remove_dir_all(state.root());
}

#[tokio::test]
async fn identical_scratch_command_still_trips_loop_detector() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    // The same .scratch/ command repeated past the loop-break count: the
    // repeated-action signal fires regardless of the scratchpad exemption.
    let scratch_cmd = r#"{"command":"python .scratch/repro.py"}"#;
    let mut responses = Vec::new();
    let mut outputs = Vec::new();
    for i in 0..7 {
        responses.push(comp("", vec![tc(&format!("c{i}"), "bash", scratch_cmd)]));
        outputs.push(format!("python output {}", i + 1));
    }
    let engine = Arc::new(RecordingEngine::new(responses, recorder.clone()));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(outputs);

    let err = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "work",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap_err();

    assert!(
        matches!(
            err,
            RunnerError::LoopDetected { .. } | RunnerError::AntiThrashBreak { .. }
        ),
        "identical .scratch/ commands must still trip a deterministic stop signal: {err:?}"
    );

    // The loop advisory was injected before the hard stop.
    let calls = recorder.calls.lock().await;
    let loop_advisory_injected = calls.iter().any(|c| {
        c.messages
            .iter()
            .any(|m| m.content.contains("[System: Loop Advisory]"))
    });
    assert!(
        loop_advisory_injected,
        "loop advisory must be present before the hard stop"
    );

    let _ = std::fs::remove_dir_all(state.root());
}

#[test]
fn tool_output_spill_below_threshold_returns_unchanged() {
    let small = "a".repeat(100);
    let (output, spilled) = spill_tool_output(&small, "sess", "c1", None, None);
    assert_eq!(output, small);
    assert!(spilled.is_none());
}

#[test]
fn tool_output_spill_above_threshold_spills_to_scratch() {
    let (state, _guard) = tmp_state();
    let large = "x".repeat(SPILL_THRESHOLD_BYTES + 5000);
    let (pointer, spilled) = spill_tool_output(&large, "sess", "call_99", Some(state.root()), None);
    assert!(spilled.is_some());
    let (bytes, path) = spilled.unwrap();
    assert_eq!(bytes, large.len());
    assert!(path.exists());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), large);
    assert!(pointer.contains("Tool output spilled to disk"));
    assert!(pointer.contains("--- Head preview"));
    assert!(pointer.contains("--- Tail preview"));
    let _ = std::fs::remove_dir_all(state.root());
}

// --- workspace skeleton & custom spill threshold -----------------------

#[test]
fn build_workspace_skeleton_is_deterministic_sorted_and_excludes_build_state() {
    let _skel_guard = crate::platform::TempDirGuard::new("castor_skel");
    let dir = _skel_guard.path().to_path_buf();
    // Deliberately create entries in a non-sorted order, including the
    // ignored build-state dirs.
    for name in [
        "zzz.txt",
        "src",
        "target",
        "node_modules",
        ".git",
        ".scratch",
        "Makefile",
        "Cargo.toml",
        "aaa.txt",
    ] {
        let p = dir.join(name);
        if name == "src" {
            std::fs::create_dir_all(&p).unwrap();
        } else {
            std::fs::write(&p, "x").unwrap();
        }
    }

    let a = build_workspace_skeleton(&dir);
    let b = build_workspace_skeleton(&dir);
    // Deterministic: two calls over the same workspace yield identical bytes.
    assert_eq!(a, b);
    // Header present.
    assert!(a.starts_with("[Workspace Skeleton]\n"));
    // Ignored build-state dirs are excluded.
    for ignored in [".git", "target", "node_modules", ".scratch"] {
        assert!(
            !a.contains(&format!("- {ignored}\n")),
            "skeleton must not list ignored entry `{ignored}`:\n{a}"
        );
    }
    // Present non-hidden source dirs are listed with a trailing `/` and in
    // sorted lexicographical order; canonical manifests are listed after
    // them (also sorted).
    let lines: Vec<String> = a
        .lines()
        .skip(1) // drop the header
        .filter(|l| l.starts_with("- "))
        .map(str::to_owned)
        .collect();
    // The exact expected: source dirs first (with trailing `/`, sorted),
    // then the canonical manifest (sorted).
    let mut dirs_expected = ["src".to_string()];
    dirs_expected.sort();
    let mut files_expected = ["Cargo.toml".to_string()];
    files_expected.sort();
    let expected: Vec<String> = dirs_expected
        .iter()
        .map(|n| format!("- {n}/"))
        .chain(files_expected.iter().map(|n| format!("- {n}")))
        .collect();
    assert_eq!(
        lines, expected,
        "entries must be dirs (trailing `/`) then manifests, each sorted:\n{a}"
    );

    // Finding 4: creating an arbitrary untracked file in the workspace
    // root must NOT change the skeleton — it is not a canonical manifest,
    // so the prefix stays 100% byte-identical.
    let before = build_workspace_skeleton(&dir);
    std::fs::write(dir.join("random_output.mp4"), "binary").unwrap();
    std::fs::write(dir.join("scratch_note.txt"), "note").unwrap();
    let after = build_workspace_skeleton(&dir);
    assert_eq!(
        before, after,
        "skeleton must be byte-identical when arbitrary untracked files are added:\n{before}\n--\n{after}"
    );
    assert!(
        !after.contains("random_output.mp4") && !after.contains("scratch_note.txt"),
        "arbitrary untracked top-level files must never leak into the skeleton:\n{after}"
    );
}

#[test]
fn spill_tool_output_respects_custom_threshold() {
    let (state, _guard) = tmp_state();
    // A payload that exceeds a *custom* low threshold but is well below the
    // default 8 KiB — proves the caller's `threshold` overrides the default.
    let custom = 100usize;
    let payload = "y".repeat(300);
    assert!(payload.len() > custom && payload.len() < SPILL_THRESHOLD_BYTES);

    let (pointer, spilled) = spill_tool_output(
        &payload,
        "sess",
        "custom_1",
        Some(state.root()),
        Some(custom),
    );
    assert!(
        spilled.is_some(),
        "a custom threshold below the payload length must trigger a spill"
    );
    let (bytes, path) = spilled.unwrap();
    assert_eq!(bytes, payload.len());
    assert!(path.exists());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), payload);
    assert!(pointer.contains("Tool output spilled to disk"));

    // Same payload, but a threshold above its length must NOT spill.
    let (output, spilled2) = spill_tool_output(
        &payload,
        "sess",
        "custom_2",
        Some(state.root()),
        Some(payload.len()),
    );
    assert_eq!(output, payload);
    assert!(spilled2.is_none());

    let _ = std::fs::remove_dir_all(state.root());
}

// --- Session-history persistence & 95% watermark ----------------------

#[test]
fn save_and_load_round_trips_sanitized_non_system_history() {
    let (state, _guard) = tmp_state();
    let messages = vec![
        msg("system", "SYS"),
        msg("user", "do the thing"),
        Message {
            role: "assistant".into(),
            content: "\u{3c}think\u{3e} reasoning 42 \u{3c}/think\u{3e} the answer is 42".into(),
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

    // The file lands at <state>/sessions/<id>/messages.json.
    let path = state.sessions().join("roundtrip").join("messages.json");
    assert!(path.exists(), "messages.json must be written: {path:?}");

    let loaded = load_messages(&state, "roundtrip").expect("history must load");

    // System message is dropped; 3 non-system messages remain.
    assert_eq!(loaded.len(), 3, "system must be dropped; got {loaded:?}");
    assert!(
        !loaded.iter().any(|m| m.role == "system"),
        "system must not be persisted"
    );

    // The opening think tag is stripped from the assistant message; the
    // reasoning/answer content survives. (The projection also carries no
    // `reasoning_content` payload at all — the "cleared to None" guarantee.)
    let assistant = loaded.iter().find(|m| m.role == "assistant").unwrap();
    assert!(
        !assistant.content.contains("\u{3c}think\u{3e}"),
        "opening think tag must be stripped: {}",
        assistant.content
    );
    assert!(
        assistant.content.contains("42"),
        "non-think content must survive: {}",
        assistant.content
    );
    // The tool_call and its id survive the round-trip.
    assert_eq!(assistant.tool_calls.len(), 1);
    assert_eq!(assistant.tool_calls[0].name, "bash");
    assert_eq!(assistant.tool_calls[0].id, "c1");

    // The tool message keeps its tool_call_id and content.
    let tool = loaded.iter().find(|m| m.role == "tool").unwrap();
    assert_eq!(tool.tool_call_id.as_deref(), Some("c1"));
    assert_eq!(tool.content, "file1");

    let _ = std::fs::remove_dir_all(state.root());
}

#[test]
fn load_messages_absent_file_is_none() {
    let (state, _guard) = tmp_state();
    // No messages.json was written for this session id.
    let loaded = load_messages(&state, "never_saved");
    assert!(loaded.is_none(), "absent history must load as None");
    let _ = std::fs::remove_dir_all(state.root());
}

#[test]
fn watermark_within_budget_resumes() {
    // max_context = 1000 → 95% watermark = 950 tokens.
    // history: 1 message of 400 chars = 100 tokens; new prompt 100 chars = 25.
    // 100 + 25 = 125 <= 950 → resume.
    let history = vec![msg("user", "a".repeat(400))];
    let (state, _guard) = tmp_state();
    let mut opts = SessionOptions::with_state(state);
    opts.max_context = 1000;
    assert!(
        should_resume(&history, &"b".repeat(100), opts.max_context),
        "history within the 95% watermark must resume"
    );
}

#[test]
fn watermark_over_budget_rolls_over() {
    // max_context = 100 → 95% watermark = 95 tokens.
    // history: 400 chars = 100 tokens; new prompt 100 chars = 25 → 125 > 95.
    let history = vec![msg("user", "a".repeat(400))];
    let (state, _guard) = tmp_state();
    let mut opts = SessionOptions::with_state(state);
    opts.max_context = 100;
    assert!(
        !should_resume(&history, &"b".repeat(100), opts.max_context),
        "history over the 95% watermark must roll over"
    );
}

#[test]
fn watermark_disabled_when_max_context_zero() {
    // max_context = 0 is the default (disabled): any history resumes.
    let history = vec![msg("user", "a".repeat(1_000_000))];
    let (state, _guard) = tmp_state();
    let opts = SessionOptions::with_state(state);
    assert_eq!(opts.max_context, 0, "default must be disabled (0)");
    assert!(
        should_resume(&history, "prompt", opts.max_context),
        "zero max_context disables the watermark → always resume"
    );
}

#[test]
fn watermark_disabled_when_no_options() {
    // No options → no budget known → the watermark is disabled.
    let history = vec![msg("user", "a".repeat(1_000_000))];
    assert!(
        should_resume(&history, "prompt", 0),
        "absent options disable the watermark → always resume"
    );
}

#[tokio::test]
async fn second_dispatch_resumes_prior_history() {
    let (state, _guard) = tmp_state();
    let sid = "resume_session";

    // First dispatch: one tool turn + a final. Persists history at the end.
    let logger1 = EventLogger::new(&state, sid);
    let engine1 = RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", r#"{"cmd":"ls"}"#)]),
            comp("First done.", Vec::new()),
        ],
        std::sync::Arc::new(CallRecorder::default()),
    );
    let executor1 = MockExecutor::new(vec!["file1".into()]);
    let opts1 = SessionOptions::with_state(state.clone()); // max_context = 0 → resume
    let res1 = run_session(
        &(Arc::new(engine1) as Arc<dyn crate::runner::ChatEngine>),
        &executor1,
        &logger1,
        "SYS",
        "first prompt",
        &[tool_schema("bash")],
        Some(&opts1),
    )
    .await
    .unwrap();
    assert_eq!(res1.status, "completed");

    // The persisted file was written at <state>/sessions/<id>/messages.json.
    let path = state.sessions().join(sid).join("messages.json");
    assert!(path.exists(), "messages.json must be persisted: {path:?}");

    // Second dispatch: the first engine call must carry the prior history.
    let logger2 = EventLogger::new(&state, sid);
    let recorder2 = std::sync::Arc::new(CallRecorder::default());
    let engine2 = RecordingEngine::new(vec![comp("Second done.", Vec::new())], recorder2.clone());
    let executor2 = MockExecutor::new(Vec::new());
    let opts2 = SessionOptions::with_state(state.clone());
    let res2 = run_session(
        &(Arc::new(engine2) as Arc<dyn crate::runner::ChatEngine>),
        &executor2,
        &logger2,
        "SYS",
        "second prompt",
        &[tool_schema("bash")],
        Some(&opts2),
    )
    .await
    .unwrap();
    assert_eq!(res2.status, "completed");

    // The first engine call of the second dispatch must include the prior
    // user prompt, the prior tool result, and the new prompt appended last.
    let first_call = &recorder2.calls.lock().await[0].messages;
    assert!(
        first_call
            .iter()
            .any(|m| m.role == "user" && m.content == "first prompt"),
        "prior user prompt must be resumed"
    );
    assert!(
        first_call
            .iter()
            .any(|m| m.role == "tool" && m.content == "file1"),
        "prior tool result must be resumed"
    );
    let last = first_call.last().unwrap();
    assert_eq!(
        (last.role.as_str(), last.content.as_str()),
        ("user", "second prompt"),
        "the new prompt must be appended last: {first_call:?}"
    );

    let _ = std::fs::remove_dir_all(state.root());
}

#[tokio::test]
async fn second_dispatch_rolls_over_when_over_watermark() {
    let (state, _guard) = tmp_state();
    let sid = "rollover_session";

    // First dispatch builds a large history (a 4000-char tool output).
    let logger1 = EventLogger::new(&state, sid);
    let big_out = "x".repeat(4000); // ~1000 tokens
    let engine1 = RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", r#"{"cmd":"big"}"#)]),
            comp("First done.", Vec::new()),
        ],
        std::sync::Arc::new(CallRecorder::default()),
    );
    let executor1 = MockExecutor::new(vec![big_out]);
    let opts1 = SessionOptions::with_state(state.clone());
    let _ = run_session(
        &(Arc::new(engine1) as Arc<dyn crate::runner::ChatEngine>),
        &executor1,
        &logger1,
        "SYS",
        "first",
        &[tool_schema("bash")],
        Some(&opts1),
    )
    .await
    .unwrap();

    // Second dispatch with a max_context the corrected `history_tokens`
    // (content + tool_calls + the 512-token system-prompt/schema baseline)
    // exceeds at the 95% resume watermark → roll over to a fresh
    // [system, user] (no prior history resumed). The prior history here is
    // ~1,450 corrected tokens (4,000-char tool output + tool-call framing +
    // baseline), so a 1,000-token budget (95% watermark = 950) rolls over;
    // the old content-only chars/4 count (~1,050) would have been marginal.
    let logger2 = EventLogger::new(&state, sid);
    let recorder2 = std::sync::Arc::new(CallRecorder::default());
    let engine2 = RecordingEngine::new(vec![comp("Second done.", Vec::new())], recorder2.clone());
    let executor2 = MockExecutor::new(Vec::new());
    let mut opts2 = SessionOptions::with_state(state.clone());
    opts2.max_context = 1_000; // 95% = 950 tokens; prior history ~1,450 corrected tokens

    let res2 = run_session(
        &(Arc::new(engine2) as Arc<dyn crate::runner::ChatEngine>),
        &executor2,
        &logger2,
        "SYS",
        "second",
        &[tool_schema("bash")],
        Some(&opts2),
    )
    .await
    .unwrap();
    assert_eq!(res2.status, "completed");

    // Rollover: the first engine call carries the fresh [system, user] pair
    // (the prior history is NOT resumed) plus the ceiling directive that
    // lands the completion within the tiny budget.
    let first_call = &recorder2.calls.lock().await[0].messages;
    assert_eq!(first_call.len(), 2, "rollover starts fresh [system, user]");
    assert_eq!(first_call[0].role, "system");
    assert_eq!(first_call[1].role, "user");
    // Over the resume ceiling, the fresh user prompt is prepended with the
    // prior session's last substantive answer (`prior_session_summary_block`)
    // so the rolled session keeps the prior run's conclusions.
    assert_eq!(
        first_call[1].content,
        "[Prior Session Summary]\nFirst done.\nsecond",
    );

    let _ = std::fs::remove_dir_all(state.root());
}

// ── Reasoning-tag hygiene helpers (pure functions) ─────────────────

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
    // An open tag with no matching close → everything from the open tag
    // onward is dropped (the deliberation was severed mid-stream).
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
    // A zero-width space must now sit after the '<' of every tag so the
    // byte sequence no longer reads as a valid XML-like delimiter.
    assert!(out.contains('\u{200b}'), "expected ZWSP: {out:?}");
    assert!(!out.contains(open), "raw open tag survived: {out:?}");
    assert!(!out.contains(close), "raw close tag survived: {out:?}");
    // One ZWSP per tag (two tags) → exactly two extra scalar positions.
    assert_eq!(out.chars().count(), text.chars().count() + 2);
}

/// An engine that records the `reasoning_effort` and the full message
/// vector passed to each `chat` call so tests can verify the watchdog
/// retry preserved the original effort and only appended a nudge at the
/// tail (the existing `RecordingEngine` records calls but not effort).
struct EffortRecordingEngine {
    responses: tokio::sync::Mutex<VecDeque<Completion>>,
    efforts: tokio::sync::Mutex<Vec<Option<String>>>,
    messages: tokio::sync::Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl ChatEngine for EffortRecordingEngine {
    async fn chat(
        &self,
        messages: &[Message],
        _tools: &[ToolSchema],
        _stream: bool,
        effort: Option<&str>,
    ) -> Result<Completion, EngineError> {
        self.efforts.lock().await.push(effort.map(str::to_string));
        self.messages.lock().await.push(messages.to_vec());
        self.responses
            .lock()
            .await
            .pop_front()
            .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
    }
}

fn stall_comp(reasoning_tokens: u64) -> Completion {
    Completion {
        content: String::new(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        finish_reason: Some("length".into()),
        metrics: Metrics {
            ttft_ms: None,
            total_ms: 1.0,
            tokens_per_sec: None,
            prompt_tokens: None,
            cached_tokens: None,
            completion_tokens: None,
            reasoning_tokens: Some(reasoning_tokens),
            ..Metrics::default()
        },
    }
}

/// A normal (non-stalling) completion.
fn ok_comp() -> Completion {
    Completion {
        content: "done".into(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        finish_reason: Some("stop".into()),
        metrics: Metrics::default(),
    }
}

/// The trailing user-message nudge the watchdog appends on a wall-clock
/// timeout stall (appended *after* the shared prefix, so the KV prefix
/// cache stays warm).
const TIMEOUT_RETRY_NUDGE: &str = "[System: Previous turn timed out. Do not deliberate; emit your next tool call or final response immediately.]";

/// The trailing user-message nudge the watchdog appends on a
/// reasoning-token-budget stall.
const BUDGET_RETRY_NUDGE: &str = "[System: Previous deliberation exceeded the single-turn reasoning budget. Be concise and emit your next tool call or final response immediately.]";

fn last_msg(messages: &[Message]) -> &str {
    messages
        .last()
        .map(|m| m.content.as_str())
        .unwrap_or_default()
}

/// No token-budget trigger when the budget is disabled (`0`): the primary
/// `length`/empty-tool-call completion is returned untouched and the engine
/// is called exactly once.
#[tokio::test]
async fn watchdog_disabled_returns_first_completion_untouched() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = EffortRecordingEngine {
        responses: tokio::sync::Mutex::new(vec![stall_comp(999_999), ok_comp()].into()),
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    };
    // `turn_timeout_secs = 0` disables the timeout; `max = 0` disables the
    // token-budget trigger.
    let res = chat_with_watchdog(
        &engine,
        &[],
        &[],
        None,
        &TurnBudget {
            timeout: Duration::from_secs(0),
            reasoning_tokens: 0,
        },
        &logger,
        1,
    )
    .await
    .unwrap();
    // The primary (stalling) completion was returned as-is; the retry was
    // never issued.
    assert_eq!(res.finish_reason.as_deref(), Some("length"));
    let efforts = engine.efforts.lock().await;
    assert_eq!(*efforts, Vec::from([None]), "exactly one call, no retry");
    drop(efforts);
    let messages = engine.messages.lock().await;
    assert_eq!(messages.len(), 1, "exactly one call: no nudge was appended");
}

/// Token-budget trigger: a `length`/empty-tool-call turn that burned at
/// least the budget is retried once at the *original* effort with the
/// budget nudge appended at the tail — preserving the KV prefix cache.
#[tokio::test]
async fn watchdog_reasoning_budget_retry_preserves_prefix_and_effort() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = EffortRecordingEngine {
        responses: tokio::sync::Mutex::new(vec![stall_comp(20_000), ok_comp()].into()),
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    };
    let res = chat_with_watchdog(
        &engine,
        &[],
        &[],
        Some("high"),
        &TurnBudget {
            timeout: Duration::from_secs(0),
            reasoning_tokens: 16_384,
        },
        &logger,
        1,
    )
    .await
    .unwrap();
    // The retry's (non-stalling) completion is what comes back.
    assert_eq!(res.finish_reason.as_deref(), Some("stop"));
    let efforts = engine.efforts.lock().await;
    assert_eq!(
        *efforts,
        Vec::from([Some("high".into()), Some("high".into())]),
        "the retry must reuse the original effort (never 'low')"
    );
    // The stall was logged as a `turn_stall_retry` event.
    let events = logger.read_all();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "turn_stall_retry" && e["reason"] == "reasoning_token_budget"),
        "expected a reasoning_token_budget stall event: {events:?}"
    );
    // The retry appended the budget nudge as the final message, leaving the
    // shared prefix (here: empty) untouched.
    let messages = engine.messages.lock().await;
    assert_eq!(messages.len(), 2, "primary + one retry");
    assert_eq!(
        last_msg(&messages[0]),
        "",
        "primary call sent the original (empty) prefix"
    );
    assert_eq!(
        last_msg(&messages[1]),
        BUDGET_RETRY_NUDGE,
        "the retry must append the budget nudge at the tail"
    );
}

/// Below the token budget the turn is NOT treated as a stall: the primary
/// `length`/empty-tool-call completion is returned and the engine is called
/// exactly once.
#[tokio::test]
async fn watchdog_below_budget_does_not_retry() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = EffortRecordingEngine {
        responses: tokio::sync::Mutex::new(vec![stall_comp(100)].into()),
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    };
    let res = chat_with_watchdog(
        &engine,
        &[],
        &[],
        Some("high"),
        &TurnBudget {
            timeout: Duration::from_secs(0),
            reasoning_tokens: 16_384,
        },
        &logger,
        1,
    )
    .await
    .unwrap();
    assert_eq!(res.finish_reason.as_deref(), Some("length"));
    let efforts = engine.efforts.lock().await;
    assert_eq!(
        *efforts,
        Vec::from([Some("high".into())]),
        "no retry below budget"
    );
}

/// The wall-clock timeout trigger: when the primary chat overruns the
/// configured ceiling, the watchdog retries once at the *original* effort
/// with the timeout nudge appended at the tail — preserving the KV prefix
/// cache.
#[tokio::test]
async fn watchdog_timeout_retry_preserves_prefix_and_effort() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    // First call hangs longer than the 1s ceiling; the retry returns
    // promptly.
    struct SlowThenOkEngine {
        inner: EffortRecordingEngine,
    }
    #[async_trait]
    impl ChatEngine for SlowThenOkEngine {
        async fn chat(
            &self,
            messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            // Record this call up-front (before any await) so a dropped
            // primary still leaves a marker; the retry then sees count 1 and
            // does not sleep.
            let first = self.inner.efforts.lock().await.is_empty();
            self.inner
                .efforts
                .lock()
                .await
                .push(effort.map(str::to_string));
            self.inner.messages.lock().await.push(messages.to_vec());
            if first {
                // Primary call: overruns the 1s ceiling.
                tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            }
            self.inner
                .responses
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
        }
    }
    let inner = EffortRecordingEngine {
        responses: tokio::sync::Mutex::new(vec![ok_comp()].into()),
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    };
    let engine = SlowThenOkEngine { inner };
    let res = chat_with_watchdog(
        &engine,
        &[],
        &[],
        Some("high"),
        &TurnBudget {
            timeout: Duration::from_secs(1),
            reasoning_tokens: 0,
        },
        &logger,
        1,
    )
    .await
    .unwrap();
    assert_eq!(res.finish_reason.as_deref(), Some("stop"));
    // The timed-out primary recorded its effort up-front before being
    // dropped, and the retry reuses the *same* effort (never "low").
    let events = logger.read_all();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "turn_stall_retry" && e["reason"] == "timeout"),
        "expected a timeout stall event: {events:?}"
    );
    let efforts = engine.inner.efforts.lock().await;
    assert_eq!(
        *efforts,
        Vec::from([Some("high".into()), Some("high".into())]),
        "the retry must reuse the original effort"
    );
    // The retry appended the timeout nudge as the final message, leaving
    // the shared prefix (here: empty) untouched on both calls.
    let messages = engine.inner.messages.lock().await;
    assert_eq!(messages.len(), 2, "primary + one retry were issued");
    assert_eq!(
        last_msg(&messages[0]),
        "",
        "the primary sent the original (empty) prefix"
    );
    assert_eq!(
        last_msg(&messages[1]),
        TIMEOUT_RETRY_NUDGE,
        "the retry must append the timeout nudge at the tail"
    );
}

#[tokio::test]
async fn watchdog_repetition_loop_retry_preserves_prefix_and_effort() {
    struct LoopThenOkEngine {
        efforts: tokio::sync::Mutex<Vec<Option<String>>>,
        messages: tokio::sync::Mutex<Vec<Vec<Message>>>,
    }
    #[async_trait]
    impl ChatEngine for LoopThenOkEngine {
        async fn chat(
            &self,
            messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            let first = self.efforts.lock().await.is_empty();
            self.efforts.lock().await.push(effort.map(str::to_string));
            self.messages.lock().await.push(messages.to_vec());
            if first {
                Err(EngineError::RepetitionLoop {
                    kind: "pattern".into(),
                    pattern: "Let me check ...".into(),
                    count: 6,
                })
            } else {
                Ok(ok_comp())
            }
        }
    }

    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = LoopThenOkEngine {
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    };
    let res = chat_with_watchdog(
        &engine,
        &[],
        &[],
        Some("xhigh"),
        &TurnBudget {
            timeout: Duration::from_secs(0),
            reasoning_tokens: 0,
        },
        &logger,
        1,
    )
    .await
    .unwrap();
    assert_eq!(res.finish_reason.as_deref(), Some("stop"));
    let events = logger.read_all();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "turn_stall_retry" && e["reason"] == "repetition_loop"),
        "expected repetition_loop stall event: {events:?}"
    );
    let efforts = engine.efforts.lock().await;
    assert_eq!(
        *efforts,
        Vec::from([Some("xhigh".into()), Some("xhigh".into())])
    );
    let messages = engine.messages.lock().await;
    assert_eq!(last_msg(&messages[1]), REPETITION_RETRY_NUDGE);
}

#[tokio::test]
async fn watchdog_repetition_loop_persistent_failure_does_not_infinite_loop() {
    struct AlwaysLoopEngine {
        calls: std::sync::atomic::AtomicUsize,
    }
    #[async_trait]
    impl ChatEngine for AlwaysLoopEngine {
        async fn chat(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(EngineError::RepetitionLoop {
                kind: "pattern".into(),
                pattern: "stuck".into(),
                count: 6,
            })
        }
    }

    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = AlwaysLoopEngine {
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let err = chat_with_watchdog(
        &engine,
        &[],
        &[],
        Some("xhigh"),
        &TurnBudget {
            timeout: Duration::from_secs(0),
            reasoning_tokens: 0,
        },
        &logger,
        1,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, EngineError::RepetitionLoop { .. }));
    assert_eq!(
        engine.calls.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "must retry exactly once on repetition loop"
    );
}

#[tokio::test]
async fn in_flight_context_ceiling_disables_tools_and_lands_final() {
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    // 3_700 chars / 4 = 925 content tokens (+ 512 baseline) > 950 (95% of
    // 1000) — over the ceiling before the first turn.
    let big_prompt = "x".repeat(3_700);

    let engine = Arc::new(ScriptedEngine {
        responses: tokio::sync::Mutex::new(vec![comp_metrics("Done.", Vec::new(), 950)].into()),
        calls: tokio::sync::Mutex::new(Vec::new()),
        reported_tokens: tokio::sync::Mutex::new(None),
        mask_aware_reported: None,
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(Vec::new());

    let mut options = SessionOptions::with_state(state);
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
    assert_eq!(res.final_text, "Done.");

    let calls = engine.calls.lock().await.clone();
    assert_eq!(calls.len(), 1, "ceiling must land in one final call");
    let (_, msgs, tools_sent) = &calls[0];
    let last_user = msgs
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .expect("a user message must be present");
    assert!(
        last_user
            .content
            .contains("Working context budget has reached 95%"),
        "expected ceiling directive, got: {last_user:?}"
    );
    // The ceiling turn keeps the *full* tool schema list (byte-identical KV
    // prefix) — "disabling" means slipped tool calls are never *executed*
    // (see `in_flight_context_ceiling_blocks_slipped_tool_calls`), not that
    // the tool list is emptied.
    assert_eq!(
        tools_sent.len(),
        1,
        "ceiling turn must pass the full tool list unchanged, got {tools_sent:?}"
    );
    assert_eq!(tools_sent[0].name, "bash");

    let events = logger.read_all();
    assert!(
        events.iter().any(|e| e["type"] == "context_ceiling"),
        "expected a context_ceiling event: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&state_root);
}

#[tokio::test]
async fn in_flight_context_ceiling_uses_engine_prompt_tokens() {
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    // Text is tiny (~10 chars), well below chars/4 ceiling, but Turn 1
    // engine metrics report 960 prompt tokens >= 950 (95% of 1000).
    let engine = Arc::new(ScriptedEngine {
        responses: tokio::sync::Mutex::new(
            vec![
                comp_metrics("", vec![tc("c1", "bash", r#"{"cmd":"ls"}"#)], 960),
                comp_metrics("Final synthesis.", Vec::new(), 970),
            ]
            .into(),
        ),
        calls: tokio::sync::Mutex::new(Vec::new()),
        reported_tokens: tokio::sync::Mutex::new(None),
        mask_aware_reported: None,
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["ok".into()]);

    let mut options = SessionOptions::with_state(state);
    options.max_context = 1_000;
    options.compaction_precompute_lead_tokens = 0;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "go",
        &[tool_schema("bash")],
        Some(&options),
    )
    .await
    .unwrap();

    assert_eq!(res.status, "completed");
    assert_eq!(res.turns, 2);
    assert_eq!(res.final_text, "Final synthesis.");

    let calls = engine.calls.lock().await.clone();
    assert_eq!(calls.len(), 2);
    assert!(
        !calls[0].2.is_empty(),
        "turn 1 should carry tools before ceiling trips"
    );
    // Turn 2 (ceiling) keeps the *full* tool list unchanged (byte-identical KV
    // prefix); slipped tool calls it emits are never executed.
    assert_eq!(
        calls[1].2.len(),
        1,
        "turn 2 must pass the full tool list once engine prompt_tokens >= 95%, got {:?}",
        calls[1].2
    );
    assert_eq!(calls[1].2[0].name, "bash");
    let _ = std::fs::remove_dir_all(&state_root);
}

#[tokio::test]
async fn in_flight_context_ceiling_blocks_slipped_tool_calls() {
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    let big_prompt = "x".repeat(3_700);
    // Simulate a non-compliant engine that returns a tool call even when
    // tools=[] was sent.
    let engine = Arc::new(ScriptedEngine {
        responses: tokio::sync::Mutex::new(
            vec![comp_metrics(
                "Partial synthesis.",
                vec![tc("c1", "bash", r#"{"cmd":"ls"}"#)],
                950,
            )]
            .into(),
        ),
        calls: tokio::sync::Mutex::new(Vec::new()),
        reported_tokens: tokio::sync::Mutex::new(None),
        mask_aware_reported: None,
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["should-not-run".into()]);

    let mut options = SessionOptions::with_state(state);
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
    assert_eq!(res.turns, 1);
    assert_eq!(res.final_text, "Partial synthesis.");
    assert!(
        executor.calls().await.is_empty(),
        "slipped tool calls on ceiling turn must never execute"
    );
    let _ = std::fs::remove_dir_all(&state_root);
}

#[tokio::test]
async fn in_flight_context_ceiling_preserves_effort_and_falls_back_on_length() {
    // Part A: Initial 95% ceiling call keeps the original reasoning effort
    // (0 KV invalidation) when it produces a valid response.
    for configured in [Some("xhigh"), Some("high"), Some("medium")] {
        let (state, _guard) = tmp_state();
        let state_root = state.root().to_path_buf();
        let logger = logger_for(&state);

        let engine = Arc::new(EffortRecordingEngine {
            responses: tokio::sync::Mutex::new(
                vec![
                    comp_metrics("", vec![tc("c1", "bash", r#"{"cmd":"ls"}"#)], 960),
                    comp_metrics("Final synthesis.", Vec::new(), 970),
                ]
                .into(),
            ),
            efforts: tokio::sync::Mutex::new(Vec::new()),
            messages: tokio::sync::Mutex::new(Vec::new()),
        });
        let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
        let executor = MockExecutor::new(vec!["ok".into()]);

        let mut options = SessionOptions::with_state(state);
        options.max_context = 1_000;
        options.compaction_precompute_lead_tokens = 0;
        options.reasoning_effort = configured.map(str::to_string);

        let res = run_session(
            &engine_handle,
            &executor,
            &logger,
            "sys",
            "go",
            &[tool_schema("bash")],
            Some(&options),
        )
        .await
        .unwrap();

        assert_eq!(res.status, "completed");
        assert_eq!(res.turns, 2);
        assert_eq!(res.final_text, "Final synthesis.");

        let efforts = engine.efforts.lock().await.clone();
        assert_eq!(
            efforts,
            vec![
                configured.map(str::to_string),
                configured.map(str::to_string),
            ]
        );
        let _ = std::fs::remove_dir_all(&state_root);
    }

    // Part B: If the ceiling call at original `xhigh` effort returns empty
    // `length`, the empty assistant message is popped and retried once with
    // `Some("low")`.
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    let big_prompt = "x".repeat(3_700);
    let exhausted = Completion {
        content: String::new(),
        reasoning_content: Some("truncated thinking".into()),
        tool_calls: Vec::new(),
        finish_reason: Some("length".into()),
        metrics: Metrics {
            ttft_ms: None,
            total_ms: 1.0,
            tokens_per_sec: None,
            prompt_tokens: Some(950),
            cached_tokens: None,
            completion_tokens: None,
            reasoning_tokens: Some(50),
            ..Metrics::default()
        },
    };
    let engine = Arc::new(EffortRecordingEngine {
        responses: tokio::sync::Mutex::new(
            vec![
                exhausted,
                comp_metrics("Recovered at low.", Vec::new(), 950),
            ]
            .into(),
        ),
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(Vec::new());

    let mut options = SessionOptions::with_state(state);
    options.max_context = 1_000;
    options.compaction_precompute_lead_tokens = 0;
    options.reasoning_effort = Some("xhigh".into());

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
    assert_eq!(res.final_text, "Recovered at low.");

    let efforts = engine.efforts.lock().await.clone();
    assert_eq!(
        efforts,
        vec![Some("xhigh".to_string()), Some("low".to_string())]
    );
    let sent_msgs = engine.messages.lock().await.clone();
    assert_eq!(sent_msgs.len(), 2);
    assert!(
        !sent_msgs[1].iter().any(|m| m.role == "assistant"),
        "the popped empty assistant message must not appear in the low retry: {:?}",
        sent_msgs[1]
    );
    let _ = std::fs::remove_dir_all(&state_root);
}

#[tokio::test]
async fn in_flight_context_ceiling_reasoning_exhausted_not_completed() {
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    let big_prompt = "x".repeat(3_700);
    let exhausted = Completion {
        content: String::new(),
        reasoning_content: Some("truncated internal thinking trace".into()),
        tool_calls: Vec::new(),
        finish_reason: Some("length".into()),
        metrics: Metrics {
            ttft_ms: None,
            total_ms: 1.0,
            tokens_per_sec: None,
            prompt_tokens: Some(950),
            cached_tokens: None,
            completion_tokens: None,
            reasoning_tokens: Some(50),
            ..Metrics::default()
        },
    };
    let engine = Arc::new(EffortRecordingEngine {
        responses: tokio::sync::Mutex::new(vec![exhausted.clone(), exhausted.clone()].into()),
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(Vec::new());

    let mut options = SessionOptions::with_state(state);
    options.max_context = 1_000;
    options.compaction_precompute_lead_tokens = 0;
    options.reasoning_effort = Some("xhigh".into());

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

    assert_eq!(res.status, "reasoning_budget_exhausted");
    assert!(
        !res.final_text.contains("truncated internal thinking trace"),
        "raw truncated reasoning_content must not be surfaced as final_text: {}",
        res.final_text
    );
    let efforts = engine.efforts.lock().await.clone();
    assert_eq!(
        efforts,
        vec![Some("xhigh".to_string()), Some("low".to_string())]
    );

    let events = logger.read_all();
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "ceiling_reasoning_exhausted"),
        "expected ceiling_reasoning_exhausted event: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&state_root);

    // When already `Some("low")`, no redundant retry is issued.
    let (state_low, _guard) = tmp_state();
    let state_low_root = state_low.root().to_path_buf();
    let logger_low = logger_for(&state_low);
    let engine_low = Arc::new(EffortRecordingEngine {
        responses: tokio::sync::Mutex::new(vec![exhausted].into()),
        efforts: tokio::sync::Mutex::new(Vec::new()),
        messages: tokio::sync::Mutex::new(Vec::new()),
    });
    let engine_low_handle: Arc<dyn crate::runner::ChatEngine> = engine_low.clone();
    let mut options_low = SessionOptions::with_state(state_low);
    options_low.max_context = 1_000;
    options_low.compaction_precompute_lead_tokens = 0;
    options_low.reasoning_effort = Some("low".into());

    let res_low = run_session(
        &engine_low_handle,
        &MockExecutor::new(Vec::new()),
        &logger_low,
        "sys",
        &big_prompt,
        &[tool_schema("bash")],
        Some(&options_low),
    )
    .await
    .unwrap();
    assert_eq!(res_low.status, "reasoning_budget_exhausted");
    assert_eq!(
        *engine_low.efforts.lock().await,
        vec![Some("low".to_string())]
    );
    let _ = std::fs::remove_dir_all(&state_low_root);
}

#[tokio::test]
async fn tier1_observation_masking_at_85_percent_keeps_running_without_ceiling() {
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    // max_context = 2_000 -> mask watermark 1_700 (85%), compaction
    // watermark 1_800 (90%), ceiling 1_900 (95%).
    // Turn 1 produces a large (~5,500-byte, below the 8,192-byte spill
    // threshold) read_file output (~1,840 tokens). Turns 2-5 add small tails;
    // Turn 5 reports prompt_tokens = 1_900 (at the 95% ceiling). At the top of
    // Turn 6 Tier 1 masks Turn 1's output first (freeing ~1,770 tokens), the
    // recomputed footprint drops below all three gates, Tier 2 stays inert,
    // and Turn 6 lands the completion cleanly. (Pre-fix, the 60% watermark
    // would have fired this mask at prompt ~1,250 — a premature 155K KV-cache
    // nuke on real 262K contexts; post-fix it fires only at >= 1,700.)
    let engine = Arc::new(ScriptedEngine {
        responses: tokio::sync::Mutex::new(
            vec![
                comp_metrics(
                    "",
                    vec![tc("t1", "read_file", r#"{"path":"src/a.rs"}"#)],
                    200,
                ),
                comp_metrics("", vec![tc("t2", "bash", r#"{"cmd":"echo 2"}"#)], 700),
                comp_metrics("", vec![tc("t3", "bash", r#"{"cmd":"echo 3"}"#)], 700),
                comp_metrics("", vec![tc("t4", "bash", r#"{"cmd":"echo 4"}"#)], 700),
                comp_metrics("", vec![tc("t5", "bash", r#"{"cmd":"echo 5"}"#)], 1_900),
                comp_metrics("Completed after masking.", Vec::new(), 400),
            ]
            .into(),
        ),
        calls: tokio::sync::Mutex::new(Vec::new()),
        reported_tokens: tokio::sync::Mutex::new(None),
        // The tier gate trips on the exact engine-reported 1_900; once the
        // Turn-1 observation is masked the engine serves no count, so the
        // session never re-trips the watermark on an estimated value.
        mask_aware_reported: Some(1_900),
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let large_read = format!("src/a.rs (total: 300 lines)\n{}", "x".repeat(4_300));
    let executor = MockExecutor::new(vec![
        large_read,
        "ok2".into(),
        "ok3".into(),
        "ok4".into(),
        "ok5".into(),
    ]);

    let mut options = SessionOptions::with_state(state);
    options.max_context = 2_000;
    options.compaction_precompute_lead_tokens = 0;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "inspect and verify",
        &[tool_schema("read_file"), tool_schema("bash")],
        Some(&options),
    )
    .await
    .unwrap();

    assert_eq!(res.status, "completed");
    assert_eq!(res.final_text, "Completed after masking.");
    assert_eq!(res.turns, 6);

    let calls = engine.calls.lock().await;
    assert_eq!(calls.len(), 6);
    // Turn 6 (final landing) sees the masked Turn-1 observation.
    let turn6_msgs = &calls[5].1;
    let masked_tool = turn6_msgs
        .iter()
        .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("t1"))
        .expect("t1 tool message must remain present");
    assert!(
        masked_tool
            .content
            .starts_with("[Observation masked: src/a.rs (total: 300 lines) — "),
        "Turn 1 observation must be masked before the final turn: {}",
        masked_tool.content
    );

    let events = logger.read_all();
    // The mask event carries the exact engine-reported pre-mask footprint —
    // the scripted 1_900 prompt tokens from Turn 5, never an estimated count.
    let mask_event = events
        .iter()
        .find(|e| e["type"] == "observation_mask")
        .expect("expected observation_mask event");
    assert_eq!(
        mask_event["pre_mask_tokens"],
        serde_json::json!(1_900),
        "the mask event must carry the exact engine-reported pre-mask tokens: {events:?}"
    );
    assert!(
        !events.iter().any(|e| e["type"] == "context_compaction"),
        "must not compact when masking resolved pressure: {events:?}"
    );
    assert!(
        !events.iter().any(|e| e["type"] == "context_ceiling"),
        "must not trigger context_ceiling: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&state_root);
}

/// At 65%-80% context usage the destructive Tier-1 observation mask must
/// NOT fire: a too-low trigger nukes the KV prefix mid-context, forcing
/// expensive reprefills. 80% of 2_000 = 1_600 tokens: above the 1_700
/// mask watermark — no mask, no compaction.
#[tokio::test]
async fn tier1_observation_mask_does_not_fire_between_65_and_80_percent() {
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    // max_context = 2_000: mask watermark 1_700 (85%), compaction 1_800
    // (90%), ceiling 1_900 (95%). The prompt-token ramp (reported prompt 200 -> 1_300 -> 1_450 -> 1_550 ->
    // 1_600, i.e. 65%-80% of max_context) stays below 1_700, and the Turn-1
    // observation is sized small (1,050 bytes, ~350 tokens) so the total
    // footprint (last prompt + unaccounted tail) never reaches the mask
    // watermark. The pre-fix 60% (1_200) watermark would have fired mid-ramp.
    let engine = Arc::new(ScriptedEngine {
        responses: tokio::sync::Mutex::new(
            vec![
                comp_metrics(
                    "",
                    vec![tc("t1", "read_file", r#"{"path":"src/a.rs"}"#)],
                    200,
                ),
                comp_metrics("", vec![tc("t2", "bash", r#"{"cmd":"echo 2"}"#)], 1_300),
                comp_metrics("", vec![tc("t3", "bash", r#"{"cmd":"echo 3"}"#)], 1_450),
                comp_metrics("", vec![tc("t4", "bash", r#"{"cmd":"echo 4"}"#)], 1_550),
                comp_metrics("Done below the mask watermark.", Vec::new(), 1_600),
            ]
            .into(),
        ),
        calls: tokio::sync::Mutex::new(Vec::new()),
        reported_tokens: tokio::sync::Mutex::new(None),
        mask_aware_reported: None,
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let large_read = format!("src/a.rs (total: 100 lines)\n{}", "x".repeat(1_050));
    let executor = MockExecutor::new(vec![large_read, "ok2".into(), "ok3".into(), "ok4".into()]);

    let mut options = SessionOptions::with_state(state);
    options.max_context = 2_000;
    options.compaction_precompute_lead_tokens = 0;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "inspect and verify",
        &[tool_schema("read_file"), tool_schema("bash")],
        Some(&options),
    )
    .await
    .unwrap();

    assert_eq!(res.status, "completed");
    assert_eq!(res.turns, 5);

    // The large Turn-1 observation must still be fully intact (no masking).
    let calls = engine.calls.lock().await;
    let last_msgs = &calls[4].1;
    let t1 = last_msgs
        .iter()
        .find(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("t1"))
        .expect("t1 tool message must remain present");
    assert!(
        !t1.content.starts_with("[Observation masked"),
        "no destructive mask may fire below the 85% watermark: {}",
        t1.content.chars().take(80).collect::<String>()
    );

    let events = logger.read_all();
    assert!(
        !events.iter().any(|e| e["type"] == "observation_mask"),
        "must not emit observation_mask between 65% and 80%: {events:?}"
    );
    assert!(
        !events.iter().any(|e| e["type"] == "context_compaction"),
        "must not compact below the watermark: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&state_root);
}

#[tokio::test]
async fn tier2_in_flight_compaction_at_90_percent_runs_up_to_twice_and_continues() {
    let (state, _guard) = tmp_state();
    let state_root = state.root().to_path_buf();
    let logger = logger_for(&state);

    // max_context = 1_000 -> compact at 900, ceiling at 950.
    // All tool outputs are <= 256 bytes so Tier 1 masking frees 0 messages.
    // Cycle 1 (Turns 1..5): hits 905 >= 900 with 5 assistant turns (> 4) ->
    //   Compaction #1 call + Turn 6 continues.
    // Cycle 2 (Turns 6..10): hits 905 >= 900 with > 4 assistant turns ->
    //   Compaction #2 call + Turn 11 continues.
    // Cycle 3 (Turns 11..16): if it hits 900+ again after 2 compactions,
    //   compaction_count == 2 caps Tier 2, and the 95% ceiling handles 950+.
    let engine = Arc::new(ScriptedEngine {
        responses: tokio::sync::Mutex::new(
            vec![
                // Cycle 1 (turns 1..5)
                comp_metrics(
                    "",
                    vec![tc("e1", "edit_file", r#"{"path":"src/lib.rs"}"#)],
                    200,
                ),
                comp_metrics("", vec![tc("b2", "bash", r#"{"cmd":"t2"}"#)], 350),
                comp_metrics("", vec![tc("b3", "bash", r#"{"cmd":"t3"}"#)], 500),
                comp_metrics("", vec![tc("b4", "bash", r#"{"cmd":"t4"}"#)], 650),
                comp_metrics("", vec![tc("b5", "bash", r#"{"cmd":"t5"}"#)], 905),
                // Tier 2 Compaction #1 response
                comp_metrics("Checkpoint 1: edited src/lib.rs.", Vec::new(), 860),
                // Cycle 2 (turns 6..10)
                comp_metrics(
                    "",
                    vec![tc("e2", "write_file", r#"{"path":"src/main.rs"}"#)],
                    200,
                ),
                comp_metrics("", vec![tc("b7", "bash", r#"{"cmd":"t7"}"#)], 350),
                comp_metrics("", vec![tc("b8", "bash", r#"{"cmd":"t8"}"#)], 500),
                comp_metrics("", vec![tc("b9", "bash", r#"{"cmd":"t9"}"#)], 650),
                comp_metrics("", vec![tc("b10", "bash", r#"{"cmd":"t10"}"#)], 905),
                // Tier 2 Compaction #2 response
                comp_metrics("Checkpoint 2: wrote src/main.rs.", Vec::new(), 860),
                // Cycle 3 (turns 11..16): hits 905 (>= 900) then 955 (>= 950)
                comp_metrics("", vec![tc("b11", "bash", r#"{"cmd":"t11"}"#)], 200),
                comp_metrics("", vec![tc("b12", "bash", r#"{"cmd":"t12"}"#)], 350),
                comp_metrics("", vec![tc("b13", "bash", r#"{"cmd":"t13"}"#)], 500),
                comp_metrics("", vec![tc("b14", "bash", r#"{"cmd":"t14"}"#)], 650),
                comp_metrics("", vec![tc("b15", "bash", r#"{"cmd":"t15"}"#)], 905),
                // At top of turn 16: compaction_count == 2 -> no 3rd compaction;
                // 905 < 950 so turn 16 runs normally and pushes to 955 -> ceiling at turn 17.
                comp_metrics("", vec![tc("b16", "bash", r#"{"cmd":"t16"}"#)], 955),
                comp_metrics("Finished at ceiling after 2 compactions.", Vec::new(), 960),
            ]
            .into(),
        ),
        calls: tokio::sync::Mutex::new(Vec::new()),
        reported_tokens: tokio::sync::Mutex::new(None),
        mask_aware_reported: None,
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec![
        "Edited src/lib.rs".into(),
        "ok2".into(),
        "ok3".into(),
        "ok4".into(),
        "ok5".into(),
        "Wrote src/main.rs".into(),
        "ok7".into(),
        "ok8".into(),
        "ok9".into(),
        "ok10".into(),
        "ok11".into(),
        "ok12".into(),
        "ok13".into(),
        "ok14".into(),
        "ok15".into(),
        "ok16".into(),
    ]);

    let mut options = SessionOptions::with_state(state);
    options.max_context = 1_000;
    // This test scripts the synchronous Tier-2 path exactly; pre-compute is
    // disabled so no background summary call desyncs the scripted responses.
    options.compaction_precompute_lead_tokens = 0;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "original task prompt",
        &[
            tool_schema("edit_file"),
            tool_schema("write_file"),
            tool_schema("bash"),
        ],
        Some(&options),
    )
    .await
    .unwrap();

    assert_eq!(res.status, "completed");
    assert_eq!(res.final_text, "Finished at ceiling after 2 compactions.");

    let calls = engine.calls.lock().await;
    // Call 5 (index 5) is Compaction #1: passes full tools & IN_FLIGHT_COMPACTION_PROMPT.
    assert_eq!(calls[5].2.len(), 3, "compaction call preserves tools");
    assert!(
        calls[5]
            .1
            .last()
            .unwrap()
            .content
            .contains("Working context budget has reached 90%")
    );
    // Call 6 (index 6) is Turn 6 after Compaction #1: the tail-preserving
    // inline fallback keeps the checkpoint envelope (original prompt, receipt,
    // checkpoint, tail note) plus the verbatim recent tail.
    let turn6 = &calls[6].1;
    assert!(
        turn6[1].content.starts_with(
            "original task prompt\n\n[In-Flight Checkpoint #1]\nMutated files: src/lib.rs\nCheckpoint 1: edited src/lib.rs."
        ),
        "{}",
        turn6[1].content
    );
    assert!(turn6[1].content.contains("retained verbatim below"));
    assert!(
        turn6.len() > 2,
        "the inline fallback preserves the verbatim tail: {} messages",
        turn6.len()
    );
    // Call 12 (index 12) is Turn 11 after Compaction #2: prior Checkpoint #1 stripped.
    let turn11 = &calls[12].1;
    assert!(!turn11[1].content.contains("[In-Flight Checkpoint #1]"));
    assert!(
        turn11[1].content.starts_with(
            "original task prompt\n\n[In-Flight Checkpoint #2]\nMutated files: src/main.rs\nCheckpoint 2: wrote src/main.rs."
        ),
        "{}",
        turn11[1].content
    );

    let events = logger.read_all();
    let compactions: Vec<_> = events
        .iter()
        .filter(|e| e["type"] == "context_compaction")
        .collect();
    assert_eq!(
        compactions.len(),
        2,
        "must cap at 2 compactions: {events:?}"
    );
    assert_eq!(compactions[0]["compaction_index"], 1);
    assert_eq!(compactions[1]["compaction_index"], 2);
    assert!(events.iter().any(|e| e["type"] == "context_ceiling"));
    let _ = std::fs::remove_dir_all(&state_root);
}

/// Invariant: the transient-SSE retry in
/// `chat_turn_with_sse_retry` must run under the same wall-clock ceiling as
/// the primary call. Before the fix the retry was a bare
/// `engine.chat_with_options(...).await?` with no timeout: when the retry
/// stalled, the session froze forever even with `turn_timeout_secs` set
/// (the watchdog only bounded the primary call).
#[tokio::test]
async fn sse_retry_is_bounded_by_turn_timeout() {
    /// First call fails with a transient SSE error; the retry stalls forever.
    struct SseFailThenHangEngine {
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl ChatEngine for SseFailThenHangEngine {
        async fn chat(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            Err(EngineError::Sse("transient stream reset".into()))
        }

        async fn chat_with_options(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _effort: Option<&str>,
            _options: crate::engine::ChatOptions,
        ) -> Result<Completion, EngineError> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                // Primary: transient SSE failure -> exactly one retry.
                Err(EngineError::Sse("transient stream reset".into()))
            } else {
                // Retry: stalls forever; only the turn timeout can end it.
                std::future::pending::<()>().await;
                Ok(ok_comp())
            }
        }
    }

    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let mut opts = SessionOptions::with_state(state.clone());
    opts.turn_timeout_secs = Some(1);

    let engine = Arc::new(SseFailThenHangEngine {
        calls: std::sync::atomic::AtomicUsize::new(0),
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let res = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        run_session(
            &engine_handle,
            &MockExecutor::new(vec![]),
            &logger,
            "sys",
            "do the thing",
            &[],
            Some(&opts),
        ),
    )
    .await
    .expect("the SSE retry must honor turn_timeout_secs instead of hanging the session");
    assert!(res.is_err(), "a stalled retry must surface as an error");
    assert_eq!(
        engine.calls.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "exactly one transient retry must be issued"
    );
}

#[tokio::test]
async fn invalid_tool_call_arguments_are_normalized_and_answered_with_retry_error() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let engine = Arc::new(RecordingEngine::new(
        vec![
            // Truncated JSON arguments — the exact poison class that 400s
            // upstream `/chat/completions` when replayed in history.
            comp("", vec![tc("c1", "bash", r#"{"command": "ls"#)]),
            comp("Recovered.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    // The executor must NEVER see the invalid call.
    let executor = MockExecutor::new(Vec::new());

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "do the thing",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.final_text, "Recovered.");
    assert_eq!(res.status, "completed");
    assert!(
        executor.calls().await.is_empty(),
        "invalid tool call must not be dispatched to the executor"
    );

    // The second engine call's history must carry a normalized object and an
    // explicit retry-error tool result — no raw truncated JSON anywhere.
    let second_call_msgs = &recorder.calls.lock().await[1].messages;
    let assistant = second_call_msgs
        .iter()
        .find(|m| m.role == "assistant" && !m.tool_calls.is_empty())
        .expect("assistant tool-call message");
    let args = &assistant.tool_calls[0].arguments;
    let parsed: serde_json::Value = serde_json::from_str(args).unwrap();
    assert!(
        parsed.is_object(),
        "stored arguments must be a JSON object, got {args}"
    );
    assert_eq!(
        parsed
            .get(crate::engine::RAW_ARGUMENTS_KEY)
            .and_then(|v| v.as_str()),
        Some(r#"{"command": "ls"#)
    );
    let tool_msg = second_call_msgs
        .iter()
        .find(|m| m.role == "tool")
        .expect("retry-error tool result");
    assert!(tool_msg.content.contains("not a valid JSON object"));
    assert_eq!(tool_msg.tool_call_id.as_deref(), Some("c1"));
}

#[tokio::test]
async fn non_object_json_tool_call_arguments_are_normalized_before_history() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let recorder = std::sync::Arc::new(CallRecorder::default());
    let engine = Arc::new(RecordingEngine::new(
        vec![
            comp("", vec![tc("c1", "bash", "null")]),
            comp("", vec![tc("c2", "bash", "[]")]),
            comp("", vec![tc("c3", "bash", r#""ls""#)]),
            comp("", vec![tc("c4", "bash", "42")]),
            comp("Done.", Vec::new()),
        ],
        recorder.clone(),
    ));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(Vec::new());

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "go",
        &[tool_schema("bash")],
        None,
    )
    .await
    .unwrap();
    assert_eq!(res.final_text, "Done.");

    // Every recorded engine call after the first must see only JSON-object
    // arguments in history — the poisoned payloads never propagate.
    for recorded in recorder.calls.lock().await.iter().skip(1) {
        for m in &recorded.messages {
            for tc in &m.tool_calls {
                let parsed: serde_json::Value =
                    serde_json::from_str(&tc.arguments).unwrap_or_else(|e| {
                        panic!("history arguments not JSON ({}): {}", e, tc.arguments)
                    });
                assert!(
                    parsed.is_object(),
                    "history arguments not a JSON object: {}",
                    tc.arguments
                );
            }
        }
    }
    assert!(executor.calls().await.is_empty());
}

/// The retry call itself is wrapped in the same wall-clock ceiling: when the
/// retry stalls past `turn_timeout_secs`, the stall surfaces as a typed
/// `Http { status: 408 }` instead of hanging the turn forever.
#[tokio::test]
async fn watchdog_retry_timeout_surfaces_http_408() {
    struct HangOnRetryEngine {
        calls: std::sync::atomic::AtomicUsize,
    }
    #[async_trait]
    impl ChatEngine for HangOnRetryEngine {
        async fn chat(
            &self,
            messages: &[Message],
            tools: &[ToolSchema],
            stream: bool,
            effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.chat_with_options(
                messages,
                tools,
                stream,
                effort,
                crate::engine::ChatOptions {
                    max_tokens: None,
                    max_turn_reasoning_tokens: None,
                    stream_chunk_idle_timeout: None,
                },
            )
            .await
        }

        async fn chat_with_options(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _effort: Option<&str>,
            _options: crate::engine::ChatOptions,
        ) -> Result<Completion, EngineError> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                // Primary: stalls past the ceiling -> triggers the retry.
                std::future::pending::<()>().await;
                unreachable!("the primary must be cancelled by the watchdog timeout")
            }
            // Retry: hangs too; only the retry-side ceiling can end the call.
            std::future::pending::<()>().await;
            unreachable!("the retry must be cancelled by the watchdog timeout")
        }
    }

    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = HangOnRetryEngine {
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let err = chat_with_watchdog(
        &engine,
        &[],
        &[],
        None,
        &TurnBudget {
            timeout: Duration::from_secs(1),
            reasoning_tokens: 0,
        },
        &logger,
        1,
    )
    .await
    .unwrap_err();
    match err {
        EngineError::Http { status, body } => {
            assert_eq!(status, 408);
            assert!(body.contains("1s"), "body must name the ceiling: {body}");
        }
        other => panic!("expected Http 408, got {other:?}"),
    }
    assert_eq!(
        engine.calls.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "primary + exactly one retry"
    );
}

/// A mid-stream `ReasoningBudgetExceeded` from the primary is retried once;
/// when the retry ALSO exceeds the budget, the watchdog converts the double
/// failure into a graceful `length` completion carrying the retry's token
/// count instead of surfacing an error.
#[tokio::test]
async fn watchdog_reasoning_budget_double_exhaustion_lands_gracefully() {
    struct AlwaysOverBudgetEngine {
        calls: std::sync::atomic::AtomicUsize,
    }
    #[async_trait]
    impl ChatEngine for AlwaysOverBudgetEngine {
        async fn chat(
            &self,
            messages: &[Message],
            tools: &[ToolSchema],
            stream: bool,
            effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.chat_with_options(
                messages,
                tools,
                stream,
                effort,
                crate::engine::ChatOptions {
                    max_tokens: None,
                    max_turn_reasoning_tokens: None,
                    stream_chunk_idle_timeout: None,
                },
            )
            .await
        }

        async fn chat_with_options(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _effort: Option<&str>,
            _options: crate::engine::ChatOptions,
        ) -> Result<Completion, EngineError> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(EngineError::ReasoningBudgetExceeded {
                tokens: 900 + n as u64,
                limit: 512,
            })
        }
    }

    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = AlwaysOverBudgetEngine {
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let res = chat_with_watchdog(
        &engine,
        &[],
        &[],
        None,
        &TurnBudget {
            timeout: Duration::from_secs(0),
            reasoning_tokens: 512,
        },
        &logger,
        1,
    )
    .await
    .expect("double exhaustion must land as a graceful length completion");
    assert_eq!(res.finish_reason.as_deref(), Some("length"));
    assert!(res.content.is_empty());
    assert_eq!(
        res.metrics.reasoning_tokens,
        Some(901),
        "the graceful completion must carry the retry's token count"
    );
    assert_eq!(
        engine.calls.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "primary + exactly one retry"
    );
}

/// When the retry fails with anything OTHER than a second budget exhaustion
/// (here a repetition loop), the error propagates unchanged instead of being
/// masked by the graceful `length` completion.
#[tokio::test]
async fn watchdog_reasoning_budget_retry_other_error_propagates() {
    struct BudgetThenLoopEngine {
        calls: std::sync::atomic::AtomicUsize,
    }
    #[async_trait]
    impl ChatEngine for BudgetThenLoopEngine {
        async fn chat(
            &self,
            messages: &[Message],
            tools: &[ToolSchema],
            stream: bool,
            effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.chat_with_options(
                messages,
                tools,
                stream,
                effort,
                crate::engine::ChatOptions {
                    max_tokens: None,
                    max_turn_reasoning_tokens: None,
                    stream_chunk_idle_timeout: None,
                },
            )
            .await
        }

        async fn chat_with_options(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _effort: Option<&str>,
            _options: crate::engine::ChatOptions,
        ) -> Result<Completion, EngineError> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                Err(EngineError::ReasoningBudgetExceeded {
                    tokens: 700,
                    limit: 512,
                })
            } else {
                Err(EngineError::RepetitionLoop {
                    kind: "pattern".into(),
                    pattern: "stuck".into(),
                    count: 6,
                })
            }
        }
    }

    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = BudgetThenLoopEngine {
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let err = chat_with_watchdog(
        &engine,
        &[],
        &[],
        None,
        &TurnBudget {
            timeout: Duration::from_secs(0),
            reasoning_tokens: 512,
        },
        &logger,
        1,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, EngineError::RepetitionLoop { .. }),
        "the retry's repetition loop must propagate: {err:?}"
    );
    assert_eq!(
        engine.calls.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "primary + exactly one retry"
    );
}

// ---------------------------------------------------------------------------
// Slice 4C-2: background pre-computed compaction with verbatim recent tail.
// ---------------------------------------------------------------------------

/// Engine whose responses are a plain FIFO of results: either an
/// [`EngineError`] to fail a call, or a scripted completion. Every call is
/// recorded for deterministic post-run assertions.
struct PrecomputeEngine {
    responses: tokio::sync::Mutex<VecDeque<Result<Completion, EngineError>>>,
    calls: tokio::sync::Mutex<Vec<Vec<Message>>>,
    /// The engine-reported prompt-token count the session's tier gates read
    /// for the *current* message list, advanced on every main `chat` call so
    /// each turn observes the scripted watermark crossing deterministically.
    reported_tokens: tokio::sync::Mutex<Option<usize>>,
    /// Per-main-call `(response, reported_tokens)` pairs consumed in order
    /// by [`PrecomputeEngine::scripted`].
    scripted_pairs: tokio::sync::Mutex<VecDeque<(Completion, usize)>>,
    /// Dedicated response for the background precompute call (kept out of
    /// the main queue so main-turn scripting stays in dispatch order).
    precompute_response: tokio::sync::Mutex<Option<Completion>>,
    /// When true, the background precompute call fails instead of returning
    /// a summary (drives the degrade-to-fresh-compaction path).
    precompute_error: std::sync::atomic::AtomicBool,
}

impl PrecomputeEngine {
    fn new(responses: Vec<Result<Completion, EngineError>>) -> Self {
        Self {
            responses: tokio::sync::Mutex::new(responses.into()),
            calls: tokio::sync::Mutex::new(Vec::new()),
            reported_tokens: tokio::sync::Mutex::new(None),
            scripted_pairs: tokio::sync::Mutex::new(VecDeque::new()),
            precompute_response: tokio::sync::Mutex::new(None),
            precompute_error: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Build an engine whose main `chat` calls pop `(response, reported)`
    /// pairs: the response is returned and `reported` becomes the
    /// engine-reported prompt-token count the session's tier gates observe
    /// for the next turn's token check.
    fn scripted(responses: Vec<(Completion, usize)>) -> Self {
        let mut engine = Self::new(Vec::new());
        let mut main = Vec::new();
        for (completion, reported) in responses {
            if completion.content.contains("PRECOMPUTED SUMMARY") {
                *engine.precompute_response.get_mut() = Some(completion);
            } else {
                main.push((completion, reported));
            }
        }
        engine.responses =
            tokio::sync::Mutex::new(main.iter().map(|(c, _)| Ok(clone_completion(c))).collect());
        engine.scripted_pairs = tokio::sync::Mutex::new(main.into());
        engine
    }
}

#[async_trait]
impl ChatEngine for PrecomputeEngine {
    async fn chat(
        &self,
        messages: &[Message],
        _tools: &[ToolSchema],
        _stream: bool,
        _effort: Option<&str>,
    ) -> Result<Completion, EngineError> {
        self.calls.lock().await.push(messages.to_vec());
        let is_precompute = messages
            .last()
            .is_some_and(|m| m.content.contains("Background checkpoint precompute"));
        if is_precompute {
            if self
                .precompute_error
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(EngineError::Sse("engine down".into()));
            }
            return self
                .precompute_response
                .lock()
                .await
                .take()
                .ok_or_else(|| EngineError::Malformed("no scripted precompute response".into()));
        }
        // Advance the reported-token script: the next turn's tier check
        // observes this turn's scripted watermark position.
        if let Some((_, reported)) = self.scripted_pairs.lock().await.pop_front() {
            *self.reported_tokens.lock().await = Some(reported);
        }
        self.responses
            .lock()
            .await
            .pop_front()
            .unwrap_or_else(|| Err(EngineError::Malformed("no scripted response".into())))
    }

    /// The session's tier gates only open when the engine reports exact
    /// prompt tokens; `reported_tokens` carries the scripted position for
    /// the current message list.
    async fn count_tokens(&self, _messages: &[Message], _tools: &[ToolSchema]) -> Option<usize> {
        *self.reported_tokens.lock().await
    }
}

/// Deep-ish clone of a scripted [`Completion`] (every field is `Clone`).
fn clone_completion(c: &Completion) -> Completion {
    Completion {
        content: c.content.clone(),
        reasoning_content: c.reasoning_content.clone(),
        tool_calls: c.tool_calls.clone(),
        finish_reason: c.finish_reason.clone(),
        metrics: crate::engine::Metrics {
            ttft_ms: c.metrics.ttft_ms,
            total_ms: c.metrics.total_ms,
            tokens_per_sec: c.metrics.tokens_per_sec,
            prompt_tokens: c.metrics.prompt_tokens,
            cached_tokens: c.metrics.cached_tokens,
            completion_tokens: c.metrics.completion_tokens,
            reasoning_tokens: c.metrics.reasoning_tokens,
            ..crate::engine::Metrics::default()
        },
    }
}

/// Crossing the lead window spawns exactly one background precompute call
/// (no tool dispatch of its own), and a second turn inside the window never
/// spawns a competing precompute while one is already held. Multi-thread
/// runtime: the spawned precompute task must be polled concurrently with
/// the session loop, which a current-thread runtime cannot guarantee.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn precompute_spawns_when_crossing_lead_window() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    // max_context 20_000 -> compaction watermark 18_000, lead 4_000 ->
    // window opens at 14_000. Turns 1-2 land inside the window; turn 3
    // clears it without ever reaching the watermark.
    // Each pair: (main-turn response, the reported token count the next
    // turn's tier check observes). Turn 1 reports 10_000 (below the 14_000
    // window opening); turn 2 reports 14_100 (window crossed -> precompute
    // spawns); turn 3 reports 14_300 (handle already held -> no second
    // spawn); turn 4 reports 14_500 and lands.
    let engine = Arc::new(PrecomputeEngine::scripted(vec![
        (
            comp_metrics("", vec![tc("t1", "bash", r#"{"cmd":"t1"}"#)], 10_000),
            10_000,
        ),
        (
            comp_metrics("", vec![tc("t2", "bash", r#"{"cmd":"t2"}"#)], 14_100),
            14_100,
        ),
        (
            comp_metrics("", vec![tc("t3", "bash", r#"{"cmd":"t3"}"#)], 14_300),
            14_300,
        ),
        (comp_metrics("done", Vec::new(), 14_500), 14_500),
        (comp_metrics("precomputed checkpoint", Vec::new(), 0), 0),
    ]));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["ok1".into(), "ok2".into(), "ok3".into()]);

    let mut options = SessionOptions::with_state(state.clone());
    options.max_context = 20_000;
    options.compaction_precompute_lead_tokens = 4_000;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "task",
        &[tool_schema("bash")],
        Some(&options),
    )
    .await
    .unwrap();
    assert_eq!(res.status, "completed");

    let calls = engine.calls.lock().await;
    let precomputes: Vec<_> = calls
        .iter()
        .filter(|m| {
            m.last()
                .is_some_and(|last| last.content.contains("Background checkpoint precompute"))
        })
        .collect();
    assert_eq!(
        precomputes.len(),
        1,
        "exactly one background precompute despite two in-window turns: {calls:?}"
    );

    let events = logger.read_all();
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "compaction_precompute_started")
            .count(),
        1
    );
    let _ = std::fs::remove_dir_all(state.root());
}

/// The compaction trigger installs the precomputed summary with the verbatim
/// recent tail and the ground-truth `Mutated files:` receipt without any
/// extra summary engine call. Multi-thread runtime: the precompute task must
/// complete (and be awaitable) while the session loop keeps running.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ceiling_swap_reuses_precomputed_summary_with_verbatim_tail() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    // max_context 20_000 -> watermark 18_000, lead 4_000 -> window from
    // 14_000. Turn 5 reports 18_100: the very next check triggers the swap.
    // Dispatch order: main turns 1-5 consume responses 1-5; the background
    // precompute (spawned when turn 2 crosses into the lead window) consumes
    // response 6; the post-swap final turn consumes response 7.
    let engine = Arc::new(PrecomputeEngine::scripted(vec![
        (
            comp_metrics(
                "",
                vec![tc("e1", "edit_file", r#"{"path":"src/lib.rs"}"#)],
                200,
            ),
            200,
        ),
        (
            comp_metrics("", vec![tc("t2", "bash", r#"{"cmd":"t2"}"#)], 14_100),
            14_100,
        ),
        (
            comp_metrics("", vec![tc("t3", "bash", r#"{"cmd":"t3"}"#)], 14_300),
            14_300,
        ),
        (
            comp_metrics("", vec![tc("t4", "bash", r#"{"cmd":"t4"}"#)], 14_500),
            14_500,
        ),
        (
            comp_metrics("", vec![tc("t5", "bash", r#"{"cmd":"t5"}"#)], 18_100),
            18_100,
        ),
        // The background precompute result, consumed by the zero-pause swap.
        (comp_metrics("PRECOMPUTED SUMMARY", Vec::new(), 0), 0),
        (comp_metrics("final answer", Vec::new(), 0), 0),
    ]));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec![
        "edited".into(),
        "ok2".into(),
        "ok3".into(),
        "ok4".into(),
        "ok5".into(),
    ]);

    let mut options = SessionOptions::with_state(state.clone());
    options.max_context = 20_000;
    options.compaction_precompute_lead_tokens = 4_000;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "task prompt",
        &[tool_schema("edit_file"), tool_schema("bash")],
        Some(&options),
    )
    .await
    .unwrap();
    assert_eq!(res.status, "completed");
    assert_eq!(res.final_text, "final answer");

    let calls = engine.calls.lock().await;
    // Every engine call after the precompute spawn is either the precompute
    // or a main turn: no extra inline summary call happened.
    let summary_calls: Vec<_> = calls
        .iter()
        .filter(|m| {
            m.last().is_some_and(|last| {
                last.content
                    .contains("Working context budget has reached 90%")
            })
        })
        .collect();
    assert!(
        summary_calls.is_empty(),
        "the swap must not pay an inline summary call: {calls:?}"
    );

    // The post-compaction main turn carries the checkpoint envelope: the
    // ground-truth receipt, the precomputed summary, and the verbatim tail.
    let turn6 = calls
        .iter()
        .find(|m| {
            m.get(1).is_some_and(|l| {
                l.role == "user" && l.content.contains("[In-Flight Checkpoint #1]")
            })
        })
        .expect("post-compaction turn");
    let checkpoint = &turn6[1].content;
    assert!(
        checkpoint.contains("Mutated files: src/lib.rs"),
        "{checkpoint}"
    );
    assert!(checkpoint.contains("PRECOMPUTED SUMMARY"), "{checkpoint}");
    // The envelope carries only a compact tail-count note: the tail itself
    // lives exactly once, as the verbatim messages that follow.
    assert!(
        checkpoint.contains("retained verbatim below"),
        "{checkpoint}"
    );
    assert!(!checkpoint.contains("ok5"), "{checkpoint}");
    let tail_roles: Vec<&str> = turn6[2..].iter().map(|m| m.role.as_str()).collect();
    assert!(
        tail_roles.contains(&"tool") && tail_roles.contains(&"assistant"),
        "verbatim tail messages survive the swap: {tail_roles:?}"
    );
    assert!(
        turn6[2..].iter().any(|m| m.content.contains("ok5")),
        "the verbatim tail carries the live messages: {:?}",
        turn6[2..].iter().map(|m| &m.content).collect::<Vec<_>>()
    );

    let events = logger.read_all();
    let compactions: Vec<_> = events
        .iter()
        .filter(|e| e["type"] == "context_compaction")
        .collect();
    assert_eq!(compactions.len(), 1, "{events:?}");
    assert_eq!(compactions[0]["precomputed"], serde_json::json!(true));
    let _ = std::fs::remove_dir_all(state.root());
}

/// A failed precompute degrades to the fresh inline compaction path: the
/// inline checkpoint call runs over the summarized prefix, the tail-preserving
/// checkpoint is installed, and the ground-truth receipt is preserved.
/// Multi-thread runtime: the failing precompute task must actually run before
/// the degrade path is observed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_precompute_degrades_to_fresh_compaction() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    let engine = Arc::new(PrecomputeEngine::scripted(vec![
        (
            comp_metrics(
                "",
                vec![tc("e1", "edit_file", r#"{"path":"src/lib.rs"}"#)],
                200,
            ),
            200,
        ),
        (
            comp_metrics("", vec![tc("t2", "bash", r#"{"cmd":"t2"}"#)], 14_100),
            14_100,
        ),
        (
            comp_metrics("", vec![tc("t3", "bash", r#"{"cmd":"t3"}"#)], 14_300),
            14_300,
        ),
        (
            comp_metrics("", vec![tc("t4", "bash", r#"{"cmd":"t4"}"#)], 14_500),
            14_500,
        ),
        (
            comp_metrics("", vec![tc("t5", "bash", r#"{"cmd":"t5"}"#)], 18_100),
            18_100,
        ),
        // The fresh inline compaction call succeeds.
        (comp_metrics("FRESH CHECKPOINT", Vec::new(), 0), 0),
        (comp_metrics("final answer", Vec::new(), 0), 0),
    ]));
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    // The precompute call (spawned after turn 2 crosses into the lead
    // window) fails: its dedicated response slot carries the error.
    engine
        .precompute_error
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let executor = MockExecutor::new(vec![
        "edited".into(),
        "ok2".into(),
        "ok3".into(),
        "ok4".into(),
        "ok5".into(),
    ]);

    let mut options = SessionOptions::with_state(state.clone());
    options.max_context = 20_000;
    options.compaction_precompute_lead_tokens = 4_000;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "task prompt",
        &[tool_schema("edit_file"), tool_schema("bash")],
        Some(&options),
    )
    .await
    .unwrap();
    assert_eq!(res.status, "completed");

    let calls = engine.calls.lock().await;
    let inline_summary = calls
        .iter()
        .find(|m| {
            m.last().is_some_and(|last| {
                last.content
                    .contains("Working context budget has reached 90%")
            })
        })
        .expect("the degraded path runs the fresh inline compaction call");
    assert!(inline_summary.last().is_some());

    let turn6 = calls
        .iter()
        .find(|m| {
            m.get(1).is_some_and(|l| {
                l.role == "user" && l.content.contains("[In-Flight Checkpoint #1]")
            })
        })
        .expect("post-compaction turn");
    let checkpoint = &turn6[1].content;
    assert!(
        checkpoint.contains("Mutated files: src/lib.rs"),
        "{checkpoint}"
    );
    assert!(checkpoint.contains("FRESH CHECKPOINT"), "{checkpoint}");
    // The degraded inline fallback is tail-preserving too: the checkpoint
    // envelope carries the tail note and the verbatim recent turns follow.
    assert!(
        checkpoint.contains("retained verbatim below"),
        "{checkpoint}"
    );
    assert!(
        turn6.len() > 2,
        "the degraded inline path keeps the verbatim tail: {turn6:?}"
    );
    assert!(
        turn6[2..].iter().any(|m| m.content.contains("ok5")),
        "the verbatim tail carries the live messages: {:?}",
        turn6[2..].iter().map(|m| &m.content).collect::<Vec<_>>()
    );

    let events = logger.read_all();
    let compactions: Vec<_> = events
        .iter()
        .filter(|e| e["type"] == "context_compaction")
        .collect();
    assert_eq!(compactions.len(), 1, "{events:?}");
    assert_eq!(compactions[0]["precomputed"], serde_json::json!(false));
    let _ = std::fs::remove_dir_all(state.root());
}

/// A session that ends while the background precompute is still in flight
/// aborts it: the precompute engine call never completes. Multi-thread
/// runtime: the parked precompute task must be polled (and parked) before
/// the session's exit abort can be observed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_exit_aborts_inflight_precompute() {
    let (state, _guard) = tmp_state();
    let logger = logger_for(&state);
    // The precompute call parks on a barrier that only the test releases —
    // after `run_session` returns, proving the exit abort cancelled it.
    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    struct ParkingEngine {
        barrier: std::sync::Arc<tokio::sync::Barrier>,
        precompute_started: std::sync::Arc<std::sync::atomic::AtomicBool>,
        precompute_done: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Counts main turns: turn 1 carries a tool call, turn 2 lands the
        /// final answer so the session ends while the precompute is parked.
        turns: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl ChatEngine for ParkingEngine {
        async fn chat(
            &self,
            messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            let is_precompute = messages
                .last()
                .is_some_and(|m| m.content.contains("Background checkpoint precompute"));
            if is_precompute {
                self.precompute_started
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                self.barrier.wait().await;
                self.precompute_done
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(comp("", Vec::new()))
            } else {
                let n = self.turns.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    Ok(comp_metrics(
                        "",
                        vec![tc("t1", "bash", r#"{"cmd":"t1"}"#)],
                        14_100,
                    ))
                } else {
                    Ok(comp("done", Vec::new()))
                }
            }
        }

        /// The session's tier gates read the engine-reported prompt tokens;
        /// report the in-window count so the lead window opens on turn 1.
        async fn count_tokens(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
        ) -> Option<usize> {
            Some(14_100)
        }
    }

    let engine = Arc::new(ParkingEngine {
        barrier: std::sync::Arc::clone(&barrier),
        precompute_started: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        precompute_done: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        turns: std::sync::atomic::AtomicUsize::new(0),
    });
    let engine_handle: Arc<dyn crate::runner::ChatEngine> = engine.clone();
    let executor = MockExecutor::new(vec!["ok1".into()]);

    let mut options = SessionOptions::with_state(state.clone());
    options.max_context = 20_000;
    options.compaction_precompute_lead_tokens = 4_000;

    let res = run_session(
        &engine_handle,
        &executor,
        &logger,
        "sys",
        "task",
        &[tool_schema("bash")],
        Some(&options),
    )
    .await
    .unwrap();
    assert_eq!(res.status, "completed");
    assert!(
        engine
            .precompute_started
            .load(std::sync::atomic::Ordering::SeqCst),
        "the in-window turn must have spawned the precompute"
    );
    // The exit abort cancelled the parked precompute: releasing the barrier
    // cannot resurrect it.
    let _ = tokio::time::timeout(std::time::Duration::from_millis(50), barrier.wait()).await;
    assert!(
        !engine
            .precompute_done
            .load(std::sync::atomic::Ordering::SeqCst)
    );
    let _ = std::fs::remove_dir_all(state.root());
}
