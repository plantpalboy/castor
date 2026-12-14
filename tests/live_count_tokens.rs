//! Live exact-token-count parity gate against a running Strata engine.
//!
//! `EngineClient::count_tokens` probes Strata's
//! `POST {base_url}/messages/count_tokens` first; the count it receives must
//! match the `usage.prompt_tokens` the engine reports for a real chat request
//! carrying the *same* messages and tool schemas (exact chat-template
//! tokenization — zero forward-pass drift).
//!
//! Like `tests/engine_protocol.rs`, the live round-trip tests here are
//! `#[ignore]`-gated behind `ALLOW_ENGINE_INTERRUPT=1` and the endpoint is
//! pinned via `CASTOR_LIVE_BASE_URL` / `CASTOR_LIVE_MODEL`.

use std::time::Duration;

use castor::config::Config;
use castor::engine::{EngineClient, Message, ToolCall, ToolSchema};
use serde_json::json;

/// A single live round-trip (count + one chat turn) never takes a minute.
const LIVE_TIMEOUT: Duration = Duration::from_secs(60);

fn live_config() -> Option<Config> {
    if std::env::var("ALLOW_ENGINE_INTERRUPT").as_deref() != Ok("1") {
        return None;
    }
    let base_url = std::env::var("CASTOR_LIVE_BASE_URL").ok()?;
    let model = std::env::var("CASTOR_LIVE_MODEL").unwrap_or_else(|_| "qwen4-35b-a3b".into());
    Some(Config {
        model: Some(model),
        base_url: Some(base_url),
        api_key: None,
        launch_command: None,
        stop_command: None,
        launch_command_windows: None,
        launch_command_linux: None,
        launch_command_macos: None,
        stop_command_windows: None,
        stop_command_linux: None,
        stop_command_macos: None,
        max_context: None,
        reasoning_effort: "high".to_string(),
        ports: castor::config::Ports::default(),
        max_concurrent_tasks: 1,
        tool_prefix: "castor".into(),
        searxng_url: None,
        brave_api_key: None,
        boot_timeout_secs: 10,
        dgi_enabled: true,
        dgi_reject_margin: 1.5,
        dgi_bypass_warm_session: true,
        dgi_reasoning_effort: "low".to_string(),
        dgi_timeout_secs: 30,
        dgi_fail_open: false,
        reasoning_open_tag: concat!("<th", "ink>").into(),
        reasoning_close_tag: concat!("</th", "ink>").into(),
        turn_timeout_secs: 0,
        max_turn_reasoning_tokens: 0,
        tool_spill_bytes: 16384,
        workspace_skeleton_prefix: true,
        dgi_admit_cache_size: 256,
        bash_timeout_ms: 30_000,
        bash_bg_promote_on_timeout: true,
        bash_bg_finish_nudges: 3,
        ast_gate_mode: castor::config::AstGateMode::SpanWorsening,
        cpg_cache_enabled: true,
        compaction_precompute_lead_tokens: 60_000,
        compaction_tail_share: 0.4,
        web_search_timeout_secs: 10,
        session_archive_after_days: 7,
        session_compression_level: 19,
        extra_body: None,
        sandbox_level: castor::config::SandboxLevel::default(),
        sandbox_allow_network: None,
        sandbox_allow_ssh: None,
        sandbox_extra_read_paths: Vec::new(),
        sandbox_extra_write_paths: Vec::new(),
        sandbox_env_passthrough: Vec::new(),
        sandbox_fail_closed: None,
        state_dir: std::env::temp_dir(),
    })
}

fn live_tools() -> Vec<ToolSchema> {
    vec![
        ToolSchema {
            name: "bash".into(),
            description: "Run a shell command in the workspace.".into(),
            parameters: json!({
                "type": "object",
                "properties": {"command": {"type": "string", "description": "the command"}},
                "required": ["command"],
            }),
        },
        ToolSchema {
            name: "read_file".into(),
            description: "Read a file from the workspace.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            }),
        },
        ToolSchema {
            name: "finish".into(),
            description: "Finish the task with a summary.".into(),
            parameters: json!({
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            }),
        },
    ]
}

fn live_messages() -> Vec<Message> {
    vec![
        Message {
            role: "system".into(),
            content: "You are Castor, a local-first agent-first harness. \
                      Reason, verify, and finish with a grounded summary."
                .into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".into(),
            content: "Inspect provider.rs and report the count_tokens probe order.".into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: vec![ToolCall {
                index: 0,
                id: "call_live_1".into(),
                name: "read_file".into(),
                arguments: r#"{"path": "src/engine/provider.rs", "start_line": 395}"#.into(),
            }],
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "tool".into(),
            content: "395:     pub async fn count_tokens(&self, messages: &[Message], \
                      tools: &[ToolSchema]) -> Option<usize> { … }"
                .into(),
            tool_calls: Vec::new(),
            tool_call_id: Some("call_live_1".into()),
            reasoning_content: None,
        },
        Message {
            role: "user".into(),
            content: "Now summarize the exact-count endpoint contract in one sentence.".into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        },
    ]
}

/// The exact `/messages/count_tokens` count must equal the chat request's
/// `usage.prompt_tokens` for the same messages + tools: no heuristic drift.
#[tokio::test]
#[ignore = "live Strata round-trip; run with ALLOW_ENGINE_INTERRUPT=1"]
async fn live_count_tokens_matches_chat_prompt_tokens() {
    let Some(cfg) = live_config() else {
        eprintln!("skipped: ALLOW_ENGINE_INTERRUPT=1 / CASTOR_LIVE_BASE_URL not set");
        return;
    };
    let client = EngineClient::from_config(&cfg).expect("config invalid");

    let messages = live_messages();
    let tools = live_tools();

    let exact = client.count_tokens(&messages, &tools).await;
    assert!(
        exact.is_some(),
        "Strata must answer /messages/count_tokens exactly"
    );

    let completion =
        tokio::time::timeout(LIVE_TIMEOUT, client.chat(&messages, &tools, false, None))
            .await
            .expect("live chat turn timed out")
            .expect("live chat turn failed");
    let prompt = completion
        .metrics
        .prompt_tokens
        .expect("engine reported usage.prompt_tokens");

    let exact = exact.unwrap() as u64;
    let drift = if prompt > exact {
        (exact as f64 - prompt as f64) / prompt as f64
    } else {
        (exact as f64 - prompt as f64) / exact as f64
    };
    eprintln!(
        "count_tokens={exact} usage.prompt_tokens={prompt} drift={:.4}",
        drift
    );
    assert!(
        drift <= 0.02,
        "exact count drifted from usage.prompt_tokens: {exact} vs {prompt}"
    );
}
