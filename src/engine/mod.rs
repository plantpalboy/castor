//! Engine orchestration: one OpenAI-compatible wire contract plus lifecycle.

pub mod backend;
pub mod lifecycle;
pub mod provider;
pub mod sanitize;
pub mod tls;

pub use backend::EngineProfile;
pub use lifecycle::{EngineLifecycle, LifecycleError, foreign_command_hint};
pub use provider::{
    ChatOptions, Completion, EngineClient, EngineError, EngineTiming, Message, Metrics,
    RAW_ARGUMENTS_KEY, TimingSource, ToolCall, ToolSchema, sanitize_tool_call_arguments,
};

pub use sanitize::{Repetition, RepetitionDetector};
/// Shared baseline `Config` for engine unit tests: one canonical literal the
/// backend, lifecycle, and provider test modules clone and adjust, so the
/// 40-field shape lives in exactly one place.
#[cfg(test)]
pub(crate) fn test_config() -> crate::config::Config {
    crate::config::Config {
        model: None,
        base_url: None,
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
        ports: crate::config::Ports::default(),
        max_concurrent_tasks: 1,
        tool_prefix: String::new(),
        searxng_url: None,
        brave_api_key: None,
        boot_timeout_secs: 180,
        dgi_enabled: true,
        dgi_reject_margin: 1.5,
        dgi_bypass_warm_session: false,
        dgi_reasoning_effort: "low".to_string(),
        dgi_timeout_secs: 30,
        dgi_fail_open: false,
        reasoning_open_tag: concat!("<th", "ink>").to_string(),
        reasoning_close_tag: concat!("</th", "ink>").to_string(),
        turn_timeout_secs: 600,
        max_turn_reasoning_tokens: 16384,
        tool_spill_bytes: 16384,
        workspace_skeleton_prefix: true,
        dgi_admit_cache_size: 256,
        bash_timeout_ms: 30_000,
        bash_bg_promote_on_timeout: true,
        bash_bg_finish_nudges: 3,
        ast_gate_mode: crate::config::AstGateMode::SpanWorsening,
        cpg_cache_enabled: true,
        compaction_precompute_lead_tokens: 60_000,
        compaction_tail_share: 0.4,
        web_search_timeout_secs: 10,
        session_archive_after_days: 7,
        session_compression_level: 19,
        extra_body: None,
        sandbox_level: crate::config::SandboxLevel::default(),
        sandbox_allow_network: None,
        sandbox_allow_ssh: None,
        sandbox_extra_read_paths: Vec::new(),
        sandbox_extra_write_paths: Vec::new(),
        sandbox_env_passthrough: Vec::new(),
        sandbox_fail_closed: None,
        state_dir: std::path::PathBuf::from("/tmp/castor-test"),
    }
}
