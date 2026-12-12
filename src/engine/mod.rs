//! Engine orchestration: one OpenAI-compatible wire contract plus lifecycle.

pub mod backend;
pub mod lifecycle;
pub mod provider;
pub mod sanitize;

pub use backend::EngineProfile;
pub use lifecycle::{EngineLifecycle, LifecycleError, foreign_command_hint};
pub use provider::{
    ChatOptions, Completion, EngineClient, EngineError, EngineTiming, Message, Metrics,
    RAW_ARGUMENTS_KEY, TimingSource, ToolCall, ToolSchema, sanitize_tool_call_arguments,
};

pub use sanitize::{Repetition, RepetitionDetector};