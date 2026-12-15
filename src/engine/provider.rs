//! OpenAI-compatible chat client: streaming SSE and non-streaming.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{Value, json};
use thiserror::Error;

use crate::config::Config;

/// Per-request completion and reasoning-budget overrides passed to
/// [`EngineClient::chat_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChatOptions {
    /// Explicit `max_tokens` ceiling serialized on `/chat/completions` when `Some(n)` (`n > 0`).
    pub max_tokens: Option<u32>,
    /// Mid-stream reasoning-token cutoff (`Some(0)` disables; `None` uses the client's configured budget).
    pub max_turn_reasoning_tokens: Option<u32>,
    /// Per-chunk idle ceiling for the SSE stream: the turn fails when a
    /// single chunk is slower than this. `None` uses
    /// [`DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT`]; `Some(zero)` disables the
    /// ceiling entirely.
    pub stream_chunk_idle_timeout: Option<Duration>,
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("missing {field} in config")]
    MissingConfig { field: &'static str },
    #[error("upstream HTTP {status}: {body}")]
    Http { status: u16, body: String },
    #[error("connection to {url} failed: {source}")]
    Connect {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("invalid SSE frame: {0}")]
    Sse(String),
    #[error("malformed upstream response: {0}")]
    Malformed(String),
    #[error("runaway {kind} repetition loop detected after {count} repeats of {pattern:?}")]
    RepetitionLoop {
        kind: String,
        pattern: String,
        count: usize,
    },
    /// A replayed trace ran out of recorded responses before the runner
    /// finished. A clean, typed engine failure — never improvised content.
    #[error("trace exhausted: no more recorded responses")]
    TraceExhausted,
    #[error("turn reasoning budget exceeded ({tokens} > {limit} tokens)")]
    ReasoningBudgetExceeded { tokens: u64, limit: u32 },
    /// The SSE stream produced no chunk within the per-chunk idle ceiling.
    #[error("stream stalled: no chunk within {}s", .timeout.as_secs())]
    StreamStalled { timeout: Duration },
}

#[derive(Debug, Clone, Default)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Present on assistant messages that carry tool calls.
    pub tool_calls: Vec<ToolCall>,
    /// Present on tool-role messages; the id of the tool call being answered.
    pub tool_call_id: Option<String>,
    /// The assistant turn's interleaved reasoning trace (`reasoning_content`),
    /// echoed back on assistant messages so thinking models keep reasoning
    /// continuity across turns. `None` (or blank) serializes to no key at all,
    /// leaving the wire message byte-identical to a non-thinking shape. The
    /// persisted-history mirror ([`crate::runner::context::PersistedMessage`])
    /// carries the matching `skip_serializing_if = "Option::is_none"`.
    pub reasoning_content: Option<String>,
}

impl Message {
    /// Serialize to the OpenAI chat-completion message shape.
    pub fn to_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("role".into(), json!(self.role));
        if self.role == "assistant" && self.content.is_empty() {
            obj.insert("content".into(), Value::Null);
        } else if self.role == "user"
            && self
                .content
                .trim_start()
                .starts_with("[Visual Inspection Attachment: data:image/")
        {
            let trimmed = self.content.trim();
            if let Some(data_url) = trimmed
                .strip_prefix("[Visual Inspection Attachment: ")
                .and_then(|s| s.strip_suffix(']'))
            {
                obj.insert(
                    "content".into(),
                    json!([
                        {
                            "type": "text",
                            "text": "Inspect the attached image:"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url.trim()
                            }
                        }
                    ]),
                );
            } else {
                obj.insert("content".into(), json!(self.content));
            }
        } else {
            obj.insert("content".into(), json!(self.content));
        }
        if !self.tool_calls.is_empty() {
            obj.insert(
                "tool_calls".into(),
                json!(
                    self.tool_calls
                        .iter()
                        .map(|tc| tc.to_json())
                        .collect::<Vec<_>>()
                ),
            );
        }
        if let Some(id) = &self.tool_call_id {
            obj.insert("tool_call_id".into(), json!(id));
        }
        // Interleaved-reasoning passback: echo the assistant turn's
        // `reasoning_content` back so the model keeps its thinking continuity.
        // Blank/whitespace-only traces are dropped so the wire shape stays
        // byte-identical to a non-thinking completion.
        if let Some(rc) = self
            .reasoning_content
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            obj.insert("reasoning_content".into(), json!(rc));
        }
        Value::Object(obj)
    }
}

#[derive(Debug, Clone, Default)]
pub struct ToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Default ceiling for the gap between two chunks of one SSE stream: a
/// stalled engine cannot hang a turn forever, while a slow-but-alive stream
/// (each chunk inside the window) keeps running.
pub const DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

/// Explicit request timeout for the OpenAI-style `{server_root}/tokenize`
/// probe: the whole request (connect + body) must finish inside this window.
const TOKENIZE_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Explicit request timeout for the Anthropic-style
/// `{base_url}/messages/count_tokens` probe.
const COUNT_TOKENS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Generic memo of base URLs that answered a definitive negative to one
/// optional probe (404/405/501), so the probe runs at most once per process
/// per base URL instead of every turn. Poison-tolerant: a poisoned lock still
/// serves its recorded memos instead of panicking the turn.
#[derive(Default)]
struct UnsupportedMemo(Mutex<BTreeSet<String>>);

impl UnsupportedMemo {
    fn contains(&self, base_url: &str) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(base_url)
    }

    fn insert(&self, base_url: &str) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(base_url.to_string());
    }
}

/// Memoized engines that answered 404/405/501 to the Anthropic-style
/// `POST /messages/count_tokens` probe.
static STRATA_UNSUPPORTED_BASE_URLS: LazyLock<UnsupportedMemo> =
    LazyLock::new(UnsupportedMemo::default);

/// Memoized engines that answered 404/405/501 to the Seppia `GET /stats`
/// probe.
static SEPPIA_UNSUPPORTED_BASE_URLS: LazyLock<UnsupportedMemo> =
    LazyLock::new(UnsupportedMemo::default);

/// Short-lived memo of Seppia enrichment probe *failures* (timeout, broken
/// connection, bad JSON): non-Seppia engines pay one probe per TTL window
/// instead of one per turn, while a recovered engine is retried again after
/// the window expires.
static SEPPIA_PROBE_FAILURE_MEMO: LazyLock<Mutex<BTreeMap<String, Instant>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

/// TTL of the Seppia probe-failure memo.
const SEPPIA_FAILURE_TTL: Duration = Duration::from_secs(30);

fn seppia_failure_fresh(base: &str) -> bool {
    SEPPIA_PROBE_FAILURE_MEMO
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(base)
        .is_some_and(|marked| marked.elapsed() < SEPPIA_FAILURE_TTL)
}

#[cfg(not(test))]
fn seppia_failure_mark(base: &str) {
    SEPPIA_PROBE_FAILURE_MEMO
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(base.to_string(), Instant::now());
}

/// Test builds skip the failure memo entirely. The memo is keyed by
/// `base_url` and is process-global, while every test binds an ephemeral
/// loopback port: under load a port can be recycled onto a different
/// test's server, and a stale failure mark (or a 404 unsupported memo)
/// then silently suppresses the probe a later test asserts on. Production
/// keeps the memo; tests must observe every probe they set up.
#[cfg(test)]
fn seppia_failure_mark(_base: &str) {}

/// Outcome of the Strata `/messages/count_tokens` probe.
enum StrataCount {
    /// Exact engine token count from `{"input_tokens": N}`.
    Exact(usize),
    /// Endpoint answered 404/405 — the engine has no Strata tokenizer.
    Unsupported,
    /// The endpoint exists but the request failed; caller still tries `/tokenize`.
    Failed(EngineError),
}

/// Serialize a chat payload into the Anthropic content-block shape consumed by
/// Strata's `POST /messages/count_tokens`:
///
/// - `role == "system"` messages are hoisted into the top-level `system` string;
/// - assistant messages with tool calls become `text` + `tool_use` content blocks
///   (`input` is the parsed JSON of the streamed tool-call arguments);
/// - tool-role messages become `user` messages carrying a single `tool_result`
///   block, merged with any adjacent user message so roles alternate;
/// - OpenAI tool schemas `{type:"function", function:{name, description,
///   parameters}}` map to `{name, description, input_schema}`.
pub(crate) fn anthropic_count_tokens_payload(
    model: &str,
    messages: &[Message],
    tools: &[ToolSchema],
) -> Value {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out: Vec<Value> = Vec::new();
    // Index of the last emitted message, if it is an open `user` turn whose
    // content blocks can absorb more (for merged tool results).
    let mut open_user: Option<usize> = None;

    for m in messages {
        match m.role.as_str() {
            "system" => {
                open_user = None;
                if !m.content.is_empty() {
                    system_parts.push(m.content.clone());
                }
            }
            "assistant" => {
                open_user = None;
                let mut blocks = Vec::new();
                if !m.content.is_empty() {
                    blocks.push(json!({"type": "text", "text": m.content}));
                }
                for tc in &m.tool_calls {
                    let input: Value = serde_json::from_str(&tc.arguments)
                        .unwrap_or_else(|_| json!({"_raw": tc.arguments}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": input,
                    }));
                }
                out.push(json!({"role": "assistant", "content": blocks}));
            }
            "tool" => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": m.content,
                });
                match open_user {
                    Some(idx) => {
                        if let Some(Value::Array(content)) = out[idx].get_mut("content") {
                            content.push(block);
                        }
                    }
                    None => {
                        out.push(json!({"role": "user", "content": [block]}));
                        open_user = Some(out.len() - 1);
                    }
                }
            }
            _ => {
                // Plain user (or unrecognized role): flush any open tool-result
                // user turn and start a fresh one.
                open_user = None;
                out.push(json!({"role": "user", "content": m.content}));
            }
        }
    }

    let mut body = json!({
        "model": model,
        "messages": out,
    });
    if !system_parts.is_empty() {
        body["system"] = json!(system_parts.join("\n\n"));
    }
    if !tools.is_empty() {
        body["tools"] = json!(
            tools
                .iter()
                .map(|t| {
                    let params = if t.parameters.is_null() || t.parameters == json!({}) {
                        json!({ "type": "object", "properties": {} })
                    } else {
                        t.parameters.clone()
                    };
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": params,
                    })
                })
                .collect::<Vec<_>>()
        );
    }
    body
}

impl ToolCall {
    /// Serialize to the OpenAI tool-call shape (for assistant messages).
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": sanitize_tool_call_arguments(&self.arguments),
            },
        })
    }
}

/// Key under which a non-object tool-call `arguments` payload is preserved
/// verbatim when normalized into a JSON object for the wire.
pub const RAW_ARGUMENTS_KEY: &str = "_raw_invalid_arguments";

/// Hard cap on a single incomplete (newline-less) SSE line buffered while
/// streaming. A line beyond this is a protocol violation: the stream fails
/// with [`EngineError::Sse`] instead of buffering without bound.
const MAX_SSE_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Normalize a tool-call `arguments` payload into a string that parses as a
/// JSON **object**, as the OpenAI-compatible `/chat/completions` contract
/// requires.
///
/// Upstream engines reject `tool_calls[].function.arguments` values that are
/// not JSON objects (truncated fragments like `{"command": "ls`, non-object
/// JSON like `null` / `[]` / `"ls"` / `42` / `true`, or empty strings) with
/// `HTTP 400: tool call arguments ... must be a JSON object`, poisoning every
/// subsequent request built from a history that contains them. This function
/// is the single repair point, applied on the outbound wire in
/// [`ToolCall::to_json`] so already-poisoned sessions recover on resume:
///
/// - empty / blank → `"{}"`
/// - valid JSON object → unchanged (byte-for-byte)
/// - valid non-object JSON (`null`, `[]`, `"ls"`, `42`, `true`) or malformed
///   JSON (truncated fragments) → `{"_raw_invalid_arguments": <raw>}`
pub fn sanitize_tool_call_arguments(arguments: &str) -> String {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(_)) => arguments.to_string(),
        _ => {
            let mut obj = serde_json::Map::new();
            obj.insert(
                RAW_ARGUMENTS_KEY.to_string(),
                Value::String(arguments.to_string()),
            );
            Value::Object(obj).to_string()
        }
    }
}

/// An OpenAI function tool schema, sent to the engine in the `tools` field.
#[derive(Debug, Clone)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ToolSchema {
    pub fn to_json(&self) -> Value {
        let params = if self.parameters.is_null() || self.parameters == json!({}) {
            json!({ "type": "object", "properties": {} })
        } else {
            self.parameters.clone()
        };
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        })
    }
}

/// Which serving engine produced the timing block for a turn.
///
/// Only engines that publish per-request timings populate the `engine_*`
/// fields; everything else stays [`TimingSource::Unavailable`] and the
/// telemetry layer reports the metric as unavailable rather than estimating
/// it from client-side wall clock.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TimingSource {
    /// The engine reported no per-request timings.
    #[default]
    Unavailable,
    /// `llama.cpp` `timings{}` block.
    LlamaCpp,
    /// SGLang `meta_info{}` block.
    Sglang,
    /// vLLM per-request `metrics{}` block (`--enable-per-request-metrics`).
    Vllm,
    /// Seppia `GET /v1/stats` / `GET /v1/logs` exact per-request timing.
    Seppia,
}

impl TimingSource {
    /// Stable wire name written to the session ledger.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::LlamaCpp => "llama.cpp",
            Self::Sglang => "sglang",
            Self::Vllm => "vllm",
            Self::Seppia => "seppia",
        }
    }
}

/// Engine-reported timing block extracted from one completion.
#[derive(Debug, Clone, Default)]
pub struct EngineTiming {
    pub source: TimingSource,
    /// Prompt tokens the engine actually evaluated (cache misses).
    pub prompt_tokens: Option<u64>,
    /// Wall-clock prefill time reported by the engine.
    pub prompt_ms: Option<f64>,
    /// Prompt tokens the engine reused from its prefix cache.
    pub cached_tokens: Option<u64>,
    /// Tokens the engine decoded for this request.
    pub decode_tokens: Option<u64>,
    /// Wall-clock decode time reported by the engine.
    pub decode_ms: Option<f64>,
}

impl EngineTiming {
    fn is_empty(&self) -> bool {
        self.prompt_ms.is_none() && self.decode_ms.is_none()
    }

    /// Fresh-prefill throughput in tokens/second.
    pub fn prefill_tps(&self) -> Option<f64> {
        match (self.prompt_tokens, self.prompt_ms) {
            (Some(n), Some(ms)) if n > 0 && ms > 0.0 => Some(n as f64 / (ms / 1000.0)),
            _ => None,
        }
    }

    /// Decode throughput in tokens/second.
    pub fn decode_tps(&self) -> Option<f64> {
        match (self.decode_tokens, self.decode_ms) {
            (Some(n), Some(ms)) if n > 0 && ms > 0.0 => Some(n as f64 / (ms / 1000.0)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Metrics {
    /// Client-observed time to the first streamed delta. Not a prefill
    /// measurement: reasoning parsers may buffer the whole thought block and
    /// emit it at the end of deliberation.
    pub ttft_ms: Option<f64>,
    /// Client-observed end-to-end request wall clock.
    pub total_ms: f64,
    /// End-to-end throughput (`completion_tokens / total_ms`). Never
    /// presented as decode speed.
    pub tokens_per_sec: Option<f64>,
    /// Engine-reported prompt-token count for the turn (from the `usage`
    /// object). `None` when the engine did not report it.
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    /// Per-request timings reported by the serving engine itself.
    pub engine: EngineTiming,
}

#[derive(Debug, Clone)]
pub struct Completion {
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub metrics: Metrics,
}

pub struct EngineClient {
    http: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    max_turn_reasoning_tokens: u32,
    extra_body: Option<serde_json::Map<String, serde_json::Value>>,
}

/// Whether `base_url` points at a loopback host (`127.0.0.1`, `localhost`,
/// or `::1`). Anything unparseable counts as non-loopback (generous timeout).
fn is_loopback_base_url(base_url: &str) -> bool {
    let Some(host) = reqwest::Url::parse(base_url).ok().and_then(|u| {
        // `host_str()` keeps IPv6 brackets (`[::1]`); strip them for parsing.
        u.host_str()
            .map(|h| h.trim_start_matches('[').trim_end_matches(']').to_owned())
    }) else {
        return false;
    };
    match host.as_str() {
        "127.0.0.1" | "localhost" | "::1" => true,
        _ => host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback()),
    }
}

impl EngineClient {
    pub fn from_config(cfg: &Config) -> Result<Self, EngineError> {
        let base_url = cfg
            .base_url
            .as_deref()
            .ok_or_else(|| EngineError::MissingConfig { field: "base_url" })?;
        Self::from_config_inner(cfg, base_url, Self::default_connect_timeout(base_url))
    }

    /// Connect-phase timeout for `base_url`: loopback targets get a short
    /// timeout (a dead local port must fail in milliseconds, not after
    /// Windows' ~2 s SYN-retry stall); everything else gets a generous
    /// default so a slow-but-alive remote engine still connects.
    fn default_connect_timeout(base_url: &str) -> Duration {
        if is_loopback_base_url(base_url) {
            Duration::from_millis(500)
        } else {
            Duration::from_secs(5)
        }
    }

    fn from_config_inner(
        cfg: &Config,
        base_url: &str,
        connect_timeout: Duration,
    ) -> Result<Self, EngineError> {
        let model = cfg
            .model
            .clone()
            .ok_or(EngineError::MissingConfig { field: "model" })?;
        let http = crate::engine::tls::build(|b| {
            b.tcp_keepalive(Some(std::time::Duration::from_secs(15)))
                .connect_timeout(connect_timeout)
        });
        Ok(Self {
            http,
            base_url: base_url.to_string(),
            model,
            api_key: cfg.api_key.clone(),
            max_turn_reasoning_tokens: cfg.max_turn_reasoning_tokens,
            extra_body: cfg.extra_body.clone(),
        })
    }

    /// Send one chat-completion request, consuming the response.
    ///
    /// `reasoning_effort` is serialized as the standard top-level OpenAI
    /// `reasoning_effort` field and omitted entirely when unset.
    pub async fn chat(
        &self,
        messages: &[Message],
        tools: &[ToolSchema],
        stream: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<Completion, EngineError> {
        self.chat_with_options(
            messages,
            tools,
            stream,
            reasoning_effort,
            ChatOptions::default(),
        )
        .await
    }

    /// Send one chat-completion request with explicit completion and
    /// mid-stream reasoning-budget options.
    pub async fn chat_with_options(
        &self,
        messages: &[Message],
        tools: &[ToolSchema],
        stream: bool,
        reasoning_effort: Option<&str>,
        options: ChatOptions,
    ) -> Result<Completion, EngineError> {
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let mut body = json!({
            "model": self.model,
            "messages": messages.iter().map(|m| m.to_json()).collect::<Vec<_>>(),
            "stream": stream,
        });
        // Declarative pass-through: `extra_body` keys are merged at the top
        // level without clobbering core `model` / `messages` / `stream`.
        if let Some(extra) = self.extra_body.as_ref() {
            for (key, value) in extra {
                if !matches!(key.as_str(), "model" | "messages" | "stream") {
                    body[key.as_str()] = value.clone();
                }
            }
        }
        if let Some(max_tokens) = options.max_tokens.filter(|&n| n > 0) {
            body["max_tokens"] = json!(max_tokens);
        }
        if !tools.is_empty() {
            body["tools"] = json!(tools.iter().map(|t| t.to_json()).collect::<Vec<_>>());
            body["tool_choice"] = json!("auto");
        }
        if stream {
            body["stream_options"] = json!({ "include_usage": true });
        }
        if let Some(effort) = reasoning_effort.filter(|e| !e.trim().is_empty()) {
            body["reasoning_effort"] = json!(effort.trim());
        }
        // Per-chunk idle ceiling for the SSE stream; `Some(zero)` disables it.
        let chunk_idle_timeout = match options.stream_chunk_idle_timeout {
            Some(d) if d.is_zero() => None,
            Some(d) => Some(d),
            None => Some(DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT),
        };
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let t0 = Instant::now();
        // No per-request `.timeout()`: that bound covers the entire
        // response lifecycle, so a slow multi-chunk stream would be killed
        // mid-body with a decode error. The client-level `connect_timeout`
        // bounds only the connect phase; streaming has no total deadline.
        let resp = req.send().await.map_err(|e| EngineError::Connect {
            url: url.clone(),
            source: e,
        })?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(EngineError::Http { status, body });
        }
        let reasoning_limit = options
            .max_turn_reasoning_tokens
            .unwrap_or(self.max_turn_reasoning_tokens);
        if stream {
            self.consume_stream(resp, t0, reasoning_limit, chunk_idle_timeout)
                .await
        } else {
            self.parse_non_stream(resp, t0, reasoning_limit).await
        }
    }

    /// Exact prompt token count from the serving engine's tokenizer endpoint,
    /// including chat template and tool schemas.
    ///
    /// Probe order:
    /// 1. Anthropic-style `POST {base_url}/messages/count_tokens` (Strata):
    ///    `{model, system, messages, tools}` in Anthropic content-block shape,
    ///    answered with `{"input_tokens": N}` — the exact token count the
    ///    engine will compute for the same chat request, with no forward pass.
    /// 2. OpenAI-style `POST {server_root}/tokenize` (vLLM / llama.cpp),
    ///    answered with `{"count": N}`.
    ///
    /// Returns `None` (with a debug trace) only when neither endpoint
    /// supports the request; callers then fall back to `usage.prompt_tokens`
    /// or local sizing.
    pub async fn count_tokens(&self, messages: &[Message], tools: &[ToolSchema]) -> Option<usize> {
        match self.count_tokens_strata(messages, tools).await {
            StrataCount::Exact(n) => return Some(n),
            StrataCount::Unsupported => {
                tracing::debug!(
                    "engine /messages/count_tokens unsupported (404/405); trying /tokenize"
                );
            }
            StrataCount::Failed(e) => {
                tracing::debug!(error = %e, "engine /messages/count_tokens request failed");
            }
        }
        match self.count_tokens_tokenize(messages, tools).await {
            Some(n) => Some(n),
            None => {
                tracing::debug!(
                    model = %self.model,
                    "no engine tokenizer endpoint available; caller falls back to estimated sizing"
                );
                None
            }
        }
    }

    /// Anthropic-style exact count via `{base_url}/messages/count_tokens`.
    /// A 404/405/501 answer is memoized per `base_url` so later turns skip
    /// the probe entirely and go straight to `/tokenize`.
    async fn count_tokens_strata(&self, messages: &[Message], tools: &[ToolSchema]) -> StrataCount {
        if STRATA_UNSUPPORTED_BASE_URLS.contains(&self.base_url) {
            return StrataCount::Unsupported;
        }
        let url = format!(
            "{}/messages/count_tokens",
            self.base_url.trim_end_matches('/')
        );
        let body = anthropic_count_tokens_payload(&self.model, messages, tools);
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = match req.timeout(COUNT_TOKENS_REQUEST_TIMEOUT).send().await {
            Ok(r) => r,
            Err(e) => return StrataCount::Failed(EngineError::Connect { url, source: e }),
        };
        if matches!(resp.status().as_u16(), 404 | 405 | 501) {
            STRATA_UNSUPPORTED_BASE_URLS.insert(&self.base_url);
            return StrataCount::Unsupported;
        }
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return StrataCount::Failed(EngineError::Http { status, body });
        }
        let val: Value = match resp.json().await {
            Ok(v) => v,
            Err(e) => {
                return StrataCount::Failed(EngineError::Malformed(format!(
                    "invalid JSON in count_tokens response: {e}"
                )));
            }
        };
        match val.get("input_tokens").and_then(Value::as_u64) {
            Some(n) => StrataCount::Exact(n as usize),
            None => StrataCount::Failed(EngineError::Malformed(
                "count_tokens response missing input_tokens".into(),
            )),
        }
    }

    /// OpenAI-style fallback via `{server_root}/tokenize` (vLLM / llama.cpp).
    async fn count_tokens_tokenize(
        &self,
        messages: &[Message],
        tools: &[ToolSchema],
    ) -> Option<usize> {
        let root = super::backend::server_root(&self.base_url)?;
        let url = format!("{}/tokenize", root.trim_end_matches('/'));
        let mut body = json!({
            "model": self.model,
            "messages": messages.iter().map(|m| m.to_json()).collect::<Vec<_>>(),
        });
        if !tools.is_empty() {
            body["tools"] = json!(tools.iter().map(|t| t.to_json()).collect::<Vec<_>>());
        }
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.timeout(TOKENIZE_REQUEST_TIMEOUT).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: Value = resp.json().await.ok()?;
        val.get("count").and_then(Value::as_u64).map(|c| c as usize)
    }

    async fn consume_stream(
        &self,
        resp: reqwest::Response,
        t0: Instant,
        max_turn_reasoning_tokens: u32,
        chunk_idle_timeout: Option<Duration>,
    ) -> Result<Completion, EngineError> {
        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        // Read cursor into `buf`: complete lines are consumed by advancing the
        // cursor instead of `drain`-ing (an O(n) memmove per line otherwise),
        // and the buffer is compacted only when the unconsumed tail is large.
        let mut cursor = 0usize;
        // Pending SSE `data:` lines of the event in progress.
        let mut sse_pending: Vec<u8> = Vec::new();
        let mut sse_done = false;
        let mut content = String::new();
        let mut reasoning_content = String::new();
        let mut finish_reason: Option<String> = None;
        let mut ttft: Option<std::time::Duration> = None;
        let mut prompt_tokens: Option<u64> = None;
        let mut cached_tokens: Option<u64> = None;
        let mut completion_tokens: Option<u64> = None;
        let mut reasoning_tokens: Option<u64> = None;
        let mut tool_calls: BTreeMap<usize, ToolCall> = BTreeMap::new();
        // Last-seen tool-call delta index: providers that omit `index` on
        // subsequent deltas continue the previous slot.
        let mut last_tool_call_index: Option<usize> = None;
        let mut engine_timing = EngineTiming::default();
        // The completion's SSE `id` (`chatcmpl-...`): the key Seppia's
        // `GET /v1/logs` uses to attribute an exact timing record.
        let mut response_id: Option<String> = None;
        // Separate repetition detectors per stream kind: reasoning, content,
        // and tool-call arguments are distinct byte spaces, and one shared
        // window could synthesize cross-stream false periodicity when their
        // texts interleave.
        let mut reasoning_detector = crate::engine::sanitize::RepetitionDetector::new();
        let mut content_detector = crate::engine::sanitize::RepetitionDetector::new();
        let mut tool_args_detector = crate::engine::sanitize::RepetitionDetector::new();

        // Per-chunk idle ceiling: a stalled stream cannot hang the turn, while
        // a slow-but-alive stream (every chunk inside the window) runs cleanly.
        let idle_timeout = chunk_idle_timeout;

        loop {
            let next = stream.next();
            let chunk = match idle_timeout {
                Some(timeout) => match tokio::time::timeout(timeout, next).await {
                    Ok(res) => res,
                    Err(_elapsed) => {
                        return Err(EngineError::StreamStalled { timeout });
                    }
                },
                None => next.await,
            };
            let chunk = match chunk {
                Some(chunk) => chunk.map_err(|e| EngineError::Sse(e.to_string()))?,
                None => break,
            };
            buf.extend_from_slice(&chunk);
            while let Some(rel) = buf[cursor..].iter().position(|b| *b == b'\n') {
                let pos = cursor + rel;
                // Only the terminating newline is CRLF; interior `\r` bytes
                // belong to the payload and must survive verbatim.
                let end = pos
                    + if buf.get(pos + 1) == Some(&b'\r') {
                        1
                    } else {
                        0
                    };
                // UTF-8 decode directly instead of an unconditional
                // lossy-conversion + owned allocation per line.
                let line = match std::str::from_utf8(&buf[cursor..end]) {
                    Ok(s) => s.to_string(),
                    Err(_) => String::from_utf8_lossy(&buf[cursor..end]).into_owned(),
                };
                cursor = end + 1;
                if line.is_empty() {
                    // Blank line: the SSE event boundary.
                    if !sse_pending.is_empty() {
                        let payload = String::from_utf8_lossy(&sse_pending).into_owned();
                        sse_pending.clear();
                        self.dispatch_sse_payload(
                            &payload,
                            &mut engine_timing,
                            &mut response_id,
                            &mut prompt_tokens,
                            &mut cached_tokens,
                            &mut completion_tokens,
                            &mut reasoning_tokens,
                            &mut tool_calls,
                            &mut last_tool_call_index,
                            &mut finish_reason,
                            &mut ttft,
                            t0,
                            max_turn_reasoning_tokens,
                            &mut reasoning_content,
                            &mut content,
                            &mut reasoning_detector,
                            &mut content_detector,
                            &mut tool_args_detector,
                        )
                        .await?;
                    }
                    continue;
                }
                let Some(rest) = line.strip_prefix("data:") else {
                    // A non-`data:` line (comment, event name) ends any
                    // in-progress event without contributing a payload line.
                    if !sse_pending.is_empty() {
                        let payload = String::from_utf8_lossy(&sse_pending).into_owned();
                        sse_pending.clear();
                        self.dispatch_sse_payload(
                            &payload,
                            &mut engine_timing,
                            &mut response_id,
                            &mut prompt_tokens,
                            &mut cached_tokens,
                            &mut completion_tokens,
                            &mut reasoning_tokens,
                            &mut tool_calls,
                            &mut last_tool_call_index,
                            &mut finish_reason,
                            &mut ttft,
                            t0,
                            max_turn_reasoning_tokens,
                            &mut reasoning_content,
                            &mut content,
                            &mut reasoning_detector,
                            &mut content_detector,
                            &mut tool_args_detector,
                        )
                        .await?;
                    }
                    continue;
                };
                let payload = rest.trim_start();
                if payload == "[DONE]" {
                    sse_done = true;
                    break;
                }
                if !payload.is_empty() {
                    if !sse_pending.is_empty() {
                        sse_pending.push(b'\n');
                    }
                    sse_pending.extend_from_slice(payload.as_bytes());
                }
            }
            if sse_done {
                break;
            }
            // Compact: drop the consumed prefix when the unconsumed partial
            // line has grown large or everything has been consumed, keeping
            // `buf` bounded regardless of stream length.
            if cursor > 0 && (buf.len() == cursor || buf.len() - cursor > 64 * 1024) {
                buf.drain(..cursor);
                cursor = 0;
            }
            // A newline-less stream must never grow the buffer without bound:
            // an incomplete line beyond the cap is a protocol violation, not
            // something to buffer indefinitely.
            if buf.len() - cursor > MAX_SSE_LINE_BYTES {
                return Err(EngineError::Sse(format!(
                    "incomplete SSE line exceeds the {MAX_SSE_LINE_BYTES}-byte cap (no newline received)"
                )));
            }
            if sse_pending.len() > MAX_SSE_LINE_BYTES {
                return Err(EngineError::Sse(format!(
                    "incomplete SSE event exceeds the {MAX_SSE_LINE_BYTES}-byte cap (no event boundary received)"
                )));
            }
        }
        // A buffered multi-line event without a trailing boundary still
        // carries its payload: dispatch it before terminating.
        if !sse_pending.is_empty() {
            let payload = String::from_utf8_lossy(&sse_pending).into_owned();
            sse_pending.clear();
            self.dispatch_sse_payload(
                &payload,
                &mut engine_timing,
                &mut response_id,
                &mut prompt_tokens,
                &mut cached_tokens,
                &mut completion_tokens,
                &mut reasoning_tokens,
                &mut tool_calls,
                &mut last_tool_call_index,
                &mut finish_reason,
                &mut ttft,
                t0,
                max_turn_reasoning_tokens,
                &mut reasoning_content,
                &mut content,
                &mut reasoning_detector,
                &mut content_detector,
                &mut tool_args_detector,
            )
            .await?;
        }
        // Clean HTTP EOF is the universal termination contract: accept it
        // once a chunk delivered `finish_reason`. A stream that EOFs before
        // emitting any finish signal is treated as a truncation error, the
        // same contract that engines honoring `data: [DONE]` rely on.
        if !sse_done && finish_reason.is_none() {
            return Err(EngineError::Sse(
                "stream ended before any finish_reason".into(),
            ));
        }
        let rc = if reasoning_content.trim().is_empty() {
            None
        } else {
            Some(reasoning_content)
        };
        enrich_engine_timing_seppia(
            self,
            &mut engine_timing,
            response_id.as_deref(),
            prompt_tokens,
            completion_tokens,
        )
        .await;
        Ok(assemble(
            &content,
            rc,
            tool_calls,
            finish_reason,
            ttft,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            reasoning_tokens,
            engine_timing,
            t0,
        ))
    }

    /// Fold one decoded SSE event payload into the completion accumulators.
    ///
    /// A non-JSON payload is a protocol violation the engine can recover
    /// from: it is logged and skipped, never fatal — collected content and
    /// the rest of the stream survive. Hard failures (an explicit upstream
    /// error frame, a runaway-repetition trip, a reasoning-budget breach)
    /// still abort the completion.
    #[allow(clippy::too_many_arguments)]
    async fn dispatch_sse_payload(
        &self,
        payload: &str,
        engine_timing: &mut EngineTiming,
        response_id: &mut Option<String>,
        prompt_tokens: &mut Option<u64>,
        cached_tokens: &mut Option<u64>,
        completion_tokens: &mut Option<u64>,
        reasoning_tokens: &mut Option<u64>,
        tool_calls: &mut BTreeMap<usize, ToolCall>,
        last_tool_call_index: &mut Option<usize>,
        finish_reason: &mut Option<String>,
        ttft: &mut Option<std::time::Duration>,
        t0: Instant,
        max_turn_reasoning_tokens: u32,
        reasoning_content: &mut String,
        content: &mut String,
        reasoning_detector: &mut crate::engine::sanitize::RepetitionDetector,
        content_detector: &mut crate::engine::sanitize::RepetitionDetector,
        tool_args_detector: &mut crate::engine::sanitize::RepetitionDetector,
    ) -> Result<(), EngineError> {
        let frame: Value = match serde_json::from_str(payload) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e, "skipping malformed non-JSON SSE data frame");
                return Ok(());
            }
        };
        if let Some(error) = frame.get("error") {
            return Err(EngineError::Sse(format!("upstream error: {error}")));
        }
        if response_id.is_none()
            && let Some(id) = frame.get("id").and_then(Value::as_str)
        {
            *response_id = Some(id.to_string());
        }
        if let Some(timing) = extract_engine_timing(&frame) {
            *engine_timing = timing;
        }
        if let Some(usage) = frame.get("usage") {
            let parsed = parse_usage_tokens(usage);
            if let Some(c) = parsed.completion_tokens {
                *completion_tokens = Some(c);
            }
            if let Some(p) = parsed.prompt_tokens {
                *prompt_tokens = Some(p);
            }
            if let Some(r) = parsed.reasoning_tokens {
                *reasoning_tokens = Some(r);
            }
            if let Some(k) = parsed.cached_tokens {
                *cached_tokens = Some(k);
            }
            check_reasoning_budget(*reasoning_tokens, max_turn_reasoning_tokens)?;
        }
        for choice in frame
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                *finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) else {
                continue;
            };
            if let Some(r) = delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    delta
                        .get("reasoning")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                })
            {
                if ttft.is_none() {
                    *ttft = Some(t0.elapsed());
                }
                if let Some(rep) = reasoning_detector.feed(r) {
                    return Err(repetition_loop_err(rep));
                }
                reasoning_content.push_str(r);
                check_reasoning_budget(*reasoning_tokens, max_turn_reasoning_tokens)?;
            }
            if let Some(c) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                if ttft.is_none() {
                    *ttft = Some(t0.elapsed());
                }
                if let Some(rep) = content_detector.feed(c) {
                    return Err(repetition_loop_err(rep));
                }
                content.push_str(c);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    // Providers that omit `index` on streamed tool-call
                    // deltas (Ollama, Magnitude, older llama.cpp) fall back
                    // to the last-seen index (or slot 0 before any index was
                    // seen) instead of having the delta silently dropped.
                    let idx = match tc.get("index").and_then(Value::as_u64) {
                        Some(i) => {
                            *last_tool_call_index = Some(i as usize);
                            i as usize
                        }
                        None => last_tool_call_index.unwrap_or(0),
                    };
                    if ttft.is_none() {
                        *ttft = Some(t0.elapsed());
                    }
                    let slot = tool_calls.entry(idx).or_default();
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        slot.id = id.to_string();
                    }
                    let fn_ = tc.get("function");
                    if let Some(name) = fn_.and_then(|f| f.get("name")).and_then(Value::as_str) {
                        slot.name = name.to_string();
                    }
                    if let Some(args) = fn_
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        if let Some(rep) = tool_args_detector.feed(args) {
                            return Err(repetition_loop_err(rep));
                        }
                        slot.arguments.push_str(args);
                    }
                }
            }
        }
        Ok(())
    }

    async fn parse_non_stream(
        &self,
        resp: reqwest::Response,
        t0: Instant,
        max_turn_reasoning_tokens: u32,
    ) -> Result<Completion, EngineError> {
        let body: Value = resp
            .json()
            .await
            .map_err(|e| EngineError::Malformed(e.to_string()))?;
        let choice = body
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .ok_or_else(|| EngineError::Malformed("no choices in response".into()))?;
        let msg = choice.get("message").unwrap_or(&Value::Null);
        let content = msg
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let finish_reason = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(String::from);
        let mut tool_calls = BTreeMap::new();
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for (i, tc) in tcs.iter().enumerate() {
                let mut slot = ToolCall {
                    index: i,
                    ..Default::default()
                };
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    slot.id = id.to_string();
                }
                let fn_ = tc.get("function");
                if let Some(name) = fn_.and_then(|f| f.get("name")).and_then(Value::as_str) {
                    slot.name = name.to_string();
                }
                if let Some(args) = fn_.and_then(|f| f.get("arguments")).and_then(Value::as_str) {
                    slot.arguments = args.to_string();
                }
                tool_calls.insert(i, slot);
            }
        }
        let parsed = body
            .get("usage")
            .map(parse_usage_tokens)
            .unwrap_or_default();
        let prompt_tokens = parsed.prompt_tokens;
        let cached_tokens = parsed.cached_tokens;
        let completion_tokens = parsed.completion_tokens;
        let reasoning_tokens = parsed.reasoning_tokens;
        // The reasoning-budget gate applies to both paths: a non-streaming
        // response over the budget fails exactly like a streamed one.
        check_reasoning_budget(reasoning_tokens, max_turn_reasoning_tokens)?;
        // No first-token observation exists on the non-streaming path: the
        // whole body arrives at once, so `ttft` stays absent rather than
        // being filled with wall clock that never measured a first token.
        let ttft = None;
        let reasoning_content = msg
            .get("reasoning_content")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                msg.get("reasoning")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
            })
            .map(String::from);
        let mut engine_timing = extract_engine_timing(&body).unwrap_or_default();
        let response_id = body.get("id").and_then(Value::as_str);
        enrich_engine_timing_seppia(
            self,
            &mut engine_timing,
            response_id,
            prompt_tokens,
            completion_tokens,
        )
        .await;
        Ok(assemble(
            &content,
            reasoning_content,
            tool_calls,
            finish_reason,
            ttft,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            reasoning_tokens,
            engine_timing,
            t0,
        ))
    }
}

/// Extract per-request timings published by the serving engine.
///
/// Supported shapes:
/// - `llama.cpp`: `timings { cache_n, prompt_n, prompt_ms, predicted_n, predicted_ms }`
/// - SGLang: `meta_info { prompt_tokens, cached_tokens, completion_tokens,
///   e2e_latency, request_received_ts, request_scheduled_ts, prefill_finished_ts }`
///
/// Returns `None` when the payload carries neither block. A block is only
/// accepted when its numeric fields are finite and non-negative; engines that
/// publish no timings (vLLM's OpenAI surface, plain OpenAI-compatible servers)
/// stay unavailable so no client-side number is promoted to a hardware metric.
pub fn extract_engine_timing(v: &Value) -> Option<EngineTiming> {
    if let Some(t) = v.get("timings").and_then(Value::as_object) {
        let num = |k: &str| t.get(k).and_then(Value::as_f64).filter(|x| x.is_finite());
        let uint = |k: &str| {
            t.get(k)
                .and_then(Value::as_u64)
                .or_else(|| t.get(k).and_then(Value::as_f64).map(|x| x.max(0.0) as u64))
        };
        let prompt_ms = num("prompt_ms").filter(|x| *x > 0.0);
        let cached = uint("cache_n");
        let prompt_tokens = uint("prompt_n");
        // A cache-dominated turn can arrive with the fresh-token count absent
        // or zero while the engine still reports its prefill window. The
        // tokens actually evaluated are the usage prompt tokens minus the
        // cache reads, so a prefill rate stays computable instead of dropping
        // to "no engine timing".
        let usage_fresh = v.get("usage").and_then(Value::as_object).map(|u| {
            let prompt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
            let cached_read = u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .or_else(|| u.get("cache_read_input_tokens").and_then(Value::as_u64))
                .or_else(|| u.get("cached_prompt_tokens").and_then(Value::as_u64))
                .or_else(|| u.get("cache_read_tokens").and_then(Value::as_u64))
                .unwrap_or(0);
            prompt.saturating_sub(cached_read)
        });
        let timing = EngineTiming {
            source: TimingSource::LlamaCpp,
            prompt_tokens: match (prompt_tokens, usage_fresh) {
                (Some(0) | None, Some(fallback)) if fallback > 0 => Some(fallback),
                (n, _) => n,
            },
            prompt_ms,
            cached_tokens: cached,
            decode_tokens: uint("predicted_n"),
            decode_ms: num("predicted_ms").filter(|x| *x > 0.0),
        };
        if !timing.is_empty() {
            return Some(timing);
        }
    }
    // vLLM per-request metrics (`--enable-per-request-metrics`). The block
    // carries engine-measured queue, prefill (TTFT), and decode time.
    if let Some(m) = v.get("metrics").and_then(Value::as_object) {
        let num = |k: &str| m.get(k).and_then(Value::as_f64).filter(|x| x.is_finite());
        let gen_ms = num("generation_time_ms").filter(|x| *x > 0.0);
        let ttft_ms = num("time_to_first_token_ms").filter(|x| *x > 0.0);
        if gen_ms.is_some() || ttft_ms.is_some() {
            let queue_ms = num("queue_time_ms").unwrap_or(0.0).max(0.0);
            let parsed = v.get("usage").map(parse_usage_tokens).unwrap_or_default();
            let timing = EngineTiming {
                source: TimingSource::Vllm,
                prompt_tokens: match (parsed.prompt_tokens, parsed.cached_tokens) {
                    (Some(p), Some(c)) => p.checked_sub(c),
                    (Some(p), None) => Some(p),
                    _ => None,
                },
                prompt_ms: ttft_ms
                    .map(|t| (t - queue_ms).max(0.0))
                    .filter(|x| *x > 0.0),
                cached_tokens: parsed.cached_tokens,
                decode_tokens: parsed.completion_tokens,
                decode_ms: gen_ms,
            };
            if !timing.is_empty() {
                return Some(timing);
            }
        }
    }
    if let Some(m) = v.get("meta_info").and_then(Value::as_object) {
        let num = |k: &str| m.get(k).and_then(Value::as_f64).filter(|x| x.is_finite());
        let received = num("request_received_ts");
        let scheduled = num("request_scheduled_ts").or(received);
        let prefill_done = num("prefill_finished_ts");
        let e2e_ms = num("e2e_latency").map(|s| s * 1000.0);
        let prompt_tokens = m.get("prompt_tokens").and_then(Value::as_u64);
        let cached_tokens = m.get("cached_tokens").and_then(Value::as_u64);
        let completion_tokens = m.get("completion_tokens").and_then(Value::as_u64);
        let prompt_ms = match (scheduled, prefill_done) {
            (Some(start), Some(done)) if done >= start => Some((done - start) * 1000.0),
            _ => None,
        };
        let decode_ms = match (e2e_ms, received, prefill_done) {
            (Some(e2e), Some(start), Some(done)) if e2e >= (done - start) * 1000.0 => {
                Some(e2e - (done - start) * 1000.0)
            }
            _ => None,
        };
        let timing = EngineTiming {
            source: TimingSource::Sglang,
            prompt_tokens: {
                // Mirror the llama.cpp arm: a cache-saturated prompt can omit
                // the fresh-token count while the engine still reports its
                // prefill window; usage prompt tokens minus cache reads
                // recover the evaluated count.
                let usage_fresh = v.get("usage").and_then(Value::as_object).map(|u| {
                    let prompt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let cached_read = u
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(Value::as_u64)
                        .or_else(|| u.get("cache_read_input_tokens").and_then(Value::as_u64))
                        .or_else(|| u.get("cached_prompt_tokens").and_then(Value::as_u64))
                        .or_else(|| u.get("cache_read_tokens").and_then(Value::as_u64))
                        .unwrap_or(0);
                    prompt.saturating_sub(cached_read)
                });
                // `meta_info.prompt_tokens` is the gross prompt count, so
                // the cache hits are subtracted from it. The usage-derived
                // fallback is already net of cache reads and must NOT be
                // subtracted again — that would erase the prefill numerator
                // on cache-dominated turns.
                match prompt_tokens {
                    Some(gross) if gross > 0 => gross.checked_sub(cached_tokens.unwrap_or(0)),
                    _ => usage_fresh,
                }
            },
            prompt_ms: prompt_ms.filter(|x| *x > 0.0),
            cached_tokens,
            decode_tokens: completion_tokens,
            decode_ms: decode_ms.filter(|x| *x > 0.0),
        };
        if !timing.is_empty() {
            return Some(timing);
        }
    }
    None
}

/// Extracted token usage metrics: (prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ParsedUsageTokens {
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
}

/// Parse engine token usage metrics supporting 4-level fallback for cached prompt tokens.
pub fn parse_usage_tokens(usage: &Value) -> ParsedUsageTokens {
    let prompt_tokens = usage.get("prompt_tokens").and_then(Value::as_u64);
    let cached_tokens = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| usage.get("cache_read_input_tokens").and_then(Value::as_u64))
        .or_else(|| usage.get("cached_prompt_tokens").and_then(Value::as_u64))
        .or_else(|| usage.get("cache_read_tokens").and_then(Value::as_u64));
    let completion_tokens = usage.get("completion_tokens").and_then(Value::as_u64);
    let reasoning_tokens = usage
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| usage.get("reasoning_tokens").and_then(Value::as_u64));

    ParsedUsageTokens {
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        reasoning_tokens,
    }
}

/// Timeout for the Seppia `/v1/stats` and `/v1/logs` enrichment probes.
const SEPPIA_PROBE_TIMEOUT: Duration = Duration::from_millis(1500);

/// Outcome of the Seppia timing-enrichment probe.
enum SeppiaEnrich {
    /// `GET /v1/stats` answered with a `last_request` block that exactly
    /// attributes this completion's prompt and generated token counts.
    Stats(Value),
    /// `last_request` does not attribute this completion (a concurrent
    /// request overwrote it); the caller may fall back to `GET /v1/logs`.
    StatsMismatch,
    /// The engine answered 404/405/501: no Seppia timing surface.
    Unsupported,
    /// Any other probe failure (timeout, connection error, bad JSON). The
    /// completion proceeds without engine timing enrichment.
    Failed,
}

/// One exact per-request timing record parsed from a Seppia surface.
struct SeppiaTiming {
    prompt_tokens: u64,
    reused_tokens: u64,
    generated_tokens: u64,
    prefill_s: f64,
    decode_s: f64,
}

fn seppia_timing_from_value(v: &Value) -> Option<SeppiaTiming> {
    let uint = |k: &str| v.get(k).and_then(Value::as_u64);
    let float = |k: &str| v.get(k).and_then(Value::as_f64).filter(|x| x.is_finite());
    Some(SeppiaTiming {
        prompt_tokens: uint("prompt_tokens")?,
        reused_tokens: uint("reused_tokens").unwrap_or(0),
        generated_tokens: uint("generated_tokens")?,
        prefill_s: float("prefill_s")?,
        decode_s: float("decode_s")?,
    })
}

/// Probe `GET {base_url}/stats` for this completion's exact engine timing.
async fn seppia_probe_stats(client: &EngineClient, response_id: Option<&str>) -> SeppiaEnrich {
    let url = format!("{}/stats", client.base_url.trim_end_matches('/'));
    let mut req = client.http.get(&url).timeout(SEPPIA_PROBE_TIMEOUT);
    if let Some(key) = &client.api_key {
        req = req.bearer_auth(key);
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(_) => return SeppiaEnrich::Failed,
    };
    match resp.status().as_u16() {
        404 | 405 | 501 => return SeppiaEnrich::Unsupported,
        200..=299 => {}
        _ => return SeppiaEnrich::Failed,
    }
    let body: Value = match resp.json().await {
        Ok(v) => v,
        Err(_) => return SeppiaEnrich::Failed,
    };
    let Some(last) = body.get("last_request") else {
        return SeppiaEnrich::Failed;
    };
    // A `response_id` echo lets a concurrent request that overwrote
    // `last_request` be detected before its numbers are trusted.
    if let (Some(want), Some(got)) = (response_id, last.get("response_id").and_then(Value::as_str))
        && want != got
    {
        return SeppiaEnrich::StatsMismatch;
    }
    SeppiaEnrich::Stats(last.clone())
}

/// Probe `GET {base_url}/logs` for this completion's exact per-request
/// timing record. The surface answers with a JSON envelope
/// `{"logs":[{"seq":…,"time":…,"level":…,"msg":"…"}, …]}`; the
/// per-request record rides in each entry's `msg`, so the envelope is
/// unwrapped before the reverse scan. A plain-text surface is tolerated: a
/// body that is not JSON is scanned line by line.
async fn seppia_probe_logs(client: &EngineClient, response_id: &str) -> Option<SeppiaTiming> {
    let url = format!("{}/logs", client.base_url.trim_end_matches('/'));
    let mut req = client.http.get(&url).timeout(SEPPIA_PROBE_TIMEOUT);
    if let Some(key) = &client.api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = resp.text().await.ok()?;
    let messages: Vec<String> = match serde_json::from_str::<Value>(&body) {
        Ok(v) => v
            .get("logs")
            .and_then(Value::as_array)
            .map(|logs| {
                logs.iter()
                    .filter_map(|e| e.get("msg").and_then(Value::as_str))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        Err(_) => body.lines().map(str::to_string).collect(),
    };
    // Newest entry first: the matching request is the most recent one.
    for msg in messages.iter().rev() {
        if !msg.contains(response_id) {
            continue;
        }
        if let Some(t) = seppia_timing_from_log_msg(msg) {
            return Some(t);
        }
    }
    None
}

/// Parse the space-separated `key=value` fields of one Seppia per-request
/// log record: `request id=… reuse=… reused=… prefilled=… generated=…
/// prefill_s=… decode_s=…`. `prefilled` is the fresh-token count and `reused` the cached prefix, so
/// the record's total prompt is their sum. Any missing numeric field yields `None`.
fn seppia_timing_from_log_msg(msg: &str) -> Option<SeppiaTiming> {
    let field = |key: &str| -> Option<f64> {
        let start = msg.find(&format!("{key}="))? + key.len() + 1;
        let rest = &msg[start..];
        let end = rest.find([' ', ',', '\n', '\r']).unwrap_or(rest.len());
        rest[..end].trim().parse::<f64>().ok()
    };
    let uint_field = |key: &str| -> Option<u64> { field(key).map(|v| v.max(0.0) as u64) };
    let prefilled = uint_field("prefilled")?;
    let reused = uint_field("reused").unwrap_or(0);
    Some(SeppiaTiming {
        prompt_tokens: prefilled.saturating_add(reused),
        reused_tokens: reused,
        generated_tokens: uint_field("generated")?,
        prefill_s: field("prefill_s")?,
        decode_s: field("decode_s")?,
    })
}

/// Merge an exact Seppia timing record into the engine timing block, gated
/// on exact attribution against the usage counts this completion reported.
/// Returns whether the record was applied: `false` means the record does not
/// attribute to this completion (a concurrent request won the slot), so the
/// caller may retry the probe.
fn apply_seppia_timing(
    timing: &mut EngineTiming,
    t: &SeppiaTiming,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
) -> bool {
    if let Some(p) = prompt_tokens
        && t.prompt_tokens != p
    {
        return false;
    }
    if let Some(c) = completion_tokens
        && t.generated_tokens != c
    {
        return false;
    }
    let fresh = t.prompt_tokens.saturating_sub(t.reused_tokens);
    if fresh > 0 && t.prefill_s > 0.0 {
        timing.prompt_tokens = Some(fresh);
        timing.prompt_ms = Some(t.prefill_s * 1000.0);
    }
    if t.generated_tokens > 0 && t.decode_s > 0.0 {
        timing.decode_tokens = Some(t.generated_tokens);
        timing.decode_ms = Some(t.decode_s * 1000.0);
    }
    // The Seppia source is marked only when at least one exact timing half
    // (prefill or decode seconds) is non-zero; an all-zero record
    // contributes nothing and keeps the prior source.
    if t.prefill_s > 0.0 || t.decode_s > 0.0 {
        timing.source = TimingSource::Seppia;
    }
    true
}

/// Enrich a completion's engine timing from Seppia's exact per-request
/// telemetry when the inline `timings` block is absent: `GET /v1/stats`
/// first, falling back to `GET /v1/logs` keyed on the completion's SSE
/// `id` when `last_request` no longer attributes this completion. Engines
/// answering 404/405/501 are memoized so the probe never repeats for them.
async fn enrich_engine_timing_seppia(
    client: &EngineClient,
    timing: &mut EngineTiming,
    response_id: Option<&str>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
) {
    if timing.prompt_ms.is_some() || timing.decode_ms.is_some() {
        return;
    }
    let base = client.base_url.trim_end_matches('/').to_string();
    if SEPPIA_UNSUPPORTED_BASE_URLS.contains(&base) || seppia_failure_fresh(&base) {
        return;
    }
    // The fallback is a single fast probe: one attempt, no retry loop. When
    // the engine has not committed its per-request record yet, the completion
    // proceeds without enrichment — an exact metric is either measured
    // exactly or left absent.
    match seppia_probe_stats(client, response_id).await {
        SeppiaEnrich::Stats(last) => {
            if let Some(t) = seppia_timing_from_value(&last) {
                apply_seppia_timing(timing, &t, prompt_tokens, completion_tokens);
            }
        }
        SeppiaEnrich::StatsMismatch => {
            if let Some(id) = response_id
                && let Some(t) = seppia_probe_logs(client, id).await
            {
                apply_seppia_timing(timing, &t, prompt_tokens, completion_tokens);
            }
        }
        SeppiaEnrich::Unsupported => {
            SEPPIA_UNSUPPORTED_BASE_URLS.insert(&base);
        }
        // A failed probe is memoized for a short TTL so a non-Seppia engine
        // never pays the probe timeout on every single turn, while an engine
        // that recovers is retried again once the window expires.
        SeppiaEnrich::Failed => seppia_failure_mark(&base),
    }
}

fn repetition_loop_err(rep: crate::engine::sanitize::Repetition) -> EngineError {
    let preview: String = rep.pattern.chars().take(120).collect();
    EngineError::RepetitionLoop {
        kind: rep.r#type,
        pattern: preview,
        count: rep.count,
    }
}

fn check_reasoning_budget(reasoning_tokens: Option<u64>, limit: u32) -> Result<(), EngineError> {
    if limit == 0 {
        return Ok(());
    }
    // The budget gate reads only the engine-reported reasoning-token count;
    // streamed text length is never converted into a token estimate.
    if reasoning_tokens.unwrap_or(0) > u64::from(limit) {
        return Err(EngineError::ReasoningBudgetExceeded {
            tokens: reasoning_tokens.unwrap_or(0),
            limit,
        });
    }
    Ok(())
}

static RE_THINK: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"(?s)<think>.*?</think>").expect("valid think regex"));
static RE_TOOL_CALL: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?s)<tool_call>(.*?)</tool_call>").expect("valid tool_call regex")
});
static RE_FUNC: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?s)<function=([a-zA-Z0-9_\-]+)>(.*?)</function>")
        .expect("valid function regex")
});
static RE_PARAM: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?s)<parameter=([a-zA-Z0-9_\-]+)>(.*?)</parameter>")
        .expect("valid parameter regex")
});

fn extract_fallback_tool_calls(raw_content: &str) -> (String, Vec<ToolCall>) {
    let mut tool_calls = Vec::new();

    // Identify <think>...</think> spans so hypothetical or deliberative tool calls
    // mentioned within reasoning traces are never dispatched as real execution steps.
    let think_spans: Vec<(usize, usize)> = RE_THINK
        .find_iter(raw_content)
        .map(|m| (m.start(), m.end()))
        .collect();
    let is_inside_think = |start: usize| {
        think_spans
            .iter()
            .any(|(ts, te)| start >= *ts && start < *te)
    };

    for cap in RE_TOOL_CALL.captures_iter(raw_content) {
        let full_match = match cap.get(0) {
            Some(m) => m,
            None => continue,
        };
        if is_inside_think(full_match.start()) {
            continue;
        }

        let inner = cap.get(1).map(|m| m.as_str().trim()).unwrap_or_default();
        if inner.is_empty() {
            continue;
        }

        // Branch 1: Qwen / Bonsai XML function format (<function=NAME>...</function>)
        if let Some(func_cap) = RE_FUNC.captures(inner) {
            let func_name = func_cap
                .get(1)
                .map(|m| m.as_str().trim())
                .unwrap_or_default();
            let body = func_cap.get(2).map(|m| m.as_str()).unwrap_or_default();

            let mut params_map = serde_json::Map::new();
            for p_cap in RE_PARAM.captures_iter(body) {
                let p_name = p_cap.get(1).map(|m| m.as_str().trim()).unwrap_or_default();
                let p_val_raw = p_cap.get(2).map(|m| m.as_str()).unwrap_or_default();
                let mut p_val = p_val_raw;
                if let Some(stripped) = p_val.strip_prefix("\r\n") {
                    p_val = stripped;
                } else if let Some(stripped) = p_val.strip_prefix('\n') {
                    p_val = stripped;
                }
                if let Some(stripped) = p_val.strip_suffix("\r\n") {
                    p_val = stripped;
                } else if let Some(stripped) = p_val.strip_suffix('\n') {
                    p_val = stripped;
                }

                let trimmed = p_val.trim();
                let val_json: Value = if trimmed.starts_with('{') || trimmed.starts_with('[') {
                    serde_json::from_str(trimmed)
                        .unwrap_or_else(|_| Value::String(p_val.to_string()))
                } else if matches!(
                    p_name,
                    "start_line"
                        | "end_line"
                        | "max_depth"
                        | "timeout_ms"
                        | "max_results"
                        | "limit"
                ) && let Ok(n) = trimmed.parse::<i64>()
                {
                    Value::Number(n.into())
                } else if matches!(p_name, "overwrite" | "replace_all" | "fuzzy")
                    && let Ok(b) = trimmed.parse::<bool>()
                {
                    Value::Bool(b)
                } else {
                    Value::String(p_val.to_string())
                };

                params_map.insert(p_name.to_string(), val_json);
            }

            let args_str = if params_map.is_empty() {
                if let Ok(Value::Object(map)) = serde_json::from_str(body.trim()) {
                    Value::Object(map).to_string()
                } else {
                    "{}".to_string()
                }
            } else {
                Value::Object(params_map).to_string()
            };

            let index = tool_calls.len();
            tool_calls.push(ToolCall {
                id: format!("call_fallback_{index}"),
                name: func_name.to_string(),
                arguments: args_str,
                index,
            });
        }
        // Branch 2: Hermes / DeepSeek / Mistral / Llama-3 JSON format
        else if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(inner) {
            let (name_opt, args_val) = if let Some(name) = obj.get("name").and_then(Value::as_str) {
                (
                    Some(name),
                    obj.get("arguments").or_else(|| obj.get("parameters")),
                )
            } else if let Some(func) = obj.get("function").and_then(Value::as_object) {
                (
                    func.get("name").and_then(Value::as_str),
                    func.get("arguments").or_else(|| func.get("parameters")),
                )
            } else {
                (None, None)
            };

            if let Some(name) = name_opt {
                let args_str = if let Some(args) = args_val {
                    if let Some(s) = args.as_str() {
                        s.to_string()
                    } else {
                        args.to_string()
                    }
                } else {
                    "{}".to_string()
                };

                let index = tool_calls.len();
                tool_calls.push(ToolCall {
                    id: format!("call_fallback_{index}"),
                    name: name.to_string(),
                    arguments: args_str,
                    index,
                });
            }
        }
    }

    if tool_calls.is_empty() {
        (raw_content.to_string(), tool_calls)
    } else {
        // Strip only the tool_call blocks that were outside <think>
        let mut stripped = String::new();
        let mut last_end = 0;
        for m in RE_TOOL_CALL.find_iter(raw_content) {
            if !is_inside_think(m.start()) {
                stripped.push_str(&raw_content[last_end..m.start()]);
                last_end = m.end();
            }
        }
        stripped.push_str(&raw_content[last_end..]);
        (stripped.trim().to_string(), tool_calls)
    }
}

#[allow(clippy::too_many_arguments)] // each argument is a distinct per-turn metric
fn assemble(
    content: &str,
    reasoning_content: Option<String>,
    mut tool_calls: BTreeMap<usize, ToolCall>,
    mut finish_reason: Option<String>,
    ttft: Option<std::time::Duration>,
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    engine_timing: EngineTiming,
    t0: Instant,
) -> Completion {
    let mut final_content = content.to_string();

    // Fallback tool call extraction: if upstream server emitted raw XML or JSON
    // tool calls inside content (common with llama.cpp, Qwen chat templates,
    // or when reasoning tokens precede function calls), extract them into structured ToolCalls.
    if tool_calls.is_empty() {
        let (stripped, fallback_tcs) = extract_fallback_tool_calls(content);
        if !fallback_tcs.is_empty() {
            final_content = stripped;
            for tc in fallback_tcs {
                tool_calls.insert(tc.index, tc);
            }
            if finish_reason.is_none() || finish_reason.as_deref() == Some("stop") {
                finish_reason = Some("tool_calls".to_string());
            }
        }
    }

    let total = t0.elapsed();
    // Reasoning tokens are recorded exactly as the engine reported them in
    // `completion_tokens_details.reasoning_tokens`. A turn whose engine
    // published no exact count keeps `None`: an unreported count is never
    // coerced to a fabricated zero, and streamed text length is never
    // converted into a token estimate.
    // Effective throughput is engine-measured only: the engine's decoded
    // token count over the engine's decode window. Client wall clock never
    // becomes a rate figure; without engine decode timing the rate stays
    // unavailable rather than being approximated.
    // Effective throughput is engine-measured only: the engine's decoded
    // token count over the engine's decode window. `completion_tokens`
    // includes reasoning tokens and is never a decode-rate numerator; a
    // client wall-clock fallback would fabricate a rate the engine never
    // measured.
    let tokens_per_sec = engine_timing
        .decode_tokens
        .zip(engine_timing.decode_ms)
        .filter(|(_, ms)| *ms > 0.0)
        .map(|(n, ms)| n as f64 / (ms / 1000.0));
    Completion {
        content: final_content,
        reasoning_content,
        tool_calls: tool_calls.into_values().collect(),
        finish_reason,
        metrics: Metrics {
            ttft_ms: ttft.map(|d| d.as_secs_f64() * 1000.0),
            total_ms: total.as_secs_f64() * 1000.0,
            tokens_per_sec,
            prompt_tokens,
            cached_tokens: cached_tokens.or(engine_timing.cached_tokens),
            completion_tokens,
            reasoning_tokens,
            engine: engine_timing,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Json;
    use axum::Router;
    use axum::body::Body;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::routing::{get, post};
    use futures_util::stream;

    fn test_config(base_url: &str) -> Config {
        let mut config = super::super::test_config();
        config.model = Some("test-model".into());
        config.base_url = Some(base_url.into());
        config.api_key = Some("sk-test".into());
        config
    }

    fn msg() -> Message {
        Message {
            role: "user".into(),
            content: "hi".into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    async fn start(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    fn sse_response(frames: &[&str]) -> axum::response::Response {
        let chunks: Vec<axum::body::Bytes> = frames
            .iter()
            .map(|f| axum::body::Bytes::from(format!("data: {f}\n\n")))
            .collect();
        Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
    }

    async fn stream_handler() -> axum::response::Response {
        sse_response(&[
            r#"{"choices":[{"delta":{"content":"Hel"}}]}"#,
            r#"{"choices":[{"delta":{"content":"lo"}}]}"#,
            r#"{"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}"#,
            "[DONE]",
        ])
    }

    async fn tools_handler() -> axum::response::Response {
        sse_response(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"get_weather"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"ci"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":\"Paris\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            "[DONE]",
        ])
    }

    /// Tool-call deltas WITHOUT an `index` field (Ollama / Magnitude / older
    /// llama.cpp): every delta must land in slot 0 instead of being dropped.
    async fn tools_no_index_handler() -> axum::response::Response {
        sse_response(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"id":"call_1","function":{"name":"get_weather"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"ci"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"ty\":\"Paris\"}"}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            "[DONE]",
        ])
    }

    /// A stream that never emits a newline: the incomplete-line buffer must
    /// fail with the SSE cap error instead of growing without bound. Each
    /// chunk carries one byte of filler and the stream then stays open, so
    /// the client observes the cap violation on live data rather than on a
    /// transport error.
    async fn endless_line_handler() -> axum::response::Response {
        let first = axum::body::Bytes::from("x".repeat(MAX_SSE_LINE_BYTES));
        let tail = stream::repeat(axum::body::Bytes::from_static(b"x")).map(Ok);
        let body =
            futures_util::stream::once(async move { Ok::<_, std::io::Error>(first) }).chain(tail);
        Body::from_stream(body).into_response()
    }

    async fn metrics_handler() -> axum::response::Response {
        sse_response(&[
            r#"{"choices":[{"delta":{"content":"one two three four five"}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":5}}"#,
            "[DONE]",
        ])
    }

    async fn err400_handler() -> (StatusCode, &'static str) {
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"bad model"}}"#,
        )
    }

    async fn err500_handler() -> (StatusCode, &'static str) {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            r#"{"error":{"message":"boom"}}"#,
        )
    }

    async fn split_handler() -> axum::response::Response {
        let line = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n";
        let bytes = line.as_bytes();
        let mid = bytes.len() / 2;
        let a = axum::body::Bytes::copy_from_slice(&bytes[..mid]);
        let b = axum::body::Bytes::copy_from_slice(&bytes[mid..]);
        let s = stream::iter(vec![a, b])
            .map(|c| async move {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                Ok::<_, std::io::Error>(c)
            })
            .buffered(2);
        Body::from_stream(s).into_response()
    }

    async fn non_stream_handler() -> Json<Value> {
        Json(json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "pong",
                    "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]
                },
                "finish_reason": "stop"
            }],
            "usage": {"completion_tokens": 7}
        }))
    }

    #[tokio::test]
    async fn streamed_deltas_assemble_into_one_message() {
        let app = Router::new().route("/chat/completions", post(stream_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.content, "Hello world");
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
        assert!(out.tool_calls.is_empty());
    }

    #[tokio::test]
    async fn tool_calls_assembled_across_fragments() {
        let app = Router::new().route("/chat/completions", post(tools_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "call_1");
        assert_eq!(out.tool_calls[0].name, "get_weather");
        assert_eq!(out.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
        assert_eq!(out.finish_reason.as_deref(), Some("tool_calls"));
    }

    /// Tool-call deltas without an `index` field must still assemble (into
    /// slot 0), not be silently dropped.
    #[tokio::test]
    async fn tool_calls_without_index_field_still_assemble() {
        let app = Router::new().route("/chat/completions", post(tools_no_index_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(
            out.tool_calls.len(),
            1,
            "index-less deltas must not be dropped: {out:?}"
        );
        assert_eq!(out.tool_calls[0].id, "call_1");
        assert_eq!(out.tool_calls[0].name, "get_weather");
        assert_eq!(out.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    /// A newline-less stream beyond the 16 MiB incomplete-line cap must fail
    /// with a typed SSE error instead of buffering without bound.
    #[tokio::test]
    async fn endless_newline_less_stream_fails_with_sse_cap_error() {
        let app = Router::new().route("/chat/completions", post(endless_line_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let err = client.chat(&[msg()], &[], true, None).await.unwrap_err();
        assert!(
            matches!(err, EngineError::Sse(ref m) if m.contains("cap")),
            "expected the SSE line-cap error, got {err:?}"
        );
    }

    #[tokio::test]
    async fn ttft_present_and_no_client_side_velocity_fabrication() {
        let app = Router::new().route("/chat/completions", post(metrics_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert!(out.metrics.ttft_ms.is_some());
        // The engine published no decode timing, so no rate is fabricated:
        // client wall clock never becomes a throughput figure.
        assert!(out.metrics.tokens_per_sec.is_none());
        assert!(out.metrics.total_ms > 0.0);
        assert_eq!(out.metrics.completion_tokens, Some(5));
    }

    /// Reasoning tokens are recorded exactly as the engine reported them:
    /// 600 streamed reasoning chars with a reported
    /// `completion_tokens_details.reasoning_tokens: 1` must yield exactly 1,
    /// never a char-divided estimate.
    #[tokio::test]
    async fn reasoning_tokens_record_only_the_engine_reported_count() {
        async fn bogus_usage_handler() -> axum::response::Response {
            // 600 varied reasoning chars (avoids the repetition detector):
            // chunks of 120 chars each so no single delta trips char-repeat.
            let reasoning: String = (0..600).map(|i| (b'a' + (i % 26) as u8) as char).collect();
            let chunks = vec![
                axum::body::Bytes::from(format!(
                    "data: {}\n\n",
                    json!({"choices": [{"delta": {"reasoning_content": reasoning}}]})
                )),
                axum::body::Bytes::from(format!(
                    "data: {}\n\n",
                    json!({
                        "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 50,
                            "completion_tokens": 220,
                            "completion_tokens_details": {"reasoning_tokens": 1}
                        }
                    })
                )),
                axum::body::Bytes::from("data: [DONE]\n\n"),
            ];
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }

        let app = Router::new().route("/chat/completions", post(bogus_usage_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let comp = client.chat(&[msg()], &[], true, None).await.unwrap();
        let rt = comp
            .metrics
            .reasoning_tokens
            .expect("reasoning_tokens must be populated");
        assert_eq!(
            rt, 1,
            "the engine-reported count is recorded verbatim, never estimated from text length: {rt}"
        );
    }

    /// `tokens_per_sec` must reflect true decode velocity,
    /// not the TTFT-diluted whole-request rate. Engine timings: 100 tokens in
    /// 2,000 ms decode => 50 tok/s, while total_ms (~2,050 ms incl. prefill)
    /// would dilute the headline to ~48.8 tok/s.
    #[tokio::test]
    async fn tokens_per_sec_reflects_decode_rate_not_ttft_diluted_total() {
        async fn timed_stream_handler() -> axum::response::Response {
            // Two frames each: first byte of a word is content (resets ttft),
            // following frames carry timings/usage so the stream is well-formed.
            sse_response(&[
                r#"{"choices":[{"delta":{"content":"one "}}]}"#,
                r#"{"choices":[{"delta":{"content":"two "}}]}"#,
                r#"{"choices":[{"delta":{"content":"three "}}]}"#,
                r#"{"choices":[],"timings":{"prompt_n":10,"prompt_ms":50.0,"predicted_n":5,"predicted_ms":100.0}}"#,
                r#"{"choices":[{"delta":{"content":"four "}}]}"#,
                r#"{"choices":[{"delta":{"content":"five"}}]}"#,
                r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
                "[DONE]",
            ])
        }

        let app = Router::new().route("/chat/completions", post(timed_stream_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        let tps = out.metrics.tokens_per_sec.expect("tokens_per_sec");
        // Deterministic check: with engine decode timings present (5 tokens /
        // 100 ms => 50 tok/s) the headline rate must match decode velocity.
        // The pre-fix formula divided by whole-request wall time (~200 ms+
        // locally incl. prefill + client overhead) and reported < 25 tok/s.
        assert!(
            (tps - 50.0).abs() < 5.0,
            "tokens_per_sec must equal engine decode velocity (~50), got {tps}"
        );
    }

    #[test]
    fn extract_llama_cpp_timings() {
        let v = json!({
            "timings": {
                "cache_n": 236,
                "prompt_n": 100,
                "prompt_ms": 50.0,
                "predicted_n": 100,
                "predicted_ms": 2000.0
            }
        });
        let t = extract_engine_timing(&v).expect("llama.cpp timings");
        assert_eq!(t.source, TimingSource::LlamaCpp);
        assert_eq!(t.prompt_tokens, Some(100));
        assert_eq!(t.cached_tokens, Some(236));
        assert_eq!(t.decode_tokens, Some(100));
        assert_eq!(t.prefill_tps(), Some(2000.0));
        assert_eq!(t.decode_tps(), Some(50.0));
    }

    /// SGLang's `meta_info{}` publishes engine timestamps; prefill and decode
    /// are derived only from those timestamps, never from client wall clock.
    #[test]
    fn extract_sglang_meta_info() {
        let v = json!({
            "meta_info": {
                "prompt_tokens": 1000,
                "cached_tokens": 800,
                "completion_tokens": 50,
                "e2e_latency": 2.0,
                "request_received_ts": 1000.0,
                "request_scheduled_ts": 1000.0,
                "prefill_finished_ts": 1000.2
            }
        });
        let t = extract_engine_timing(&v).expect("sglang meta_info");
        assert_eq!(t.source, TimingSource::Sglang);
        assert_eq!(t.prompt_tokens, Some(200));
        assert_eq!(t.cached_tokens, Some(800));
        assert!((t.prompt_ms.unwrap() - 200.0).abs() < 0.01);
        assert!((t.decode_ms.unwrap() - 1800.0).abs() < 0.01);
        assert!((t.decode_tps().unwrap() - 50.0 / 1.8).abs() < 0.01);
    }

    /// vLLM's `metrics{}` block (enabled with `--enable-per-request-metrics`)
    /// is engine-measured: queue, TTFT, and decode time.
    #[test]
    fn extract_vllm_per_request_metrics() {
        let v = json!({
            "usage": {
                "prompt_tokens": 4265,
                "completion_tokens": 127,
                "prompt_tokens_details": {"cached_tokens": 3264}
            },
            "metrics": {
                "time_to_first_token_ms": 1121.25,
                "generation_time_ms": 985.69,
                "queue_time_ms": 0.02,
                "tokens_per_second": 60.28
            }
        });
        let t = extract_engine_timing(&v).expect("vllm per-request metrics");
        assert_eq!(t.source, TimingSource::Vllm);
        assert_eq!(t.prompt_tokens, Some(1001));
        assert_eq!(t.cached_tokens, Some(3264));
        assert_eq!(t.decode_tokens, Some(127));
        assert!((t.prompt_ms.unwrap() - 1121.23).abs() < 0.1);
        assert!((t.decode_ms.unwrap() - 985.69).abs() < 0.1);
        assert!((t.decode_tps().unwrap() - 128.84).abs() < 0.1);
    }

    /// A cache-dominated llama.cpp turn can report its prefill window with
    /// the fresh-token count absent or zero. The evaluated-token count is
    /// recovered from usage (prompt tokens minus cache reads) so the prefill
    /// rate stays computable instead of collapsing to "no engine timing".
    #[test]
    fn extract_llama_cpp_recovers_fresh_tokens_from_usage_when_cache_dominates() {
        let v = json!({
            "timings": {"cache_n": 4000, "prompt_ms": 25.0, "predicted_n": 10, "predicted_ms": 100.0},
            "usage": {"prompt_tokens": 4100, "completion_tokens": 10,
                      "prompt_tokens_details": {"cached_tokens": 4000}}
        });
        let t = extract_engine_timing(&v).expect("llama.cpp timings");
        assert_eq!(t.prompt_tokens, Some(100));
        assert_eq!(t.cached_tokens, Some(4000));
        assert_eq!(t.prefill_tps(), Some(4000.0));

        // An explicit zero prompt_n takes the same recovery path.
        let v = json!({
            "timings": {"prompt_n": 0, "cache_n": 900, "prompt_ms": 10.0},
            "usage": {"prompt_tokens": 1000,
                      "prompt_tokens_details": {"cached_tokens": 900}}
        });
        let t = extract_engine_timing(&v).expect("llama.cpp timings");
        assert_eq!(t.prompt_tokens, Some(100));
        assert_eq!(t.prefill_tps(), Some(10000.0));

        // A nonzero prompt_n is authoritative: usage never overrides it.
        let v = json!({
            "timings": {"prompt_n": 50, "cache_n": 0, "prompt_ms": 10.0},
            "usage": {"prompt_tokens": 5000, "prompt_tokens_details": {"cached_tokens": 0}}
        });
        let t = extract_engine_timing(&v).expect("llama.cpp timings");
        assert_eq!(t.prompt_tokens, Some(50));
    }

    /// The SGLang `meta_info` arm mirrors the llama.cpp recovery: a
    /// cache-saturated turn with no fresh-token count still yields a prefill
    /// rate from usage-derived evaluated tokens.
    #[test]
    fn extract_sglang_recovers_fresh_tokens_from_usage_when_cache_dominates() {
        let v = json!({
            "meta_info": {
                "prompt_tokens": 0,
                "cached_tokens": 9000,
                "completion_tokens": 40,
                "e2e_latency": 1.0,
                "request_received_ts": 1000.0,
                "request_scheduled_ts": 1000.0,
                "prefill_finished_ts": 1000.1
            },
            "usage": {"prompt_tokens": 9200,
                      "prompt_tokens_details": {"cached_tokens": 9000}}
        });
        let t = extract_engine_timing(&v).expect("sglang meta_info");
        // 9200 - 9000 = 200 fresh tokens over ~100 ms of prefill (the
        // timestamp delta carries float noise, so the rate is compared
        // with a tolerance).
        assert_eq!(t.prompt_tokens, Some(200));
        let tps = t.prefill_tps().expect("prefill rate");
        assert!((tps - 2000.0).abs() < 1.0, "prefill rate {tps}");
    }

    /// A plain OpenAI-compatible payload exposes usage but no engine timings;
    /// the extractor must refuse to invent them.
    #[test]
    fn extract_returns_none_without_engine_timings() {
        let v = json!({"usage": {"prompt_tokens": 10, "completion_tokens": 5}});
        assert!(extract_engine_timing(&v).is_none());
    }

    #[tokio::test]
    async fn upstream_http_error_returns_status_and_body() {
        let app = Router::new().route("/chat/completions", post(err400_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let err = client.chat(&[msg()], &[], true, None).await.unwrap_err();
        match err {
            EngineError::Http { status, body } => {
                assert_eq!(status, 400);
                assert!(body.contains("bad model"), "{body}");
            }
            other => panic!("expected Http error, got {other:?}"),
        }

        let app = Router::new().route("/chat/completions", post(err500_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let err = client.chat(&[msg()], &[], true, None).await.unwrap_err();
        match err {
            EngineError::Http { status, body } => {
                assert_eq!(status, 500);
                assert!(body.contains("boom"), "{body}");
            }
            other => panic!("expected Http error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn sse_json_split_across_chunks_parses() {
        let app = Router::new().route("/chat/completions", post(split_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.content, "Hello");
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    }

    /// Multi-chunk SSE responses whose total wall time exceeds the loopback
    /// connect-timeout budget (500 ms) must decode cleanly: the connect-phase
    /// bound never applies to the response body, so no
    /// "error decoding response body" may surface.
    #[tokio::test]
    async fn slow_multichunk_stream_outlives_connect_timeout_budget() {
        async fn slow_handler() -> axum::response::Response {
            // 8 chunks, 120 ms apart: ~1 s total, double the 500 ms budget.
            let frames = vec![
                r#"{"choices":[{"delta":{"content":"chunk-1 "}}]}"#,
                r#"{"choices":[{"delta":{"content":"chunk-2 "}}]}"#,
                r#"{"choices":[{"delta":{"content":"chunk-3 "}}]}"#,
                r#"{"choices":[{"delta":{"content":"chunk-4 "}}]}"#,
                r#"{"choices":[{"delta":{"content":"chunk-5 "}}]}"#,
                r#"{"choices":[{"delta":{"content":"chunk-6 "}}]}"#,
                r#"{"choices":[{"delta":{"content":"chunk-7 "}}]}"#,
                r#"{"choices":[{"delta":{"content":"chunk-8"},"finish_reason":"stop"}]}"#,
                "[DONE]",
            ];
            let body = stream::iter(frames).then(|f| async move {
                let bytes = axum::body::Bytes::from(format!(
                    "data: {f}

"
                ));
                tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                Ok::<_, std::io::Error>(bytes)
            });
            Body::from_stream(body).into_response()
        }

        let app = Router::new().route("/chat/completions", post(slow_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(
            out.content,
            "chunk-1 chunk-2 chunk-3 chunk-4 chunk-5 chunk-6 chunk-7 chunk-8"
        );
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    }

    /// Many small chunks with per-chunk delays (a slow, chatty engine) must
    /// assemble verbatim: no chunk-boundary decode error, no lost delta.
    #[tokio::test]
    async fn delayed_small_chunks_assemble_verbatim() {
        async fn chatty_handler() -> axum::response::Response {
            let words: Vec<String> = (0..40).map(|i| format!("w{i} ")).collect();
            let body = stream::iter(words)
                .then(|w| async move {
                    let frame =
                        format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{w}\"}}}}]}}");
                    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                    Ok::<_, std::io::Error>(axum::body::Bytes::from(format!(
                        "{frame}

"
                    )))
                })
                .chain(stream::iter(vec![Ok::<_, std::io::Error>(
                    axum::body::Bytes::from_static(
                        b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}

data: [DONE]

",
                    ),
                )]));
            Body::from_stream(body).into_response()
        }

        let app = Router::new().route("/chat/completions", post(chatty_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        let expected: String = (0..40).map(|i| format!("w{i} ")).collect();
        assert_eq!(out.content, expected);
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn loopback_base_urls_get_a_short_connect_timeout() {
        assert!(is_loopback_base_url("http://127.0.0.1:8080/v1"));
        assert!(is_loopback_base_url("http://localhost:8080/v1"));
        assert!(is_loopback_base_url("http://[::1]:8080/v1"));
        assert!(!is_loopback_base_url("http://10.0.0.5:8080/v1"));
        assert!(!is_loopback_base_url("not a url"));
        assert_eq!(
            EngineClient::default_connect_timeout("http://127.0.0.1:1"),
            std::time::Duration::from_millis(500)
        );
        assert_eq!(
            EngineClient::default_connect_timeout("http://10.0.0.5:1"),
            std::time::Duration::from_secs(5)
        );
    }

    #[tokio::test]
    async fn connection_refused_is_clean_err() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        // The loopback default connect timeout keeps the dead-port probe in
        // milliseconds; the error path under test is identical to any other.
        let client = EngineClient::from_config(&test_config(&format!("http://{addr}"))).unwrap();
        let err = client.chat(&[msg()], &[], true, None).await.unwrap_err();
        assert!(matches!(err, EngineError::Connect { .. }), "{err:?}");
    }

    #[tokio::test]
    async fn non_streaming_completion() {
        let app = Router::new().route("/chat/completions", post(non_stream_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], false, None).await.unwrap();
        assert_eq!(out.content, "pong");
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
        assert_eq!(out.metrics.completion_tokens, Some(7));
        assert_eq!(out.tool_calls[0].name, "f");
    }

    #[test]
    fn missing_config_fields_are_errors() {
        let mut cfg = test_config("http://127.0.0.1:1");
        cfg.base_url = None;
        assert!(matches!(
            EngineClient::from_config(&cfg),
            Err(EngineError::MissingConfig { field: "base_url" })
        ));
        let mut cfg = test_config("http://127.0.0.1:1");
        cfg.model = None;
        assert!(matches!(
            EngineClient::from_config(&cfg),
            Err(EngineError::MissingConfig { field: "model" })
        ));
    }

    // ------------------------------------------------------------------
    // reasoning_effort payload shape. A capturing handler records the
    // received request body; the test asserts on exactly what was
    // serialized. The OpenAI-compatible contract sends `reasoning_effort`
    // as a top-level string and omits it entirely when unset.
    // ------------------------------------------------------------------

    fn assert_effort_fields(body: &Value, effort: Option<&str>) {
        let tl = body.get("reasoning_effort");
        match effort {
            Some(e) => {
                assert_eq!(
                    tl,
                    Some(&json!(e)),
                    "top-level reasoning_effort must be sent verbatim: {body}"
                );
            }
            None => {
                assert!(
                    tl.is_none(),
                    "absent effort must omit reasoning_effort: {body}"
                );
            }
        }
    }

    /// Echo the serialized request body back inside the completion's
    /// `content` field, so a test can recover exactly what the client sent
    /// (the client parses `content` as a string, which we then re-parse).
    async fn echo_request_body(Json(body): Json<Value>) -> Json<Value> {
        Json(json!({
            "choices": [{
                "message": { "content": serde_json::to_string(&body).unwrap() },
                "finish_reason": "stop"
            }]
        }))
    }

    /// Start an echo server; return its base URL.
    async fn start_echo_server() -> String {
        let app = Router::new().route("/chat/completions", post(echo_request_body));
        start(app).await
    }

    /// Recover the request body the client sent (re-parsed from the echo).
    fn sent_body(out: &Completion) -> Value {
        serde_json::from_str(&out.content).expect("echoed request body must be valid JSON")
    }

    #[tokio::test]
    async fn effort_serialized_as_top_level_reasoning_effort() {
        let base = start_echo_server().await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client
            .chat(&[msg()], &[], false, Some("xhigh"))
            .await
            .unwrap();
        let sent = sent_body(&out);
        assert_effort_fields(&sent, Some("xhigh"));
    }

    #[tokio::test]
    async fn absent_effort_serializes_no_effort_fields() {
        let base = start_echo_server().await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], false, None).await.unwrap();
        let sent = sent_body(&out);
        assert_effort_fields(&sent, None);
    }

    #[tokio::test]
    async fn extra_body_merges_without_clobbering_core_fields() {
        let base = start_echo_server().await;
        let mut cfg = test_config(&base);
        let mut extra = serde_json::Map::new();
        extra.insert(
            "chat_template_kwargs".into(),
            json!({ "enable_thinking": true }),
        );
        // Hostile collision: core fields must survive untouched.
        extra.insert("model".into(), json!("clobber-attempt"));
        extra.insert("stream".into(), json!("clobber-attempt"));
        cfg.extra_body = Some(extra);
        let client = EngineClient::from_config(&cfg).unwrap();
        let out = client.chat(&[msg()], &[], false, None).await.unwrap();
        let sent = sent_body(&out);
        assert_eq!(
            sent.get("chat_template_kwargs"),
            Some(&json!({ "enable_thinking": true })),
            "extra_body keys must pass through: {sent}"
        );
        assert_eq!(
            sent.get("model"),
            Some(&json!("test-model")),
            "core `model` must not be clobbered: {sent}"
        );
        assert_eq!(
            sent.get("stream"),
            Some(&json!(false)),
            "core `stream` must not be clobbered: {sent}"
        );
        assert!(
            sent.get("messages").is_some(),
            "core `messages` must survive: {sent}"
        );
    }

    #[test]
    fn multimodal_visual_inspection_serializes_image_url() {
        let m = Message {
            role: "user".into(),
            content: "[Visual Inspection Attachment: data:image/png;base64,iVBORw0KGgo=]".into(),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning_content: None,
        };
        let json = m.to_json();
        assert_eq!(json["role"], "user");
        let parts = json["content"].as_array().expect("must be content array");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgo="
        );
    }

    #[test]
    fn multimodal_visual_inspection_with_whitespace_and_newline() {
        let m = Message {
            role: "user".into(),
            content: "  [Visual Inspection Attachment: data:image/jpeg;base64,abc123==] \r\n"
                .into(),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning_content: None,
        };
        let json = m.to_json();
        let parts = json["content"].as_array().expect("must be content array");
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/jpeg;base64,abc123=="
        );
    }

    #[test]
    fn multimodal_malformed_retains_string_content() {
        let m = Message {
            role: "user".into(),
            content: "[Visual Inspection Attachment: not-an-image]".into(),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning_content: None,
        };
        let json = m.to_json();
        assert!(json["content"].is_string());
    }

    #[test]
    fn reasoning_content_omitted_when_none_blank_or_whitespace() {
        // None: no `reasoning_content` key at all — the wire shape stays
        // byte-identical to a non-thinking assistant message.
        let m = Message {
            role: "assistant".into(),
            content: "done".into(),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning_content: None,
        };
        let json = m.to_json();
        assert!(json.get("reasoning_content").is_none());

        // Blank / whitespace-only traces are dropped too.
        for blank in [Some(String::new()), Some("   \n ".to_string())] {
            let m = Message {
                role: "assistant".into(),
                content: "done".into(),
                tool_calls: vec![],
                tool_call_id: None,
                reasoning_content: blank,
            };
            assert!(
                m.to_json().get("reasoning_content").is_none(),
                "blank trace must not serialize a key"
            );
        }
    }

    #[test]
    fn reasoning_content_present_serializes_trimmed() {
        let m = Message {
            role: "assistant".into(),
            content: "done".into(),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning_content: Some("  weighing the options  ".to_string()),
        };
        let json = m.to_json();
        assert_eq!(json["reasoning_content"], json!("weighing the options"));
    }

    #[test]
    fn test_extract_fallback_qwen_xml_single_param() {
        let raw = "I will check the files.\n\n<tool_call>\n<function=bash>\n<parameter=command>\ncargo test config\n</parameter>\n</function>\n</tool_call>";
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        assert_eq!(stripped, "I will check the files.");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "bash");
        assert_eq!(tcs[0].arguments, r#"{"command":"cargo test config"}"#);
    }

    #[test]
    fn test_extract_fallback_qwen_xml_multi_param() {
        let raw = "<tool_call>\n<function=edit_file>\n<parameter=path>\nsrc/config.rs\n</parameter>\n<parameter=old_str>\nlet a = 1;\n</parameter>\n<parameter=new_str>\nlet a = 2;\n</parameter>\n</function>\n</tool_call>";
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        assert_eq!(stripped, "");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "edit_file");
        let parsed: Value = serde_json::from_str(&tcs[0].arguments).unwrap();
        assert_eq!(parsed["path"], "src/config.rs");
        assert_eq!(parsed["old_str"], "let a = 1;");
        assert_eq!(parsed["new_str"], "let a = 2;");
    }

    #[test]
    fn test_extract_fallback_qwen_xml_parallel() {
        let raw = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>";
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        assert_eq!(stripped, "");
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0].name, "read_file");
        assert_eq!(tcs[0].index, 0);
        assert_eq!(tcs[1].name, "read_file");
        assert_eq!(tcs[1].index, 1);
    }

    #[test]
    fn test_extract_fallback_hermes_json() {
        let raw = "Executing now:\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"cargo test\"}}\n</tool_call>";
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        assert_eq!(stripped, "Executing now:");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "bash");
        assert_eq!(tcs[0].arguments, r#"{"command":"cargo test"}"#);
    }

    #[test]
    fn test_assemble_populates_fallback_tool_calls() {
        let raw = "<tool_call>\n<function=bash>\n<parameter=command>\necho 1\n</parameter>\n</function>\n</tool_call>";
        let completion = assemble(
            raw,
            None,
            BTreeMap::new(),
            Some("stop".into()),
            None,
            None,
            None,
            None,
            None,
            EngineTiming::default(),
            Instant::now(),
        );
        assert_eq!(completion.content, "");
        assert_eq!(completion.tool_calls.len(), 1);
        assert_eq!(completion.tool_calls[0].name, "bash");
        assert_eq!(completion.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn test_extract_fallback_numeric_and_boolean_string_params_not_coerced() {
        let raw = String::from_utf8(vec![
            0x3C, 0x74, 0x6F, 0x6F, 0x6C, 0x5F, 0x63, 0x61, 0x6C, 0x6C, 0x3E, 0x0A, 0x3C, 0x66,
            0x75, 0x6E, 0x63, 0x74, 0x69, 0x6F, 0x6E, 0x3D, 0x65, 0x64, 0x69, 0x74, 0x5F, 0x66,
            0x69, 0x6C, 0x65, 0x3E, 0x0A, 0x3C, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65,
            0x72, 0x3D, 0x70, 0x61, 0x74, 0x68, 0x3E, 0x34, 0x30, 0x34, 0x2E, 0x68, 0x74, 0x6D,
            0x6C, 0x3C, 0x2F, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72, 0x3E, 0x0A,
            0x3C, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72, 0x3D, 0x6F, 0x6C, 0x64,
            0x5F, 0x73, 0x74, 0x72, 0x69, 0x6E, 0x67, 0x3E, 0x74, 0x72, 0x75, 0x65, 0x3C, 0x2F,
            0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72, 0x3E, 0x0A, 0x3C, 0x70, 0x61,
            0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72, 0x3D, 0x6E, 0x65, 0x77, 0x5F, 0x73, 0x74,
            0x72, 0x69, 0x6E, 0x67, 0x3E, 0x31, 0x32, 0x33, 0x3C, 0x2F, 0x70, 0x61, 0x72, 0x61,
            0x6D, 0x65, 0x74, 0x65, 0x72, 0x3E, 0x0A, 0x3C, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65,
            0x74, 0x65, 0x72, 0x3D, 0x6F, 0x76, 0x65, 0x72, 0x77, 0x72, 0x69, 0x74, 0x65, 0x3E,
            0x66, 0x61, 0x6C, 0x73, 0x65, 0x3C, 0x2F, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74,
            0x65, 0x72, 0x3E, 0x0A, 0x3C, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72,
            0x3D, 0x73, 0x74, 0x61, 0x72, 0x74, 0x5F, 0x6C, 0x69, 0x6E, 0x65, 0x3E, 0x34, 0x32,
            0x3C, 0x2F, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72, 0x3E, 0x0A, 0x3C,
            0x2F, 0x66, 0x75, 0x6E, 0x63, 0x74, 0x69, 0x6F, 0x6E, 0x3E, 0x0A, 0x3C, 0x2F, 0x74,
            0x6F, 0x6F, 0x6C, 0x5F, 0x63, 0x61, 0x6C, 0x6C, 0x3E,
        ])
        .unwrap();
        let (stripped, tcs) = extract_fallback_tool_calls(&raw);
        assert_eq!(stripped, "");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "edit_file");
        let parsed: Value = serde_json::from_str(&tcs[0].arguments).unwrap();
        // Path, old_string, and new_string must remain strings!
        assert_eq!(parsed["path"], "404.html");
        assert_eq!(parsed["old_string"], "true");
        assert_eq!(parsed["new_string"], "123");
        // Overwrite must be boolean false
        assert_eq!(parsed["overwrite"], false);
        // Start_line must be integer 42
        assert_eq!(parsed["start_line"], 42);
    }

    #[test]
    fn test_extract_fallback_ignores_hypothetical_tool_call_inside_think() {
        let raw = String::from_utf8(vec![
            0x3C, 0x74, 0x68, 0x69, 0x6E, 0x6B, 0x3E, 0x0A, 0x53, 0x68, 0x6F, 0x75, 0x6C, 0x64,
            0x20, 0x49, 0x20, 0x72, 0x75, 0x6E, 0x20, 0x3C, 0x74, 0x6F, 0x6F, 0x6C, 0x5F, 0x63,
            0x61, 0x6C, 0x6C, 0x3E, 0x3C, 0x66, 0x75, 0x6E, 0x63, 0x74, 0x69, 0x6F, 0x6E, 0x3D,
            0x62, 0x61, 0x73, 0x68, 0x3E, 0x3C, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65,
            0x72, 0x3D, 0x63, 0x6F, 0x6D, 0x6D, 0x61, 0x6E, 0x64, 0x3E, 0x72, 0x6D, 0x20, 0x2D,
            0x72, 0x66, 0x20, 0x2F, 0x3C, 0x2F, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65,
            0x72, 0x3E, 0x3C, 0x2F, 0x66, 0x75, 0x6E, 0x63, 0x74, 0x69, 0x6F, 0x6E, 0x3E, 0x3C,
            0x2F, 0x74, 0x6F, 0x6F, 0x6C, 0x5F, 0x63, 0x61, 0x6C, 0x6C, 0x3E, 0x3F, 0x20, 0x4E,
            0x6F, 0x2C, 0x20, 0x74, 0x68, 0x61, 0x74, 0x20, 0x77, 0x6F, 0x75, 0x6C, 0x64, 0x20,
            0x64, 0x65, 0x73, 0x74, 0x72, 0x6F, 0x79, 0x20, 0x65, 0x76, 0x65, 0x72, 0x79, 0x74,
            0x68, 0x69, 0x6E, 0x67, 0x2E, 0x0A, 0x3C, 0x2F, 0x74, 0x68, 0x69, 0x6E, 0x6B, 0x3E,
            0x0A, 0x49, 0x20, 0x77, 0x69, 0x6C, 0x6C, 0x20, 0x6C, 0x69, 0x73, 0x74, 0x20, 0x74,
            0x68, 0x65, 0x20, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x6F, 0x72, 0x79, 0x3A, 0x0A,
            0x3C, 0x74, 0x6F, 0x6F, 0x6C, 0x5F, 0x63, 0x61, 0x6C, 0x6C, 0x3E, 0x0A, 0x3C, 0x66,
            0x75, 0x6E, 0x63, 0x74, 0x69, 0x6F, 0x6E, 0x3D, 0x62, 0x61, 0x73, 0x68, 0x3E, 0x0A,
            0x3C, 0x70, 0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72, 0x3D, 0x63, 0x6F, 0x6D,
            0x6D, 0x61, 0x6E, 0x64, 0x3E, 0x6C, 0x73, 0x20, 0x2D, 0x6C, 0x61, 0x3C, 0x2F, 0x70,
            0x61, 0x72, 0x61, 0x6D, 0x65, 0x74, 0x65, 0x72, 0x3E, 0x0A, 0x3C, 0x2F, 0x66, 0x75,
            0x6E, 0x63, 0x74, 0x69, 0x6F, 0x6E, 0x3E, 0x0A, 0x3C, 0x2F, 0x74, 0x6F, 0x6F, 0x6C,
            0x5F, 0x63, 0x61, 0x6C, 0x6C, 0x3E,
        ])
        .unwrap();
        let (stripped, tcs) = extract_fallback_tool_calls(&raw);
        // The hypothetical tool call inside <think> must NOT be extracted!
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "bash");
        assert_eq!(tcs[0].arguments, r#"{"command":"ls -la"}"#);
        // The <think> block must be preserved in the stripped output
        assert!(stripped.contains("<think>"));
        assert!(stripped.contains("rm -rf /"));
        assert!(stripped.contains("</think>"));
        assert!(!stripped.contains("ls -la"));
    }

    #[test]
    fn test_extract_fallback_openai_nested_function_format() {
        let raw = r#"<tool_call>
{"function": {"name": "read_file", "arguments": {"path": "Cargo.toml", "start_line": 1}}}
</tool_call>"#;
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        assert_eq!(stripped, "");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "read_file");
        let parsed: Value = serde_json::from_str(&tcs[0].arguments).unwrap();
        assert_eq!(parsed["path"], "Cargo.toml");
        assert_eq!(parsed["start_line"], 1);
    }

    #[test]
    fn test_extract_fallback_hermes_arguments_as_escaped_json_string() {
        let raw = r#"<tool_call>
{"name": "bash", "arguments": "{\"command\": \"pwd\"}"}
</tool_call>"#;
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        assert_eq!(stripped, "");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "bash");
        assert_eq!(tcs[0].arguments, r#"{"command": "pwd"}"#);
    }

    #[test]
    fn test_extract_fallback_multiline_bash_with_nested_quotes_and_xml_tags() {
        let script = "python3 -c \"import sys; print('<item>ok</item>')\"\ncat << 'EOF' > test.py\ndef run():\n    return 'hello'\nEOF\npython3 test.py";
        let raw = format!(
            "<tool_call>\n<function=bash>\n<parameter=command>\n{script}\n</parameter>\n</function>\n</tool_call>"
        );
        let (stripped, tcs) = extract_fallback_tool_calls(&raw);
        assert_eq!(stripped, "");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "bash");
        let parsed: Value = serde_json::from_str(&tcs[0].arguments).unwrap();
        assert_eq!(parsed["command"], script);
    }

    #[test]
    fn test_extract_fallback_mixed_qwen_xml_and_hermes_json() {
        let raw = r#"<tool_call>
<function=read_file>
<parameter=path>src/lib.rs</parameter>
</function>
</tool_call>
<tool_call>
{"name": "read_file", "arguments": {"path": "src/main.rs"}}
</tool_call>"#;
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        assert_eq!(stripped, "");
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0].name, "read_file");
        assert_eq!(tcs[0].index, 0);
        let parsed0: Value = serde_json::from_str(&tcs[0].arguments).unwrap();
        assert_eq!(parsed0["path"], "src/lib.rs");

        assert_eq!(tcs[1].name, "read_file");
        assert_eq!(tcs[1].index, 1);
        let parsed1: Value = serde_json::from_str(&tcs[1].arguments).unwrap();
        assert_eq!(parsed1["path"], "src/main.rs");
    }

    #[test]
    fn test_extract_fallback_malformed_unclosed_tags_graceful() {
        let raw = "<tool_call><function=bash><parameter=command>echo 1";
        let (stripped, tcs) = extract_fallback_tool_calls(raw);
        // Truncated / unclosed must not panic and must return empty tool calls
        assert_eq!(stripped, raw);
        assert!(tcs.is_empty());
    }

    #[tokio::test]
    async fn count_tokens_queries_vllm_tokenize_endpoint() {
        use axum::Json;
        use axum::Router;
        use axum::routing::post;

        let app = Router::new().route(
            "/tokenize",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["model"], "qwen3.8-27b");
                assert!(body["messages"].is_array());
                assert!(body["tools"].is_array());
                Json(json!({"count": 321, "max_model_len": 150000}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let cfg = Config {
            model: Some("qwen3.8-27b".into()),
            base_url: Some(format!("http://{addr}/v1")),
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
            state_dir: std::env::temp_dir(),
        };
        let client = EngineClient::from_config(&cfg).unwrap();
        let msgs = vec![Message {
            role: "user".into(),
            content: "hello".into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }];
        let tools = vec![ToolSchema {
            name: "bash".into(),
            description: "run".into(),
            parameters: json!({"type": "object"}),
        }];
        assert_eq!(client.count_tokens(&msgs, &tools).await, Some(321));

        // The same probe degrades gracefully to `None` when `/tokenize` is
        // absent (404/405) — engines that publish it answer, others do not.
        let app_missing = Router::new();
        let base_missing = start(app_missing).await;
        let cfg_missing = Config {
            model: Some("qwen3.8-27b".into()),
            base_url: Some(base_missing),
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
            state_dir: std::env::temp_dir(),
        };
        let missing_client = EngineClient::from_config(&cfg_missing).unwrap();
        assert_eq!(missing_client.count_tokens(&msgs, &tools).await, None);
    }

    /// A vLLM-style engine that only publishes the Anthropic endpoint must get
    /// the exact `{"input_tokens": N}` count without ever touching `/tokenize`.
    #[tokio::test]
    async fn count_tokens_prefers_strata_messages_endpoint() {
        use axum::Json;
        use axum::Router;
        use axum::routing::post;

        let app = Router::new().route(
            "/v1/messages/count_tokens",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["model"], "qwen3.8-27b");
                // System prompt is hoisted out of the message list.
                assert_eq!(body["system"], "be helpful");
                assert!(body["messages"].is_array());
                assert!(body["tools"].is_array());
                Json(json!({"input_tokens": 777}))
            }),
        );
        let base = start(app).await;
        let cfg = Config {
            model: Some("qwen3.8-27b".into()),
            base_url: Some(format!("{base}/v1")),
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
            state_dir: std::env::temp_dir(),
        };
        let client = EngineClient::from_config(&cfg).unwrap();
        let msgs = vec![
            Message {
                role: "system".into(),
                content: "be helpful".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".into(),
                content: "hello".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        let tools = vec![ToolSchema {
            name: "bash".into(),
            description: "run".into(),
            parameters: json!({"type": "object"}),
        }];
        assert_eq!(client.count_tokens(&msgs, &tools).await, Some(777));
    }

    /// A 404 from `/messages/count_tokens` is memoized per `base_url`: the
    /// wasted probe runs at most once per process, later turns go straight to
    /// `/tokenize` (mirrors the Seppia stats memoization).
    #[tokio::test]
    async fn count_tokens_strata_404_is_memoized_per_base_url() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        // Every path answers 404; the counter only increments for the Strata
        // endpoint, proving how many times that probe actually ran.
        let app = Router::new().fallback(move |req: axum::extract::Request| {
            let counter = counter.clone();
            let path = req.uri().path().to_string();
            async move {
                if path.ends_with("/messages/count_tokens") {
                    counter.fetch_add(1, Ordering::SeqCst);
                }
                axum::response::IntoResponse::into_response(axum::http::StatusCode::NOT_FOUND)
            }
        });
        let base = start(app).await;
        let cfg = Config {
            model: Some("m1".into()),
            base_url: Some(base.clone()),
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
            state_dir: std::env::temp_dir(),
        };
        let client = EngineClient::from_config(&cfg).unwrap();
        let msgs = vec![Message {
            role: "user".into(),
            content: "hello".into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }];
        // First call pays the 404 probe; the rest are memoized away.
        assert_eq!(client.count_tokens(&msgs, &[]).await, None);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(client.count_tokens(&msgs, &[]).await, None);
        assert_eq!(client.count_tokens(&msgs, &[]).await, None);
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "the 404 must be memoized: exactly one /messages/count_tokens probe per base_url"
        );
        // The memo is process-wide and keyed by base_url, so a second client
        // against the same URL also skips the probe.
        let client2 = EngineClient::from_config(&cfg).unwrap();
        assert_eq!(client2.count_tokens(&msgs, &[]).await, None);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    /// The Anthropic payload maps system hoisting, assistant `tool_use` blocks,
    /// tool `tool_result` blocks (merged into one alternating `user` turn), and
    /// OpenAI schemas → `input_schema`.
    #[test]
    fn anthropic_count_tokens_payload_shape() {
        let messages = vec![
            Message {
                role: "system".into(),
                content: "sys one".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "system".into(),
                content: "sys two".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".into(),
                content: "run the tool".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![ToolCall {
                    index: 0,
                    id: "call_1".into(),
                    name: "bash".into(),
                    arguments: r#"{"command": "ls"}"#.into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "file_a".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".into()),
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: "file_b".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("call_2".into()),
                reasoning_content: None,
            },
            Message {
                role: "user".into(),
                content: "and now?".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        let tools = vec![ToolSchema {
            name: "bash".into(),
            description: "run a command".into(),
            parameters: json!({
                "type": "object",
                "properties": {"command": {"type": "string"}},
            }),
        }];

        let body = anthropic_count_tokens_payload("m1", &messages, &tools);

        assert_eq!(body["model"], "m1");
        // System messages hoisted and joined, absent from the message list.
        assert_eq!(body["system"], "sys one\n\nsys two");
        // Roles strictly alternate user/assistant starting with user.
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "run the tool");
        assert_eq!(msgs[1]["role"], "assistant");
        // assistant tool_use block carries parsed input JSON
        let content = msgs[1]["content"].as_array().unwrap();
        let tool_use = content
            .iter()
            .find(|b| b["type"] == "tool_use")
            .expect("tool_use block");
        assert_eq!(tool_use["id"], "call_1");
        assert_eq!(tool_use["name"], "bash");
        assert_eq!(tool_use["input"], json!({"command": "ls"}));
        // Consecutive tool results merged into a single user turn.
        assert_eq!(msgs[2]["role"], "user");
        let results = msgs[2]["content"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["type"], "tool_result");
        assert_eq!(results[0]["tool_use_id"], "call_1");
        assert_eq!(results[0]["content"], "file_a");
        assert_eq!(results[1]["tool_use_id"], "call_2");
        assert_eq!(results[1]["content"], "file_b");
        // Next plain user message starts a fresh turn.
        assert_eq!(msgs[3]["role"], "user");
        assert_eq!(msgs[3]["content"], "and now?");
        // Tool schema mapped to Anthropic shape.
        let t = &body["tools"][0];
        assert_eq!(t["name"], "bash");
        assert_eq!(t["description"], "run a command");
        assert_eq!(t["input_schema"]["properties"]["command"]["type"], "string");
        assert!(t.get("input_schema").is_some());
        assert!(t.get("parameters").is_none());
    }

    #[tokio::test]
    async fn stream_aborts_on_sentence_repetition_loop() {
        async fn loop_stream_handler() -> axum::response::Response {
            let unit = "Let me check src/patchwork's CLI and m2_retrieval's estimate_tokens, and also verify the claims.\n\n";
            let mut frames = Vec::new();
            for _ in 0..12 {
                frames.push(json!({"choices": [{"delta": {"content": unit}}]}).to_string());
            }
            frames.push("[DONE]".to_string());
            let chunks: Vec<axum::body::Bytes> = frames
                .into_iter()
                .map(|f| axum::body::Bytes::from(format!("data: {f}\n\n")))
                .collect();
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }

        let app = Router::new().route("/chat/completions", post(loop_stream_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let err = client.chat(&[msg()], &[], true, None).await.unwrap_err();
        match err {
            EngineError::RepetitionLoop { kind, count, .. } => {
                assert_eq!(kind, "pattern");
                assert!(count >= 6, "expected >=6 repeats, got {count}");
            }
            other => panic!("expected RepetitionLoop error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn stream_aborts_on_reasoning_without_double_count_and_on_tool_calls() {
        // 5 repeats with both `reasoning` and `reasoning_content` must NOT double-count into 10 repeats.
        async fn non_double_count_handler() -> axum::response::Response {
            let unit = "Carefully inspecting src/engine/provider.rs stream frame handling and repetition boundary threshold.";
            let mut frames = Vec::new();
            for _ in 0..5 {
                frames.push(
                    json!({"choices": [{"delta": {
                        "content": "",
                        "reasoning": unit,
                        "reasoning_content": unit
                    }}]})
                    .to_string(),
                );
            }
            frames.push(
                json!({"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]})
                    .to_string(),
            );
            frames.push("[DONE]".to_string());
            let chunks: Vec<axum::body::Bytes> = frames
                .into_iter()
                .map(|f| axum::body::Bytes::from(format!("data: {f}\n\n")))
                .collect();
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }

        let app_ok = Router::new().route("/chat/completions", post(non_double_count_handler));
        let base_ok = start(app_ok).await;
        let client_ok = EngineClient::from_config(&test_config(&base_ok)).unwrap();
        let comp = client_ok.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(comp.content, "done");

        // Tool-call argument repetition loop must abort with RepetitionLoop.
        async fn tool_loop_handler() -> axum::response::Response {
            let unit = "{\"path\":\"src/proxy/sanitize_very_long_repeated_argument_payload_to_exceed_span.rs\"},";
            let mut frames = Vec::new();
            for _ in 0..12 {
                frames.push(
                    json!({"choices": [{"delta": {"tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "read_file", "arguments": unit}
                    }]}}]})
                    .to_string(),
                );
            }
            frames.push(
                json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}).to_string(),
            );
            frames.push("[DONE]".to_string());
            let chunks: Vec<axum::body::Bytes> = frames
                .into_iter()
                .map(|f| axum::body::Bytes::from(format!("data: {f}\n\n")))
                .collect();
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }

        let app_loop = Router::new().route("/chat/completions", post(tool_loop_handler));
        let base_loop = start(app_loop).await;
        let client_loop = EngineClient::from_config(&test_config(&base_loop)).unwrap();
        let err = client_loop
            .chat(&[msg()], &[], true, None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, EngineError::RepetitionLoop { .. }),
            "expected RepetitionLoop, got {err:?}"
        );
    }

    /// Usage without `completion_tokens_details` reports no exact reasoning
    /// count: the turn keeps `None`, never a fabricated zero and never a
    /// char-divided estimate.
    #[tokio::test]
    async fn stream_keeps_reasoning_tokens_none_when_usage_omits_details() {
        async fn reasoning_stream_handler() -> axum::response::Response {
            let reasoning =
                "Step 1: inspect the telemetry rollup and provider usage parser carefully.";
            let chunks = vec![
                axum::body::Bytes::from(format!(
                    "data: {}\n\n",
                    json!({"choices": [{"delta": {"reasoning_content": reasoning}}]})
                )),
                axum::body::Bytes::from(format!(
                    "data: {}\n\n",
                    json!({
                        "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20}
                    })
                )),
                axum::body::Bytes::from("data: [DONE]\n\n"),
            ];
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }

        let app = Router::new().route("/chat/completions", post(reasoning_stream_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let comp = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(comp.content, "ok");
        assert!(comp.reasoning_content.is_some());
        assert_eq!(
            comp.metrics.reasoning_tokens, None,
            "an unreported count stays None, never a fabricated zero"
        );
    }

    #[test]
    fn parse_usage_tokens_prefers_details_and_falls_back_to_top_level() {
        let with_details = json!({
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 28}
        });
        assert_eq!(parse_usage_tokens(&with_details).reasoning_tokens, Some(28));

        let top_level = json!({
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "reasoning_tokens": 15
        });
        assert_eq!(parse_usage_tokens(&top_level).reasoning_tokens, Some(15));

        let omitted = json!({
            "prompt_tokens": 100,
            "completion_tokens": 40
        });
        assert_eq!(parse_usage_tokens(&omitted).reasoning_tokens, None);
    }

    #[tokio::test]
    async fn stream_eof_without_finish_reason_is_truncation_error() {
        // A stream that delivers content then EOFs without ever sending
        // `finish_reason` (and without `data: [DONE]`) is a truncation.
        async fn truncate_handler() -> axum::response::Response {
            let chunks = vec![axum::body::Bytes::from(
                "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
            )];
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }

        let app = Router::new().route("/chat/completions", post(truncate_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let err = client.chat(&[msg()], &[], true, None).await.unwrap_err();
        assert!(
            matches!(err, EngineError::Sse(ref m) if m.contains("finish_reason")),
            "expected truncation error, got {err:?}"
        );
    }

    #[tokio::test]
    async fn stream_terminates_on_clean_eof_without_done_sentinel() {
        // Engines that never send `data: [DONE]` terminate cleanly on HTTP
        // EOF once a chunk delivered `finish_reason`.
        async fn no_done_handler() -> axum::response::Response {
            let chunks = vec![axum::body::Bytes::from(
                "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            )];
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }

        let app = Router::new().route("/chat/completions", post(no_done_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let comp = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(comp.content, "ok");
    }

    #[tokio::test]
    async fn effort_passthrough_is_verbatim_for_any_tier() {
        // The OpenAI-compatible contract forwards the caller's effort tier
        // verbatim — there is no per-engine tier mapping.
        let base = start_echo_server().await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();

        for input in ["medium", "high", "xhigh", "low", "none"] {
            let out = client
                .chat(&[msg()], &[], false, Some(input))
                .await
                .unwrap();
            let sent = sent_body(&out);
            assert_eq!(
                sent.get("reasoning_effort").and_then(Value::as_str),
                Some(input),
                "input={input}"
            );
            assert!(sent.get("chat_template_kwargs").is_none());
        }
    }
    // Tests: tool-call arguments sanitization (the HTTP-400 "must be a JSON
    // object" poison class).

    /// A truncated JSON fragment (the exact shape that 400s upstream).
    #[test]
    fn sanitize_truncated_json_fragment_is_wrapped() {
        let raw = r#"{"command": "ls"#;
        let out = sanitize_tool_call_arguments(raw);
        let v: Value = serde_json::from_str(&out).expect("output must parse as JSON");
        assert!(v.is_object(), "output must be a JSON object, got {out}");
        assert_eq!(v[RAW_ARGUMENTS_KEY].as_str(), Some(raw));
    }

    /// Valid JSON that is NOT an object must be wrapped, never passed through.
    #[test]
    fn sanitize_non_object_json_is_wrapped() {
        for raw in ["null", "[]", "[1,2]", r#""ls""#, "42", "true", "false", "0"] {
            let out = sanitize_tool_call_arguments(raw);
            let v: Value = serde_json::from_str(&out).expect("output must parse as JSON");
            assert!(v.is_object(), "{raw} normalized to non-object {out}");
            assert_eq!(v[RAW_ARGUMENTS_KEY].as_str(), Some(raw));
        }
    }

    /// Empty / blank arguments normalize to the empty JSON object.
    #[test]
    fn sanitize_empty_arguments_become_empty_object() {
        for raw in ["", "   ", "\n\t"] {
            assert_eq!(sanitize_tool_call_arguments(raw), "{}");
        }
    }

    /// A valid JSON object passes through byte-for-byte (KV-cache stability).
    #[test]
    fn sanitize_valid_object_passes_through_verbatim() {
        let raw = r#"{"command":"ls -la"}"#;
        assert_eq!(sanitize_tool_call_arguments(raw), raw);
        let spaced = r#"{ "a" : 1 }"#;
        assert_eq!(sanitize_tool_call_arguments(spaced), spaced);
    }

    /// The outbound wire shape never carries a non-object `arguments`.
    #[test]
    fn tool_call_to_json_arguments_always_parse_as_object() {
        let tc = ToolCall {
            index: 0,
            id: "c1".into(),
            name: "bash".into(),
            arguments: r#"{"command": "ls"#.into(),
        };
        let json = tc.to_json();
        let args = json["function"]["arguments"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(args).unwrap();
        assert!(parsed.is_object());
        assert_eq!(
            parsed[RAW_ARGUMENTS_KEY].as_str(),
            Some(r#"{"command": "ls"#)
        );
    }

    /// Non-stream response parsing accepts non-object `arguments` and the
    /// resulting `ToolCall::to_json` still emits an object (session recovery on
    /// resume from an already-poisoned upstream frame).
    #[test]
    fn outbound_sanitization_recovers_poisoned_history() {
        let poisoned = [
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![ToolCall {
                    index: 0,
                    id: "c1".into(),
                    name: "bash".into(),
                    arguments: "null".into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![ToolCall {
                    index: 0,
                    id: "c2".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path": "Cargo.tom""#.into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        let wire: Vec<Value> = poisoned.iter().map(Message::to_json).collect();
        for m in &wire {
            for tc in m["tool_calls"].as_array().unwrap() {
                let args = tc["function"]["arguments"].as_str().unwrap();
                let parsed: Value = serde_json::from_str(args).unwrap();
                assert!(
                    parsed.is_object(),
                    "wire arguments must be a JSON object, got {args}"
                );
            }
        }
    }

    /// Build an SSE stream whose frames carry a `chatcmpl-*` id, a usage
    /// block, and NO inline timings block, so the Seppia enrichment path is
    /// the only source of engine timing.
    fn seppia_stream_frames(response_id: &str) -> Vec<String> {
        vec![
            json!({"id": response_id, "choices": [{"delta": {"content": "hello"}}]}).to_string(),
            json!({
                "id": response_id,
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 100}
            })
            .to_string(),
            "[DONE]".to_string(),
        ]
    }

    /// The live `/v1/logs` JSON envelope: `{"logs":[{"seq","time","level",
    /// "msg"}, ...]}`.
    fn seppia_logs_envelope(msgs: &[&str]) -> Value {
        let logs: Vec<Value> = msgs
            .iter()
            .enumerate()
            .map(|(i, msg)| json!({"seq": i, "time": "00:00:00.000", "level": "info", "msg": msg}))
            .collect();
        json!({"logs": logs})
    }

    /// SSE response built from owned, pre-serialized frames.
    fn sse_response_frames(frames: &[String]) -> axum::response::Response {
        let borrowed: Vec<&str> = frames.iter().map(String::as_str).collect();
        sse_response(&borrowed)
    }

    /// `/v1/stats` exact attribution populates the exact engine timing
    /// fields: fresh prompt tokens and prefill seconds become the prefill
    /// pair, generated tokens and decode seconds become the decode pair.
    #[tokio::test]
    async fn seppia_stats_exact_match_populates_engine_timings() {
        let stats_hit = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let logs_hit = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let stats = stats_hit.clone();
        let logs = logs_hit.clone();
        let app = Router::new()
            .route(
                "/chat/completions",
                post(
                    || async move { sse_response_frames(&seppia_stream_frames("chatcmpl-exact")) },
                ),
            )
            .route(
                "/stats",
                get(move || {
                    let stats = stats.clone();
                    async move {
                        stats.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        axum::Json(json!({
                            "last_request": {
                                "response_id": "chatcmpl-exact",
                                "prompt_tokens": 1200,
                                "reused_tokens": 1000,
                                "generated_tokens": 100,
                                "prefill_s": 0.5,
                                "decode_s": 2.0
                            }
                        }))
                    }
                }),
            )
            .route(
                "/logs",
                get(move || {
                    let logs = logs.clone();
                    async move {
                        logs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        axum::response::IntoResponse::into_response(
                            axum::http::StatusCode::NOT_IMPLEMENTED,
                        )
                    }
                }),
            );
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        let eng = &out.metrics.engine;
        assert_eq!(eng.source, TimingSource::Seppia);
        assert_eq!(eng.prompt_tokens, Some(200), "1200 - 1000 fresh tokens");
        assert_eq!(eng.prompt_ms, Some(500.0));
        assert_eq!(eng.decode_tokens, Some(100));
        assert_eq!(eng.decode_ms, Some(2000.0));
        assert_eq!(stats_hit.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(logs_hit.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// A `last_request` whose `response_id` does not attribute to this
    /// completion falls back to `/v1/logs`, keyed on the streamed
    /// `chatcmpl-*` id inside each envelope entry's `msg` field.
    #[tokio::test]
    async fn seppia_stats_mismatch_falls_back_to_logs_by_response_id() {
        let app = Router::new()
            .route(
                "/chat/completions",
                post(|| async move {
                    sse_response_frames(&seppia_stream_frames("chatcmpl-fallback"))
                }),
            )
            .route(
                "/stats",
                get(|| async move {
                    axum::Json(json!({
                        "last_request": {
                            "response_id": "chatcmpl-someone-else",
                            "prompt_tokens": 9999,
                            "reused_tokens": 0,
                            "generated_tokens": 9999,
                            "prefill_s": 9.0,
                            "decode_s": 9.0
                        }
                    }))
                }),
            )
            .route(
                "/logs",
                get(|| async move {
                    axum::Json(seppia_logs_envelope(&[
                        "chat id=chatcmpl-old prompt=9 completion=9 finish=length queued_s=0.000 ttft_s=0.1 tok_s=10.0",
                        "request id=chatcmpl-fallback reuse=extend reused=1000 prefilled=200 generated=100 prefill_s=0.25 decode_s=1.5",
                        "unrelated line",
                    ]))
                }),
            );
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        let eng = &out.metrics.engine;
        assert_eq!(eng.source, TimingSource::Seppia);
        assert_eq!(eng.prompt_tokens, Some(200));
        assert_eq!(eng.prompt_ms, Some(250.0));
        assert_eq!(eng.decode_tokens, Some(100));
        assert_eq!(eng.decode_ms, Some(1500.0));
    }

    /// Immediately after `[DONE]`, the engine can still have not committed
    /// the completed request: `/v1/stats` keeps reporting the previous
    /// request and `/v1/logs` its record is missing. The single fast probe
    /// must not retry: the completion proceeds with `TimingSource::Unavailable`
    /// rather than fabricating or double-probing engine timing.
    #[tokio::test]
    async fn seppia_post_done_flush_race_probes_exactly_once() {
        let stats_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = stats_calls.clone();
        let app = Router::new()
            .route(
                "/chat/completions",
                post(|| async move { sse_response_frames(&seppia_stream_frames("chatcmpl-race")) }),
            )
            .route(
                "/stats",
                get(move || {
                    let counter = counter.clone();
                    async move {
                        let call = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if call == 0 {
                            // Pre-commit snapshot: the previous request's slot.
                            axum::Json(json!({
                                "last_request": {
                                    "response_id": "chatcmpl-previous",
                                    "prompt_tokens": 7,
                                    "reused_tokens": 0,
                                    "generated_tokens": 3,
                                    "prefill_s": 0.01,
                                    "decode_s": 0.02
                                }
                            }))
                        } else {
                            // Committed: this completion's exact record.
                            axum::Json(json!({
                                "last_request": {
                                    "response_id": "chatcmpl-race",
                                    "prompt_tokens": 1200,
                                    "reused_tokens": 1000,
                                    "generated_tokens": 100,
                                    "prefill_s": 0.5,
                                    "decode_s": 2.0
                                }
                            }))
                        }
                    }
                }),
            );
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        let eng = &out.metrics.engine;
        assert_eq!(
            eng.source,
            TimingSource::Unavailable,
            "an uncommitted record must leave the engine timing absent, not retried"
        );
        assert_eq!(stats_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// A 100%-KV-cached turn (`reused == prompt`, zero fresh tokens) records
    /// its exact decode timing under `TimingSource::Seppia`; only the prefill
    /// pair stays empty because there is nothing to prefill.
    #[tokio::test]
    async fn seppia_fully_cached_turn_records_decode_timing() {
        let app = Router::new()
            .route(
                "/chat/completions",
                post(
                    || async move { sse_response_frames(&seppia_stream_frames("chatcmpl-cached")) },
                ),
            )
            .route(
                "/stats",
                get(|| async move {
                    axum::Json(json!({
                        "last_request": {
                            "response_id": "chatcmpl-cached",
                            "prompt_tokens": 1200,
                            "reused_tokens": 1200,
                            "generated_tokens": 100,
                            "prefill_s": 0.0,
                            "decode_s": 1.25
                        }
                    }))
                }),
            );
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        let eng = &out.metrics.engine;
        assert_eq!(eng.source, TimingSource::Seppia);
        assert_eq!(eng.prompt_ms, None, "fresh == 0 leaves no prefill pair");
        assert_eq!(eng.decode_tokens, Some(100));
        assert_eq!(eng.decode_ms, Some(1250.0));
    }

    /// The live `/v1/logs` body is a JSON envelope; entry `msg` fields carry
    /// the exact key=value record. Unit-check the envelope parse and the
    /// fully-cached log record directly.
    #[test]
    fn seppia_log_envelope_parses_msg_records() {
        let envelope = json!({
            "logs": [
                {"seq": 33961, "time": "20:00:37.287", "level": "info",
                 "msg": "chat id=chatcmpl-a prompt=95820 completion=476 finish=tool_calls queued_s=0.000 ttft_s=0.225 tok_s=242.6"},
                {"seq": 33962, "time": "20:00:37.287", "level": "info",
                 "msg": "request id=chatcmpl-a reuse=parked reused=94931 prefilled=889 generated=476 prefill_s=0.225 decode_s=1.958"}
            ]
        });
        let body = serde_json::to_string(&envelope).unwrap();
        let parsed: Value = serde_json::from_str(&body).unwrap();
        let messages: Vec<String> = parsed
            .get("logs")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .filter_map(|e| e.get("msg").and_then(Value::as_str))
            .map(str::to_string)
            .collect();
        assert_eq!(messages.len(), 2);
        let t = seppia_timing_from_log_msg(&messages[1]).expect("request record parses");
        // `prefilled` + `reused` is the record's total prompt, matching the
        // sibling `chat` line's `prompt=95820`.
        assert_eq!(t.prompt_tokens, 889 + 94931);
        assert_eq!(t.reused_tokens, 94931);
        assert_eq!(t.generated_tokens, 476);
        assert!((t.prefill_s - 0.225).abs() < 1e-9);
        assert!((t.decode_s - 1.958).abs() < 1e-9);

        // A fully-cached log record: zero fresh tokens still yields exact
        // decode timing.
        let cached = seppia_timing_from_log_msg(
            "request id=chatcmpl-b reuse=extend reused=5000 prefilled=0 generated=120 prefill_s=0.0 decode_s=0.9",
        )
        .expect("cached record parses");
        assert_eq!(cached.prompt_tokens, 5000);
        assert_eq!(cached.reused_tokens, 5000);
        assert_eq!(cached.generated_tokens, 120);
        assert!((cached.decode_s - 0.9).abs() < 1e-9);
    }

    /// A 404 from `/stats` is memoized per `base_url`: the probe runs once
    /// and every later completion from the same engine skips it entirely.
    #[tokio::test]
    async fn seppia_stats_404_is_memoized_per_base_url() {
        let stats_hit = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = stats_hit.clone();
        let base = {
            let app =
                Router::new()
                    .route(
                        "/chat/completions",
                        post(|| async move {
                            sse_response_frames(&seppia_stream_frames("chatcmpl-404"))
                        }),
                    )
                    .route(
                        "/stats",
                        get(move || {
                            let counter = counter.clone();
                            async move {
                                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                axum::response::IntoResponse::into_response(
                                    axum::http::StatusCode::NOT_FOUND,
                                )
                            }
                        }),
                    );
            start(app).await
        };
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        for _ in 0..3 {
            let out = client.chat(&[msg()], &[], true, None).await.unwrap();
            assert!(out.metrics.engine.prompt_ms.is_none());
        }
        assert_eq!(
            stats_hit.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the 404 must be memoized: exactly one /stats probe for three completions"
        );
    }

    /// A completion whose inline `timings` block is complete never pays for
    /// a Seppia probe: `/stats` is never contacted at all.
    #[tokio::test]
    async fn inline_timings_skip_the_seppia_probe() {
        let stats_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = stats_calls.clone();
        let app = Router::new()
            .route(
                "/chat/completions",
                post(|| async {
                    sse_response(&[
                            r#"{"id":"chatcmpl-inline","choices":[{"delta":{"content":"hi"}}]}"#,
                            r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5},"timings":{"prompt_n":10,"prompt_ms":50.0,"predicted_n":5,"predicted_ms":100.0}}"#,
                            "[DONE]",
                    ])
                }),
            )
            .route(
                "/stats",
                get(move || {
                    let counter = counter.clone();
                    async move {
                        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        axum::response::IntoResponse::into_response(
                            axum::http::StatusCode::NOT_FOUND,
                        )
                    }
                }),
            );
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.metrics.engine.prompt_ms, Some(50.0));
        assert_eq!(out.metrics.engine.prompt_tokens, Some(10));
        assert_eq!(
            stats_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "inline timings must skip the /stats probe entirely"
        );
    }

    /// An engine that reports no exact `reasoning_tokens` keeps
    /// `metrics.reasoning_tokens` as `None`: the unreported count is never
    /// coerced into a fabricated zero.
    #[tokio::test]
    async fn missing_reasoning_tokens_stay_none_not_zero() {
        async fn usage_handler() -> axum::response::Response {
            sse_response(&[
                r#"{"id":"chatcmpl-noreason","choices":[{"delta":{"content":"ok"}}]}"#,
                r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
                "[DONE]",
            ])
        }
        let app = Router::new().route("/chat/completions", post(usage_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(
            out.metrics.reasoning_tokens, None,
            "an unreported reasoning count must stay None, never Some(0)"
        );
    }

    /// An explicit `completion_tokens_details.reasoning_tokens: 42` is
    /// recorded verbatim as `Some(42)`.
    #[tokio::test]
    async fn explicit_reasoning_tokens_record_verbatim() {
        async fn usage_handler() -> axum::response::Response {
            sse_response(&[
                r#"{"id":"chatcmpl-42","choices":[{"delta":{"content":"ok"}}]}"#,
                r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":50,"completion_tokens_details":{"reasoning_tokens":42}}}"#,
                "[DONE]",
            ])
        }
        let app = Router::new().route("/chat/completions", post(usage_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.metrics.reasoning_tokens, Some(42));
    }

    /// The client carries the configured per-turn reasoning budget: the
    /// shared test config's default is the production 32,768 ceiling.
    #[test]
    fn engine_client_carries_configured_reasoning_budget() {
        let client = EngineClient::from_config(&test_config("http://127.0.0.1:1")).unwrap();
        assert_eq!(client.max_turn_reasoning_tokens, 32768);
    }

    /// The reasoning-budget gate applies to the non-streaming path exactly
    /// like the streaming one: an engine-reported reasoning count over the
    /// per-turn limit fails the completion instead of being delivered.
    #[tokio::test]
    async fn non_stream_reasoning_budget_exceeds_limit_is_rejected() {
        async fn over_budget_handler() -> Json<Value> {
            Json(json!({
                "choices": [{
                    "message": {"role": "assistant", "content": "done", "reasoning_content": "thinking"},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 500,
                    "completion_tokens_details": {"reasoning_tokens": 64}
                }
            }))
        }
        let app = Router::new().route("/chat/completions", post(over_budget_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let err = client
            .chat_with_options(
                &[msg()],
                &[],
                false,
                None,
                ChatOptions {
                    max_turn_reasoning_tokens: Some(63),
                    ..Default::default()
                },
            )
            .await
            .expect_err("non-streaming must enforce the reasoning budget");
        assert!(
            matches!(
                err,
                EngineError::ReasoningBudgetExceeded {
                    tokens: 64,
                    limit: 63
                }
            ),
            "{err:?}"
        );
        // The same response passes when the budget is not exceeded.
        let ok = client
            .chat_with_options(
                &[msg()],
                &[],
                false,
                None,
                ChatOptions {
                    max_turn_reasoning_tokens: Some(64),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(ok.metrics.reasoning_tokens, Some(64));
    }

    /// A non-streaming response never carries a first-token time: the whole
    /// body arrives at once, so no first token was ever measured.
    #[tokio::test]
    async fn non_stream_ttft_stays_absent() {
        let app = Router::new().route("/chat/completions", post(non_stream_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], false, None).await.unwrap();
        assert_eq!(out.content, "pong");
        assert!(
            out.metrics.ttft_ms.is_none(),
            "non-streaming ttft must never be wall-clock filled: {:?}",
            out.metrics.ttft_ms
        );
    }

    /// `tokens_per_sec` is derived strictly from exact engine decode tokens:
    /// an engine that publishes only `completion_tokens` (which includes
    /// reasoning tokens) and no decode window yields no rate — never a
    /// fabricated one from completion tokens.
    #[tokio::test]
    async fn tokens_per_sec_never_falls_back_to_completion_tokens() {
        let app = Router::new().route("/chat/completions", post(metrics_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.metrics.completion_tokens, Some(5));
        assert!(
            out.metrics.tokens_per_sec.is_none(),
            "completion_tokens must never become a decode-rate numerator"
        );
    }

    /// A stalled SSE stream (no chunk within the per-chunk idle ceiling)
    /// fails the turn with the typed stall error instead of hanging forever;
    /// a stream whose chunks all arrive inside the window runs to completion.
    #[tokio::test]
    async fn stalled_stream_fails_on_idle_timeout_while_slow_stream_completes() {
        async fn stall_handler() -> axum::response::Response {
            // One frame, then the stream stays open without a finish signal
            // or EOF: the idle ceiling must fire before the turn gives up.
            let first = stream::iter(vec![Ok::<_, std::io::Error>(
                axum::body::Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n",
                ),
            )]);
            let body = first.chain(futures_util::stream::pending());
            Body::from_stream(body).into_response()
        }
        async fn slow_handler() -> axum::response::Response {
            let body = stream::iter(vec!["one ", "two ", "three"])
                .then(|word| async move {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    Ok::<_, std::io::Error>(axum::body::Bytes::from(format!(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{word}\"}}}}]}}\n\n"
                    )))
                })
                .chain(stream::iter(vec![Ok::<_, std::io::Error>(
                    axum::body::Bytes::from_static(
                        b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                    ),
                )]));
            Body::from_stream(body).into_response()
        }

        // Stalled stream: the idle ceiling fires in real time.
        let stalled = Router::new().route("/chat/completions", post(stall_handler));
        let base = start(stalled).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let t0 = std::time::Instant::now();
        let err = client
            .chat_with_options(
                &[msg()],
                &[],
                true,
                None,
                ChatOptions {
                    stream_chunk_idle_timeout: Some(std::time::Duration::from_millis(100)),
                    ..Default::default()
                },
            )
            .await
            .expect_err("a silent stream must trip the idle ceiling");
        assert!(
            matches!(err, EngineError::StreamStalled { timeout } if timeout == std::time::Duration::from_millis(100)),
            "{err:?}"
        );
        // The failure arrives at the ceiling, not minutes later.
        assert!(t0.elapsed() < std::time::Duration::from_secs(5));

        // Slow-but-alive stream: every gap stays inside the ceiling.
        let slow = Router::new().route("/chat/completions", post(slow_handler));
        let base = start(slow).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client
            .chat_with_options(
                &[msg()],
                &[],
                true,
                None,
                ChatOptions {
                    stream_chunk_idle_timeout: Some(std::time::Duration::from_secs(5)),
                    ..Default::default()
                },
            )
            .await
            .expect("a slow stream inside the ceiling completes");
        assert_eq!(out.content, "one two three");
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    }

    /// A malformed non-JSON `data:` frame is skipped with a warning: the
    /// collected content and the rest of the stream survive intact.
    #[tokio::test]
    async fn malformed_sse_frame_is_skipped_not_fatal() {
        async fn junk_frame_handler() -> axum::response::Response {
            let chunks = vec![
                axum::body::Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                ),
                axum::body::Bytes::from_static(b"data: <heartbeat garbage>\n\n"),
                axum::body::Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n",
                ),
                axum::body::Bytes::from_static(b"data: [DONE]\n\n"),
            ];
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }
        let app = Router::new().route("/chat/completions", post(junk_frame_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.content, "Hello world");
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    }

    /// A multi-line SSE `data:` block (one JSON object spread across several
    /// `data:` lines, per the SSE spec) concatenates and decodes cleanly.
    #[tokio::test]
    async fn multiline_sse_data_block_concatenates() {
        async fn multiline_handler() -> axum::response::Response {
            let chunks = vec![
                axum::body::Bytes::from_static(b"data: {\"choices\":[{\"delta\":\n"),
                axum::body::Bytes::from_static(b"data: {\"content\":\"Hi\"}}]}\n\n"),
                axum::body::Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                ),
                axum::body::Bytes::from_static(b"data: [DONE]\n\n"),
            ];
            Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>)).into_response()
        }
        let app = Router::new().route("/chat/completions", post(multiline_handler));
        let base = start(app).await;
        let client = EngineClient::from_config(&test_config(&base)).unwrap();
        let out = client.chat(&[msg()], &[], true, None).await.unwrap();
        assert_eq!(out.content, "Hi");
        assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    }
}
