//! Configuration loading and management.
//!
//! Precedence (highest first): environment variables (`CASTOR_*`),
//! `<state_dir>/config.json` (user), `<state_dir>/auto_config.json`
//! (Castor-realized), then built-in defaults. Both files use flat
//! top-level keys; unknown keys in either are rejected fail-fast.
//!
//! The state dir is `$CASTOR_STATE_DIR` or `~/.castor`. There are no
//! aliases, no profiles, and no migration: one key per setting.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

/// The default OpenAI-compatible engine endpoint.
const DEFAULT_BASE_URL: &str = "http://127.0.0.1:18020/v1";
/// The default out-of-the-box concurrency (`N=1`).
const DEFAULT_MAX_CONCURRENT_TASKS: u32 = 1;

/// Where a field's effective value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Env,
    File,
    Auto,
    Default,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Env => "env",
            Source::File => "file",
            Source::Auto => "auto",
            Source::Default => "default",
        }
    }
}

/// How the AST gate scores a proposed `edit_file` span, and how hard the
/// `write_file` syntax gate is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AstGateMode {
    /// Reject edits that widen the matched span (default). `write_file`
    /// writes cleanly and appends a warning when tree-sitter reports syntax
    /// issues, so polyglot / mixed-language files are never false-rejected.
    #[default]
    SpanWorsening,
    /// Never score spans; every edit passes the gate, and `write_file`
    /// refuses content the grammar flags as malformed.
    Off,
    /// Hard-reject `write_file` content with ERROR/UNDEFINED/MISSING nodes
    /// (span scoring still applies to `edit_file`).
    Strict,
}

impl AstGateMode {
    /// The canonical on-disk / display spelling of this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            AstGateMode::SpanWorsening => "span_worsening",
            AstGateMode::Off => "off",
            AstGateMode::Strict => "strict",
        }
    }
}

/// The sandbox security posture: how tightly child environments and
/// filesystem policy are constrained. Serialized lowercase (`strict`,
/// `standard`, `permissive`) in `config.json` and the JSON config surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SandboxLevel {
    Strict,
    #[default]
    Standard,
    Permissive,
}

impl SandboxLevel {
    /// The canonical on-disk / display spelling of this level.
    pub fn as_str(self) -> &'static str {
        match self {
            SandboxLevel::Strict => "strict",
            SandboxLevel::Standard => "standard",
            SandboxLevel::Permissive => "permissive",
        }
    }
}

impl std::fmt::Display for SandboxLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SandboxLevel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "strict" => Ok(SandboxLevel::Strict),
            "standard" => Ok(SandboxLevel::Standard),
            "permissive" => Ok(SandboxLevel::Permissive),
            other => Err(format!(
                "expected 'strict', 'standard', or 'permissive' (got {other:?})"
            )),
        }
    }
}

/// Resolved sandbox knobs derived from the loaded [`Config`]: the level and
/// its explicit overrides collapsed into the effective booleans the
/// filesystem policy, child-env scrubber, and codemode worker all read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SandboxConfig {
    pub level: SandboxLevel,
    pub allow_network: Option<bool>,
    pub allow_ssh: Option<bool>,
    pub extra_read_paths: Vec<String>,
    pub extra_write_paths: Vec<String>,
    pub env_passthrough: Vec<String>,
    pub fail_closed: Option<bool>,
}

impl SandboxConfig {
    /// Derive from the live config (the seven sandbox fields, verbatim).
    pub fn from_config(c: &Config) -> Self {
        Self {
            level: c.sandbox_level,
            allow_network: c.sandbox_allow_network,
            allow_ssh: c.sandbox_allow_ssh,
            extra_read_paths: c.sandbox_extra_read_paths.clone(),
            extra_write_paths: c.sandbox_extra_write_paths.clone(),
            env_passthrough: c.sandbox_env_passthrough.clone(),
            fail_closed: c.sandbox_fail_closed,
        }
    }

    /// Whether network egress is allowed: the explicit override, else the
    /// level default (off only under `strict`).
    pub fn effective_allow_network(&self) -> bool {
        self.allow_network
            .unwrap_or(self.level != SandboxLevel::Strict)
    }

    /// Whether SSH credentials may be read: the explicit override, else the
    /// level default (on only under `permissive`).
    pub fn effective_allow_ssh(&self) -> bool {
        self.allow_ssh
            .unwrap_or(self.level == SandboxLevel::Permissive)
    }

    /// Whether the sandbox fails closed: the explicit override, else the
    /// level default (closed only under `strict`).
    pub fn effective_fail_closed(&self) -> bool {
        self.fail_closed
            .unwrap_or(self.level == SandboxLevel::Strict)
    }
}

/// Ports used by the castor services.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ports {
    pub engine: u16,
    pub status: u16,
}

impl Default for Ports {
    fn default() -> Self {
        Self {
            engine: 18020,
            status: 18021,
        }
    }
}

/// Effective castor configuration.
#[derive(Debug, Clone, Serialize)]
pub struct Config {
    pub model: Option<String>,
    pub base_url: Option<String>,
    /// Secret: never print the value.
    pub api_key: Option<String>,
    pub launch_command: Option<String>,
    pub stop_command: Option<String>,
    /// Per-OS overrides for [`Self::launch_command`] / [`Self::stop_command`].
    /// A shared state dir (e.g. a WSL distro's `~/.castor` symlinked to the
    /// Windows master) makes one command string unable to serve both sides:
    /// the override for the running OS wins. See [`Self::effective_launch_command`].
    #[serde(default)]
    pub launch_command_windows: Option<String>,
    #[serde(default)]
    pub launch_command_linux: Option<String>,
    #[serde(default)]
    pub launch_command_macos: Option<String>,
    #[serde(default)]
    pub stop_command_windows: Option<String>,
    #[serde(default)]
    pub stop_command_linux: Option<String>,
    #[serde(default)]
    pub stop_command_macos: Option<String>,
    pub max_context: Option<u32>,
    pub ports: Ports,
    /// Session-wide `reasoning_effort` tier sent on every engine call
    /// (`low` | `medium` | `high` | `xhigh`; `none` sends no override).
    /// Default `"high"` — the official agentic tier for thinking models.
    /// Env: `CASTOR_REASONING_EFFORT`.
    pub reasoning_effort: String,
    pub max_concurrent_tasks: u32,
    pub tool_prefix: String,
    pub searxng_url: Option<String>,
    /// Secret: never print the value.
    pub brave_api_key: Option<String>,
    pub boot_timeout_secs: u64,
    /// Master switch for the DGI gatekeeper. When `false`, dispatches are
    /// admitted without probing (no `dgi` telemetry event is emitted).
    /// Default `true`. Env: `CASTOR_DGI_ENABLED`.
    pub dgi_enabled: bool,
    /// DGI gatekeeper log-odds reject margin: the binary gate rejects when
    /// `logP(OVERLOADED) - logP(ADMIT)` exceeds this.
    /// Default `2.5` — calibrated against the live 500K-context probe
    /// (`evals/dgi/calibration_results.json`): cohesive single-concern
    /// dispatches clear the threshold as ADMIT while genuinely monolithic
    /// multi-subsystem dumps land above it.
    /// Env: `CASTOR_DGI_REJECT_MARGIN`.
    pub dgi_reject_margin: f64,
    /// DGI warm-session bypass: skip the probe for continuations that already
    /// have a prior assistant turn in `messages.json`. Default `true`.
    /// Env: `CASTOR_DGI_BYPASS_WARM_SESSION`.
    pub dgi_bypass_warm_session: bool,
    /// `reasoning_effort` sent on the DGI probe. Default `"none"` — the probe
    /// is a single-forward-pass 1-token logit classifier with `max_tokens: 1`,
    /// so zero-thinking classification is both the calibrated and the only
    /// affordable setting. Env: `CASTOR_DGI_REASONING_EFFORT`.
    pub dgi_reasoning_effort: String,
    /// Wall-clock ceiling (seconds) for the DGI probe HTTP request.
    /// Default `30`. Env: `CASTOR_DGI_TIMEOUT_SECS`.
    pub dgi_timeout_secs: u64,
    /// When `true`, an unparseable probe verdict degrades to a bare-word
    /// `ADMIT`/`OVERLOADED` scan of the content (logged as
    /// `source: "prose_fallback"`) instead of failing the dispatch.
    /// Default `false` (fail closed). Env: `CASTOR_DGI_FAIL_OPEN`.
    pub dgi_fail_open: bool,
    /// Reasoning open tag the runner strips from assistant content and
    /// sanitizes in tool results. Defaulting to `concat!("<th","ink>")` keeps
    /// the literal byte sequence out of the tokenizer's special-token window
    /// so our own reasoning never emits the reserved reasoning delimiters.
    pub reasoning_open_tag: String,
    /// Reasoning close tag (the paired `</...>` form of [`Self::reasoning_open_tag`]).
    pub reasoning_close_tag: String,
    /// Per-turn watchdog: wall-clock ceiling (seconds) for a single engine
    /// chat call. When exceeded, the runner retries once at `"low"`
    /// reasoning effort. Default 600s (10 min). `0` disables the timeout.
    /// Env: `CASTOR_TURN_TIMEOUT_SECS`.
    pub turn_timeout_secs: u64,
    /// Per-turn watchdog: maximum reasoning tokens before a "stall" is
    /// declared (used with `finish_reason == "length"` and empty
    /// `tool_calls`). Default 32768 — matching the native `high` reasoning
    /// ceiling while still bounding runaway loops. `0` disables the
    /// token-budget trigger. Env: `CASTOR_MAX_TURN_REASONING_TOKENS`.
    pub max_turn_reasoning_tokens: u32,
    /// Maximum bytes of a single tool output before it is spilled to disk
    /// (keeping only a head/tail preview in the conversation). Default 16384.
    /// Env: `CASTOR_TOOL_SPILL_BYTES`.
    pub tool_spill_bytes: usize,
    /// When `true`, a compact `[Workspace Skeleton]` block listing the
    /// top-level workspace entries (sorted, capped) is prepended to the
    /// system prompt so every session in the same workspace shares a warm
    /// Turn-1 prefix (KV prefix caching). Default `true`.
    /// Env: `CASTOR_WORKSPACE_SKELETON` (`0` / `false` to disable).
    pub workspace_skeleton_prefix: bool,
    /// DGI admit-decision cache capacity (entry count): a bounded in-process
    /// LRU of ADMIT verdicts keyed by the prompt's classification inputs, so
    /// a repeated identical single-concern prompt returns without a forward
    /// pass. `0` disables the cache. Env: `CASTOR_DGI_ADMIT_CACHE_SIZE`.
    pub dgi_admit_cache_size: usize,
    /// Wall-clock ceiling (milliseconds) for one foreground `bash` tool call.
    /// Env: `CASTOR_BASH_TIMEOUT_MS`.
    pub bash_timeout_ms: u64,
    /// When `true`, a foreground `bash` call that hits
    /// [`Self::bash_timeout_ms`] is promoted to a background task instead of
    /// failing. Env: `CASTOR_BASH_BG_PROMOTE_ON_TIMEOUT`.
    pub bash_bg_promote_on_timeout: bool,
    /// How many completion nudges a background `bash` task may still need
    /// before the runner force-terminates it. Env:
    /// `CASTOR_BASH_BG_FINISH_NUDGES`.
    pub bash_bg_finish_nudges: u8,
    /// Span-worsening gate for `edit_file` proposals. Env:
    /// `CASTOR_AST_GATE_MODE`.
    pub ast_gate_mode: AstGateMode,
    /// Master switch for the code-property-graph retrieval cache. Env:
    /// `CASTOR_CPG_CACHE_ENABLED`.
    pub cpg_cache_enabled: bool,
    /// Tokens below the compaction watermark that trigger the background
    /// pre-computed compaction summary. Env:
    /// `CASTOR_COMPACTION_PRECOMPUTE_LEAD_TOKENS`.
    pub compaction_precompute_lead_tokens: u32,
    /// Share (0.0–1.0) of the compaction watermark the retained verbatim
    /// tail may occupy when a pre-computed summary is installed. Env:
    /// `CASTOR_COMPACTION_TAIL_SHARE`.
    pub compaction_tail_share: f32,
    /// Wall-clock ceiling (seconds) for one web-search provider call. Env:
    /// `CASTOR_WEB_SEARCH_TIMEOUT_SECS`.
    pub web_search_timeout_secs: u64,
    /// Sessions older than this many days are archived out of the live
    /// session dir. Env: `CASTOR_SESSION_ARCHIVE_AFTER_DAYS`.
    pub session_archive_after_days: u32,
    /// zstd compression level applied to archived session files. Env:
    /// `CASTOR_SESSION_COMPRESSION_LEVEL`.
    pub session_compression_level: i32,
    /// The sandbox security posture every tool execution runs under. Env:
    /// `CASTOR_SANDBOX_LEVEL`. Default `standard`.
    pub sandbox_level: SandboxLevel,
    /// Explicit network override for sandboxed children. `None` follows the
    /// level default. Env: `CASTOR_SANDBOX_ALLOW_NETWORK`.
    pub sandbox_allow_network: Option<bool>,
    /// Explicit SSH-credential override for sandboxed children. `None`
    /// follows the level default. Env: `CASTOR_SANDBOX_ALLOW_SSH`.
    pub sandbox_allow_ssh: Option<bool>,
    /// Extra read-only roots the sandbox admits beyond the workspace. Env:
    /// `CASTOR_SANDBOX_EXTRA_READ_PATHS` (comma-separated).
    pub sandbox_extra_read_paths: Vec<String>,
    /// Extra writable roots the sandbox admits beyond the workspace. Env:
    /// `CASTOR_SANDBOX_EXTRA_WRITE_PATHS` (comma-separated).
    pub sandbox_extra_write_paths: Vec<String>,
    /// Variable names the strict child environment passes through by exact
    /// name. Env: `CASTOR_SANDBOX_ENV_PASSTHROUGH` (comma-separated).
    pub sandbox_env_passthrough: Vec<String>,
    /// Fail-closed override: `Some(true)` denies every path the policy does
    /// not explicitly admit. `None` follows the level default. Env:
    /// `CASTOR_SANDBOX_FAIL_CLOSED`.
    pub sandbox_fail_closed: Option<bool>,
    /// Extra top-level keys merged into every chat-completion request body
    /// (never clobbering core `model` / `messages` / `stream`). Lets exotic
    /// OpenAI-compatible server knobs work declaratively from `config.json`
    /// without touching Rust code. Default `None`.
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub state_dir: PathBuf,
}

impl Config {
    /// Copy with the state dir replaced (test seam: pin the config to an
    /// isolated temp dir instead of the live user home).
    #[cfg(test)]
    pub fn with_state_dir(mut self, dir: std::path::PathBuf) -> Self {
        self.state_dir = dir;
        self
    }

    /// The launch command for THIS host: the per-OS override
    /// (`launch_command_<os>`) when set, else the generic `launch_command`.
    /// `launch_command` may itself come from `CASTOR_LAUNCH_COMMAND` (env
    /// beats file at load time), so the env override keeps highest priority
    /// by flowing through the generic field.
    pub fn effective_launch_command(&self) -> Option<&str> {
        Self::os_command(
            self.launch_command_windows.as_deref(),
            self.launch_command_linux.as_deref(),
            self.launch_command_macos.as_deref(),
            self.launch_command.as_deref(),
        )
    }

    /// The stop command for THIS host: same precedence as
    /// [`Self::effective_launch_command`].
    pub fn effective_stop_command(&self) -> Option<&str> {
        Self::os_command(
            self.stop_command_windows.as_deref(),
            self.stop_command_linux.as_deref(),
            self.stop_command_macos.as_deref(),
            self.stop_command.as_deref(),
        )
    }

    fn os_command<'a>(
        windows: Option<&'a str>,
        linux: Option<&'a str>,
        macos: Option<&'a str>,
        generic: Option<&'a str>,
    ) -> Option<&'a str> {
        let per_os: Option<&'a str> = if cfg!(target_os = "windows") {
            windows
        } else if cfg!(target_os = "macos") {
            macos
        } else if cfg!(target_os = "linux") {
            linux
        } else {
            None
        };
        per_os.or(generic)
    }
}

/// Effective config plus per-field provenance.
#[derive(Debug, Clone)]
pub struct LoadedConfig {
    pub config: Config,
    pub sources: Sources,
}

/// Per-field provenance for the effective config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sources {
    pub model: Source,
    pub base_url: Source,
    pub api_key: Source,
    pub launch_command: Source,
    pub stop_command: Source,
    pub max_context: Source,
    pub port_engine: Source,
    pub port_status: Source,
    pub max_concurrent_tasks: Source,
    pub tool_prefix: Source,
    pub searxng_url: Source,
    pub brave_api_key: Source,
    pub boot_timeout_secs: Source,
    pub dgi_enabled: Source,
    pub dgi_reject_margin: Source,
    pub dgi_bypass_warm_session: Source,
    pub dgi_reasoning_effort: Source,
    pub reasoning_effort: Source,
    pub dgi_timeout_secs: Source,
    pub dgi_fail_open: Source,
    pub reasoning_open_tag: Source,
    pub reasoning_close_tag: Source,
    pub turn_timeout_secs: Source,
    pub max_turn_reasoning_tokens: Source,
    pub tool_spill_bytes: Source,
    pub workspace_skeleton_prefix: Source,
    pub dgi_admit_cache_size: Source,
    pub bash_timeout_ms: Source,
    pub bash_bg_promote_on_timeout: Source,
    pub bash_bg_finish_nudges: Source,
    pub ast_gate_mode: Source,
    pub cpg_cache_enabled: Source,
    pub compaction_precompute_lead_tokens: Source,
    pub compaction_tail_share: Source,
    pub web_search_timeout_secs: Source,
    pub session_archive_after_days: Source,
    pub session_compression_level: Source,
    pub sandbox_level: Source,
    pub sandbox_allow_network: Source,
    pub sandbox_allow_ssh: Source,
    pub sandbox_extra_read_paths: Source,
    pub sandbox_extra_write_paths: Source,
    pub sandbox_env_passthrough: Source,
    pub sandbox_fail_closed: Source,
    pub extra_body: Source,
    pub state_dir: Source,
}

impl Sources {
    /// The provenance of one `config.json` key by name.
    pub fn of(&self, key: &str) -> Source {
        match key {
            "model" => self.model,
            "base_url" => self.base_url,
            "api_key" => self.api_key,
            "launch_command" => self.launch_command,
            "stop_command" => self.stop_command,
            "max_context" => self.max_context,
            "max_concurrent_tasks" => self.max_concurrent_tasks,
            "tool_prefix" => self.tool_prefix,
            "searxng_url" => self.searxng_url,
            "brave_api_key" => self.brave_api_key,
            "boot_timeout_secs" => self.boot_timeout_secs,
            "dgi_enabled" => self.dgi_enabled,
            "dgi_reject_margin" => self.dgi_reject_margin,
            "dgi_bypass_warm_session" => self.dgi_bypass_warm_session,
            "dgi_reasoning_effort" => self.dgi_reasoning_effort,
            "reasoning_effort" => self.reasoning_effort,
            "dgi_timeout_secs" => self.dgi_timeout_secs,
            "dgi_fail_open" => self.dgi_fail_open,
            "dgi_admit_cache_size" => self.dgi_admit_cache_size,
            "reasoning_open_tag" => self.reasoning_open_tag,
            "reasoning_close_tag" => self.reasoning_close_tag,
            "turn_timeout_secs" => self.turn_timeout_secs,
            "max_turn_reasoning_tokens" => self.max_turn_reasoning_tokens,
            "tool_spill_bytes" => self.tool_spill_bytes,
            "workspace_skeleton_prefix" => self.workspace_skeleton_prefix,
            "bash_timeout_ms" => self.bash_timeout_ms,
            "bash_bg_promote_on_timeout" => self.bash_bg_promote_on_timeout,
            "bash_bg_finish_nudges" => self.bash_bg_finish_nudges,
            "ast_gate_mode" => self.ast_gate_mode,
            "cpg_cache_enabled" => self.cpg_cache_enabled,
            "compaction_precompute_lead_tokens" => self.compaction_precompute_lead_tokens,
            "compaction_tail_share" => self.compaction_tail_share,
            "web_search_timeout_secs" => self.web_search_timeout_secs,
            "session_archive_after_days" => self.session_archive_after_days,
            "session_compression_level" => self.session_compression_level,
            "sandbox_level" => self.sandbox_level,
            "sandbox_allow_network" => self.sandbox_allow_network,
            "sandbox_allow_ssh" => self.sandbox_allow_ssh,
            "sandbox_extra_read_paths" => self.sandbox_extra_read_paths,
            "sandbox_extra_write_paths" => self.sandbox_extra_write_paths,
            "sandbox_env_passthrough" => self.sandbox_env_passthrough,
            "sandbox_fail_closed" => self.sandbox_fail_closed,
            "extra_body" => self.extra_body,
            "state_dir" => self.state_dir,
            _ => Source::Default,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid JSON in config file {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid value for {key} (got {value:?}): {reason}")]
    InvalidValue {
        key: String,
        value: String,
        reason: String,
    },
}

/// On-disk config file. Every field optional so partial files merge over
/// defaults; unknown keys are rejected (no aliases, no migration). The same
/// schema backs both `<state_dir>/config.json` (user) and
/// `<state_dir>/auto_config.json` (Castor-realized).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    model: Option<String>,
    base_url: Option<String>,
    api_key: Option<String>,
    launch_command: Option<String>,
    stop_command: Option<String>,
    launch_command_windows: Option<String>,
    launch_command_linux: Option<String>,
    launch_command_macos: Option<String>,
    stop_command_windows: Option<String>,
    stop_command_linux: Option<String>,
    stop_command_macos: Option<String>,
    max_context: Option<u32>,
    ports: Option<PartialPorts>,
    max_concurrent_tasks: Option<u32>,
    tool_prefix: Option<String>,
    searxng_url: Option<String>,
    brave_api_key: Option<String>,
    boot_timeout_secs: Option<u64>,
    dgi_enabled: Option<bool>,
    dgi_reject_margin: Option<f64>,
    dgi_bypass_warm_session: Option<bool>,
    dgi_reasoning_effort: Option<String>,
    reasoning_effort: Option<String>,
    dgi_timeout_secs: Option<u64>,
    dgi_fail_open: Option<bool>,
    reasoning_open_tag: Option<String>,
    reasoning_close_tag: Option<String>,
    extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    turn_timeout_secs: Option<u64>,
    max_turn_reasoning_tokens: Option<u32>,
    tool_spill_bytes: Option<usize>,
    workspace_skeleton_prefix: Option<bool>,
    dgi_admit_cache_size: Option<usize>,
    bash_timeout_ms: Option<u64>,
    bash_bg_promote_on_timeout: Option<bool>,
    bash_bg_finish_nudges: Option<u8>,
    ast_gate_mode: Option<AstGateMode>,
    cpg_cache_enabled: Option<bool>,
    compaction_precompute_lead_tokens: Option<u32>,
    compaction_tail_share: Option<f32>,
    web_search_timeout_secs: Option<u64>,
    session_archive_after_days: Option<u32>,
    session_compression_level: Option<i32>,
    sandbox_level: Option<SandboxLevel>,
    sandbox_allow_network: Option<bool>,
    sandbox_allow_ssh: Option<bool>,
    sandbox_extra_read_paths: Option<Vec<String>>,
    sandbox_extra_write_paths: Option<Vec<String>>,
    sandbox_env_passthrough: Option<Vec<String>>,
    sandbox_fail_closed: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialPorts {
    pub engine: Option<u16>,
    pub status: Option<u16>,
}

/// Invalidations are exact: any change to a `CASTOR_*` variable, the home
/// directory, or the config files' content reloads from scratch.
#[derive(PartialEq)]
struct ConfigFingerprint {
    env: (
        std::collections::BTreeMap<String, OsString>,
        Option<PathBuf>,
    ),
    /// The exact bytes of `<state_dir>/config.json`; `None` when the file
    /// does not exist (its later creation must invalidate the cache).
    file: Option<Vec<u8>>,
    /// Same guarantee for `<state_dir>/auto_config.json`.
    auto: Option<Vec<u8>>,
}

impl ConfigFingerprint {
    fn capture() -> Self {
        let env = env_fingerprint();
        // Mirror `load_with`'s state-dir resolution exactly: the env override
        // wins, else the home-derived default.
        let state_dir = match env.0.get("CASTOR_STATE_DIR") {
            Some(v) if !v.is_empty() => crate::platform::to_host_path(PathBuf::from(v.clone())),
            _ => default_state_dir(),
        };
        let file = fs_content_stamp(&state_dir.join("config.json"));
        let auto = fs_content_stamp(&state_dir.join("auto_config.json"));
        Self { env, file, auto }
    }
}

/// Exact bytes of an existing file, or `None` when absent/unreadable. Hashing
/// the content (not just `(mtime, size)`) means a same-millisecond, same-size
/// edit still invalidates the cache.
fn fs_content_stamp(path: &std::path::Path) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

/// Fingerprint of the environment that produced a cached [`LoadedConfig`]:
/// every `CASTOR_*` variable the loader reads, plus the home directory
/// (the default state dir is derived from it). Any difference invalidates.
/// Values are kept as raw `OsString`s so a non-UTF-8 change is still a
/// distinct fingerprint (lossy conversion could collapse two different byte
/// strings onto one string).
fn env_fingerprint() -> (
    std::collections::BTreeMap<String, OsString>,
    Option<PathBuf>,
) {
    let mut vars = std::collections::BTreeMap::new();
    for (key, value) in std::env::vars_os() {
        let Some(key) = key.to_str() else { continue };
        if !key.starts_with("CASTOR_") {
            continue;
        }
        vars.insert(key.to_string(), value);
    }
    (vars, home_dir())
}

/// Memoization of [`load`]: the parsed config is reused while the config
/// file (mtime + size) and the `CASTOR_*` environment are unchanged. Any
/// mutation — file edit, env override, state-dir swap — misses and reloads.
static LOAD_CACHE: OnceLock<Mutex<Option<(ConfigFingerprint, LoadedConfig)>>> = OnceLock::new();

fn load_cache() -> &'static Mutex<Option<(ConfigFingerprint, LoadedConfig)>> {
    LOAD_CACHE.get_or_init(|| Mutex::new(None))
}

/// Load the effective configuration from the real environment (memoized;
/// see [`LOAD_CACHE`]).
pub fn load() -> Result<LoadedConfig, ConfigError> {
    let fp = ConfigFingerprint::capture();
    if let Some((cached_fp, cached)) = load_cache().lock().unwrap().as_ref()
        && cached_fp == &fp
    {
        return Ok(cached.clone());
    }
    let loaded = load_with(|key| std::env::var(key).ok())?;
    *load_cache().lock().unwrap() = Some((fp, loaded.clone()));
    Ok(loaded)
}

/// Parse one on-disk config layer (`config.json` or `auto_config.json`):
/// BOM-tolerant, fail-fast on read or schema errors.
fn read_layer_file(path: &std::path::Path) -> Result<Option<FileConfig>, ConfigError> {
    if !path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path).map_err(|e| ConfigError::Read {
        path: path.to_path_buf(),
        source: e,
    })?;
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    serde_json::from_str::<FileConfig>(clean)
        .map(Some)
        .map_err(|e| ConfigError::Parse {
            path: path.to_path_buf(),
            source: e,
        })
}

pub(crate) fn parse_bool(v: &str) -> Result<bool, String> {
    match v {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err("expected a boolean (0/1, true/false, yes/no, on/off)".to_string()),
    }
}

fn parse_ast_gate_mode(v: &str) -> Result<AstGateMode, String> {
    match v {
        "span_worsening" => Ok(AstGateMode::SpanWorsening),
        "off" => Ok(AstGateMode::Off),
        "strict" => Ok(AstGateMode::Strict),
        _ => Err("expected `span_worsening`, `off`, or `strict`".to_string()),
    }
}

/// Resolve the effective state dir for an env getter: the non-empty
/// `CASTOR_STATE_DIR` override wins, else the home-derived default.
fn resolve_state_dir_for(get_env: &dyn Fn(&str) -> Option<String>) -> (PathBuf, Source) {
    match get_env("CASTOR_STATE_DIR") {
        Some(v) if !v.is_empty() => (crate::platform::to_host_path(PathBuf::from(v)), Source::Env),
        _ => (default_state_dir(), Source::Default),
    }
}

/// Load with an injectable env getter (test seam).
pub fn load_with(get_env: impl Fn(&str) -> Option<String>) -> Result<LoadedConfig, ConfigError> {
    load_with_rest(&get_env)
}

/// The effective state dir for the real environment (env override when set,
/// else the home-derived default), with its provenance.
pub fn resolve_state_dir() -> (PathBuf, Source) {
    resolve_state_dir_for(&|key| std::env::var(key).ok())
}

/// The remaining loader body, split out so the state-dir resolution is a
/// separately callable seam.
fn load_with_rest(get_env: &dyn Fn(&str) -> Option<String>) -> Result<LoadedConfig, ConfigError> {
    let (state_dir, state_dir_src) = resolve_state_dir_for(get_env);

    let file_path = state_dir.join("config.json");
    let file = read_layer_file(&file_path)?;
    let auto_path = state_dir.join("auto_config.json");
    let auto = read_layer_file(&auto_path)?;

    /// Read one `CASTOR_*` override: `None` when unset/empty, else the
    /// parsed value (parse failures surface as [`ConfigError::InvalidValue`]).
    /// `parse` receives the raw string; the string type is inferred per call
    /// site from the parse closure.
    fn env_typed<T, E: std::fmt::Display>(
        get_env: &dyn Fn(&str) -> Option<String>,
        key: &str,
        parse: impl Fn(&str) -> Result<T, E>,
    ) -> Result<Option<T>, ConfigError> {
        match get_env(key) {
            Some(v) if !v.is_empty() => {
                parse(&v).map(Some).map_err(|e| ConfigError::InvalidValue {
                    key: key.to_string(),
                    value: v.clone(),
                    reason: e.to_string(),
                })
            }
            _ => Ok(None),
        }
    }
    let env_str = |key: &str| -> Option<String> { get_env(key).filter(|v| !v.is_empty()) };
    let env_u16 = |key: &str| env_typed(&get_env, key, |v| v.parse::<u16>());
    let env_u32 = |key: &str| env_typed(&get_env, key, |v| v.parse::<u32>());
    let env_u64 = |key: &str| env_typed(&get_env, key, |v| v.parse::<u64>());
    let env_usize = |key: &str| env_typed(&get_env, key, |v| v.parse::<usize>());
    let env_f64 = |key: &str| env_typed(&get_env, key, |v| v.parse::<f64>());
    let env_bool =
        |key: &str| -> Result<Option<bool>, ConfigError> { env_typed(&get_env, key, parse_bool) };
    let env_i32 = |key: &str| -> Result<Option<i32>, ConfigError> {
        env_typed(&get_env, key, |v| v.parse::<i32>())
    };
    let env_u8 = |key: &str| -> Result<Option<u8>, ConfigError> {
        env_typed(&get_env, key, |v| v.parse::<u8>())
    };
    let env_f32 = |key: &str| -> Result<Option<f32>, ConfigError> {
        env_typed(&get_env, key, |v| v.parse::<f32>())
    };

    let env_max_context = env_u32("CASTOR_MAX_CONTEXT")?;
    let env_max_concurrent = env_u32("CASTOR_MAX_CONCURRENT_TASKS")?;
    let env_boot_timeout = env_u64("CASTOR_BOOT_TIMEOUT_SECS")?;
    let env_port_engine = env_u16("CASTOR_PORT_ENGINE")?;
    let env_port_status = env_u16("CASTOR_PORT_STATUS")?;

    let file = file.as_ref();
    let auto = auto.as_ref();
    let file_ports = file.and_then(|f| f.ports.as_ref());
    let auto_ports = auto.and_then(|f| f.ports.as_ref());

    let (ports, (src_port_engine, src_port_status)) = {
        let (engine, src_port_engine) = pick4(
            env_port_engine,
            file_ports.and_then(|p| p.engine),
            auto_ports.and_then(|p| p.engine),
            18020,
        );
        let (status, src_port_status) = pick4(
            env_port_status,
            file_ports.and_then(|p| p.status),
            auto_ports.and_then(|p| p.status),
            18021,
        );
        (Ports { engine, status }, (src_port_engine, src_port_status))
    };

    // Optional string knobs resolve env > user file > auto file (source is
    // the winning layer); defaulted knobs resolve through the full
    // env > user file > auto file > default kernel.
    let pick_opt_str = |env: Option<String>, file: Option<String>, auto: Option<String>| {
        pick_opt_layers(vec![
            (env, Source::Env),
            (file, Source::File),
            (auto, Source::Auto),
        ])
    };

    let (model, src_model) = pick_opt_str(
        env_str("CASTOR_MODEL"),
        file.and_then(|f| f.model.clone()),
        auto.and_then(|f| f.model.clone()),
    );
    // `base_url` tracks the custom `ports.engine` when it was configured
    // without an explicit `base_url`, so the engine is discovered consistently
    // across ports and URLs.
    let default_base_url = if ports.engine != 18020 && ports.engine != 0 {
        format!("http://127.0.0.1:{}/v1", ports.engine)
    } else {
        DEFAULT_BASE_URL.to_string()
    };
    let (base_url, src_base_url) = pick4(
        env_str("CASTOR_BASE_URL"),
        file.and_then(|f| f.base_url.clone()),
        auto.and_then(|f| f.base_url.clone()),
        default_base_url,
    );
    let (api_key, src_api_key) = pick_opt_str(
        env_str("CASTOR_API_KEY"),
        file.and_then(|f| f.api_key.clone()),
        auto.and_then(|f| f.api_key.clone()),
    );
    // `launch_command` / `stop_command` are optional: they default to `None`
    // and Castor never invents a fallback launcher. With no `launch_command`,
    // Castor connects to an already-running server at `base_url` and surfaces
    // clear errors when it is unreachable.
    let (launch_command, src_launch_command) = pick_opt_str(
        env_str("CASTOR_LAUNCH_COMMAND"),
        file.and_then(|f| f.launch_command.clone()),
        auto.and_then(|f| f.launch_command.clone()),
    );
    let (stop_command, src_stop_command) = pick_opt_str(
        env_str("CASTOR_STOP_COMMAND"),
        file.and_then(|f| f.stop_command.clone()),
        auto.and_then(|f| f.stop_command.clone()),
    );
    // Per-OS overrides are file-only (both layers, user beats realized):
    // the generic env vars keep highest priority via the generic fields (see
    // `Config::effective_launch_command`).
    let per_os = |get: fn(&FileConfig) -> Option<String>| -> (Option<String>, Source) {
        match (file.and_then(get), auto.and_then(get)) {
            (Some(v), _) => (Some(v), Source::File),
            (None, Some(v)) => (Some(v), Source::Auto),
            (None, None) => (None, Source::Default),
        }
    };
    let (launch_command_windows, _) = per_os(|f| f.launch_command_windows.clone());
    let (launch_command_linux, _) = per_os(|f| f.launch_command_linux.clone());
    let (launch_command_macos, _) = per_os(|f| f.launch_command_macos.clone());
    let (stop_command_windows, _) = per_os(|f| f.stop_command_windows.clone());
    let (stop_command_linux, _) = per_os(|f| f.stop_command_linux.clone());
    let (stop_command_macos, _) = per_os(|f| f.stop_command_macos.clone());
    let (searxng_url, src_searxng_url) = pick_opt_str(
        env_str("CASTOR_SEARXNG_URL"),
        file.and_then(|f| f.searxng_url.clone()),
        auto.and_then(|f| f.searxng_url.clone()),
    );
    let (brave_api_key, src_brave_api_key) = pick_opt_str(
        env_str("CASTOR_BRAVE_API_KEY"),
        file.and_then(|f| f.brave_api_key.clone()),
        auto.and_then(|f| f.brave_api_key.clone()),
    );
    let (max_context, src_max_context) = pick_opt_layers(vec![
        (env_max_context, Source::Env),
        (file.and_then(|f| f.max_context), Source::File),
        (auto.and_then(|f| f.max_context), Source::Auto),
    ]);
    // Concurrency defaults to 1; `max_context` is deliberately left `None`
    // to delegate to dynamic engine discovery.
    let (max_concurrent_tasks, src_max_concurrent_tasks) = pick4(
        env_max_concurrent,
        file.and_then(|f| f.max_concurrent_tasks),
        auto.and_then(|f| f.max_concurrent_tasks),
        DEFAULT_MAX_CONCURRENT_TASKS,
    );
    let (tool_prefix, src_tool_prefix) = pick4(
        env_str("CASTOR_TOOL_PREFIX"),
        file.and_then(|f| f.tool_prefix.clone()),
        auto.and_then(|f| f.tool_prefix.clone()),
        "castor".to_string(),
    );
    let (boot_timeout_secs, src_boot_timeout_secs) = pick4(
        env_boot_timeout,
        file.and_then(|f| f.boot_timeout_secs),
        auto.and_then(|f| f.boot_timeout_secs),
        180,
    );
    let (extra_body, src_extra_body) = pick_extra_body(
        file.and_then(|f| f.extra_body.clone()),
        auto.and_then(|f| f.extra_body.clone()),
    );

    // DGI tuning knobs: env > user file > auto file > default for every knob.
    let (dgi_enabled, src_dgi_enabled) = pick4(
        env_bool("CASTOR_DGI_ENABLED")?,
        file.and_then(|f| f.dgi_enabled),
        auto.and_then(|f| f.dgi_enabled),
        true,
    );
    let (dgi_reject_margin, src_dgi_reject_margin) = pick4(
        env_f64("CASTOR_DGI_REJECT_MARGIN")?,
        file.and_then(|f| f.dgi_reject_margin),
        auto.and_then(|f| f.dgi_reject_margin),
        2.5,
    );
    let (dgi_bypass_warm_session, src_dgi_bypass_warm_session) = pick4(
        env_bool("CASTOR_DGI_BYPASS_WARM_SESSION")?,
        file.and_then(|f| f.dgi_bypass_warm_session),
        auto.and_then(|f| f.dgi_bypass_warm_session),
        true,
    );
    let (dgi_reasoning_effort, src_dgi_reasoning_effort) = pick4(
        env_str("CASTOR_DGI_REASONING_EFFORT"),
        file.and_then(|f| f.dgi_reasoning_effort.clone()),
        auto.and_then(|f| f.dgi_reasoning_effort.clone()),
        "none".to_string(),
    );
    // Session-wide engine `reasoning_effort`: explicit Castor default `high`
    // (the official agentic tier for thinking models). The DGI probe tier
    // (`dgi_reasoning_effort`, default `none`) stays separate.
    let (reasoning_effort, src_reasoning_effort) = pick4(
        env_str("CASTOR_REASONING_EFFORT"),
        file.and_then(|f| f.reasoning_effort.clone()),
        auto.and_then(|f| f.reasoning_effort.clone()),
        "high".to_string(),
    );
    let (dgi_timeout_secs, src_dgi_timeout_secs) = pick4(
        env_u64("CASTOR_DGI_TIMEOUT_SECS")?,
        file.and_then(|f| f.dgi_timeout_secs),
        auto.and_then(|f| f.dgi_timeout_secs),
        30,
    );
    let (dgi_fail_open, src_dgi_fail_open) = pick4(
        env_bool("CASTOR_DGI_FAIL_OPEN")?,
        file.and_then(|f| f.dgi_fail_open),
        auto.and_then(|f| f.dgi_fail_open),
        false,
    );

    // Reasoning tag delimiters: both layers plus env; the defaults are built
    // with `concat!` so the literal ` think` byte sequence never appears
    // contiguously anywhere in this source tree (the tokenizer would
    // otherwise emit the reserved reasoning tokens on *our* code, which must
    // never happen).
    let (reasoning_open_tag, src_reasoning_open_tag) = pick4(
        env_str("CASTOR_REASONING_OPEN_TAG"),
        file.and_then(|f| f.reasoning_open_tag.clone()),
        auto.and_then(|f| f.reasoning_open_tag.clone()),
        concat!("<th", "ink>").to_string(),
    );
    let (reasoning_close_tag, src_reasoning_close_tag) = pick4(
        env_str("CASTOR_REASONING_CLOSE_TAG"),
        file.and_then(|f| f.reasoning_close_tag.clone()),
        auto.and_then(|f| f.reasoning_close_tag.clone()),
        concat!("</th", "ink>").to_string(),
    );

    // Per-turn watchdog knobs.
    let (turn_timeout_secs, src_turn_timeout_secs) = pick4(
        env_u64("CASTOR_TURN_TIMEOUT_SECS")?,
        file.and_then(|f| f.turn_timeout_secs),
        auto.and_then(|f| f.turn_timeout_secs),
        600,
    );
    let (max_turn_reasoning_tokens, src_max_turn_reasoning_tokens) = pick4(
        env_u32("CASTOR_MAX_TURN_REASONING_TOKENS")?,
        file.and_then(|f| f.max_turn_reasoning_tokens),
        auto.and_then(|f| f.max_turn_reasoning_tokens),
        32768,
    );

    // KV prefix-caching efficiency knobs.
    let (tool_spill_bytes, src_tool_spill_bytes) = pick4(
        env_usize("CASTOR_TOOL_SPILL_BYTES")?,
        file.and_then(|f| f.tool_spill_bytes),
        auto.and_then(|f| f.tool_spill_bytes),
        16_384,
    );
    let (workspace_skeleton_prefix, src_workspace_skeleton_prefix) = pick4(
        env_bool("CASTOR_WORKSPACE_SKELETON")?,
        file.and_then(|f| f.workspace_skeleton_prefix),
        auto.and_then(|f| f.workspace_skeleton_prefix),
        true,
    );

    // Runtime tuning knobs surfaced by `castor config`.
    let (dgi_admit_cache_size, src_dgi_admit_cache_size) = pick4(
        env_usize("CASTOR_DGI_ADMIT_CACHE_SIZE")?,
        file.and_then(|f| f.dgi_admit_cache_size),
        auto.and_then(|f| f.dgi_admit_cache_size),
        256,
    );
    let (bash_timeout_ms, src_bash_timeout_ms) = pick4(
        env_u64("CASTOR_BASH_TIMEOUT_MS")?,
        file.and_then(|f| f.bash_timeout_ms),
        auto.and_then(|f| f.bash_timeout_ms),
        30_000,
    );
    let (bash_bg_promote_on_timeout, src_bash_bg_promote_on_timeout) = pick4(
        env_bool("CASTOR_BASH_BG_PROMOTE_ON_TIMEOUT")?,
        file.and_then(|f| f.bash_bg_promote_on_timeout),
        auto.and_then(|f| f.bash_bg_promote_on_timeout),
        true,
    );
    let (bash_bg_finish_nudges, src_bash_bg_finish_nudges) = pick4(
        env_u8("CASTOR_BASH_BG_FINISH_NUDGES")?,
        file.and_then(|f| f.bash_bg_finish_nudges),
        auto.and_then(|f| f.bash_bg_finish_nudges),
        3,
    );
    let (ast_gate_mode, src_ast_gate_mode) = pick4(
        match env_str("CASTOR_AST_GATE_MODE") {
            Some(v) => {
                Some(
                    parse_ast_gate_mode(&v).map_err(|reason| ConfigError::InvalidValue {
                        key: "ast_gate_mode".to_string(),
                        value: v.clone(),
                        reason,
                    })?,
                )
            }
            None => None,
        },
        file.and_then(|f| f.ast_gate_mode),
        auto.and_then(|f| f.ast_gate_mode),
        AstGateMode::default(),
    );
    let (cpg_cache_enabled, src_cpg_cache_enabled) = pick4(
        env_bool("CASTOR_CPG_CACHE_ENABLED")?,
        file.and_then(|f| f.cpg_cache_enabled),
        auto.and_then(|f| f.cpg_cache_enabled),
        true,
    );
    let (compaction_precompute_lead_tokens, src_compaction_precompute_lead_tokens) = pick4(
        env_u32("CASTOR_COMPACTION_PRECOMPUTE_LEAD_TOKENS")?,
        file.and_then(|f| f.compaction_precompute_lead_tokens),
        auto.and_then(|f| f.compaction_precompute_lead_tokens),
        60_000,
    );
    let (compaction_tail_share, src_compaction_tail_share) = pick4(
        env_f32("CASTOR_COMPACTION_TAIL_SHARE")?,
        file.and_then(|f| f.compaction_tail_share),
        auto.and_then(|f| f.compaction_tail_share),
        0.4,
    );
    let (web_search_timeout_secs, src_web_search_timeout_secs) = pick4(
        env_u64("CASTOR_WEB_SEARCH_TIMEOUT_SECS")?,
        file.and_then(|f| f.web_search_timeout_secs),
        auto.and_then(|f| f.web_search_timeout_secs),
        10,
    );
    let (session_archive_after_days, src_session_archive_after_days) = pick4(
        env_u32("CASTOR_SESSION_ARCHIVE_AFTER_DAYS")?,
        file.and_then(|f| f.session_archive_after_days),
        auto.and_then(|f| f.session_archive_after_days),
        7,
    );
    let (session_compression_level, src_session_compression_level) = pick4(
        env_i32("CASTOR_SESSION_COMPRESSION_LEVEL")?,
        file.and_then(|f| f.session_compression_level),
        auto.and_then(|f| f.session_compression_level),
        19,
    );

    // Sandbox security knobs: env > user file > auto file > built-in default.
    let parse_sandbox_level =
        |v: String| -> Result<SandboxLevel, String> { v.parse::<SandboxLevel>() };
    let (sandbox_level, src_sandbox_level) = pick4(
        match env_str("CASTOR_SANDBOX_LEVEL") {
            Some(v) => Some(parse_sandbox_level(v.clone()).map_err(|reason| {
                ConfigError::InvalidValue {
                    key: "sandbox_level".to_string(),
                    value: v.clone(),
                    reason,
                }
            })?),
            None => None,
        },
        file.and_then(|f| f.sandbox_level),
        auto.and_then(|f| f.sandbox_level),
        SandboxLevel::default(),
    );
    let (sandbox_allow_network, src_sandbox_allow_network) = pick_opt_layers(vec![
        (env_bool("CASTOR_SANDBOX_ALLOW_NETWORK")?, Source::Env),
        (file.and_then(|f| f.sandbox_allow_network), Source::File),
        (auto.and_then(|f| f.sandbox_allow_network), Source::Auto),
    ]);
    let (sandbox_allow_ssh, src_sandbox_allow_ssh) = pick_opt_layers(vec![
        (env_bool("CASTOR_SANDBOX_ALLOW_SSH")?, Source::Env),
        (file.and_then(|f| f.sandbox_allow_ssh), Source::File),
        (auto.and_then(|f| f.sandbox_allow_ssh), Source::Auto),
    ]);
    let (sandbox_fail_closed, src_sandbox_fail_closed) = pick_opt_layers(vec![
        (env_bool("CASTOR_SANDBOX_FAIL_CLOSED")?, Source::Env),
        (file.and_then(|f| f.sandbox_fail_closed), Source::File),
        (auto.and_then(|f| f.sandbox_fail_closed), Source::Auto),
    ]);
    // Comma-separated list knobs: each layer is one string split on commas;
    // empty entries are dropped so trailing/adjacent separators are inert.
    let parse_list = |s: String| -> Vec<String> {
        s.split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect()
    };
    let (sandbox_extra_read_paths, src_sandbox_extra_read_paths) = pick_list(
        env_str("CASTOR_SANDBOX_EXTRA_READ_PATHS"),
        file.and_then(|f| f.sandbox_extra_read_paths.clone()),
        auto.and_then(|f| f.sandbox_extra_read_paths.clone()),
        &parse_list,
    );
    let (sandbox_extra_write_paths, src_sandbox_extra_write_paths) = pick_list(
        env_str("CASTOR_SANDBOX_EXTRA_WRITE_PATHS"),
        file.and_then(|f| f.sandbox_extra_write_paths.clone()),
        auto.and_then(|f| f.sandbox_extra_write_paths.clone()),
        &parse_list,
    );
    let (sandbox_env_passthrough, src_sandbox_env_passthrough) = pick_list(
        env_str("CASTOR_SANDBOX_ENV_PASSTHROUGH"),
        file.and_then(|f| f.sandbox_env_passthrough.clone()),
        auto.and_then(|f| f.sandbox_env_passthrough.clone()),
        &parse_list,
    );

    Ok(LoadedConfig {
        config: Config {
            model,
            base_url: Some(base_url),
            api_key,
            launch_command,
            stop_command,
            launch_command_windows,
            launch_command_linux,
            launch_command_macos,
            stop_command_windows,
            stop_command_linux,
            stop_command_macos,
            max_context,
            ports,
            max_concurrent_tasks,
            tool_prefix,
            searxng_url,
            brave_api_key,
            boot_timeout_secs,
            dgi_enabled,
            dgi_reject_margin,
            dgi_bypass_warm_session,
            dgi_reasoning_effort,
            reasoning_effort,
            dgi_timeout_secs,
            dgi_fail_open,
            reasoning_open_tag,
            reasoning_close_tag,
            turn_timeout_secs,
            max_turn_reasoning_tokens,
            tool_spill_bytes,
            workspace_skeleton_prefix,
            dgi_admit_cache_size,
            bash_timeout_ms,
            bash_bg_promote_on_timeout,
            bash_bg_finish_nudges,
            ast_gate_mode,
            cpg_cache_enabled,
            compaction_precompute_lead_tokens,
            compaction_tail_share,
            web_search_timeout_secs,
            session_archive_after_days,
            session_compression_level,
            sandbox_level,
            sandbox_allow_network,
            sandbox_allow_ssh,
            sandbox_extra_read_paths,
            sandbox_extra_write_paths,
            sandbox_env_passthrough,
            sandbox_fail_closed,
            extra_body,
            state_dir,
        },
        sources: Sources {
            model: src_model,
            base_url: src_base_url,
            api_key: src_api_key,
            launch_command: src_launch_command,
            stop_command: src_stop_command,
            max_context: src_max_context,
            port_engine: src_port_engine,
            port_status: src_port_status,
            max_concurrent_tasks: src_max_concurrent_tasks,
            tool_prefix: src_tool_prefix,
            searxng_url: src_searxng_url,
            brave_api_key: src_brave_api_key,
            boot_timeout_secs: src_boot_timeout_secs,
            dgi_enabled: src_dgi_enabled,
            dgi_reject_margin: src_dgi_reject_margin,
            dgi_bypass_warm_session: src_dgi_bypass_warm_session,
            dgi_reasoning_effort: src_dgi_reasoning_effort,
            reasoning_effort: src_reasoning_effort,
            dgi_timeout_secs: src_dgi_timeout_secs,
            dgi_fail_open: src_dgi_fail_open,
            reasoning_open_tag: src_reasoning_open_tag,
            reasoning_close_tag: src_reasoning_close_tag,
            turn_timeout_secs: src_turn_timeout_secs,
            max_turn_reasoning_tokens: src_max_turn_reasoning_tokens,
            tool_spill_bytes: src_tool_spill_bytes,
            workspace_skeleton_prefix: src_workspace_skeleton_prefix,
            dgi_admit_cache_size: src_dgi_admit_cache_size,
            bash_timeout_ms: src_bash_timeout_ms,
            bash_bg_promote_on_timeout: src_bash_bg_promote_on_timeout,
            bash_bg_finish_nudges: src_bash_bg_finish_nudges,
            ast_gate_mode: src_ast_gate_mode,
            cpg_cache_enabled: src_cpg_cache_enabled,
            compaction_precompute_lead_tokens: src_compaction_precompute_lead_tokens,
            compaction_tail_share: src_compaction_tail_share,
            web_search_timeout_secs: src_web_search_timeout_secs,
            session_archive_after_days: src_session_archive_after_days,
            session_compression_level: src_session_compression_level,
            sandbox_level: src_sandbox_level,
            sandbox_allow_network: src_sandbox_allow_network,
            sandbox_allow_ssh: src_sandbox_allow_ssh,
            sandbox_extra_read_paths: src_sandbox_extra_read_paths,
            sandbox_extra_write_paths: src_sandbox_extra_write_paths,
            sandbox_env_passthrough: src_sandbox_env_passthrough,
            sandbox_fail_closed: src_sandbox_fail_closed,
            extra_body: src_extra_body,
            state_dir: state_dir_src,
        },
    })
}

/// Render the effective config with per-field source annotations.
/// Secrets are masked as `***`.
pub fn format_loaded(loaded: &LoadedConfig) -> String {
    let c = &loaded.config;
    let s = &loaded.sources;
    let mut out = String::from("castor effective config\n");
    // Each row: (name, rendered value, provenance). String options render
    // `<unset>` when absent; secrets render `***` when set.
    fn opt(v: Option<&str>) -> &str {
        v.unwrap_or("<unset>")
    }
    fn secret(v: Option<&str>) -> &str {
        if v.is_some() { "***" } else { "<unset>" }
    }
    fn opt_bool(v: Option<bool>) -> String {
        match v {
            Some(b) => b.to_string(),
            None => "<unset>".to_string(),
        }
    }
    let rows: [(&str, std::borrow::Cow<'_, str>, Source); 48] = [
        ("model", opt(c.model.as_deref()).into(), s.model),
        ("base_url", opt(c.base_url.as_deref()).into(), s.base_url),
        ("api_key", secret(c.api_key.as_deref()).into(), s.api_key),
        (
            "launch_command",
            opt(c.launch_command.as_deref()).into(),
            s.launch_command,
        ),
        (
            "stop_command",
            opt(c.stop_command.as_deref()).into(),
            s.stop_command,
        ),
        (
            "effective_launch_command",
            opt(c.effective_launch_command()).into(),
            s.launch_command,
        ),
        (
            "effective_stop_command",
            opt(c.effective_stop_command()).into(),
            s.stop_command,
        ),
        (
            "max_context",
            c.max_context
                .map(|v| v.to_string())
                .unwrap_or_else(|| "<unset>".into())
                .into(),
            s.max_context,
        ),
        (
            "ports.engine",
            c.ports.engine.to_string().into(),
            s.port_engine,
        ),
        (
            "ports.status",
            c.ports.status.to_string().into(),
            s.port_status,
        ),
        (
            "max_concurrent_tasks",
            c.max_concurrent_tasks.to_string().into(),
            s.max_concurrent_tasks,
        ),
        ("tool_prefix", c.tool_prefix.as_str().into(), s.tool_prefix),
        (
            "searxng_url",
            opt(c.searxng_url.as_deref()).into(),
            s.searxng_url,
        ),
        (
            "brave_api_key",
            secret(c.brave_api_key.as_deref()).into(),
            s.brave_api_key,
        ),
        (
            "boot_timeout_secs",
            c.boot_timeout_secs.to_string().into(),
            s.boot_timeout_secs,
        ),
        (
            "dgi_enabled",
            c.dgi_enabled.to_string().into(),
            s.dgi_enabled,
        ),
        (
            "dgi_reject_margin",
            c.dgi_reject_margin.to_string().into(),
            s.dgi_reject_margin,
        ),
        (
            "dgi_bypass_warm_session",
            c.dgi_bypass_warm_session.to_string().into(),
            s.dgi_bypass_warm_session,
        ),
        (
            "dgi_reasoning_effort",
            c.dgi_reasoning_effort.as_str().into(),
            s.dgi_reasoning_effort,
        ),
        (
            "reasoning_effort",
            c.reasoning_effort.as_str().into(),
            s.reasoning_effort,
        ),
        (
            "dgi_timeout_secs",
            c.dgi_timeout_secs.to_string().into(),
            s.dgi_timeout_secs,
        ),
        (
            "dgi_fail_open",
            c.dgi_fail_open.to_string().into(),
            s.dgi_fail_open,
        ),
        (
            "reasoning_open_tag",
            c.reasoning_open_tag.as_str().into(),
            s.reasoning_open_tag,
        ),
        (
            "reasoning_close_tag",
            c.reasoning_close_tag.as_str().into(),
            s.reasoning_close_tag,
        ),
        (
            "turn_timeout_secs",
            c.turn_timeout_secs.to_string().into(),
            s.turn_timeout_secs,
        ),
        (
            "max_turn_reasoning_tokens",
            c.max_turn_reasoning_tokens.to_string().into(),
            s.max_turn_reasoning_tokens,
        ),
        (
            "tool_spill_bytes",
            c.tool_spill_bytes.to_string().into(),
            s.tool_spill_bytes,
        ),
        (
            "workspace_skeleton_prefix",
            c.workspace_skeleton_prefix.to_string().into(),
            s.workspace_skeleton_prefix,
        ),
        (
            "dgi_admit_cache_size",
            c.dgi_admit_cache_size.to_string().into(),
            s.dgi_admit_cache_size,
        ),
        (
            "bash_timeout_ms",
            c.bash_timeout_ms.to_string().into(),
            s.bash_timeout_ms,
        ),
        (
            "bash_bg_promote_on_timeout",
            c.bash_bg_promote_on_timeout.to_string().into(),
            s.bash_bg_promote_on_timeout,
        ),
        (
            "bash_bg_finish_nudges",
            c.bash_bg_finish_nudges.to_string().into(),
            s.bash_bg_finish_nudges,
        ),
        (
            "ast_gate_mode",
            c.ast_gate_mode.as_str().to_string().into(),
            s.ast_gate_mode,
        ),
        (
            "cpg_cache_enabled",
            c.cpg_cache_enabled.to_string().into(),
            s.cpg_cache_enabled,
        ),
        (
            "compaction_precompute_lead_tokens",
            c.compaction_precompute_lead_tokens.to_string().into(),
            s.compaction_precompute_lead_tokens,
        ),
        (
            "compaction_tail_share",
            c.compaction_tail_share.to_string().into(),
            s.compaction_tail_share,
        ),
        (
            "web_search_timeout_secs",
            c.web_search_timeout_secs.to_string().into(),
            s.web_search_timeout_secs,
        ),
        (
            "session_archive_after_days",
            c.session_archive_after_days.to_string().into(),
            s.session_archive_after_days,
        ),
        (
            "session_compression_level",
            c.session_compression_level.to_string().into(),
            s.session_compression_level,
        ),
        (
            "sandbox_level",
            c.sandbox_level.to_string().into(),
            s.sandbox_level,
        ),
        (
            "sandbox_allow_network",
            opt_bool(c.sandbox_allow_network).into(),
            s.sandbox_allow_network,
        ),
        (
            "sandbox_allow_ssh",
            opt_bool(c.sandbox_allow_ssh).into(),
            s.sandbox_allow_ssh,
        ),
        (
            "sandbox_extra_read_paths",
            c.sandbox_extra_read_paths.join(",").into(),
            s.sandbox_extra_read_paths,
        ),
        (
            "sandbox_extra_write_paths",
            c.sandbox_extra_write_paths.join(",").into(),
            s.sandbox_extra_write_paths,
        ),
        (
            "sandbox_env_passthrough",
            c.sandbox_env_passthrough.join(",").into(),
            s.sandbox_env_passthrough,
        ),
        (
            "sandbox_fail_closed",
            opt_bool(c.sandbox_fail_closed).into(),
            s.sandbox_fail_closed,
        ),
        (
            "extra_body",
            if c.extra_body.is_some() {
                "<set>"
            } else {
                "<unset>"
            }
            .into(),
            s.extra_body,
        ),
        (
            "state_dir",
            c.state_dir.display().to_string().into(),
            s.state_dir,
        ),
    ];
    for (name, value, source) in rows {
        row(&mut out, name, &value, source);
    }
    out
}

/// Load and render the effective config.
pub fn format_effective() -> Result<String, ConfigError> {
    Ok(format_loaded(&load()?))
}

/// Load and print the effective config (used by `castor config`).
pub fn print_effective() -> Result<(), ConfigError> {
    print!("{}", format_effective()?);
    Ok(())
}

fn redacted(secret: Option<&str>) -> serde_json::Value {
    match secret {
        Some(_) => serde_json::Value::String("***".to_string()),
        None => serde_json::Value::Null,
    }
}

/// Render the effective config as JSON with per-key provenance. Secrets
/// (`api_key`, `brave_api_key`) are redacted to `"***"` when set.
pub fn format_json(loaded: &LoadedConfig) -> serde_json::Value {
    let c = &loaded.config;
    let s = &loaded.sources;
    // Pair helper: one key's `{ value, source }` envelope.
    fn kv<T: serde::Serialize>(value: T, source: Source) -> serde_json::Value {
        serde_json::json!({ "value": value, "source": source })
    }
    let mut map = serde_json::Map::new();
    map.insert("model".into(), kv(c.model.clone(), s.model));
    map.insert("base_url".into(), kv(c.base_url.clone(), s.base_url));
    map.insert(
        "api_key".into(),
        kv(redacted(c.api_key.as_deref()), s.api_key),
    );
    map.insert(
        "launch_command".into(),
        kv(c.launch_command.clone(), s.launch_command),
    );
    map.insert(
        "stop_command".into(),
        kv(c.stop_command.clone(), s.stop_command),
    );
    map.insert(
        "launch_command_windows".into(),
        kv(c.launch_command_windows.clone(), s.launch_command),
    );
    map.insert(
        "launch_command_linux".into(),
        kv(c.launch_command_linux.clone(), s.launch_command),
    );
    map.insert(
        "launch_command_macos".into(),
        kv(c.launch_command_macos.clone(), s.launch_command),
    );
    map.insert(
        "stop_command_windows".into(),
        kv(c.stop_command_windows.clone(), s.stop_command),
    );
    map.insert(
        "stop_command_linux".into(),
        kv(c.stop_command_linux.clone(), s.stop_command),
    );
    map.insert(
        "stop_command_macos".into(),
        kv(c.stop_command_macos.clone(), s.stop_command),
    );
    map.insert("max_context".into(), kv(c.max_context, s.max_context));
    map.insert(
        "ports".into(),
        serde_json::json!({
            "value": {
                "engine": { "value": c.ports.engine, "source": s.port_engine },
                "status": { "value": c.ports.status, "source": s.port_status },
            },
            // No outer `source`: the two ports resolve independently, so a
            // single provenance would misattribute one leaf's layer to the
            // other. Each leaf carries its own `source`.
        }),
    );
    map.insert(
        "max_concurrent_tasks".into(),
        kv(c.max_concurrent_tasks, s.max_concurrent_tasks),
    );
    map.insert(
        "tool_prefix".into(),
        kv(c.tool_prefix.clone(), s.tool_prefix),
    );
    map.insert(
        "searxng_url".into(),
        kv(c.searxng_url.clone(), s.searxng_url),
    );
    map.insert(
        "brave_api_key".into(),
        kv(redacted(c.brave_api_key.as_deref()), s.brave_api_key),
    );
    map.insert(
        "boot_timeout_secs".into(),
        kv(c.boot_timeout_secs, s.boot_timeout_secs),
    );
    map.insert("dgi_enabled".into(), kv(c.dgi_enabled, s.dgi_enabled));
    map.insert(
        "dgi_reject_margin".into(),
        kv(c.dgi_reject_margin, s.dgi_reject_margin),
    );
    map.insert(
        "dgi_bypass_warm_session".into(),
        kv(c.dgi_bypass_warm_session, s.dgi_bypass_warm_session),
    );
    map.insert(
        "dgi_reasoning_effort".into(),
        kv(c.dgi_reasoning_effort.clone(), s.dgi_reasoning_effort),
    );
    map.insert(
        "reasoning_effort".into(),
        kv(c.reasoning_effort.clone(), s.reasoning_effort),
    );
    map.insert(
        "dgi_timeout_secs".into(),
        kv(c.dgi_timeout_secs, s.dgi_timeout_secs),
    );
    map.insert("dgi_fail_open".into(), kv(c.dgi_fail_open, s.dgi_fail_open));
    map.insert(
        "dgi_admit_cache_size".into(),
        kv(c.dgi_admit_cache_size, s.dgi_admit_cache_size),
    );
    map.insert(
        "reasoning_open_tag".into(),
        kv(c.reasoning_open_tag.clone(), s.reasoning_open_tag),
    );
    map.insert(
        "reasoning_close_tag".into(),
        kv(c.reasoning_close_tag.clone(), s.reasoning_close_tag),
    );
    map.insert(
        "turn_timeout_secs".into(),
        kv(c.turn_timeout_secs, s.turn_timeout_secs),
    );
    map.insert(
        "max_turn_reasoning_tokens".into(),
        kv(c.max_turn_reasoning_tokens, s.max_turn_reasoning_tokens),
    );
    map.insert(
        "tool_spill_bytes".into(),
        kv(c.tool_spill_bytes, s.tool_spill_bytes),
    );
    map.insert(
        "workspace_skeleton_prefix".into(),
        kv(c.workspace_skeleton_prefix, s.workspace_skeleton_prefix),
    );
    map.insert(
        "bash_timeout_ms".into(),
        kv(c.bash_timeout_ms, s.bash_timeout_ms),
    );
    map.insert(
        "bash_bg_promote_on_timeout".into(),
        kv(c.bash_bg_promote_on_timeout, s.bash_bg_promote_on_timeout),
    );
    map.insert(
        "bash_bg_finish_nudges".into(),
        kv(c.bash_bg_finish_nudges, s.bash_bg_finish_nudges),
    );
    map.insert(
        "ast_gate_mode".into(),
        kv(c.ast_gate_mode.as_str().to_string(), s.ast_gate_mode),
    );
    map.insert(
        "cpg_cache_enabled".into(),
        kv(c.cpg_cache_enabled, s.cpg_cache_enabled),
    );
    map.insert(
        "compaction_precompute_lead_tokens".into(),
        kv(
            c.compaction_precompute_lead_tokens,
            s.compaction_precompute_lead_tokens,
        ),
    );
    map.insert(
        "compaction_tail_share".into(),
        kv(c.compaction_tail_share, s.compaction_tail_share),
    );
    map.insert(
        "web_search_timeout_secs".into(),
        kv(c.web_search_timeout_secs, s.web_search_timeout_secs),
    );
    map.insert(
        "session_archive_after_days".into(),
        kv(c.session_archive_after_days, s.session_archive_after_days),
    );
    map.insert(
        "session_compression_level".into(),
        kv(c.session_compression_level, s.session_compression_level),
    );
    map.insert(
        "sandbox_level".into(),
        kv(c.sandbox_level.to_string(), s.sandbox_level),
    );
    map.insert(
        "sandbox_allow_network".into(),
        kv(c.sandbox_allow_network, s.sandbox_allow_network),
    );
    map.insert(
        "sandbox_allow_ssh".into(),
        kv(c.sandbox_allow_ssh, s.sandbox_allow_ssh),
    );
    map.insert(
        "sandbox_extra_read_paths".into(),
        kv(
            c.sandbox_extra_read_paths.clone(),
            s.sandbox_extra_read_paths,
        ),
    );
    map.insert(
        "sandbox_extra_write_paths".into(),
        kv(
            c.sandbox_extra_write_paths.clone(),
            s.sandbox_extra_write_paths,
        ),
    );
    map.insert(
        "sandbox_env_passthrough".into(),
        kv(c.sandbox_env_passthrough.clone(), s.sandbox_env_passthrough),
    );
    map.insert(
        "sandbox_fail_closed".into(),
        kv(c.sandbox_fail_closed, s.sandbox_fail_closed),
    );
    map.insert("extra_body".into(), kv(c.extra_body.clone(), s.extra_body));
    map.insert(
        "state_dir".into(),
        kv(c.state_dir.display().to_string(), s.state_dir),
    );
    serde_json::Value::Object(map)
}

/// Render the effective config as redacted JSON (used by `castor config --json`).
pub fn format_json_effective() -> Result<serde_json::Value, ConfigError> {
    Ok(format_json(&load()?))
}

/// The `config.json` key a value belongs to (per-OS command keys resolve to
/// their generic field for provenance reporting).
fn file_field_for(key: &str) -> Option<&'static str> {
    const KNOWN: &[&str] = &[
        "model",
        "base_url",
        "api_key",
        "launch_command",
        "stop_command",
        "launch_command_windows",
        "launch_command_linux",
        "launch_command_macos",
        "stop_command_windows",
        "stop_command_linux",
        "stop_command_macos",
        "max_context",
        "max_concurrent_tasks",
        "tool_prefix",
        "searxng_url",
        "brave_api_key",
        "boot_timeout_secs",
        "dgi_enabled",
        "dgi_reject_margin",
        "dgi_bypass_warm_session",
        "dgi_reasoning_effort",
        "reasoning_effort",
        "dgi_timeout_secs",
        "dgi_fail_open",
        "dgi_admit_cache_size",
        "extra_body",
        "turn_timeout_secs",
        "max_turn_reasoning_tokens",
        "tool_spill_bytes",
        "workspace_skeleton_prefix",
        "bash_timeout_ms",
        "bash_bg_promote_on_timeout",
        "bash_bg_finish_nudges",
        "ast_gate_mode",
        "cpg_cache_enabled",
        "compaction_precompute_lead_tokens",
        "compaction_tail_share",
        "web_search_timeout_secs",
        "session_archive_after_days",
        "session_compression_level",
        "sandbox_level",
        "sandbox_allow_network",
        "sandbox_allow_ssh",
        "sandbox_extra_read_paths",
        "sandbox_extra_write_paths",
        "sandbox_env_passthrough",
        "sandbox_fail_closed",
    ];
    KNOWN.iter().copied().find(|k| *k == key)
}

fn read_json_file(
    path: &std::path::Path,
) -> Result<serde_json::Map<String, serde_json::Value>, ConfigError> {
    let raw = std::fs::read_to_string(path).map_err(|e| ConfigError::Read {
        path: path.to_path_buf(),
        source: e,
    })?;
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let parsed: serde_json::Value =
        serde_json::from_str(clean).map_err(|e| ConfigError::Parse {
            path: path.to_path_buf(),
            source: e,
        })?;
    parsed
        .as_object()
        .cloned()
        .ok_or_else(|| ConfigError::InvalidValue {
            key: "<file>".to_string(),
            value: clean.trim().to_string(),
            reason: "expected a top-level JSON object".to_string(),
        })
}

/// Write `doc` to `path` atomically: serialize to a uniquely-named temp file
/// in the same directory, then rename over the target so readers never
/// observe a partial file and concurrent writers never share a temp name.
fn write_json_atomic(path: &std::path::Path, doc: &serde_json::Value) -> std::io::Result<()> {
    // One atomic-write implementation (`tempfile` + fsync + rename); a fresh
    // file lands with the tempfile's 0600 mode.
    let mut content =
        serde_json::to_string_pretty(doc).map_err(|e| std::io::Error::other(e.to_string()))?;
    content.push('\n');
    crate::tools::fs::atomic_write(path, &content).map_err(|e| std::io::Error::other(e.to_string()))
}

/// Validate one `key`/`value` pair against the config schema. Returns the
/// JSON value the key takes on disk (numbers and booleans keep their native
/// types; `ports.engine` / `ports.status` stay numbers).
pub fn parse_config_value(key: &str, value: &str) -> Result<serde_json::Value, ConfigError> {
    let invalid = |reason: &str| ConfigError::InvalidValue {
        key: key.to_string(),
        value: value.to_string(),
        reason: reason.to_string(),
    };
    match key {
        "model"
        | "base_url"
        | "api_key"
        | "launch_command"
        | "stop_command"
        | "launch_command_windows"
        | "launch_command_linux"
        | "launch_command_macos"
        | "stop_command_windows"
        | "stop_command_linux"
        | "stop_command_macos"
        | "tool_prefix"
        | "searxng_url"
        | "brave_api_key"
        | "dgi_reasoning_effort"
        | "reasoning_effort" => Ok(serde_json::Value::String(value.to_string())),
        "max_context" => {
            // `Config::max_context` is `Option<u32>`: a value beyond `u32`
            // must be rejected at the boundary, not silently clamp later.
            let n: u32 = value.parse().map_err(|_| invalid("not a valid u32"))?;
            Ok(serde_json::json!(n))
        }
        "max_concurrent_tasks"
        | "boot_timeout_secs"
        | "dgi_timeout_secs"
        | "turn_timeout_secs"
        | "bash_timeout_ms"
        | "web_search_timeout_secs" => {
            let n: u64 = value.parse().map_err(|_| invalid("not a valid u64"))?;
            Ok(serde_json::json!(n))
        }
        "max_turn_reasoning_tokens"
        | "compaction_precompute_lead_tokens"
        | "session_archive_after_days" => {
            let n: u32 = value.parse().map_err(|_| invalid("not a valid u32"))?;
            Ok(serde_json::json!(n))
        }
        "dgi_admit_cache_size" | "tool_spill_bytes" => {
            let n: usize = value.parse().map_err(|_| invalid("not a valid usize"))?;
            Ok(serde_json::json!(n))
        }
        "bash_bg_finish_nudges" => {
            let n: u8 = value.parse().map_err(|_| invalid("not a valid u8"))?;
            Ok(serde_json::json!(n))
        }
        "session_compression_level" => {
            let n: i32 = value.parse().map_err(|_| invalid("not a valid i32"))?;
            if !(1..=22).contains(&n) {
                return Err(invalid("must be within 1..=22 (zstd range)"));
            }
            Ok(serde_json::json!(n))
        }
        "dgi_reject_margin" => {
            let n: f64 = value.parse().map_err(|_| invalid("not a valid number"))?;
            if !n.is_finite() {
                return Err(invalid("must be a finite number"));
            }
            Ok(serde_json::json!(n))
        }
        "compaction_tail_share" => {
            let n: f64 = value.parse().map_err(|_| invalid("not a valid number"))?;
            if !(0.05..=0.90).contains(&n) {
                return Err(invalid("must be within 0.05..=0.90"));
            }
            Ok(serde_json::json!(n))
        }
        "dgi_enabled"
        | "dgi_bypass_warm_session"
        | "dgi_fail_open"
        | "workspace_skeleton_prefix"
        | "bash_bg_promote_on_timeout"
        | "cpg_cache_enabled" => {
            let b = parse_bool(value).map_err(|e| invalid(&e))?;
            Ok(serde_json::Value::Bool(b))
        }
        "ast_gate_mode" => {
            let m = parse_ast_gate_mode(value).map_err(|e| invalid(&e))?;
            Ok(serde_json::to_value(m).map_err(|e| invalid(&e.to_string()))?)
        }
        "sandbox_level" => {
            let l = value.parse::<SandboxLevel>().map_err(|e| invalid(&e))?;
            Ok(serde_json::Value::String(l.as_str().to_string()))
        }
        "sandbox_allow_network" | "sandbox_allow_ssh" | "sandbox_fail_closed" => {
            let b = parse_bool(value).map_err(|e| invalid(&e))?;
            Ok(serde_json::Value::Bool(b))
        }
        "sandbox_extra_read_paths" | "sandbox_extra_write_paths" | "sandbox_env_passthrough" => {
            let items: Vec<String> = value
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(str::to_string)
                .collect();
            Ok(serde_json::Value::Array(
                items.into_iter().map(serde_json::Value::String).collect(),
            ))
        }
        "ports.engine" | "ports.status" => {
            let n: u16 = value.parse().map_err(|_| invalid("not a valid u16"))?;
            Ok(serde_json::json!(n))
        }
        "extra_body" => {
            let v: serde_json::Value = serde_json::from_str(value)
                .map_err(|e| invalid(&format!("invalid JSON object: {e}")))?;
            if !v.is_object() {
                return Err(invalid("extra_body must be a JSON object"));
            }
            Ok(v)
        }
        _ => Err(invalid("unknown config key")),
    }
}

/// Read one key from the effective config: its value plus provenance.
pub fn config_get(key: &str) -> Result<(serde_json::Value, Source), ConfigError> {
    if file_field_for(key).is_none()
        && !matches!(key, "ports.engine" | "ports.status" | "state_dir")
    {
        return Err(ConfigError::InvalidValue {
            key: key.to_string(),
            value: String::new(),
            reason: "unknown config key".to_string(),
        });
    }
    let loaded = load()?;
    let json = format_json(&loaded);
    // `state_dir` is a read-only leaf: it exists in the JSON envelope but is
    // not a `config.json` key (the dir is chosen before the file is read).
    let lookup = match key {
        "ports.engine" => json["ports"]["value"]["engine"]["value"].clone(),
        "ports.status" => json["ports"]["value"]["status"]["value"].clone(),
        "state_dir" => json["state_dir"]["value"].clone(),
        other => json[other]["value"].clone(),
    };
    let source = match key {
        "ports.engine" => loaded.sources.port_engine,
        "ports.status" => loaded.sources.port_status,
        other => loaded.sources.of(other),
    };
    Ok((lookup, source))
}

/// Set one key in `<state_dir>/config.json` (atomic write), creating the
/// state dir when needed. Returns the value as written.
pub fn config_set(key: &str, value: &str) -> Result<serde_json::Value, ConfigError> {
    let parsed = parse_config_value(key, value)?;
    // Serialize concurrent `castor config set` invocations against the same
    // state dir: the read-modify-write below must never lose a sibling's
    // update to a stale document.
    let _lock = config_file_lock()?;
    let loaded = load()?;
    let path = loaded.config.state_dir.join("config.json");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| ConfigError::Read {
            path: parent.to_path_buf(),
            source: e,
        })?;
    }
    let mut doc = if path.is_file() {
        read_json_file(&path)?
    } else {
        serde_json::Map::new()
    };
    match key {
        "ports.engine" | "ports.status" => {
            let leaf = ports_leaf(key).ok_or_else(|| ConfigError::InvalidValue {
                key: key.to_string(),
                value: parsed.to_string(),
                reason: "dotted ports key has no leaf segment".to_string(),
            })?;
            let ports = doc.entry("ports").or_insert_with(|| serde_json::json!({}));
            let ports = ports.as_object_mut().ok_or(ConfigError::InvalidValue {
                key: "ports".to_string(),
                value: parsed.to_string(),
                reason: "`ports` must be an object".to_string(),
            })?;
            ports.insert(leaf.to_string(), parsed.clone());
        }
        other => {
            doc.insert(other.to_string(), parsed.clone());
        }
    }
    write_json_atomic(&path, &serde_json::Value::Object(doc))
        .map_err(|e| ConfigError::Read { path, source: e })?;
    Ok(parsed)
}

/// The leaf segment of a dotted `ports.<leaf>` key, or `None` when the key
/// has no second segment.
fn ports_leaf(key: &str) -> Option<&str> {
    key.split('.').nth(1)
}

/// Acquire the cross-process lock guarding `config.json` mutations. A live
/// holder within the TTL means another `config set`/`unset` is mid-write;
/// the error names the holder pid instead of racing its read-modify-write.
fn config_file_lock() -> Result<crate::state::Locks, ConfigError> {
    let (state_dir, _) = resolve_state_dir();
    let locks = crate::state::Locks::from_state(&crate::state::StateDir::new(state_dir));
    match locks.acquire("config-write", 10_000) {
        Ok(crate::state::AcquireResult::Acquired) => Ok(locks),
        Ok(crate::state::AcquireResult::HeldBy { pid }) => Err(ConfigError::InvalidValue {
            key: "config.json".to_string(),
            value: String::new(),
            reason: format!("another config write is in progress (pid {pid})"),
        }),
        Err(e) => Err(ConfigError::InvalidValue {
            key: "config.json".to_string(),
            value: String::new(),
            reason: format!("cannot acquire the config write lock: {e}"),
        }),
    }
}

/// Remove one key from `<state_dir>/config.json` (atomic write); a no-op
/// when the file or the key is absent.
pub fn config_unset(key: &str) -> Result<bool, ConfigError> {
    if file_field_for(key).is_none()
        && !matches!(key, "ports.engine" | "ports.status" | "state_dir")
    {
        return Err(ConfigError::InvalidValue {
            key: key.to_string(),
            value: String::new(),
            reason: "unknown config key".to_string(),
        });
    }
    // Same cross-process guard as `config_set`: never mutate the document
    // while another writer holds a stale copy.
    let _lock = config_file_lock()?;
    let loaded = load()?;
    let path = loaded.config.state_dir.join("config.json");
    if !path.is_file() {
        return Ok(false);
    }
    let mut doc = read_json_file(&path)?;
    let removed = match key {
        "ports.engine" | "ports.status" => {
            let Some(leaf) = ports_leaf(key) else {
                return Ok(false);
            };
            let Some(ports) = doc.get_mut("ports") else {
                return Ok(false);
            };
            let Some(obj) = ports.as_object_mut() else {
                return Ok(false);
            };
            obj.remove(leaf).is_some()
        }
        other => doc.remove(other).is_some(),
    };
    if removed {
        write_json_atomic(&path, &serde_json::Value::Object(doc))
            .map_err(|e| ConfigError::Read { path, source: e })?;
    }
    Ok(removed)
}

fn row(out: &mut String, name: &str, value: &str, source: Source) {
    out.push_str(&format!(
        "{:<20} = {:<40} [{}]\n",
        name,
        value,
        source.as_str()
    ));
}

/// Four-tier pick (env > user file > auto file > default): the single
/// precedence kernel every typed picker delegates to.
fn pick4<T>(env: Option<T>, file: Option<T>, auto: Option<T>, default: T) -> (T, Source) {
    match (env, file, auto) {
        (Some(v), _, _) => (v, Source::Env),
        (None, Some(v), _) => (v, Source::File),
        (None, None, Some(v)) => (v, Source::Auto),
        (None, None, None) => (default, Source::Default),
    }
}

/// Optional multi-layer pick (no default): the result is `None` only when
/// no supplied layer carries a value; the source names the winning layer.
fn pick_opt_layers<T>(layers: Vec<(Option<T>, Source)>) -> (Option<T>, Source) {
    for (value, source) in layers {
        if value.is_some() {
            return (value, source);
        }
    }
    (None, Source::Default)
}

fn pick_extra_body(
    file: Option<ExtraBody>,
    auto: Option<ExtraBody>,
) -> (Option<ExtraBody>, Source) {
    pick_opt_layers(vec![(file, Source::File), (auto, Source::Auto)])
}

/// Comma-separated list knob: the winning layer's string is split on commas
/// (entries trimmed, empties dropped). The source names the winning layer;
/// the value is `Default`-empty when no layer carries one.
fn pick_list(
    env: Option<String>,
    file: Option<Vec<String>>,
    auto: Option<Vec<String>>,
    parse: &dyn Fn(String) -> Vec<String>,
) -> (Vec<String>, Source) {
    if let Some(v) = env {
        return (parse(v), Source::Env);
    }
    if let Some(v) = file {
        return (v, Source::File);
    }
    if let Some(v) = auto {
        return (v, Source::Auto);
    }
    (Vec::new(), Source::Default)
}

type ExtraBody = serde_json::Map<String, serde_json::Value>;

/// The effective state dir (`CASTOR_STATE_DIR` or `~/.castor`). Public so
/// error paths that run *before* a config load can still name the file.
pub fn default_state_dir() -> PathBuf {
    home_dir()
        .map(|h| h.join(".castor"))
        .unwrap_or_else(|| PathBuf::from(".castor"))
}

fn home_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("USERPROFILE").map(PathBuf::from)
    } else {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

/// Hermetic builtin-default config for tests: resolves to the built-in
/// defaults with the state dir pinned to an empty temp dir, so a live user
/// `~/.castor/config.json` is never read (and its keys never leak in).
/// Every other `CASTOR_*` env override the loader reads is masked out for
/// the load, so a developer shell (or a test that set one) can never bend
/// the "defaults" — an inherited `CASTOR_BASE_URL` leaking in once
/// produced a 1-in-8 `DgiProbeError: connection to
/// http://127.0.0.1:18020/...` flake when the masked value still resolved
/// to the default engine port. `pub` so integration tests and other
/// modules' test suites share one seam.
pub fn load_isolated_defaults() -> Result<LoadedConfig, ConfigError> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("castor-isolated-cfg-{}-{}", std::process::id(), n));
    std::fs::create_dir_all(&dir).map_err(|e| ConfigError::Read {
        path: dir.clone(),
        source: e,
    })?;
    #[cfg(test)]
    {
        if let Ok(mut dirs) = ISOLATED_CFG_TMP_DIRS.lock() {
            dirs.push(dir.clone());
        }
    }
    // Mask EVERY `CASTOR_*` override except the pinned state dir: an
    // inherited `CASTOR_BASE_URL` / `CASTOR_MODEL` / `CASTOR_PORT_ENGINE`
    // would otherwise leak into the "isolated" config and point tests at
    // a live endpoint. A masked key resolves to `None`, which the loader
    // reads as "unset": the file layer wins, else the built-in default.
    let pinned = dir.to_string_lossy().into_owned();
    load_with(|key| {
        if key == "CASTOR_STATE_DIR" {
            Some(pinned.clone())
        } else if key.starts_with("CASTOR_") {
            None
        } else {
            std::env::var(key).ok()
        }
    })
}

/// Test-only: remove one `castor-isolated-cfg-*` temp dir recorded by
/// [`load_isolated_defaults`]. Called from the test's own scope exit (or a
/// panic-safe guard) so cleanup never races a parallel test module's drain —
/// a shared "drain everything" registry loses the race whenever two modules
/// create isolated configs concurrently.
#[cfg(test)]
pub(crate) fn remove_isolated_cfg_dir(dir: &std::path::Path) {
    if let Ok(mut dirs) = ISOLATED_CFG_TMP_DIRS.lock()
        && let Some(pos) = dirs.iter().position(|d| d == dir)
    {
        dirs.swap_remove(pos);
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// Test-only registry of `castor-isolated-cfg-*` temp dirs created by
/// [`load_isolated_defaults`]; a backstop for callers that never remove their
/// dir explicitly (leak-safety only, not failure-safety).
#[cfg(test)]
static ISOLATED_CFG_TMP_DIRS: std::sync::LazyLock<std::sync::Mutex<Vec<std::path::PathBuf>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(Vec::new()));

/// Test-only: remove every `castor-isolated-cfg-*` temp dir still recorded
/// (the isolated-config dirs are only ever test scratch). Prefer per-test
/// [`remove_isolated_cfg_dir`]; this exists solely as an end-of-run backstop.
#[cfg(test)]
pub(crate) fn cleanup_isolated_cfg_dirs() {
    if let Ok(mut dirs) = ISOLATED_CFG_TMP_DIRS.lock() {
        for dir in dirs.drain(..) {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[cfg(test)]
/// Process-wide lock serializing every test that pins `CASTOR_STATE_DIR`
/// through the real environment: one lock shared by `cli::tests` and
/// `config::tests` so no two env-mutating tests can ever race. An async
/// mutex so async tests can hold it across `.await` points without tripping
/// clippy's `await_holding_lock`.
pub(crate) static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Test-only helper: write `config.json` into an explicit state dir and
/// reload through the injectable seam (the `config_set` mutation path).
#[cfg(test)]
pub(crate) fn set_key_in_dir(
    dir: &std::path::Path,
    key: &str,
    value: &str,
) -> Result<serde_json::Value, ConfigError> {
    let parsed = parse_config_value(key, value)?;
    let path = dir.join("config.json");
    let mut doc = if path.is_file() {
        read_json_file(&path)?
    } else {
        serde_json::Map::new()
    };
    match key {
        "ports.engine" | "ports.status" => {
            let leaf = match ports_leaf(key) {
                Some(leaf) => leaf,
                None => {
                    return Err(ConfigError::InvalidValue {
                        key: key.to_string(),
                        value: parsed.to_string(),
                        reason: "dotted ports key has no leaf segment".to_string(),
                    });
                }
            };
            let entry = doc
                .entry("ports".to_string())
                .or_insert_with(|| serde_json::json!({}));
            let ports = entry.as_object_mut().ok_or(ConfigError::InvalidValue {
                key: "ports".to_string(),
                value: parsed.to_string(),
                reason: "`ports` must be an object".to_string(),
            })?;
            ports.insert(leaf.to_string(), parsed.clone());
        }
        other => {
            doc.insert(other.to_string(), parsed.clone());
        }
    }
    write_json_atomic(&path, &serde_json::Value::Object(doc))
        .map_err(|e| ConfigError::Read { path, source: e })?;
    Ok(parsed)
}

/// Test-only helper: remove one key from `config.json` in an explicit state
/// dir (the `config_unset` mutation path).
#[cfg(test)]
pub(crate) fn unset_key_in_dir(dir: &std::path::Path, key: &str) -> Result<bool, ConfigError> {
    let path = dir.join("config.json");
    if !path.is_file() {
        return Ok(false);
    }
    let mut doc = read_json_file(&path)?;
    let removed = match key {
        "ports.engine" | "ports.status" => {
            let Some(leaf) = ports_leaf(key) else {
                return Ok(false);
            };
            let Some(ports) = doc.get_mut("ports") else {
                return Ok(false);
            };
            let Some(obj) = ports.as_object_mut() else {
                return Ok(false);
            };
            obj.remove(leaf).is_some()
        }
        other => doc.remove(other).is_some(),
    };
    if removed {
        write_json_atomic(&path, &serde_json::Value::Object(doc))
            .map_err(|e| ConfigError::Read { path, source: e })?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn tmp_dir() -> (PathBuf, crate::platform::TempDirGuard) {
        let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-cfg-{n}"));
        (guard.path().to_path_buf(), guard)
    }

    /// Load with the given env pairs; the state dir is pinned to a fresh
    /// temp dir (unless the test overrides CASTOR_STATE_DIR itself).
    fn load_case(env: &[(&str, &str)], file_json: Option<&str>) -> LoadedConfig {
        let (dir, _guard) = tmp_dir();
        if let Some(json) = file_json {
            std::fs::write(dir.join("config.json"), json).unwrap();
        }
        let mut env: Vec<(String, String)> = env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        if !env.iter().any(|(k, _)| k == "CASTOR_STATE_DIR") {
            env.push(("CASTOR_STATE_DIR".to_string(), dir.display().to_string()));
        }
        load_with(move |k: &str| env.iter().find(|(ek, _)| ek == k).map(|(_, v)| v.clone()))
            .unwrap()
    }

    fn load_with_env(env: &[(&str, &str)]) -> Result<LoadedConfig, ConfigError> {
        let env: Vec<(String, String)> = env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        load_with(move |k: &str| env.iter().find(|(ek, _)| ek == k).map(|(_, v)| v.clone()))
    }

    /// Check env > file > default for one **optional** string field whose
    /// out-of-the-box default is `None`.
    fn check_str_field(
        env_key: &str,
        json_key: &str,
        env_val: &str,
        file_val: &str,
        get: impl Fn(&LoadedConfig) -> (Option<String>, Source),
    ) {
        let json = format!("{{\"{json_key}\":\"{file_val}\"}}");
        let l = load_case(&[(env_key, env_val)], Some(&json));
        assert_eq!(
            get(&l),
            (Some(env_val.to_string()), Source::Env),
            "{env_key}: env must beat file"
        );
        let l = load_case(&[], Some(&json));
        assert_eq!(
            get(&l),
            (Some(file_val.to_string()), Source::File),
            "{env_key}: file must beat default"
        );
        let l = load_case(&[], None);
        assert_eq!(
            get(&l),
            (None, Source::Default),
            "{env_key}: default when unset"
        );
    }

    /// Check env > file > default for one string field whose out-of-the-box
    /// default is a concrete value, not `None`.
    fn check_str_field_default(
        env_key: &str,
        json_key: &str,
        env_val: &str,
        file_val: &str,
        default_val: impl AsRef<str>,
        get: impl Fn(&LoadedConfig) -> (String, Source),
    ) {
        let json = format!("{{\"{json_key}\":\"{file_val}\"}}");
        let l = load_case(&[(env_key, env_val)], Some(&json));
        assert_eq!(
            get(&l),
            (env_val.to_string(), Source::Env),
            "{env_key}: env must beat file"
        );
        let l = load_case(&[], Some(&json));
        assert_eq!(
            get(&l),
            (file_val.to_string(), Source::File),
            "{env_key}: file must beat default"
        );
        let l = load_case(&[], None);
        assert_eq!(
            get(&l),
            (default_val.as_ref().to_string(), Source::Default),
            "{env_key}: default when unset"
        );
    }

    #[test]
    fn round_trip_full_file() {
        let json = r#"{
            "model": "m1",
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-file",
            "launch_command": "qwen -s",
            "stop_command": "qwen -k",
            "max_context": 32768,
            "ports": { "engine": 1, "status": 2 },
            "max_concurrent_tasks": 7,
            "tool_prefix": "cast",
            "searxng_url": "https://searxng.example",
            "brave_api_key": "bkey",
            "boot_timeout_secs": 240,
            "dgi_enabled": false,
            "dgi_reject_margin": 1.25,
            "dgi_bypass_warm_session": false,
            "dgi_reasoning_effort": "medium",
            "dgi_timeout_secs": 45,
            "dgi_fail_open": true,
            "extra_body": { "chat_template_kwargs": { "thinking": true } }
        }"#;
        let l = load_case(&[], Some(json));
        assert_eq!(l.config.model.as_deref(), Some("m1"));
        assert_eq!(
            l.config.base_url.as_deref(),
            Some("https://api.example.com/v1")
        );
        assert_eq!(l.config.api_key.as_deref(), Some("sk-file"));
        assert_eq!(l.config.launch_command.as_deref(), Some("qwen -s"));
        assert_eq!(l.config.stop_command.as_deref(), Some("qwen -k"));
        assert_eq!(l.config.max_context, Some(32768));
        assert_eq!(
            l.config.ports,
            Ports {
                engine: 1,
                status: 2
            }
        );
        assert_eq!(l.config.max_concurrent_tasks, 7);
        assert_eq!(l.config.tool_prefix, "cast");
        assert_eq!(
            l.config.searxng_url.as_deref(),
            Some("https://searxng.example")
        );
        assert_eq!(l.config.brave_api_key.as_deref(), Some("bkey"));
        assert_eq!(l.config.boot_timeout_secs, 240);
        assert!(!l.config.dgi_enabled);
        assert_eq!(l.config.dgi_reject_margin, 1.25);
        assert!(!l.config.dgi_bypass_warm_session);
        assert_eq!(l.config.dgi_reasoning_effort, "medium");
        assert_eq!(l.config.dgi_timeout_secs, 45);
        assert!(l.config.dgi_fail_open);
        assert_eq!(
            l.config
                .extra_body
                .as_ref()
                .and_then(|m| m.get("chat_template_kwargs")),
            Some(&serde_json::json!({ "thinking": true }))
        );
        // every file-provided field is annotated as File
        assert_eq!(l.sources.model, Source::File);
        assert_eq!(l.sources.base_url, Source::File);
        assert_eq!(l.sources.api_key, Source::File);
        assert_eq!(l.sources.launch_command, Source::File);
        assert_eq!(l.sources.stop_command, Source::File);
        assert_eq!(l.sources.max_context, Source::File);
        assert_eq!(l.sources.port_engine, Source::File);
        assert_eq!(l.sources.port_status, Source::File);
        assert_eq!(l.sources.max_concurrent_tasks, Source::File);
        assert_eq!(l.sources.tool_prefix, Source::File);
        assert_eq!(l.sources.searxng_url, Source::File);
        assert_eq!(l.sources.brave_api_key, Source::File);
        assert_eq!(l.sources.boot_timeout_secs, Source::File);
        assert_eq!(l.sources.dgi_enabled, Source::File);
        assert_eq!(l.sources.dgi_reject_margin, Source::File);
        assert_eq!(l.sources.dgi_bypass_warm_session, Source::File);
        assert_eq!(l.sources.dgi_reasoning_effort, Source::File);
        assert_eq!(l.sources.dgi_timeout_secs, Source::File);
        assert_eq!(l.sources.dgi_fail_open, Source::File);
        assert_eq!(l.sources.extra_body, Source::File);
        // state dir comes from the env pin in load_case
        assert_eq!(l.sources.state_dir, Source::Env);
    }

    #[test]
    fn precedence_string_fields() {
        check_str_field("CASTOR_MODEL", "model", "env-model", "file-model", |l| {
            (l.config.model.clone(), l.sources.model)
        });
        // `base_url` has a concrete default, so use the default-aware helper
        // (env > file > default endpoint).
        check_str_field_default(
            "CASTOR_BASE_URL",
            "base_url",
            "env-bu",
            "file-bu",
            DEFAULT_BASE_URL,
            |l| {
                (
                    l.config.base_url.clone().unwrap_or_default(),
                    l.sources.base_url,
                )
            },
        );
        check_str_field("CASTOR_API_KEY", "api_key", "env-key", "file-key", |l| {
            (l.config.api_key.clone(), l.sources.api_key)
        });
        check_str_field(
            "CASTOR_LAUNCH_COMMAND",
            "launch_command",
            "env-lc",
            "file-lc",
            |l| (l.config.launch_command.clone(), l.sources.launch_command),
        );
        check_str_field(
            "CASTOR_STOP_COMMAND",
            "stop_command",
            "env-sc",
            "file-sc",
            |l| (l.config.stop_command.clone(), l.sources.stop_command),
        );
        check_str_field(
            "CASTOR_SEARXNG_URL",
            "searxng_url",
            "env-sx",
            "file-sx",
            |l| (l.config.searxng_url.clone(), l.sources.searxng_url),
        );
        check_str_field(
            "CASTOR_BRAVE_API_KEY",
            "brave_api_key",
            "env-bk",
            "file-bk",
            |l| (l.config.brave_api_key.clone(), l.sources.brave_api_key),
        );
    }

    #[test]
    fn precedence_max_context() {
        let l = load_case(
            &[("CASTOR_MAX_CONTEXT", "4096")],
            Some(r#"{"max_context":8192}"#),
        );
        assert_eq!(
            (l.config.max_context, l.sources.max_context),
            (Some(4096), Source::Env)
        );
        let l = load_case(&[], Some(r#"{"max_context":8192}"#));
        assert_eq!(
            (l.config.max_context, l.sources.max_context),
            (Some(8192), Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (l.config.max_context, l.sources.max_context),
            (None, Source::Default)
        );
    }

    #[test]
    fn precedence_max_concurrent_tasks() {
        let l = load_case(
            &[("CASTOR_MAX_CONCURRENT_TASKS", "5")],
            Some(r#"{"max_concurrent_tasks":3}"#),
        );
        assert_eq!(
            (
                l.config.max_concurrent_tasks,
                l.sources.max_concurrent_tasks
            ),
            (5, Source::Env)
        );
        let l = load_case(&[], Some(r#"{"max_concurrent_tasks":3}"#));
        assert_eq!(
            (
                l.config.max_concurrent_tasks,
                l.sources.max_concurrent_tasks
            ),
            (3, Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (
                l.config.max_concurrent_tasks,
                l.sources.max_concurrent_tasks
            ),
            (DEFAULT_MAX_CONCURRENT_TASKS, Source::Default)
        );
    }

    #[test]
    fn precedence_tool_prefix() {
        let l = load_case(
            &[("CASTOR_TOOL_PREFIX", "envp")],
            Some(r#"{"tool_prefix":"filep"}"#),
        );
        assert_eq!(
            (l.config.tool_prefix.as_str(), l.sources.tool_prefix),
            ("envp", Source::Env)
        );
        let l = load_case(&[], Some(r#"{"tool_prefix":"filep"}"#));
        assert_eq!(
            (l.config.tool_prefix.as_str(), l.sources.tool_prefix),
            ("filep", Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (l.config.tool_prefix.as_str(), l.sources.tool_prefix),
            ("castor", Source::Default)
        );
    }

    #[test]
    fn precedence_ports() {
        let l = load_case(
            &[
                ("CASTOR_PORT_ENGINE", "1111"),
                ("CASTOR_PORT_STATUS", "2222"),
            ],
            Some(r#"{"ports":{"engine":100,"status":200}}"#),
        );
        assert_eq!(
            (l.config.ports.engine, l.sources.port_engine),
            (1111, Source::Env)
        );
        assert_eq!(
            (l.config.ports.status, l.sources.port_status),
            (2222, Source::Env)
        );
        let l = load_case(&[], None);
        assert_eq!(l.config.ports, Ports::default());
        assert_eq!(l.sources.port_engine, Source::Default);
        assert_eq!(l.sources.port_status, Source::Default);
    }

    #[test]
    fn precedence_state_dir() {
        let l = load_case(&[("CASTOR_STATE_DIR", "/tmp/castor-x")], None);
        assert_eq!(l.config.state_dir, PathBuf::from("/tmp/castor-x"));
        assert_eq!(l.sources.state_dir, Source::Env);
    }

    #[test]
    fn partial_file_merges_over_defaults() {
        let l = load_case(&[], Some(r#"{"model":"m","ports":{"status":1234}}"#));
        assert_eq!(
            (l.config.model.as_deref(), l.sources.model),
            (Some("m"), Source::File)
        );
        assert_eq!(
            (l.config.ports.status, l.sources.port_status),
            (1234, Source::File)
        );
        // unspecified port falls back to the built-in default
        assert_eq!(
            (l.config.ports.engine, l.sources.port_engine),
            (18020, Source::Default)
        );
        // other defaults: concurrency is N=1, `max_context` is delegated to
        // discovery (None), and `base_url` is the default endpoint.
        assert_eq!(
            (
                l.config.max_concurrent_tasks,
                l.sources.max_concurrent_tasks
            ),
            (DEFAULT_MAX_CONCURRENT_TASKS, Source::Default)
        );
        assert_eq!(
            (l.config.tool_prefix.as_str(), l.sources.tool_prefix),
            ("castor", Source::Default)
        );
        assert_eq!(
            (l.config.max_context, l.sources.max_context),
            (None, Source::Default)
        );
        assert_eq!(
            (l.config.base_url.as_deref(), l.sources.base_url),
            (Some(DEFAULT_BASE_URL), Source::Default)
        );
    }

    #[test]
    fn invalid_json_fails_fast() {
        let (dir, _guard) = tmp_dir();
        std::fs::write(dir.join("config.json"), "{ not json !").unwrap();
        let err = load_with_env(&[("CASTOR_STATE_DIR", &dir.display().to_string())]).unwrap_err();
        match &err {
            ConfigError::Parse { path, .. } => {
                assert_eq!(*path, dir.join("config.json"));
                let msg = err.to_string();
                assert!(msg.contains("invalid JSON"), "{msg}");
                assert!(msg.contains("config.json"), "{msg}");
            }
            other => panic!("expected Parse error, got {other:?}"),
        }
    }

    #[test]
    fn unknown_key_in_file_fails() {
        let (dir, _guard) = tmp_dir();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model":"m","model_alias":"x"}"#,
        )
        .unwrap();
        let err = load_with_env(&[("CASTOR_STATE_DIR", &dir.display().to_string())]).unwrap_err();
        match &err {
            ConfigError::Parse { .. } => {}
            other => panic!("expected Parse error for unknown key, got {other:?}"),
        }
    }

    #[test]
    fn profile_keys_in_file_fail() {
        // The single-config schema has no profiles: any profile-shaped key is
        // rejected fail-fast by `deny_unknown_fields`.
        let (dir, _guard) = tmp_dir();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model":"m","profile":"turbo"}"#,
        )
        .unwrap();
        let err = load_with_env(&[("CASTOR_STATE_DIR", &dir.display().to_string())]).unwrap_err();
        match &err {
            ConfigError::Parse { source, .. } => {
                assert!(source.to_string().contains("profile"), "{source}");
            }
            other => panic!("expected Parse error for profile key, got {other:?}"),
        }
        let (dir, _guard) = tmp_dir();
        std::fs::write(
            dir.join("config.json"),
            r#"{"profiles":{"turbo":{"model":"t"}}}"#,
        )
        .unwrap();
        let err = load_with_env(&[("CASTOR_STATE_DIR", &dir.display().to_string())]).unwrap_err();
        match &err {
            ConfigError::Parse { source, .. } => {
                assert!(source.to_string().contains("profiles"), "{source}");
            }
            other => panic!("expected Parse error for profiles key, got {other:?}"),
        }
    }

    #[test]
    fn engine_type_key_in_file_fails() {
        // The engine is backend-agnostic OpenAI-compatible: `engine_type` is
        // not a config key and is rejected fail-fast.
        let (dir, _guard) = tmp_dir();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model":"m","engine_type":"vllm"}"#,
        )
        .unwrap();
        let err = load_with_env(&[("CASTOR_STATE_DIR", &dir.display().to_string())]).unwrap_err();
        match &err {
            ConfigError::Parse { source, .. } => {
                assert!(source.to_string().contains("engine_type"), "{source}");
            }
            other => panic!("expected Parse error for engine_type key, got {other:?}"),
        }
    }

    #[test]
    fn invalid_env_number_fails() {
        let (dir, _guard) = tmp_dir();
        let err = load_with_env(&[
            ("CASTOR_STATE_DIR", &dir.display().to_string()),
            ("CASTOR_MAX_CONTEXT", "not-a-number"),
        ])
        .unwrap_err();
        match err {
            ConfigError::InvalidValue { key, value, .. } => {
                assert_eq!(key, "CASTOR_MAX_CONTEXT");
                assert_eq!(value, "not-a-number");
            }
            other => panic!("expected InvalidValue, got {other:?}"),
        }
    }

    #[test]
    fn dgi_reject_margin_precedence() {
        // env > file > default.
        let l = load_case(
            &[("CASTOR_DGI_REJECT_MARGIN", "2.25")],
            Some(r#"{"dgi_reject_margin": 1.25}"#),
        );
        assert_eq!(
            (l.config.dgi_reject_margin, l.sources.dgi_reject_margin),
            (2.25, Source::Env)
        );
        let l = load_case(&[], Some(r#"{"dgi_reject_margin": 1.25}"#));
        assert_eq!(
            (l.config.dgi_reject_margin, l.sources.dgi_reject_margin),
            (1.25, Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (l.config.dgi_reject_margin, l.sources.dgi_reject_margin),
            (2.5, Source::Default)
        );
        let (dir, _guard) = tmp_dir();
        let err = load_with_env(&[
            ("CASTOR_STATE_DIR", &dir.display().to_string()),
            ("CASTOR_DGI_REJECT_MARGIN", "not-a-float"),
        ])
        .unwrap_err();
        match err {
            ConfigError::InvalidValue { key, .. } => {
                assert_eq!(key, "CASTOR_DGI_REJECT_MARGIN");
            }
            other => panic!("expected InvalidValue, got {other:?}"),
        }
    }

    #[test]
    fn dgi_bypass_warm_session_precedence() {
        let l = load_case(
            &[("CASTOR_DGI_BYPASS_WARM_SESSION", "false")],
            Some(r#"{"dgi_bypass_warm_session": true}"#),
        );
        assert_eq!(
            (
                l.config.dgi_bypass_warm_session,
                l.sources.dgi_bypass_warm_session
            ),
            (false, Source::Env)
        );
        let l = load_case(&[], Some(r#"{"dgi_bypass_warm_session": false}"#));
        assert_eq!(
            (
                l.config.dgi_bypass_warm_session,
                l.sources.dgi_bypass_warm_session
            ),
            (false, Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (
                l.config.dgi_bypass_warm_session,
                l.sources.dgi_bypass_warm_session
            ),
            (true, Source::Default)
        );
        let (dir, _guard) = tmp_dir();
        let err = load_with_env(&[
            ("CASTOR_STATE_DIR", &dir.display().to_string()),
            ("CASTOR_DGI_BYPASS_WARM_SESSION", "banana"),
        ])
        .unwrap_err();
        match err {
            ConfigError::InvalidValue { key, .. } => {
                assert_eq!(key, "CASTOR_DGI_BYPASS_WARM_SESSION");
            }
            other => panic!("expected InvalidValue, got {other:?}"),
        }
    }

    #[test]
    fn dgi_enabled_precedence() {
        let l = load_case(
            &[("CASTOR_DGI_ENABLED", "false")],
            Some(r#"{"dgi_enabled": true}"#),
        );
        assert_eq!(
            (l.config.dgi_enabled, l.sources.dgi_enabled),
            (false, Source::Env)
        );
        let l = load_case(&[], Some(r#"{"dgi_enabled": false}"#));
        assert_eq!(
            (l.config.dgi_enabled, l.sources.dgi_enabled),
            (false, Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (l.config.dgi_enabled, l.sources.dgi_enabled),
            (true, Source::Default)
        );
    }

    #[test]
    fn dgi_reasoning_effort_precedence() {
        let l = load_case(
            &[("CASTOR_DGI_REASONING_EFFORT", "high")],
            Some(r#"{"dgi_reasoning_effort": "medium"}"#),
        );
        assert_eq!(
            (
                l.config.dgi_reasoning_effort.as_str(),
                l.sources.dgi_reasoning_effort
            ),
            ("high", Source::Env)
        );
        let l = load_case(&[], Some(r#"{"dgi_reasoning_effort": "medium"}"#));
        assert_eq!(
            (
                l.config.dgi_reasoning_effort.as_str(),
                l.sources.dgi_reasoning_effort
            ),
            ("medium", Source::File)
        );
        // Default is "none": the DGI probe is a single-forward-pass 1-token
        // logit classifier, so zero-thinking classification is calibrated.
        let l = load_case(&[], None);
        assert_eq!(
            (
                l.config.dgi_reasoning_effort.as_str(),
                l.sources.dgi_reasoning_effort
            ),
            ("none", Source::Default)
        );
    }

    #[test]
    fn reasoning_effort_defaults_high_with_env_and_file_override() {
        // Default: the explicit agentic tier `high`, sourced as Default.
        let l = load_case(&[], None);
        assert_eq!(
            (
                l.config.reasoning_effort.as_str(),
                l.sources.reasoning_effort
            ),
            ("high", Source::Default)
        );
        // Env wins over file and default.
        let l = load_case(
            &[("CASTOR_REASONING_EFFORT", "xhigh")],
            Some(r#"{"reasoning_effort": "medium"}"#),
        );
        assert_eq!(
            (
                l.config.reasoning_effort.as_str(),
                l.sources.reasoning_effort
            ),
            ("xhigh", Source::Env)
        );
        // File wins over default; the DGI probe tier stays separate at `none`.
        let l = load_case(&[], Some(r#"{"reasoning_effort": "low"}"#));
        assert_eq!(
            (
                l.config.reasoning_effort.as_str(),
                l.sources.reasoning_effort
            ),
            ("low", Source::File)
        );
        assert_eq!(l.config.dgi_reasoning_effort, "none");
    }

    #[test]
    fn dgi_timeout_secs_precedence() {
        let l = load_case(
            &[("CASTOR_DGI_TIMEOUT_SECS", "60")],
            Some(r#"{"dgi_timeout_secs": 45}"#),
        );
        assert_eq!(
            (l.config.dgi_timeout_secs, l.sources.dgi_timeout_secs),
            (60, Source::Env)
        );
        let l = load_case(&[], Some(r#"{"dgi_timeout_secs": 45}"#));
        assert_eq!(
            (l.config.dgi_timeout_secs, l.sources.dgi_timeout_secs),
            (45, Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (l.config.dgi_timeout_secs, l.sources.dgi_timeout_secs),
            (30, Source::Default)
        );
    }

    #[test]
    fn dgi_fail_open_precedence() {
        let l = load_case(
            &[("CASTOR_DGI_FAIL_OPEN", "true")],
            Some(r#"{"dgi_fail_open": false}"#),
        );
        assert_eq!(
            (l.config.dgi_fail_open, l.sources.dgi_fail_open),
            (true, Source::Env)
        );
        let l = load_case(&[], Some(r#"{"dgi_fail_open": true}"#));
        assert_eq!(
            (l.config.dgi_fail_open, l.sources.dgi_fail_open),
            (true, Source::File)
        );
        let l = load_case(&[], None);
        assert_eq!(
            (l.config.dgi_fail_open, l.sources.dgi_fail_open),
            (false, Source::Default)
        );
    }

    #[test]
    fn dgi_kns_rendered_in_format_loaded() {
        let l = load_case(&[], None);
        let out = crate::config::format_loaded(&l);
        for key in [
            "dgi_enabled",
            "dgi_reject_margin",
            "dgi_bypass_warm_session",
            "dgi_reasoning_effort",
            "dgi_timeout_secs",
            "dgi_fail_open",
        ] {
            assert!(
                out.contains(key),
                "format_loaded must render {key}, got:\n{out}"
            );
        }
    }

    #[test]
    fn reasoning_tag_defaults_and_env_override() {
        // Defaults: the reserved reasoning delimiters, built via `concat!` so
        // the raw byte sequence never sits in source.
        let l = load_case(&[], None);
        assert_eq!(l.config.reasoning_open_tag, concat!("<th", "ink>"));
        assert_eq!(l.config.reasoning_close_tag, concat!("</th", "ink>"));
        assert_eq!(l.sources.reasoning_open_tag, Source::Default);
        assert_eq!(l.sources.reasoning_close_tag, Source::Default);

        // Env override: a provider-specific delimiter pair flows through.
        let l = load_case(
            &[
                ("CASTOR_REASONING_OPEN_TAG", "<reasoning>"),
                ("CASTOR_REASONING_CLOSE_TAG", "</reasoning>"),
            ],
            None,
        );
        assert_eq!(
            (l.config.reasoning_open_tag, l.sources.reasoning_open_tag),
            ("<reasoning>".to_string(), Source::Env)
        );
        assert_eq!(
            (l.config.reasoning_close_tag, l.sources.reasoning_close_tag),
            ("</reasoning>".to_string(), Source::Env)
        );
    }

    #[test]
    fn api_key_never_printed() {
        let l = load_case(
            &[("CASTOR_API_KEY", "sk-env-secret")],
            Some(r#"{"api_key":"sk-file-secret","brave_api_key":"bkey-file"}"#),
        );
        let text = format_loaded(&l);
        assert!(text.contains("***"), "{text}");
        assert!(!text.contains("sk-env-secret"), "{text}");
        assert!(!text.contains("sk-file-secret"), "{text}");
        assert!(!text.contains("bkey-file"), "{text}");
    }

    #[test]
    fn default_state_dir_under_home() {
        let d = default_state_dir();
        assert!(d.to_string_lossy().ends_with(".castor"), "got {d:?}");
    }

    #[test]
    fn file_config_with_utf8_bom() {
        let bom_json = format!("\u{feff}{}", r#"{"model":"bom-test"}"#);
        let l = load_case(&[], Some(&bom_json));
        assert_eq!(l.config.model.as_deref(), Some("bom-test"));
        assert_eq!(l.sources.model, Source::File);
    }

    #[test]
    fn v2_defaults_for_local_era() {
        // The out-of-the-box config (no file, no env): concurrency 1, the
        // default `base_url`, engine/model/context
        // left to dynamic discovery, and `launch_command` / `stop_command`
        // unset (Castor connects to an already-running server; it never
        // invents a fallback launcher).
        let l = load_case(&[], None);
        assert_eq!(
            (
                l.config.max_concurrent_tasks,
                l.sources.max_concurrent_tasks
            ),
            (1, Source::Default)
        );
        assert_eq!(
            (l.config.model.as_deref(), l.sources.model),
            (None, Source::Default)
        );
        assert_eq!(
            (l.config.max_context, l.sources.max_context),
            (None, Source::Default)
        );
        assert_eq!(
            (l.config.base_url.as_deref(), l.sources.base_url),
            (Some(DEFAULT_BASE_URL), Source::Default)
        );
        assert_eq!(
            (l.config.launch_command.as_deref(), l.sources.launch_command),
            (None, Source::Default)
        );
        assert_eq!(
            (l.config.stop_command.as_deref(), l.sources.stop_command),
            (None, Source::Default)
        );
        assert_eq!(
            (l.config.extra_body, l.sources.extra_body),
            (None, Source::Default)
        );
    }

    #[test]
    fn tool_spill_bytes_defaults_to_16kib() {
        // The coupled spill default: 16 KiB keeps every `read_file` output
        // (capped at `tools::fs::MAX_TOTAL_READ_BYTES`, 12 KiB) below the
        // spill threshold — the zero-spill read invariant.
        let l = load_case(&[], None);
        assert_eq!(l.config.tool_spill_bytes, 16_384);
        assert_eq!(l.sources.tool_spill_bytes, Source::Default);
        // Env override still wins.
        let l = load_case(&[("CASTOR_TOOL_SPILL_BYTES", "4096")], None);
        assert_eq!(l.config.tool_spill_bytes, 4096);
        assert_eq!(l.sources.tool_spill_bytes, Source::Env);
    }

    #[test]
    fn base_url_tracks_custom_engine_port_when_unset() {
        let l = load_case(&[("CASTOR_PORT_ENGINE", "19090")], None);
        assert_eq!(l.config.ports.engine, 19090);
        assert_eq!(
            l.config.base_url.as_deref(),
            Some("http://127.0.0.1:19090/v1")
        );
        assert_eq!(l.sources.base_url, Source::Default);
    }

    #[test]
    fn per_os_commands_load_from_file_and_resolve_by_platform() {
        let l = load_case(
            &[],
            Some(
                r#"{
                "launch_command": "generic",
                "stop_command": "generic-stop",
                "launch_command_windows": "cmd /c win.bat",
                "launch_command_linux": "bash start.sh",
                "stop_command_linux": "bash stop.sh"
            }"#,
            ),
        );
        assert_eq!(l.config.launch_command.as_deref(), Some("generic"));
        assert_eq!(
            l.config.launch_command_linux.as_deref(),
            Some("bash start.sh")
        );
        assert_eq!(l.config.stop_command_linux.as_deref(), Some("bash stop.sh"));
        #[cfg(target_os = "linux")]
        assert_eq!(l.config.effective_launch_command(), Some("bash start.sh"));
        #[cfg(target_os = "linux")]
        // The linux stop override is present in this file (`stop_command_linux`).
        assert_eq!(l.config.effective_stop_command(), Some("bash stop.sh"));
        #[cfg(target_os = "windows")]
        assert_eq!(l.config.effective_launch_command(), Some("cmd /c win.bat"));
        #[cfg(target_os = "windows")]
        assert_eq!(l.config.effective_stop_command(), Some("generic-stop"));
    }

    #[test]
    fn per_os_commands_absent_fall_back_to_generic() {
        let l = load_case(&[], None);
        assert_eq!(l.config.effective_launch_command(), None);
        assert_eq!(l.config.effective_stop_command(), None);
        let l = load_case(&[("CASTOR_LAUNCH_COMMAND", "env-cmd")], None);
        assert_eq!(l.config.effective_launch_command(), Some("env-cmd"));
    }

    /// Load with env pairs plus optional user/auto `config.json` layers.
    fn load_case3(
        env: &[(&str, &str)],
        file_json: Option<&str>,
        auto_json: Option<&str>,
    ) -> LoadedConfig {
        let (dir, _guard) = tmp_dir();
        if let Some(json) = file_json {
            std::fs::write(dir.join("config.json"), json).unwrap();
        }
        if let Some(json) = auto_json {
            std::fs::write(dir.join("auto_config.json"), json).unwrap();
        }
        let mut env: Vec<(String, String)> = env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        if !env.iter().any(|(k, _)| k == "CASTOR_STATE_DIR") {
            env.push(("CASTOR_STATE_DIR".to_string(), dir.display().to_string()));
        }
        load_with(move |k: &str| env.iter().find(|(ek, _)| ek == k).map(|(_, v)| v.clone()))
            .unwrap()
    }

    /// The full four-tier precedence chain on one knob:
    /// env > user file > auto file > default.
    #[test]
    fn four_tier_precedence_per_knob() {
        // Default tier.
        let l = load_case3(&[], None, None);
        assert_eq!(l.config.bash_timeout_ms, 30_000);
        assert_eq!(l.sources.bash_timeout_ms, Source::Default);
        // Auto tier beats the default.
        let l = load_case3(&[], None, Some("{\"bash_timeout_ms\": 1111}"));
        assert_eq!(l.config.bash_timeout_ms, 1111);
        assert_eq!(l.sources.bash_timeout_ms, Source::Auto);
        // User file beats auto.
        let l = load_case3(
            &[],
            Some("{\"bash_timeout_ms\": 2222}"),
            Some("{\"bash_timeout_ms\": 1111}"),
        );
        assert_eq!(l.config.bash_timeout_ms, 2222);
        assert_eq!(l.sources.bash_timeout_ms, Source::File);
        // Env beats everything.
        let l = load_case3(
            &[("CASTOR_BASH_TIMEOUT_MS", "3333")],
            Some("{\"bash_timeout_ms\": 2222}"),
            Some("{\"bash_timeout_ms\": 1111}"),
        );
        assert_eq!(l.config.bash_timeout_ms, 3333);
        assert_eq!(l.sources.bash_timeout_ms, Source::Env);
    }

    /// Every previously file-blind knob now resolves through all four tiers.
    #[test]
    fn runtime_tuning_knobs_resolve_across_layers() {
        let l = load_case3(
            &[],
            None,
            Some(concat!(
                "{",
                "\"turn_timeout_secs\": 111,",
                "\"max_turn_reasoning_tokens\": 2222,",
                "\"tool_spill_bytes\": 3333,",
                "\"workspace_skeleton_prefix\": false,",
                "\"dgi_admit_cache_size\": 4444,",
                "\"bash_timeout_ms\": 5555,",
                "\"bash_bg_promote_on_timeout\": false,",
                "\"bash_bg_finish_nudges\": 4,",
                "\"ast_gate_mode\": \"off\",",
                "\"cpg_cache_enabled\": false,",
                "\"compaction_precompute_lead_tokens\": 6666,",
                "\"compaction_tail_share\": 0.9,",
                "\"web_search_timeout_secs\": 7,",
                "\"session_archive_after_days\": 8,",
                "\"session_compression_level\": 3",
                "}"
            )),
        );
        assert_eq!(l.sources.turn_timeout_secs, Source::Auto);
        assert_eq!(l.config.turn_timeout_secs, 111);
        assert_eq!(l.config.max_turn_reasoning_tokens, 2222);
        assert_eq!(l.config.tool_spill_bytes, 3333);
        assert!(!l.config.workspace_skeleton_prefix);
        assert_eq!(l.config.dgi_admit_cache_size, 4444);
        assert_eq!(l.config.bash_timeout_ms, 5555);
        assert!(!l.config.bash_bg_promote_on_timeout);
        assert_eq!(l.config.bash_bg_finish_nudges, 4);
        assert_eq!(l.config.ast_gate_mode, AstGateMode::Off);
        assert!(!l.config.cpg_cache_enabled);
        assert_eq!(l.config.compaction_precompute_lead_tokens, 6666);
        assert!((l.config.compaction_tail_share - 0.9).abs() < f32::EPSILON);
        assert_eq!(l.config.web_search_timeout_secs, 7);
        assert_eq!(l.config.session_archive_after_days, 8);
        assert_eq!(l.config.session_compression_level, 3);
    }

    /// Built-in defaults for every new and re-layered knob.
    #[test]
    fn defaults_for_runtime_tuning_knobs() {
        let l = load_case3(&[], None, None);
        assert_eq!(l.config.turn_timeout_secs, 600);
        assert_eq!(l.config.max_turn_reasoning_tokens, 32768);
        assert_eq!(l.config.tool_spill_bytes, 16_384);
        assert!(l.config.workspace_skeleton_prefix);
        assert_eq!(l.config.dgi_admit_cache_size, 256);
        assert_eq!(l.config.bash_timeout_ms, 30_000);
        assert!(l.config.bash_bg_promote_on_timeout);
        assert_eq!(l.config.bash_bg_finish_nudges, 3);
        assert_eq!(l.config.ast_gate_mode, AstGateMode::SpanWorsening);
        assert!(l.config.cpg_cache_enabled);
        assert_eq!(l.config.compaction_precompute_lead_tokens, 60_000);
        assert!((l.config.compaction_tail_share - 0.4).abs() < f32::EPSILON);
        assert_eq!(l.config.web_search_timeout_secs, 10);
        assert_eq!(l.config.session_archive_after_days, 7);
        assert_eq!(l.config.session_compression_level, 19);
        assert_eq!(l.config.max_concurrent_tasks, 1);
    }

    /// The optional-knob tiers: env > user file > auto file > unset default.
    #[test]
    fn optional_knobs_honour_auto_layer() {
        let l = load_case3(&[], None, Some("{\"model\": \"auto-model\"}"));
        assert_eq!(l.config.model.as_deref(), Some("auto-model"));
        assert_eq!(l.sources.model, Source::Auto);
        let l = load_case3(
            &[],
            Some("{\"model\": \"file-model\"}"),
            Some("{\"model\": \"auto-model\"}"),
        );
        assert_eq!(l.config.model.as_deref(), Some("file-model"));
        assert_eq!(l.sources.model, Source::File);
        let l = load_case3(
            &[("CASTOR_MODEL", "env-model")],
            None,
            Some("{\"model\": \"auto-model\"}"),
        );
        assert_eq!(l.config.model.as_deref(), Some("env-model"));
        assert_eq!(l.sources.model, Source::Env);
        // Ports carry the auto layer too.
        let l = load_case3(&[], None, Some("{\"ports\": {\"engine\": 19090}}"));
        assert_eq!(l.config.ports.engine, 19090);
        assert_eq!(l.sources.port_engine, Source::Auto);
    }

    /// An unknown key inside `auto_config.json` fails fast, exactly like
    /// the user file.
    #[test]
    fn unknown_key_in_auto_file_fails() {
        let (dir, _guard) = tmp_dir();
        std::fs::write(dir.join("auto_config.json"), "{\"nope\": 1}").unwrap();
        let err = load_with(|k| (k == "CASTOR_STATE_DIR").then(|| dir.display().to_string()))
            .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }), "{err:?}");
    }

    /// `format_json` renders values with provenance and redacts secrets.
    #[test]
    fn format_json_carries_provenance_and_redacts_secrets() {
        let (dir, _guard) = tmp_dir();
        std::fs::write(
            dir.join("config.json"),
            "{\"model\": \"m-file\", \"api_key\": \"sk-secret\"}",
        )
        .unwrap();
        let loaded =
            load_with(|k| (k == "CASTOR_STATE_DIR").then(|| dir.display().to_string())).unwrap();
        let json = format_json(&loaded);
        assert_eq!(json["model"]["value"], serde_json::json!("m-file"));
        assert_eq!(json["model"]["source"], serde_json::json!("file"));
        assert_eq!(
            json["bash_timeout_ms"]["source"],
            serde_json::json!("default")
        );
        assert_eq!(json["api_key"]["value"], serde_json::json!("***"));
        assert!(config_get("no_such_key").is_err());
    }

    /// `parse_config_value` validates and normalizes every key family.
    #[test]
    fn parse_config_value_validates_per_key() {
        assert_eq!(
            parse_config_value("bash_timeout_ms", "45000").unwrap(),
            serde_json::json!(45000)
        );
        assert_eq!(
            parse_config_value("dgi_enabled", "yes").unwrap(),
            serde_json::json!(true)
        );
        assert_eq!(
            parse_config_value("ast_gate_mode", "off").unwrap(),
            serde_json::json!("off")
        );
        assert_eq!(
            parse_config_value("extra_body", "{\"a\": 1}").unwrap(),
            serde_json::json!({"a": 1})
        );
        assert!(parse_config_value("bash_timeout_ms", "not-a-number").is_err());
        assert!(parse_config_value("ast_gate_mode", "loud").is_err());
        assert!(parse_config_value("extra_body", "[1,2]").is_err());
        assert!(parse_config_value("no_such_key", "1").is_err());
    }

    /// `max_context` is typed `u32` on the struct: out-of-range values are
    /// rejected at the boundary instead of overflowing the `Option<u32>`.
    #[test]
    fn parse_config_value_max_context_is_u32() {
        assert_eq!(
            parse_config_value("max_context", "262144").unwrap(),
            serde_json::json!(262144)
        );
        assert!(parse_config_value("max_context", "4294967296").is_err());
        assert!(parse_config_value("max_context", "-1").is_err());
    }

    /// Float knobs reject non-finite values; `compaction_tail_share` is
    /// further bounded to the admission band the swap logic assumes.
    #[test]
    fn parse_config_value_float_bounds() {
        assert!(parse_config_value("dgi_reject_margin", "NaN").is_err());
        assert!(parse_config_value("dgi_reject_margin", "inf").is_err());
        assert!(parse_config_value("compaction_tail_share", "nan").is_err());
        assert!(parse_config_value("compaction_tail_share", "Infinity").is_err());
        assert!(parse_config_value("compaction_tail_share", "0.01").is_err());
        assert!(parse_config_value("compaction_tail_share", "0.95").is_err());
        assert_eq!(
            parse_config_value("compaction_tail_share", "0.4").unwrap(),
            serde_json::json!(0.4)
        );
        assert_eq!(
            parse_config_value("compaction_tail_share", "0.9").unwrap(),
            serde_json::json!(0.9)
        );
    }

    /// `config_get` indexes the nested provenance envelope: the dotted port
    /// keys read `ports.value.<leaf>.value`, not a literal `ports.<key>`.
    /// Driven through a shared process-env lock: `config_get` loads from the
    /// real environment, and the same lock serializes every `CASTOR_STATE_DIR`
    /// pin in `cli::tests` against this one, so no two tests ever observe
    /// each other's state dir.
    #[test]
    fn config_get_dotted_port_keys_index_the_leaf() {
        let (dir, _guard_dir) = tmp_dir();
        std::fs::write(dir.join("config.json"), "{\"ports\": {\"engine\": 19091}}").unwrap();
        let _lock = ENV_LOCK.blocking_lock();
        // SAFETY: the shared lock serializes every env mutation across the
        // crate's test suites, so no concurrent test observes the pin.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
        let (engine, src) = config_get("ports.engine").unwrap();
        assert_eq!(engine, serde_json::json!(19091));
        assert_eq!(src, Source::File);
        // `ports.status` keeps the default when not overridden.
        let (status, _) = config_get("ports.status").unwrap();
        assert!(
            status.is_u64(),
            "status must resolve to the default port number"
        );
        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
    }

    #[test]
    fn parse_config_value_session_compression_level_is_bounded() {
        assert_eq!(
            parse_config_value("session_compression_level", "1").unwrap(),
            serde_json::json!(1)
        );
        assert_eq!(
            parse_config_value("session_compression_level", "22").unwrap(),
            serde_json::json!(22)
        );
        assert!(parse_config_value("session_compression_level", "0").is_err());
        assert!(parse_config_value("session_compression_level", "99").is_err());
        assert!(parse_config_value("session_compression_level", "-1").is_err());
    }

    /// `config_get` resolves the read-only `state_dir` leaf: every field
    /// `format_json` renders is gettable, and `state_dir` reports its own
    /// provenance rather than failing as an unknown key.
    #[test]
    fn config_get_state_dir_is_a_readable_leaf() {
        let (dir, _guard) = tmp_dir();
        let loaded =
            load_with(|k| (k == "CASTOR_STATE_DIR").then(|| dir.display().to_string())).unwrap();
        let json = format_json(&loaded);
        assert_eq!(
            json["state_dir"]["value"],
            serde_json::json!(dir.display().to_string())
        );
        assert_eq!(json["state_dir"]["source"], serde_json::json!("env"));
    }

    /// The `ports` envelope carries no outer `source`: the engine and status
    /// ports resolve independently, so only the leaf-level `source` fields
    /// claim provenance.
    #[test]
    fn ports_envelope_has_no_outer_source() {
        let (dir, _guard) = tmp_dir();
        let loaded =
            load_with(|k| (k == "CASTOR_STATE_DIR").then(|| dir.display().to_string())).unwrap();
        let json = format_json(&loaded);
        assert!(json["ports"].get("source").is_none());
        assert_eq!(
            json["ports"]["value"]["engine"]["source"],
            serde_json::json!("default")
        );
        assert_eq!(
            json["ports"]["value"]["status"]["source"],
            serde_json::json!("default")
        );
    }

    /// The seven sandbox knobs resolve through all four tiers, render in
    /// both config surfaces, validate at the boundary, and round-trip
    /// through set/unset.
    #[test]
    fn sandbox_knobs_precedence_and_defaults() {
        // Defaults: Standard level, unset overrides, empty lists.
        let l = load_case3(&[], None, None);
        assert_eq!(l.config.sandbox_level, SandboxLevel::Standard);
        assert_eq!(l.sources.sandbox_level, Source::Default);
        assert_eq!(l.config.sandbox_allow_network, None);
        assert_eq!(l.sources.sandbox_allow_network, Source::Default);
        assert_eq!(l.config.sandbox_allow_ssh, None);
        assert_eq!(l.config.sandbox_fail_closed, None);
        assert!(l.config.sandbox_extra_read_paths.is_empty());
        assert!(l.config.sandbox_extra_write_paths.is_empty());
        assert!(l.config.sandbox_env_passthrough.is_empty());

        // File layer.
        let file_json = r#"{
            "sandbox_level": "strict",
            "sandbox_allow_network": true,
            "sandbox_allow_ssh": false,
            "sandbox_extra_read_paths": ["/data/shared"],
            "sandbox_extra_write_paths": ["/var/tmp/out"],
            "sandbox_env_passthrough": ["GH_TOKEN", "http_proxy"],
            "sandbox_fail_closed": true
        }"#;
        let l = load_case3(&[], Some(file_json), None);
        assert_eq!(l.config.sandbox_level, SandboxLevel::Strict);
        assert_eq!(l.sources.sandbox_level, Source::File);
        assert_eq!(l.config.sandbox_allow_network, Some(true));
        assert_eq!(l.config.sandbox_allow_ssh, Some(false));
        assert_eq!(l.config.sandbox_extra_read_paths, vec!["/data/shared"]);
        assert_eq!(l.config.sandbox_extra_write_paths, vec!["/var/tmp/out"]);
        assert_eq!(
            l.config.sandbox_env_passthrough,
            vec!["GH_TOKEN", "http_proxy"]
        );
        assert_eq!(l.config.sandbox_fail_closed, Some(true));

        // Env layer beats file, comma-separated lists split and trim.
        let l = load_case3(
            &[
                ("CASTOR_SANDBOX_LEVEL", "permissive"),
                ("CASTOR_SANDBOX_ALLOW_NETWORK", "false"),
                ("CASTOR_SANDBOX_ALLOW_SSH", "true"),
                ("CASTOR_SANDBOX_EXTRA_READ_PATHS", " /a , /b,,/c "),
                ("CASTOR_SANDBOX_EXTRA_WRITE_PATHS", "/w"),
                ("CASTOR_SANDBOX_ENV_PASSTHROUGH", "FOO,BAR"),
                ("CASTOR_SANDBOX_FAIL_CLOSED", "false"),
            ],
            Some(file_json),
            None,
        );
        assert_eq!(l.config.sandbox_level, SandboxLevel::Permissive);
        assert_eq!(l.sources.sandbox_level, Source::Env);
        assert_eq!(l.config.sandbox_allow_network, Some(false));
        assert_eq!(l.config.sandbox_allow_ssh, Some(true));
        assert_eq!(l.config.sandbox_extra_read_paths, vec!["/a", "/b", "/c"]);
        assert_eq!(l.sources.sandbox_extra_read_paths, Source::Env);
        assert_eq!(l.config.sandbox_extra_write_paths, vec!["/w"]);
        assert_eq!(l.config.sandbox_env_passthrough, vec!["FOO", "BAR"]);
        assert_eq!(l.config.sandbox_fail_closed, Some(false));

        // Auto layer sits between file and default.
        let l = load_case3(&[], None, Some("{\"sandbox_level\":\"strict\"}"));
        assert_eq!(l.config.sandbox_level, SandboxLevel::Strict);
        assert_eq!(l.sources.sandbox_level, Source::Auto);

        // Invalid values fail fast at both the env and file boundaries.
        let err = load_with_env(&[("CASTOR_SANDBOX_LEVEL", "paranoid")]).unwrap_err();
        assert!(matches!(err, ConfigError::InvalidValue { .. }), "{err:?}");
        let (dir, _guard) = tmp_dir();
        std::fs::write(dir.join("config.json"), "{\"sandbox_level\":\"loud\"}").unwrap();
        let err = load_with(|k| (k == "CASTOR_STATE_DIR").then(|| dir.display().to_string()))
            .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }), "{err:?}");
    }

    /// `SandboxConfig` resolves the effective booleans from the level and
    /// its explicit overrides, both from a live `Config` and from `Default`.
    #[test]
    fn sandbox_config_effective_resolution() {
        let cfg = crate::config::SandboxConfig::default();
        assert_eq!(cfg.level, SandboxLevel::Standard);
        assert!(cfg.effective_allow_network());
        assert!(!cfg.effective_allow_ssh());
        assert!(!cfg.effective_fail_closed());

        let loaded = load_case(&[], None);
        let sc = crate::config::SandboxConfig::from_config(&loaded.config);
        assert!(sc.effective_allow_network());
        assert!(!sc.effective_fail_closed());

        let loaded = load_case(&[("CASTOR_SANDBOX_LEVEL", "strict")], None);
        let sc = crate::config::SandboxConfig::from_config(&loaded.config);
        assert!(!sc.effective_allow_network());
        assert!(!sc.effective_allow_ssh());
        assert!(sc.effective_fail_closed());

        // Explicit overrides beat the level default in both directions.
        let loaded = load_case(
            &[
                ("CASTOR_SANDBOX_LEVEL", "strict"),
                ("CASTOR_SANDBOX_ALLOW_NETWORK", "true"),
                ("CASTOR_SANDBOX_ALLOW_SSH", "true"),
                ("CASTOR_SANDBOX_FAIL_CLOSED", "false"),
            ],
            None,
        );
        let sc = crate::config::SandboxConfig::from_config(&loaded.config);
        assert!(sc.effective_allow_network());
        assert!(sc.effective_allow_ssh());
        assert!(!sc.effective_fail_closed());
    }

    /// The sandbox fields render in `format_loaded` and `format_json` with
    /// per-key provenance, and validate through `parse_config_value`.
    #[test]
    fn sandbox_knobs_render_and_parse() {
        let loaded = load_case3(&[], None, None);
        let text = format_loaded(&loaded);
        assert!(text.contains("sandbox_level"), "{text}");
        // The row renders `name = value [source]` with column padding.
        assert!(
            text.lines().any(|l| l.starts_with("sandbox_level")
                && l.contains("standard")
                && l.contains("[default]")),
            "{text}"
        );
        let json = format_json(&loaded);
        assert_eq!(
            json["sandbox_level"]["value"],
            serde_json::json!("standard")
        );
        assert_eq!(
            json["sandbox_level"]["source"],
            serde_json::json!("default")
        );
        assert!(json["sandbox_allow_network"]["value"].is_null());
        assert_eq!(
            json["sandbox_extra_read_paths"]["value"],
            serde_json::json!([])
        );

        assert_eq!(
            parse_config_value("sandbox_level", "strict").unwrap(),
            serde_json::json!("strict")
        );
        assert!(parse_config_value("sandbox_level", "loud").is_err());
        assert_eq!(
            parse_config_value("sandbox_allow_network", "yes").unwrap(),
            serde_json::json!(true)
        );
        assert_eq!(
            parse_config_value("sandbox_extra_read_paths", " /a , /b ").unwrap(),
            serde_json::json!(["/a", "/b"])
        );

        // Round-trip through the set/unset mutation seam.
        let (dir, _guard) = tmp_dir();
        set_key_in_dir(&dir, "sandbox_level", "permissive").unwrap();
        set_key_in_dir(&dir, "sandbox_env_passthrough", "A,B").unwrap();
        let loaded =
            load_with(|k| (k == "CASTOR_STATE_DIR").then(|| dir.display().to_string())).unwrap();
        assert_eq!(loaded.config.sandbox_level, SandboxLevel::Permissive);
        assert_eq!(loaded.sources.sandbox_level, Source::File);
        assert_eq!(loaded.config.sandbox_env_passthrough, vec!["A", "B"]);
        assert!(unset_key_in_dir(&dir, "sandbox_level").unwrap());
        assert!(!unset_key_in_dir(&dir, "sandbox_level").unwrap());
    }

    /// The isolated-defaults loader masks every `CASTOR_*` override, so the
    /// sandbox knobs land on their built-in defaults even when the dev shell
    /// exports them.
    #[test]
    fn isolated_defaults_carry_sandbox_defaults() {
        let loaded = crate::config::load_isolated_defaults().unwrap();
        let dir = loaded.config.state_dir.clone();
        assert_eq!(loaded.config.sandbox_level, SandboxLevel::Standard);
        assert_eq!(loaded.sources.sandbox_level, Source::Default);
        assert_eq!(loaded.config.sandbox_allow_network, None);
        assert_eq!(loaded.config.sandbox_allow_ssh, None);
        assert_eq!(loaded.config.sandbox_fail_closed, None);
        assert!(loaded.config.sandbox_extra_read_paths.is_empty());
        assert!(loaded.config.sandbox_extra_write_paths.is_empty());
        assert!(loaded.config.sandbox_env_passthrough.is_empty());
        crate::config::remove_isolated_cfg_dir(&dir);
    }

    /// The mutation commands write and remove keys atomically: set validates
    /// then persists, unset removes, and reload observes the change. Driven
    /// through an explicit state dir so the test never touches process env.
    #[test]
    fn config_set_then_unset_round_trips() {
        let (dir, _guard) = tmp_dir();
        let set = |key: &str, value: &str| set_key_in_dir(&dir, key, value);
        let unset = |key: &str| unset_key_in_dir(&dir, key);

        assert!(matches!(
            set("bash_timeout_ms", "not-a-number"),
            Err(ConfigError::InvalidValue { .. })
        ));
        assert!(matches!(
            set("no_such_key", "1"),
            Err(ConfigError::InvalidValue { .. })
        ));
        assert!(matches!(
            set("ast_gate_mode", "loud"),
            Err(ConfigError::InvalidValue { .. })
        ));

        let written = set("bash_timeout_ms", "45000").unwrap();
        assert_eq!(written, serde_json::json!(45000));
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(raw["bash_timeout_ms"], serde_json::json!(45000));

        // ports.engine lands under the nested `ports` object.
        set("ports.engine", "19091").unwrap();
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(raw["ports"]["engine"], serde_json::json!(19091));

        // The written layer reloads through the injectable seam.
        let loaded =
            load_with(|k| (k == "CASTOR_STATE_DIR").then(|| dir.display().to_string())).unwrap();
        assert_eq!(loaded.config.bash_timeout_ms, 45_000);
        assert_eq!(loaded.sources.bash_timeout_ms, Source::File);
        assert_eq!(loaded.config.ports.engine, 19091);

        assert!(unset("bash_timeout_ms").unwrap());
        assert!(!unset("bash_timeout_ms").unwrap());
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        assert!(raw.get("bash_timeout_ms").is_none());
        // The nested port edit survives the unset.
        assert_eq!(raw["ports"]["engine"], serde_json::json!(19091));
    }
}
