//! Configuration loading and management.
//!
//! Precedence (highest first): environment variables (`CASTOR_*`) >
//! `<state_dir>/config.json` (flat top-level keys) > built-in defaults.
//!
//! The state dir is `$CASTOR_STATE_DIR` or `~/.castor`. There are no aliases,
//! no profiles, and no migration: one key per setting, and unknown keys in
//! `config.json` are rejected fail-fast.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

/// The default OpenAI-compatible engine endpoint for the local N=1 era.
const DEFAULT_BASE_URL: &str = "http://127.0.0.1:18020/v1";
/// The default out-of-the-box concurrency (`N=1`).
const DEFAULT_MAX_CONCURRENT_TASKS: u32 = 1;

/// Where a field's effective value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Env,
    File,
    Default,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Env => "env",
            Source::File => "file",
            Source::Default => "default",
        }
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
    /// Default `0.0` — empirically calibrated against the live Strata probe
    /// (`evals/dgi/calibration_results.json`): every ADMIT-class dispatch
    /// scores strictly below -2 log-odds and every anchor clears the threshold
    /// at 0.0, while the old `0.75` hysteresis band only cost recall (false
    /// negatives on genuine monoliths) with zero false-reject benefit.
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
    /// `tool_calls`). Default 16384. `0` disables the token-budget trigger.
    /// Env: `CASTOR_MAX_TURN_REASONING_TOKENS`.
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
    pub dgi_timeout_secs: Source,
    pub dgi_fail_open: Source,
    pub reasoning_open_tag: Source,
    pub reasoning_close_tag: Source,
    pub turn_timeout_secs: Source,
    pub max_turn_reasoning_tokens: Source,
    pub tool_spill_bytes: Source,
    pub workspace_skeleton_prefix: Source,
    pub extra_body: Source,
    pub state_dir: Source,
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
/// defaults; unknown keys are rejected (no aliases, no migration).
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
    dgi_timeout_secs: Option<u64>,
    dgi_fail_open: Option<bool>,
    extra_body: Option<serde_json::Map<String, serde_json::Value>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialPorts {
    pub engine: Option<u16>,
    pub status: Option<u16>,
}

/// Invalidations are exact: any change to a `CASTOR_*` variable, the home
/// directory, or the config file's (mtime, size) reloads from scratch.
#[derive(PartialEq)]
struct ConfigFingerprint {
    env: (std::collections::BTreeMap<String, String>, Option<PathBuf>),
    /// `(mtime_ms, size)` of `<state_dir>/config.json`; `None` when the file
    /// does not exist (its later creation must invalidate the cache).
    file: Option<(u64, u64)>,
}

impl ConfigFingerprint {
    fn capture() -> Self {
        let env = env_fingerprint();
        // Mirror `load_with`'s state-dir resolution exactly: the env override
        // wins, else the home-derived default.
        let state_dir = match env.0.get("CASTOR_STATE_DIR") {
            Some(v) if !v.is_empty() => {
                crate::platform::to_host_path(PathBuf::from(v.clone()))
            }
            _ => default_state_dir(),
        };
        let file = fs_metadata_stamp(&state_dir.join("config.json"));
        Self { env, file }
    }
}

/// `(mtime_ms, size)` of an existing file, or `None` when absent/unreadable.
fn fs_metadata_stamp(path: &std::path::Path) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    Some((mtime, meta.len()))
}

/// Fingerprint of the environment that produced a cached [`LoadedConfig`]:
/// every `CASTOR_*` variable the loader reads, plus the home directory
/// (the default state dir is derived from it). Any difference invalidates.
fn env_fingerprint() -> (std::collections::BTreeMap<String, String>, Option<PathBuf>) {
    let mut vars = std::collections::BTreeMap::new();
    for (key, value) in std::env::vars_os() {
        let Some(key) = key.to_str() else { continue };
        if !key.starts_with("CASTOR_") {
            continue;
        }
        // Non-UTF-8 values still fingerprint via lossy conversion: a change
        // in bytes changes the fingerprint.
        vars.insert(key.to_string(), value.to_string_lossy().into_owned());
    }
    (vars, home_dir())
}

/// Memoization of [`load`]: the parsed config is reused while the config
/// file (mtime + size) and the `CASTOR_*` environment are unchanged. Any
/// mutation — file edit, env override, state-dir swap — misses and reloads.
static LOAD_CACHE: OnceLock<Mutex<Option<(ConfigFingerprint, LoadedConfig)>>> =
    OnceLock::new();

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

/// Load with an injectable env getter (test seam).
pub fn load_with(get_env: impl Fn(&str) -> Option<String>) -> Result<LoadedConfig, ConfigError> {
    let (state_dir, state_dir_src) = match get_env("CASTOR_STATE_DIR") {
        Some(v) if !v.is_empty() => (crate::platform::to_host_path(PathBuf::from(v)), Source::Env),
        _ => (default_state_dir(), Source::Default),
    };

    let file_path = state_dir.join("config.json");
    let file = if file_path.is_file() {
        let raw = std::fs::read_to_string(&file_path).map_err(|e| ConfigError::Read {
            path: file_path.clone(),
            source: e,
        })?;
        let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
        Some(
            serde_json::from_str::<FileConfig>(clean).map_err(|e| ConfigError::Parse {
                path: file_path.clone(),
                source: e,
            })?,
        )
    } else {
        None
    };

    let env_str = |key: &str| -> Option<String> { get_env(key).filter(|v| !v.is_empty()) };
    let env_u32 = |key: &str| -> Result<Option<u32>, ConfigError> {
        match get_env(key) {
            Some(v) if !v.is_empty() => {
                v.parse::<u32>()
                    .map(Some)
                    .map_err(|e| ConfigError::InvalidValue {
                        key: key.to_string(),
                        value: v,
                        reason: e.to_string(),
                    })
            }
            _ => Ok(None),
        }
    };
    let env_u16 = |key: &str| -> Result<Option<u16>, ConfigError> {
        match get_env(key) {
            Some(v) if !v.is_empty() => {
                v.parse::<u16>()
                    .map(Some)
                    .map_err(|e| ConfigError::InvalidValue {
                        key: key.to_string(),
                        value: v,
                        reason: e.to_string(),
                    })
            }
            _ => Ok(None),
        }
    };
    let env_u64 = |key: &str| -> Result<Option<u64>, ConfigError> {
        match get_env(key) {
            Some(v) if !v.is_empty() => {
                v.parse::<u64>()
                    .map(Some)
                    .map_err(|e| ConfigError::InvalidValue {
                        key: key.to_string(),
                        value: v,
                        reason: e.to_string(),
                    })
            }
            _ => Ok(None),
        }
    };
    let env_usize = |key: &str| -> Result<Option<usize>, ConfigError> {
        match get_env(key) {
            Some(v) if !v.is_empty() => {
                v.parse::<usize>()
                    .map(Some)
                    .map_err(|e| ConfigError::InvalidValue {
                        key: key.to_string(),
                        value: v,
                        reason: e.to_string(),
                    })
            }
            _ => Ok(None),
        }
    };
    let env_f64 = |key: &str| -> Result<Option<f64>, ConfigError> {
        match get_env(key) {
            Some(v) if !v.is_empty() => {
                v.parse::<f64>()
                    .map(Some)
                    .map_err(|e| ConfigError::InvalidValue {
                        key: key.to_string(),
                        value: v,
                        reason: e.to_string(),
                    })
            }
            _ => Ok(None),
        }
    };
    let env_bool = |key: &str| -> Result<Option<bool>, ConfigError> {
        match get_env(key) {
            Some(v) if !v.is_empty() => match v.as_str() {
                "1" | "true" | "yes" | "on" => Ok(Some(true)),
                "0" | "false" | "no" | "off" => Ok(Some(false)),
                _ => Err(ConfigError::InvalidValue {
                    key: key.to_string(),
                    value: v,
                    reason: "expected a boolean (0/1, true/false, yes/no, on/off)".into(),
                }),
            },
            _ => Ok(None),
        }
    };

    let env_max_context = env_u32("CASTOR_MAX_CONTEXT")?;
    let env_max_concurrent = env_u32("CASTOR_MAX_CONCURRENT_TASKS")?;
    let env_boot_timeout = env_u64("CASTOR_BOOT_TIMEOUT_SECS")?;
    let env_port_engine = env_u16("CASTOR_PORT_ENGINE")?;
    let env_port_status = env_u16("CASTOR_PORT_STATUS")?;

    let file = file.as_ref();
    let file_ports = file.and_then(|f| f.ports.as_ref());

    let (ports, (src_port_engine, src_port_status)) = {
        let (engine, src_port_engine) =
            pick_u16(env_port_engine, file_ports.and_then(|p| p.engine), 18020);
        let (status, src_port_status) =
            pick_u16(env_port_status, file_ports.and_then(|p| p.status), 18021);
        (Ports { engine, status }, (src_port_engine, src_port_status))
    };

    let (model, src_model) = pick_str(env_str("CASTOR_MODEL"), file.and_then(|f| f.model.clone()));
    // `base_url` tracks the custom `ports.engine` when it was configured
    // without an explicit `base_url`, so the engine is discovered consistently
    // across ports and URLs.
    let default_base_url = if ports.engine != 18020 && ports.engine != 0 {
        format!("http://127.0.0.1:{}/v1", ports.engine)
    } else {
        DEFAULT_BASE_URL.to_string()
    };
    let (base_url, src_base_url) = pick_str_default(
        env_str("CASTOR_BASE_URL"),
        file.and_then(|f| f.base_url.clone()),
        default_base_url,
    );
    let (api_key, src_api_key) = pick_str(
        env_str("CASTOR_API_KEY"),
        file.and_then(|f| f.api_key.clone()),
    );
    // `launch_command` / `stop_command` are optional: they default to `None`
    // and Castor never invents a fallback launcher. With no `launch_command`,
    // Castor connects to an already-running server at `base_url` and surfaces
    // clear errors when it is unreachable.
    let (launch_command, src_launch_command) = pick_str(
        env_str("CASTOR_LAUNCH_COMMAND"),
        file.and_then(|f| f.launch_command.clone()),
    );
    let (stop_command, src_stop_command) = pick_str(
        env_str("CASTOR_STOP_COMMAND"),
        file.and_then(|f| f.stop_command.clone()),
    );
    // Per-OS overrides are file-only: the generic env vars keep highest
    // priority via the generic fields (see `Config::effective_launch_command`).
    let launch_command_windows = file.and_then(|f| f.launch_command_windows.clone());
    let launch_command_linux = file.and_then(|f| f.launch_command_linux.clone());
    let launch_command_macos = file.and_then(|f| f.launch_command_macos.clone());
    let stop_command_windows = file.and_then(|f| f.stop_command_windows.clone());
    let stop_command_linux = file.and_then(|f| f.stop_command_linux.clone());
    let stop_command_macos = file.and_then(|f| f.stop_command_macos.clone());
    let (searxng_url, src_searxng_url) = pick_str(
        env_str("CASTOR_SEARXNG_URL"),
        file.and_then(|f| f.searxng_url.clone()),
    );
    let (brave_api_key, src_brave_api_key) = pick_str(
        env_str("CASTOR_BRAVE_API_KEY"),
        file.and_then(|f| f.brave_api_key.clone()),
    );
    let (max_context, src_max_context) =
        pick_opt_u32(env_max_context, file.and_then(|f| f.max_context));
    // Concurrency defaults to `N=1` for the local era; `max_context` is
    // deliberately left `None` to delegate to dynamic engine discovery.
    let (max_concurrent_tasks, src_max_concurrent_tasks) = pick_u32(
        env_max_concurrent,
        file.and_then(|f| f.max_concurrent_tasks),
        DEFAULT_MAX_CONCURRENT_TASKS,
    );
    let (tool_prefix, src_tool_prefix) = pick_str_default(
        env_str("CASTOR_TOOL_PREFIX"),
        file.and_then(|f| f.tool_prefix.clone()),
        "castor".to_string(),
    );
    let (boot_timeout_secs, src_boot_timeout_secs) = pick_u64(
        env_boot_timeout,
        file.and_then(|f| f.boot_timeout_secs),
        180,
    );
    let (extra_body, src_extra_body) = pick_extra_body(file.and_then(|f| f.extra_body.clone()));

    // DGI tuning knobs: env > config.json > default for every knob.
    let (dgi_enabled, src_dgi_enabled) = pick_bool3(
        env_bool("CASTOR_DGI_ENABLED")?,
        file.and_then(|f| f.dgi_enabled),
        true,
    );
    let (dgi_reject_margin, src_dgi_reject_margin) = pick_f64_3(
        env_f64("CASTOR_DGI_REJECT_MARGIN")?,
        file.and_then(|f| f.dgi_reject_margin),
        0.0,
    );
    let (dgi_bypass_warm_session, src_dgi_bypass_warm_session) = pick_bool3(
        env_bool("CASTOR_DGI_BYPASS_WARM_SESSION")?,
        file.and_then(|f| f.dgi_bypass_warm_session),
        true,
    );
    let (dgi_reasoning_effort, src_dgi_reasoning_effort) = pick_str_default(
        env_str("CASTOR_DGI_REASONING_EFFORT"),
        file.and_then(|f| f.dgi_reasoning_effort.clone()),
        "none".to_string(),
    );
    let (dgi_timeout_secs, src_dgi_timeout_secs) = pick_u64(
        env_u64("CASTOR_DGI_TIMEOUT_SECS")?,
        file.and_then(|f| f.dgi_timeout_secs),
        30,
    );
    let (dgi_fail_open, src_dgi_fail_open) = pick_bool3(
        env_bool("CASTOR_DGI_FAIL_OPEN")?,
        file.and_then(|f| f.dgi_fail_open),
        false,
    );

    // Reasoning tag delimiters: env-only settings (no config.json keys). The
    // defaults are built with `concat!` so the literal ` think` byte sequence
    // never appears contiguously anywhere in this source tree (the tokenizer
    // would otherwise emit the reserved reasoning tokens on *our* code, which
    // must never happen).
    let (reasoning_open_tag, src_reasoning_open_tag) = pick_str_default(
        env_str("CASTOR_REASONING_OPEN_TAG"),
        None,
        concat!("<th", "ink>").to_string(),
    );
    let (reasoning_close_tag, src_reasoning_close_tag) = pick_str_default(
        env_str("CASTOR_REASONING_CLOSE_TAG"),
        None,
        concat!("</th", "ink>").to_string(),
    );

    // Per-turn watchdog: env-only settings (no config.json keys).
    let (turn_timeout_secs, src_turn_timeout_secs) =
        pick_u64(env_u64("CASTOR_TURN_TIMEOUT_SECS")?, None, 600);
    let (max_turn_reasoning_tokens, src_max_turn_reasoning_tokens) =
        pick_u32(env_u32("CASTOR_MAX_TURN_REASONING_TOKENS")?, None, 16384);

    // KV prefix-caching efficiency knobs (env-only, no config.json keys).
    let (tool_spill_bytes, src_tool_spill_bytes) =
        pick_usize(env_usize("CASTOR_TOOL_SPILL_BYTES")?, None, 16_384);
    let (workspace_skeleton_prefix, src_workspace_skeleton_prefix) =
        pick_bool(env_bool("CASTOR_WORKSPACE_SKELETON")?, true);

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
            dgi_timeout_secs,
            dgi_fail_open,
            reasoning_open_tag,
            reasoning_close_tag,
            turn_timeout_secs,
            max_turn_reasoning_tokens,
            tool_spill_bytes,
            workspace_skeleton_prefix,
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
            dgi_timeout_secs: src_dgi_timeout_secs,
            dgi_fail_open: src_dgi_fail_open,
            reasoning_open_tag: src_reasoning_open_tag,
            reasoning_close_tag: src_reasoning_close_tag,
            turn_timeout_secs: src_turn_timeout_secs,
            max_turn_reasoning_tokens: src_max_turn_reasoning_tokens,
            tool_spill_bytes: src_tool_spill_bytes,
            workspace_skeleton_prefix: src_workspace_skeleton_prefix,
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
    let mut out = String::new();
    out.push_str("castor effective config\n");
    row(&mut out, "model", &display(c.model.as_deref()), s.model);
    row(
        &mut out,
        "base_url",
        &display(c.base_url.as_deref()),
        s.base_url,
    );
    row(
        &mut out,
        "api_key",
        &display_secret(c.api_key.as_deref()),
        s.api_key,
    );
    row(
        &mut out,
        "launch_command",
        &display(c.launch_command.as_deref()),
        s.launch_command,
    );
    row(
        &mut out,
        "stop_command",
        &display(c.stop_command.as_deref()),
        s.stop_command,
    );
    row(
        &mut out,
        "effective_launch_command",
        &display(c.effective_launch_command()),
        s.launch_command,
    );
    row(
        &mut out,
        "effective_stop_command",
        &display(c.effective_stop_command()),
        s.stop_command,
    );
    row(
        &mut out,
        "max_context",
        &display(c.max_context.map(|v| v.to_string()).as_deref()),
        s.max_context,
    );
    row(
        &mut out,
        "ports.engine",
        &c.ports.engine.to_string(),
        s.port_engine,
    );
    row(
        &mut out,
        "ports.status",
        &c.ports.status.to_string(),
        s.port_status,
    );
    row(
        &mut out,
        "max_concurrent_tasks",
        &c.max_concurrent_tasks.to_string(),
        s.max_concurrent_tasks,
    );
    row(&mut out, "tool_prefix", &c.tool_prefix, s.tool_prefix);
    row(
        &mut out,
        "searxng_url",
        &display(c.searxng_url.as_deref()),
        s.searxng_url,
    );
    row(
        &mut out,
        "brave_api_key",
        &display_secret(c.brave_api_key.as_deref()),
        s.brave_api_key,
    );
    row(
        &mut out,
        "boot_timeout_secs",
        &c.boot_timeout_secs.to_string(),
        s.boot_timeout_secs,
    );
    row(
        &mut out,
        "dgi_enabled",
        &c.dgi_enabled.to_string(),
        s.dgi_enabled,
    );
    row(
        &mut out,
        "dgi_reject_margin",
        &c.dgi_reject_margin.to_string(),
        s.dgi_reject_margin,
    );
    row(
        &mut out,
        "dgi_bypass_warm_session",
        &c.dgi_bypass_warm_session.to_string(),
        s.dgi_bypass_warm_session,
    );
    row(
        &mut out,
        "dgi_reasoning_effort",
        &c.dgi_reasoning_effort,
        s.dgi_reasoning_effort,
    );
    row(
        &mut out,
        "dgi_timeout_secs",
        &c.dgi_timeout_secs.to_string(),
        s.dgi_timeout_secs,
    );
    row(
        &mut out,
        "dgi_fail_open",
        &c.dgi_fail_open.to_string(),
        s.dgi_fail_open,
    );
    row(
        &mut out,
        "reasoning_open_tag",
        &c.reasoning_open_tag,
        s.reasoning_open_tag,
    );
    row(
        &mut out,
        "reasoning_close_tag",
        &c.reasoning_close_tag,
        s.reasoning_close_tag,
    );
    row(
        &mut out,
        "turn_timeout_secs",
        &c.turn_timeout_secs.to_string(),
        s.turn_timeout_secs,
    );
    row(
        &mut out,
        "max_turn_reasoning_tokens",
        &c.max_turn_reasoning_tokens.to_string(),
        s.max_turn_reasoning_tokens,
    );
    row(
        &mut out,
        "tool_spill_bytes",
        &c.tool_spill_bytes.to_string(),
        s.tool_spill_bytes,
    );
    row(
        &mut out,
        "workspace_skeleton_prefix",
        &c.workspace_skeleton_prefix.to_string(),
        s.workspace_skeleton_prefix,
    );
    row(
        &mut out,
        "extra_body",
        c.extra_body.as_ref().map(|_| "<set>").unwrap_or("<unset>"),
        s.extra_body,
    );
    row(
        &mut out,
        "state_dir",
        &c.state_dir.display().to_string(),
        s.state_dir,
    );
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

fn row(out: &mut String, name: &str, value: &str, source: Source) {
    out.push_str(&format!(
        "{:<20} = {:<40} [{}]\n",
        name,
        value,
        source.as_str()
    ));
}

fn display(v: Option<&str>) -> String {
    v.map(str::to_string)
        .unwrap_or_else(|| "<unset>".to_string())
}

fn display_secret(v: Option<&str>) -> String {
    match v {
        Some(_) => "***".to_string(),
        None => "<unset>".to_string(),
    }
}

fn pick_str(env: Option<String>, file: Option<String>) -> (Option<String>, Source) {
    match (env.as_ref(), file.as_ref()) {
        (Some(_), _) => (env, Source::Env),
        (None, Some(_)) => (file, Source::File),
        (None, None) => (None, Source::Default),
    }
}

fn pick_str_default(
    env: Option<String>,
    file: Option<String>,
    default: String,
) -> (String, Source) {
    match (env.as_ref(), file.as_ref()) {
        (Some(_), _) => (env.unwrap(), Source::Env),
        (None, Some(_)) => (file.unwrap(), Source::File),
        (None, None) => (default, Source::Default),
    }
}

fn pick_opt_u32(env: Option<u32>, file: Option<u32>) -> (Option<u32>, Source) {
    match (env, file) {
        (Some(_), _) => (env, Source::Env),
        (None, Some(_)) => (file, Source::File),
        (None, None) => (None, Source::Default),
    }
}

type ExtraBody = serde_json::Map<String, serde_json::Value>;

fn pick_extra_body(file: Option<ExtraBody>) -> (Option<ExtraBody>, Source) {
    match file {
        Some(map) => (Some(map), Source::File),
        None => (None, Source::Default),
    }
}

fn pick_u64(env: Option<u64>, file: Option<u64>, default: u64) -> (u64, Source) {
    match (env, file) {
        (Some(_), _) => (env.unwrap(), Source::Env),
        (None, Some(_)) => (file.unwrap(), Source::File),
        (None, None) => (default, Source::Default),
    }
}

fn pick_u32(env: Option<u32>, file: Option<u32>, default: u32) -> (u32, Source) {
    match (env, file) {
        (Some(_), _) => (env.unwrap(), Source::Env),
        (None, Some(_)) => (file.unwrap(), Source::File),
        (None, None) => (default, Source::Default),
    }
}

fn pick_u16(env: Option<u16>, file: Option<u16>, default: u16) -> (u16, Source) {
    match (env, file) {
        (Some(_), _) => (env.unwrap(), Source::Env),
        (None, Some(_)) => (file.unwrap(), Source::File),
        (None, None) => (default, Source::Default),
    }
}

fn pick_usize(env: Option<usize>, file: Option<usize>, default: usize) -> (usize, Source) {
    match (env, file) {
        (Some(_), _) => (env.unwrap(), Source::Env),
        (None, Some(_)) => (file.unwrap(), Source::File),
        (None, None) => (default, Source::Default),
    }
}

fn pick_bool(env: Option<bool>, default: bool) -> (bool, Source) {
    match env {
        Some(v) => (v, Source::Env),
        None => (default, Source::Default),
    }
}

/// Three-tier pick: env > file > default (the standard precedence for
/// `config.json`-backed knobs).
fn pick_f64_3(env: Option<f64>, file: Option<f64>, default: f64) -> (f64, Source) {
    match (env, file) {
        (Some(v), _) => (v, Source::Env),
        (None, Some(v)) => (v, Source::File),
        (None, None) => (default, Source::Default),
    }
}

/// Three-tier bool pick: env > file > default.
fn pick_bool3(env: Option<bool>, file: Option<bool>, default: bool) -> (bool, Source) {
    match (env, file) {
        (Some(v), _) => (v, Source::Env),
        (None, Some(v)) => (v, Source::File),
        (None, None) => (default, Source::Default),
    }
}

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
/// `pub` so integration tests and other modules' test suites share one seam.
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
    load_with(|key| (key == "CASTOR_STATE_DIR").then(|| dir.to_string_lossy().into_owned()))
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
        // v2.0.0 has no profiles: any profile-shaped key is rejected fail-fast
        // by `deny_unknown_fields`.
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
        // not a v2.0.0 key and is rejected fail-fast.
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
            (0.0, Source::Default)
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
        // The out-of-the-box config (no file, no env) is the local N=1
        // baseline: concurrency 1, the default `base_url`, engine/model/context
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
            Some(r#"{
                "launch_command": "generic",
                "stop_command": "generic-stop",
                "launch_command_windows": "cmd /c win.bat",
                "launch_command_linux": "bash start.sh",
                "stop_command_linux": "bash stop.sh"
            }"#),
        );
        assert_eq!(l.config.launch_command.as_deref(), Some("generic"));
        assert_eq!(l.config.launch_command_linux.as_deref(), Some("bash start.sh"));
        assert_eq!(l.config.stop_command_linux.as_deref(), Some("bash stop.sh"));
        #[cfg(target_os = "linux")]
        assert_eq!(l.config.effective_launch_command(), Some("bash start.sh"));
        #[cfg(target_os = "linux")]
        // No linux stop override in this file? there is one: stop.sh.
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
}
