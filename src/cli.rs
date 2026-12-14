//! Castor CLI commands, arguments parser, and execution handlers.

use clap::{Parser, Subcommand};

use crate::config;
use crate::engine;
#[cfg(feature = "mcp")]
use crate::mcp;
use crate::state;
use crate::task;
use crate::telemetry;

#[derive(Parser)]
#[command(name = "castor", version, about = "Castor: Rust MCP toolchain")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run the MCP server (default subcommand)
    Mcp,
    /// Run the status / long-poll HTTP server (singleton)
    Status {
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
        /// Override the listen port
        #[arg(long)]
        port: Option<u16>,
    },
    /// Wait for a background task to complete (long-poll HTTP with disk fallback)
    Wait {
        /// Task ID to wait for
        task_id: String,
        /// Maximum wait time in seconds (default: 3600)
        #[arg(long, default_value = "3600")]
        timeout_s: u64,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
        /// Override the status server port
        #[arg(long)]
        port: Option<u16>,
    },
    /// Run the interactive Castor Trace visualizer web server
    Trace {
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
        /// Override the listen port (default: 18030)
        #[arg(long)]
        port: Option<u16>,
    },
    /// Manage the engine (status | start | stop)
    Server {
        /// Action: status, start, or stop
        action: String,
        /// Stop even when a task is actively executing
        #[arg(long)]
        force: bool,
    },
    /// Inspect or modify configuration
    Config(ConfigArgs),
    /// Install / register the Castor MCP server with a client
    Install {
        /// Target client: claude, antigravity, or all
        #[arg(long, default_value = "all")]
        client: String,
    },
    /// Audit the canonical LLM contract registry (Cloud- and Local-facing)
    Contracts {
        /// Filter by audience: cloud, local, or all
        #[arg(long, default_value = "all")]
        audience: String,
        /// Output format: summary, full, json, markdown, or html
        #[arg(long, default_value = "summary")]
        format: String,
        /// Write the rendered output to a file instead of stdout
        #[arg(long)]
        out: Option<String>,
        /// Drift-verification gate: exit non-zero when the canonical
        /// contract docs drift from the registry
        #[arg(long)]
        check: bool,
    },
    /// Archive idle session ledgers as verified zstd blobs
    /// (removing empty session dirs along the way)
    Gc {
        /// Archive ledgers idle for more than N days (default: config)
        #[arg(long)]
        days: Option<u32>,
        /// zstd compression level 1..=22 (default: config)
        #[arg(long)]
        level: Option<i32>,
        /// Report what would be archived without writing or deleting
        #[arg(long)]
        dry_run: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// View telemetry and operational statistics
    Stats {
        /// Print machine-readable JSON
        #[arg(short, long)]
        json: bool,
        /// Restrict stats to events within a duration of now
        /// (e.g. `24h`, `7d`, `120m`)
        #[arg(short, long, value_name = "DURATION")]
        since: Option<String>,
        /// Break down the stats by UTC day (`YYYY-MM-DD`)
        #[arg(short = 'd', long)]
        by_day: bool,
        /// Disable colored output
        #[arg(long)]
        no_color: bool,
        /// Surface the Hall of Fame extremes section
        #[arg(long)]
        extremes: bool,
        /// Report only ledgers still on disk (exclude historical baseline)
        #[arg(long)]
        live_only: bool,
        /// Re-derive with the cache disabled and fail on any drift
        #[arg(long)]
        verify: bool,
    },
    /// (test helper) hold a task slot for a few seconds
    #[command(name = "__sem_child", hide = true)]
    __SemChild {
        /// State dir root
        state_dir: String,
        /// Task id to bind to the lease
        task_id: String,
        /// Maximum slots (default 1)
        #[arg(long, default_value = "1")]
        max_slots: usize,
        /// Hold duration in seconds (default 3)
        #[arg(long, default_value = "3")]
        hold_secs: u64,
    },
}

#[derive(Debug, clap::Args)]
pub struct ConfigArgs {
    /// Print the effective config as JSON (secrets redacted, with provenance)
    #[arg(long)]
    pub json: bool,
    #[command(subcommand)]
    pub action: Option<ConfigAction>,
}

#[derive(Debug, clap::Subcommand)]
pub enum ConfigAction {
    /// Print one key's effective value, provenance, and env override
    Get { key: String },
    /// Write one key into <state_dir>/config.json (validated, atomic)
    Set { key: String, value: String },
    /// Remove one key from <state_dir>/config.json
    Unset { key: String },
}

/// Current wall-clock time as epoch milliseconds.
fn now_epoch_ms() -> u64 {
    crate::platform::now_epoch_ms()
}

/// Default listen port of the `castor trace` visualizer web server.
const TRACE_PORT: u16 = 18030;

/// Dispatch `castor config`: effective-config rendering, JSON rendering, or
/// one key read/write against `<state_dir>/config.json`.
fn run_config(args: &ConfigArgs) -> Result<(), String> {
    match &args.action {
        None => {
            if args.json {
                let json = config::format_json_effective().map_err(|e| e.to_string())?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?
                );
            } else {
                config::print_effective().map_err(|e| e.to_string())?;
            }
            Ok(())
        }
        Some(ConfigAction::Get { key }) => {
            let (value, source) = config::config_get(key).map_err(|e| e.to_string())?;
            println!("{} = {} [{}]", key, value, source.as_str());
            Ok(())
        }
        Some(ConfigAction::Set { key, value }) => {
            let written = config::config_set(key, value).map_err(|e| e.to_string())?;
            println!("{key} = {written} (written to config.json)");
            Ok(())
        }
        Some(ConfigAction::Unset { key }) => {
            let removed = config::config_unset(key).map_err(|e| e.to_string())?;
            if removed {
                println!("{key} removed from config.json");
            } else {
                println!("{key} was not present in config.json");
            }
            Ok(())
        }
    }
}

/// Run the `server` subcommand against the engine lifecycle.
///
/// `status` runs the canary and returns one honest line: `healthy: model {id}
/// listed` (where `{id}` is the detected model id), `healthy (model endpoint
/// unavailable)` when the engine answers health but no model id can be
/// confirmed, or `unhealthy: {reason}` (the verbatim reason). The model id is
/// resolved dynamically — when `config.model` is `None` or `"auto"` the canary
/// auto-binds to the engine's single served model, so the report names what is
/// actually running (never a stale configured value, and never an `unwrap`
/// panic). `start` boots the engine (an already-healthy engine is a success
/// short-circuit, printed as such). `stop` stops it; without `force` it refuses
/// while a task is queued or actively executing — stopping would kill the
/// worker's engine mid-dispatch. Returns the line to print plus whether the
/// action succeeded (drives the exit code). Errors are returned as a typed
/// message string.
pub async fn run_server(
    action: &str,
    config: &config::Config,
    state: &state::StateDir,
    force: bool,
) -> Result<(String, bool), String> {
    let lc = engine::EngineLifecycle::new(config, state);
    match action {
        "status" => {
            // Adaptive model resolution: `None` / `"auto"` binds to the
            // engine's single served model; an explicit value is validated
            // against `/v1/models`. `canary_model` returns the *same* detected
            // id the canary validated (never a second, inconsistent probe).
            let healthy = lc.canary().await;
            let line = if healthy {
                match lc.canary_model().await {
                    Some(detected) => format!("healthy: model {detected} listed"),
                    // The engine is healthy (a /health candidate answered)
                    // but the models endpoint could not confirm a model id
                    // (transport error, non-200, or an ambiguous/empty list).
                    // Report that honestly — never fabricate a model name.
                    None => "healthy (model endpoint unavailable)".to_string(),
                }
            } else {
                // Surface the readiness evidence instead of a bare
                // "engine not healthy": which endpoint was probed and what
                // it answered (or why it refused the connection), plus a
                // foreign-platform hint when the configured launch command
                // plainly belongs to the other side of a shared Windows/WSL
                // state dir.
                let mut detail = match lc.readiness().await {
                    Ok(()) => "canary inconsistent with readiness probe".to_string(),
                    Err(e) => e.to_string(),
                };
                // A Windows-authored command is only "foreign" when this
                // host cannot execute it: WSL with cmd.exe interop runs it
                // through `shell_command`, so no hint there.
                if let Some(cmd) = config.effective_launch_command()
                    && crate::platform::wsl_cmd_exe().is_none()
                    && let Some(hint) = engine::foreign_command_hint(cmd)
                {
                    detail.push_str(&format!(
                        "; the configured launch command looks foreign to this host ({hint}) — set a per-OS launch_command_<os> or CASTOR_LAUNCH_COMMAND"
                    ));
                }
                format!("unhealthy: {detail}")
            };
            Ok((line, healthy))
        }
        "start" => match lc.boot().await {
            Ok(()) => Ok(("engine booted".to_string(), true)),
            Err(engine::LifecycleError::AlreadyRunning) => {
                Ok(("engine already running".to_string(), true))
            }
            Err(e) => Err(format!("server: {e}")),
        },
        "stop" => {
            // Refuse to kill the engine under an active task unless the
            // caller forces it: the worker's in-flight session would lose its
            // engine mid-dispatch.
            if !force {
                let registry = task::registry::TaskRegistry::new(state);
                let active: Vec<String> = registry
                    .list()
                    .await
                    .into_iter()
                    .filter(|t| {
                        t.status == task::registry::TaskStatus::Executing
                            || t.status == task::registry::TaskStatus::Queued
                    })
                    .map(|t| t.id)
                    .collect();
                if !active.is_empty() {
                    return Err(format!(
                        "server: refusing to stop while {} task(s) are active ({}); re-run with --force to stop anyway",
                        active.len(),
                        active.join(", ")
                    ));
                }
            }
            match lc.stop().await {
                Ok(()) => Ok(("engine stopped".to_string(), true)),
                Err(e) => Err(format!("server: {e}")),
            }
        }
        other => Err(format!(
            "server: unknown action '{other}' (expected status, start, or stop)"
        )),
    }
}

/// Default config file location for a client (mirrors the JS reference:
/// Antigravity uses `~/.gemini/config/mcp_config.json`, Claude Code uses
/// `~/.claude.json`).
fn default_config_path(client: &str) -> Result<std::path::PathBuf, String> {
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE").map(std::path::PathBuf::from)
    } else {
        std::env::var_os("HOME").map(std::path::PathBuf::from)
    }
    .unwrap_or_else(|| std::path::PathBuf::from("."));
    match client {
        "claude" => Ok(home.join(".claude.json")),
        "antigravity" => Ok(home.join(".gemini").join("config").join("mcp_config.json")),
        other => Err(format!("install: unknown client '{other}'")),
    }
}

/// True when `command` looks like a Windows-side executable path (drive-
/// qualified `C:\...` or an `.exe`), i.e. it cannot run on a POSIX host.
fn looks_like_windows_command(command: &str) -> bool {
    let bytes = command.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return true;
    }
    command.to_ascii_lowercase().ends_with(".exe")
}

/// True when `command` looks like a POSIX-side executable path (absolute
/// `/...`), i.e. it cannot run on a Windows host.
fn looks_like_posix_command(command: &str) -> bool {
    command.starts_with('/')
}

/// The `castor mcp` server spec merged into the client's config JSON.
///
/// The command points to the current binary executable,
/// ensuring the client registration is fully self-contained.
fn castor_server_spec() -> serde_json::Value {
    let command = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "castor".to_string());
    serde_json::json!({ "command": command, "args": ["mcp"] })
}

/// Merge the Castor MCP registration into a client config file, idempotently.
///
/// Reads the JSON object at `path` (missing file → empty object), sets
/// `mcpServers.castor` to the server spec (existing entry is updated in
/// place, sibling servers and all other top-level keys are preserved), and
/// writes the result back atomically (temp file + rename). A file that
/// exists but fails to parse (or is not a JSON object) is a hard error: the
/// file is left untouched rather than silently overwritten. Returns a
/// one-line summary of what was written.
fn merge_into_config(path: &std::path::Path) -> Result<String, String> {
    let mut cfg = serde_json::Map::new();
    if path.exists() {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("install: cannot read {}: {e}", path.display()))?;
        let trimmed = raw.trim_start_matches('\u{feff}');
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(serde_json::Value::Object(obj)) => cfg = obj,
            Ok(_) => {
                return Err(format!(
                    "install: {} does not contain a JSON object; the file was left untouched",
                    path.display()
                ));
            }
            Err(e) => {
                return Err(format!(
                    "install: {} failed to parse ({e}); the file was left untouched",
                    path.display()
                ));
            }
        }
    }

    let spec = castor_server_spec();
    let servers = cfg
        .entry("mcpServers")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if !servers.is_object() {
        *servers = serde_json::Value::Object(serde_json::Map::new());
    }
    let servers = servers.as_object_mut().unwrap();
    // Cross-OS registration warning: client configs (notably
    // `~/.gemini/config/mcp_config.json`) are frequently shared between the
    // Windows host and WSL via symlinks, so an install from one OS silently
    // replaces a binary path the other OS cannot execute. Surface it instead
    // of clobbering quietly.
    if let Some(existing) = servers
        .get("castor")
        .and_then(|v| v.get("command"))
        .and_then(|v| v.as_str())
    {
        let cross_os = if cfg!(windows) {
            looks_like_posix_command(existing)
        } else {
            looks_like_windows_command(existing)
        };
        if cross_os {
            eprintln!(
                "install: WARNING: replacing a cross-OS registration in {}: the existing castor command '{existing}' belongs to the other side of a shared Windows/WSL home and cannot run on this host; re-running install from the other OS will replace it back",
                path.display()
            );
        }
    }
    servers.insert("castor".to_string(), spec);
    let names: Vec<String> = servers.keys().cloned().collect();

    let out = serde_json::to_string_pretty(&serde_json::Value::Object(cfg))
        .map_err(|e| format!("install: cannot serialize config: {e}"))?
        + "\n";

    // Atomic write: the canonical tempfile + fsync + rename helper.
    crate::tools::fs::atomic_write(path, &out)
        .map_err(|e| format!("install: cannot write {}: {e}", path.display()))?;

    Ok(format!(
        "install: merged mcpServers.castor into {} (servers: {})",
        path.display(),
        names.join(", ")
    ))
}

/// Run the `install` subcommand.
///
/// `client` is `claude`, `antigravity`, or `all`. For each target client the
/// `castor mcp` registration entry is merged into that client's config JSON
/// (idempotent: an existing `mcpServers.castor` entry is updated in place,
/// sibling servers and other keys are untouched, the file is written
/// atomically via temp+rename, a missing file is created).
///
/// `config_path_override` replaces the default config path for ALL targets
/// (test hook — no globals). Returns the lines to print, one per target.
pub fn run_install(
    client: &str,
    config_path_override: Option<&std::path::Path>,
) -> Result<String, String> {
    let targets: Vec<&str> = match client {
        "claude" => vec!["claude"],
        "antigravity" => vec!["antigravity"],
        "all" => vec!["antigravity", "claude"],
        other => {
            return Err(format!(
                "install: unknown client '{other}' (expected claude, antigravity, or all)"
            ));
        }
    };

    let mut out = String::new();
    for t in targets {
        let path = match config_path_override {
            Some(p) => p.to_path_buf(),
            None => default_config_path(t)?,
        };
        let line = merge_into_config(&path)?;
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}

/// Run the `contracts` subcommand: render (or drift-check) the canonical
/// contract registry. Pure rendering lives in
/// [`crate::contracts::render`]; this is the IO / exit-code shell.
fn run_contracts(
    audience: &str,
    format: &str,
    out: Option<&str>,
    check: bool,
) -> Result<String, String> {
    if check {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let report = crate::contracts::render::run_check(&root);
        if report.ok() {
            return Ok("contracts check: OK (registry canonical)".to_string());
        }
        let mut msg = String::from("contracts check: DRIFT DETECTED\n");
        for f in &report.failures {
            msg.push_str("  - ");
            msg.push_str(f);
            msg.push('\n');
        }
        return Err(msg);
    }

    // Audience validation: an unknown audience is a typed error, never a
    // panic from the filter kernel.
    if !matches!(audience, "all" | "cloud" | "local") {
        return Err(format!(
            "contracts: unknown audience '{audience}' (expected all, cloud, or local)"
        ));
    }

    let entries =
        crate::contracts::render::filter(&crate::contracts::all_contracts(), Some(audience));
    let rendered = match format {
        "summary" => crate::contracts::render::render_summary(&entries),
        "full" | "markdown" => crate::contracts::render::render_markdown(&entries),
        "json" => crate::contracts::render::render_json(&entries),
        "html" => crate::contracts::render::render_html(&entries),
        other => {
            return Err(format!(
                "contracts: unknown format '{other}' (expected summary, full, json, markdown, or html)"
            ));
        }
    };
    match out {
        Some(path) => {
            std::fs::write(path, rendered)
                .map_err(|e| format!("contracts: cannot write {path}: {e}"))?;
            Ok(format!(
                "contracts: wrote {} contract(s) to {path}",
                entries.len()
            ))
        }
        None => Ok(rendered),
    }
}

/// Run the CLI application from command-line arguments.
pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    run_with(cli).await
}

/// Run the CLI application with a pre-parsed `Cli` structure.
pub async fn run_with(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command.unwrap_or(Command::Mcp) {
        Command::Mcp => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = state::StateDir::from_config(&loaded.config);
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            // Boot reaper (lock-guarded, runs once): reconcile orphans left by a
            // reboot/crash and reclaim stale slots before anything else serves.
            task::wait::boot_reap(&state).await;
            let disable_daemons = match std::env::var("CASTOR_DISABLE_DAEMONS") {
                Ok(v) => {
                    config::parse_bool(&v).map_err(|e| format!("CASTOR_DISABLE_DAEMONS: {e}"))?
                }
                Err(_) => false,
            };
            let supervisor = if disable_daemons {
                None
            } else {
                // Best-effort, non-blocking bring-up of the status server
                // (lock → probe → spawn if down → release). Never blocks serve.
                task::wait::ensure_status_server(&state, loaded.config.ports.status).await;
                let state = state.clone();
                let status_port = loaded.config.ports.status;
                Some(tokio::spawn(async move {
                    let mut ticker = tokio::time::interval(std::time::Duration::from_secs(5));
                    ticker.tick().await; // skip immediate tick
                    loop {
                        ticker.tick().await;
                        let active_status = task::wait::active_status_port(&state, status_port);
                        let status_up =
                            task::wait::probe_status_port_for_state(&state, active_status).await
                                || (active_status != status_port
                                    && task::wait::probe_status_port_for_state(
                                        &state,
                                        status_port,
                                    )
                                    .await);
                        if !status_up {
                            task::wait::ensure_status_server(&state, status_port).await;
                        }
                    }
                }))
            };
            #[cfg(feature = "mcp")]
            let res = mcp::serve(&loaded.config.tool_prefix).await;
            #[cfg(not(feature = "mcp"))]
            let res: Result<(), Box<dyn std::error::Error>> =
                Err("the MCP server requires the `mcp` feature".into());
            if let Some(supervisor) = supervisor {
                supervisor.abort();
            }
            res?;
        }
        Command::Status { state_dir, port } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            let port = port.unwrap_or(loaded.config.ports.status);
            let server = task::wait::StatusServer::new(&state);
            if !server.try_acquire_lock_with_retry(20, 50).await {
                // Another live process holds the singleton lock: exit 0 with a
                // single stderr line (never fight a live keeper).
                eprintln!("status server already running");
                return Ok(());
            }
            let res = server.clone().serve(port).await;
            let _ = std::fs::remove_file(task::wait::status_port_file(&state));
            server.release_lock();
            res?;
        }
        Command::Wait {
            task_id,
            timeout_s,
            state_dir,
            port,
        } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            // The wait CLI anchors its candidate walk on the
            // operator-configured status port (overridable via `--port`).
            let body = task::wait::run_wait_cli(
                &state,
                &task_id,
                timeout_s,
                Some(port.unwrap_or(loaded.config.ports.status)),
            )
            .await
            .map_err(|e| format!("wait: {e}"))?;
            println!("{body}");
        }
        Command::Trace { state_dir, port } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            let port = port.unwrap_or(TRACE_PORT);
            task::trace::serve_trace(&state, port).await?;
        }
        Command::Server { action, force } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = state::StateDir::from_config(&loaded.config);
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            match run_server(&action, &loaded.config, &state, force).await {
                Ok((text, ok)) => {
                    println!("{text}");
                    if !ok {
                        std::process::exit(1);
                    }
                }
                Err(msg) => {
                    eprintln!("castor: {msg}");
                    std::process::exit(1);
                }
            }
        }
        Command::Config(args) => {
            if let Err(e) = run_config(&args) {
                eprintln!("castor: {e}");
                std::process::exit(1);
            }
        }
        Command::Install { client } => match run_install(&client, None) {
            Ok(text) => print!("{text}"),
            Err(msg) => {
                eprintln!("castor: {msg}");
                std::process::exit(1);
            }
        },
        Command::Contracts {
            audience,
            format,
            out,
            check,
        } => match run_contracts(&audience, &format, out.as_deref(), check) {
            Ok(text) => println!("{text}"),
            Err(msg) => {
                eprintln!("castor: {msg}");
                std::process::exit(1);
            }
        },
        Command::Gc {
            days,
            level,
            dry_run,
            state_dir,
        } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            let days = days.unwrap_or(loaded.config.session_archive_after_days);
            let level = level.unwrap_or(loaded.config.session_compression_level);
            let report = crate::runner::events::archive_sessions(&state, days, level, dry_run)
                .map_err(|e| format!("gc: {e}"))?;
            if dry_run {
                println!(
                    "gc dry-run: would compress {} ledger(s), remove {} empty session dir(s)",
                    report.compressed, report.removed_dirs
                );
            } else {
                println!(
                    "gc: compressed {} ledger(s), removed {} empty session dir(s), reclaimed {} bytes",
                    report.compressed, report.removed_dirs, report.bytes_reclaimed
                );
            }
        }
        Command::Stats {
            json,
            since,
            by_day,
            no_color,
            extremes,
            live_only,
            verify,
        } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = state::StateDir::from_config(&loaded.config);
            let mut opts = telemetry::StatsOptions {
                by_day,
                extremes,
                live_only,
                ..Default::default()
            };
            if let Some(s) = &since {
                let duration = humantime::parse_duration(s).map_err(|e| {
                    format!(
                        "stats: invalid --since duration '{s}': {e} \
                         (expected a duration like 24h, 7d, 30m)"
                    )
                })?;
                let since_ms = now_epoch_ms() as i128 - duration.as_millis() as i128;
                opts.since_ms = Some(since_ms);
            }
            if verify {
                // The projection cache is an optimization, never an authority.
                // A cached derivation and a cold derivation must agree on every
                // field except the derivation timestamp itself.
                let fresh = telemetry::rollup::derive_stats(
                    state.root(),
                    &telemetry::StatsOptions {
                        no_cache: true,
                        ..opts
                    },
                );
                let cached = telemetry::rollup::derive_stats(state.root(), &opts);
                let mut a = fresh.clone();
                let mut b = cached.clone();
                a.last_updated.clear();
                b.last_updated.clear();
                if a == b {
                    println!(
                        "stats verify: OK ({} turns, {} sessions, {} tasks, ${:.2} list price)",
                        cached.total_turns,
                        cached.live_sessions,
                        cached
                            .task_statuses
                            .values()
                            .sum::<u64>()
                            .saturating_sub(cached.total_tasks_rejected_decomposition),
                        cached.estimated_cost_saved_usd
                    );
                } else {
                    eprintln!("stats verify: MISMATCH between cached and cold derivation");
                    eprintln!(
                        "  turns {} vs {} | prompt {} vs {} | cached {} vs {} | tasks {} vs {}",
                        cached.total_turns,
                        fresh.total_turns,
                        cached.total_prompt_tokens,
                        fresh.total_prompt_tokens,
                        cached.total_cached_tokens,
                        fresh.total_cached_tokens,
                        cached.task_statuses.values().sum::<u64>(),
                        fresh.task_statuses.values().sum::<u64>()
                    );
                    std::process::exit(1);
                }
                return Ok(());
            }
            let stats = telemetry::rollup::derive_stats(state.root(), &opts);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).map_err(|e| e.to_string())?
                );
            } else {
                use std::io::IsTerminal;
                let use_color = !no_color
                    && std::io::stdout().is_terminal()
                    && std::env::var("NO_COLOR").is_err();
                print!(
                    "{}",
                    telemetry::rollup::format_stats_card_styled(&stats, use_color)
                );
            }
        }
        Command::__SemChild {
            state_dir,
            task_id,
            max_slots,
            hold_secs,
        } => {
            let state = state::StateDir::new(state_dir);
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            let gate = task::semaphore::TaskGate::new(&state, max_slots);
            let guard = gate.acquire(&task_id).await.map_err(|e| {
                format!("__sem_child: could not acquire a slot for '{task_id}': {e}")
            })?;
            println!("HELD");
            tokio::time::sleep(std::time::Duration::from_secs(hold_secs)).await;
            guard.release();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_subcommand_is_mcp() {
        let cli = Cli::parse_from(["castor"]);
        assert!(cli.command.is_none());
    }

    #[test]
    fn all_subcommands_parse() {
        for name in [
            "mcp",
            "status",
            "wait",
            "trace",
            "server",
            "config",
            "install",
            "stats",
            "gc",
            "contracts",
        ] {
            let args: Vec<&str> = match name {
                "server" => vec!["castor", "server", "status"],
                "wait" => vec!["castor", "wait", "some-task-id"],
                "gc" => vec!["castor", "gc", "--days", "3", "--level", "12", "--dry-run"],
                _ => vec!["castor", name],
            };
            let cli = Cli::parse_from(args);
            assert!(cli.command.is_some(), "subcommand {name} should parse");
        }
    }

    #[test]
    fn server_parses_action() {
        let cli = Cli::parse_from(["castor", "server", "start"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action,
                force: false,
            }) if action == "start"
        ));
    }

    static CLEAN_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn clean_tmp_dir() -> (std::path::PathBuf, crate::platform::TempDirGuard) {
        let n = CLEAN_TMP.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-clean-{n}"));
        (guard.path().to_path_buf(), guard)
    }

    // --- run_server behavior tests ------------------------------------------

    /// Mock engine: /v1/models returns 200 listing the given model ids.
    /// Binds to an ephemeral port (never the real engine port).
    async fn start_models_mock(models: Vec<String>) -> u16 {
        let app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(move || {
                let models = models.clone();
                async move {
                    axum::Json(serde_json::json!({
                        "data": models.iter().map(|id| serde_json::json!({"id": id})).collect::<Vec<_>>()
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        port
    }

    fn server_test_config(state: &state::StateDir, port: u16) -> config::Config {
        config::Config {
            model: Some("test-model".into()),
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
            ports: config::Ports {
                engine: port,
                status: 0,
            },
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
            ast_gate_mode: config::AstGateMode::SpanWorsening,
            cpg_cache_enabled: true,
            compaction_precompute_lead_tokens: 60_000,
            compaction_tail_share: 0.4,
            web_search_timeout_secs: 10,
            session_archive_after_days: 7,
            session_compression_level: 19,
            extra_body: None,
            sandbox_level: config::SandboxLevel::default(),
            sandbox_allow_network: None,
            sandbox_allow_ssh: None,
            sandbox_extra_read_paths: Vec::new(),
            sandbox_extra_write_paths: Vec::new(),
            sandbox_env_passthrough: Vec::new(),
            sandbox_fail_closed: None,
            state_dir: state.root().to_path_buf(),
        }
    }

    #[tokio::test]
    async fn run_server_status_reports_canary() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();

        // Healthy: the mock lists the configured model.
        let port = start_models_mock(vec!["test-model".into()]).await;
        let cfg = server_test_config(&state, port);
        let (line, ok) = run_server("status", &cfg, &state, false).await.unwrap();
        assert_eq!(line, "healthy: model test-model listed");
        assert!(ok, "healthy status must exit 0");

        // Unhealthy: nothing listens on the engine port (offline, ephemeral).
        let cfg2 = server_test_config(&state, 1);
        let (line2, ok2) = run_server("status", &cfg2, &state, false).await.unwrap();
        assert!(line2.starts_with("unhealthy: "), "{line2}");
        assert!(!ok2, "unhealthy status must exit 1");

        // Unknown action is a typed error.
        let err = run_server("reboot", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("unknown action"), "{err}");

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn server_status_reports_unavailable_endpoint_honestly() {
        // A healthy engine whose models endpoint cannot confirm a model id
        // (404) must report `healthy (model endpoint unavailable)` — never a
        // fabricated model name like `auto`.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let app = axum::Router::new().route(
            "/health",
            axum::routing::get(|| async { axum::Json(serde_json::json!({"status": "ok"})) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let mut cfg = server_test_config(&state, port);
        // Pin the base URL to the mock. The configured model is `auto`, so
        // readiness short-circuits on health-ok without a model check, while
        // `canary_model` (which needs the models endpoint to bind) finds no
        // confirmable id — the honest `None` path.
        cfg.base_url = Some(format!("http://127.0.0.1:{port}/v1"));
        cfg.model = Some("auto".into());
        let (line, ok) = run_server("status", &cfg, &state, false).await.unwrap();
        assert!(ok, "health-ok engine must exit 0");
        assert_eq!(line, "healthy (model endpoint unavailable)");

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn server_stop_refuses_with_active_task_unless_forced() {
        // With a task actively executing, `stop` (force=false) refuses with a
        // clear error naming the task; force=true proceeds. The engine itself
        // is unowned here (no launch/stop command, nothing to kill), so the
        // forced path exercises the refusal gate only.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let cfg = server_test_config(&state, 1);

        // Seed an actively executing task record.
        let registry = task::registry::TaskRegistry::new(&state);
        let id = registry
            .create(
                "force-test dispatch",
                "D:/usecastor/castor",
                "castor_force_test",
            )
            .await
            .unwrap();
        let _ = registry
            .update(&id, |t| {
                t.status = task::registry::TaskStatus::Executing;
            })
            .await;

        let err = run_server("stop", &cfg, &state, false).await.unwrap_err();
        assert!(
            err.contains("refusing to stop") && err.contains(&id),
            "expected a clear refusal naming the active task {id}, got: {err}"
        );

        // force=true proceeds past the gate (the stop itself then fails
        // honestly because the engine is unowned — that proves the gate was
        // passed, not the refusal).
        let err2 = run_server("stop", &cfg, &state, true).await.unwrap_err();
        assert!(
            !err2.contains("refusing to stop"),
            "forced stop must bypass the active-task gate, got: {err2}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    /// vLLM-shaped mock: `/v1/models` reports `owned_by: "vllm"` and a
    /// `max_model_len`, so [`engine::lifecycle::EngineLifecycle::profile`]
    /// auto-binds to the single served model.
    async fn start_vllm_status_mock() -> u16 {
        let app = axum::Router::new()
            .route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{ "id": "auto-bound-model", "owned_by": "vllm", "max_model_len": 150000 }]
                    }))
                }),
            )
            .route(
                "/version",
                axum::routing::get(|| async { axum::Json(serde_json::json!({"version": "0.31.0"})) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        port
    }

    #[tokio::test]
    async fn run_server_status_reports_auto_bound_model() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();

        let port = start_vllm_status_mock().await;

        // Adaptive model: `model = None` (the Swarm baseline) auto-binds to
        // the engine's single served model; the status reports that id.
        let mut cfg_auto = server_test_config(&state, port);
        cfg_auto.model = None;
        let (line_auto, ok_auto) = run_server("status", &cfg_auto, &state, false)
            .await
            .unwrap();
        assert_eq!(line_auto, "healthy: model auto-bound-model listed");
        assert!(ok_auto, "auto-bound healthy status must exit 0");

        // Adaptive model: `model = "auto"` behaves identically.
        let mut cfg_auto_kw = server_test_config(&state, port);
        cfg_auto_kw.model = Some("auto".into());
        let (line_kw, ok_kw) = run_server("status", &cfg_auto_kw, &state, false)
            .await
            .unwrap();
        assert_eq!(line_kw, "healthy: model auto-bound-model listed");
        assert!(ok_kw, "auto-keyword healthy status must exit 0");

        // `model = None` against an offline engine: the canary fails and the
        // status is the honest canary message (never a panic, never the
        // legacy "no model configured").
        let mut cfg_off = server_test_config(&state, 1);
        cfg_off.model = None;
        let (line_off, ok_off) = run_server("status", &cfg_off, &state, false).await.unwrap();
        assert!(line_off.starts_with("unhealthy: "), "{line_off}");
        assert!(!ok_off, "offline status must exit 1");

        let _ = std::fs::remove_dir_all(state.root());
    }

    // --- run_install behavior tests -----------------------------------------

    static INSTALL_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn install_tmp_dir() -> (std::path::PathBuf, crate::platform::TempDirGuard) {
        let n = INSTALL_TMP.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-install-{n}"));
        (guard.path().to_path_buf(), guard)
    }

    #[test]
    fn install_creates_entry_in_missing_file() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        assert!(!cfg.exists());

        let out = run_install("antigravity", Some(&cfg)).expect("install should succeed");
        assert!(out.contains("mcp_config.json"), "{out}");

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        let spec = parsed["mcpServers"]["castor"].clone();
        assert!(
            spec["command"].is_string(),
            "spec must have a command: {spec}"
        );
        assert_eq!(spec["args"], serde_json::json!(["mcp"]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A config file that fails to parse (or is not a JSON object) must be
    /// left untouched with a hard error — never silently overwritten with a
    /// fresh config (the data-loss path).
    #[test]
    fn install_refuses_to_overwrite_unparseable_config() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");

        // Unparseable JSON.
        let corrupt = "{ this is not json";
        std::fs::write(&cfg, corrupt).unwrap();
        let err = run_install("antigravity", Some(&cfg)).unwrap_err();
        assert!(err.contains("failed to parse"), "{err}");
        assert!(err.contains("left untouched"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&cfg).unwrap(),
            corrupt,
            "corrupt file must be left byte-identical"
        );

        // Valid JSON that is not an object.
        std::fs::write(&cfg, "[1, 2, 3]").unwrap();
        let err = run_install("antigravity", Some(&cfg)).unwrap_err();
        assert!(err.contains("JSON object"), "{err}");
        assert_eq!(std::fs::read_to_string(&cfg).unwrap(), "[1, 2, 3]");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_is_idempotent() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");

        let first = run_install("antigravity", Some(&cfg)).unwrap();
        let bytes1 = std::fs::read(&cfg).unwrap();

        let second = run_install("antigravity", Some(&cfg)).unwrap();
        let bytes2 = std::fs::read(&cfg).unwrap();

        assert_eq!(first, second, "output lines must be identical");
        assert_eq!(bytes1, bytes2, "second install must be byte-identical");

        let parsed: serde_json::Value =
            serde_json::from_str(&String::from_utf8_lossy(&bytes2)).unwrap();
        let servers = parsed["mcpServers"].as_object().unwrap();
        assert_eq!(servers.len(), 1, "no duplicate keys: {servers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_preserves_unrelated_keys() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(
            &cfg,
            r#"{"theme":"dark","mcpServers":{"treemap":{"command":"treemap","args":["serve"]}}}"#,
        )
        .unwrap();

        let out = run_install("antigravity", Some(&cfg)).unwrap();
        assert!(
            out.contains("treemap"),
            "sibling server must be listed: {out}"
        );

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(
            parsed["theme"],
            serde_json::json!("dark"),
            "unrelated key must survive"
        );
        assert_eq!(
            parsed["mcpServers"]["treemap"]["command"],
            serde_json::json!("treemap"),
            "sibling server must survive"
        );
        assert!(parsed["mcpServers"]["castor"]["command"].is_string());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_updates_existing_entry_in_place() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(
            &cfg,
            r#"{"mcpServers":{"castor":{"command":"stale","args":["old"]}}}"#,
        )
        .unwrap();

        run_install("claude", Some(&cfg)).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        let spec = &parsed["mcpServers"]["castor"];
        assert_ne!(
            spec["command"],
            serde_json::json!("stale"),
            "stale entry must be replaced"
        );
        assert_eq!(spec["args"], serde_json::json!(["mcp"]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_os_command_detection() {
        // Windows-shaped commands.
        assert!(looks_like_windows_command(r"C:\LLM\castor.exe"));
        assert!(looks_like_windows_command("d:/tools/castor.exe"));
        assert!(looks_like_windows_command("castor.exe"));
        assert!(!looks_like_windows_command("/usr/local/bin/castor"));
        assert!(!looks_like_windows_command("castor"));
        // POSIX-shaped commands.
        assert!(looks_like_posix_command("/home/x/.castor/bin/castor"));
        assert!(looks_like_posix_command(
            "/mnt/d/usecastor/castor/target/release/castor"
        ));
        assert!(!looks_like_posix_command(r"C:\castor.exe"));
        assert!(!looks_like_posix_command("castor"));
    }

    #[test]
    fn install_replaces_cross_os_registration_and_still_merges() {
        // A registration written by the *other* OS (a shared home): the
        // merge must still succeed and replace it — the warning path is
        // stderr-only and must never fail the install.
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        let foreign = if cfg!(windows) {
            r#"{"mcpServers":{"castor":{"command":"/home/apath/castor/target/release/castor","args":["mcp"]}}}"#
        } else {
            // Backslashes are escaped (`\\`) so the fixture is valid JSON on
            // every platform: the command value is a Windows path, encoded
            // the way any JSON writer would encode it.
            r#"{"mcpServers":{"castor":{"command":"C:\\usecastor\\castor\\target\\release\\castor.exe","args":["mcp"]}}}"#
        };
        std::fs::write(&cfg, foreign).unwrap();
        run_install("antigravity", Some(&cfg)).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        let spec = &parsed["mcpServers"]["castor"];
        assert_eq!(spec["args"], serde_json::json!(["mcp"]));
        let cmd = spec["command"].as_str().unwrap();
        assert!(
            !cmd.contains("apath"),
            "foreign command must be replaced: {cmd}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_rejects_invalid_client() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        let err = run_install("gemini", Some(&cfg)).unwrap_err();
        assert!(err.contains("unknown client"), "{err}");
        assert!(!cfg.exists(), "no file may be written on a bad client");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_all_writes_both_targets() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        let out = run_install("all", Some(&cfg)).unwrap();
        // With a single override path both targets write the same file;
        // the summary must mention it twice (one line per target).
        assert_eq!(out.lines().count(), 2, "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- contracts subcommand tests -----------------------------------------

    #[test]
    fn contracts_parses_defaults() {
        let cli = Cli::parse_from(["castor", "contracts"]);
        match cli.command {
            Some(Command::Contracts {
                audience,
                format,
                out,
                check,
            }) => {
                assert_eq!(audience, "all");
                assert_eq!(format, "summary");
                assert!(out.is_none());
                assert!(!check);
            }
            other => panic!("expected Contracts, got {other:?}"),
        }
    }

    #[test]
    fn contracts_check_gate_passes() {
        let out = run_contracts("all", "summary", None, true).expect("drift gate must pass");
        assert!(out.contains("OK"), "{out}");
    }

    #[test]
    fn contracts_rejects_unknown_format_and_audience_paths() {
        let err = run_contracts("all", "yaml", None, false).unwrap_err();
        assert!(err.contains("unknown format"), "{err}");
        // An unknown audience is a typed error from `run_contracts`, never a
        // panic: the CLI validates before the filter kernel is reached.
        let err = run_contracts("bogus", "summary", None, false).unwrap_err();
        assert!(err.contains("unknown audience"), "{err}");
    }

    #[test]
    fn contracts_summary_json_html_render_clean() {
        let summary = run_contracts("all", "summary", None, false).unwrap();
        assert!(summary.contains("cloud.server-instructions"));
        assert!(summary.contains("local.tool.bash"));
        let json = run_contracts("cloud", "json", None, false).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(
            parsed
                .as_array()
                .unwrap()
                .iter()
                .all(|e| e["audience"] == "cloud")
        );
        let html = run_contracts("all", "html", None, false).unwrap();
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("cloud.server-instructions"));
    }

    #[test]
    fn contracts_out_writes_file() {
        let (dir, _guard) = install_tmp_dir();
        let out_path = dir.join("contracts.html");
        let summary =
            run_contracts("local", "html", Some(out_path.to_str().unwrap()), false).unwrap();
        assert!(summary.contains("wrote"), "{summary}");
        let html = std::fs::read_to_string(&out_path).unwrap();
        assert!(html.starts_with("<!doctype html>"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contracts_markdown_alias_renders_markdown() {
        // `markdown` is an alias of `full`: both render the markdown shape.
        let full = run_contracts("all", "full", None, false).unwrap();
        let markdown = run_contracts("all", "markdown", None, false).unwrap();
        assert_eq!(full, markdown);
        assert!(full.contains("cloud.server-instructions"));
    }

    #[tokio::test]
    async fn run_with_wait_prints_terminal_task_body() {
        // `wait` on a task that is already terminal on disk prints the
        // response body and exits 0 without ever contacting a server.
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(dir.clone());
        state.ensure().unwrap();
        let now = crate::platform::now_epoch_ms();
        let rec = task::registry::TaskRecord {
            id: "task_wait_done".into(),
            status: task::registry::TaskStatus::Completed,
            reason: Some("done cleanly".into()),
            output: Some("the full report".into()),
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "sess_wait".into(),
            pid: None,
            pid_scope: None,
            heartbeat: now,
            created_at: now,
            started_at: Some(now),
            ended_at: Some(now),
        };
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(
            state.tasks().join("task_wait_done.json"),
            serde_json::to_string_pretty(&rec).unwrap(),
        )
        .unwrap();

        let res = run_with(Cli::parse_from([
            "castor",
            "wait",
            "task_wait_done",
            "--state-dir",
            dir.to_str().unwrap(),
        ]))
        .await;
        assert!(res.is_ok(), "wait on a terminal task must succeed: {res:?}");
    }

    /// Serializes tests that mutate the process environment
    /// (`CASTOR_STATE_DIR` pins): the same lock `config::tests` pins under,
    /// so env-mutating tests in either module can never race each other.
    use crate::config::ENV_LOCK as SHARED_ENV_LOCK;

    #[tokio::test]
    async fn run_with_config_prints_effective_config() {
        // The `config` subcommand renders the effective config; with a
        // pinned (empty) state dir it succeeds from built-in defaults.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: the lock above serializes every env-mutating test;
            // no other thread reads the environment concurrently.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from(["castor", "config"])).await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "config must render from defaults: {res:?}");
        }
    }

    #[tokio::test]
    async fn run_with_sem_child_holds_then_releases_slot() {
        // The hidden `__sem_child` helper acquires a slot, prints HELD,
        // holds for the requested duration, then releases it.
        let (dir, _guard) = clean_tmp_dir();
        let res = run_with(Cli::parse_from([
            "castor",
            "__sem_child",
            dir.to_str().unwrap(),
            "task_sem_child_test",
            "--max-slots",
            "1",
            "--hold-secs",
            "1",
        ]))
        .await;
        assert!(res.is_ok(), "sem child must run to completion: {res:?}");
    }

    #[tokio::test]
    async fn run_server_start_without_launch_command_is_typed_error() {
        // `start` with no launch command configured reports the honest
        // `NoLaunchCommand` error instead of inventing a launcher.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let cfg = server_test_config(&state, 1);
        let err = run_server("start", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("server: "), "{err}");
        assert!(err.to_lowercase().contains("launch"), "{err}");
    }

    #[tokio::test]
    async fn run_server_start_on_healthy_engine_is_already_running() {
        // `start` against an already-healthy engine short-circuits as a
        // success ("engine already running"), never a boot attempt.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let port = start_models_mock(vec!["test-model".into()]).await;
        let cfg = server_test_config(&state, port);
        let (line, ok) = run_server("start", &cfg, &state, false).await.unwrap();
        assert_eq!(line, "engine already running");
        assert!(ok);
    }

    #[tokio::test]
    async fn run_server_stop_unowned_engine_reports_not_owned() {
        // `stop` with no stop_command and no engine.pid record refuses to
        // guess: the honest "not owned" error (the canary port is dead here).
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let cfg = server_test_config(&state, 1);
        let err = run_server("stop", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("server: "), "{err}");
        assert!(
            err.contains("not owned") || err.contains("no stop_command"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn run_server_stop_with_failing_stop_command_surfaces_error() {
        // A configured stop_command that exits non-zero surfaces its
        // failure verbatim (prefixed `server: `), never a silent success.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let mut cfg = server_test_config(&state, 1);
        if cfg!(windows) {
            cfg.stop_command = Some("cmd /c exit 7".into());
        } else {
            cfg.stop_command = Some("sh -c 'exit 7'".into());
        }
        let err = run_server("stop", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("server: "), "{err}");
        assert!(err.contains("7") || err.contains("exited"), "{err}");
    }

    #[tokio::test]
    async fn run_with_install_unknown_client_is_typed_error() {
        // The `install` dispatch shape: an unknown client fails fast with
        // the typed error (the arm itself only prints or exits).
        let err = run_install("nope", None).unwrap_err();
        assert!(err.contains("unknown client"), "{err}");
    }

    #[tokio::test]
    async fn run_with_stats_json_renders_empty_state() {
        // `stats --json` on an empty state dir renders the all-zero
        // projection as JSON. The state dir is pinned via the environment
        // (the stats arm reads `config::load()`).
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: the lock serializes env-mutating tests; no concurrent
            // thread reads the environment while the pin is held.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from(["castor", "stats", "--json", "--no-color"])).await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats --json must run on empty state");
        }
    }

    #[tokio::test]
    async fn run_with_stats_since_filter_parses() {
        // `--since 24h` parses into a `since_ms` bound and still renders.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "stats",
                "--json",
                "--since",
                "24h",
                "--no-color",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats --since must run");
        }
    }

    #[tokio::test]
    async fn run_with_stats_since_invalid_is_typed_error() {
        // An unparseable `--since` duration is a typed error, not a panic.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "stats",
                "--since",
                "not-a-duration",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            let err = res.unwrap_err().to_string();
            assert!(err.contains("--since"), "{err}");
        }
    }

    #[tokio::test]
    async fn run_with_status_server_singleton_lock_exits_cleanly() {
        // With the singleton lock already held, `status` prints one stderr
        // line and returns Ok(()): it never fights a live keeper.
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(dir.clone());
        state.ensure().unwrap();
        let holder = task::wait::StatusServer::new(&state);
        assert!(holder.try_acquire_lock(), "test must hold the lock first");

        let res = run_with(Cli::parse_from([
            "castor",
            "status",
            "--state-dir",
            dir.to_str().unwrap(),
            "--port",
            "0",
        ]))
        .await;
        holder.release_lock();
        assert!(res.is_ok(), "locked status must exit cleanly");
    }

    #[test]
    fn default_config_path_maps_clients_to_home_locations() {
        // The home-derived default paths for both known clients (the
        // override-based install tests never exercise this resolution).
        let claude = default_config_path("claude").unwrap();
        assert!(claude.ends_with(".claude.json"), "{}", claude.display());
        let anti = default_config_path("antigravity").unwrap();
        assert!(
            anti.ends_with(
                std::path::Path::new(".gemini")
                    .join("config")
                    .join("mcp_config.json")
            ),
            "{}",
            anti.display()
        );
    }

    #[test]
    fn merge_into_config_replaces_non_object_mcp_servers() {
        // A corrupt `mcpServers` value (not an object) is replaced with a
        // fresh object instead of failing the merge.
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(&cfg, r#"{"mcpServers": "not-an-object", "other": 1}"#).unwrap();
        let out = run_install("antigravity", Some(&cfg)).unwrap();
        assert!(out.contains("mcp_config.json"), "{out}");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert!(parsed["mcpServers"]["castor"]["command"].is_string());
        assert_eq!(parsed["other"], serde_json::json!(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_into_config_tolerates_utf8_bom() {
        // A UTF-8 BOM (common on Windows-authored config files) is stripped
        // before parsing: the merge succeeds instead of failing to parse.
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(&cfg, "\u{feff}{\"theme\": \"dark\"}").unwrap();
        let out = run_install("claude", Some(&cfg)).unwrap();
        assert!(out.contains("mcp_config.json"), "{out}");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed["theme"], serde_json::json!("dark"));
        assert!(parsed["mcpServers"]["castor"]["command"].is_string());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contracts_out_to_unwritable_path_is_typed_error() {
        // Writing the rendered contracts to a path inside a missing
        // directory fails with the typed `contracts:` prefix.
        let (dir, _guard) = install_tmp_dir();
        let missing = dir.join("no_such_dir").join("contracts.html");
        let err = run_contracts("all", "html", Some(missing.to_str().unwrap()), false).unwrap_err();
        assert!(err.contains("contracts: cannot write"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_with_stats_verify_passes_on_consistent_derivation() {
        // `stats --verify` re-derives cold and cached and compares: on an
        // empty state dir both derivations agree, so the verify prints OK.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: the lock serializes env-mutating tests; no concurrent
            // thread reads the environment while the pin is held.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from(["castor", "stats", "--verify"])).await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats --verify must pass on empty state");
        }
    }

    #[tokio::test]
    async fn run_with_stats_by_day_and_extremes_render() {
        // The `--by-day` and `--extremes` flags flow into the derivation
        // and still render the card (text mode, color disabled).
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "stats",
                "--by-day",
                "--extremes",
                "--live-only",
                "--no-color",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats card must render: {res:?}");
        }
    }

    #[tokio::test]
    async fn run_with_wait_without_state_dir_uses_config_default() {
        // `wait` without `--state-dir` resolves the state dir from the
        // config (pinned here via the environment); a terminal task on
        // disk still resolves without any server contact.
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(dir.clone());
        state.ensure().unwrap();
        let now = crate::platform::now_epoch_ms();
        let rec = task::registry::TaskRecord {
            id: "task_wait_default".into(),
            status: task::registry::TaskStatus::Completed,
            reason: Some("done".into()),
            output: None,
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "sess_wd".into(),
            pid: None,
            pid_scope: None,
            heartbeat: now,
            created_at: now,
            started_at: Some(now),
            ended_at: Some(now),
        };
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(
            state.tasks().join("task_wait_default.json"),
            serde_json::to_string_pretty(&rec).unwrap(),
        )
        .unwrap();

        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "wait",
                "task_wait_default",
                "--timeout-s",
                "1",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(
                res.is_ok(),
                "wait via config state dir must succeed: {res:?}"
            );
        }
    }

    #[cfg(feature = "mcp")]
    #[tokio::test(flavor = "current_thread")]
    async fn run_with_mcp_arm_is_wired_to_the_stdio_server() {
        // The `mcp` arm is wired to the stdio MCP server, but exercising
        // that arm in-process would call `rmcp::transport::stdio()`: on
        // POSIX that spawns an un-cancellable blocking `read(0, ...)` thread,
        // and dropping the future (e.g. under a timeout) leaves `Runtime::
        // drop` blocked forever on the `spawn_blocking` join handle — the
        // test hangs even on Linux/WSL2 CI. The end-to-end arm wiring is
        // covered out-of-process by `mcp::tests::default_subcommand_is_mcp_server`;
        // here we prove the dispatch contract deterministically:
        //   - `Cli::parse_from(["castor", "mcp"])` selects `Command::Mcp`;
        //   - an unset `command` falls back to the same arm
        //     (`run_with` does `cli.command.unwrap_or(Command::Mcp)`);
        //   - the stdio server itself completes an initialize handshake over
        //     an in-memory duplex pair, with the EOF path deterministic and
        //     process stdin never touched.
        let cli = Cli::parse_from(["castor", "mcp"]);
        assert!(
            matches!(cli.command, Some(Command::Mcp)),
            "`castor mcp` must dispatch to the MCP arm, got: {:?}",
            cli.command
        );
        assert!(
            Cli::parse_from(["castor"]).command.is_none(),
            "no subcommand must fall back to the MCP arm via unwrap_or"
        );

        // Exercise the server over a closed duplex pair: the client half is
        // dropped immediately, so the initialize handshake sees EOF and the
        // serve future terminates deterministically (no process stdin).
        use rmcp::transport::async_rw::AsyncRwTransport;
        let (client_half, server_half) = tokio::io::duplex(64);
        drop(client_half);
        let transport = AsyncRwTransport::<rmcp::RoleServer, _, _>::new_server(
            server_half,
            tokio::io::duplex(64).1,
        );
        let err = rmcp::serve_server(
            mcp::CastorMcpServer::new(mcp::DEFAULT_TOOL_PREFIX),
            transport,
        )
        .await
        .expect_err("a closed duplex half must fail the initialize handshake");
        assert!(
            matches!(
                err,
                rmcp::service::ServerInitializeError::ConnectionClosed(_)
            ),
            "closed duplex half must yield ConnectionClosed, got: {err:?}"
        );
    }
}
