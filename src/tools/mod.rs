//! Tool registry and dispatch.
//!
//! Provides [`CompositeExecutor`], the aggregate implementation of
//! [`crate::runner::ToolExecutor`] that routes tool calls to filesystem,
//! sandboxed shell, web search/fetch, or stdio extensions.
//!
//! Capability gates: the default build exposes the ten-tool workspace
//! surface (file I/O, search, shell, merged `job` + `web` tools, the
//! `execute` Code-Mode REPL, and the `finish` control-flow tool). The `ast`
//! feature gates the write-path AST syntax validation; the structural
//! `ast_search` / `ast_replace` tools are not advertised and remain reachable
//! only through their hidden `#[cfg(feature = "ast")]` dispatch arms.
//! On top of those, every build advertises the `finish` **control-flow**
//! termination tool ([`FINISH_TOOL_NAME`]): it is not a workspace tool — the
//! session runner intercepts it in Phase 4 to resolve the terminal outcome —
//! but the executor carries a safe fallback arm for it.

#[cfg(feature = "ast")]
pub mod ast;
pub mod codemode;
pub mod extensions;
pub mod fs;
#[cfg(feature = "ast")]
pub mod graph;
pub mod sandbox;
pub mod shell;
pub mod web;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use self::extensions::ExtensionBridge;
use self::fs::FsExecutor;
use self::web::WebClient;
use crate::config::SandboxConfig;
use crate::engine::ToolSchema;
use crate::runner::{ToolError, ToolExecutor, ToolOutcome};
use codemode::Codemode;

/// Safe wall-clock bounds for a single `bash` tool call (1 s ..= 5 min).
/// A `timeout_ms` above the cap would let one hung command pin an execution
/// slot for half an hour; values below the floor are raised so a trivial
/// command is never killed before it can spawn.
pub const BASH_TIMEOUT_MS_MIN: u64 = 1_000;
pub const BASH_TIMEOUT_MS_MAX: u64 = 300_000;

/// Hard ceiling on `web_search`'s model-supplied `num_results`: the engine
/// clamps further, but the dispatch layer never hands it an absurd request.
const MAX_WEB_SEARCH_NUM_RESULTS: u64 = 50;

/// Clamp a `bash` `timeout_ms` into [`BASH_TIMEOUT_MS_MIN`,
/// [`BASH_TIMEOUT_MS_MAX`]].
pub fn clamp_bash_timeout_ms(ms: u64) -> u64 {
    ms.clamp(BASH_TIMEOUT_MS_MIN, BASH_TIMEOUT_MS_MAX)
}

/// The explicit termination tool name.
///
/// `finish` is a *control-flow* tool, not a workspace tool: the session runner
/// intercepts it in Phase 4 (it is never routed into the 3-phase workspace
/// dispatch) and uses it to resolve the terminal [`crate::runner::SessionResult`].
/// When all required work and verification are done, the model calls
/// `finish(summary)` with its final grounded report instead of ending with
/// plain narration. Normal sessions intercept it in
/// [`crate::runner::session`]; this constant is the single source of truth for
/// its name so the schema, the session loop, and the salvage pass all agree.
pub const FINISH_TOOL_NAME: &str = "finish";

/// The aggregate tool executor providing all built-in capabilities and extensions.
pub struct CompositeExecutor {
    workspace_root: PathBuf,
    /// The active task's working directory (canonicalized). Relative filesystem
    /// paths and the `bash` child's cwd resolve against this; when unset, they
    /// fall back to [`Self::workspace_root`].
    cwd: Option<PathBuf>,
    fs: FsExecutor,
    web: WebClient,
    brave_api_key: Option<String>,
    extensions: Option<ExtensionBridge>,
    /// The per-session Code-Mode REPL worker holder: one persistent Python 3
    /// worker per executor, spawned lazily on the first `execute` call.
    codemode: Codemode,
    /// Per-session background job registry: `bash` promotions and
    /// `run_in_background` spawns live here, and the `job_*` tools operate on
    /// it. Shared across clones of the executor handle so a nested
    /// `tools.bash` call sees the same jobs.
    jobs: Arc<shell::jobs::BackgroundJobRegistry>,
    /// Foreground `bash` timeout in ms from the loaded config (default 30_000):
    /// the `timeout_ms` argument defaults to this when omitted.
    bash_timeout_ms: u64,
    /// Whether a foreground `bash` that outlives its timeout is promoted into
    /// the background registry instead of killed (config
    /// `bash_bg_promote_on_timeout`, default true).
    bash_bg_promote_on_timeout: bool,
    /// The sandbox knobs every child spawn (shell, codemode) scrubs its
    /// environment with (config `sandbox_*` keys).
    sandbox_cfg: SandboxConfig,
}

impl CompositeExecutor {
    /// Create a new executor for the given workspace root, with optional extension bridge.
    pub fn new(
        workspace_root: impl Into<PathBuf>,
        extensions: Option<ExtensionBridge>,
    ) -> Result<Self, fs::FsError> {
        Self::with_config(workspace_root, None, None, extensions)
    }

    /// Create a new executor with explicit search configuration.
    pub fn with_config(
        workspace_root: impl Into<PathBuf>,
        searxng_url: Option<String>,
        brave_api_key: Option<String>,
        extensions: Option<ExtensionBridge>,
    ) -> Result<Self, fs::FsError> {
        let root = crate::platform::to_host_path(workspace_root.into());
        let loaded = crate::config::load().ok();
        let state_dir = loaded.as_ref().map(|l| l.config.state_dir.clone());
        let bash_timeout_ms = loaded.as_ref().map_or(30_000, |l| l.config.bash_timeout_ms);
        let bash_bg_promote_on_timeout = loaded
            .as_ref()
            .is_none_or(|l| l.config.bash_bg_promote_on_timeout);
        let sandbox_cfg = loaded
            .as_ref()
            .map(|l| SandboxConfig::from_config(&l.config))
            .unwrap_or_default();
        let policy = sandbox::SandboxPolicy::for_workspace_with_config(
            &root,
            state_dir.as_deref(),
            &sandbox_cfg,
        );
        // The span-scoped syntax gate only exists with the `ast` feature; the
        // builder method is cfg-gated in lockstep so slim builds compile.
        #[cfg(feature = "ast")]
        let ast_gate_mode = loaded.as_ref().map_or_default(|l| l.config.ast_gate_mode);
        #[cfg(feature = "ast")]
        let fs = FsExecutor::with_policy(policy).with_ast_gate_mode(ast_gate_mode);
        #[cfg(not(feature = "ast"))]
        let fs = FsExecutor::with_policy(policy);
        let searx_base =
            searxng_url.or_else(|| crate::tools::web::DEFAULT_SEARXNG.map(str::to_string));
        let mut web = WebClient::with_base_urls(searx_base, None);
        // Provider wall-clock ceiling from the loaded config (default 10s): a
        // hung provider can never stall the tool call beyond it.
        web.set_search_timeout_secs(
            loaded
                .as_ref()
                .map(|l| l.config.web_search_timeout_secs)
                .unwrap_or(10),
        );
        Ok(Self {
            fs,
            workspace_root: root.clone(),
            cwd: None,
            web,
            brave_api_key,
            extensions,
            codemode: Codemode::new(root, sandbox_cfg.clone()),
            jobs: Arc::new(shell::jobs::BackgroundJobRegistry::new()),
            bash_timeout_ms,
            bash_bg_promote_on_timeout,
            sandbox_cfg,
        })
    }

    /// Set the active task's working directory (canonicalized through the OS
    /// symlink layer). When set, relative `read_file` / `write_file` /
    /// `edit_file` / `list_dir` / `search_code` / `ast_search` / `ast_replace`
    /// paths resolve against it, and the `bash` tool spawns its child in it.
    /// When unset, all of these fall back to the workspace root — so an
    /// omitted `cwd` preserves the prior behavior exactly.
    ///
    /// The value is canonicalized so a symlinked cwd (e.g. a user-relocated
    /// `/home/user -> /data/home`) and a differently-cased volume spelling
    /// both compare consistently against the sandbox's allowed roots and
    /// report a stable, printable path to the model.
    pub fn with_cwd(mut self, cwd: PathBuf) -> Self {
        let canonical = dunce::canonicalize(&cwd).unwrap_or_else(|_| cwd.clone());
        self.fs = self.fs.clone().with_base(Some(canonical.clone()));
        self.cwd = Some(canonical);
        self
    }

    /// The base directory relative filesystem tools resolve against: the
    /// active task cwd when one is set (`with_cwd`), otherwise the workspace
    /// root. The AST tools resolve their `path` argument against this so they
    /// honor the same cwd contract as `read_file` / `search_code`.
    /// `ast_search` / `ast_replace` — the only callers, so this helper is
    /// cfg-gated with them to stay dead-code-free in slim builds.
    #[cfg(feature = "ast")]
    fn resolution_root(&self) -> PathBuf {
        self.cwd
            .clone()
            .unwrap_or_else(|| self.workspace_root.clone())
    }

    /// Set an explicit WebClient (useful for testing with mock base URLs).
    pub fn with_web_client(mut self, web: WebClient) -> Self {
        self.web = web;
        self
    }

    /// Override the web-search provider wall-clock ceiling (seconds).
    pub fn with_web_search_timeout(mut self, secs: u64) -> Self {
        self.web.set_search_timeout_secs(secs);
        self
    }

    /// Return the list of all available tool schemas (builtins + extensions).
    ///
    /// Extension schemas are appended after the builtin schemas.
    /// Because the extension bridge can freeze its tool set in an order that
    /// depends on async spawn timing, we sort the extension slice by
    /// `schema.name` deterministically so the full schema list (and therefore
    /// the Turn-1 prompt) is byte-for-byte stable across sessions — a warm KV
    /// prefix that resumed sessions reuse for cache hits.
    pub fn tool_schemas(&self) -> Vec<ToolSchema> {
        let mut schemas = builtin_tool_schemas();
        // Availability gate: on airgapped hosts (no Brave key, unreachable
        // SearXNG) the search mode can only fail, so `web` is re-advertised
        // as the fetch-only variant (url + pages) instead of dropping the
        // tool entirely — fetching stays useful even when searching cannot.
        if let Some(i) = schemas
            .iter()
            .position(|s| s.name == "web")
            .filter(|_| !self.web_search_advertised())
        {
            schemas[i] = web_tool_schema(false);
        }
        if let Some(ref ext) = self.extensions {
            let mut ext_schemas = ext.tool_schemas();
            ext_schemas.sort_by(|a, b| a.name.cmp(&b.name));
            schemas.extend(ext_schemas);
        }
        schemas
    }

    /// Whether `web_search` is advertised by [`Self::tool_schemas`]: false
    /// when neither a Brave API key nor a reachable SearXNG endpoint exists
    /// (see [`web::web_search_available`]). Test builds short-circuit to
    /// `true` so schema tests stay deterministic regardless of host network
    /// state; the availability decision itself is unit-tested directly in
    /// `web.rs` (Brave key / reachable loopback listener / closed port).
    fn web_search_advertised(&self) -> bool {
        if cfg!(test) {
            return true;
        }
        web::web_search_available(self.web.searxng_base(), self.brave_api_key.as_deref())
    }

    /// Gracefully shut down the extension bridge's children (closing each
    /// transport and killing any process group that refuses to close) and take
    /// the bridge out of the executor, so the executor's own `Drop` never has
    /// to fall back to the synchronous kill path. Idempotent: a second call on
    /// an executor whose bridge was already taken is a no-op.
    pub async fn shutdown_extensions(&mut self) {
        if let Some(bridge) = self.extensions.take() {
            bridge.shutdown_all().await;
        }
    }

    /// The `(job_id, command)` pairs of every live background job, for the
    /// session finish guard to report (or refuse to finish with) stragglers.
    pub fn active_background_jobs(&self) -> Vec<(String, String)> {
        self.jobs.active_jobs()
    }

    /// `job_output`: read a background job's captured stdout/stderr from an
    /// incremental cursor, optionally waiting up to `wait_ms` for exit.
    async fn job_output(&self, args: &Value) -> Result<ToolOutcome, ToolError> {
        let job_id = args.get("job_id").and_then(|v| v.as_str()).unwrap_or("");
        let job = self.jobs.get(job_id).ok_or_else(|| ToolError::Execute {
            name: "job_output".to_string(),
            message: format!("unknown job_id: {job_id}"),
        })?;
        let wait_ms = args.get("wait_ms").and_then(|v| v.as_u64()).unwrap_or(0);
        // Clamp the wait to the tool layer's own ceiling: a caller-supplied
        // duration can never park a tool call beyond one minute.
        let wait_ms = wait_ms.min(60_000);
        if wait_ms > 0 {
            job.wait_exit(Duration::from_millis(wait_ms)).await;
        }
        let tail_lines = args
            .get("tail_lines")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(80);

        let mut text = String::new();
        match job.exit_code() {
            Some(code) => text.push_str(&format!("job {job_id}: exited with code {code}\n")),
            None => text.push_str(&format!("job {job_id}: running\n")),
        }
        for (label, stream) in [
            ("stdout", shell::jobs::Stream::Stdout),
            ("stderr", shell::jobs::Stream::Stderr),
        ] {
            let (full, _) = job.read_stream(stream, 0);
            let body = if tail_lines == 0 {
                String::new()
            } else {
                let lines: Vec<&str> = full.lines().collect();
                if lines.len() > tail_lines {
                    let omitted = lines.len() - tail_lines;
                    format!(
                        "[... {omitted} earlier lines omitted ...]\n{}",
                        lines[lines.len() - tail_lines..].join("\n")
                    )
                } else {
                    full
                }
            };
            if !body.trim().is_empty() {
                text.push_str(&format!("--- {label} ---\n{body}\n"));
            }
        }
        if job.truncated() {
            text.push_str("[output truncated: a stream exceeded its capture cap]\n");
        }
        Ok(ToolOutcome::ok(text))
    }

    /// `job_kill`: terminate a background job's whole process tree.
    fn job_kill(&self, args: &Value) -> Result<ToolOutcome, ToolError> {
        let job_id = args.get("job_id").and_then(|v| v.as_str()).unwrap_or("");
        let job = self.jobs.get(job_id).ok_or_else(|| ToolError::Execute {
            name: "job_kill".to_string(),
            message: format!("unknown job_id: {job_id}"),
        })?;
        job.kill();
        Ok(ToolOutcome::ok(format!(
            "Killed background job {job_id} (process tree terminated)."
        )))
    }

    /// `job_list`: one line per live background job.
    fn render_job_list(&self) -> String {
        let active = self.jobs.active_jobs();
        if active.is_empty() {
            return "No background jobs.".to_string();
        }
        let mut lines = vec!["Background jobs:".to_string()];
        for (id, command) in active {
            lines.push(format!("  {id}: {command}"));
        }
        lines.join("\n")
    }

    /// Unified `job` handler for the merged background-job tool. Modes:
    /// no/blank `job_id` → list live jobs; `job_id` + `kill=true` → terminate
    /// the process tree (kill wins over wait_ms/tail_lines); `job_id` alone →
    /// read captured output. A `kill` without a resolvable `job_id` is a
    /// typed error, never a silent list. The hidden alias `job_kill` forces
    /// kill mode so legacy callers keep their exact semantics.
    async fn job_tool(&self, name: &str, args: &Value) -> Result<ToolOutcome, ToolError> {
        let job_id = args
            .get("job_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let kill =
            name == "job_kill" || args.get("kill").and_then(|v| v.as_bool()).unwrap_or(false);
        if job_id.is_empty() {
            if kill {
                return Err(ToolError::Execute {
                    name: name.to_string(),
                    message: "job_id is required when kill=true".to_string(),
                });
            }
            return Ok(ToolOutcome::ok(self.render_job_list()));
        }
        if kill {
            return self.job_kill(&json!({ "job_id": job_id }));
        }
        // Read mode: forward the trimmed job_id plus the optional read knobs
        // so the output path never sees untrimmed ids.
        let mut read_args = serde_json::Map::new();
        read_args.insert("job_id".to_string(), json!(job_id));
        for key in ["wait_ms", "tail_lines"] {
            if let Some(v) = args.get(key) {
                read_args.insert(key.to_string(), v.clone());
            }
        }
        self.job_output(&Value::Object(read_args)).await
    }

    /// Unified `web` handler: `url` fetches; a single-token URL-shaped
    /// `query` auto-routes to fetch; a plain `query` searches; neither is a
    /// typed guiding error. `web_search` / `web_fetch` aliases carry
    /// identical argument shapes and route through [`web_route`].
    async fn web_tool(&self, name: &str, args: &Value) -> Result<ToolOutcome, ToolError> {
        let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
        let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
        match web_route(url, query) {
            WebRoute::Fetch(target) => {
                let page_range = args.get("pages").and_then(|v| v.as_str());
                match self.web.fetch_docs(&target, page_range).await {
                    Ok(res) => Ok(ToolOutcome::ok(res.markdown)),
                    Err(e) => Err(ToolError::Execute {
                        name: name.to_string(),
                        message: e.to_string(),
                    }),
                }
            }
            WebRoute::Search => {
                if !self.web_search_advertised() {
                    return Err(ToolError::Execute {
                        name: name.to_string(),
                        message: "Web search is unavailable on this host (no reachable SearXNG/Brave backend); pass `url` to fetch a page instead.".to_string(),
                    });
                }
                let limit = args
                    .get("num_results")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(10)
                    .min(MAX_WEB_SEARCH_NUM_RESULTS) as usize;
                let category = args.get("category").and_then(|v| v.as_str());
                match self
                    .web
                    .web_search(query, self.brave_api_key.as_deref(), category, Some(limit))
                    .await
                {
                    Ok(outcome) => {
                        if outcome.results.is_empty() {
                            Ok(ToolOutcome::ok("No search results found.".to_string()))
                        } else {
                            let mut lines = Vec::new();
                            for (i, r) in outcome.results.iter().take(limit).enumerate() {
                                lines.push(format!(
                                    "{}. [{}]({})\n   {}",
                                    i + 1,
                                    r.title,
                                    r.url,
                                    r.snippet
                                ));
                            }
                            Ok(ToolOutcome::ok(lines.join("\n\n")))
                        }
                    }
                    Err(e) => Err(ToolError::Execute {
                        name: name.to_string(),
                        message: e.to_string(),
                    }),
                }
            }
            WebRoute::NoneProvided => Err(ToolError::Execute {
                name: name.to_string(),
                message: "Pass `query` to search the web or `url` to fetch a page.".to_string(),
            }),
        }
    }
}

/// Pure routing decision for the merged `web` tool (unit-testable without
/// network): `url` wins; a single-token `http(s)://` `query` auto-routes to
/// fetch; a plain `query` searches; neither is the guiding-error route.
/// A `query` containing whitespace is NEVER treated as a bare URL, even when
/// it starts with a scheme — "https://x.dev how do I ..." is a search.
enum WebRoute {
    Fetch(String),
    Search,
    NoneProvided,
}

fn web_route(url: &str, query: &str) -> WebRoute {
    let url = url.trim();
    let query = query.trim();
    if !url.is_empty() {
        return WebRoute::Fetch(url.to_string());
    }
    if !query.is_empty() {
        let url_like = (query.starts_with("http://") || query.starts_with("https://"))
            && !query.chars().any(char::is_whitespace);
        if url_like {
            return WebRoute::Fetch(query.to_string());
        }
        return WebRoute::Search;
    }
    WebRoute::NoneProvided
}

/// The unified `web` tool schema. `search=true` advertises both modes
/// (query + url); `search=false` is the fetch-only variant substituted by
/// [`CompositeExecutor::tool_schemas`] when no search backend is available
/// (availability-gated advertisement, mirroring the SSRF-consistent probe).
fn web_tool_schema(search: bool) -> ToolSchema {
    let mut properties = serde_json::Map::new();
    if search {
        properties.insert(
            "query".to_string(),
            json!({ "type": "string", "description": "Search query (SearXNG/Brave). A value that starts with http:// or https:// is fetched as a URL instead." }),
        );
        properties.insert(
            "num_results".to_string(),
            json!({ "type": "integer", "description": "Number of search results to return (default: 10)" }),
        );
        properties.insert(
            "category".to_string(),
            json!({ "type": "string", "description": "Optional search category: 'general', 'science', 'it' (routes to specialized engines like arXiv/Crossref/DBLP in SearXNG)" }),
        );
    }
    properties.insert(
        "url".to_string(),
        json!({ "type": "string", "description": "URL of the page or PDF to fetch as clean Markdown/UTF-8 text" }),
    );
    properties.insert(
        "pages".to_string(),
        json!({ "type": "string", "description": "Optional page range for PDF documents (e.g. '1-3', 'all', '5'). Defaults to first 3 pages." }),
    );
    let mut parameters = serde_json::Map::new();
    parameters.insert("type".to_string(), json!("object"));
    parameters.insert("properties".to_string(), Value::Object(properties));
    if !search {
        parameters.insert("required".to_string(), json!(["url"]));
    }
    let description = if search {
        "Web research: pass `query` to search (SearXNG/Brave) or `url` to fetch a page or PDF as clean Markdown. A `query` that is itself a URL is fetched."
    } else {
        "Fetch a URL and convert HTML or PDF content into clean readable Markdown/UTF-8 text. (Web search is unavailable on this host.)"
    };
    ToolSchema {
        name: "web".to_string(),
        description: description.to_string(),
        parameters: Value::Object(parameters),
    }
}

/// The standard set of built-in tool schemas exposed to the model.
///
/// The default surface is the ten-tool workspace set: `read_file`,
/// `write_file`, `edit_file`, `list_dir`, `search_code`, `bash`, the merged
/// `job` tool, the merged `web` tool, the `execute` Code-Mode REPL, and the
/// `finish` control-flow termination tool. The structural AST tools are
/// deliberately not advertised (hidden dispatch arms remain); `web`
/// degrades to a fetch-only schema when no search backend is available.
pub fn builtin_tool_schemas() -> Vec<ToolSchema> {
    // The `edit_file` and `write_file` descriptions depend on the `ast` feature gate:
    // with `ast`, writes pass an in-memory AST syntax gate before commit; without it,
    // they perform direct filesystem operations without AST validation.
    #[cfg(feature = "ast")]
    const EDIT_FILE_DESC: &str = "Replace an exact substring in a file, validating the rewritten content with in-memory AST syntax before committing. Target must match uniquely unless replace_all is true. Unknown parameters are rejected; batch items require an explicit new_string (\"\" is an intentional deletion).";
    #[cfg(not(feature = "ast"))]
    const EDIT_FILE_DESC: &str = "Replace an exact substring in a file. Target must match uniquely unless replace_all is true.";

    #[cfg(feature = "ast")]
    const WRITE_FILE_DESC: &str = "Create or overwrite a file on disk, checking code syntax with an in-memory AST gate: malformed content is written with an appended AST warning unless the gate is configured Strict (creates parent directories automatically). Prefer edit_file for surgical changes to existing files.";
    #[cfg(not(feature = "ast"))]
    const WRITE_FILE_DESC: &str = "Create or overwrite a file on disk (creates parent directories automatically). Prefer edit_file for surgical changes to existing files.";

    // `mut` is needed only for the feature-gated `push` block below (`ast`);
    // allow the warning on builds where it is off.
    #[allow(unused_mut)]
    let mut schemas = vec![
        ToolSchema {
            name: "read_file".to_string(),
            description: "Read a file from disk (whole file or 1-based line range; omitting end_line reads up to the default ceiling of 300 lines). Output is byte-budgeted: a long window is cleanly truncated (~10 KiB of numbered lines plus an outline of the unread tail) so it never spills to disk. Natively extracts text from PDFs and loads images (.png, .jpg, .webp, .gif, .bmp) for visual inspection. Prefer targeted line ranges, ast_search, or search_code over broad whole-file reads or repeated small reads on the same file.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Relative or absolute file path" },
                    "start_line": { "type": "integer", "description": "1-based starting line number (optional)" },
                    "end_line": { "type": "integer", "description": "1-based ending line number (optional)" }
                },
                "required": ["path"]
            }),
        },
        ToolSchema {
            name: "write_file".to_string(),
            description: WRITE_FILE_DESC.to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Relative or absolute file path" },
                    "content": { "type": "string", "description": "Full file content to write" },
                    "overwrite": { "type": "boolean", "description": "Whether to overwrite existing file (default: true)" }
                },
                "required": ["path", "content"]
            }),
        },
        ToolSchema {
            name: "edit_file".to_string(),
            description: EDIT_FILE_DESC.to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Target file path" },
                    "old_string": { "type": "string", "description": "Exact text to find and replace" },
                    "new_string": { "type": "string", "description": "Exact replacement text" },
                    "replace_all": { "type": "boolean", "description": "Replace all occurrences if true (default: false)" },
                    "edits": {
                        "type": "array",
                        "description": "Optional batch form: an array of {old_string, new_string} objects applied atomically (all targets must match uniquely; no write happens unless every edit applies). Takes precedence over the single-edit old_string/new_string form when present. Each item must carry an explicit new_string (\"\" is an intentional deletion); unknown keys are rejected.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": { "type": "string" },
                                "new_string": { "type": "string" }
                            },
                            "required": ["old_string", "new_string"]
                        }
                    }
                },
                "required": ["path"]
            }),
        },
        ToolSchema {
            name: "list_dir".to_string(),
            description: "List entries in a directory (sorted alphabetically, categorized by [dir]/[file]).".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Directory path (default: current workspace)" },
                    "max_depth": { "type": "integer", "description": "Maximum directory traversal depth (default: 2)" }
                }
            }),
        },
        ToolSchema {
            name: "search_code".to_string(),
            description: "Search for literal patterns across workspace files with deterministic sorted output. Prefer over bash grep/rg.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Text pattern to search for" },
                    "path": { "type": "string", "description": "Subdirectory to limit search (default: current workspace)" },
                    "max_results": { "type": "integer", "description": "Maximum matches to return (default: 25)" }
                },
                "required": ["query"]
            }),
        },
        ToolSchema {
            name: "bash".to_string(),
            // Canonical description from the contract registry
            // (`crate::contracts::local`): single source of truth for the
            // shell boundary clause.
            description: crate::contracts::local::BASH_TOOL_DESCRIPTION.to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command line to execute" },
                    "timeout_ms": { "type": "integer", "description": "Execution timeout in milliseconds (default: config bash_timeout_ms, 30000; clamped into 1000..=300000). On timeout the command is promoted to a background job (the `job` tool then reads or kills it) unless promotion is disabled by config bash_bg_promote_on_timeout" },
                    "run_in_background": { "type": "boolean", "description": "Spawn the command directly as a background job and return its job_id without waiting (default: false)" }
                },
                "required": ["command"]
            }),
        },
        ToolSchema {
            name: "job".to_string(),
            description: "Control the session's background jobs: omit job_id to list live jobs; pass job_id to read a job's captured stdout/stderr (tail-bounded, optional wait_ms); pass job_id with kill=true to terminate its whole process tree (kill takes precedence over wait_ms/tail_lines).".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "job_id": { "type": "string", "description": "Job id returned by bash (run_in_background or timeout promotion). Omit to list live jobs." },
                    "kill": { "type": "boolean", "description": "With job_id: terminate the job's entire process tree instead of reading output (default: false)" },
                    "wait_ms": { "type": "integer", "description": "Wait up to this many milliseconds for the job to exit before reading (default: 0; clamped to 60000)" },
                    "tail_lines": { "type": "integer", "description": "Keep only the last N lines per stream (default: 80; 0 omits stream bodies)" }
                }
            }),
        },
        web_tool_schema(true),
        Codemode::tool_schema(),
        ToolSchema {
            name: FINISH_TOOL_NAME.to_string(),
            description: "Complete the task and return your final grounded summary to your cloud peer. Always call this tool once all required work and verification are done; do not end with plain text alone.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "summary": { "type": "string", "description": "Concise, grounded final report covering changes, verification results, and exact file/line references." }
                },
                "required": ["summary"],
                "additionalProperties": false
            }),
        },
    ];

    // `ast_search` / `ast_replace` are deliberately NOT advertised: lifetime
    // telemetry shows 14 + 0 calls across 146k+ tool invocations. The ast-grep
    // machinery stays compiled for the write_file/edit_file AST syntax gate,
    // and the hidden dispatch arms below keep the structural tools reachable
    // (and unit-tested) without paying schema tokens on every turn.
    schemas
}

#[async_trait]
impl ToolExecutor for CompositeExecutor {
    /// The session's live background jobs (`job_id`, `command`), for the
    /// finish guard to report stragglers before a session ends.
    fn active_background_jobs(&self) -> Vec<(String, String)> {
        self.jobs.active_jobs()
    }

    async fn execute(&self, name: &str, args_json: &str) -> Result<ToolOutcome, ToolError> {
        let args: Value = serde_json::from_str(args_json).map_err(|e| ToolError::Execute {
            name: name.to_string(),
            message: format!("invalid JSON args: {e}"),
        })?;

        match name {
            // Filesystem tools
            "read_file" | "write_file" | "edit_file" | "list_dir" | "search_code" => {
                self.fs.execute_values(name, &args).await
            }

            // Shell execution
            "bash" => {
                let missing = |key: &str| ToolError::Execute {
                    name: name.to_string(),
                    message: format!(
                        "Unknown parameter '{key}' for bash (use 'command'). Accepted parameters: command, timeout_ms, run_in_background."
                    ),
                };
                let cmd = match args.get("command") {
                    Some(v) => v.as_str(),
                    None => {
                        // Every other key is rejected rather than silently
                        // executing an empty command string: `cmd` and any
                        // typo carry the pointing hint.
                        let key = args
                            .as_object()
                            .and_then(|obj| obj.keys().next().map(String::from))
                            .unwrap_or_else(|| "command".to_string());
                        return Err(missing(&key));
                    }
                };
                let Some(cmd) = cmd else {
                    return Err(missing("command"));
                };
                // Clamp into safe bounds so a single hung command can never
                // pin an execution slot for 30 minutes.
                let timeout_ms = args
                    .get("timeout_ms")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(self.bash_timeout_ms);
                let timeout = Duration::from_millis(clamp_bash_timeout_ms(timeout_ms));

                // The active task cwd (canonicalized by `with_cwd`) is the
                // child's working directory when set; an unset cwd falls back
                // to the workspace root, so an omitted cwd is a no-op.
                let cwd = self.cwd.as_deref().unwrap_or(&self.workspace_root);

                // Explicit background spawn: register the child directly and
                // return its job id without waiting for output.
                if args
                    .get("run_in_background")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    let job =
                        shell::jobs::spawn_background(&self.jobs, cmd, cwd, &self.sandbox_cfg)
                            .await
                            .map_err(|e| ToolError::Execute {
                                name: name.to_string(),
                                message: e.to_string(),
                            })?;
                    return Ok(ToolOutcome::ok(format!(
                        "Started background job {} (pid {}). Use job(job_id={}) to inspect its output, or job(job_id={}, kill=true) to stop it.",
                        job.id(),
                        job.pid(),
                        job.id(),
                        job.id()
                    )));
                }

                match shell::run_async(
                    cmd,
                    cwd,
                    timeout,
                    self.bash_bg_promote_on_timeout,
                    &self.jobs,
                    &self.sandbox_cfg,
                )
                .await
                {
                    Ok(out) => {
                        let mut text = String::new();
                        if out.exit_code != 0 {
                            use std::fmt::Write;
                            let _ = writeln!(text, "(exit code {})", out.exit_code);
                        }
                        if !out.stdout.is_empty() {
                            text.push_str(&out.stdout);
                        }
                        if !out.stderr.is_empty() {
                            if !text.is_empty() && !text.ends_with('\n') {
                                text.push('\n');
                            }
                            text.push_str("stderr:\n");
                            text.push_str(&out.stderr);
                        }
                        if text.is_empty() {
                            text = "(empty output)".to_string();
                        }
                        if out.truncated {
                            text.push_str("\n[output truncated]");
                        }
                        Ok(ToolOutcome::ok(text))
                    }
                    Err(e) => Err(ToolError::Execute {
                        name: name.to_string(),
                        message: e.to_string(),
                    }),
                }
            }

            // AST tools (feature-gated). Tree-sitter parsing is CPU-bound
            // synchronous work, so it runs on the blocking pool
            // (`tokio::task::spawn_blocking`) to keep the reactor free.
            #[cfg(feature = "ast")]
            "ast_search" => {
                let pattern = args
                    .get("pattern")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let lang = args
                    .get("lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let path = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let root = self.resolution_root();
                let search = tokio::task::spawn_blocking(move || {
                    ast::ast_search(&root, &pattern, &lang, path.as_deref())
                })
                .await;
                match search {
                    Ok(Ok(matches)) => {
                        if matches.is_empty() {
                            Ok(ToolOutcome::ok("No matches found.".to_string()))
                        } else {
                            const MAX_AST_MATCH_CHARS: usize = 500;
                            let mut lines: Vec<String> = Vec::new();
                            let mut truncation_notice: Option<String> = None;
                            for m in matches {
                                // Sentinel entry appended by `ast_search` when
                                // the MAX_MATCHES cap was hit: render it as an
                                // explicit truncation notice instead of a match.
                                if m.file == ast::TRUNCATED_NOTICE_FILE {
                                    truncation_notice = Some(format!(
                                        "[truncated: {} more match(es) not shown; narrow the pattern or path]",
                                        m.line
                                    ));
                                    continue;
                                }
                                let text = m.text.trim();
                                let snippet = if text.chars().count() > MAX_AST_MATCH_CHARS {
                                    let mut s: String =
                                        text.chars().take(MAX_AST_MATCH_CHARS).collect();
                                    s.push_str(" ... [truncated]");
                                    s
                                } else {
                                    text.to_string()
                                };
                                lines.push(format!("{}:{}: {}", m.file, m.line, snippet));
                            }
                            if let Some(notice) = truncation_notice {
                                lines.push(notice);
                            }
                            Ok(ToolOutcome::ok(lines.join("\n")))
                        }
                    }
                    Ok(Err(e)) => Err(ToolError::Execute {
                        name: name.to_string(),
                        message: e.to_string(),
                    }),
                    // `spawn_blocking` panicked (or the runtime shut down
                    // mid-search); surface it as an execute error rather
                    // than swallowing it.
                    Err(join_err) => Err(ToolError::Execute {
                        name: name.to_string(),
                        message: format!("ast_search task failed: {join_err}"),
                    }),
                }
            }

            #[cfg(feature = "ast")]
            "ast_replace" => {
                let pattern = args
                    .get("pattern")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let replacement = args
                    .get("replacement")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let lang = args
                    .get("lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let path = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let root = self.resolution_root();
                let replace = tokio::task::spawn_blocking(move || {
                    ast::ast_replace(&root, &pattern, &replacement, &lang, path.as_deref())
                })
                .await;
                match replace {
                    Ok(Ok(summary)) => {
                        let mut text = format!(
                            "Replaced {} occurrence(s) across {} file(s) (applied: {}, rolled back: {}).",
                            summary.replacements,
                            summary.files_applied,
                            summary.applied.len(),
                            summary.rolled_back.len()
                        );
                        // Surface per-file IO/parse errors instead of hiding them.
                        for err in &summary.errors {
                            text.push_str(&format!("\n[error] {err}"));
                        }
                        Ok(ToolOutcome::ok(text))
                    }
                    Ok(Err(e)) => Err(ToolError::Execute {
                        name: name.to_string(),
                        message: e.to_string(),
                    }),
                    // `spawn_blocking` panicked (or the runtime shut down
                    // mid-replace); surface it as an execute error rather
                    // than swallowing it.
                    Err(join_err) => Err(ToolError::Execute {
                        name: name.to_string(),
                        message: format!("ast_replace task failed: {join_err}"),
                    }),
                }
            }

            // Unified web tool. `web_search` / `web_fetch` remain as hidden
            // dispatch aliases (never advertised, never in contracts) so warm
            // sessions and model priors keep working after the merge.
            "web" | "web_search" | "web_fetch" => self.web_tool(name, &args).await,

            // Background job control: list, inspect, and terminate the
            // session's backgrounded commands through one `job` tool.
            // `job_output` / `job_list` / `job_kill` remain as hidden dispatch
            // aliases for the same warm-session/prior-compatibility reason.
            "job" | "job_output" | "job_list" | "job_kill" => self.job_tool(name, &args).await,

            // Code-Mode REPL: the per-session persistent Python worker.
            // Nested `tools.<name>` calls route back through `self.execute`,
            // preserving full sandbox / AST gate / shell scanner enforcement.
            codemode::TOOL_NAME => {
                if !codemode::python3_available() {
                    return Err(ToolError::Execute {
                        name: codemode::TOOL_NAME.to_string(),
                        message: "no Python 3 interpreter (python3 / python >= 3) found on PATH; the execute tool is unavailable on this host".to_string(),
                    });
                }
                self.codemode.run(self, args_json).await
            }

            // Explicit termination: a control-flow tool, never a workspace
            // action. Normal sessions intercept `finish` in
            // `crate::runner::session` Phase 4, so this arm is a safe fallback
            // for the rare caller that routes it here directly (e.g. the
            // salvage retry path): it acknowledges completion without
            // touching the workspace.
            FINISH_TOOL_NAME => Ok(ToolOutcome::ok("Task completed.".to_string())),

            // Dynamic extensions
            other => {
                if let Some(ref ext) = self.extensions {
                    match ext.call(other, args_json).await {
                        Ok((text, is_error)) => Ok(ToolOutcome { text, is_error }),
                        Err(e) => Err(ToolError::Execute {
                            name: name.to_string(),
                            message: e.to_string(),
                        }),
                    }
                } else {
                    Err(ToolError::Execute {
                        name: name.to_string(),
                        message: format!("unknown tool: {name}"),
                    })
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_workspace() -> (PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new("castor_tools_test");
        (guard.path().to_path_buf(), guard)
    }

    /// The `bash` tool schema must carry the boundary clause: the shell is for
    /// its sanctioned uses (builds, git, Python, CLIs), never a workaround for
    /// a denied file/path operation. This is the routing-side reinforcement of
    /// the binding-denial protocol (system-prompt invariant + denial directive).
    #[test]
    fn bash_schema_forbids_re_denial_bypass() {
        let schemas = builtin_tool_schemas();
        let bash = schemas
            .iter()
            .find(|s| s.name == "bash")
            .expect("bash schema present");
        for needle in [
            "Do NOT use bash for reading files",
            "Do NOT use it to re-run a file or path operation that a dedicated tool refused",
            "binding sandbox decisions",
            "your cloud peer or the operator",
        ] {
            assert!(
                bash.description.contains(needle),
                "bash schema missing '{needle}': {}",
                bash.description
            );
        }
    }

    /// `with_cwd` must be *live*, not dormant: setting the active task cwd
    /// re-baselines relative filesystem-path resolution to it, and the worker
    /// calls it for every dispatch (`run_job_with_engine`). This proves it by
    /// showing the same relative `read_file` fails while `cwd` is unset
    /// (resolved against the workspace root) and succeeds once `cwd` points at
    /// the subdirectory that actually holds the file.
    #[tokio::test]
    async fn with_cwd_rebases_relative_reads() {
        let (ws, _guard) = temp_workspace();
        let sub = ws.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("marker.txt"), "hello-cwd\n").unwrap();

        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        // Unset cwd: a relative path resolves against the workspace root,
        // where `marker.txt` does not exist, so the read is refused.
        let before = executor
            .execute("read_file", r#"{"path":"marker.txt"}"#)
            .await;
        assert!(
            matches!(&before, Err(ToolError::Execute { .. })),
            "expected read_file to fail with cwd unset (resolves to {}): {before:?}",
            ws.display()
        );

        // Live cwd: the same relative read now resolves against the subdirectory
        // and returns the file. Proves the worker's `with_cwd` call is effective.
        let executor = executor.with_cwd(sub);
        let after = executor
            .execute("read_file", r#"{"path":"marker.txt"}"#)
            .await;
        match after {
            Ok(out) => assert!(
                out.text.contains("hello-cwd"),
                "with_cwd must make the relative read resolve into the cwd: {out:?}"
            ),
            Err(e) => panic!("with_cwd must make the relative read succeed: {e:?}"),
        }
    }

    /// The worker anchors the executor at the dispatch's explicit `cwd`
    /// (canonicalized, no walk-up to a parent `.git`/`Cargo.toml`), so an
    /// executor rooted at a subdirectory of a parent repo must deny
    /// `list_dir`/`read_file`/`write_file` against the parent and `../`
    /// escapes, while normal relative and in-cwd operations keep working.
    #[tokio::test]
    async fn executor_rooted_at_subdir_denies_parent_escapes() {
        let (parent, _guard) = temp_workspace();
        std::fs::create_dir_all(parent.join(".git")).unwrap();
        std::fs::write(parent.join("parent.txt"), "parent-secret\n").unwrap();
        let sub = parent.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("marker.txt"), "hello-sub\n").unwrap();

        let executor = CompositeExecutor::new(&sub, None).expect("failed to create executor");
        let parent_slash = parent.display().to_string().replace('\\', "/");

        // In-cwd relative read and listing work.
        let in_cwd = executor
            .execute("read_file", r#"{"path":"marker.txt"}"#)
            .await
            .expect("in-cwd relative read must succeed");
        assert!(in_cwd.text.contains("hello-sub"), "{in_cwd:?}");
        let listed = executor
            .execute("list_dir", r#"{"path":"."}"#)
            .await
            .expect("in-cwd list_dir must succeed");
        assert!(listed.text.contains("marker.txt"), "{listed:?}");

        // Absolute parent paths are denied (read and list).
        let parent_abs = json!({"path": parent_slash}).to_string();
        assert!(
            matches!(
                executor.execute("list_dir", &parent_abs).await,
                Err(ToolError::Execute { .. })
            ),
            "list_dir(parent) must be denied for a subdir-rooted executor"
        );
        let parent_file = json!({"path": format!("{parent_slash}/parent.txt")}).to_string();
        assert!(
            matches!(
                executor.execute("read_file", &parent_file).await,
                Err(ToolError::Execute { .. })
            ),
            "read_file(parent/parent.txt) must be denied"
        );

        // `../` escapes are denied for reads, lists, and writes.
        assert!(
            matches!(
                executor.execute("read_file", r#"{"path":"../parent.txt"}"#).await,
                Err(ToolError::Execute { .. })
            ),
            "read_file(../parent.txt) must be denied"
        );
        assert!(
            matches!(
                executor.execute("list_dir", r#"{"path":".."}"#).await,
                Err(ToolError::Execute { .. })
            ),
            "list_dir(..) must be denied"
        );
        assert!(
            matches!(
                executor
                    .execute(
                        "write_file",
                        r#"{"path":"../escape.txt","content":"escaped"}"#,
                    )
                    .await,
                Err(ToolError::Execute { .. })
            ),
            "write_file(../escape.txt) must be denied"
        );
        assert!(!parent.join("escape.txt").exists(), "escape write landed");

        // In-cwd writes still land.
        executor
            .execute(
                "write_file",
                r#"{"path":"edited.txt","content":"in-sub"}"#,
            )
            .await
            .expect("in-cwd write must succeed");
        assert_eq!(
            std::fs::read_to_string(sub.join("edited.txt")).unwrap(),
            "in-sub"
        );
    }

    #[tokio::test]
    async fn composite_executor_executes_fs_and_bash() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        // Check schemas list: the merged 10-tool default surface (6 workspace
        // tools + `job` + `web` + `execute` code-mode REPL + `finish`
        // control-flow tool). The structural AST tools and the pre-merge
        // job/web splits are no longer advertised.
        let schemas = executor.tool_schemas();
        assert_eq!(schemas.len(), 10);
        let names: Vec<&str> = schemas.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"read_file"));
        assert!(names.contains(&"write_file"));
        assert!(names.contains(&"edit_file"));
        assert!(names.contains(&"list_dir"));
        assert!(names.contains(&"search_code"));
        assert!(names.contains(&"bash"));
        assert!(names.contains(&"job"));
        assert!(names.contains(&"web"));
        assert!(names.contains(&codemode::TOOL_NAME));
        assert!(names.contains(&FINISH_TOOL_NAME));
        for removed in [
            "ast_search",
            "ast_replace",
            "job_output",
            "job_list",
            "job_kill",
            "web_search",
            "web_fetch",
        ] {
            assert!(
                !names.contains(&removed),
                "{removed} must not be advertised"
            );
        }

        // Write a file
        let write_res = executor
            .execute(
                "write_file",
                r#"{"path": "hello.txt", "content": "hello world"}"#,
            )
            .await
            .unwrap();
        assert!(write_res.text.contains("hello.txt"));

        // Read the file back
        let read_res = executor
            .execute("read_file", r#"{"path": "hello.txt"}"#)
            .await
            .unwrap();
        assert!(read_res.text.contains("hello world"));

        // Edit the file and verify diff snippet
        let edit_res = executor
            .execute(
                "edit_file",
                r#"{"path": "hello.txt", "old_string": "world", "new_string": "rust"}"#,
            )
            .await
            .unwrap();
        assert!(edit_res.text.contains("Replaced 1 occurrence(s)"));
        assert!(edit_res.text.contains("```diff"));
        assert!(edit_res.text.contains("- world"));
        assert!(edit_res.text.contains("+ rust"));

        // List dir
        let list_res = executor
            .execute("list_dir", r#"{"path": "."}"#)
            .await
            .unwrap();
        assert!(list_res.text.contains("hello.txt"));

        // Search code
        let search_res = executor
            .execute("search_code", r#"{"query": "hello"}"#)
            .await
            .unwrap();
        assert!(search_res.text.contains("hello.txt"));

        // Execute bash
        let bash_res = executor
            .execute("bash", r#"{"command": "echo 'from bash'"}"#)
            .await
            .unwrap();
        assert!(bash_res.text.contains("from bash"));

        // Bash failure exit code
        let bash_fail = executor
            .execute("bash", r#"{"command": "exit 42"}"#)
            .await
            .unwrap();
        assert!(bash_fail.text.contains("(exit code 42)"));

        // Edit failure on missing target returns ToolError::Execute
        let edit_err = executor
            .execute(
                "edit_file",
                r#"{"path": "hello.txt", "old_string": "not_there", "new_string": "x"}"#,
            )
            .await
            .unwrap_err();
        let ToolError::Execute { ref message, .. } = edit_err;
        assert!(message.contains("Target content not found"));

        // Unknown tool returns error
        let err = executor
            .execute("non_existent_tool", r#"{}"#)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Execute { .. }));

        let _ = std::fs::remove_dir_all(&ws);
    }

    /// The unified `job` tool covers all three legacy modes (list / read /
    /// kill-with-precedence) and the promotion ack teaches the merged name;
    /// the legacy aliases keep routing into the same handler.
    #[tokio::test]
    async fn unified_job_tool_modes_and_legacy_aliases() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        // No job_id → list mode (empty registry).
        let listed = executor.execute("job", "{}").await.expect("job list mode");
        assert!(
            listed.text.contains("No background jobs"),
            "{}",
            listed.text
        );

        // Spawn one sleeper and exercise read + kill through `job`.
        let started = executor
            .execute(
                "bash",
                r#"{"command": "sleep 300", "run_in_background": true}"#,
            )
            .await
            .expect("background spawn");
        assert!(
            started.text.contains("Use job(job_id="),
            "promotion ack must teach the merged tool: {}",
            started.text
        );
        let job_id = started
            .text
            .split("job ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or_default()
            .to_string();
        assert!(!job_id.is_empty(), "start ack must carry a job id");

        let read = executor
            .execute("job", &format!("{{\"job_id\": \"{job_id}\"}}"))
            .await
            .expect("job read mode");
        assert!(
            read.text.contains("running") || read.text.contains(&job_id),
            "{}",
            read.text
        );

        // kill=true takes precedence over wait_ms/tail_lines.
        let killed = executor
            .execute(
                "job",
                &format!("{{\"job_id\": \"{job_id}\", \"kill\": true, \"wait_ms\": 60000}}"),
            )
            .await
            .expect("job kill mode");
        assert!(
            killed.text.contains("Killed background job"),
            "{}",
            killed.text
        );

        // Legacy alias still routes into the same handler.
        let alias_list = executor.execute("job_list", "{}").await.unwrap();
        assert!(
            alias_list.text.contains("No background jobs"),
            "{}",
            alias_list.text
        );
    }

    /// The unified `web` tool: neither argument is a typed guiding error, and
    /// the fetch-only schema variant drops the search params while requiring
    /// `url`.
    #[tokio::test]
    async fn unified_web_tool_dispatch_rules() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        let err = executor
            .execute("web", "{}")
            .await
            .expect_err("neither query nor url must be a typed error");
        let msg = format!("{err:?}");
        assert!(msg.contains("Pass `query`"), "guiding error: {msg}");

        // Fetch-only variant: url + pages, url required, no search params.
        let fetch_only = web_tool_schema(false);
        assert_eq!(fetch_only.name, "web");
        let props = fetch_only
            .parameters
            .get("properties")
            .and_then(|p| p.as_object())
            .expect("properties object");
        assert!(props.contains_key("url") && props.contains_key("pages"));
        assert!(!props.contains_key("query"));
        let req = fetch_only
            .parameters
            .get("required")
            .and_then(|r| r.as_array())
            .expect("required array");
        assert_eq!(req.len(), 1);

        // Full variant carries both modes.
        let full = web_tool_schema(true);
        let props = full
            .parameters
            .get("properties")
            .and_then(|p| p.as_object())
            .expect("properties object");
        for key in ["query", "url", "num_results", "category", "pages"] {
            assert!(props.contains_key(key), "missing {key}");
        }
    }

    /// P1-1 regression: a whitespace-containing `query` that starts with a
    /// URL scheme is a search, never a bare-URL fetch; `url` always wins;
    /// blank/absent inputs take the guiding-error route.
    #[test]
    fn web_route_prefers_url_and_rejects_multi_token_url_queries() {
        assert!(matches!(
            web_route("", "https://doc.rust-lang.org/std how to use Send"),
            WebRoute::Search
        ));
        assert!(matches!(
            web_route("", "https://example.dev/page"),
            WebRoute::Fetch(t) if t == "https://example.dev/page"
        ));
        assert!(matches!(
            web_route("https://a.dev/x", "rust traits"),
            WebRoute::Fetch(t) if t == "https://a.dev/x"
        ));
        assert!(matches!(web_route("", "rust send trait"), WebRoute::Search));
        assert!(matches!(web_route("", "   "), WebRoute::NoneProvided));
        assert!(matches!(web_route("", ""), WebRoute::NoneProvided));
    }

    /// P1-2 regression: `kill` without a resolvable `job_id` is a typed
    /// error, never a silent list; the legacy `job_kill` alias follows the
    /// same rule; plain list mode still works.
    #[tokio::test]
    async fn job_kill_requires_a_job_id() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");
        for args in [r#"{"kill": true}"#, r#"{"job_id": "  ", "kill": true}"#] {
            let err = executor
                .execute("job", args)
                .await
                .expect_err("kill without job_id must error");
            let msg = format!("{err:?}");
            assert!(
                msg.contains("job_id is required when kill=true"),
                "unexpected error for {args}: {msg}"
            );
        }
        let err = executor
            .execute("job_kill", r#"{"job_id": ""}"#)
            .await
            .expect_err("alias kill without job_id must error");
        assert!(format!("{err:?}").contains("job_id is required when kill=true"));
        let ok = executor.execute("job", "{}").await.expect("list mode");
        assert!(ok.text.contains("No background jobs"), "{}", ok.text);
    }

    #[cfg(feature = "ast")]
    #[tokio::test]
    async fn ast_search_truncates_per_match_at_500_chars() {
        let (ws, _guard) = temp_workspace();
        let long_body = "x".repeat(700);
        std::fs::write(
            ws.join("long.rs"),
            format!("fn big_match() {{ let s = \"{long_body}\"; }}\n"),
        )
        .unwrap();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        let out = executor
            .execute(
                "ast_search",
                r#"{"pattern":"fn big_match() { $$$BODY }","lang":"rs"}"#,
            )
            .await
            .unwrap()
            .text;
        assert!(
            out.contains("... [truncated]"),
            "expected truncation: {out}"
        );
        let match_part = out.split_once(": ").unwrap().1;
        let prefix = match_part.strip_suffix(" ... [truncated]").unwrap();
        assert_eq!(
            prefix.chars().count(),
            500,
            "per-match snippet must cap at 500 chars"
        );

        let _ = std::fs::remove_dir_all(&ws);
    }

    /// `ast_search` / `ast_replace` must resolve their `path` argument against
    /// the active task cwd (`with_cwd`), not the workspace root — the same
    /// contract `read_file` / `search_code` already honor.
    #[cfg(feature = "ast")]
    #[tokio::test]
    async fn ast_tools_resolve_paths_against_active_cwd() {
        let (ws, _guard) = temp_workspace();
        let sub = ws.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("a.rs"), "fn target_fn() {\n    let x = 1;\n}\n").unwrap();

        let executor = CompositeExecutor::new(&ws, None)
            .expect("failed to create executor")
            .with_cwd(sub.clone());

        // Search scoped to a file inside the cwd: resolves against the cwd.
        let out = executor
            .execute(
                "ast_search",
                r#"{"pattern":"fn target_fn() { $$$BODY }","lang":"rs","path":"a.rs"}"#,
            )
            .await
            .expect("ast_search must resolve the path against the active cwd");
        assert!(
            out.text.contains("target_fn"),
            "expected a match from sub/a.rs: {}",
            out.text
        );

        // Replace inside the same file: also resolved against the cwd.
        let res = executor
            .execute(
                "ast_replace",
                r#"{"pattern":"let x = 1;","replacement":"let x = 42;","lang":"rs","path":"a.rs"}"#,
            )
            .await
            .expect("ast_replace must resolve the path against the active cwd");
        assert!(res.text.contains("Replaced"), "got: {}", res.text);
        let updated = std::fs::read_to_string(sub.join("a.rs")).unwrap();
        assert!(
            updated.contains("let x = 42;"),
            "replacement must land in sub/a.rs: {updated}"
        );

        let _ = std::fs::remove_dir_all(&ws);
    }

    /// A foreground `bash` that outlives its timeout is promoted into the
    /// background registry instead of killed; `job_output(wait_ms=...)` then
    /// observes the promoted job reach completion and return its output.
    #[tokio::test]
    async fn foreground_timeout_promotes_to_background_job() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        // 1s timeout against a 3s sleeper that prints its marker on the way
        // out: promotion must hand back immediately with the job id.
        let promoted = executor
            .execute(
                "bash",
                r#"{"command": "echo PROMOTED_MARKER; sleep 3", "timeout_ms": 1000}"#,
            )
            .await
            .expect("promotion returns Ok, not a tool error");
        assert!(
            promoted
                .text
                .contains("Command moved to background (job_id: "),
            "expected the promotion notice: {}",
            promoted.text
        );
        assert!(
            promoted.text.contains("Do not start another copy"),
            "promotion notice must warn against duplicate starts: {}",
            promoted.text
        );
        let job_id = promoted
            .text
            .split("job_id: ")
            .nth(1)
            .and_then(|rest| rest.split([',', ')']).next())
            .unwrap_or_default()
            .trim()
            .to_string();
        assert!(!job_id.is_empty(), "promotion notice must carry a job_id");

        // The job is live right after promotion...
        let list = executor.execute("job_list", "{}").await.unwrap();
        assert!(
            list.text.contains(&job_id),
            "job_list must show the promoted job: {}",
            list.text
        );

        // ...and `job_output(wait_ms=...)` observes it finish and prints the
        // marker the sleeper emitted before exiting.
        let observed = executor
            .execute(
                "job_output",
                &format!("{{\"job_id\": \"{job_id}\", \"wait_ms\": 8000}}"),
            )
            .await
            .unwrap();
        assert!(
            observed.text.contains("exited with code 0"),
            "job_output must report the exit: {}",
            observed.text
        );
        assert!(
            observed.text.contains("PROMOTED_MARKER"),
            "job_output must carry the captured stdout: {}",
            observed.text
        );

        // An exited job leaves the active list.
        let after = executor.execute("job_list", "{}").await.unwrap();
        assert!(
            !after.text.contains(&job_id),
            "an exited job must leave job_list: {}",
            after.text
        );
    }

    /// A command that sleeps past the foreground timeout and THEN prints its
    /// marker: the pump tasks must keep feeding the promoted job so
    /// `job_output(wait_ms=...)` observes post-promotion output.
    #[tokio::test]
    async fn post_promotion_output_reaches_the_job() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        // 1s timeout against a command that sleeps 3s and only then echoes.
        let promoted = executor
            .execute(
                "bash",
                r#"{"command": "sleep 3; echo POST_PROMOTION_MARKER", "timeout_ms": 1000}"#,
            )
            .await
            .expect("promotion returns Ok, not a tool error");
        let job_id = promoted
            .text
            .split("job_id: ")
            .nth(1)
            .and_then(|rest| rest.split([',', ')']).next())
            .unwrap_or_default()
            .trim()
            .to_string();
        assert!(!job_id.is_empty(), "promotion notice must carry a job_id");

        // The marker is emitted strictly after the promotion instant, so it
        // can only reach the job through the still-running capture tasks.
        let observed = executor
            .execute(
                "job_output",
                &format!("{{\"job_id\": \"{job_id}\", \"wait_ms\": 8000}}"),
            )
            .await
            .unwrap();
        assert!(
            observed.text.contains("exited with code 0"),
            "job_output must report the exit: {}",
            observed.text
        );
        assert!(
            observed.text.contains("POST_PROMOTION_MARKER"),
            "post-promotion stdout must land in the job: {}",
            observed.text
        );
    }

    /// The exact production promotion scenario: a Python one-liner prints
    /// before the foreground timeout promotes it to `job-0`, sleeps past the
    /// promotion instant, then prints again. Both markers must reach the job
    /// and the job must transition to `exited (0)`.
    #[tokio::test]
    async fn promoted_python_marker_survives_promotion_and_exits_clean() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");
        // `python3` is the Unix spelling; the Windows host resolves `python`.
        let command = if cfg!(windows) {
            "python -c \"import time; print('BEFORE_PROMO', flush=True); time.sleep(4); print('AFTER_PROMO_OK', flush=True)\""
        } else {
            "python3 -c \"import time; print('BEFORE_PROMO', flush=True); time.sleep(4); print('AFTER_PROMO_OK', flush=True)\""
        };
        let promoted = executor
            .execute(
                "bash",
                &serde_json::json!({"command": command, "timeout_ms": 2500}).to_string(),
            )
            .await
            .expect("promotion returns Ok, not a tool error");
        assert!(
            promoted
                .text
                .contains("Command moved to background (job_id: "),
            "expected the promotion notice: {}",
            promoted.text
        );
        let job_id = promoted
            .text
            .split("job_id: ")
            .nth(1)
            .and_then(|rest| rest.split([',', ')']).next())
            .unwrap_or_default()
            .trim()
            .to_string();
        assert!(!job_id.is_empty(), "promotion notice must carry a job_id");

        // The pre-promotion marker is already captured; the post-promotion
        // marker can only arrive through the capture tasks that outlive the
        // promotion. Poll with bounded waits until the job exits: a single
        // long `wait_ms` would mask a job whose exit waiter never fires.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut observed = executor
            .execute(
                "job_output",
                &format!("{{\"job_id\": \"{job_id}\", \"wait_ms\": 2000}}"),
            )
            .await
            .expect("job_output on a promoted job succeeds");
        while !observed.text.contains("exited with code") && tokio::time::Instant::now() < deadline
        {
            observed = executor
                .execute(
                    "job_output",
                    &format!("{{\"job_id\": \"{job_id}\", \"wait_ms\": 2000}}"),
                )
                .await
                .expect("job_output on a promoted job succeeds");
        }
        assert!(
            observed.text.contains("BEFORE_PROMO"),
            "pre-promotion stdout must land in the job: {}",
            observed.text
        );
        assert!(
            observed.text.contains("AFTER_PROMO_OK"),
            "post-promotion stdout must land in the job: {}",
            observed.text
        );
        assert!(
            observed.text.contains("exited with code 0"),
            "the job must transition to a clean exit: {}",
            observed.text
        );
        // An exited job leaves the active list.
        let list = executor.execute("job_list", "{}").await.unwrap();
        assert!(
            !list.text.contains(&job_id),
            "an exited job must leave job_list: {}",
            list.text
        );
    }

    /// `run_in_background: true` spawns directly into the registry; `job_list`
    /// shows it and `job_kill` terminates the sleeper cleanly.
    #[tokio::test]
    async fn run_in_background_then_list_and_kill() {
        let (ws, _guard) = temp_workspace();
        let executor = CompositeExecutor::new(&ws, None).expect("failed to create executor");

        let started = executor
            .execute(
                "bash",
                r#"{"command": "sleep 300", "run_in_background": true}"#,
            )
            .await
            .expect("background spawn succeeds");
        assert!(
            started.text.contains("Started background job"),
            "expected the background-start ack: {}",
            started.text
        );
        let job_id = started
            .text
            .split("job ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or_default()
            .to_string();
        assert!(!job_id.is_empty(), "start ack must carry a job id");

        let list = executor.execute("job_list", "{}").await.unwrap();
        assert!(
            list.text.contains(&job_id) && list.text.contains("sleep 300"),
            "job_list must show the live sleeper: {}",
            list.text
        );

        let killed = executor
            .execute("job_kill", &format!("{{\"job_id\": \"{job_id}\"}}"))
            .await
            .expect("job_kill on a live job succeeds");
        assert!(
            killed.text.contains("Killed background job"),
            "{}",
            killed.text
        );

        // After the kill the job is no longer live.
        let after = executor.execute("job_list", "{}").await.unwrap();
        assert!(
            !after.text.contains(&job_id),
            "a killed job must leave job_list: {}",
            after.text
        );

        // Unknown job ids are typed errors on both tools.
        let err = executor
            .execute("job_kill", r#"{"job_id": "job-does-not-exist"}"#)
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Execute { .. }));
    }

    /// Background jobs must survive a workspace path containing spaces (the
    /// child cwd is passed through quoting untouched) and a non-git temp dir.
    #[tokio::test]
    async fn background_job_in_path_with_spaces_non_git_dir() {
        let base = std::env::temp_dir().join(format!(
            "castor job spaces {} {}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis()
        ));
        std::fs::create_dir_all(&base).unwrap();

        let executor = CompositeExecutor::new(&base, None).expect("failed to create executor");
        let out = executor
            .execute("bash", r#"{"command": "pwd && echo SPACES_OK"}"#)
            .await
            .expect("bash runs in a spaced cwd");
        assert!(out.text.contains("SPACES_OK"), "{}", out.text);

        let started = executor
            .execute(
                "bash",
                r#"{"command": "echo BG_SPACES && sleep 30", "run_in_background": true}"#,
            )
            .await
            .expect("background spawn in a spaced cwd");
        let job_id = started
            .text
            .split("job ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or_default()
            .to_string();
        assert!(!job_id.is_empty());
        // Poll under a 5s deadline: the first background output read races the
        // child's startup, and a chatty scheduler can stretch that under full
        // parallel test load.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut observed = executor
            .execute(
                "job_output",
                &format!("{{\"job_id\": \"{job_id}\", \"wait_ms\": 50}}"),
            )
            .await
            .unwrap();
        while !observed.text.contains("BG_SPACES") && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            observed = executor
                .execute(
                    "job_output",
                    &format!("{{\"job_id\": \"{job_id}\", \"wait_ms\": 50}}"),
                )
                .await
                .unwrap();
        }
        assert!(
            observed.text.contains("BG_SPACES"),
            "spaced-cwd job output must stream: {}",
            observed.text
        );
        executor
            .execute("job_kill", &format!("{{\"job_id\": \"{job_id}\"}}"))
            .await
            .unwrap();

        let _ = std::fs::remove_dir_all(&base);
    }
}
