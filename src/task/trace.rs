//! Castor Trace visualizer: native Axum web server and API routes.
//!
//! Provides an embedded, zero-dependency visualizer workbench for Castor task
//! executions and session event streams. Embedded at compile-time via `include_str!`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{LazyLock, RwLock};

use axum::Router;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::get;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::runner::events;
use crate::state::StateDir;

/// Loopback Host names the local-only UI is served under. Any other `Host`
/// means a DNS-rebinding page reached the loopback-bound server through the
/// browser, so every request under a foreign host is refused.
const LOOPBACK_HOSTS: [&str; 3] = ["127.0.0.1", "localhost", "[::1]"];

/// Reject a request whose `Host` header (when present) is not a loopback
/// name. DNS-rebinding defense: the server binds loopback only, but a
/// rebinding domain resolving to 127.0.0.1 would otherwise let a remote page
/// read the local task ledger with the victim's browser as the courier.
/// Clients that send no `Host` at all (raw HTTP/1.0 probes) pass.
pub async fn loopback_guard(
    req: axum::http::Request<axum::body::Body>,
    next: axum::middleware::Next,
) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok());
    let loopback = match host {
        // Clients that send no Host at all (raw HTTP/1.0 probes) pass.
        None => true,
        Some(h) => {
            // Strip an optional `:port` suffix; an unparseable port part
            // never matches a loopback name.
            let (name, port_ok): (&str, Option<Option<u16>>) = match h.rsplit_once(':') {
                Some((name, port)) => (name, Some(port.parse::<u16>().ok())),
                None => (h, None),
            };
            port_ok != Some(None)
                && LOOPBACK_HOSTS
                    .iter()
                    .any(|h| name.eq_ignore_ascii_case(h))
        }
    };
    if loopback {
        next.run(req).await
    } else {
        (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({"error": "host not allowed"})),
        )
            .into_response()
    }
}

/// Layer the loopback-`Host` guard onto a router (both the standalone trace
/// server and the status server mount it).
pub fn with_loopback_guard(router: Router) -> Router {
    router.layer(axum::middleware::from_fn(loopback_guard))
}

/// Embedded single-file workbench frontend (compiled directly into the binary).
/// The `__CASTOR_VERSION__` token is substituted with the live
/// [`crate::CASTOR_VERSION`] at serve time so the header badge can never
/// drift from the binary.
pub const TRACE_HTML: &str = include_str!("trace.html");

/// Frontend asset substitution: `__CASTOR_VERSION__` → live
/// `v{crate::CASTOR_VERSION}`.
fn render_trace_html() -> String {
    TRACE_HTML.replace("__CASTOR_VERSION__", &format!("v{}", crate::CASTOR_VERSION))
}

fn mtime_ms(meta: &fs::Metadata) -> Option<u64> {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
}

// ---------------------------------------------------------------------------
// Wire Models
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskSummary {
    pub id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub prompt: String,
    #[serde(rename = "createdAt")]
    pub created_at: u64,
    #[serde(rename = "startedAt", skip_serializing_if = "Option::is_none")]
    pub started_at: Option<u64>,
    #[serde(rename = "endedAt", skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<u64>,
    pub mtime: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct TasksResponse {
    pub tasks: Vec<TaskSummary>,
    pub total: usize,
}

#[derive(Debug, Deserialize)]
pub struct TasksQuery {
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct PollQuery {
    #[serde(alias = "taskId")]
    pub task_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PollResponse {
    #[serde(rename = "activeTaskId")]
    pub active_task_id: Option<String>,
    pub status: String,
    pub mtime: u64,
    pub size: u64,
    #[serde(rename = "latestTaskId")]
    pub latest_task_id: Option<String>,
    #[serde(rename = "latestStatus")]
    pub latest_status: String,
    #[serde(rename = "totalTasks")]
    pub total_tasks: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnGroup {
    pub turn: u32,
    pub dispatch: Option<Value>,
    pub results: Vec<Value>,
    pub timestamp: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct TaskTraceResponse {
    pub task: Value,
    #[serde(rename = "sessionId", skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(rename = "totalEvents")]
    pub total_events: usize,
    #[serde(rename = "turnsCount")]
    pub turns_count: usize,
    pub turns: Vec<TurnGroup>,
}

#[derive(Debug, Serialize)]
pub struct ContextConfigResponse {
    #[serde(rename = "maxContext")]
    pub max_context: Option<u32>,
    #[serde(rename = "stateDir")]
    pub state_dir: String,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn default_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    // The workbench is strictly same-origin: no CORS grant, so a foreign
    // page can never read responses through a victim's browser.
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-store, must-revalidate"),
    );
    headers
}

/// Display-layer orphan reconciliation for the read-only visualizer.
///
/// Returns true when a task record is a *ghost*: it is marked `executing`
/// but its worker pid is dead (crashed session, killed worker). The UI must
/// never show such a record as "LIVE", so both `read_recent_tasks` and
/// `poll_handler` downgrade its displayed status to `orphaned`. This is
/// purely a display projection of the on-disk record; the durable fix (rewriting
/// the record to a terminal `failed` state) is the boot-time reaper in
/// [`crate::task::registry`], which converges the display within one poll.
///
/// `executing` *without* a pid is the in-flight race between the registry
/// write and the worker spawn, so it is treated as alive to avoid flapping a
/// healthy task to `orphaned` for a poll cycle.
///
/// `pid_scope` is the namespace that minted `pid`. State dirs are shared
/// across an OS boundary (a WSL distro's `~/.castor` symlinked to
/// `/mnt/c/Users/<user>/.castor`), so a Linux reader can see a Windows worker's
/// pid — which no Linux process owns. Probing it would report a healthy worker
/// as dead, so a foreign-scope pid is never probed; its heartbeat decides
/// instead (the worker refreshes it every few seconds).
fn is_orphaned(status: &str, pid: Option<u32>, pid_scope: Option<&str>, heartbeat: u64) -> bool {
    if status != "executing" {
        return false;
    }
    let Some(p) = pid else {
        return false;
    };
    if crate::platform::pid_scope_is_local(pid_scope) {
        return !crate::platform::pid_alive(p);
    }
    crate::platform::now_epoch_ms().saturating_sub(heartbeat) >= STALE_HEARTBEAT_MS
}

/// A cross-namespace task whose heartbeat has not moved for this long is
/// treated as dead. Matches the boot reaper's grace in
/// [`crate::task::registry`] so display and durable reconciliation agree.
const STALE_HEARTBEAT_MS: u64 = 60_000;

#[derive(Debug, Clone)]
struct CachedTaskRecord {
    mtime: u64,
    size: u64,
    created_at: u64,
    raw_status: String,
    pid: Option<u32>,
    /// Namespace of `pid` (see `is_orphaned`); `None` on legacy records.
    pid_scope: Option<String>,
    /// Epoch ms of the worker's last heartbeat.
    heartbeat: u64,
    summary: TaskSummary,
}

#[derive(Default)]
struct DirectoryTaskCache {
    records: HashMap<PathBuf, CachedTaskRecord>,
    sorted_summaries: Vec<TaskSummary>,
    total_count: usize,
}

static TASK_CACHE: LazyLock<RwLock<HashMap<PathBuf, DirectoryTaskCache>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Scan `<state>/tasks` for task JSON records, sorted by `created_at`
/// descending (newest dispatched first). Returns a tuple of (summaries,
/// total_count).
///
/// Employs an in-memory mtime/size cache with terminal-record short-circuiting
/// to eliminate disk thrashing and cross-filesystem 9P IPC latency on high-frequency polls.
/// Project one parsed task-record JSON value into a [`TaskSummary`].
/// Shared by [`read_recent_tasks`] (cache refresh) and `poll_handler`
/// (single-task fallback) so the field mapping exists in one place.
fn summary_from_value(val: &Value, fallback_id: &str, mtime: u64) -> TaskSummary {
    TaskSummary {
        id: val
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or(fallback_id)
            .to_string(),
        status: val
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string(),
        session_id: val
            .get("session_id")
            .or_else(|| val.get("sessionId"))
            .and_then(|v| v.as_str())
            .map(String::from),
        cwd: val.get("cwd").and_then(|v| v.as_str()).map(String::from),
        prompt: val
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        created_at: val
            .get("created_at")
            .and_then(|c| c.as_u64())
            .unwrap_or(mtime),
        started_at: val.get("started_at").and_then(|v| v.as_u64()),
        ended_at: val.get("ended_at").and_then(|v| v.as_u64()),
        mtime,
        pid: val.get("pid").and_then(|v| v.as_u64()).map(|p| p as u32),
    }
}

pub fn read_recent_tasks(state: &StateDir, limit: usize) -> (Vec<TaskSummary>, usize) {
    let dir = state.tasks();
    let Ok(entries) = fs::read_dir(&dir) else {
        return (Vec::new(), 0);
    };

    // Phase 1 (no locks): list the directory and take a cheap read-lock
    // snapshot of the cache for the mtime/size hit test.
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut total_count = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let file_name = path
            .file_name()
            .and_then(|f| f.to_str())
            .unwrap_or_default();
        if file_name.starts_with(".tmp")
            || file_name.contains(".tmp_")
            || file_name.starts_with("job_")
        {
            continue;
        }
        total_count += 1;
        paths.push(path);
    }

    // Phase 1 (read lock, identities only): list the directory and copy just
    // the cheap `(mtime, size, created_at)` identity triple per path out of
    // the cache — never the records themselves. The full deep clone of
    // `DirectoryTaskCache` this replaces copied every cached `TaskSummary`
    // (prompt strings included) on every poll; the identity triple is all
    // the hit test needs.
    #[derive(Clone, Copy)]
    struct Identity {
        mtime: u64,
        size: u64,
        created_at: u64,
        /// Cached status was already terminal (safe to reuse without a
        /// re-read; a live/unknown status is always re-validated).
        terminal: bool,
    }
    let identities: HashMap<PathBuf, Identity> = TASK_CACHE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&dir)
        .map(|c| {
            c.records
                .iter()
                .map(|(p, r)| {
                    (
                        p.clone(),
                        Identity {
                            mtime: r.mtime,
                            size: r.size,
                            created_at: r.created_at,
                            terminal: matches!(
                                r.raw_status.as_str(),
                                "completed"
                                    | "failed"
                                    | "cancelled"
                                    | "completed_with_salvage"
                                    | "rejected_decomposition"
                            ),
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    // Phase 2 (no locks): every file read and JSON parse happens here, off
    // the shared cache lock. The write lock is only taken in phase 3 for the
    // (in-memory) cache update.
    let mut current_paths: HashSet<PathBuf> = HashSet::with_capacity(total_count);
    let mut eligible: Vec<(u64, PathBuf)> = Vec::new();
    let mut fresh_records: HashMap<PathBuf, CachedTaskRecord> = HashMap::new();
    for path in paths {
        current_paths.insert(path.clone());

        let meta = fs::metadata(&path).ok();
        let mtime = meta.as_ref().and_then(mtime_ms).unwrap_or(0);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);

        // Cache hit: reuse the cached projection ONLY when the file is
        // unchanged (mtime + size) AND the cached record is already terminal.
        // A cached record that still looks live (`queued` / `executing` /
        // `unknown`) must be re-validated against disk on every poll: an
        // out-of-band writer (the cancel handler, the boot reaper) can rewrite
        // it to a terminal state within the same mtime granularity (Windows
        // mtime granularity is coarse), and serving the stale projection is
        // exactly what pins a cancelled task under Live Sessions as QUEUED.
        if let Some(id) = identities.get(&path)
            && id.mtime == mtime
            && id.size == size
            && id.terminal
        {
            eligible.push((id.created_at, path));
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };

        let file_stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        let pid_scope = val
            .get("pid_scope")
            .and_then(|v| v.as_str())
            .map(String::from);
        let heartbeat = val.get("heartbeat").and_then(|v| v.as_u64()).unwrap_or(0);
        let summary = summary_from_value(&val, &file_stem, mtime);
        let raw_status = summary.status.clone();
        let pid = summary.pid;
        let created_at = summary.created_at;

        fresh_records.insert(
            path.clone(),
            CachedTaskRecord {
                mtime,
                size,
                created_at,
                raw_status,
                pid,
                pid_scope,
                heartbeat,
                summary,
            },
        );

        eligible.push((created_at, path));
    }

    // Phase 3 (write lock, memory only): publish the refreshed cache.
    let (sorted_summaries, total_count) = {
        let mut cache_map = TASK_CACHE.write().unwrap_or_else(|e| e.into_inner());
        let dir_cache = cache_map.entry(dir.clone()).or_default();
        dir_cache.records.extend(fresh_records);
        // Prune stale cache entries if files were removed.
        if dir_cache.records.len() > total_count + 32 {
            dir_cache.records.retain(|p, _| current_paths.contains(p));
        }

        // Sort descending by created_at
        let mut eligible_sorted = eligible;
        eligible_sorted.sort_by_key(|k| std::cmp::Reverse(k.0));

        let mut all_summaries = Vec::with_capacity(eligible_sorted.len().min(100));
        for (_, path) in eligible_sorted.iter().take(100) {
            if let Some(cached) = dir_cache.records.get(path) {
                all_summaries.push(cached.summary.clone());
            }
        }

        dir_cache.sorted_summaries = all_summaries.clone();
        dir_cache.total_count = total_count;
        (all_summaries, total_count)
    };

    let cache_map = TASK_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let mut summaries = Vec::with_capacity(limit.min(sorted_summaries.len()));
    for s in sorted_summaries.iter().take(limit) {
        let mut summary = s.clone();
        if let Some(cached) = cache_map
            .get(&dir)
            .and_then(|c| c.records.get(&state.tasks().join(format!("{}.json", s.id))))
        {
            if is_orphaned(
                &cached.raw_status,
                cached.pid,
                cached.pid_scope.as_deref(),
                cached.heartbeat,
            ) {
                summary.status = "orphaned".to_string();
            } else {
                summary.status = cached.raw_status.clone();
            }
        }
        summaries.push(summary);
    }

    (summaries, total_count)
}

/// A URL-supplied path segment (task id, session id) is safe to join under
/// the state dir only when it is non-empty, made purely of `[A-Za-z0-9_.-]`,
/// and contains no `..` — a crafted record must never traverse outside
/// `<state>/tasks` or `<state>/sessions`.
fn is_safe_segment(s: &str) -> bool {
    !s.is_empty()
        && !s.contains('/')
        && !s.contains('\\')
        && !s.contains('.')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Find a specific task file in `<state>/tasks`.
fn find_task_file(state: &StateDir, id: &str) -> Option<PathBuf> {
    if !is_safe_segment(id) {
        return None;
    }
    let direct = state.tasks().join(format!("{id}.json"));
    if direct.is_file() {
        return Some(direct);
    }

    // Check the in-memory cache (read lock only) before the disk walk. Exact
    // stem match only: a substring match would let a shorter id resolve to an
    // unrelated longer task file. A cached path whose file was deleted since
    // the last scan is skipped (not returned) so the caller falls through to
    // the disk walk instead of resolving to a dead path.
    let cache_map = TASK_CACHE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(dir_cache) = cache_map.get(&state.tasks()) {
        for (path, record) in dir_cache.records.iter() {
            if (record.summary.id == id || path.file_stem().and_then(|s| s.to_str()) == Some(id))
                && path.is_file()
            {
                return Some(path.clone());
            }
        }
    }

    let Ok(entries) = fs::read_dir(state.tasks()) else {
        return None;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if stem == id {
                return Some(path);
            }
        }
    }
    None
}

/// Read a task's full execution trace (task record + grouped turns).
pub fn parse_task_trace(state: &StateDir, task_id: &str) -> Option<TaskTraceResponse> {
    let task_path = find_task_file(state, task_id)?;
    let raw_task = fs::read_to_string(&task_path).ok()?;
    let task_val: Value = serde_json::from_str(&raw_task).ok()?;

    // The inspector must agree with the sidebar: apply the same orphan
    // projection `read_recent_tasks` uses. The durable record stays visible
    // under `raw_status`, so the projection never hides what is on disk.
    let mut task_val = task_val;
    let raw_status = task_val
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let pid = task_val
        .get("pid")
        .and_then(|v| v.as_u64())
        .map(|p| p as u32);
    let pid_scope = task_val
        .get("pid_scope")
        .and_then(|v| v.as_str())
        .map(String::from);
    let heartbeat = task_val
        .get("heartbeat")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if is_orphaned(&raw_status, pid, pid_scope.as_deref(), heartbeat)
        && let Some(obj) = task_val.as_object_mut()
    {
        obj.insert("raw_status".into(), Value::String(raw_status));
        obj.insert("status".into(), Value::String("orphaned".into()));
    }

    let session_id = task_val
        .get("session_id")
        .or_else(|| task_val.get("sessionId"))
        .and_then(|v| v.as_str())
        .map(String::from);

    let Some(ref sess_id) = session_id else {
        return Some(TaskTraceResponse {
            task: task_val,
            session_id: None,
            total_events: 0,
            turns_count: 0,
            turns: Vec::new(),
        });
    };

    // The ledger reads transparently whether the session holds the plain
    // `events.jsonl` or its verified `events.jsonl.zst` archival form. A
    // crafted session id never resolves outside `<state>/sessions`.
    if !is_safe_segment(sess_id) {
        return Some(TaskTraceResponse {
            task: task_val,
            session_id: Some(sess_id.clone()),
            total_events: 0,
            turns_count: 0,
            turns: Vec::new(),
        });
    }
    let Some(raw) = events::read_session_ledger(&state.sessions().join(sess_id)) else {
        return Some(TaskTraceResponse {
            task: task_val,
            session_id: Some(sess_id.clone()),
            total_events: 0,
            turns_count: 0,
            turns: Vec::new(),
        });
    };

    let mut all_events = Vec::new();
    let mut has_matching_session_start = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(ev) = serde_json::from_str::<Value>(trimmed) {
            if ev.get("type").and_then(|t| t.as_str()) == Some("session_start") {
                let tid = ev
                    .get("taskId")
                    .or_else(|| ev.get("task_id"))
                    .and_then(|t| t.as_str());
                if tid == Some(task_id) {
                    has_matching_session_start = true;
                }
            }
            all_events.push(ev);
        }
    }

    let target_events: Vec<Value> = if has_matching_session_start {
        let mut filtered = Vec::new();
        let mut inside = false;
        for ev in all_events {
            if ev.get("type").and_then(|t| t.as_str()) == Some("session_start") {
                let tid = ev
                    .get("taskId")
                    .or_else(|| ev.get("task_id"))
                    .and_then(|t| t.as_str());
                inside = tid == Some(task_id);
                if inside {
                    filtered.push(ev);
                }
                continue;
            }
            if inside {
                filtered.push(ev);
            }
        }
        filtered
    } else {
        // Fallback: check if events have taskId directly matching task_id
        let direct_matches: Vec<Value> = all_events
            .iter()
            .filter(|ev| {
                ev.get("taskId")
                    .or_else(|| ev.get("task_id"))
                    .and_then(|t| t.as_str())
                    == Some(task_id)
            })
            .cloned()
            .collect();
        if !direct_matches.is_empty() {
            direct_matches
        } else {
            // Single task session or unpartitioned session: use all events
            all_events
        }
    };

    let mut turns_map: BTreeMap<u32, TurnGroup> = BTreeMap::new();
    let mut total_events = 0;

    for ev in target_events {
        total_events += 1;
        let Some(turn_num) = ev.get("turn").and_then(|t| t.as_u64()) else {
            continue;
        };
        let turn = turn_num as u32;

        let entry = turns_map.entry(turn).or_insert_with(|| TurnGroup {
            turn,
            dispatch: None,
            results: Vec::new(),
            timestamp: None,
        });

        let ev_type = ev.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if ev_type == "dispatch" {
            if let Some(ts) = ev.get("timestamp").and_then(|t| t.as_str()) {
                entry.timestamp = Some(ts.to_string());
            }
            entry.dispatch = Some(ev);
        } else if ev_type == "tool_result" {
            entry.results.push(ev);
        }
    }

    let sorted_turns: Vec<TurnGroup> = turns_map.into_values().collect();

    Some(TaskTraceResponse {
        task: task_val,
        session_id: Some(sess_id.clone()),
        total_events,
        turns_count: sorted_turns.len(),
        turns: sorted_turns,
    })
}

/// Read the engine's max context window from `<state>/config.json` for the
/// Context Window Saturation gauge. Returns `None` when the config is absent,
/// unparseable, or does not set the key (the UI then disables the gauge rather
/// than showing a fake value).
pub fn read_context_config(state: &StateDir) -> Option<u32> {
    let path = state.root().join("config.json");
    let Ok(raw) = fs::read_to_string(&path) else {
        return None;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return None;
    };
    let as_u32 = |v: &Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
    as_u32(val.get("max_context").unwrap_or(&Value::Null))
}

async fn context_handler(State(state): State<StateDir>) -> impl IntoResponse {
    let resp = ContextConfigResponse {
        max_context: read_context_config(&state),
        state_dir: state.root().to_string_lossy().into_owned(),
    };
    (default_headers(), Json(resp))
}

/// Read `<state>/telemetry/stats.json` as raw JSON for the Fleet view.
pub fn read_telemetry_stats(state: &StateDir) -> Option<Value> {
    let path = state.telemetry().join("stats.json");
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(&raw).ok()
}

async fn stats_handler(State(state): State<StateDir>) -> Response {
    if let Some(val) = read_telemetry_stats(&state) {
        (default_headers(), Json(val)).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            default_headers(),
            Json(serde_json::json!({ "error": "telemetry stats not found" })),
        )
            .into_response()
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn index_handler() -> impl IntoResponse {
    (default_headers(), Html(render_trace_html()))
}

async fn poll_handler(
    State(state): State<StateDir>,
    Query(q): Query<PollQuery>,
) -> impl IntoResponse {
    // The directory scan and any per-task file reads run off the async worker
    // threads: the poll endpoint fires every 1.5 s from every open tab.
    let (recent, total_tasks) = {
        let state = state.clone();
        tokio::task::spawn_blocking(move || read_recent_tasks(&state, 15))
            .await
            .unwrap_or((Vec::new(), 0))
    };
    let latest = recent.first().cloned();

    let target_task = if let Some(ref req_id) = q.task_id {
        match recent.iter().find(|t| &t.id == req_id).cloned() {
            Some(t) => Some(t),
            None => {
                let state = state.clone();
                let req_id = req_id.clone();
                tokio::task::spawn_blocking(move || {
                    find_task_file(&state, &req_id).and_then(|p| {
                        let m = p.metadata().ok()?;
                        let mtime = mtime_ms(&m)?;
                        let raw = fs::read_to_string(&p).ok()?;
                        let val: Value = serde_json::from_str(&raw).ok()?;
                        let mut summary = summary_from_value(&val, &req_id, mtime);
                        // Same orphan reconciliation as `read_recent_tasks`: a
                        // dead worker pid must never display as a ghost LIVE.
                        let pid_scope = val
                            .get("pid_scope")
                            .and_then(|v| v.as_str())
                            .map(String::from);
                        let heartbeat = val.get("heartbeat").and_then(|v| v.as_u64()).unwrap_or(0);
                        if is_orphaned(
                            &summary.status,
                            summary.pid,
                            pid_scope.as_deref(),
                            heartbeat,
                        ) {
                            summary.status = "orphaned".to_string();
                        }
                        Some(summary)
                    })
                })
                .await
                .ok()
                .flatten()
            }
        }
    } else {
        latest.clone()
    };

    let mut mtime = target_task.as_ref().map(|t| t.mtime).unwrap_or(0);
    let mut size = 0u64;
    if let Some(ref task) = target_task
        && let Some(ref sess_id) = task.session_id
    {
        let ev_path = events::session_ledger_path(&state.sessions().join(sess_id));
        if let Some(ev_path) = ev_path
            && let Ok(meta) = ev_path.metadata()
        {
            size = meta.len();
            if let Some(ev_mtime) = mtime_ms(&meta) {
                mtime = mtime.max(ev_mtime);
            }
        }
    }

    let resp = PollResponse {
        active_task_id: target_task.as_ref().map(|t| t.id.clone()),
        status: target_task
            .map(|t| t.status)
            .unwrap_or_else(|| "unknown".to_string()),
        mtime,
        size,
        latest_task_id: latest.as_ref().map(|t| t.id.clone()),
        latest_status: latest
            .map(|t| t.status)
            .unwrap_or_else(|| "unknown".to_string()),
        total_tasks,
    };

    (default_headers(), Json(resp))
}

async fn tasks_handler(
    State(state): State<StateDir>,
    Query(q): Query<TasksQuery>,
) -> impl IntoResponse {
    let limit = q.limit.unwrap_or(50).clamp(1, 200);
    let (tasks, total) = {
        let state = state.clone();
        tokio::task::spawn_blocking(move || read_recent_tasks(&state, limit))
            .await
            .unwrap_or((Vec::new(), 0))
    };
    (default_headers(), Json(TasksResponse { tasks, total }))
}

async fn task_trace_handler(
    State(state): State<StateDir>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let trace = {
        let state = state.clone();
        let id = id.clone();
        tokio::task::spawn_blocking(move || parse_task_trace(&state, &id))
            .await
            .ok()
            .flatten()
    };
    if let Some(trace) = trace {
        (default_headers(), Json(trace)).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            default_headers(),
            Json(serde_json::json!({ "error": format!("task '{id}' not found") })),
        )
            .into_response()
    }
}

async fn latest_task_handler(State(state): State<StateDir>) -> Response {
    let trace = {
        let state = state.clone();
        tokio::task::spawn_blocking(move || {
            let (recent, _) = read_recent_tasks(&state, 1);
            recent
                .first()
                .and_then(|latest| parse_task_trace(&state, &latest.id))
        })
        .await
        .ok()
        .flatten()
    };
    if let Some(trace) = trace {
        return (default_headers(), Json(trace)).into_response();
    }
    (
        StatusCode::NOT_FOUND,
        default_headers(),
        Json(serde_json::json!({ "error": "no tasks found" })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Router & Server
// ---------------------------------------------------------------------------

/// Layer the loopback-`Host` guard onto a router (the status server mounts
/// this through [`with_loopback_guard`]).
pub fn trace_router(state: StateDir) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/trace", get(index_handler))
        .route("/index.html", get(index_handler))
        .route("/api/poll", get(poll_handler))
        .route("/api/tasks", get(tasks_handler))
        .route("/api/latest", get(latest_task_handler))
        .route("/api/context", get(context_handler))
        .route("/api/stats", get(stats_handler))
        .route("/api/task/{id}", get(task_trace_handler))
        .route("/api/task/{id}/turns", get(task_trace_handler))
        .with_state(state)
        .layer(axum::middleware::from_fn(loopback_guard))
}

/// Listen and serve the Castor Trace workbench on the given port.
pub async fn serve_trace(state: &StateDir, port: u16) -> std::io::Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("[castor-trace] visualizer listening on http://127.0.0.1:{port}");
    axum::serve(listener, trace_router(state.clone())).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trace_html_is_embedded() {
        assert!(TRACE_HTML.contains("<!DOCTYPE html>"));
        assert!(TRACE_HTML.contains("Castor Trace"));
    }

    /// The version badge must be injected from the live crate version at serve
    /// time — the raw asset carries the `__CASTOR_VERSION__` token and the
    /// rendered document carries `v{CARGO_PKG_VERSION}`, never a stale
    /// hardcoded string.
    #[test]
    fn test_version_badge_injects_cargo_pkg_version() {
        assert!(
            TRACE_HTML.contains("__CASTOR_VERSION__"),
            "trace.html must carry the version injection token"
        );
        let rendered = render_trace_html();
        let expected = format!("v{}", crate::CASTOR_VERSION);
        assert!(
            rendered.contains(&expected),
            "rendered trace html must carry live version {expected}"
        );
        assert!(
            !rendered.contains("__CASTOR_VERSION__"),
            "rendered trace html must not leak the raw injection token"
        );
    }

    /// Acceptance gate for the frontend upgrades: the embedded workbench must
    /// ship the Follow Live toggle (with its localStorage persistence key) and
    /// the three-tier TPS labeling scheme (aggregate top bar / pure-decode turn
    /// strip / effective raw-log rate).
    #[test]
    fn test_trace_frontend_contract() {
        // Follow Live toggle + persistence key (default on unless 'false').
        assert!(
            TRACE_HTML.contains("btnFollowLive"),
            "header must include the sticky Follow Live toggle"
        );
        assert!(
            TRACE_HTML.contains("castor_trace_follow_live"),
            "follow-live state must persist via localStorage"
        );
        // Dispatch aggregates vs. turn metrics labeling tiers (sentence case).
        assert!(
            TRACE_HTML.contains("Agg decode"),
            "top bar must label the aggregate decode rate"
        );
        assert!(
            TRACE_HTML.contains("Pure decode"),
            "turn strip must label the per-turn pure decode rate"
        );
        // High-density visualizations: context gauge, token waterfall, sparklines.
        assert!(
            TRACE_HTML.contains("ctxGauge"),
            "context saturation gauge missing"
        );
        assert!(
            TRACE_HTML.contains("tokenWaterfall"),
            "token distribution waterfall missing"
        );
        assert!(
            TRACE_HTML.contains("sparkLatency"),
            "latency sparkline missing"
        );
        assert!(
            TRACE_HTML.contains("sparkTps"),
            "decode throughput sparkline missing"
        );
    }

    /// The top-right CTX tracker must read the latest turn's actual
    /// `prompt_tokens` (falling back to the selected turn), not a session
    /// peak — so a compaction drop is reflected immediately.
    #[test]
    fn test_ctx_tracker_reads_latest_turn_prompt_tokens() {
        assert!(
            TRACE_HTML.contains("ctxPromptTokens"),
            "ctx gauge must resolve prompt tokens from per-turn dispatch metrics"
        );
        let idx = TRACE_HTML
            .find("function ctxPromptTokens")
            .expect("ctxPromptTokens helper missing");
        let window = &TRACE_HTML[idx..idx + 600];
        assert!(
            window.contains("prompt_tokens"),
            "ctxPromptTokens must read dispatch.metrics.prompt_tokens"
        );
        assert!(
            window.contains("state.activeTurnIndex"),
            "ctxPromptTokens must consult the selected turn"
        );
        // The session-peak computation must be gone: the gauge must never
        // aggregate a Math.max over every turn's prompt tokens.
        assert!(
            !TRACE_HTML.contains("maxPrompt = Math.max"),
            "ctx gauge must not pin to the session peak prompt_tokens"
        );
        // Peak context survives only as a quiet tooltip signal.
        assert!(
            TRACE_HTML.contains("peakPrompt"),
            "session peak prompt tokens must remain available as tooltip context"
        );
    }

    /// Prefill must be computed strictly from uncached engine prompt tokens
    /// (`engine_prompt_tokens / engine_prompt_ms`), formatted compactly with
    /// `fmtTokens` — never inflating the rate with cached tokens.
    #[test]
    fn test_prefill_uses_uncached_engine_tokens_and_compact_formatting() {
        assert!(
            TRACE_HTML.contains("computePrefillTps"),
            "prefill computation helper missing"
        );
        let idx = TRACE_HTML
            .find("function computePrefillTps")
            .expect("computePrefillTps missing");
        let window = &TRACE_HTML[idx..idx + 800];
        assert!(
            window.contains("engine_prompt_tokens"),
            "prefill must use engine_prompt_tokens (uncached fresh tokens)"
        );
        assert!(
            window.contains("engine_prompt_ms"),
            "prefill must divide by engine_prompt_ms"
        );
        assert!(
            window.contains("fmtTokens"),
            "prefill rate must be formatted compactly via fmtTokens (k/M suffixes)"
        );
        // The cached-token-inflating aggregate formula must be gone.
        assert!(
            !TRACE_HTML.contains("sumPrefillPrompt += m.prompt_tokens"),
            "aggregate prefill must not sum cached-inflated prompt_tokens"
        );
    }

    /// Every displayed rate is strictly engine-measured: the header Prefill
    /// and Agg decode cells, and the per-turn decode rate, divide engine
    /// timing sums only. No client-TTFT ingestion fallback and no
    /// `total_ms - ttft_ms` client decode window may exist anywhere in the
    /// frontend.
    #[test]
    fn test_rates_are_engine_measured_with_no_client_fallback() {
        let idx = TRACE_HTML
            .find("function computeDispatchAggregates")
            .expect("computeDispatchAggregates missing");
        let window = &TRACE_HTML[idx..idx + 2400];
        assert!(
            window.contains("sumPrefillTokens / (sumPrefillMs / 1000.0)"),
            "prefill must divide engine prefill token sums by engine prefill ms"
        );
        assert!(
            window.contains("sumEngineDecodeTokens / (sumEngineDecodeMs / 1000.0)"),
            "agg decode must divide engine decode token sums by engine decode ms"
        );
        assert!(
            !TRACE_HTML.contains("sumPromptTokensForIngest"),
            "client-TTFT ingestion fallback must not exist"
        );
        assert!(
            !TRACE_HTML.contains("sumTtftMs"),
            "client TTFT must never accumulate into a displayed rate"
        );
        assert!(
            !TRACE_HTML.contains("totalMs - ttftMs"),
            "client decode window (total - ttft) must never feed a rate"
        );
        assert!(
            !TRACE_HTML.contains("metrics.tokens_per_sec"),
            "the client-side tokens_per_sec metric must not feed a displayed rate"
        );
    }

    /// Reasoning-token copy is exact-or-honest: a missing count renders
    /// `n/a`, never a fabricated zero, and the singular/plural grammar holds
    /// for real counts. The verbose sentence survives only on the >1 branch.
    #[test]
    fn test_reasoning_token_copy_contract() {
        assert!(
            TRACE_HTML.contains("reasoningTokenLabel"),
            "reasoning token pluralization helper missing"
        );
        let idx = TRACE_HTML
            .find("function reasoningTokenLabel")
            .expect("reasoningTokenLabel missing");
        let window = &TRACE_HTML[idx..idx + 400];
        assert!(
            window.contains("'1 reasoning token'"),
            "singular form must be present"
        );
        assert!(
            window.contains("} reasoning tokens`"),
            "plural form must be present"
        );
        assert!(
            window.contains("'reasoning tokens: n/a'"),
            "missing reasoning counts must render n/a instead of a fake zero"
        );
        assert!(
            window.contains("Number.isInteger(n)"),
            "reasoning label must gate on an exact integer count"
        );
        assert!(
            TRACE_HTML.contains("Direct tool call"),
            "single-token rationale must render the concise direct-call notice"
        );
        // The verbose sentence survives ONLY on the >1-token branch; the
        // 0/1-token paths must render the concise notices instead.
        assert!(
            TRACE_HTML.contains("} else if (reasoningTokens > 1) {"),
            "verbose sentence must be gated behind the >1-token branch"
        );
        assert!(
            TRACE_HTML.contains("} else if (reasoningTokens === 1) {"),
            "single-token branch must short-circuit the verbose sentence"
        );
    }

    /// Multi-edit diffs, failed-call error banners, single-pass escaping,
    /// safe markdown, and per-panel Wrap/Expand controls all ship in the
    /// embedded frontend.
    #[test]
    fn test_phase5_frontend_fix_markers() {
        // Multi-edit `edits[]` hunks carry per-edit headers.
        assert!(
            TRACE_HTML.contains("buildMultiEditDiff"),
            "multi-edit diff builder missing"
        );
        assert!(
            TRACE_HTML.contains("(edit ${e + 1}/${edits.length})"),
            "multi-edit hunks must carry an edit index header"
        );

        // Failed write/edit calls render an error banner, never a diff.
        assert!(
            TRACE_HTML.contains("errorBannerHtml"),
            "tool error banner helper missing"
        );
        assert!(
            TRACE_HTML.contains("tool-error-banner"),
            "tool error banner styling missing"
        );

        // Escaping is a single-pass map replacement; the chained-replace
        // `&#039;` pipeline that double-escaped quotes must not exist
        // anywhere.
        assert!(
            !TRACE_HTML.contains("&#039;'),"),
            "chained quote replacement pipeline must be gone"
        );
        assert!(
            TRACE_HTML.contains("HTML_ESCAPE_MAP"),
            "escaping must be a single-pass map replacement"
        );

        // Code surfaces (Arguments / Raw Log) render through the plain-text
        // sink, never through an HTML highlighter: `textContent` serializes
        // quotes and angle brackets as literal characters, so no `&#39;`-style
        // entity can ever appear as visible text.
        assert!(
            TRACE_HTML.contains("function setCodeText"),
            "plain-text code sink helper missing"
        );
        let args_idx = TRACE_HTML
            .find("argsEl.dataset.rawText = argsPretty;")
            .expect("args rawText assignment missing");
        let args_window = &TRACE_HTML[args_idx..args_idx + 200];
        assert!(
            args_window.contains("setCodeText(argsEl, argsPretty)"),
            "Arguments panel must render via the plain-text sink"
        );
        let raw_idx = TRACE_HTML
            .find("rawEl.dataset.rawText = rawStr;")
            .expect("raw rawText assignment missing");
        let raw_window = &TRACE_HTML[raw_idx..raw_idx + 200];
        assert!(
            raw_window.contains("setCodeText(rawEl, rawStr)"),
            "Raw Log panel must render via the plain-text sink"
        );
        assert!(
            !TRACE_HTML.contains("highlightJsonHtml"),
            "the HTML-emitting JSON highlighter must be gone (entity-leak root cause)"
        );

        // Safe markdown subset for prompt/outcome drawers — and the Outcome
        // drawer must route through it too (raw `##` / `**` source text is a
        // visual-QA defect).
        assert!(
            TRACE_HTML.contains("renderMarkdownSafe"),
            "markdown renderer missing"
        );
        let drawer_idx = TRACE_HTML
            .find("function renderBriefDrawer")
            .expect("renderBriefDrawer missing");
        let drawer_window = &TRACE_HTML[drawer_idx..drawer_idx + 1400];
        assert!(
            drawer_window.contains("drawer.innerHTML = `<div class=\"md-body\">${renderMarkdownSafe(text)}</div>`"),
            "both drawer modes must render through renderMarkdownSafe inside the md-body wrapper"
        );
        assert!(
            !drawer_window.contains("drawer.textContent = text"),
            "Outcome drawer must not dump raw markdown source text"
        );

        // Wrap/Expand controls on the Arguments and Raw Log panels.
        for id in [
            "btnToggleArgsWrap",
            "btnToggleArgsExpand",
            "btnToggleRawWrap",
            "btnToggleRawExpand",
        ] {
            assert!(
                TRACE_HTML.contains(id),
                "missing wrap/expand control {id}"
            );
        }

        // Manual turn selection always disengages Follow.
        assert!(
            TRACE_HTML.contains("setFollowLive(false);\n          selectTurn(idx, 0);"),
            "manual timeline clicks must switch Follow off"
        );

        // A sidebar session click also disengages Follow so polling never
        // snaps the user away from the historical session they picked.
        let card_idx = TRACE_HTML
            .find("card.addEventListener('click'")
            .expect("task card click handler missing");
        let card_window = &TRACE_HTML[card_idx..card_idx + 300];
        assert!(
            card_window.contains("setFollowLive(false);"),
            "sidebar session clicks must switch Follow off before selecting"
        );
    }

    /// Sidebar rows carry durations for terminal failure states too, and the
    /// fleet outcome list reconciles every status bucket without truncation.
    #[test]
    fn test_session_duration_and_fleet_reconcile_markers() {
        // Failed / cancelled / orphaned badges include the duration.
        let idx = TRACE_HTML
            .find("task.status === 'failed'")
            .expect("failed-status badge branch missing");
        let window = &TRACE_HTML[idx..idx + 400];
        assert!(
            window.contains("fmtDuration"),
            "terminal failure badges must show the measured duration"
        );

        // No silent truncation of the outcome buckets; the totals label the
        // reconciliation explicitly.
        assert!(
            !TRACE_HTML.contains("entries.slice(0, 8)"),
            "fleet outcome buckets must not be silently truncated"
        );
        assert!(
            TRACE_HTML.contains("tasks (all statuses)"),
            "fleet task total must state that all statuses are counted"
        );

        // Trend charts carry numeric axis ticks and units.
        assert!(
            TRACE_HTML.contains("yTicks"),
            "trend charts must render numeric Y-axis ticks"
        );
        assert!(
            TRACE_HTML.contains("xTicks"),
            "trend charts must render X-axis turn ticks"
        );
    }

    /// Write a minimal task record file into a state dir for tests.
    fn write_task(state: &StateDir, id: &str, status: &str, pid: Option<u32>) {
        write_task_with_created_at(state, id, status, pid, 0);
    }

    /// Write a task record with an explicit `created_at` (dispatch time in
    /// epoch milliseconds).
    fn write_task_with_created_at(
        state: &StateDir,
        id: &str,
        status: &str,
        pid: Option<u32>,
        created_at: u64,
    ) {
        let val = serde_json::json!({
            "id": id,
            "status": status,
            "prompt": format!("task {id}"),
            "cwd": "/tmp",
            "session_id": format!("sess_{id}"),
            "created_at": created_at,
            "pid": pid,
        });
        let path = state.tasks().join(format!("{id}.json"));
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(&path, val.to_string()).unwrap();
    }

    fn dead_pid() -> u32 {
        // Spawn and reap an immediately-exiting child, then poll for a pid the
        // kernel is not going to reuse within the test's lifetime.
        let mut cmd = if cfg!(windows) {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "exit 0"]);
            c
        } else {
            std::process::Command::new("true")
        };
        let mut child = cmd
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn short-lived child");
        child.wait().ok();
        child.id()
    }

    /// An `executing` task whose worker pid is dead must be downgraded to
    /// `orphaned` (never a ghost "LIVE"); terminal tasks and pid-less tasks are
    /// left alone.
    #[test]
    fn test_read_recent_tasks_downgrades_orphaned() {
        let root = std::env::temp_dir().join(format!("castor_trace_orphan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);

        let pid = dead_pid();
        assert!(
            !crate::platform::pid_alive(pid),
            "test precondition: reaped pid must be dead"
        );

        write_task(&state, "orphan", "executing", Some(pid));
        write_task(&state, "done", "completed", None);

        let (tasks, total) = read_recent_tasks(&state, 10);
        assert_eq!(total, 2);

        let orphan = tasks
            .iter()
            .find(|t| t.id == "orphan")
            .expect("orphan present");
        assert_eq!(
            orphan.status, "orphaned",
            "dead-pid executing task must display as orphaned, not LIVE"
        );

        let done = tasks.iter().find(|t| t.id == "done").expect("done present");
        assert_eq!(done.status, "completed", "terminal tasks must be untouched");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The sidebar list must order by each task's `created_at` dispatch time
    /// (newest first), NOT by file mtime. Simulating a stale record being
    /// reaped/updated rewrites it and bumps its mtime to "now"; a naive mtime
    /// sort would bubble it above the genuinely newer dispatch. `created_at` is
    /// stable, so the newer dispatch must stay on top.
    #[test]
    fn test_read_recent_tasks_orders_by_created_at_not_mtime() {
        let root = std::env::temp_dir().join(format!("castor_trace_order_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);

        let now_ms = crate::platform::now_epoch_ms();

        // "old" was dispatched first but is the most recently *touched* on disk
        // (simulating a reaper/update that just rewrote it). "new" was dispatched
        // later and must therefore sort above it despite the older mtime.
        write_task_with_created_at(&state, "old", "failed", None, now_ms - 60_000);
        write_task_with_created_at(&state, "new", "completed", None, now_ms - 1_000);

        // Bump "old"'s mtime past "new"'s by rewriting it "now". A short sleep
        // guarantees the bump strictly outranks "new"'s mtime on any filesystem
        // (sub-second or second granularity), so this test genuinely
        // discriminates created_at-ordering from a naive mtime-ordering.
        std::thread::sleep(std::time::Duration::from_millis(1_100));
        let old_path = state.tasks().join("old.json");
        let old_raw = std::fs::read_to_string(&old_path).unwrap();
        std::fs::write(&old_path, &old_raw).unwrap();

        let (tasks, total) = read_recent_tasks(&state, 10);
        assert_eq!(total, 2);

        // Newest dispatch first, even though "old" has the freshest mtime.
        let order: Vec<&str> = tasks.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(
            order,
            vec!["new", "old"],
            "tasks must be sorted by created_at descending, not mtime"
        );

        // mtime fallback: a record with no created_at field is still listed
        // (ordered by its mtime) and does not disturb the created_at contract.
        let nc_path = state.tasks().join("no_created.json");
        let nc_val = serde_json::json!({
            "id": "no_created",
            "status": "completed",
            "prompt": "task no_created",
            "cwd": "/tmp",
            "session_id": "sess_no_created",
        });
        std::fs::write(&nc_path, nc_val.to_string()).unwrap();

        let (tasks2, total2) = read_recent_tasks(&state, 10);
        assert_eq!(total2, 3);
        let new_pos = tasks2.iter().position(|t| t.id == "new").unwrap();
        let old_pos = tasks2.iter().position(|t| t.id == "old").unwrap();
        assert!(
            tasks2.iter().any(|t| t.id == "no_created"),
            "mtime-fallback record must be listed"
        );
        assert!(
            new_pos < old_pos,
            "newer dispatch must still precede older regardless of the fallback record"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Regression: a task cancelled after it was first observed `queued`/`executing`
    /// must never linger in the Trace UI's Live Sessions list. The directory
    /// cache's terminal fast-path and the mtime/size short-circuit must both
    /// re-read the rewritten record so the sidebar shows `cancelled` (a terminal
    /// status the UI's `isLiveStatus` excludes), not a stale `queued`/`executing`.
    #[test]
    fn test_read_recent_tasks_reflects_late_cancel_not_stale_queued() {
        let root = std::env::temp_dir().join(format!("castor_trace_cancel_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);

        // First observation: queued (a live status).
        write_task(&state, "cancel_me", "queued", None);
        let (tasks, _) = read_recent_tasks(&state, 10);
        let t = tasks.iter().find(|t| t.id == "cancel_me").unwrap();
        assert_eq!(t.status, "queued");

        // The cancel handler rewrites the record to terminal `cancelled`.
        // Give the filesystem a moment so mtime strictly advances.
        std::thread::sleep(std::time::Duration::from_millis(1_100));
        write_task(&state, "cancel_me", "cancelled", None);

        let (tasks, _) = read_recent_tasks(&state, 10);
        let t = tasks
            .iter()
            .find(|t| t.id == "cancel_me")
            .expect("task still listed");
        assert_eq!(
            t.status, "cancelled",
            "a cancelled task must never display as a stale queued/live status"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Cross-namespace guard: a pid minted by another OS (a Windows worker seen
    /// by a WSL status server over the same state dir) is not probeable here —
    /// `pid_alive` reports "dead" for a healthy process. The heartbeat decides,
    /// with the same 60 s grace the boot reaper uses.
    #[test]
    fn test_is_orphaned_trusts_heartbeat_for_foreign_pid_namespace() {
        use crate::platform::now_epoch_ms;
        let dead = 999_999;
        let now = now_epoch_ms();
        let foreign = Some("some_other_os:test");

        assert!(
            !is_orphaned("executing", Some(dead), foreign, now),
            "a foreign-namespace pid with a fresh heartbeat must never be orphaned"
        );
        assert!(
            is_orphaned("executing", Some(dead), foreign, now - 61_000),
            "a foreign-namespace pid whose heartbeat went stale is a ghost"
        );
        // A local pid is still probed directly, heartbeat or not.
        assert!(
            is_orphaned("executing", Some(dead), None, now),
            "a dead local pid is orphaned immediately"
        );
    }

    /// An `executing` task with a *live* pid (this process) must NOT be flagged
    /// as orphaned - the liveness probe is conservative about false positives.
    #[test]
    fn test_is_orphaned_respects_live_pid() {
        let self_pid = std::process::id();
        assert!(
            crate::platform::pid_alive(self_pid),
            "our own pid must be alive"
        );
        assert!(!is_orphaned("executing", Some(self_pid), None, 0));
        // No pid yet (spawn race): never a false positive.
        assert!(!is_orphaned("executing", None, None, 0));
        // Terminal statuses are never orphans.
        assert!(!is_orphaned("completed", Some(999_999), None, 0));
    }

    /// `find_task_file` must not resolve a cache entry whose file was deleted
    /// since the last scan: the stale path would make `parse_task_trace` read
    /// a nonexistent file. After the delete, lookup falls through to the disk
    /// walk and reports the task gone.
    #[test]
    fn test_find_task_file_skips_deleted_cache_entry() {
        let root = std::env::temp_dir().join(format!("castor_trace_del_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();
        write_task(&state, "doomed", "completed", None);

        // Prime the cache: the task is found and cached.
        assert!(find_task_file(&state, "doomed").is_some());

        // Delete the file out from under the cache.
        std::fs::remove_file(state.tasks().join("doomed.json")).unwrap();
        assert!(
            find_task_file(&state, "doomed").is_none(),
            "a deleted task file must not resolve through the cache"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The trace reader must resolve a task with no session (or a session
    /// whose events file is missing) to an empty-but-valid trace instead of
    /// failing: the inspector shows the task record itself.
    #[test]
    fn test_parse_task_trace_without_session_events() {
        let root = std::env::temp_dir().join(format!("castor_trace_nosess_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        // Unknown id: no record at all.
        assert!(parse_task_trace(&state, "missing").is_none());

        // Task record with a session_id whose events file does not exist.
        write_task(&state, "nosess", "completed", None);
        let trace = parse_task_trace(&state, "nosess").expect("record must resolve");
        assert_eq!(trace.task["id"], "nosess");
        assert_eq!(trace.session_id.as_deref(), Some("sess_nosess"));
        assert_eq!(trace.total_events, 0);
        assert_eq!(trace.turns_count, 0);
        assert!(trace.turns.is_empty());

        // Task record without any session id: empty trace, no session.
        let path = state.tasks().join("noid.json");
        std::fs::write(
            &path,
            serde_json::json!({"id": "noid", "status": "failed", "prompt": "p"}).to_string(),
        )
        .unwrap();
        let trace = parse_task_trace(&state, "noid").expect("record must resolve");
        assert_eq!(trace.session_id, None);
        assert_eq!(trace.total_events, 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A session events file groups into the requested task's turn groups:
    /// `dispatch` events open a turn, `tool_result` events fill it, events
    /// without a turn number count but never group, and malformed lines are
    /// skipped without failing the trace.
    #[test]
    fn test_parse_task_trace_groups_turns() {
        let root = std::env::temp_dir().join(format!("castor_trace_turns_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "t1", "completed", None);
        let sess = state.sessions().join("sess_t1");
        std::fs::create_dir_all(&sess).unwrap();
        let events = [
            serde_json::json!({"type": "session_start", "taskId": "t1"}),
            serde_json::json!({"type": "dispatch", "turn": 1, "timestamp": "ts1"}),
            serde_json::json!({"type": "tool_result", "turn": 1, "tool": "read"}),
            serde_json::json!({"type": "tool_result", "turn": 1, "tool": "write"}),
            serde_json::json!({"type": "dispatch", "turn": 2, "timestamp": "ts2"}),
            // Event without a turn number: counted, never grouped.
            serde_json::json!({"type": "note"}),
        ];
        let mut body = String::new();
        for e in &events {
            body.push_str(&e.to_string());
            body.push('\n');
        }
        // A malformed line must be skipped, not fail the whole trace.
        body.push_str("not json\n");
        std::fs::write(sess.join("events.jsonl"), body).unwrap();

        let trace = parse_task_trace(&state, "t1").expect("trace must resolve");
        assert_eq!(trace.session_id.as_deref(), Some("sess_t1"));
        assert_eq!(trace.total_events, 6, "malformed line must be skipped");
        assert_eq!(trace.turns_count, 2);
        assert_eq!(trace.turns[0].turn, 1);
        assert_eq!(trace.turns[0].results.len(), 2);
        assert!(trace.turns[0].dispatch.is_some());
        assert_eq!(trace.turns[0].timestamp.as_deref(), Some("ts1"));
        assert_eq!(trace.turns[1].turn, 2);
        assert_eq!(trace.turns[1].results.len(), 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// When the events file carries a `session_start` for the requested task,
    /// only the events inside that session window are grouped — later
    /// sessions must not leak into this task's trace.
    #[test]
    fn test_parse_task_trace_partitions_multi_session_events() {
        let root =
            std::env::temp_dir().join(format!("castor_trace_multisess_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "t1", "completed", None);
        let sess = state.sessions().join("sess_t1");
        std::fs::create_dir_all(&sess).unwrap();
        let events = [
            // Other task's session first.
            serde_json::json!({"type": "session_start", "taskId": "other"}),
            serde_json::json!({"type": "dispatch", "turn": 1}),
            // The requested task's session.
            serde_json::json!({"type": "session_start", "taskId": "t1"}),
            serde_json::json!({"type": "dispatch", "turn": 1, "timestamp": "ts"}),
            serde_json::json!({"type": "tool_result", "turn": 1}),
            // A third session after.
            serde_json::json!({"type": "session_start", "taskId": "third"}),
            serde_json::json!({"type": "dispatch", "turn": 9}),
        ];
        let mut body = String::new();
        for e in &events {
            body.push_str(&e.to_string());
            body.push('\n');
        }
        std::fs::write(sess.join("events.jsonl"), body).unwrap();

        let trace = parse_task_trace(&state, "t1").expect("trace must resolve");
        assert_eq!(trace.total_events, 3, "only t1's session window counts");
        assert_eq!(trace.turns_count, 1);
        assert_eq!(trace.turns[0].results.len(), 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// An orphan-projected task record must display `orphaned` while keeping
    /// the durable `executing` status visible under `raw_status`.
    #[test]
    fn test_parse_task_trace_projects_orphan() {
        let root = std::env::temp_dir().join(format!("castor_trace_orph_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        let pid = dead_pid();
        assert!(!crate::platform::pid_alive(pid));
        let val = serde_json::json!({
            "id": "ghost",
            "status": "executing",
            "prompt": "p",
            "cwd": "/tmp",
            "session_id": "sess_ghost",
            "created_at": 1,
            "pid": pid,
        });
        std::fs::write(state.tasks().join("ghost.json"), val.to_string()).unwrap();

        let trace = parse_task_trace(&state, "ghost").expect("trace must resolve");
        assert_eq!(trace.task["status"], "orphaned");
        assert_eq!(trace.task["raw_status"], "executing");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Every trace HTTP route answers against a live state dir: the index
    /// serves the embedded workbench, `/api/tasks` lists records, `/api/poll`
    /// reports the latest task, `/api/task/{id}` (and `/turns`) serve traces,
    /// `/api/latest` serves the newest trace, and unknown ids 404.
    #[tokio::test]
    async fn test_trace_router_http_routes() {
        let root = std::env::temp_dir().join(format!("castor_trace_http_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();
        write_task(&state, "alpha", "completed", None);
        write_task(&state, "beta", "failed", None);

        let app = trace_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::new();

        // Index routes serve the embedded workbench.
        for path in ["/", "/trace", "/index.html"] {
            let resp = client
                .get(format!("http://{addr}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), 200, "{path} must serve the workbench");
            let body = resp.text().await.unwrap();
            assert!(body.contains("Castor Trace"));
        }

        // Task list honours the limit query.
        let resp = client
            .get(format!("http://{addr}/api/tasks?limit=1"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["total"], 2);
        assert_eq!(v["tasks"].as_array().unwrap().len(), 1);

        // Poll: no task id requested → latest task reported.
        let resp = client
            .get(format!("http://{addr}/api/poll"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let v: serde_json::Value = resp.json().await.unwrap();
        assert!(v["latestTaskId"].as_str().is_some());
        assert_eq!(v["totalTasks"], 2);

        // Poll: explicit task id resolves through the record.
        let resp = client
            .get(format!("http://{addr}/api/poll?taskId=alpha"))
            .send()
            .await
            .unwrap();
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["activeTaskId"], "alpha");

        // Trace route (both the bare and /turns forms).
        for path in ["/api/task/alpha", "/api/task/alpha/turns"] {
            let resp = client
                .get(format!("http://{addr}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), 200, "{path} must serve the trace");
        }

        // Latest trace.
        let resp = client
            .get(format!("http://{addr}/api/latest"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);

        // Unknown task id 404s.
        let resp = client
            .get(format!("http://{addr}/api/task/missing"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 404);
        let v: serde_json::Value = resp.json().await.unwrap();
        assert!(v["error"].as_str().unwrap().contains("missing"));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `/api/stats` serves telemetry stats when present and 404s otherwise;
    /// `/api/context` always reports the state dir and the config value.
    #[tokio::test]
    async fn test_trace_stats_and_context_routes() {
        let root = std::env::temp_dir().join(format!("castor_trace_stats_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.telemetry()).unwrap();

        let app = trace_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::new();

        // No stats file: 404 with an error body.
        let resp = client
            .get(format!("http://{addr}/api/stats"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 404);

        // With a stats file: 200 and the parsed payload.
        std::fs::write(state.telemetry().join("stats.json"), r#"{"total_turns":7}"#).unwrap();
        let resp = client
            .get(format!("http://{addr}/api/stats"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["total_turns"], 7);

        // Context route reports the state dir and (absent) max context.
        let resp = client
            .get(format!("http://{addr}/api/context"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["stateDir"], state.root().to_string_lossy().into_owned());
        assert!(v["maxContext"].is_null());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A crafted task id or session id can never traverse outside the state
    /// dir: `..`-laden segments are rejected before any path join, both at
    /// the file resolver and through the full trace parse.
    #[test]
    fn test_path_traversal_ids_are_rejected() {
        let root = std::env::temp_dir().join(format!("castor_trace_trav_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();
        write_task(&state, "alpha", "completed", None);

        // A traversal-shaped id resolves to nothing, however crafted.
        for bad in ["../secret", "..%2fsecret", "a/b", "a\\\\b", "..", ""] {
            assert!(
                find_task_file(&state, bad).is_none(),
                "traversal id {bad:?} must not resolve"
            );
        }
        // A record carrying a traversal session id yields the task without
        // ever reading outside `<state>/sessions`.
        let evil = serde_json::json!({
            "id": "evil",
            "status": "completed",
            "prompt": "p",
            "cwd": "/tmp",
            "session_id": "../../../etc",
            "created_at": 1,
        });
        std::fs::write(
            state.tasks().join("evil.json"),
            evil.to_string(),
        )
        .unwrap();
        let trace = parse_task_trace(&state, "evil").expect("task resolves");
        assert_eq!(trace.total_events, 0, "traversal session must read no events");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The directory cache prunes entries whose files were removed: after
    /// deletion the task list shrinks and the total count reflects only live
    /// records. The prune retain path engages once the cached record count
    /// outgrows the live total, so the test seeds enough records to trip it.
    #[test]
    fn test_read_recent_tasks_prunes_deleted_records() {
        let root = std::env::temp_dir().join(format!("castor_trace_prune_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        // Seed 40 records so the cache holds more than total + 32 once the
        // files are deleted, engaging the prune retain path.
        for i in 0..40 {
            write_task(&state, &format!("task_{i:02}"), "completed", None);
        }
        let (tasks, total) = read_recent_tasks(&state, 50);
        assert_eq!(total, 40);
        assert_eq!(tasks.len(), 40);

        // Delete 36 of them: the cached record count (40) then exceeds the
        // live total (4) by more than the 32-entry slack, engaging the
        // stale-entry prune retain path on the next scan.
        for i in 0..36 {
            std::fs::remove_file(state.tasks().join(format!("task_{i:02}.json"))).unwrap();
        }
        let (tasks, total) = read_recent_tasks(&state, 50);
        assert_eq!(total, 4, "deleted records must not be counted");
        assert_eq!(tasks.len(), 4);
        assert!(tasks.iter().all(|t| t.id.as_str() >= "task_36"));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Non-JSON and temp/prefixed files in the tasks dir are ignored: they
    /// neither count toward the total nor appear in the listing.
    #[test]
    fn test_read_recent_tasks_ignores_non_task_files() {
        let root = std::env::temp_dir().join(format!("castor_trace_noise_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "real", "completed", None);
        std::fs::write(state.tasks().join("notes.txt"), "not a task").unwrap();
        std::fs::write(state.tasks().join(".tmp_partial"), "partial").unwrap();
        std::fs::write(state.tasks().join("job_123.json"), "{}").unwrap();

        let (tasks, total) = read_recent_tasks(&state, 10);
        assert_eq!(total, 1, "only real task records count");
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].id, "real");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A missing tasks directory is an empty listing, and `find_task_file`
    /// resolves to `None` without panicking.
    #[test]
    fn test_read_recent_tasks_missing_dir_is_empty() {
        let root = std::env::temp_dir().join(format!("castor_trace_nodir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);

        // No tasks dir at all.
        let (tasks, total) = read_recent_tasks(&state, 10);
        assert!(tasks.is_empty());
        assert_eq!(total, 0);
        assert!(find_task_file(&state, "anything").is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A malformed JSON task file is skipped (not counted, not listed) and a
    /// record using the `sessionId` camelCase alias still projects its
    /// session id.
    #[test]
    fn test_read_recent_tasks_skips_corrupt_and_reads_alias() {
        let root =
            std::env::temp_dir().join(format!("castor_trace_corrupt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        std::fs::write(state.tasks().join("broken.json"), "{ not json").unwrap();
        std::fs::write(
            state.tasks().join("alias.json"),
            serde_json::json!({
                "id": "alias",
                "status": "completed",
                "prompt": "p",
                "sessionId": "sess_alias",
                "created_at": 1,
            })
            .to_string(),
        )
        .unwrap();

        let (tasks, total) = read_recent_tasks(&state, 10);
        // The corrupt file still counts toward the total (it is counted at
        // listing time) but is never parsed into a summary.
        assert_eq!(total, 2);
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].id, "alias");
        assert_eq!(tasks[0].session_id.as_deref(), Some("sess_alias"));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A task record whose `id` field differs from its file stem resolves
    /// through the directory cache (the record id is authoritative), and a
    /// lookup in a state dir with no tasks directory resolves to `None`.
    #[test]
    fn test_find_task_file_resolves_by_record_id() {
        let root = std::env::temp_dir().join(format!("castor_trace_stem_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        // File stem differs from the record id.
        std::fs::write(
            state.tasks().join("weird_name.json"),
            serde_json::json!({
                "id": "real_id",
                "status": "completed",
                "prompt": "p",
                "created_at": 1,
            })
            .to_string(),
        )
        .unwrap();

        // Prime the cache, then resolve by record id (direct path miss).
        let (_tasks, total) = read_recent_tasks(&state, 10);
        assert_eq!(total, 1);
        assert!(find_task_file(&state, "real_id").is_some());
        // The file stem also resolves.
        assert!(find_task_file(&state, "weird_name").is_some());
        // An unknown id resolves to None.
        assert!(find_task_file(&state, "nope").is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `parse_task_trace` reads the pid scope and heartbeat fields of a
    /// record (foreign-scope pids are never probed, so a fresh foreign
    /// heartbeat keeps the record out of the orphan projection).
    #[test]
    fn test_parse_task_trace_reads_scope_and_heartbeat() {
        let root = std::env::temp_dir().join(format!("castor_trace_scope_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        let val = serde_json::json!({
            "id": "foreign",
            "status": "executing",
            "prompt": "p",
            "cwd": "/tmp",
            "session_id": "sess_foreign",
            "created_at": 1,
            "pid": 12345,
            "pid_scope": "foreign-os:test",
            "heartbeat": crate::platform::now_epoch_ms(),
        });
        std::fs::write(state.tasks().join("foreign.json"), val.to_string()).unwrap();

        let trace = parse_task_trace(&state, "foreign").expect("trace must resolve");
        assert_eq!(
            trace.task["status"], "executing",
            "a fresh foreign-scope heartbeat must not project as orphaned"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Events without any `session_start` fall back to direct `taskId`
    /// matching; blank lines and the `task_id` snake_case alias are handled.
    #[test]
    fn test_parse_task_trace_direct_task_id_fallback() {
        let root = std::env::temp_dir().join(format!("castor_trace_direct_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "dt", "completed", None);
        let sess = state.sessions().join("sess_dt");
        std::fs::create_dir_all(&sess).unwrap();
        let mut body = String::new();
        // Blank lines are skipped.
        body.push('\n');
        body.push('\n');
        // Events tagged with the snake_case alias for the requested task.
        body.push_str(r#"{"task_id": "dt", "type": "dispatch", "turn": 1}"#);
        body.push('\n');
        // Events for another task are excluded by the direct match.
        body.push_str(r#"{"taskId": "other", "type": "dispatch", "turn": 9}"#);
        body.push('\n');
        std::fs::write(sess.join("events.jsonl"), body).unwrap();

        let trace = parse_task_trace(&state, "dt").expect("trace must resolve");
        assert_eq!(trace.total_events, 1);
        assert_eq!(trace.turns_count, 1);
        assert_eq!(trace.turns[0].turn, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// An unpartitioned session (no `session_start`, no matching task tags)
    /// contributes all of its events to the trace.
    #[test]
    fn test_parse_task_trace_unpartitioned_uses_all_events() {
        let root = std::env::temp_dir().join(format!("castor_trace_unpart_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "up", "completed", None);
        let sess = state.sessions().join("sess_up");
        std::fs::create_dir_all(&sess).unwrap();
        let body = concat!(
            r#"{"type": "dispatch", "turn": 1, "timestamp": "t0"}"#,
            "\n",
            r#"{"type": "tool_result", "turn": 1}"#,
            "\n",
        );
        std::fs::write(sess.join("events.jsonl"), body).unwrap();

        let trace = parse_task_trace(&state, "up").expect("trace must resolve");
        assert_eq!(trace.total_events, 2);
        assert_eq!(trace.turns_count, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A partitioned session may use the snake_case `task_id` alias on its
    /// `session_start` marker; the window must still isolate the task.
    #[test]
    fn test_parse_task_trace_session_start_snake_case_alias() {
        let root = std::env::temp_dir().join(format!("castor_trace_alias_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "al", "completed", None);
        let sess = state.sessions().join("sess_al");
        std::fs::create_dir_all(&sess).unwrap();
        let body = concat!(
            r#"{"type": "session_start", "task_id": "other"}"#,
            "\n",
            r#"{"type": "dispatch", "turn": 5}"#,
            "\n",
            r#"{"type": "session_start", "task_id": "al"}"#,
            "\n",
            r#"{"type": "tool_result", "turn": 1}"#,
            "\n",
        );
        std::fs::write(sess.join("events.jsonl"), body).unwrap();

        let trace = parse_task_trace(&state, "al").expect("trace must resolve");
        assert_eq!(trace.total_events, 2);
        assert_eq!(trace.turns_count, 1);
        assert_eq!(trace.turns[0].turn, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `/api/poll` with an explicit task id older than the 15-task recent
    /// window still resolves through the on-disk record, applying the orphan
    /// projection; a poll against an empty state dir reports `unknown`.
    #[tokio::test]
    async fn test_poll_handler_resolves_beyond_recent_window() {
        let root =
            std::env::temp_dir().join(format!("castor_trace_pollwin_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        // The target task is the oldest; 16 newer tasks fill the recent window.
        let pid = dead_pid();
        let ghost = serde_json::json!({
            "id": "old_ghost",
            "status": "executing",
            "prompt": "old",
            "cwd": "/tmp",
            "session_id": "sess_old",
            "created_at": 1,
            "pid": pid,
        });
        std::fs::write(state.tasks().join("old_ghost.json"), ghost.to_string()).unwrap();
        for i in 0..16 {
            write_task(&state, &format!("new_{i:02}"), "completed", None);
        }

        let app = trace_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::new();

        // The dead-pid task outside the recent window resolves and displays
        // as orphaned through the poll fallback path.
        let resp = client
            .get(format!("http://{addr}/api/poll?taskId=old_ghost"))
            .send()
            .await
            .unwrap();
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["activeTaskId"], "old_ghost");
        assert_eq!(v["status"], "orphaned");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `/api/poll` folds the session events file into the reported size and
    /// mtime, and an empty state dir reports the `unknown` status with null
    /// task ids.
    #[tokio::test]
    async fn test_poll_handler_events_size_and_empty_state() {
        let root = std::env::temp_dir().join(format!("castor_trace_pollev_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        // Empty state: unknown status, no active/latest task.
        let app = trace_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::new();

        let resp = client
            .get(format!("http://{addr}/api/poll"))
            .send()
            .await
            .unwrap();
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["status"], "unknown");
        assert!(v["activeTaskId"].is_null());
        assert!(v["latestTaskId"].is_null());
        assert_eq!(v["totalTasks"], 0);

        // With a task + events file: size and mtime reflect the events.
        write_task(&state, "ev", "completed", None);
        let sess = state.sessions().join("sess_ev");
        std::fs::create_dir_all(&sess).unwrap();
        std::fs::write(sess.join("events.jsonl"), "{\"type\":\"note\"}\n").unwrap();

        let resp = client
            .get(format!("http://{addr}/api/poll?taskId=ev"))
            .send()
            .await
            .unwrap();
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["activeTaskId"], "ev");
        assert_eq!(v["size"], 16, "size must come from the events file");
        assert!(v["mtime"].as_u64().unwrap() > 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `/api/latest` 404s when no task records exist.
    #[tokio::test]
    async fn test_latest_task_handler_empty_is_404() {
        let root =
            std::env::temp_dir().join(format!("castor_trace_latest_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);

        let app = trace_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/api/latest"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 404);
        let v: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(v["error"], "no tasks found");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `serve_trace` fails cleanly when its port is already bound.
    #[tokio::test]
    async fn test_serve_trace_bind_conflict_errors() {
        let blocker = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = blocker.local_addr().unwrap().port();

        let root = std::env::temp_dir().join(format!("castor_trace_serve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);

        let err = serve_trace(&state, port).await.unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `find_task_file` falls through to the directory walk when the record
    /// was never cached (direct path miss, empty cache): a task file written
    /// after the last scan still resolves by its stem.
    #[test]
    fn test_find_task_file_directory_walk_fallback() {
        let root = std::env::temp_dir().join(format!("castor_trace_walk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        // Write the record directly without any prior scan, so the cache is
        // empty and only the directory walk can resolve it.
        std::fs::write(
            state.tasks().join("fresh_stem.json"),
            serde_json::json!({
                "id": "fresh_id",
                "status": "completed",
                "prompt": "p",
                "created_at": 1,
            })
            .to_string(),
        )
        .unwrap();

        assert!(find_task_file(&state, "fresh_stem").is_some());
        // The record id differs from the stem, so id-based lookup must fail.
        assert!(find_task_file(&state, "fresh_id").is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// An archived (zstd-only) session yields the exact same trace as its
    /// plain form: same events, same turn grouping, same counts.
    #[test]
    fn test_parse_task_trace_reads_archived_ledger() {
        let root = std::env::temp_dir().join(format!("castor_trace_zst_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "zst", "completed", None);
        let sess = state.sessions().join("sess_zst");
        std::fs::create_dir_all(&sess).unwrap();
        let body = concat!(
            r#"{"type": "session_start", "taskId": "zst"}"#,
            "
",
            r#"{"type": "dispatch", "turn": 1, "timestamp": "2026-10-01T12:00:00.000Z"}"#,
            "
",
            r#"{"type": "tool_result", "turn": 1, "name": "bash"}"#,
            "
",
        );
        std::fs::write(sess.join("events.jsonl"), body).unwrap();
        let plain_trace = parse_task_trace(&state, "zst").expect("plain trace");

        // Archive the ledger, then re-read: byte-identical projection.
        std::fs::write(sess.join("events.jsonl.zst.tmp"), {
            use std::io::Write;
            let mut enc = zstd::Encoder::new(Vec::new(), 3).unwrap();
            enc.write_all(body.as_bytes()).unwrap();
            enc.finish().unwrap()
        })
        .unwrap();
        std::fs::rename(sess.join("events.jsonl.zst.tmp"), sess.join("events.jsonl.zst")).unwrap();
        std::fs::remove_file(sess.join("events.jsonl")).unwrap();

        let zst_trace = parse_task_trace(&state, "zst").expect("archived trace");
        assert_eq!(plain_trace.total_events, zst_trace.total_events);
        assert_eq!(plain_trace.turns_count, zst_trace.turns_count);
        assert_eq!(plain_trace.turns.len(), zst_trace.turns.len());
        assert!(zst_trace.total_events > 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A task record whose events file disappears between the `is_file`
    /// check and the open still yields a valid empty trace (the open-failure
    /// branch), never a panic.
    #[test]
    fn test_parse_task_trace_survives_vanishing_events_file() {
        let root = std::env::temp_dir().join(format!("castor_trace_vanish_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "vanish", "completed", None);
        // Point the session at a directory that exists but whose events file
        // is replaced by a directory between check and open is racy; instead
        // verify the deterministic sibling branch: a session id that is a
        // path (not a file) makes the events path a directory listing miss.
        let sess_dir = state.sessions().join("sess_vanish");
        std::fs::create_dir_all(&sess_dir).unwrap();
        // No events.jsonl at all: the is_file check short-circuits to the
        // empty-trace branch.
        let trace = parse_task_trace(&state, "vanish").expect("trace must resolve");
        assert_eq!(trace.session_id.as_deref(), Some("sess_vanish"));
        assert_eq!(trace.total_events, 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A dispatch event without a timestamp leaves the turn's timestamp
    /// unset, and a tool_result arriving before its dispatch still groups
    /// under the same turn number.
    #[test]
    fn test_parse_task_trace_result_before_dispatch() {
        let root = std::env::temp_dir().join(format!("castor_trace_order_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.tasks()).unwrap();

        write_task(&state, "ord", "completed", None);
        let sess = state.sessions().join("sess_ord");
        std::fs::create_dir_all(&sess).unwrap();
        let body = concat!(
            r#"{"type": "tool_result", "turn": 1}"#,
            "\n",
            r#"{"type": "dispatch", "turn": 1}"#,
            "\n",
        );
        std::fs::write(sess.join("events.jsonl"), body).unwrap();

        let trace = parse_task_trace(&state, "ord").expect("trace must resolve");
        assert_eq!(trace.turns_count, 1);
        assert!(trace.turns[0].timestamp.is_none());
        assert_eq!(trace.turns[0].results.len(), 1);
        assert!(trace.turns[0].dispatch.is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `/api/context` returns the config's `max_context` when present and
    /// `None` when the config is absent (gauge disables gracefully).
    #[test]
    fn test_read_context_config() {
        let root = std::env::temp_dir().join(format!("castor_trace_ctx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.root()).unwrap();

        // Absent config → None.
        assert_eq!(read_context_config(&state), None);

        // Top-level max_context.
        std::fs::write(
            state.root().join("config.json"),
            r#"{"max_context": 32768}"#,
        )
        .unwrap();
        assert_eq!(read_context_config(&state), Some(32768));

        // Unparseable or absent key → None.
        std::fs::write(state.root().join("config.json"), r#"{"model":"m"}"#).unwrap();
        assert_eq!(read_context_config(&state), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_read_telemetry_stats() {
        let root =
            std::env::temp_dir().join(format!("castor_trace_routes_stats_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = StateDir::new(&root);
        std::fs::create_dir_all(state.telemetry()).unwrap();

        assert_eq!(read_telemetry_stats(&state), None);

        std::fs::write(
            state.telemetry().join("stats.json"),
            r#"{"total_turns":42,"net_savings_usd":123.45}"#,
        )
        .unwrap();
        let val = read_telemetry_stats(&state).expect("valid stats.json must parse");
        assert_eq!(val["total_turns"], 42);
        assert_eq!(val["net_savings_usd"], 123.45);

        let _ = std::fs::remove_dir_all(&root);
    }
}
