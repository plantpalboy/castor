//! Castor Trace visualizer: native Axum web server and API routes.
//!
//! Provides an embedded, zero-dependency visualizer workbench for Castor task
//! executions and session event streams. Embedded at compile-time via `include_str!`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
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

use crate::state::StateDir;

/// Embedded single-file workbench frontend (compiled directly into the binary).
/// The `__CASTOR_VERSION__` token is substituted with the live `CARGO_PKG_VERSION`
/// at serve time so the header badge can never drift from the binary.
pub const TRACE_HTML: &str = include_str!("trace.html");

/// Frontend asset substitution: `__CASTOR_VERSION__` → live `v{CARGO_PKG_VERSION}`.
fn render_trace_html() -> String {
    TRACE_HTML.replace(
        "__CASTOR_VERSION__",
        &format!("v{}", env!("CARGO_PKG_VERSION")),
    )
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
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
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
fn summary_from_value(
    val: &Value,
    fallback_id: &str,
    mtime: u64,
) -> TaskSummary {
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
        if file_name.starts_with(".tmp") || file_name.contains(".tmp_") || file_name.starts_with("job_")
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
        .unwrap()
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
        let mut cache_map = TASK_CACHE.write().unwrap();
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

    let cache_map = TASK_CACHE.read().unwrap();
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

/// Find a specific task file in `<state>/tasks`.
fn find_task_file(state: &StateDir, id: &str) -> Option<PathBuf> {
    let direct = state.tasks().join(format!("{id}.json"));
    if direct.is_file() {
        return Some(direct);
    }

    // Check the in-memory cache (read lock only) before the disk walk. Exact
    // stem match only: a substring match would let a shorter id resolve to an
    // unrelated longer task file. A cached path whose file was deleted since
    // the last scan is skipped (not returned) so the caller falls through to
    // the disk walk instead of resolving to a dead path.
    if let Ok(cache_map) = TASK_CACHE.read()
        && let Some(dir_cache) = cache_map.get(&state.tasks())
    {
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

    let events_path = state.sessions().join(sess_id).join("events.jsonl");
    if !events_path.is_file() {
        return Some(TaskTraceResponse {
            task: task_val,
            session_id: Some(sess_id.clone()),
            total_events: 0,
            turns_count: 0,
            turns: Vec::new(),
        });
    }

    let Ok(file) = File::open(&events_path) else {
        return Some(TaskTraceResponse {
            task: task_val,
            session_id: Some(sess_id.clone()),
            total_events: 0,
            turns_count: 0,
            turns: Vec::new(),
        });
    };

    let reader = BufReader::new(file);
    let mut all_events = Vec::new();
    let mut has_matching_session_start = false;

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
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
    let (recent, total_tasks) = read_recent_tasks(&state, 15);
    let latest = recent.first().cloned();

    let target_task = if let Some(ref req_id) = q.task_id {
        recent
            .iter()
            .find(|t| &t.id == req_id)
            .cloned()
            .or_else(|| {
                find_task_file(&state, req_id).and_then(|p| {
                    let m = p.metadata().ok()?;
                    let mtime = mtime_ms(&m)?;
                    let raw = fs::read_to_string(&p).ok()?;
                    let val: Value = serde_json::from_str(&raw).ok()?;
                    let mut summary = summary_from_value(&val, req_id, mtime);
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
    } else {
        latest.clone()
    };

    let mut mtime = target_task.as_ref().map(|t| t.mtime).unwrap_or(0);
    let mut size = 0u64;
    if let Some(ref task) = target_task
        && let Some(ref sess_id) = task.session_id
    {
        let ev_path = state.sessions().join(sess_id).join("events.jsonl");
        if let Ok(meta) = ev_path.metadata() {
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
    let (tasks, total) = read_recent_tasks(&state, limit);
    (default_headers(), Json(TasksResponse { tasks, total }))
}

async fn task_trace_handler(
    State(state): State<StateDir>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Some(trace) = parse_task_trace(&state, &id) {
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
    let (recent, _) = read_recent_tasks(&state, 1);
    if let Some(latest) = recent.first()
        && let Some(trace) = parse_task_trace(&state, &latest.id)
    {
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

/// Build the Axum router for the Castor Trace workbench.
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
        let expected = format!("v{}", env!("CARGO_PKG_VERSION"));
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
        assert!(
            TRACE_HTML.contains("Turn effective"),
            "raw log / telemetry must label the engine-reported effective rate"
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

    /// Reasoning-token copy must be grammatically singular/plural, and a
    /// `<= 1` reasoning token with no substantive rationale renders a concise
    /// direct tool call notice instead of the verbose sentence.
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
        let root =
            std::env::temp_dir().join(format!("castor_trace_del_{}", std::process::id()));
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
        let root = std::env::temp_dir().join(format!("castor_trace_stats_{}", std::process::id()));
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
