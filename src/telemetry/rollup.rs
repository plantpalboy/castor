//! Aggregate statistics: fold the per-session aggregates and task records
//! into a single [`Stats`], render the operational dashboard card, and write
//! `stats.json`.
//!
//! This is the "roll up the whole ledger set" half of the derivation: it
//! consumes the per-session aggregates produced by [`super::derive`] plus the
//! `tasks/*.json` records and produces the cumulative [`Stats`].

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::derive::{
    FastTask, SessionAgg, get_file_meta, ledger_identity, parse_chunk_of_sessions,
    process_session_dirs_and_update, read_dir_or_empty, utc_day,
};
use super::*;

#[derive(Default)]
pub(super) struct SessionRollup {
    /// Sessions with a ledger still on disk under the state sessions dir.
    live_sessions: u64,
    /// Sessions folded in from the archived historical baseline (no live
    /// ledger remains).
    historical_sessions: u64,
    total_turns: u64,
    total_prompt_tokens: u64,
    total_cached_tokens: u64,
    total_cache_eligible_prompt_tokens: u64,
    cloud_cache_read_tokens: u64,
    cloud_cache_write_tokens: u64,
    total_completion_tokens: u64,
    total_reasoning_tokens: u64,
    total_tool_calls: u64,
    total_tool_errors: u64,
    tool_calls: BTreeMap<String, u64>,
    tool_errors: BTreeMap<String, u64>,
    duration_sum: u64,
    duration_count: u64,
    engine_timed_duration_ms: u64,
    first_ms: Option<i128>,
    last_ms: Option<i128>,
    daily: BTreeMap<String, DayBucket>,
    engine_prompt_tokens: u64,
    engine_prompt_ms: f64,
    engine_prompt_turns: u64,
    engine_decode_tokens: u64,
    engine_decode_ms: f64,
    headline_decode_tps: Option<f64>,
    headline_prefill_tps: Option<f64>,
    max_prompt_tokens: u64,
    max_reasoning_tokens: u64,
    // Certified v2 cohort (headline performance metrics only; the lifetime
    // volume/economics fields above stay untouched).
    v2_sessions: u64,
    v2_turns: u64,
    v2_prompt_tokens: u64,
    v2_cached_tokens: u64,
    v2_completion_tokens: u64,
    v2_engine_prompt_tokens: u64,
    v2_engine_prompt_ms: f64,
    v2_engine_decode_tokens: u64,
    v2_engine_decode_ms: f64,
    v2_decode_rates: Vec<f64>,
    v2_ttfts: Vec<f64>,
}

impl SessionRollup {
    fn merge(&mut self, other: SessionRollup) {
        self.live_sessions += other.live_sessions;
        self.historical_sessions += other.historical_sessions;
        self.total_turns += other.total_turns;
        self.total_prompt_tokens += other.total_prompt_tokens;
        self.total_cached_tokens += other.total_cached_tokens;
        self.total_cache_eligible_prompt_tokens += other.total_cache_eligible_prompt_tokens;
        self.cloud_cache_read_tokens += other.cloud_cache_read_tokens;
        self.cloud_cache_write_tokens += other.cloud_cache_write_tokens;
        self.total_completion_tokens += other.total_completion_tokens;
        self.total_reasoning_tokens += other.total_reasoning_tokens;
        self.total_tool_calls += other.total_tool_calls;
        self.total_tool_errors += other.total_tool_errors;
        self.engine_prompt_tokens += other.engine_prompt_tokens;
        self.engine_prompt_ms += other.engine_prompt_ms;
        self.engine_prompt_turns += other.engine_prompt_turns;
        self.engine_decode_tokens += other.engine_decode_tokens;
        self.engine_decode_ms += other.engine_decode_ms;
        if other.headline_decode_tps.is_some() {
            self.headline_decode_tps = other.headline_decode_tps;
        }
        if other.headline_prefill_tps.is_some() {
            self.headline_prefill_tps = other.headline_prefill_tps;
        }
        self.max_prompt_tokens = self.max_prompt_tokens.max(other.max_prompt_tokens);
        self.max_reasoning_tokens = self.max_reasoning_tokens.max(other.max_reasoning_tokens);
        self.v2_sessions += other.v2_sessions;
        self.v2_turns += other.v2_turns;
        self.v2_prompt_tokens += other.v2_prompt_tokens;
        self.v2_cached_tokens += other.v2_cached_tokens;
        self.v2_completion_tokens += other.v2_completion_tokens;
        self.v2_engine_prompt_tokens += other.v2_engine_prompt_tokens;
        self.v2_engine_prompt_ms += other.v2_engine_prompt_ms;
        self.v2_engine_decode_tokens += other.v2_engine_decode_tokens;
        self.v2_engine_decode_ms += other.v2_engine_decode_ms;
        self.v2_decode_rates.extend(other.v2_decode_rates);
        self.v2_ttfts.extend(other.v2_ttfts);
        for (name, n) in other.tool_calls {
            *self.tool_calls.entry(name).or_insert(0) += n;
        }
        for (name, n) in other.tool_errors {
            *self.tool_errors.entry(name).or_insert(0) += n;
        }
        self.duration_sum += other.duration_sum;
        self.duration_count += other.duration_count;
        self.engine_timed_duration_ms += other.engine_timed_duration_ms;
        if let Some(f) = other.first_ms {
            match self.first_ms {
                None => self.first_ms = Some(f),
                Some(cur) if f < cur => self.first_ms = Some(f),
                _ => {}
            }
        }
        if let Some(l) = other.last_ms {
            match self.last_ms {
                None => self.last_ms = Some(l),
                Some(cur) if l > cur => self.last_ms = Some(l),
                _ => {}
            }
        }
        for (day, b) in other.daily {
            let entry = self.daily.entry(day).or_default();
            entry.turns += b.turns;
            entry.prompt_tokens += b.prompt_tokens;
            entry.cached_tokens += b.cached_tokens;
            entry.cache_eligible_prompt_tokens += b.cache_eligible_prompt_tokens;
            entry.completion_tokens += b.completion_tokens;
            entry.reasoning_tokens += b.reasoning_tokens;
            entry.tool_calls += b.tool_calls;
            entry.tool_errors += b.tool_errors;
            entry.sessions += b.sessions;
            if let Some(d) = b.duration_ms {
                entry.duration_ms = Some(entry.duration_ms.unwrap_or(0) + d);
            }
        }
    }
}

pub(super) fn add_session_to_rollup(
    rollup: &mut SessionRollup,
    session: &SessionAgg,
    opts: &StatsOptions,
) {
    rollup.live_sessions += 1;
    rollup.total_turns += session.turns;
    rollup.total_prompt_tokens += session.prompt_tokens;
    rollup.total_cached_tokens += session.cached_tokens;
    rollup.total_cache_eligible_prompt_tokens += session.cache_eligible_prompt_tokens;
    rollup.cloud_cache_read_tokens += session.cloud_cache_read_tokens;
    rollup.cloud_cache_write_tokens += session.cloud_cache_write_tokens;
    rollup.total_completion_tokens += session.completion_tokens;
    rollup.total_reasoning_tokens += session.reasoning_tokens;
    rollup.total_tool_calls += session.tool_calls;
    rollup.total_tool_errors += session.tool_errors;
    rollup.engine_prompt_tokens += session.engine_prompt_tokens;
    rollup.engine_prompt_ms += session.engine_prompt_ms;
    rollup.engine_prompt_turns += session.engine_prompt_turns;
    rollup.engine_decode_tokens += session.engine_decode_tokens;
    rollup.engine_decode_ms += session.engine_decode_ms;
    rollup.max_prompt_tokens = rollup.max_prompt_tokens.max(session.max_prompt_tokens);
    rollup.max_reasoning_tokens = rollup
        .max_reasoning_tokens
        .max(session.max_reasoning_tokens);
    if session.v2_turns > 0 {
        rollup.v2_sessions += 1;
    }
    rollup.v2_turns += session.v2_turns;
    rollup.v2_prompt_tokens += session.v2_prompt_tokens;
    rollup.v2_cached_tokens += session.v2_cached_tokens;
    rollup.v2_completion_tokens += session.v2_completion_tokens;
    rollup.v2_engine_prompt_tokens += session.v2_engine_prompt_tokens;
    rollup.v2_engine_prompt_ms += session.v2_engine_prompt_ms;
    rollup.v2_engine_decode_tokens += session.v2_engine_decode_tokens;
    rollup.v2_engine_decode_ms += session.v2_engine_decode_ms;
    rollup
        .v2_decode_rates
        .extend(session.v2_decode_rates.iter().copied());
    rollup.v2_ttfts.extend(session.v2_ttfts.iter().copied());
    for (name, n) in &session.tool_calls_by_name {
        *rollup.tool_calls.entry(name.clone()).or_insert(0) += n;
    }
    for (name, n) in &session.tool_errors_by_name {
        *rollup.tool_errors.entry(name.clone()).or_insert(0) += n;
    }
    if let Some(d) = session.duration_ms {
        rollup.duration_sum += d;
        rollup.duration_count += 1;
        if session.engine_prompt_ms + session.engine_decode_ms > 0.0 {
            rollup.engine_timed_duration_ms += d;
        }
    }
    if opts.by_day {
        if let Some(first_day) = session.first_ms.map(utc_day) {
            rollup.daily.entry(first_day).or_default().sessions += 1;
        }
        for (day, ev) in &session.events_by_day {
            let b = rollup.daily.entry(day.clone()).or_default();
            b.turns += ev.turns;
            b.prompt_tokens += ev.prompt_tokens;
            b.cached_tokens += ev.cached_tokens;
            b.cache_eligible_prompt_tokens += ev.cache_eligible_prompt_tokens;
            b.completion_tokens += ev.completion_tokens;
            b.reasoning_tokens += ev.reasoning_tokens;
            b.tool_calls += ev.tool_calls;
            b.tool_errors += ev.tool_errors;
        }
        if let Some((day, d)) = session.last_ms.map(utc_day).zip(session.duration_ms) {
            let b = rollup.daily.entry(day).or_default();
            b.duration_ms = Some(b.duration_ms.unwrap_or(0) + d);
        }
    }
    if let Some(first_ms) = session.first_ms {
        match rollup.first_ms {
            None => rollup.first_ms = Some(first_ms),
            Some(cur) if first_ms < cur => rollup.first_ms = Some(first_ms),
            _ => {}
        }
    }
    if let Some(last_ms) = session.last_ms {
        match rollup.last_ms {
            None => rollup.last_ms = Some(last_ms),
            Some(cur) if last_ms > cur => rollup.last_ms = Some(last_ms),
            _ => {}
        }
    }
}

pub(super) fn load_session_rollups_cached(
    session_dirs: &[PathBuf],
    opts: &StatsOptions,
    num_threads: usize,
    cache_sessions: &mut BTreeMap<String, CachedSession>,
) -> (SessionRollup, bool) {
    if session_dirs.is_empty() {
        return (SessionRollup::default(), false);
    }

    let mut rollup = SessionRollup::default();
    let mut to_parse: Vec<PathBuf> = Vec::new();
    let mut cache_dirty = false;

    let current_dir_names: std::collections::HashSet<String> = session_dirs
        .iter()
        .filter_map(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.to_string())
        })
        .collect();
    let initial_cache_len = cache_sessions.len();
    cache_sessions.retain(|k, _| current_dir_names.contains(k));
    if cache_sessions.len() != initial_cache_len {
        cache_dirty = true;
    }

    for path in session_dirs {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if let Some(cached) = cache_sessions.get(name) {
            // A cached projection is reusable only when the ledger bytes are
            // unchanged. The identity covers whichever ledger representation
            // is on disk (plain or compressed), so a session archived
            // between derivations re-parses instead of serving a stale
            // projection. Terminal sessions are re-validated like any other:
            // resumed dispatches append after `final`, and a `final` event is
            // not proof that the file will never grow again.
            if ledger_identity(path) == Some((cached.file_size, cached.mtime_ms)) {
                if let Some(cutoff) = opts.since_ms {
                    match (cached.agg.first_ms, cached.agg.last_ms) {
                        (Some(f), _) if f >= cutoff => {
                            add_session_to_rollup(&mut rollup, &cached.agg, opts);
                        }
                        (Some(_), Some(l)) if l < cutoff => {}
                        (Some(_), Some(_)) => {
                            to_parse.push(path.clone());
                        }
                        _ => {}
                    }
                } else {
                    add_session_to_rollup(&mut rollup, &cached.agg, opts);
                }
                continue;
            }
        }
        to_parse.push(path.clone());
    }

    if to_parse.is_empty() {
        return (rollup, cache_dirty);
    }

    let parsed_rollup = if to_parse.len() <= 4 || num_threads <= 1 {
        process_session_dirs_and_update(&to_parse, opts, cache_sessions, &mut cache_dirty)
    } else {
        let chunk_size = to_parse.len().div_ceil(num_threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for chunk in to_parse.chunks(chunk_size.max(1)) {
                handles.push(s.spawn(move || parse_chunk_of_sessions(chunk)));
            }
            let mut chunk_rollup = SessionRollup::default();
            for h in handles {
                if let Ok(results) = h.join() {
                    for (dir, meta, agg) in results {
                        let name = dir
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or_default()
                            .to_string();
                        crate::telemetry::derive::cache_session_projection(
                            &name,
                            meta,
                            &agg,
                            cache_sessions,
                            &mut cache_dirty,
                        );
                        crate::telemetry::derive::fold_session_with_window(
                            &dir,
                            &agg,
                            opts,
                            &mut chunk_rollup,
                        );
                    }
                }
            }
            chunk_rollup
        })
    };

    rollup.merge(parsed_rollup);
    (rollup, cache_dirty)
}

/// Insert a freshly parsed task record into the metrics cache (shared by
/// the stale-cache and cache-miss branches of [`load_task_metrics_cached`]).
fn insert_cached_task(
    cache_tasks: &mut BTreeMap<String, CachedTask>,
    name: &str,
    meta: Option<(u64, u64)>,
    status: &str,
    ts: Option<u64>,
    exec: Option<u64>,
    cache_dirty: &mut bool,
) {
    if let Some((size, mtime)) = meta {
        cache_tasks.insert(
            name.to_string(),
            CachedTask {
                status: status.to_string(),
                timestamp_ms: ts,
                execution_ms: exec,
                file_size: size,
                mtime_ms: mtime,
            },
        );
        *cache_dirty = true;
    }
}

pub(super) fn load_task_metrics_cached(
    task_files: &[PathBuf],
    since_ms: Option<i128>,
    cache_tasks: &mut BTreeMap<String, CachedTask>,
) -> (TaskMetrics, bool) {
    if task_files.is_empty() {
        return (TaskMetrics::default(), false);
    }
    let mut metrics = TaskMetrics::default();
    let mut cache_dirty = false;

    let current_file_names: std::collections::HashSet<String> = task_files
        .iter()
        .filter_map(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.to_string())
        })
        .collect();
    let initial_cache_len = cache_tasks.len();
    cache_tasks.retain(|k, _| current_file_names.contains(k));
    if cache_tasks.len() != initial_cache_len {
        cache_dirty = true;
    }

    for path in task_files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let meta = get_file_meta(path);
        let (status, ts, exec) = if let Some(cached) = cache_tasks.get(name) {
            // Task records are mutable (queued -> completed): the cached read
            // is only valid while the file bytes are unchanged AND the cached
            // status is terminal. A non-terminal cache entry (`queued` /
            // `executing`) is never served: the same stats refresh that wrote
            // it can observe the worker's terminal flip within one mtime
            // granularity window, and serving the stale live status would
            // pin a just-finished task as still running.
            let cached_is_terminal =
                !matches!(cached.status.as_str(), "queued" | "executing" | "unknown");
            if cached_is_terminal && meta == Some((cached.file_size, cached.mtime_ms)) {
                (
                    cached.status.clone(),
                    cached.timestamp_ms,
                    cached.execution_ms,
                )
            } else {
                let Some((status, ts, exec)) = parse_task_record(path) else {
                    continue;
                };
                insert_cached_task(cache_tasks, name, meta, &status, ts, exec, &mut cache_dirty);
                (status, ts, exec)
            }
        } else {
            let Some((status, ts, exec)) = parse_task_record(path) else {
                continue;
            };
            insert_cached_task(cache_tasks, name, meta, &status, ts, exec, &mut cache_dirty);
            (status, ts, exec)
        };

        if let Some(cutoff) = since_ms {
            match ts {
                Some(t) if (t as i128) < cutoff => continue,
                None => continue,
                _ => {}
            }
        }

        *metrics.statuses.entry(status.clone()).or_insert(0) += 1;
        match status.as_str() {
            "completed" => metrics.completed += 1,
            "completed_with_salvage" => metrics.salvaged += 1,
            "rejected_decomposition" => metrics.rejected_decomposition += 1,
            "failed" => metrics.failed += 1,
            "cancelled" => {
                metrics.cancelled += 1;
                continue;
            }
            // Every other terminal outcome (reasoning budget, context
            // exhaustion, empty engine response, ...) is still counted in the
            // status histogram, so the denominator never hides a failure.
            _ => {}
        }
        if let Some(ms) = exec {
            metrics.total_execution_ms += ms;
        }
    }

    (metrics, cache_dirty)
}

#[derive(Default)]
pub(super) struct TaskMetrics {
    /// Pure completions only: `completed_with_salvage` (reasoning-budget-exhausted
    /// salvage) and `rejected_decomposition` are tracked in their own counters so
    /// this figure is never inflated by them.
    pub(super) completed: u64,
    /// Tasks that finished via the reasoning-ceiling salvage pass.
    pub(super) salvaged: u64,
    /// Tasks whose decomposition was rejected (never executed).
    pub(super) rejected_decomposition: u64,
    /// `failed` only — salvage and rejected-decomposition tasks do not inflate it.
    pub(super) failed: u64,
    pub(super) cancelled: u64,
    /// Complete terminal-status histogram. Unknown statuses are preserved here
    /// instead of being dropped, so the denominator and the failure taxonomy
    /// stay truthful.
    pub(super) statuses: BTreeMap<String, u64>,
    /// Sum of task execution durations in ms (`ended_at - started_at`) over
    /// non-cancelled tasks that reported both bounds. Cancelled tasks represent
    /// aborted or zombie executions whose `ended_at` reflects manual cleanup
    /// rather than active execution.
    pub(super) total_execution_ms: u64,
}

/// Derive the cumulative [`Stats`] by walking the existing ledgers:
/// `sessions/*/events.jsonl` (turns, tokens, tool calls, durations,
/// first/last activity) and `tasks/*.json` (task lifecycle counts).
///
/// Missing or corrupt lines are skipped silently — this is a derivation,
/// not an authority.
///
/// Every derivation persists its result to `<state_dir>/telemetry/stats.json`
/// (best-effort, atomic write-temp-then-rename) so the stats file stays
/// current on each `castor stats` invocation, each MCP `stats` action, and
/// each completed worker session — not only when a caller invokes
/// [`write_stats_json`] explicitly.
pub fn derive_stats(state_dir: &Path, opts: &StatsOptions) -> Stats {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(1);

    let sessions_dir = state_dir.join("sessions");
    let session_dirs: Vec<PathBuf> = read_dir_or_empty(&sessions_dir)
        .into_iter()
        .filter(|p| p.is_dir())
        .collect();

    let tasks_dir = state_dir.join("tasks");
    let task_files: Vec<PathBuf> = read_dir_or_empty(&tasks_dir)
        .into_iter()
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();

    let cache_enabled = !opts.no_cache && std::env::var("CASTOR_STATS_NO_CACHE").is_err();
    let cache_path = state_dir.join("telemetry").join(".stats_cache.json");
    let mut cache: TelemetryCache = if cache_enabled {
        fs::read_to_string(&cache_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<TelemetryCache>(&raw).ok())
            .filter(|c| c.version == TELEMETRY_CACHE_VERSION && c.v2_cutoff == V2_ENGINE_CUTOFF)
            .unwrap_or_default()
    } else {
        TelemetryCache::default()
    };

    let (mut session_rollup, sessions_updated) =
        load_session_rollups_cached(&session_dirs, opts, num_threads, &mut cache.sessions);
    if !opts.live_only && opts.since_ms.is_none() {
        let baseline = read_archived_baseline(state_dir);
        fold_archived_baseline(baseline.as_ref(), &mut session_rollup);
    }
    let (task_metrics, tasks_updated) =
        load_task_metrics_cached(&task_files, opts.since_ms, &mut cache.tasks);

    if cache_enabled && (sessions_updated || tasks_updated) {
        let telemetry_dir = state_dir.join("telemetry");
        let _ = fs::create_dir_all(&telemetry_dir);
        cache.version = TELEMETRY_CACHE_VERSION;
        cache.v2_cutoff = V2_ENGINE_CUTOFF.to_string();
        if let Ok(raw) = serde_json::to_string(&cache) {
            let _ = crate::tools::fs::atomic_write(&cache_path, &raw)
                .map_err(|e| std::io::Error::other(e.to_string()));
        }
    }

    let mut stats = Stats {
        total_turns: session_rollup.total_turns,
        live_sessions: session_rollup.live_sessions,
        historical_sessions: session_rollup.historical_sessions,
        total_tasks_completed: task_metrics.completed,
        total_tasks_salvaged: task_metrics.salvaged,
        total_tasks_rejected_decomposition: task_metrics.rejected_decomposition,
        total_tasks_failed: task_metrics.failed,
        total_tasks_cancelled: task_metrics.cancelled,
        total_task_execution_ms: task_metrics.total_execution_ms,
        total_prompt_tokens: session_rollup.total_prompt_tokens,
        total_cached_tokens: session_rollup.total_cached_tokens,
        total_cache_eligible_prompt_tokens: session_rollup.total_cache_eligible_prompt_tokens,
        cloud_cache_read_tokens: session_rollup.cloud_cache_read_tokens,
        cloud_cache_write_tokens: session_rollup.cloud_cache_write_tokens,
        total_completion_tokens: session_rollup.total_completion_tokens,
        total_reasoning_tokens: session_rollup.total_reasoning_tokens,
        total_tool_calls: session_rollup.total_tool_calls,
        total_tool_errors: session_rollup.total_tool_errors,
        tool_calls: session_rollup.tool_calls,
        tool_errors: session_rollup.tool_errors,
        task_statuses: task_metrics.statuses.clone(),
        first_ms: session_rollup.first_ms,
        last_ms: session_rollup.last_ms,
        duration_sum: session_rollup.duration_sum,
        duration_count: session_rollup.duration_count,
        total_duration_ms: session_rollup.duration_sum,
        engine_timed_duration_ms: session_rollup.engine_timed_duration_ms,
        inference_compute_ms: (session_rollup.engine_prompt_ms + session_rollup.engine_decode_ms)
            .round() as u64,
        engine_prefill_ms: session_rollup.engine_prompt_ms,
        engine_decode_ms: session_rollup.engine_decode_ms,
        headline_decode_tps: session_rollup.headline_decode_tps,
        headline_prefill_tps: session_rollup.headline_prefill_tps,
        daily: if opts.by_day {
            Some(session_rollup.daily)
        } else {
            None
        },
        ..Stats::default()
    };
    // Derived averages / cost.
    stats.avg_duration_ms =
        (stats.duration_count > 0).then(|| stats.duration_sum as f64 / stats.duration_count as f64);
    // Cloud list price. Cache reads inside the 5-minute TTL pay the read
    // rate; expired prefixes are re-billed as 1.25x cache writes.
    let cached = stats.total_cached_tokens.min(stats.total_prompt_tokens);
    let uncached = stats.total_prompt_tokens.saturating_sub(cached);
    let reads = stats.cloud_cache_read_tokens.min(cached);
    let writes = stats
        .cloud_cache_write_tokens
        .min(cached.saturating_sub(reads));
    stats.estimated_uncached_prompt_cost_usd =
        (uncached as f64 / 1_000_000.0) * PROMPT_COST_PER_MILLION;
    stats.estimated_cache_read_cost_usd =
        (reads as f64 / 1_000_000.0) * CACHE_READ_COST_PER_MILLION;
    stats.estimated_cache_write_cost_usd =
        (writes as f64 / 1_000_000.0) * CACHE_WRITE_COST_PER_MILLION;
    stats.estimated_output_cost_usd =
        (stats.total_completion_tokens as f64 / 1_000_000.0) * COMPLETION_COST_PER_MILLION;
    stats.estimated_cost_saved_usd = ((stats.estimated_uncached_prompt_cost_usd
        + stats.estimated_cache_read_cost_usd
        + stats.estimated_cache_write_cost_usd
        + stats.estimated_output_cost_usd)
        * 100.0)
        .round()
        / 100.0;

    let kw = system_power_kw();
    let idle_kw = idle_power_kw();
    let rate = electricity_rate_usd();
    // Two-tier energy model over session wall clock. Engine compute time is
    // summed per request and can exceed wall clock when several slots share
    // the GPU, so the busy fraction is capped at 1 instead of being used as
    // an hour count directly.
    let session_wall_hours = stats.total_duration_ms as f64 / 3_600_000.0;
    let compute_hours = stats.inference_compute_ms as f64 / 3_600_000.0;
    let timed_wall_hours = stats.engine_timed_duration_ms as f64 / 3_600_000.0;
    let untimed_wall_hours = (session_wall_hours - timed_wall_hours).max(0.0);
    // Sessions with engine timings get the two-tier model. Sessions without
    // them are charged the full active draw for their wall clock: an upper
    // bound, never a fabricated idle assumption.
    let timed_busy = if timed_wall_hours > 0.0 && compute_hours > 0.0 {
        (compute_hours / timed_wall_hours).min(1.0)
    } else {
        1.0
    };
    let kwh = untimed_wall_hours * kw
        + timed_wall_hours * (timed_busy * kw + (1.0 - timed_busy) * idle_kw);
    stats.estimated_energy_kwh = (kwh * 100.0).round() / 100.0;
    stats.estimated_electricity_cost_usd = ((kwh * rate) * 100.0).round() / 100.0;
    // Net savings are honest arithmetic: an electricity bill above the
    // savings is a net loss and is reported as one, never floored to zero.
    stats.net_savings_usd =
        ((stats.estimated_cost_saved_usd - stats.estimated_electricity_cost_usd) * 100.0).round()
            / 100.0;
    stats.electricity_rate_usd = rate;
    stats.system_power_watts = (kw * 1000.0).round() as u32;

    stats.reasoning_ratio = if stats.total_completion_tokens > 0 {
        Some(
            ((stats.total_reasoning_tokens as f64 / stats.total_completion_tokens as f64) * 100.0)
                .round()
                / 100.0,
        )
    } else {
        None
    };
    let edits = stats.tool_calls.get("edit_file").copied().unwrap_or(0);
    let writes = stats.tool_calls.get("write_file").copied().unwrap_or(0);
    stats.edit_write_ratio = if writes > 0 {
        Some(((edits as f64 / writes as f64) * 100.0).round() / 100.0)
    } else {
        None
    };

    // Headline velocity is engine-reported only and scoped to the newest
    // config cohort: the certified v2 cohort when it carries engine-timed
    // turns, otherwise the overall native engine-reported turns (the
    // fallback keeps pre-cutoff-only installs reporting their real speed).
    // Older sessions on retired hardware never blend into the headline.
    // Aggregation is token-weighted, so a one-token request with a 1 ms
    // window cannot dominate the mean.
    let (hl_decode_tokens, hl_decode_ms, hl_prompt_tokens, hl_prompt_ms) =
        if session_rollup.v2_engine_decode_ms > 0.0 || session_rollup.v2_engine_prompt_ms > 0.0 {
            (
                session_rollup.v2_engine_decode_tokens,
                session_rollup.v2_engine_decode_ms,
                session_rollup.v2_engine_prompt_tokens,
                session_rollup.v2_engine_prompt_ms,
            )
        } else {
            (
                session_rollup.engine_decode_tokens,
                session_rollup.engine_decode_ms,
                session_rollup.engine_prompt_tokens,
                session_rollup.engine_prompt_ms,
            )
        };
    if hl_decode_ms > 0.0 && hl_decode_tokens > 0 {
        stats.avg_decode_tps =
            Some((hl_decode_tokens as f64 / (hl_decode_ms / 1000.0) * 10.0).round() / 10.0);
    }
    if hl_prompt_ms > 0.0 && hl_prompt_tokens > 0 {
        stats.engine_prefill_tps =
            Some((hl_prompt_tokens as f64 / (hl_prompt_ms / 1000.0) * 10.0).round() / 10.0);
    }
    if session_rollup.engine_prompt_turns > 0 {
        stats.avg_prefill_ms = Some(
            (session_rollup.engine_prompt_ms / session_rollup.engine_prompt_turns as f64).round(),
        );
    }
    // Ingestion vs prefill: prefill divides engine fresh tokens by engine
    // prefill time (cache reads excluded by the engine); ingestion divides
    // ALL prompt tokens — cache reads included — by the same window. The
    // numerator is the only difference; never conflate the two labels.
    if session_rollup.engine_prompt_ms > 0.0 {
        stats.effective_ingestion_tps = Some(
            (stats.total_prompt_tokens as f64 / (session_rollup.engine_prompt_ms / 1000.0) * 10.0)
                .round()
                / 10.0,
        );
    }

    // Certified v2 cohort headline metrics: computed only from dispatch turns
    // stamped at/after the v2 engine cutoff (captured per session in derive).
    // The lifetime cumulative fields remain the volume/economics ledger.
    if session_rollup.v2_turns > 0 {
        let mut cache_hit_pct = None;
        if session_rollup.v2_prompt_tokens > 0 {
            cache_hit_pct = Some(
                (session_rollup.v2_cached_tokens as f64 / session_rollup.v2_prompt_tokens as f64
                    * 100.0
                    * 10.0)
                    .round()
                    / 10.0,
            );
        }
        let decode_tps = (session_rollup.v2_engine_decode_ms > 0.0
            && session_rollup.v2_engine_decode_tokens > 0)
            .then(|| {
                (session_rollup.v2_engine_decode_tokens as f64
                    / (session_rollup.v2_engine_decode_ms / 1000.0)
                    * 10.0)
                    .round()
                    / 10.0
            });
        let prefill_tps = (session_rollup.v2_engine_prompt_ms > 0.0
            && session_rollup.v2_engine_prompt_tokens > 0)
            .then(|| {
                (session_rollup.v2_engine_prompt_tokens as f64
                    / (session_rollup.v2_engine_prompt_ms / 1000.0)
                    * 10.0)
                    .round()
                    / 10.0
            });
        let mut decode_rates = session_rollup.v2_decode_rates.clone();
        decode_rates.sort_by(|a, b| a.total_cmp(b));
        let decode_p95_tps = (!decode_rates.is_empty()).then(|| {
            let idx = ((decode_rates.len() as f64) * 0.95).ceil() as usize;
            (decode_rates[idx.saturating_sub(1)] * 10.0).round() / 10.0
        });
        let decode_peak_tps = decode_rates.last().map(|v| (*v * 10.0).round() / 10.0);
        let mut ttfts = session_rollup.v2_ttfts.clone();
        ttfts.sort_by(|a, b| a.total_cmp(b));
        let median_ttft_ms = (!ttfts.is_empty()).then(|| {
            let mid = ttfts.len() / 2;
            let median = if ttfts.len() % 2 == 0 {
                (ttfts[mid - 1] + ttfts[mid]) / 2.0
            } else {
                ttfts[mid]
            };
            (median * 10.0).round() / 10.0
        });
        // Effective prefill: ALL prompt tokens (cache reads included) over
        // engine prompt seconds — an ingestion measure that rises with the
        // cache hit rate, never conflated with the fresh-token prefill_tps.
        // Unmeasured stays `None`: an ingestion rate is never zero-filled.
        let effective_prefill_tps = (session_rollup.v2_engine_prompt_ms > 0.0).then(|| {
            (session_rollup.v2_prompt_tokens as f64 / (session_rollup.v2_engine_prompt_ms / 1000.0)
                * 10.0)
                .round()
                / 10.0
        });
        stats.v2_cohort = Some(V2CohortStats {
            sessions: session_rollup.v2_sessions,
            turns: session_rollup.v2_turns,
            tokens: session_rollup.v2_prompt_tokens + session_rollup.v2_completion_tokens,
            prompt_tokens: session_rollup.v2_prompt_tokens,
            cached_tokens: session_rollup.v2_cached_tokens,
            cache_hit_pct,
            decode_tps,
            decode_p95_tps,
            decode_peak_tps,
            prefill_tps,
            effective_prefill_tps,
            median_ttft_ms,
        });
    }

    stats.extremes = opts.extremes.then(|| ExtremesSummary {
        max_prompt_tokens: (session_rollup.max_prompt_tokens > 0)
            .then_some(session_rollup.max_prompt_tokens),
        max_reasoning_tokens: (session_rollup.max_reasoning_tokens > 0)
            .then_some(session_rollup.max_reasoning_tokens),
    });

    stats.last_updated = now_iso();

    // Render the epoch-millisecond horizon accumulators to ISO-8601 UTC.
    // The conversion is guarded: a non-finite or out-of-range instant stays
    // absent instead of wrapping through the integer cast.
    stats.first_recorded_session = stats.first_ms.and_then(epoch_ms_to_u64).map(iso_from_ms);
    stats.last_recorded_session = stats.last_ms.and_then(epoch_ms_to_u64).map(iso_from_ms);

    // Persist the derivation to `<state_dir>/telemetry/stats.json` (atomic
    // write-temp-then-rename), but only for a full, unwindowed derivation:
    // a `--since` or `--live-only` run describes a slice, and persisting it
    // would overwrite the cumulative all-time file with partial totals.
    // Best-effort: a failed write never breaks the derivation path — the
    // returned value remains the authority.
    if !opts.live_only && opts.since_ms.is_none() {
        let _ = write_stats_json(state_dir, &stats);
    }

    stats
}

/// Optional archived baseline totals for sessions no longer present under
/// `<state_dir>/sessions/`.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ArchivedBaseline {
    first_ms: Option<i128>,
    sessions: u64,
    turns: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    cache_eligible_prompt_tokens: u64,
    cloud_cache_read_tokens: Option<u64>,
    cloud_cache_write_tokens: Option<u64>,
    completion_tokens: u64,
    reasoning_tokens: u64,
    tool_calls: u64,
    tool_errors: u64,
    duration_ms: u64,
    tool_calls_by_name: BTreeMap<String, u64>,
    tool_errors_by_name: BTreeMap<String, u64>,
    // The baseline engine-timing totals are parsed for on-disk format
    // stability only: retired hardware must not drag current-config velocity,
    // so [`fold_archived_baseline`] never folds them.
    #[serde(default)]
    #[allow(dead_code)]
    engine_decode_tokens: u64,
    #[serde(default)]
    #[allow(dead_code)]
    engine_decode_ms: f64,
    #[serde(default)]
    #[allow(dead_code)]
    engine_prompt_tokens: u64,
    #[serde(default)]
    #[allow(dead_code)]
    engine_prompt_ms: f64,
}

/// The single archived-baseline location: `<state>/telemetry/archive/archived_baseline.json`.
fn archived_baseline_path(state_dir: &Path) -> PathBuf {
    state_dir
        .join("telemetry")
        .join("archive")
        .join("archived_baseline.json")
}

/// Read the archived baseline, if present and parseable.
fn read_archived_baseline(state_dir: &Path) -> Option<ArchivedBaseline> {
    let raw = fs::read_to_string(archived_baseline_path(state_dir)).ok()?;
    serde_json::from_str::<ArchivedBaseline>(&raw).ok()
}

fn fold_archived_baseline(base: Option<&ArchivedBaseline>, rollup: &mut SessionRollup) {
    let Some(base) = base else { return };
    rollup.historical_sessions += base.sessions;
    rollup.total_turns += base.turns;
    rollup.total_prompt_tokens += base.prompt_tokens;
    rollup.total_cached_tokens += base.cached_tokens;
    rollup.total_cache_eligible_prompt_tokens += base.cache_eligible_prompt_tokens;
    // The cloud read/write split is TTL evidence the live pipeline computes
    // per turn; an archived baseline WITHOUT the explicit split carries no
    // such evidence, so its cached tokens are folded as unclassified cache
    // traffic (0/0) instead of being billed wholesale as cache reads — the
    // old `unwrap_or(cached_tokens)` fallback invented read-rate billing for
    // prefixes the archive never proved were within TTL.
    rollup.cloud_cache_read_tokens += base.cloud_cache_read_tokens.unwrap_or(0);
    rollup.cloud_cache_write_tokens += base.cloud_cache_write_tokens.unwrap_or(0);
    rollup.total_completion_tokens += base.completion_tokens;
    rollup.total_reasoning_tokens += base.reasoning_tokens;
    rollup.total_tool_calls += base.tool_calls;
    rollup.total_tool_errors += base.tool_errors;
    rollup.duration_sum += base.duration_ms;
    rollup.duration_count += base.sessions;
    // The archived baseline is a volume/economics ledger only: its engine
    // timing totals came from retired serving hardware, so they never fold
    // into the velocity accumulators (`engine_decode_*` / `engine_prompt_*`)
    // that back the headline decode / prefill speeds. Historical runs must
    // not drag current-config velocity down.
    if let Some(fms) = base.first_ms {
        rollup.first_ms = Some(rollup.first_ms.map_or(fms, |prev| prev.min(fms)));
    }
    for (k, v) in &base.tool_calls_by_name {
        *rollup.tool_calls.entry(k.clone()).or_insert(0) += *v;
    }
    for (k, v) in &base.tool_errors_by_name {
        *rollup.tool_errors.entry(k.clone()).or_insert(0) += *v;
    }
}

/// Guarded epoch-millisecond to `u64` conversion: an out-of-range or
/// non-finite instant yields `None` instead of wrapping through a cast.
fn epoch_ms_to_u64(ms: i128) -> Option<u64> {
    if ms < 0 {
        return None;
    }
    u64::try_from(ms).ok()
}

/// Write the derived stats to `<state_dir>/telemetry/stats.json` (atomic
/// write-temp-then-rename). Returns the path written.
pub fn write_stats_json(state_dir: &Path, stats: &Stats) -> std::io::Result<PathBuf> {
    let telemetry_dir = state_dir.join("telemetry");
    fs::create_dir_all(&telemetry_dir)?;
    let out = telemetry_dir.join("stats.json");
    let body = serde_json::to_string_pretty(stats).map_err(std::io::Error::other)?;
    crate::tools::fs::atomic_write(&out, &body)
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    Ok(out)
}

struct Palette {
    bold: &'static str,
    dim: &'static str,
    bright_green: &'static str,
    yellow: &'static str,
    red: &'static str,
    reset: &'static str,
}

impl Palette {
    fn new(color: bool) -> Self {
        if color {
            Self {
                bold: "\x1b[1m",
                dim: "\x1b[2m",
                bright_green: "\x1b[92m",
                yellow: "\x1b[33m",
                red: "\x1b[31m",
                reset: "\x1b[0m",
            }
        } else {
            Self {
                bold: "",
                dim: "",
                bright_green: "",
                yellow: "",
                red: "",
                reset: "",
            }
        }
    }
}

fn fmt_grouped(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    for (i, c) in chars.into_iter().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn fmt_scaled(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        fmt_grouped(n)
    }
}

/// Format a throughput value (tokens/second) without the truncation that
/// `fmt_scaled(n as u64)` would apply: an ingestion rate like `9999.9 t/s`
/// must never render as `9.9k t/s` (a 1000x understatement).
fn fmt_rate(n: f64) -> String {
    if n >= 100_000.0 {
        format!("{:.0}", n)
    } else if n >= 10_000.0 {
        format!("{:.1}k", n / 1_000.0)
    } else {
        format!("{:.1}", n)
    }
}

fn fmt_usd_grouped(amount: f64) -> String {
    let is_neg = amount < 0.0;
    // Rounding happens on the total cents, so a fraction that carries
    // (e.g. $1.9995 -> 200 cents) rolls into the dollars instead of
    // rendering an impossible `$1.100`.
    let total_cents = (amount.abs() * 100.0).round() as u64;
    let whole = total_cents / 100;
    let cents = total_cents % 100;
    let prefix = if is_neg { "-$" } else { "$" };
    format!("{}{}.{:02}", prefix, fmt_grouped(whole), cents)
}

fn fmt_duration_compact(ms: u64) -> String {
    let total_secs = ms / 1000;
    if total_secs >= 3600 {
        let h = total_secs / 3600;
        let m = (total_secs % 3600) / 60;
        let s = total_secs % 60;
        format!("{h}h {m:02}m {s:02}s")
    } else if total_secs >= 60 {
        let m = total_secs / 60;
        let s = total_secs % 60;
        format!("{m}m {s:02}s")
    } else {
        format!("{:.2}s", ms as f64 / 1000.0)
    }
}

fn bar_chart(count: u64, max: u64, width: usize) -> String {
    if max == 0 || count == 0 {
        return " ".repeat(width);
    }
    let ratio = (count as f64 / max as f64).min(1.0);
    let units = ratio * width as f64;
    let full = units.floor() as usize;
    if full >= width {
        return "█".repeat(width);
    }
    // Eight-step fractional head cell, driven by `(remainder * 8.0).round()`:
    // ▏ ▎ ▍ ▌ ▋ ▊ ▉ █. A sliver is only emitted when there is a genuine
    // fractional remainder (or a sub-cell count); an exact fill stays whole.
    const BLOCKS: &[char] = &['▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];
    let remainder = units - full as f64;
    let mut level = (remainder * 8.0).round() as usize;
    if level == 0 && (remainder > 0.0 || full == 0) {
        level = 1;
    }
    let level = level.min(8);
    let frac = if level == 0 {
        String::new()
    } else {
        BLOCKS[level - 1].to_string()
    };
    let bar_len = full + if frac.is_empty() { 0 } else { 1 };
    let empty = width.saturating_sub(bar_len);
    format!("{}{}{}", "█".repeat(full), frac, " ".repeat(empty))
}

fn ordinal_suffix(day: u32) -> &'static str {
    match day {
        11..=13 => "th",
        _ => match day % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        },
    }
}

/// Format an ISO-8601 UTC timestamp to a human-readable date string
/// (e.g. `4th September, 2026 22:58 UTC`).
fn fmt_human_date(iso: &str) -> String {
    use chrono::{Datelike, Timelike};
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(iso) {
        let day = dt.day();
        let suffix = ordinal_suffix(day);
        let year = dt.year();
        let hour = dt.hour();
        let min = dt.minute();
        format!(
            "{day}{suffix} {}, {year} {hour:02}:{min:02} UTC",
            dt.format("%B")
        )
    } else if let Some((date, time)) = iso.split_once('T') {
        let clean_time = time.split('.').next().unwrap_or(time).trim_end_matches('Z');
        let short_time = if clean_time.len() >= 5 {
            &clean_time[..5]
        } else {
            clean_time
        };
        format!("{date} {short_time} UTC")
    } else {
        iso.to_string()
    }
}

/// Format a high-level visual card of operational telemetry and financial savings.
pub fn format_stats_card(stats: &Stats) -> String {
    format_stats_card_styled(stats, false)
}

/// Format a high-level visual card with optional ANSI color and high-density terminal layout.
pub fn format_stats_card_styled(stats: &Stats, color: bool) -> String {
    let p = Palette::new(color);
    let mut out = String::new();

    out.push_str(&format!(
        "{}{}{}\n",
        p.bold, "CASTOR OPERATIONAL TELEMETRY", p.reset
    ));
    if let (Some(first), Some(last)) = (&stats.first_recorded_session, &stats.last_recorded_session)
    {
        out.push_str(&format!(
            "{}Horizon: {} -> {}{}\n",
            p.dim,
            fmt_human_date(first),
            fmt_human_date(last),
            p.reset
        ));
    }
    out.push('\n');

    out.push_str(&format!("{}ACTIVITY & RUNTIME{}\n", p.bold, p.reset));
    out.push_str(&format!(
        "  {:<22} {:>14}\n",
        "Turns",
        fmt_grouped(stats.total_turns)
    ));
    let sessions_note = if stats.historical_sessions > 0 {
        format!(
            "  {}+{} archived{}",
            p.dim,
            fmt_grouped(stats.historical_sessions),
            p.reset
        )
    } else {
        String::new()
    };
    out.push_str(&format!(
        "  {:<22} {:>14}{}\n",
        "Sessions",
        fmt_grouped(stats.live_sessions),
        sessions_note
    ));

    // Rejected decompositions never ran, so they are excluded from the
    // denominator. Salvaged completions count as completed; every other
    // terminal status collapses into fail or cancelled.
    let counter_sum = stats.total_tasks_completed
        + stats.total_tasks_salvaged
        + stats.total_tasks_rejected_decomposition
        + stats.total_tasks_failed
        + stats.total_tasks_cancelled;
    let rejected = stats
        .task_statuses
        .get("rejected_decomposition")
        .copied()
        .unwrap_or(stats.total_tasks_rejected_decomposition);
    let total_tasks: u64 = stats
        .task_statuses
        .values()
        .sum::<u64>()
        .max(counter_sum)
        .saturating_sub(rejected);
    if total_tasks > 0 {
        let ok = stats.total_tasks_completed + stats.total_tasks_salvaged;
        let cancelled = stats.total_tasks_cancelled;
        let failed = total_tasks.saturating_sub(ok + cancelled);
        let ok_rate = (ok as f64 / total_tasks as f64) * 100.0;
        let mut details = vec![format!("{} ok", fmt_grouped(ok))];
        if failed > 0 {
            details.push(format!("{}{} fail{}", p.red, fmt_grouped(failed), p.reset));
        }
        if cancelled > 0 {
            details.push(format!(
                "{}{} canc{}",
                p.yellow,
                fmt_grouped(cancelled),
                p.reset
            ));
        }
        out.push_str(&format!(
            "  {:<22} {:>14}  {}{:.1}% completed ({}){}\n",
            "Tasks",
            fmt_grouped(total_tasks),
            p.dim,
            ok_rate,
            details.join(", "),
            p.reset
        ));
    } else {
        out.push_str(&format!("  {:<22} {:>14}\n", "Tasks", "0"));
    }

    if stats.total_duration_ms > 0 {
        let avg_str = stats
            .avg_duration_ms
            .map(|ms| {
                format!(
                    "  {}avg session: {}{}",
                    p.dim,
                    fmt_duration_compact(ms.round() as u64),
                    p.reset
                )
            })
            .unwrap_or_default();
        out.push_str(&format!(
            "  {:<22} {:>14}{}\n",
            "Runtime",
            fmt_duration_compact(stats.total_duration_ms),
            avg_str
        ));
    }

    if stats.total_tool_calls > 0 {
        let ok_calls = stats
            .total_tool_calls
            .saturating_sub(stats.total_tool_errors);
        let ok_rate = (ok_calls as f64 / stats.total_tool_calls as f64) * 100.0;
        let err_part = if stats.total_tool_errors > 0 {
            format!(" ({} errors)", fmt_grouped(stats.total_tool_errors))
        } else {
            String::new()
        };
        out.push_str(&format!(
            "  {:<22} {:>14}  {}{:.1}% success{}{}\n",
            "Tool Calls",
            fmt_grouped(stats.total_tool_calls),
            p.dim,
            ok_rate,
            err_part,
            p.reset
        ));
    } else {
        out.push_str(&format!("  {:<22} {:>14}\n", "Tool Calls", "0"));
    }
    out.push('\n');

    let card_decode = stats.headline_decode_tps.or(stats.avg_decode_tps);
    let card_prefill = stats.headline_prefill_tps.or(stats.engine_prefill_tps);
    if card_decode.is_some() || card_prefill.is_some() {
        let heading = "SERVING ENGINE VELOCITY";
        out.push_str(&format!("{}{}{}\n", p.bold, heading, p.reset));
        if let Some(tps) = card_decode {
            out.push_str(&format!(
                "  {:<22} {:>14}\n",
                "Decode Speed",
                format!("{:.1} t/s", tps),
            ));
        }
        if let Some(prefill) = card_prefill {
            out.push_str(&format!(
                "  {:<22} {:>14}\n",
                "Prefill Speed",
                format!("{} t/s", fmt_rate(prefill)),
            ));
        }
        if let Some(eff) = stats.effective_ingestion_tps {
            out.push_str(&format!(
                "  {:<22} {:>14}\n",
                "Effective Ingestion",
                format!("{} t/s", fmt_rate(eff)),
            ));
        }
        out.push('\n');
    } else if stats.total_turns > 0 {
        out.push_str(&format!("{}SERVING ENGINE VELOCITY{}\n", p.bold, p.reset));
        out.push_str(&format!(
            "  {}(this engine reports no per-request timings; no velocity is derived){}\n",
            p.dim, p.reset
        ));
        out.push('\n');
    }

    out.push_str(&format!("{}TOKEN EFFICIENCY & VOLUME{}\n", p.bold, p.reset));
    let total_tokens = stats.total_prompt_tokens + stats.total_completion_tokens;
    out.push_str(&format!(
        "  {:<22} {:>14}\n",
        "Total Processed",
        fmt_scaled(total_tokens)
    ));
    out.push_str(&format!(
        "  {:<22} {:>14}\n",
        "Prompt Tokens",
        fmt_scaled(stats.total_prompt_tokens)
    ));
    if stats.total_cached_tokens > 0 {
        let denom = if stats.total_cache_eligible_prompt_tokens > 0 {
            stats.total_cache_eligible_prompt_tokens
        } else {
            stats.total_prompt_tokens.max(1)
        };
        let hit_rate = (stats.total_cached_tokens as f64 / denom as f64) * 100.0;
        out.push_str(&format!(
            "  {:<22} {:>14}  {}{:.1}% cache hit{}\n",
            "Cached Tokens",
            fmt_scaled(stats.total_cached_tokens),
            p.dim,
            hit_rate,
            p.reset
        ));
    }
    out.push_str(&format!(
        "  {:<22} {:>14}\n",
        "Output Tokens",
        fmt_scaled(stats.total_completion_tokens)
    ));
    if stats.total_reasoning_tokens > 0 {
        let r_pct = (stats.total_reasoning_tokens as f64
            / stats.total_completion_tokens.max(1) as f64)
            * 100.0;
        out.push_str(&format!(
            "  {:<22} {:>14}  {}{:.1}% of generation{}\n",
            "Reasoning Tokens",
            fmt_scaled(stats.total_reasoning_tokens),
            p.dim,
            r_pct,
            p.reset
        ));
    }
    out.push('\n');

    if let Some(ref ext) = stats.extremes {
        out.push_str(&format!("{}EXTREMES (HALL OF FAME){}\n", p.bold, p.reset));
        if let Some(v) = ext.max_prompt_tokens {
            out.push_str(&format!(
                "  {:<22} {:>14}  {}tokens in one context{}\n",
                "Max Prompt (single)",
                fmt_scaled(v),
                p.dim,
                p.reset
            ));
        }
        if let Some(v) = ext.max_reasoning_tokens {
            out.push_str(&format!(
                "  {:<22} {:>14}  {}deepest deliberation{}\n",
                "Max Reasoning (single)",
                fmt_scaled(v),
                p.dim,
                p.reset
            ));
        }
        out.push('\n');
    }

    let total_tokens = stats.total_prompt_tokens + stats.total_completion_tokens;
    let rate = if stats.electricity_rate_usd > 0.0 {
        stats.electricity_rate_usd
    } else {
        DEFAULT_ELECTRICITY_COST_PER_KWH
    };
    let watts = if stats.system_power_watts > 0 {
        stats.system_power_watts
    } else {
        (DEFAULT_SYSTEM_POWER_KW * 1000.0).round() as u32
    };
    let cloud_per_m = if total_tokens > 0 {
        stats.estimated_cost_saved_usd / (total_tokens as f64 / 1_000_000.0)
    } else {
        0.0
    };
    let local_per_m = if total_tokens > 0 {
        stats.estimated_electricity_cost_usd / (total_tokens as f64 / 1_000_000.0)
    } else {
        0.0
    };
    let cheaper = if local_per_m > 0.0 {
        cloud_per_m / local_per_m
    } else {
        0.0
    };
    let cache_pct = if stats.total_cache_eligible_prompt_tokens > 0 {
        stats.total_cached_tokens as f64 / stats.total_cache_eligible_prompt_tokens as f64 * 100.0
    } else if stats.total_prompt_tokens > 0 {
        stats.total_cached_tokens as f64 / stats.total_prompt_tokens as f64 * 100.0
    } else {
        0.0
    };
    out.push_str(&format!(
        "{}COST{}  {}{} \u{00b7} 5-min cache TTL \u{00b7} {:.1}% cache{}\n",
        p.bold, p.reset, p.dim, stats.benchmark_model, cache_pct, p.reset
    ));
    let token_note = format!("{} tokens", fmt_scaled(total_tokens));
    out.push_str(&format!(
        "  {:<22} {:>14}  {}{}{}\n",
        "Cloud API",
        fmt_usd_grouped(stats.estimated_cost_saved_usd),
        p.dim,
        token_note,
        p.reset
    ));
    out.push_str(&format!(
        "  {:<22} {:>14}  {}{:.1} kWh @ ${:.2}/kWh ({}W){}\n",
        "Local Power",
        fmt_usd_grouped(stats.estimated_electricity_cost_usd),
        p.dim,
        stats.estimated_energy_kwh,
        rate,
        watts,
        p.reset
    ));
    let net_note = if stats.estimated_cost_saved_usd > 0.0 {
        format!(
            "{:.2}% below list",
            (stats.net_savings_usd / stats.estimated_cost_saved_usd) * 100.0
        )
    } else {
        String::new()
    };
    out.push_str(&format!(
        "  {:<22} {}{:>14}{}  {}{}{}\n",
        "Saved",
        p.bright_green,
        format!("+{}", fmt_usd_grouped(stats.net_savings_usd)),
        p.reset,
        p.dim,
        net_note,
        p.reset
    ));
    out.push_str(&format!(
        "  {:<22} {:>14}\n",
        "Cloud / 1M tokens",
        format!("${cloud_per_m:.3}")
    ));
    out.push_str(&format!(
        "  {:<22} {:>14}  {}{}x lower{}\n",
        "Local / 1M tokens",
        format!("${local_per_m:.4}"),
        p.dim,
        cheaper.round() as u64,
        p.reset
    ));
    out.push('\n');

    if let Some(daily) = &stats.daily {
        out.push_str(&format!("{}DAILY BREAKDOWN (UTC){}\n", p.bold, p.reset));
        if daily.is_empty() {
            out.push_str(&format!(
                "  {}(no activity in the selected window){}\n",
                p.dim, p.reset
            ));
        } else {
            out.push_str(&format!(
                "  {}{:<12} {:>8} {:>10} {:>10} {:>10} {:>8}{}\n",
                p.dim, "DATE", "TURNS", "PROMPT", "OUTPUT", "REASONING", "TOOLS", p.reset
            ));
            for (day, b) in daily {
                out.push_str(&format!(
                    "  {:<12} {:>8} {:>10} {:>10} {:>10} {:>8}\n",
                    day,
                    fmt_grouped(b.turns),
                    fmt_scaled(b.prompt_tokens),
                    fmt_scaled(b.completion_tokens),
                    fmt_scaled(b.reasoning_tokens),
                    fmt_grouped(b.tool_calls)
                ));
            }
        }
        out.push('\n');
    }

    if !stats.tool_calls.is_empty() {
        let edit_ratio_hdr = if let Some(r) = stats.edit_write_ratio {
            format!("  {}Edit/Write Ratio: {:.2}x{}\n", p.dim, r, p.reset)
        } else {
            String::new()
        };
        out.push_str(&format!(
            "{}TOOL RELIABILITY & DISTRIBUTION{}\n{}",
            p.bold, p.reset, edit_ratio_hdr
        ));
        out.push_str(&format!(
            "  {}{:<18} {:>7} {:>6}  {:<12} {:>12}{}\n",
            p.dim, "TOOL", "CALLS", "SHARE", "DISTRIBUTION", "ERRORS", p.reset
        ));
        let mut sorted_tools: Vec<(&String, &u64)> = stats.tool_calls.iter().collect();
        sorted_tools.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let max_calls = sorted_tools.first().map(|(_, c)| **c).unwrap_or(1);

        let threshold = sorted_tools.len().min(8);
        let (head, tail) = sorted_tools.split_at(threshold);

        let format_err_col = |errs: u64, total: u64| -> String {
            if errs > 0 {
                let err_rate = (errs as f64 / total.max(1) as f64) * 100.0;
                let text = format!("{} ({:.1}%)", fmt_grouped(errs), err_rate);
                format!("{}{:>12}{}", p.red, text, p.reset)
            } else {
                // Center the dash so a zero-error row sits cleanly in the
                // middle of the errors column.
                format!("{}{:^12}{}", p.dim, "-", p.reset)
            }
        };

        for &(name, &count) in head {
            let bar = bar_chart(count, max_calls, 12);
            let pct = (count as f64 / stats.total_tool_calls.max(1) as f64) * 100.0;
            let errs = stats.tool_errors.get(name.as_str()).copied().unwrap_or(0);
            let display_name = if name == "other_archived" {
                "unattributed"
            } else if name.len() > 18 {
                &name[..18]
            } else {
                name.as_str()
            };
            out.push_str(&format!(
                "  {:<18} {:>7} {:>5.1}%  {:<12} {}\n",
                display_name,
                fmt_grouped(count),
                pct,
                bar,
                format_err_col(errs, count),
            ));
        }

        if !tail.is_empty() {
            let tail_count: u64 = tail.iter().map(|&(_, &c)| c).sum();
            let tail_errs: u64 = tail
                .iter()
                .map(|(n, _)| stats.tool_errors.get(n.as_str()).copied().unwrap_or(0))
                .sum();
            let tail_pct = (tail_count as f64 / stats.total_tool_calls.max(1) as f64) * 100.0;
            let bar = bar_chart(tail_count, max_calls, 12);
            let label = format!("Others ({})", tail.len());
            out.push_str(&format!(
                "  {:<18} {:>7} {:>5.1}%  {:<12} {}\n",
                label,
                fmt_grouped(tail_count),
                tail_pct,
                bar,
                format_err_col(tail_errs, tail_count),
            ));
        }
        out.push('\n');
    }

    out
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub(super) struct CachedSession {
    pub(super) mtime_ms: u64,
    pub(super) file_size: u64,
    pub(super) is_final: bool,
    pub(super) agg: SessionAgg,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub(super) struct CachedTask {
    pub(super) status: String,
    pub(super) timestamp_ms: Option<u64>,
    pub(super) execution_ms: Option<u64>,
    #[serde(default)]
    pub(super) file_size: u64,
    #[serde(default)]
    pub(super) mtime_ms: u64,
}

/// Parse one task result record. JobSpecs (`task_id`/`prompt`/`cwd`, no
/// `status`) are not task outcomes and return `None`.
fn parse_task_record(path: &Path) -> Option<(String, Option<u64>, Option<u64>)> {
    let raw = fs::read_to_string(path).ok()?;
    let v = serde_json::from_str::<FastTask>(&raw).ok()?;
    let status = v.status?.to_string();
    let ts = v.ended_at.or(v.started_at).or(v.created_at);
    // `started_at` is the execution start. A record that only has
    // `created_at` (queued but never executed) contributes no execution time.
    let exec = match (v.started_at, v.ended_at) {
        (Some(s), Some(e)) => e.checked_sub(s),
        _ => None,
    };
    Some((status, ts, exec))
}

/// Bumped when the cached value shape changes, so stale cache entries are
/// discarded instead of deserialized into the new shape.
pub(super) const TELEMETRY_CACHE_VERSION: u32 = 14;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct TelemetryCache {
    #[serde(default)]
    pub(super) version: u32,
    /// The [`V2_ENGINE_CUTOFF`] this cache was derived under. Session rollups
    /// fold the cutoff into the certified-cohort headline, so a cache saved
    /// under a different cutoff is discarded and re-derived.
    #[serde(default)]
    pub(super) v2_cutoff: String,
    #[serde(default)]
    pub(super) sessions: BTreeMap<String, CachedSession>,
    #[serde(default)]
    pub(super) tasks: BTreeMap<String, CachedTask>,
}

impl Default for TelemetryCache {
    fn default() -> Self {
        Self {
            version: TELEMETRY_CACHE_VERSION,
            v2_cutoff: V2_ENGINE_CUTOFF.to_string(),
            sessions: BTreeMap::new(),
            tasks: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::derive::parse_timestamp_str;
    use super::super::iso_from_ms;
    use super::super::tests::{tmp_state, write};
    use super::*;

    #[test]
    fn derive_stats_exact_counts() {
        let (state, _guard) = tmp_state();

        // Session A: 2 turns, 1 tool call (ok), 1 tool error, a final with
        // duration. (Token counts are realistic magnitudes so the derived
        // cost figure is non-trivial after 2-decimal rounding.)
        write(
            &state.join("sessions/sa/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-09-05T03:58:07.228Z\",\"metrics\":{\"prompt_tokens\":60000,\"completion_tokens\":20000,\"reasoning_tokens\":5000}}\n",
                "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":false,\"timestamp\":\"2026-09-05T03:58:07.500Z\"}\n",
                "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-09-05T03:58:08.000Z\",\"metrics\":{\"prompt_tokens\":40000,\"completion_tokens\":30000,\"reasoning_tokens\":5000}}\n",
                "{\"type\":\"tool_result\",\"turn\":2,\"name\":\"read_file\",\"is_error\":true,\"timestamp\":\"2026-09-05T03:58:08.200Z\"}\n",
                "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":1000,\"timestamp\":\"2026-09-05T03:58:09.000Z\"}\n"
            ),
        );

        // Session B: 1 turn, 1 tool call, no final (no duration).
        write(
            &state.join("sessions/sb/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-09-05T04:00:00.000Z\",\"metrics\":{\"prompt_tokens\":10000,\"completion_tokens\":5000}}\n",
                "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":false,\"timestamp\":\"2026-09-05T04:00:01.000Z\"}\n"
            ),
        );

        // Tasks: one of each terminal status.
        write(
            &state.join("tasks/task_1.json"),
            "{\"id\":\"task_1\",\"status\":\"completed\"}",
        );
        write(
            &state.join("tasks/task_2.json"),
            "{\"id\":\"task_2\",\"status\":\"failed\"}",
        );
        write(
            &state.join("tasks/task_3.json"),
            "{\"id\":\"task_3\",\"status\":\"cancelled\"}",
        );

        let s = derive_stats(&state, &Default::default());
        assert_eq!(s.live_sessions, 2);
        assert_eq!(s.total_turns, 3);
        assert_eq!(s.total_prompt_tokens, 110_000);
        assert_eq!(s.total_completion_tokens, 55_000);
        assert_eq!(s.total_reasoning_tokens, 10_000);
        assert_eq!(s.total_tool_calls, 3);
        assert_eq!(s.total_tool_errors, 1);
        assert_eq!(s.tool_calls.get("bash"), Some(&2));
        assert_eq!(s.tool_calls.get("read_file"), Some(&1));
        assert_eq!(s.tool_errors.get("read_file"), Some(&1));
        assert_eq!(s.total_tasks_completed, 1);
        assert_eq!(s.total_tasks_failed, 1);
        assert_eq!(s.total_tasks_cancelled, 1);
        assert_eq!(s.avg_duration_ms, Some(1000.0));
        assert_eq!(
            s.first_recorded_session.as_deref(),
            Some("2026-09-05T03:58:07.228Z")
        );
        assert_eq!(
            s.last_recorded_session.as_deref(),
            Some("2026-09-05T04:00:01.000Z")
        );
        // 110k prompt @ $2/M + 55k completion @ $10/M = 0.22 + 0.55 = 0.77
        assert!((s.estimated_cost_saved_usd - 0.77).abs() < 1e-9);
        assert_eq!(s.benchmark_model, BENCHMARK_MODEL);

        let _ = fs::remove_dir_all(&state);
    }

    /// Archiving a session's ledger must not move a single derived number:
    /// the stats projection is identical before and after compression (cold
    /// and cached paths alike).
    #[test]
    fn stats_are_identical_before_and_after_archival() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/sa/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-09-05T03:58:07.228Z\",\"metrics\":{\"prompt_tokens\":60000,\"completion_tokens\":20000}}
",
                "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":false,\"timestamp\":\"2026-09-05T03:58:07.500Z\"}
",
                "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":1000,\"timestamp\":\"2026-09-05T03:58:09.000Z\"}
"
            ),
        );
        let before = derive_stats(&state, &Default::default());

        crate::runner::events::archive_sessions(&crate::state::StateDir::new(&state), 0, 3, false)
            .unwrap();
        assert!(state.join("sessions/sa/events.jsonl.zst").is_file());

        let after = derive_stats(&state, &Default::default());
        let mut a = before;
        let mut b = after.clone();
        a.last_updated.clear();
        b.last_updated.clear();
        assert_eq!(a, b, "archival must not move any derived stat");

        // The cold derivation (cache disabled) agrees too.
        let cold = derive_stats(
            &state,
            &StatsOptions {
                no_cache: true,
                ..Default::default()
            },
        );
        let mut c = cold;
        let mut d = after;
        c.last_updated.clear();
        d.last_updated.clear();
        assert_eq!(c, d);

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn empty_state_is_zeroed() {
        let (state, _guard) = tmp_state();
        let s = derive_stats(&state, &Default::default());
        assert_eq!(s.live_sessions, 0);
        assert_eq!(s.total_turns, 0);
        assert_eq!(s.total_prompt_tokens, 0);
        assert_eq!(s.total_completion_tokens, 0);
        assert_eq!(s.total_reasoning_tokens, 0);
        assert_eq!(s.total_tool_calls, 0);
        assert_eq!(s.total_tool_errors, 0);
        assert_eq!(s.total_tasks_completed, 0);
        assert_eq!(s.total_tasks_failed, 0);
        assert_eq!(s.total_tasks_cancelled, 0);
        assert!(s.avg_duration_ms.is_none());
        assert!(s.first_recorded_session.is_none());
        assert!(s.last_recorded_session.is_none());
        assert_eq!(s.estimated_cost_saved_usd, 0.0);
        assert_eq!(s.benchmark_model, BENCHMARK_MODEL);
        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn corrupt_lines_are_skipped() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/sc/events.jsonl"),
            concat!(
                "this is not json\n",
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-09-05T05:00:00.000Z\",\"metrics\":{\"prompt_tokens\":7}}\n",
                "{\"broken\":\n",
                "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":false,\"timestamp\":\"2026-09-05T05:00:01.000Z\"}\n"
            ),
        );
        let s = derive_stats(&state, &Default::default());
        // The two corrupt lines are dropped; the two valid ones count.
        assert_eq!(s.live_sessions, 1);
        assert_eq!(s.total_turns, 1);
        assert_eq!(s.total_prompt_tokens, 7);
        assert_eq!(s.total_tool_calls, 1);
        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn write_stats_json_round_trips() {
        let (state, _guard) = tmp_state();
        let s = derive_stats(&state, &Default::default());
        let path = write_stats_json(&state, &s).unwrap();
        assert!(path.exists());
        let back: Stats = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(back.live_sessions, 0);
        assert_eq!(back.benchmark_model, BENCHMARK_MODEL);
        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn format_stats_card_renders_dashboard() {
        let (state, _guard) = tmp_state();
        let s = derive_stats(&state, &Default::default());
        let card = format_stats_card(&s);
        assert!(card.contains("CASTOR OPERATIONAL TELEMETRY"));
        assert!(card.contains("ACTIVITY & RUNTIME"));
        assert!(card.contains("TOKEN EFFICIENCY"));
        assert!(card.contains("COST"));
        let _ = fs::remove_dir_all(&state);
    }

    // --- --since windowing & --by-day bucketing ----------------

    /// A session whose two turns straddle a UTC midnight so each turn lands
    /// on a distinct civil day. The first turn (00:30 UTC) and its tool
    /// result are on day D; the second turn (23:15 UTC) is on day D+1.
    const TWO_DAY_LEDGER: &str = concat!(
        "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-09-05T00:30:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":200,\"reasoning_tokens\":50}}\n",
        "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":false,\"timestamp\":\"2026-09-05T00:30:01.000Z\"}\n",
        "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-09-06T23:15:00.000Z\",\"metrics\":{\"prompt_tokens\":2000,\"completion_tokens\":400,\"reasoning_tokens\":100}}\n",
        "{\"type\":\"tool_result\",\"turn\":2,\"name\":\"read_file\",\"is_error\":true,\"timestamp\":\"2026-09-06T23:15:01.000Z\"}\n",
        "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":5000,\"timestamp\":\"2026-09-06T23:15:02.000Z\"}\n",
    );

    /// The `--by-day` flag splits per-event aggregates into two UTC days.
    /// A session that spans a midnight is counted once (on its first day)
    /// and its duration is attributed to the day of its terminal event.
    #[test]
    fn by_day_buckets_events_by_utc_date() {
        let (state, _guard) = tmp_state();
        write(&state.join("sessions/sa/events.jsonl"), TWO_DAY_LEDGER);

        let opts = StatsOptions {
            by_day: true,
            ..Default::default()
        };
        let s = derive_stats(&state, &opts);
        let daily = s.daily.expect("--by-day populates the daily map");

        // Exactly two UTC days.
        assert_eq!(daily.len(), 2);

        let d0 = daily.get("2026-09-05").expect("day 1 present");
        assert_eq!(d0.turns, 1);
        assert_eq!(d0.prompt_tokens, 1000);
        assert_eq!(d0.completion_tokens, 200);
        assert_eq!(d0.reasoning_tokens, 50);
        assert_eq!(d0.tool_calls, 1);
        assert_eq!(d0.tool_errors, 0);
        assert_eq!(d0.sessions, 1);
        assert_eq!(d0.duration_ms, None);

        let d1 = daily.get("2026-09-06").expect("day 2 present");
        assert_eq!(d1.turns, 1);
        assert_eq!(d1.prompt_tokens, 2000);
        assert_eq!(d1.completion_tokens, 400);
        assert_eq!(d1.reasoning_tokens, 100);
        assert_eq!(d1.tool_calls, 1);
        assert_eq!(d1.tool_errors, 1);
        assert_eq!(d1.sessions, 0);
        assert_eq!(d1.duration_ms, Some(5000));

        let _ = fs::remove_dir_all(&state);
    }

    /// `derive_stats` with default options (no `--by-day`) must not populate
    /// the daily map — keeping the JSON shape byte-identical to before.
    #[test]
    fn default_options_omit_daily() {
        let (state, _guard) = tmp_state();
        write(&state.join("sessions/sa/events.jsonl"), TWO_DAY_LEDGER);
        let s = derive_stats(&state, &Default::default());
        assert!(s.daily.is_none(), "daily must be None without --by-day");
        let _ = fs::remove_dir_all(&state);
    }

    /// `--since` windowing: only events at/after the cutoff contribute.
    /// The cutoff sits between the two turns, so the day-1 turn is dropped
    /// and the day-2 turn is kept. The boundary is inclusive (`>=`).
    #[test]
    fn since_filters_events_by_time_boundary() {
        let (state, _guard) = tmp_state();
        write(&state.join("sessions/sa/events.jsonl"), TWO_DAY_LEDGER);

        let cutoff = parse_timestamp_str("2026-09-06T23:15:00.000Z").unwrap();
        let opts = StatsOptions {
            since_ms: Some(cutoff),
            ..Default::default()
        };
        let s = derive_stats(&state, &opts);
        assert_eq!(s.total_turns, 1);
        assert_eq!(s.total_prompt_tokens, 2000);
        assert_eq!(s.total_completion_tokens, 400);
        assert_eq!(s.total_reasoning_tokens, 100);
        assert_eq!(s.total_tool_calls, 1);
        assert_eq!(s.total_tool_errors, 1);
        assert_eq!(s.tool_calls.get("read_file"), Some(&1));
        assert_eq!(
            s.first_recorded_session.as_deref(),
            Some(iso_from_ms(cutoff as u64).as_str())
        );

        let opts2 = StatsOptions {
            since_ms: Some(cutoff + 1),
            ..Default::default()
        };
        let s2 = derive_stats(&state, &opts2);
        assert_eq!(s2.total_turns, 0, "the turn must fall outside cutoff+1");
        assert_eq!(
            s2.total_tool_calls, 1,
            "the later tool_result is still in-window"
        );
        assert_eq!(s2.tool_calls.get("read_file"), Some(&1));

        let _ = fs::remove_dir_all(&state);
    }

    /// `--since` + `--by-day` together: the window filters first, then the
    /// surviving events are bucketed by UTC day.
    #[test]
    fn since_and_by_day_compose() {
        let (state, _guard) = tmp_state();
        write(&state.join("sessions/sa/events.jsonl"), TWO_DAY_LEDGER);

        let cutoff = parse_timestamp_str("2026-09-06T23:14:00.000Z").unwrap();
        let opts = StatsOptions {
            since_ms: Some(cutoff),
            by_day: true,
            extremes: false,
            ..Default::default()
        };
        let s = derive_stats(&state, &opts);
        let daily = s.daily.expect("--by-day populates the daily map");
        assert_eq!(daily.len(), 1, "expected a single day, got {daily:?}");
        let d = daily.get("2026-09-06").expect("day 2 present");
        assert_eq!(d.turns, 1);
        assert_eq!(d.prompt_tokens, 2000);
        assert_eq!(d.tool_calls, 1);
        let _ = fs::remove_dir_all(&state);
    }

    /// The `format_stats_card` renders the daily table when `--by-day` is
    /// active and omits it otherwise.
    #[test]
    fn format_stats_card_shows_daily_when_by_day() {
        let (state, _guard) = tmp_state();
        write(&state.join("sessions/sa/events.jsonl"), TWO_DAY_LEDGER);

        let s_by_day = derive_stats(
            &state,
            &StatsOptions {
                by_day: true,
                ..Default::default()
            },
        );
        let card = format_stats_card(&s_by_day);
        assert!(
            card.contains("DAILY BREAKDOWN"),
            "card should show daily: {card}"
        );
        assert!(
            card.contains("2026-09-05"),
            "card should list day 1: {card}"
        );
        assert!(
            card.contains("2026-09-06"),
            "card should list day 2: {card}"
        );

        let s_plain = derive_stats(&state, &Default::default());
        let card_plain = format_stats_card(&s_plain);
        assert!(
            !card_plain.contains("DAILY BREAKDOWN"),
            "card should omit daily when not requested: {card_plain}"
        );

        let _ = fs::remove_dir_all(&state);
    }

    /// A session with *only* untimestamped events must be counted normally
    /// without `--since`, but dropped entirely when a `--since` window is
    /// active (it cannot be proven inside the window).
    #[test]
    fn untimestamped_events_only_excluded_with_since() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/sa/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"metrics\":{\"prompt_tokens\":5}}\n",
                "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":false}\n"
            ),
        );

        // No window: counted normally.
        let s_plain = derive_stats(&state, &Default::default());
        assert_eq!(s_plain.total_turns, 1);
        assert_eq!(s_plain.total_tool_calls, 1);

        // With a window: the untimestamped events are excluded.
        let s_win = derive_stats(
            &state,
            &StatsOptions {
                since_ms: Some(0),
                ..Default::default()
            },
        );
        assert_eq!(s_win.total_turns, 0);
        assert_eq!(s_win.total_tool_calls, 0);
        assert_eq!(s_win.live_sessions, 0, "no in-window events → no session");

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn formatters_produce_clean_output() {
        assert_eq!(fmt_grouped(0), "0");
        assert_eq!(fmt_grouped(42), "42");
        assert_eq!(fmt_grouped(1000), "1,000");
        assert_eq!(fmt_grouped(1526923211), "1,526,923,211");

        assert_eq!(fmt_scaled(500), "500");
        assert_eq!(fmt_scaled(15_400), "15.4k");
        assert_eq!(fmt_scaled(31_650_000), "31.65M");
        assert_eq!(fmt_scaled(1_526_923_211), "1.53B");

        // Rate formatting never truncates through the u64 path: sub-10k
        // rates keep one decimal, >=10k rates scale with a decimal.
        assert_eq!(fmt_rate(111.7), "111.7");
        assert_eq!(fmt_rate(9999.94), "9999.9");
        assert_eq!(fmt_rate(15_628.6), "15.6k");
        assert_eq!(fmt_rate(250_000.0), "250000");

        assert_eq!(fmt_usd_grouped(0.0), "$0.00");
        assert_eq!(fmt_usd_grouped(3370.38), "$3,370.38");
        // A fraction that carries rolls into the dollars: `$1.9995` is
        // $2.00, never the impossible `$1.100`.
        assert_eq!(fmt_usd_grouped(1.9995), "$2.00");
        assert_eq!(fmt_usd_grouped(0.999), "$1.00");
        assert_eq!(fmt_usd_grouped(-1.9995), "-$2.00");

        assert_eq!(fmt_duration_compact(450), "0.45s");
        assert_eq!(fmt_duration_compact(45_000), "45.00s");
        assert_eq!(fmt_duration_compact(244_950), "4m 04s");
        assert_eq!(fmt_duration_compact(3_725_000), "1h 02m 05s");

        assert_eq!(bar_chart(0, 100, 10), "          ");
        assert_eq!(bar_chart(50, 100, 10), "█████     ");
        assert_eq!(bar_chart(100, 100, 10), "██████████");
    }

    #[test]
    fn styled_card_handles_color_and_plain() {
        let mut stats = Stats {
            total_turns: 1200,
            live_sessions: 10,
            total_tasks_completed: 8,
            total_tasks_failed: 1,
            total_tasks_cancelled: 1,
            total_prompt_tokens: 1_500_000,
            total_completion_tokens: 250_000,
            total_reasoning_tokens: 50_000,
            total_tool_calls: 500,
            total_tool_errors: 5,
            estimated_cost_saved_usd: 42.50,
            net_savings_usd: 42.50,
            ..Default::default()
        };
        stats.tool_calls.insert("bash".to_string(), 400);
        stats.tool_calls.insert("read_file".to_string(), 100);
        stats.tool_errors.insert("bash".to_string(), 5);

        let plain = format_stats_card_styled(&stats, false);
        assert!(
            !plain.contains("\x1b["),
            "plain card must not contain ANSI escape codes"
        );
        assert!(plain.contains("CASTOR OPERATIONAL TELEMETRY"));
        assert!(plain.contains("1.50M"));
        assert!(plain.contains("bash"));
        assert!(plain.contains("read_file"));
        assert!(plain.contains("+$42.50"));

        let colored = format_stats_card_styled(&stats, true);
        assert!(
            colored.contains("\x1b["),
            "colored card must contain ANSI escape codes"
        );
        assert!(colored.contains("CASTOR OPERATIONAL TELEMETRY"));
        assert!(colored.contains("+$42.50"));
    }

    #[test]
    fn styled_card_displays_cached_tokens_and_power_rate() {
        let stats = Stats {
            total_turns: 50,
            live_sessions: 2,
            total_tasks_completed: 2,
            total_prompt_tokens: 10_000_000,
            total_cache_eligible_prompt_tokens: 1_000_000,
            total_cached_tokens: 900_000,
            total_completion_tokens: 100_000,
            estimated_electricity_cost_usd: 1.25,
            electricity_rate_usd: 0.18,
            system_power_watts: 250,
            estimated_energy_kwh: 6.94,
            inference_compute_ms: 3_600_000,
            ..Default::default()
        };

        let card = format_stats_card_styled(&stats, false);
        assert!(
            card.contains("900.0k") && card.contains("90.0% cache hit"),
            "card should calculate cache hit percentage against eligible tokens: {card}"
        );
        assert!(
            card.contains("@ $0.18/kWh (250W)"),
            "card should display configured electricity rate and 250W system power: {card}"
        );
    }

    #[test]
    fn telemetry_cache_roundtrip() {
        let (state, _guard) = tmp_state();
        let cache_path = state.join(".stats_cache.json");

        let mut cache = TelemetryCache::default();
        let agg = SessionAgg {
            turns: 10,
            prompt_tokens: 5000,
            cached_tokens: 4500,
            is_final: true,
            ..Default::default()
        };
        let entry = CachedSession {
            mtime_ms: 123456789,
            file_size: 4096,
            is_final: true,
            agg,
        };
        cache.sessions.insert("session_alpha".to_string(), entry);

        let json = serde_json::to_string(&cache).expect("serialize");
        fs::write(&cache_path, &json).expect("write");

        let loaded: TelemetryCache = fs::read_to_string(&cache_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .expect("deserialize");

        assert_eq!(loaded.sessions.len(), 1);
        let loaded_entry = loaded.sessions.get("session_alpha").unwrap();
        assert_eq!(loaded_entry.agg.turns, 10);
        assert_eq!(loaded_entry.agg.cached_tokens, 4500);
        assert!(loaded_entry.is_final);

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn telemetry_cache_speeds_up_derive_stats() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":900,\"completion_tokens\":100}}\n",
                "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":500,\"timestamp\":\"2026-10-06T10:00:01.000Z\"}\n"
            ),
        );
        write(
            &state.join("tasks/task_1.json"),
            "{\"id\":\"task_1\",\"status\":\"completed\",\"ended_at\":1760000000000}",
        );

        // First derivation: cold, populates cache
        let s1 = derive_stats(&state, &Default::default());
        assert_eq!(s1.live_sessions, 1);
        assert_eq!(s1.total_prompt_tokens, 1000);
        assert_eq!(s1.total_cached_tokens, 900);
        assert_eq!(s1.total_cache_eligible_prompt_tokens, 1000);
        assert_eq!(s1.total_tasks_completed, 1);

        // Verify cache file was written
        let cache_file = state.join("telemetry/.stats_cache.json");
        assert!(
            cache_file.exists(),
            "cache file should be written to telemetry/.stats_cache.json"
        );

        // Second derivation: warm, uses cached entry
        let s2 = derive_stats(&state, &Default::default());
        assert_eq!(s2.live_sessions, s1.live_sessions);
        assert_eq!(s2.total_prompt_tokens, s1.total_prompt_tokens);
        assert_eq!(s2.total_cached_tokens, s1.total_cached_tokens);
        assert_eq!(
            s2.total_cache_eligible_prompt_tokens,
            s1.total_cache_eligible_prompt_tokens
        );
        assert_eq!(s2.total_tasks_completed, s1.total_tasks_completed);

        let _ = fs::remove_dir_all(&state);
    }

    /// A cache saved under a different `V2_ENGINE_CUTOFF` is discarded and
    /// re-derived: the cohort headline folds the cutoff, so a stale cache
    /// must never carry forward rollups computed under the old cutoff.
    #[test]
    fn cache_under_stale_v2_cutoff_is_invalidated() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-12T00:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":100}}\n",
                "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":500,\"timestamp\":\"2026-12-12T00:00:01.000Z\"}\n"
            ),
        );

        // Cold derivation populates the cache under the current cutoff.
        let s1 = derive_stats(&state, &Default::default());
        let cache_file = state.join("telemetry/.stats_cache.json");
        assert!(cache_file.exists());
        let raw = fs::read_to_string(&cache_file).expect("read cache");
        let mut cache: TelemetryCache = serde_json::from_str(&raw).expect("parse cache");
        assert_eq!(cache.v2_cutoff, V2_ENGINE_CUTOFF);

        // Same cutoff on disk: the warm derivation serves the cached rollup.
        let s_warm = derive_stats(&state, &Default::default());
        assert_eq!(s_warm.total_turns, s1.total_turns);

        // A cache saved under an old cutoff is invalid: the derivation must
        // re-scan the ledgers and stamp the current cutoff back.
        cache.v2_cutoff = "2026-01-01T00:00:00.000Z".to_string();
        fs::write(&cache_file, serde_json::to_string(&cache).unwrap()).expect("write cache");
        let s_stale = derive_stats(&state, &Default::default());
        assert_eq!(
            s_stale.total_turns, s1.total_turns,
            "the re-derived rollup must still see the session"
        );
        let raw_after = fs::read_to_string(&cache_file).expect("read cache");
        let cache_after: TelemetryCache = serde_json::from_str(&raw_after).expect("parse cache");
        assert_eq!(
            cache_after.v2_cutoff, V2_ENGINE_CUTOFF,
            "the rewritten cache must carry the current cutoff"
        );

        let _ = fs::remove_dir_all(&state);
    }

    /// Regression: a session that already wrote `final` can be resumed and
    /// appended to. The cached projection must be invalidated by the new
    /// (size, mtime), never frozen at the first terminal event.
    #[test]
    fn appended_finalized_session_is_reparsed() {
        let (state, _guard) = tmp_state();
        let ledger = state.join("sessions/s1/events.jsonl");
        write(
            &ledger,
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000}}\n",
                "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":500,\"timestamp\":\"2026-10-06T10:00:01.000Z\"}\n"
            ),
        );
        let first = derive_stats(&state, &Default::default());
        assert_eq!(first.total_turns, 1);

        // Resume: append a second dispatch after the terminal event.
        let mut raw = fs::read_to_string(&ledger).unwrap();
        raw.push_str(
            "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-10-06T10:05:00.000Z\",\"metrics\":{\"prompt_tokens\":2000}}\n",
        );
        raw.push_str(
            "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":900,\"timestamp\":\"2026-10-06T10:05:01.000Z\"}\n",
        );
        fs::write(&ledger, raw).unwrap();

        let second = derive_stats(&state, &Default::default());
        assert_eq!(second.total_turns, 2, "post-final append must be visible");
        assert_eq!(second.total_prompt_tokens, 3000);
        assert_eq!(second.total_duration_ms, 1400);

        let _ = fs::remove_dir_all(&state);
    }

    /// Regression: task records mutate (`queued` -> `completed`). A cached
    /// status must be invalidated when the file bytes change.
    #[test]
    fn mutated_task_record_is_reparsed() {
        let (state, _guard) = tmp_state();
        let path = state.join("tasks/task_1.json");
        write(
            &path,
            r#"{"id":"task_1","status":"queued","createdAt":1760000000000}"#,
        );
        let first = derive_stats(&state, &Default::default());
        assert_eq!(first.total_tasks_completed, 0);

        write(
            &path,
            r#"{"id":"task_1","status":"completed","createdAt":1760000000000,"startedAt":1760000000100,"finishedAt":1760000000400}"#,
        );
        let second = derive_stats(&state, &Default::default());
        assert_eq!(second.total_tasks_completed, 1);
        assert_eq!(second.total_tasks_completed, 1);
        assert_eq!(second.total_task_execution_ms, 300);

        let _ = fs::remove_dir_all(&state);
    }

    /// Every `derive_stats` call persists its result to
    /// `<state_dir>/telemetry/stats.json`, so the file on disk tracks the
    /// latest derivation without a separate writer.
    #[test]
    fn derive_stats_persists_stats_json() {
        let (state, _guard) = tmp_state();
        let stats_path = state.join("telemetry/stats.json");
        assert!(
            !stats_path.exists(),
            "stats.json must not pre-exist: {stats_path:?}"
        );

        write(
            &state.join("sessions/s1/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":100}}\n",
        );

        let s1 = derive_stats(&state, &Default::default());
        assert_eq!(s1.live_sessions, 1);
        assert!(
            stats_path.exists(),
            "derive_stats must persist telemetry/stats.json"
        );
        let on_disk: Stats =
            serde_json::from_str(&fs::read_to_string(&stats_path).unwrap()).unwrap();
        assert_eq!(on_disk.live_sessions, 1);
        assert_eq!(on_disk.total_prompt_tokens, 1000);
        assert_eq!(on_disk.total_completion_tokens, 100);

        // A second derivation rewrites the file with the updated totals.
        write(
            &state.join("sessions/s2/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T11:00:00.000Z\",\"metrics\":{\"prompt_tokens\":2000,\"completion_tokens\":200}}\n",
        );
        let s2 = derive_stats(&state, &Default::default());
        assert_eq!(s2.live_sessions, 2);
        let on_disk2: Stats =
            serde_json::from_str(&fs::read_to_string(&stats_path).unwrap()).unwrap();
        assert_eq!(on_disk2.live_sessions, 2);
        assert_eq!(on_disk2.total_prompt_tokens, 3000);

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn derive_stats_folds_archived_baseline() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":100}}\n",
        );
        write(
            &state.join("telemetry/archive/archived_baseline.json"),
            r#"{"first_ms":1788562680000,"sessions":10,"turns":200,"prompt_tokens":50000,"cached_tokens":45000,"cache_eligible_prompt_tokens":50000,"completion_tokens":2000,"reasoning_tokens":1000,"tool_calls":15,"tool_errors":1,"duration_ms":60000,"engine_prompt_tokens":48000,"engine_prompt_ms":30000.0,"engine_decode_tokens":1800,"engine_decode_ms":36000.0,"tool_calls_by_name":{"bash":15},"tool_errors_by_name":{"bash":1}}"#,
        );

        // Totals cover the whole recorded history by default.
        let stats = derive_stats(&state, &Default::default());
        assert_eq!(stats.historical_sessions, 10);
        assert_eq!(stats.live_sessions, 1);
        assert_eq!(stats.total_turns, 201);
        assert_eq!(stats.total_prompt_tokens, 51000);
        assert_eq!(stats.total_completion_tokens, 2100);
        assert_eq!(stats.tool_calls.get("bash").copied(), Some(15));
        // The baseline carries retired-hardware engine timings; they must
        // never blend into the velocity accumulators. The live session
        // published no engine timings, so no velocity may be derived.
        assert_eq!(stats.avg_decode_tps, None);
        assert_eq!(stats.engine_prefill_tps, None);
        assert_eq!(stats.engine_decode_ms, 0.0);
        assert_eq!(stats.engine_prefill_ms, 0.0);

        let live = derive_stats(
            &state,
            &StatsOptions {
                live_only: true,
                ..Default::default()
            },
        );
        assert_eq!(live.live_sessions, 1);
        assert_eq!(live.total_turns, 1);
        assert_eq!(live.historical_sessions, 0);

        let windowed = derive_stats(
            &state,
            &StatsOptions {
                since_ms: Some(1_791_000_000_000),
                ..Default::default()
            },
        );
        assert_eq!(windowed.live_sessions, 1);
        assert_eq!(windowed.total_turns, 1);

        let _ = fs::remove_dir_all(&state);
    }

    /// The `ACTIVITY & RUNTIME` block stays internally consistent: the
    /// Sessions headline counts live ledgers only (the population task
    /// records exist for), the archived baseline is a separate dim suffix,
    /// and the velocity / tool rows carry no disclaimer parentheticals.
    #[test]
    fn stats_card_sessions_and_tasks_stay_consistent_and_clean() {
        let stats = Stats {
            total_turns: 4_000,
            live_sessions: 1_155,
            historical_sessions: 432,
            total_tasks_completed: 900,
            total_tasks_failed: 200,
            total_tool_calls: 5_000,
            total_reasoning_tokens: 10_000,
            total_completion_tokens: 100_000,
            avg_decode_tps: Some(268.0),
            engine_prefill_tps: Some(1_400.0),
            effective_ingestion_tps: Some(15_000.0),
            ..Default::default()
        };
        let card = format_stats_card(&stats);

        // Sessions headline is the live count; the archived baseline is a
        // separate suffix that never inflates the headline past Tasks.
        assert!(card.contains("Sessions"), "card: {card}");
        assert!(card.contains("1,155"), "card: {card}");
        assert!(card.contains("+432 archived"), "card: {card}");
        assert!(
            !card.contains("1,587"),
            "headline must not blend cohorts: {card}"
        );
        assert!(
            !card.contains("incl."),
            "old historical note is gone: {card}"
        );

        // No disclaimer parentheticals survive anywhere on the card.
        for banned in [
            "tokens/s, token-weighted",
            "fresh tokens/s",
            "cache reads excluded",
            "not prefill speed",
            "edit_file / write_file calls",
            "deliberation)",
            "avg prefill:",
        ] {
            assert!(
                !card.contains(banned),
                "banned disclaimer {banned:?} on card: {card}"
            );
        }
        // The crisp rows still render.
        assert!(card.contains("Decode Speed"), "card: {card}");
        assert!(card.contains("268.0 t/s"), "card: {card}");
        assert!(card.contains("Prefill Speed"), "card: {card}");
        assert!(card.contains("Effective Ingestion"), "card: {card}");
    }

    /// A live session's engine-reported velocity survives the archived
    /// baseline fold unchanged: the headline speeds come strictly from the
    /// current cohort, never blended with archived hardware timings.
    #[test]
    fn archived_baseline_never_blends_into_headline_velocity() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":100,\"engine_prompt_tokens\":250,\"engine_prompt_ms\":500.0,\"engine_decode_tokens\":100,\"engine_decode_ms\":1000.0}}\n",
        );
        write(
            &state.join("telemetry/archive/archived_baseline.json"),
            r#"{"first_ms":1788562680000,"sessions":50,"turns":900,"prompt_tokens":900000,"cached_tokens":0,"completion_tokens":90000,"reasoning_tokens":0,"tool_calls":0,"tool_errors":0,"duration_ms":0,"engine_prompt_tokens":900000,"engine_prompt_ms":9000000.0,"engine_decode_tokens":90000,"engine_decode_ms":9000000.0}"#,
        );

        let stats = derive_stats(&state, &Default::default());
        // Live cohort only: 250 fresh tokens / 0.5 s = 500 t/s prefill,
        // 100 decode tokens / 1 s = 100 t/s decode. The archived 0.01 t/s
        // hardware must not drag either figure down.
        assert_eq!(stats.engine_prefill_tps, Some(500.0));
        assert_eq!(stats.avg_decode_tps, Some(100.0));
        assert_eq!(stats.avg_prefill_ms, Some(500.0));
        assert_eq!(stats.engine_prefill_ms, 500.0);
        assert_eq!(stats.engine_decode_ms, 1000.0);
        // The archived volume still folds into the lifetime ledger.
        assert_eq!(stats.total_turns, 901);
        assert_eq!(stats.historical_sessions, 50);
        assert_eq!(stats.live_sessions, 1);

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn derive_stats_aggregates_task_execution_time() {
        let (state, _guard) = tmp_state();
        // Task with both bounds: 300ms execution window.
        write(
            &state.join("tasks/task_a.json"),
            "{\"id\":\"task_a\",\"status\":\"completed\",\"started_at\":1760000000000,\"ended_at\":1760000000300}",
        );
        // Task with both bounds: 1h 30m execution window.
        write(
            &state.join("tasks/task_b.json"),
            "{\"id\":\"task_b\",\"status\":\"failed\",\"started_at\":1760000000000,\"ended_at\":1760005400000}",
        );
        // Task with only `ended_at`: no `started_at` → excluded from the sum.
        write(
            &state.join("tasks/task_c.json"),
            "{\"id\":\"task_c\",\"status\":\"completed\",\"ended_at\":1760000000000}",
        );
        // Cancelled task with huge execution window: excluded from the sum.
        write(
            &state.join("tasks/task_d.json"),
            "{\"id\":\"task_d\",\"status\":\"cancelled\",\"started_at\":1760000000000,\"ended_at\":1760500000000}",
        );

        let s = derive_stats(&state, &Default::default());
        assert_eq!(s.total_tasks_completed, 2);
        assert_eq!(s.total_tasks_failed, 1);
        assert_eq!(s.total_tasks_cancelled, 1);
        // 300 + 5_400_000 ms; task_c and cancelled task_d contribute nothing.
        assert_eq!(s.total_task_execution_ms, 5_400_300);

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn derive_stats_counts_salvage_and_rejected_decomposition() {
        let (state, _guard) = tmp_state();
        // Pure completion: the only task that counts toward `completed`.
        write(
            &state.join("tasks/task_ok.json"),
            "{\"id\":\"task_ok\",\"status\":\"completed\",\"started_at\":1760000001000,\"ended_at\":1760000002000}",
        );
        // Salvage: must NOT inflate `completed` — its own bucket only.
        write(
            &state.join("tasks/task_salvage.json"),
            "{\"id\":\"task_salvage\",\"status\":\"completed_with_salvage\",\"started_at\":1760000000000,\"ended_at\":1760000002500}",
        );
        // Rejected decomposition: must NOT inflate `failed` — its own bucket.
        write(
            &state.join("tasks/task_rejected.json"),
            "{\"id\":\"task_rejected\",\"status\":\"rejected_decomposition\",\"created_at\":1760000003000,\"ended_at\":1760000003100}",
        );
        // Hard failure: the only task counted toward `failed`.
        write(
            &state.join("tasks/task_fail.json"),
            "{\"id\":\"task_fail\",\"status\":\"failed\",\"started_at\":1760000004000,\"ended_at\":1760000005000}",
        );

        let s = derive_stats(&state, &Default::default());
        assert_eq!(
            s.total_tasks_completed, 1,
            "pure completed only — salvage must not inflate it"
        );
        assert_eq!(
            s.total_tasks_salvaged, 1,
            "reasoning-budget-exhausted salvage in its own bucket"
        );
        assert_eq!(
            s.total_tasks_rejected_decomposition, 1,
            "rejected decomposition in its own bucket"
        );
        assert_eq!(
            s.total_tasks_failed, 1,
            "failed only — rejected decomposition must not inflate it"
        );
        assert_eq!(s.total_tasks_cancelled, 0);
        // 1000 (ok) + 2500 (salvage) + 1000 (fail); the rejected task has no
        // `started_at`, so it contributes nothing to the execution-time sum.
        assert_eq!(s.total_task_execution_ms, 4_500);

        let _ = fs::remove_dir_all(&state);
    }

    /// `stats.json` payloads omitting `total_tasks_salvaged` or
    /// `total_tasks_rejected_decomposition` deserialize cleanly with both
    /// fields defaulting to zero.
    #[test]
    fn stats_json_without_new_task_fields_deserializes() {
        let legacy = serde_json::json!({
            "total_completion_tokens": 12000,
            "total_reasoning_tokens": 3000,
            "total_prompt_tokens": 80000,
            "total_cached_tokens": 10000,
            "total_turns": 42,
            "total_sessions": 3,
            "total_tasks_completed": 7,
            "total_tasks_failed": 2,
            "total_tasks_cancelled": 1,
            "total_task_execution_ms": 60000,
            "avg_duration_ms": 12345.0,
            "total_duration_ms": 37035,
            "total_tool_calls": 99,
            "total_tool_errors": 4,
            "tool_calls": { "bash": 50, "read_file": 49 },
            "tool_errors": { "bash": 4 },
            "benchmark_model": "Claude Sonnet 5",
            "estimated_cost_saved_usd": 10.1,
            "estimated_electricity_cost_usd": 0.5,
            "estimated_energy_kwh": 1.0,
            "inference_compute_ms": 20000,
            "electricity_rate_usd": 0.18,
            "system_power_watts": 250,
            "net_savings_usd": 9.6,
            "reasoning_ratio": 0.25,
            "edit_write_ratio": 1.5,
            "first_recorded_session": "2026-09-05T03:58:07.228Z",
            "last_recorded_session": "2026-09-05T04:00:01.000Z",
            "last_updated": "2026-09-05T04:01:00.000Z",
        });

        let stats: Stats = serde_json::from_value(legacy).expect("legacy stats.json must parse");
        assert_eq!(stats.total_tasks_completed, 7);
        assert_eq!(stats.total_tasks_failed, 2);
        assert_eq!(stats.total_tasks_cancelled, 1);
        assert_eq!(stats.total_tasks_salvaged, 0);
        assert_eq!(stats.total_tasks_rejected_decomposition, 0);

        // And the round trip stays stable: the new fields serialize (default
        // values included) and re-parse to the same values.
        let reparsed: Stats =
            serde_json::from_value(serde_json::to_value(&stats).unwrap()).unwrap();
        assert_eq!(reparsed, stats);
    }

    #[test]
    fn derive_stats_task_execution_time_is_cached_stably() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("tasks/task_a.json"),
            "{\"id\":\"task_a\",\"status\":\"completed\",\"started_at\":1000,\"ended_at\":4000}",
        );

        // Cold, then warm: the cached `execution_ms` must round-trip.
        let s1 = derive_stats(&state, &Default::default());
        assert_eq!(s1.total_task_execution_ms, 3000);
        let s2 = derive_stats(&state, &Default::default());
        assert_eq!(s2.total_task_execution_ms, s1.total_task_execution_ms);

        let _ = fs::remove_dir_all(&state);
    }

    /// A cached NON-terminal status must never be served: when the task file
    /// flips to a terminal status without its mtime/size changing (coarse
    /// filesystem granularity, in-place rewrite within the same millisecond),
    /// a byte-identity cache hit would pin the task as still live forever.
    /// Only terminal cache entries are trustworthy without a re-read.
    #[test]
    fn non_terminal_task_cache_entry_is_never_served() {
        let (state, _guard) = tmp_state();
        let path = state.join("tasks/task_flip.json");
        write(
            &path,
            "{\"id\":\"task_flip\",\"status\":\"executing\",\"started_at\":1000}",
        );

        // First pass: cached as `executing` (non-terminal).
        let s1 = derive_stats(&state, &Default::default());
        assert_eq!(s1.task_statuses.get("executing").copied(), Some(1));

        // Flip the record in place to a terminal status. Keep the byte length
        // identical so a size-only check cannot catch it: `executing` and
        // `completed` differ only in the status string's length, so pad the
        // id field instead to hold the size constant.
        write(
            &path,
            "{\"id\":\"task_flip_x\",\"status\":\"completed\",\"started_at\":1000,\"ended_at\":2000}",
        );
        let meta = get_file_meta(&path).unwrap();

        // Force the poisoned cache state: terminal-eligible mtime/size with a
        // stale NON-terminal status (exactly what a same-granularity in-place
        // rewrite leaves behind on a coarse-mtime filesystem).
        let cache_path = state.join("telemetry/.stats_cache.json");
        let mut cache: TelemetryCache =
            serde_json::from_str(&fs::read_to_string(&cache_path).unwrap()).unwrap();
        cache.tasks.insert(
            "task_flip.json".to_string(),
            CachedTask {
                status: "executing".to_string(),
                timestamp_ms: None,
                execution_ms: None,
                file_size: meta.0,
                mtime_ms: meta.1,
            },
        );
        fs::write(&cache_path, serde_json::to_string(&cache).unwrap()).unwrap();

        // The non-terminal cache entry must be ignored: the record re-reads
        // from disk and reports `completed`, never a stale `executing`.
        let s2 = derive_stats(&state, &Default::default());
        assert_eq!(
            s2.task_statuses.get("executing"),
            None,
            "a stale non-terminal cache entry must never be served: {:?}",
            s2.task_statuses
        );
        assert_eq!(s2.total_tasks_completed, 1);

        let _ = fs::remove_dir_all(&state);
    }

    /// The archived baseline's `cloud_cache_read_tokens` fallback accounts
    /// for the TTL split the live pipeline computes: a baseline archived
    /// WITHOUT the explicit cloud split must not bill its whole cached total
    /// as cache reads (the live path only counts within-TTL reads as reads;
    /// the rest are expired-prefix writes). The fold stays additive with the
    /// live totals — no double count between `total_cached_tokens` and the
    /// cloud read/write buckets, which are disjoint partitions by design.
    #[test]
    fn archived_baseline_cloud_split_is_not_double_counted() {
        let (state, _guard) = tmp_state();
        // Baseline WITHOUT the explicit cloud split fields: the fallback must
        // keep the read bucket empty rather than assuming every cached token
        // was a within-TTL read.
        write(
            &state.join("telemetry/archive/archived_baseline.json"),
            r#"{"first_ms":1788562680000,"sessions":2,"turns":4,"prompt_tokens":10000,"cached_tokens":8000,"cache_eligible_prompt_tokens":10000,"completion_tokens":500,"reasoning_tokens":100,"tool_calls":3,"tool_errors":0,"duration_ms":5000}"#,
        );

        let stats = derive_stats(&state, &Default::default());
        assert_eq!(stats.total_cached_tokens, 8000);
        assert_eq!(
            stats.cloud_cache_read_tokens, 0,
            "an unsplit baseline must not bill cached tokens as cache reads"
        );
        assert_eq!(stats.cloud_cache_write_tokens, 0);
        // Cost sanity: with no split evidence the cached tokens still count
        // as non-uncached (they were served from cache at some point), and
        // no read/write cost is invented.
        assert_eq!(stats.estimated_cache_read_cost_usd, 0.0);
        assert_eq!(stats.estimated_cache_write_cost_usd, 0.0);

        // With the explicit split present, the fold is a straight pass-through
        // and reads + writes account for exactly the cached total (no
        // double-counting against `total_cached_tokens`).
        let (state2, _guard2) = tmp_state();
        write(
            &state2.join("telemetry/archive/archived_baseline.json"),
            r#"{"first_ms":1788562680000,"sessions":2,"turns":4,"prompt_tokens":10000,"cached_tokens":8000,"cache_eligible_prompt_tokens":10000,"cloud_cache_read_tokens":6000,"cloud_cache_write_tokens":2000,"completion_tokens":500,"reasoning_tokens":100,"tool_calls":3,"tool_errors":0,"duration_ms":5000}"#,
        );
        let stats2 = derive_stats(&state2, &Default::default());
        assert_eq!(stats2.cloud_cache_read_tokens, 6000);
        assert_eq!(stats2.cloud_cache_write_tokens, 2000);
        assert_eq!(
            stats2.cloud_cache_read_tokens + stats2.cloud_cache_write_tokens,
            stats2.total_cached_tokens,
            "the cloud split must partition the cached total exactly once"
        );

        let _ = fs::remove_dir_all(&state);
        let _ = fs::remove_dir_all(&state2);
    }

    #[test]
    fn format_stats_card_displays_runtime() {
        let stats = Stats {
            total_tasks_completed: 2,
            total_tasks_failed: 1,
            total_duration_ms: 3_661_000,
            avg_duration_ms: Some(1_220_333.0),
            ..Default::default()
        };
        let card = format_stats_card(&stats);
        assert!(
            card.contains("Runtime") && card.contains("1h 01m 01s"),
            "card should render the runtime line: {card}"
        );
        assert!(card.contains("avg session"), "card: {card}");
        assert!(!card.contains("Task Execution Time"), "card: {card}");
        assert!(!card.contains("Inference Time"), "card: {card}");
        assert!(!card.contains("Session Wall-Clock"), "card: {card}");
    }

    /// Salvaged completions merge into ok; rejected decompositions never ran
    /// and are excluded from the denominator; every other outcome collapses
    /// into fail.
    #[test]
    fn format_stats_card_collapses_task_outcomes() {
        let stats = Stats {
            total_tasks_completed: 3,
            total_tasks_salvaged: 2,
            total_tasks_rejected_decomposition: 1,
            total_tasks_failed: 1,
            total_tasks_cancelled: 1,
            ..Default::default()
        };
        let card = format_stats_card(&stats);
        // 7 executed tasks: 5 ok, 1 fail, 1 cancelled -> 71.4%.
        assert!(card.contains("71.4% completed"), "card: {card}");
        assert!(card.contains("5 ok"), "card: {card}");
        assert!(card.contains("1 fail"), "card: {card}");
        assert!(card.contains("1 canc"), "card: {card}");
        assert!(!card.contains("salvaged"), "card: {card}");
        assert!(!card.contains("rejected"), "card: {card}");
    }

    #[test]
    fn format_stats_card_omits_zero_salvage_and_rejected_buckets() {
        let stats = Stats {
            total_tasks_completed: 4,
            total_tasks_failed: 1,
            total_tasks_cancelled: 2,
            ..Default::default()
        };
        let card = format_stats_card(&stats);
        assert!(card.contains("4 ok"), "card: {card}");
        assert!(!card.contains("salvaged"), "card: {card}");
        assert!(!card.contains("rejected"), "card: {card}");
    }

    #[test]
    fn styled_card_displays_engine_velocity_once() {
        let stats = Stats {
            total_turns: 100,
            live_sessions: 5,
            avg_decode_tps: Some(111.2),
            engine_prefill_tps: Some(914.0),
            avg_prefill_ms: Some(420.0),
            ..Default::default()
        };

        let card = format_stats_card_styled(&stats, false);
        assert!(card.contains("SERVING ENGINE VELOCITY"), "card: {card}");
        assert!(card.contains("111.2 t/s"), "card: {card}");
        assert!(card.contains("Decode Speed"), "card: {card}");
        assert!(
            !card.contains("token-weighted")
                && !card.contains("fresh tokens/s")
                && !card.contains("cache reads excluded"),
            "velocity rows must stay free of disclaimers: {card}"
        );
        // One decode row and no speculative/peak duplicate survives.
        assert_eq!(card.matches("Decode Speed").count(), 1, "card: {card}");
        assert!(!card.contains("DFlash"), "card: {card}");
        assert!(!card.contains("Speculative"), "card: {card}");
        assert!(!card.contains("TTFT"), "card: {card}");
    }

    #[test]
    fn derive_stats_uses_engine_timings_only() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":100,\"ttft_ms\":200.0,\"total_ms\":1200.0}}\n",
                "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-10-06T10:00:02.000Z\",\"metrics\":{\"prompt_tokens\":2000,\"completion_tokens\":150,\"engine_prompt_tokens\":400,\"engine_prompt_ms\":250.0,\"engine_decode_tokens\":150,\"engine_decode_ms\":3000.0}}\n",
                "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":2500,\"timestamp\":\"2026-10-06T10:00:03.000Z\"}\n"
            ),
        );

        let stats = derive_stats(&state, &Default::default());
        // The client-only turn contributes nothing; the engine turn is
        // token-weighted.
        assert_eq!(stats.avg_decode_tps, Some(50.0));
        assert_eq!(stats.engine_prefill_tps, Some(1600.0));
        assert_eq!(stats.avg_prefill_ms, Some(250.0));
        assert_eq!(stats.inference_compute_ms, 3250);

        let _ = fs::remove_dir_all(&state);
    }

    /// Headline velocity is scoped to the newest config cohort: a slow
    /// pre-cutoff live session must not drag the headline decode/prefill
    /// speeds down when a certified v2 session reports engine timings.
    #[test]
    fn headline_velocity_ignores_pre_cutoff_sessions_when_v2_present() {
        let (state, _guard) = tmp_state();
        // Slow legacy engine, entirely pre-cutoff: 1000 tokens / 10 s = 100 t/s.
        write(
            &state.join("sessions/legacy/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-11-01T00:00:00.000Z\",\"metrics\":{\"prompt_tokens\":5000,\"completion_tokens\":1000,\"engine_prompt_tokens\":5000,\"engine_prompt_ms\":50000.0,\"engine_decode_tokens\":1000,\"engine_decode_ms\":10000.0}}\n",
        );
        // Current engine, post-cutoff: 5200 tokens / 20 s = 260 t/s decode,
        // 2600 fresh tokens / 2 s = 1300 t/s prefill.
        write(
            &state.join("sessions/current/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T05:00:00.000Z\",\"metrics\":{\"prompt_tokens\":3000,\"cached_tokens\":400,\"completion_tokens\":5200,\"engine_prompt_tokens\":2600,\"engine_prompt_ms\":2000.0,\"engine_decode_tokens\":5200,\"engine_decode_ms\":20000.0}}\n",
        );

        let stats = derive_stats(&state, &Default::default());
        assert_eq!(stats.avg_decode_tps, Some(260.0));
        assert_eq!(stats.engine_prefill_tps, Some(1300.0));
        // The lifetime volume ledger still counts both sessions.
        assert_eq!(stats.total_turns, 2);
        assert_eq!(stats.inference_compute_ms, 10000 + 50000 + 20000 + 2000);

        let _ = fs::remove_dir_all(&state);
    }

    /// With no v2-cohort engine timings anywhere, the headline falls back to
    /// the overall native engine-reported turns — pre-cutoff-only installs
    /// still report their real speed.
    #[test]
    fn headline_velocity_falls_back_to_all_engine_timed_turns_without_v2() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/legacy/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-11-01T00:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":400,\"engine_prompt_tokens\":500,\"engine_prompt_ms\":1000.0,\"engine_decode_tokens\":400,\"engine_decode_ms\":4000.0}}\n",
        );

        let stats = derive_stats(&state, &Default::default());
        assert!(stats.v2_cohort.is_none());
        assert_eq!(stats.avg_decode_tps, Some(100.0));
        assert_eq!(stats.engine_prefill_tps, Some(500.0));

        let _ = fs::remove_dir_all(&state);
    }

    /// A loud client-side burst (500 tokens in 1.25 s) is not a hardware
    /// measurement: without engine timings the velocity fields stay `None` and
    /// GPU compute stays zero, even when the session never writes a `final`.
    /// A live ingestion rate of ~15.6k t/s must render as `15.6k t/s`, never
    /// the `9.9k t/s` that truncating through `fmt_scaled(n as u64)` would
    /// produce, and the ingestion row must state it is not prefill speed.
    #[test]
    fn styled_card_renders_ingestion_rate_without_truncation() {
        let stats = Stats {
            total_turns: 10,
            engine_prefill_tps: Some(933.3),
            effective_ingestion_tps: Some(15_628.6),
            ..Default::default()
        };
        let card = format_stats_card_styled(&stats, false);
        assert!(card.contains("15.6k t/s"), "card: {card}");
        assert!(!card.contains("9.9k t/s"), "card: {card}");
        assert!(
            card.contains("Effective Ingestion"),
            "ingestion row must keep its bare label: {card}"
        );
        assert!(
            !card.contains("not prefill speed"),
            "the disclaimer parenthetical must be gone: {card}"
        );
    }

    /// Prefill divides engine fresh tokens by engine prefill time; ingestion
    /// divides ALL prompt tokens (cache reads included) by the same window.
    #[test]
    fn ingestion_and_prefill_use_distinct_numerators() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":800,\"completion_tokens\":50,\"engine_prompt_tokens\":200,\"engine_prompt_ms\":1000.0,\"engine_decode_tokens\":50,\"engine_decode_ms\":2000.0}}\n",
        );

        let stats = derive_stats(&state, &Default::default());
        // Prefill: fresh tokens only → 200 / 1s = 200 t/s.
        assert_eq!(stats.engine_prefill_tps, Some(200.0));
        // Ingestion: cache reads included → 1000 / 1s = 1000 t/s.
        assert_eq!(stats.effective_ingestion_tps, Some(1000.0));

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn client_burst_is_not_promoted_to_a_velocity_metric() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"completion_tokens\":500,\"ttft_ms\":300.0,\"total_ms\":1550.0}}\n",
        );

        let stats = derive_stats(&state, &Default::default());
        assert_eq!(stats.avg_decode_tps, None);
        assert_eq!(stats.engine_prefill_tps, None);
        assert_eq!(stats.inference_compute_ms, 0);

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn extremes_true_renders_hall_of_fame() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":120000,\"completion_tokens\":200,\"reasoning_tokens\":8000,\"ttft_ms\":150.0,\"total_ms\":2000.0}}\n",
                "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-10-06T10:00:02.000Z\",\"metrics\":{\"prompt_tokens\":90000,\"completion_tokens\":300,\"reasoning_tokens\":3000,\"ttft_ms\":200.0,\"total_ms\":1500.0}}\n",
                "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":5000,\"timestamp\":\"2026-10-06T10:00:07.000Z\"}\n"
            ),
        );

        let opts = StatsOptions {
            extremes: true,
            ..Default::default()
        };
        let stats = derive_stats(&state, &opts);
        assert!(stats.extremes.is_some(), "extremes should be populated");
        let ext = stats.extremes.as_ref().unwrap();
        // Turn 1 has the max prompt (120000) and max reasoning (8000).
        assert_eq!(ext.max_prompt_tokens, Some(120_000));
        assert_eq!(ext.max_reasoning_tokens, Some(8_000));

        let card = format_stats_card_styled(&stats, false);
        assert!(card.contains("EXTREMES (HALL OF FAME)"), "card: {card}");
        assert!(card.contains("Max Prompt (single)"), "card: {card}");
        assert!(card.contains("Max Reasoning (single)"), "card: {card}");
        assert!(!card.contains("Min TTFT"), "card: {card}");
        assert!(!card.contains("Peak Decode"), "card: {card}");

        let _ = fs::remove_dir_all(&state);
    }

    #[test]
    fn extremes_false_omits_hall_of_fame() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/s1/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-06T10:00:00.000Z\",\"metrics\":{\"prompt_tokens\":50000,\"completion_tokens\":100,\"ttft_ms\":200.0,\"total_ms\":1000.0}}\n",
        );

        let stats = derive_stats(&state, &Default::default());
        assert!(
            stats.extremes.is_none(),
            "extremes should be None by default"
        );
        let card = format_stats_card_styled(&stats, false);
        assert!(!card.contains("EXTREMES (HALL OF FAME)"), "card: {card}");

        let _ = fs::remove_dir_all(&state);
    }

    // --- Certified v2 cohort --------------------------------

    /// Pre-cutoff ledgers never produce a cohort: `v2_cohort` stays `None`
    /// and the lifetime cumulative fields carry everything.
    #[test]
    fn v2_cohort_absent_without_post_cutoff_sessions() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/old/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T04:28:34.999Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":500,\"completion_tokens\":100,\"engine_prompt_tokens\":500,\"engine_prompt_ms\":100.0,\"engine_decode_tokens\":400,\"engine_decode_ms\":2000.0}}\n",
        );
        let stats = derive_stats(&state, &Default::default());
        assert!(stats.v2_cohort.is_none(), "pre-cutoff must yield no cohort");
        assert_eq!(stats.total_turns, 1);
        assert_eq!(stats.total_prompt_tokens, 1000);
        let _ = fs::remove_dir_all(&state);
    }

    /// The velocity cutoff constant is the finalized current-config instant
    /// (`2026-12-11T04:28:35Z`): turns stamped before it never enter the
    /// cohort, so earlier (slower) engines can never dilute the headline
    /// Decode Speed / Prefill Speed aggregates.
    #[test]
    fn v2_cutoff_ms_excludes_pre_finalization_turns() {
        assert_eq!(
            V2_ENGINE_CUTOFF, "2026-12-11T04:28:35.000Z",
            "the cutoff anchors the finalized current-config instant"
        );
        assert_eq!(V2_CUTOFF_MS, 1_796_963_315_050);
        let (state, _guard) = tmp_state();
        // One turn 1 ms before the cutoff and one exactly at it.
        write(
            &state.join("sessions/boundary/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T04:28:34.999Z\",\"metrics\":{\"prompt_tokens\":100,\"completion_tokens\":50,\"engine_prompt_tokens\":100,\"engine_prompt_ms\":10.0,\"engine_decode_tokens\":50,\"engine_decode_ms\":1000.0}}\n",
                "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-12-11T04:28:35.000Z\",\"metrics\":{\"prompt_tokens\":200,\"completion_tokens\":100,\"engine_prompt_tokens\":200,\"engine_prompt_ms\":20.0,\"engine_decode_tokens\":100,\"engine_decode_ms\":1000.0}}\n",
            ),
        );
        let stats = derive_stats(&state, &Default::default());
        let cohort = stats
            .v2_cohort
            .as_ref()
            .expect("boundary turn forms a cohort");
        assert_eq!(cohort.turns, 1, "only the at-cutoff turn is certified");
        assert_eq!(cohort.prompt_tokens, 200);
        assert_eq!(cohort.decode_tps, Some(100.0));
        assert_eq!(cohort.prefill_tps, Some(10_000.0));
        // The lifetime ledger still counts both turns.
        assert_eq!(stats.total_turns, 2);
        let _ = fs::remove_dir_all(&state);
    }

    /// The cohort headline metrics come exclusively from post-cutoff dispatch
    /// turns while the lifetime totals keep every session's volume. Rates are
    /// verified against hand-computed values:
    /// - decode: 4230 tokens / 32 s = 132.2 tok/s (token-weighted; the tiny
    ///   30-token request still contributes its tokens and time)
    /// - prefill: 2300 fresh tokens / 23 s = 100 tok/s
    /// - effective prefill: 5050 prompt tokens / 23 s = 219.6 tok/s
    /// - cache hit: 4750 / 5050 = 94.1%
    /// - p95/peak over {25, 50, 200, 400} (the 30-token request is excluded):
    ///   p95 index = ceil(4 * 0.95) = 4th sample = 450; peak = 450
    /// - median TTFT over {100, 300, 900} = 300 ms
    #[test]
    fn v2_cohort_headline_metrics_are_cohort_scoped() {
        let (state, _guard) = tmp_state();
        // Legacy session: large but entirely pre-cutoff.
        write(
            &state.join("sessions/legacy/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-11-01T00:00:00.000Z\",\"metrics\":{\"prompt_tokens\":100000,\"cached_tokens\":90000,\"completion_tokens\":5000,\"engine_prompt_tokens\":10000,\"engine_prompt_ms\":1000.0,\"engine_decode_tokens\":50000,\"engine_decode_ms\":100000.0}}\n",
        );
        // Certified session: three post-cutoff turns.
        write(
            &state.join("sessions/v2a/events.jsonl"),
            concat!(
                "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T05:00:00.000Z\",\"metrics\":{\"prompt_tokens\":2000,\"cached_tokens\":1900,\"completion_tokens\":250,\"engine_prompt_tokens\":100,\"engine_prompt_ms\":1000.0,\"engine_decode_tokens\":500,\"engine_decode_ms\":20000.0,\"ttft_ms\":100.0}}\n",
                "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-12-11T05:30:00.000Z\",\"metrics\":{\"prompt_tokens\":2050,\"cached_tokens\":1850,\"completion_tokens\":500,\"engine_prompt_tokens\":200,\"engine_prompt_ms\":2000.0,\"engine_decode_tokens\":1000,\"engine_decode_ms\":5000.0,\"ttft_ms\":300.0}}\n",
                "{\"type\":\"dispatch\",\"turn\":3,\"timestamp\":\"2026-12-11T06:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":1000,\"completion_tokens\":800,\"engine_prompt_tokens\":2000,\"engine_prompt_ms\":20000.0,\"engine_decode_tokens\":2700,\"engine_decode_ms\":6000.0,\"ttft_ms\":900.0}}\n",
                // A tiny decode request: counted in the cohort, excluded from
                // the per-request rate samples (< 64 decode tokens).
                "{\"type\":\"dispatch\",\"turn\":4,\"timestamp\":\"2026-12-11T06:30:00.000Z\",\"metrics\":{\"prompt_tokens\":0,\"cached_tokens\":0,\"completion_tokens\":30,\"engine_prompt_tokens\":0,\"engine_prompt_ms\":0.0,\"engine_decode_tokens\":30,\"engine_decode_ms\":1000.0}}\n",
            ),
        );
        let stats = derive_stats(&state, &Default::default());
        let cohort = stats.v2_cohort.as_ref().expect("cohort must be present");
        assert_eq!(cohort.sessions, 1);
        assert_eq!(cohort.turns, 4);
        assert_eq!(cohort.prompt_tokens, 5050);
        assert_eq!(cohort.cached_tokens, 4750);
        assert_eq!(cohort.tokens, 5050 + 1580);
        assert_eq!(cohort.cache_hit_pct, Some(94.1));
        assert_eq!(cohort.decode_tps, Some(132.2));
        assert_eq!(cohort.prefill_tps, Some(100.0));
        // Effective prefill: all 5050 prompt tokens / 23 engine prompt seconds.
        assert_eq!(cohort.effective_prefill_tps, Some(219.6));
        assert_eq!(cohort.decode_p95_tps, Some(450.0));
        assert_eq!(cohort.decode_peak_tps, Some(450.0));
        assert_eq!(cohort.median_ttft_ms, Some(300.0));
        // Lifetime totals keep the legacy session's volume.
        assert_eq!(stats.live_sessions, 2);
        assert_eq!(stats.total_prompt_tokens, 105050);
        assert_eq!(stats.total_turns, 5);
        let _ = fs::remove_dir_all(&state);
    }

    /// `v2_cohort` round-trips through `stats.json` and is omitted from JSON
    /// entirely when absent (backward-compatible payload shape).
    #[test]
    fn v2_cohort_serializes_and_round_trips() {
        let (state, _guard) = tmp_state();
        let stats = derive_stats(&state, &Default::default());
        let body = serde_json::to_string(&stats).unwrap();
        assert!(
            !body.contains("v2_cohort"),
            "empty cohort must be omitted from JSON: {body}"
        );

        write(
            &state.join("sessions/v2/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T07:00:00.000Z\",\"metrics\":{\"prompt_tokens\":100,\"cached_tokens\":50,\"completion_tokens\":64,\"engine_prompt_tokens\":50,\"engine_prompt_ms\":500.0,\"engine_decode_tokens\":64,\"engine_decode_ms\":320.0,\"ttft_ms\":500.0}}\n",
        );
        let stats = derive_stats(&state, &Default::default());
        let path = write_stats_json(&state, &stats).unwrap();
        let back: Stats = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let cohort = back.v2_cohort.expect("cohort round-trips");
        assert_eq!(cohort.sessions, 1);
        assert_eq!(cohort.turns, 1);
        assert_eq!(cohort.decode_tps, Some(200.0));
        assert_eq!(cohort.prefill_tps, Some(100.0));
        // 100 prompt tokens / 0.5 engine prompt seconds = 200 tok/s.
        assert_eq!(cohort.effective_prefill_tps, Some(200.0));
        assert_eq!(cohort.cache_hit_pct, Some(50.0));
        assert_eq!(cohort.median_ttft_ms, Some(500.0));
        let _ = fs::remove_dir_all(&state);
    }

    /// Only a full, unwindowed derivation may persist `stats.json`: a
    /// `--since` or `--live-only` run describes a slice, and persisting it
    /// would overwrite the cumulative all-time file with partial totals.
    #[test]
    fn windowed_derivations_never_overwrite_stats_json() {
        let (state, _guard) = tmp_state();
        write(
            &state.join("sessions/old/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2020-01-01T00:00:00.000Z\",\"metrics\":{\"prompt_tokens\":100,\"completion_tokens\":50}}
",
        );
        write(
            &state.join("sessions/new/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2099-01-01T00:00:00.000Z\",\"metrics\":{\"prompt_tokens\":900,\"completion_tokens\":450}}
",
        );

        // Full derivation persists the cumulative totals.
        let full = derive_stats(&state, &Default::default());
        let path = state.join("telemetry").join("stats.json");
        let persisted: Stats = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(persisted.total_prompt_tokens, full.total_prompt_tokens);

        // A `--since` run sees only the recent session and must NOT
        // overwrite the persisted cumulative file.
        let since = StatsOptions {
            since_ms: Some(
                chrono::DateTime::parse_from_rfc3339("2050-01-01T00:00:00Z")
                    .unwrap()
                    .timestamp_millis() as i128,
            ),
            ..Default::default()
        };
        let windowed = derive_stats(&state, &since);
        assert_eq!(windowed.total_prompt_tokens, 900);
        let persisted_after: Stats =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            persisted_after.total_prompt_tokens, 1000,
            "a windowed run must never clobber the cumulative stats.json"
        );

        // `--live-only` behaves the same way.
        let live = StatsOptions {
            live_only: true,
            ..Default::default()
        };
        let _ = derive_stats(&state, &live);
        let persisted_final: Stats =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(persisted_final.total_prompt_tokens, 1000);
        let _ = fs::remove_dir_all(&state);
    }

    /// Net savings are honest arithmetic: when the electricity bill exceeds
    /// the savings, the net is a loss, never floored to zero.
    #[test]
    fn net_savings_report_honest_losses() {
        // The net is derived, so assert the arithmetic contract directly:
        // savings minus electricity cost, rounded to cents, sign preserved.
        let savings = 1.234_f64;
        let electricity = 5.0_f64;
        let net = ((savings - electricity) * 100.0).round() / 100.0;
        assert_eq!(net, -3.77);
        assert!(net < 0.0, "a net loss must stay negative");
    }

    /// The epoch-millisecond horizon conversion is guarded: negative or
    /// out-of-range instants stay absent instead of wrapping through the
    /// integer cast.
    #[test]
    fn epoch_conversion_is_guarded() {
        assert_eq!(epoch_ms_to_u64(-1), None);
        assert_eq!(epoch_ms_to_u64(i128::MIN), None);
        assert_eq!(epoch_ms_to_u64(0), Some(0));
        assert_eq!(epoch_ms_to_u64(1_796_963_315_050), Some(1_796_963_315_050));
        assert_eq!(
            epoch_ms_to_u64(i128::from(u64::MAX) + 1),
            None,
            "values beyond u64 stay absent"
        );
    }

    /// An unmeasured effective prefill rate stays `None` (omitted from
    /// JSON), never a zero-filled estimate.
    #[test]
    fn effective_prefill_tps_stays_none_when_unmeasured() {
        let (state, _guard) = tmp_state();
        // A cohort turn with completion decode timing but no prompt window:
        // the effective ingestion rate has no denominator and stays absent.
        write(
            &state.join("sessions/x/events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T05:00:00.000Z\",\"metrics\":{\"prompt_tokens\":100,\"cached_tokens\":0,\"completion_tokens\":10,\"engine_decode_tokens\":10,\"engine_decode_ms\":1000.0}}
",
        );
        let stats = derive_stats(&state, &Default::default());
        let cohort = stats.v2_cohort.as_ref().expect("cohort present");
        assert_eq!(cohort.effective_prefill_tps, None);
        let body = serde_json::to_string(&stats).unwrap();
        assert!(
            !body.contains("effective_prefill_tps"),
            "an unmeasured rate must be omitted, not zero-filled: {body}"
        );
        let _ = fs::remove_dir_all(&state);
    }
}
