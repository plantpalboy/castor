//! Telemetry: a single event stream plus derived statistics.
//!
//! There is exactly ONE event stream. The tracing-JSONL ledger
//! (`<state>/telemetry/events.jsonl`) is the ledger; there is NO second
//! stats writer. Statistics are *derived* on demand by walking the
//! existing ledgers (`sessions/*/events.jsonl` + `tasks/*.json`)
//! rather than maintained by a parallel writer.
//!
//! Derivation is best-effort: missing or corrupt ledger lines are skipped
//! silently (the ledgers are the authority; this module is a read-only
//! projection over them). Each derivation also persists its result to
//! `<state>/telemetry/stats.json` (see [`rollup::derive_stats`]).
//!
//! Submodules:
//! - [`emit`] — tracing-subscriber initialization + the `FileSink` JSONL writer.
//! - [`derive`] — parsing a single session's ledger into per-session aggregates,
//!   fanned out across the session directories in parallel chunks.
//! - [`rollup`] — fold the per-session aggregates + task records into [`Stats`],
//!   render the dashboard card, and persist `stats.json` on every derivation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub mod derive;
pub mod emit;
pub mod rollup;

/// Baseline frontier-model pricing (USD per million tokens).
const PROMPT_COST_PER_MILLION: f64 = 2.0;
/// Cache-read rate for the benchmark model (0.1x base input).
const CACHE_READ_COST_PER_MILLION: f64 = 0.20;
/// Five-minute cache-write rate for the benchmark model (1.25x base input).
const CACHE_WRITE_COST_PER_MILLION: f64 = 2.50;
const COMPLETION_COST_PER_MILLION: f64 = 10.0;

/// Default average system electrical power consumption in kilowatts (250 W).
const DEFAULT_SYSTEM_POWER_KW: f64 = 0.25;

/// Default electrical draw in kilowatts while the GPU is idle (i.e. a session
/// is alive but no model compute is in flight) — 30 W.
const DEFAULT_IDLE_POWER_KW: f64 = 0.03;

/// Default effective electricity rate in USD per kilowatt-hour ($0.18/kWh).
const DEFAULT_ELECTRICITY_COST_PER_KWH: f64 = 0.18;

/// The benchmark model the cost-saved figure is quoted against.
const BENCHMARK_MODEL: &str = "Claude Sonnet 5";

fn default_electricity_rate() -> f64 {
    DEFAULT_ELECTRICITY_COST_PER_KWH
}

fn default_system_power_watts() -> u32 {
    (DEFAULT_SYSTEM_POWER_KW * 1000.0).round() as u32
}

fn system_power_kw() -> f64 {
    std::env::var("CASTOR_SYSTEM_WATTS")
        .or_else(|_| std::env::var("CASTOR_POWER_WATTS"))
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .map(|w| w / 1000.0)
        .unwrap_or(DEFAULT_SYSTEM_POWER_KW)
}

fn electricity_rate_usd() -> f64 {
    std::env::var("CASTOR_ELECTRICITY_RATE")
        .or_else(|_| std::env::var("CASTOR_ELECTRICITY_RATE_USD"))
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(DEFAULT_ELECTRICITY_COST_PER_KWH)
}

/// Electrical draw in kilowatts while the GPU is idle, honoring the
/// `CASTOR_IDLE_WATTS` override (falls back to the 30 W default).
fn idle_power_kw() -> f64 {
    std::env::var("CASTOR_IDLE_WATTS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .map(|w| w / 1000.0)
        .unwrap_or(DEFAULT_IDLE_POWER_KW)
}

/// Format epoch milliseconds as an ISO-8601 / RFC-3339 UTC string (`...Z`).
///
/// `pub(crate)` so the session event logger (`runner::events`) can stamp every
/// event with a standards-compliant timestamp. All civil-date / epoch math is
/// delegated to `chrono`.
pub(crate) fn iso_from_ms(ms: u64) -> String {
    chrono::DateTime::from_timestamp_millis(ms as i64)
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
        // Out-of-range epoch millis (beyond chrono's bounds) must not break the
        // inference path: degrade to a zeroed RFC-3339 stamp instead of
        // panicking.
        .unwrap_or_else(|| "1970-01-01T00:00:00.000Z".to_string())
}

/// Current time as an ISO-8601 UTC string.
fn now_iso() -> String {
    iso_from_ms(crate::platform::now_epoch_ms())
}

/// The certified serving-engine cohort: dispatch turns whose event
/// timestamp is at or after [`V2_ENGINE_CUTOFF`]. Headline performance
/// metrics (decode / prefill throughput, KV cache hit rate) are quoted from
/// this cohort only, so a legacy engine's timings can never dilute them; the
/// lifetime cumulative fields on [`Stats`] remain the volume/economics ledger.
/// Present only when at least one qualifying session exists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct V2CohortStats {
    /// Sessions contributing at least one certified v2 dispatch turn.
    pub sessions: u64,
    /// Certified v2 dispatch turns.
    pub turns: u64,
    /// All tokens observed on certified turns (prompt + completion).
    pub tokens: u64,
    /// Prompt tokens across certified turns.
    pub prompt_tokens: u64,
    /// Cache-hit prompt tokens across certified turns.
    pub cached_tokens: u64,
    /// KV cache hit rate in percent (cached / prompt; `None` when no prompt
    /// tokens were reported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_hit_pct: Option<f64>,
    /// Token-weighted pure decode speed in tokens/second.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tps: Option<f64>,
    /// 95th-percentile per-request decode speed (tokens/second) over
    /// requests with at least [`V2_DECODE_P95_MIN_TOKENS`] decode tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_p95_tps: Option<f64>,
    /// Fastest observed per-request decode speed (tokens/second).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_peak_tps: Option<f64>,
    /// Uncached (fresh) prefill throughput in tokens/second.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tps: Option<f64>,
    /// Effective prefill throughput in tokens/second: ALL prompt tokens
    /// served on certified turns (cache reads included) divided by engine
    /// prompt seconds. This is an ingestion measure, not hardware prefill
    /// speed — it climbs with cache hit rate. `None` when unmeasured (no
    /// engine prompt window), never a zero-filled estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_prefill_tps: Option<f64>,
    /// Median time-to-first-token in milliseconds over certified turns that
    /// reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_ttft_ms: Option<f64>,
}

/// Start of the certified v2 serving-engine cohort: dispatch turns stamped
/// at or after this instant contribute to [`V2CohortStats`]. The instant is
/// the finalization timestamp of the current serving-engine config, so
/// headline velocity aggregates only turns the finalized config produced —
/// earlier engines never blend in.
pub const V2_ENGINE_CUTOFF: &str = "2026-12-11T04:28:35.000Z";

/// The v2 cohort cutoff as raw epoch milliseconds: the finalized current
/// config's timestamp (`2026-12-11T04:28:35Z`), the single integer form of
/// [`V2_ENGINE_CUTOFF`] used wherever the cutoff is compared numerically.
pub const V2_CUTOFF_MS: u64 = 1_796_963_315_050;

/// Minimum decode-token count for a per-request decode sample to count toward
/// the cohort p95/peak rates (a tiny request cannot measure a steady rate).
pub const V2_DECODE_P95_MIN_TOKENS: u64 = 64;

/// Hall-of-Fame extremes across the scanned events: the single most
/// notable values observed in the window. `None` means no event in the
/// scanned set reported a finite value for that metric (never zero-filled,
/// mirroring the `Stats` averaging policy).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ExtremesSummary {
    /// Largest single-turn prompt-token count (the biggest context ingested
    /// by any one dispatch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prompt_tokens: Option<u64>,
    /// Largest single-turn reasoning-token count (the deepest single
    /// deliberation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_reasoning_tokens: Option<u64>,
}

/// Derived statistics over the session + task ledgers.
///
/// Averages are `None` when no ledger reported a finite value for that
/// field (never zero-filled).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stats {
    pub total_completion_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    /// Total prompt tokens on turns that reported cache metrics.
    #[serde(default)]
    pub total_cache_eligible_prompt_tokens: u64,
    /// Cache tokens still inside a 5-minute cloud cache TTL.
    #[serde(default)]
    pub cloud_cache_read_tokens: u64,
    /// Cache tokens whose previous turn was outside the 5-minute TTL; a cloud
    /// cache would re-bill them as a 1.25x cache write.
    #[serde(default)]
    pub cloud_cache_write_tokens: u64,
    pub total_turns: u64,
    /// Sessions with a ledger still on disk (the live sessions dir). The
    /// headline session figure: task records only exist for live sessions,
    /// so this is the count that can sit beside `Tasks` without contradicting
    /// it. Archived baseline sessions are reported separately.
    #[serde(default)]
    pub live_sessions: u64,
    /// Sessions folded in from the archived historical baseline. They carry
    /// no task records, so they never enter the headline session figure.
    #[serde(default)]
    pub historical_sessions: u64,
    /// Pure completions: tasks that finished cleanly with no salvage. Tasks
    /// that ended via the reasoning-budget-exhausted salvage pass are counted
    /// in `total_tasks_salvaged` (not here), so this figure is never inflated
    /// by salvaged completions.
    pub total_tasks_completed: u64,
    /// Tasks finished via the reasoning-ceiling salvage pass
    /// (`completed_with_salvage`): the deliverable was salvaged, but the task
    /// did not complete cleanly. Tracked separately from pure completions.
    #[serde(default)]
    pub total_tasks_salvaged: u64,
    /// Tasks whose decomposition was rejected (`rejected_decomposition`):
    /// never executed. Kept out of `total_tasks_failed` so failures remain a
    /// clean measure of executions that went wrong.
    #[serde(default)]
    pub total_tasks_rejected_decomposition: u64,
    pub total_tasks_failed: u64,
    pub total_tasks_cancelled: u64,
    /// Total task execution time in ms (sum of `ended_at - started_at` over
    /// task records that reported both bounds; wall-clock runtime while a
    /// task was actually executing).
    pub total_task_execution_ms: u64,
    /// Mean session duration in ms (over sessions that reported one).
    pub avg_duration_ms: Option<f64>,
    /// Total duration sum in ms over sessions that reported one.
    pub total_duration_ms: u64,
    /// Wall clock covered by sessions that also published engine timings.
    #[serde(default)]
    pub engine_timed_duration_ms: u64,
    pub total_tool_calls: u64,
    pub total_tool_errors: u64,
    /// Per-tool call counts (name → count).
    pub tool_calls: BTreeMap<String, u64>,
    /// Per-tool error counts (name → count).
    pub tool_errors: BTreeMap<String, u64>,
    pub benchmark_model: String,
    /// API cost that the derived token volume would have cost at the
    /// benchmark model's frontier rates, with cache reads billed at the
    /// published cache-hit rate (the "cost saved" figure).
    pub estimated_cost_saved_usd: f64,
    /// Component of `estimated_cost_saved_usd`: uncached prompt tokens.
    #[serde(default)]
    pub estimated_uncached_prompt_cost_usd: f64,
    /// Component of `estimated_cost_saved_usd`: cache-read prompt tokens.
    #[serde(default)]
    pub estimated_cache_read_cost_usd: f64,
    /// Component of `estimated_cost_saved_usd`: cache writes after TTL expiry.
    #[serde(default)]
    pub estimated_cache_write_cost_usd: f64,
    /// Component of `estimated_cost_saved_usd`: output tokens.
    #[serde(default)]
    pub estimated_output_cost_usd: f64,
    /// Estimated local electricity cost in USD.
    pub estimated_electricity_cost_usd: f64,
    /// Estimated energy consumption in kWh.
    pub estimated_energy_kwh: f64,
    /// Real GPU model-compute time in ms: the sum of (TTFT prefill + decode)
    /// across all qualifying turns in every session, including sessions that
    /// never wrote a `final` event (crashed sessions still contribute their
    /// measured compute time).
    #[serde(default)]
    pub inference_compute_ms: u64,
    /// Electricity cost rate used in calculations (USD per kWh).
    #[serde(default = "default_electricity_rate")]
    pub electricity_rate_usd: f64,
    /// System electrical draw in watts used in calculations.
    #[serde(default = "default_system_power_watts")]
    pub system_power_watts: u32,
    /// Net operational savings in USD (virtual cloud cost - electricity cost).
    pub net_savings_usd: f64,
    /// Deliberation ratio: reasoning tokens / completion tokens.
    pub reasoning_ratio: Option<f64>,
    /// Surgical precision ratio: edit_file calls / write_file calls.
    pub edit_write_ratio: Option<f64>,
    /// Engine-reported decode speed in tokens/second, token-weighted across
    /// turns that published engine timings. `None` when no engine did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_decode_tps: Option<f64>,
    /// Engine-measured decode speed from the backfill calibration (the
    /// current engine's measured rate, used as the headline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headline_decode_tps: Option<f64>,
    /// Engine-measured fresh-prefill speed from the calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headline_prefill_tps: Option<f64>,
    /// Engine-reported uncached prefill throughput in tokens/second
    /// (`engine_prompt_tokens / engine_prompt_ms`; both terms exclude cache
    /// reads, so this is fresh-prefill speed only — never contamination by
    /// cache-hit tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_prefill_tps: Option<f64>,
    /// Mean engine-reported prefill time in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_prefill_ms: Option<f64>,
    /// Effective ingestion rate in tokens/second: ALL prompt tokens (cache
    /// reads included) divided by engine prefill time. A prefix-cache
    /// ingestion measure, not a hardware prefill speed — `engine_prefill_tps`
    /// is the fresh-token prefill metric.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_ingestion_tps: Option<f64>,
    /// Engine-reported prefill time summed over turns (ms).
    #[serde(default)]
    pub engine_prefill_ms: f64,
    /// Engine-reported decode time summed over turns (ms).
    #[serde(default)]
    pub engine_decode_ms: f64,
    /// Complete terminal-task histogram (status -> count).
    #[serde(default)]
    pub task_statuses: BTreeMap<String, u64>,
    /// ISO-8601 UTC of the earliest recorded session event, if any.
    pub first_recorded_session: Option<String>,
    /// ISO-8601 UTC of the latest recorded session event, if any.
    pub last_recorded_session: Option<String>,
    /// ISO-8601 UTC at which these stats were derived.
    pub last_updated: String,
    /// Per-UTC-day aggregates (key `YYYY-MM-DD`), populated only when derived
    /// with `by_day`. `None` means daily bucketing was not requested, in
    /// which case the field is omitted from JSON entirely.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daily: Option<BTreeMap<String, DayBucket>>,
    /// Hall-of-Fame extremes. `Some` only when derived with `extremes: true`
    /// (`castor stats --extremes`); `None` otherwise (omitted from JSON).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extremes: Option<ExtremesSummary>,
    /// Certified v2 serving-engine cohort headline metrics (decode / prefill
    /// throughput, KV cache hit rate). `Some` only when at least one session
    /// reported certified v2 dispatch turns; `None` otherwise (omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_cohort: Option<V2CohortStats>,
    /// Accumulator for the duration average (not serialized).
    #[serde(skip)]
    duration_sum: u64,
    /// Count of sessions that reported a duration (not serialized).
    #[serde(skip)]
    duration_count: u64,
    /// Earliest event across all ledgers, in epoch milliseconds (not
    /// serialized; rendered into `first_recorded_session` at the end).
    #[serde(skip)]
    first_ms: Option<i128>,
    /// Latest event across all ledgers, in epoch milliseconds (not serialized;
    /// rendered into `last_recorded_session` at the end).
    #[serde(skip)]
    last_ms: Option<i128>,
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            total_completion_tokens: 0,
            total_reasoning_tokens: 0,
            total_prompt_tokens: 0,
            total_cached_tokens: 0,
            total_cache_eligible_prompt_tokens: 0,
            cloud_cache_read_tokens: 0,
            cloud_cache_write_tokens: 0,
            total_turns: 0,
            live_sessions: 0,
            historical_sessions: 0,
            total_tasks_completed: 0,
            total_tasks_salvaged: 0,
            total_tasks_rejected_decomposition: 0,
            total_tasks_failed: 0,
            total_tasks_cancelled: 0,
            total_task_execution_ms: 0,
            avg_duration_ms: None,
            total_duration_ms: 0,
            engine_timed_duration_ms: 0,
            total_tool_calls: 0,
            total_tool_errors: 0,
            tool_calls: BTreeMap::new(),
            tool_errors: BTreeMap::new(),
            benchmark_model: BENCHMARK_MODEL.to_string(),
            estimated_cost_saved_usd: 0.0,
            estimated_uncached_prompt_cost_usd: 0.0,
            estimated_cache_read_cost_usd: 0.0,
            estimated_cache_write_cost_usd: 0.0,
            estimated_output_cost_usd: 0.0,
            estimated_electricity_cost_usd: 0.0,
            estimated_energy_kwh: 0.0,
            inference_compute_ms: 0,
            electricity_rate_usd: default_electricity_rate(),
            system_power_watts: default_system_power_watts(),
            net_savings_usd: 0.0,
            reasoning_ratio: None,
            edit_write_ratio: None,
            avg_decode_tps: None,
            headline_decode_tps: None,
            headline_prefill_tps: None,
            engine_prefill_tps: None,
            avg_prefill_ms: None,
            effective_ingestion_tps: None,
            engine_prefill_ms: 0.0,
            engine_decode_ms: 0.0,
            task_statuses: BTreeMap::new(),
            first_recorded_session: None,
            last_recorded_session: None,
            last_updated: String::new(),
            daily: None,
            extremes: None,
            v2_cohort: None,
            duration_sum: 0,
            duration_count: 0,
            first_ms: None,
            last_ms: None,
        }
    }
}
/// Per-UTC-day bucket of session-activity aggregates.
///
/// Keys are civil dates in the `YYYY-MM-DD` form (UTC). `duration_ms` is `None`
/// when no session attributed to that day reported a duration.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DayBucket {
    pub turns: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    #[serde(default)]
    pub cache_eligible_prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub tool_calls: u64,
    pub tool_errors: u64,
    /// Sum of reported session durations (ms) attributed to this day; `None`
    /// when none of the sessions in the day reported a duration.
    pub duration_ms: Option<u64>,
    /// Number of session records attributed to this day (by their first
    /// timestamp) — i.e. how many sessions had activity in the day.
    pub sessions: u64,
}

/// Options controlling how [`derive_stats`] projects the ledgers.
///
/// All fields are optional. The default (`StatsOptions::default()`, used by
/// callers that do not care about windowing or bucketing) applies no time
/// filter and no daily bucketing.
#[derive(Debug, Clone, Copy, Default)]
pub struct StatsOptions {
    /// Inclusive lower bound on event timestamps, in epoch milliseconds
    /// (`timestamp_ms >= since_ms`). `None` = no time filter.
    ///
    /// Callers compute this as `now_ms - <user duration>` (e.g. from
    /// `humantime::parse_duration` on a `--since 24h` argument); the derivation
    /// itself stays pure and wall-clock-free so tests can pin it to fixed
    /// timestamps.
    pub since_ms: Option<i128>,
    /// Aggregate per UTC civil day (`YYYY-MM-DD`).
    pub by_day: bool,
    /// Surface the Hall-of-Fame extremes section in the rendered card
    /// (`castor stats --extremes`).
    pub extremes: bool,
    /// Exclude the historical baseline and report only ledgers still on disk
    /// (`castor stats --live-only`). Off by default: the totals cover the
    /// whole recorded history.
    pub live_only: bool,
    /// Ignore the on-disk projection cache (`castor stats --verify`).
    pub no_cache: bool,
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::derive::parse_timestamp_str;
    use super::*;

    /// Shared test fixtures for the submodule test modules: a fresh temp
    /// state directory (unique per process + invocation) and a writer that
    /// creates parent directories on demand.
    pub(super) fn tmp_state() -> (PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new("castor_tel");
        (guard.path().to_path_buf(), guard)
    }

    pub(super) fn write(p: &Path, body: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, body).unwrap();
    }

    /// `iso_from_ms` and `parse_timestamp_str` are exact inverses: the
    /// writer's `now_iso` stamp (RFC-3339 `...Z`) must round-trip through the
    /// reader to the same epoch milliseconds.
    #[test]
    fn iso_from_ms_round_trips_through_reader() {
        let ms: u64 = 1_757_048_687_228; // an arbitrary non-zero instant
        let iso = iso_from_ms(ms);
        assert!(iso.ends_with('Z'), "expected Z-suffixed UTC, got {iso}");
        assert_eq!(iso.len(), 24, "YYYY-MM-DDTHH:MM:SS.mmmZ, got {iso}");
        assert_eq!(
            parse_timestamp_str(&iso),
            Some(ms as i128),
            "iso {iso} must round-trip to {ms}"
        );
    }
}
