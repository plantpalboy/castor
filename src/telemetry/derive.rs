//! Parse a single session's `events.jsonl` ledger into per-session
//! aggregates, and fan that parse out across the session directories in
//! parallel chunks (the read-only projection half of the derivation).
//!
//! The parser reads the **canonical** schema only; malformed lines are
//! skipped silently (derivation, not authority).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use super::rollup::{CachedSession, SessionRollup, add_session_to_rollup};
use super::{StatsOptions, V2_DECODE_P95_MIN_TOKENS, V2_ENGINE_CUTOFF};
use crate::runner::events::{self, session_ledger_path};

/// Per-UTC-day event aggregates for one session (the per-session half of a
/// daily bucket; the session-level fields are merged in by `derive_stats`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(super) struct DayEvents {
    pub(super) turns: u64,
    pub(super) prompt_tokens: u64,
    pub(super) cached_tokens: u64,
    #[serde(default)]
    pub(super) cache_eligible_prompt_tokens: u64,
    pub(super) completion_tokens: u64,
    pub(super) reasoning_tokens: u64,
    pub(super) tool_calls: u64,
    pub(super) tool_errors: u64,
}

/// Per-session aggregates extracted from one `events.jsonl` ledger.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub(super) struct SessionAgg {
    pub(super) turns: u64,
    pub(super) prompt_tokens: u64,
    pub(super) cached_tokens: u64,
    #[serde(default)]
    pub(super) cache_eligible_prompt_tokens: u64,
    /// Cache reads that would still be inside a 5-minute cloud cache TTL.
    #[serde(default)]
    pub(super) cloud_cache_read_tokens: u64,
    /// Cache reads whose previous turn was more than 5 minutes earlier: a
    /// cloud cache would have expired and re-billed them as a cache write.
    #[serde(default)]
    pub(super) cloud_cache_write_tokens: u64,
    pub(super) completion_tokens: u64,
    pub(super) reasoning_tokens: u64,
    pub(super) tool_calls: u64,
    pub(super) tool_errors: u64,
    pub(super) tool_calls_by_name: BTreeMap<String, u64>,
    pub(super) tool_errors_by_name: BTreeMap<String, u64>,
    pub(super) duration_ms: Option<u64>,
    /// Sum of the per-turn wall clocks (`turn_ms`) recorded on dispatch events:
    /// additive across turns, never cumulative.
    #[serde(default)]
    pub(super) turn_ms_sum: u64,
    /// Sum of the per-tool wall clocks (`duration_ms`) recorded on tool result
    /// events: additive across every executed tool call.
    #[serde(default)]
    pub(super) tool_ms_sum: u64,
    /// Earliest event timestamp as epoch milliseconds (UTC-normalized).
    pub(super) first_ms: Option<i128>,
    /// Latest event timestamp as epoch milliseconds (UTC-normalized).
    pub(super) last_ms: Option<i128>,
    /// Per-UTC-day event aggregates (civil date `YYYY-MM-DD` → events).
    pub(super) events_by_day: BTreeMap<String, DayEvents>,
    #[serde(default)]
    pub(super) is_final: bool,
    /// All prompt tokens on turns that reported an engine prefill window
    /// (effective-prefill numerator), summed.
    #[serde(default)]
    pub(super) engine_prompt_tokens: u64,
    /// Engine-reported prefill time (ms).
    #[serde(default)]
    pub(super) engine_prompt_ms: f64,
    /// Turns that published an engine prefill time.
    #[serde(default)]
    pub(super) engine_prompt_turns: u64,
    /// Tokens decoded by the engine.
    #[serde(default)]
    pub(super) engine_decode_tokens: u64,
    /// Engine-reported decode time (ms).
    #[serde(default)]
    pub(super) engine_decode_ms: f64,
    #[serde(default)]
    pub(super) max_prompt_tokens: u64,
    #[serde(default)]
    pub(super) max_reasoning_tokens: u64,
    /// Certified v2 cohort turns: dispatch turns stamped at or after
    /// [`super::V2_ENGINE_CUTOFF`]. Zero for pre-cutoff ledgers.
    #[serde(default)]
    pub(super) v2_turns: u64,
    #[serde(default)]
    pub(super) v2_prompt_tokens: u64,
    #[serde(default)]
    pub(super) v2_cached_tokens: u64,
    #[serde(default)]
    pub(super) v2_completion_tokens: u64,
    /// All prompt tokens on certified v2 turns that reported an engine
    /// prefill window (effective-prefill numerator), summed.
    #[serde(default)]
    pub(super) v2_engine_prompt_tokens: u64,
    #[serde(default)]
    pub(super) v2_engine_prompt_ms: f64,
    #[serde(default)]
    pub(super) v2_engine_decode_tokens: u64,
    #[serde(default)]
    pub(super) v2_engine_decode_ms: f64,
    /// Per-request decode rates (tokens/s) on certified v2 turns with at
    /// least [`super::V2_DECODE_P95_MIN_TOKENS`] decode tokens.
    #[serde(default)]
    pub(super) v2_decode_rates: Vec<f64>,
    /// Engine-reported TTFT (ms) on certified v2 turns.
    #[serde(default)]
    pub(super) v2_ttfts: Vec<f64>,
}

#[derive(Deserialize)]
struct FastEvent<'a> {
    #[serde(borrow)]
    r#type: Option<&'a str>,
    #[serde(borrow)]
    timestamp: Option<RawTimestamp<'a>>,
    #[serde(borrow)]
    name: Option<&'a str>,
    #[serde(default)]
    is_error: Option<bool>,
    #[serde(default)]
    duration_ms: Option<u64>,
    /// Additive wall clock of one turn (dispatch events).
    #[serde(default)]
    turn_ms: Option<u64>,
    /// Turn ordinal of a dispatch event: retry dispatches replace the turn's
    /// earlier (discarded) dispatch, so the derivation counts each turn once.
    #[serde(default)]
    turn: Option<u64>,
    metrics: Option<FastMetrics>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawTimestamp<'a> {
    #[serde(borrow)]
    Str(&'a str),
    Num(i64),
}

#[derive(Deserialize)]
struct FastMetrics {
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    engine_prompt_tokens: Option<u64>,
    engine_prompt_ms: Option<f64>,
    engine_decode_tokens: Option<u64>,
    engine_decode_ms: Option<f64>,
    ttft_ms: Option<f64>,
}

type EngineTimings = (
    Option<u64>,
    Option<f64>,
    Option<u64>,
    Option<f64>,
    Option<f64>,
);

impl<'a> FastEvent<'a> {
    /// Engine-reported timing block:
    /// `(prompt_tokens, prompt_ms, decode_tokens, decode_ms, ttft_ms)`.
    ///
    /// Only values the serving engine published are returned; a turn without
    /// them contributes nothing, so client wall clock never becomes a hardware
    /// metric.
    fn engine(&self) -> EngineTimings {
        let m = self.metrics.as_ref();
        (
            m.and_then(|m| m.engine_prompt_tokens),
            m.and_then(|m| m.engine_prompt_ms),
            m.and_then(|m| m.engine_decode_tokens),
            m.and_then(|m| m.engine_decode_ms),
            m.and_then(|m| m.ttft_ms),
        )
    }

    fn tokens(&self) -> (Option<u64>, Option<u64>, Option<u64>, Option<u64>) {
        let m = self.metrics.as_ref();
        (
            m.and_then(|m| m.prompt_tokens),
            m.and_then(|m| m.cached_tokens),
            m.and_then(|m| m.completion_tokens),
            m.and_then(|m| m.reasoning_tokens),
        )
    }
}

#[derive(Deserialize)]
pub(super) struct FastTask<'a> {
    #[serde(borrow)]
    pub(super) status: Option<&'a str>,
    #[serde(alias = "endedAt", alias = "finishedAt")]
    pub(super) ended_at: Option<u64>,
    #[serde(alias = "startedAt")]
    pub(super) started_at: Option<u64>,
    #[serde(alias = "createdAt")]
    pub(super) created_at: Option<u64>,
}

/// [`super::V2_ENGINE_CUTOFF`] parsed once into epoch milliseconds for the
/// per-turn cohort test. The constant is a literal RFC-3339 stamp, so the
/// parse cannot fail; a defensive fallback keeps the cohort empty rather
/// than promoting pre-cutoff turns. The parse is memoized so dispatch
/// folding never re-parses the stamp per event.
fn v2_cutoff_ms() -> i128 {
    static CUTOFF_MS: OnceLock<i128> = OnceLock::new();
    *CUTOFF_MS.get_or_init(|| {
        chrono::DateTime::parse_from_rfc3339(V2_ENGINE_CUTOFF)
            .map(|dt| dt.timestamp_millis() as i128)
            .unwrap_or(i128::MAX)
    })
}

/// Format an epoch-millisecond instant as a UTC civil date string
/// (`YYYY-MM-DD`). All calendar math is delegated to `chrono` (`DateTime` is
/// UTC by construction).
pub(super) fn utc_day(ms: i128) -> String {
    chrono::DateTime::from_timestamp_millis(ms as i64)
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| "1970-01-01".to_string())
}

/// List a directory's entries, returning an empty vec when the directory is
/// missing or unreadable (a missing ledger dir is a valid state).
pub(super) fn read_dir_or_empty(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    rd.flatten().map(|e| e.path()).collect()
}

/// Parse one session's `events.jsonl` into per-session aggregates.
///
/// Returns `None` when the ledger is empty or every line is corrupt.
/// Malformed lines are skipped silently (derivation, not authority).
///
/// The parser reads the **canonical** schema only:
/// - `dispatch` turns carrying per-turn token usage under a `metrics`
///   sub-object (`prompt_tokens` / `completion_tokens` / `reasoning_tokens`),
/// - `tool_result` events (a `name` field, an `is_error` flag),
/// - a `final` terminal (an optional `duration_ms`).
///
/// Timestamps are parsed as RFC-3339 UTC strings and normalized to integer
/// epoch milliseconds (the single order for the horizon and the `--since`
/// window). A missing or non-RFC-3339 timestamp yields no epoch value (the
/// event still counts, but cannot be windowed).
///
/// `since` is the `--since` time-window cutoff (inclusive lower bound, in
/// epoch milliseconds). `None` keeps every event; a value keeps only events
/// whose timestamp is `>=` the cutoff (an untimestamped event is excluded
/// because it cannot be proven inside the window).
pub(super) fn parse_session_events(raw: &str, since: Option<i128>) -> Option<SessionAgg> {
    let mut agg = SessionAgg::default();
    let mut any = false;
    let mut last_dispatch_ms: Option<i128> = None;

    // Dispatch dedup keyed by `(dispatch_epoch, turn)`: the epoch increments
    // on every `session_start`, so warm re-dispatches of the same session
    // (which reuse turn ordinals `1, 2, …`) never collapse into each other,
    // while a retry within one dispatch still replaces its turn's earlier
    // (discarded) dispatch — the newest event per key wins.
    let mut dispatch_epoch: usize = 0;
    let mut dispatches: BTreeMap<(usize, u64), FastEvent<'_>> = BTreeMap::new();

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<FastEvent>(line) else {
            continue; // corrupt line: skip
        };

        let ms = parse_timestamp_ms_from_raw(ev.timestamp.as_ref());

        let in_window = match (since, ms) {
            (None, _) => true,
            (Some(cutoff), Some(m)) => m >= cutoff,
            (Some(_), None) => false,
        };
        if !in_window {
            continue;
        }
        any = true;

        if let Some(ms) = ms {
            agg.first_ms = Some(match agg.first_ms {
                Some(cur) => cur.min(ms),
                None => ms,
            });
            agg.last_ms = Some(match agg.last_ms {
                Some(cur) => cur.max(ms),
                None => ms,
            });
        }

        let day = ms.map(utc_day);

        match ev.r#type {
            Some("session_start") => {
                dispatch_epoch += 1;
            }
            Some("dispatch") => {
                // One slot per `(epoch, turn)` pair: a retry replaces the
                // discarded earlier dispatch instead of double-counting the
                // turn, while distinct dispatch epochs stay independent.
                if let Some(turn) = ev.turn {
                    dispatches.insert((dispatch_epoch, turn), ev);
                    continue;
                }
                fold_dispatch(&mut agg, ev, day, &mut last_dispatch_ms);
            }
            Some("tool_result") => {
                if let Some(d) = ev.duration_ms {
                    agg.tool_ms_sum = agg.tool_ms_sum.saturating_add(d);
                }
                if let Some(name) = ev.name {
                    agg.tool_calls += 1;
                    let is_err = ev.is_error.unwrap_or(false);
                    if is_err {
                        agg.tool_errors += 1;
                        *agg.tool_errors_by_name.entry(name.to_string()).or_insert(0) += 1;
                    }
                    *agg.tool_calls_by_name.entry(name.to_string()).or_insert(0) += 1;
                    if let Some(day) = day {
                        let ev_day = agg.events_by_day.entry(day).or_default();
                        ev_day.tool_calls += 1;
                        if is_err {
                            ev_day.tool_errors += 1;
                        }
                    }
                }
            }
            Some("final") => {
                agg.is_final = true;
                if let Some(d) = ev.duration_ms {
                    // A session directory can hold several dispatches. Sum
                    // their wall clock instead of keeping only the last one.
                    agg.duration_ms = Some(agg.duration_ms.unwrap_or(0).saturating_add(d));
                }
            }
            _ => {}
        }
    }

    // Fold every deduplicated dispatch (newest event per epoch/turn) in
    // epoch-then-turn order.
    for ev in dispatches.into_values() {
        fold_dispatch(&mut agg, ev, None, &mut last_dispatch_ms);
    }

    any.then_some(agg)
}

/// Fold one deduplicated dispatch event into the session aggregates.
fn fold_dispatch(
    agg: &mut SessionAgg,
    ev: FastEvent<'_>,
    day: Option<String>,
    last_dispatch_ms: &mut Option<i128>,
) {
    let cutoff_ms = v2_cutoff_ms();
    agg.turns += 1;
    if let Some(t) = ev.turn_ms {
        agg.turn_ms_sum = agg.turn_ms_sum.saturating_add(t);
    }
    let ms = parse_timestamp_ms_from_raw(ev.timestamp.as_ref());
    let day = day.or_else(|| ms.map(utc_day));
    // The cloud-cache TTL decision reads the PREVIOUS dispatch stamp: the
    // running max is only advanced after the split is computed, so a read
    // within the TTL window is never compared against its own stamp.
    let prev = *last_dispatch_ms;
    if let Some(now) = ms {
        *last_dispatch_ms = Some(match *last_dispatch_ms {
            Some(cur) => cur.max(now),
            None => now,
        });
    }
    let (prompt, cached, completion, reasoning) = ev.tokens();
    let p = prompt.unwrap_or(0);
    let comp = completion.unwrap_or(0);
    agg.prompt_tokens += p;
    // Cache counts are evidence, not inference: only tokens the
    // engine explicitly reported as reused are counted.
    if let Some(c) = cached {
        agg.cached_tokens += c;
        agg.cache_eligible_prompt_tokens += p;
        // Cloud prompt caches expire after five minutes. Only reads whose
        // previous turn lands inside that window can be billed at the
        // cache-read rate; the rest would need a fresh write at 1.25x.
        let within_ttl = prev
            .zip(ms)
            .is_some_and(|(prev, now)| now.saturating_sub(prev) <= 300_000);
        if within_ttl {
            agg.cloud_cache_read_tokens += c;
        } else {
            agg.cloud_cache_write_tokens += c;
        }
    }
    agg.completion_tokens += comp;
    let r = reasoning.unwrap_or(0);
    agg.reasoning_tokens += r;
    agg.max_prompt_tokens = agg.max_prompt_tokens.max(p);
    agg.max_reasoning_tokens = agg.max_reasoning_tokens.max(r);

    let (_ep, ep_ms, ed, ed_ms, ttft_ms) = ev.engine();
    let ep_ms = ep_ms.filter(|x| x.is_finite() && *x > 0.0);
    // Effective prefill: ALL prompt tokens over the engine-reported prefill
    // window. Both terms must be present; a missing count never contributes.
    if let (Some(ms), true) = (ep_ms, p > 0) {
        agg.engine_prompt_tokens += p;
        agg.engine_prompt_ms += ms;
        agg.engine_prompt_turns += 1;
    }
    if let (Some(n), Some(ms)) = (ed, ed_ms.filter(|x| x.is_finite() && *x > 0.0)) {
        agg.engine_decode_tokens += n;
        agg.engine_decode_ms += ms;
    }

    // Certified v2 cohort capture: only dispatch turns stamped at
    // or after the cutoff count (an untimestamped turn cannot be
    // proven inside the cohort window).
    if ms.is_some_and(|t| t >= cutoff_ms) {
        agg.v2_turns += 1;
        agg.v2_prompt_tokens += p;
        agg.v2_cached_tokens += cached.unwrap_or(0);
        agg.v2_completion_tokens += comp;
        if let (Some(t), true) = (ep_ms, p > 0) {
            agg.v2_engine_prompt_tokens += p;
            agg.v2_engine_prompt_ms += t;
        }
        if let (Some(n), Some(t)) = (ed, ed_ms.filter(|x| x.is_finite() && *x > 0.0)) {
            agg.v2_engine_decode_tokens += n;
            agg.v2_engine_decode_ms += t;
            if n >= V2_DECODE_P95_MIN_TOKENS {
                agg.v2_decode_rates.push(n as f64 / (t / 1000.0));
            }
        }
        if let Some(t) = ttft_ms.filter(|x| x.is_finite() && *x > 0.0) {
            agg.v2_ttfts.push(t);
        }
    }

    if let Some(day) = day {
        let ev_day = agg.events_by_day.entry(day).or_default();
        ev_day.turns += 1;
        ev_day.prompt_tokens += p;
        if let Some(c) = cached {
            ev_day.cached_tokens += c;
            ev_day.cache_eligible_prompt_tokens += p;
        }
        ev_day.completion_tokens += comp;
        ev_day.reasoning_tokens += reasoning.unwrap_or(0);
    }
}

/// Normalize a ledger `timestamp` into integer epoch milliseconds (UTC).
///
/// The canonical ledger stamps every event with an RFC-3339 UTC string
/// (`YYYY-MM-DDTHH:MM:SS.mmmZ`, as produced by [`iso_from_ms`]). This parses
/// that grammar directly via [`chrono::DateTime::parse_from_rfc3339`]. A JSON
/// number is also accepted (epoch milliseconds directly). Anything else — a
/// missing timestamp, an unrecognized suffix, or malformed text — yields
/// `None`; the event still counts but carries no timestamp for windowing.
pub(super) fn parse_timestamp_str(s: &str) -> Option<i128> {
    let s = s.trim();
    if s.ends_with("ms") || s.parse::<i64>().is_ok() {
        return None;
    }
    chrono::DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|dt| dt.timestamp_millis() as i128)
}

fn parse_timestamp_ms_from_raw(ts: Option<&RawTimestamp>) -> Option<i128> {
    match ts {
        Some(RawTimestamp::Num(n)) => Some(*n as i128),
        Some(RawTimestamp::Str(s)) => parse_timestamp_str(s),
        _ => None,
    }
}

pub(super) fn get_file_meta(p: &Path) -> Option<(u64, u64)> {
    let meta = fs::metadata(p).ok()?;
    let size = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    Some((size, mtime))
}

/// The ledger bytes that validate a cached projection: `(size, mtime)` of the
/// ledger file actually on disk (plain or compressed). The projection cache
/// keys on exactly this pair, so a session archived between two derivations
/// can never serve a stale cached aggregate.
pub(super) fn ledger_identity(dir: &Path) -> Option<(u64, u64)> {
    let path = session_ledger_path(dir)?;
    get_file_meta(&path)
}

pub(super) type SessionParseResult = (PathBuf, Option<(u64, u64)>, SessionAgg);

pub(super) fn parse_chunk_of_sessions(paths: &[PathBuf]) -> Vec<SessionParseResult> {
    let mut results = Vec::with_capacity(paths.len());
    for path in paths {
        if !path.is_dir() {
            continue;
        }
        let meta = ledger_identity(path);
        let Some(raw) = events::read_session_ledger(path) else {
            continue;
        };
        if let Some(agg) = parse_session_events(&raw, None) {
            results.push((path.clone(), meta, agg));
        }
    }
    results
}

/// Record a freshly parsed session projection in the cache and flag the
/// cache dirty. Shared by the single-threaded and chunked rollup paths.
pub(super) fn cache_session_projection(
    name: &str,
    meta: Option<(u64, u64)>,
    agg: &SessionAgg,
    cache_sessions: &mut BTreeMap<String, CachedSession>,
    cache_dirty: &mut bool,
) {
    if let Some((size, mtime)) = meta {
        cache_sessions.insert(
            name.to_string(),
            CachedSession {
                mtime_ms: mtime,
                file_size: size,
                is_final: agg.is_final,
                agg: agg.clone(),
            },
        );
        *cache_dirty = true;
    }
}

/// Fold one session aggregate into `rollup`, honoring the `--since`
/// window: a session wholly at/after the cutoff folds as-is; one wholly
/// before it is skipped; a straddling session is re-parsed from its
/// ledger with the cutoff applied per event. Shared by the
/// single-threaded and chunked rollup paths so the window semantics
/// exist in exactly one place.
pub(super) fn fold_session_with_window(
    dir: &Path,
    agg: &SessionAgg,
    opts: &StatsOptions,
    rollup: &mut SessionRollup,
) {
    if let Some(cutoff) = opts.since_ms {
        match (agg.first_ms, agg.last_ms) {
            (Some(f), _) if f >= cutoff => add_session_to_rollup(rollup, agg, opts),
            (Some(_), Some(l)) if l < cutoff => {}
            (Some(_), Some(_)) => {
                let Some(raw) = events::read_session_ledger(dir) else {
                    return;
                };
                if let Some(filtered) = parse_session_events(&raw, opts.since_ms) {
                    add_session_to_rollup(rollup, &filtered, opts);
                }
            }
            _ => {}
        }
    } else {
        add_session_to_rollup(rollup, agg, opts);
    }
}

pub(super) fn process_session_dirs_and_update(
    paths: &[PathBuf],
    opts: &StatsOptions,
    cache_sessions: &mut BTreeMap<String, CachedSession>,
    cache_dirty: &mut bool,
) -> SessionRollup {
    let mut rollup = SessionRollup::default();
    let results = parse_chunk_of_sessions(paths);
    for (dir, meta, agg) in results {
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        // A session archived mid-walk keeps its identity on the on-disk
        // (possibly compressed) ledger; re-reading it before caching prevents
        // a later run from serving the stale plain-ledger projection.
        let meta = meta.or_else(|| ledger_identity(&dir));
        cache_session_projection(&name, meta, &agg, cache_sessions, cache_dirty);
        fold_session_with_window(&dir, &agg, opts, &mut rollup);
    }
    rollup
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Single canonical schema (no backward-compatibility fallbacks) ---

    /// A canonical `dispatch` ledger: snake_case `metrics`, `name`/`is_error`
    /// on tool results, a `final` terminal carrying `duration_ms`, and
    /// RFC-3339 timestamps throughout.
    const CANONICAL_LEDGER: &str = concat!(
        "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-01T12:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":400,\"completion_tokens\":200,\"reasoning_tokens\":50}}\n",
        "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":true,\"timestamp\":\"2026-10-01T12:00:01.000Z\"}\n",
        "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":1000,\"timestamp\":\"2026-10-01T12:00:02.000Z\"}\n",
    );

    /// Normalize an RFC-3339 stamp into epoch millis for horizon assertions
    /// (mirrors `parse_timestamp_str`).
    fn stamp_ms(s: &str) -> i128 {
        chrono::DateTime::parse_from_rfc3339(s)
            .unwrap()
            .timestamp_millis() as i128
    }

    #[test]
    fn parse_canonical_dispatch_ledger() {
        let agg = parse_session_events(CANONICAL_LEDGER, None).expect("canonical ledger parses");
        assert_eq!(agg.turns, 1);
        assert_eq!(agg.prompt_tokens, 1000);
        assert_eq!(agg.cached_tokens, 400);
        assert_eq!(agg.completion_tokens, 200);
        assert_eq!(agg.reasoning_tokens, 50);
        assert_eq!(agg.tool_calls, 1);
        assert_eq!(agg.tool_errors, 1);
        assert_eq!(agg.tool_calls_by_name.get("bash"), Some(&1));
        assert_eq!(agg.tool_errors_by_name.get("bash"), Some(&1));
        assert_eq!(agg.duration_ms, Some(1000));
        // The RFC-3339 horizon normalizes to integer epoch milliseconds.
        assert_eq!(agg.first_ms, Some(stamp_ms("2026-10-01T12:00:00.000Z")));
        assert_eq!(agg.last_ms, Some(stamp_ms("2026-10-01T12:00:02.000Z")));
        assert!(agg.first_ms.unwrap() < agg.last_ms.unwrap());
    }

    /// Velocity is engine-reported only: client `ttft_ms` / `total_ms` are
    /// ignored, cache counts are never synthesized, and a turn without engine
    /// timings contributes zero to the engine accumulators.
    #[test]
    fn engine_timings_are_the_only_velocity_source() {
        let ledger = concat!(
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-01T12:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":400,\"completion_tokens\":200,\"ttft_ms\":9000.0,\"total_ms\":9500.0}}\n",
            "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-10-01T12:00:01.000Z\",\"metrics\":{\"prompt_tokens\":2000,\"cached_tokens\":1500,\"completion_tokens\":300,\"engine_prompt_tokens\":500,\"engine_prompt_ms\":250.0,\"engine_decode_tokens\":300,\"engine_decode_ms\":6000.0}}\n",
            "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":1000,\"timestamp\":\"2026-10-01T12:00:02.000Z\"}\n",
        );
        let agg = parse_session_events(ledger, None).expect("ledger parses");
        assert_eq!(agg.turns, 2);
        // Client timing is not aggregated anywhere.
        assert_eq!(agg.engine_prompt_tokens, 2000);
        assert_eq!(agg.engine_prompt_ms, 250.0);
        assert_eq!(agg.engine_prompt_turns, 1);
        assert_eq!(agg.engine_decode_tokens, 300);
        assert_eq!(agg.engine_decode_ms, 6000.0);
        assert_eq!(agg.cached_tokens, 1900);
    }

    /// A turn that reports no cache count contributes nothing; cache hits
    /// are never synthesized from heuristics.
    #[test]
    fn cache_counts_are_never_synthesized() {
        let ledger = concat!(
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-01T12:00:00.000Z\",\"metrics\":{\"prompt_tokens\":200000}}\n",
            "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-10-01T12:00:01.000Z\",\"metrics\":{\"prompt_tokens\":210000}}\n",
            "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":1000,\"timestamp\":\"2026-10-01T12:00:02.000Z\"}\n",
        );
        let agg = parse_session_events(ledger, None).expect("ledger parses");
        assert_eq!(agg.cached_tokens, 0);
        assert_eq!(agg.cache_eligible_prompt_tokens, 0);
    }

    /// Certified v2 cohort capture: only dispatch turns stamped at or after
    /// `V2_ENGINE_CUTOFF` (2026-12-11T04:28:35Z, the finalized current-config
    /// timestamp) contribute to the `v2_*` accumulators. An untimestamped
    /// dispatch can never enter the cohort.
    #[test]
    fn v2_cohort_captures_only_post_cutoff_dispatches() {
        let ledger = concat!(
            // Pre-cutoff: excluded from the cohort (but still lifetime).
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-11T04:28:34.999Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":900,\"completion_tokens\":100,\"engine_prompt_tokens\":100,\"engine_prompt_ms\":10.0,\"engine_decode_tokens\":500,\"engine_decode_ms\":1000.0}}\n",
            // Post-cutoff, with engine timings and TTFT.
            "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-12-11T04:28:35.000Z\",\"metrics\":{\"prompt_tokens\":2000,\"cached_tokens\":1800,\"completion_tokens\":200,\"engine_prompt_tokens\":200,\"engine_prompt_ms\":100.0,\"engine_decode_tokens\":1000,\"engine_decode_ms\":5000.0,\"ttft_ms\":100.0}}\n",
            // Post-cutoff but a tiny decode request: counted, yet excluded
            // from the per-request decode-rate samples (< 64 tokens).
            "{\"type\":\"dispatch\",\"turn\":3,\"timestamp\":\"2026-12-11T06:00:00.000Z\",\"metrics\":{\"prompt_tokens\":100,\"cached_tokens\":0,\"completion_tokens\":30,\"engine_prompt_tokens\":100,\"engine_prompt_ms\":10.0,\"engine_decode_tokens\":30,\"engine_decode_ms\":300.0,\"ttft_ms\":300.0}}\n",
            // Post-cutoff but untimestamped engine block on an untimestamped
            // turn: cannot enter the cohort window.
            "{\"type\":\"dispatch\",\"turn\":4,\"metrics\":{\"prompt_tokens\":777,\"engine_decode_tokens\":999,\"engine_decode_ms\":100.0}}\n",
        );
        let agg = parse_session_events(ledger, None).expect("ledger parses");
        // Lifetime accumulators keep every turn.
        assert_eq!(agg.turns, 4);
        assert_eq!(agg.engine_decode_tokens, 500 + 1000 + 30 + 999);
        // Cohort: only turns 2 and 3.
        assert_eq!(agg.v2_turns, 2);
        assert_eq!(agg.v2_prompt_tokens, 2100);
        assert_eq!(agg.v2_cached_tokens, 1800);
        assert_eq!(agg.v2_completion_tokens, 230);
        assert_eq!(agg.v2_engine_prompt_tokens, 2100);
        assert_eq!(agg.v2_engine_prompt_ms, 110.0);
        assert_eq!(agg.v2_engine_decode_tokens, 1030);
        assert_eq!(agg.v2_engine_decode_ms, 5300.0);
        // Only the 1000-token request qualifies for the rate sample (>= 64).
        assert_eq!(agg.v2_decode_rates.len(), 1);
        assert!((agg.v2_decode_rates[0] - 200.0).abs() < 1e-9);
        assert_eq!(agg.v2_ttfts, vec![100.0, 300.0]);
    }

    /// Per-turn `turn_ms` and per-tool `duration_ms` are additive: the
    /// session sums each turn's wall clock and each tool's wall clock exactly
    /// as recorded, and a retry dispatch replaces (never adds to) its turn's
    /// token usage.
    #[test]
    fn turn_and_tool_durations_are_exact_and_additive() {
        let ledger = concat!(
            "{\"type\":\"dispatch\",\"turn\":1,\"turn_ms\":120,\"timestamp\":\"2026-10-01T12:00:00.000Z\",\"metrics\":{\"prompt_tokens\":100,\"completion_tokens\":50}}\n",
            "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"read_file\",\"duration_ms\":30,\"is_error\":false,\"timestamp\":\"2026-10-01T12:00:00.100Z\"}\n",
            "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"duration_ms\":70,\"is_error\":false,\"timestamp\":\"2026-10-01T12:00:00.200Z\"}\n",
            // Discarded pre-retry dispatch for turn 2, replaced by the retry.
            "{\"type\":\"dispatch\",\"turn\":2,\"turn_ms\":999,\"timestamp\":\"2026-10-01T12:00:01.000Z\",\"metrics\":{\"prompt_tokens\":9999,\"completion_tokens\":9999}}\n",
            "{\"type\":\"dispatch\",\"turn\":2,\"turn_ms\":80,\"retry\":true,\"timestamp\":\"2026-10-01T12:00:02.000Z\",\"metrics\":{\"prompt_tokens\":200,\"completion_tokens\":100}}\n",
            "{\"type\":\"tool_result\",\"turn\":2,\"name\":\"edit_file\",\"duration_ms\":40,\"is_error\":false,\"timestamp\":\"2026-10-01T12:00:02.100Z\"}\n",
            "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":500,\"timestamp\":\"2026-10-01T12:00:03.000Z\"}\n",
        );
        let agg = parse_session_events(ledger, None).expect("ledger parses");
        // Two distinct turns: the retry replaced turn 2's discarded dispatch.
        assert_eq!(agg.turns, 2);
        assert_eq!(agg.prompt_tokens, 300);
        assert_eq!(agg.completion_tokens, 150);
        // Additive per-turn wall clock: 120 + 80, never the discarded 999.
        assert_eq!(agg.turn_ms_sum, 200);
        // Additive per-tool wall clock: 30 + 70 + 40.
        assert_eq!(agg.tool_ms_sum, 140);
        assert_eq!(agg.tool_calls, 3);
        assert_eq!(agg.duration_ms, Some(500));
    }

    /// Warm re-dispatch safety: each `session_start` opens a new dispatch
    /// epoch, so the same turn ordinals in a later epoch never collapse into
    /// the earlier epoch's turns, while a retry inside one epoch still
    /// replaces its turn's discarded dispatch.
    #[test]
    fn warm_dispatch_epochs_never_collapse_turns() {
        let ledger = concat!(
            // Epoch 1: turns 1 and 2.
            "{\"type\":\"session_start\",\"timestamp\":\"2026-10-01T12:00:00.000Z\"}\n",
            "{\"type\":\"dispatch\",\"turn\":1,\"turn_ms\":10,\"timestamp\":\"2026-10-01T12:00:01.000Z\",\"metrics\":{\"prompt_tokens\":100,\"completion_tokens\":10}}\n",
            "{\"type\":\"dispatch\",\"turn\":2,\"turn_ms\":20,\"timestamp\":\"2026-10-01T12:00:02.000Z\",\"metrics\":{\"prompt_tokens\":200,\"completion_tokens\":20}}\n",
            // Epoch 2 (warm re-dispatch): turns 1 and 2 again, plus a retry of
            // turn 1 whose discarded first dispatch must be replaced.
            "{\"type\":\"session_start\",\"timestamp\":\"2026-10-01T13:00:00.000Z\"}\n",
            "{\"type\":\"dispatch\",\"turn\":1,\"turn_ms\":30,\"timestamp\":\"2026-10-01T13:00:01.000Z\",\"metrics\":{\"prompt_tokens\":999,\"completion_tokens\":999}}\n",
            "{\"type\":\"dispatch\",\"turn\":1,\"turn_ms\":31,\"retry\":true,\"timestamp\":\"2026-10-01T13:00:02.000Z\",\"metrics\":{\"prompt_tokens\":300,\"completion_tokens\":30}}\n",
            "{\"type\":\"dispatch\",\"turn\":2,\"turn_ms\":40,\"timestamp\":\"2026-10-01T13:00:03.000Z\",\"metrics\":{\"prompt_tokens\":400,\"completion_tokens\":40}}\n",
            "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":500,\"timestamp\":\"2026-10-01T13:00:04.000Z\"}\n",
        );
        let agg = parse_session_events(ledger, None).expect("ledger parses");
        // Four unique (epoch, turn) slots: epoch 1 turns 1–2 and epoch 2
        // turns 1–2; the epoch-2 turn-1 retry replaced its discarded twin.
        assert_eq!(agg.turns, 4);
        assert_eq!(agg.prompt_tokens, 100 + 200 + 300 + 400);
        assert_eq!(agg.completion_tokens, 10 + 20 + 30 + 40);
        assert_eq!(agg.turn_ms_sum, 10 + 20 + 31 + 40);
    }

    /// `utc_day` renders an epoch-millis instant as its UTC civil date,
    /// independent of the local timezone. The epoch values are produced by
    /// the independent `stamp_ms` parser, so this is a cross-check that the
    /// civil-date formatting agrees with the RFC-3339 parsing.
    #[test]
    fn utc_day_renders_utc_civil_date() {
        let d1 = stamp_ms("2026-09-05T00:30:00.000Z");
        let d2 = stamp_ms("2026-09-06T23:15:00.000Z");
        assert_eq!(utc_day(d1), "2026-09-05");
        assert_eq!(utc_day(d2), "2026-09-06");
        // Epoch 0 → 1970-01-01.
        assert_eq!(utc_day(0), "1970-01-01");
    }

    /// The cloud-cache TTL split compares each turn against the PREVIOUS
    /// dispatch stamp: a read within five minutes of its predecessor is a
    /// cache read, a read after a >300 s gap is a cache write. Both buckets
    /// stay disjoint and their sum equals the cached tokens.
    #[test]
    fn cloud_cache_ttl_split_distinguishes_reads_from_writes() {
        let ledger = concat!(
            // Turn 1: first cached turn — no predecessor, billed as a write.
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-01T12:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":400}}\n",
            // Turn 2: 60 s later — inside the TTL, a cache read.
            "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-10-01T12:01:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":300}}\n",
            // Turn 3: 10 minutes later — past the TTL, a cache write.
            "{\"type\":\"dispatch\",\"turn\":3,\"timestamp\":\"2026-10-01T12:11:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":200}}\n",
            // Turn 4: 30 s later — inside the TTL again, a cache read.
            "{\"type\":\"dispatch\",\"turn\":4,\"timestamp\":\"2026-10-01T12:11:30.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":100}}\n",
        );
        let agg = parse_session_events(ledger, None).expect("ledger parses");
        // 400 (write) + 200 (write) = 600 written; 300 + 100 = 400 read.
        assert_eq!(agg.cloud_cache_write_tokens, 600);
        assert_eq!(agg.cloud_cache_read_tokens, 400);
        // The buckets are disjoint and cover every cached token exactly.
        assert_eq!(
            agg.cloud_cache_read_tokens + agg.cloud_cache_write_tokens,
            agg.cached_tokens
        );
        assert!(
            agg.cloud_cache_write_tokens > 0,
            "the write bucket must never be permanently zero"
        );
    }
}
