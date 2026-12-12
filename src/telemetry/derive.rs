//! Parse a single session's `events.jsonl` ledger into per-session
//! aggregates, and fan that parse out across the session directories in
//! parallel chunks (the read-only projection half of the derivation).
//!
//! The parser reads the **canonical** schema only; malformed lines are
//! skipped silently (derivation, not authority).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
#[cfg(test)]
use serde_json::Value;

use super::rollup::{CachedSession, SessionRollup, add_session_to_rollup};
use super::{StatsOptions, V2_DECODE_P95_MIN_TOKENS, V2_ENGINE_CUTOFF};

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
    /// Earliest event timestamp as epoch milliseconds (UTC-normalized).
    pub(super) first_ms: Option<i128>,
    /// Latest event timestamp as epoch milliseconds (UTC-normalized).
    pub(super) last_ms: Option<i128>,
    /// Per-UTC-day event aggregates (civil date `YYYY-MM-DD` → events).
    pub(super) events_by_day: BTreeMap<String, DayEvents>,
    #[serde(default)]
    pub(super) is_final: bool,
    /// Fresh prompt tokens the engine evaluated (cache misses), summed over
    /// turns that reported engine timings.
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
    /// Engine-fresh (uncached) prompt tokens on certified v2 turns.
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
    metrics: Option<FastMetrics>,
    usage: Option<FastUsage>,
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cached_prompt_tokens: Option<u64>,
    cache_read_tokens: Option<u64>,
    prompt_tokens_details: Option<FastPromptDetails>,
    engine_prompt_tokens: Option<u64>,
    engine_prompt_ms: Option<f64>,
    engine_decode_tokens: Option<u64>,
    engine_decode_ms: Option<f64>,
    ttft_ms: Option<f64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawTimestamp<'a> {
    #[serde(borrow)]
    Str(&'a str),
    Num(i64),
}

#[derive(Deserialize)]
struct FastUsage {
    prompt_tokens_details: Option<FastPromptDetails>,
}

#[derive(Deserialize)]
struct FastMetrics {
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cached_prompt_tokens: Option<u64>,
    cache_read_tokens: Option<u64>,
    prompt_tokens_details: Option<FastPromptDetails>,
    usage: Option<FastUsage>,
    engine_prompt_tokens: Option<u64>,
    engine_prompt_ms: Option<f64>,
    engine_decode_tokens: Option<u64>,
    engine_decode_ms: Option<f64>,
    ttft_ms: Option<f64>,
}

#[derive(Deserialize)]
struct FastPromptDetails {
    cached_tokens: Option<u64>,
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
        if let Some(m) = &self.metrics {
            (
                m.engine_prompt_tokens,
                m.engine_prompt_ms,
                m.engine_decode_tokens,
                m.engine_decode_ms,
                m.ttft_ms,
            )
        } else {
            (
                self.engine_prompt_tokens,
                self.engine_prompt_ms,
                self.engine_decode_tokens,
                self.engine_decode_ms,
                self.ttft_ms,
            )
        }
    }

    fn tokens(&self) -> (Option<u64>, Option<u64>, Option<u64>, Option<u64>) {
        if let Some(m) = &self.metrics {
            let prompt = m.prompt_tokens;
            let cached = m
                .cached_tokens
                .or(m.cache_read_input_tokens)
                .or(m.cached_prompt_tokens)
                .or(m.cache_read_tokens)
                .or_else(|| {
                    m.prompt_tokens_details
                        .as_ref()
                        .and_then(|d| d.cached_tokens)
                })
                .or_else(|| {
                    m.usage
                        .as_ref()
                        .and_then(|u| u.prompt_tokens_details.as_ref())
                        .and_then(|d| d.cached_tokens)
                });
            let completion = m.completion_tokens;
            let reasoning = m.reasoning_tokens;
            (prompt, cached, completion, reasoning)
        } else {
            let prompt = self.prompt_tokens;
            let cached = self
                .cached_tokens
                .or(self.cache_read_input_tokens)
                .or(self.cached_prompt_tokens)
                .or(self.cache_read_tokens)
                .or_else(|| {
                    self.prompt_tokens_details
                        .as_ref()
                        .and_then(|d| d.cached_tokens)
                })
                .or_else(|| {
                    self.usage
                        .as_ref()
                        .and_then(|u| u.prompt_tokens_details.as_ref())
                        .and_then(|d| d.cached_tokens)
                });
            let completion = self.completion_tokens;
            let reasoning = self.reasoning_tokens;
            (prompt, cached, completion, reasoning)
        }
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
/// than promoting pre-cutoff turns.
fn v2_cutoff_ms() -> i128 {
    chrono::DateTime::parse_from_rfc3339(V2_ENGINE_CUTOFF)
        .map(|dt| dt.timestamp_millis() as i128)
        .unwrap_or(i128::MAX)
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
    let cutoff_ms = v2_cutoff_ms();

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
            Some("dispatch") => {
                agg.turns += 1;
                let (prompt, cached, completion, reasoning) = ev.tokens();
                let p = prompt.unwrap_or(0);
                let comp = completion.unwrap_or(0);
                agg.prompt_tokens += p;
                // Cache counts are evidence, not inference: only tokens the
                // engine explicitly reported as reused are counted.
                if let Some(c) = cached {
                    agg.cached_tokens += c;
                    agg.cache_eligible_prompt_tokens += p;
                    // Cloud prompt caches expire after five minutes. Only
                    // reads whose previous turn lands inside that window can
                    // be billed at the cache-read rate; the rest would need a
                    // fresh write at 1.25x.
                    let within_ttl = last_dispatch_ms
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

                if let Some(now) = ms {
                    last_dispatch_ms = Some(now);
                }
                let (ep, ep_ms, ed, ed_ms, ttft_ms) = ev.engine();
                // Tokens and time must arrive together: a duration without a
                // token count would poison the token-weighted rate.
                if let (Some(n), Some(ms)) = (ep, ep_ms.filter(|x| x.is_finite() && *x > 0.0)) {
                    agg.engine_prompt_tokens += n;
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
                    if let (Some(n), Some(t)) = (ep, ep_ms.filter(|x| x.is_finite() && *x > 0.0)) {
                        agg.v2_engine_prompt_tokens += n;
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
            Some("tool_result") => {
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

    any.then_some(agg)
}

/// Normalize a ledger `timestamp` into integer epoch milliseconds (UTC).
///
/// The canonical ledger stamps every event with an RFC-3339 UTC string
/// (`YYYY-MM-DDTHH:MM:SS.mmmZ`, as produced by [`iso_from_ms`]). This parses
/// that grammar directly via [`chrono::DateTime::parse_from_rfc3339`] and
/// returns the epoch-millis value (the single order used for the active
/// horizon and the `--since` window). A JSON number is also accepted (epoch
/// milliseconds directly). Anything else — a missing timestamp, a bare integer
/// string, an unrecognized suffix, or malformed text — yields `None`; the event
/// still counts but carries no timestamp for windowing.
#[cfg(test)]
pub(super) fn parse_timestamp_ms(v: &Value) -> Option<i128> {
    match v {
        Value::Number(n) => n.as_i64().map(|x| x as i128),
        Value::String(s) => parse_timestamp_str(s),
        _ => None,
    }
}

fn parse_timestamp_str(s: &str) -> Option<i128> {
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

pub(super) type SessionParseResult = (PathBuf, Option<(u64, u64)>, SessionAgg);

pub(super) fn parse_chunk_of_sessions(paths: &[PathBuf]) -> Vec<SessionParseResult> {
    let mut results = Vec::with_capacity(paths.len());
    for path in paths {
        if !path.is_dir() {
            continue;
        }
        let events_path = path.join("events.jsonl");
        let meta = get_file_meta(&events_path);
        let Ok(raw) = fs::read_to_string(&events_path) else {
            continue;
        };
        if let Some(agg) = parse_session_events(&raw, None) {
            results.push((path.clone(), meta, agg));
        }
    }
    results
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
        if let Some((size, mtime)) = meta {
            cache_sessions.insert(
                name,
                CachedSession {
                    mtime_ms: mtime,
                    file_size: size,
                    is_final: agg.is_final,
                    agg: agg.clone(),
                },
            );
            *cache_dirty = true;
        }
        if let Some(cutoff) = opts.since_ms {
            match (agg.first_ms, agg.last_ms) {
                (Some(f), _) if f >= cutoff => {
                    add_session_to_rollup(&mut rollup, &agg, opts);
                }
                (Some(_), Some(l)) if l < cutoff => {}
                (Some(_), Some(_)) => {
                    let events_path = dir.join("events.jsonl");
                    if let Some(filtered) = fs::read_to_string(events_path)
                        .ok()
                        .and_then(|raw| parse_session_events(&raw, opts.since_ms))
                    {
                        add_session_to_rollup(&mut rollup, &filtered, opts);
                    }
                }
                _ => {}
            }
        } else {
            add_session_to_rollup(&mut rollup, &agg, opts);
        }
    }
    rollup
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // --- Single canonical schema (no backward-compatibility fallbacks) ---

    /// A canonical `dispatch` ledger: snake_case `metrics`, `name`/`is_error`
    /// on tool results, a `final` terminal carrying `duration_ms`, and
    /// RFC-3339 timestamps throughout.
    const CANONICAL_LEDGER: &str = concat!(
        "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-01T12:00:00.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":400,\"completion_tokens\":200,\"reasoning_tokens\":50}}\n",
        "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\",\"is_error\":true,\"timestamp\":\"2026-10-01T12:00:01.000Z\"}\n",
        "{\"type\":\"final\",\"status\":\"completed\",\"duration_ms\":1000,\"timestamp\":\"2026-10-01T12:00:02.000Z\"}\n",
    );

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
        assert_eq!(
            agg.first_ms,
            Some(parse_timestamp_ms(&json!("2026-10-01T12:00:00.000Z")).unwrap())
        );
        assert_eq!(
            agg.last_ms,
            Some(parse_timestamp_ms(&json!("2026-10-01T12:00:02.000Z")).unwrap())
        );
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
        assert_eq!(agg.engine_prompt_tokens, 500);
        assert_eq!(agg.engine_prompt_ms, 250.0);
        assert_eq!(agg.engine_prompt_turns, 1);
        assert_eq!(agg.engine_decode_tokens, 300);
        assert_eq!(agg.engine_decode_ms, 6000.0);
        assert_eq!(agg.cached_tokens, 1900);
    }

    /// A turn that reports no cache count contributes nothing; the old
    /// previous-prompt / 0.939 heuristics no longer fabricate hits.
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

    /// Regression guard: a ledger carrying non-canonical schema spellings
    /// (`assistant_message` turns, `toolName`/`isError` tool fields,
    /// `session_end` terminal, and `…ms` epoch-string timestamps) is
    /// read as an empty session — only canonical schema fields are parsed.
    const LEGACY_LEDGER: &str = concat!(
        "{\"timestamp\":\"1791000000000ms\",\"type\":\"assistant_message\",\"metrics\":{\"promptTokens\":60000,\"completionTokens\":20000,\"reasoningTokens\":5000}}\n",
        "{\"timestamp\":\"1791000000100ms\",\"type\":\"tool_result\",\"toolName\":\"bash\",\"isError\":false}\n",
        "{\"timestamp\":\"1791000000200ms\",\"type\":\"session_end\",\"status\":\"completed\",\"durationMs\":1000}\n",
    );

    #[test]
    fn legacy_spellings_are_no_longer_recognized() {
        let agg = parse_session_events(LEGACY_LEDGER, None).expect("ledger is well-formed JSON");
        // No canonical `dispatch` → zero turns (the `assistant_message` is
        // ignored, not matched).
        assert_eq!(agg.turns, 0);
        assert_eq!(agg.prompt_tokens, 0);
        // No canonical `name`/`is_error` → the `tool_result` is ignored.
        assert_eq!(agg.tool_calls, 0);
        assert_eq!(agg.tool_errors, 0);
        // No canonical `final`/`duration_ms` → no duration.
        assert_eq!(agg.duration_ms, None);
        // The `…ms` epoch-string timestamps are not RFC-3339 → no horizon.
        assert_eq!(agg.first_ms, None);
        assert_eq!(agg.last_ms, None);
    }

    /// `parse_timestamp_ms` reads RFC-3339 (and a JSON epoch-millis number)
    /// and returns `None` for every other shape.
    #[test]
    fn parse_timestamp_ms_reads_rfc3339_only() {
        // RFC-3339 with Z (verified against `date -u` / `python3`).
        assert_eq!(
            parse_timestamp_ms(&json!("2026-09-05T03:58:07.228Z")),
            Some(1_788_580_687_228)
        );
        // JSON number (epoch millis) is still accepted.
        assert_eq!(
            parse_timestamp_ms(&json!(1_791_000_000_000i64)),
            Some(1_791_000_000_000)
        );
        // Epoch-millis string with `ms` suffix → rejected.
        assert_eq!(parse_timestamp_ms(&json!("1791000000000ms")), None);
        // Bare integer string (interpreted as epoch millis) → rejected.
        assert_eq!(parse_timestamp_ms(&json!("1791000000000")), None);
        // RFC-3339 without a timezone → rejected.
        assert_eq!(parse_timestamp_ms(&json!("2026-09-05T03:58:07")), None);
        // Not a date at all → rejected.
        assert_eq!(parse_timestamp_ms(&json!("not a date")), None);
        assert_eq!(parse_timestamp_ms(&json!(null)), None);
        assert_eq!(parse_timestamp_ms(&json!(true)), None);
    }

    /// Certified v2 cohort capture: only dispatch turns stamped at or after
    /// `V2_ENGINE_CUTOFF` (2026-12-05T00:00:00Z) contribute to the `v2_*`
    /// accumulators. An untimestamped dispatch can never enter the cohort.
    #[test]
    fn v2_cohort_captures_only_post_cutoff_dispatches() {
        let ledger = concat!(
            // Pre-cutoff: excluded from the cohort (but still lifetime).
            "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-12-04T23:59:59.000Z\",\"metrics\":{\"prompt_tokens\":1000,\"cached_tokens\":900,\"completion_tokens\":100,\"engine_prompt_tokens\":100,\"engine_prompt_ms\":10.0,\"engine_decode_tokens\":500,\"engine_decode_ms\":1000.0}}\n",
            // Post-cutoff, with engine timings and TTFT.
            "{\"type\":\"dispatch\",\"turn\":2,\"timestamp\":\"2026-12-05T00:00:00.000Z\",\"metrics\":{\"prompt_tokens\":2000,\"cached_tokens\":1800,\"completion_tokens\":200,\"engine_prompt_tokens\":200,\"engine_prompt_ms\":100.0,\"engine_decode_tokens\":1000,\"engine_decode_ms\":5000.0,\"ttft_ms\":100.0}}\n",
            // Post-cutoff but a tiny decode request: counted, yet excluded
            // from the per-request decode-rate samples (< 64 tokens).
            "{\"type\":\"dispatch\",\"turn\":3,\"timestamp\":\"2026-12-06T12:00:00.000Z\",\"metrics\":{\"prompt_tokens\":100,\"cached_tokens\":0,\"completion_tokens\":30,\"engine_prompt_tokens\":100,\"engine_prompt_ms\":10.0,\"engine_decode_tokens\":30,\"engine_decode_ms\":300.0,\"ttft_ms\":300.0}}\n",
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
        assert_eq!(agg.v2_engine_prompt_tokens, 300);
        assert_eq!(agg.v2_engine_prompt_ms, 110.0);
        assert_eq!(agg.v2_engine_decode_tokens, 1030);
        assert_eq!(agg.v2_engine_decode_ms, 5300.0);
        // Only the 1000-token request qualifies for the rate sample (>= 64).
        assert_eq!(agg.v2_decode_rates.len(), 1);
        assert!((agg.v2_decode_rates[0] - 200.0).abs() < 1e-9);
        assert_eq!(agg.v2_ttfts, vec![100.0, 300.0]);
    }

    /// `utc_day` renders an epoch-millis instant as its UTC civil date,
    /// independent of the local timezone. The epoch values are produced by
    /// the independent `parse_timestamp_ms` parser, so this is a cross-check
    /// that the civil-date formatting agrees with the RFC-3339 parsing.
    #[test]
    fn utc_day_renders_utc_civil_date() {
        let d1 = parse_timestamp_ms(&json!("2026-09-05T00:30:00.000Z")).unwrap();
        let d2 = parse_timestamp_ms(&json!("2026-09-06T23:15:00.000Z")).unwrap();
        assert_eq!(utc_day(d1), "2026-09-05");
        assert_eq!(utc_day(d2), "2026-09-06");
        // Epoch 0 → 1970-01-01.
        assert_eq!(utc_day(0), "1970-01-01");
    }
}
