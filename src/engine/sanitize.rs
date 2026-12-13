//! Text stream sanitization, SSE line parsing, and runaway-repetition circuit breaker.
//!
//! Provides shared SSE `data:` line framing — including multi-line `data:`
//! concatenation per the SSE spec — and stateful runaway-repetition detection
//! across streamed LLM deltas, combining single-character thresholding with
//! linear-time Z-algorithm periodicity scanning over arbitrary pattern
//! lengths.

/// Parsed representation of one SSE event dispatched by the [`SseFrameParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum SseLine {
    /// End-of-stream sentinel (`data: [DONE]`).
    Done,
    /// Decoded JSON frame assembled from one or more `data:` lines.
    Json(serde_json::Value),
    /// A complete `data:` block whose payload failed JSON decoding.
    Malformed(String),
}

/// Incremental SSE line parser with multi-line `data:` concatenation.
///
/// The SSE wire format lets one event's payload span several `data:` lines;
/// they are joined with newlines and the block dispatches when a non-`data`
/// line (the blank event separator, a comment, or an event-name field) ends
/// it. `data: [DONE]` dispatches the sentinel immediately. Any non-`data`
/// line with no block in progress is silently ignored.
pub struct SseFrameParser {
    /// `data:` payload lines of the block currently in progress.
    pending: Vec<String>,
}

impl Default for SseFrameParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SseFrameParser {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Feed one input line (the trailing newline may be included) and return
    /// the events it completes, in wire order. A single line can complete
    /// several events: `data: [DONE]` first flushes a buffered non-sentinel
    /// block, then emits the sentinel.
    pub fn feed(&mut self, line: &str) -> Vec<SseLine> {
        let mut out = Vec::new();
        let trimmed = line.trim_end_matches(['\r', '\n']);
        match trimmed.strip_prefix("data:") {
            Some(raw) => {
                let payload = raw.trim_start();
                if payload.is_empty() {
                    // An empty `data:` line joins the block as an empty line.
                    self.pending.push(String::new());
                } else if payload == "[DONE]" {
                    // The sentinel terminates the event: flush any buffered
                    // block first, then the sentinel itself.
                    self.flush_block(&mut out);
                    out.push(SseLine::Done);
                } else {
                    self.pending.push(payload.to_string());
                }
            }
            None => {
                // A non-`data:` line (blank separator, comment, event name)
                // ends the block without contributing a payload line.
                self.flush_block(&mut out);
            }
        }
        out
    }

    /// The event boundary at end of stream: dispatch any buffered block.
    pub fn flush(&mut self) -> Vec<SseLine> {
        let mut out = Vec::new();
        self.flush_block(&mut out);
        out
    }

    fn flush_block(&mut self, out: &mut Vec<SseLine>) {
        // A block holding only empty `data:` lines carries no payload.
        let has_payload = self.pending.iter().any(|l| !l.is_empty());
        if self.pending.is_empty() || !has_payload {
            self.pending.clear();
            return;
        }
        let payload = self.pending.join("\n");
        self.pending.clear();
        match serde_json::from_str::<serde_json::Value>(&payload) {
            Ok(value) => out.push(SseLine::Json(value)),
            Err(_) => out.push(SseLine::Malformed(payload)),
        }
    }
}

/// Characters that appear in long consecutive runs in model output (git-diff
/// '+' hunks, code, URLs, JSON, math).
const CODE_REPEAT_CHARS: &[char] = &[
    '+', '.', '/', '\\', '<', '>', '|', ':', ';', '(', ')', '[', ']', '{', '}', '\'', '"', '!',
    '?', ',', '~', '^', '&', '%', '$', '@',
];

/// Whitespace / standard markdown divider characters.
const DIVIDER_CHARS: &[char] = &['-', '=', '*', '#', ' ', '\t', '\n', '_'];

const CODE_LIMIT: usize = 1000;
const DIVIDER_LIMIT: usize = 250;
const DEFAULT_LIMIT: usize = 100;
pub const PATTERN_REPEAT_COUNT: usize = 40;
/// Minimum consecutive repeats required even for long sentences/paragraphs.
pub const MIN_PATTERN_REPEATS: usize = 6;
/// Minimum repeated span (characters) targeted by the dynamic repeat rule.
/// Short fragments clamp up to `PATTERN_REPEAT_COUNT` (40); longer sentences
/// and blocks trigger proportionally earlier (`ceil(768 / unit_chars)`).
const MIN_PATTERN_SPAN_CHARS: usize = 768;
/// Maximum rolling tail retained for arbitrary-period suffix periodicity scans.
const ROLLING_WINDOW_BYTES: usize = 16_384;

/// A detected runaway-repetition event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repetition {
    /// "character" or "pattern".
    pub r#type: String,
    /// The repeated unit.
    pub pattern: String,
    /// The run length at detection time.
    pub count: usize,
}

/// Stateful detector for runaway repetition in a streamed text stream.
///
/// Feed chunks via [`RepetitionDetector::feed`]; it tracks the trailing
/// single-character run and a rolling tail window using linear-time Z-algorithm
/// periodicity scanning across arbitrary pattern lengths.
#[derive(Debug, Default)]
pub struct RepetitionDetector {
    last_char: char,
    char_repeat_count: usize,
    rolling: String,
    /// Reusable reversed-bytes scratch (no per-feed reallocation).
    rev_buf: Vec<u8>,
    /// Reusable Z-array scratch (no per-feed reallocation).
    z_buf: Vec<usize>,
    /// Bytes fed since the last periodicity scan. Scans are throttled: a
    /// per-delta full-window rescan is quadratic in stream length, while a
    /// detection delayed by at most this many bytes is behaviorally
    /// irrelevant (the breaker fires within the same runaway burst).
    unscanned: usize,
}

impl RepetitionDetector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes accumulated between periodicity scans. A detection may lag by
    /// at most this many bytes — irrelevant for a runaway breaker whose
    /// trigger spans hundreds to thousands of repeated bytes — while
    /// eliminating the per-delta full-window rescan (quadratic in stream
    /// length).
    const SCAN_THRESHOLD: usize = 256;

    fn limit_for(ch: char) -> usize {
        if CODE_REPEAT_CHARS.contains(&ch) {
            CODE_LIMIT
        } else if DIVIDER_CHARS.contains(&ch) {
            DIVIDER_LIMIT
        } else {
            DEFAULT_LIMIT
        }
    }

    /// Dynamic consecutive-repeat threshold for a repeating pattern of `unit_chars`
    /// codepoints: stays at `PATTERN_REPEAT_COUNT` (40) for short fragments and scales
    /// down to `MIN_PATTERN_REPEATS` (6) as unit length grows.
    pub fn required_repeats(unit_chars: usize) -> usize {
        MIN_PATTERN_SPAN_CHARS
            .div_ceil(unit_chars.max(1))
            .clamp(MIN_PATTERN_REPEATS, PATTERN_REPEAT_COUNT)
    }

    /// Feed a chunk of streamed text. Returns a [`Repetition`] when
    /// degenerate repetition is detected, or `None` otherwise.
    pub fn feed(&mut self, text: &str) -> Option<Repetition> {
        if text.is_empty() {
            return None;
        }

        // 1. Single-character consecutive repetition.
        for ch in text.chars() {
            if ch == self.last_char {
                self.char_repeat_count += 1;
                if self.char_repeat_count >= Self::limit_for(ch) {
                    return Some(Repetition {
                        r#type: "character".to_string(),
                        pattern: ch.to_string(),
                        count: self.char_repeat_count,
                    });
                }
            } else {
                self.last_char = ch;
                self.char_repeat_count = 1;
            }
        }

        // 2. Arbitrary-period multi-character suffix repetition (Z-algorithm over
        //    the reversed rolling tail; single O(N) pass across all unit lengths).
        self.rolling.push_str(text);
        if self.rolling.len() > ROLLING_WINDOW_BYTES {
            let mut cut = self.rolling.len() - ROLLING_WINDOW_BYTES;
            while cut < self.rolling.len() && !self.rolling.is_char_boundary(cut) {
                cut += 1;
            }
            self.rolling.drain(..cut);
        }

        // Throttle: only scan once enough new bytes have accumulated. A
        // detection may lag by at most `SCAN_THRESHOLD` bytes — irrelevant for
        // a runaway breaker whose trigger spans thousands of repeated bytes.
        self.unscanned += text.len();
        if self.unscanned < Self::SCAN_THRESHOLD {
            return None;
        }
        self.unscanned = 0;
        self.detect_periodic_suffix()
    }

    fn detect_periodic_suffix(&mut self) -> Option<Repetition> {
        let bytes = self.rolling.as_bytes();
        let n = bytes.len();
        if n < 2 * MIN_PATTERN_REPEATS {
            return None;
        }

        self.rev_buf.clear();
        self.rev_buf.extend(bytes.iter().rev().copied());
        self.z_buf.resize(n, 0);
        self.z_buf[0] = n;
        let (mut l, mut r) = (0usize, 0usize);
        for i in 1..n {
            let mut z = if i < r {
                (r - i).min(self.z_buf[i - l])
            } else {
                0
            };
            while i + z < n && self.rev_buf[z] == self.rev_buf[i + z] {
                z += 1;
            }
            self.z_buf[i] = z;
            if i + z > r {
                l = i;
                r = i + z;
            }
        }

        let max_period = n / MIN_PATTERN_REPEATS;
        for p in 2..=max_period {
            if self.z_buf[p] < p * (MIN_PATTERN_REPEATS - 1) {
                continue;
            }
            let unit_start = n - p;
            if !self.rolling.is_char_boundary(unit_start) {
                continue;
            }
            let unit = &self.rolling[unit_start..];
            // Single-character runs are handled by step 1 with char-class limits
            // (CODE_LIMIT/DIVIDER_LIMIT/DEFAULT_LIMIT), so skip homogeneous units here.
            let mut chars = unit.chars();
            let Some(first) = chars.next() else {
                continue;
            };
            if !chars.any(|c| c != first) {
                continue;
            }
            let is_pure = unit
                .chars()
                .all(|c| CODE_REPEAT_CHARS.contains(&c) || DIVIDER_CHARS.contains(&c));
            if is_pure {
                continue;
            }
            let unit_chars = unit.chars().count();
            let count = 1 + self.z_buf[p] / p;
            if count >= Self::required_repeats(unit_chars) {
                return Some(Repetition {
                    r#type: "pattern".to_string(),
                    pattern: unit.to_string(),
                    count,
                });
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_line_frames_dispatch_on_blank_separator() {
        let mut p = SseFrameParser::new();
        assert_eq!(p.feed(": keepalive")[..], Vec::<SseLine>::new());
        assert_eq!(p.feed("event: message")[..], Vec::<SseLine>::new());
        // A `data:` line alone does not dispatch: the event ends at the
        // blank separator line.
        assert_eq!(p.feed(r#"data: {"choices":[]}"#), Vec::<SseLine>::new());
        assert!(matches!(
            p.feed("")[..],
            [SseLine::Json(ref v)] if v["choices"].is_array()
        ));
        assert_eq!(p.feed("data:   ")[..], Vec::<SseLine>::new());
        assert_eq!(p.feed("")[..], Vec::<SseLine>::new());
        assert!(matches!(p.feed("data: [DONE]")[..], [SseLine::Done]));
        assert!(matches!(p.feed("data:[DONE]\r")[..], [SseLine::Done]));
    }

    #[test]
    fn multi_line_data_blocks_concatenate_with_newlines() {
        let mut p = SseFrameParser::new();
        // Pretty-printed JSON spread across `data:` lines: the SSE spec
        // concatenates them with newline separators before decoding.
        assert_eq!(p.feed("data: {")[..], Vec::<SseLine>::new());
        assert_eq!(p.feed("data:   \"a\": 1")[..], Vec::<SseLine>::new());
        assert_eq!(p.feed("data: }")[..], Vec::<SseLine>::new());
        assert!(matches!(p.feed("")[..], [SseLine::Json(ref v)] if v["a"] == 1));
    }

    #[test]
    fn malformed_block_reports_once_without_poisoning_later_frames() {
        let mut p = SseFrameParser::new();
        assert_eq!(p.feed("data: {not json")[..], Vec::<SseLine>::new());
        assert!(matches!(p.feed("")[..], [SseLine::Malformed(ref s)] if s.contains("{not json")));
        // The next well-formed event still decodes cleanly.
        assert_eq!(p.feed("data: {\"ok\": true}")[..], Vec::<SseLine>::new());
        assert!(matches!(p.feed("")[..], [SseLine::Json(ref v)] if v["ok"] == true));
    }

    #[test]
    fn done_flushes_buffered_block_first() {
        let mut p = SseFrameParser::new();
        assert_eq!(p.feed("data: {\"a\":1}")[..], Vec::<SseLine>::new());
        assert!(matches!(
            p.feed("data: [DONE]")[..],
            [SseLine::Json(_), SseLine::Done]
        ));
    }

    #[test]
    fn empty_data_line_joins_block_as_empty_line() {
        let mut p = SseFrameParser::new();
        assert_eq!(p.feed("data:")[..], Vec::<SseLine>::new());
        // A blank `data:` line plus a payload line still yields valid JSON.
        assert_eq!(p.feed("data: {}")[..], Vec::<SseLine>::new());
        assert!(matches!(p.feed("")[..], [SseLine::Json(ref v)] if *v == serde_json::json!({})));
    }

    #[test]
    fn stream_flush_dispatches_trailing_block() {
        let mut p = SseFrameParser::new();
        assert_eq!(p.feed("data: {\"a\":2}")[..], Vec::<SseLine>::new());
        assert!(matches!(p.flush()[..], [SseLine::Json(ref v)] if v["a"] == 2));
        assert!(p.flush()[..].is_empty());
    }
}
