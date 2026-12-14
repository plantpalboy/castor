//! Append-only JSONL session event ledger with transparent zstd archival.
//!
//! Session events are appended to `<state>/sessions/<id>/events.jsonl`:
//! `session_start` (emitted by the worker at launch with task/session metadata
//! and git provenance), a `dispatch` event per turn (the model's turn: tool
//! calls + finish reason), a `tool_result` event per executed tool call, and a
//! `final` event when the session ends.
//!
//! The ledger file is opened lazily on the first append and kept open behind a
//! mutex for the logger's lifetime (reopened only if it vanishes), so a
//! session's event stream never pays per-event open/close syscalls.
//!
//! `castor gc` may replace an idle session's plain ledger with a verified
//! `events.jsonl.zst` (same directory, SHA-256-verified byte-for-byte). Every
//! reader resolves the ledger through [`read_session_ledger`], which reads
//! either representation transparently, and an append into an archived session
//! restores `events.jsonl` first so a resumed warm session never loses a byte.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::state::StateDir;

/// Canonical plain ledger name inside a session directory.
pub const EVENTS_FILE: &str = "events.jsonl";
/// Compressed ledger name; a session holds exactly one of the two.
pub const EVENTS_ZST_FILE: &str = "events.jsonl.zst";
/// Staging name for an in-progress compressed ledger (`gc` renames it into
/// place only after SHA-256 verification).
pub const EVENTS_TMP_FILE: &str = "events.jsonl.zst.tmp";

/// The ledger representation present in a session directory, in the canonical
/// read precedence: plain ledger first, then the compressed one.
pub fn session_ledger_path(session_dir: &Path) -> Option<PathBuf> {
    for name in [EVENTS_FILE, EVENTS_ZST_FILE] {
        let path = session_dir.join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

/// Read the session ledger (plain or zstd) into memory. Missing, unreadable,
/// or corrupt zstd ledgers yield `None`; JSONL line validity is the caller's
/// concern.
pub fn read_session_ledger(session_dir: &Path) -> Option<String> {
    let path = session_ledger_path(session_dir)?;
    if path.extension().and_then(|e| e.to_str()) == Some("zst") {
        let raw = fs::read(&path).ok()?;
        let mut decoder = zstd::Decoder::new(raw.as_slice()).ok()?;
        let mut decoded = Vec::new();
        decoder.read_to_end(&mut decoded).ok()?;
        String::from_utf8(decoded).ok()
    } else {
        fs::read_to_string(path).ok()
    }
}

/// The SHA-256 of `bytes` as lowercase hex.
fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Compress `plain` with zstd at `level` (clamped to 1..=22).
fn zstd_compress(plain: &[u8], level: i32) -> std::io::Result<Vec<u8>> {
    let level = level.clamp(1, 22);
    let mut encoder =
        zstd::Encoder::new(Vec::new(), level).map_err(|e| std::io::Error::other(e.to_string()))?;
    encoder.write_all(plain)?;
    encoder.finish()
}

/// Verify that streaming-decompressing `compressed` reproduces `plain`
/// byte-for-byte, comparing SHA-256 digests computed while streaming.
fn verify_roundtrip(compressed: &[u8], plain: &[u8]) -> std::io::Result<()> {
    let expected = sha256_hex(plain);
    let mut decoder =
        zstd::Decoder::new(compressed).map_err(|e| std::io::Error::other(e.to_string()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = decoder.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual != expected {
        return Err(std::io::Error::other(
            "compressed ledger failed SHA-256 round-trip verification",
        ));
    }
    Ok(())
}

/// Archive one inactive plain ledger into `events.jsonl.zst`: compress,
/// verify byte-for-byte SHA-256 identity by streaming-decompressing the
/// staged bytes, atomically rename the verified `.tmp` into place, and only
/// then remove the original. Returns the compressed file size.
fn compress_session_ledger(session_dir: &Path, level: i32) -> std::io::Result<u64> {
    let plain_path = session_dir.join(EVENTS_FILE);
    let tmp_path = session_dir.join(EVENTS_TMP_FILE);
    let zst_path = session_dir.join(EVENTS_ZST_FILE);
    let plain = fs::read(&plain_path)?;
    let compressed = zstd_compress(&plain, level)?;
    verify_roundtrip(&compressed, &plain)?;
    fs::write(&tmp_path, &compressed)?;
    fs::rename(&tmp_path, &zst_path)?;
    fs::remove_file(&plain_path)?;
    Ok(compressed.len() as u64)
}

/// Outcome of an [`archive_sessions`] pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArchiveReport {
    /// Session directories that were completely empty and removed.
    pub removed_dirs: usize,
    /// Ledgers compressed to `events.jsonl.zst` (or would be, under dry run).
    pub compressed: usize,
    /// Total bytes reclaimed (plain bytes removed minus compressed bytes
    /// written; `0` under dry run, which writes nothing).
    pub bytes_reclaimed: u64,
}

/// Housekeeping pass over `<state>/sessions`:
///
/// 1. A session directory containing no files at all is removed (a vanished
///    worker's empty husk). Non-empty directories are never touched here.
/// 2. Every `events.jsonl` whose mtime is older than `older_than_days` is
///    compressed at `compression_level` (clamped 1..=22) after a byte-for-byte
///    SHA-256 verification of the staged `events.jsonl.zst.tmp`, which is then
///    atomically renamed to `events.jsonl.zst` before the plain ledger is
///    deleted. A session written within the window — or one already holding a
///    compressed ledger — is left alone.
///
/// With `dry_run` set, nothing is written or deleted; the report counts what
/// the pass would do.
pub fn archive_sessions(
    state: &StateDir,
    older_than_days: u32,
    compression_level: i32,
    dry_run: bool,
) -> std::io::Result<ArchiveReport> {
    let mut report = ArchiveReport::default();
    let sessions_root = state.sessions();
    let Ok(entries) = fs::read_dir(&sessions_root) else {
        return Ok(report);
    };
    let cutoff = Duration::from_secs(u64::from(older_than_days) * 24 * 3600);
    let now = SystemTime::now();

    for entry in entries.flatten() {
        let dir = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_dir() {
            continue;
        }
        let mut plain = None;
        let mut has_files = false;
        let Ok(session_entries) = fs::read_dir(&dir) else {
            continue;
        };
        for file in session_entries.flatten() {
            if let Ok(fm) = file.metadata()
                && fm.is_file()
            {
                has_files = true;
                if file.file_name() == *EVENTS_FILE {
                    plain = Some((file.path(), fm));
                }
            }
        }
        // A session dir with no files at all is a husk: remove it.
        if !has_files {
            if !dry_run {
                let _ = fs::remove_dir(&dir);
            }
            report.removed_dirs += 1;
            continue;
        }
        // Only idle plain ledgers are archived; a compressed ledger is final.
        let Some((_plain_path, plain_meta)) = plain else {
            continue;
        };
        let modified = plain_meta.modified().unwrap_or(UNIX_EPOCH);
        let Some(age) = now.duration_since(modified).ok() else {
            continue;
        };
        if age < cutoff {
            continue;
        }
        let plain_size = plain_meta.len();
        if dry_run {
            report.compressed += 1;
            continue;
        }
        let zst_size = match compress_session_ledger(&dir, compression_level) {
            Ok(size) => size,
            // One unreadable or failed ledger never aborts the pass: the
            // failure is logged and the remaining sessions still archive.
            Err(e) => {
                tracing::warn!(
                    session = %dir.display(),
                    "ledger compression failed; session left with its plain ledger: {e}"
                );
                continue;
            }
        };
        report.compressed += 1;
        report.bytes_reclaimed += plain_size.saturating_sub(zst_size);
    }
    Ok(report)
}

/// Append-only JSONL event ledger for a single session.
#[derive(Debug)]
pub struct EventLogger {
    dir: PathBuf,
    path: PathBuf,
    session_id: String,
    /// Lazily opened append handle to `events.jsonl`; `None` until the first
    /// append (and again after a write failure drops a stale handle).
    file: Mutex<Option<File>>,
}

impl Clone for EventLogger {
    fn clone(&self) -> Self {
        Self {
            dir: self.dir.clone(),
            path: self.path.clone(),
            session_id: self.session_id.clone(),
            file: Mutex::new(None),
        }
    }
}

impl EventLogger {
    /// Open (creating the session dir as needed) the ledger for `session_id`.
    pub fn new(state: &StateDir, session_id: &str) -> Self {
        let dir = state.sessions().join(session_id);
        let _ = fs::create_dir_all(&dir);
        Self {
            dir: dir.clone(),
            path: dir.join(EVENTS_FILE),
            session_id: session_id.to_string(),
            file: Mutex::new(None),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The session id this ledger is scoped to.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Restore `events.jsonl` from `events.jsonl.zst` so a resumed session
    /// appends to the plain ledger byte-for-byte. The archive is only removed
    /// after the restored file passes a full-read SHA-256 comparison; an
    /// unreadable archive leaves both files untouched (and errors).
    fn restore_archived_ledger(&self) -> std::io::Result<()> {
        let zst_path = self.dir.join(EVENTS_ZST_FILE);
        let raw = fs::read(&zst_path)?;
        let mut decoder = zstd::Decoder::new(raw.as_slice())?;
        let mut plain = Vec::new();
        decoder.read_to_end(&mut plain)?;

        fs::write(&self.path, &plain)?;
        let restored = fs::read(&self.path)?;
        if sha256_hex(&restored) != sha256_hex(&plain) {
            // A corrupt restore must never linger: the plain ledger is
            // deleted before the error surfaces, leaving the intact archive
            // as the only copy.
            let _ = fs::remove_file(&self.path);
            return Err(std::io::Error::other(
                "restored events.jsonl does not match the compressed ledger",
            ));
        }
        fs::remove_file(zst_path)
    }

    /// The persistent append handle, opening it on first use. A session that
    /// exists only as `events.jsonl.zst` is restored first.
    fn open_or_reuse(&self, slot: &mut Option<File>) -> std::io::Result<()> {
        if slot.is_none() {
            if !self.path.exists() && self.dir.join(EVENTS_ZST_FILE).exists() {
                self.restore_archived_ledger()?;
            }
            *slot = Some(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.path)?,
            );
        }
        Ok(())
    }

    /// Append one event, stamped with a timestamp and the session id.
    pub fn append(&self, event: Value) -> std::io::Result<()> {
        let mut entry = event;
        if let Some(obj) = entry.as_object_mut() {
            obj.insert("timestamp".into(), json!(now_iso()));
            obj.insert("sessionId".into(), json!(self.session_id));
        }
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');

        let mut slot = self
            .file
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.open_or_reuse(&mut slot)?;
        // A mid-session removal of the ledger file (or any other write
        // failure) drops the stale handle once and retries before surfacing.
        if slot
            .as_mut()
            .ok_or_else(|| std::io::Error::other("event ledger unavailable"))?
            .write_all(line.as_bytes())
            .is_err()
        {
            *slot = None;
            self.open_or_reuse(&mut slot)?;
            slot.as_mut()
                .ok_or_else(|| std::io::Error::other("event ledger unavailable"))?
                .write_all(line.as_bytes())?;
        }
        // Flush after every event so the ledger is durable even if the
        // process dies before the next append.
        slot.as_mut()
            .ok_or_else(|| std::io::Error::other("event ledger unavailable"))?
            .flush()
    }

    /// Read all events (for tests / inspection). Malformed lines are skipped.
    /// The compressed ledger form is read transparently.
    pub fn read_all(&self) -> Vec<Value> {
        let Some(raw) = read_session_ledger(&self.dir) else {
            return Vec::new();
        };
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }
}

/// Current time as a standards-compliant ISO-8601 / RFC-3339 UTC string
/// (`YYYY-MM-DDTHH:MM:SS.mmmZ`), reusing the crate's single civil-date
/// formatter (see [`crate::telemetry::iso_from_ms`]).
fn now_iso() -> String {
    crate::telemetry::iso_from_ms(crate::platform::now_epoch_ms())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::StateDir;
    use std::time::Duration;

    /// A fresh isolated state dir (never the live `~/.castor`).
    fn tmp_state(tag: &str) -> (PathBuf, StateDir) {
        let dir = std::env::temp_dir().join(format!(
            "castor_ev_{tag}_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        (dir.clone(), StateDir::new(&dir))
    }

    /// Backdate a file's mtime past `age` so the archival cutoff sees it as
    /// idle.
    fn backdate(path: &Path, age: Duration) {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .saturating_sub(age.as_secs());
        let ts = UNIX_EPOCH + Duration::from_secs(stamp);
        let f = OpenOptions::new().write(true).open(path).unwrap();
        let times = std::fs::FileTimes::new().set_accessed(ts).set_modified(ts);
        f.set_times(times).unwrap();
    }

    const LEDGER: &str = concat!(
        "{\"type\":\"dispatch\",\"turn\":1,\"timestamp\":\"2026-10-01T12:00:00.000Z\"}\n",
        "{\"type\":\"tool_result\",\"turn\":1,\"name\":\"bash\"}\n",
        "{\"type\":\"final\",\"status\":\"completed\"}\n",
    );

    /// A compressed ledger round-trips byte-for-byte through the SHA-256
    /// verification path, and the plain file is gone once `.zst` is in place.
    #[test]
    fn compressed_ledger_round_trips_byte_for_byte() {
        let (_dir, state) = tmp_state("roundtrip");
        let sess = state.sessions().join("s1");
        fs::create_dir_all(&sess).unwrap();
        let plain_path = sess.join(EVENTS_FILE);
        fs::write(&plain_path, LEDGER).unwrap();

        let size = compress_session_ledger(&sess, 19).unwrap();
        assert!(size > 0);
        assert!(!plain_path.exists(), "plain ledger must be gone");
        assert!(sess.join(EVENTS_ZST_FILE).is_file());
        assert!(!sess.join(EVENTS_TMP_FILE).exists(), "no leftover tmp");

        assert_eq!(read_session_ledger(&sess).as_deref(), Some(LEDGER));
        let _ = fs::remove_dir_all(_dir);
    }

    /// `archive_sessions` compresses only idle ledgers: an old plain ledger is
    /// archived, a fresh one and an already-compressed ledger are untouched.
    #[test]
    fn archive_sessions_compresses_only_idle_ledgers() {
        let (dir, state) = tmp_state("archive");
        for (id, age) in [
            ("old", Duration::from_secs(10 * 24 * 3600)),
            ("fresh", Duration::from_secs(0)),
        ] {
            let sess = state.sessions().join(id);
            fs::create_dir_all(&sess).unwrap();
            fs::write(sess.join(EVENTS_FILE), LEDGER).unwrap();
            if age.as_secs() > 0 {
                backdate(&sess.join(EVENTS_FILE), age);
            }
        }

        let report = archive_sessions(&state, 7, 19, false).unwrap();
        assert_eq!(report.compressed, 1);
        assert_eq!(report.removed_dirs, 0);
        assert!(state.sessions().join("old/events.jsonl.zst").is_file());
        assert!(state.sessions().join("fresh/events.jsonl").is_file());
        assert!(!state.sessions().join("old/events.jsonl").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    /// `--dry-run` counts what would be archived but writes and deletes
    /// nothing.
    #[test]
    fn archive_sessions_dry_run_is_a_noop() {
        let (dir, state) = tmp_state("dryrun");
        let sess = state.sessions().join("old");
        fs::create_dir_all(&sess).unwrap();
        fs::write(sess.join(EVENTS_FILE), LEDGER).unwrap();
        backdate(&sess.join(EVENTS_FILE), Duration::from_secs(30 * 24 * 3600));

        let report = archive_sessions(&state, 7, 19, true).unwrap();
        assert_eq!(report.compressed, 1);
        assert_eq!(report.bytes_reclaimed, 0);
        assert!(sess.join(EVENTS_FILE).is_file());
        assert!(!sess.join(EVENTS_ZST_FILE).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    /// A session directory with no files at all is removed; a directory that
    /// still holds any file is never deleted.
    #[test]
    fn archive_sessions_removes_only_empty_session_dirs() {
        let (dir, state) = tmp_state("emptydirs");
        fs::create_dir_all(state.sessions().join("husk")).unwrap();
        let kept = state.sessions().join("stray");
        fs::create_dir_all(&kept).unwrap();
        fs::write(kept.join("notes.txt"), "keep me").unwrap();

        let report = archive_sessions(&state, 7, 19, false).unwrap();
        assert_eq!(report.removed_dirs, 1);
        assert!(!state.sessions().join("husk").exists());
        assert!(kept.is_dir(), "a non-empty dir must never be deleted");

        let _ = fs::remove_dir_all(&dir);
    }

    /// Appending to a session that only holds `events.jsonl.zst` restores the
    /// plain ledger byte-for-byte before appending: no byte is ever lost.
    #[test]
    fn append_restores_archived_ledger_without_data_loss() {
        let (dir, state) = tmp_state("resume");
        let sess = state.sessions().join("s1");
        fs::create_dir_all(&sess).unwrap();
        fs::write(sess.join(EVENTS_FILE), LEDGER).unwrap();
        compress_session_ledger(&sess, 19).unwrap();

        let logger = EventLogger::new(&state, "s1");
        logger
            .append(json!({ "type": "dispatch", "turn": 2 }))
            .unwrap();

        assert!(!sess.join(EVENTS_ZST_FILE).exists());
        let raw = fs::read_to_string(sess.join(EVENTS_FILE)).unwrap();
        assert!(
            raw.starts_with(LEDGER),
            "archived bytes must survive verbatim"
        );
        assert!(raw.contains("\"turn\":2"));
        assert_eq!(logger.read_all().len(), 4);

        let _ = fs::remove_dir_all(&dir);
    }
}
