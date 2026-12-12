//! Append-only JSONL session event ledger.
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

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

use serde_json::{Value, json};

use crate::state::StateDir;

/// Append-only JSONL event ledger for a single session.
#[derive(Debug)]
pub struct EventLogger {
    path: PathBuf,
    session_id: String,
    /// Lazily opened append handle to `events.jsonl`; `None` until the first
    /// append (and again after a write failure drops a stale handle).
    file: Mutex<Option<File>>,
}

impl Clone for EventLogger {
    fn clone(&self) -> Self {
        Self {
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
            path: dir.join("events.jsonl"),
            session_id: session_id.to_string(),
            file: Mutex::new(None),
        }
    }

    pub fn path(&self) -> &PathBuf {
        &self.path
    }

    /// The session id this ledger is scoped to.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The persistent append handle, opening it on first use.
    fn open_or_reuse(&self, slot: &mut Option<File>) -> std::io::Result<()> {
        if slot.is_none() {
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
            slot
                .as_mut()
                .ok_or_else(|| std::io::Error::other("event ledger unavailable"))?
                .write_all(line.as_bytes())?;
        }
        // Flush after every event so the ledger is durable even if the
        // process dies before the next append.
        slot
            .as_mut()
            .ok_or_else(|| std::io::Error::other("event ledger unavailable"))?
            .flush()
    }

    /// Read all events (for tests / inspection). Malformed lines are skipped.
    pub fn read_all(&self) -> Vec<Value> {
        let Ok(raw) = fs::read_to_string(&self.path) else {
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

    #[test]
    fn appends_and_reads_back() {
        let dir = std::env::temp_dir().join(format!("castor_ev_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let logger = EventLogger::new(&state, "s1");
        logger
            .append(json!({ "type": "dispatch", "turn": 1 }))
            .unwrap();
        logger
            .append(json!({ "type": "tool_result", "name": "bash" }))
            .unwrap();
        logger
            .append(json!({ "type": "final", "status": "completed" }))
            .unwrap();

        let events = logger.read_all();
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["type"], "dispatch");
        assert_eq!(events[0]["sessionId"], "s1");
        assert!(events[0].get("timestamp").is_some());
        assert_eq!(events[2]["status"], "completed");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The ledger handle is opened lazily on the first append and reused
    /// across appends; a clone appends to the same file with its own handle.
    #[test]
    fn clone_appends_to_same_ledger() {
        let dir = std::env::temp_dir().join(format!("castor_ev_clone_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let logger = EventLogger::new(&state, "s1");
        logger.append(json!({ "type": "dispatch", "turn": 1 })).unwrap();
        let cloned = logger.clone();
        cloned.append(json!({ "type": "dispatch", "turn": 2 })).unwrap();
        let events = logger.read_all();
        assert_eq!(events.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }
}