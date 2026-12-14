//! Telemetry event emission: tracing-subscriber initialization and the
//! JSONL file sink that backs the single event stream.
//!
//! The tracing-JSONL ledger (`<state>/telemetry/events.jsonl`) is THE ledger.
//! [`init_tracing`] installs the global default subscriber (at most once per
//! process): one JSON object per line appended to the ledger, plus a
//! `warn`-and-above mirror to stderr for the MCP-mode operator surface.

use std::fs;
use std::path::{Path, PathBuf};

use tracing_subscriber::prelude::*;

/// Initialize the single tracing-JSONL event stream.
///
/// Writes one JSON object per line to `<state_dir>/telemetry/events.jsonl`
/// (append mode, created on demand) and mirrors `warn`-and-above events to
/// stderr (the MCP-mode operator surface). The level filter honors the
/// `RUST_LOG` environment variable (defaulting to `info`).
///
/// This installs the *global* default subscriber, so it must be called at
/// most once per process.
pub fn init_tracing(state_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let telemetry_dir = state_dir.join("telemetry");
    fs::create_dir_all(&telemetry_dir)?;
    let events_path = telemetry_dir.join("events.jsonl");

    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));

    let file_layer = tracing_subscriber::fmt::layer()
        .json()
        .with_writer(FileSink::new(events_path))
        .with_filter(env_filter);

    let stderr_layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_filter(tracing_subscriber::EnvFilter::new("warn"));

    tracing_subscriber::registry()
        .with(file_layer)
        .with(stderr_layer)
        .try_init()?;

    Ok(())
}

/// A `MakeWriter` that appends to a fixed file path through one persistent
/// open handle.
///
/// The append `File` is opened lazily on the first write and kept for the
/// lifetime of the sink (each event writes through the same handle and
/// flushes), instead of reopening the path per event. Telemetry must never
/// break the inference path: if the file (or its parent directory) cannot be
/// opened, the writer degrades to a no-op sink instead of panicking.
struct FileSink {
    path: PathBuf,
    file: std::sync::Mutex<Option<std::fs::File>>,
}

impl FileSink {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            file: std::sync::Mutex::new(None),
        }
    }
}

/// A `Write` target that silently discards every byte.
struct NoopWriter;

impl std::io::Write for NoopWriter {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Ok(_buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Writer handle handed to the formatter: appends through the sink's
/// persistent file handle, flushing after every write so each event lands
/// on disk immediately.
struct PersistentFileWriter<'a> {
    /// `None` when the persistent handle could not be opened; writes then
    /// degrade to the no-op sink.
    file: std::sync::MutexGuard<'a, Option<std::fs::File>>,
}

impl std::io::Write for PersistentFileWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self.file.as_mut() {
            Some(f) => f.write(buf),
            None => NoopWriter.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self.file.as_mut() {
            Some(f) => f.flush(),
            None => NoopWriter.flush(),
        }
    }
}

impl<'writer> tracing_subscriber::fmt::MakeWriter<'writer> for FileSink {
    type Writer = PersistentFileWriter<'writer>;

    fn make_writer(&'writer self) -> Self::Writer {
        use std::fs::OpenOptions;
        // The guard is re-resolved per event: the formatter hands each writer
        // back (dropping it) before the next event, and a poisoned lock still
        // yields the persistent handle rather than degrading the stream.
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if file.is_none() {
            if let Some(parent) = self.path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            *file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
                .ok();
        }
        PersistentFileWriter { file }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::tmp_state;
    use super::*;
    use serde_json::Value;
    use std::io::Write as _;
    use tracing_subscriber::fmt::MakeWriter;

    /// Exercise the JSONL sink plumbing directly instead of through
    /// `init_tracing`: the real `init_tracing` installs the *process-global*
    /// default tracing subscriber, which cannot be uninstalled — under the
    /// parallel test harness every other test's `tracing::*` events (rmcp,
    /// dgi, runner) would then be appended to this test's ledger for the
    /// lifetime of the process, and the guard's `remove_dir_all` races those
    /// writers on Windows, leaking the temp dir. The sink itself (open,
    /// append, create-parents, no-op degradation) is what needs coverage.
    #[test]
    fn file_sink_appends_json_lines_and_creates_parents() {
        let (state, _guard) = tmp_state();
        let events = state.join("telemetry/nested/events.jsonl");
        let sink = FileSink::new(events.clone());
        let mut w = sink.make_writer();
        w.write_all(
            b"{\"level\":\"INFO\",\"message\":\"line one\"}
",
        )
        .expect("write line one");
        w.write_all(
            b"{\"level\":\"WARN\",\"message\":\"line two\"}
",
        )
        .expect("write line two");
        w.flush().expect("flush");

        let raw = fs::read_to_string(&events).expect("events.jsonl exists");
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 2, "both lines must be appended, got {lines:?}");
        let v: Value = serde_json::from_str(lines[0]).expect("valid JSON line");
        assert_eq!(v.get("level").and_then(|x| x.as_str()), Some("INFO"));
        assert_eq!(v.get("message").and_then(|x| x.as_str()), Some("line one"));
    }

    /// A sink pointed at an unwritable location degrades to a no-op writer
    /// instead of panicking — telemetry must never break the inference path.
    #[test]
    fn file_sink_degrades_to_noop_when_unwritable() {
        let (state, _guard) = tmp_state();
        // A path whose parent is an existing *file*, not a directory:
        // `create_dir_all` fails and the open must fail too.
        let blocker = state.join("blocker");
        fs::write(&blocker, b"not a dir").expect("write blocker");
        let sink = FileSink::new(blocker.join("sub").join("events.jsonl"));
        let mut w = sink.make_writer();
        let res = w.write_all(b"should be discarded");
        assert!(res.is_ok(), "no-op writer must swallow writes");
        assert!(
            !state.join("blocker/sub").exists(),
            "no dir must be created"
        );
    }

    /// The no-op degradation writer swallows arbitrary writes and reports
    /// success without ever touching the filesystem.
    #[test]
    fn noop_writer_accepts_every_write() {
        let mut w = NoopWriter;
        assert_eq!(w.write(b"payload").expect("write ok"), 7);
        w.flush().expect("flush ok");
        assert_eq!(w.write(&[]).expect("empty write ok"), 0);
    }

    /// A sink whose parent already exists simply reuses it: the writer still
    /// appends, and repeated writers accumulate into the same file.
    #[test]
    fn file_sink_reuses_existing_parent_directory() {
        let (state, _guard) = tmp_state();
        fs::create_dir_all(state.join("telemetry")).expect("create dir");
        let events = state.join("telemetry").join("events.jsonl");
        {
            let sink = FileSink::new(events.clone());
            let mut w = sink.make_writer();
            w.write_all(b"{\"line\":1}\n").expect("write first");
        }
        {
            let sink = FileSink::new(events.clone());
            let mut w = sink.make_writer();
            w.write_all(b"{\"line\":2}\n").expect("write second");
        }
        let raw = fs::read_to_string(&events).expect("events.jsonl exists");
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 2, "both writes must append, got {lines:?}");
    }

    /// One sink opens the file once and every writer it hands out appends
    /// through the same persistent handle (no per-event reopen).
    #[test]
    fn file_sink_reuses_one_persistent_handle() {
        let (state, _guard) = tmp_state();
        let events = state.join("telemetry").join("events.jsonl");
        fs::create_dir_all(state.join("telemetry")).expect("create dir");
        let sink = FileSink::new(events.clone());
        for line in [
            b"{\"n\":1}
",
            b"{\"n\":2}
",
            b"{\"n\":3}
",
        ] {
            let mut w = sink.make_writer();
            w.write_all(line).expect("write");
            w.flush().expect("flush");
        }
        let raw = fs::read_to_string(&events).expect("events.jsonl exists");
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(
            lines.len(),
            3,
            "all three writes append via one handle, got {lines:?}"
        );
    }
}
