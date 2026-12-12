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
        .with_writer(FileSink { path: events_path })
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

/// A `MakeWriter` that appends to a fixed file path (one open per write).
///
/// Telemetry must never break the inference path: if the file (or its
/// parent directory) cannot be opened, the writer degrades to a no-op
/// sink instead of panicking.
struct FileSink {
    path: PathBuf,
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

impl<'writer> tracing_subscriber::fmt::MakeWriter<'writer> for FileSink {
    type Writer = Box<dyn std::io::Write + Send + Sync>;

    fn make_writer(&'writer self) -> Self::Writer {
        use std::fs::OpenOptions;
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        match OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            Ok(f) => Box::new(f),
            Err(_) => Box::new(NoopWriter),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::tmp_state;
    use super::*;
    use serde_json::Value;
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
        let sink = FileSink {
            path: events.clone(),
        };
        use std::io::Write;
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
        let sink = FileSink {
            path: blocker.join("sub").join("events.jsonl"),
        };
        use std::io::Write;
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
        use std::io::Write;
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
            let sink = FileSink {
                path: events.clone(),
            };
            let mut w = sink.make_writer();
            w.write_all(b"{\"line\":1}\n").expect("write first");
        }
        {
            let sink = FileSink {
                path: events.clone(),
            };
            let mut w = sink.make_writer();
            w.write_all(b"{\"line\":2}\n").expect("write second");
        }
        let raw = fs::read_to_string(&events).expect("events.jsonl exists");
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 2, "both writes must append, got {lines:?}");
    }
}
