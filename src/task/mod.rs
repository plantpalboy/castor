//! Task model and lifecycle.
//!
//! Sub-modules:
//! - [`registry`]: in-memory + disk-mirrored task records with terminal-event
//!   idempotence and orphan reaping.
//! - [`semaphore`]: cross-process FIFO slot gate with PID-liveness stale
//!   reclaim and cancel-aware queued waiting.
//! - [`trace`]: the local execution trace viewer (HTTP UI + task polling).
//! - [`wait`]: long-poll task completion and the status HTTP server.

pub mod registry;
pub mod semaphore;
pub mod trace;
pub mod wait;
