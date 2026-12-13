//! Castor: local-first agent-first harness.
//!
//! Provides the core libraries for MCP serving, zero-trust sandbox execution,
//! structural AST surgery, and task lifecycle.
//!
//! `castor-test-support` exposes `platform::TempDirGuard` and
//! `tools::web::WebClient::allow_loopback_for_tests` to integration tests so
//! they can own temp dirs with RAII cleanup and reach local mock servers; it
//! is never needed by consumers.

/// The single source of truth for the Castor version string. Every
/// user-facing surface (HTML reports, MCP server info, trace badges) reads
/// from here; `Cargo.toml` and `package.json` versions are asserted in sync
/// by `contracts::tests::package_json_version_matches_cargo_pkg_version`.
pub const CASTOR_VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod cli;
pub mod config;
pub mod contracts;
pub mod engine;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod platform;
pub mod runner;
pub mod skills;
pub mod state;
pub mod task;
pub mod telemetry;
pub mod tools;

pub use cli::{run_install, run_server};
