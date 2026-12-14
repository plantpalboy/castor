//! Shell command policy validator and sandboxed executor.
//!
//! Submodules:
//! - [`scanner`]: Lexical command scanning and security validation rules.
//! - [`process`]: Cross-platform command spawning, stream capture, and process tree lifecycle management.
//! - [`jobs`]: Per-session background job registry (timeout promotion, `job_*` tools).
//! - [`readonly`]: Conservative classifier routing provably read-only commands
//!   to the runner's concurrent Phase-1 lane.
//!
//! Coordinates execution via [`run`] and [`run_async`].

pub mod jobs;
pub mod process;
pub mod readonly;
pub mod scanner;
#[cfg(test)]
mod tests;

use std::path::Path;
use std::time::Duration;

use crate::config::SandboxConfig;

pub use process::{ShellError, ShellOutput};
pub use scanner::{CANARY_DISASTER_FUSE_TOKEN, ShellPolicyError, validate_with_context};

/// Executes a shell command asynchronously with layered safety:
///
/// 1. `cwd` resolved through the sandbox layers (canonicalized real path) so
///    the policy sees the actual workspace root.
/// 2. `validate_with_context` — policy validation against the real cwd and the
///    real user home (typed refusal; nothing is ever spawned on refusal).
/// 3. Spawn `bash -c <cmd>` with `process_group(0)` and the environment
///    scrubbed per `sandbox_cfg`.
///
/// When `promote_on_timeout` is set and the command outlives `timeout`, the
/// child is handed to `jobs` as a live background job instead of being killed.
pub async fn run_async(
    cmd: &str,
    cwd: &Path,
    timeout: Duration,
    promote_on_timeout: bool,
    jobs: &jobs::BackgroundJobRegistry,
    sandbox_cfg: &SandboxConfig,
) -> Result<ShellOutput, ShellError> {
    let cwd = crate::tools::sandbox::resolve_workspace_root(cwd)?;
    let home_str = scanner::resolve_home().unwrap_or_else(|| scanner::DEFAULT_HOME.to_string());
    let home = std::path::Path::new(&home_str);
    validate_with_context(cmd, &cwd, home, sandbox_cfg.level)?;
    process::execute(cmd, &cwd, timeout, promote_on_timeout, jobs, sandbox_cfg).await
}

/// Executes a shell command synchronously by driving `run_async` on a current-thread runtime.
pub fn run(
    cmd: &str,
    cwd: &Path,
    timeout: Duration,
    sandbox_cfg: &SandboxConfig,
) -> Result<ShellOutput, ShellError> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(run_async(
        cmd,
        cwd,
        timeout,
        false,
        &jobs::BackgroundJobRegistry::new(),
        sandbox_cfg,
    ))
}
