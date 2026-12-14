//! macOS Tier-1 child confinement: a platform-agnostic Seatbelt (SBPL)
//! profile generator plus the `sandbox-exec` wiring that applies it.
//!
//! Every sandboxed macOS child (shell commands, background jobs, the
//! codemode Python worker) is spawned under `sandbox-exec -p <profile>`:
//! the kernel evaluates the generated SBPL profile BEFORE the first
//! instruction of the child, so the confinement cannot be escaped from
//! user space.
//!
//! Profile model (mirrors the Linux Landlock ruleset one-for-one):
//! - `(version 1)` base with `(allow default)` minus everything the
//!   profile explicitly denies — Seatbelt's default-allow model is the
//!   only way to keep toolchains runnable while denying the rest.
//! - File-write: `(allow file-write* (subpath <workspace>) ...)` for the
//!   workspace, its `.scratch/tmp`, and `extra_write_paths`; everything
//!   else is `(deny file-write*)` — including the global temp dir, which
//!   is never a sandbox root (the scratch tmp is the one sanctioned
//!   temp location).
//! - Network: when the sandbox denies network, `(deny network*)` is
//!   appended after the allow rules (last-match-wins in SBPL).
//! - The workspace path is escaped for SBPL string literals so a
//!   workspace containing `"` or `\` cannot inject profile syntax.

use std::path::{Path, PathBuf};

use crate::config::{SandboxConfig, SandboxLevel};

/// Escape a path for use inside an SBPL quoted string literal: backslash
/// and double-quote are the only escapes Seatbelt understands, and both
/// are mandatory for injection safety.
fn sbpl_escape(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

/// The child write roots for `workspace`: the canonical workspace, its
/// `.scratch/tmp`, and every existing `extra_write_paths` entry — the same
/// list the Windows capability-ACE grant and the Linux Landlock ruleset use.
fn write_roots(workspace: &Path, cfg: &SandboxConfig) -> Vec<PathBuf> {
    let mut roots = vec![workspace.to_path_buf(), workspace.join(".scratch").join("tmp")];
    for extra in &cfg.extra_write_paths {
        let p = PathBuf::from(extra);
        if p.is_dir() {
            roots.push(p);
        }
    }
    roots
}

/// Generate the SBPL profile confining a child rooted at `workspace`.
///
/// The profile is a string ready for `sandbox-exec -p <profile>`: it is
/// platform-agnostic pure text (no macOS API involved), so the generator
/// and its unit tests run on any host while only the spawn wiring is
/// `#[cfg(target_os = "macos")]`.
pub fn sbpl_profile(workspace: &Path, cfg: &SandboxConfig) -> String {
    let mut profile = String::new();
    profile.push_str("(version 1)\n");
    // Base: everything allowed except what the deny rules below take back.
    profile.push_str("(allow default)\n");
    // File writes: only the sanctioned roots. `file-write*` covers
    // create-data, delete, and the attribute-mutating operations.
    for root in write_roots(workspace, cfg) {
        profile.push_str(&format!(
            "(allow file-write* (subpath \"{}\"))\n",
            sbpl_escape(&root)
        ));
    }
    profile.push_str("(deny file-write*)\n");
    // Network: denied when the sandbox policy denies it (last-match-wins
    // puts the deny after any default-allow).
    if !cfg.effective_allow_network() {
        profile.push_str("(deny network*)\n");
    }
    // Process execution stays allowed: the confinement is filesystem- and
    // network-shaped, matching the Landlock ruleset's scope.
    profile
}

/// Whether the sandbox level enforces the Seatbelt profile at all.
/// `permissive` children run unconfined (the profile would deny writes
/// the level promises to allow); every other level gets the full profile.
pub fn confinement_applies(cfg: &SandboxConfig) -> bool {
    cfg.level != SandboxLevel::Permissive
}

/// Build the confined child command: `sandbox-exec -p <profile>` running
/// `command` as its payload. `permissive` levels return the original
/// command unwrapped (the profile would deny writes the level promises).
///
/// This is the platform-agnostic half of the macOS wiring: the command
/// construction works on every host (so the tests below can exercise it);
/// only the actual `sandbox-exec` binary exists on macOS.
pub fn confined_command(
    command: std::process::Command,
    workspace: &Path,
    cfg: &SandboxConfig,
) -> std::process::Command {
    if !confinement_applies(cfg) {
        return command;
    }
    let profile = sbpl_profile(workspace, cfg);
    let mut wrapped = std::process::Command::new("sandbox-exec");
    wrapped.arg("-p").arg(profile);
    wrapped.arg(command.get_program());
    for arg in command.get_args() {
        wrapped.arg(arg);
    }
    if let Some(dir) = command.get_current_dir() {
        wrapped.current_dir(dir);
    }
    wrapped
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(level: SandboxLevel) -> SandboxConfig {
        SandboxConfig {
            level,
            ..SandboxConfig::default()
        }
    }

    #[test]
    fn profile_has_version_and_default_allow_base() {
        let ws = Path::new("/tmp/castor_ws");
        let p = sbpl_profile(ws, &cfg(SandboxLevel::Strict));
        assert!(p.starts_with("(version 1)\n"), "profile: {p}");
        assert!(p.contains("(allow default)\n"), "profile: {p}");
    }

    #[test]
    fn workspace_and_scratch_get_write_subpaths() {
        let ws = Path::new("/tmp/castor_ws");
        let p = sbpl_profile(ws, &cfg(SandboxLevel::Standard));
        let expected = format!("(allow file-write* (subpath \"{}\"))", ws.display());
        assert!(p.contains(&expected), "profile: {p}");
        // The scratch root is built with `Path::join`, so its separator is the
        // host's; compare against the SBPL-escaped form (backslashes doubled)
        // that actually lands in the profile.
        let scratch = sbpl_escape(&ws.join(".scratch").join("tmp"));
        let expected_scratch =
            format!("(allow file-write* (subpath \"{scratch}\"))");
        assert!(p.contains(&expected_scratch), "profile: {p}");
        // Everything else is denied.
        assert!(p.contains("(deny file-write*)"), "profile: {p}");
    }

    #[test]
    fn network_denial_appends_network_deny() {
        let ws = Path::new("/tmp/castor_ws");
        let mut denied = cfg(SandboxLevel::Strict);
        denied.allow_network = Some(false);
        let p = sbpl_profile(ws, &denied);
        assert!(p.contains("(deny network*)"), "profile: {p}");
        let mut allowed = cfg(SandboxLevel::Strict);
        allowed.allow_network = Some(true);
        let p_on = sbpl_profile(ws, &allowed);
        assert!(!p_on.contains("(deny network*)"), "profile: {p_on}");
    }

    #[test]
    fn sbpl_escape_neutralizes_quotes_and_backslashes() {
        let escaped = sbpl_escape(Path::new("C:\\we\"ird"));
        // Every backslash is doubled and every quote backslash-escaped, so
        // the result carries no BARE quote (each `"` is preceded by `\`).
        assert_eq!(escaped, "C:\\\\we\\\"ird");
        // No bare double-quote survives: every quote is escaped.
        let bare_quotes: usize = escaped
            .chars()
            .filter(|c| *c == '"')
            .count();
        assert_eq!(bare_quotes, 1, "escaped: {escaped}");
        assert!(escaped.contains("\\\""), "quote must be escaped: {escaped}");
    }

    #[test]
    fn permissive_level_skips_confinement() {
        assert!(!confinement_applies(&cfg(SandboxLevel::Permissive)));
        assert!(confinement_applies(&cfg(SandboxLevel::Strict)));
        assert!(confinement_applies(&cfg(SandboxLevel::Standard)));
    }

    #[test]
    fn confined_command_wraps_under_sandbox_exec() {
        let mut cmd = std::process::Command::new("echo");
        cmd.arg("hi");
        let wrapped = confined_command(cmd, Path::new("/tmp/ws"), &cfg(SandboxLevel::Strict));
        assert_eq!(wrapped.get_program(), "sandbox-exec");
        let args: Vec<_> = wrapped.get_args().collect();
        assert_eq!(args.first().map(|a| a.to_str()), Some(Some("-p")));
        assert!(args[1].to_string_lossy().starts_with("(version 1)"));
        assert_eq!(args[2], "echo");
    }

    #[test]
    fn confined_command_passes_permissive_through() {
        let mut cmd = std::process::Command::new("echo");
        cmd.arg("hi");
        let wrapped = confined_command(cmd, Path::new("/tmp/ws"), &cfg(SandboxLevel::Permissive));
        assert_eq!(wrapped.get_program(), "echo");
    }
}
