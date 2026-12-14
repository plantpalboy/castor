//! Strict child-environment scrubbing: the environment a sandboxed child
//! (shell, codemode worker) is spawned with, derived from the sandbox knobs
//! instead of inherited wholesale.

use std::ffi::OsString;
use std::path::Path;

use crate::config::{SandboxConfig, SandboxLevel};

/// Temp-var names always pinned to the workspace scratch dir.
const TMP_VARS: [&str; 3] = ["TMP", "TEMP", "TMPDIR"];

/// The exact-name allowlist for `strict` children: only runtime-plumbing
/// variables survive, nothing else is inherited.
const STRICT_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "LANG",
    "TERM",
    "SHELL",
    "USER",
    "USERNAME",
    "LOGNAME",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GOPATH",
    "VIRTUAL_ENV",
    "NODE_PATH",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "COMMONPROGRAMFILES",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
    "TZ",
    "NO_COLOR",
    "COLORTERM",
];

/// Prefixes dropped from `standard` children (the uppercase name starts with
/// one of these).
const SECRET_PREFIXES: &[&str] = &[
    "AWS_",
    "GCP_",
    "AZURE_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GITLAB_TOKEN",
    "NPM_TOKEN",
    "CARGO_REGISTRY_TOKEN",
    "DATABASE_URL",
    "CASTOR_API_KEY",
    "CASTOR_BRAVE_API_KEY",
    "SSH_AUTH_SOCK",
];

/// Suffixes dropped from `standard` children (the uppercase name ends with
/// one of these).
const SECRET_SUFFIXES: &[&str] = &[
    "_KEY",
    "_SECRET",
    "_TOKEN",
    "_PASSWORD",
    "_PASS",
    "_CREDENTIAL",
    "_PRIVATE",
];

/// The two Castor secrets `permissive` children never inherit.
const PERMISSIVE_DROP: &[&str] = &["CASTOR_API_KEY", "CASTOR_BRAVE_API_KEY"];

/// The git-config pin names: in `strict` they are injected (sealed) unless
/// the caller lists them in `env_passthrough`, in which case the host value
/// passes through verbatim instead of the injected pin.
const GIT_CONFIG_PINS: &[&str] = &["GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"];

/// Whether an uppercase variable name matches the `standard` secret patterns.
fn is_secret_name(upper: &str) -> bool {
    SECRET_PREFIXES.iter().any(|p| upper.starts_with(p))
        || SECRET_SUFFIXES.iter().any(|s| upper.ends_with(s))
}

/// The git-config sealing a `strict` child runs with: the global config file
/// is pointed at an empty device (so `$HOME/.gitconfig` never reaches the
/// child and `git status` / `git diff` / `git log` cannot exit 128 on it) and
/// the system config is disabled outright.
fn strict_git_config_pins() -> Vec<(&'static str, &'static str)> {
    let global = if cfg!(windows) { "NUL" } else { "/dev/null" };
    vec![("GIT_CONFIG_GLOBAL", global), ("GIT_CONFIG_NOSYSTEM", "1")]
}

/// Build the environment for a sandboxed child: `TMP` / `TEMP` / `TMPDIR`
/// pinned to `scratch_tmp`, then per level:
/// - `strict`: only the exact-name allowlist (plus `LC_*`), plus
///   `SSH_AUTH_SOCK` / `SSH_AGENT_PID` when SSH is permitted and they are
///   listed in `env_passthrough`;
/// - `standard`: everything except names matching the secret patterns,
///   unless explicitly listed in `env_passthrough`;
/// - `permissive`: everything except `CASTOR_API_KEY` /
///   `CASTOR_BRAVE_API_KEY`, unless explicitly listed in `env_passthrough`.
pub fn scrubbed_child_env(
    cfg: &SandboxConfig,
    scratch_tmp: &Path,
    parent: impl Iterator<Item = (OsString, OsString)>,
) -> Vec<(OsString, OsString)> {
    let mut out = Vec::new();
    let scratch = scratch_tmp.as_os_str().to_os_string();
    for name in TMP_VARS {
        out.push((OsString::from(name), scratch.clone()));
    }
    let passthrough = |name: &str| cfg.env_passthrough.iter().any(|p| p == name);

    // `strict` children see no user git config: the pins are injected here (not
    // inherited) unless the caller explicitly passes the same variable through.
    let mut pinned: Vec<String> = Vec::new();
    if cfg.level == SandboxLevel::Strict {
        for (name, value) in strict_git_config_pins() {
            if !passthrough(name) {
                out.push((OsString::from(name), OsString::from(value)));
                pinned.push(name.to_string());
            }
        }
    }

    for (key, value) in parent {
        let name = key.to_string_lossy().into_owned();
        let upper = name.to_uppercase();
        if pinned.contains(&name) {
            continue;
        }
        let keep = match cfg.level {
            SandboxLevel::Strict => {
                STRICT_ALLOWLIST.iter().any(|a| *a == upper)
                    || upper.starts_with("LC_")
                    // A git-config pin listed in `env_passthrough` yields to the
                    // host value verbatim (the caller asked for it); other
                    // variables still need the level's own gate (SSH needs both
                    // permission and passthrough).
                    || (GIT_CONFIG_PINS.contains(&upper.as_str()) && passthrough(&name))
                    || (cfg.effective_allow_ssh()
                        && (upper == "SSH_AUTH_SOCK" || upper == "SSH_AGENT_PID")
                        && passthrough(&name))
            }
            SandboxLevel::Standard => !is_secret_name(&upper) || passthrough(&name),
            SandboxLevel::Permissive => {
                !PERMISSIVE_DROP.contains(&upper.as_str()) || passthrough(&name)
            }
        };
        if keep {
            out.push((key, value));
        }
    }
    out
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

    /// A synthetic parent env: deterministic, independent of the host.
    fn parent() -> Vec<(OsString, OsString)> {
        [
            ("PATH", "/usr/bin"),
            ("HOME", "/home/dev"),
            ("LC_ALL", "C.UTF-8"),
            ("OPENAI_API_KEY", "sk-hostile"),
            ("AWS_SECRET_ACCESS_KEY", "writ3"),
            ("GH_TOKEN", "gho_hostile"),
            ("DATABASE_URL", "postgres://x"),
            ("CASTOR_API_KEY", "castor-hostile"),
            ("CASTOR_BRAVE_API_KEY", "brave-hostile"),
            ("SSH_AUTH_SOCK", "/tmp/agent.sock"),
            ("MY_PASSWORD", "hunter2"),
            ("SAFE_BUILD_VAR", "42"),
        ]
        .into_iter()
        .map(|(k, v)| (OsString::from(k), OsString::from(v)))
        .collect()
    }

    fn names(env: &[(OsString, OsString)]) -> Vec<String> {
        env.iter()
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn strict_keeps_only_allowlist_and_pins_tmp() {
        let env = scrubbed_child_env(
            &cfg(SandboxLevel::Strict),
            Path::new("/ws/.scratch/tmp"),
            parent().into_iter(),
        );
        let n = names(&env);
        assert_eq!(
            env[0],
            (OsString::from("TMP"), OsString::from("/ws/.scratch/tmp"))
        );
        assert_eq!(
            env[1],
            (OsString::from("TEMP"), OsString::from("/ws/.scratch/tmp"))
        );
        assert_eq!(
            env[2],
            (OsString::from("TMPDIR"), OsString::from("/ws/.scratch/tmp"))
        );
        for name in &n {
            assert!(
                STRICT_ALLOWLIST.contains(&name.as_str())
                    || name.starts_with("LC_")
                    || TMP_VARS.contains(&name.as_str())
                    // The strict git-config seals injected by the scrubber
                    // (see `strict_seals_git_config_with_empty_global_and_nosystem`).
                    || name == "GIT_CONFIG_GLOBAL"
                    || name == "GIT_CONFIG_NOSYSTEM",
                "strict env leaked {name}"
            );
        }
        assert!(n.contains(&"PATH".to_string()));
        assert!(n.contains(&"LC_ALL".to_string()));
    }

    #[test]
    fn standard_strips_secret_patterns() {
        let env = scrubbed_child_env(
            &cfg(SandboxLevel::Standard),
            Path::new("/ws/.scratch/tmp"),
            parent().into_iter(),
        );
        let n = names(&env);
        for gone in [
            "OPENAI_API_KEY",
            "AWS_SECRET_ACCESS_KEY",
            "GH_TOKEN",
            "DATABASE_URL",
            "CASTOR_API_KEY",
            "CASTOR_BRAVE_API_KEY",
            "SSH_AUTH_SOCK",
            "MY_PASSWORD",
        ] {
            assert!(!n.iter().any(|x| x == gone), "standard env leaked {gone}");
        }
        assert!(n.contains(&"SAFE_BUILD_VAR".to_string()));
        assert!(n.contains(&"PATH".to_string()));
    }

    #[test]
    fn permissive_drops_only_castor_secrets() {
        let env = scrubbed_child_env(
            &cfg(SandboxLevel::Permissive),
            Path::new("/ws/.scratch/tmp"),
            parent().into_iter(),
        );
        let n = names(&env);
        assert!(!n.iter().any(|x| x == "CASTOR_API_KEY"));
        assert!(!n.iter().any(|x| x == "CASTOR_BRAVE_API_KEY"));
        // Everything else, secrets-pattern or not, survives permissive.
        assert!(n.contains(&"OPENAI_API_KEY".to_string()));
        assert!(n.contains(&"AWS_SECRET_ACCESS_KEY".to_string()));
        assert!(n.contains(&"SSH_AUTH_SOCK".to_string()));
    }

    #[test]
    fn passthrough_names_survive_the_scrub() {
        let mut c = cfg(SandboxLevel::Standard);
        c.env_passthrough = vec!["OPENAI_API_KEY".to_string(), "GH_TOKEN".to_string()];
        let env = scrubbed_child_env(&c, Path::new("/ws/.scratch/tmp"), parent().into_iter());
        let n = names(&env);
        assert!(n.contains(&"OPENAI_API_KEY".to_string()));
        assert!(n.contains(&"GH_TOKEN".to_string()));
        // Non-passthrough secrets still go.
        assert!(!n.iter().any(|x| x == "AWS_SECRET_ACCESS_KEY"));

        let mut c = cfg(SandboxLevel::Permissive);
        c.env_passthrough = vec!["CASTOR_API_KEY".to_string()];
        let env = scrubbed_child_env(&c, Path::new("/ws/.scratch/tmp"), parent().into_iter());
        let n = names(&env);
        assert!(n.contains(&"CASTOR_API_KEY".to_string()));
        assert!(!n.iter().any(|x| x == "CASTOR_BRAVE_API_KEY"));
    }

    #[test]
    fn strict_ssh_vars_need_both_permission_and_passthrough() {
        // SSH permitted but not passed through: dropped.
        let mut c = cfg(SandboxLevel::Strict);
        c.allow_ssh = Some(true);
        let env = scrubbed_child_env(&c, Path::new("/ws/.scratch/tmp"), parent().into_iter());
        let n = names(&env);
        assert!(!n.iter().any(|x| x == "SSH_AUTH_SOCK"));

        // Passed through but SSH denied: still dropped.
        let mut c = cfg(SandboxLevel::Strict);
        c.env_passthrough = vec!["SSH_AUTH_SOCK".to_string()];
        let env = scrubbed_child_env(&c, Path::new("/ws/.scratch/tmp"), parent().into_iter());
        let n = names(&env);
        assert!(!n.iter().any(|x| x == "SSH_AUTH_SOCK"));

        // Both: survives.
        let mut c = cfg(SandboxLevel::Strict);
        c.allow_ssh = Some(true);
        c.env_passthrough = vec!["SSH_AUTH_SOCK".to_string()];
        let env = scrubbed_child_env(&c, Path::new("/ws/.scratch/tmp"), parent().into_iter());
        let n = names(&env);
        assert!(n.contains(&"SSH_AUTH_SOCK".to_string()));
    }

    /// `strict` children get the git-config pins so `$HOME/.gitconfig` never
    /// reaches them (and `git status` cannot exit 128 on it): the global
    /// config points at the empty device and the system config is disabled.
    #[test]
    fn strict_seals_git_config_with_empty_global_and_nosystem() {
        let empty_global = if cfg!(windows) { "NUL" } else { "/dev/null" };
        let env = scrubbed_child_env(
            &cfg(SandboxLevel::Strict),
            Path::new("/ws/.scratch/tmp"),
            parent().into_iter(),
        );
        let pin = |name: &str| {
            env.iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.to_string_lossy().into_owned())
        };
        assert_eq!(pin("GIT_CONFIG_GLOBAL").as_deref(), Some(empty_global));
        assert_eq!(pin("GIT_CONFIG_NOSYSTEM").as_deref(), Some("1"));
    }

    /// An explicit `env_passthrough` entry for a git-config pin wins over the
    /// injected value (the caller asked for that variable verbatim).
    #[test]
    fn strict_git_config_pins_yield_to_env_passthrough() {
        let mut c = cfg(SandboxLevel::Strict);
        c.env_passthrough = vec!["GIT_CONFIG_GLOBAL".to_string()];
        // The synthetic parent carries its own copy of both pins so the
        // passthrough value is observable regardless of the host env.
        let parent_with_pin = vec![
            (OsString::from("PATH"), OsString::from("/usr/bin")),
            (
                OsString::from("GIT_CONFIG_GLOBAL"),
                OsString::from("/host/gitconfig"),
            ),
            (OsString::from("GIT_CONFIG_NOSYSTEM"), OsString::from("0")),
        ];
        let env = scrubbed_child_env(
            &c,
            Path::new("/ws/.scratch/tmp"),
            parent_with_pin.into_iter(),
        );
        let global: Vec<_> = env
            .iter()
            .filter(|(k, _)| k == "GIT_CONFIG_GLOBAL")
            .collect();
        // The passed-through value survives exactly once; the injected pin is
        // suppressed; `GIT_CONFIG_NOSYSTEM` (not passed through) stays pinned.
        assert_eq!(global.len(), 1);
        assert_eq!(
            global[0].1.to_string_lossy(),
            "/host/gitconfig",
            "passthrough must win over the injected pin"
        );
        assert!(
            env.iter()
                .any(|(k, v)| k == "GIT_CONFIG_NOSYSTEM" && v == "1")
        );
    }

    /// Non-strict levels never inject the git-config pins.
    #[test]
    fn non_strict_levels_do_not_inject_git_config_pins() {
        for level in [SandboxLevel::Standard, SandboxLevel::Permissive] {
            let env = scrubbed_child_env(
                &cfg(level),
                Path::new("/ws/.scratch/tmp"),
                parent().into_iter(),
            );
            assert!(
                !env.iter().any(|(k, _)| k == "GIT_CONFIG_GLOBAL"),
                "{level} must not inject GIT_CONFIG_GLOBAL"
            );
            assert!(
                !env.iter().any(|(k, _)| k == "GIT_CONFIG_NOSYSTEM"),
                "{level} must not inject GIT_CONFIG_NOSYSTEM"
            );
        }
    }
}
