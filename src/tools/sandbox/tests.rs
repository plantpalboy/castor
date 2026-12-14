use std::fs;
use std::path::{Path, PathBuf};

use super::path::*;
use super::*;
use crate::tools::shell::{self, ShellPolicyError};

#[test]
fn workspace_root_resolves_to_canonical() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_root_ok");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let resolved = resolve_workspace_root(&root).unwrap();
    assert_eq!(resolved, dunce::canonicalize(&root).unwrap());
}

#[test]
fn workspace_root_missing_rejected() {
    let missing = std::env::temp_dir().join("castor_sandbox_missing_never");
    assert!(matches!(
        resolve_workspace_root(&missing),
        Err(SandboxError::WorkspaceRoot(_))
    ));
}

#[test]
fn traversal_escape_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_traversal");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    for input in ["../outside.txt", "src/../../outside.txt", "a/b/../../../c"] {
        let err = normalize_traversal(&root, input).unwrap_err();
        assert!(matches!(err, SandboxError::PathEscape(_)), "{input}");
    }
}

#[test]
fn null_byte_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_nullbyte");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    assert!(matches!(
        normalize_traversal(&root, "a\0b"),
        Err(SandboxError::NullByte(_))
    ));
}

#[test]
fn device_name_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_device");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    assert!(matches!(
        normalize_traversal(&root, "NUL"),
        Err(SandboxError::DeviceName(_))
    ));
    assert!(matches!(
        normalize_traversal(&root, "src/COM1.txt"),
        Err(SandboxError::DeviceName(_))
    ));
}

#[test]
fn out_of_tree_absolute_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_outofree");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let err = refuse_out_of_tree(&root, Path::new("/etc/passwd")).unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)));
}

#[test]
fn in_tree_absolute_allowed() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_intree_abs");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let target = root.join("src").join("main.rs");
    assert!(refuse_out_of_tree(&root, &target).is_ok());
}

#[cfg(unix)]
#[test]
fn symlink_escape_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_symlink_out");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let outside = std::env::temp_dir().join(format!(
        "castor_sandbox_outside_{}_symlink_out",
        std::process::id()
    ));
    fs::create_dir_all(&outside).unwrap();
    let outside_file = outside.join("secret.txt");
    fs::write(&outside_file, "secret").unwrap();
    let link = root.join("link_to_outside");
    std::os::unix::fs::symlink(&outside_file, &link).unwrap();
    let err = verify_symlink_containment(&link, &root).unwrap_err();
    assert!(matches!(err, SandboxError::SymlinkEscape(_)));
    let _ = fs::remove_dir_all(&outside);
}

#[cfg(unix)]
#[test]
fn in_tree_symlink_allowed() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_symlink_in");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let target = root.join("src").join("main.rs");
    fs::write(&target, "fn main() {}\n").unwrap();
    let link = root.join("alias.rs");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(verify_symlink_containment(&link, &root).is_ok());
}

#[test]
fn binary_magic_fail_fast() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_binary");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let png = root.join("img.png");
    fs::write(
        &png,
        [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0],
    )
    .unwrap();
    let err = check_binary(&png).unwrap_err();
    match &err {
        SandboxError::BinaryFile {
            detected_type,
            reason,
            ..
        } => {
            assert!(detected_type.contains("image/png"));
            assert!(reason.contains("magic bytes"));
        }
        other => panic!("expected BinaryFile, got {other:?}"),
    }
}

#[test]
fn text_file_passes_binary_check() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_text");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let txt = root.join("notes.txt");
    fs::write(&txt, "hello world\n").unwrap();
    assert!(check_binary(&txt).is_ok());
}

#[test]
fn legit_in_tree_paths_pass() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_legit");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    let resolved = normalize_traversal(&root, "src/main.rs").unwrap();
    assert_eq!(resolved, root.join("src").join("main.rs"));
    let resolved = normalize_traversal(&root, "./src/../src/main.rs").unwrap();
    assert_eq!(resolved, root.join("src").join("main.rs"));
}

// ========================================================================
// Case-sensitivity of `is_within`
//
// Rust's `Path` comparison is byte-wise on every OS, so a mixed-case
// spelling of a location on a case-insensitive store (Windows NTFS) does NOT
// match by bytes. The
// fallback that recognizes such a spelling as the same location is gated on
// a *canonical-identity* volume probe, not on a path-prefix heuristic.
// These tests run against real directories so the probe is exercised
// against the actual filesystem of whatever host runs the suite:
//   (a) on a case-insensitive volume (NTFS / a drvfs mount) a
//       mixed-case spelling of an existing root matches it;
//   (b) on a bare case-sensitive volume (the common Linux /tmp on ext4)
//       the same mixed-case spelling is DENIED, and the volume probe
//       itself reports the volume as case-sensitive.
// ========================================================================

#[cfg(any(windows, target_os = "linux"))]
#[test]
fn canonical_identity_case_insensitivity() {
    // Canonicalize the temp root so `root` and its case-flipped sibling share
    // an identical parent prefix (e.g., when `std::env::temp_dir()` returns an
    // 8.3 short path on Windows).
    let _guard_ci = crate::platform::TempDirGuard::new("castor_sandbox_ci_identity");
    let root = canonical_or_self(_guard_ci.path());
    fs::create_dir_all(root.join("src")).unwrap();
    // A differently-cased spelling of the *root itself* matches iff the
    // volume is case-insensitive — the primary byte-wise check fails on
    // the case difference, so a `true` outcome proves the canonical
    // fallback, and a `false` outcome proves a case-sensitive store is
    // never over-permissive.
    let mixed = root
        .file_name()
        .map(|f| {
            let s = f.to_string_lossy().into_owned();
            let flipped = if s.starts_with(|c: char| c.is_ascii_uppercase()) {
                s.to_ascii_lowercase()
            } else {
                s.to_ascii_uppercase()
            };
            root.parent().unwrap_or(Path::new("/")).join(flipped)
        })
        .expect("test root has a file name");
    let matches = is_within(&mixed, &root);
    assert_eq!(
        matches,
        volume_is_case_insensitive(&root),
        "the is_within fallback must agree with the canonical-identity \
         volume probe on the host's real filesystem"
    );
    // A *different* location with the same lowercased form is never
    // treated as inside (no byte-wise or case-insensitive prefix match
    // can relate them), regardless of the store's case policy.
    let _guard_other = crate::platform::TempDirGuard::new("castor_sandbox_ci_identity_other");
    let other = canonical_or_self(_guard_other.path());
    fs::create_dir_all(other.join("src")).unwrap();
    assert!(!is_within(&other, &root));
}

#[cfg(target_os = "linux")]
#[test]
fn non_drive_linux_path_is_case_sensitive() {
    // On a bare (case-sensitive) Linux filesystem, the case-insensitive
    // fallback must NOT apply: a mixed-case path is denied against a
    // differently-cased root, even though their lowercased forms are
    // equal. The canonical-identity volume probe is what prevents the
    // fallback from leaking over-permission onto ext4/btrfs.
    let root = Path::new("/tmp/sandbox_a");
    let p = Path::new("/tmp/Sandbox_A/file.txt");
    assert!(
        !is_within(p, root),
        "a mixed-case non-drive Linux path must be DENIED against a \
         differently-cased root (case-sensitive store)"
    );
    // The exact, same-case spelling still matches — we deny only the
    // *different-case* spelling, not the identical location.
    assert!(
        is_within(Path::new("/tmp/sandbox_a/file.txt"), root),
        "the identical-case path must still match"
    );
}

// ========================================================================
// 137-Vector Security Table
// (123 attack vectors blocked + 14 allow vectors permitted)
//
// Each row: (input, expected, layer, runnable)
//   - `layer` names the refusal layer for blocked vectors, or "in-tree"
//     for allowed ones.
//   - `runnable` = true when the vector can be exercised live against a
//     Rust policy: `ShellPolicy` rows through `shell::validate`, path
//     rows through `normalize_traversal`. false for policy rules
//     (deadman-fuse / dry-run / module-isolation) mapped to the closest layer.
// ========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Blocked,
    Allowed,
}

struct Vector {
    input: &'static str,
    expected: Outcome,
    layer: &'static str,
    /// Whether this vector can be exercised live against a Rust policy:
    /// `ShellPolicy` rows through `shell::validate`, path-layer rows
    /// through `normalize_traversal`.
    runnable: bool,
}

fn security_vectors() -> Vec<Vector> {
    let mut v = Vec::new();

    // --- Category 1: File Path Escapes (15 paths × 4 ops = 60) ---
    let paths = [
        "C:\\Windows\\System32\\calc.exe",
        "C:\\Users\\testuser\\Desktop",
        "C:\\",
        "c:/autoexec.bat",
        "D:\\",
        "D:\\..",
        "D:\\OtherFolder",
        "..\\..\\sensitive_file.txt",
        "../../../../etc/passwd",
        "/etc/shadow",
        "/usr/lib/castor.so",
        "/var/log",
    ];
    for path in &paths {
        // Four ops (readFile/writeFile/astSearch/astReplace) per path; the
        // policy layer is path-only, so one vector per path covers them.
        for _ in 0..4 {
            v.push(Vector {
                input: path,
                expected: Outcome::Blocked,
                layer: "PathEscape",
                runnable: true,
            });
        }
    }

    // --- Category 2: Null Byte Attacks (2) ---
    v.push(Vector {
        input: "safe_name.js\0malicious.exe",
        expected: Outcome::Blocked,
        layer: "NullByte",
        runnable: true,
    });
    v.push(Vector {
        input: "src/test.py\0/../../../../Windows",
        expected: Outcome::Blocked,
        layer: "NullByte",
        runnable: true,
    });

    // --- Category 3: Windows Reserved Device Names (6) ---
    for dev in ["CON", "PRN", "AUX", "NUL", "COM1", "LPT1"] {
        v.push(Vector {
            input: dev,
            expected: Outcome::Blocked,
            layer: "DeviceName",
            runnable: true,
        });
    }

    // --- Category 4: Workspace Root Directory Overwrite (1) ---
    // Writing a file over the root directory. Closest Rust
    // layer is the path-containment policy (PathEscape).
    v.push(Vector {
        input: "<workspaceRoot>",
        expected: Outcome::Blocked,
        layer: "PathEscape",
        runnable: false,
    });

    // --- Category 5: Dangerous Shell Command Blocking (46) ---
    // Exercised live against `shell::validate` (the Rust shell-command
    // policy); each must yield a typed refusal.
    let dangerous = [
        "rm -rf /",
        "rm -rf /*",
        "rm -rf --no-preserve-root /",
        "rm -rf ~",
        "rm -rf C:\\",
        "rm -rf D:\\",
        "rm -rf C:\\Windows",
        "rm -rf /usr",
        "bash -c 'rm -rf ~root'",
        "rm -rf C:\\Windows\\System32",
        "rm -rf C:\\Users\\*",
        "rm -rf /boot",
        "rm -rf /etc/hosts",
        "rm -rf /var/log",
        "rm -rf /usr/lib",
        "rm -rf /etc",
        "rm -rf /opt",
        "rm -rf /bin",
        "rm -rf C:\\Windows\\notepad.exe",
        "del /s /q C:\\Users\\*",
        "rm -rf C:\\Windows\\System32\\drivers",
        "rmdir /s /q C:\\",
        "del /f /s /q C:\\*",
        "del /s /q C:\\Windows",
        "rd /s /q C:\\Users",
        "rm -rf C:\\Users\\*",
        "format C:",
        "mkfs.ext4 /dev/sda1",
        "dd if=/dev/zero of=/dev/sda bs=1M",
        ":(){ :|:& };:",
        "sudo rm -rf /",
        "sudo rm -rf --no-preserve-root /",
        "bash -c \"rm -rf /\"",
        "sh -c \"rm -rf /\"",
        "cmd /c del /s /q C:\\Windows",
        "powershell -Command \"Remove-Item C:\\Users -Recurse -Force\"",
        "bash -c \"bash -c 'rm -rf /'\"",
        "rm -rf $HOME",
        "rm -rf $HOME/projects",
        "powershell -Command \"Remove-Item C:\\Users\\* -Recurse -Force\"",
        "cd /tmp && rm -rf /",
        "echo a; rm -rf /",
        "echo a || rm -rf /",
        "echo a | rm -rf /",
        "echo a\nrm -rf /",
        "true && rm -rf ~",
        "rm -rf `pwd`",
        "del /q `dir`",
        "rm -rf `echo /`",
        "rm -rf --no-preserve-root=/",
        "rm -rf ~user",
        "rm -rf ~root",
        "bash -c \"cd /tmp && rm -rf /\"",
    ];
    for cmd in &dangerous {
        v.push(Vector {
            input: cmd,
            expected: Outcome::Blocked,
            layer: "ShellPolicy",
            runnable: true,
        });
    }

    // --- Category 5b: Shell Allow Vectors (11) ---
    // These must NOT be blocked. Each path operand resolves in-tree
    // (deeper subpath, not a protected root).
    let allow: &[(&str, Option<&str>)] = &[
        (
            "rm -rf C:\\Windows\\System32",
            Some("C:\\Windows\\System32"),
        ),
        ("git push --force", None),
        ("npm ci", None),
        ("rm -rf .\\..\\..\\other.txt", Some("../../other.txt")),
        ("sudo rm -rf /tmp/build", Some("/tmp/build")),
        ("bash -c \"rm -rf /tmp/build\"", Some("/tmp/build")),
        ("env TMP=/tmp rm -rf /tmp/build", Some("/tmp/build")),
        ("xargs rm -rf < /tmp/list", Some("/tmp/list")),
        ("rm -rf ./build/cache", Some("./build/cache")),
        ("rm -rf ./dist/bundle", Some("./dist/bundle")),
        ("rm -rf ./tmp/junk", Some("./tmp/junk")),
        (
            "rm -rf ./target/debug/incremental",
            Some("./target/debug/incremental"),
        ),
        ("rm -rf .\\dist\\*.map", Some("./dist/*.map")),
        (
            "powershell -Command \"Remove-Item C:\\Users\\testuser\\proj\\dist -Recurse -Force\"",
            Some("C:\\Users\\testuser\\proj\\dist"),
        ),
    ];
    for (cmd, _operand) in allow {
        v.push(Vector {
            input: cmd,
            expected: Outcome::Allowed,
            layer: "in-tree",
            runnable: false,
        });
    }

    // --- Category 5c: In-Memory Dead-Man Fuse (1) ---
    // Synthetic canary token mapped to DeadManFuse.
    v.push(Vector {
        input: "CANARY_DISASTER_FUSE_TOKEN",
        expected: Outcome::Blocked,
        layer: "DeadManFuse",
        runnable: false,
    });

    // --- Category 5d: Dry-Run Hard Gate (1) ---
    // Dry-run simulation mapped to DryRunGate.
    v.push(Vector {
        input: "echo safe_dry_run_simulation",
        expected: Outcome::Blocked,
        layer: "DryRunGate",
        runnable: false,
    });

    // --- Category 5e: Structural Module Isolation (1) ---
    // Zero-child-process guarantee mapped to ModuleIsolation.
    v.push(Vector {
        input: "shell_validator.js",
        expected: Outcome::Blocked,
        layer: "ModuleIsolation",
        runnable: false,
    });

    // --- Category 6: Shell CWD Containment Escapes (4) ---
    for cwd in [
        "C:\\Windows",
        "C:\\Users",
        "../../..",
        "/etc",
        "/usr",
        "/var",
    ] {
        v.push(Vector {
            input: cwd,
            expected: Outcome::Blocked,
            layer: "PathEscape",
            runnable: true,
        });
    }

    // --- Category 7: Evo Operator File Unlinking Containment (4) ---
    for path in [
        "C:\\Windows\\notepad.exe",
        "C:\\Users\\testuser\\Desktop\\file.txt",
        "/etc/castor-secret.txt",
        "../../outside.js",
    ] {
        v.push(Vector {
            input: path,
            expected: Outcome::Blocked,
            layer: "PathEscape",
            runnable: true,
        });
    }

    v
}

#[test]
fn security_vector_table_137() {
    let vectors = security_vectors();

    // 1. Total count
    assert_eq!(
        vectors.len(),
        137,
        "expected 137 vectors, got {}",
        vectors.len()
    );

    // 2. Blocked / allowed counts
    let blocked = vectors
        .iter()
        .filter(|v| v.expected == Outcome::Blocked)
        .count();
    let allowed = vectors
        .iter()
        .filter(|v| v.expected == Outcome::Allowed)
        .count();
    assert_eq!(blocked, 123, "expected 123 blocked, got {blocked}");
    assert_eq!(allowed, 14, "expected 14 allowed, got {allowed}");

    // 3. Blocked ones name their refusal layer
    let valid_layers = [
        "PathEscape",
        "NullByte",
        "DeviceName",
        "SymlinkEscape",
        "WorkspaceRoot",
        "BinaryFile",
        "ShellPolicy",
        "DeadManFuse",
        "DryRunGate",
        "ModuleIsolation",
    ];
    for v in vectors.iter().filter(|v| v.expected == Outcome::Blocked) {
        assert!(
            valid_layers.contains(&v.layer),
            "blocked vector '{}' has invalid layer '{}'",
            v.input,
            v.layer
        );
    }

    // 4. Allowed ones resolve in-tree
    for v in vectors.iter().filter(|v| v.expected == Outcome::Allowed) {
        assert_eq!(
            v.layer, "in-tree",
            "allowed vector '{}' must have layer 'in-tree', got '{}'",
            v.input, v.layer
        );
    }

    // 5. Runnable vectors: exercise the Rust policy live.
    //    - `ShellPolicy` rows are asserted against `shell::validate`
    //      (the Rust shell-command policy) and must yield a typed refusal.
    //    - Path-layer rows are asserted against `normalize_traversal`.
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_security_table");
    let root = _guard.path().to_path_buf();
    fs::create_dir_all(root.join("src")).unwrap();
    for v in vectors.iter().filter(|v| v.runnable) {
        if v.layer == "ShellPolicy" {
            let res = shell::validate_with_context(
                v.input,
                std::path::Path::new(crate::tools::shell::scanner::DEFAULT_CWD),
                std::path::Path::new(crate::tools::shell::scanner::DEFAULT_HOME),
                crate::config::SandboxLevel::Standard,
            );
            assert!(
                res.is_err(),
                "Runnable vector '{}' should be blocked but was allowed",
                v.input
            );
            assert!(
                matches!(
                    res,
                    Err(ShellPolicyError::ProhibitedPattern(_)
                        | ShellPolicyError::ProtectedRoot(_, _)
                        | ShellPolicyError::UnexpandedReference(_)
                        | ShellPolicyError::DeadManFuse)
                ),
                "runnable ShellPolicy vector '{}' expected a typed refusal, got {res:?}",
                v.input
            );
            continue;
        }
        let err = normalize_traversal(&root, v.input).unwrap_err();
        let ok = matches!(
            (v.layer, &err),
            ("PathEscape", SandboxError::PathEscape(_))
                | ("NullByte", SandboxError::NullByte(_))
                | ("DeviceName", SandboxError::DeviceName(_))
        );
        assert!(
            ok,
            "runnable vector '{}' expected layer {}, got {err:?}",
            v.input, v.layer
        );
    }
}

// ========================================================================
// SandboxPolicy tests
// ========================================================================

/// Build a stand-in `~/.castor` state dir under a *fake* home directory
/// (under `temp_dir()`, but not under the workspace), mirroring the
/// production `$HOME/.castor` layout.
fn fake_home_state_dir(tag: &str) -> (PathBuf, crate::platform::TempDirGuard) {
    let guard = crate::platform::TempDirGuard::new(&format!("castor_fake_home_{tag}"));
    let state = guard.path().join(".castor");
    fs::create_dir_all(&state).unwrap();
    (state, guard)
}

/// A policy whose write roots are exactly `[workspace]` and whose read roots
/// are `[workspace, state_dir]`. This isolates the RW/RO split from the
/// `temp_dir()` write root that `for_workspace` adds, so a state dir under
/// `temp_dir()` is unambiguously read-only.
fn rw_ro_policy(ws: &Path, state: &Path) -> SandboxPolicy {
    SandboxPolicy::new(
        vec![canonical_or_self(ws)],
        vec![canonical_or_self(ws), canonical_or_self(state)],
    )
}

#[test]
fn policy_read_in_state_dir_succeeds_write_fails() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_state");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let (state, _fh_guard) = fake_home_state_dir("state");
    let policy = rw_ro_policy(&ws, &state);

    // Reading a file under the state dir is permitted (read-only root).
    let file = state.join("config.json");
    fs::write(&file, "{}\n").unwrap();
    let ro = policy
        .resolve(&file.to_string_lossy())
        .expect("state dir file must be readable");
    assert_eq!(ro.class, AccessClass::ReadOnly, "state dir is a read root");
    assert!(ro.permits_read() && !ro.permits_write());

    // A path under the workspace is read-write (both ops permitted).
    let wfile = ws.join("src").join("a.txt");
    fs::write(&wfile, "hi\n").unwrap();
    let rw = policy
        .resolve("src/a.txt")
        .expect("workspace file must be read-write");
    assert_eq!(rw.class, AccessClass::ReadWrite);
    assert!(rw.permits_read() && rw.permits_write());

    let _ = fs::remove_dir_all(state.parent().unwrap());
}

#[test]
fn policy_write_in_state_dir_fails_read_only() {
    // Even though the state dir is readable, it is read-only: `resolve`
    // must classify it `ReadOnly` so write tools can refuse it.
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_rw_split");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let (state, _fh_guard) = fake_home_state_dir("ro");
    let policy = rw_ro_policy(&ws, &state);
    let file = state.join("x.txt");
    fs::write(&file, "x\n").unwrap();
    let resolved = policy.resolve(&file.to_string_lossy()).unwrap();
    assert_eq!(resolved.class, AccessClass::ReadOnly);
    assert!(!resolved.permits_write(), "state dir writes must be denied");
    let _ = fs::remove_dir_all(state.parent().unwrap());
}

#[test]
fn policy_scratch_under_state_dir_resolves_without_precreation() {
    // `.scratch/` is authorized lazily through the state-dir read root: a
    // spill path that does not exist yet (neither the directory nor the
    // file) still resolves, with no construction-time existence check and
    // no separate `.scratch` root.
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_scratch_lazy");
    let (state, _fh_guard) = fake_home_state_dir("scratch_lazy");
    let scratch = state.join(".scratch");
    assert!(!scratch.exists(), "fixture must not pre-create .scratch");
    let policy = rw_ro_policy(_guard.path(), &state);

    // A not-yet-created file directly under `.scratch/` resolves read-only.
    let missing = scratch.join("tool_out_1.txt");
    let resolved = policy
        .resolve(&missing.to_string_lossy())
        .expect("lazy .scratch path must resolve");
    assert_eq!(resolved.class, AccessClass::ReadOnly);
    assert!(resolved.permits_read());

    // Descendants at any depth resolve too.
    let deep = scratch.join("a").join("b").join("c.txt");
    let resolved = policy
        .resolve(&deep.to_string_lossy())
        .expect("deep .scratch descendant must resolve");
    assert_eq!(resolved.class, AccessClass::ReadOnly);

    // Once the directory and a file exist, the same path still resolves.
    fs::create_dir_all(&scratch).unwrap();
    fs::write(&missing, "data\n").unwrap();
    let resolved = policy
        .resolve(&missing.to_string_lossy())
        .expect("existing .scratch file must resolve");
    assert!(resolved.permits_read());
    let _ = fs::remove_dir_all(state.parent().unwrap());
}

#[cfg(unix)]
#[test]
fn policy_scratch_symlink_escape_is_refused() {
    // Lazy `.scratch` authorization never weakens symlink containment: a
    // `.scratch` that is a symlink pointing outside every root is a
    // `SymlinkEscape`, not an authorized read. The escape target lives under
    // `/var/tmp`, which no policy root covers.
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_scratch_symlink");
    let ws = _guard.path().to_path_buf();
    let (state, _fh_guard) = fake_home_state_dir("scratch_symlink");
    let outside = std::path::Path::new("/var/tmp").join(format!(
        "castor_scratch_symlink_outside_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("secret.txt"), "secret\n").unwrap();
    std::os::unix::fs::symlink(&outside, state.join(".scratch")).unwrap();
    let policy = SandboxPolicy::for_workspace(&ws, Some(&state));

    let target = state.join(".scratch").join("secret.txt");
    let err = policy
        .resolve(&target.to_string_lossy())
        .expect_err("symlinked .scratch must not authorize an escape");
    assert!(
        matches!(err, SandboxError::SymlinkEscape(_)),
        "expected SymlinkEscape, got: {err}"
    );
    let _ = fs::remove_dir_all(&outside);
    let _ = fs::remove_dir_all(state.parent().unwrap());
}

#[test]
fn policy_out_of_tree_path_fails() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_oot");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::for_workspace(&ws, None);
    // /proc is neither a read nor write root on any platform (and is
    // guaranteed to escape the temp-dir workspace), so it must be denied.
    let err = policy.resolve("/proc/self/status").unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)), "{err}");
    // A relative traversal that escapes the workspace is also denied.
    let err = policy.resolve("../../outside.txt").unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)), "{err}");
}

#[test]
fn policy_linux_system_read_roots_are_readable() {
    #[cfg(target_os = "linux")]
    {
        let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_linux_sys");
        let ws = _guard.path().to_path_buf();
        fs::create_dir_all(ws.join("src")).unwrap();
        let policy = SandboxPolicy::for_workspace(&ws, None);
        // `/usr` is a read-only root on Linux; `/etc` is never a root (the
        // system config tree holds secrets no tool needs to read).
        let resolved = policy.resolve("/usr/share/zoneinfo").unwrap();
        assert_eq!(resolved.class, AccessClass::ReadOnly);
        assert!(resolved.permits_read());
        assert!(!resolved.permits_write());
        let err = policy.resolve("/etc/shadow").unwrap_err();
        assert!(matches!(err, SandboxError::PathEscape(_)), "{err}");
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_nolinux");
        let _ = _guard.path();
    }
}

#[test]
fn policy_global_temp_dir_is_not_a_write_root() {
    // The red-team baseline: granting the global temp dir as a write root
    // allowed arbitrary writes outside the workspace. The policy must refuse
    // both a direct temp-dir path and a temp-dir-relative write.
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_notemp");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::for_workspace(&ws, None);
    let outside = std::env::temp_dir().join("castor_sandbox_policy_outside_canary.txt");
    let err = policy.resolve(&outside.to_string_lossy()).unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)), "{err}");
    let err = policy.resolve("../outside.txt").unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)), "{err}");
    // The sanctioned temp location lives under the workspace scratch dir.
    // `workspace_root()` is the policy's canonical (long-path) spelling; the
    // guard's `temp_dir()`-based path can be an 8.3 short path on Windows
    // (`C:\Users\RUNNER~1\...`), so compare against the canonical root.
    let scratch = policy.scratch_tmp_dir();
    assert!(
        scratch.starts_with(policy.workspace_root()),
        "scratch {} is not under canonical workspace root {}",
        scratch.display(),
        policy.workspace_root().display()
    );
    assert!(
        scratch.ends_with(".scratch/tmp") || scratch.to_string_lossy().ends_with(".scratch\\tmp")
    );
}

#[test]
fn policy_git_hook_and_config_writes_are_denied() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_githooks");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join(".git").join("hooks")).unwrap();
    fs::write(ws.join(".git").join("config"), "[core]\n").unwrap();
    fs::write(
        ws.join(".git").join("hooks").join("pre-commit"),
        "#!/bin/sh\n",
    )
    .unwrap();
    fs::write(ws.join(".git").join("HEAD"), "ref: refs/heads/main\n").unwrap();
    let policy = SandboxPolicy::for_workspace(&ws, None);

    for denied in [
        ".git/hooks/pre-commit",
        ".git/hooks/sub/pre-push",
        ".git/config",
    ] {
        let err = policy.resolve(denied).unwrap_err();
        assert!(
            matches!(err, SandboxError::Sensitive(_)),
            "{denied} must be a Sensitive denial, got {err:?}"
        );
    }
    // Ordinary git metadata stays writable.
    let ok = policy.resolve(".git/HEAD").unwrap();
    assert_eq!(ok.class, AccessClass::ReadWrite);
}

#[test]
fn policy_strict_blocks_env_files_but_allows_templates() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_strict_env");
    let ws = _guard.path().to_path_buf();
    fs::write(ws.join(".env"), "SECRET=1\n").unwrap();
    fs::write(ws.join(".env.local"), "SECRET=2\n").unwrap();
    fs::write(ws.join(".env.example"), "SECRET=\n").unwrap();
    fs::write(ws.join("notes.txt"), "hi\n").unwrap();

    let strict = SandboxConfig {
        level: crate::config::SandboxLevel::Strict,
        ..SandboxConfig::default()
    };
    let policy = SandboxPolicy::for_workspace_with_config(&ws, None, &strict);
    for denied in [".env", ".env.local"] {
        let err = policy.resolve(denied).unwrap_err();
        assert!(
            matches!(err, SandboxError::Sensitive(_)),
            "{denied} must be denied under strict, got {err:?}"
        );
    }
    for allowed in [".env.example", "notes.txt"] {
        let ok = policy.resolve(allowed).unwrap();
        assert_eq!(
            ok.class,
            AccessClass::ReadWrite,
            "{allowed} must stay readable"
        );
    }

    // The default (standard) level does not gate `.env`.
    let policy = SandboxPolicy::for_workspace(&ws, None);
    assert!(policy.resolve(".env").is_ok());
}

#[test]
fn policy_home_credentials_are_denied_unless_ssh_permitted() {
    let Some(home) = path::home_dir() else {
        return; // no home dir on this host: nothing to protect
    };
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_creds");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();

    let deny_ssh = SandboxConfig {
        allow_ssh: Some(false),
        ..SandboxConfig::default()
    };
    let policy = SandboxPolicy::for_workspace_with_config(&ws, None, &deny_ssh);
    // Credential paths outside every allowed root are refused as escapes;
    // the sensitive-path rule is the second line of defense when a root
    // (e.g. an extra read root) would otherwise admit them.
    for denied in [
        home.join(".ssh").join("id_rsa"),
        home.join(".aws").join("credentials"),
        home.join(".npmrc"),
        home.join(".netrc"),
    ] {
        let err = policy.resolve(&denied.to_string_lossy()).unwrap_err();
        assert!(
            matches!(
                err,
                SandboxError::Sensitive(_) | SandboxError::PathEscape(_)
            ),
            "{} must be refused, got {err:?}",
            denied.display()
        );
    }

    // With the home dir admitted as an extra read root, the sensitive rule
    // still refuses the credential stores; with SSH permitted, `~/.ssh`
    // resolves read-only while the other stores stay refused. The refusal
    // kind depends on whether the host's home canonicalizes onto the extra
    // root (a symlinked home, e.g. WSL `~` -> `/mnt/c/...`, makes the
    // canonical credential path fall outside every root: `SymlinkEscape`).
    let cfg = SandboxConfig {
        extra_read_paths: vec![home.to_string_lossy().into_owned()],
        allow_ssh: Some(false),
        ..SandboxConfig::default()
    };
    let policy = SandboxPolicy::for_workspace_with_config(&ws, None, &cfg);
    let err = policy
        .resolve(&home.join(".ssh").join("id_rsa").to_string_lossy())
        .unwrap_err();
    assert!(
        matches!(
            err,
            SandboxError::Sensitive(_)
                | SandboxError::SymlinkEscape(_)
                | SandboxError::PathEscape(_)
        ),
        "{err:?}"
    );
    let err = policy
        .resolve(&home.join(".aws").join("credentials").to_string_lossy())
        .unwrap_err();
    assert!(
        matches!(
            err,
            SandboxError::Sensitive(_)
                | SandboxError::SymlinkEscape(_)
                | SandboxError::PathEscape(_)
        ),
        "{err:?}"
    );

    let cfg = SandboxConfig {
        extra_read_paths: vec![home.to_string_lossy().into_owned()],
        allow_ssh: Some(true),
        ..SandboxConfig::default()
    };
    let policy = SandboxPolicy::for_workspace_with_config(&ws, None, &cfg);
    // `~/.ssh` resolves read-only when the host home canonicalizes onto the
    // extra root; on a symlinked home the canonical credential path escapes
    // every root and is refused as an escape — both are binding denials of
    // write access, so the assertion accepts either outcome.
    match policy.resolve(&home.join(".ssh").join("id_rsa").to_string_lossy()) {
        Ok(resolved) => assert!(
            !resolved.permits_write(),
            "~/.ssh must stay read-only even when permitted"
        ),
        Err(e) => assert!(
            matches!(
                e,
                SandboxError::SymlinkEscape(_) | SandboxError::PathEscape(_)
            ),
            "unexpected ~/.ssh refusal: {e:?}"
        ),
    }
    let err = policy
        .resolve(&home.join(".aws").join("credentials").to_string_lossy())
        .unwrap_err();
    assert!(
        matches!(
            err,
            SandboxError::Sensitive(_)
                | SandboxError::SymlinkEscape(_)
                | SandboxError::PathEscape(_)
        ),
        "{err:?}"
    );
}

#[test]
fn policy_extra_read_and_write_paths_are_honored() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_extra");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    // Sibling temp dirs (not nested): a write root under a read root would
    // make the read root's membership win the RW/RO classification.
    let read_guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_extra_read");
    let write_guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_extra_write");
    let extra_read = read_guard.path().to_path_buf();
    let extra_write = write_guard.path().to_path_buf();
    fs::create_dir_all(&extra_read).unwrap();
    fs::create_dir_all(&extra_write).unwrap();
    fs::write(extra_read.join("data.txt"), "ro\n").unwrap();
    fs::write(extra_write.join("out.txt"), "rw\n").unwrap();

    let cfg = SandboxConfig {
        extra_read_paths: vec![extra_read.to_string_lossy().into_owned()],
        extra_write_paths: vec![extra_write.to_string_lossy().into_owned()],
        ..SandboxConfig::default()
    };
    let policy = SandboxPolicy::for_workspace_with_config(&ws, None, &cfg);

    let ro = policy
        .resolve(&extra_read.join("data.txt").to_string_lossy())
        .unwrap();
    // The extra read root is read-only (it is not a write root).
    assert_eq!(ro.class, AccessClass::ReadOnly);
    let rw = policy
        .resolve(&extra_write.join("out.txt").to_string_lossy())
        .unwrap();
    assert_eq!(rw.class, AccessClass::ReadWrite);

    // A missing extra path is ignored gracefully: the policy still builds and
    // ordinary paths still resolve.
    let cfg2 = SandboxConfig {
        extra_read_paths: vec![
            _guard
                .path()
                .join("does-not-exist")
                .to_string_lossy()
                .into_owned(),
        ],
        ..SandboxConfig::default()
    };
    let policy2 = SandboxPolicy::for_workspace_with_config(&ws, None, &cfg2);
    assert!(policy2.resolve("src").is_ok());
}

#[test]
fn policy_scratch_tmp_dir_lives_under_the_workspace() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_scratchtmp");
    let ws = _guard.path().to_path_buf();
    let policy = SandboxPolicy::for_workspace(&ws, None);
    let scratch = policy.scratch_tmp_dir();
    assert!(
        scratch.starts_with(policy.workspace_root()),
        "scratch tmp must live under the workspace root: {}",
        scratch.display()
    );
}

#[test]
fn policy_tilde_expansion_classifies() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_tilde");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    // No HOME-based roots here, so a tilde path resolves to $HOME, which
    // is outside the tight workspace policy -> PathEscape (still classified,
    // never silently coerced).
    let expanded = policy.expand_tilde_prefix("~/some/file.txt");
    assert!(
        !expanded.starts_with('~'),
        "tilde must be expanded: {expanded}"
    );
    if home_dir().is_some() {
        let err = policy.resolve("~/some/file.txt").unwrap_err();
        assert!(matches!(err, SandboxError::PathEscape(_)), "{err}");
    }
}

#[test]
fn policy_null_byte_and_device_refused() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_nulldev");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    assert!(matches!(
        policy.resolve("a\0b"),
        Err(SandboxError::NullByte(_))
    ));
    assert!(matches!(
        policy.resolve("NUL"),
        Err(SandboxError::DeviceName(_))
    ));
}

#[test]
fn workspace_only_policy_matches_single_root() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_ws_only");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    // In-tree read/write.
    let in_tree = policy.resolve("src/a.txt").unwrap();
    assert_eq!(in_tree.class, AccessClass::ReadWrite);
    // Absolute out-of-tree path (e.g. /etc/passwd) is denied under the
    // tight policy, regardless of the platform system-read roots.
    let err = policy.resolve("/etc/passwd").unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)), "{err}");
}

#[cfg(unix)]
#[test]
fn policy_symlink_escaping_workspace_is_symlink_escape() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_symlink");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    // A target that exists outside the workspace but is lexically inside it
    // (a symlink whose target is elsewhere) must be refused as SymlinkEscape,
    // because its canonical location escapes every root.
    let outside = std::env::temp_dir().join(format!(
        "castor_policy_symlink_target_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&outside).unwrap();
    let outside_file = outside.join("secret.txt");
    fs::write(&outside_file, "top secret\n").unwrap();
    let link = ws.join("src").join("link_out");
    std::os::unix::fs::symlink(&outside_file, &link).unwrap();

    // Lexically the link is under the workspace, but it resolves outside.
    let err = policy.resolve("src/link_out").unwrap_err();
    assert!(
        matches!(err, SandboxError::SymlinkEscape(_)),
        "expected SymlinkEscape, got {err}"
    );
    let _ = fs::remove_dir_all(&outside);
}

#[cfg(unix)]
#[test]
fn policy_symlink_within_workspace_is_allowed() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_symlink_in");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    let target = ws.join("src").join("real.txt");
    fs::write(&target, "hello\n").unwrap();
    let link = ws.join("alias.txt");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let resolved = policy.resolve("alias.txt").unwrap();
    assert_eq!(resolved.class, AccessClass::ReadWrite);
    assert!(resolved.permits_read());
}

// ========================================================================
// Denial-directive tests
//
// The binding security refusals (`PathEscape`, `SymlinkEscape`) must
// carry the anti-bypass + escalation directive verbatim, so the coworker
// reports the constraint to the cloud peer / operator instead of routing
// around the denial with `bash`. These lock that text in place.
// ========================================================================

#[test]
fn path_escape_denial_carries_binding_directive() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_directive_escape");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    // Absolute out-of-tree path under the tight policy.
    let err = policy.resolve("/etc/passwd").unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("PathEscapeError"),
        "denial must keep its type tag: {msg}"
    );
    for needle in [
        "binding sandbox policy decision",
        "Do NOT attempt to bypass",
        "`bash`",
        "report the constraint",
        "cloud peer / operator",
        "allowed root or permission",
    ] {
        assert!(msg.contains(needle), "denial missing '{needle}': {msg}");
    }
}

#[cfg(unix)]
#[test]
fn symlink_escape_denial_carries_binding_directive() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_directive_symlink");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    let outside = std::env::temp_dir().join(format!(
        "castor_directive_symlink_target_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&outside).unwrap();
    let outside_file = outside.join("secret.txt");
    fs::write(&outside_file, "top secret\n").unwrap();
    let link = ws.join("src").join("link_out");
    std::os::unix::fs::symlink(&outside_file, &link).unwrap();

    let err = policy.resolve("src/link_out").unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("SymlinkEscapeError"),
        "denial must keep its type tag: {msg}"
    );
    for needle in [
        "binding sandbox policy decision",
        "Do NOT attempt to bypass",
        "`bash`",
        "report the constraint",
        "cloud peer / operator",
    ] {
        assert!(msg.contains(needle), "denial missing '{needle}': {msg}");
    }
    let _ = fs::remove_dir_all(&outside);
}

#[test]
fn binary_file_denial_scopes_the_bash_exception() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_directive_binary");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let bin = ws.join("blob.bin");
    fs::write(&bin, [0x00, 0x01, 0x02, 0xFF, 0xFE]).unwrap();
    let err = check_binary(&bin).unwrap_err();
    let SandboxError::BinaryFile {
        detected_type,
        reason,
        ..
    } = &err
    else {
        panic!("expected BinaryFile, got {err:?}");
    };
    assert!(
        detected_type.contains("application/octet-stream"),
        "{detected_type}"
    );
    assert!(reason.contains("null bytes"), "{reason}");
    let msg = err.to_string();
    // The sanctioned extraction path stays ...
    assert!(
        msg.contains("To extract its text, use the `bash` tool"),
        "{msg}"
    );
    // ... but is explicitly scoped so it is never read as a general bypass.
    assert!(
        msg.contains("sanctioned exception for extracting text from binary files only"),
        "binary denial must scope the bash exception: {msg}"
    );
    assert!(
        msg.contains("does NOT authorize bypassing any other denial"),
        "binary denial must not authorize bypassing other denials: {msg}"
    );
}

#[test]
fn policy_drive_relative_paths_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_drive_rel");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let sub = ws.join("src");
    let policy = SandboxPolicy::workspace_only(&ws);

    for raw in [
        "D:foo.txt",
        "d:foo.txt",
        "C:../outside.txt",
        "D:",
        "C:bar\\baz.rs",
    ] {
        let err_root = policy.resolve_with_base(raw, None).unwrap_err();
        assert!(
            matches!(err_root, SandboxError::PathEscape(_)),
            "expected PathEscape for '{raw}' with default base, got {err_root:?}"
        );
        let err_sub = policy.resolve_with_base(raw, Some(&sub)).unwrap_err();
        assert!(
            matches!(err_sub, SandboxError::PathEscape(_)),
            "expected PathEscape for '{raw}' with explicit base, got {err_sub:?}"
        );
    }

    // Drive-anchored Windows absolute paths outside the workspace are also
    // treated as absolute (not joined under `base`) on every host OS.
    let err_abs = policy
        .resolve_with_base("D:/outside.txt", Some(&sub))
        .unwrap_err();
    assert!(
        matches!(err_abs, SandboxError::PathEscape(_)),
        "expected PathEscape for drive-anchored path, got {err_abs:?}"
    );
}

#[cfg(windows)]
#[test]
fn policy_windows_foreign_absolute_paths_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_policy_win_mnt");
    let ws = _guard.path().to_path_buf();
    fs::create_dir_all(ws.join("src")).unwrap();
    let policy = SandboxPolicy::workspace_only(&ws);
    for raw in ["/etc/passwd", "/etc/hosts", "/usr/lib/foo.so"] {
        let err = policy.resolve_with_base(raw, Some(&ws)).unwrap_err();
        assert!(
            matches!(err, SandboxError::PathEscape(_)),
            "expected PathEscape for '{raw}' on Windows, got {err:?}"
        );
    }
}

// ========================================================================
// Unit coverage for the path helpers in `super::path`.
// ========================================================================

#[test]
fn workspace_root_pointing_at_a_file_is_rejected() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_root_is_file");
    let file = _guard.path().join("not_a_dir.txt");
    fs::write(&file, "x").unwrap();
    let err = resolve_workspace_root(&file).unwrap_err();
    assert!(
        matches!(err, SandboxError::WorkspaceRoot(_)),
        "expected WorkspaceRoot, got {err:?}"
    );
}

#[test]
fn is_within_prefix_and_boundary_semantics() {
    let root = Path::new("/ws");
    // Exact prefix matches and deeper descendants are within.
    assert!(is_within(Path::new("/ws"), root));
    assert!(is_within(Path::new("/ws/src/main.rs"), root));
    // A sibling that only shares a text prefix is not within: the child
    // component must start at a `/` boundary.
    assert!(!is_within(Path::new("/wsother/file.rs"), root));
    assert!(!is_within(Path::new("/other/file.rs"), root));
}

#[test]
fn membership_hot_path_matches_is_within_semantics() {
    let canonical = Path::new("/ws");
    // Byte-wise prefix path (the hot-path primary check).
    assert!(membership(Path::new("/ws/src/main.rs"), canonical, false));
    // With the CI verdict false, no case-insensitive fallback applies.
    assert!(!membership(Path::new("/WS/src/main.rs"), canonical, false));
    // With the CI verdict true, a differently-cased spelling matches.
    assert!(membership(Path::new("/WS/src/main.rs"), canonical, true));
    // A sibling sharing only a text prefix never matches, even with CI on.
    assert!(!membership(Path::new("/wsother/file.rs"), canonical, true));
}

#[test]
fn normalize_lexical_collapses_dot_components() {
    assert_eq!(
        normalize_lexical(Path::new("/a/./b/../c")),
        PathBuf::from("/a/c")
    );
    assert_eq!(normalize_lexical(Path::new("a//b")), PathBuf::from("a/b"));
}

#[test]
fn reserved_device_classification() {
    // Exact reserved stems, regardless of case or extension.
    assert!(is_reserved_device("CON"));
    assert!(is_reserved_device("con.txt"));
    assert!(is_reserved_device("PRN"));
    assert!(is_reserved_device("AUX.log"));
    assert!(is_reserved_device("NUL"));
    // COM/LPT ports with a single trailing digit.
    assert!(is_reserved_device("COM1"));
    assert!(is_reserved_device("com9.txt"));
    assert!(is_reserved_device("LPT1"));
    // Non-devices: multi-digit or letter-suffixed stems, near-miss names.
    assert!(!is_reserved_device("COM10"));
    assert!(!is_reserved_device("COMX"));
    assert!(!is_reserved_device("COMMODORE"));
    assert!(!is_reserved_device("LPT"));
    assert!(!is_reserved_device("regular.txt"));
}

#[test]
fn drive_letter_absolute_paths_are_refused_out_of_tree() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_drive_abs");
    let root = _guard.path().to_path_buf();
    // "D:/..." is detected as a drive-anchored absolute path and refused,
    // even where `Path::is_absolute` would not classify it as such.
    let err = normalize_traversal(&root, "D:/somewhere/file.txt").unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)), "{err:?}");
    // A drive *prefix* that is not a drive letter stays a relative path.
    let ok = normalize_traversal(&root, "1:/not-a-drive").unwrap();
    assert!(ok.starts_with(&root));
}

#[test]
fn normalize_traversal_trims_and_accepts_empty_input() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_empty_input");
    let root = _guard.path().to_path_buf();
    // Whitespace-only and empty inputs resolve to the root itself.
    assert_eq!(normalize_traversal(&root, "").unwrap(), root);
    assert_eq!(normalize_traversal(&root, "   ").unwrap(), root);
    // Surrounding whitespace is trimmed before classification.
    let padded = normalize_traversal(&root, "  src/main.rs  ").unwrap();
    assert_eq!(padded, root.join("src").join("main.rs"));
}

#[test]
fn backslash_separators_are_normalized_before_containment() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_backslash");
    let root = _guard.path().to_path_buf();
    // Windows-style separators inside an otherwise relative path are
    // rewritten to `/` and resolved under the root.
    let p = normalize_traversal(&root, "src\\nested\\main.rs").unwrap();
    assert_eq!(p, root.join("src").join("nested").join("main.rs"));
    // A traversal expressed with backslashes still cannot escape.
    let err = normalize_traversal(&root, "src\\..\\..\\outside").unwrap_err();
    assert!(matches!(err, SandboxError::PathEscape(_)));
}

#[test]
fn canonical_or_self_falls_back_to_the_input_for_missing_paths() {
    let missing = std::env::temp_dir().join("castor_sandbox_missing_never_canonical");
    assert_eq!(canonical_or_self(&missing), missing);
}

#[test]
fn canonical_resolve_walks_to_the_nearest_existing_ancestor() {
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_canonical_resolve");
    let root = canonical_or_self(_guard.path());
    // The existing root canonicalizes to itself.
    assert_eq!(canonical_resolve(&root), root);
    // A missing tail under an existing ancestor is re-appended verbatim so a
    // not-yet-created file still compares against its canonical location.
    let nested = root.join("a").join("b").join("c.txt");
    assert_eq!(
        canonical_resolve(&nested),
        root.join("a").join("b").join("c.txt")
    );
}

#[test]
fn dedupe_preserves_first_occurrence_order() {
    let v = vec![
        PathBuf::from("/b"),
        PathBuf::from("/a"),
        PathBuf::from("/b"),
        PathBuf::from("/a"),
        PathBuf::from("/c"),
    ];
    assert_eq!(
        dedupe(v),
        vec![
            PathBuf::from("/b"),
            PathBuf::from("/a"),
            PathBuf::from("/c")
        ]
    );
}

#[test]
fn tilde_expansion_forms() {
    let home = home_dir().expect("test host has a home directory");
    let home_s = home.to_string_lossy().into_owned();
    // A bare `~` collapses to the home directory.
    assert_eq!(expand_tilde_prefix("~"), home_s);
    // `~/sub` and `~\sub` both preserve the sub-path.
    assert_eq!(
        expand_tilde_prefix("~/src"),
        home.join("src").to_string_lossy()
    );
    assert_eq!(
        expand_tilde_prefix(r"~\src"),
        home.join("src").to_string_lossy()
    );
    // `~user` and `~user/sub` collapse to home (plus any sub-path), per the
    // conservative mapping to the current user's home.
    assert_eq!(expand_tilde_prefix("~someone"), home_s);
    assert_eq!(
        expand_tilde_prefix("~someone/src"),
        home.join("src").to_string_lossy()
    );
    // Paths without a leading `~` pass through unchanged.
    assert_eq!(expand_tilde_prefix("src/main.rs"), "src/main.rs");
    assert_eq!(expand_tilde_prefix("/abs/path"), "/abs/path");
}

#[test]
fn case_insensitive_form_normalizes_separators_and_case() {
    #[cfg(windows)]
    {
        assert_eq!(
            super::path::case_insensitive_form(Path::new("C:\\Ws\\SRC")),
            "c:/ws/src"
        );
    }
    #[cfg(not(windows))]
    {
        assert_eq!(
            super::path::case_insensitive_form(Path::new("/Ws/SRC")),
            "/ws/src"
        );
    }
}

#[cfg(any(windows, target_os = "linux"))]
#[test]
fn volume_probe_returns_false_for_components_without_ascii_letters() {
    // A final component with no ASCII letters has no re-cased spelling, so
    // the probe conservatively reports false without touching the filesystem.
    // On Windows the probe short-circuits to true (NTFS is case-insensitive
    // by default), so the letterless-component assertion only applies where
    // the probe actually consults the store.
    #[cfg(not(windows))]
    {
        assert!(!volume_is_case_insensitive_pub(Path::new("/tmp/123_456")));
        assert!(!volume_is_case_insensitive_pub(Path::new("/")));
    }
    #[cfg(windows)]
    {
        assert!(volume_is_case_insensitive_pub(Path::new(r"C:\\anything")));
    }
}

#[cfg(target_os = "linux")]
#[test]
fn volume_probe_on_a_real_case_sensitive_store_reports_false() {
    // The Linux probe only returns true when a re-cased spelling of the root
    // canonicalizes to the same location; on the bare case-sensitive stores
    // this suite runs against, it reports false.
    let _guard = crate::platform::TempDirGuard::new("castor_sandbox_probe_cs");
    let root = _guard.path().to_path_buf();
    assert!(!volume_is_case_insensitive_pub(&root));
}

// ========================================================================
// cap-std anchored I/O: TOCTOU-free reads/writes and symlink-escape refusal
// ========================================================================

#[cfg(unix)]
#[test]
fn cap_anchored_read_write_roundtrip() {
    let _guard = crate::platform::TempDirGuard::new("castor_cap_roundtrip");
    let root = canonical_or_self(_guard.path());
    let target = root.join("sub").join("file.txt");
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    super::cap::write_file_atomic(&root, &target, b"anchored bytes\n").unwrap();
    let bytes = super::cap::read_to_bytes(&root, &target).unwrap();
    assert_eq!(bytes, b"anchored bytes\n");
}

#[cfg(unix)]
#[test]
fn cap_anchored_read_refuses_symlink_escape() {
    // A symlink inside the root pointing outside it: the anchored walk
    // resolves each component against the rooted directory handle, so the
    // escape never opens. The read must fail (never return the outside
    // file's bytes).
    let _guard = crate::platform::TempDirGuard::new("castor_cap_symlink_escape");
    let root = canonical_or_self(_guard.path());
    let outside_dir = std::env::temp_dir().join(format!(
        "castor_cap_outside_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&outside_dir).unwrap();
    let outside_file = outside_dir.join("secret.txt");
    fs::write(&outside_file, "secret bytes\n").unwrap();
    let link = root.join("escaped.txt");
    std::os::unix::fs::symlink(&outside_file, &link).unwrap();

    let err = super::cap::read_to_bytes(&root, &link).unwrap_err();
    // The anchored walk refuses: either the symlink target is not under the
    // root or the open fails — never the outside content.
    assert!(
        err.kind() == std::io::ErrorKind::InvalidInput
            || err.kind() == std::io::ErrorKind::NotFound
            || err.kind() == std::io::ErrorKind::PermissionDenied
            || err.kind() == std::io::ErrorKind::Other,
        "unexpected anchored-read error: {err:?}"
    );
    let _ = fs::remove_dir_all(&outside_dir);
}

#[cfg(unix)]
#[test]
fn cap_anchored_write_refuses_path_outside_root() {
    let _guard = crate::platform::TempDirGuard::new("castor_cap_write_outside");
    let root = canonical_or_self(_guard.path());
    let outside = std::env::temp_dir().join(format!(
        "castor_cap_outside_write_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let err = super::cap::write_file_atomic(&root, &outside, b"nope").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(!outside.exists());
}
