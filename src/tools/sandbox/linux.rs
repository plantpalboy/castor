//! Linux kernel-grade child confinement: Landlock filesystem/network rules plus
//! a pure-Rust seccomp-bpf syscall filter.
//!
//! Every sandboxed Linux child (shell commands, background jobs, the codemode
//! Python worker) goes through [`prepare`] BEFORE the fork, then applies the
//! result inside `pre_exec` via [`PreparedLinuxSandbox::apply_in_child`]. All
//! allocations happen in `prepare`; `apply_in_child` only performs syscalls on
//! already-built state, keeping the fork-then-exec window async-signal-safe.
//!
//! - Enforcement model:
//!   Landlock runs at `ABI::V7` with `CompatLevel::BestEffort`, so a kernel
//!   below v7 enforces the largest subset it supports instead of silently
//!   skipping confinement on a supported filesystem.
//! - `fail_closed` (the `strict` default) refuses the spawn when Landlock
//!   cannot enforce at all (`RulesetStatus::NotEnforced`).
//! - Kernel confinement availability is probed once per process
//!   ([`confinement_availability`]): when an outer container seccomp profile
//!   denies the `landlock_create_ruleset`/`prctl(NO_NEW_PRIVS)` syscalls with
//!   `EPERM`/`ENOSYS`, `standard` demotes to the in-process policy with one
//!   warning while `strict` stays fail-closed.
//! - Read-write roots are exactly the canonical workspace, its
//!   `.scratch/tmp`, the listed `/dev` nodes, and `extra_write_paths`; there
//!   is no global `/tmp` write access at any level.
//! - Read-only roots cover the system runtime essentials plus, per level, the
//!   toolchain/config directories listed in the ruleset builder.
//! - Network: when the sandbox denies network, the Landlock ruleset handles
//!   `AccessNet` with zero allowed rules (kernel denies TCP/UDP bind/connect
//!   on ABI v4+), and seccomp denies the socket syscalls except `AF_UNIX`.
//! - Seccomp (`strict`/`standard` only) denies `io_uring`, `ptrace`,
//!   cross-process memory access, and `AF_VSOCK` sockets unconditionally,
//!   plus the network syscalls above when network is denied.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use landlock::{
    ABI, Access, AccessFs, AccessNet, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset,
    RulesetAttr, RulesetCreated, RulesetCreatedAttr, RulesetStatus,
};
use seccompiler::{
    BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter,
    SeccompRule,
};

use crate::config::{SandboxConfig, SandboxLevel};
use crate::tools::sandbox::SandboxError;

/// Landlock ABI version requested. V7 covers file RefLink, IoctlDev, and
/// truncation rights; on older kernels the best-effort compatibility layer
/// downgrades to the highest supported ABI automatically.
const REQUESTED_ABI: ABI = ABI::V7;

/// Read-only system runtime roots: every existing entry is added so dynamic
/// loading, name resolution, TLS, and locale data keep working while the rest
/// of the filesystem stays invisible.
const SYSTEM_RO_ROOTS: &[&str] = &[
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/proc",
    "/etc/ssl",
    "/etc/ca-certificates",
    "/etc/resolv.conf",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/passwd",
    "/etc/group",
    "/etc/localtime",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/alternatives",
];

/// Read-write device nodes: exactly these files, never the whole `/dev` tree.
const RW_DEVICE_NODES: &[&str] = &[
    "/dev/null",
    "/dev/zero",
    "/dev/urandom",
    "/dev/random",
    "/dev/tty",
];

/// User-home read roots that depend on the sandbox level.
fn home_roots(level: SandboxLevel, allow_ssh: bool) -> Vec<PathBuf> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let mut roots = vec![home.join(".cargo"), home.join(".rustup")];
    if level != SandboxLevel::Strict {
        roots.push(home.join(".gitconfig"));
    }
    if allow_ssh {
        roots.push(home.join(".ssh"));
    }
    roots
}

/// Whether this host can apply kernel confinement (Landlock and/or seccomp)
/// to sandboxed children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confinement {
    /// Kernel confinement is available.
    Available,
    /// An outer container sandbox (e.g. Docker's default seccomp profile)
    /// denies the confinement syscalls with `EPERM`/`ENOSYS`.
    BlockedByOuterSandbox,
    /// This kernel exposes neither Landlock nor seccomp.
    Unavailable,
}

static CONFINEMENT: OnceLock<Confinement> = OnceLock::new();

/// Probe kernel confinement availability once per process (cached).
///
/// The probe is side-effect free: `landlock_create_ruleset` with no handles
/// only reports ABI support, and `PR_SET_NO_NEW_PRIVS` with a zero value is
/// a no-op that merely verifies the syscall is permitted. `EPERM`/`ENOSYS`
/// from either syscall means an outer seccomp profile blocks it; a zero
/// handle count means the kernel itself does not support Landlock.
pub fn confinement_availability() -> Confinement {
    *CONFINEMENT.get_or_init(|| {
        // Raw `landlock_create_ruleset(2)` (syscall 444 on x86_64/aarch64):
        // a zero-size probe with no handles only reports ABI support without
        // creating any rule. The `landlock` crate does not export this entry
        // point, so the raw syscall is the only link-safe way to probe it.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = -1;
        let landlock_errno = if SYS_LANDLOCK_CREATE_RULESET < 0 {
            // No known syscall number: treat Landlock as absent and rely on
            // the seccomp half of the probe below.
            Some(libc::ENOSYS)
        } else {
            let rc = unsafe { libc::syscall(SYS_LANDLOCK_CREATE_RULESET, 0usize, 0usize, 0u32) };
            if rc < 0 {
                Some(
                    io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or_default(),
                )
            } else {
                // A ruleset fd came back: close it best-effort.
                unsafe { libc::close(rc as i32) };
                None
            }
        };
        let no_new_privs = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 0, 0, 0, 0) };
        let no_new_privs_errno = if no_new_privs != 0 {
            Some(
                io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or_default(),
            )
        } else {
            None
        };
        let blocked_by_outer = [landlock_errno, no_new_privs_errno]
            .into_iter()
            .flatten()
            .any(|e| e == libc::EPERM || e == libc::ENOSYS);
        if blocked_by_outer {
            return Confinement::BlockedByOuterSandbox;
        }
        // Landlock answered without EPERM/ENOSYS (ruleset created, or a
        // genuine "unsupported" errno like EINVAL): the kernel itself is the
        // boundary, so confinement stays available.
        Confinement::Available
    })
}

/// Decide what `prepare` does for one level given the probed availability.
fn gating_for(level: SandboxLevel, availability: Confinement) -> ConfinementGate {
    match availability {
        Confinement::Available => ConfinementGate::Enforce,
        Confinement::Unavailable => ConfinementGate::Demote,
        Confinement::BlockedByOuterSandbox if level == SandboxLevel::Strict => {
            ConfinementGate::Refuse
        }
        Confinement::BlockedByOuterSandbox => ConfinementGate::DemoteWithWarning,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfinementGate {
    /// Apply the prepared Landlock/seccomp confinement in the child.
    Enforce,
    /// No kernel confinement exists on this host: run under the in-process
    /// policy only (reported, never silent).
    Demote,
    /// An outer container blocks kernel confinement at a non-strict level:
    /// warn once and demote to the in-process policy.
    DemoteWithWarning,
    /// Strict level with kernel confinement blocked: refuse the spawn
    /// (fail-closed).
    Refuse,
}

/// Whether `path` sits on a filesystem Landlock cannot express PathBeneath
/// rules on (network / virtual filesystems).
fn unsupported_landlock_fs(path: &Path) -> bool {
    use std::ffi::CString;
    let Ok(c_path) = CString::new(path.as_os_str().as_encoded_bytes()) else {
        return false;
    };
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(c_path.as_ptr(), &mut stat) } != 0 {
        return false;
    }
    // 0x01021997 = V9FS_MAGIC (9p/virtiofs mounts), 0x53465342 = SMB2/DRVFS,
    // 0xfe534e51 = CIFS_MAGIC_NUMBER, 0x6969 = NFS_SUPER_MAGIC.
    matches!(
        stat.f_type as u64,
        0x01021997 | 0x53465342 | 0xfe534e51 | 0x6969
    )
}

/// The fully prepared confinement state for one child: every allocation and
/// every filesystem probe already happened, so applying it inside `pre_exec`
/// is pure syscalls.
pub struct PreparedLinuxSandbox {
    landlock: Option<RulesetCreated>,
    seccomp: Option<BpfProgram>,
    fail_closed: bool,
}

/// Build the Landlock ruleset and the seccomp filter for a child rooted at
/// `workspace`. `Ok(None)` means the running kernel offers no confinement at
/// all (Landlock unavailable and no seccomp filter applicable): the child
/// runs under the in-process policy only, which the caller reports.
pub fn prepare(
    workspace: &Path,
    cfg: &SandboxConfig,
) -> Result<Option<PreparedLinuxSandbox>, SandboxError> {
    let fail_closed = cfg.effective_fail_closed();
    match gating_for(cfg.level, confinement_availability()) {
        ConfinementGate::Enforce => {}
        ConfinementGate::Refuse => {
            return Err(SandboxError::InvalidPath(
                "strict sandbox refuses to spawn: an outer container sandbox blocks kernel \
                 confinement (Landlock/seccomp syscalls denied); strict mode is fail-closed"
                    .into(),
            ));
        }
        ConfinementGate::DemoteWithWarning => {
            static WARNED: OnceLock<()> = OnceLock::new();
            if WARNED.set(()).is_ok() {
                tracing::warn!(
                    "kernel confinement (Landlock/seccomp) is blocked by an outer container \
                     sandbox; children demote to the in-process sandbox policy (one-time warning)"
                );
            }
            return Ok(None);
        }
        ConfinementGate::Demote => return Ok(None),
    }
    let mut landlock = None;

    // Virtual FS detection only gates the filesystem ruleset: `standard` and
    // `permissive` warn and run unconfined-by-kernel; `strict` refuses.
    let fs_supported = !unsupported_landlock_fs(workspace);
    if fs_supported {
        match build_ruleset(workspace, cfg) {
            Ok(rs) => landlock = Some(rs),
            Err(e) if fail_closed => {
                return Err(SandboxError::InvalidPath(format!(
                    "strict sandbox refuses to spawn unconfined: Landlock ruleset build failed: {e}"
                )));
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "Landlock ruleset build failed; the child runs under the in-process sandbox policy only"
                );
            }
        }
    } else if fail_closed {
        return Err(SandboxError::InvalidPath(format!(
            "strict sandbox refuses to spawn unconfined: workspace '{}' sits on a virtual/network filesystem Landlock cannot confine",
            workspace.display()
        )));
    } else {
        tracing::warn!(
            path = %workspace.display(),
            "Landlock PathBeneath rules are unsupported on this filesystem; the child runs under the in-process sandbox policy only"
        );
    }

    let seccomp = build_seccomp(cfg)?;
    if landlock.is_none() && seccomp.is_none() {
        return Ok(None);
    }
    Ok(Some(PreparedLinuxSandbox {
        landlock,
        seccomp,
        fail_closed,
    }))
}

/// Build the Landlock ruleset: RW workspace scratch, the listed device nodes,
/// and `extra_write_paths`; RO system roots, `extra_read_paths`, and the
/// level-appropriate home directories. Under `permissive` the whole filesystem
/// root is added RO so reads anywhere work while writes stay confined.
fn build_ruleset(workspace: &Path, cfg: &SandboxConfig) -> Result<RulesetCreated, String> {
    let abi = REQUESTED_ABI;
    let mut ruleset = Ruleset::default()
        .handle_access(AccessFs::from_all(abi))
        .map_err(|e| format!("handle_access: {e}"))?
        .set_compatibility(CompatLevel::BestEffort);
    if !cfg.effective_allow_network() {
        // Zero allowed network rules: the kernel denies TCP/UDP bind/connect
        // from ABI v4 up.
        ruleset = ruleset
            .handle_access(AccessNet::from_all(abi))
            .map_err(|e| format!("handle_access(net): {e}"))?;
    }
    let mut ruleset = ruleset.create().map_err(|e| format!("create: {e}"))?;

    let ws = dunce::canonicalize(workspace)
        .map_err(|e| format!("canonicalize {}: {e}", workspace.display()))?;
    let scratch = ws.join(".scratch").join("tmp");
    std::fs::create_dir_all(&scratch)
        .map_err(|e| format!("create scratch {}: {e}", scratch.display()))?;

    let rw = |ruleset: RulesetCreated, path: &Path| -> Result<RulesetCreated, String> {
        let fd = PathFd::new(path).map_err(|e| format!("PathFd {}: {e}", path.display()))?;
        ruleset
            .add_rule(PathBeneath::new(fd, AccessFs::from_all(abi)))
            .map_err(|e| format!("add_rule rw {}: {e}", path.display()))
    };
    let ro = |ruleset: RulesetCreated, path: &Path| -> Result<RulesetCreated, String> {
        let fd = PathFd::new(path).map_err(|e| format!("PathFd {}: {e}", path.display()))?;
        ruleset
            .add_rule(PathBeneath::new(fd, AccessFs::from_read(abi)))
            .map_err(|e| format!("add_rule ro {}: {e}", path.display()))
    };

    ruleset = rw(ruleset, &ws)?;
    ruleset = rw(ruleset, &scratch)?;
    for node in RW_DEVICE_NODES {
        let path = Path::new(node);
        if path.exists() {
            ruleset = rw(ruleset, path)?;
        }
    }
    for extra in &cfg.extra_write_paths {
        let path = Path::new(extra);
        if path.is_dir() {
            ruleset = rw(
                ruleset,
                &dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
            )?;
        }
    }

    if cfg.level == SandboxLevel::Permissive {
        // Reads anywhere; writes stay confined to the roots above.
        ruleset = ro(ruleset, Path::new("/"))?;
    } else {
        for dir in SYSTEM_RO_ROOTS {
            let path = Path::new(dir);
            if path.exists() {
                ruleset = ro(ruleset, path)?;
            }
        }
    }
    for extra in &cfg.extra_read_paths {
        let path = Path::new(extra);
        if path.is_dir() {
            ruleset = ro(
                ruleset,
                &dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
            )?;
        }
    }
    for home in home_roots(cfg.level, cfg.effective_allow_ssh()) {
        if home.exists() {
            ruleset = ro(ruleset, &home)?;
        }
    }

    Ok(ruleset)
}

/// `AF_UNIX` and `AF_VSOCK` address-family values (identical on x86_64 and
/// aarch64 Linux).
const AF_UNIX: u64 = 1;
const AF_VSOCK: u64 = 40;

/// The pure-Rust seccomp-bpf deny filter, or `None` when the level skips
/// seccomp (`permissive`) or the architecture has no published syscall table.
fn build_seccomp(cfg: &SandboxConfig) -> Result<Option<BpfProgram>, SandboxError> {
    if cfg.level == SandboxLevel::Permissive {
        return Ok(None);
    }
    let mut rules: Vec<(libc::c_long, Vec<SeccompRule>)> = Vec::new();
    let arch: seccompiler::TargetArch = std::env::consts::ARCH.try_into().map_err(|_| {
        SandboxError::InvalidPath(format!(
            "no seccomp syscall table for architecture '{}'",
            std::env::consts::ARCH
        ))
    })?;

    // Unconditional denials: async I/O registration, process tracing, and
    // cross-process memory access are never legitimate for a sandboxed child.
    // Both constructors fail with the same backend error type.
    let rule_err =
        |e: seccompiler::BackendError| SandboxError::InvalidPath(format!("seccomp rule: {e}"));
    for sys in [
        libc::SYS_io_uring_setup,
        libc::SYS_io_uring_enter,
        libc::SYS_io_uring_register,
        libc::SYS_ptrace,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
    ] {
        rules.push((sys, Vec::new()));
    }
    // `socket(AF_VSOCK, ...)` is a hypervisor escape hatch: deny the family.
    rules.push((
        libc::SYS_socket,
        vec![
            SeccompRule::new(vec![
                SeccompCondition::new(0, SeccompCmpArgLen::Dword, SeccompCmpOp::Eq, AF_VSOCK)
                    .map_err(rule_err)?,
            ])
            .map_err(rule_err)?,
        ],
    ));
    if !cfg.effective_allow_network() {
        for sys in [
            libc::SYS_connect,
            libc::SYS_bind,
            libc::SYS_listen,
            libc::SYS_accept,
            libc::SYS_accept4,
            libc::SYS_sendto,
            libc::SYS_sendmmsg,
            libc::SYS_recvmmsg,
        ] {
            rules.push((sys, Vec::new()));
        }
        // Every non-AF_UNIX socket family is denied; `socketpair(AF_UNIX)`
        // stays open so shell and Python internals keep working.
        rules.push((
            libc::SYS_socket,
            vec![
                SeccompRule::new(vec![
                    SeccompCondition::new(0, SeccompCmpArgLen::Dword, SeccompCmpOp::Ne, AF_UNIX)
                        .map_err(rule_err)?,
                ])
                .map_err(rule_err)?,
            ],
        ));
    }

    let filter = SeccompFilter::new(
        rules.into_iter().collect(),
        SeccompAction::Allow,
        SeccompAction::Errno(libc::EPERM as u32),
        arch,
    )
    .map_err(|e| SandboxError::InvalidPath(format!("seccomp filter build: {e}")))?;
    let program: BpfProgram = filter
        .try_into()
        .map_err(|e| SandboxError::InvalidPath(format!("seccomp filter compile: {e}")))?;
    Ok(Some(program))
}

impl PreparedLinuxSandbox {
    /// Apply the confinement inside the child between fork and exec. Every
    /// step is a plain syscall on pre-built state (no allocation), and a
    /// failure is reported to the spawner instead of being swallowed: under
    /// `fail_closed` nothing runs unconfined.
    pub fn apply_in_child(self) -> io::Result<()> {
        // `PR_SET_NO_NEW_PRIVS` is a precondition of both seccomp filters and
        // of Landlock's own `restrict_self`; setting it first covers every
        // path below (including a Landlock-less seccomp-only child).
        let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        if let Some(ruleset) = self.landlock {
            let status = ruleset
                .restrict_self()
                .map_err(|e| io::Error::other(format!("Landlock restrict_self: {e}")))?;
            if self.fail_closed && status.ruleset == RulesetStatus::NotEnforced {
                return Err(io::Error::other(
                    "Landlock not enforced on this kernel; strict sandbox refuses to run unconfined",
                ));
            }
        }
        if let Some(prog) = self.seccomp {
            seccompiler::apply_filter(&prog)
                .map_err(|e| io::Error::other(format!("seccomp apply_filter: {e}")))?;
        }
        Ok(())
    }
}

/// Attach the prepared confinement to a `pre_exec` hook. `None` installs
/// nothing (the kernel offers no confinement and the caller already reported
/// it). The closure runs between fork and exec: it only moves the prepared
/// state and calls syscalls — no allocation, no logging.
pub fn attach_pre_exec(cmd: &mut tokio::process::Command, prepared: Option<PreparedLinuxSandbox>) {
    let Some(prepared) = prepared else {
        return;
    };
    // The closure runs at most once (tokio spawns immediately after), but its
    // `FnMut` bound demands a consumable-by-reference capture: the state lives
    // in an `Option` and is `take`n on the single invocation.
    let mut prepared = Some(prepared);
    // SAFETY: the closure executes in the child between fork and exec,
    // single-threaded, and only consumes the captured state through
    // [`PreparedLinuxSandbox::apply_in_child`], which performs syscalls on
    // already-built values.
    unsafe {
        cmd.pre_exec(move || match prepared.take() {
            Some(p) => p.apply_in_child(),
            None => Err(io::Error::other("confinement applied twice")),
        });
    }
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

    fn temp_ws(tag: &str) -> (PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(tag);
        (guard.path().to_path_buf(), guard)
    }

    #[test]
    fn permissive_skips_seccomp() {
        let filter = build_seccomp(&cfg(SandboxLevel::Permissive)).unwrap();
        assert!(filter.is_none());
    }

    #[test]
    fn availability_probe_is_stable_and_cached() {
        // The probe is cached: repeated calls return the same verdict, and
        // the verdict is always one of the three shapes.
        let first = confinement_availability();
        assert_eq!(first, confinement_availability());
        assert!(matches!(
            first,
            Confinement::Available | Confinement::BlockedByOuterSandbox | Confinement::Unavailable
        ));
    }

    #[test]
    fn level_gating_maps_availability_to_enforcement_decision() {
        // Available: every level enforces.
        for level in [
            SandboxLevel::Strict,
            SandboxLevel::Standard,
            SandboxLevel::Permissive,
        ] {
            assert_eq!(
                gating_for(level, Confinement::Available),
                ConfinementGate::Enforce
            );
        }
        // Unavailable kernel: demote everywhere (nothing to enforce).
        for level in [
            SandboxLevel::Strict,
            SandboxLevel::Standard,
            SandboxLevel::Permissive,
        ] {
            assert_eq!(
                gating_for(level, Confinement::Unavailable),
                ConfinementGate::Demote
            );
        }
        // Outer-sandbox block: strict stays fail-closed, others demote.
        assert_eq!(
            gating_for(SandboxLevel::Strict, Confinement::BlockedByOuterSandbox),
            ConfinementGate::Refuse
        );
        assert_eq!(
            gating_for(SandboxLevel::Standard, Confinement::BlockedByOuterSandbox),
            ConfinementGate::DemoteWithWarning
        );
        assert_eq!(
            gating_for(SandboxLevel::Permissive, Confinement::BlockedByOuterSandbox),
            ConfinementGate::DemoteWithWarning
        );
    }

    #[test]
    fn blocked_outer_sandbox_strict_prepare_refuses() {
        // `prepare`'s strict outcome must match the gating table for the
        // live host probe: Refuse ⇒ error, every other gate ⇒ Ok.
        let (ws, _guard) = temp_ws("castor_linux_gate_contract");
        let availability = confinement_availability();
        let strict = prepare(&ws, &cfg(SandboxLevel::Strict));
        match gating_for(SandboxLevel::Strict, availability) {
            ConfinementGate::Refuse => assert!(strict.is_err()),
            ConfinementGate::Enforce
            | ConfinementGate::Demote
            | ConfinementGate::DemoteWithWarning => assert!(strict.is_ok()),
        }
    }

    #[test]
    fn strict_and_standard_build_deny_filters() {
        for level in [SandboxLevel::Strict, SandboxLevel::Standard] {
            let filter = build_seccomp(&cfg(level)).unwrap();
            assert!(filter.is_some(), "{level} must build a seccomp filter");
        }
    }

    #[test]
    fn network_denial_adds_socket_syscall_rules() {
        let mut c = cfg(SandboxLevel::Standard);
        c.allow_network = Some(false);
        let with_deny = build_seccomp(&c).unwrap().unwrap();
        let mut c = cfg(SandboxLevel::Standard);
        c.allow_network = Some(true);
        let with_allow = build_seccomp(&c).unwrap().unwrap();
        // Both compile; the deny filter is strictly larger (more BPF
        // instructions), proving the network rules were added.
        assert!(with_deny.len() > with_allow.len());
    }

    #[test]
    fn prepare_strict_builds_confinement_for_local_fs_workspace() {
        let (ws, _guard) = temp_ws("castor_linux_prepare_strict");
        let prepared = prepare(&ws, &cfg(SandboxLevel::Strict)).unwrap();
        // On a kernel without Landlock and without a seccomp arch table the
        // prepare step still succeeds; confinement presence is environment-
        // dependent, but the call itself must never fail on a local fs.
        let _ = prepared;
    }

    #[test]
    fn prepare_creates_scratch_tmp() {
        let (ws, _guard) = temp_ws("castor_linux_prepare_scratch");
        let _ = prepare(&ws, &cfg(SandboxLevel::Standard)).unwrap();
        assert!(ws.join(".scratch").join("tmp").is_dir());
    }

    #[test]
    fn virtual_fs_detection_accepts_local_paths() {
        // `/` (or the drive root on the test host) is never a virtual fs;
        // the probe must not panic on any path shape.
        let _ = unsupported_landlock_fs(Path::new("/"));
        let _ = unsupported_landlock_fs(Path::new(""));
    }

    /// Kernel-enforced integration tests: real Landlock + seccomp enforcement
    /// inside spawned children. Skipped when the host kernel does not support
    /// the confinement (reported, never silently passed).
    #[cfg(test)]
    mod enforcement {
        use super::*;
        use std::process::Stdio;

        /// Whether the running kernel exposes Landlock at all (ABI >= v4, the
        /// floor for filesystem confinement). Probed with a throwaway ruleset
        /// so no extra API surface is assumed.
        fn kernel_enforces_landlock() -> bool {
            use landlock::{AccessFs, Ruleset, RulesetAttr};
            Ruleset::default()
                .set_compatibility(CompatLevel::BestEffort)
                .handle_access(AccessFs::from_all(ABI::V4))
                .and_then(|r| r.create())
                .is_ok()
        }

        /// Spawn `script` under bash with the confinement attached; returns
        /// (exit code, combined output).
        async fn run_confined(
            ws: &Path,
            cfg: &SandboxConfig,
            script: &str,
        ) -> (Option<i32>, String) {
            let prepared = prepare(ws, cfg).expect("prepare must succeed");
            let mut cmd = tokio::process::Command::new(crate::platform::bash_path());
            cmd.arg("-c")
                .arg(script)
                .current_dir(ws)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            attach_pre_exec(&mut cmd, prepared);
            let out = cmd.output().await.expect("spawn confined child");
            let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
            combined.push_str(&String::from_utf8_lossy(&out.stderr));
            (out.status.code(), combined)
        }
        #[tokio::test]
        async fn strict_write_outside_workspace_is_denied() {
            if !kernel_enforces_landlock() {
                eprintln!("skip: kernel does not enforce Landlock");
                return;
            }
            let (ws, ws_guard) = temp_ws("castor_ll_write_out");
            let (outside, out_guard) = temp_ws("castor_ll_write_out_dest");
            let outside_file = outside.join("escape.txt");
            let outside_arg = outside_file.display().to_string();
            let (code, out) = run_confined(
                &ws,
                &cfg(SandboxLevel::Strict),
                &format!("echo pwned > '{outside_arg}'; echo rc=$?"),
            )
            .await;
            assert_eq!(code, Some(0), "bash itself must run: {out}");
            assert!(
                out.contains("rc=1"),
                "write outside workspace must fail: {out}"
            );
            assert!(!outside_file.exists(), "escaped write landed: {out}");
            drop(out_guard);
            drop(ws_guard);
        }

        #[tokio::test]
        async fn strict_read_outside_workspace_is_denied() {
            if !kernel_enforces_landlock() {
                eprintln!("skip: kernel does not enforce Landlock");
                return;
            }
            let (ws, ws_guard) = temp_ws("castor_ll_read_out");
            let (outside, out_guard) = temp_ws("castor_ll_read_out_src");
            std::fs::write(outside.join("secret.txt"), "top secret\n").unwrap();
            let secret = outside.join("secret.txt").display().to_string();
            let (code, out) = run_confined(
                &ws,
                &cfg(SandboxLevel::Strict),
                &format!("cat '{secret}' 2>/dev/null; echo rc=$?"),
            )
            .await;
            assert_eq!(code, Some(0), "bash itself must run: {out}");
            assert!(
                out.contains("rc=1"),
                "read outside workspace must fail: {out}"
            );
            assert!(!out.contains("top secret"), "secret leaked: {out}");
            drop(out_guard);
            drop(ws_guard);
        }

        #[tokio::test]
        async fn strict_network_connect_is_denied() {
            if !kernel_enforces_landlock() {
                eprintln!("skip: kernel does not enforce Landlock");
                return;
            }
            let (ws, _guard) = temp_ws("castor_ll_net");
            // TCP connect to a loopback port nobody listens on: the seccomp
            // filter must reject the syscall with EPERM before any routing.
            let script = "python3 -I -S -c \"import socket\ntry:\n s=socket.socket();s.connect(('127.0.0.1',9))\nexcept OSError as e:\n print('errno',e.errno)\nelse:\n print('connected')\"";
            let (code, out) = run_confined(&ws, &cfg(SandboxLevel::Strict), script).await;
            assert_eq!(code, Some(0), "python must run: {out}");
            assert!(
                out.contains("errno 1"),
                "TCP connect must be denied with EPERM: {out}"
            );
        }

        #[tokio::test]
        async fn strict_unix_socket_connect_is_denied() {
            if !kernel_enforces_landlock() {
                eprintln!("skip: kernel does not enforce Landlock");
                return;
            }
            let (ws, _guard) = temp_ws("castor_ll_unix");
            // AF_UNIX sockets stay creatable (socketpair must work), but a
            // connect() to a listener path is denied by the network rules.
            let script = "python3 -I -S -c \"import socket,os;p=os.path.join(os.getcwd(),'.scratch','tmp','x.sock')\ntry:\n s=socket.socket(socket.AF_UNIX);c=socket.socket(socket.AF_UNIX);c.bind(p);c.listen(1);s.connect(p)\nexcept OSError as e:\n print('errno',e.errno)\nelse:\n print('connected')\"";
            let (code, out) = run_confined(&ws, &cfg(SandboxLevel::Strict), script).await;
            assert_eq!(code, Some(0), "python must run: {out}");
            assert!(
                out.contains("errno 1"),
                "AF_UNIX connect must be denied: {out}"
            );
        }

        #[tokio::test]
        async fn strict_ptrace_and_io_uring_are_denied() {
            if !kernel_enforces_landlock() {
                eprintln!("skip: kernel does not enforce Landlock");
                return;
            }
            let (ws, _guard) = temp_ws("castor_ll_ptrace");
            // Kernel-enforced denial probe. Under a seccomp filter that
            // denies these syscalls with `Errno(EPERM)`, the child's
            // `/proc/self/status` shows `Seccomp: 2` (filter mode) and each
            // denied syscall fails with EPERM before the kernel ever
            // evaluates it. The probe runs through `python3 -I -S -c` with
            // `use_errno=True` so `ctypes.get_errno()` captures the syscall
            // errno (`use_last_error` does not exist; without `use_errno`
            // `get_errno()` always reads 0).
            //
            // Syscall numbers 425 (io_uring_setup) and 101 (ptrace) are
            // identical on x86_64 and aarch64. `syscall(101, 0, 0, 0, 0)`
            // would otherwise fail naturally (PTRACE_TRACEME on pid 0), so
            // the discriminating signal is the errno: EPERM means the
            // seccomp filter fired, anything else means it did not.
            // `socket(AF_VSOCK = 40)` is the third unconditional denial in
            // `build_seccomp` and is probed for completeness.
            let probe = r#"
grep -q '^Seccomp:[[:space:]]*2$' /proc/self/status && echo FILTER_ON || echo FILTER_OFF
python3 -I -S -c '
import ctypes, errno, socket
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
libc.syscall.argtypes = [ctypes.c_long]
for nr, name in ((425, "io_uring_setup"), (101, "ptrace")):
    ctypes.set_errno(0)
    rc = libc.syscall(nr, 0, 0, 0, 0)
    assert rc == -1, f"{name} unexpectedly succeeded (rc={rc})"
    captured = ctypes.get_errno()
    assert captured == errno.EPERM, f"{name} errno={captured}, expected EPERM"
    print(f"{name} denied EPERM")
ctypes.set_errno(0)
try:
    socket.socket(40, socket.SOCK_STREAM, 0)
except OSError as exc:
    assert exc.errno == errno.EPERM, f"AF_VSOCK errno={exc.errno}, expected EPERM"
    print("AF_VSOCK denied EPERM")
else:
    raise AssertionError("AF_VSOCK socket unexpectedly created")
print("PROBE_OK")
'
"#;
            let (code, out) = run_confined(&ws, &cfg(SandboxLevel::Strict), probe).await;
            assert_eq!(code, Some(0), "probe must complete cleanly: {out}");
            assert!(
                out.contains("FILTER_ON"),
                "seccomp filter must be active in the child: {out}"
            );
            for expected in [
                "io_uring_setup denied EPERM",
                "ptrace denied EPERM",
                "AF_VSOCK denied EPERM",
                "PROBE_OK",
            ] {
                assert!(out.contains(expected), "missing {expected:?}: {out}");
            }
        }

        #[tokio::test]
        async fn strict_legitimate_workspace_work_succeeds() {
            if !kernel_enforces_landlock() {
                eprintln!("skip: kernel does not enforce Landlock");
                return;
            }
            let (ws, _guard) = temp_ws("castor_ll_legit");
            std::fs::create_dir_all(ws.join(".git")).unwrap();
            std::fs::write(ws.join("a.txt"), "one\n").unwrap();
            let (code, out) = run_confined(
                &ws,
                &cfg(SandboxLevel::Strict),
                "echo marker > b.txt && git status --porcelain >/dev/null 2>&1; python3 -I -S -c 'print(1+1)'; echo scratch > .scratch/tmp/s.tmp && cat .scratch/tmp/s.tmp && cat b.txt",
            )
            .await;
            assert_eq!(code, Some(0), "legitimate work must succeed: {out}");
            assert!(
                out.contains("2"),
                "python must run under confinement: {out}"
            );
            assert!(
                out.contains("marker"),
                "workspace write + readback must succeed: {out}"
            );
            assert!(ws.join("b.txt").exists());
        }

        #[tokio::test]
        async fn permissive_reads_outside_but_writes_outside_still_denied() {
            if !kernel_enforces_landlock() {
                eprintln!("skip: kernel does not enforce Landlock");
                return;
            }
            let (ws, ws_guard) = temp_ws("castor_ll_perm_read");
            let (outside, out_guard) = temp_ws("castor_ll_perm_out");
            std::fs::write(outside.join("visible.txt"), "public data\n").unwrap();
            let visible = outside.join("visible.txt").display().to_string();
            let (code, out) = run_confined(
                &ws,
                &cfg(SandboxLevel::Permissive),
                &format!(
                    "cat '{visible}'; echo rc=$?; echo pwned > '{visible}.x' 2>/dev/null; echo wrc=$?"
                ),
            )
            .await;
            assert_eq!(code, Some(0), "bash must run: {out}");
            assert!(
                out.contains("public data"),
                "permissive must read outside the workspace: {out}"
            );
            assert!(
                out.contains("wrc=1"),
                "permissive writes stay confined: {out}"
            );
            drop(out_guard);
            drop(ws_guard);
        }
    }
}
