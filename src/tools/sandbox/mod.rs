//! 5-layer path containment policy and symmetric sandbox policy.
//!
//! Layers (each a `pub fn` returning `Result<PathBuf, SandboxError>`):
//! 1. `resolve_workspace_root` — canonicalize the workspace root
//! 2. `verify_symlink_containment` — refuse symlink escapes
//! 3. `refuse_out_of_tree` — refuse absolute out-of-tree paths
//! 4. `normalize_traversal` — lexical normalization + traversal refusal
//! 5. `check_binary` — magic-number sniff → `BinaryFile` fail-fast
//!
//! The workspace root is always a `&Path` argument: no config, no env, no
//! globals. Errors are typed and carry verbatim refusal messages; nothing is
//! silently coerced.

pub mod binary;
pub mod cap;
pub mod env;
#[cfg(target_os = "linux")]
pub mod linux;
pub mod macos;
pub mod path;
#[cfg(test)]
mod tests;
#[cfg(target_os = "windows")]
pub mod windows;

use std::path::{Component, Path, PathBuf};

use thiserror::Error;

use crate::config::SandboxConfig;

pub use binary::check_binary;
pub use path::{
    canonical_or_self, normalize_traversal, refuse_out_of_tree, resolve_workspace_root,
    verify_symlink_containment,
};

#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("{0}")]
    InvalidPath(String),
    #[error("{0}")]
    NullByte(String),
    #[error("{0}")]
    DeviceName(String),
    #[error("{0}{BINDING_DENIAL_DIRECTIVE}")]
    PathEscape(String),
    #[error("{0}{BINDING_DENIAL_DIRECTIVE}")]
    SymlinkEscape(String),
    #[error("{0}")]
    WorkspaceRoot(String),
    #[error(
        "BinaryFileError: '{file}' is a binary file ({detected_type}); reason: {reason}. \
         A text-only model must not ingest binary content. Do NOT read this file as text. \
         To extract its text, use the `bash` tool with a format-appropriate extractor \
         (e.g. 'pdftotext file -' for PDF, 'strings file', 'exiftool file', 'unzip -l file') \
         and read the extracted text output instead. \
         This is the sanctioned exception for extracting text from binary files only — \
         it does NOT authorize bypassing any other denial or the workspace's allowed roots."
    )]
    BinaryFile {
        file: PathBuf,
        detected_type: String,
        reason: String,
    },
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Sensitive(String),
}

/// The policy directive appended to every **binding** refusal message
/// (`PathEscape`, `SymlinkEscape`, and the read-only-root write denial built in
/// [`super::fs::FsExecutor::resolve_with`]).
///
/// Three jobs:
///   1. Frame the denial as a *policy decision* (not a transient failure), so
///      the model stops looking for a "tweak and retry."
///   2. Explicitly forbid the bypass the tool-routing prior otherwise invites
///      (`bash`/`cat`, alternative paths, other tools) — this is the
///      load-bearing line: without it a `read_file`/`write_file` denial reads as
///      a soft limit and `bash` becomes the default escape hatch (the shell
///      policy only blocks *destructive* commands, not path reads, so the
///      bypass would actually succeed).
///   3. Give the *correct* action: stop, and surface the constraint in the
///      final report to the cloud peer / operator, with the exact target and the
///      root/permission that would unblock it.
///
/// Kept as a single source of truth so every sandbox denial carries identical
/// guidance. The `bash`-specific `ShellPolicyError` variants in
/// [`super::shell`] carry an equivalent one-sentence directive inlined (a
/// proc-macro `#[error]` cannot reference this const); keep those in sync with
/// this text and with the `Security & Authority` invariant in
/// [`crate::mcp::worker::build_worker_system_prompt`].
pub const BINDING_DENIAL_DIRECTIVE: &str = " \
This refusal is a binding sandbox policy decision, not a transient failure. \
Do NOT attempt to bypass it with `bash` (or `cat`/`cp`/`mv`/`tee`), alternative paths, \
or any other tool. \
If this file or resource is essential to the task, stop and report the constraint \
in your final report to the cloud peer / operator, naming the exact target and the \
allowed root or permission that would unblock it.";

// ---------------------------------------------------------------------------
// Symmetric allowed-read / write roots
// ---------------------------------------------------------------------------

/// The access a resolved path is granted under the [`SandboxPolicy`].
///
/// `ReadWrite` roots permit both reading and mutating; `ReadOnly` roots permit
/// reading only. `Deny` is the terminal class (a path in neither set); [`
/// SandboxPolicy::resolve`] maps it to a [`SandboxError::PathEscape`] rather
/// than returning it, but the variant is kept so callers can express "no
/// access" explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessClass {
    /// Path lands under a write root: reads and writes both allowed.
    ReadWrite,
    /// Path lands under a read-only root: reads allowed, writes denied.
    ReadOnly,
    /// Path lands in neither set: no access (normally surfaced as `PathEscape`).
    Deny,
}

/// A path together with the access class the [`SandboxPolicy`] grants it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPath {
    pub path: PathBuf,
    pub class: AccessClass,
}

impl ResolvedPath {
    /// Whether this resolution satisfies a read (RO ∪ RW) operation.
    pub fn permits_read(&self) -> bool {
        self.class != AccessClass::Deny
    }
    /// Whether this resolution satisfies a write (RW-only) operation.
    pub fn permits_write(&self) -> bool {
        self.class == AccessClass::ReadWrite
    }
}

/// Symmetric filesystem policy: a set of read-write roots and a (superset) set
/// of read-only roots.
///
/// This is the single source of truth that both the filesystem tools and the
/// (Linux) Landlock confinement derive their allowed-path classification from,
/// so the two layers never disagree.
///
/// Layers 1–5 (workspace-root resolution, symlink containment, out-of-tree
/// refusal, lexical normalization, binary sniff) remain intact as free
/// functions in submodules; this policy *generalizes* the single-root model to a
/// read/write split and adds tilde expansion, while delegating lexical
/// normalization to `path::normalize_lexical` and device-name refusal to
/// `path::is_reserved_device` so those invariants are preserved.
#[derive(Debug, Clone)]
pub struct SandboxPolicy {
    write_roots: Vec<PathBuf>,
    read_roots: Vec<PathBuf>,
    /// Canonical-resolved forms of [`Self::write_roots`], computed once at
    /// construction so membership checks never re-canonicalize a root.
    write_roots_canonical: Vec<PathBuf>,
    /// Canonical-resolved forms of [`Self::read_roots`].
    read_roots_canonical: Vec<PathBuf>,
    /// Case-insensitivity verdicts for the canonical write roots, computed
    /// once at construction (the volume probe is a filesystem round-trip).
    write_roots_ci: Vec<bool>,
    /// Case-insensitivity verdicts for the canonical read roots.
    read_roots_ci: Vec<bool>,
    /// Canonical workspace root (the first write root at construction).
    workspace: PathBuf,
    /// Canonical home directory, when the host exposes one: the anchor for
    /// the credential-directory protection rules.
    home: Option<PathBuf>,
    /// The security knobs the sensitive-path rules consult.
    cfg: SandboxConfig,
}

impl SandboxPolicy {
    /// Construct from explicit (already canonicalized) root lists.
    ///
    /// Read roots are a superset of write roots by convention: a path is
    /// `ReadWrite` iff it is under a write root, else `ReadOnly` iff it is
    /// under a read root, else `Deny` (surfaced as `PathEscape`).
    pub fn new(write_roots: Vec<PathBuf>, read_roots: Vec<PathBuf>) -> Self {
        Self::with_config(write_roots, read_roots, SandboxConfig::default())
    }

    /// [`Self::new`] with explicit sandbox knobs (the sensitive-path rules
    /// below consult them).
    pub fn with_config(
        write_roots: Vec<PathBuf>,
        read_roots: Vec<PathBuf>,
        cfg: SandboxConfig,
    ) -> Self {
        let write_roots = path::dedupe(write_roots);
        let read_roots = path::dedupe(read_roots);
        let write_roots_canonical: Vec<PathBuf> = write_roots
            .iter()
            .map(|r| path::canonical_resolve(r))
            .collect();
        let read_roots_canonical: Vec<PathBuf> = read_roots
            .iter()
            .map(|r| path::canonical_resolve(r))
            .collect();
        let write_roots_ci = write_roots_canonical
            .iter()
            .map(|r| path::volume_is_case_insensitive_pub(r))
            .collect();
        let read_roots_ci = read_roots_canonical
            .iter()
            .map(|r| path::volume_is_case_insensitive_pub(r))
            .collect();
        let workspace = write_roots
            .first()
            .map(|p| path::canonical_resolve(p))
            .unwrap_or_default();
        let home = path::home_dir().map(|h| path::canonical_resolve(&h));
        Self {
            write_roots,
            read_roots,
            write_roots_canonical,
            read_roots_canonical,
            write_roots_ci,
            read_roots_ci,
            workspace,
            home,
            cfg,
        }
    }

    /// The tight policy used by [`crate::tools::fs::FsExecutor::new`] and the
    /// eval runner, where only the workspace itself may be touched.
    pub fn workspace_only(root: &Path) -> Self {
        let ws = path::canonical_or_self(root);
        Self::new(vec![ws.clone()], vec![ws])
    }

    /// The production policy built by [`crate::tools::CompositeExecutor`]
    /// from the live config's sandbox knobs:
    ///
    /// - **write roots**: the canonicalized `workspace_root` plus every
    ///   `sandbox_extra_write_paths` entry that exists
    /// - **read roots**: the canonicalized `workspace_root`, the optional
    ///   `state_dir` (`~/.castor`, absent under `strict`), every existing
    ///   `sandbox_extra_read_paths` entry, and (Linux only) the system
    ///   library roots `/usr`, `/bin`, `/lib` (`/etc` is never a read root)
    ///
    /// The global `std::env::temp_dir()` is deliberately NOT a root: tool
    /// and child temp files live under `<workspace>/.scratch/tmp` (see
    /// [`Self::scratch_tmp_dir`]). Both the workspace root and the state dir
    /// are resolved to their *true* canonical paths **once, here, at
    /// construction** (via the OS symlink/junction layer), so every later
    /// membership check compares canonical-to-canonical.
    pub fn for_workspace(root: &Path, state_dir: Option<&Path>) -> Self {
        Self::for_workspace_with_config(root, state_dir, &SandboxConfig::default())
    }

    /// The single-root policy (workspace only) with explicit sandbox knobs:
    /// the eval-replay and test surface where nothing outside the workspace
    /// may be touched, but the sensitive-path rules still follow the knobs.
    pub fn workspace_only_with_config(root: &Path, cfg: &SandboxConfig) -> Self {
        let ws = path::canonical_or_self(root);
        Self::with_config(vec![ws.clone()], vec![ws], cfg.clone())
    }

    /// [`Self::for_workspace`] with explicit sandbox knobs (the production
    /// construction path from the live [`Config`]).
    pub fn for_workspace_with_config(
        root: &Path,
        state_dir: Option<&Path>,
        cfg: &SandboxConfig,
    ) -> Self {
        // Single canonical resolution of the workspace root (and, if supplied,
        // the state dir) so every root this policy holds is a true canonical
        // path, never a symlink or differently-cased spelling.
        let ws = path::canonical_or_self(root);
        let mut write_roots = vec![ws.clone()];
        for p in &cfg.extra_write_paths {
            let candidate = PathBuf::from(p);
            if candidate.exists() {
                write_roots.push(path::canonical_or_self(&candidate));
            }
        }
        let mut read_roots = vec![ws];
        // The state dir anchors the runner's spill scratch; `strict` runs
        // without it entirely.
        if let (Some(sd), false) = (state_dir, cfg.level == crate::config::SandboxLevel::Strict) {
            read_roots.push(path::canonical_or_self(sd));
        }
        for p in &cfg.extra_read_paths {
            let candidate = PathBuf::from(p);
            if candidate.exists() {
                read_roots.push(path::canonical_or_self(&candidate));
            }
        }
        #[cfg(target_os = "linux")]
        for p in ["/usr", "/bin", "/lib"] {
            read_roots.push(PathBuf::from(p));
        }
        Self::with_config(write_roots, read_roots, cfg.clone())
    }

    /// The per-workspace temp dir tool and child processes write through
    /// (`<workspace>/.scratch/tmp`): the only sanctioned temp location, so a
    /// child can never stage files in the shared system temp dir.
    pub fn scratch_tmp_dir(&self) -> PathBuf {
        self.workspace.join(".scratch").join("tmp")
    }

    /// The sandbox knobs this policy enforces.
    pub fn config(&self) -> &SandboxConfig {
        &self.cfg
    }

    /// The canonical root that anchors capability-rooted I/O for `real`
    /// (a fully canonicalized path): the first write root containing it,
    /// else the first read root. `None` when no root contains it (the
    /// caller then falls back to plain path I/O, which the policy has
    /// already classified).
    pub fn anchor_root(&self, real: &Path) -> Option<&Path> {
        self.write_roots_canonical
            .iter()
            .zip(self.write_roots_ci.iter())
            .find(|(root, ci)| path::membership(real, root, **ci))
            .map(|(root, _)| root.as_path())
            .or_else(|| {
                self.read_roots_canonical
                    .iter()
                    .zip(self.read_roots_ci.iter())
                    .find(|(root, ci)| path::membership(real, root, **ci))
                    .map(|(root, _)| root.as_path())
            })
    }

    /// The canonical workspace root (the first write root): the anchor for
    /// relative-path resolution and scratch placement.
    pub fn workspace_root(&self) -> &Path {
        &self.workspace
    }

    /// The child-process write capability roots for `workspace`: the
    /// canonical workspace, its `.scratch/tmp`, and every existing
    /// `extra_write_paths` entry (canonicalized, deduped). Windows
    /// confinement grants the workspace-write capability SID on exactly
    /// these directories.
    pub fn child_write_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.workspace.clone(), self.scratch_tmp_dir()];
        for p in &self.cfg.extra_write_paths {
            let candidate = PathBuf::from(p);
            if candidate.exists() {
                roots.push(path::canonical_or_self(&candidate));
            }
        }
        path::dedupe(roots)
    }

    /// Expand a leading `~` / `~user` prefix to the canonical `$HOME` before
    /// classification.
    pub fn expand_tilde_prefix(&self, input: &str) -> String {
        path::expand_tilde_prefix(input)
    }

    /// Classify a raw path string against the policy, resolving any *relative*
    /// path against the primary write root (the workspace).
    pub fn resolve(&self, input: &str) -> Result<ResolvedPath, SandboxError> {
        self.resolve_with_base(input, None)
    }

    /// Classify `input` against the policy, resolving any *relative* path
    /// against `base` instead of the primary write root (the workspace).
    ///
    /// The filesystem tools use this to honor the active task's working
    /// directory (`cwd`): a relative `path` is resolved against the cwd (which
    /// may be a subdirectory of the workspace, or the workspace root itself
    /// when no cwd is set) before containment is checked against the roots.
    ///
    /// **Single-root canonicalization.** Both the resolution base and the
    /// target are canonicalized through the OS symlink/junction layer before
    /// any containment decision: the base (relative-path anchor) and the
    /// target (the path being classified) are each reduced to their *true*
    /// canonical location so that a symlinked cwd — or a symlinked allowed
    /// root — never mismatches its canonical spelling (see
    /// [`path::canonical_resolve`]). The returned [`ResolvedPath::path`] is still the
    /// *lexically* normalized path (stable and printable); only the *decision*
    /// uses the canonical location. Callers that need `base` itself to be an
    /// allowed location must validate that separately (it is the caller's
    /// anchor, not a path the model asked for).
    pub fn resolve_with_base(
        &self,
        input: &str,
        base: Option<&Path>,
    ) -> Result<ResolvedPath, SandboxError> {
        if input.contains('\0') {
            return Err(SandboxError::NullByte(
                "NullByteError: Path contains prohibited null byte character".into(),
            ));
        }
        let expanded = self.expand_tilde_prefix(input);
        let posix = expanded.replace('\\', "/");
        let is_drive_prefix = {
            let mut ch = posix.chars();
            matches!((ch.next(), ch.next()), (Some(c), Some(':')) if c.is_ascii_alphabetic())
        };
        let is_drive_abs = is_drive_prefix && posix.as_bytes().get(2) == Some(&b'/');
        if is_drive_prefix && !is_drive_abs {
            return Err(SandboxError::PathEscape(format!(
                "PathEscapeError: Access denied. Path '{}' is a drive-relative path and escapes all allowed roots",
                input
            )));
        }
        if cfg!(windows) && posix.starts_with('/') {
            return Err(SandboxError::PathEscape(format!(
                "PathEscapeError: Access denied. Path '{}' escapes all allowed roots",
                input
            )));
        }
        // A relative path is resolved against the explicit base (the active
        // task cwd) when one is supplied, otherwise the primary write root
        // (the workspace). An absolute path (including Windows drive-anchored
        // `X:/...` on any host) is used as-is.
        let base = base
            .map(path::normalize_lexical)
            .unwrap_or_else(|| self.write_roots.first().cloned().unwrap_or_default());
        let p = if posix.starts_with('/') || is_drive_abs || Path::new(&posix).is_absolute() {
            PathBuf::from(posix)
        } else {
            base.join(&posix)
        };
        let normalized = path::normalize_lexical(&p);
        if let Some(name) = normalized.file_name()
            && path::is_reserved_device(&name.to_string_lossy())
        {
            return Err(SandboxError::DeviceName(format!(
                "DeviceNameError: Prohibited access to Windows reserved device '{}'",
                name.to_string_lossy().to_uppercase()
            )));
        }

        // (5) Canonical membership: resolve the target to its real
        // (symlink/junction-dereferenced) location — through the nearest
        // existing ancestor when the path does not yet exist — so a symlinked
        // allowed root (e.g. a user-relocated `~/.castor` symlink)
        // and any file beneath it compare against the canonical roots by their
        // *real* location. `membership` compares the real location against
        // the precomputed canonical roots (resolved once at policy
        // construction) through the OS symlink/junction layer, so
        // the real location and the roots always compare like-for-like.
        let real = path::canonical_resolve(&normalized);
        let real_in_write = self
            .write_roots_canonical
            .iter()
            .zip(self.write_roots_ci.iter())
            .any(|(rc, ci)| path::membership(&real, rc, *ci));
        let real_in_read = self
            .read_roots_canonical
            .iter()
            .zip(self.read_roots_ci.iter())
            .any(|(rc, ci)| path::membership(&real, rc, *ci));
        // Lexical membership: does the (symlink-free) spelling sit inside a
        // root? Used only to distinguish a symlink escape (lexical in, real
        // out) from a plain out-of-tree path (both out). This stays a pure
        // spelling check (never canonicalizes) so the two senses remain
        // distinct.
        let lexical_in_write = self
            .write_roots
            .iter()
            .any(|r| path::is_within(&normalized, r));
        let lexical_in_read = self
            .read_roots
            .iter()
            .any(|r| path::is_within(&normalized, r));
        if !real_in_write && !real_in_read {
            // The lexical spelling is in-tree but the *real* location is not:
            // a symlink escape (the target points outside every allowed root).
            if lexical_in_write || lexical_in_read {
                return Err(SandboxError::SymlinkEscape(format!(
                    "SymlinkEscapeError: Path '{}' resolves to '{}' escaping all allowed roots",
                    normalized.display(),
                    real.display()
                )));
            }
            // Lexically out of every root (and its real location is too): a
            // plain out-of-tree path, not a symlink error.
            return Err(SandboxError::PathEscape(format!(
                "PathEscapeError: Access denied. Path '{}' escapes all allowed roots",
                input
            )));
        }

        // (7) Class from the canonical location: RW beats RO.
        let class = if real_in_write {
            AccessClass::ReadWrite
        } else {
            AccessClass::ReadOnly
        };
        // (8) Sensitive-path rules: `.git` hook/config writes, `.env` reads
        // and writes under `strict`, and user-home credential directories are
        // refused with a typed binding denial regardless of root membership.
        self.check_sensitive(&real, class)?;
        Ok(ResolvedPath {
            path: normalized,
            class,
        })
    }

    /// The sensitive-path rules, applied to the canonical target location
    /// against the resolved access class:
    /// - writes into `.git/hooks` (anything under it) or `.git/config` inside
    ///   a write root are always refused;
    /// - `.env` and `.env.*` reads/writes are refused under `strict` unless
    ///   the name is a safe template (`.env.example` / `.env.sample` /
    ///   `.env.template`);
    /// - user-home credential locations (`.ssh`, `.aws`, `.gnupg`, `.kube`,
    ///   `.npmrc`, `.pypirc`, `.netrc`, `.git-credentials`, and
    ///   `.docker/config.json`) are refused for every access, except `.ssh`
    ///   when the sandbox config permits SSH.
    fn check_sensitive(&self, real: &Path, class: AccessClass) -> Result<(), SandboxError> {
        if class == AccessClass::ReadWrite && self.inside_git_write_guard(real) {
            return Err(SandboxError::Sensitive(format!(
                "SensitivePathError: Access denied. Writes under '.git/hooks' or to '.git/config' are prohibited by the sandbox policy.{}",
                BINDING_DENIAL_DIRECTIVE
            )));
        }
        if self.cfg.level == crate::config::SandboxLevel::Strict && self.is_env_secret_name(real) {
            return Err(SandboxError::Sensitive(format!(
                "SensitivePathError: Access denied. '{}' holds environment secrets the strict sandbox never exposes.{}",
                real.display(),
                BINDING_DENIAL_DIRECTIVE
            )));
        }
        // Credential stores are refused for every access. `~/.ssh` is the
        // one exception, and only when the sandbox config permits SSH; the
        // other stores stay denied even under `permissive`.
        if self.inside_home_credentials(real) {
            let ssh_permitted = self
                .inside_ssh_dir(real)
                .is_some_and(|_| self.cfg.effective_allow_ssh());
            if !ssh_permitted {
                return Err(SandboxError::Sensitive(format!(
                    "SensitivePathError: Access denied. '{}' is a credential location the sandbox never exposes.{}",
                    real.display(),
                    BINDING_DENIAL_DIRECTIVE
                )));
            }
        }
        Ok(())
    }

    /// Whether `real` sits under (or is) the user's `~/.ssh` directory.
    fn inside_ssh_dir<'a>(&self, real: &'a Path) -> Option<&'a Path> {
        let home = self.home.as_ref()?;
        let rest = real.strip_prefix(home).ok()?;
        match rest.components().next() {
            Some(Component::Normal(n)) if n.eq_ignore_ascii_case(".ssh") => Some(real),
            _ => None,
        }
    }

    /// Whether `real` sits under `.git/hooks` or is the `.git/config` file of
    /// any workspace write root.
    fn inside_git_write_guard(&self, real: &Path) -> bool {
        self.write_roots_canonical.iter().any(|root| {
            let Some(rest) = real.strip_prefix(root).ok() else {
                return false;
            };
            let mut comps = rest.components();
            if comps.next() != Some(Component::Normal(std::ffi::OsStr::new(".git"))) {
                return false;
            }
            match comps.next() {
                Some(Component::Normal(n)) if n == "hooks" => true,
                Some(Component::Normal(n)) if n == "config" => comps.next().is_none(),
                _ => false,
            }
        })
    }

    /// Whether `real` names a `.env` secret file (`.env`, or `.env.*` outside
    /// the safe-template allowlist).
    fn is_env_secret_name(&self, real: &Path) -> bool {
        let Some(name) = real.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        if name == ".env" {
            return true;
        }
        let Some(stem) = name.strip_prefix(".env.") else {
            return false;
        };
        !matches!(stem, "example" | "sample" | "template")
    }

    /// Whether `real` is a user-home credential location: one of the listed
    /// credential dirs/files directly under `$HOME`, or `~/.docker/config.json`.
    fn inside_home_credentials(&self, real: &Path) -> bool {
        let Some(home) = self.home.as_ref() else {
            return false;
        };
        // Case-insensitive comparison: the credential names are ASCII and
        // Windows home dirs arrive in either case spelling.
        let ci = cfg!(windows) || path::volume_is_case_insensitive_pub(home);
        let eq = |a: &str, b: &str| -> bool {
            if ci {
                a.eq_ignore_ascii_case(b)
            } else {
                a == b
            }
        };
        let Some(rest) = real.strip_prefix(home).ok() else {
            return false;
        };
        let denied = match rest.components().next() {
            Some(Component::Normal(n)) => {
                let name = n.to_string_lossy();
                [
                    ".ssh",
                    ".aws",
                    ".gnupg",
                    ".kube",
                    ".npmrc",
                    ".pypirc",
                    ".netrc",
                    ".git-credentials",
                ]
                .iter()
                .any(|d| eq(name.as_ref(), d))
            }
            _ => false,
        };
        denied
            || (rest.components().count() == 2
                && rest
                    .components()
                    .nth(0)
                    .and_then(|c| c.as_os_str().to_str())
                    .is_some_and(|c| eq(c, ".docker"))
                && rest
                    .components()
                    .nth(1)
                    .and_then(|c| c.as_os_str().to_str())
                    .is_some_and(|c| eq(c, "config.json")))
    }
}
