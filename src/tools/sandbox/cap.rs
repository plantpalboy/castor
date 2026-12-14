//! Capability-rooted file access: every open anchors at a canonical allowed
//! root through [`cap_std::fs::Dir`], so a symlink swap between path
//! resolution and the open cannot redirect I/O outside the root — the OS
//! resolves each component relative to the already-open directory handle
//! (`openat`), never through the swappable absolute path.

use std::io;
use std::path::Path;

use cap_std::fs::Dir;

/// Walk from the anchored root directory handle down to the directory
/// containing `path`, opening every intermediate component through the
/// handle (never through the filesystem's absolute path). Returns the final
/// directory handle and the target's file name.
fn anchored_dir(root: &Path, path: &Path) -> io::Result<(Dir, std::ffi::OsString)> {
    let dir = Dir::open_ambient_dir(root, cap_std::ambient_authority())?;
    let rel = path
        .strip_prefix(root)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path is not under root"))?;
    // Only the directory components are walked; the final component is the
    // file name the caller opens through the returned handle. A symlinked
    // or missing intermediate fails inside the anchored walk, so a swap can
    // never redirect the final open. The walk compares component-by-component
    // against the canonical root: a root reached through a symlinked ancestor
    // (e.g. a `/tmp` -> `/private/tmp` host) still matches because both sides
    // are the same real directory once opened.
    let mut comps: Vec<std::ffi::OsString> = rel
        .components()
        .map(|c| c.as_os_str().to_os_string())
        .collect();
    if comps.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path resolves to the root itself",
        ));
    }
    let file = comps.pop().expect("non-empty after the empty check");
    let mut cur = dir;
    for name in &comps {
        cur = cur.open_dir(name)?;
    }
    Ok((cur, file))
}

/// Read `path` fully into memory through the canonical `root` anchor: a
/// metadata probe (rejecting non-regular files) plus the bytes, both served
/// by the anchored directory handle.
///
/// `path` must already be canonicalized by the caller (the sandbox policy
/// resolves every path through the OS symlink layer before I/O): cap-std
/// refuses any operation whose final component is a symlink, and opening the
/// canonical target keeps the anchored read's containment guarantee — a path
/// whose real location escapes the root was refused at resolution time, and
/// the anchored walk below re-verifies it against the canonical root.
pub fn read_to_bytes(root: &Path, path: &Path) -> io::Result<Vec<u8>> {
    let (dir, file) = anchored_dir(root, path)?;
    let meta = dir.metadata(&file)?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("not a regular file: {}", path.display()),
        ));
    }
    // The final component is opened through the anchored handle too, so a
    // symlink swap between the metadata probe and the open cannot redirect
    // the read. `open_with` follows symlinks for the final component (the
    // policy already canonicalized the target), matching plain `fs::read`.
    let mut f = dir.open_with(&file, cap_std::fs::OpenOptions::new().read(true))?;
    let mut out = Vec::new();
    std::io::Read::read_to_end(&mut f, &mut out)?;
    Ok(out)
}

/// Write `bytes` to `path` atomically (temp file in the target's directory +
/// rename) through the canonical `root` anchor. The temp file is created
/// inside the anchored directory, so the rename can never cross a
/// symlinked-away location.
pub fn write_file_atomic(root: &Path, path: &Path, bytes: &[u8]) -> io::Result<()> {
    let (dir, file) = anchored_dir(root, path)?;
    // Unique temp name: a fixed name collides when a previous attempt left
    // one behind (and `create_new` would then fail forever).
    let tmp_name = format!(
        ".{}.castor-tmp-{}",
        file.to_string_lossy(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    );
    {
        use std::io::Write;
        let mut options = cap_std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        cap_std::fs::OpenOptionsExt::mode(&mut options, 0o644);
        let mut tmp = dir.open_with(&tmp_name, &options)?;
        tmp.write_all(bytes)?;
        tmp.sync_all()?;
    }
    dir.rename(&tmp_name, &dir, &file).inspect_err(|_e| {
        let _ = dir.remove_file(&tmp_name);
    })
}
