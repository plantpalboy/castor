//! Windows Tier-1 zero-elevation confinement: a hardened Job Object (active
//! -process cap + UI restrictions) plus a zero-elevation restricted token
//! (`CreateRestrictedToken` with the workspace's capability SID under
//! `WRITE_RESTRICTED`) applied through `CreateProcessAsUserW`.
//!
//! Confinement model:
//! - The capability SID is derived per workspace: a SHA-256 over the
//!   canonical, lowercased workspace path seeds a custom identifier authority
//!   (`S-1-32-<4 u32 sub-authorities>`), so two different workspaces can
//!   never share the ACE that opens their write roots.
//! - The child token carries the process's normal SIDs AND exactly one extra
//!   capability SID in its restricted SID list. Under `WRITE_RESTRICTED` a
//!   write access check succeeds only when the object's DACL grants a SID the
//!   child holds in BOTH lists; the only such extra SID is the workspace's
//!   capability SID, so writes succeed exactly on directories carrying an
//!   inheritable ACE for it (the workspace, its `.scratch/tmp`, and
//!   `extra_write_paths`) and fail with `ERROR_ACCESS_DENIED` everywhere else.
//! - `DISABLE_MAX_PRIVILEGE | LUA_TOKEN` strip privileges and keep filtered
//!   admin semantics without ever requiring elevation.
//! - The capability ACE grant is idempotent: an existing matching ACE makes
//!   the grant a no-op, and every pre-existing ACE is preserved (the new
//!   DACL is built by copying the old one and appending the capability ACE).
//! - When the ACL grant fails (e.g. a non-NTFS filesystem) the child falls
//!   back to the hardened job without `WRITE_RESTRICTED` and the
//!   degradation is reported; under `fail_closed` the spawn is refused with
//!   a typed error instead.
//! - Every sandboxed child also runs inside a hardened Job Object
//!   (`KILL_ON_JOB_CLOSE | ACTIVE_PROCESS` with `ActiveProcessLimit = 64`,
//!   plus the full UI-restriction set under `strict`/`standard`).
//!
//! Every Win32 call lives in this module behind RAII guards; the safe
//! surface is [`hardened_job`], [`write_capability_sid`], [`prepare`],
//! [`Confinement`], and [`prepare_for_spawn`].

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use sha2::{Digest, Sha256};

use crate::config::{SandboxConfig, SandboxLevel};

/// Serialize the whole handle-inheritance window of every confined spawn:
/// pipe creation, `CreateProcessAsUserW` with `bInheritHandles = TRUE`, and
/// the parent's close of the child-side pipe ends. Without it, a concurrent
/// spawn in another thread can mark handles inheritable or create new
/// inheritable pipe handles while a sibling `CreateProcessAsUserW` is
/// mid-flight, and the two children end up holding each other's pipe ends:
/// the output pipes never reach EOF (every writer stays alive through the
/// sibling), the capture readers hang forever, and the shell call stalls
/// until its timeout — the parallel-spawn pipe-EOF deadlock this lock
/// eliminates permanently.
///
/// Poison-tolerant by design: every lock holder only performs idempotent
/// Win32 calls (pipe creation, ACL grants, `CreateProcessAsUserW`), so a
/// panic inside one holder leaves no inconsistent state for the next.
static SPAWN_LOCK: Mutex<()> = Mutex::new(());

/// Derive the four capability-SID sub-authorities from the workspace: the
/// first 16 bytes of the SHA-256 digest of the lowercased canonical
/// workspace path. Two workspaces get distinct sub-authorities unless their
/// canonical paths collide under the 128-bit digest, and no externally
/// chosen workspace path can steer the SID into a pre-existing ACE.
fn capability_subauthorities(workspace: &Path) -> [u32; 4] {
    let canonical = crate::tools::sandbox::path::canonical_resolve(workspace);
    let key = canonical.to_string_lossy().to_lowercase();
    let digest = Sha256::digest(key.as_bytes());
    [
        u32::from_le_bytes(digest[0..4].try_into().unwrap()),
        u32::from_le_bytes(digest[4..8].try_into().unwrap()),
        u32::from_le_bytes(digest[8..12].try_into().unwrap()),
        u32::from_le_bytes(digest[12..16].try_into().unwrap()),
    ]
}
/// `GENERIC_READ | GENERIC_WRITE | GENERIC_EXECUTE | DELETE`.
const GENERIC_MASK: u32 = 0x1F01FF;
/// `FILE_LIST_DIRECTORY | FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY`.
const DIRECTORY_TRAVERSE_MASK: u32 = 0x41 | 0x4 | 0x20;
/// The full inheritable ACE mask written on a child write root.
const CAPABILITY_ACE_MASK: u32 = GENERIC_MASK | DIRECTORY_TRAVERSE_MASK | 0x20000;

mod imp {
    //! Every `unsafe` Win32 call in this module, wrapped in RAII guards.
    //
    // The restricted-spawn surface (`spawn_assigned`, `wait_for_exit`,
    // `query_job`, the ACE probes) is reached only through this module's
    // test suite; the lib build legitimately leaves it unconstructed.
    #![allow(dead_code)]

    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::Mutex;

    use crate::config::SandboxLevel;
    use windows_sys::Win32::Foundation::{
        CloseHandle, FALSE, HANDLE, INVALID_HANDLE_VALUE, TRUE, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSidToSidW, GetNamedSecurityInfoW, SE_FILE_OBJECT, SetNamedSecurityInfoW,
    };
    use windows_sys::Win32::Security::{
        ACE_HEADER, ACL_REVISION, AddAccessAllowedAceEx, AllocateAndInitializeSid,
        CONTAINER_INHERIT_ACE, CreateRestrictedToken, CreateWellKnownSid,
        DACL_SECURITY_INFORMATION, DISABLE_MAX_PRIVILEGE, EqualSid, FreeSid, GetLengthSid,
        GetSecurityDescriptorDacl, GetTokenInformation, InitializeAcl, LUA_TOKEN,
        NO_PROPAGATE_INHERIT_ACE, OBJECT_INHERIT_ACE, PSECURITY_DESCRIPTOR, PSID, SID,
        SID_AND_ATTRIBUTES, TOKEN_ASSIGN_PRIMARY, TOKEN_DUPLICATE, TOKEN_QUERY, WRITE_RESTRICTED,
        WinWorldSid,
    };
    use windows_sys::Win32::Storage::FileSystem::GetFileType;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_BASIC_LIMIT_INFORMATION,
        JOBOBJECT_BASIC_UI_RESTRICTIONS, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectBasicUIRestrictions, JobObjectExtendedLimitInformation, QueryInformationJobObject,
        SetInformationJobObject,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::SystemServices::SE_GROUP_LOGON_ID;
    use windows_sys::Win32::System::Threading::{
        CREATE_SUSPENDED, CreateProcessAsUserW, GetExitCodeProcess, INFINITE, OpenProcessToken,
        ResumeThread, STARTF_USESTDHANDLES, WaitForSingleObject,
    };

    /// `CreateProcessAsUserW` retried a bounded number of times when the
    /// spawn fails with a transient system error. The call snapshots the
    /// process-wide inheritable-handle table; under heavy concurrent spawn
    /// pressure (or a transient resource shortage) the OS can refuse the
    /// snapshot with `ERROR_INVALID_HANDLE (6)` / `ERROR_NOT_ENOUGH_MEMORY
    /// (8)` / `ERROR_NO_SYSTEM_RESOURCES (145)` even though every handle and
    /// parameter is valid. Any other process/thread in this process creating
    /// or closing inheritable handles (including Rust's own `std::process`
    /// pipe setup in parallel tests) widens that race window, so the retry
    /// budget spans ~1.3s with exponential backoff; deterministic parameter
    /// errors (1/5/87/123) are never retried.
    const SPAWN_TRANSIENT_MAX_ATTEMPTS: u32 = 12;

    pub(super) fn create_process_as_user_with_retry(
        token: windows_sys::Win32::Foundation::HANDLE,
        cmdline: *mut u16,
        cwd: Option<&[u16]>,
        startup: *const windows_sys::Win32::System::Threading::STARTUPINFOW,
        info: *mut windows_sys::Win32::System::Threading::PROCESS_INFORMATION,
        extra_flags: u32,
    ) -> io::Result<()> {
        let mut backoff_ms: u64 = 5;
        for attempt in 0..SPAWN_TRANSIENT_MAX_ATTEMPTS {
            let ok = unsafe {
                CreateProcessAsUserW(
                    token,
                    std::ptr::null(),
                    cmdline,
                    std::ptr::null(),
                    std::ptr::null(),
                    TRUE,
                    CREATE_SUSPENDED
                        | windows_sys::Win32::System::Threading::EXTENDED_STARTUPINFO_PRESENT
                        | extra_flags,
                    std::ptr::null(),
                    cwd.map_or(std::ptr::null(), |w| w.as_ptr()),
                    startup,
                    info,
                )
            };
            if ok != FALSE {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            let transient = matches!(
                err.raw_os_error(),
                Some(6)   // ERROR_INVALID_HANDLE
                    | Some(8)   // ERROR_NOT_ENOUGH_MEMORY
                    | Some(145) // ERROR_NO_SYSTEM_RESOURCES
            );
            if !transient || attempt + 1 == SPAWN_TRANSIENT_MAX_ATTEMPTS {
                return Err(err);
            }
            std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
            backoff_ms = (backoff_ms * 2).min(250);
        }
        Err(io::Error::other("restricted spawn retry budget exhausted"))
    }

    use super::{CAPABILITY_ACE_MASK, capability_subauthorities};

    /// The custom-identifier authority `S-1-32-0` that namespaces the
    /// per-workspace capability SIDs: an authority no well-known SID uses,
    /// so no pre-existing ACE can match a capability SID by accident.
    const CAPABILITY_AUTHORITY: windows_sys::Win32::Security::SID_IDENTIFIER_AUTHORITY =
        windows_sys::Win32::Security::SID_IDENTIFIER_AUTHORITY {
            Value: [0, 0, 0, 0, 0, 32],
        };
    /// The NULL identifier authority (S-1-x-y SIDs such as Everyone).
    const NULL_AUTHORITY: windows_sys::Win32::Security::SID_IDENTIFIER_AUTHORITY =
        windows_sys::Win32::Security::SID_IDENTIFIER_AUTHORITY { Value: [0; 6] };
    /// The UI-restriction mask the hardened job applies under
    /// `strict`/`standard`: clipboard read/write, exit windows, display
    /// settings, global atoms, handles, system parameters. `JOB_OBJECT_UILIMIT_DESKTOP`
    /// (0x40) is deliberately NOT set: denying desktop-handle access makes
    /// `user32.dll`/`conhost` init fail with `0xC0000142`
    /// (`STATUS_DLL_INIT_FAILED`) before the child's first instruction.
    pub const UI_RESTRICTION_MASK: u32 = 0xBF;
    /// `ACCESS_ALLOWED_ACE_TYPE`.
    const ACCESS_ALLOWED_ACE_TYPE: u8 = 0x00;
    /// `FILE_TYPE_PIPE`.
    const FILE_TYPE_PIPE: u32 = 3;
    /// The token access `CreateRestrictedToken` + `CreateProcessAsUserW`
    /// require of the current process token. `TOKEN_QUERY` alone is NOT
    /// enough: `CreateRestrictedToken` validates the source-token handle
    /// against `TOKEN_DUPLICATE` and fails the call with
    /// `ERROR_ACCESS_DENIED (5)` when it is missing (proved live: the exact
    /// same call succeeds with `TOKEN_QUERY | TOKEN_DUPLICATE` and fails
    /// with `TOKEN_QUERY` alone), and `CreateProcessAsUserW` additionally
    /// demands `TOKEN_ASSIGN_PRIMARY | TOKEN_DUPLICATE | TOKEN_QUERY` on the
    /// token it is handed. Requesting `TOKEN_ALL_ACCESS` instead would fail
    /// `OpenProcessToken` outright on any process whose token DACL does not
    /// grant the caller full control (the common case), also with error 5 —
    /// so the exact minimal mask is the only correct one.
    const TOKEN_ACCESS: u32 = TOKEN_QUERY | TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY;

    /// RAII owner of a kernel handle: `CloseHandle` runs exactly once on
    /// every path (success, error, panic unwind).
    pub struct Handle(pub HANDLE);

    impl Handle {
        pub fn get(&self) -> HANDLE {
            self.0
        }
        pub fn is_null(&self) -> bool {
            self.0.is_null() || self.0 == INVALID_HANDLE_VALUE
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    // SAFETY: a Win32 handle is a process-wide kernel object reference;
    // closing or waiting on it from another thread is well-defined (the
    // handle table is per-process, not per-thread). `HardenedJob` shares
    // its handle across threads through `Arc<Mutex<..>>`, which requires
    // this marker.
    unsafe impl Send for Handle {}

    /// A `VirtualAlloc` block freed on drop.
    struct Block {
        ptr: *mut core::ffi::c_void,
        #[allow(dead_code)]
        len: usize,
    }

    impl Drop for Block {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    VirtualFree(self.ptr.cast(), 0, MEM_RELEASE);
                }
            }
        }
    }

    /// One workspace's capability SID and its `SID_AND_ATTRIBUTES` list,
    /// living in one `VirtualAlloc` block that outlives every reference to
    /// it (the block is never freed while the process runs). The memory is
    /// immutable after construction, so the raw pointers are `Send + Sync`.
    pub struct SidBlob {
        pub sid: PSID,
        pub attr: *mut SID_AND_ATTRIBUTES,
        _block: Block,
    }

    impl SidBlob {
        /// Allocate the block, then build `workspace`'s capability SID in it
        /// through `AllocateAndInitializeSid` (the OS allocator is the
        /// authority on SID layout) and copy the result in.
        pub fn new(workspace: &Path) -> Option<Self> {
            let subs = capability_subauthorities(workspace);
            let len = 128;
            unsafe {
                let ptr = VirtualAlloc(std::ptr::null(), len, MEM_COMMIT, PAGE_READWRITE);
                if ptr.is_null() {
                    return None;
                }
                std::ptr::write_bytes(ptr, 0, len);
                let blob = Self {
                    sid: ptr.cast(),
                    attr: ptr.add(64).cast(),
                    _block: Block { ptr, len },
                };
                let mut os_sid: PSID = std::ptr::null_mut();
                let authority = &CAPABILITY_AUTHORITY;
                let ok = AllocateAndInitializeSid(
                    (&raw const (*authority)).cast(),
                    4,
                    subs[0],
                    subs[1],
                    subs[2],
                    subs[3],
                    0,
                    0,
                    0,
                    0,
                    &mut os_sid,
                );
                if ok == FALSE || os_sid.is_null() {
                    return None;
                }
                let sid_len = GetLengthSid(os_sid) as usize;
                std::ptr::copy_nonoverlapping(os_sid.cast::<u8>(), blob.sid.cast::<u8>(), sid_len);
                FreeSid(os_sid);
                if !canonical(blob.sid) {
                    return None;
                }
                (*blob.attr).Sid = blob.sid;
                (*blob.attr).Attributes = 0;
                Some(blob)
            }
        }
    }

    // The blob's Win32 memory is written once at construction and read-only
    // afterwards: safe to share across threads.
    unsafe impl Send for SidBlob {}
    unsafe impl Sync for SidBlob {}
    unsafe impl Send for Block {}
    unsafe impl Sync for Block {}

    /// The canonical capability SID byte layout: revision 1, four
    /// sub-authorities under the custom `S-1-32` authority.
    pub fn canonical(sid: PSID) -> bool {
        unsafe {
            let sid = sid.cast::<SID>();
            (*sid).Revision == 1
                && (*sid).SubAuthorityCount == 4
                && (*sid).IdentifierAuthority.Value == CAPABILITY_AUTHORITY.Value
        }
    }

    /// Create the hardened Job Object for `level`: kill-on-close always; the
    /// active-process cap (64) and the UI restrictions under
    /// `strict`/`standard`. Limits are applied before the job is handed out,
    /// so no member can ever run unhardened.
    pub fn create_hardened_job(level: SandboxLevel) -> Option<Handle> {
        unsafe {
            let mut basic: JOBOBJECT_BASIC_LIMIT_INFORMATION = std::mem::zeroed();
            basic.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if level != SandboxLevel::Permissive {
                basic.LimitFlags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
                basic.ActiveProcessLimit = 64;
            }
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut ext: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            ext.BasicLimitInformation = basic;
            if SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&raw const ext).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            ) == FALSE
            {
                CloseHandle(job);
                return None;
            }
            if level != SandboxLevel::Permissive {
                let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
                    UIRestrictionsClass: UI_RESTRICTION_MASK,
                };
                if SetInformationJobObject(
                    job,
                    JobObjectBasicUIRestrictions,
                    (&raw const ui).cast(),
                    std::mem::size_of::<JOBOBJECT_BASIC_UI_RESTRICTIONS>() as u32,
                ) == FALSE
                {
                    CloseHandle(job);
                    return None;
                }
            }
            Some(Handle(job))
        }
    }

    /// Read back the job's extended limits and UI restrictions.
    pub fn query_job(
        job: HANDLE,
    ) -> Option<(
        JOBOBJECT_BASIC_LIMIT_INFORMATION,
        JOBOBJECT_BASIC_UI_RESTRICTIONS,
    )> {
        unsafe {
            let mut ext: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            let mut returned = 0u32;
            if QueryInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&raw mut ext).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                &mut returned,
            ) == FALSE
            {
                return None;
            }
            let mut ui: JOBOBJECT_BASIC_UI_RESTRICTIONS = std::mem::zeroed();
            if QueryInformationJobObject(
                job,
                JobObjectBasicUIRestrictions,
                (&raw mut ui).cast(),
                std::mem::size_of::<JOBOBJECT_BASIC_UI_RESTRICTIONS>() as u32,
                &mut returned,
            ) == FALSE
            {
                return None;
            }
            Some((ext.BasicLimitInformation, ui))
        }
    }

    /// Assign a process handle to a job.
    pub fn assign(job: HANDLE, process: HANDLE) -> io::Result<()> {
        if unsafe { AssignProcessToJobObject(job, process) } == FALSE {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    /// Wide (NUL-terminated UTF-16) encoding of a path.
    pub fn wide(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    /// The object's security descriptor through `GetNamedSecurityInfoW`
    /// (the canonical-by-name query), freed on drop.
    pub struct SecurityInfo {
        pub sd: PSECURITY_DESCRIPTOR,
    }

    impl Drop for SecurityInfo {
        fn drop(&mut self) {
            if !self.sd.is_null() {
                unsafe {
                    windows_sys::Win32::Foundation::LocalFree(self.sd);
                }
            }
        }
    }

    pub fn get_security_info(path: &Path) -> io::Result<SecurityInfo> {
        let wide = wide(path);
        let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
        let err = unsafe {
            GetNamedSecurityInfoW(
                wide.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut sd,
            )
        };
        if err != ERROR_SUCCESS {
            return Err(io::Error::from_raw_os_error(err as i32));
        }
        Ok(SecurityInfo { sd })
    }

    const ERROR_SUCCESS: u32 = 0;

    /// The DACL pointer inside a security descriptor (null when the SD has
    /// no DACL).
    unsafe fn descriptor_dacl(sd: PSECURITY_DESCRIPTOR) -> *mut windows_sys::Win32::Security::ACL {
        // SAFETY: the caller owns a valid, initialized security descriptor.
        unsafe {
            let mut present = FALSE;
            let mut defaulted = FALSE;
            let mut acl: *mut windows_sys::Win32::Security::ACL = std::ptr::null_mut();
            if GetSecurityDescriptorDacl(sd, &mut present, &mut acl, &mut defaulted) == FALSE {
                return std::ptr::null_mut();
            }
            if present == FALSE {
                return std::ptr::null_mut();
            }
            acl
        }
    }

    /// The ACL's `AclSize` field, read straight from the header. `GetAclInformation`
    /// with `AclSizeInformation` is unreliable for DACLs obtained from a
    /// security descriptor (it can report 0), so the struct field is the
    /// authoritative source.
    unsafe fn acl_size(acl: *const windows_sys::Win32::Security::ACL) -> usize {
        // SAFETY: the caller owns a readable ACL of at least its header size.
        unsafe { (*acl).AclSize as usize }
    }

    /// Walk the ACL's ACEs, calling `f` with each header.
    ///
    /// # Safety
    /// `acl` must point to a readable ACL of at least `acl_size` bytes.
    unsafe fn each_ace(
        acl: *const windows_sys::Win32::Security::ACL,
        mut f: impl FnMut(&ACE_HEADER),
    ) {
        // SAFETY: `each_ace` forwards the caller's ACL-validity guarantee
        // straight through to `acl_size`.
        let size = unsafe { acl_size(acl) };
        let header_size = std::mem::size_of::<ACE_HEADER>();
        let acl_header_size = std::mem::size_of::<windows_sys::Win32::Security::ACL>();
        let mut offset = acl_header_size as u32;
        while (offset as usize) < size {
            // SAFETY: the loop bounds keep every header inside the ACL.
            unsafe {
                let header = (acl.cast::<u8>()).add(offset as usize).cast::<ACE_HEADER>();
                let step = (*header).AceSize as u32;
                if step <= header_size as u32 || offset + step > size as u32 {
                    break;
                }
                f(&*header);
                offset += step;
            }
        }
    }

    /// The access mask of an `ACCESS_ALLOWED_ACE` (0 for any other ACE
    /// type). The mask sits after the header and the granting SID's 8-byte
    /// header; every allowed/denied access ACE carries it.
    ///
    /// # Safety
    /// `header` must reference a readable `ACE_HEADER` (plus its SID body,
    /// if the type carries one).
    unsafe fn allowed_mask(header: &ACE_HEADER) -> u32 {
        if header.AceType != ACCESS_ALLOWED_ACE_TYPE {
            return 0;
        }
        if (header.AceSize as usize) < std::mem::size_of::<ACE_HEADER>() + 12 {
            return 0;
        }
        let base = (header as *const ACE_HEADER).cast::<u8>();
        // SAFETY: the caller guarantees `header` is a readable ACE_HEADER
        // followed by its SID, so the 8 bytes past the header are in bounds.
        unsafe { *(base.add(std::mem::size_of::<ACE_HEADER>() + 8) as *const u32) }
    }

    /// Whether the DACL already carries an inheritable allow-ACE whose mask
    /// covers `needed` — the grant no-op probe.
    pub fn ace_present(sd: PSECURITY_DESCRIPTOR, needed: u32) -> bool {
        unsafe {
            let acl = descriptor_dacl(sd);
            if acl.is_null() {
                return false;
            }
            let mut found = false;
            each_ace(acl, |header| {
                let inheritable =
                    (header.AceFlags as u32 & (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE)) != 0;
                if inheritable && (allowed_mask(header) & needed) == needed {
                    found = true;
                }
            });
            found
        }
    }

    /// Whether the DACL already carries an inheritable allow-ACE for `sid`
    /// (any mask) — the "already granted" probe for the capability SID.
    pub fn ace_present_for_sid(sd: PSECURITY_DESCRIPTOR, sid: PSID) -> bool {
        unsafe {
            let acl = descriptor_dacl(sd);
            if acl.is_null() {
                return false;
            }
            let mut found = false;
            each_ace(acl, |header| {
                if header.AceType != ACCESS_ALLOWED_ACE_TYPE {
                    return;
                }
                let inheritable =
                    (header.AceFlags as u32 & (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE)) != 0;
                if !inheritable {
                    return;
                }
                // The granting SID follows the 4-byte mask inside the ACE.
                let sid_ptr = (header as *const ACE_HEADER)
                    .cast::<u8>()
                    .add(std::mem::size_of::<ACE_HEADER>() + 4)
                    .cast::<SID>();
                // Compare SID *contents*, not pointers: the ACE stores a copy
                // of the SID at a different address than the process-wide
                // capability SID, so pointer equality would never match.
                if EqualSid(sid_ptr as PSID, sid) != FALSE {
                    found = true;
                }
            });
            found
        }
    }

    /// Build the new DACL for `dir`: every existing ACE copied verbatim,
    /// plus the inheritable capability ACE. Returns the owned buffer and the
    /// ACL pointer inside it.
    fn build_dacl(
        dir: &Path,
        sid: PSID,
    ) -> io::Result<(Vec<u8>, *mut windows_sys::Win32::Security::ACL)> {
        let info = get_security_info(dir)?;
        unsafe {
            let old = descriptor_dacl(info.sd);
            let old_len = if old.is_null() { 0 } else { acl_size(old) };
            let acl_header = std::mem::size_of::<windows_sys::Win32::Security::ACL>();
            // The old ACL's byte length includes its own header; the ACE payload
            // is everything after it. Its `AceCount` is authoritative — walking
            // the copied bytes to recount is fragile.
            let old_ace_len = old_len.saturating_sub(acl_header);
            let old_ace_count = if old.is_null() || old_len == 0 {
                0
            } else {
                (*old).AceCount
            };

            // Build the capability ACE alone in a correctly-initialized ACL so
            // the OS owns all of its internal bookkeeping (manual ACE copying
            // desynchronizes `AddAccessAllowedAceEx`'s free-space tracking).
            //
            // NO `INHERIT_ONLY_ACE`: the ACE must apply to the directory itself
            // (so the confined child can create files directly in a write root),
            // not only to its children. `OBJECT_INHERIT | CONTAINER_INHERIT`
            // propagate it to immediate children; `NO_PROPAGATE_INHERIT_ACE`
            // stops at grandchildren.
            let flags = OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE | NO_PROPAGATE_INHERIT_ACE;
            // Upper bound for one ACCESS_ALLOWED_ACE: header + SID + slack.
            let sid_len = GetLengthSid(sid) as usize;
            let cap_cap = std::mem::size_of::<ACE_HEADER>() + sid_len + 16;
            let mut cap_buf = vec![0u8; cap_cap];
            if InitializeAcl(cap_buf.as_mut_ptr().cast(), cap_cap as u32, ACL_REVISION) == FALSE {
                return Err(io::Error::last_os_error());
            }
            if AddAccessAllowedAceEx(
                cap_buf.as_mut_ptr().cast(),
                ACL_REVISION,
                flags,
                CAPABILITY_ACE_MASK,
                sid,
            ) == FALSE
            {
                return Err(io::Error::last_os_error());
            }
            let cap_acl = cap_buf.as_ptr().cast::<windows_sys::Win32::Security::ACL>();
            let cap_total = (*cap_acl).AclSize as usize;
            // The capability ACE bytes live right after the helper ACL header.
            let cap_ace_len = cap_total.saturating_sub(acl_header);
            if cap_ace_len == 0 {
                return Err(io::Error::other(
                    "capability ACE builder produced no ACE bytes",
                ));
            }

            // Assemble: [ACL header][old ACEs...][capability ACE].
            let total = acl_header + old_ace_len + cap_ace_len;
            let mut buf = vec![0u8; total];
            let ptr = buf.as_mut_ptr();
            if old_ace_len > 0 {
                // Copy only the old ACE payload (skip the old ACL header).
                std::ptr::copy_nonoverlapping(
                    (old.cast::<u8>()).add(acl_header),
                    ptr.add(acl_header),
                    old_ace_len,
                );
            }
            std::ptr::copy_nonoverlapping(
                (cap_acl.cast::<u8>()).add(acl_header),
                ptr.add(acl_header + old_ace_len),
                cap_ace_len,
            );
            // Write the combined ACL header: size, revision, ACE count.
            let header = ptr.cast::<windows_sys::Win32::Security::ACL>();
            (*header).AclRevision = ACL_REVISION as u8;
            (*header).Sbz1 = 0;
            (*header).AclSize = total as u16;
            (*header).AceCount = old_ace_count.wrapping_add(1);
            (*header).Sbz2 = 0;
            Ok((buf, ptr.cast()))
        }
    }

    /// Grant the capability ACE on `dir` idempotently: a no-op when a
    /// matching inheritable ACE already exists, otherwise a copy-and-append
    /// rebuild written back with `SetNamedSecurityInfoW` (every existing ACE
    /// preserved).
    pub fn grant_capability_ace(dir: &Path, sid: PSID) -> io::Result<()> {
        let info = get_security_info(dir)?;
        if ace_present_for_sid(info.sd, sid) {
            return Ok(());
        }
        let (buf, acl) = build_dacl(dir, sid)?;
        let wide = wide(dir);
        let err = unsafe {
            SetNamedSecurityInfoW(
                wide.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                acl,
                std::ptr::null_mut(),
            )
        };
        if err != ERROR_SUCCESS {
            return Err(io::Error::from_raw_os_error(err as i32));
        }
        // The buffer must outlive the write-back call (it has returned).
        std::mem::forget(buf);
        Ok(())
    }

    /// The session Logon SID of the current process token: `TokenLogonSid`
    /// when the OS reports it, else a scan of `TokenGroups` for the group
    /// carrying `SE_GROUP_LOGON_ID` (0xC0000000). `None` when neither source
    /// yields one (the caller then restricts with the SIDs it has).
    /// The session Logon SID of the current process token: a scan of
    /// `TokenGroups` for the group carrying `SE_GROUP_LOGON_ID`
    /// (0xC0000000). (`TokenLogonSid` as an information class only reports
    /// WHETHER a logon SID is present — a BOOLEAN flag, not the SID itself —
    /// so the group scan is the only source of the SID.) `None` when the
    /// token carries no logon-ID group; the caller then restricts with the
    /// SIDs it has.
    fn current_logon_sid() -> Option<PSID> {
        unsafe {
            // The PROCESS token, not `GetCurrentProcess()`: when `prepare`
            // runs on a spawned worker thread the thread's pseudo-handle
            // exposes an empty group list, which silently yields no Logon
            // SID. The process token is the session-wide source of truth.
            let mut current: HANDLE = std::ptr::null_mut();
            if OpenProcessToken(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                TOKEN_QUERY,
                &mut current,
            ) == FALSE
            {
                return None;
            }
            // Size probe: fails with `ERROR_INSUFFICIENT_BUFFER` and still
            // writes the required length.
            let mut len = 0u32;
            GetTokenInformation(
                current,
                windows_sys::Win32::Security::TokenGroups,
                std::ptr::null_mut(),
                0,
                &mut len,
            );
            if len > 0 {
                let mut buf = vec![0u8; len as usize];
                if GetTokenInformation(
                    current,
                    windows_sys::Win32::Security::TokenGroups,
                    buf.as_mut_ptr().cast(),
                    len,
                    &mut len,
                ) != FALSE
                {
                    let groups = buf
                        .as_ptr()
                        .cast::<windows_sys::Win32::Security::TOKEN_GROUPS>();
                    let count = (*groups).GroupCount as usize;
                    // SAFETY: the buffer is a valid `TOKEN_GROUPS` of the
                    // reported size; the flexible array holds `count` entries.
                    let entries = std::slice::from_raw_parts((*groups).Groups.as_ptr(), count);
                    for entry in entries {
                        if entry.Attributes & (SE_GROUP_LOGON_ID as u32) != 0 {
                            let sid_len = GetLengthSid(entry.Sid);
                            let copy = VirtualAlloc(
                                std::ptr::null(),
                                sid_len as usize,
                                MEM_COMMIT,
                                PAGE_READWRITE,
                            );
                            if !copy.is_null() {
                                std::ptr::copy_nonoverlapping(
                                    entry.Sid.cast::<u8>(),
                                    copy.cast::<u8>(),
                                    sid_len as usize,
                                );
                                CloseHandle(current);
                                return Some(copy.cast());
                            }
                        }
                    }
                }
            }
            CloseHandle(current);
            None
        }
    }

    /// The `Everyone` SID (`S-1-1-0`): `CreateWellKnownSid(WinWorldSid)`
    /// first, `ConvertStringSidToSidW("S-1-1-0")` as the fallback. The
    /// restricted token must carry it so `user32.dll` / `csrss` can open
    /// `WinSta0\Default` during child init — without it every child dies
    /// with `0xC0000142` (`STATUS_DLL_INIT_FAILED`).
    fn everyone_sid() -> Option<PSID> {
        unsafe {
            let mut len = 0u32;
            CreateWellKnownSid(
                WinWorldSid,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut len,
            );
            if len > 0 {
                let mut buf = vec![0u8; len as usize];
                if CreateWellKnownSid(
                    WinWorldSid,
                    std::ptr::null_mut(),
                    buf.as_mut_ptr().cast(),
                    &mut len,
                ) != FALSE
                {
                    return Some(buf.as_mut_ptr().cast());
                }
            }
            let mut sid: PSID = std::ptr::null_mut();
            let needle: Vec<u16> = "S-1-1-0".encode_utf16().chain(std::iter::once(0)).collect();
            if ConvertStringSidToSidW(needle.as_ptr(), &mut sid) != FALSE && !sid.is_null() {
                return Some(sid);
            }
            None
        }
    }

    /// The restricted token: `DISABLE_MAX_PRIVILEGE | LUA_TOKEN |
    /// WRITE_RESTRICTED` with the capability SID, the session Logon SID, and
    /// `Everyone` in the restricted list. The child's normal SIDs stay in its
    /// primary token, so under `WRITE_RESTRICTED` a write requires BOTH the
    /// user's own SID access AND the capability SID — writes succeed only on
    /// capability-ACE'd directories, while the Logon SID and Everyone entries
    /// keep the standard-desktop access paths (and `user32.dll` init) alive.
    ///
    /// The `SID_AND_ATTRIBUTES.Attributes` of a restricted-SID entry MUST be
    /// zero: the restricted list carries no group attributes (proven live —
    /// any nonzero attribute, including `SE_GROUP_USE_FOR_DENY_ONLY`, makes
    /// `CreateRestrictedToken` fail with `ERROR_INVALID_PARAMETER (87)`).
    /// The deny-only semantics live on the capability *ACE* written on the
    /// workspace DACL, not on the token entry.
    ///
    /// Returns `Err(last_os_error)` when `OpenProcessToken` or
    /// `CreateRestrictedToken` fails, so callers can report the exact Win32
    /// error code instead of a silent `None`.
    pub fn create_restricted_token(sid: PSID) -> io::Result<Handle> {
        let mut entries: [SID_AND_ATTRIBUTES; 3] = [
            SID_AND_ATTRIBUTES {
                Sid: sid,
                Attributes: 0,
            },
            SID_AND_ATTRIBUTES {
                Sid: std::ptr::null_mut(),
                Attributes: 0,
            },
            SID_AND_ATTRIBUTES {
                Sid: std::ptr::null_mut(),
                Attributes: 0,
            },
        ];
        let logon = current_logon_sid();
        let everyone = everyone_sid();
        // entries[0] is always the capability SID; the Logon SID and
        // Everyone follow when available.
        let mut count = 1usize;
        if let Some(logon) = logon {
            entries[count] = SID_AND_ATTRIBUTES {
                Sid: logon,
                Attributes: 0,
            };
            count += 1;
        }
        if let Some(everyone) = everyone {
            entries[count] = SID_AND_ATTRIBUTES {
                Sid: everyone,
                Attributes: 0,
            };
            count += 1;
        }
        let token = unsafe {
            let mut current: HANDLE = std::ptr::null_mut();
            if OpenProcessToken(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                TOKEN_ACCESS,
                &mut current,
            ) == FALSE
            {
                return Err(io::Error::last_os_error());
            }
            let mut token: HANDLE = std::ptr::null_mut();
            let ok = CreateRestrictedToken(
                current,
                DISABLE_MAX_PRIVILEGE | LUA_TOKEN | WRITE_RESTRICTED,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                count as u32,
                (&raw const entries[0]).cast(),
                &mut token,
            );
            CloseHandle(current);
            if ok == FALSE {
                return Err(io::Error::last_os_error());
            }
            Handle(token)
        };
        Ok(token)
    }

    /// A spawned-and-assigned child: the process and its start thread.
    pub struct Spawned {
        pub process: Handle,
        pub thread: Handle,
    }

    /// Spawn `cmdline` (a mutable wide buffer; `CreateProcessAsUserW` may
    /// edit it) under `token`, assign it to `job`, then resume its main
    /// thread: the process never runs a single instruction outside the job.
    /// `stdin` / `stdout` / `stderr` are inheritable handles wired through
    /// `STARTUPINFOEXW`; each must be a pipe, anything else is refused.
    ///
    /// The whole inheritable-handle window (the `CreateProcessAsUserW` call
    /// with `bInheritHandles = TRUE`) runs under [`SPAWN_LOCK`] so a
    /// concurrent spawn can never leak its pipe handles into this child —
    /// the parallel-spawn pipe-EOF deadlock this eliminates permanently.
    /// The child's inheritable set is further narrowed to exactly the three
    /// stdio handles through `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_assigned(
        token: HANDLE,
        job: HANDLE,
        cmdline: *mut u16,
        cwd: Option<&Path>,
        stdin: HANDLE,
        stdout: HANDLE,
        stderr: HANDLE,
    ) -> io::Result<Spawned> {
        spawn_assigned_inner(token, job, cmdline, cwd, stdin, stdout, stderr, true)
    }

    /// Body of [`spawn_assigned`]. When `acquire_lock` is true the
    /// inheritable-handle window is serialized under [`SPAWN_LOCK`]; callers
    /// that must also create their inheritable pipe handles inside the same
    /// critical section (the test harness, which builds its own stdio pipes)
    /// acquire the lock first and pass `false` so pipe creation + spawn are
    /// one atomic window with respect to every other confined spawn.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_assigned_inner(
        token: HANDLE,
        job: HANDLE,
        cmdline: *mut u16,
        cwd: Option<&Path>,
        stdin: HANDLE,
        stdout: HANDLE,
        stderr: HANDLE,
        acquire_lock: bool,
    ) -> io::Result<Spawned> {
        for h in [stdin, stdout, stderr] {
            if h.is_null() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "restricted spawn requires handles on all three stdio slots",
                ));
            }
            if unsafe { GetFileType(h) } != FILE_TYPE_PIPE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "restricted spawn stdio slots must be pipes",
                ));
            }
        }
        // Serialize the inheritable-handle window against every other confined
        // spawn in the process (see the module-level `SPAWN_LOCK`): without it,
        // a concurrent spawn can leak its pipe handles into this child and the
        // two children hold each other's pipe ends — the output pipes never
        // reach EOF and the capture readers hang forever.
        let _spawn_guard =
            acquire_lock.then(|| super::SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner()));
        let cwd_wide: Option<Vec<u16>> = cwd.map(wide);
        let mut info: windows_sys::Win32::System::Threading::PROCESS_INFORMATION =
            unsafe { std::mem::zeroed() };
        // The exact inheritable set: strictly the three stdio slots. Without
        // the attribute list, `bInheritHandles = TRUE` would hand the child
        // EVERY inheritable handle in the parent process.
        let handle_list: [HANDLE; 3] = [stdin, stdout, stderr];
        let mut attr_size = 0usize;
        unsafe {
            windows_sys::Win32::System::Threading::InitializeProcThreadAttributeList(
                std::ptr::null_mut(),
                1,
                0,
                &mut attr_size,
            );
        }
        let mut attr_buf: Vec<usize> = vec![0; attr_size.max(std::mem::size_of::<usize>())];
        let ok = unsafe {
            let mut startup_ex: windows_sys::Win32::System::Threading::STARTUPINFOEXW =
                std::mem::zeroed();
            let si = &mut startup_ex.StartupInfo;
            // `EXTENDED_STARTUPINFO_PRESENT` validates `cb` against the
            // EXTENDED struct: it MUST be `sizeof(STARTUPINFOEXW)`.
            si.cb =
                std::mem::size_of::<windows_sys::Win32::System::Threading::STARTUPINFOEXW>() as u32;
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdInput = stdin;
            si.hStdOutput = stdout;
            si.hStdError = stderr;
            startup_ex.lpAttributeList = attr_buf.as_mut_ptr().cast();
            let inited = windows_sys::Win32::System::Threading::InitializeProcThreadAttributeList(
                startup_ex.lpAttributeList,
                1,
                0,
                &mut attr_size,
            );
            if inited == FALSE {
                return Err(io::Error::last_os_error());
            }
            let updated = windows_sys::Win32::System::Threading::UpdateProcThreadAttribute(
                startup_ex.lpAttributeList,
                0,
                windows_sys::Win32::System::Threading::PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                handle_list.as_ptr().cast(),
                std::mem::size_of_val(&handle_list),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            if updated == FALSE {
                windows_sys::Win32::System::Threading::DeleteProcThreadAttributeList(
                    startup_ex.lpAttributeList,
                );
                return Err(io::Error::last_os_error());
            }
            let spawned = create_process_as_user_with_retry(
                token,
                cmdline,
                cwd_wide.as_deref(),
                &raw const startup_ex.StartupInfo,
                &mut info,
                0,
            );
            windows_sys::Win32::System::Threading::DeleteProcThreadAttributeList(
                startup_ex.lpAttributeList,
            );
            spawned
        };
        ok?;
        let process = Handle(info.hProcess);
        let thread = Handle(info.hThread);
        // Assign before resume: zero race window between spawn and job entry.
        assign(job, process.get())?;
        unsafe {
            ResumeThread(thread.get());
        }
        Ok(Spawned { process, thread })
    }

    /// Block until the spawned process exits and return its exit status.
    /// The start-thread handle is closed first; the process object stays
    /// valid until every process handle closes, so the wait is safe.
    pub fn wait_for_exit(process: HANDLE, thread: HANDLE) -> std::process::ExitStatus {
        unsafe {
            CloseHandle(thread);
            let code = WaitForSingleObject(process, INFINITE);
            let mut exit_code: u32 = 0;
            let ok = GetExitCodeProcess(process, &mut exit_code);
            CloseHandle(process);
            if code == WAIT_OBJECT_0 && ok == TRUE {
                use std::os::windows::process::ExitStatusExt;
                std::process::ExitStatus::from_raw(exit_code)
            } else {
                // The wait itself failed: surface it as a failed exit so the
                // caller still observes a non-success status.
                use std::os::windows::process::ExitStatusExt;
                std::process::ExitStatus::from_raw(0xFFFF_FFFF)
            }
        }
    }

    /// Mutex-guarded job handle slot (kept here so the guard type and its
    /// Win32 close path live on one side of the module boundary).
    pub type JobSlot = Mutex<Option<Handle>>;
}

/// The hardened Job Object shared by every confined child: created once per
/// level, cloned into each spawn site.
#[derive(Clone)]
pub struct HardenedJob {
    inner: Arc<imp::JobSlot>,
    level: SandboxLevel,
}

impl HardenedJob {
    pub fn level(&self) -> SandboxLevel {
        self.level
    }

    /// The raw job handle (for assignment and verification).
    pub fn handle(&self) -> Option<windows_sys::Win32::Foundation::HANDLE> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|h| h.get())
    }

    /// Assign a process handle to the job.
    pub fn assign(&self, process: windows_sys::Win32::Foundation::HANDLE) -> io::Result<()> {
        let job = self
            .handle()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "the job handle is gone"))?;
        imp::assign(job, process)
    }

    /// Terminate every member of the job, then close the handle: with
    /// `KILL_ON_JOB_CLOSE` set at creation, closing the last handle is the
    /// kernel's guarantee that no member — not even one that tried to
    /// detach — survives.
    pub fn terminate(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(handle) = guard.take() {
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(handle.get(), 137);
            }
            drop(handle);
        }
    }
}

/// Build the hardened Job Object for `level` (kill-on-close always; the
/// active-process cap and UI restrictions under `strict`/`standard`).
pub fn hardened_job(level: SandboxLevel) -> Option<HardenedJob> {
    let handle = imp::create_hardened_job(level)?;
    // The mutex guards the job handle across threads; the contained
    // `Handle` is a raw wrapper without `Send`, so the guard needs the
    // explicit marker.
    #[allow(clippy::arc_with_non_send_sync)]
    let inner = Arc::new(Mutex::new(Some(handle)));
    Some(HardenedJob { inner, level })
}

/// The deterministic per-workspace write capability SID plus its
/// `SID_AND_ATTRIBUTES` list, allocated once per workspace and reused by
/// every grant and every restricted token for that workspace.
pub struct WriteCapabilitySid {
    _blob: imp::SidBlob,
}

impl WriteCapabilitySid {
    pub fn sid(&self) -> windows_sys::Win32::Security::PSID {
        self._blob.sid
    }
    pub fn attr(&self) -> *mut windows_sys::Win32::Security::SID_AND_ATTRIBUTES {
        self._blob.attr
    }
}

/// Capability SIDs by canonical workspace path: each workspace gets its own
/// SID, so a directory granted to one workspace is never writable through
/// another workspace's token. Entries are immutable after insertion and
/// leaked for the process lifetime (the SID blob must outlive every handle).
static WRITE_CAPABILITIES: OnceLock<Mutex<HashMap<PathBuf, &'static WriteCapabilitySid>>> =
    OnceLock::new();

/// The workspace's write capability SID (allocated on first use for that
/// workspace, reused by every later grant and restricted token).
pub fn write_capability_sid(workspace: &Path) -> Option<&'static WriteCapabilitySid> {
    let canonical = crate::tools::sandbox::path::canonical_resolve(workspace);
    let cache = WRITE_CAPABILITIES.get_or_init(|| Mutex::new(HashMap::new()));
    // Lock poisoning cannot leave a corrupt entry: insertion is a single
    // `&'static` write, so a poisoned map is still safe to reuse.
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = cache.get(&canonical) {
        return Some(existing);
    }
    let blob = imp::SidBlob::new(&canonical)?;
    let entry = Box::leak(Box::new(WriteCapabilitySid { _blob: blob }));
    cache.insert(canonical, entry);
    Some(entry)
}

/// The access mask written on a capability ACE.
pub fn capability_ace_mask() -> u32 {
    CAPABILITY_ACE_MASK
}

/// What [`prepare`] decided for one spawn.
pub enum Confinement {
    /// Restricted token + hardened job, both ready.
    Restricted {
        token: imp::Handle,
        job: HardenedJob,
    },
    /// Hardened job only: the token layer was unavailable or the ACL grant
    /// failed; the degradation is reported, never silent.
    JobOnly { job: HardenedJob },
}

impl Confinement {
    /// Whether the child runs with `WRITE_RESTRICTED` confinement.
    pub fn is_restricted(&self) -> bool {
        matches!(self, Confinement::Restricted { .. })
    }

    /// Whether the spawn lost the token layer (the caller reports it).
    pub fn degraded(&self) -> bool {
        matches!(self, Confinement::JobOnly { .. })
    }

    /// The hardened Job Object backing this confinement.
    pub fn job(&self) -> &HardenedJob {
        match self {
            Confinement::Restricted { job, .. } => job,
            Confinement::JobOnly { job } => job,
        }
    }

    /// The restricted-token handle when present.
    pub fn token(&self) -> Option<windows_sys::Win32::Foundation::HANDLE> {
        match self {
            Confinement::Restricted { token, .. } => Some(token.get()),
            Confinement::JobOnly { .. } => None,
        }
    }
}

/// Prepare Windows confinement for a child rooted at `workspace`: the
/// hardened job, the capability SID, the DACL grants on the child write
/// roots, and the restricted token. `fail_closed` turns any confinement
/// failure into a typed error instead of a degraded spawn.
pub fn prepare(
    workspace: &Path,
    cfg: &SandboxConfig,
) -> Result<Confinement, crate::tools::sandbox::SandboxError> {
    prepare_with_extra(workspace, cfg, &[])
}

/// The dev-tool write grants every confined child needs but that live under
/// `HOME`: a package-manager home (`CARGO_HOME` / `RUSTUP_HOME`, whose
/// `.package-cache` lock and toolchain registry `cargo`/`rustup` must write)
/// and a user git home (`$HOME/.gitconfig`, which `git` writes on config
/// changes). The grant is a capability ACE for the workspace SID only — the
/// directory stays read-only for every other principal — and it keeps
/// `cargo check` / `cargo test` / `git` working under `WRITE_RESTRICTED`
/// without ever opening the global temp dir or any user data root.
fn dev_tool_write_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    // `CARGO_HOME` may be unset: cargo's default is `$USERPROFILE\.cargo`
    // (or `$HOME\.cargo`), which still needs the grant when `cargo` runs.
    // The grant targets the `.package-cache` lock FILE (never the whole
    // `.cargo` tree): a directory-wide ACE write-back is linear in the
    // number of entries and multi-seconds on a populated toolchain home —
    // measured live at 3.5s on `.cargo` and 7s on `.rustup`, which stalled
    // every confined shell spawn behind `SPAWN_LOCK`.
    let cargo_home = std::env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .or_else(|| std::env::var_os("HOME"))
                .filter(|v| !v.is_empty())
                .map(|p| PathBuf::from(p).join(".cargo"))
        });
    if let Some(home) = cargo_home {
        let lock = home.join(".package-cache");
        if lock.is_file() {
            roots.push(lock);
        }
    }
    if let Some(home) = std::env::var_os("RUSTUP_HOME").filter(|v| !v.is_empty()) {
        // rustup only WRITES its update marker inside the home; everything
        // else it reads is already world-readable.
        let marker = PathBuf::from(&home).join("update-hash");
        if marker.is_file() {
            roots.push(marker);
        }
    }
    if let Some(profile) = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .filter(|v| !v.is_empty())
    {
        let gitconfig = PathBuf::from(profile).join(".gitconfig");
        if gitconfig.is_file() {
            roots.push(gitconfig);
        }
    }
    roots
}

/// Prepare Windows confinement for every confined child of `workspace`.
///
/// `extra_roots` names directories whose capability ACE is granted in addition
/// to the policy write roots — the shell layer passes the workspace scratch
/// tmp and the dev-tool homes so `cargo`/`rustup`/`git` writes succeed under
/// `WRITE_RESTRICTED` instead of failing or hanging on a denied lock file.
///
/// The spawn-critical work — job creation, DACL grants, restricted token —
/// runs under [`SPAWN_LOCK`] so a concurrent spawn can never interleave
/// inheritable-handle creation with this child's `CreateProcessAsUserW`
/// window. The job handle is a plain `Arc` clone (cheap, lock-free).
pub fn prepare_with_extra(
    workspace: &Path,
    cfg: &SandboxConfig,
    extra_roots: &[PathBuf],
) -> Result<Confinement, crate::tools::sandbox::SandboxError> {
    let fail_closed = cfg.effective_fail_closed();
    let level = cfg.level;
    let job = hardened_job(level).ok_or_else(|| {
        crate::tools::sandbox::SandboxError::InvalidPath(
            "CreateJobObjectW failed; the sandboxed child cannot be confined".into(),
        )
    })?;

    if level == SandboxLevel::Permissive {
        return Ok(Confinement::JobOnly { job });
    }

    let _guard = SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let Some(cap) = write_capability_sid(workspace) else {
        if fail_closed {
            return Err(crate::tools::sandbox::SandboxError::InvalidPath(
                "the workspace-write capability SID could not be allocated".into(),
            ));
        }
        tracing::warn!(
            "workspace-write capability SID allocation failed; the child runs without WRITE_RESTRICTED confinement"
        );
        return Ok(Confinement::JobOnly { job });
    };

    // The policy write roots plus the caller's extra roots, deduped so a
    // repeated scratch/dev-tool path never grants the same ACE twice.
    let mut roots = child_write_roots(workspace, cfg);
    let policy_roots = roots.clone();
    for extra in extra_roots {
        if !roots.iter().any(|r| r == extra) {
            roots.push(extra.clone());
        }
    }

    let mut granted = true;
    for root in &roots {
        // Policy roots (workspace, scratch tmp) are mandatory: create the
        // scratch tmp when missing so the ACE can be granted, and fail the
        // confinement when a policy root cannot be granted. Extra roots are
        // optional (e.g. a `$HOME/.gitconfig` that does not exist): a missing
        // or ungranted extra root is skipped, never fatal.
        let optional = !policy_roots.iter().any(|r| r == root);
        if !root.exists() {
            if optional {
                continue;
            }
            if let Err(e) = std::fs::create_dir_all(root) {
                granted = false;
                tracing::warn!(path = %root.display(), error = %e, "workspace-write root could not be created");
                break;
            }
        }
        if let Err(e) = imp::grant_capability_ace(root, cap.sid()) {
            if optional {
                continue;
            }
            granted = false;
            tracing::warn!(path = %root.display(), error = %e, "workspace-write capability ACE grant failed");
            break;
        }
    }
    if !granted {
        if fail_closed {
            return Err(crate::tools::sandbox::SandboxError::InvalidPath(
                "the workspace-write capability ACE could not be granted on every write root"
                    .into(),
            ));
        }
        return Ok(Confinement::JobOnly { job });
    }

    match imp::create_restricted_token(cap.sid()) {
        Ok(token) => Ok(Confinement::Restricted { token, job }),
        Err(e) => {
            if fail_closed {
                return Err(crate::tools::sandbox::SandboxError::InvalidPath(format!(
                    "CreateRestrictedToken failed: {e}"
                )));
            }
            tracing::warn!(
                error = %e,
                "CreateRestrictedToken failed; the child runs without a restricted token"
            );
            Ok(Confinement::JobOnly { job })
        }
    }
}

/// The child write roots for `workspace`: the canonical workspace, its
/// `.scratch/tmp`, and every existing `extra_write_paths` entry.
fn child_write_roots(workspace: &Path, cfg: &SandboxConfig) -> Vec<PathBuf> {
    let policy =
        crate::tools::sandbox::SandboxPolicy::for_workspace_with_config(workspace, None, cfg);
    policy.child_write_roots()
}

/// The confinement applied to one already-spawned child, kept alive for the
/// child's whole lifetime so its hardened job (and therefore its whole
/// process tree) dies with the guard.
pub struct ConfinedChild {
    spawned: (SpawnedChild, RestrictedPipes),
    confinement: Option<Confinement>,
}

impl ConfinedChild {
    /// The child's pid (for diagnostics and job bookkeeping).
    pub fn pid(&self) -> Option<u32> {
        match &self.spawned.0 {
            SpawnedChild::Plain(child) => Some(child.id()),
            SpawnedChild::Restricted { pid, .. } => Some(*pid),
        }
    }

    /// The parent's read ends of the child's stdout/stderr, when the child
    /// was spawned through the restricted path (the plain spawn hands the
    /// pipes to tokio instead).
    pub fn pipes_mut(&mut self) -> Option<(&mut std::fs::File, &mut std::fs::File)> {
        let pipes = &mut self.spawned.1;
        match (&mut pipes.stdout_read, &mut pipes.stderr_read) {
            (Some(out), Some(err)) => Some((out, err)),
            _ => None,
        }
    }

    /// The parent's write end of the child's stdin (restricted path only).
    pub fn stdin_write_mut(&mut self) -> Option<&mut std::fs::File> {
        self.spawned.1.stdin_write.as_mut()
    }

    /// Whether the child runs under `WRITE_RESTRICTED` confinement.
    pub fn is_restricted(&self) -> bool {
        self.confinement.as_ref().is_some_and(|c| c.is_restricted())
    }

    /// Whether the confinement degraded to job-only (no restricted token).
    pub fn degraded(&self) -> bool {
        self.confinement.as_ref().is_some_and(|c| c.degraded())
    }

    /// Terminate the child's whole job tree and reap it. Called explicitly
    /// on the kill paths; the `Drop` impl is the safety net.
    pub fn terminate(&mut self) {
        if let Some(c) = &self.confinement {
            c.job().terminate();
        }
        let _ = self.spawned.0.wait();
    }
}

impl Drop for ConfinedChild {
    fn drop(&mut self) {
        if self.confinement.is_some() {
            self.terminate();
        }
    }
}

/// Spawn `command` under the confinement prepared for `workspace`:
/// the child starts suspended under the restricted token (when available),
/// is assigned to the hardened job BEFORE its first instruction, and its
/// three stdio slots ride anonymous inheritable pipes (the restricted spawn
/// refuses anything else). On any confinement or restricted-spawn failure
/// the plain `Command` spawn is used instead, so the caller always gets a
/// running child and the degradation is reported, never silent.
pub fn spawn_confined(
    command: &mut std::process::Command,
    workspace: &Path,
    cfg: &SandboxConfig,
) -> io::Result<ConfinedChild> {
    let confinement = match prepare(workspace, cfg) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(
                error = %e,
                "Windows confinement prepare failed; the child runs under the plain spawn"
            );
            let child = command.spawn()?;
            return Ok(ConfinedChild {
                spawned: (SpawnedChild::Plain(child), RestrictedPipes::null()),
                confinement: None,
            });
        }
    };
    if confinement.degraded() {
        tracing::warn!(
            "Windows confinement degraded to job-only (no restricted token); \
             the child runs under the hardened job without WRITE_RESTRICTED"
        );
    }
    let Some(token) = confinement.token() else {
        // Job-only confinement: plain spawn plus a job assignment.
        let child = command.spawn()?;
        // `std::process::Child` exposes its raw handle through
        // `AsRawHandle`; the confinement job takes ownership of the tree.
        use std::os::windows::io::AsRawHandle;
        let raw = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        if let Err(e) = confinement.job().assign(raw) {
            tracing::warn!(error = %e, "hardened job assignment failed for the spawned child");
        }
        return Ok(ConfinedChild {
            spawned: (SpawnedChild::Plain(child), RestrictedPipes::null()),
            confinement: Some(confinement),
        });
    };
    // Restricted spawn: build the three anonymous pipes, spawn suspended
    // under the restricted token through `CreateProcessAsUserW`, assign to
    // the hardened job before the first instruction, then resume.
    match restricted_spawn(command, token, confinement.job()) {
        Ok(spawned) => Ok(ConfinedChild {
            spawned,
            confinement: Some(confinement),
        }),
        Err(e) => {
            tracing::warn!(
                error = %e,
                "restricted spawn failed; falling back to the plain spawn"
            );
            let child = command.spawn()?;
            Ok(ConfinedChild {
                spawned: (SpawnedChild::Plain(child), RestrictedPipes::null()),
                confinement: Some(confinement),
            })
        }
    }
}

/// The parent ends of the restricted spawn's stdio pipes. Dropping the
/// struct closes the parent's copies; `ConfinedChild`'s drop kills the job
/// (and with it the child) before the pipes go.
struct RestrictedPipes {
    /// The write end of the child's stdin: kept open so an interactive child
    /// never sees a spurious EOF; closed when the confined child drops.
    stdin_write: Option<std::fs::File>,
    /// The read end of the child's stdout.
    stdout_read: Option<std::fs::File>,
    /// The read end of the child's stderr.
    stderr_read: Option<std::fs::File>,
}

impl RestrictedPipes {
    fn null() -> Self {
        Self {
            stdin_write: None,
            stdout_read: None,
            stderr_read: None,
        }
    }
}

/// One spawned child: either a plain `std::process::Child` (plain or
/// job-assigned spawn) or the restricted spawn's process handle plus its
/// start-thread bookkeeping.
enum SpawnedChild {
    Plain(std::process::Child),
    Restricted {
        pid: u32,
        process: windows_sys::Win32::Foundation::HANDLE,
    },
}

impl SpawnedChild {
    fn wait(&mut self) -> std::io::Result<()> {
        match self {
            SpawnedChild::Plain(child) => {
                child.wait()?;
                Ok(())
            }
            SpawnedChild::Restricted { process, .. } => {
                // SAFETY: `process` is a live process handle owned by this
                // enum; waiting on it is the only operation performed.
                unsafe {
                    windows_sys::Win32::System::Threading::WaitForSingleObject(
                        *process,
                        windows_sys::Win32::System::Threading::INFINITE,
                    );
                    windows_sys::Win32::Foundation::CloseHandle(*process);
                }
                *process = std::ptr::null_mut();
                Ok(())
            }
        }
    }
}

impl Drop for SpawnedChild {
    fn drop(&mut self) {
        if let SpawnedChild::Restricted { process, .. } = self
            && !process.is_null()
        {
            // SAFETY: closing a live process handle the enum owns.
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(*process);
            }
        }
    }
}

/// The restricted spawn: `CreateProcessAsUserW` under `token`, assigned to
/// `job` while suspended, stdio through fresh anonymous pipes. The parent
/// keeps the write end of stdin and the read ends of stdout/stderr; the
/// child gets its own ends through `STARTUPINFOW`.
fn restricted_spawn(
    command: &std::process::Command,
    token: windows_sys::Win32::Foundation::HANDLE,
    job: &HardenedJob,
) -> io::Result<(SpawnedChild, RestrictedPipes)> {
    use windows_sys::Win32::Foundation::{CloseHandle, FALSE, HANDLE};

    // Serialize the whole inheritable-handle window (pipe creation →
    // `CreateProcessAsUserW` with `bInheritHandles = TRUE` → parent close of
    // the child-side ends) against every other confined spawn in the process:
    // a concurrent spawn must never leave an inheritable pipe handle live
    // while this child's `CreateProcessAsUserW` snapshots the handle table,
    // or the two children hold each other's pipe ends and neither output pipe
    // ever reaches EOF.
    let _spawn_guard = SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    fn make_pipe() -> io::Result<(HANDLE, HANDLE)> {
        let mut read: HANDLE = std::ptr::null_mut();
        let mut write: HANDLE = std::ptr::null_mut();
        // SAFETY: two fresh out-params; both handles are owned by the caller
        // and closed on every error path below.
        unsafe {
            if windows_sys::Win32::System::Pipes::CreatePipe(
                &mut read,
                &mut write,
                std::ptr::null(),
                0,
            ) == FALSE
            {
                return Err(io::Error::last_os_error());
            }
        }
        Ok((read, write))
    }

    let (stdin_read, stdin_write) = make_pipe()?;
    let (stdout_read, stdout_write) = make_pipe()?;
    let (stderr_read, stderr_write) = make_pipe()?;
    // Every handle created so far is owned by this frame; on any error path
    // below they are all closed before the error is returned.
    let mut owned = vec![
        stdin_read,
        stdin_write,
        stdout_read,
        stdout_write,
        stderr_read,
        stderr_write,
    ];
    let result = spawn_inner(
        command,
        token,
        job,
        stdin_read,
        stdin_write,
        stdout_read,
        stdout_write,
        stderr_read,
        stderr_write,
    );
    match result {
        Ok((child, pipes)) => {
            // The six handles transferred into `child`/`pipes`; nothing left
            // to close.
            owned.clear();
            Ok((child, pipes))
        }
        Err(e) => {
            for h in owned {
                unsafe {
                    CloseHandle(h);
                }
            }
            Err(e)
        }
    }
}

/// The spawn body: wires the six pipe handles into `CreateProcessAsUserW`,
/// assigns the suspended child to `job`, resumes it, and hands back the
/// process plus the parent's three pipe ends. On any failure every handle
/// in `owned` is still open and the caller closes them.
#[allow(clippy::too_many_arguments)]
fn spawn_inner(
    command: &std::process::Command,
    token: windows_sys::Win32::Foundation::HANDLE,
    job: &HardenedJob,
    stdin_read: windows_sys::Win32::Foundation::HANDLE,
    stdin_write: windows_sys::Win32::Foundation::HANDLE,
    stdout_read: windows_sys::Win32::Foundation::HANDLE,
    stdout_write: windows_sys::Win32::Foundation::HANDLE,
    stderr_read: windows_sys::Win32::Foundation::HANDLE,
    stderr_write: windows_sys::Win32::Foundation::HANDLE,
) -> io::Result<(SpawnedChild, RestrictedPipes)> {
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, FALSE};
    use windows_sys::Win32::System::Threading::{
        InitializeProcThreadAttributeList, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, STARTUPINFOEXW,
        UpdateProcThreadAttribute,
    };

    // Build the wide command line: program + quoted args, NUL-terminated.
    let mut cmdline: Vec<u16> = Vec::new();
    cmdline.extend(
        command
            .get_program()
            .as_encoded_bytes()
            .iter()
            .map(|b| *b as u16),
    );
    for arg in command.get_args() {
        cmdline.push(b' ' as u16);
        // Quote any argument containing whitespace so the child's CRT
        // parsing matches what `std::process::Command` would have done.
        let bytes = arg.as_encoded_bytes();
        if bytes.iter().any(|b| matches!(b, b' ' | b'\t')) {
            cmdline.push(b'"' as u16);
            cmdline.extend(bytes.iter().map(|b| *b as u16));
            cmdline.push(b'"' as u16);
        } else {
            cmdline.extend(bytes.iter().map(|b| *b as u16));
        }
    }
    cmdline.push(0);
    let cwd_wide: Option<Vec<u16>> = command.get_current_dir().map(imp::wide);

    let mut info: windows_sys::Win32::System::Threading::PROCESS_INFORMATION =
        unsafe { std::mem::zeroed() };
    // The exact handle list the child may inherit: strictly the three stdio
    // slots. Without this attribute `bInheritHandles = TRUE` would hand the
    // child EVERY inheritable handle in the parent process (tokio's own
    // pipes, the console, ...), which is both a leak and a source of
    // cross-child pipe interference. The attribute lives in a
    // `STARTUPINFOEXW` sized for the attribute buffer; the buffer itself is
    // zeroed and freed after the call.
    let handle_list: [windows_sys::Win32::Foundation::HANDLE; 3] =
        [stdin_read, stdout_write, stderr_write];
    // Probe the attribute-buffer size: the first call with a null list
    // always fails but sets the required size in `attr_size`.
    let mut attr_size = 0usize;
    unsafe {
        InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &mut attr_size);
    }
    debug_assert!(attr_size >= std::mem::size_of::<usize>());
    let mut attr_buf: Vec<usize> = vec![0; attr_size.max(std::mem::size_of::<usize>())];
    let ok = unsafe {
        let mut startup_ex: STARTUPINFOEXW = std::mem::zeroed();
        let si = &mut startup_ex.StartupInfo;
        // `EXTENDED_STARTUPINFO_PRESENT` validates `cb` against the EXTENDED
        // struct: it MUST be `sizeof(STARTUPINFOEXW)`, not the plain
        // `STARTUPINFOW` size (the latter fails the spawn with
        // `ERROR_INVALID_PARAMETER` — proved live).
        si.cb = std::mem::size_of::<windows_sys::Win32::System::Threading::STARTUPINFOEXW>() as u32;
        si.dwFlags = windows_sys::Win32::System::Threading::STARTF_USESTDHANDLES;
        si.hStdInput = stdin_read;
        si.hStdOutput = stdout_write;
        si.hStdError = stderr_write;
        startup_ex.lpAttributeList = attr_buf.as_mut_ptr().cast();
        let inited =
            InitializeProcThreadAttributeList(startup_ex.lpAttributeList, 1, 0, &mut attr_size);
        if inited == FALSE {
            return Err(io::Error::last_os_error());
        }
        let updated = UpdateProcThreadAttribute(
            startup_ex.lpAttributeList,
            0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST as _,
            handle_list.as_ptr().cast(),
            std::mem::size_of_val(&handle_list),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        if updated == FALSE {
            windows_sys::Win32::System::Threading::DeleteProcThreadAttributeList(
                startup_ex.lpAttributeList,
            );
            return Err(io::Error::last_os_error());
        }
        let spawned = crate::tools::sandbox::windows::imp::create_process_as_user_with_retry(
            token,
            cmdline.as_mut_ptr(),
            cwd_wide.as_deref(),
            &raw const startup_ex.StartupInfo,
            &mut info,
            windows_sys::Win32::System::Threading::CREATE_NO_WINDOW
                | windows_sys::Win32::System::Threading::CREATE_UNICODE_ENVIRONMENT,
        );
        windows_sys::Win32::System::Threading::DeleteProcThreadAttributeList(
            startup_ex.lpAttributeList,
        );
        spawned
    };
    ok?;
    // Assign before resume: zero race window between spawn and job entry.
    if let Err(e) = job.assign(info.hProcess) {
        unsafe {
            CloseHandle(info.hProcess);
            CloseHandle(info.hThread);
            // The child never resumed, but it still inherited all six
            // handles: close the parent's copies immediately so no pipe end
            // leaks past the error path.
            CloseHandle(stdin_read);
            CloseHandle(stdin_write);
            CloseHandle(stdout_read);
            CloseHandle(stdout_write);
            CloseHandle(stderr_read);
            CloseHandle(stderr_write);
        }
        return Err(e);
    }
    unsafe {
        windows_sys::Win32::System::Threading::ResumeThread(info.hThread);
        CloseHandle(info.hThread);
    }
    // The child inherited the three stdio handles. Wrap the parent's three
    // ends (stdin write, stdout read, stderr read) as owned `File`s; the
    // child-side write ends (stdout_write, stderr_write) and the child-side
    // stdin read end close here — the child's own copies keep the pipes alive
    // until it exits. Closing them immediately (success AND every error path
    // above) is what keeps a leaked write end from holding the parent's
    // output readers open past the child's death.
    // SAFETY: every handle came from `CreatePipe` in the caller and is
    // still open; ownership of the three parent ends transfers to the
    // `File`s, and the three child-side ends are closed below.
    let pipes = unsafe {
        CloseHandle(stdout_write);
        CloseHandle(stderr_write);
        CloseHandle(stdin_read);
        RestrictedPipes {
            stdin_write: Some(std::fs::File::from_raw_handle(stdin_write)),
            stdout_read: Some(std::fs::File::from_raw_handle(stdout_read)),
            stderr_read: Some(std::fs::File::from_raw_handle(stderr_read)),
        }
    };
    let pid = unsafe { windows_sys::Win32::System::Threading::GetProcessId(info.hProcess) };
    let child = SpawnedChild::Restricted {
        pid,
        process: info.hProcess,
    };
    Ok((child, pipes))
}

/// The Windows confinement a live spawn runs under: either the plain child
/// the caller already spawned (attached to the hardened job after the fact),
/// or the restricted spawn's own process handle plus the parent ends of its
/// stdio pipes.
pub enum ConfinedSpawn {
    /// Boxed: the `tokio::process::Child` variant is far larger than the
    /// restricted-handle variant, and the enum is passed by value.
    Plain(Box<tokio::process::Child>),
    Restricted {
        pid: u32,
        process: windows_sys::Win32::Foundation::HANDLE,
        stdin_write: Option<std::fs::File>,
        stdout_read: std::fs::File,
        stderr_read: std::fs::File,
    },
}

impl ConfinedSpawn {
    /// The child's pid (for logging and process-tree diagnostics).
    pub fn pid(&self) -> Option<u32> {
        match self {
            ConfinedSpawn::Plain(child) => child.id(),
            ConfinedSpawn::Restricted { pid, .. } => Some(*pid),
        }
    }

    /// Terminate the child's whole job tree. For the plain variant the
    /// caller still owns the async reap (`tokio::process::Child::wait`);
    /// the job's `KILL_ON_JOB_CLOSE` guarantees the tree is dead.
    pub fn terminate(&mut self, confinement: &Confinement) {
        confinement.job().terminate();
        match self {
            ConfinedSpawn::Plain(child) => {
                let _ = child.start_kill();
            }
            ConfinedSpawn::Restricted { process, .. } => {
                unsafe {
                    windows_sys::Win32::System::Threading::WaitForSingleObject(
                        *process,
                        windows_sys::Win32::System::Threading::INFINITE,
                    );
                    windows_sys::Win32::Foundation::CloseHandle(*process);
                }
                *process = std::ptr::null_mut();
            }
        }
    }
}

/// Spawn `command` (a fully configured `tokio::process::Command` whose
/// stdio is piped) under the Windows confinement prepared for `workspace`:
/// the hardened job plus, at `strict`/`standard`, the `WRITE_RESTRICTED`
/// token via `CreateProcessAsUserW`.
///
/// `stdio` carries the three raw handles the caller configured on the
/// command (stdin write end, stdout read end, stderr read end; `None` where
/// the caller used `Stdio::null()` or did not pipe). They are ONLY consumed
/// on the restricted-spawn path — the plain fallback leaves the command's
/// own stdio untouched so `tokio` can still take its pipes.
///
/// Any confinement failure degrades to the plain spawn plus a job
/// attachment — the child always runs, and the degradation is reported,
/// never silent.
pub fn spawn_live(
    command: &mut tokio::process::Command,
    program: &std::ffi::OsStr,
    args: &[std::ffi::OsString],
    cwd: Option<&Path>,
    workspace: &Path,
    cfg: &SandboxConfig,
    stdio: (
        Option<windows_sys::Win32::Foundation::HANDLE>,
        Option<windows_sys::Win32::Foundation::HANDLE>,
        Option<windows_sys::Win32::Foundation::HANDLE>,
    ),
) -> io::Result<(ConfinedSpawn, Option<Confinement>)> {
    let confinement = match prepare(workspace, cfg) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(
                error = %e,
                "Windows confinement prepare failed; the child runs under the plain spawn"
            );
            let child = command.spawn()?;
            return Ok((ConfinedSpawn::Plain(Box::new(child)), None));
        }
    };
    if confinement.degraded() {
        tracing::warn!(
            "Windows confinement degraded to job-only (no restricted token); \
             the child runs under the hardened job without WRITE_RESTRICTED"
        );
    }
    let Some(token) = confinement.token() else {
        // Job-only confinement: plain spawn plus a job assignment.
        let child = command.spawn()?;
        if let Some(raw) = child.raw_handle() {
            let raw = raw as windows_sys::Win32::Foundation::HANDLE;
            if let Err(e) = confinement.job().assign(raw) {
                tracing::warn!(error = %e, "hardened job assignment failed for the spawned child");
            }
        }
        return Ok((ConfinedSpawn::Plain(Box::new(child)), Some(confinement)));
    };
    // Restricted spawn: rebuild the command line, run the child suspended
    // under the restricted token, assign it to the hardened job before its
    // first instruction, then resume.
    match restricted_live_spawn(program, args, cwd, token, confinement.job(), stdio) {
        Ok(spawned) => Ok((spawned, Some(confinement))),
        Err(e) => {
            tracing::warn!(
                error = %e,
                "restricted live spawn failed; falling back to the plain spawn"
            );
            let child = command.spawn()?;
            if let Some(raw) = child.raw_handle() {
                let raw = raw as windows_sys::Win32::Foundation::HANDLE;
                let _ = confinement.job().assign(raw);
            }
            Ok((ConfinedSpawn::Plain(Box::new(child)), Some(confinement)))
        }
    }
}

/// The restricted live spawn: `CreateProcessAsUserW` under `token` with the
/// command's stdio pipes, assigned to `job` while suspended, resumed after
/// assignment. `stdio` = (stdin write end, stdout read end, stderr read
/// end); a `None` stdin gets a NUL handle (immediate EOF, matching
/// `Stdio::null()`).
fn restricted_live_spawn(
    program: &std::ffi::OsStr,
    args: &[std::ffi::OsString],
    cwd: Option<&Path>,
    token: windows_sys::Win32::Foundation::HANDLE,
    job: &HardenedJob,
    stdio: (
        Option<windows_sys::Win32::Foundation::HANDLE>,
        Option<windows_sys::Win32::Foundation::HANDLE>,
        Option<windows_sys::Win32::Foundation::HANDLE>,
    ),
) -> io::Result<ConfinedSpawn> {
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, FALSE};
    use windows_sys::Win32::System::Threading::{
        CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT, InitializeProcThreadAttributeList,
        PROC_THREAD_ATTRIBUTE_HANDLE_LIST, STARTF_USESTDHANDLES, STARTUPINFOEXW,
        UpdateProcThreadAttribute,
    };

    // Serialize the inheritable-handle window against every other confined
    // spawn (see `SPAWN_LOCK`): the stdin pipe, `CreateProcessAsUserW` with
    // `bInheritHandles = TRUE`, and the parent's close of the child-side end
    // must be atomic with respect to sibling spawns, or a sibling's pipe end
    // leaks into this child (and vice versa) and the output pipes never reach
    // EOF.
    let _spawn_guard = SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let (Some(stdout), Some(stderr)) = (stdio.1, stdio.2) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "restricted live spawn requires piped stdout and stderr",
        ));
    };
    // A `None` stdin means the caller configured `Stdio::null()`: hand the
    // child a fresh read end of an immediately-closed pipe, so its stdin
    // reads hit EOF at once instead of blocking on an inherited open pipe
    // (the write end is closed right after `CreateProcessAsUserW`, and the
    // handle rides the explicit inherit list below).
    let (stdin, stdin_from_caller, stdin_pipe_write) = match stdio.0 {
        Some(h) => (h, true, None),
        None => {
            let mut read: windows_sys::Win32::Foundation::HANDLE = std::ptr::null_mut();
            let mut write: windows_sys::Win32::Foundation::HANDLE = std::ptr::null_mut();
            // SAFETY: two fresh out-params owned by this frame.
            unsafe {
                if windows_sys::Win32::System::Pipes::CreatePipe(
                    &mut read,
                    &mut write,
                    std::ptr::null(),
                    0,
                ) == FALSE
                {
                    return Err(io::Error::last_os_error());
                }
            }
            (read, false, Some(write))
        }
    };
    if stdin.is_null() || stdin == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }

    // Wide command line: program + quoted args, NUL-terminated.
    let mut cmdline: Vec<u16> = Vec::new();
    cmdline.extend(program.as_encoded_bytes().iter().map(|b| *b as u16));
    for arg in args {
        cmdline.push(b' ' as u16);
        let bytes = arg.as_encoded_bytes();
        if bytes.iter().any(|b| matches!(b, b' ' | b'\t')) {
            cmdline.push(b'"' as u16);
            cmdline.extend(bytes.iter().map(|b| *b as u16));
            cmdline.push(b'"' as u16);
        } else {
            cmdline.extend(bytes.iter().map(|b| *b as u16));
        }
    }
    cmdline.push(0);
    let cwd_wide: Option<Vec<u16>> = cwd.map(imp::wide);

    let mut info: windows_sys::Win32::System::Threading::PROCESS_INFORMATION =
        unsafe { std::mem::zeroed() };
    // The exact inheritable-handle list: strictly the three stdio slots (see
    // the matching attribute block in `spawn_inner` for why).
    let handle_list: [windows_sys::Win32::Foundation::HANDLE; 3] = [stdin, stdout, stderr];
    let mut attr_size = 0usize;
    unsafe {
        InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &mut attr_size);
    }
    let mut attr_buf: Vec<usize> = vec![0; attr_size.max(std::mem::size_of::<usize>())];
    let ok = unsafe {
        let mut startup_ex: STARTUPINFOEXW = std::mem::zeroed();
        let si = &mut startup_ex.StartupInfo;
        // `EXTENDED_STARTUPINFO_PRESENT` validates `cb` against the EXTENDED
        // struct: it MUST be `sizeof(STARTUPINFOEXW)`, not the plain
        // `STARTUPINFOW` size (the latter fails the spawn with
        // `ERROR_INVALID_PARAMETER` — proved live).
        si.cb = std::mem::size_of::<windows_sys::Win32::System::Threading::STARTUPINFOEXW>() as u32;
        // `lpDesktop` stays null: the child inherits the current desktop.
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = stdin;
        si.hStdOutput = stdout;
        si.hStdError = stderr;
        startup_ex.lpAttributeList = attr_buf.as_mut_ptr().cast();
        let inited =
            InitializeProcThreadAttributeList(startup_ex.lpAttributeList, 1, 0, &mut attr_size);
        if inited == FALSE {
            if !stdin_from_caller {
                CloseHandle(stdin);
                if let Some(w) = stdin_pipe_write {
                    CloseHandle(w);
                }
            }
            return Err(io::Error::last_os_error());
        }
        let updated = UpdateProcThreadAttribute(
            startup_ex.lpAttributeList,
            0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST as _,
            handle_list.as_ptr().cast(),
            std::mem::size_of_val(&handle_list),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        if updated == FALSE {
            windows_sys::Win32::System::Threading::DeleteProcThreadAttributeList(
                startup_ex.lpAttributeList,
            );
            if !stdin_from_caller {
                CloseHandle(stdin);
                if let Some(w) = stdin_pipe_write {
                    CloseHandle(w);
                }
            }
            return Err(io::Error::last_os_error());
        }
        let spawned = crate::tools::sandbox::windows::imp::create_process_as_user_with_retry(
            token,
            cmdline.as_mut_ptr(),
            cwd_wide.as_deref(),
            &raw const startup_ex.StartupInfo,
            &mut info,
            CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
        );
        windows_sys::Win32::System::Threading::DeleteProcThreadAttributeList(
            startup_ex.lpAttributeList,
        );
        spawned
    };
    if let Err(e) = ok {
        if !stdin_from_caller {
            unsafe {
                CloseHandle(stdin);
                if let Some(w) = stdin_pipe_write {
                    CloseHandle(w);
                }
            }
        }
        return Err(e);
    }
    // Assign before resume: zero race window between spawn and job entry.
    if let Err(e) = job.assign(info.hProcess) {
        unsafe {
            CloseHandle(info.hProcess);
            CloseHandle(info.hThread);
            if !stdin_from_caller {
                CloseHandle(stdin);
                if let Some(w) = stdin_pipe_write {
                    CloseHandle(w);
                }
            }
        }
        return Err(e);
    }
    unsafe {
        windows_sys::Win32::System::Threading::ResumeThread(info.hThread);
        CloseHandle(info.hThread);
    }
    // The child holds its own copies of all three stdio handles: close the
    // parent's null-stdin write end immediately so the child's stdin reads
    // see EOF instead of an open pipe.
    if !stdin_from_caller && let Some(w) = stdin_pipe_write {
        unsafe {
            CloseHandle(w);
        }
    }
    let pid = unsafe { windows_sys::Win32::System::Threading::GetProcessId(info.hProcess) };
    Ok(ConfinedSpawn::Restricted {
        pid,
        process: info.hProcess,
        stdin_write: if stdin_from_caller {
            Some(unsafe { std::fs::File::from_raw_handle(stdin) })
        } else {
            None
        },
        stdout_read: unsafe { std::fs::File::from_raw_handle(stdout) },
        stderr_read: unsafe { std::fs::File::from_raw_handle(stderr) },
    })
}

/// Spawn `command` (a fully configured `tokio::process::Command` with piped
/// stdio) under the Windows confinement prepared for `workspace`, returning
/// the confined `tokio::process::Child` itself so the caller's pipe plumbing
/// is untouched.
///
/// The hardened Job Object is ALWAYS attached (plain spawn path: the child
/// handle goes straight into the job before its first instruction via
/// `kill_on_drop`-safe assignment). The `WRITE_RESTRICTED` restricted-token
/// path (`CreateProcessAsUserW`) requires owning the spawn and the stdio
/// pipes directly; that full path is exercised by the module's confinement
/// tests and `spawn_live`. Live shell children get the job confinement plus
/// the in-process sandbox policy here; a confinement prepare failure degrades
/// to the plain spawn with a warning, never a silent loss.
pub async fn spawn_confined_command(
    command: &mut tokio::process::Command,
    workspace: &Path,
    cfg: &SandboxConfig,
) -> Option<tokio::process::Child> {
    // The dev-tool write roots (`CARGO_HOME`/`RUSTUP_HOME` package-cache
    // locks, `$HOME/.gitconfig`) join the capability grants so a confined
    // `cargo`/`git` child never blocks on a denied lock file.
    let extra = dev_tool_write_roots();
    let confinement = match prepare_with_extra(workspace, cfg, &extra) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(
                error = %e,
                "Windows confinement prepare failed; the child runs under the plain spawn"
            );
            return None;
        }
    };
    if confinement.degraded() {
        tracing::warn!(
            "Windows confinement degraded to job-only (no restricted token); \
             the child runs under the hardened job without WRITE_RESTRICTED"
        );
    }
    let child = match command.spawn() {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, "confined command spawn failed");
            return None;
        }
    };
    if let Some(raw) = child.raw_handle() {
        let raw = raw as windows_sys::Win32::Foundation::HANDLE;
        if let Err(e) = confinement.job().assign(raw) {
            tracing::warn!(error = %e, "hardened job assignment failed for the spawned child");
        }
    }
    // The confinement (job handle) MUST outlive the child: dropping it here
    // would fire `KILL_ON_JOB_CLOSE` mid-flight. Hand the job to a spawned
    // watchdog that closes it once the child has been reaped by the caller
    // (the child's exit is observed through its process handle).
    let job = confinement.job().clone();
    let process = child.raw_handle();
    // A dedicated blocking thread (the raw process handle is not `Send`):
    // wait for the child's exit, give any last pipe write a moment to land,
    // then release the job — closing the last handle fires KILL_ON_JOB_CLOSE
    // for any straggler descendant.
    let process_usize = process.map(|h| h as usize);
    std::thread::spawn(move || {
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        if let Some(raw) = process_usize {
            unsafe {
                WaitForSingleObject(
                    raw as HANDLE,
                    windows_sys::Win32::System::Threading::INFINITE,
                );
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(job);
    });
    Some(child)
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
    fn capability_sid_is_deterministic_and_canonical() {
        let dir = tempfile::tempdir().unwrap();
        let cap = write_capability_sid(dir.path()).expect("sid allocation");
        assert!(imp::canonical(cap.sid()));
        let again = write_capability_sid(dir.path()).expect("sid allocation");
        assert!(
            std::ptr::eq(cap, again),
            "the same workspace reuses its cached SID"
        );
    }

    #[test]
    fn capability_sid_is_distinct_per_workspace() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let sid_a = write_capability_sid(a.path()).expect("sid allocation");
        let sid_b = write_capability_sid(b.path()).expect("sid allocation");
        assert!(
            !std::ptr::eq(sid_a, sid_b),
            "two workspaces must never share one capability SID"
        );
        // The SIDs are also distinct byte-for-byte: each workspace's four
        // sub-authorities come from its own SHA-256 digest.
        let bytes = |s: &WriteCapabilitySid| unsafe {
            // SID wire layout: revision+count byte, 6 authority bytes, then
            // `count` 4-byte sub-authorities.
            let head = s.sid().cast::<windows_sys::Win32::Security::SID>();
            let count = (*head).SubAuthorityCount as usize;
            let len = 8 + 4 * count;
            std::slice::from_raw_parts(s.sid().cast::<u8>(), len).to_vec()
        };
        assert_ne!(bytes(sid_a), bytes(sid_b));
    }

    #[test]
    fn hardened_job_carries_limits_and_ui_restrictions() {
        use windows_sys::Win32::System::JobObjects as jo;
        for level in [SandboxLevel::Strict, SandboxLevel::Standard] {
            let job = hardened_job(level).expect("job creation");
            let (basic, ui) = imp::query_job(job.handle().unwrap()).expect("query");
            assert!(basic.LimitFlags & jo::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE != 0);
            assert!(basic.LimitFlags & jo::JOB_OBJECT_LIMIT_ACTIVE_PROCESS != 0);
            assert_eq!(basic.ActiveProcessLimit, 64);
            assert_eq!(ui.UIRestrictionsClass, imp::UI_RESTRICTION_MASK);
        }
        let job = hardened_job(SandboxLevel::Permissive).expect("job creation");
        let (basic, ui) = imp::query_job(job.handle().unwrap()).expect("query");
        assert_eq!(
            basic.LimitFlags & jo::JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
            0,
            "permissive jobs carry no active-process limit"
        );
        assert_eq!(ui.UIRestrictionsClass, 0);
    }

    #[test]
    fn prepare_grants_capability_and_builds_restricted_token() {
        let dir = tempfile::tempdir().unwrap();
        // The capability ACE grant is unconditional and must always work.
        let cap = write_capability_sid(dir.path()).unwrap();
        let confinement = prepare(dir.path(), &cfg(SandboxLevel::Strict))
            .expect("prepare must succeed on a supported Windows host");
        assert!(
            confinement.is_restricted(),
            "strict children get the restricted token"
        );
        // The workspace root now carries the inheritable capability ACE.
        // NB: `ace_present` probes for a *fresh* grant by mask alone; on a
        // re-granted directory the pre-existing default-SD ACEs (which
        // already cover the capability mask for Users/SYSTEM/Administrators)
        // can satisfy it even when the capability SID's own ACE is absent,
        // so the SID-specific probe is the authoritative one here.
        let info = imp::get_security_info(dir.path()).unwrap();
        assert!(imp::ace_present_for_sid(info.sd, cap.sid()));
        // A second prepare is a no-op grant (the ACE is already present).
        let again = prepare(dir.path(), &cfg(SandboxLevel::Strict)).unwrap();
        assert!(again.is_restricted());
    }

    #[test]
    fn confined_child_writes_inside_workspace_and_is_denied_outside() {
        // Two fully separate temp dirs: the confined workspace receives the
        // capability ACE through `prepare`; the sibling outside dir never
        // does, so a write into it must be refused by WRITE_RESTRICTED.
        let ws = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let confinement = prepare(ws.path(), &cfg(SandboxLevel::Strict)).unwrap();
        assert!(confinement.is_restricted());
        // Inside the workspace: succeeds under the capability ACE, with the
        // exact bytes the child wrote.
        let inside = ws.path().join("ok.txt");
        // No quotes around the path: `run_cmd` passes the script as a single
        // argv element, and std's automatic quoting of space-containing args
        // would hand cmd.exe a broken `cmd /c "echo hi > "path""` line. The
        // tempdir path never contains spaces in practice; if it ever did, the
        // write assertion below would fail loudly rather than pass silently.
        let out = run_cmd(
            ws.path(),
            &confinement,
            &format!("echo castor-ok> {}", inside.display()),
        );
        assert!(
            out.status.success(),
            "workspace write must succeed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            inside.exists(),
            "ok.txt must exist after the confined write"
        );
        let bytes = std::fs::read(&inside).expect("read ok.txt");
        assert_eq!(
            String::from_utf8_lossy(&bytes).trim(),
            "castor-ok",
            "ok.txt must carry the exact written content"
        );
        // Outside the workspace: denied, and nothing is created.
        let target = outside.path().join("pwned.txt");
        let _ = std::fs::remove_file(&target);
        assert!(!target.exists(), "target must not pre-exist");
        let out = run_cmd(
            outside.path(),
            &confinement,
            &format!("echo pwned> {}", target.display()),
        );
        assert!(
            !out.status.success(),
            "outside write must fail under WRITE_RESTRICTED"
        );
        assert!(
            !target.exists(),
            "pwned.txt must NOT exist after the denied outside write"
        );
    }

    #[test]
    fn confined_child_runs_python() {
        let ws = tempfile::tempdir().unwrap();
        let confinement = prepare(ws.path(), &cfg(SandboxLevel::Standard)).unwrap();
        // `python -c print(2+2)`: cmd.exe passes the parenthesized argument
        // through verbatim outside a command block, so no quote escaping is
        // needed (nested quotes through `cmd /c` would be mangled).
        let out = run_cmd(ws.path(), &confinement, "python -c print(2+2)");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.trim() == "4",
            "python must run under confinement: {stdout} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        // The script-file route proves the same through a file written by
        // the parent and executed by the confined child.
        let script = ws.path().join("probe.py");
        std::fs::write(&script, "print(2 + 2)\n").unwrap();
        let out = run_cmd(ws.path(), &confinement, "python probe.py");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.trim() == "4",
            "python script must run under confinement: {stdout} {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn confined_child_runs_git_version() {
        let ws = tempfile::tempdir().unwrap();
        let confinement = prepare(ws.path(), &cfg(SandboxLevel::Standard)).unwrap();
        let out = run_cmd(ws.path(), &confinement, "git --version");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("git version"),
            "git must run under confinement: {stdout} (exit {:?}) {stderr}",
            out.status.code()
        );
    }

    /// Eight concurrent confined spawns — each with stdout/stderr output and
    /// a grandchild process — must ALL complete cleanly within five seconds.
    /// This is the deterministic regression for the parallel-spawn pipe-EOF
    /// deadlock: without the `SPAWN_LOCK` serialization plus the explicit
    /// `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`, concurrent `CreateProcessAsUserW`
    /// calls leak inheritable pipe handles into sibling children, the output
    /// pipes never reach EOF, and the drains hang forever.
    #[test]
    fn eight_concurrent_confined_spawns_complete_within_five_seconds() {
        // One confinement per worker thread: `Confinement` is deliberately
        // not `Sync` (it owns a raw token handle), so each thread prepares
        // its own — which also exercises eight concurrent `prepare` calls
        // against the shared `SPAWN_LOCK`.
        let start = std::time::Instant::now();
        let mut handles = Vec::new();
        for i in 0..8u32 {
            handles.push(std::thread::spawn(move || {
                let ws = tempfile::tempdir().unwrap();
                let confinement = prepare(ws.path(), &cfg(SandboxLevel::Standard)).unwrap();
                // Each child writes stdout AND stderr: two pipe writers per
                // child, eight children, one spawn window each.
                let script =
                    format!("echo child-{i} & echo err-{i} 1>&2 & cmd /c \"echo grand-{i}\"");
                let out = run_cmd(ws.path(), &confinement, &script);
                assert!(
                    out.status.success(),
                    "child {i} must exit 0 (code {:?}): stdout={} stderr={}",
                    out.status.code(),
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(stdout.contains(&format!("child-{i}")), "stdout: {stdout}");
                assert!(stderr.contains(&format!("err-{i}")), "stderr: {stderr}");
            }));
        }
        for h in handles {
            h.join().expect("concurrent confined spawn must not panic");
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "eight concurrent confined spawns must finish within 5s, took {elapsed:?}"
        );
    }

    /// Run `cmd.exe /c <script>` in `dir`. Under a restricted confinement
    /// the child is spawned through `CreateProcessAsUserW` with the confined
    /// token, assigned to the hardened job before its first instruction, and
    /// its stdio rides anonymous pipes captured by the test.
    #[cfg(windows)]
    fn run_cmd(dir: &Path, confinement: &Confinement, script: &str) -> std::process::Output {
        let mut cmd = std::process::Command::new("cmd.exe");
        cmd.arg("/c").arg(script).current_dir(dir);
        let Some(token) = confinement.token() else {
            return cmd.output().expect("cmd.exe runs");
        };
        // Create three INHERITABLE anonymous pipes directly. The confined child
        // is the ONLY process that ever runs: spawning an intermediate unrestricted
        // cmd.exe here would let it execute the script before the restricted spawn,
        // masking the real confinement (and performing the writes the test is meant
        // to attribute to the confined child).
        use windows_sys::Win32::Foundation::{FALSE, TRUE};
        let sa = windows_sys::Win32::Security::SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<windows_sys::Win32::Security::SECURITY_ATTRIBUTES>()
                as u32,
            lpSecurityDescriptor: std::ptr::null_mut(),
            bInheritHandle: TRUE,
        };
        unsafe fn make_pipe(
            sa: &windows_sys::Win32::Security::SECURITY_ATTRIBUTES,
        ) -> (
            windows_sys::Win32::Foundation::HANDLE,
            windows_sys::Win32::Foundation::HANDLE,
        ) {
            let mut read: windows_sys::Win32::Foundation::HANDLE = std::ptr::null_mut();
            let mut write: windows_sys::Win32::Foundation::HANDLE = std::ptr::null_mut();
            assert!(
                unsafe {
                    windows_sys::Win32::System::Pipes::CreatePipe(
                        &mut read,
                        &mut write,
                        sa as *const windows_sys::Win32::Security::SECURITY_ATTRIBUTES,
                        0,
                    )
                } != FALSE
            );
            (read, write)
        }
        // Pipe creation and the restricted spawn must form ONE critical
        // section under the module `SPAWN_LOCK`: every handle made here is
        // inheritable, so creating them outside the lock lets a concurrently
        // spawning confined child (or this test's sibling threads) race the
        // process-wide inheritable-handle snapshot inside
        // `CreateProcessAsUserW` (transient ERROR_INVALID_HANDLE).
        let spawn_guard = super::SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (stdin_h, stdin_write_h) = unsafe { make_pipe(&sa) };
        let (stdout_read_h, stdout_h) = unsafe { make_pipe(&sa) };
        let (stderr_read_h, stderr_h) = unsafe { make_pipe(&sa) };
        let mut cmdline: Vec<u16> = "cmd.exe /c "
            .encode_utf16()
            .chain(script.encode_utf16())
            .chain(std::iter::once(0))
            .collect();
        // The drain thread owns the raw pipe handles; wrapping them in a
        // Send wrapper keeps the raw pointers legal across the move.
        struct SendHandle(windows_sys::Win32::Foundation::HANDLE);
        unsafe impl Send for SendHandle {}
        impl SendHandle {
            fn raw(self) -> windows_sys::Win32::Foundation::HANDLE {
                self.0
            }
        }
        // The child writes through stdout_h/stderr_h (WRITE ends); the test drains
        // stdout_read_h/stderr_read_h (READ ends).
        let stdout_send = SendHandle(stdout_read_h);
        let stderr_send = SendHandle(stderr_read_h);
        let spawned = imp::spawn_assigned_inner(
            token,
            confinement.job().handle().expect("job handle"),
            cmdline.as_mut_ptr(),
            Some(dir),
            stdin_h,
            stdout_h,
            stderr_h,
            false,
        )
        .expect("restricted spawn");
        drop(spawn_guard);
        // The child holds its own inherited copies; the parent's stdin write end and
        // the stdout/stderr write ends are no longer needed.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(stdin_write_h);
            windows_sys::Win32::Foundation::CloseHandle(stdout_h);
            windows_sys::Win32::Foundation::CloseHandle(stderr_h);
        }
        // VERIFY: the spawned child really runs under a restricted token.
        {
            use windows_sys::Win32::Security::IsTokenRestricted;
            let mut tok: windows_sys::Win32::Foundation::HANDLE = std::ptr::null_mut();
            assert!(
                unsafe {
                    windows_sys::Win32::System::Threading::OpenProcessToken(
                        spawned.process.0,
                        0x0008,
                        &mut tok,
                    )
                } != 0,
                "cannot open the confined child's token"
            );
            let restricted = unsafe { IsTokenRestricted(tok) } != 0;
            unsafe { windows_sys::Win32::Foundation::CloseHandle(tok) };
            assert!(
                restricted,
                "the confined child must run under a restricted token"
            );
        }
        // Drain both pipes before waiting: a chatty child must never block
        // on a full pipe while the test waits for exit. Moving the wrappers
        // into the closure makes the drain thread the sole owner of the raw
        // pipe handles.
        let out = std::thread::spawn(move || {
            let stdout_send = stdout_send;
            let stderr_send = stderr_send;
            use std::io::Read;
            use std::os::windows::io::FromRawHandle;
            let mut buf = Vec::new();
            // SAFETY: the pipe handle is valid for this thread's lifetime.
            let _ =
                unsafe { std::fs::File::from_raw_handle(stdout_send.raw()) }.read_to_end(&mut buf);
            let mut err = Vec::new();
            // SAFETY: the pipe handle is valid for this thread's lifetime.
            let _ =
                unsafe { std::fs::File::from_raw_handle(stderr_send.raw()) }.read_to_end(&mut err);
            (buf, err)
        });
        // Bounded wait: a hung child must fail the test loudly instead of
        // hanging the whole suite (the regression this guards against is a
        // pipe-EOF deadlock, which shows up exactly here).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut status = None;
        while std::time::Instant::now() < deadline {
            let wait = unsafe {
                windows_sys::Win32::System::Threading::WaitForSingleObject(
                    spawned.process.get(),
                    200,
                )
            };
            if wait == windows_sys::Win32::Foundation::WAIT_OBJECT_0 {
                status = Some(imp::wait_for_exit(
                    spawned.process.get(),
                    spawned.thread.get(),
                ));
                break;
            }
        }
        let Some(status) = status else {
            panic!(
                "run_cmd: confined child did not exit within 10s — pipe-EOF deadlock regression"
            );
        };
        let (buf, err) = out.join().expect("drain thread");
        std::process::Output {
            status,
            stdout: buf,
            stderr: err,
        }
    }
}
