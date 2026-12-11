/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Privileged child-process file permission checks.
//!
//! # Binary TOCTOU
//!
//! Use [`open_checked_executable`] to obtain an `O_PATH` descriptor, validate it
//! with `fstat`, and pass the same fd to [`crate::ChildProcessConfig::new_from_fd`]
//! for `fexecve`. This closes the time-of-check/time-of-use gap between a path
//! stat and execution.

use std::fmt;
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};

/// Errors returned while validating a privileged child binary.
#[derive(Debug)]
pub enum PermissionError {
    /// The path does not exist.
    FileNotFound(PathBuf),
    /// The path is not a regular file.
    NotRegularFile(PathBuf),
    /// The file is not owned by root user and group.
    NotOwnedByRootUserAndGroup(PathBuf),
    /// Group or other write permission is set.
    WritableByNonRoot(PathBuf),
    /// Owner execute permission is not set.
    NotExecutable(PathBuf),
    /// An underlying I/O error occurred.
    IoError(std::io::Error),
}

impl fmt::Display for PermissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileNotFound(path) => write!(f, "file not found: {}", path.display()),
            Self::NotRegularFile(path) => write!(f, "not a regular file: {}", path.display()),
            Self::NotOwnedByRootUserAndGroup(path) => write!(f, "not owned by root: {}", path.display()),
            Self::WritableByNonRoot(path) => {
                write!(f, "writable by group or other: {}", path.display())
            }
            Self::NotExecutable(path) => write!(f, "not executable: {}", path.display()),
            Self::IoError(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl From<std::io::Error> for PermissionError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err)
    }
}

/// An executable opened with `O_PATH | O_NOFOLLOW` and validated for privileged spawn.
#[derive(Debug)]
pub struct CheckedExecutable {
    /// Canonical filesystem path of the opened binary.
    pub canonical: PathBuf,
    /// Open file descriptor suitable for `fexecve`.
    pub fd: OwnedFd,
}

/// Opens `path` once with `O_PATH`, validates ownership/mode via `fstat`, and returns
/// the descriptor for `fexecve`.
///
/// # Errors
///
/// Returns [`PermissionError`] when canonicalization, open, or validation fails.
pub fn open_checked_executable(path: &Path, skip_permission_check: bool) -> Result<CheckedExecutable, PermissionError> {
    let canonical = canonicalize_path(path)?;
    let fd = open_o_path(&canonical)?;
    check_executable_metadata(
        canonical.clone(),
        PermissionMetadata::from_fd(fd.as_fd())?,
        skip_permission_check,
    )?;
    Ok(CheckedExecutable { canonical, fd })
}

/// Validates an already-open binary file descriptor for privileged execution.
///
/// This performs permission checks with `fstat`, so the checked file is the
/// same opened file that can later be passed to the child process runner for
/// execution.
///
/// # Errors
///
/// Returns a [`PermissionError`] variant describing the first failed check.
pub fn check_binary_fd(
    binary_fd: BorrowedFd<'_>,
    path_for_error: &Path,
    skip_permission_check: bool,
) -> Result<(), PermissionError> {
    check_executable_metadata(
        path_for_error.into(),
        PermissionMetadata::from_fd(binary_fd)?,
        skip_permission_check,
    )
}

/// Canonicalizes `path`, mapping a missing file to [`PermissionError::FileNotFound`].
fn canonicalize_path(path: &Path) -> Result<PathBuf, PermissionError> {
    std::fs::canonicalize(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            PermissionError::FileNotFound(path.into())
        } else {
            PermissionError::IoError(err)
        }
    })
}

/// Opens `path` with `O_PATH | O_NOFOLLOW`, returning an fd usable for metadata
/// checks without following a final symlink.
fn open_o_path(path: &Path) -> Result<OwnedFd, PermissionError> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let path_bytes = path.as_os_str().as_bytes();
    let c_path = CString::new(path_bytes).map_err(|_| {
        PermissionError::IoError(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path contains interior NUL byte",
        ))
    })?;

    // SAFETY: `open(2)` only reads `c_path` and returns a new fd or -1.
    let raw_fd = unsafe { libc::open(c_path.as_ptr(), libc::O_PATH | libc::O_NOFOLLOW) };
    if raw_fd == -1 {
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::NotFound {
            return Err(PermissionError::FileNotFound(path.into()));
        }
        return Err(PermissionError::IoError(err));
    }

    // SAFETY: `open` returned a new owned descriptor on success.
    Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) })
}

#[derive(Clone, Copy)]
/// File attributes relevant to permission checks, captured from `fstat`.
struct PermissionMetadata {
    /// Whether the file is a regular file.
    is_regular_file: bool,
    /// Owning user ID.
    uid: libc::uid_t,
    /// Owning group ID.
    gid: libc::gid_t,
    /// Full `st_mode` value (file type and permission bits).
    mode: libc::mode_t,
}

impl PermissionMetadata {
    /// Reads the metadata of `fd` with `fstat`.
    fn from_fd(fd: BorrowedFd<'_>) -> Result<Self, PermissionError> {
        let mut stat = MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `stat` points to valid writable memory and `fd` is a live borrowed descriptor.
        let result = unsafe { libc::fstat(fd.as_raw_fd(), stat.as_mut_ptr()) };
        if result == -1 {
            return Err(PermissionError::IoError(std::io::Error::last_os_error()));
        }
        // SAFETY: `fstat` succeeded, so it initialized `stat`.
        let stat = unsafe { stat.assume_init() };

        Ok(Self {
            is_regular_file: stat.st_mode & libc::S_IFMT == libc::S_IFREG,
            uid: stat.st_uid,
            gid: stat.st_gid,
            mode: stat.st_mode,
        })
    }
}

/// Effective credentials of the current process.
struct ProcessIdentity {
    /// Effective user ID.
    euid: libc::uid_t,
    /// Effective group ID.
    egid: libc::gid_t,
    /// Supplementary group IDs.
    groups: Vec<libc::gid_t>,
}

impl ProcessIdentity {
    /// Captures the current process's effective user, group, and supplementary groups.
    fn current() -> Result<Self, PermissionError> {
        let groups = nix::unistd::getgroups()
            .map_err(std::io::Error::from)?
            .into_iter()
            .map(nix::unistd::Gid::as_raw)
            .collect();

        Ok(Self {
            euid: nix::unistd::Uid::effective().as_raw(),
            egid: nix::unistd::Gid::effective().as_raw(),
            groups,
        })
    }

    /// Returns whether this identity has execute permission on a file with `metadata`.
    fn can_execute(&self, metadata: &PermissionMetadata) -> bool {
        let any_execute = libc::S_IXUSR | libc::S_IXGRP | libc::S_IXOTH;
        if self.euid == 0 {
            return metadata.mode & any_execute != 0;
        }

        if self.euid == metadata.uid {
            return metadata.mode & libc::S_IXUSR != 0;
        }

        if self.egid == metadata.gid || self.groups.contains(&metadata.gid) {
            return metadata.mode & libc::S_IXGRP != 0;
        }

        metadata.mode & libc::S_IXOTH != 0
    }
}

/// Requires a regular file owned by root:root and not group- or world-writable.
/// Only the regular-file check is enforced when `skip_permission_check` is set.
fn check_root_owned_not_world_writable(
    path: PathBuf,
    metadata: PermissionMetadata,
    skip_permission_check: bool,
) -> Result<(), PermissionError> {
    if !metadata.is_regular_file {
        return Err(PermissionError::NotRegularFile(path));
    }

    if skip_permission_check {
        return Ok(());
    }

    if metadata.uid != 0 || metadata.gid != 0 {
        return Err(PermissionError::NotOwnedByRootUserAndGroup(path));
    }

    let group_other_write = libc::S_IWGRP | libc::S_IWOTH;
    if metadata.mode & group_other_write != 0 {
        return Err(PermissionError::WritableByNonRoot(path));
    }

    Ok(())
}

/// Applies [`check_root_owned_not_world_writable`] and additionally requires
/// the current process to be able to execute the file.
fn check_executable_metadata(
    path: PathBuf,
    metadata: PermissionMetadata,
    skip_permission_check: bool,
) -> Result<(), PermissionError> {
    check_root_owned_not_world_writable(path.clone(), metadata, skip_permission_check)?;

    if skip_permission_check {
        return Ok(());
    }

    if !ProcessIdentity::current()?.can_execute(&metadata) {
        return Err(PermissionError::NotExecutable(path));
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[cfg(not(miri))]
    use std::os::fd::AsFd;

    #[cfg(not(miri))]
    fn test_scratch_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("{name}_{}", std::process::id()))
    }

    #[test]
    fn permission_error_display() {
        let err = PermissionError::NotExecutable(PathBuf::from("/foo/bar"));
        let msg = format!("{err}");
        assert!(msg.contains("/foo/bar"));
        assert!(msg.contains("not executable"));
    }

    #[test]
    fn file_not_found_display() {
        let err = PermissionError::FileNotFound(PathBuf::from("/missing/config.json"));
        let msg = format!("{err}");
        assert!(msg.contains("/missing/config.json"));
        assert!(msg.contains("file not found"));
    }

    #[cfg(not(miri))]
    #[test]
    fn open_checked_executable_rejects_missing_path() {
        let missing = test_scratch_path("child_process_missing_binary_do_not_create");
        let err = open_checked_executable(&missing, true).expect_err("missing binary should fail");
        assert!(matches!(err, PermissionError::FileNotFound(_)));
    }

    #[cfg(not(miri))]
    #[test]
    fn executable_permission_accepts_when_current_process_can_execute() {
        let identity = ProcessIdentity::current().unwrap();
        let mut metadata = PermissionMetadata {
            is_regular_file: true,
            uid: 0,
            gid: 0,
            mode: 0,
        };
        metadata.mode = executable_mode_for_identity(&identity, &metadata);

        let dummy_path = test_scratch_path("test-binary");
        let result = check_executable_metadata(dummy_path, metadata, false);

        assert!(result.is_ok(), "unexpected: {result:?}");
    }

    #[cfg(not(miri))]
    #[test]
    fn executable_permission_rejects_missing_execute_bits() {
        let result = check_executable_metadata(
            test_scratch_path("test-binary"),
            PermissionMetadata {
                is_regular_file: true,
                uid: 0,
                gid: 0,
                mode: 0,
            },
            false,
        );

        assert!(
            matches!(result, Err(PermissionError::NotExecutable(_))),
            "expected NotExecutable, got {result:?}"
        );
    }

    #[test]
    fn current_process_execute_permission_uses_owner_bit_for_owner() {
        let identity = ProcessIdentity {
            euid: 1000,
            egid: 2000,
            groups: vec![3000],
        };
        let mut metadata = PermissionMetadata {
            is_regular_file: true,
            uid: 1000,
            gid: 3000,
            mode: libc::S_IXUSR,
        };

        assert!(identity.can_execute(&metadata));

        metadata.mode = libc::S_IXGRP | libc::S_IXOTH;
        assert!(!identity.can_execute(&metadata));
    }

    #[test]
    fn current_process_execute_permission_uses_matching_group_bit() {
        let metadata = PermissionMetadata {
            is_regular_file: true,
            uid: 0,
            gid: 3000,
            mode: libc::S_IXGRP,
        };

        assert!(
            ProcessIdentity {
                euid: 1000,
                egid: 3000,
                groups: vec![],
            }
            .can_execute(&metadata)
        );

        assert!(
            ProcessIdentity {
                euid: 1000,
                egid: 2000,
                groups: vec![3000],
            }
            .can_execute(&metadata)
        );
    }

    #[test]
    fn current_process_execute_permission_uses_other_bit_without_owner_or_group_match() {
        let identity = ProcessIdentity {
            euid: 1000,
            egid: 2000,
            groups: vec![],
        };
        let mut metadata = PermissionMetadata {
            is_regular_file: true,
            uid: 0,
            gid: 3000,
            mode: libc::S_IXOTH,
        };

        assert!(identity.can_execute(&metadata));

        metadata.mode = libc::S_IXGRP;
        assert!(!identity.can_execute(&metadata));
    }

    #[test]
    fn root_execute_permission_requires_at_least_one_execute_bit() {
        let identity = ProcessIdentity {
            euid: 0,
            egid: 0,
            groups: vec![],
        };
        let mut metadata = PermissionMetadata {
            is_regular_file: true,
            uid: 0,
            gid: 0,
            mode: libc::S_IXOTH,
        };

        assert!(identity.can_execute(&metadata));

        metadata.mode = 0;
        assert!(!identity.can_execute(&metadata));
    }

    #[cfg(not(miri))]
    fn executable_mode_for_identity(identity: &ProcessIdentity, metadata: &PermissionMetadata) -> libc::mode_t {
        if identity.euid == 0 || identity.euid == metadata.uid {
            libc::S_IXUSR
        } else if identity.egid == metadata.gid || identity.groups.contains(&metadata.gid) {
            libc::S_IXGRP
        } else {
            libc::S_IXOTH
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn check_binary_fd_uses_open_file_even_after_path_is_removed() {
        let tmp = test_scratch_path("child_process_fd_check_test");
        std::fs::write(&tmp, b"").unwrap();
        let file = std::fs::File::open(&tmp).unwrap();
        std::fs::remove_file(&tmp).unwrap();

        let result = check_binary_fd(file.as_fd(), &tmp, true);

        assert!(result.is_ok(), "unexpected: {result:?}");
    }

    #[cfg(not(miri))]
    #[test]
    fn open_checked_executable_fd_stable_after_path_unlinked() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = test_scratch_path("child_process_o_path_check");
        std::fs::write(&tmp, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();

        let checked = open_checked_executable(&tmp, true).expect("open checked executable");
        std::fs::remove_file(&tmp).expect("remove path");

        let result = check_binary_fd(checked.fd.as_fd(), &checked.canonical, true);
        assert!(result.is_ok(), "fd should remain valid after unlink: {result:?}");
    }
}
