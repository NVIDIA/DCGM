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

//! Validation of already-opened files, so a privileged caller does not act on a file an
//! unprivileged user planted or redirected.

use std::fs::File;
use std::io::{Error, ErrorKind};
use std::os::unix::fs::MetadataExt;

/// Checks an opened file via its descriptor, so nothing is re-resolved by path.
///
/// Accepts a regular file owned by root or the effective user, with a single link so it cannot
/// be a hardlink to a file elsewhere, and with no mode bits beyond `allowed_mode`. Does not
/// modify the file.
///
/// # Errors
///
/// Returns an [`ErrorKind::InvalidInput`] error describing the first failed check, or the
/// underlying error if the file's metadata cannot be read.
pub fn validate_file_permission(file: &File, allowed_mode: u32) -> Result<(), Error> {
    let invalid = |message: &'static str| Error::new(ErrorKind::InvalidInput, message);

    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(invalid("path is not a regular file"));
    }

    let euid = nix::unistd::geteuid().as_raw();
    if meta.uid() != 0 && meta.uid() != euid {
        return Err(invalid("file has an unexpected owner"));
    }
    if meta.nlink() != 1 {
        return Err(invalid("file has multiple hard links"));
    }
    if meta.mode() & 0o7777 & !allowed_mode != 0 {
        return Err(invalid("file has permissions beyond the allowed mode"));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn file_with_mode(dir: &tempfile::TempDir, name: &str, mode: u32) -> File {
        let path = dir.path().join(name);
        let file = File::create(&path).unwrap();
        file.set_permissions(std::fs::Permissions::from_mode(mode)).unwrap();
        file
    }

    #[test]
    fn accepts_file_within_allowed_mode_without_modifying_it() {
        let dir = tempfile::tempdir().unwrap();
        let file = file_with_mode(&dir, "f", 0o600);

        validate_file_permission(&file, 0o640).unwrap();
        assert_eq!(file.metadata().unwrap().mode() & 0o7777, 0o600);
    }

    #[test]
    fn rejects_mode_beyond_allowed_without_modifying_it() {
        let dir = tempfile::tempdir().unwrap();
        let file = file_with_mode(&dir, "f", 0o666);

        let err = validate_file_permission(&file, 0o640).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert_eq!(file.metadata().unwrap().mode() & 0o7777, 0o666);
    }

    #[test]
    fn rejects_hardlinked_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = file_with_mode(&dir, "f", 0o600);
        std::fs::hard_link(dir.path().join("f"), dir.path().join("g")).unwrap();

        let err = validate_file_permission(&file, 0o640).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn rejects_non_regular_file() {
        let dir = tempfile::tempdir().unwrap();
        let handle = File::open(dir.path()).unwrap();

        let err = validate_file_permission(&handle, 0o640).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
}
