//! Path validation for every filesystem path the webview sends to a command.
//!
//! The webview is untrusted (a compromised page can call any command with any
//! string), so each command that reads, writes or creates a path runs it
//! through [`checked_path`] / [`checked_dir`] first. Relative paths are kept:
//! the UI uses free-text inputs, so a typed relative path is legitimate (it
//! resolves against the app's working directory, exactly as before).
//!
//! The checks are: non-empty, no NUL byte, at most [`MAX_PATH_BYTES`], not under
//! `/dev`, `/proc` or `/sys` (after symlinks and `..` are resolved), and when it
//! exists, a regular file (or a directory for [`checked_dir`]), so FIFOs,
//! sockets and device nodes are refused. They are not a sandbox: ordinary
//! files anywhere the user can write stay reachable, and there is a small
//! check-then-use window.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub const MAX_PATH_BYTES: usize = 4096;
const FORBIDDEN_ROOTS: [&str; 3] = ["/dev", "/proc", "/sys"];

/// Validate a *file* path. `must_exist` = true for inputs; false for outputs
/// (the file may be new, but if it exists it must be a regular file).
/// `label` names the field in the error message ("model path", ...).
pub fn checked_path(label: &str, p: &str, must_exist: bool) -> Result<PathBuf, String> {
    check(label, p, must_exist, Want::File)
}

/// Validate a *directory* path (a download folder). It may not exist yet.
pub fn checked_dir(label: &str, p: &str) -> Result<PathBuf, String> {
    check(label, p, false, Want::Dir)
}

/// Validate a corpus input: an existing regular file *or* directory.
pub fn checked_input(label: &str, p: &str) -> Result<PathBuf, String> {
    check(label, p, true, Want::Either)
}

#[derive(Clone, Copy, PartialEq)]
enum Want {
    File,
    Dir,
    Either,
}

fn check(label: &str, p: &str, must_exist: bool, want: Want) -> Result<PathBuf, String> {
    if p.trim().is_empty() {
        return Err(format!("{label}: please provide a path"));
    }
    if p.contains('\0') {
        return Err(format!("{label}: path contains a NUL byte"));
    }
    if p.len() > MAX_PATH_BYTES {
        return Err(format!(
            "{label}: path is longer than {MAX_PATH_BYTES} bytes"
        ));
    }
    let path = PathBuf::from(p);

    // Resolve the nearest existing ancestor so symlinks and `..` cannot hide a
    // forbidden root, whether or not the leaf exists yet.
    let anchor = path
        .ancestors()
        .find(|a| !a.as_os_str().is_empty() && a.exists())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let real = crate::infra::fmt_err(
        anchor.canonicalize(),
        &format!("{label}: cannot resolve {p}"),
    )?;
    if FORBIDDEN_ROOTS.iter().any(|r| real.starts_with(r)) {
        return Err(format!(
            "{label}: {p} is a device or system path and is not allowed"
        ));
    }

    match std::fs::metadata(&path) {
        Ok(m) if want == Want::Dir && !m.is_dir() => {
            Err(format!("{label}: {p} is not a directory"))
        }
        Ok(m) if want == Want::File && m.is_dir() => {
            Err(format!("{label}: {p} is a directory, expected a file"))
        }
        Ok(m) if want != Want::Dir && !(m.is_file() || (want == Want::Either && m.is_dir())) => {
            Err(format!(
                "{label}: {p} is not a regular file (device, pipe or socket)"
            ))
        }
        Ok(_) => Ok(path),
        Err(e) if e.kind() == ErrorKind::NotFound && !must_exist => Ok(path),
        Err(e) if e.kind() == ErrorKind::NotFound => Err(format!("{label}: {p} does not exist")),
        Err(e) => Err(format!("{label}: cannot access {p}: {e}")),
    }
}

#[cfg(test)]
mod tests;
