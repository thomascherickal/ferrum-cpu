use std::path::{Component, Path, PathBuf};

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn is_forbidden_target(target: &Path, forbidden: &[&str]) -> bool {
    let norm = normalize_lexical(target);
    if forbidden.iter().any(|r| norm.starts_with(r)) {
        return true;
    }
    if let Some(anc) = norm
        .ancestors()
        .find(|a| !a.as_os_str().is_empty() && a.exists())
    {
        if let Ok(real) = anc.canonicalize() {
            if forbidden.iter().any(|r| real.starts_with(r)) {
                return true;
            }
        }
    }
    false
}

/// Reject `..` in non-existing output paths and reject symlinks (including dangling ones)
/// whose target lies under a forbidden system prefix.
pub(super) fn precheck(
    label: &str,
    path: &Path,
    raw: &str,
    must_exist: bool,
    forbidden: &[&str],
) -> Result<(), String> {
    if !must_exist && path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!("{label}: {raw} must not contain '..'"));
    }
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            let link = crate::infra::fmt_err(
                std::fs::read_link(path),
                &format!("{label}: cannot read symlink {raw}"),
            )?;
            let target = if link.is_absolute() {
                link
            } else {
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .and_then(|p| p.canonicalize().ok())
                    .unwrap_or_else(|| PathBuf::from("."));
                parent.join(link)
            };
            if is_forbidden_target(&target, forbidden) {
                return Err(format!(
                    "{label}: {raw} is a device or system path and is not allowed"
                ));
            }
        }
    }
    Ok(())
}
