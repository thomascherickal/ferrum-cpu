//! Checks on the files a run will write, done before any long work starts. Shared by the
//! `train`/`tokenize` commands and the GUI.

/// Fail fast, before any work, when `path` cannot be written: create its parent directory (as
/// `train` always did) and test-open a temp file next to it. Error: `cannot write <path>: <why>`.
pub fn check_writable(path: &str) -> Result<(), String> {
    use std::path::Path;
    let bad = |e: &dyn std::fmt::Display| format!("cannot write {path}: {e}");
    let p = Path::new(path);
    if p.is_dir() {
        return Err(bad(&"is a directory"));
    }
    let parent = p.parent().filter(|d| !d.as_os_str().is_empty());
    if let Some(d) = parent {
        std::fs::create_dir_all(d).map_err(|e| bad(&e))?;
    }
    let name = p
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let probe = parent
        .unwrap_or(Path::new("."))
        .join(format!(".{name}.probe{}", std::process::id()));
    std::fs::File::create(&probe).map_err(|e| bad(&e))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// The file `p` names, made comparable: canonical when it exists, else its (canonical) parent
/// plus file name, else the absolute path.
fn canonical_target(p: &str) -> std::path::PathBuf {
    use std::path::Path;
    let path = Path::new(p);
    if let Ok(c) = path.canonicalize() {
        return c;
    }
    let parent = path.parent().filter(|d| !d.as_os_str().is_empty());
    match (
        parent.unwrap_or(Path::new(".")).canonicalize(),
        path.file_name(),
    ) {
        (Ok(d), Some(n)) => d.join(n),
        _ => std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
    }
}

/// Refuse two roles (`(label, path)`; an empty path means unused) that name the same file, e.g.
/// `--checkpoint` equal to the model output, which would silently overwrite one with the other.
pub fn check_distinct_paths(roles: &[(&str, &str)]) -> Result<(), String> {
    let used: Vec<_> = roles.iter().filter(|(_, p)| !p.is_empty()).collect();
    for (i, (la, pa)) in used.iter().enumerate() {
        for (lb, pb) in &used[i + 1..] {
            if pa == pb || canonical_target(pa) == canonical_target(pb) {
                return Err(format!(
                    "{la} and {lb} are the same file ({pb}); they would overwrite each other"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
