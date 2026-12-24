use super::*;

/// Every regular, non-hidden file under each input (directories walked
/// recursively; FIFOs, devices and sockets inside them are skipped), sorted by
/// path. A non-regular file named directly is an error: `/dev/zero` or a pipe
/// would otherwise be read forever.
///
/// Anything under `outdir` (this run's own outputs and manifest, e.g. `--out`
/// inside `--input`) is skipped when found by walking a directory and an error
/// when named directly: re-ingesting the outputs would feed them back in.
pub fn expand_inputs(inputs: &[String], outdir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let outdir = std::fs::canonicalize(outdir).unwrap_or(outdir.to_path_buf());
    let inside_out = |p: &Path| std::fs::canonicalize(p).is_ok_and(|c| c.starts_with(&outdir));
    fn walk(
        p: &Path,
        top: bool,
        inside_out: &dyn Fn(&Path) -> bool,
        visited: &mut std::collections::HashSet<PathBuf>,
        out: &mut Vec<PathBuf>,
    ) -> std::io::Result<()> {
        if p.is_dir() {
            if !top && inside_out(p) {
                return Ok(());
            }
            if let Ok(canon) = std::fs::canonicalize(p) {
                if !visited.insert(canon) {
                    return Ok(());
                }
            }
            let ctx = |e: std::io::Error| {
                std::io::Error::new(e.kind(), format!("cannot read {}: {e}", p.display()))
            };
            for e in std::fs::read_dir(p).map_err(ctx)? {
                let e = e.map_err(ctx)?.path();
                if !e
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with('.'))
                {
                    walk(&e, false, inside_out, visited, out)?;
                }
            }
        } else if p.is_file() {
            if inside_out(p) {
                if top {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("input {} is inside --out (its own output)", p.display()),
                    ));
                }
                return Ok(());
            }
            out.push(p.to_path_buf());
        } else if top {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("input {} is not a regular file or directory", p.display()),
            ));
        }
        Ok(())
    }
    let mut visited = std::collections::HashSet::new();
    let mut out = Vec::new();
    for i in inputs {
        let p = Path::new(i);
        if !p.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("input {i} does not exist"),
            ));
        }
        walk(p, true, &inside_out, &mut visited, &mut out)?;
    }
    out.sort();
    Ok(out)
}

/// Bytes read per `read` call (memory is the largest document plus this).
pub(super) const CHUNK: usize = 1 << 20;
