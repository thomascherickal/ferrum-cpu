use super::*;

/// Move the finished `*.part` files into place. The manifest is the commit marker: an old one is
/// removed first and the new one is renamed last, so a `manifest.json` next to the splits always
/// describes a complete set.
// ponytail: the data files are not rolled back; a crash or failed rename can leave a partial set
// WITHOUT a manifest, never a manifest over a partial set. A staging directory swap would make the
// set atomic if it ever matters.
pub(super) fn commit_outputs(
    out: &Path,
    rename: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), String> {
    let manifest = out.join("manifest.json");
    match std::fs::remove_file(&manifest) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot remove {}: {e}", manifest.display())),
    }
    for n in OUTPUTS {
        let (from, to) = (part(out, n), out.join(n));
        crate::util::fmt_err(
            rename(&from, &to),
            &format!("cannot rename {} to {}", from.display(), to.display()),
        )?;
    }
    Ok(())
}

pub(super) fn write_manifest(mpart: &Path, content: &str) -> Result<(), String> {
    match std::fs::write(mpart, content) {
        Ok(()) => Ok(()),
        Err(e) => Err(format!("cannot write {}: {e}", mpart.display())),
    }
}
