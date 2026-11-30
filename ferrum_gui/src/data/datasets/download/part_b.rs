use super::*;

/// Copy `reader` into `<dest>.part`, then rename over `dest` once complete.
/// More than `cap` bytes, an empty body, or any I/O error removes the `.part`
/// file and leaves `dest` untouched. Memory use is the copy buffer only.
pub(in super::super) fn stream_to_dest(
    reader: impl Read,
    dest: &Path,
    cap: u64,
    total: Option<u64>,
    progress: &mut Progress,
) -> Result<u64, String> {
    let mut part_name = dest.as_os_str().to_owned();
    part_name.push(".part");
    let part = PathBuf::from(part_name);
    let result = (|| {
        let mut file = crate::infra::fmt_err(
            std::fs::File::create(&part),
            &format!("cannot create {part:?}"),
        )?;
        let tap = Tap::new(reader, total, &mut *progress);
        let n = crate::infra::fmt_err(
            std::io::copy(&mut tap.take(cap + 1), &mut file),
            "write failed",
        )?;
        if n > cap {
            return Err(format!("download exceeds the {cap} byte limit"));
        }
        if n == 0 {
            return Err("downloaded resource was empty (check the dataset id / file path)".into());
        }
        crate::infra::fmt_err(file.sync_all(), "write failed")?;
        crate::infra::fmt_err(std::fs::rename(&part, dest), "cannot move into place")?;
        progress.finish(n);
        Ok(n)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    result
}
