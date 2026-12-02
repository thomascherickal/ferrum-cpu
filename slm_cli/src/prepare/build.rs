use super::tally::Tally;
use super::*;

pub(super) fn build(
    o: &PrepareOptions,
    out: &Path,
    files: Vec<PathBuf>,
    progress: &mut dyn FnMut(PrepareProgress),
) -> Result<PrepareReport, String> {
    let mut t = Tally::new(o, out)?;
    let mut inputs = Vec::new();
    let sizes: Vec<u64> = files
        .iter()
        .map(|p| std::fs::metadata(p).map_or(0, |m| m.len()))
        .collect();
    let bytes_total: u64 = sizes.iter().sum();
    let (mut bytes_before, mut raw_docs) = (0u64, 0u64);

    for (i, path) in files.iter().enumerate() {
        let mut hasher = Sha256::new();
        let mut total = 0u64;
        let report = |bytes_done: u64, documents: u64| PrepareProgress {
            file: i + 1,
            files: files.len(),
            path: path.to_string_lossy().into_owned(),
            bytes_done,
            bytes_total,
            documents,
        };
        progress(report(bytes_before, raw_docs));
        for_each_raw_doc(path, &o.doc_sep, &mut hasher, &mut total, |raw, offset| {
            // ponytail: polled between documents, so one huge document is read to its end first.
            if o.stop.should_stop().is_some() {
                return Err(CANCELLED.to_string());
            }
            raw_docs += 1;
            if raw_docs % PROGRESS_EVERY == 0 {
                progress(report(bytes_before + offset, raw_docs));
            }
            t.take(o, path, raw, offset)
        })?;
        bytes_before += sizes[i];
        inputs.push(json!({"path": path.to_string_lossy(), "bytes": total, "sha256": hex(&hasher.finalize())}));
    }
    progress(PrepareProgress {
        file: files.len(),
        files: files.len(),
        path: files
            .last()
            .map_or(String::new(), |p| p.to_string_lossy().into_owned()),
        bytes_done: bytes_total,
        bytes_total,
        documents: raw_docs,
    });
    write_outputs(o, out, t, inputs)
}
