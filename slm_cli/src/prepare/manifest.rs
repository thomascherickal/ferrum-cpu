use super::tally::Tally;
use super::*;

/// Finish the splits, write the manifest and commit every output into place.
pub(super) fn write_outputs(
    o: &PrepareOptions,
    out: &Path,
    t: Tally,
    inputs: Vec<Value>,
) -> Result<PrepareReport, String> {
    let Tally {
        splits,
        rejected,
        lossy_repaired,
        uniq,
        lines,
        words,
        ..
    } = t;
    let [train, val, test] = splits;
    let total_docs = train.docs + val.docs + test.docs;
    if train.docs == 0 {
        return Err(format!(
            "train split is empty: {total_docs} documents found, need at least 3 (one file is one \
             document unless it contains the separator {:?}; use --doc-sep or add more files)",
            o.doc_sep
        ));
    }
    let documents = [train.docs, val.docs, test.docs];
    let train = train.finish()?;
    let train_stats = json!({
        "bytes": train["bytes"], "chars": train["chars"], "lines": lines,
        "unique_chars": uniq.len(), "words": words,
    });
    let mut outputs = Map::new();
    outputs.insert("test".into(), test.finish()?);
    outputs.insert("train".into(), train);
    outputs.insert("val".into(), val.finish()?);
    let mut manifest = json!({
        "args": o.args,
        "ferrum_version": env!("CARGO_PKG_VERSION"),
        "inputs": inputs,
        "outputs": outputs,
        "rejected": rejected,
        "train_stats": train_stats,
    });
    // Only when non-zero, so manifests of clean runs keep their exact bytes.
    if lossy_repaired > 0 {
        manifest["lossy_repaired"] = json!(lossy_repaired);
    }
    let mpart = part(out, "manifest.json");
    let content = serde_json::to_string_pretty(&manifest).unwrap_or_default() + "\n";
    write_manifest(&mpart, &content)?;
    commit_outputs(out, &|from, to| std::fs::rename(from, to))?;
    Ok(PrepareReport {
        out: out.to_path_buf(),
        manifest_path: out.join("manifest.json"),
        documents,
        rejected: rejected
            .into_iter()
            .map(|(k, n)| (k.to_string(), n))
            .collect(),
        lossy_repaired,
        manifest,
    })
}
