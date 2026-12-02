use super::*;

/// What a finished run wrote.
#[derive(Clone, Debug)]
pub struct PrepareReport {
    pub out: PathBuf,
    pub manifest_path: PathBuf,
    /// Kept documents per split: train, val, test.
    pub documents: [u64; 3],
    /// Rejected documents by reason (`duplicate`, `empty`, `invalid_utf8`, `too_long`, `too_short`).
    pub rejected: BTreeMap<String, u64>,
    /// Kept documents that had invalid bytes replaced (`lossy` only).
    pub lossy_repaired: u64,
    /// The manifest exactly as written to `manifest.json`.
    pub manifest: Value,
}

impl PrepareReport {
    /// The one-line summary the CLI prints.
    pub fn summary(&self, o: &PrepareOptions) -> String {
        let docs: Vec<String> = ["train", "val", "test"]
            .iter()
            .zip(self.documents)
            .map(|(s, n)| format!("{s}={n}"))
            .collect();
        let repaired = if self.lossy_repaired > 0 {
            format!("  lossy_repaired={}", self.lossy_repaired)
        } else {
            String::new()
        };
        format!(
            "prepared {} → {}  ({})  rejected {}{repaired}",
            o.inputs.join(" "),
            o.out,
            docs.join(" "),
            rejected_summary(&self.rejected)
        )
    }
}

/// `duplicate=3 too_short=1` (non-zero reasons only), or `none`.
pub(super) fn rejected_summary(rejected: &BTreeMap<String, u64>) -> String {
    let parts: Vec<String> = rejected
        .iter()
        .filter(|(_, n)| **n != 0)
        .map(|(k, n)| format!("{k}={n}"))
        .collect();
    if parts.is_empty() {
        "none".into()
    } else {
        parts.join(" ")
    }
}
