use super::*;

pub(super) fn d_frac() -> f64 {
    0.05
}

pub(super) fn d_seed() -> u64 {
    42
}

pub(super) fn d_min() -> usize {
    1
}

pub(super) fn d_sep() -> String {
    DOC_SEP.to_string()
}

/// The form of the Prepare tab; the defaults are the CLI's.
#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct PrepareParams {
    /// Files and folders (folders are walked, hidden files skipped).
    pub inputs: Vec<String>,
    pub out_dir: String,
    #[serde(default = "d_frac")]
    pub val_frac: f64,
    #[serde(default = "d_frac")]
    pub test_frac: f64,
    #[serde(default = "d_seed")]
    pub seed: u64,
    #[serde(default = "d_min")]
    pub min_chars: usize,
    #[serde(default)]
    pub max_chars: usize,
    #[serde(default = "d_sep")]
    pub doc_sep: String,
    #[serde(default)]
    pub dedup: bool,
    #[serde(default)]
    pub nfkc: bool,
    #[serde(default)]
    pub lowercase: bool,
    #[serde(default)]
    pub strip_gutenberg: bool,
    #[serde(default)]
    pub lossy: bool,
}

/// One written split.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SplitSummary {
    pub path: String,
    pub documents: u64,
    pub chars: u64,
    pub bytes: u64,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct PrepareResult {
    pub out_dir: String,
    pub manifest_path: String,
    pub files: usize,
    pub train: SplitSummary,
    pub val: SplitSummary,
    pub test: SplitSummary,
    /// Rejected documents by reason (all five reasons, zeros included).
    pub rejected: BTreeMap<String, u64>,
    /// Kept documents that had invalid bytes replaced (only with `lossy`).
    pub lossy_repaired: u64,
    /// The one-line summary `train_transformer prepare` prints.
    pub summary: String,
    pub seconds: f64,
}
