use super::*;

/// Upper bound (MB) on datasets we surface as "CPU-friendly". Bigger sets still
/// download via the generic commands, but are kept out of the curated list so a
/// user does not pick something that won't train on a laptop.
pub const CPU_MAX_MB: u32 = 200;

/// One curated, CPU-sized dataset.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DatasetEntry {
    pub id: String,
    pub name: String,
    /// `"huggingface"` or `"kaggle"`.
    pub source: String,
    pub description: String,
    pub approx_mb: u32,
    /// HuggingFace `owner/name`, or Kaggle `owner/slug`.
    pub repo: String,
    /// File within the repo to fetch.
    pub file: String,
    /// `"text"` | `"csv"` — informational for the UI.
    pub format: String,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn e(
    id: &str,
    name: &str,
    source: &str,
    desc: &str,
    mb: u32,
    repo: &str,
    file: &str,
    fmt: &str,
) -> DatasetEntry {
    DatasetEntry {
        id: id.into(),
        name: name.into(),
        source: source.into(),
        description: desc.into(),
        approx_mb: mb,
        repo: repo.into(),
        file: file.into(),
        format: fmt.into(),
    }
}
