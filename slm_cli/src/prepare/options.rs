use super::*;

/// Everything a run needs. The fields mirror the `prepare` flags.
pub struct PrepareOptions {
    pub inputs: Vec<String>,
    pub out: String,
    pub doc_sep: String,
    pub lossy: bool,
    pub nfkc: bool,
    pub lowercase: bool,
    pub strip_gutenberg: bool,
    pub min_chars: usize,
    pub max_chars: usize,
    pub dedup: bool,
    pub val_frac: f64,
    pub test_frac: f64,
    pub seed: u64,
    /// The raw argument list, recorded in the manifest.
    pub args: Vec<String>,
    /// Polled between documents; a stop ends the run with nothing written.
    pub stop: StopCondition,
}

/// Where a run is, reported through the `progress` callback of [`prepare`]: at
/// the start of every input file and about every [`PROGRESS_EVERY`] documents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepareProgress {
    /// 1-based index of the file being read.
    pub file: usize,
    pub files: usize,
    pub path: String,
    /// Bytes of the inputs read so far and in total (an estimate inside a file).
    pub bytes_done: u64,
    pub bytes_total: u64,
    /// Raw documents seen so far (before the filters).
    pub documents: u64,
}

/// A progress report about every this many raw documents.
pub const PROGRESS_EVERY: u64 = 2048;

/// The message of a run ended by `PrepareOptions::stop`.
pub const CANCELLED: &str = "prepare cancelled; no output files were changed";

/// The files a run writes.
pub(super) const OUTPUTS: [&str; 4] = ["train.txt", "val.txt", "test.txt", "manifest.json"];
