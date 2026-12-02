//! `prepare`: stream raw text, clean it per document, drop duplicates and
//! out-of-range lengths, split train/val/test by a seeded content hash, and
//! write a manifest that pins every input and output by sha256 — a
//! deterministic, DVC-friendly data stage.
//!
//! [`prepare`] is the whole pipeline: no argument parsing, no printing. The
//! `prepare` subcommand and the GUI's Datasets tab both call it, so they write
//! the same bytes for the same options.

mod input;
mod split;

pub use input::{expand_inputs, for_each_raw_doc};

use ferrum_core::{
    clean_corpus, gutenberg_bodies, normalize_nfkc, squeeze_spaces, strip_invisible, CleanOptions,
    StopCondition,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use split::{hex, part, Split};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

mod build;
mod commit;
mod doc;
mod manifest;
mod options;
mod report;
mod run;
mod tally;

use build::build;
use commit::{commit_outputs, write_manifest};
use manifest::write_outputs;
use options::OUTPUTS;
#[cfg(test)]
use report::rejected_summary;

pub use options::{PrepareOptions, PrepareProgress, CANCELLED, PROGRESS_EVERY};
pub use report::PrepareReport;
pub use run::prepare;

#[cfg(test)]
mod tests;
