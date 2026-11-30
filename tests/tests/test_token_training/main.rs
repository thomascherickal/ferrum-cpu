//! Training from a `ferrum-tokens` file streams windows from disk and must give exactly the
//! model that training on the same ids in memory gives: same RNG draws, same window order, at
//! any thread count, with a token budget, dropout, tied weights, and across a checkpoint resume.

use ferrum_core::{
    write_token_file, ByteBpeTokenizer, GenerativeSLM, Rng, TokenFile, TokenFileMeta,
    TransformerConfig, ValidationConfig, DOC_SEP,
};

use std::path::PathBuf;

mod support;
use support::*;

mod part_a;
mod part_b;
mod part_c;
