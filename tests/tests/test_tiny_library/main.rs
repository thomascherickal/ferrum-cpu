//! The library API end to end with a tiny model (about 14k parameters): train, save, load,
//! generate, score and evaluate, plus checkpoint resume (at an epoch boundary and mid-epoch). Complements the per-feature tests in
//! `test_qat_cache.rs` and `test_slm_library.rs`, which each look at one piece.

use ferrum_core::train_transformer::TransformerNet;

use ferrum_core::{
    write_token_file, ByteBpeTokenizer, GenerativeSLM, Rng, SamplingParams, TokenFile,
    TokenFileMeta, TransformerConfig,
};

use std::path::PathBuf;

mod support;
use support::*;

mod part_a;
mod part_b;
