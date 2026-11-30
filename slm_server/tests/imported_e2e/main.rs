//! Imported Llama/Qwen GGUFs served by the real `ferrum-serve` binary: a synthetic tiny llama
//! (stub weights, fast) on every route against `LlamaModel` + `GgufTokenizer` on the same
//! file, the `--quant`/`--force` flags and the startup refusals, plus one check on the real
//! SmolLM2-135M when `../.ferrum-dev/models/smollm2-135m-q8_0.gguf` exists (skipped loudly
//! otherwise).

#[path = "../common/mod.rs"]
mod common;

use common::llama::{tiny_llama, tiny_llama_bos_eos, tiny_llama_chatml, BOS, EOS, IM_END};

use common::{assert_graceful, http, sigint_and_wait, spawn, BIN};

use ferrum_core::{
    Gguf, GgufBuilder, GgufTokenizer, LlamaModel, MetaValue, QKind, Rng, SamplingParams,
};

use serde_json::{json, Value};

use sha2::{Digest, Sha256};

use std::path::{Path, PathBuf};

use std::process::Command;

mod support;
use support::*;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
