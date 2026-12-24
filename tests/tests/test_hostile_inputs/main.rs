//! Hostile-input hardening: mutation-fuzz every untrusted-file loader (GGUF parse/import,
//! GPT-2 / generic model codecs, training checkpoints, tokenizer files and state strings).
//!
//! Contract: a malformed file returns `Err` - it never panics, aborts, hangs or asks for
//! absurd memory. The fuzz loop runs in a child process of this test binary under
//! `ulimit -v` (1 GiB of address space), so a hostile count that slips past a guard and
//! sizes an allocation aborts the child instead of eating the machine; the parent then
//! reports the last case that was running.
//!
//! `FERRUM_FUZZ_N=<cases per seed file>` raises the iteration count for a longer local run.

use ferrum_core::{
    from_bytes, from_gguf, write_token_file, ByteBpeTokenizer, GenerativeSLM, Gguf, GgufTokenizer,
    LlamaTrainer, QKind, Rng, TokenFile, TokenFileMeta, TransformerConfig, TransformerNet,
};

use std::panic::{catch_unwind, AssertUnwindSafe};

#[path = "../synth/mod.rs"]
mod synth;

mod support;
use support::*;

mod part_a;
