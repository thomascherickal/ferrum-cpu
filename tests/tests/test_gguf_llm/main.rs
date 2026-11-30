//! End-to-end test of the GGUF import → run pipeline that `slm_cli run-gguf`
//! drives: write a synthetic `llama`-architecture GGUF (with a tokenizer table)
//! to a temp file, then `Gguf::open` it (streamed), build its `GgufTokenizer`,
//! `load_llama_prec`, encode a prompt, generate, and decode — the exact sequence
//! the CLI performs. Validates G-K/G-T/G-Q/G-mmap wiring as one flow.

use ferrum_core::{Gguf, GgufTokenizer, QKind, Rng, SamplingParams};

mod support;
use support::*;

mod part_a;
