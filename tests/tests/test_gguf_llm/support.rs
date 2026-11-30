//! The test model is the shared synthetic llama (`tests/tests/synth`), which already carries a
//! tokenizer table: this file used to hold a byte-for-byte copy of that builder.
#[path = "../synth/mod.rs"]
mod synth;

pub(super) use synth::synth_llama as synth_llama_with_tokenizer;
