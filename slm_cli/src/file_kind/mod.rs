//! What kind of GGUF file a path holds, from its header: the detection behind
//! `train_transformer info`, shared with the GUI's Models tab so both describe
//! checkpoints, token files and tokenizer files the same way.

use ferrum_core::{ByteBpeTokenizer, Gguf, TokenFile, TransformerNet};

#[cfg(test)]
mod tests;

mod part_a;

pub use part_a::*;
