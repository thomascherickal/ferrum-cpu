//! GGUF vocabulary arrays and standalone tokenizer files.

use crate::error::{InferError, Result};
use crate::gguf::{Gguf, MetaValue, NumArray};
use crate::gguf_write::GgufBuilder;
use crate::tokenizer::pretokenize::byte_to_unicode;
use crate::tokenizer::{ByteBpeTokenizer, BASE_VOCAB};
use std::collections::HashMap;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
