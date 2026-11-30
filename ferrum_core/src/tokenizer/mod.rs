//! Byte-level Byte-Pair Encoding (BPE) tokenizer, written in `std` (the
//! pre-tokenizer uses `unicode-general-category`).
//!
//! The base vocabulary is the 256 single bytes, so *any* text — emoji,
//! Cyrillic, CJK, control characters — round-trips without an unknown-token
//! escape hatch. Training greedily merges the most frequent adjacent token
//! pair until the requested vocabulary size is reached (or no pair repeats).
//!
//! ```rust
//! use ferrum_core::ByteBpeTokenizer;
//!
//! let corpus = "low lower lowest low low";
//! let tok = ByteBpeTokenizer::train(corpus, 300).unwrap();
//! let ids = tok.encode("lowest");
//! assert_eq!(tok.decode(&ids), "lowest");
//! ```

mod encode;
mod gguf_io;
mod pretokenize;
mod special;
mod state;

#[cfg(test)]
mod test_support;

mod train;

pub use self::pretokenize::byte_to_unicode;

use std::collections::HashMap;

#[cfg(test)]
mod tests;

mod part_a;

pub use part_a::*;
