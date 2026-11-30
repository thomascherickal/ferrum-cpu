//! Reading the inputs of a corpus run: which files, and their documents streamed
//! in fixed-size chunks. Shared by `prepare` and `tokenize`.

use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
