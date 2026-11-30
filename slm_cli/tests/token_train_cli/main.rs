//! `tokenize` then `train tokens.gguf` through the real binary gives the same model bytes as
//! `train corpus.txt` with the same flags (tiny model, a 3 KB generated corpus).

use sha2::{Digest, Sha256};

use std::path::{Path, PathBuf};

use std::process::Command;

mod support;
use support::*;

mod part_a;
mod part_b;
mod part_c;
